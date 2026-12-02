import Foundation
import SwiftUI
import AppKit
import Vision
import SwiftData
import MLXLMCommon
import XCTest
@testable import LLMini

final class ToolRowPresentationTests: XCTestCase {
    func testTerminalReadableCommandAndLiteralDirectoryOnly() {
        XCTAssertEqual(TerminalDetailPolicy.command(#"{"command":"cd calc && swift build 2>&1 | tail -40"}"#),
            .init(shell: "swift build 2>&1 | tail -40", directory: "calc"))
        XCTAssertEqual(TerminalDetailPolicy.command(#"{"command":"cd 'My App' && swift test"}"#).directory, "My App")
        XCTAssertEqual(TerminalDetailPolicy.command(#"{"command":"swift test","cwd":"My App"}"#).directory, "My App")
        XCTAssertEqual(TerminalDetailPolicy.command(#"{"command":"cd Sources && pwd","cwd":"My App"}"#).directory, "My App/Sources")
        XCTAssertEqual(TerminalDetailPolicy.diagnostics("Sources/My App.swift:12:4: error: unknown", root: "/project", directory: "My App"),
            "My App/Sources/My App.swift:12:4: error: unknown")
        for command in ["cd $HOME && pwd", "cd $(pwd) && swift build", "echo hi; cd calc && ls"] {
            XCTAssertNil(TerminalDetailPolicy.command(command).directory)
            XCTAssertEqual(TerminalDetailPolicy.command(command).shell, command)
        }
    }

    func testTerminalTailStatusAndWorkspacePaths() {
        let output = TerminalDetailPolicy.output("[exit status 1]\n/project/Sources/App.swift:13:34: error: missing symbol")
        XCTAssertEqual(output.status, "[exit status 1]")
        XCTAssertEqual(TerminalDetailPolicy.relative(output.body, root: "/project"), "Sources/App.swift:13:34: error: missing symbol")
        XCTAssertEqual(TerminalDetailPolicy.relative("/project-two/App.swift", root: "/project"), "/project-two/App.swift")
        XCTAssertNil(TerminalDetailPolicy.output("program says [exit status 1]").status)
        XCTAssertEqual(TerminalDetailPolicy.diagnostics("Sources/App.swift:1:2: error: failed", root: "/project", directory: "calc"), "calc/Sources/App.swift:1:2: error: failed")
        XCTAssertEqual(TerminalDetailPolicy.relative("/other/project/App.swift", root: "/project"), "/other/project/App.swift")
        let lines = (1...100).map { "line \($0)" }.joined(separator: "\n")
        XCTAssertEqual(TerminalDetailPolicy.tail(lines).components(separatedBy: "\n").count, 40)
        XCTAssertTrue(TerminalDetailPolicy.tail(lines).hasSuffix("line 100"))
        XCTAssertEqual(TerminalDetailPolicy.arguments(#"{"path":"Sources/App.swift","start_line":12}"#),
            "Sources/App.swift · line 12")
    }

    @MainActor
    func testLongTerminalViewportStartsAtTail() {
        let view = TranscriptDetailScrollView()
        view.frame = NSRect(x: 0, y: 0, width: 500, height: 140)
        view.apply(text: (1...100).map { "output line \($0)" }.joined(separator: "\n"), monospaced: true, styling: .terminal)
        view.layoutSubtreeIfNeeded()
        XCTAssertGreaterThan(view.contentView.bounds.minY, 0)
        XCTAssertEqual(view.contentView.bounds.maxY, view.documentView?.frame.maxY ?? 0, accuracy: 1)
    }

    @MainActor
    func testTerminalNativeSpecimens() throws {
        guard let output = ProcessInfo.processInfo.environment["LLMINI_TRANSCRIPT_SCREENSHOTS"] else {
            throw XCTSkip("Native specimen output is opt-in")
        }
        for dark in [false, true] {
          for long in [false, true] {
            let prefix = long ? (1...80).map { "Compiling source file \($0)" }.joined(separator: "\n") + "\n" : ""
            let view = VStack(alignment: .leading, spacing: 16) {
                ToolDetailSurface(request: #"{"command":"cd calc && swift build 2>&1 | tail -40"}"#,
                    text: "[exit status 1]\n" + prefix + "Building for debugging…\n[3/5] Compiling Calculator App.swift\n/project/calc/Sources/App.swift:13:34: error: value has no member 'characters'\n13 |     key.characters\n   |         ^~~~~~~~~~",
                    styling: .plain, terminal: true, projectRoot: "/project", duration: 2.4) { EmptyView() }
                ToolDetailSurface(request: #"{"path":"Sources/App.swift","start_line":10,"end_line":14}"#,
                    text: "   10 | struct Calculator: View {\n   11 |     var body: some View {\n   12 |         Text(\"Calculator\")\n   13 |     }\n   14 | }", styling: .numberedLines) { EmptyView() }
            }.padding(24).frame(width: 760).background(LLMiniUI.canvas)
                .environment(\.colorScheme, dark ? .dark : .light)
            let host = NSHostingView(rootView: view)
            host.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            let size = host.fittingSize
            host.frame = NSRect(origin: .zero, size: size)
            host.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            try png.write(to: URL(fileURLWithPath: output).appendingPathComponent("item8-\(long ? "long-" : "")\(dark ? "dark" : "light").png"))
          }
        }
    }

    func testExplicitApprovalEvidenceBelongsToOneCallAndIsConsumedOnce() async {
        let absent = await ToolMutationPresentationContext.withCall(identifier: UUID(), toolName: "write_file") {
            ToolMutationPresentationContext.consumeExplicitApproval(for: "write_file")
        }
        XCTAssertNil(absent, "Automatic access and denial have no explicit approval evidence")
        let values = await ToolMutationPresentationContext.withCall(identifier: UUID(), toolName: "write_file") {
            ToolMutationPresentationContext.recordExplicitApproval()
            let wrongTool = ToolMutationPresentationContext.consumeExplicitApproval(for: "read_file")
            let first = ToolMutationPresentationContext.consumeExplicitApproval(for: "write_file")
            let second = ToolMutationPresentationContext.consumeExplicitApproval(for: "write_file")
            return (wrongTool, first, second)
        }
        XCTAssertNil(values.0)
        XCTAssertEqual(values.1, true)
        XCTAssertNil(values.2)
        XCTAssertNil(ToolMutationPresentationContext.consumeExplicitApproval(for: "write_file"))
    }

    func testNestedToolDispatchDoesNotInheritParentsApprovalEvidence() async {
        let values = await ToolMutationPresentationContext.withCall(identifier: UUID(), toolName: "write_file") {
            ToolMutationPresentationContext.recordExplicitApproval()
            let nested = await ToolMutationPresentationContext.withCall(identifier: UUID(), toolName: "write_file") {
                ToolMutationPresentationContext.consumeExplicitApproval(for: "write_file")
            }
            return (nested, ToolMutationPresentationContext.consumeExplicitApproval(for: "write_file"))
        }
        XCTAssertNil(values.0)
        XCTAssertEqual(values.1, true)
    }

    @MainActor
    func testStoredApprovalEvidenceNeverComesFromSuccessOrHistoricalRows() {
        let legacy = StoredMessage(role: "tool", content: "OK: wrote file")
        legacy.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        XCTAssertNil(legacy.toolApprovalGranted)
        let grantedThenFailed = StoredMessage(role: "tool", content: "Write error")
        grantedThenFailed.toolApprovalGranted = true
        grantedThenFailed.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.failed.rawValue
        XCTAssertEqual(grantedThenFailed.toolApprovalGranted, true)
    }

    func testExitBadgeRequiresExplicitNonzeroTerminalStatus() {
        let tool = TerminalToolbox.toolName
        XCTAssertEqual(ToolRowPresentationPolicy.nonzeroExitCode(toolName: tool,
            output: "[exit status 65]\nfailed"), 65)
        XCTAssertEqual(ToolRowPresentationPolicy.nonzeroExitCode(toolName: tool,
            output: "[exit status 1 · tests 2/3 passed]\nfailed"), 1)
        for output in ["[exit status 0]\ndone", "[exit status -1]\nunknown",
                       "[terminated by signal 15]\nstopped", "Error: failed",
                       "log says [exit status 9]", "[exit status 4 · invented]"] {
            XCTAssertNil(ToolRowPresentationPolicy.nonzeroExitCode(toolName: tool, output: output))
        }
        XCTAssertNil(ToolRowPresentationPolicy.nonzeroExitCode(toolName: "read_file",
            output: "[exit status 1]\nsource text"))
    }

    func testProjectCommandExitBadgeUsesTypedReceiptAndDoesNotInferFromLog() throws {
        let receipt = AgentRuntime.ProjectCommandReceipt(
            commandKind: "swift", action: "build", packageManifestPath: "Package.swift",
            testFilter: nil, configuration: "debug", processExitStatus: 65,
            terminationSignal: nil, executedTests: nil, passedTests: nil,
            workspaceEffect: .unchanged)
        let feedback = ProjectCommandFeedback(outcome: .init(kind: .failed, payload: "",
            error: .providerFailure("fixture"), projectCommandReceipt: receipt,
            processMayHaveStarted: true, projectWorkspaceEffect: .unchanged))
        XCTAssertNotNil(feedback.encodedForStorage())
        XCTAssertEqual(ToolRowPresentationPolicy.nonzeroExitCode(toolName: WorkspaceCommandToolbox.toolName,
            output: "untrusted log claims success", feedback: feedback), 65)
        XCTAssertNil(ToolRowPresentationPolicy.nonzeroExitCode(toolName: WorkspaceCommandToolbox.toolName,
            output: "[exit status 65]"))
    }

    func testFileAndDirectoryChipsKeepOriginalPathAndDoNotGuessCommands() throws {
        let file = try XCTUnwrap(ToolRowPresentationPolicy.path(toolName: "read_file",
            relativePath: nil, target: "/project/Sources/App.swift"))
        XCTAssertEqual(file.label, "App.swift")
        XCTAssertEqual(file.value, "/project/Sources/App.swift")
        XCTAssertFalse(file.isDirectory)
        let folder = try XCTUnwrap(ToolRowPresentationPolicy.path(toolName: "list_files",
            relativePath: nil, target: "Sources/CalcCore", projectRoot: "/project"))
        XCTAssertEqual(folder.label, "Sources/CalcCore")
        XCTAssertEqual(folder.fullPath, "/project/Sources/CalcCore")
        XCTAssertTrue(folder.isDirectory)
        XCTAssertNil(ToolRowPresentationPolicy.path(toolName: TerminalToolbox.toolName,
            relativePath: nil, target: "cat Sources/App.swift"))
        XCTAssertNil(ToolRowPresentationPolicy.path(toolName: "read_skill",
            relativePath: nil, target: "some-skill"))
    }

    func testRequestCaptureIsPrettyBoundedAndExcludesComputerArguments() throws {
        let request = try XCTUnwrap(ToolMutationPresentationContext.requestText(toolName: "read_file",
            arguments: ["path": .string("Sources/App.swift"), "start_line": .int(12)]))
        XCTAssertTrue(request.contains("\n"))
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(request.utf8)) as? [String: Any])
        XCTAssertEqual(object["path"] as? String, "Sources/App.swift")
        XCTAssertEqual(object["start_line"] as? Int, 12)
        XCTAssertNil(ToolMutationPresentationContext.requestText(toolName: "set_value",
            arguments: ["value": .string("private app text")]))
        let long = try XCTUnwrap(ToolMutationPresentationContext.requestText(toolName: "write_file",
            arguments: ["content": .string(String(repeating: "x", count: 100_000))]))
        XCTAssertLessThan(long.utf8.count, 13_000)
        XCTAssertEqual(ToolRowPresentationPolicy.request(saved: request, summary: "legacy"), request)
        XCTAssertEqual(ToolRowPresentationPolicy.request(saved: nil, summary: "Sources/App.swift"), "Sources/App.swift")
    }

    func testCreatedRequiresRecordedCreationDiffAndSuccessfulOutcome() {
        let createdDiff = "--- /dev/null\n+++ App.swift\n@@ -0,0 +1 @@\n+hello"
        let saved = ToolActivityPresentation.make(toolName: "write_file", summary: "App.swift",
            result: "saved", outcomeKind: .succeeded)
        XCTAssertEqual(ToolRowPresentationPolicy.action(saved, diff: createdDiff), "Created")
        XCTAssertEqual(ToolRowPresentationPolicy.action(saved, diff: nil), "Edited")
        let failed = ToolActivityPresentation.make(toolName: "write_file", summary: "App.swift",
            result: "Error: failed", outcomeKind: .failed)
        XCTAssertEqual(ToolRowPresentationPolicy.action(failed, diff: createdDiff), "Edited")
        XCTAssertEqual(ToolRowPresentationPolicy.action(saved, diff: nil,
            toolName: TerminalToolbox.toolName), "Ran")
    }

    func testDiffNumbersFollowOldAndNewHunkPositions() {
        let diff = "--- App.swift\n+++ App.swift\n@@ -8,2 +8,3 @@\n unchanged\n-old\n+new\n+extra"
        let preview = ToolDiffPreviewPolicy.numbered(diff)
        let headerLikeSource = ToolDiffPreviewPolicy.numbered("--- x\n+++ x\n@@ -1 +1 @@\n--- source\n+++ source")
        XCTAssertTrue(headerLikeSource.contains("-    1 | -- source"))
        XCTAssertTrue(headerLikeSource.contains("+    1 | ++ source"))
        XCTAssertFalse(preview.contains("---"))
        XCTAssertFalse(preview.contains("+++"))
        XCTAssertFalse(preview.contains("@@"))
        XCTAssertEqual(TerminalDetailPolicy.arguments(#"{"path":"Sources/App.swift","start_line":10,"end_line":14}"#), "Sources/App.swift · lines 10–14")
        XCTAssertEqual(TerminalDetailPolicy.arguments(#"{"path":"Sources/App.swift","old_string":"old","new_string":"new"}"#), "Sources/App.swift")
        XCTAssertTrue(preview.contains("     8 | unchanged"))
        XCTAssertTrue(preview.contains("-    9 | old"))
        XCTAssertTrue(preview.contains("+    9 | new"))
        XCTAssertTrue(preview.contains("+   10 | extra"))
        XCTAssertLessThan(ToolDiffPreviewPolicy.numbered(String(repeating: diff + "\n", count: 1_000))
            .utf8.count, 13_000)
    }

    func testTerminalResponseHidesModelOnlyTestInstruction() {
        let output = "[exit status 0]\nNo test count above zero (such as \"Executed 3 tests, with 0 failures\" or \"Ran 3 tests … OK\") was found, so this does not count as a passing test run. Run the tests again without cutting off their final summary.\nBuild complete."
        let response = ToolResultDisplay.make(toolName: TerminalToolbox.toolName, content: output, diff: nil)
        XCTAssertEqual(response.text, "[exit status 0]\nBuild complete.")
    }

    func testTerminalResponseRemovesExactAppendedHintsAndKeepsProgramHints() {
        let log = "Hint: this line belongs to the program.\nInvalid manifest\nPackage.swift:3: error: type 'Product' has no member 'app'\nerror: no such module 'XCTest'\nAPI is only available in macOS 14\ncp: build/App: No such file or directory"
        let output = "[exit status 1]\n" + log
            + ProjectCommandDiagnosticHints.swiftCompiler(in: log)
            + ProjectCommandDiagnosticHints.manifest(in: log)
            + ProjectCommandDiagnosticHints.availability(in: log)
            + "\n\nHint: build/App does not exist; a file named App is at .build/debug/App. Build folders such as .build are real even though list_files does not list them, and commands run from the project root."
        XCTAssertEqual(ToolResultDisplay.make(toolName: TerminalToolbox.toolName, content: output, diff: nil).text,
            "[exit status 1]\n" + log)
        let ordinary = "[exit status 1]\nHint: check the program configuration.\nNo test count above zero (such as a program example)."
        XCTAssertEqual(ToolResultDisplay.make(toolName: TerminalToolbox.toolName, content: ordinary, diff: nil).text,
            ordinary)
    }

    func testMutationResponseKeepsDiffAndHidesModelOnlyLayoutAdvice() {
        let output = "OK: wrote 12 bytes to App.swift\nNote: move this file to a Swift target."
        let diff = "--- /dev/null\n+++ App.swift\n@@ -0,0 +1 @@\n+hello"
        let changed = ToolResultDisplay.make(toolName: "write_file", content: output, diff: diff)
        XCTAssertEqual(changed.text, diff)
        XCTAssertEqual(changed.styling, .diff)
        XCTAssertEqual(ToolResultDisplay.make(toolName: "write_file", content: output, diff: nil).text,
            "OK: wrote 12 bytes to App.swift")
        let unchanged = "OK: App.swift already had exactly this content, so nothing changed."
        XCTAssertEqual(ToolResultDisplay.make(toolName: "write_file",
            content: unchanged + " If a command still fails, this file needs a different change.", diff: nil).text,
            unchanged)
    }

    func testCompleteToolDisplayKeepsMiddleForCopyAndOpenedWindow() {
        let middle = "MIDDLE-RETAINED-TOOL-RESULT"
        let body = String(repeating: "head ", count: 2_000) + middle
            + String(repeating: " tail", count: 4_000)
        let read = "[File: source.swift, lines 1-3 of 3]\n" + body + "\n[End of file]"
        let display = ToolResultDisplay.make(toolName: "read_file", content: read, diff: nil)
        XCTAssertTrue(display.text.contains(middle), "Owner actions must preserve retained output")
        XCTAssertTrue(display.text.contains(String(repeating: " tail", count: 4_000)))
        XCTAssertEqual(display.styling, .numberedLines)
        let diff = "--- source.swift\n+++ source.swift\n@@ -1 +1 @@\n-" + body + "\n+replacement"
        let changed = ToolResultDisplay.make(toolName: "edit_file", content: "OK", diff: diff)
        XCTAssertEqual(changed.text, diff, "Copy and the reader need the complete retained diff")
        XCTAssertTrue(ToolResultRenderPolicy.preview(display.text).omittedByteCount > 0,
            "Inline rendering must still have its independent byte bound")
    }
}

final class UserMessageCollapsePolicyTests: XCTestCase {
    func testShortPromptStaysOpen() {
        XCTAssertFalse(UserMessageCollapsePolicy.collapses("Build a calculator."))
        XCTAssertFalse(UserMessageCollapsePolicy.collapses((1...10).map(String.init).joined(separator: "\n")))
    }

    func testLongPromptFolds() {
        XCTAssertTrue(UserMessageCollapsePolicy.collapses((1...11).map(String.init).joined(separator: "\n")))
        XCTAssertTrue(UserMessageCollapsePolicy.collapses(String(repeating: "a", count: 801)))
    }
}

final class Build293UserPromptPresentationTests: XCTestCase {
    func testLongPromptWidthDependsOnOriginalTextAndInlineMarkdownPreservesSource() {
        XCTAssertFalse(UserPromptPresentation.isLong("Build a **calculator**."))
        let raw = "Build a **calculator** with `SwiftUI`.\r\n\n" + String(repeating: "Keep every requirement. ", count: 45)
        let bytes = Data(raw.utf8)
        XCTAssertTrue(UserPromptPresentation.isLong(raw))
        XCTAssertTrue(UserMessageCollapsePolicy.collapses(raw))
        let rendered = UserPromptPresentation.inlineText(raw)
        XCTAssertTrue(String(rendered.characters).contains("Build a calculator with SwiftUI."))
        XCTAssertTrue(rendered.runs.contains { $0.inlinePresentationIntent?.contains(.stronglyEmphasized) == true })
        XCTAssertTrue(rendered.runs.contains { $0.inlinePresentationIntent?.contains(.code) == true })
        XCTAssertEqual(Data(raw.utf8), bytes)
        XCTAssertTrue(UserPromptPresentation.isLong("One\nTwo\nThree\nFour\nFive"))
    }
}

final class Build293Review1PlanFreshnessTests: XCTestCase {
    func testZeroSingularAndPluralFreshnessAreDistinct() {
        XCTAssertEqual(AgentPlanning.freshnessLabel(steps: -1), String(localized: "Updated this step"))
        XCTAssertEqual(AgentPlanning.freshnessLabel(steps: 0), String(localized: "Updated this step"))
        XCTAssertEqual(AgentPlanning.freshnessLabel(steps: 1), "Updated 1 step ago")
        XCTAssertEqual(AgentPlanning.freshnessLabel(steps: 2), "Updated 2 steps ago")
        XCTAssertEqual(AgentPlanning.freshnessLabel(steps: 11), "Updated 11 steps ago")
    }
}

final class Q10AgentTimelineTests: XCTestCase {
    private func workspace() throws -> URL {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/q10/fixtures/\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    @MainActor
    func testNewRequestRetiresPausedRecoveryAndKeepsHistoricalWriteResult() throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let thread = ChatThread(title: "Paused hello")
        thread.projectPath = root.path
        let start = Date().addingTimeInterval(-20)
        let record = AgentRunRecord(kind: "agent", goal: "Create hello.txt", status: .pausedByUser, thread: thread)
        record.createdAt = start
        var state = AgentRuntime.AgentState(id: record.id, task: record.goal)
        state.workspaceRootPathStorage = root.path
        let call = AgentRuntime.ToolCall(name: "write_file", arguments: ["path": .string("hello.txt"), "content": .string("Hello")])
        let result = AgentRuntime.ToolResult(callID: call.id, toolName: call.name,
            content: "OK: wrote 5 bytes to hello.txt", error: nil,
            startedAt: start, finishedAt: start.addingTimeInterval(2), attempt: 1, wasTruncated: false)
        state.contextState.exchanges = [.init(call: call, result: result)]
        record.runtimeState = state
        record.updatedAt = start.addingTimeInterval(5)
        thread.runRecords = [record]
        let user = StoredMessage(role: "user", content: record.goal, timestamp: start.addingTimeInterval(0.1))
        let pass = StoredMessage(role: "assistant", content: "<think>Write hello</think>Done\n\n_(incomplete — task paused)_",
            timestamp: start.addingTimeInterval(1))
        let tool = StoredMessage(role: "tool", content: result.content, timestamp: start.addingTimeInterval(2))
        tool.toolName = call.name; tool.toolCallIdentifier = call.id.uuidString.lowercased()
        tool.toolTaskIdentifier = record.id.uuidString.lowercased()
        let next = StoredMessage(role: "user", content: "Write Fibonacci numbers to fib.txt", timestamp: start.addingTimeInterval(10))
        for message in [user, pass, tool] { message.thread = thread }
        thread.messages = [user, pass, tool]
        let controller = ChatController()
        XCTAssertTrue(controller.resumableRun(for: thread) === record)
        next.thread = thread; thread.messages.append(next)
        XCTAssertNil(controller.resumableRun(for: thread), "A new request retires Resume of the old paused task")
        let history = try controller.rehydrationHistory(thread: thread, excludingUserMessage: next, excluding: nil, limit: 100, includingCanonicalAgentTools: true)
        let text = history.messages.map(\.content).joined(separator: "\n")
        XCTAssertTrue(text.contains("The user paused this earlier task and then sent a new request."), text)
        XCTAssertFalse(text.contains("incomplete — task paused"), text)
        XCTAssertTrue(text.contains(result.content), "Successful writes must remain visible to the next model pass")
        XCTAssertTrue(history.ggufMessages.contains { $0.role == "tool" && $0.content.contains(result.content) })
        XCTAssertEqual(pass.content, "<think>Write hello</think>Done\n\n_(incomplete — task paused)_", "History projection must not rewrite saved chats")
        let newer = AgentRunRecord(kind: "agent", goal: next.content, status: .running, thread: thread)
        newer.createdAt = next.timestamp.addingTimeInterval(1)
        newer.runtimeState = AgentRuntime.AgentState(id: newer.id, task: newer.goal)
        thread.runRecords.append(newer)
        XCTAssertNil(controller.resumableRun(for: thread))
        XCTAssertEqual(newer.runtimeState?.tasks.count, 0)
        XCTAssertEqual(record.status, .pausedByUser)
    }

    @MainActor
    func testInitiatingMessageAndPrePauseSteeringKeepResumeAvailable() {
        let thread = ChatThread(title: "Pause ownership")
        let start = Date().addingTimeInterval(-20)
        let record = AgentRunRecord(kind: "agent", goal: "Original request", status: .pausedByUser, thread: thread)
        record.createdAt = start
        record.runtimeState = AgentRuntime.AgentState(id: record.id, task: record.goal)
        let original = StoredMessage(role: "user", content: record.goal, timestamp: start.addingTimeInterval(0.1))
        let steering = StoredMessage(role: "user", content: "Use a plain text file", timestamp: start.addingTimeInterval(2))
        thread.messages = [original, steering]; thread.runRecords = [record]
        record.updatedAt = start.addingTimeInterval(5)
        let controller = ChatController()
        XCTAssertTrue(controller.resumableRun(for: thread) === record)
        // Legacy Council fixtures may save their originating turn after Pause.
        thread.messages = [original]; record.updatedAt = start
        XCTAssertTrue(controller.resumableRun(for: thread) === record)
    }

    func testFinishedReasoningKeepsItsOwnStatusAfterLaterRunStops() {
        for status: AgentRunStatus in [.pausedByUser, .pausedResumable, .pausedForContext, .failed, .cancelled, .interruptedByShutdown] {
            XCTAssertEqual(AgentUXPresentationPolicy.thinkingPhase(isFinished: true, isLive: false,
                runStatus: status, content: "<think>Finished</think>"), .reasoned)
        }
        XCTAssertEqual(AgentUXPresentationPolicy.thinkingPhase(isFinished: false, isLive: false,
            runStatus: .pausedByUser, content: "<think>Unfinished"), .paused)
    }

    @MainActor
    private func nativeText<V: View>(_ view: V, width: CGFloat, name: String) throws -> String {
        let host = NSHostingView(rootView: view.environment(\.colorScheme, .light))
        host.appearance = NSAppearance(named: .aqua)
        host.setFrameSize(NSSize(width: width, height: 300))
        host.layoutSubtreeIfNeeded()
        host.setFrameSize(NSSize(width: width, height: max(30, ceil(host.fittingSize.height))))
        host.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        let output = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/q10/ui")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        try png.write(to: output.appendingPathComponent(name + ".png"))
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["en-US"]
        try VNImageRequestHandler(data: png).perform([request])
        return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ")
    }

    @MainActor
    func testCreatedFileChipRemainsReadableInCompactAndWideTranscript() throws {
        for granted in [false, true] {
            for width: CGFloat in [360, 640] {
                let tool = StoredMessage(role: "tool", content: "OK: wrote 5 bytes to hello.txt")
                tool.toolName = "write_file"; tool.toolSummary = "hello.txt"; tool.toolRelativePath = "hello.txt"
                tool.toolDiffText = "--- /dev/null\n+++ hello.txt\n@@ -0,0 +1 @@\n+Hello"
                tool.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
                tool.toolApprovalGranted = granted ? true : nil
                let text = try nativeText(MessageView(message: tool).padding(12).background(LLMiniUI.surfaceBase),
                    width: width, name: "created-\(Int(width))-\(granted)")
                XCTAssertTrue(text.contains("Created"), text)
                XCTAssertGreaterThanOrEqual(text.components(separatedBy: "hello.txt").count - 1, granted ? 2 : 1, text)
            }
        }
    }

    func testXMLFormattingNewlineMatchesExecutedFileAndJSONCDATAStayLiteral() throws {
        let body = "2 3 5 7\n11 13 17"
        let source = "<tool_call><function=write_file><parameter=path>primes.txt</parameter><parameter=content>\n" + body + "</parameter></function></tool_call>"
        let call = try XCTUnwrap(FunctionXMLToolCallPolicy.extract(from: source).calls.first)
        let lexer = StreamedFileTargetLexer()
        for byte in source.prefix(upTo: try XCTUnwrap(source.range(of: "</parameter></function>")).lowerBound).utf8 {
            lexer.consume(String(decoding: [byte], as: UTF8.self))
        }
        XCTAssertEqual(lexer.makePreview().document.text, call.function.arguments["content"]?.asString())
        XCTAssertEqual(lexer.makePreview().document.text, body)
        for literal in [
            #"<tool_call>{"name":"write_file","arguments":{"path":"primes.txt","content":"\n2 3""#,
            "<tool_call><function=write_file><parameter=content><![CDATA[\n2 3]]>"
        ] {
            let lexer = StreamedFileTargetLexer(); lexer.consume(literal)
            XCTAssertEqual(lexer.makePreview().document.text, "\n2 3")
        }
    }

    @MainActor
    func testFileApprovalUsesRealLineBreaksAndKeepsLiteralBackslashNVisible() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        var detail = ""
        var sheet: FileChangeApprovalDetail?
        let toolbox = AgentToolbox(root: root, projectMemoryEnabled: false,
            requestApproval: { _, value in
                detail = value
                sheet = FileApprovalScope.current?.fullDetail?()
                return false
            }, onEvent: { _, _, _, _ in })
        _ = try await toolbox.dispatch(name: "write_file", arguments: ["path": .string("primes.txt"),
            "content": .string("2 3\n5 7\nLiteral \\n\u{001B}")])
        // N22 (F13): an approval shows the text as it is. The real line breaks
        // are line breaks; the literal backslash-n stays the two characters \
        // and n (not doubled, not a break); only the control character is
        // spelled out. The sheet's whole text and the preview agree.
        let shown = "2 3\n5 7\nLiteral \\n\\u{001B}"
        XCTAssertEqual(detail, shown)
        XCTAssertEqual(sheet?.text, shown)
        XCTAssertEqual(sheet?.styling, .plain)
        XCTAssertEqual(shown.split(separator: "\n").count, 3, "Two real line breaks, and the literal one is not a third")
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("primes.txt").path))
    }

    @MainActor
    func testCommittedAgentWriteRefreshesOpenFileTreeWithoutManualRefresh() async throws {
        let root = try workspace()
        defer { try? FileManager.default.removeItem(at: root) }
        _ = try await WorkspaceGitRepositories.initialize(policy: WorkspacePathPolicy(rootURL: root), approved: true)
        let container = try TemporaryChatStore.makeContainer()
        let context = ModelContext(container)
        let thread = ChatThread(title: "Write refresh"); thread.projectPath = root.path
        context.insert(thread); try context.save()
        let model = WorkspaceInspectorModel(rootURL: root, threadKey: thread.id.uuidString)
        model.start()
        defer { model.close() }
        for _ in 0..<200 where model.pages[""] == nil { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(model.pages[""]?.entries.count, 0)
        let controller = ChatController()
        let toolbox = AgentToolbox(root: root, projectMemoryEnabled: false, requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in }, onFileCheckpoint: controller.makeFileCheckpointSink(
                runID: ._forTesting(), thread: thread))
        let result = try await toolbox.dispatch(name: "write_file", arguments: ["path": .string("fib.txt"), "content": .string("1 1 2 3 5")])
        XCTAssertTrue(result.contains("OK: wrote"), result)
        for _ in 0..<200 where model.pages[""]?.entries.contains(where: { $0.relativePath == "fib.txt" }) != true {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertTrue(model.pages[""]?.entries.contains(where: { $0.relativePath == "fib.txt" }) == true)
        for _ in 0..<400 where model.gitIsLoading { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertNil(model.gitError)
        XCTAssertTrue(model.gitStatus?.changes.contains { $0.path == "fib.txt" } == true)
        withExtendedLifetime(container) {}
    }

    @MainActor
    func testUnavailableModelHasNoCapabilityBadgeAndAvailableModelKeepsIt() throws {
        for incomplete in [true, false] {
            let inspection = ModelPackageInspection(canonicalURL: URL(fileURLWithPath: "/fixture/model"),
                format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                capabilities: .unknown, weightLayout: .single("model.safetensors"), sizeBytes: 1,
                incompatibilities: incomplete ? [.incompleteDownload] : [],
                preOpensThinking: false, directEntryCount: 1, isModelPackage: true)
            let model = DiscoveredModel(name: "Fixture", inspection: inspection)
            let text = try nativeText(ModelUsageSummary(model: model).padding(12).background(LLMiniUI.surfaceBase),
                width: 420, name: "capability-\(incomplete)")
            if incomplete { XCTAssertFalse(text.contains("Chat only"), text); XCTAssertFalse(text.contains("Agent"), text) }
            else { XCTAssertTrue(text.contains("Chat only") || text.contains("Agent"), text) }
        }
    }
}
