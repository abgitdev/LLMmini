import Foundation
import Darwin
import XCTest
@testable import LLMini

/// A change to a project's code is finished only after the project was built or
/// tested at the changed revision.
final class CodeChangeVerificationTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    private var workspace: URL!

    override func setUpWithError() throws {
        workspace = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-CodeChange-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: workspace)
    }

    private var policy: WorkspacePathPolicy { WorkspacePathPolicy(rootURL: workspace) }

    private func write(_ relativePath: String, _ contents: String = "") throws {
        let url = workspace.appendingPathComponent(relativePath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try contents.write(to: url, atomically: true, encoding: .utf8)
    }

    private func manifest(withProjectCommands: Bool) throws -> AgentRuntime.ToolCapabilityManifest {
        var definitions = [AgentRuntime.ToolDefinition(name: "read_file", description: "Read", permission: .readOnly)]
        if withProjectCommands {
            definitions.append(AgentRuntime.ToolDefinition(
                name: WorkspaceCommandToolbox.toolName, description: "Run", permission: .processExecution
            ))
        }
        return try .init(
            registeredDefinitions: definitions, modelVisibleSchemaJSON: "[]",
            modelVisibleToolNames: definitions.map(\.name), permissionProfile: [.readOnly, .processExecution],
            modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm, toolCalling: .declared),
            workspaceRoot: nil, computerTarget: nil, mcpServers: [], projectMemoryEnabled: false
        )
    }

    private func change(_ path: String, from old: String = "old", to new: String = "new") -> MutationReceipt {
        MutationReceipt(callID: UUID(), relativePath: path, previousContents: Data(old.utf8), resultingContents: Data(new.utf8))
    }

    // MARK: Detection

    func testSwiftPackagesAreBuildableAndNotesAreNot() throws {
        XCTAssertFalse(VerifiableProjectDetector.detect(policy: policy))
        try write("notes/plan.md", "# Plan")
        try write("scripts/tidy.py", "print('tidy')")
        XCTAssertFalse(VerifiableProjectDetector.detect(policy: policy), "Notes and a Python script are not a buildable project")
        try write("Tools/Counter/Package.swift", "// swift-tools-version: 5.9")
        XCTAssertTrue(VerifiableProjectDetector.detect(policy: policy))
    }

    func testXcodeProjectIsBuildable() throws {
        try write("Minesweeper.xcodeproj/project.pbxproj", "// !$*UTF8*$!")
        XCTAssertTrue(VerifiableProjectDetector.detect(policy: policy))
    }

    func testNestedManifestBeyondOldDepthLimitIsDetected() throws {
        try write("a/b/c/d/e/f/g/h/Package.swift", "// swift-tools-version: 5.9")
        XCTAssertEqual(VerifiableProjectDetector.assessment(policy: policy), .detected)
    }

    func testDepthAndEntryLimitsRemainUnknownRatherThanNotAProject() throws {
        let deepPath = (0...VerifiableProjectDetector.maximumDepth).map { "d\($0)" }.joined(separator: "/")
        try write(deepPath + "/Package.swift", "// swift-tools-version: 5.9")
        XCTAssertEqual(VerifiableProjectDetector.assessment(policy: policy), .incomplete)
        try FileManager.default.removeItem(at: workspace.appendingPathComponent("d0"))
        for index in 0...VerifiableProjectDetector.maximumEntries {
            try write("notes-\(index).txt", "note")
        }
        XCTAssertEqual(VerifiableProjectDetector.assessment(policy: policy), .incomplete)
    }

    func testFailedWorkspaceInspectionIsUnknown() throws {
        try FileManager.default.removeItem(at: workspace)
        XCTAssertEqual(VerifiableProjectDetector.assessment(policy: policy), .incomplete)
    }

    func testLocalizationAndPackagedResourcesAreBuildInputsButOrdinaryNotesAreNot() {
        for path in ["Localizable.xcstrings", "en.lproj/Localizable.strings", "en.lproj/Localizable.stringsdict",
                     "Assets.xcassets/Icon.imageset/Contents.json", "Assets.xcassets/Icon.imageset/image.png",
                     "Sources/App/Resources/seeds.dat", "Core.xcdatamodeld/Model.xcdatamodel/contents",
                     "App/PrivacyInfo.xcprivacy", "Scenes/Main.storyboard"] {
            XCTAssertTrue(CodeChangeVerificationPolicy.isBuildInput(path), path)
        }
        for path in ["README.md", "notes/plan.txt", "docs/BUILD259_TRUTHFUL_COMPLETION.md"] {
            XCTAssertFalse(CodeChangeVerificationPolicy.isBuildInput(path), path)
        }
    }

    func testChangedStringCatalogCannotUseOldBuildEvidence() throws {
        var state = AgentRuntime.AgentState(task: "Correct the button translation")
        state.toolCapabilityManifestStorage = try manifest(withProjectCommands: true)
        state.verifiableProjectWorkspaceStorage = true
        state.mutationReceipts = [change("Localizable.xcstrings", from: "{}", to: "not valid JSON")]
        XCTAssertTrue(CodeChangeVerificationPolicy.requiresVerification(state, required: [], verified: []))
        XCTAssertFalse(CodeChangeVerificationPolicy.requiresVerification(state, required: [], verified: [.build]))
    }



    // MARK: Completion

    func testChangedCodeNeedsABuildOrTestOfTheCurrentFiles() throws {
        var state = AgentRuntime.AgentState(task: "Поменяй цвет кнопки на синий")
        state.toolCapabilityManifestStorage = try manifest(withProjectCommands: true)
        state.verifiableProjectWorkspaceStorage = true
        XCTAssertFalse(CodeChangeVerificationPolicy.requiresVerification(state, required: [], verified: []),
                       "Reading a project is not changing it")

        state.mutationReceipts = [change("Sources/App/ContentView.swift")]
        XCTAssertTrue(CodeChangeVerificationPolicy.requiresVerification(state, required: [], verified: []))
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.assess(text: "Готово", state: state, includeActionClaims: false)
            .remainingWork.contains(CodeChangeVerificationPolicy.remainingWork))
        XCTAssertFalse(CodeChangeVerificationPolicy.requiresVerification(state, required: [], verified: [.build]))
        XCTAssertFalse(CodeChangeVerificationPolicy.requiresVerification(state, required: [], verified: [.test]))
        XCTAssertFalse(CodeChangeVerificationPolicy.requiresVerification(state, required: [.test], verified: []),
                       "A requested test already names this work in its own words")
    }

    func testRuleAppliesOnlyToBuildInputsOfBuildableProjectsWithCommands() throws {
        var state = AgentRuntime.AgentState(task: "Update the docs")
        state.toolCapabilityManifestStorage = try manifest(withProjectCommands: true)
        state.verifiableProjectWorkspaceStorage = true
        state.mutationReceipts = [change("README.md")]
        XCTAssertFalse(CodeChangeVerificationPolicy.requiresVerification(state, required: [], verified: []),
                       "Documentation needs no build")
        state.mutationReceipts = [change("Sources/App/main.swift", from: "same", to: "same")]
        XCTAssertFalse(CodeChangeVerificationPolicy.requiresVerification(state, required: [], verified: []),
                       "A write that changed nothing needs no build")

        state.mutationReceipts = [change("Sources/App/main.swift")]
        state.verifiableProjectWorkspaceStorage = false
        XCTAssertFalse(CodeChangeVerificationPolicy.requiresVerification(state, required: [], verified: []))
        state.verifiableProjectWorkspaceStorage = nil
        XCTAssertFalse(CodeChangeVerificationPolicy.requiresVerification(state, required: [], verified: []))
        state.verifiableProjectWorkspaceStorage = true
        state.toolCapabilityManifestStorage = try manifest(withProjectCommands: false)
        XCTAssertFalse(CodeChangeVerificationPolicy.requiresVerification(state, required: [], verified: []),
                       "Runs frozen without run_project_command are never held to it")
    }

    func testAnUnbuiltChangeEndsAsUnverifiedCompletion() {
        XCTAssertEqual(ToolExecutionError.terminal([CodeChangeVerificationPolicy.remainingWork]), .unverifiedCompletion)
    }

    @MainActor
    func testSuccessfulWriteAndEditAppendSyntaxHintWithoutAnotherApproval() async throws {
        let runner = SyntaxRunnerFixture()
        let service = SwiftSyntaxCheckService(run: { request in await runner.run(request) })
        var events: [String] = []
        var approvals = 0
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in approvals += 1; return true }, onEvent: { _, _, text, _ in
            events.append(text)
        }, syntaxCheck: service)
        let written = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("Calculator.swift"),
            "content": .string("private func handleOperator(_ operator: CalcKey) {\n"),
        ])
        let edited = try await toolbox.dispatch(name: "edit_file", arguments: [
            "path": .string("Calculator.swift"),
            "old_string": .string("private func"), "new_string": .string("public func"),
        ])
        let replaced = try await toolbox.dispatch(name: "replace_file_lines", arguments: [
            "path": .string("Calculator.swift"), "start_line": .int(1), "end_line": .int(1),
            "expected_first_line": .string("public func handleOperator(_ operator: CalcKey) {"),
            "new_text": .string("func handleOperator(_ operator: CalcKey) {"),
        ])
        for observation in [written, edited] {
            XCTAssertTrue(observation.hasPrefix("OK:"), observation)
            XCTAssertTrue(observation.contains("Syntax check failed (the file was saved): Calculator.swift:83:40:"), observation)
            XCTAssertFalse(observation.contains(workspace.path), observation)
            let hint = try XCTUnwrap(observation.components(separatedBy: "\nSyntax check failed").last)
            XCTAssertLessThanOrEqual(("Syntax check failed" + hint).count, 1_500)
        }
        XCTAssertTrue(replaced.hasPrefix("OK:"), replaced)
        XCTAssertFalse(replaced.contains("Syntax check failed"), replaced)
        XCTAssertEqual(events.filter { $0.contains("Syntax check failed") }.count, 2)
        let requests = await runner.requests
        XCTAssertEqual(requests.count, 2)
        XCTAssertEqual(approvals, 3, "Only the three file operations ask for approval")
        XCTAssertEqual(requests[0].arguments, ["-frontend", "-parse", "-"])
        XCTAssertLessThanOrEqual(requests[0].timeoutSeconds, 10)
    }

    @MainActor
    func testWriteAndEditSyntaxFeedbackShowsSavedKeyPathLineAndCaret() async throws {
        let line = #"    ForEach(values, id: \\._self) { value in"#
        let source = "struct Calculator {\n" + line + "\n}\n"
        let errorIndex = try XCTUnwrap(line.utf8.firstIndex(of: 92))
        let column = line.utf8.distance(from: line.utf8.startIndex, to: errorIndex) + 1
        let service = SwiftSyntaxCheckService(run: { request in
            "\(request.relativePath):2:\(column): error: expected expression path in Swift key path"
        }, swiftCompiler: URL(fileURLWithPath: "/fixture/swiftc"), pythonInterpreter: nil)
        var approvals = 0
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in approvals += 1; return true },
            onEvent: { _, _, _, _ in }, syntaxCheck: service)
        let written = try await toolbox.dispatch(name: "write_file", arguments: ["path": .string("Calculator.swift"), "content": .string(source)])
        let edited = try await toolbox.dispatch(name: "edit_file", arguments: ["path": .string("Calculator.swift"),
            "old_string": .string("struct Calculator"), "new_string": .string("struct CalculatorView")])
        for result in [written, edited] {
            XCTAssertTrue(result.hasPrefix("OK:"))
            XCTAssertTrue(result.contains("2 | " + line), result)
            XCTAssertTrue(result.contains("  | " + String(repeating: " ", count: column - 1) + "^"), result)
            XCTAssertFalse(result.contains(workspace.path))
        }
        XCTAssertEqual(approvals, 2)
        XCTAssertTrue(try String(contentsOf: workspace.appendingPathComponent("Calculator.swift"), encoding: .utf8).contains(line))
    }

    func testSyntaxExcerptsBoundDiagnosticsBytesAndWindowAroundUnicodeFarRightError() async throws {
        let line = "\t" + String(repeating: "é", count: 350) + "BAD" + String(repeating: "z", count: 350)
        try write("Wide.swift", "before\n" + line + "\nafter\n")
        let column = 1 + 700 + 1 // one tab byte, then 350 two-byte scalars
        let service = SwiftSyntaxCheckService(run: { request in
            (1...8).map { "\(request.relativePath):2:\(column): error: diagnostic \($0)" }.joined(separator: "\n")
        }, swiftCompiler: URL(fileURLWithPath: "/fixture/swiftc"), pythonInterpreter: nil)
        let hint = await service.observation(path: "Wide.swift", policy: policy)
        XCTAssertEqual(hint.components(separatedBy: "Wide.swift:2:").count - 1, 5, hint)
        let lines = hint.components(separatedBy: "\n")
        let excerpts = lines.filter { $0.range(of: #"^[0-9]+ \| "#, options: .regularExpression) != nil }
        XCTAssertEqual(excerpts.count, 15)
        XCTAssertTrue(excerpts.allSatisfy { $0.utf8.count <= 300 })
        XCTAssertFalse(hint.contains("\u{FFFD}"))
        XCTAssertEqual(lines.filter { $0.contains("^") }.count, 5)
        for index in lines.indices where lines[index].hasPrefix("2 | ") {
            XCTAssertTrue(lines[index].contains("BAD"), lines[index])
            let caret = try XCTUnwrap(lines[index + 1].firstIndex(of: "^"))
            let marker = try XCTUnwrap(lines[index].range(of: "BAD"))
            XCTAssertEqual(lines[index + 1].distance(from: lines[index + 1].startIndex, to: caret),
                lines[index].distance(from: lines[index].startIndex, to: marker.lowerBound))
        }
        try write("bad.py", "é BAD\n")
        let python = SwiftSyntaxCheckService(run: { request in "\(request.relativePath):1:3: error: invalid syntax" },
            swiftCompiler: nil, pythonInterpreter: URL(fileURLWithPath: "/fixture/python"))
        let pythonHint = await python.observation(path: "bad.py", policy: policy)
        XCTAssertTrue(pythonHint.contains("1 | é BAD\n  |   ^"), pythonHint)
        try write("Tab.swift", "\té BAD\n")
        let tabbed = SwiftSyntaxCheckService(run: { request in "\(request.relativePath):1:5: error: unexpected token" },
            swiftCompiler: URL(fileURLWithPath: "/fixture/swiftc"), pythonInterpreter: nil)
        let tabbedHint = await tabbed.observation(path: "Tab.swift", policy: policy)
        XCTAssertTrue(tabbedHint.contains("1 |     é BAD\n  |       ^"), tabbedHint)
        try write("EOF.swift", "{\n")
        let eof = SwiftSyntaxCheckService(run: { request in "\(request.relativePath):2:1: error: expected close" },
            swiftCompiler: URL(fileURLWithPath: "/fixture/swiftc"), pythonInterpreter: nil)
        let eofHint = await eof.observation(path: "EOF.swift", policy: policy)
        XCTAssertTrue(eofHint.contains("2 | \n  | ^"), eofHint)
    }

    func testSyntaxExcerptsHandleCarriageReturnsAndBoundEndOfLineCaret() async throws {
        for ending in ["\r", "\r\n"] {
            try write("Lines.swift", ["before", "BAD", "after"].joined(separator: ending))
            let service = SwiftSyntaxCheckService(run: { request in "\(request.relativePath):2:1: error: unexpected token" },
                swiftCompiler: URL(fileURLWithPath: "/fixture/swiftc"), pythonInterpreter: nil)
            let hint = await service.observation(path: "Lines.swift", policy: policy)
            XCTAssertTrue(hint.contains("2 | BAD\n  | ^"), hint)
        }
        try write("End.swift", String(repeating: "x", count: 296))
        let service = SwiftSyntaxCheckService(run: { request in "\(request.relativePath):1:297: error: expected end" },
            swiftCompiler: URL(fileURLWithPath: "/fixture/swiftc"), pythonInterpreter: nil)
        let hint = await service.observation(path: "End.swift", policy: policy)
        let excerpt = Array(hint.components(separatedBy: "\n").suffix(2))
        XCTAssertEqual(excerpt.count, 2)
        XCTAssertTrue(excerpt.allSatisfy { $0.utf8.count <= 300 }, hint)
        XCTAssertTrue(excerpt[0].hasSuffix("x"))
        XCTAssertTrue(excerpt[1].hasSuffix("^"))
    }

    func testSyntaxHintIsDiscardedWhenCheckedSnapshotChangesDuringParse() async throws {
        for atomic in [false, true] {
            try write("Raced.swift", "let old = )\n")
            let destination = workspace.appendingPathComponent("Raced.swift")
            let service = SwiftSyntaxCheckService(run: { request in
                try await Task.sleep(for: .milliseconds(10))
                try "let new = 1\n".write(to: destination, atomically: atomic, encoding: .utf8)
                return "\(request.relativePath):1:11: error: stale parse error"
            }, swiftCompiler: URL(fileURLWithPath: "/fixture/swiftc"), pythonInterpreter: nil)
            let result = await service.observation(path: "Raced.swift", policy: policy)
            XCTAssertEqual(result, "", "Never show excerpts or errors for a different file snapshot")
        }
    }

    func testBuild293OrdinaryFileWritesDoNotEnableSyntaxChecks() async throws {
        for (index, toolbox) in [
            AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }),
            AgentToolbox(policy: policy, projectMemoryEnabled: true, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }),
        ].enumerated() {
            let result = try await toolbox.dispatch(name: "write_file", arguments: [
                "path": .string("ordinary-invalid-\(index).json"), "content": .string("{ broken"),
            ])
            XCTAssertTrue(result.hasPrefix("OK:"), result)
            XCTAssertFalse(result.contains("Syntax check"), "Ordinary file writes must preserve the owner's disabled post-write checking: \(result)")
        }
    }

    func testExplicitSyntaxChecksSkipNonSourceAndDeclinedWrites() async throws {
        let ordinary = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, syntaxCheck: .init())
        let result = try await ordinary.dispatch(name: "write_file", arguments: [
            "path": .string("bad.json"), "content": .string("{ broken"),
        ])
        XCTAssertTrue(result.hasPrefix("OK: wrote 8 bytes to bad.json"), result)
        XCTAssertTrue(result.contains("Syntax check failed (the file was saved): bad.json:"), result)
        let runner = SyntaxRunnerFixture()
        let service = SwiftSyntaxCheckService(run: { request in await runner.run(request) })
        let enabled = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, syntaxCheck: service)
        _ = try await enabled.dispatch(name: "write_file", arguments: ["path": .string("README.md"), "content": .string("text")])
        let denied = AgentToolbox(root: workspace, requestApproval: { _, _ in false }, onEvent: { _, _, _, _ in }, syntaxCheck: service)
        _ = try await denied.dispatch(name: "write_file", arguments: ["path": .string("Denied.swift"), "content": .string("text")])
        let requests = await runner.requests
        XCTAssertTrue(requests.isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: workspace.appendingPathComponent("Denied.swift").path))
    }

    func testSwiftParseReportsDanglingBraceAndUnclosedSwitchAfterSaving() async throws {
        guard await SwiftSyntaxCheckService().executable(for: .swift) != nil else { throw XCTSkip("Real Swift compiler unavailable") }
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, syntaxCheck: .init())
        for (name, source) in [
            ("Dangling.swift", "}\n"),
            ("Switch.swift", "func f(_ value: Int) {\n    switch value {\n    case 0: print(value)\n"),
        ] {
            let result = try await toolbox.typedDispatch(name: "write_file", arguments: ["path": .string(name), "content": .string(source)])
            XCTAssertEqual(result.kind, .succeeded)
            XCTAssertTrue(result.payload.contains("Syntax check failed (the file was saved): " + name + ":"), result.payload)
            XCTAssertEqual(try String(contentsOf: workspace.appendingPathComponent(name), encoding: .utf8), source)
        }
    }

    func testBadPythonUsesIsolatedParseWithoutExecutingOrWritingBytecode() async throws {
        let service = SwiftSyntaxCheckService()
        guard await service.executable(for: .python) != nil else { throw XCTSkip("Real Python interpreter unavailable") }
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, syntaxCheck: .init())
        let bad = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("bad.py"), "content": .string("def broken(:\n    pass\n"),
        ])
        XCTAssertTrue(bad.contains("Syntax check failed (the file was saved): bad.py:1:"), bad)
        let clean = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("clean.py"), "content": .string("from pathlib import Path\nPath('executed').write_text('no')\n"),
        ])
        XCTAssertFalse(clean.contains("Syntax check"), clean)
        XCTAssertFalse(FileManager.default.fileExists(atPath: workspace.appendingPathComponent("executed").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: workspace.appendingPathComponent("__pycache__").path))
    }

    func testCleanSourcesAddNothingAndMissingToolsAreSilent() async throws {
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, syntaxCheck: .init())
        for (name, source) in [("Clean.swift", "let value = 1\n"), ("clean.json", "{\"value\": 1}\n")] {
            let result = try await toolbox.dispatch(name: "write_file", arguments: ["path": .string(name), "content": .string(source)])
            XCTAssertEqual(result, "OK: wrote \(source.utf8.count) bytes to \(name)")
        }
        let unavailable = SwiftSyntaxCheckService(run: { _ in XCTFail("Missing tools must not run"); return "" },
            swiftCompiler: nil, pythonInterpreter: nil)
        let skipped = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, syntaxCheck: unavailable)
        for (name, source) in [("Missing.swift", "}"), ("missing.py", "def broken(:")] {
            let result = try await skipped.dispatch(name: "write_file", arguments: ["path": .string(name), "content": .string(source)])
            XCTAssertEqual(result, "OK: wrote \(source.utf8.count) bytes to \(name)")
        }
    }

    @MainActor
    func testSyntaxToolsResolveLazilyOffMainAndCacheAcrossLanguages() async throws {
        let resolver = SyntaxResolverFixture()
        let runner = SyntaxRunnerFixture()
        let service = SwiftSyntaxCheckService(run: { request in await runner.run(request) },
            resolveExecutables: { await resolver.resolve(onMainThread: Thread.isMainThread) })
        XCTAssertTrue(Thread.isMainThread)
        let initialCalls = await resolver.calls
        XCTAssertEqual(initialCalls, 0, "Initializing the service must not discover or launch a process")
        try write("bad.json", "{ broken")
        let json = await service.observation(path: "bad.json", policy: policy)
        XCTAssertTrue(json.contains("Syntax check failed"))
        let afterJSON = await resolver.calls
        XCTAssertEqual(afterJSON, 0, "In-process JSON parsing needs no developer tool lookup")
        try write("bad.swift", "}")
        try write("bad.py", "def broken(:")
        _ = await service.observation(path: "bad.swift", policy: policy)
        _ = await service.observation(path: "bad.py", policy: policy)
        _ = await service.observation(path: "bad.swift", policy: policy)
        let calls = await resolver.calls
        let onMain = await resolver.mainThreadCalls
        let requests = await runner.requests
        XCTAssertEqual(calls, 1, "The first real source observation resolves both tools once")
        XCTAssertEqual(onMain, 0, "Resolver work must run outside MainActor")
        XCTAssertEqual(requests.map(\.language), [.swift, .python, .swift])
    }

    func testCancelledFirstHintDoesNotCancelOrPoisonCachedToolResolution() async throws {
        try write("bad.swift", "}")
        let resolver = SyntaxResolverFixture(delay: .milliseconds(100))
        let runner = SyntaxRunnerFixture()
        let service = SwiftSyntaxCheckService(run: { request in await runner.run(request) },
            resolveExecutables: { await resolver.resolve(onMainThread: Thread.isMainThread) })
        let policy = self.policy
        let first = Task { await service.observation(path: "bad.swift", policy: policy) }
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while await resolver.calls == 0, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        first.cancel()
        let cancelled = await first.value
        XCTAssertEqual(cancelled, "")
        let next = await service.observation(path: "bad.swift", policy: policy)
        XCTAssertTrue(next.contains("Syntax check failed"))
        let calls = await resolver.calls
        let cancelledResolutions = await resolver.cancelledResolutions
        let requests = await runner.requests
        XCTAssertEqual(calls, 1)
        XCTAssertEqual(cancelledResolutions, 0)
        XCTAssertEqual(requests.count, 1, "The cancelled hint must not launch the parser")
    }

    func testParseTimeoutKillsAndJoinsAnUnresponsiveDirectProcess() async throws {
        // Launching a signed test host's child can take over half a second.
        // Leave startup time while retaining the original two-second bound.
        let fixture = try sleepingParseFixture(timeout: 1.5)
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let started = ContinuousClock.now
        let service = SwiftSyntaxCheckService()
        let task = Task { try await service.run(fixture.request) }
        defer { task.cancel() }
        let launchDeadline = started.advanced(by: .seconds(1))
        var launchedPID: pid_t?
        while ContinuousClock.now < launchDeadline {
            if let text = try? String(contentsOf: fixture.pidFile, encoding: .utf8),
               let pid = pid_t(text.trimmingCharacters(in: .whitespacesAndNewlines)) {
                launchedPID = pid
                break
            }
            try await Task.sleep(for: .milliseconds(10))
        }
        guard let pid = launchedPID else {
            task.cancel(); _ = try? await task.value
            XCTFail("The parser must acknowledge startup before its timeout")
            return
        }
        XCTAssertEqual(kill(pid, SIGTERM), 0)
        try await Task.sleep(for: .milliseconds(50))
        XCTAssertEqual(kill(pid, 0), 0, "The fixture ignores SIGTERM, exercising the SIGKILL fallback")
        let result = try await task.value
        XCTAssertEqual(result, "", "A timed-out hint remains silent")
        XCTAssertLessThan(started.duration(to: .now), .seconds(2))
        let alive = kill(pid, 0), status = errno
        XCTAssertEqual(alive, -1, "The direct process must be joined before returning")
        XCTAssertEqual(status, ESRCH)
        XCTAssertEqual(try String(contentsOf: workspace.appendingPathComponent("Snapshot.swift"), encoding: .utf8), "let value = 1\n")
    }

    func testParseCancellationKillsAndJoinsBeforeReturning() async throws {
        let fixture = try sleepingParseFixture(timeout: 10)
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let service = SwiftSyntaxCheckService()
        let task = Task { try await service.run(fixture.request) }
        addTeardownBlock {
            task.cancel()
            _ = try? await task.value
        }
        let launched = ContinuousClock.now.advanced(by: .seconds(2))
        var launchedPID: pid_t?
        while ContinuousClock.now < launched {
            // Shell redirection creates the file before printf publishes its PID.
            if let text = try? String(contentsOf: fixture.pidFile, encoding: .utf8),
               let pid = pid_t(text.trimmingCharacters(in: .whitespacesAndNewlines)), pid > 1 {
                launchedPID = pid
                break
            }
            try await Task.sleep(for: .milliseconds(10))
        }
        guard let pid = launchedPID else {
            task.cancel(); _ = try? await task.value
            XCTFail("The parser fixture did not publish its PID")
            return
        }
        let started = ContinuousClock.now
        task.cancel()
        let result = try await task.value
        XCTAssertEqual(result, "")
        XCTAssertLessThan(started.duration(to: .now), .seconds(2))
        let alive = kill(pid, 0), status = errno
        XCTAssertEqual(alive, -1)
        XCTAssertEqual(status, ESRCH)
    }

    private func sleepingParseFixture(timeout: TimeInterval) throws -> (
        request: SwiftSyntaxCheckService.Request, directory: URL, pidFile: URL
    ) {
        let directory = TestFixtureDirectory.root.appendingPathComponent("SyntaxParser-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let executable = directory.appendingPathComponent("parser")
        try "#!/bin/sh\ntrap '' TERM\nprintf '%s' \"$$\" > \"$0.pid\"\nexec /bin/sleep 30\n".write(to: executable, atomically: true, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: executable.path)
        try write("Snapshot.swift", "let value = 1\n")
        let snapshot = try policy.readFile(at: "Snapshot.swift", maximumBytes: 1_024)
        var request = SwiftSyntaxCheckService.Request(policy: policy, relativePath: "Snapshot.swift",
            expectedIdentity: snapshot.identity, executableURL: executable, language: .swift, source: snapshot.data)
        request.timeoutSeconds = timeout
        return (request, directory, executable.appendingPathExtension("pid"))
    }

    func testSyntaxRunnerFailurePreservesSuccessfulWrite() async throws {
        let service = SwiftSyntaxCheckService(run: { _ in throw SafeShellError.timedOut(5) })
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in }, syntaxCheck: service)
        let result = try await toolbox.typedDispatch(name: "write_file", arguments: [
            "path": .string("Calculator.swift"), "content": .string("let value = 1\n"),
        ])
        XCTAssertEqual(result.kind, .succeeded)
        XCTAssertFalse(result.payload.contains("Syntax check"), result.payload)
        XCTAssertEqual(try String(contentsOf: workspace.appendingPathComponent("Calculator.swift"), encoding: .utf8), "let value = 1\n")
    }

    @MainActor
    func testManifestWriteReturnsOnlyTheWriteResult() async throws {
        var event = ""
        let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, text, _ in
            event = text
        })
        let result = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("Package.swift"),
            "content": .string("""
            import PackageDescription
            let package = Package(name: "Calculator", targets: [
                .executable(
                    name: "CalcApp",
                    dependencies: ["CalcCore"]),
            ])
            """),
        ])
        XCTAssertFalse(result.contains("`.executableTarget"), result)
        XCTAssertFalse(result.contains("Syntax check:"), result)
        XCTAssertFalse(event.contains("Hint:"), event)
    }
}

private actor SyntaxRunnerFixture {
    private(set) var requests: [SwiftSyntaxCheckService.Request] = []

    func run(_ request: SwiftSyntaxCheckService.Request) -> String {
        requests.append(request)
        let path = request.relativePath
        return """
        \(path):83:40: error: expected operator name in operator declaration
        \(path):91:16: error: expected expression in 'switch' statement
        \(path):19:38: error: expected '{' to start getter definition
        \(path):100:1: error: fourth diagnostic
        """
    }
}

private actor SyntaxResolverFixture {
    private(set) var calls = 0
    private(set) var mainThreadCalls = 0
    private(set) var cancelledResolutions = 0
    let delay: Duration?

    init(delay: Duration? = nil) { self.delay = delay }

    func resolve(onMainThread: Bool) async -> SwiftSyntaxCheckService.Executables {
        calls += 1
        if onMainThread { mainThreadCalls += 1 }
        if let delay {
            do { try await Task.sleep(for: delay) }
            catch { cancelledResolutions += 1 }
        }
        return .init(swiftCompiler: URL(fileURLWithPath: "/fixture/swiftc"),
                     pythonInterpreter: URL(fileURLWithPath: "/fixture/python3"))
    }
}
