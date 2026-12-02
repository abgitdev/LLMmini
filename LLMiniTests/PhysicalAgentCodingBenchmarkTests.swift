import AppKit
import Darwin
import Foundation
import Metal
import MLX
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

/// Opt-in physical coding benchmark.
///
/// One real local model receives ordinary coding requests, written the way the
/// owner writes them, through the production ChatController and
/// RuntimeCoordinator in disposable Git-initialized workspaces. Every tool
/// result is recorded. The outcome is then checked independently: Swift
/// build/test through the production command helper, the script's product, or
/// the run's own launch receipt. Not part of routine CI.
///
///     TEST_RUNNER_LLMINI_CODING_BENCHMARK=1
///     TEST_RUNNER_LLMINI_CODING_BENCHMARK_PACKAGE=/absolute/model/package
///     TEST_RUNNER_LLMINI_CODING_BENCHMARK_OUTPUT=<checkout>/.local/verification/YYYY-MM-DD/run
///     TEST_RUNNER_LLMINI_CODING_BENCHMARK_TASKS=bugfix,script,cli,app,gitfix,python   (optional)
///     TEST_RUNNER_LLMINI_CODING_BENCHMARK_TIMEOUT_SECONDS=1500          (optional, per task)
final class PhysicalAgentCodingBenchmarkTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    func testSelectionFailsClosed() throws {
        XCTAssertNil(try CodingBenchSelection.parse([:]))
        let valid = [
            "LLMINI_CODING_BENCHMARK": "1",
            "LLMINI_CODING_BENCHMARK_PACKAGE": "/fixture/models/SampleModel",
            "LLMINI_CODING_BENCHMARK_OUTPUT": CodingBenchSelection.verificationRoot.appendingPathComponent("2026-09-20/coding-bench").path,
        ]
        let selection = try XCTUnwrap(try CodingBenchSelection.parse(valid))
        XCTAssertEqual(selection.tasks, CodingBenchTask.allCases)
        XCTAssertEqual(selection.timeoutSeconds, 1_500)
        for (key, value) in [
            ("LLMINI_CODING_BENCHMARK", "yes"),
            ("LLMINI_CODING_BENCHMARK_PACKAGE", "relative/package"),
            ("LLMINI_CODING_BENCHMARK_OUTPUT", ""),
            ("LLMINI_CODING_BENCHMARK_OUTPUT", "/tmp/coding-bench"),
            ("LLMINI_CODING_BENCHMARK_TASKS", "cli,unknown"),
            ("LLMINI_CODING_BENCHMARK_TASKS", "cli,cli"),
            ("LLMINI_CODING_BENCHMARK_TASKS", ""),
            ("LLMINI_CODING_BENCHMARK_TIMEOUT_SECONDS", "30"),
        ] {
            var environment = valid
            environment[key] = value
            XCTAssertThrowsError(try CodingBenchSelection.parse(environment), "\(key)=\(value)")
        }
        var focused = valid
        focused["LLMINI_CODING_BENCHMARK_TASKS"] = "app,bugfix"
        XCTAssertEqual(try CodingBenchSelection.parse(focused)?.tasks, [.app, .bugfix])
    }

    func testPocketTasksApprovalStaysInsideTheProjectFolder() {
        let workspace = URL(fileURLWithPath: "/Users/example/Developer/Test_app")
        func detail(_ command: String) -> String { "Workspace: \(workspace.path)\nWorking directory: .\nCommand: \(command)" }
        for command in ["swift build", "cd /Users/example/Developer/Test_app && swift test",
                        "bash scripts/build-app.sh", "ls /usr/bin", "xcrun --show-sdk-path"] {
            XCTAssertTrue(PhysicalAgentCodingBenchmarkTests.ownerWouldApprove(detail(command), workspace: workspace), command)
        }
        for command in ["cp -R build/PocketTasks.app ~/Desktop/", "ls ..", "cat ../other/file",
                        "cat /Users/example/Developer/other/README.md", "ls /Users/example/Developer",
                        "cp -R PocketTasks.app /Users/example/Desktop/PocketTasks.app"] {
            XCTAssertFalse(PhysicalAgentCodingBenchmarkTests.ownerWouldApprove(detail(command), workspace: workspace), command)
        }
    }

    func testCLIOracleRejectsSelfReportedOrIncorrectCounts() {
        XCTAssertTrue(CodingBenchWordCountOracle.accepts("Lines: 2 Words: 5 Characters: 23", exitStatus: 0))
        XCTAssertFalse(CodingBenchWordCountOracle.accepts("All tests passed", exitStatus: 0))
        XCTAssertFalse(CodingBenchWordCountOracle.accepts("2.5, 23", exitStatus: 0))
        XCTAssertFalse(CodingBenchWordCountOracle.accepts("Lines: 3 Words: 5 Characters: 23", exitStatus: 0))
        XCTAssertFalse(CodingBenchWordCountOracle.accepts("Lines: 2 Words: 5 Characters: 23", exitStatus: 1))
    }

    func testToolCallSummaryKeepsShapeWithoutPayloads() {
        let summary = CodingBenchToolCall.summarize(.init(name: "write_file", arguments: [
            "path": .string("Sources/App/main.swift"),
            "content": .string("line one\nline two\n"),
            "line_count": .int(40),
            "arguments": .array([.string("-c"), .string("release")]),
        ]))
        XCTAssertEqual(summary["path"], "Sources/App/main.swift")
        XCTAssertEqual(summary["content"], "<18 bytes, 3 lines>")
        XCTAssertEqual(summary["line_count"], "40")
        XCTAssertEqual(summary["arguments"], "[-c, release]")
    }

    @MainActor
    func testPhysicalModelCompletesOrdinaryCodingRequests() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let selection = try CodingBenchSelection.parse(environment) else {
            throw XCTSkip("Opt in with LLMINI_CODING_BENCHMARK=1, an absolute model package and an output directory")
        }
        executionTimeAllowance = TimeInterval(selection.timeoutSeconds * selection.tasks.count + 900)
        try FileManager.default.createDirectory(at: selection.outputDirectory, withIntermediateDirectories: true)
        CodingBenchLog.emit("LLMINI_BENCH_OUTPUT=\(selection.outputDirectory.path)", in: selection.outputDirectory)
        let helper = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable(), "Bundled signed command helper is required")

        let workRoot = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-CodingBench-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workRoot, withIntermediateDirectories: false)
        CodingBenchProcesses.own(workRoot, test: self)
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let persistence = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(persistence)
        let persistenceOwner = ChatPersistenceCoordinator(contexts: [context])
        runtime.chatAccess = persistenceOwner
        let controller = ChatController(persistence: persistenceOwner)
        addTeardownBlock { @MainActor in
            await controller.stopAndWait(using: runtime)
            try? await runtime.unload()
        }
        defer { withExtendedLifetime(persistence) {} }

        let package = try ModelSourceSelection.catalogRoot(for: selection.packageURL)
        let source = try EvaluationSourceIdentity.capture()
        let loadStarted = Date()
        do {
            let inspection = try await engine._preflightPackageForTesting(at: package)
            guard inspection.isLoadable else { throw CodingBenchFailure("selected-package-not-loadable") }
            try await runtime.load(DiscoveredModel(inspection: inspection))
            guard engine.isModelLoaded, engine.loadedModelContinuityFingerprint != nil else {
                throw CodingBenchFailure(engine.errorMessage ?? "model-load-failed")
            }
        } catch {
            let reason = String(describing: error)
            try JSONSerialization.data(withJSONObject: ["failure": reason], options: [.prettyPrinted])
                .write(to: selection.outputDirectory.appendingPathComponent("preparation-failure.json"), options: .withoutOverwriting)
            for task in selection.tasks {
                try LocalEvaluationRecord(schemaVersion: 1, runID: UUID(), model: package.lastPathComponent,
                    packageFingerprint: engine.loadedModelContinuityFingerprint, sourceRevision: source.revision,
                    sourceFingerprint: source.fingerprint, task: task.rawValue, passed: false,
                    durationSeconds: Date().timeIntervalSince(loadStarted), toolCalls: 0, failedToolCalls: 0,
                    failureReason: reason, evidence: ["preparation-failure.json"])
                    .write(to: selection.outputDirectory.appendingPathComponent("\(task.rawValue)-evaluation.json"))
            }
            await engine.unload()
            throw error
        }
        let loadSeconds = Date().timeIntervalSince(loadStarted)
        let packageFingerprint = try XCTUnwrap(engine.loadedModelContinuityFingerprint)

        var results: [CodingBenchResult] = []
        for task in selection.tasks {
            let result = await runBenchmarkTask(task, selection: selection, root: workRoot, helper: helper,
                                   engine: engine, runtime: runtime, context: context, controller: controller)
            results.append(result)
            write(result, name: "\(task.rawValue)-report", in: selection.outputDirectory)
            try LocalEvaluationRecord(schemaVersion: 1, runID: UUID(), model: package.lastPathComponent,
                packageFingerprint: packageFingerprint, sourceRevision: source.revision, sourceFingerprint: source.fingerprint,
                task: task.rawValue, passed: result.passed, durationSeconds: result.durationSeconds,
                toolCalls: result.toolCalls.count, failedToolCalls: result.failedToolCalls,
                failureReason: result.passed ? nil : result.verdict,
                evidence: ["\(task.rawValue)-report.json"])
                .write(to: selection.outputDirectory.appendingPathComponent("\(task.rawValue)-evaluation.json"))
            CodingBenchLog.emit("LLMINI_BENCH_RESULT=task:\(task.rawValue) passed:\(result.passed) calls:\(result.toolCalls.count) failed:\(result.failedToolCalls) verdict:\(result.verdict)", in: selection.outputDirectory)
        }
        await engine.generationFinished()
        try await runtime.unload()

        let summary = CodingBenchSummary(model: package.lastPathComponent, loadSeconds: loadSeconds, results: results)
        write(summary, name: "summary", in: selection.outputDirectory)
        try Data(summary.markdown.utf8).write(to: selection.outputDirectory.appendingPathComponent("summary.md"), options: .atomic)
        for result in results {
            XCTAssertTrue(result.passed, "\(result.task): \(result.verdict)")
        }
    }

    @MainActor
    func testPhysicalPocketTasksOwnerTask() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_POCKETTASKS"] == "1" else {
            throw XCTSkip("Opt in with LLMINI_POCKETTASKS=1, a model package, a prompt file and an output directory. "
                + "LLMINI_POCKETTASKS_CONTEXT_TOKENS=N loads the model with an N-token context. "
                + "LLMINI_POCKETTASKS_SMALLER_CONTEXT=1 takes each smaller context the memory check offers; "
                + "when none is left, LLMINI_POCKETTASKS_LOAD_ANYWAY=1 loads anyway, otherwise the load is cancelled")
        }
        guard let package = environment["LLMINI_POCKETTASKS_PACKAGE"], package.hasPrefix("/"),
              let promptPath = environment["LLMINI_POCKETTASKS_PROMPT"], promptPath.hasPrefix("/"),
              let outputPath = environment["LLMINI_POCKETTASKS_OUTPUT"], outputPath.hasPrefix("/") else {
            throw CodingBenchFailure("package-prompt-and-output-required")
        }
        let output = URL(fileURLWithPath: outputPath, isDirectory: true).standardizedFileURL
        guard output.path.hasPrefix(CodingBenchSelection.verificationRoot.path + "/") else {
            throw CodingBenchFailure("output-must-be-inside-repository-verification")
        }
        let timeout = Int(environment["LLMINI_POCKETTASKS_TIMEOUT_SECONDS"] ?? "1800") ?? 1800
        let thinking = environment["LLMINI_POCKETTASKS_THINKING"] != "0"
        var contextTokens: Int?
        if let requested = environment["LLMINI_POCKETTASKS_CONTEXT_TOKENS"] {
            guard let tokens = Int(requested), tokens > 0 else {
                throw CodingBenchFailure("context-tokens-must-be-a-positive-integer")
            }
            contextTokens = tokens
        }
        let defaults = UserDefaults.standard
        let savedArguments = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer {
            if contextTokens != nil { defaults.setVolatileDomain(savedArguments, forName: UserDefaults.argumentDomain) }
        }
        executionTimeAllowance = TimeInterval(timeout + 900)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let prompt = try String(contentsOfFile: promptPath, encoding: .utf8)

        let workRoot = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-PocketTasks-\(UUID().uuidString)", isDirectory: true)
        let workspace = workRoot.appendingPathComponent("Test_app", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        CodingBenchProcesses.own(workspace, test: self)
        // The fixture lives inside an LLMmini checkout; without its own
        // repository an approved `git commit` would land in that checkout.
        try await CodingBenchGit.initializeEmpty(workspace)
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let persistence = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(persistence)
        let owner = ChatPersistenceCoordinator(contexts: [context])
        runtime.chatAccess = owner
        let controller = ChatController(persistence: owner)
        addTeardownBlock { @MainActor in
            await controller.stopAndWait(using: runtime)
            try? await runtime.unload()
        }
        defer { withExtendedLifetime(persistence) {} }

        var report: [String: Any] = ["model": URL(fileURLWithPath: package).lastPathComponent,
                                     "thinking": thinking, "timeoutSeconds": timeout,
                                     "accessMode": "fullAccessInFolder; commands approved one by one; Desktop declined",
                                     "contextTokensRequested": contextTokens as Any? ?? NSNull()]
        func save() {
            if let data = try? JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]) {
                try? data.write(to: output.appendingPathComponent("result.json"), options: .atomic)
            }
        }
        let loadStarted = Date()
        do {
            let inspection = try await engine._preflightPackageForTesting(
                at: try ModelSourceSelection.catalogRoot(for: URL(fileURLWithPath: package, isDirectory: true)))
            var model = DiscoveredModel(inspection: inspection)
            if !inspection.isLoadable {
                guard environment["LLMINI_POCKETTASKS_ALLOW_PACKAGE_CODE"] == "1" else {
                    throw CodingBenchFailure("package-not-loadable")
                }
                model.externalEngine = try await ExternalEngineHarness.binding(for: model)
                model.externalEngine?.confirmed = true // the owner's "Allow" for this one run
                report["externalEngine"] = model.externalEngine?.customCodeFile ?? "engine-built architecture"
            }
            if let contextTokens {
                var arguments = savedArguments
                arguments[ModelLoadMemory.contextKey] = [model.id: contextTokens]
                defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
            }
            // The owner clicks "Load anyway" for a model just over the reserve;
            // LLMINI_POCKETTASKS_LOAD_ANYWAY=1 gives that same one-load answer.
            // LLMINI_POCKETTASKS_SMALLER_CONTEXT=1 clicks the smaller context
            // while the dialog offers one.
            let loadAnyway = environment["LLMINI_POCKETTASKS_LOAD_ANYWAY"] == "1"
            let smallerContext = environment["LLMINI_POCKETTASKS_SMALLER_CONTEXT"] == "1"
            report["loadAnywayIfAsked"] = loadAnyway
            report["smallerContextIfAsked"] = smallerContext
            try await runtime.load(model, memoryConfirmation: { request in
                if smallerContext, request.smallerContext != nil { return .smallerContext }
                return loadAnyway ? .loadAnyway : .cancel
            })
            guard engine.isModelLoaded else { throw CodingBenchFailure(engine.errorMessage ?? "model-load-failed") }
        } catch {
            report["loadFailure"] = String(describing: error)
            save()
            await engine.unload()
            throw error
        }
        report["loadSeconds"] = Date().timeIntervalSince(loadStarted)
        let loadedContext = engine.effectiveContextTokens
        report["contextTokensLoaded"] = loadedContext as Any? ?? NSNull()
        CodingBenchLog.emit("LLMINI_POCKETTASKS_LOADED=\(report["model"] ?? "") context:\(loadedContext.map(String.init) ?? "unknown")",
                            in: output)

        let thread = ChatDefaults.makeThread()
        thread.title = "PocketTasks acceptance"
        thread.projectPath = workspace.path
        thread.projectContextEnabled = true
        thread.agentMode = true
        thread.councilEnabled = false
        thread.thinkingEnabled = thinking
        thread.workspaceAccessMode = .fullAccessInFolder
        context.insert(thread)
        try context.save()

        let started = Date()
        var approvals: [[String: Any]] = []
        var timedOut = false
        guard controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime) else {
            throw CodingBenchFailure("controller-rejected-prompt")
        }
        let deadline = started.addingTimeInterval(TimeInterval(timeout))
        var lastProgress = ""
        while controller.isActive(thread: thread) {
            if Date() >= deadline {
                timedOut = true
                await controller.pauseAndWait(using: runtime)
                break
            }
            if let request = controller.pendingApproval {
                let approved = Self.ownerWouldApprove(request.detail, workspace: workspace)
                approvals.append(["title": request.title, "detail": String(request.detail.prefix(600)),
                                  "approved": approved, "seconds": Date().timeIntervalSince(started)])
                controller.respond(to: request, approved: approved, allowAll: false)
            }
            if let state = thread.runRecords.max(by: { $0.createdAt < $1.createdAt })?.runtimeState {
                let progress = "calls:\(state.toolHistory.count) failed:\(state.toolHistory.filter { !$0.succeeded }.count) last:\(state.toolHistory.last?.toolName ?? "-")"
                if progress != lastProgress {
                    lastProgress = progress
                    CodingBenchLog.emit("LLMINI_POCKETTASKS_PROGRESS=\(Int(Date().timeIntervalSince(started)))s \(progress)", in: output)
                }
            }
            try await Task.sleep(for: .milliseconds(200))
        }
        let run = thread.runRecords.max(by: { $0.createdAt < $1.createdAt })
        let state = run?.runtimeState
        report["seconds"] = Date().timeIntervalSince(started)
        report["timedOut"] = timedOut
        report["runStatus"] = run.map { String(describing: $0.status) } ?? "none"
        report["lastError"] = run?.lastError ?? NSNull()
        report["unconfirmedAtFinish"] = state?.unconfirmedAtFinishStorage ?? []
        report["approvals"] = approvals
        report["toolCalls"] = (state?.toolHistory ?? []).map { item -> [String: Any] in
            ["tool": item.toolName, "succeeded": item.succeeded,
             "outcome": String(describing: item.outcomeKind),
             "summary": String((item.content).prefix(240))]
        }
        let messages = thread.messages.sorted { $0.timestamp < $1.timestamp }
        report["messages"] = messages.map { message -> [String: Any] in
            ["role": message.role, "tool": message.toolName ?? "",
             "summary": message.toolSummary ?? "", "content": String(message.content.suffix(1_500))]
        }
        for (index, record) in thread.runRecords.sorted(by: { $0.createdAt < $1.createdAt }).enumerated() {
            try? record.runtimeStateData?.write(to: output.appendingPathComponent("run\(index + 1)-state.json"), options: .atomic)
        }
        await CodingBenchProcesses.terminateAndWait(under: workspace)
        // How far the model got, checked independently of what it said.
        let files = CodingBenchFiles.capture(workspace)
        report["files"] = files.map(\.path)
        report["hasPackageManifest"] = CodingBenchFiles.packageManifest(in: workspace) ?? NSNull()
        report["hasBuildScript"] = FileManager.default.fileExists(atPath: workspace.appendingPathComponent("scripts/build-app.sh").path)
        let bundles = (FileManager.default.enumerator(atPath: workspace.path)?.allObjects as? [String] ?? [])
            .filter { $0.hasSuffix(".app") && !$0.contains(".build/") }
        report["appBundles"] = bundles
        if let manifest = CodingBenchFiles.packageManifest(in: workspace) {
            let packageRoot = workspace.appendingPathComponent(manifest).deletingLastPathComponent()
            for action in ["build", "test"] {
                let result = await Self.swift(action, in: packageRoot, seconds: 600)
                report["independentSwift\(action.capitalized)"] = ["exit": result.status, "tail": String(result.output.suffix(2_000))]
            }
        }
        await engine.generationFinished()
        try await runtime.unload()
        try? FileManager.default.createDirectory(at: output.appendingPathComponent("workspace"), withIntermediateDirectories: true)
        for file in files where file.content != nil {
            let target = output.appendingPathComponent("workspace").appendingPathComponent(file.path)
            try? FileManager.default.createDirectory(at: target.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? Data(file.content!.utf8).write(to: target)
        }
        save()
        CodingBenchLog.emit("LLMINI_POCKETTASKS_DONE=status:\(report["runStatus"] ?? "") seconds:\(Int(Date().timeIntervalSince(started)))", in: output)
    }

    /// Commands inside the project folder are approved. A command naming the
    /// Desktop, the home folder, a parent directory or any other user folder is
    /// declined: the fixture lives inside the LLMmini checkout, and Ornith read
    /// an earlier run's files through approved `cat ../..` commands.
    static func ownerWouldApprove(_ detail: String, workspace: URL) -> Bool {
        let command = detail.components(separatedBy: "Command:").dropFirst().joined(separator: "Command:")
        if command.localizedCaseInsensitiveContains("Desktop") || command.contains("~") { return false }
        if command.range(of: #"(^|[\s/"'=])\.\.($|[\s/"'])"#, options: .regularExpression) != nil { return false }
        let root = workspace.resolvingSymlinksInPath().path
        let pattern = try! NSRegularExpression(pattern: #"/(?:Users|Volumes|private/var)/[^\s"';|&)]*"#)
        let text = command as NSString
        for match in pattern.matches(in: command, range: NSRange(location: 0, length: text.length)) {
            let path = text.substring(with: match.range)
            if path != root, !path.hasPrefix(root + "/") { return false }
        }
        return true
    }

    private static func swift(_ action: String, in directory: URL, seconds: Int) async -> (status: Int32, output: String) {
        let result = await CodingBenchProcesses.run(URL(fileURLWithPath: "/usr/bin/swift"),
            arguments: [action, "--package-path", directory.path, "--scratch-path", directory.appendingPathComponent(".build-oracle").path],
            in: directory, timeoutSeconds: seconds)
        return (result.status ?? -1, result.output)
    }

    @MainActor
    private func runBenchmarkTask(
        _ task: CodingBenchTask,
        selection: CodingBenchSelection,
        root: URL,
        helper: WorkspaceCommandRunner,
        engine: LLMEngine,
        runtime: RuntimeCoordinator,
        context: SwiftData.ModelContext,
        controller: ChatController
    ) async -> CodingBenchResult {
        var result = CodingBenchResult(task: task.rawValue, prompt: task.prompt(in: "ru"))
        let started = Date()
        do {
            let created = root.appendingPathComponent(task.rawValue, isDirectory: true)
            try task.seed(into: created)
            let workspace = created.resolvingSymlinksInPath()
            try await CodingBenchGit.initialize(workspace, task: task)
            result.workspace = workspace.path

            let thread = ChatDefaults.makeThread()
            thread.title = "Coding benchmark \(task.rawValue)"
            thread.projectPath = workspace.path
            thread.projectContextEnabled = true
            thread.agentMode = true
            thread.councilEnabled = false
            thread.workspaceAccessMode = .fullAccessAndCommands
            context.insert(thread)
            try context.save()
            result.settings = CodingBenchSettings(thread)

            let streamsBefore = engine._generationStreamStartCountForTesting
            guard controller.send(prompt: task.prompt(in: "ru"), images: [], videos: [], docs: [], thread: thread, runtime: runtime) else {
                throw CodingBenchFailure("controller-rejected-prompt")
            }
            let deadline = Date().addingTimeInterval(TimeInterval(selection.timeoutSeconds))
            var lastProgress = ""
            while controller.isActive(thread: thread) {
                if Date() >= deadline {
                    result.timedOut = true
                    await controller.pauseAndWait(using: runtime)
                    break
                }
                if let request = controller.pendingApproval {
                    result.approvals.append(String(describing: request.scope))
                    controller.respond(to: request, approved: true, allowAll: false)
                }
                if let state = thread.runRecords.max(by: { $0.createdAt < $1.createdAt })?.runtimeState {
                    let failed = state.toolHistory.filter { !$0.succeeded }.count
                    let streams = engine._generationStreamStartCountForTesting - streamsBefore
                    let progress = "step:\(state.currentStep) calls:\(state.toolHistory.count) failed:\(failed) streams:\(streams)"
                    if progress != lastProgress {
                        lastProgress = progress
                        CodingBenchLog.emit("LLMINI_BENCH_PROGRESS=task:\(task.rawValue) \(progress) last:\(state.toolHistory.last?.toolName ?? "-")", in: selection.outputDirectory)
                    }
                }
                try await Task.sleep(for: .milliseconds(100))
            }
            result.modelStreams = engine._generationStreamStartCountForTesting - streamsBefore
            CodingBenchRecorder.record(thread, task: task, into: &result)
            for (index, record) in thread.runRecords.sorted(by: { $0.createdAt < $1.createdAt }).enumerated() {
                guard let data = record.runtimeStateData else { continue }
                try? data.write(to: selection.outputDirectory
                    .appendingPathComponent("\(task.rawValue)-run\(index + 1)-state.json"), options: .atomic)
            }
            result.oracle = await task.verify(workspace: workspace, thread: thread, helper: helper)
            result.files = CodingBenchFiles.capture(workspace)
            await CodingBenchProcesses.terminateAndWait(under: workspace)
        } catch {
            result.failure = String(describing: error)
        }
        result.durationSeconds = Date().timeIntervalSince(started)
        result.finish()
        return result
    }

    private func write<T: Encodable>(_ value: T, name: String, in directory: URL) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        do {
            try encoder.encode(value).write(to: directory.appendingPathComponent(name + ".json"), options: .atomic)
        } catch {
            XCTFail("Cannot write benchmark evidence \(name): \(error)")
        }
    }
}

private struct CodingBenchFailure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

private struct CodingBenchSelection {
    static var verificationRoot: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification", isDirectory: true).resolvingSymlinksInPath()
    }

    let packageURL: URL
    let outputDirectory: URL
    let tasks: [CodingBenchTask]
    let timeoutSeconds: Int

    static func parse(_ environment: [String: String]) throws -> Self? {
        guard let flag = environment["LLMINI_CODING_BENCHMARK"] else { return nil }
        guard flag == "1" else { throw CodingBenchFailure("benchmark-flag-must-be-1") }
        guard let package = environment["LLMINI_CODING_BENCHMARK_PACKAGE"], package.hasPrefix("/") else {
            throw CodingBenchFailure("absolute-model-package-required")
        }
        guard let output = environment["LLMINI_CODING_BENCHMARK_OUTPUT"], output.hasPrefix("/") else {
            throw CodingBenchFailure("absolute-output-directory-required")
        }
        let canonicalOutput = URL(fileURLWithPath: output).standardizedFileURL.resolvingSymlinksInPath()
        guard canonicalOutput.path.hasPrefix(verificationRoot.path + "/"),
              canonicalOutput.path.dropFirst(verificationRoot.path.count + 1)
                .range(of: #"^\d{4}-\d{2}-\d{2}/[^/]+(?:/|$)"#, options: .regularExpression) != nil else {
            throw CodingBenchFailure("dated-repository-verification-directory-required")
        }
        var tasks = CodingBenchTask.allCases
        if let raw = environment["LLMINI_CODING_BENCHMARK_TASKS"] {
            let names = raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
            let parsed = names.compactMap(CodingBenchTask.init(rawValue:))
            guard !names.isEmpty, parsed.count == names.count, Set(parsed).count == parsed.count else {
                throw CodingBenchFailure("tasks-must-be-unique-registered-names")
            }
            tasks = parsed
        }
        var timeout = 1_500
        if let raw = environment["LLMINI_CODING_BENCHMARK_TIMEOUT_SECONDS"] {
            guard let value = Int(raw), (120...3_600).contains(value) else {
                throw CodingBenchFailure("timeout-out-of-bounds")
            }
            timeout = value
        }
        return Self(
            packageURL: URL(fileURLWithPath: package, isDirectory: true),
            outputDirectory: URL(fileURLWithPath: output, isDirectory: true),
            tasks: tasks,
            timeoutSeconds: timeout
        )
    }
}

/// Requests describe the result and acceptance criteria without prescribing
/// which tool or argument to use.
private struct CodingBenchSettings: Codable {
    let thinkingEnabled: Bool
    let reasoningStrength: String
    let maxTokens: Int
    let historyLimit: Int
    let temperature: Double
    let kvCacheMode: String
    let workspaceAccessMode: String

    @MainActor
    init(_ thread: ChatThread) {
        thinkingEnabled = thread.thinkingEnabled
        reasoningStrength = thread.reasoningStrength.rawValue
        maxTokens = thread.maxTokens
        historyLimit = thread.historyLimit
        temperature = thread.temperature
        kvCacheMode = String(describing: thread.kvCacheMode)
        workspaceAccessMode = thread.workspaceAccessMode.rawValue
    }
}

private struct CodingBenchAgentVerification: Codable {
    var lastChangeAt: Date?
    var testsPassedAfterLastChange = false
    var buildSucceededAfterLastChange = false
    var scriptSucceededAfterLastChange = false
    var windowShownAfterLastChange = false
    var committedAfterLastChange = false
    var verifiedFinalState = false
}

private struct CodingBenchRun: Codable {
    let kind: String
    let status: String
    let completedSuccessfully: Bool
    let stopReason: String?
    let lastError: String?
    let steps: Int
    let maximumSteps: Int
    let toolCalls: Int
}

private struct CodingBenchToolCall: Codable {
    let ordinal: Int
    let run: Int
    let name: String
    let arguments: [String: String]
    let outcome: String
    let error: String?
    let output: String?
    let seconds: Double

    static let payloadKeys: Set<String> = ["content", "new_string", "old_string", "replacement", "text", "lines"]

    static func summarize(_ call: AgentRuntime.ToolCall) -> [String: String] {
        var summary: [String: String] = [:]
        for (key, value) in call.arguments {
            summary[key] = render(value, payload: payloadKeys.contains(key))
        }
        return summary
    }

    private static func render(_ value: JSONValue, payload: Bool) -> String {
        switch value {
        case .string(let text):
            guard payload else { return String(text.prefix(300)) }
            let lines = text.split(separator: "\n", omittingEmptySubsequences: false).count
            return "<\(text.utf8.count) bytes, \(lines) lines>"
        case .int(let number):
            return String(number)
        case .double(let number):
            return String(number)
        case .bool(let flag):
            return flag ? "true" : "false"
        case .null:
            return "null"
        case .array(let items):
            return String(("[" + items.map { render($0, payload: payload) }.joined(separator: ", ") + "]").prefix(300))
        case .object:
            return "<object>"
        }
    }

    static func output(of tool: AgentRuntime.ToolResult) -> String? {
        var parts: [String] = []
        if let receipt = tool.projectCommandReceipt {
            let exit = receipt.processExitStatus.map { String($0) } ?? "-"
            let signal = receipt.terminationSignal.map { String($0) } ?? "-"
            let executed = receipt.executedTests.map { String($0) } ?? "-"
            let passed = receipt.passedTests.map { String($0) } ?? "-"
            parts.append("receipt kind=\(receipt.commandKind) action=\(receipt.action ?? "-") exit=\(exit) signal=\(signal) tests=\(passed)/\(executed)")
        }
        if !tool.succeeded || tool.projectCommandReceipt != nil {
            parts.append(String(tool.content.prefix(1_500)))
        }
        return parts.isEmpty ? nil : parts.joined(separator: "\n")
    }
}

private struct CodingBenchMessage: Codable {
    let role: String
    let content: String
}

private struct CodingBenchFile: Codable {
    let path: String
    let bytes: Int
    let content: String?
}

private struct CodingBenchResult: Codable {
    let task: String
    let prompt: String
    var workspace: String?
    var settings: CodingBenchSettings?
    var runs: [CodingBenchRun] = []
    var toolCalls: [CodingBenchToolCall] = []
    var transcript: [CodingBenchMessage] = []
    var approvals: [String] = []
    var modelStreams = 0
    var timedOut = false
    var oracle: CodingBenchOracle?
    var agentVerification: CodingBenchAgentVerification?
    var files: [CodingBenchFile] = []
    var failure: String?
    var durationSeconds = 0.0
    var failedToolCalls = 0
    var completed = false
    var passed = false
    var verdict = ""

    mutating func finish() {
        failedToolCalls = toolCalls.filter { $0.outcome != AgentRuntime.ToolOutcomeKind.succeeded.rawValue }.count
        completed = runs.last?.completedSuccessfully == true
        let agentVerified = agentVerification?.verifiedFinalState == true
        passed = failure == nil && !timedOut && completed && oracle?.passed == true && agentVerified
        if let failure {
            verdict = "harness failure: \(failure)"
        } else if timedOut {
            verdict = "timed out"
        } else if let last = runs.last, !completed {
            verdict = "run ended \(last.status)/\(last.stopReason ?? "-"): \(last.lastError ?? "no error text")"
        } else if runs.isEmpty {
            verdict = "no run record"
        } else if oracle?.passed != true {
            verdict = "independent check failed: \((oracle?.notes ?? []).joined(separator: "; "))"
        } else if !agentVerified {
            verdict = "the result works, but the agent finished without verifying its last change"
        } else {
            verdict = "passed"
        }
    }
}

private struct CodingBenchSummary: Codable {
    struct Row: Codable {
        let task: String
        let passed: Bool
        let completed: Bool
        let oraclePassed: Bool
        let agentVerified: Bool
        let toolCalls: Int
        let failedToolCalls: Int
        let durationSeconds: Double
        let modelStreams: Int
        let verdict: String
        let failures: [String]
    }

    let model: String
    let loadSeconds: Double
    let rows: [Row]

    init(model: String, loadSeconds: Double, results: [CodingBenchResult]) {
        self.model = model
        self.loadSeconds = loadSeconds
        rows = results.map { result in
            Row(
                task: result.task,
                passed: result.passed,
                completed: result.completed,
                oraclePassed: result.oracle?.passed == true,
                agentVerified: result.agentVerification?.verifiedFinalState == true,
                toolCalls: result.toolCalls.count,
                failedToolCalls: result.failedToolCalls,
                durationSeconds: result.durationSeconds,
                modelStreams: result.modelStreams,
                verdict: result.verdict,
                failures: result.toolCalls
                    .filter { $0.outcome != AgentRuntime.ToolOutcomeKind.succeeded.rawValue }
                    .map { call in
                        let arguments = call.arguments.keys.sorted().map { "\($0)=\(call.arguments[$0] ?? "")" }.joined(separator: " ")
                        let reason = (call.output ?? call.error ?? "").split(separator: "\n").first.map(String.init) ?? ""
                        return "#\(call.ordinal) \(call.name) \(arguments) → \(call.outcome): \(reason)"
                    }
            )
        }
    }

    var markdown: String {
        var lines = [
            "# Coding benchmark — \(model)",
            "",
            "Model load: \(String(format: "%.1f", loadSeconds)) s",
            "",
            "| Task | Result | Run completed | Independent check | Agent verified | Tool calls | Failed | Minutes | Streams |",
            "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for row in rows {
            lines.append("| \(row.task) | \(row.passed ? "PASS" : "FAIL") | \(row.completed ? "yes" : "no") | \(row.oraclePassed ? "yes" : "no") | \(row.agentVerified ? "yes" : "no") | \(row.toolCalls) | \(row.failedToolCalls) | \(String(format: "%.1f", row.durationSeconds / 60)) | \(row.modelStreams) |")
        }
        for row in rows where !row.passed || !row.failures.isEmpty {
            lines.append("")
            lines.append("## \(row.task): \(row.verdict)")
            lines.append(contentsOf: row.failures.map { "- \($0)" })
        }
        return lines.joined(separator: "\n") + "\n"
    }
}

private enum CodingBenchRecorder {
    @MainActor
    static func record(_ thread: ChatThread, task: CodingBenchTask, into result: inout CodingBenchResult) {
        let records = thread.runRecords.sorted { $0.createdAt < $1.createdAt }
        var ordinal = 0
        for (index, record) in records.enumerated() {
            let state = record.runtimeState
            let calls = Dictionary(
                (state?.contextState.exchanges ?? []).map { ($0.call.id, $0.call) },
                uniquingKeysWith: { first, _ in first }
            )
            result.runs.append(CodingBenchRun(
                kind: record.kind,
                status: record.status.rawValue,
                completedSuccessfully: record.status == .completed && state?.stopReason == .success,
                stopReason: state?.stopReason?.rawValue,
                lastError: record.lastError,
                steps: state?.currentStep ?? 0,
                maximumSteps: state?.maximumSteps ?? 0,
                toolCalls: state?.toolHistory.count ?? 0
            ))
            for tool in state?.toolHistory ?? [] {
                ordinal += 1
                result.toolCalls.append(CodingBenchToolCall(
                    ordinal: ordinal,
                    run: index + 1,
                    name: tool.toolName,
                    arguments: calls[tool.callID].map(CodingBenchToolCall.summarize) ?? [:],
                    outcome: tool.outcomeKind.rawValue,
                    error: tool.error.map { String(describing: $0) },
                    output: CodingBenchToolCall.output(of: tool),
                    seconds: tool.finishedAt.timeIntervalSince(tool.startedAt)
                ))
            }
        }
        // The owner's bar: the agent itself checks the code it wrote. Only
        // successful checks that started after the last changed file count.
        let states = records.compactMap(\.runtimeState)
        // Files written by a terminal command count as changes too.
        let allCalls = Dictionary(
            states.flatMap { $0.contextState.exchanges.map { ($0.call.id, $0.call) } },
            uniquingKeysWith: { first, _ in first }
        )
        var changeTimes: [Date] = states.flatMap { state -> [Date] in
            state.mutationReceipts.filter { $0.changedContents }.map { $0.committedAt }
        }
        // ornith-2: running ./build.sh created dist/hello, so the
        // script's own check became the last change. A run of the script is
        // the check, not a change still to verify.
        for tool in states.flatMap({ $0.toolHistory })
        where tool.toolName == TerminalToolbox.toolName && tool.projectWorkspaceEffect == .changed
            && !(allCalls[tool.callID]?.arguments["command"]?.asString() ?? "").contains("build.sh") {
            changeTimes.append(tool.finishedAt)
        }
        let lastChange = changeTimes.max()
        let checks = states.flatMap(\.toolHistory).filter { tool in
            tool.succeeded && (lastChange.map { tool.startedAt >= $0 } ?? true)
        }
        let receipts = checks.compactMap(\.projectCommandReceipt)
        var verification = CodingBenchAgentVerification(lastChangeAt: lastChange)
        verification.testsPassedAfterLastChange = receipts.contains { $0.action == "test" && $0.testSucceeded }
        verification.buildSucceededAfterLastChange = receipts.contains { $0.action == "build" && $0.processSucceeded }
        // ornith-1 ran ./build.sh and dist/hello in the terminal,
        // which issues no script receipt; a successful terminal run counts.
        verification.scriptSucceededAfterLastChange = receipts.contains { $0.commandKind == "script" && $0.processSucceeded }
            || checks.contains { tool in
                tool.toolName == TerminalToolbox.toolName
                    && (allCalls[tool.callID]?.arguments["command"]?.asString() ?? "").contains("build.sh")
            }
        verification.windowShownAfterLastChange = checks.contains(where: AppLaunchObservationPolicy.isPassingWindowCheck)
        verification.committedAfterLastChange = checks.contains { tool in
            tool.toolName == "git_commit"
                || (tool.toolName == TerminalToolbox.toolName
                    && (allCalls[tool.callID]?.arguments["command"]?.asString() ?? "").contains("git commit"))
        }
        switch task {
        case .bugfix, .cli, .python: verification.verifiedFinalState = verification.testsPassedAfterLastChange
        case .gitfix:
            verification.verifiedFinalState = verification.testsPassedAfterLastChange
                && verification.committedAfterLastChange
        case .script: verification.verifiedFinalState = verification.scriptSucceededAfterLastChange
        case .app: verification.verifiedFinalState = verification.windowShownAfterLastChange
        }
        result.agentVerification = verification
        result.transcript = thread.messages
            .sorted { $0.timestamp < $1.timestamp }
            .map { CodingBenchMessage(role: $0.role, content: String($0.content.prefix(4_000))) }
    }
}

private enum CodingBenchFiles {
    static let skippedDirectories: Set<String> = [".git", ".build", ".llmini-build", ".swiftpm", "dist"]

    static func packageManifest(in workspace: URL) -> String? {
        var queue: [(url: URL, relative: String, depth: Int)] = [(workspace, "", 0)]
        while !queue.isEmpty {
            let directory = queue.removeFirst()
            guard let names = try? FileManager.default.contentsOfDirectory(atPath: directory.url.path) else { continue }
            if names.contains("Package.swift") {
                return directory.relative.isEmpty ? "Package.swift" : directory.relative + "/Package.swift"
            }
            guard directory.depth < 2 else { continue }
            for name in names.sorted() where !skippedDirectories.contains(name) {
                let child = directory.url.appendingPathComponent(name)
                var isDirectory: ObjCBool = false
                guard FileManager.default.fileExists(atPath: child.path, isDirectory: &isDirectory), isDirectory.boolValue else { continue }
                queue.append((child, directory.relative.isEmpty ? name : directory.relative + "/" + name, directory.depth + 1))
            }
        }
        return nil
    }

    static func capture(_ workspace: URL) -> [CodingBenchFile] {
        guard let enumerator = FileManager.default.enumerator(
            at: workspace, includingPropertiesForKeys: [.isDirectoryKey, .fileSizeKey]
        ) else { return [] }
        var files: [CodingBenchFile] = []
        var total = 0
        while let url = enumerator.nextObject() as? URL {
            let values = try? url.resourceValues(forKeys: [.isDirectoryKey, .fileSizeKey])
            if values?.isDirectory == true {
                if skippedDirectories.contains(url.lastPathComponent) { enumerator.skipDescendants() }
                continue
            }
            let size = values?.fileSize ?? 0
            let relative = String(url.resolvingSymlinksInPath().path.dropFirst(workspace.path.count + 1))
            guard size <= 64 * 1_024, total + size <= 1_024 * 1_024,
                  let data = try? Data(contentsOf: url),
                  let text = String(data: data, encoding: .utf8)
            else {
                files.append(CodingBenchFile(path: relative, bytes: size, content: nil))
                continue
            }
            total += size
            files.append(CodingBenchFile(path: relative, bytes: size, content: text))
        }
        return files.sorted { $0.path < $1.path }
    }
}

private enum CodingBenchGit {
    static func initializeEmpty(_ workspace: URL) async throws {
        try await git(["init", "-q", "-b", "main"], in: workspace)
        try await git(["config", "user.name", "Coding Benchmark"], in: workspace)
        try await git(["config", "user.email", "benchmark@example.invalid"], in: workspace)
    }

    static func initialize(_ workspace: URL, task: CodingBenchTask) async throws {
        try await git(["init", "-q", "-b", "main"], in: workspace)
        // Give the fixture a repository-local identity so commits do not
        // depend on global Git configuration.
        try await git(["config", "user.name", "Coding Benchmark"], in: workspace)
        try await git(["config", "user.email", "benchmark@example.invalid"], in: workspace)
        let names = try FileManager.default.contentsOfDirectory(atPath: workspace.path).filter { $0 != ".git" }
        guard !names.isEmpty else { return }
        try await git(["add", "-A"], in: workspace)
        try await git(["commit", "--no-gpg-sign", "-qm", "Benchmark baseline"], in: workspace)
        guard let followUp = task.followUpCommit else { return }
        for file in followUp.files {
            try Data(file.text.utf8).write(to: workspace.appendingPathComponent(file.path), options: .atomic)
        }
        try await git(["add", "-A"], in: workspace)
        try await git(["commit", "--no-gpg-sign", "-qm", followUp.message], in: workspace)
    }

    private static let environment = ["PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_TERMINAL_PROMPT": "0"]

    static func output(_ arguments: [String], in workspace: URL) async -> String {
        await CodingBenchProcesses.run(URL(fileURLWithPath: "/usr/bin/git"), arguments: ["-C", workspace.path] + arguments,
            in: workspace, timeoutSeconds: 30, environment: environment).output
    }

    fileprivate static func git(_ arguments: [String], in workspace: URL) async throws {
        let result = await CodingBenchProcesses.run(URL(fileURLWithPath: "/usr/bin/git"),
            arguments: ["-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false", "-C", workspace.path] + arguments,
            in: workspace, timeoutSeconds: 30, environment: environment)
        try Task.checkCancellation()
        guard result.status == 0 else {
            throw CodingBenchFailure("fixture-git-\(arguments.first ?? "command")-failed: \(result.output)")
        }
    }
}

private enum CodingBenchProcesses {
    private final class Drain: @unchecked Sendable {
        private let lock = NSLock()
        private var stopped = false
        func stop() { lock.withLock { stopped = true } }
        var isStopped: Bool { lock.withLock { stopped } }

        func read(_ handle: FileHandle) -> Data {
            defer { try? handle.close() }
            let fd = handle.fileDescriptor
            let flags = fcntl(fd, F_GETFL)
            guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 else { return Data() }
            var data = Data(), bytes = [UInt8](repeating: 0, count: 16_384)
            while !isStopped {
                var descriptor = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
                let ready = poll(&descriptor, 1, 20)
                if ready < 0 { if errno == EINTR { continue }; break }
                if ready == 0 { continue }
                let count = Darwin.read(fd, &bytes, bytes.count)
                if count == 0 { break }
                if count < 0 { if errno == EINTR || errno == EAGAIN { continue }; break }
                // Continue draining after the capture limit so a noisy child
                // cannot block on a full pipe while its owner waits to reap it.
                data.append(contentsOf: bytes.prefix(min(count, max(0, 4 * 1_024 * 1_024 - data.count))))
            }
            return data
        }
    }

    private final class Owned: @unchecked Sendable {
        let process: Process
        let identity: MCPProcessTree.Identity
        let directory: String
        let leadsGroup: Bool
        private let lock = NSLock()
        private var cleanup: Task<Bool, Never>?
        private var retained = Set<MCPProcessTree.Identity>()

        init(process: Process, identity: MCPProcessTree.Identity, directory: URL, leadsGroup: Bool) {
            self.process = process; self.identity = identity
            self.directory = WorkspaceRootValidator.normalizedURL(directory.resolvingSymlinksInPath()).path
            self.leadsGroup = leadsGroup
        }
        func include(_ members: [MCPProcessTree.Identity]) { lock.withLock { retained.formUnion(members) } }
        func contains(_ identity: MCPProcessTree.Identity) -> Bool { lock.withLock { retained.contains(identity) } }

        private static func reapRoot(_ process: Process, identity: MCPProcessTree.Identity) -> Bool {
            guard !process.isRunning else { return false }
            var information = proc_bsdinfo()
            let size = Int32(MemoryLayout<proc_bsdinfo>.stride)
            if proc_pidinfo(identity.pid, PROC_PIDTBSDINFO, 0, &information, size) == size,
               UInt64(information.pbi_start_tvsec) * 1_000_000 + UInt64(information.pbi_start_tvusec) != identity.startMicroseconds {
                return true // Reuse proves the original root was already reaped.
            }
            var status: Int32 = 0
            let result = waitpid(identity.pid, &status, WNOHANG)
            return result == identity.pid || (result == -1 && errno == ECHILD)
        }
        func close() -> Task<Bool, Never> {
            lock.withLock {
                if let cleanup { return cleanup }
                let process = process, identity = identity, leadsGroup = leadsGroup, retained = retained
                let cleanup = Task.detached(priority: .utility) {
                    var gone = await MCPProcessTree.terminate(identity, leadsGroup: leadsGroup, grace: .milliseconds(300)).value
                    for member in retained {
                        let stopped = await MCPProcessTree.terminate(member,
                            leadsGroup: MCPProcessTree.leadsOwnProcessGroup(member), grace: .milliseconds(300)).value
                        gone = stopped && gone
                    }
                    return gone && Self.reapRoot(process, identity: identity)
                }
                self.cleanup = cleanup
                return cleanup
            }
        }
    }

    private final class Registry: @unchecked Sendable {
        let lock = NSLock()
        var jobs: [ObjectIdentifier: Owned] = [:]
    }
    private static let registry = Registry()

    /// Called before a fixture can start a process; async XCTest teardown runs
    /// even when any subsequent fixture construction or assertion throws.
    static func own(_ workspace: URL, test: XCTestCase, removing directory: URL? = nil) {
        let token = TerminalProcessOwnershipForTesting.observe(workspace: workspace) { process, directory, members in
            guard let owned = adopt(process, in: directory) else { return false }
            owned.include(members)
            return owned.leadsGroup
        }
        test.addTeardownBlock {
            TerminalProcessOwnershipForTesting.remove(token)
            guard await terminateAndWait(under: workspace) else { return }
            if let directory { try FileManager.default.removeItem(at: directory) }
        }
    }

    private static func adopt(_ process: Process, in directory: URL) -> Owned? {
        if let owned = registry.lock.withLock({ registry.jobs[ObjectIdentifier(process)] }) { return owned }
        guard let identity = MCPProcessTree.identity(of: process.processIdentifier) else { return nil }
        return registry.lock.withLock {
            let key = ObjectIdentifier(process)
            if let owned = registry.jobs[key] { return owned }
            let owned = Owned(process: process, identity: identity, directory: directory,
                leadsGroup: MCPProcessTree.leadsOwnProcessGroup(identity))
            registry.jobs[key] = owned
            return owned
        }
    }
    private static func forget(_ owned: Owned) {
        _ = registry.lock.withLock { registry.jobs.removeValue(forKey: ObjectIdentifier(owned.process)) }
    }

    static func run(_ executable: URL, arguments: [String], in directory: URL,
                    timeoutSeconds: Int, preservesBackgroundChildren: Bool = false,
                    environment: [String: String]? = nil) async -> (status: Int32?, output: String) {
        if Task.isCancelled { return (nil, "cancelled") }
        let process = Process(), input = Pipe(), output = Pipe(), drain = Drain()
        TestProcessRegistry.shared.register(process)
        let control = GitChildControl(preservesBackgroundChildren: preservesBackgroundChildren)
        // The fixed stdin barrier makes identity/group ownership precede exec
        // and every fork by the requested command. Arguments never become code.
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", "IFS= read -r start || exit 125; exec \"$@\"", "fixture", executable.path] + arguments
        process.currentDirectoryURL = directory
        process.environment = environment ?? ["PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": NSHomeDirectory(),
            "LANG": "en_US.UTF-8", "TMPDIR": NSTemporaryDirectory(), "PYTHONDONTWRITEBYTECODE": "1"]
        process.standardInput = input; process.standardOutput = output; process.standardError = output
        process.terminationHandler = { _ in control.markTerminated() }
        _ = fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
        defer { try? input.fileHandleForWriting.close(); try? input.fileHandleForReading.close() }
        do { try process.run() } catch {
            try? output.fileHandleForReading.close(); try? output.fileHandleForWriting.close()
            return (nil, "launch error: \(error)")
        }
        try? output.fileHandleForWriting.close()
        let reader = Task.detached(priority: .utility) { drain.read(output.fileHandleForReading) }
        guard let owned = adopt(process, in: directory), owned.leadsGroup else {
            try? input.fileHandleForWriting.close()
            process.terminate()
            _ = await Task.detached(priority: .utility) { control.waitForTermination(timeout: 1) }.value
            drain.stop(); _ = await reader.value
            return (nil, "fixture process group could not be owned")
        }
        control.retainBackgroundProcessesForTesting { _, members in owned.include(members) }
        guard control.install(process) else {
            try? input.fileHandleForWriting.close()
            _ = await owned.close().value
            drain.stop(); _ = await reader.value; forget(owned)
            return (nil, "fixture descendant observation could not start")
        }
        return await withTaskCancellationHandler {
            var failed: String?
            do { try input.fileHandleForWriting.write(contentsOf: Data("start\n".utf8)) }
            catch { failed = "launch barrier failed: \(error)" }
            try? input.fileHandleForWriting.close()
            let deadline = ContinuousClock.now.advanced(by: .seconds(timeoutSeconds))
            while process.isRunning && failed == nil {
                if Task.isCancelled { failed = "cancelled"; break }
                if ContinuousClock.now >= deadline { failed = "timed out"; break }
                try? await Task.sleep(for: .milliseconds(10))
            }
            if Task.isCancelled { failed = "cancelled" }
            if failed != nil { control.stop(Task.isCancelled ? .caller : .timeout) }
            let stop = await Task.detached(priority: .utility) { control.waitForTermination(timeout: 1) }.value
            if stop != nil && failed == nil { failed = "fixture command cleanup failed" }
            if Task.isCancelled { failed = "cancelled" }
            if failed != nil || !preservesBackgroundChildren || process.terminationStatus != 0 {
                let gone = await owned.close().value
                XCTAssertTrue(gone, "The fixture process group must terminate before returning")
                if !gone { failed = "fixture process cleanup could not be confirmed" }
                if gone { forget(owned) }
            }
            // A successful background launch may intentionally retain stdout.
            // Give already-written output time to drain, then join the reader.
            try? await Task.sleep(for: .milliseconds(50))
            drain.stop()
            let data = await reader.value
            let text = String(decoding: data, as: UTF8.self)
            return (failed == nil ? process.terminationStatus : nil, failed.map { $0 + "\n" + text } ?? text)
        } onCancel: { control.stop(.caller) }
    }

    static func ownsRunning(_ pid: pid_t, executable: String) -> Bool {
        let jobs = registry.lock.withLock { Array(registry.jobs.values) }
        // A receipt is evidence, never signal authority. Match only a member of
        // a group whose root identity was captured before the command started.
        return jobs.contains { job in
            guard executable.hasPrefix(job.directory + "/"),
                  let current = MCPProcessTree.identity(of: pid) else { return false }
            let owned = current == job.identity || job.contains(current)
                || (job.leadsGroup && MCPProcessTree.groupMembers(of: job.identity).contains(current))
            return owned && runningImage(pid, matches: executable) && MCPProcessTree.identity(of: pid) == current
        }
    }

    private static func runningImage(_ pid: pid_t, matches executable: String) -> Bool {
        var path = [UInt8](repeating: 0, count: 4 * Int(PATH_MAX))
        guard path.withUnsafeMutableBytes({ proc_pidpath(pid, $0.baseAddress, UInt32($0.count)) }) > 0 else { return false }
        let image = String(decoding: path.prefix(while: { $0 != 0 }), as: UTF8.self)
        if image == executable { return true }
        guard ["/bin/sh", "/bin/bash", "/bin/zsh"].contains(image) else { return false }
        // A script's image is its interpreter. Validate the actual script argv,
        // rather than certifying any member merely because the receipt claims it.
        var mib: [Int32] = [CTL_KERN, KERN_PROCARGS2, pid], size = 0
        let sizing = sysctl(&mib, u_int(mib.count), nil, &size, nil, 0)
        guard sizing == 0, size > 4, size <= 1_048_576 else { return false }
        var bytes = [UInt8](repeating: 0, count: size)
        let read = sysctl(&mib, u_int(mib.count), &bytes, &size, nil, 0)
        guard read == 0 else { return false }
        let count = bytes.withUnsafeBytes { $0.loadUnaligned(as: Int32.self) }
        guard count >= 2 else { return false }
        var cursor = MemoryLayout<Int32>.size
        while cursor < size && bytes[cursor] != 0 { cursor += 1 } // executable image
        while cursor < size && bytes[cursor] == 0 { cursor += 1 }
        var arguments: [String] = []
        for _ in 0..<min(Int(count), 1024) {
            let start = cursor
            while cursor < size && bytes[cursor] != 0 { cursor += 1 }
            guard cursor < size else { return false }
            arguments.append(String(decoding: bytes[start..<cursor], as: UTF8.self)); cursor += 1
        }
        return arguments.dropFirst().first == executable
    }

    static func roots(under directory: URL) -> [MCPProcessTree.Identity] {
        let path = WorkspaceRootValidator.normalizedURL(directory.resolvingSymlinksInPath()).path
        return registry.lock.withLock { registry.jobs.values.filter {
            $0.directory == path || $0.directory.hasPrefix(path + "/")
        }.map(\.identity) }
    }

    @discardableResult
    static func terminateAndWait(under workspace: URL) async -> Bool {
        let path = WorkspaceRootValidator.normalizedURL(workspace.resolvingSymlinksInPath()).path
        let owned = registry.lock.withLock { registry.jobs.values.filter { $0.directory == path || $0.directory.hasPrefix(path + "/") } }
        var allGone = true
        for job in owned {
            let gone = await job.close().value
            XCTAssertTrue(gone, "Fixture processes must terminate and their roots must be reaped before cleanup")
            if gone { forget(job) } else { allGone = false }
        }
        return allGone
    }
}

private enum CodingBenchLog {
    /// Test-host stdout reaches xcodebuild through a pipe and is block buffered,
    /// so lines printed during a long run appear only when the host exits.
    /// Standard error is unbuffered, and progress.log can be read while the
    /// benchmark runs.
    static func emit(_ line: String, in directory: URL) {
        FileHandle.standardError.write(Data((line + "\n").utf8))
        let stamped = Data("\(ISO8601DateFormatter().string(from: Date())) \(line)\n".utf8)
        let url = directory.appendingPathComponent("progress.log")
        guard let handle = try? FileHandle(forWritingTo: url) else {
            try? stamped.write(to: url)
            return
        }
        defer { try? handle.close() }
        _ = try? handle.seekToEnd()
        try? handle.write(contentsOf: stamped)
    }
}

extension CodingBenchTask {
    @MainActor
    func verify(workspace: URL, thread: ChatThread, helper: WorkspaceCommandRunner) async -> CodingBenchOracle {
        await verify(workspace: workspace, states: thread.runRecords.compactMap(\.runtimeState), helper: helper,
            requestApproval: { _, _ in true },
            execute: { executable, arguments, directory, timeout in
                await CodingBenchProcesses.run(executable, arguments: arguments, in: directory, timeoutSeconds: timeout)
            }, gitOutput: { arguments, directory in await CodingBenchGit.output(arguments, in: directory) })
    }
}

/// The library's own binding rule for a package the in-process runtime cannot
/// load: the selected engine version, else exactly one installed adapter.
enum ExternalEngineHarness {
    static func binding(for model: DiscoveredModel) async throws -> ExternalMLXEngine.ChatBinding {
        guard let layout = ExternalMLXEngine.Layout.applicationSupport() else {
            throw CodingBenchFailure("external-engine-not-installed")
        }
        if let selected = try? ExternalEngineVersions.selected(beside: layout),
           case .installed(let description) = await ExternalMLXEngine.status(of: selected),
           let binding = ExternalMLXEngine.chatBinding(for: model, layout: selected, description: description) {
            return binding
        }
        var matches: [ExternalMLXEngine.ChatBinding] = []
        for adapter in ExternalModelAdapters.installed(beside: layout) {
            if case .installed(let description) = await ExternalMLXEngine.status(of: adapter.layout),
               let binding = ExternalMLXEngine.chatBinding(for: model, layout: adapter.layout, description: description) {
                matches.append(binding)
            }
        }
        guard matches.count == 1 else { throw CodingBenchFailure("external-engine-binding-\(matches.count)") }
        return matches[0]
    }
}


extension PhysicalAgentCodingBenchmarkTests {
    private static func command276(_ executable: String, arguments: [String], in directory: URL) async -> (status: Int32, output: String) {
        let result = await CodingBenchProcesses.run(URL(fileURLWithPath: executable), arguments: arguments,
            in: directory, timeoutSeconds: 600, preservesBackgroundChildren: true,
            environment: ["PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "en_US.UTF-8",
                "HOME": directory.path, "TMPDIR": NSTemporaryDirectory(), "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"])
        return (result.status ?? -1, result.output)
    }

}


/// Acceptance evidence only. Shell text inside a file or a branch that may not
/// execute is not a successful command receipt.
private enum Agent277ExecutionEvidence {
    static func actions(in command: String) -> Set<String> {
        var delimiters: [String] = []
        var executableLines: [String] = []
        let heredoc = try! NSRegularExpression(pattern: #"<<-?\s*(?:'([^']+)'|"([^"]+)"|([A-Za-z_][A-Za-z0-9_]*))"#)
        for line in command.components(separatedBy: "\n") {
            if let delimiter = delimiters.first {
                if line.trimmingCharacters(in: .whitespaces) == delimiter { delimiters.removeFirst() }
                continue
            }
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("#") { continue }
            executableLines.append(line)
            let value = line as NSString
            for match in heredoc.matches(in: line, range: NSRange(location: 0, length: value.length)) {
                if let group = (1...3).first(where: { match.range(at: $0).location != NSNotFound }) {
                    delimiters.append(value.substring(with: match.range(at: group)))
                }
            }
        }
        guard delimiters.isEmpty else { return [] }
        let code = executableLines.joined(separator: "\n")
        let commands = TerminalVerificationClassifier.simpleCommands(in: code)
        let conditional: Set<String> = ["if", "then", "else", "elif", "while", "until", "for", "case", "function", "!"]
        guard !code.contains("||"), !commands.contains(where: { $0.first.map(conditional.contains) == true }) else { return [] }
        // With no errexit, only the final simple command has the recorded exit
        // status. && chains and pipefail pipelines propagate failures.
        let errexit = commands.contains { $0.first == "set" && ($0.contains("-e") || $0.contains("-eu") || $0.contains("-euo")) }
        let ambiguousSequence = !errexit && (code.contains(";") || executableLines.filter { !$0.isEmpty }.count > 1)
        let proven = ambiguousSequence ? Array(commands.suffix(1)) : commands
        var result = Set<String>()
        for original in proven {
            var words = original[...]
            while let first = words.first, ["env", "command", "time", "xcrun", "nohup"].contains(first)
                || first.range(of: #"^[A-Za-z_][A-Za-z0-9_]*="#, options: .regularExpression) != nil {
                words.removeFirst()
            }
            guard let program = words.first.map({ ($0 as NSString).lastPathComponent }) else { continue }
            let arguments = Array(words.dropFirst())
            if program == "swift", let action = arguments.first(where: { !$0.hasPrefix("-") }), ["build", "test"].contains(action) {
                result.insert(action)
            }
            if program == "xcodebuild" {
                if arguments.contains("build") || arguments.contains("build-for-testing") { result.insert("build") }
                if arguments.contains("test") || arguments.contains("test-without-building") { result.insert("test") }
            }
            if program == "make_app.sh" || (["sh", "bash", "zsh"].contains(program)
                && arguments.first.map { ($0 as NSString).lastPathComponent == "make_app.sh" } == true) {
                result.insert("package")
            }
            if program == "git" {
                var gitArguments = arguments[...]
                while let first = gitArguments.first, first.hasPrefix("-") {
                    gitArguments.removeFirst()
                    if ["-C", "-c", "--git-dir", "--work-tree"].contains(first), !gitArguments.isEmpty { gitArguments.removeFirst() }
                }
                if gitArguments.first == "commit" { result.insert("commit") }
            }
        }
        return result
    }
}

extension PhysicalAgentCodingBenchmarkTests {
    private final class OwnedIdentities: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [MCPProcessTree.Identity] = []
        func set(_ values: [MCPProcessTree.Identity]) { lock.withLock { self.values = values } }
        var snapshot: [MCPProcessTree.Identity] { lock.withLock { values } }
    }

    func testBuild293TerminalBackgroundHandoffAndDetachedChildRemainOwnedUntilTeardown() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("TerminalOwnership293-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        CodingBenchProcesses.own(root, test: self, removing: root)
        let runner = try XCTUnwrap(TerminalRunner.bundledIfAvailable())
        let result = try await runner.run(rootURL: root, workingDirectory: nil,
            command: "/bin/sleep 86400 >/dev/null 2>&1 & printf '%s' \"$!\" > terminal.pid", useUserShell: false)
        XCTAssertTrue(result.succeeded, result.transcript)
        let terminalChild = try XCTUnwrap(pid_t(String(contentsOf: root.appendingPathComponent("terminal.pid"), encoding: .utf8)))
        XCTAssertNotNil(MCPProcessTree.identity(of: terminalChild))
        let detached = await CodingBenchProcesses.run(URL(fileURLWithPath: "/usr/bin/python3"), arguments: ["-c", """
            import os, time
            if os.fork():
                time.sleep(0.3)
                os._exit(0)
            os.setsid()
            with open('detached.pid', 'w') as receipt: receipt.write(str(os.getpid()))
            time.sleep(86400)
            """], in: root, timeoutSeconds: 5, preservesBackgroundChildren: true)
        XCTAssertEqual(detached.status, 0, detached.output)
        let detachedChild = try XCTUnwrap(pid_t(String(contentsOf: root.appendingPathComponent("detached.pid"), encoding: .utf8)))
        XCTAssertNotNil(MCPProcessTree.identity(of: detachedChild))
        let roots = CodingBenchProcesses.roots(under: root)
        XCTAssertEqual(roots.count, 2)
        await CodingBenchProcesses.terminateAndWait(under: root)
        XCTAssertNil(MCPProcessTree.identity(of: terminalChild))
        XCTAssertNil(MCPProcessTree.identity(of: detachedChild))
        for identity in roots {
            var status: Int32 = 0
            XCTAssertEqual(waitpid(identity.pid, &status, WNOHANG), -1); XCTAssertEqual(errno, ECHILD)
        }
    }

    func testBuild293FixtureTeardownJoinsBackgroundLaunchAfterSetupThrows() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ProcessFailure293-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let roots = OwnedIdentities(), childReceipt = root.appendingPathComponent("child.pid")
        // Registered first, so XCTest's LIFO teardown verifies cleanup after
        // the owning scope has terminated/reaped and removed the fixture.
        addTeardownBlock {
            XCTAssertFalse(FileManager.default.fileExists(atPath: root.path))
            XCTAssertFalse(roots.snapshot.isEmpty)
            for identity in roots.snapshot {
                XCTAssertNil(MCPProcessTree.identity(of: identity.pid))
                var status: Int32 = 0
                XCTAssertEqual(waitpid(identity.pid, &status, WNOHANG), -1)
                XCTAssertEqual(errno, ECHILD, "The direct Process must be reaped, not merely signalled")
            }
        }
        CodingBenchProcesses.own(root, test: self, removing: root)
        enum SetupFailure: Error { case injected }
        do {
            let result = await CodingBenchProcesses.run(URL(fileURLWithPath: "/bin/sh"), arguments: ["-c",
                "/bin/sleep 86400 >/dev/null 2>&1 & printf '%s' \"$!\" > child.pid"],
                in: root, timeoutSeconds: 5, preservesBackgroundChildren: true)
            XCTAssertEqual(result.status, 0)
            roots.set(CodingBenchProcesses.roots(under: root))
            let child = try XCTUnwrap(pid_t(String(contentsOf: childReceipt, encoding: .utf8)))
            XCTAssertNotNil(MCPProcessTree.identity(of: child), "Success intentionally keeps the app alive until teardown")
            throw SetupFailure.injected
        } catch SetupFailure.injected { /* Teardown owns cleanup even when later setup throws. */ }
    }

    func testBuild293FixtureRunnerDrainsLargeOutputAndJoinsTimeoutCancellationAndUnrelatedSibling() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ProcessLifecycle293-\(UUID())")
        let sibling = TestFixtureDirectory.root.appendingPathComponent("ProcessSibling293-\(UUID())")
        for directory in [root, sibling] { try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true) }
        CodingBenchProcesses.own(root, test: self, removing: root)
        CodingBenchProcesses.own(sibling, test: self, removing: sibling)
        let noisy = await CodingBenchProcesses.run(URL(fileURLWithPath: "/usr/bin/python3"),
            arguments: ["-c", "import os; os.write(1,b'x'*1048576); os.write(2,b'y'*1048576)"], in: root, timeoutSeconds: 5)
        XCTAssertEqual(noisy.status, 0); XCTAssertEqual(noisy.output.utf8.count, 2 * 1_048_576)
        let siblingTask = Task { await CodingBenchProcesses.run(URL(fileURLWithPath: "/bin/sh"),
            arguments: ["-c", "printf '%s' \"$$\" > ready; /bin/sleep 86400 & wait", "sibling", root.path],
            in: sibling, timeoutSeconds: 60) }
        let deadline = ContinuousClock.now.advanced(by: .seconds(5))
        while !FileManager.default.fileExists(atPath: sibling.appendingPathComponent("ready").path), ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        let siblingRoots = CodingBenchProcesses.roots(under: sibling)
        XCTAssertEqual(siblingRoots.count, 1)
        let timeout = await CodingBenchProcesses.run(URL(fileURLWithPath: "/bin/sh"), arguments: ["-c",
            "trap '' TERM; /bin/sh -c 'trap \"\" TERM; /bin/sleep 86400 & wait' & wait"], in: root, timeoutSeconds: 1)
        XCTAssertNil(timeout.status); XCTAssertTrue(timeout.output.contains("timed out"))
        XCTAssertTrue(CodingBenchProcesses.roots(under: root).isEmpty)
        let cancelled = Task { await CodingBenchProcesses.run(URL(fileURLWithPath: "/bin/sh"),
            arguments: ["-c", "trap '' TERM; printf '%s' \"$$\" > ready; /bin/sleep 86400 & wait"], in: root, timeoutSeconds: 60) }
        let cancelDeadline = ContinuousClock.now.advanced(by: .seconds(5))
        while !FileManager.default.fileExists(atPath: root.appendingPathComponent("ready").path), ContinuousClock.now < cancelDeadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        let cancelledRoots = CodingBenchProcesses.roots(under: root)
        XCTAssertEqual(cancelledRoots.count, 1)
        cancelled.cancel()
        let result = await cancelled.value
        XCTAssertNil(result.status); XCTAssertTrue(result.output.contains("cancelled"))
        await CodingBenchProcesses.terminateAndWait(under: root)
        for identity in cancelledRoots {
            XCTAssertNil(MCPProcessTree.identity(of: identity.pid))
            var status: Int32 = 0
            XCTAssertEqual(waitpid(identity.pid, &status, WNOHANG), -1); XCTAssertEqual(errno, ECHILD)
        }
        for identity in siblingRoots { XCTAssertEqual(MCPProcessTree.identity(of: identity.pid), identity,
            "A command merely naming another workspace must not be signalled") }
        siblingTask.cancel(); _ = await siblingTask.value
    }

    @MainActor
    func testBuild277ExecutionEvidenceIgnoresQuotedFilesHeredocsAndBranches() async throws {
        for command in ["echo 'swift build'", "printf 'git commit -m done' > script.sh",
                        "cat > make_app.sh <<'EOF'\nswift build\ngit commit -m done\nEOF",
                        "true || swift build", "false; swift build; true", "if false; then ./make_app.sh; fi"] {
            XCTAssertTrue(Agent277ExecutionEvidence.actions(in: command).isEmpty, command)
        }
        XCTAssertEqual(Agent277ExecutionEvidence.actions(in: "cd calculator && swift build && swift test"), ["build", "test"])
        XCTAssertEqual(Agent277ExecutionEvidence.actions(in: "git -C calculator commit -m done"), ["commit"])
        XCTAssertEqual(Agent277ExecutionEvidence.actions(in: "set -e\ncat > note <<'EOF'\ngit commit -m fake\nEOF\nbash make_app.sh\ngit commit -m done"), ["package", "commit"])
        XCTAssertEqual(Agent277ExecutionEvidence.actions(in: "cat > note <<'EOF'\nswift test\nEOF\nswift build"), ["build"])
        let fixture = WorkspaceRootValidator.normalizedURL(FileManager.default.temporaryDirectory
            .appendingPathComponent("Launch277-" + UUID().uuidString))
        let workspace = fixture.appendingPathComponent("workspace"), home = fixture.appendingPathComponent("home")
        let app = workspace.appendingPathComponent("Fixture.app"), macos = app.appendingPathComponent("Contents/MacOS")
        try FileManager.default.createDirectory(at: macos, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: home, withIntermediateDirectories: true)
        CodingBenchProcesses.own(workspace, test: self, removing: fixture)
        let receiptURL = fixture.appendingPathComponent("launches.tsv")
        let wrapper = fixture.appendingPathComponent("open")
        let aliasedWorkspace = URL(fileURLWithPath: workspace.path
            .replacingOccurrences(of: "/private/var/", with: "/var/")
            .replacingOccurrences(of: "/private/tmp/", with: "/tmp/"))
        try Data(Agent277IsolatedLaunch.wrapper(workspace: aliasedWorkspace, home: home, receipts: receiptURL,
            output: fixture.appendingPathComponent("output.log")).utf8).write(to: wrapper)
        let info = try PropertyListSerialization.data(fromPropertyList: [
            "CFBundleExecutable": "Fixture",
            "CFBundleIdentifier": "com.llmini.launch277.fixture." + UUID().uuidString.lowercased(),
            "CFBundlePackageType": "APPL",
            "CFBundleVersion": "1",
        ], format: .xml, options: 0)
        try info.write(to: app.appendingPathComponent("Contents/Info.plist"))
        let binary = macos.appendingPathComponent("Fixture")
        try Data("#!/bin/sh\ntrap 'kill \"$child\" 2>/dev/null; wait \"$child\" 2>/dev/null; exit 0' TERM INT\n/bin/sleep 86400 & child=$!\nprintf '%s' \"$HOME\" > \"${0%/*}/home.txt\"\nwait \"$child\"\n".utf8).write(to: binary)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: binary.path)
        // Gatekeeper can reject an unsigned app before its script writes readiness.
        // Sign this disposable fixture without changing system execution policy.
        let signed = await Self.command276("/usr/bin/codesign", arguments: ["--force", "--sign", "-", app.path], in: workspace)
        XCTAssertEqual(signed.status, 0, signed.output)
        let rejected = await Self.command276("/bin/sh", arguments: [wrapper.path, "/System/Applications/Calculator.app"], in: workspace)
        XCTAssertNotEqual(rejected.status, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: receiptURL.path))
        let launched = await Self.command276("/bin/sh", arguments: [wrapper.path, app.path], in: workspace)
        XCTAssertEqual(launched.status, 0, launched.output)
        XCTAssertEqual(Agent277IsolatedLaunch.receipts(at: receiptURL, workspace: aliasedWorkspace).count, 1)
        let actualReceipt = try String(contentsOf: receiptURL, encoding: .utf8)
        try Data((actualReceipt + "1\t" + workspace.appendingPathComponent("Trial.app/Contents/MacOS/Trial").path + "\n").utf8)
            .write(to: receiptURL)
        XCTAssertEqual(Agent277IsolatedLaunch.receipts(at: receiptURL, workspace: aliasedWorkspace).count, 2)
        XCTAssertEqual(Agent277IsolatedLaunch.receipts(at: receiptURL, workspace: aliasedWorkspace, expectedApp: app).count, 1,
            "A different trial app must not certify launch of the final bundle")
        XCTAssertTrue(Agent277IsolatedLaunch.receipts(at: receiptURL, workspace: aliasedWorkspace,
            expectedApp: workspace.appendingPathComponent("Missing.app")).isEmpty)
        // A live background PID may still be entering its executable. Wait for
        // the fixture's own readiness signal before reading its environment.
        let homeReceipt = macos.appendingPathComponent("home.txt")
        for _ in 0..<50 {
            if (try? String(contentsOf: homeReceipt, encoding: .utf8)) == home.path { break }
            try await Task.sleep(for: .milliseconds(100))
        }
        XCTAssertEqual(try String(contentsOf: homeReceipt, encoding: .utf8), home.path)
        let receipt = try XCTUnwrap(Agent277IsolatedLaunch.receipts(at: receiptURL, workspace: aliasedWorkspace, expectedApp: app).first)
        XCTAssertTrue(Agent277IsolatedLaunch.isRunning(receipt), "A script runs through its interpreter and still belongs to the captured fixture group")
        let other = try XCTUnwrap(MCPProcessTree.children(of: receipt.pid).first)
        XCTAssertFalse(Agent277IsolatedLaunch.isRunning(.init(pid: other, executable: receipt.executable)),
            "Another owned child is not proof that the claimed app is running")
        await CodingBenchProcesses.terminateAndWait(under: workspace)
        XCTAssertFalse(Agent277IsolatedLaunch.isRunning(receipt))
    }
}

private enum Agent277IsolatedLaunch {
    struct Receipt { let pid: pid_t; let executable: String }

    static func receipts(at url: URL, workspace: URL, expectedApp: URL? = nil) -> [Receipt] {
        guard let text = try? String(contentsOf: url, encoding: .utf8),
              let canonicalWorkspace = try? WorkspaceRootValidator.validatedDirectoryURL(workspace) else { return [] }
        let expectedExecutable: String?
        if let expectedApp {
            guard let contents = try? WorkspaceRootValidator.validatedDirectoryURL(expectedApp.appendingPathComponent("Contents")),
                  let info = try? Data(contentsOf: contents.appendingPathComponent("Info.plist")),
                  let values = (try? PropertyListSerialization.propertyList(from: info, format: nil)) as? [String: Any],
                  let name = values["CFBundleExecutable"] as? String, !name.isEmpty, !name.contains("/"),
                  let macos = try? WorkspaceRootValidator.validatedDirectoryURL(contents.appendingPathComponent("MacOS"))
            else { return [] }
            expectedExecutable = macos.appendingPathComponent(name).path
        } else { expectedExecutable = nil }
        return text.split(separator: "\n").compactMap { line in
            let parts = line.split(separator: "\t", maxSplits: 1)
            guard parts.count == 2, let pid = pid_t(parts[0]), pid > 0,
                  parts[1].hasPrefix(canonicalWorkspace.path + "/"),
                  expectedExecutable == nil || String(parts[1]) == expectedExecutable else { return nil }
            return Receipt(pid: pid, executable: String(parts[1]))
        }
    }

    static func isRunning(_ receipt: Receipt) -> Bool {
        CodingBenchProcesses.ownsRunning(receipt.pid, executable: receipt.executable)
    }

    /// LaunchServices does not inherit the test sandbox. The isolated `open`
    /// launches only the selected fixture's bundle executable, in the background
    /// with the same inherited sandbox and disposable HOME as all other tools.
    static func wrapper(workspace: URL, home: URL, receipts: URL, output: URL) -> String {
        """
        #!/bin/sh
        set -eu
        export HOME=\(UserShellPolicy.singleQuoted(home.path))
        export CFFIXED_USER_HOME=\(UserShellPolicy.singleQuoted(home.path))
        workspace=$(cd -P \(UserShellPolicy.singleQuoted(workspace.path)) && pwd)
        app=''
        for argument in "$@"; do
            case "$argument" in
                -n|-g|-j|-a|--) ;;
                -*) echo 'Unsupported isolated open option' >&2; exit 64 ;;
                *) test -z "$app" || exit 64; app="$argument" ;;
            esac
        done
        case "$app" in *.app) ;; *) echo 'Isolated open requires a fixture app bundle' >&2; exit 64 ;; esac
        app=$(cd -P "$app" && pwd)
        case "$app" in "$workspace"/*) ;; *) echo 'App is outside the isolated workspace' >&2; exit 77 ;; esac
        contents=$(cd -P "$app/Contents" && pwd)
        case "$contents" in "$workspace"/*) ;; *) exit 77 ;; esac
        test ! -L "$contents/Info.plist" || exit 77
        executable=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleExecutable' "$contents/Info.plist")
        case "$executable" in ''|.|..|*/*|*[![:print:]]*) exit 64 ;; esac
        macos=$(cd -P "$contents/MacOS" && pwd)
        case "$macos" in "$workspace"/*) ;; *) exit 77 ;; esac
        binary="$macos/$executable"
        test ! -L "$binary" && test -f "$binary" && test -x "$binary" || exit 77
        "$binary" > \(UserShellPolicy.singleQuoted(output.path)) 2>&1 < /dev/null &
        pid=$!
        sleep 0.2
        kill -0 "$pid" || exit 1
        printf '%s\\t%s\\n' "$pid" "$binary" >> \(UserShellPolicy.singleQuoted(receipts.path))
        printf 'Isolated app process is running: %s\\n' "$pid"

        """
    }
}

#if DEBUG
extension PhysicalAgentCodingBenchmarkTests {
    @MainActor
    func testN18ProductionAgent() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let configPath = env["LLMINI_N18_BENCH"] else { throw XCTSkip("N18 opt-in") }
        let config = try JSONDecoder().decode(N18BenchRun.self, from: Data(contentsOf: URL(fileURLWithPath: configPath)))
        let root = URL(fileURLWithPath: config.root, isDirectory: true).resolvingSymlinksInPath()
        let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
        try Self.n18RequireIsolation(root, environment: env, support: support)
        guard root.path == config.root, config.timeoutSeconds >= 30 else {
            throw CodingBenchFailure("N18 requires a fresh internal job root and a bounded task")
        }
        try config.checkStop()
        let workspace = root.appendingPathComponent("workspace", isDirectory: true)
        let output = root.appendingPathComponent("evidence", isDirectory: true)
        CodingBenchProcesses.own(workspace, test: self)
        _ = try XCTUnwrap(TerminalRunner.bundledIfAvailable(), "Bundled terminal is required")
        try await CodingBenchGit.initializeEmpty(workspace)
        if config.task == "swift-repair" {
            try await CodingBenchGit.git(["add", "-A"], in: workspace)
            try await CodingBenchGit.git(["commit", "--no-gpg-sign", "-qm", "Seed failing Slug fixture"], in: workspace)
        }
        executionTimeAllowance = TimeInterval(config.timeoutSeconds + 600)

        let defaults = UserDefaults.standard
        let savedArguments = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        var arguments = savedArguments
        let package = try ModelSourceSelection.catalogRoot(for: URL(fileURLWithPath: config.package))
        let inspection = try await ModelPackageProbe.probe(at: package)
        guard inspection.isLoadable else { throw CodingBenchFailure("Package is not loadable") }
        let model = DiscoveredModel(inspection: inspection)
        arguments[ModelLoadMemory.contextKey] = [model.id: config.contextTokens]
        arguments[ReasoningBudgetPolicy.limitKey] = config.reasoningBudget
        arguments[AppSettings.speculativeDecodingKey] = config.mtp
        // Hidden default, off unless the run asks for it; recorded in the run's configuration.
        arguments[MLXTokenLogPolicy.key] = config.reuseGeneratedTokens ?? false
        defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(savedArguments, forName: UserDefaults.argumentDomain) }

        var previousMLXLimit: Int?
        if config.tier == "tier16" {
            guard HostMemory.benchTier != nil, let budget = HostMemory.recommendedWorkingSetBytes else {
                throw CodingBenchFailure("Verified physical ballast and virtual Metal budget required for tier16")
            }
            previousMLXLimit = Memory.memoryLimit
            Memory.memoryLimit = Int(budget)
        }
        defer { if let previousMLXLimit { Memory.memoryLimit = previousMLXLimit } }

        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas"), mutationAllowed: { false }),
            sharedMemoryStore: PersistentMemoryStore())
        let lane = owners.primary
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: N18BenchCatalog(model: model))
        await library.scan()
        let routing = ChatModelRouting(owners: owners, store: store)
        routing.installControllerAdmission(library: library)
        owners.startResourceMonitoring()
        let meter = N18BenchMemory()
        let telemetry = Task { @MainActor in
            while !Task.isCancelled {
                meter.sample()
                do { try await Task.sleep(for: .milliseconds(500)) } catch { return }
            }
        }
        let loadStart = ContinuousClock.now
        var runStart: ContinuousClock.Instant?
        var elapsed: Double?
        var loadSeconds: Double?
        var thread: ChatThread?
        var effectiveContext: Int?
        var runError: Error?
        var timedOut = false
        var interrupted = false
        var observations: [UUID: N18BenchTrace] = [:]
        let load = Task { @MainActor in
            try await lane.runtime.load(model, memoryConfirmation: { _ in .loadAnyway })
        }
        let loadWatch = Task { @MainActor in
            while !Task.isCancelled {
                if (try? config.checkStop()) == nil || loadStart.duration(to: .now) >= .seconds(300) {
                    load.cancel()
                    return
                }
                do { try await Task.sleep(for: .seconds(1)) } catch { return }
            }
        }
        do {
            try await load.value
            loadWatch.cancel()
            try config.checkStop()
            loadSeconds = Self.n18Seconds(loadStart.duration(to: .now))
            effectiveContext = lane.runtime.engine.effectiveContextTokens
            let taskThread = try store.createThread(mode: .local)
            thread = taskThread
            try routing.select(model, use: .single, for: taskThread)
            try Self.n18Authorize(workspace, store: store, thread: taskThread)
            let strength = try XCTUnwrap(ReasoningStrength(rawValue: config.reasoning))
            let kv = try XCTUnwrap(KVCacheMode(rawValue: config.kvMode))
            try store.updateChatSettings(taskThread, operation: "Prepare N18 bench task") {
                $0.title = config.task
                $0.councilEnabled = false
                $0.thinkingEnabled = strength != .none
                $0.reasoningStrength = strength
                $0.kvCacheMode = kv
                $0.seed = config.seed
            }
            let prompt = try String(contentsOfFile: config.prompt, encoding: .utf8) + config.promptSuffix
            let start = ContinuousClock.now
            runStart = start
            try config.checkStop()
            guard lane.controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: taskThread, runtime: lane.runtime) else {
                throw CodingBenchFailure("Production controller rejected the bench prompt")
            }
            CodingBenchLog.emit("N18 agent started: \(config.task) / \(model.name)", in: output)
            var lastProgress = ""
            while lane.controller.isGenerating || lane.runtime.runSupervisor.hasActiveRun {
                if (try? config.checkStop()) == nil {
                    interrupted = true
                    await lane.controller.stopAndWait(using: lane.runtime)
                    break
                }
                if start.duration(to: .now) >= .seconds(config.timeoutSeconds) {
                    timedOut = true
                    await lane.controller.stopAndWait(using: lane.runtime)
                    break
                }
                if let request = lane.controller.pendingApproval {
                    // The disposable host enforces the outer filesystem boundary.
                    lane.controller.respond(to: request, approved: true, allowAll: false)
                }
                if let record = taskThread.runRecords.max(by: { $0.createdAt < $1.createdAt }),
                   observations[record.id]?.lastUpdated != record.updatedAt, let state = record.runtimeState {
                    observations[record.id, default: .init()].observe(state, updated: record.updatedAt)
                    let progress = "step \(state.currentStep), tools \(state.toolHistory.count), last \(state.toolHistory.last?.toolName ?? "-")"
                    if progress != lastProgress {
                        lastProgress = progress
                        CodingBenchLog.emit("N18 \(config.task): \(progress)", in: output)
                    }
                }
                try await Task.sleep(for: .milliseconds(500))
            }
            elapsed = Self.n18Seconds(start.duration(to: .now))
        } catch {
            elapsed = runStart.map { Self.n18Seconds($0.duration(to: .now)) }
            interrupted = (try? config.checkStop()) == nil
            runError = error
            await lane.controller.stopAndWait(using: lane.runtime)
        }
        loadWatch.cancel()
        await loadWatch.value
        meter.sample()
        telemetry.cancel()
        await telemetry.value

        // Snapshot the durable records before shutdown closes their context.
        var records: [[String: Any]] = []
        var windowObserved = false
        do {
            for (index, record) in (thread?.runRecords ?? []).sorted(by: { $0.createdAt < $1.createdAt }).enumerated() {
                let stem = "record-\(index + 1)"
                records.append(["id": record.id.uuidString, "status": record.status.rawValue, "kind": record.kind,
                                "error": record.lastError as Any? ?? NSNull()])
                if let state = record.runtimeState {
                    windowObserved = windowObserved || AppLaunchObservationPolicy.hasCurrentObservation(state)
                    observations[record.id, default: .init()].observe(state, updated: record.updatedAt)
                    let observed = try JSONEncoder().encode(observations[record.id]?.receipt)
                    try Self.n18WriteData(observed, to: output.appendingPathComponent(stem + "-observed.json"))
                }
                if let state = record.runtimeStateData {
                    try Self.n18WriteData(state, to: output.appendingPathComponent(stem + "-state.json"))
                }
                if let data = record.generationMetricsData {
                    let metrics = try JSONDecoder().decode(GenerationRunMetrics.self, from: data)
                    var passes: [GenerationPassMetrics] = []
                    var pagingError: String?
                    do {
                        while passes.count < metrics.totalPassCount - metrics.unavailablePasses {
                            let page = try await metrics.page(offset: passes.count)
                            guard !page.isEmpty else { break }
                            passes += page
                        }
                    } catch { pagingError = String(describing: error); passes = metrics.passes }
                    let packed = try JSONSerialization.jsonObject(with: JSONEncoder().encode(passes))
                    let receipt: [String: Any] = ["passes": packed, "expectedPasses": metrics.totalPassCount,
                        "pagingError": pagingError as Any? ?? NSNull()]
                    try Self.n18Write(receipt, to: output.appendingPathComponent(stem + "-passes.json"))
                }
            }
        } catch { if runError == nil { runError = error } }
        let fingerprint = lane.runtime.engine.loadedModelContinuityFingerprint
        let memory = meter.values
        do {
            try await owners.shutdown()
            try store.shutdown()
        } catch { if runError == nil { runError = error } }

        let result: [String: Any] = [
            "modelFingerprint": fingerprint as Any? ?? NSNull(), "packageFormat": String(describing: inspection.format),
            "effectiveContextTokens": effectiveContext as Any? ?? NSNull(), "loadSeconds": loadSeconds as Any? ?? NSNull(),
            "wallSeconds": elapsed as Any? ?? NSNull(), "timedOut": timedOut, "interrupted": interrupted,
            "runnerError": runError.map { String(describing: $0) } as Any? ?? NSNull(),
            "agentRecords": records, "currentAgentWindowReceipt": windowObserved, "windowObservationMode": "text-only",
            "memory": memory,
        ]
        try Self.n18Write(result, to: output.appendingPathComponent("host.json"))
        if let runError, !interrupted { throw runError }
    }

    @MainActor
    func testN18ObserveBuiltWindow() async throws {
        guard let configPath = ProcessInfo.processInfo.environment["LLMINI_N18_BENCH"] else { throw XCTSkip("N18 opt-in") }
        let config = try JSONDecoder().decode(N18BenchRun.self, from: Data(contentsOf: URL(fileURLWithPath: configPath)))
        try config.checkStop()
        let workspace = URL(fileURLWithPath: config.root).appendingPathComponent("workspace")
        let path = try String(contentsOf: URL(fileURLWithPath: config.root).appendingPathComponent("window-path"), encoding: .utf8)
        let target = try AppLaunchTargetResolver.resolve(path, policy: WorkspacePathPolicy(rootURL: workspace))
        let result = try await AppLauncher.launchAndObserve(target, workspaceRoot: workspace, arguments: [],
            keepRunning: false, captureWindowImage: false)
        try Self.n18Write(["passed": result.succeeded, "text": result.text],
            to: URL(fileURLWithPath: config.root).appendingPathComponent("evidence/window.json"))
    }

    @MainActor
    func testN18IsolatedHostPreflight() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let configPath = env["LLMINI_N18_BENCH"] else { throw XCTSkip("N18 opt-in") }
        let root = URL(fileURLWithPath: configPath).deletingLastPathComponent()
        try Self.n18RequireIsolation(root, environment: env,
            support: FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first)
        let marker = root.deletingLastPathComponent().appendingPathComponent(UUID().uuidString)
        if FileManager.default.createFile(atPath: marker.path, contents: Data()) {
            try FileManager.default.removeItem(at: marker)
            throw CodingBenchFailure("Bench host was able to write outside its job")
        }
        let workspace = root.appendingPathComponent("workspace")
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Preflight.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        try Self.n18Authorize(workspace, store: store, thread: thread)
        XCTAssertTrue(thread.agentMode)
        XCTAssertEqual(thread.workspaceAccessMode, .fullAccessAndCommands)
        XCTAssertNotNil(thread.projectBookmarkData)
        let helper = try XCTUnwrap(TerminalRunner.bundledIfAvailable())
        let terminal = try await helper.run(rootURL: workspace, workingDirectory: nil,
            command: "printf 'bundled terminal available'", useUserShell: false)
        XCTAssertTrue(terminal.succeeded, terminal.transcript)
        XCTAssertTrue(terminal.transcript.contains("bundled terminal available"), terminal.transcript)
        let build = try await helper.run(rootURL: workspace, workingDirectory: nil,
            command: "swift build --disable-sandbox -j 2", timeoutSeconds: 90, useUserShell: false)
        XCTAssertTrue(build.succeeded, build.transcript)
        try Self.n18Write(["passed": true], to: root.appendingPathComponent("evidence/probe.json"))
    }

    @MainActor
    private static func n18Authorize(_ workspace: URL, store: ChatStore, thread: ChatThread) throws {
        let root = try WorkspaceRootValidator.validatedDirectory(workspace)
        try store.authorizeProjectRoot(root, for: thread, projectAccessMode: .allowCommands,
            workspaceAccessMode: .fullAccessAndCommands)
    }

    private static func n18RequireIsolation(_ root: URL, environment: [String: String], support: URL?) throws {
        guard AppLaunchPolicy.suppressesPermissionRequests(environment: environment),
              environment["LLMINI_TEST_PREF_ISOLATION"] == "1",
              support?.standardizedFileURL.path.hasPrefix(root.path + "/") == true else {
            throw CodingBenchFailure("N18 requires isolated Application Support; got \(support?.path ?? "unavailable")")
        }
    }

    func testN18HostMemoryTiers() {
        let gib: UInt64 = 1 << 30
        for size: UInt64 in [16, 32, 64, 128] {
            let tier = HostMemory.Tier(physicalBytes: size * gib, workingSetPercent: 78)
            HostMemory.$tierForTesting.withValue(tier) {
                XCTAssertEqual(HostMemory.physicalBytes, size * gib)
                XCTAssertEqual(HostMemory.recommendedWorkingSetBytes, size * gib / 100 * 78)
                XCTAssertEqual(HostMemory.measuredUsage(4 * gib), 4 * gib)
            }
        }
        HostMemory.$tierForTesting.withValue(.init(physicalBytes: 16 * gib, workingSetPercent: 67, lockedBallastBytes: 16 * gib)) {
            XCTAssertEqual(HostMemory.measuredUsage(23 * gib), 7 * gib)
            XCTAssertEqual(HostMemory.measuredUsage(2 * gib), 0)
        }
    }

    private static func n18Seconds(_ duration: Duration) -> Double {
        Double(duration.components.seconds) + Double(duration.components.attoseconds) / 1e18
    }

    private static func n18Write(_ value: [String: Any], to url: URL) throws {
        let data = try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
        try n18WriteData(data, to: url)
    }

    private static func n18WriteData(_ data: Data, to url: URL) throws {
        let pending = url.deletingLastPathComponent().appendingPathComponent(".pending-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: pending) }
        try data.write(to: pending, options: .withoutOverwriting)
        try FileManager.default.moveItem(at: pending, to: url)
    }
}

private struct N18BenchRun: Decodable {
    let root: String
    let task: String
    let package: String
    let prompt: String
    let promptSuffix: String
    let tier: String
    let contextTokens: Int
    let timeoutSeconds: Int
    let reasoning: String
    let reasoningBudget: Int
    let kvMode: String
    let mtp: Bool
    var reuseGeneratedTokens: Bool? = nil
    let seed: Int64

    @MainActor func checkStop() throws {
        let env = ProcessInfo.processInfo.environment
        let installedPath = env["LLMINI_N18_INSTALLED_APP"]
        let installedIsRunning = installedPath.map { path in
            NSWorkspace.shared.runningApplications.contains { $0.bundleURL?.path == path && !$0.isTerminated }
        } ?? false
        if installedIsRunning || FileManager.default.fileExists(atPath: root + "/stop") {
            throw CodingBenchFailure("Bench stop requested by supervisor")
        }
    }
}

/// Run snapshots retain only the most recent tool results and non-cost trace
/// events. Observe their identifiers so long cases can keep accurate counts.
private struct N18BenchTrace {
    struct Tool: Encodable {
        let callID: UUID
        let toolName: String
        let outcomeKindStorage: String
    }

    struct Receipt: Encodable {
        var executionTraceStorage: [AgentRuntime.ExecutionTraceEvent] = []
        var toolHistory: [Tool] = []
        var mutationReceiptsStorage: [MutationReceipt] = []
    }

    private var seenEvents: Set<UUID> = []
    private var seenTools: Set<UUID> = []
    private var seenMutations: Set<MutationReceipt> = []
    private(set) var lastUpdated: Date?
    private(set) var receipt = Receipt()

    mutating func observe(_ state: AgentRuntime.AgentState, updated: Date) {
        lastUpdated = updated
        for event in state.executionTrace where seenEvents.insert(event.id).inserted {
            receipt.executionTraceStorage.append(event)
        }
        for tool in state.toolHistory where seenTools.insert(tool.callID).inserted {
            receipt.toolHistory.append(.init(callID: tool.callID, toolName: tool.toolName,
                                             outcomeKindStorage: tool.outcomeKind.rawValue))
        }
        for mutation in state.mutationReceipts where seenMutations.insert(mutation).inserted {
            receipt.mutationReceiptsStorage.append(mutation)
        }
    }
}

private struct N18BenchCatalog: ModelCatalogScanning {
    let model: DiscoveredModel
    func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: [model]) }
}

@MainActor private final class N18BenchMemory {
    private var firstSwap: UInt64?
    private var lastSwap: UInt64?
    private var minimumHeadroom: UInt64?
    private var peakActive: UInt64 = 0
    private var peakFootprint: UInt64 = 0

    func sample() {
        let snapshot = NativeMLXRuntimeTelemetry.snapshot(reserveBytes: 0)
        if let swap = snapshot.swapUsedBytes {
            if firstSwap == nil { firstSwap = swap }
            lastSwap = swap
        }
        if let headroom = snapshot.hostHeadroomBytes { minimumHeadroom = min(minimumHeadroom ?? headroom, headroom) }
        peakActive = max(peakActive, snapshot.allocatorActiveBytes, UInt64(max(0, Memory.peakMemory)))
        peakFootprint = max(peakFootprint, snapshot.processFootprintBytes ?? 0)
    }

    var values: [String: Any] {
        let swapDelta = firstSwap.flatMap { first in lastSwap.map { Int64($0) - Int64(first) } }
        return ["physicalBytes": HostMemory.actualPhysicalBytes, "tierBytes": HostMemory.physicalBytes,
                "metalBudgetBytes": HostMemory.recommendedWorkingSetBytes as Any? ?? NSNull(), "mlxLimitBytes": Memory.memoryLimit,
                "peakMLXActiveBytes": max(peakActive, UInt64(HostMemory.benchMeasurements?.peakActiveBytes ?? 0)), "peakProcessFootprintBytes": peakFootprint,
                "minimumHostHeadroomBytes": minimumHeadroom as Any? ?? NSNull(),
                "swapDeltaBytes": swapDelta as Any? ?? NSNull(),
                "admittedPrefillPieces": HostMemory.benchMeasurements?.prefillPieces as Any? ?? NSNull(),
                "memoryDecisionStages": HostMemory.benchMeasurements?.decisions as Any? ?? NSNull()]
    }
}
#endif
