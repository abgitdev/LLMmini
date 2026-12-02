import Foundation
import CryptoKit
import SwiftData
import XCTest
@testable import LLMini

final class PhysicalAgentFirstPassProbeTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    @MainActor
    func testPhysicalAgentFirstPassProducesOutput() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_FIRST_PASS_PROBE"] == "1",
              let package = environment["LLMINI_FIRST_PASS_PACKAGE"], package.hasPrefix("/"),
              let source = environment["LLMINI_FIRST_PASS_WORKSPACE"], source.hasPrefix("/"),
              let output = environment["LLMINI_FIRST_PASS_OUTPUT"], output.hasPrefix("/") else {
            throw XCTSkip("Opt in with LLMINI_FIRST_PASS_PROBE=1, a package, a workspace and an output directory")
        }
        let useWorkspaceInPlace = environment["LLMINI_FIRST_PASS_USE_WORKSPACE_IN_PLACE"] == "1"
        let requestedTimeout = Double(environment["LLMINI_FIRST_PASS_TIMEOUT_SECONDS"] ?? "") ?? 420
        let timeout = useWorkspaceInPlace ? min(max(requestedTimeout, 30), 1800) : requestedTimeout
        let allowScopedGit = useWorkspaceInPlace && environment["LLMINI_FIRST_PASS_CALCULATOR_COMMANDS"] == "1"
        executionTimeAllowance = timeout + 600
        let outputURL = URL(fileURLWithPath: output, isDirectory: true)
        try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)
        var timeline: [String] = []
        let started = Date()
        func log(_ line: String) {
            let entry = String(format: "%7.2f ", Date().timeIntervalSince(started)) + line
            timeline.append(entry)
            print("LLMINI_PROBE " + entry)
            try? Data(timeline.joined(separator: "\n").utf8)
                .write(to: outputURL.appendingPathComponent("timeline.txt"), options: .atomic)
        }

        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        guard outputURL.standardizedFileURL.path.hasPrefix(repository.appendingPathComponent(".local/verification").path + "/")
        else { throw XCTSkip("Physical probe evidence must remain in this checkout's ignored verification directory") }
        let root = outputURL.appendingPathComponent("owned-run", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        let workspace: URL
        if useWorkspaceInPlace {
            let selected = URL(fileURLWithPath: source, isDirectory: true).standardizedFileURL
            guard selected.path == source, selected.resolvingSymlinksInPath() == selected,
                  selected.path != "/", environment["LLMINI_FIRST_PASS_PROMPT_FILE"]?.hasPrefix("/") == true else {
                throw ProbeFailure("In-place work requires an exact absolute project, explicit prompt file and a separate coding probe")
            }
            workspace = selected
            let policy = WorkspacePathPolicy(rootURL: workspace)
            _ = try policy.rootNodeIdentity()
            let backup = outputURL.appendingPathComponent("workspace-before", isDirectory: true)
            try FileManager.default.createDirectory(at: backup, withIntermediateDirectories: false)
            var files: [[String: Any]] = []
            for relative in ["Package.swift", "Sources/main.swift"] {
                let file = try policy.readFile(at: relative, maximumBytes: 16 * 1_024 * 1_024)
                guard !file.isTruncated else { throw ProbeFailure("Existing source snapshot exceeds its bound") }
                let destination = backup.appendingPathComponent(relative)
                try FileManager.default.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
                try file.data.write(to: destination, options: .withoutOverwriting)
                files.append(["path": relative, "bytes": file.data.count,
                    "sha256": SHA256.hash(data: file.data).map { String(format: "%02x", $0) }.joined()])
            }
            try JSONSerialization.data(withJSONObject: ["workspace": workspace.path, "files": files,
                "cacheDirectoriesPreserved": true] as [String: Any], options: [.prettyPrinted, .sortedKeys])
                .write(to: outputURL.appendingPathComponent("workspace-before.json"), options: .withoutOverwriting)
            log("authorized in-place workspace=\(workspace.path) timeout=\(timeout); existing source snapshot retained; caches preserved")
        } else {
            workspace = root.appendingPathComponent("Test app", isDirectory: true)
            try FileManager.default.copyItem(at: URL(fileURLWithPath: source, isDirectory: true), to: workspace)
            for generated in [".build", ".swiftpm"] {
                try? FileManager.default.removeItem(at: workspace.appendingPathComponent(generated))
            }
        }

        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let persistence = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(persistence)
        let owner = ChatPersistenceCoordinator(contexts: [context])
        runtime.chatAccess = owner
        let controller = ChatController(persistence: owner)
        defer { withExtendedLifetime(persistence) {} }

        let defaults = UserDefaults.standard
        let previousArguments = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(previousArguments, forName: UserDefaults.argumentDomain) }
        let tokenLog = ProbeTokenLog()
        defer {
            let ids = tokenLog.snapshot()
            if !ids.isEmpty {
                try? Data(ids.map(String.init).joined(separator: " ").utf8)
                    .write(to: outputURL.appendingPathComponent("token-ids.txt"))
            }
        }
        var probeThread: ChatThread?
        var firstOutputAt: Double?
        var failure: Error?
        var approvalRecords: [[String: Any]] = []

        do {
            let inspection = try await engine._preflightPackageForTesting(
                at: try ModelSourceSelection.catalogRoot(for: URL(fileURLWithPath: package, isDirectory: true)))
            var model = DiscoveredModel(inspection: inspection)
            if let adapterPath = environment["LLMINI_FIRST_PASS_ADAPTER_DIRECTORY"] {
                guard adapterPath.hasPrefix("/"), environment["LLMINI_FIRST_PASS_ALLOW_PACKAGE_CODE"] == "1" else {
                    throw ProbeFailure("An isolated adapter requires an absolute path and explicit package-code opt-in")
                }
                let adapter = try ExternalModelAdapters.read(URL(fileURLWithPath: adapterPath, isDirectory: true))
                guard case .installed(let description) = await ExternalMLXEngine.status(of: adapter.layout),
                      var binding = ExternalMLXEngine.chatBinding(for: model, layout: adapter.layout, description: description),
                      binding.agent != nil else {
                    throw ProbeFailure("The isolated adapter is not installed or has no exact Agent capability")
                }
                binding.confirmed = true // explicit opt-in applies only inside this disposable host
                model.externalEngine = binding
                log("isolated adapter id=\(adapter.manifest.id) digest=\(adapter.digest)")
            } else if !inspection.isLoadable, environment["LLMINI_FIRST_PASS_ALLOW_PACKAGE_CODE"] == "1" {
                model.externalEngine = try await ExternalEngineHarness.binding(for: model)
                model.externalEngine?.confirmed = true // the owner's "Allow" for this one probe
            }
            // Argument-domain preferences stay inside this host. CFFIXED_USER_HOME
            // does not isolate reads through the owner's cfprefsd service.
            var arguments = previousArguments
            if let choice = environment["LLMINI_FIRST_PASS_PROTOCOL"], ["native", "default"].contains(choice) {
                var protocols = defaults.dictionary(forKey: DefaultToolProtocol.preferenceKey) ?? [:]
                protocols[model.id] = choice == "default"
                arguments[DefaultToolProtocol.preferenceKey] = protocols
            }
            if let budget = environment["LLMINI_FIRST_PASS_REASONING_BUDGET"].flatMap(Int.init) {
                arguments[ReasoningBudgetPolicy.key] = budget
            }
            if let tokens = environment["LLMINI_FIRST_PASS_CONTEXT"].flatMap(Int.init), tokens > 0 {
                var contexts = defaults.dictionary(forKey: ModelLoadMemory.contextKey) ?? [:]
                contexts[model.id] = tokens
                arguments[ModelLoadMemory.contextKey] = contexts
            }
            defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
            log("reasoning budget=\(ReasoningBudgetPolicy.tokens().map(String.init) ?? "off")")
            log("default protocol selected=\(DefaultToolProtocol.selected(for: model)) toolCalling=\(model.capabilities.toolCalling)")
            let fitted = ModelLoadMemory.fittedRequest(model: model, policy: .current())
            log("load start model=\(model.name) request=\(fitted.estimate.context) needsConfirmation=\(fitted.needsConfirmation) used=\(SystemMemoryMetrics.usedPhysicalBytes() ?? 0)")
            try await runtime.load(model, memoryConfirmation: { request in
                log("memory confirmation context=\(request.estimate.context) → load anyway")
                return .loadAnyway
            })
            XCTAssertTrue(engine.isModelLoaded, engine.errorMessage ?? "load failed")
            log("loaded effectiveContext=\(engine.effectiveContextTokens ?? -1) overcommit=\(engine.loadedWithMemoryOvercommit) used=\(SystemMemoryMetrics.usedPhysicalBytes() ?? 0)")

            // Optional raw token record: the id each streaming decode added, so a
            // pass that produces tokens but no text can be attributed.
            if environment["LLMINI_FIRST_PASS_TOKENS"] == "1" {
                let observed = try await engine._installTokenizerObserverForTesting { event in
                    switch event {
                    case .decoded(let ids, _, _): if let last = ids.last { tokenLog.append(last) }
                    case .incrementalDecoded(let token, _, _): if let token { tokenLog.append(token) }
                    case .eosTokenRead: break
                    }
                }
                log("tool format=\(observed.format) stop strings=\(observed.stopStrings)")
            }

            let effective = GenerationPolicy.followingModelSampling(
                GenerationPolicy.parameters(for: ChatGenerationSettings(thread: ChatDefaults.makeThread())),
                recommendation: engine.loadedModel?.capabilities.recommendedSampling)
            log("recommended=\(String(describing: engine.loadedModel?.capabilities.recommendedSampling)) architecture=\(engine.loadedModel?.architecture ?? "-") effectiveDefault t=\(effective.temperature) p=\(effective.topP) k=\(effective.topK) pp=\(effective.presencePenalty ?? 0)")

            let thread = ChatDefaults.makeThread()
            probeThread = thread
            thread.title = "First pass probe"
            thread.projectPath = workspace.resolvingSymlinksInPath().path
            thread.projectContextEnabled = true
            thread.agentMode = true
            thread.councilEnabled = false
            thread.thinkingEnabled = environment["LLMINI_FIRST_PASS_THINKING"] != "0"
            thread.workspaceAccessMode = useWorkspaceInPlace ? .fullAccessInFolder : .fullAccessAndCommands
            if model.externalEngine != nil { thread.automaticLongTaskContinuation = false }
            if let maximum = environment["LLMINI_FIRST_PASS_MAX_TOKENS"].flatMap(Int.init), maximum > 0 {
                thread.maxTokens = maximum
            }
            if environment["LLMINI_FIRST_PASS_SAMPLING"] == "recommended",
               let recommended = model.capabilities.recommendedSampling {
                if let value = recommended.temperature { thread.temperature = value }
                if let value = recommended.topP { thread.topP = value }
                if let value = recommended.topK { thread.topK = value }
            }
            if let custom = environment["LLMINI_FIRST_PASS_SAMPLING"], custom.contains("=") {
                for pair in custom.split(separator: ",") {
                    let parts = pair.split(separator: "=").map(String.init)
                    guard parts.count == 2, let value = Double(parts[1]) else { continue }
                    switch parts[0] {
                    case "t": thread.temperature = value
                    case "p": thread.topP = value
                    case "k": thread.topK = Int(value)
                    case "minp": thread.minP = value
                    case "pp": thread.presencePenalty = value
                    default: break
                    }
                }
            }
            log("sampling temperature=\(thread.temperature) topP=\(thread.topP) topK=\(thread.topK) minP=\(thread.minP) presence=\(thread.presencePenalty) thinking=\(thread.thinkingEnabled)")
            context.insert(thread)
            try context.save()

            let prompt = try environment["LLMINI_FIRST_PASS_PROMPT_FILE"].map {
                try String(contentsOfFile: $0, encoding: .utf8)
            } ?? "ПРочитай что в проекте."
            XCTAssertTrue(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime))
            let deadline = Date().addingTimeInterval(timeout)
            var lastLine = ""
            var lastHeartbeat = Date.distantPast
            while controller.isActive(thread: thread) {
                if FileManager.default.fileExists(atPath: outputURL.appendingPathComponent("operator-stop").path) {
                    log("explicit probe operator stop; joining")
                    await controller.stopAndWait(using: runtime)
                    break
                }
                if Date() >= deadline {
                    log("timeout; pausing")
                    await controller.pauseAndWait(using: runtime)
                    break
                }
                if let request = controller.pendingApproval {
                    log("approval \(request.scope)")
                    let approved: Bool
                    switch request.scope {
                    case .fileMutation, .gitRead: approved = true
                    case .gitMutation:
                        approved = allowScopedGit && Self.permitsInPlaceGitMutation(request.detail, workspace: workspace)
                    case .commandExecution:
                        let command = request.detail.components(separatedBy: "Command:").dropFirst().joined(separator: "Command:").trimmingCharacters(in: .whitespacesAndNewlines)
                        approved = useWorkspaceInPlace
                            ? Self.permitsInPlaceCommand(request.detail, workspace: workspace, allowGit: allowScopedGit)
                            : PhysicalNativeAppCreationTests.permitsCommand(request.detail, workspace: workspace)
                            || (environment["LLMINI_FIRST_PASS_ALLOW_UNITTEST"] == "1"
                                && ["python3 -m unittest discover -v", "python3 -m unittest -v", "python3 -m unittest discover"].contains(command))
                    default: approved = false
                    }
                    log("approval result=\(approved)")
                    if useWorkspaceInPlace {
                        approvalRecords.append(["scope": String(describing: request.scope),
                            "title": request.title, "detail": request.detail,
                            "approved": approved, "allowAll": false,
                            "requestID": request.id.uuidString, "runID": request.runID.uuid.uuidString,
                            "seconds": Date().timeIntervalSince(started)])
                        try JSONSerialization.data(withJSONObject: approvalRecords, options: [.prettyPrinted, .sortedKeys])
                            .write(to: outputURL.appendingPathComponent("approvals.json"), options: .atomic)
                    }
                    controller.respond(to: request, approved: approved, allowAll: false)
                }
                let label = controller.activity(for: thread)?.label ?? "-"
                let tokens = engine.liveGenerationTokenProgress.count
                let content = thread.messages.filter { $0.role == "assistant" }.map(\.content.utf8.count).reduce(0, +)
                if firstOutputAt == nil, tokens > 0 || content > 0 {
                    firstOutputAt = Date().timeIntervalSince(started)
                }
                let line = "label=\(label) tokens=\(tokens) contentBytes=\(content) phase=\(engine.phase) thermal=\(runtime.resources.thermalState.rawValue)"
                if line != lastLine || Date().timeIntervalSince(lastHeartbeat) > 10 {
                    log(line + " used=\(SystemMemoryMetrics.usedPhysicalBytes() ?? 0)")
                    lastLine = line
                    lastHeartbeat = Date()
                }
                try await Task.sleep(for: .milliseconds(250))
            }
        } catch {
            failure = error
            log("probe failure=\(error)")
        }

        // Failure is a probe result, not permission to abandon an owned model
        // or producer. Join before restoring preferences or snapshotting tokens.
        if controller.isGenerating { await controller.stopAndWait(using: runtime) }
        await engine.generationFinished()
        do { try await runtime.unload() }
        catch {
            log("unload failure=\(error)")
            if failure == nil { failure = error }
            await engine.unload()
        }
        log("cleanup joined generating=\(controller.isGenerating) loaded=\(engine.isModelLoaded)")
        if let thread = probeThread {
            let transcript = thread.messages.sorted(by: { $0.timestamp < $1.timestamp })
                .map { "### \($0.role) \($0.toolName ?? "")\n\($0.content)" }.joined(separator: "\n\n")
            try? Data(transcript.utf8).write(to: outputURL.appendingPathComponent("transcript.md"))
            for message in thread.messages.sorted(by: { $0.timestamp < $1.timestamp }) {
                log("message role=\(message.role) tool=\(message.toolName ?? "-") bytes=\(message.content.utf8.count) text=\(message.content.prefix(300).replacingOccurrences(of: "\n", with: " "))")
            }
            for (index, record) in thread.runRecords.sorted(by: { $0.createdAt < $1.createdAt }).enumerated() {
                log("run \(index + 1) status=\(record.status) error=\(record.lastError ?? "-")")
                try? record.runtimeStateData?.write(to: outputURL.appendingPathComponent("run\(index + 1)-state.json"))
            }
        }
        if let failure { throw failure }
        // External Agent text is published atomically at the terminal event;
        // the polling loop can settle before it sees that final output.
        let recordedToolOutput = probeThread?.runRecords.contains(where: {
            $0.runtimeState?.canonicalToolExchanges.contains(where: { $0.result != nil }) == true
        }) == true
        XCTAssertTrue(firstOutputAt != nil || recordedToolOutput,
            "No observed generation or canonical tool output before the probe ended")
    }

    private static func permitsInPlaceCommand(_ detail: String, workspace: URL, allowGit: Bool = false) -> Bool {
        guard detail.hasPrefix("Workspace: \(workspace.path)\n") else { return false }
        let lines = detail.components(separatedBy: "\n")
        let commands = lines.filter { $0.hasPrefix("Command: ") }
        let operations = lines.filter { $0.hasPrefix("Operation: ") }
        guard lines.filter({ $0.hasPrefix("Working directory: ") }).allSatisfy({ $0 == "Working directory: ." }),
              commands.count <= 1, operations.count <= 1 else { return false }
        if allowGit, commands.count == 1,
           operations.isEmpty || operations == ["Operation: toolchain git"] {
            let command = String(commands[0].dropFirst("Command: ".count))
            if permitsLocalGitCommand(command, workspace: workspace) { return true }
        }
        guard PhysicalNativeAppCreationTests.permitsCommand(detail, workspace: workspace) else { return false }
        if commands.isEmpty {
            return operations.count == 1
                && operations[0].range(of: #"^Operation: (?:swift|xcodebuild) (?:build|test) · [A-Za-z0-9_./ ·-]+$"#,
                                       options: .regularExpression) != nil
        }
        guard commands.count == 1 else { return false }
        let command = String(commands[0].dropFirst("Command: ".count))
        let observations: Set<String> = ["pwd", "ls", "ls -a", "ls -l", "ls -la", "ls -al", "ls -lah",
            "which swift", "which xcodebuild", "command -v swift", "command -v xcodebuild",
            "xcode-select -p", "xcrun --find swift", "uname -m", "sw_vers", "swift --version",
            "xcrun --show-sdk-path", "xcodebuild -version", "xcodebuild -showsdks",
            "git status", "git status --short", "git diff", "git diff --stat", "git diff --check",
            "git rev-parse --show-toplevel", "git rev-parse --is-inside-work-tree"]
        if observations.contains(command) { return true }
        // No shell separators, scripts, deletion, installation or publishing.
        // Build/test programs still pass through the ordinary per-command UI.
        return command.range(of: #"^(?:swift (?:build|test)|xcrun swiftc)(?: [A-Za-z0-9_./=:+-]+)*$"#,
                             options: .regularExpression) != nil
    }

    private static func permitsLocalGitCommand(_ command: String, workspace: URL) -> Bool {
        let exact: Set<String> = ["git init", "git init -b main", "git status", "git status --short",
            "git status --porcelain=v1", "git diff", "git diff --stat", "git diff --check", "git diff --cached",
            "git log", "git log --oneline", "git log -1 --oneline", "git log -5 --oneline",
            "git log --oneline -5", "git rev-parse --show-toplevel", "git rev-parse --is-inside-work-tree"]
        if exact.contains(command) { return true }
        if command.hasPrefix("git add ") {
            var paths = command.dropFirst("git add ".count).split(separator: " ").map(String.init)
            if paths.first == "--" { paths.removeFirst() }
            return validGitPaths(paths, workspace: workspace)
        }
        guard command.hasPrefix("git commit -m ") else { return false }
        let literal = String(command.dropFirst("git commit -m ".count))
        guard let quote = literal.first, ["\"", "'"].contains(String(quote)),
              literal.count >= 3, literal.last == quote else { return false }
        let message = String(literal.dropFirst().dropLast())
        return validGitMessage(message) && !message.contains(quote)
    }

    private static func validGitMessage(_ message: String) -> Bool {
        !message.trimmingCharacters(in: .whitespaces).isEmpty && message.utf8.count <= 512
            && message.rangeOfCharacter(from: CharacterSet(charactersIn: "\r\n`$;&|<>\\")) == nil
    }

    private static func validGitPaths(_ paths: [String], workspace: URL) -> Bool {
        guard (1...32).contains(paths.count), Set(paths).count == paths.count else { return false }
        let policy = WorkspacePathPolicy(rootURL: workspace)
        return paths.allSatisfy { path in
            !path.hasPrefix("/") && !path.hasPrefix("-") && path != "."
                && path.range(of: #"^[A-Za-z0-9_./-]+$"#, options: .regularExpression) != nil
                && !path.split(separator: "/").contains("..")
                && (try? policy.readFile(at: path, maximumBytes: 1)) != nil
        }
    }

    private static func permitsInPlaceGitMutation(_ detail: String, workspace: URL) -> Bool {
        guard detail.hasPrefix("Workspace: \(workspace.path)\n") else { return false }
        let lines = detail.components(separatedBy: "\n")
        let operations = lines.filter { $0.hasPrefix("Operation: ") }
        guard operations.count == 1 else { return false }
        if operations == ["Operation: commit the current staged index"] {
            let messages = lines.filter { $0.hasPrefix("Message: ") }
            return messages.count == 1 && validGitMessage(String(messages[0].dropFirst("Message: ".count)))
                && lines.contains("Git hooks, global configuration, prompts, and signing are disabled.")
        }
        let paths = lines.filter { $0.hasPrefix("• ") }.map { String($0.dropFirst(2)) }
        return operations == ["Operation: add \(paths.count) file(s)"] && validGitPaths(paths, workspace: workspace)
    }

    func testInPlaceCommandApprovalsKeepBuildsScopedAndRejectUnreviewedEffects() throws {
        let workspace = TestFixtureDirectory.root.appendingPathComponent("CommandApproval-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        func detail(_ command: String) -> String { "Workspace: \(workspace.path)\nWorking directory: .\nCommand: \(command)" }
        for command in ["swift build", "swift test", "swift build -c release", "xcrun --show-sdk-path", "git status",
                        "ls -la", "which swift", "xcode-select -p", "command -v xcodebuild"] {
            XCTAssertTrue(Self.permitsInPlaceCommand(detail(command), workspace: workspace), command)
        }
        for command in ["swift build; rm -rf .build", "rm -rf .build", "bash scripts/install.sh", "brew install swift",
                        "git push", "git config --global user.name test", "git clean -fd", "git restore ."] {
            XCTAssertFalse(Self.permitsInPlaceCommand(detail(command), workspace: workspace, allowGit: true), command)
        }
        XCTAssertFalse(Self.permitsInPlaceCommand(detail("swift build").replacingOccurrences(of: "Working directory: .", with: "Working directory: .."), workspace: workspace))
    }

    func testInPlaceGitApprovalRequiresExplicitPathsLiteralMessageAndSeparateOptIn() throws {
        let workspace = TestFixtureDirectory.root.appendingPathComponent("GitApproval-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        try Data("source".utf8).write(to: workspace.appendingPathComponent("main.swift"))
        func detail(_ command: String) -> String { "Workspace: \(workspace.path)\nWorking directory: .\nCommand: \(command)" }
        for command in ["git init", "git add main.swift", "git add -- main.swift", "git commit -m 'Implement calculator'"] {
            XCTAssertTrue(Self.permitsInPlaceCommand(detail(command), workspace: workspace, allowGit: true), command)
            XCTAssertFalse(Self.permitsInPlaceCommand(detail(command), workspace: workspace), command)
        }
        for command in ["git add .", "git add -A", "git add missing.swift", "git add ../outside.swift",
                        "git commit -am 'all'", "git commit -m 'ok'; git push", "git commit -m \"$(pwd)\""] {
            XCTAssertFalse(Self.permitsInPlaceCommand(detail(command), workspace: workspace, allowGit: true), command)
        }
        XCTAssertTrue(Self.permitsInPlaceGitMutation("Workspace: \(workspace.path)\nOperation: add 1 file(s)\nFiles:\n• main.swift", workspace: workspace))
        XCTAssertFalse(Self.permitsInPlaceGitMutation("Workspace: \(workspace.path)\nOperation: restore 1 file(s) from HEAD\nFiles:\n• main.swift", workspace: workspace))
        XCTAssertTrue(Self.permitsInPlaceGitMutation("Workspace: \(workspace.path)\nOperation: commit the current staged index\nMessage: Implement calculator\nGit hooks, global configuration, prompts, and signing are disabled.", workspace: workspace))
    }
}

private struct ProbeFailure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

private final class ProbeTokenLog: @unchecked Sendable {
    private let lock = NSLock()
    private var ids: [Int] = []
    func append(_ id: Int) { lock.withLock { if ids.count < 200_000 { ids.append(id) } } }
    func snapshot() -> [Int] { lock.withLock { ids } }
}
