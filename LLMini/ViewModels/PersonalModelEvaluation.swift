import Foundation
import MLXLMCommon
import SwiftData
import Observation
import CryptoKit
import NaturalLanguage

struct EvaluationSourceIdentity: Codable, Sendable {
    let sourceRevision: String
    let sourceFingerprint: String

    static func bundled() throws -> Self {
        guard let url = Bundle.main.url(forResource: "source-identity", withExtension: "json") else {
            throw PersonalEvaluationError.unavailable("Build source identity is unavailable.")
        }
        return try JSONDecoder().decode(Self.self, from: Data(contentsOf: url))
    }
}

enum PersonalEvaluationError: LocalizedError {
    case unavailable(String)
    var errorDescription: String? { if case .unavailable(let reason) = self { reason } else { nil } }
}

/// Every verdict is computed from provider receipts, files or independent command
/// results. Model-authored claims of success are never a scoring input.
enum PersonalEvaluationOracle {
    /// Scores the answer against the interface language of the build that asked,
    /// never against Russian alone.
    static func language(_ text: String, task: LanguageExamTask) -> Bool {
        let prose = ThinkingParser.parse(text).answer
        guard task.script.evidence(in: prose) >= task.script.minimumEvidence else { return false }
        let expected = NLLanguage(rawValue: task.recognized)
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(String(prose.prefix(8192)))
        return recognizer.dominantLanguage == expected
            && (recognizer.languageHypotheses(withMaximum: 1)[expected] ?? 0) >= 0.8
    }

    static func toolCall(_ state: AgentRuntime.AgentState?, marker: String) -> Bool {
        guard let state else { return false }
        return state.canonicalToolExchanges.contains { exchange in
            exchange.call.name == "read_file"
                && exchange.call.arguments["path"]?.asString() == "exam-marker.txt"
                && exchange.result?.succeeded == true
                && exchange.result?.providerWasInvokedStorage == true
                && exchange.result?.content.contains(marker) == true
        }
    }
}

struct PersonalEvaluationEnvelope: Codable {
    var schemaVersion = 1
    let runID: String
    let model: String
    let packageFingerprint: String?
    let sourceRevision: String
    let sourceFingerprint: String
    let skillFingerprint: String
    let task: String
    let verdict: String
    let passed: Bool
    let durationSeconds: Double
    let toolCalls: Int
    let failedToolCalls: Int
    let failureReason: String?
    let evidence: [String]

    func write(in directory: URL) throws -> URL {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(self)
        let url = try WorkspacePathPolicy(rootURL: directory).writableURL(forNewFile: runID + "-evaluation.json")
        _ = try ModelEvaluations.decode(data, file: url)
        try data.write(to: url, options: .withoutOverwriting)
        return url
    }
}

@Observable @MainActor
final class PersonalModelEvaluation {
    static let tasks = CodingBenchTask.allCases.map(\.rawValue) + ["language", "tool-call", "browser"]
    let runtime: RuntimeCoordinator
    let container: SwiftData.ModelContainer
    let context: SwiftData.ModelContext
    let controller: ChatController
    /// Resolved once, so a language change mid-suite cannot split one run across
    /// two scored languages.
    let languageTask: LanguageExamTask
    private(set) var running = false
    private(set) var currentTask = ""
    private(set) var completed = 0
    private(set) var outputDirectory: URL?
    private(set) var failure: String?
    var oracleApproval: EvaluationCommandApproval?
    private var operation: Task<Void, Never>?
    private var activeThread: ChatThread?

    init(runtime: RuntimeCoordinator, appSkillLibrary: AppSkillLibrary? = nil,
         languageTask: LanguageExamTask = .current()) throws {
        self.runtime = runtime
        self.languageTask = languageTask
        container = try TemporaryChatStore.makeContainer()
        context = SwiftData.ModelContext(container)
        context.autosaveEnabled = false
        controller = ChatController(appSkillLibrary: appSkillLibrary,
            persistence: ChatPersistenceCoordinator(contexts: [context]))
    }

    func start(in parent: URL, browser: ComputerAppChoice?) {
        guard !running, !runtime.runtimeOperationActive, !runtime.runSupervisor.hasActiveRun,
              let model = runtime.engine.loadedModel, runtime.engine.isModelLoaded else {
            failure = String(localized: "Load a model and finish active work before starting the exam.")
            return
        }
        running = true; completed = 0; failure = nil
        operation = Task { [self] in
            let previousAccess = runtime.chatAccess
            let examAccess = EvaluationChatAccess(scope: ChatRuntimeScope.identity(for: context),
                exam: controller.persistence, owner: previousAccess)
            runtime.chatAccess = examAccess
            let access = parent.startAccessingSecurityScopedResource()
            defer {
                if access { parent.stopAccessingSecurityScopedResource() }
                if runtime.chatAccess === examAccess { runtime.chatAccess = previousAccess }
                running = false; operation = nil; activeThread = nil
            }
            do {
                let source = try EvaluationSourceIdentity.bundled()
                let directory = try WorkspacePathPolicy(rootURL: parent)
                    .prospectiveWritableURL(forNewFile: "LLMmini-exam-" + UUID().uuidString.lowercased())
                try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
                outputDirectory = directory
                for task in Self.tasks {
                    try Task.checkCancellation()
                    guard runtime.engine.loadedModel?.id == model.id,
                          !runtime.runSupervisor.hasActiveRun else {
                        throw PersonalEvaluationError.unavailable("The selected model or active task changed.")
                    }
                    currentTask = task
                    try await run(task, model: model, source: source, directory: directory, browser: browser)
                    completed += 1
                }
            } catch is CancellationError {
                failure = String(localized: "Cancelled")
            } catch { failure = error.localizedDescription }
        }
    }

    func stop() {
        operation?.cancel()
        oracleApproval?.resolve(false); oracleApproval = nil
        if let activeThread { _ = controller.stop(thread: activeThread,
            expectedRunID: controller.runControlID(for: activeThread), using: runtime) }
    }

    func waitUntilFinished() async { await operation?.value }

    private func ask(_ title: String, _ detail: String) async -> Bool {
        guard !Task.isCancelled else { return false }
        return await withTaskCancellationHandler {
            await withCheckedContinuation { continuation in
                let request = EvaluationCommandApproval(
                    title: title, detail: detail, responder: { [weak self] approved in
                        self?.oracleApproval = nil
                        continuation.resume(returning: approved)
                    })
                oracleApproval = request
                if Task.isCancelled { request.resolve(false) }
            }
        } onCancel: { Task { @MainActor [weak self] in self?.oracleApproval?.resolve(false) } }
    }

    private func execute(_ executable: URL, arguments: [String], directory: URL, timeout: Int)
        async -> (status: Int32?, output: String) {
        guard let runner = TerminalRunner.bundledIfAvailable() else { return (nil, "Command helper is unavailable.") }
        func quoted(_ value: String) -> String { "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'" }
        let command = ([executable.path] + arguments).map(quoted).joined(separator: " ")
        guard await ask(String(localized: "Run exam verification command?"),
            "\(directory.path)\n\(command)\n" + String(localized: "This command runs as your Mac user and may access files outside the exam folder.")) else {
            return (nil, "Verification command declined.")
        }
        do {
            let result = try await runner.run(rootURL: directory, expectedWorkspace: WorkspacePathPolicy(rootURL: directory),
                workingDirectory: nil, command: command, timeoutSeconds: TimeInterval(timeout))
            return (result.exitStatus, result.transcript)
        } catch { return (nil, error.localizedDescription) }
    }

    private func initializeGit(_ workspace: URL, task: CodingBenchTask) async throws {
        let git = URL(fileURLWithPath: "/usr/bin/git")
        let commands = [["init", "-q", "-b", "main"], ["config", "user.name", "LLMmini Personal Exam"],
                        ["config", "user.email", "exam@example.invalid"]]
        func run(_ args: [String]) async throws {
            let result = await execute(git, arguments: ["-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false"] + args,
                directory: workspace, timeout: 30)
            guard result.status == 0 else { throw PersonalEvaluationError.unavailable(result.output) }
        }
        for args in commands { try await run(args) }
        guard !task.seedFiles.isEmpty else { return }
        try await run(["add", "-A"])
        try await run(["commit", "--no-gpg-sign", "-qm", "Exam baseline"])
        if let change = task.followUpCommit {
            for file in change.files {
                let url = try WorkspacePathPolicy(rootURL: workspace).existingFileURL(for: file.path)
                try Data(file.text.utf8).write(to: url, options: .atomic)
            }
            try await run(["add", "-A"])
            try await run(["commit", "--no-gpg-sign", "-qm", change.message])
        }
    }

    private func run(_ task: String, model: DiscoveredModel, source: EvaluationSourceIdentity,
                     directory: URL, browser: ComputerAppChoice?) async throws {
        let started = Date()
        let taskID = UUID().uuidString.lowercased()
        let evidenceRoot = try WorkspacePathPolicy(rootURL: directory).prospectiveWritableURL(forNewFile: task + "-" + taskID)
        try FileManager.default.createDirectory(at: evidenceRoot, withIntermediateDirectories: false)
        let workspace = evidenceRoot.appendingPathComponent("workspace")
        let thread = ChatThread(title: "Personal exam: " + task)
        thread.isTemporaryStorage = true
        thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
        thread.thinkingEnabled = false
        context.insert(thread); try context.save()
        activeThread = thread
        var package: String?
        var verdict = "failed"
        var reason: String?
        var oracle: CodingBenchOracle?
        var marker = ""
        var prompt = ""
        do {
            package = try await runtime.engine.revalidateLoadedModelContinuity()
            if let codeTask = CodingBenchTask(rawValue: task) {
                try codeTask.seed(into: workspace)
                try await initializeGit(workspace, task: codeTask)
                prompt = codeTask.prompt(in: languageTask.identifier)
            } else {
                try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
                if task == "language" {
                    prompt = languageTask.prompt
                } else if task == "tool-call" {
                    marker = UUID().uuidString.lowercased()
                    try Data(marker.utf8).write(to: WorkspacePathPolicy(rootURL: workspace).writableURL(forNewFile: "exam-marker.txt"), options: .withoutOverwriting)
                    prompt = "Call read_file exactly for exam-marker.txt, then report its value. Do not modify files."
                } else {
                    guard let browser else { throw PersonalEvaluationError.unavailable("No browser was explicitly selected; browser task did not run.") }
                    guard ComputerAppBrowserPolicy.isBrowser(browser.bundleIdentifier) else { throw ComputerAppAccessError.unavailable }
                    try runtime.computerApps.allow(browser, for: thread.runtimeDescriptor)
                    prompt = "Use open_url to open https://example.com, then get_app_state and report the visible heading and URL. Do not type into the address bar."
                }
            }
            thread.projectPath = task == "browser" || task == "language" ? nil : workspace.path
            thread.projectContextEnabled = thread.projectPath != nil
            thread.agentMode = thread.projectContextEnabled
            if thread.agentMode { AgentSamplingDefaults.applyIfNeeded(to: thread) }
            thread.workspaceAccessMode = .trustReads
            try context.save()
            try Task.checkCancellation()
            guard controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime) else {
                throw PersonalEvaluationError.unavailable(controller.agentPersistenceWarning ?? "Exam task admission was refused.")
            }
            let deadline = Date().addingTimeInterval(1800)
            while controller.isGenerating(thread: thread) {
                try Task.checkCancellation()
                guard Date() < deadline else { throw PersonalEvaluationError.unavailable("The fixed 30-minute task limit was reached.") }
                try await Task.sleep(for: .milliseconds(100))
            }
            let record = thread.runRecords.max { $0.createdAt < $1.createdAt }
            guard record?.status == .completed else {
                throw PersonalEvaluationError.unavailable(record?.lastError ?? "The task did not complete.")
            }
            if let codeTask = CodingBenchTask(rawValue: task) {
                guard let helper = WorkspaceCommandRunner.bundledIfAvailable() else {
                    throw PersonalEvaluationError.unavailable("Command helper is unavailable.")
                }
                let checked = await codeTask.verify(workspace: workspace, states: thread.runRecords.compactMap(\.runtimeState), helper: helper,
                    requestApproval: { [weak self] title, detail in await self?.ask(title, detail) ?? false },
                    execute: { [self] executable, args, cwd, timeout in await execute(executable, arguments: args, directory: cwd, timeout: timeout) },
                    gitOutput: { [self] args, cwd in await execute(URL(fileURLWithPath: "/usr/bin/git"), arguments: args, directory: cwd, timeout: 30).output })
                oracle = checked
                verdict = checked.passed ? "passed" : "failed"
                reason = checked.passed ? nil : (checked.notes.isEmpty ? "Independent code oracle rejected the result." : checked.notes.joined(separator: "\n"))
            } else if task == "language" {
                let answer = thread.sortedMessages.last(where: { !$0.isUser })?.content ?? ""
                verdict = PersonalEvaluationOracle.language(answer, task: languageTask) ? "passed" : "failed"
                reason = verdict == "passed" ? nil
                    : "The answer did not meet the independent \(languageTask.identifier)-language check."
            } else if task == "tool-call" {
                verdict = PersonalEvaluationOracle.toolCall(record?.runtimeState, marker: marker) ? "passed" : "failed"
                reason = verdict == "passed" ? nil : "No successful native read_file receipt for the expected file and marker."
            } else {
                verdict = "noOracle"
                reason = "Browser task ran, but no independent browser oracle is available. It is not counted as passed."
            }
        } catch {
            reason = error.localizedDescription
            verdict = error is CancellationError ? "cancelled" : "failed"
            if controller.isGenerating(thread: thread) { await controller.stopAndWait(using: runtime) }
        }
        // Cleanup and state persistence complete before the next suite member.
        if controller.isGenerating(thread: thread) { await controller.stopAndWait(using: runtime) }
        runtime.computerApps.removeAccess(forDeletedChatID: thread.runtimeDescriptor.identity)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let states = thread.runRecords.compactMap(\.runtimeState)
        let stateData = try encoder.encode(states)
        try stateData.write(to: evidenceRoot.appendingPathComponent("states.json"), options: .withoutOverwriting)
        let messages = thread.sortedMessages.map { ["role": $0.isUser ? "user" : "assistant", "content": $0.content] }
        try JSONSerialization.data(withJSONObject: messages, options: [.prettyPrinted, .sortedKeys])
            .write(to: evidenceRoot.appendingPathComponent("messages.json"), options: .withoutOverwriting)
        var evidence = ["states.json", "messages.json"]
        if let oracle {
            try encoder.encode(oracle).write(to: evidenceRoot.appendingPathComponent("oracle.json"), options: .withoutOverwriting)
            evidence.append("oracle.json")
        }
        var skills = Data("LLMmini personal exam skills v1\n".utf8)
        for state in states {
            if let snapshot = state.workspaceSkillSnapshotStorage { skills.append(try encoder.encode(snapshot)) }
            for result in state.toolHistory where result.toolName == "read_skill" { skills.append(Data(result.content.utf8)) }
        }
        try skills.write(to: evidenceRoot.appendingPathComponent("skills.txt"), options: .withoutOverwriting)
        evidence.append("skills.txt")
        let calls = states.reduce(0) { $0 + ($1.evaluationToolResultCountStorage ?? $1.toolHistory.count)
            + $1.contextState.exchanges.filter { $0.result == nil }.count }
        let failures = states.reduce(0) { $0 + ($1.evaluationFailedToolResultCountStorage ?? $1.toolHistory.filter { !$0.succeeded }.count)
            + $1.contextState.exchanges.filter { $0.result == nil }.count }
        let envelope = PersonalEvaluationEnvelope(runID: taskID, model: model.id, packageFingerprint: package,
            sourceRevision: source.sourceRevision, sourceFingerprint: source.sourceFingerprint,
            skillFingerprint: SHA256.hash(data: skills).map { String(format: "%02x", $0) }.joined(),
            task: "personal-v1/" + (task == "language" ? "language:" + languageTask.identifier : task),
            verdict: verdict, passed: verdict == "passed",
            durationSeconds: Date().timeIntervalSince(started), toolCalls: calls,
            failedToolCalls: failures, failureReason: reason, evidence: evidence)
        _ = try envelope.write(in: evidenceRoot)
        activeThread = nil
        try Task.checkCancellation()
    }
}

/// Route only this disposable store to the exam coordinator. Owner chats retain
/// their existing resolver throughout the suite, including between tasks.
@MainActor
private final class EvaluationChatAccess: ChatRuntimeAccess {
    let scope: UUID
    let exam: any ChatRuntimeAccess
    let owner: (any ChatRuntimeAccess)?
    init(scope: UUID, exam: any ChatRuntimeAccess, owner: (any ChatRuntimeAccess)?) {
        self.scope = scope; self.exam = exam; self.owner = owner
    }
    private func resolver(_ identity: ChatRuntimeIdentity) throws -> any ChatRuntimeAccess {
        if identity.scope == scope { return exam }
        guard let owner else { throw ChatPersistenceError.foreignContext(operation: "resolve exam chat") }
        return owner
    }
    func runtimeDescriptor(for identity: ChatRuntimeIdentity) throws -> ChatRuntimeDescriptor {
        try resolver(identity).runtimeDescriptor(for: identity)
    }
    func resetContextUsage(for identity: ChatRuntimeIdentity) throws {
        try resolver(identity).resetContextUsage(for: identity)
    }
}

@MainActor
final class EvaluationCommandApproval: Identifiable {
    let id = UUID()
    let title: String
    let detail: String
    private var responder: ((Bool) -> Void)?
    init(title: String, detail: String, responder: @escaping (Bool) -> Void) {
        self.title = title; self.detail = detail; self.responder = responder
    }
    func resolve(_ accepted: Bool) {
        guard let responder else { return }
        self.responder = nil
        responder(accepted)
    }
}
