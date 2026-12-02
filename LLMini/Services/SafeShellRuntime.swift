import Darwin
import Foundation
import MLXLMCommon

enum SafeShellError: Error, LocalizedError, Equatable, Sendable {
    case unavailable
    case requestTooLarge
    case timedOut(TimeInterval)
    case outputTooLarge(Int)
    case helperFailed(String)
    case invalidUTF8

    var errorDescription: String? {
        switch self {
        case .unavailable: return "Safe Shell helper is unavailable in this build."
        case .requestTooLarge: return "Safe Shell request exceeds its size limit."
        case .timedOut(let seconds): return "Command exceeded its \(Int(seconds))-second limit."
        case .outputTooLarge(let limit): return "Command output exceeds the \(limit)-byte limit."
        case .helperFailed(let message): return "Safe Shell command failed: \(message)"
        case .invalidUTF8: return "Command returned output that is not valid UTF-8 text."
        }
    }
}

enum SafeShellStream: String, Sendable {
    case standardOutput
    case standardError
}

typealias SafeShellStreamSink = @Sendable (SafeShellStream, Data) -> Void

struct SafeShellRunner: Sendable {
    static let maxRequestBytes = 64 * 1024
    static let maxStandardOutputBytes = 512 * 1024
    static let maxStandardErrorBytes = 128 * 1024
    static let defaultTimeoutSeconds: TimeInterval = 30
    static let maximumTimeoutSeconds: TimeInterval = 10 * 60

    private let helperURL: URL

    init(helperURL: URL) {
        self.helperURL = helperURL
    }

    static func bundledIfAvailable(bundle: Bundle = .main) -> SafeShellRunner? {
        let url = bundle.bundleURL
            .appendingPathComponent("Contents", isDirectory: true)
            .appendingPathComponent("MacOS", isDirectory: true)
            .appendingPathComponent("LLMiniGitSandboxHelper", isDirectory: false)
        var status = stat()
        guard Darwin.lstat(url.path, &status) == 0,
              (status.st_mode & S_IFMT) == S_IFREG,
              (status.st_mode & (S_IXUSR | S_IXGRP | S_IXOTH)) != 0
        else { return nil }
        return SafeShellRunner(helperURL: url)
    }

    func run(
        rootURL: URL,
        expectedWorkspace: WorkspacePathPolicy? = nil,
        workingDirectory: String?,
        program: SafeShellProgram,
        arguments: [String],
        timeoutSeconds: TimeInterval = defaultTimeoutSeconds,
        onStream: @escaping SafeShellStreamSink = { _, _ in }
    ) async throws -> String {
        try Task.checkCancellation()
        let invocation = try SafeShellCommandPolicy.validate(
            program: program,
            arguments: arguments
        )
        let normalizedWorkingDirectory = try SafeShellCommandPolicy
            .normalizedWorkingDirectory(workingDirectory)
        let timeout = min(max(timeoutSeconds, 1), Self.maximumTimeoutSeconds)
        let validated = try WorkspaceRootValidator.validatedDirectory(rootURL)
        if let expectedWorkspace,
           !expectedWorkspace.matchesValidatedRoot(validated) {
            throw WorkspacePathPolicyError.workspaceIdentityChanged
        }
        let request = try JSONEncoder().encode(
            SafeShellRequest(
                workspacePath: validated.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validated.device,
                    inode: validated.inode,
                    birthSeconds: validated.birthSeconds,
                    birthNanoseconds: validated.birthNanoseconds
                ),
                workingDirectory: normalizedWorkingDirectory,
                program: program,
                arguments: invocation.arguments,
                risk: invocation.risk
            )
        )
        guard request.count <= Self.maxRequestBytes else {
            throw SafeShellError.requestTooLarge
        }

        let control = GitChildControl()
        let output = try await BlockingProcessExecutor.shared.run(control: control) {
            try Self.execute(
                helperURL: helperURL,
                workspaceURL: validated.url,
                request: request,
                timeoutSeconds: timeout,
                control: control,
                onStream: onStream
            )
        }
        let current = try WorkspaceRootValidator.validatedDirectory(rootURL)
        guard current == validated else {
            throw WorkspacePathPolicyError.workspaceIdentityChanged
        }
        try Task.checkCancellation()
        return output
    }

    private static func execute(
        helperURL: URL,
        workspaceURL: URL,
        request: Data,
        timeoutSeconds: TimeInterval,
        control: GitChildControl,
        onStream: @escaping SafeShellStreamSink
    ) throws -> String {
        let process = Process()
        let input = Pipe()
        let output = Pipe()
        let errorPipe = Pipe()
        var drainsOwnReadHandles = false
        defer {
            for pipe in [input, output, errorPipe] {
                try? pipe.fileHandleForWriting.close()
                if !drainsOwnReadHandles || pipe === input { try? pipe.fileHandleForReading.close() }
            }
        }
        process.executableURL = helperURL
        process.currentDirectoryURL = workspaceURL
        process.environment = ["PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C"]
        process.standardInput = input
        process.standardOutput = output
        process.standardError = errorPipe
        process.terminationHandler = { _ in control.markTerminated() }

        try control.checkCancellationBeforeLaunch()
        control.prepareInputPipe(input)
        do {
            try process.run()
        } catch {
            if let code = WorkspacePrivacyAccess.denialCode(error) { throw WorkspaceRootValidationError.accessFailed(workspaceURL.path, code) }
            throw SafeShellError.unavailable
        }

        let stdout = GitBoundedDrain(limit: maxStandardOutputBytes, control: control)
        let stderr = GitBoundedDrain(limit: maxStandardErrorBytes, control: control)
        drainsOwnReadHandles = true
        let drains = DispatchGroup()
        drains.enter()
        DispatchQueue.global(qos: .utility).async {
            drain(
                output.fileHandleForReading,
                stream: .standardOutput,
                into: stdout,
                onStream: onStream
            )
            drains.leave()
        }
        drains.enter()
        DispatchQueue.global(qos: .utility).async {
            drain(
                errorPipe.fileHandleForReading,
                stream: .standardError,
                into: stderr,
                onStream: onStream
            )
            drains.leave()
        }

        let releaseRequest = control.install(process)
        if releaseRequest {
            control.writeRequest(request, to: input.fileHandleForWriting, timeout: timeoutSeconds)
        } else {
            try? input.fileHandleForWriting.close()
        }

        let stopReason = try control.finish(drains: drains, timeout: timeoutSeconds)
        if let stopReason {
            switch stopReason {
            case .caller: throw CancellationError()
            case .timeout: throw SafeShellError.timedOut(timeoutSeconds)
            case .outputLimit(let limit): throw SafeShellError.outputTooLarge(limit)
            case .processFailure: throw GitChildControl.CleanupFailure()
            }
        }
        guard let stdoutText = String(data: stdout.data(), encoding: .utf8),
              let stderrText = String(data: stderr.data(), encoding: .utf8)
        else { throw SafeShellError.invalidUTF8 }
        guard process.terminationReason == .exit, process.terminationStatus == 0 else {
            let detail = boundedTranscript(
                [stdoutText, stderrText]
                    .filter { !$0.isEmpty }
                    .joined(separator: "\n\n[stderr]\n")
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            )
            throw SafeShellError.helperFailed(
                detail.isEmpty ? "exit status \(process.terminationStatus)"
                    : WorkspacePrivacyAccess.isDenial(detail) ? WorkspacePrivacyAccess.guidance(for: workspaceURL.path) + "\n" + detail : detail
            )
        }
        let diagnostic = stderrText.trimmingCharacters(in: .whitespacesAndNewlines)
        if stdoutText.isEmpty {
            return diagnostic.isEmpty ? "Command completed successfully" : boundedTranscript(diagnostic)
        }
        return boundedTranscript(
            diagnostic.isEmpty ? stdoutText : stdoutText + "\n\n[stderr]\n" + diagnostic
        )
    }

    private static func drain(
        _ handle: FileHandle,
        stream: SafeShellStream,
        into buffer: GitBoundedDrain,
        onStream: @escaping SafeShellStreamSink
    ) {
        buffer.drain(handle) { onStream(stream, $0) }
    }

    private static func boundedTranscript(_ text: String) -> String {
        let limit = AgentToolbox.maxToolOutputBytes
        guard text.utf8.count > limit else { return text }
        let marker = "\n\n… command log truncated; showing beginning and end …\n\n"
        let half = max(0, (limit - marker.utf8.count) / 2)
        let head = AgentToolbox.boundedUTF8(text, maximumBytes: half)
        var tailData = Data(text.utf8.suffix(half))
        while !tailData.isEmpty, String(data: tailData, encoding: .utf8) == nil {
            tailData.removeFirst()
        }
        return head + marker + (String(data: tailData, encoding: .utf8) ?? "")
    }
}

struct SafeShellToolbox: Sendable {
    static let toolName = "run_command"

    static func runtimeError(output: String) -> AgentRuntime.ToolError? {
        let trimmed = output.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed == "Error: program is required" {
            return .missingArguments(["program"])
        }
        if trimmed.contains("blocked by Safe Shell policy") {
            return .policyRejected(
                "The command is unavailable under the current Safe Shell policy"
            )
        }
        if trimmed == "The user declined the Safe Shell command" {
            return .permissionDenied("The user declined this operation")
        }
        if trimmed.contains("Path does not exist:") {
            return .pathNotFound
        }
        return nil
    }

    let policy: WorkspacePathPolicy
    let runner: SafeShellRunner
    let requestApproval: ToolApprovalRequest
    let onEvent: ToolEventSink
    var onStream: SafeShellStreamSink = { _, _ in }

    static var toolSpecs: [ToolSpec] {
        [
            AgentToolbox.spec(
                name: toolName,
                description: "Run one workspace-bound, non-interactive command from the fixed read-only allowlist: pwd, ls, grep, head, tail, wc, plutil. Pass argv as an array; shell syntax, absolute paths, symlinks, destructive and network commands are rejected. Use the terminal tool, when it is available, for git, builds, scripts and any other command. For directory contents prefer list_files, and for finding code prefer search_code.",
                properties: [
                    "program": ["type": "string", "description": "pwd, ls, grep, head, tail, wc, or plutil"],
                    "arguments": [
                        "type": "array",
                        "description": "Command argv without the executable name. head/tail accept either -n N or -N before workspace-relative files.",
                        "items": ["type": "string"],
                    ],
                    "cwd": ["type": "string", "description": "Optional workspace-relative working directory; . or ./ means the workspace root"],
                    "timeout_seconds": ["type": "integer", "description": "1...600; defaults to 30"],
                ],
                required: ["program"]
            ),
        ]
    }

    func dispatch(arguments: [String: JSONValue]) async throws -> String {
        try await typedDispatch(arguments: arguments).payload
    }

    func typedDispatch(
        arguments: [String: JSONValue]
    ) async throws -> AgentRuntime.ToolOutcome {
        guard let programName = arguments["program"]?.asString() else {
            return await finish(
                .failed(
                    "Error: program is required",
                    error: .missingArguments(["program"])
                ),
                summary: "invalid command"
            )
        }
        let risk = SafeShellCommandPolicy.classify(programName: programName)
        guard let program = SafeShellProgram(rawValue: programName) else {
            return await finish(
                .policyRejected(
                    "Error: \(risk.rawValue) command is blocked by Safe Shell policy: \(programName)"
                ),
                summary: "blocked \(programName)"
            )
        }
        let argv = arguments["arguments"]?.asStringArray() ?? []
        let cwd = arguments["cwd"]?.asString()
        let timeout = arguments["timeout_seconds"]?.asInt().map(TimeInterval.init)
            ?? SafeShellRunner.defaultTimeoutSeconds
        let invocation: SafeShellCommandPolicy.ValidatedInvocation
        let normalizedCWD: String?
        do {
            invocation = try SafeShellCommandPolicy.validate(
                program: program,
                arguments: argv
            )
            normalizedCWD = try SafeShellCommandPolicy
                .normalizedWorkingDirectory(cwd)
            guard (1...Int(SafeShellRunner.maximumTimeoutSeconds)).contains(Int(timeout)) else {
                throw SafeShellPolicyError.invalidArguments("timeout_seconds")
            }
        } catch {
            return await finish(
                .failed(
                    "Error: \(error.localizedDescription)",
                    error: .invalidArguments(error.localizedDescription)
                ),
                summary: programName
            )
        }

        let rendered = ([programName] + invocation.arguments)
            .map(ApprovalTextSanitizer.escaped)
            .joined(separator: " ")
        let command = ApprovalTextSanitizer.escaped(ApprovalDetailReader.commandLine([programName] + invocation.arguments))
        let approved = await requestApproval(
            "Run Safe Shell command?",
            "Workspace: \(ApprovalTextSanitizer.escaped(policy.workspaceRoot.path))\n"
                + "Working directory: \(ApprovalTextSanitizer.escaped(normalizedCWD ?? "."))\n"
                + "Command: \(command)\n"
                + "Risk: read-only process execution\n"
                + "The command has a sealed stdin, controlled environment, bounded output, process-tree timeout, and one-shot approval."
        )
        try Task.checkCancellation()
        guard approved else {
            return await finish(
                .declined("The user declined the Safe Shell command"),
                summary: programName
            )
        }

        do {
            let result = try await runner.run(
                rootURL: policy.workspaceRoot,
                expectedWorkspace: policy,
                workingDirectory: normalizedCWD,
                program: program,
                arguments: invocation.arguments,
                timeoutSeconds: timeout,
                onStream: onStream
            )
            return await finish(.success(result), summary: rendered)
        } catch let error as GitChildControl.CleanupFailure {
            return await finish(error.outcome, summary: rendered)
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as SafeShellError {
            switch error {
            case .timedOut(let seconds):
                return await finish(
                    .timedOut(seconds, payload: "Error: \(error.localizedDescription)"),
                    summary: rendered
                )
            default:
                return await finish(
                    .failed(
                        "Error: \(error.localizedDescription)",
                        error: .providerFailure(error.localizedDescription)
                    ),
                    summary: rendered
                )
            }
        } catch {
            return await finish(
                .failed(
                    "Error: \(error.localizedDescription)",
                    error: .providerFailure(error.localizedDescription)
                ),
                summary: rendered
            )
        }
    }

    private func finish(
        _ outcome: AgentRuntime.ToolOutcome,
        summary: String
    ) async -> AgentRuntime.ToolOutcome {
        let bounded = AgentToolbox.boundedUTF8(
            outcome.payload,
            maximumBytes: AgentToolbox.maxToolOutputBytes
        )
        let finished = AgentRuntime.ToolOutcome(
            kind: outcome.kind,
            payload: bounded,
            error: outcome.error
        )
        await onEvent(Self.toolName, summary, finished.payload, finished.kind)
        return finished
    }
}
