import Darwin
import Foundation
import MLXLMCommon
import os

/// The coding agent's terminal.
///
/// The terminal supports shell syntax for Git, Python and chained commands.
/// A command line runs through the
/// bundled helper as `/bin/zsh -f -o pipefail -c`, starting in the workspace,
/// with stdin closed, bounded output and a process-group timeout. It is
/// host-level execution as this Mac user: nothing confines what the command
/// reads or changes. Unattended commands runs it without asking; every other
/// access mode asks for each command.
enum TerminalError: Error, LocalizedError, Equatable, Sendable {
    case unavailable
    case requestTooLarge
    case timedOut(TimeInterval, partialOutput: String)
    case outputTooLarge(Int, partialOutput: String)

    var errorDescription: String? {
        switch self {
        case .unavailable:
            return "The terminal helper is unavailable in this build."
        case .requestTooLarge:
            return "The terminal request exceeds its size limit."
        case .timedOut(let seconds, _):
            return "The command did not finish within \(Int(seconds)) seconds and was stopped with its child processes."
        case .outputTooLarge(let limit, _):
            return "The command printed more than \(limit / (1_024 * 1_024)) MB and was stopped. Redirect long output to a file, or pipe it through tail or grep."
        }
    }
}

#if DEBUG
/// Isolated test fixtures can retain ownership of intentional background
/// launches after the normal terminal command has returned successfully.
enum TerminalProcessOwnershipForTesting {
    private final class Observers: @unchecked Sendable {
        let lock = NSLock()
        var values: [UUID: (String, @Sendable (Process, URL, [MCPProcessTree.Identity]) -> Bool)] = [:]
    }
    private static let observers = Observers()

    static func observe(workspace: URL, _ observer: @escaping @Sendable (Process, URL, [MCPProcessTree.Identity]) -> Bool) -> UUID {
        let id = UUID(), path = WorkspaceRootValidator.normalizedURL(workspace.resolvingSymlinksInPath()).path
        observers.lock.withLock { observers.values[id] = (path, observer) }
        return id
    }
    static func remove(_ id: UUID) { _ = observers.lock.withLock { observers.values.removeValue(forKey: id) } }
    static func record(_ process: Process, workspace: URL, members: [MCPProcessTree.Identity] = []) -> Bool {
        let path = WorkspaceRootValidator.normalizedURL(workspace.resolvingSymlinksInPath()).path
        let callbacks = observers.lock.withLock {
            observers.values.values.filter { path == $0.0 || path.hasPrefix($0.0 + "/") }.map(\.1)
        }
        return callbacks.reduce(true) { $1(process, workspace, members) && $0 }
    }
}
#endif

struct TerminalRunner: Sendable {
    static let maximumOutputBytes = 4 * 1_024 * 1_024
    static let defaultTimeoutSeconds: TimeInterval = 600

    struct ExecutionResult: Equatable, Sendable {
        /// Standard output and standard error in the order they were written.
        let transcript: String
        let exitStatus: Int32?
        let terminationSignal: Int32?
        /// For a confined command: the sandbox profile the helper says it
        /// ran under. Nil for any other command, or when the helper could
        /// not say.
        var confinement: ProjectTerminalPolicy.Confinement? = nil

        var succeeded: Bool {
            terminationSignal == nil && exitStatus == 0
        }
    }

    private let helperURL: URL

    init(helperURL: URL) {
        self.helperURL = helperURL
    }

    static func bundledIfAvailable(bundle: Bundle = .main) -> TerminalRunner? {
        let url = bundle.bundleURL
            .appendingPathComponent("Contents", isDirectory: true)
            .appendingPathComponent("MacOS", isDirectory: true)
            .appendingPathComponent("LLMiniGitSandboxHelper", isDirectory: false)
        var status = stat()
        guard Darwin.lstat(url.path, &status) == 0,
              (status.st_mode & S_IFMT) == S_IFREG,
              (status.st_mode & (S_IXUSR | S_IXGRP | S_IXOTH)) != 0
        else { return nil }
        return TerminalRunner(helperURL: url)
    }

    func run(
        rootURL: URL,
        expectedWorkspace: WorkspacePathPolicy? = nil,
        workingDirectory: String?,
        command: String,
        timeoutSeconds: TimeInterval = defaultTimeoutSeconds,
        onStream: @escaping SafeShellStreamSink = { _, _ in },
        confinedTemporaryRoots: [URL]? = nil,
        confinedReadOnlyRoots: [URL] = [],
        useUserShell: Bool = true,
        backgroundOwner: TerminalBackgroundProcesses.Owner? = nil,
        backgroundProcesses: TerminalBackgroundProcesses = .shared
    ) async throws -> ExecutionResult {
        try Task.checkCancellation()
        try TerminalCommandPolicy.validate(command)
        let normalizedWorkingDirectory = try SafeShellCommandPolicy
            .normalizedWorkingDirectory(workingDirectory)
        let timeout = max(timeoutSeconds, 1)
        let validated = try WorkspaceRootValidator.validatedDirectory(rootURL)
        // Approval belongs to the provider's original workspace, not a new
        // directory that happens to occupy the same path after the wait.
        if let expectedWorkspace,
           !expectedWorkspace.matchesValidatedRoot(validated) {
            throw WorkspacePathPolicyError.workspaceIdentityChanged
        }
        // Only a command the user approved, or one in a mode where the user
        // chose to run everything, gets the user's own shell and variables. A
        // confined command runs without anyone having looked at it and keeps
        // the fixed environment, which holds nothing of the user's.
        let userShell = confinedTemporaryRoots == nil && useUserShell
            ? await UserShellEnvironment.shared.launch(forWorkspace: validated.url) : nil
        var terminalRequest = TerminalRequest(
            workspacePath: validated.url.path,
            workspaceIdentity: GitDirectoryIdentity(
                device: validated.device,
                inode: validated.inode,
                birthSeconds: validated.birthSeconds,
                birthNanoseconds: validated.birthNanoseconds
            ),
            workingDirectory: normalizedWorkingDirectory,
            terminalCommand: command,
            userShell: userShell,
            confinedTemporaryPaths: confinedTemporaryRoots?.map(\.path),
            confinedReadOnlyPaths: confinedTemporaryRoots == nil || confinedReadOnlyRoots.isEmpty
                ? nil : confinedReadOnlyRoots.map(\.path)
        )
        let confinementReport = confinedTemporaryRoots == nil ? nil : ConfinementReport.make()
        defer { confinementReport?.remove() }
        terminalRequest.confinedProfileReportPath = confinementReport?.url.path
        var encodedRequest = try JSONEncoder().encode(terminalRequest)
        if encodedRequest.count > SafeShellRunner.maxRequestBytes, terminalRequest.userShell != nil {
            // An environment too large for the helper request keeps the
            // fixed environment rather than refusing the command.
            terminalRequest.userShell = nil
            encodedRequest = try JSONEncoder().encode(terminalRequest)
        }
        let request = encodedRequest
        guard request.count <= SafeShellRunner.maxRequestBytes else {
            throw TerminalError.requestTooLarge
        }

        let control = GitChildControl(preservesBackgroundChildren: true)
        let owner = backgroundOwner ?? TerminalBackgroundProcesses.Owner(runID: UUID(), taskID: nil, chatID: UUID(), chatScope: nil)
#if DEBUG
        control.retainBackgroundProcessesForTesting { process, members in
            _ = TerminalProcessOwnershipForTesting.record(process, workspace: validated.url, members: members)
        }
#endif
        var result = try await BlockingProcessExecutor.shared.run(control: control) {
            try Self.execute(
                helperURL: helperURL,
                workspaceURL: validated.url,
                request: request,
                timeoutSeconds: timeout,
                control: control,
                backgroundOwner: owner, backgroundProcesses: backgroundProcesses,
                onStream: onStream
            )
        }
        if let confinementReport {
            result.confinement = confinementReport.read()
            ConfinementReport.noteFallback(result.confinement)
        }
        let current = try WorkspaceRootValidator.validatedDirectory(rootURL)
        guard current == validated else {
            throw WorkspacePathPolicyError.workspaceIdentityChanged
        }
        try Task.checkCancellation()
        return result
    }

    private static func execute(
        helperURL: URL,
        workspaceURL: URL,
        request: Data,
        timeoutSeconds: TimeInterval,
        control: GitChildControl,
        backgroundOwner: TerminalBackgroundProcesses.Owner,
        backgroundProcesses: TerminalBackgroundProcesses,
        onStream: @escaping SafeShellStreamSink
    ) throws -> ExecutionResult {
        let launch = try backgroundProcesses.beginLaunch(owner: backgroundOwner)
        control.retainBackgroundProcesses { members in
            backgroundProcesses.retain(members, owner: backgroundOwner, launchToken: launch.token)
        }
        var transfersBackground = false
        defer {
            if !transfersBackground {
                if control.stopsBackgroundOwner { _ = backgroundProcesses.terminateLaunch(launch) }
                else { _ = backgroundProcesses.terminateLaunchTree(launch) }
            }
            backgroundProcesses.finishLaunch(launch)
        }
        let process = Process()
        let input = Pipe()
        // One pipe for both streams keeps a compiler error next to the command
        // that printed it, as in a terminal window.
        let output = Pipe()
        var drainsOwnReadHandles = false
        defer {
            for pipe in [input, output] {
                try? pipe.fileHandleForWriting.close()
                if !drainsOwnReadHandles || pipe === input { try? pipe.fileHandleForReading.close() }
            }
        }
        process.executableURL = helperURL
        process.currentDirectoryURL = workspaceURL
        process.environment = [
            "PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C",
            "TMPDIR": NSTemporaryDirectory(),
        ]
        process.environment?[launch.environmentEntry.0] = launch.environmentEntry.1
        process.standardInput = input
        process.standardOutput = output
        process.standardError = output
        process.terminationHandler = { _ in control.markTerminated() }

        try control.checkCancellationBeforeLaunch()
        control.prepareInputPipe(input)
        do {
            try backgroundProcesses.launch(launch) { try process.run() }
        } catch {
            if let code = WorkspacePrivacyAccess.denialCode(error) { throw WorkspaceRootValidationError.accessFailed(workspaceURL.path, code) }
            throw TerminalError.unavailable
        }

        let observed = backgroundProcesses.observeLaunchRoot(launch, pid: process.processIdentifier)
        let transcript = TerminalOutputDrain(limit: maximumOutputBytes, control: control)
        drainsOwnReadHandles = true
        let drained = DispatchGroup()
        transcript.start(output.fileHandleForReading, drained: drained, onStream: onStream)

        let releaseRequest = control.install(process) && observed
        if !observed { control.stop(.processFailure) }
#if DEBUG
        if releaseRequest, !TerminalProcessOwnershipForTesting.record(process, workspace: workspaceURL) {
            control.stop(.processFailure)
        }
#endif
        if releaseRequest {
            control.writeRequest(request, to: input.fileHandleForWriting, timeout: timeoutSeconds,
                releaseFinalByte: { release in try backgroundProcesses.launch(launch, operation: release) })
        } else {
            try? input.fileHandleForWriting.close()
        }

        let stopReason = try control.finish(drains: drained, timeout: timeoutSeconds,
            releaseBackgroundOutput: { transcript.releaseToBackground() },
            interruptOutput: { transcript.cancel() })
        let text = String(decoding: transcript.takeData(), as: UTF8.self)
        if let stopReason {
            switch stopReason {
            case .caller:
                throw CancellationError()
            case .timeout:
                throw TerminalError.timedOut(
                    timeoutSeconds,
                    partialOutput: text
                )
            case .outputLimit(let limit):
                throw TerminalError.outputTooLarge(limit, partialOutput: text)
            case .processFailure:
                throw GitChildControl.CleanupFailure()
            }
        }
        if process.terminationReason == .uncaughtSignal {
            return ExecutionResult(transcript: text, exitStatus: nil, terminationSignal: process.terminationStatus)
        }
        transfersBackground = process.terminationStatus == 0
        return ExecutionResult(transcript: text, exitStatus: process.terminationStatus, terminationSignal: nil)
    }

}

/// Capture the merged output while the terminal command owns it. A background
/// job that inherited the pipe keeps a reader until it exits: closing our end
/// would end the job with SIGPIPE on its next line. Its later output is read
/// and dropped one pipe buffer at a time, a few times per second, so a quiet
/// job costs nothing and a flood is slowed by pipe back-pressure.
private final class TerminalOutputDrain: @unchecked Sendable {
    static let discardChunkBytes = 64 * 1024
    static let discardInterval: DispatchTimeInterval = .milliseconds(250)

    private let lock = NSLock()
    private let queue = DispatchQueue(label: "io.github.abgitdev.llmmini.terminal-output", qos: .utility)
    private let limit: Int
    private let control: GitChildControl
    private var storage = Data()
    private var source: (any DispatchSourceRead)?
    private var observer: SafeShellStreamSink?
    private var foreground: DispatchGroup?
    private var readingStopped = false
    private var descriptor: Int32 = -1
    private var discarded = [UInt8]()

    init(limit: Int, control: GitChildControl) {
        self.limit = limit
        self.control = control
    }

    func start(_ handle: FileHandle, drained: DispatchGroup, onStream: @escaping SafeShellStreamSink) {
        drained.enter()
        let descriptor = handle.fileDescriptor
        let flags = fcntl(descriptor, F_GETFL)
        guard flags >= 0, fcntl(descriptor, F_SETFL, flags | O_NONBLOCK) == 0 else {
            control.stop(.processFailure)
            try? handle.close()
            drained.leave()
            return
        }
        let reader = DispatchSource.makeReadSource(fileDescriptor: descriptor, queue: queue)
        lock.lock(); source = reader; observer = onStream; foreground = drained; self.descriptor = descriptor; lock.unlock()
        reader.setEventHandler { [self] in readAvailable() }
        reader.setCancelHandler { [self] in
            try? handle.close()
            lock.lock(); source = nil; observer = nil; lock.unlock()
            finishForeground()
        }
        reader.activate()
    }

    /// The command has returned and a background job still holds the pipe.
    /// The transcript is complete; the reader stays for the job's own sake.
    func releaseToBackground() {
        queue.sync {
            // Drain bytes already in the pipe before changing ownership. This
            // also preserves a fast command's final output under scheduler load.
            readAvailable()
            lock.lock()
            guard !readingStopped, let reader = source else { lock.unlock(); return }
            observer = nil
            lock.unlock()
            discarded = [UInt8](repeating: 0, count: Self.discardChunkBytes)
            reader.setEventHandler { [self] in discardAvailable(reader) }
            finishForeground()
        }
    }

    func cancel() {
        lock.lock(); readingStopped = true; let reader = source; lock.unlock()
        reader?.cancel()
    }

    private func finishForeground() {
        lock.lock(); let group = foreground; foreground = nil; lock.unlock()
        group?.leave()
    }

    /// One bounded read per interval. The suspended source asks for no events,
    /// and the last writer's exit is the end of file that closes the pipe.
    private func discardAvailable(_ reader: any DispatchSourceRead) {
        let count = discarded.withUnsafeMutableBytes { Darwin.read(descriptor, $0.baseAddress, $0.count) }
        if count < 0, errno == EINTR || errno == EAGAIN { return }
        guard count > 0 else { reader.cancel(); return }
#if DEBUG
        TerminalBackgroundOutputForTesting.recordDiscardRead()
#endif
        reader.suspend()
        queue.asyncAfter(deadline: .now() + Self.discardInterval) { reader.resume() }
    }

    private func readAvailable() {
        var bytes = [UInt8](repeating: 0, count: 16 * 1024)
        // A continuously writing background process must yield the queue so
        // ownership can transfer without waiting for its output to become idle.
        for _ in 0..<256 {
            lock.lock(); let stopped = readingStopped; lock.unlock()
            if stopped { return }
            let count = bytes.withUnsafeMutableBytes { Darwin.read(descriptor, $0.baseAddress, $0.count) }
            if count == 0 { cancel(); return }
            if count < 0 {
                if errno == EINTR { continue }
                if errno != EAGAIN { cancel() }
                return
            }
            let data = Data(bytes.prefix(count))
            lock.lock()
            let exceeded = data.count > limit - storage.count
            if !exceeded { storage.append(data) }
            let callback = observer
            lock.unlock()
            if exceeded { control.stop(.outputLimit(limit)) }
            else { callback?(.standardOutput, data) }
        }
    }

    func takeData() -> Data {
        lock.lock(); defer { lock.unlock() }
        let captured = storage
        storage = Data()
        return captured
    }
}

#if DEBUG
/// Counts the throttled reads of handed-off output, so a test can bound the
/// host's own work while a background job floods its pipe.
enum TerminalBackgroundOutputForTesting {
    private final class Counter: @unchecked Sendable {
        let lock = NSLock()
        var reads = 0
    }
    private static let counter = Counter()
    static var discardReadCount: Int { counter.lock.withLock { counter.reads } }
    fileprivate static func recordDiscardRead() { counter.lock.withLock { counter.reads += 1 } }
}
#endif

/// The user's shell environment for the agent terminal. Once per project
/// folder the account's
/// login shell reads its profile and rc file, then prints its functions,
/// options, aliases and exported variables; commands run with exactly that, so
/// Homebrew, pyenv, nvm, cargo and the user's aliases work as in Terminal. A
/// capture that fails or takes longer than 15 s keeps the fixed environment.
actor UserShellEnvironment {
    static let shared = UserShellEnvironment()
    static let snapshotDirectory = FileManager.default.temporaryDirectory
        .appendingPathComponent("LLMmini-shell", isDirectory: true)
    private static let processSnapshotPrefix = "snapshot-\(getpid())-"
    static let captureTimeoutSeconds: TimeInterval = 15
    static let refreshSeconds: TimeInterval = 600
    /// Test hosts never run the owner's startup files unless a test asks.
#if DEBUG
    static let testHostOptInKey = "LLMINI_USER_SHELL_IN_TESTS"
#endif

    static let snapshotMarker = "__LLMMINI_SHELL_SNAPSHOT__"
    static let environmentMarker = "__LLMMINI_SHELL_ENVIRONMENT__"
    static let endMarker = "__LLMMINI_SHELL_END__"

    /// Options that describe how the capturing shell was started, not the
    /// owner's preferences; setting them in a command shell fails or misleads.
    static let startupOptions: Set<String> = [
        "interactive", "login", "shinstdin", "monitor", "zle", "privileged",
        "restricted", "singlecommand", "norcs", "noglobalrcs",
    ]

    private struct Entry {
        let launch: UserShellLaunch?
        let capturedAt: Date
    }

    private var entries: [String: Entry] = [:]
    private var captures: [UUID: Task<UserShellLaunch?, Never>] = [:]
    private var closing = false
    private var shutdownRevision: UInt64 = 0
    private let directory: URL

    init(snapshotDirectory: URL = UserShellEnvironment.snapshotDirectory) {
        directory = snapshotDirectory
    }
#if DEBUG
    private var testingLaunches: [String: UserShellLaunch] = [:]

    func _installForTesting(_ launch: UserShellLaunch?, workspace: URL) {
        testingLaunches[workspace.path] = launch
    }
#endif

    func launch(forWorkspace workspace: URL) async -> UserShellLaunch? {
        guard !closing else { return nil }
#if DEBUG
        if let launch = testingLaunches[workspace.path] { return launch }
        let environment = ProcessInfo.processInfo.environment
        if AppLaunchPolicy.isIsolatedTestHost(environment: environment),
           environment[Self.testHostOptInKey] != "1" {
            return nil
        }
#else
        if AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment) {
            return nil
        }
#endif
        let key = workspace.path
        // A snapshot that another LLMmini copy cleaned up, or that changed on
        // disk, is read again here: the helper would refuse it.
        if let entry = entries[key], Date().timeIntervalSince(entry.capturedAt) < Self.refreshSeconds,
           Self.snapshotIsIntact(entry.launch) {
            return entry.launch
        }
        if let old = entries[key]?.launch?.snapshotPath {
            try? FileManager.default.removeItem(atPath: old)
        }
        let shellPath = Self.accountShellPath()
        let directory = directory, id = UUID(), revision = shutdownRevision
        let task = Task.detached(priority: .utility) {
            Self.capture(shellPath: shellPath, workspace: workspace, snapshotDirectory: directory)
        }
        captures[id] = task
        let launch = await withTaskCancellationHandler {
            await task.value
        } onCancel: { task.cancel() }
        captures[id] = nil
        guard !closing, revision == shutdownRevision else { return nil }
        entries[key] = Entry(launch: launch, capturedAt: Date())
        return launch
    }

    func shutdown() async {
        closing = true
        shutdownRevision &+= 1
        // AppKit can reject Quit after this drain. Future terminal commands
        // must still be able to capture a fresh login-shell environment.
        defer { closing = false }
        for task in captures.values { task.cancel() }
        for task in captures.values { _ = await task.value }
        captures.removeAll()
        entries.removeAll()
#if DEBUG
        testingLaunches.removeAll()
#endif
        Self.removeSnapshots(in: directory, prefix: Self.processSnapshotPrefix)
    }

    static func removeStaleSnapshots() {
        guard !AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment) else { return }
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(getpid(), PROC_PIDTBSDINFO, 0, &info, size) == size else { return }
        let started = Date(timeIntervalSince1970: Double(info.pbi_start_tvsec)
            + Double(info.pbi_start_tvusec) / 1_000_000)
        removeSnapshots(in: snapshotDirectory, olderThan: started)
    }

    /// Only regular, user-owned snapshots in the opened directory qualify.
    /// A replaced directory or a symlink never redirects an unlink elsewhere.
    static func removeSnapshots(in directory: URL, prefix: String = "snapshot-", olderThan date: Date? = nil) {
        let descriptor = Darwin.open(directory.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard descriptor >= 0 else { return }
        defer { Darwin.close(descriptor) }
        var owner = stat()
        guard Darwin.fstat(descriptor, &owner) == 0, owner.st_uid == getuid(),
              let names = try? FileManager.default.contentsOfDirectory(atPath: directory.path) else { return }
        for name in names where name.hasPrefix(prefix) && name.hasSuffix(".sh") {
            var status = stat()
            guard fstatat(descriptor, name, &status, AT_SYMLINK_NOFOLLOW) == 0,
                  status.st_mode & S_IFMT == S_IFREG, status.st_uid == getuid() else { continue }
            if let date {
                let modified = Double(status.st_mtimespec.tv_sec) + Double(status.st_mtimespec.tv_nsec) / 1_000_000_000
                guard modified < date.timeIntervalSince1970 else { continue }
            }
            _ = unlinkat(descriptor, name, 0)
        }
    }

    static func accountShellPath() -> String {
        if let account = getpwuid(getuid()), let raw = account.pointee.pw_shell {
            let path = String(cString: raw)
            if UserShellPolicy.kind(ofShellPath: path) != nil,
               FileManager.default.isExecutableFile(atPath: path) {
                return path
            }
        }
        return "/bin/zsh"
    }

    static func captureScript(kind: UserShellPolicy.Kind) -> String {
        let begin = "printf '\\0%s\\0' \(snapshotMarker)"
        let environment = "printf '\\0%s\\0' \(environmentMarker)\nenv -0\nprintf '\\0%s\\0' \(endMarker)"
        switch kind {
        case .zsh:
            return """
                if [ -n "${ZDOTDIR-}" ]; then __llmini_rc="$ZDOTDIR/.zshrc"; else __llmini_rc="$HOME/.zshrc"; fi
                [ -r "$__llmini_rc" ] && . "$__llmini_rc" </dev/null >/dev/null 2>&1
                unset __llmini_rc
                \(begin)
                functions 2>/dev/null
                setopt 2>/dev/null | awk 'NF == 1 || $NF == "on" { print "setopt " $1 }'
                alias -L 2>/dev/null
                \(environment)
                """
        case .bash:
            return """
                if [ -z "${BASH_ENV-}" ] && [ -r "$HOME/.bashrc" ]; then . "$HOME/.bashrc" </dev/null >/dev/null 2>&1; fi
                \(begin)
                declare -f 2>/dev/null
                set -o | awk '$2 == "on" { print "set -o " $1 }'
                shopt -p 2>/dev/null
                printf '%s\\n' 'shopt -s expand_aliases'
                alias -p 2>/dev/null
                \(environment)
                """
        case .sh:
            return """
                if [ -n "${ENV-}" ] && [ -r "$ENV" ]; then . "$ENV" </dev/null >/dev/null 2>&1; fi
                \(begin)
                \(environment)
                """
        }
    }

    /// Splits the capture output into the sourced snapshot text and the
    /// exported variables. Nil when the end marker is missing (a cut output).
    static func parse(_ output: Data) -> (snapshot: String, environment: [String: String])? {
        func marker(_ name: String) -> Data { Data([0]) + Data(name.utf8) + Data([0]) }
        guard let begin = output.range(of: marker(snapshotMarker)),
              let middle = output.range(of: marker(environmentMarker), in: begin.upperBound..<output.endIndex),
              let end = output.range(of: marker(endMarker), in: middle.upperBound..<output.endIndex)
        else { return nil }
        let snapshot = String(decoding: output[begin.upperBound..<middle.lowerBound], as: UTF8.self)
            .split(separator: "\n", omittingEmptySubsequences: false)
            .filter { line in
                guard line.hasPrefix("setopt ") else { return true }
                return !startupOptions.contains(String(line.dropFirst(7)).lowercased())
            }
            .joined(separator: "\n")
        var environment: [String: String] = [:]
        for entry in output[middle.upperBound..<end.lowerBound].split(separator: 0) {
            let text = String(decoding: entry, as: UTF8.self)
            guard let equals = text.firstIndex(of: "=") else { continue }
            let key = String(text[..<equals])
            guard key.range(of: "^[A-Za-z_][A-Za-z0-9_]*$", options: .regularExpression) != nil,
                  !UserShellPolicy.capturedVariablesToDrop.contains(key),
                  !key.hasPrefix("__llmini"), !key.hasPrefix("__LLMMINI")
            else { continue }
            environment[key] = String(text[text.index(after: equals)...])
        }
        return (snapshot, boundedEnvironment(environment))
    }

    /// Keeps the variables that fit the helper request, dropping the largest
    /// values first; PATH and HOME always stay.
    static func boundedEnvironment(_ environment: [String: String]) -> [String: String] {
        var result = environment
        func size() -> Int { result.reduce(0) { $0 + $1.key.utf8.count + $1.value.utf8.count + 8 } }
        let kept: Set<String> = ["PATH", "HOME", "LANG", "USER", "TMPDIR"]
        let bySize = result.keys.filter { !kept.contains($0) }
            .sorted { (result[$0]?.utf8.count ?? 0) > (result[$1]?.utf8.count ?? 0) }
        for key in bySize where size() > UserShellPolicy.maximumEnvironmentBytes {
            result[key] = nil
        }
        return result
    }

#if DEBUG
    nonisolated static func captureForTesting(shellPath: String, workspace: URL, snapshots: URL) -> UserShellLaunch? {
        capture(shellPath: shellPath, workspace: workspace, snapshotDirectory: snapshots)
    }
#endif

    private static func capture(shellPath: String, workspace: URL, snapshotDirectory: URL) -> UserShellLaunch? {
        guard let kind = UserShellPolicy.kind(ofShellPath: shellPath) else { return nil }
        let process = Process()
        let launchInput = Pipe()
        let exit = FoundationProcessExit()
        process.terminationHandler = { _ in exit.signal() }
        process.executableURL = URL(fileURLWithPath: shellPath)
        process.arguments = ["-l", "-c", captureScript(kind: kind)]
        process.currentDirectoryURL = workspace
        let inherited = ProcessInfo.processInfo.environment
        var environment = [
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "SHELL": shellPath,
            "TERM": "dumb",
            "LANG": inherited["LANG"] ?? "en_US.UTF-8",
            "TMPDIR": inherited["TMPDIR"] ?? NSTemporaryDirectory(),
        ]
        if let encoding = inherited["__CF_USER_TEXT_ENCODING"] { environment["__CF_USER_TEXT_ENCODING"] = encoding }
        if let account = getpwuid(getuid()) {
            let name = String(cString: account.pointee.pw_name)
            environment["USER"] = name
            environment["LOGNAME"] = name
            environment["HOME"] = String(cString: account.pointee.pw_dir)
        }
        process.environment = environment
        let output = Pipe()
        process.standardInput = launchInput
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        let registry = TerminalBackgroundProcesses.shared
        guard let launch = try? registry.beginLaunch(role: .helper) else { return nil }
        process.environment?[launch.environmentEntry.0] = launch.environmentEntry.1
        defer {
            _ = registry.terminateLaunch(launch)
            _ = exit.wait(seconds: 2)
            registry.finishLaunch(launch)
            try? launchInput.fileHandleForReading.close(); try? launchInput.fileHandleForWriting.close()
            try? output.fileHandleForReading.close()
            try? output.fileHandleForWriting.close()
        }
        var started = false
        do {
            try OwnedProcessLaunchGate.prepare(process)
            try registry.launch(launch) { try process.run() }
            started = true
            guard registry.observeLaunchRoot(launch, pid: process.processIdentifier) else { throw GitChildControl.CleanupFailure() }
            try registry.launch(launch) { try OwnedProcessLaunchGate.release(to: launchInput.fileHandleForWriting) }
            try? launchInput.fileHandleForWriting.close()
        } catch { if !started { exit.signal() }; return nil }
        try? output.fileHandleForWriting.close()
        let fd = output.fileHandleForReading.fileDescriptor
        let flags = fcntl(fd, F_GETFL)
        guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 else { return nil }
        var buffer = Data(), bytes = [UInt8](repeating: 0, count: 8192)
        let endMarker = Data([0]) + Data(Self.endMarker.utf8) + Data([0])
        let deadline = ProcessInfo.processInfo.systemUptime + captureTimeoutSeconds
        while !Task.isCancelled, ProcessInfo.processInfo.systemUptime < deadline {
            var event = pollfd(fd: fd, events: Int16(POLLIN), revents: 0)
            let ready = Darwin.poll(&event, 1, 50)
            if ready < 0 { if errno == EINTR { continue }; break }
            if ready == 0 { continue }
            let count = Darwin.read(fd, &bytes, bytes.count)
            if count < 0 { if errno == EINTR || errno == EAGAIN { continue }; break }
            if count == 0 { break }
            guard buffer.count <= 4 * 1024 * 1024 - count else { return nil }
            buffer.append(contentsOf: bytes.prefix(count))
            if buffer.range(of: endMarker) != nil { break }
        }
        guard !Task.isCancelled, let parsed = parse(buffer), !parsed.environment.isEmpty else { return nil }
        let snapshot = writeSealedSnapshot(parsed.snapshot, in: snapshotDirectory)
        return UserShellLaunch(
            shellPath: shellPath,
            environment: parsed.environment,
            snapshotPath: snapshot?.path,
            snapshotSeal: snapshot?.seal
        )
    }

    /// True when the launch has no snapshot, or its file is still the one the
    /// app wrote.
    static func snapshotIsIntact(_ launch: UserShellLaunch?) -> Bool {
        guard let path = launch?.snapshotPath else { return true }
        guard let descriptor = UserShellSnapshotSeal.openVerified(path: path, seal: launch?.snapshotSeal) else {
            return false
        }
        Darwin.close(descriptor)
        return true
    }

    static func writeSnapshot(_ text: String, in directory: URL) -> String? {
        writeSealedSnapshot(text, in: directory)?.path
    }

    /// Writes the snapshot and records the identity of the finished file, so
    /// the helper can tell this file from one that was changed or swapped in.
    static func writeSealedSnapshot(_ text: String, in directory: URL) -> (path: String, seal: UserShellSnapshotSeal)? {
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return nil }
        do {
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700]
            )
            let parent = Darwin.open(directory.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
            guard parent >= 0 else { return nil }
            defer { Darwin.close(parent) }
            var owner = stat()
            guard Darwin.fstat(parent, &owner) == 0, owner.st_uid == getuid() else { return nil }
            let name = "\(processSnapshotPrefix)\(UUID().uuidString).sh"
            let descriptor = openat(parent, name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard descriptor >= 0 else { return nil }
            let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
            let seal: UserShellSnapshotSeal?
            do {
                try handle.write(contentsOf: Data(("# LLMmini shell snapshot\n" + text + "\n").utf8))
                // Read after the last write and through the descriptor that
                // made it: the path could already name another file.
                seal = UserShellSnapshotSeal.capture(descriptor: descriptor)
                try handle.close()
            } catch {
                try? handle.close()
                _ = unlinkat(parent, name, 0)
                return nil
            }
            guard let seal else {
                _ = unlinkat(parent, name, 0)
                return nil
            }
            let file = directory.appendingPathComponent(name)
            return (file.path, seal)
        } catch {
            return nil
        }
    }
}

/// How the helper tells the app which sandbox profile a confined command ran
/// under: one digit in an empty file the app made, in a folder no confined
/// command can write. Without it a helper that always fell back to the
/// weakest profile would look exactly like one that never did.
struct ConfinementReport: Sendable {
    static let filePrefix = "profile-"
    let url: URL

    static func make(in parent: URL = TerminalScratch.sharedParent) -> ConfinementReport? {
        guard TerminalScratch.makeOwnedDirectory(parent.path) else { return nil }
        let url = parent.appendingPathComponent("\(filePrefix)\(getpid())-\(UUID().uuidString.lowercased())")
        let descriptor = Darwin.open(url.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
        guard descriptor >= 0 else { return nil }
        Darwin.close(descriptor)
        return ConfinementReport(url: url)
    }

    func read() -> ProjectTerminalPolicy.Confinement? {
        guard let data = try? Data(contentsOf: url), data.count == 1, let digit = data.first,
              digit >= UInt8(ascii: "0") else { return nil }
        return ProjectTerminalPolicy.Confinement(rawValue: Int(digit - UInt8(ascii: "0")))
    }

    func remove() { _ = unlink(url.path) }

    private static let noted = OSAllocatedUnfairLock(initialState: Set<Int>())

    /// One line per launch and level, with no path, command or project name:
    /// a confined command ran with less than the strict confinement.
    @discardableResult
    static func noteFallback(_ confinement: ProjectTerminalPolicy.Confinement?) -> Bool {
        guard let confinement, confinement != .strict,
              noted.withLock({ $0.insert(confinement.rawValue).inserted }) else { return false }
        Logger(subsystem: "io.github.abgitdev.llmmini", category: "confinement")
            .notice("A confined command ran under fallback sandbox profile \(confinement.rawValue, privacy: .public) of 2")
        return true
    }
}

/// The only place outside the project that a confined command may write: one
/// owner-only folder per run, removed when the run ends. Confined commands
/// used to share `/tmp` and the whole per-user temporary folder with the
/// app's own files and with every other program.
final class TerminalScratch: @unchecked Sendable {
    static let sharedParent = FileManager.default.temporaryDirectory
        .appendingPathComponent("LLMmini-scratch", isDirectory: true)
    static let shared = TerminalScratch(parent: sharedParent)

    private let lock = NSLock()
    private var folders: [UUID: URL] = [:]
    private let parent: URL

    init(parent: URL) { self.parent = parent }

    static let folderPrefix = "scratch-"

    private static func folderName(_ run: UUID) -> String {
        "\(folderPrefix)\(getpid())-\(run.uuidString.lowercased())"
    }

    /// The run's folder as the kernel names it, created on first use. Nil when
    /// an owner-only folder cannot be made; the command then has no scratch.
    func directory(forRun run: UUID) -> URL? {
        lock.lock(); defer { lock.unlock() }
        if let existing = folders[run], Self.isOwnedDirectory(existing.path) { return existing }
        guard Self.makeOwnedDirectory(parent.path) else { return nil }
        let folder = parent.appendingPathComponent(Self.folderName(run), isDirectory: true)
        guard Self.makeOwnedDirectory(folder.path) else { return nil }
        let canonical = URL(fileURLWithPath: ProjectTerminalPolicy.canonicalPath(folder), isDirectory: true)
        folders[run] = canonical
        return canonical
    }

    func endRun(_ run: UUID) {
        let folder = lock.withLock { folders.removeValue(forKey: run) }
        if let folder { Self.removeOwnedDirectory(folder) }
    }

    func removeAll() {
        let all = lock.withLock { () -> [URL] in
            let values = Array(folders.values); folders.removeAll(); return values
        }
        for folder in all { Self.removeOwnedDirectory(folder) }
    }

    /// Called at launch: folders of LLMmini processes that no longer exist.
    /// A folder whose process is alive belongs to a running copy and stays.
    func removeAbandoned() {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: parent.path)) ?? []
        let active = lock.withLock { Set(folders.values.map(\.lastPathComponent)) }
        for name in names where name.hasPrefix(Self.folderPrefix) && !active.contains(name) {
            let parts = name.split(separator: "-", maxSplits: 2)
            guard parts.count == 3, let pid = Int32(parts[1]), pid > 0 else { continue }
            guard pid == getpid() || (Darwin.kill(pid, 0) != 0 && errno == ESRCH) else { continue }
            Self.removeOwnedDirectory(parent.appendingPathComponent(name, isDirectory: true))
        }
        // A confinement report outlives its command only when its process
        // died first; a live process removes its own.
        for name in names where name.hasPrefix(ConfinementReport.filePrefix) {
            let parts = name.split(separator: "-", maxSplits: 2)
            guard parts.count == 3, let pid = Int32(parts[1]), pid > 0, pid != getpid(),
                  Darwin.kill(pid, 0) != 0, errno == ESRCH else { continue }
            let path = parent.appendingPathComponent(name).path
            var status = stat()
            if lstat(path, &status) == 0, status.st_mode & S_IFMT == S_IFREG, status.st_uid == getuid() { _ = unlink(path) }
        }
    }

    private static func isOwnedDirectory(_ path: String) -> Bool {
        var status = stat()
        return lstat(path, &status) == 0 && status.st_mode & S_IFMT == S_IFDIR
            && status.st_uid == getuid() && status.st_mode & 0o077 == 0
    }

    static func makeOwnedDirectory(_ path: String) -> Bool {
        if mkdir(path, 0o700) != 0, errno != EEXIST { return false }
        return isOwnedDirectory(path)
    }

    /// Removes a real directory of this user. A link put in its place is left
    /// alone, and removal never follows a link inside it.
    private static func removeOwnedDirectory(_ folder: URL) {
        var status = stat()
        guard lstat(folder.path, &status) == 0, status.st_mode & S_IFMT == S_IFDIR,
              status.st_uid == getuid() else { return }
        try? FileManager.default.removeItem(at: folder)
    }
}

/// Which verification a terminal command line performs. This only names the
/// action; the receipt still needs a zero exit status (pipefail keeps
/// `swift test | tail` failing) and, for tests, an aggregate parsed from the
/// output, before it can close a build or test requirement.
enum TerminalVerificationClassifier {
    private static let wrappers: Set<String> = ["time", "command", "env", "xcrun", "nohup", "caffeinate"]

    static func action(for command: String) -> String? {
        var found: String?
        for words in simpleCommands(in: command) {
            guard let action = action(forWords: words) else { continue }
            if action == "test" { return action }
            found = action
        }
        return found
    }

    /// "test" when the line runs SwiftPM's own `swift test`, else "build" when it
    /// runs `swift build`; nil for anything else. The output filters read these
    /// two by the lines SwiftPM and its test runners print.
    static func swiftPackageAction(for command: String) -> String? {
        var found: String?
        for original in simpleCommands(in: command) {
            var words = original[...]
            while let first = words.first, wrappers.contains(first) || isAssignment(first) {
                words = words.dropFirst()
            }
            guard words.first.map({ ($0 as NSString).lastPathComponent }) == "swift" else { continue }
            switch words.dropFirst().first(where: { !$0.hasPrefix("-") }) {
            case "test": return "test"
            case "build": found = "build"
            default: break
            }
        }
        return found
    }

    private static func action(forWords original: [String]) -> String? {
        var words = original[...]
        while let first = words.first, wrappers.contains(first) || isAssignment(first) {
            words = words.dropFirst()
        }
        guard let program = words.first.map({ ($0 as NSString).lastPathComponent }) else {
            return nil
        }
        let arguments = Array(words.dropFirst())
        let subcommand = arguments.first { !$0.hasPrefix("-") }
        switch program {
        case "swift":
            if subcommand == "test" { return "test" }
            if subcommand == "build" { return "build" }
        case "xcodebuild":
            if arguments.contains("test") || arguments.contains("test-without-building") { return "test" }
            if arguments.contains("build") || arguments.contains("build-for-testing") { return "build" }
        case "python", "python3":
            if let module = arguments.firstIndex(of: "-m"), module + 1 < arguments.count,
               ["unittest", "pytest"].contains(arguments[module + 1]) {
                return "test"
            }
        case "pytest":
            return "test"
        default:
            break
        }
        return nil
    }

    private static func isAssignment(_ word: String) -> Bool {
        guard let equals = word.firstIndex(of: "="), equals != word.startIndex else { return false }
        return word[..<equals].allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" }
    }

    /// Splits a command line into the words of its simple commands. Quotes and
    /// backslashes are honoured; separators, pipes, redirections' `&` and
    /// grouping characters end a command. It is a classifier, not a shell.
    static func simpleCommands(in command: String) -> [[String]] {
        var commands: [[String]] = []
        var words: [String] = []
        var word = ""
        var hasWord = false
        var quote: Character?
        var escaped = false

        func endWord() {
            if hasWord { words.append(word) }
            word = ""
            hasWord = false
        }
        func endCommand() {
            endWord()
            if !words.isEmpty { commands.append(words) }
            words = []
        }

        for character in command {
            if escaped {
                word.append(character)
                hasWord = true
                escaped = false
                continue
            }
            if let open = quote {
                if character == open {
                    quote = nil
                } else if character == "\\" && open == "\"" {
                    escaped = true
                } else {
                    word.append(character)
                }
                continue
            }
            switch character {
            case "\\":
                escaped = true
            case "'", "\"":
                quote = character
                hasWord = true
            case " ", "\t":
                endWord()
            case "\n", ";", "&", "|", "(", ")", "{", "}":
                endCommand()
            default:
                word.append(character)
                hasWord = true
            }
        }
        endCommand()
        return commands
    }

    /// Programs found by path that are tools, not something the project built.
    private static let systemPathPrefixes = ["/bin/", "/usr/", "/sbin/", "/opt/", "/Library/", "/Applications/", "/System/"]

    /// Whether the line runs a program instead of only building or testing:
    /// `swift run`, or a built executable such as `./app`, `.build/debug/Tool`
    /// or its absolute path. Its exit status is then the program's.
    static func runsProgram(_ command: String) -> Bool {
        simpleCommands(in: command).contains { original in
            var words = original[...]
            while let first = words.first, wrappers.contains(first) || isAssignment(first) {
                words = words.dropFirst()
            }
            guard let program = words.first else { return false }
            if (program as NSString).lastPathComponent == "swift" {
                return words.dropFirst().first { !$0.hasPrefix("-") } == "run"
            }
            return program.contains("/") && !systemPathPrefixes.contains { program.hasPrefix($0) }
        }
    }

    /// Whether the line can end with status 0 although its test command
    /// failed: an alternative after it (`|| true`) or another command that
    /// decides the status (`; echo done`, a background `&`). `&&` and a pipe
    /// (the terminal sets pipefail) keep the test's failure.
    static func masksTestStatus(_ command: String) -> Bool {
        var segments: [(words: [String], separator: String?)] = []
        var current = ""
        var quote: Character?
        var escaped = false
        var characters = Array(command)[...]
        func close(_ separator: String?) {
            let words = simpleCommands(in: current).first ?? []
            segments.append((words, separator))
            current = ""
        }
        while let character = characters.popFirst() {
            if escaped { escaped = false; current.append(character); continue }
            if let open = quote {
                if character == open { quote = nil } else if character == "\\", open == "\"" { escaped = true }
                current.append(character)
                continue
            }
            switch character {
            case "\\": escaped = true; current.append(character)
            case "'", "\"": quote = character; current.append(character)
            case ";", "\n": close(";")
            case "|", "&":
                if characters.first == character {
                    characters.removeFirst()
                    close(String([character, character]))
                } else if character == "&", current.hasSuffix(">") || characters.first == ">" {
                    current.append(character) // a redirection such as 2>&1 or &>
                } else {
                    close(String(character))
                }
            default: current.append(character)
            }
        }
        close(nil)
        guard let test = segments.lastIndex(where: { action(forWords: $0.words) == "test" }) else { return false }
        return segments[test...].contains { [";", "||", "&"].contains($0.separator ?? "") }
    }
}

struct TerminalToolbox: Sendable {
    static let hostLevelApprovalRisk = "host-level"

    static func approvalDetail(workspace: String, directory: String?, command: String) -> String {
        "Workspace: \(ApprovalTextSanitizer.escaped(workspace))\n"
            + "Working directory: \(ApprovalTextSanitizer.escaped(directory ?? "."))\n"
            + "Command: \(ApprovalTextSanitizer.escaped(command))\n"
            + "Risk: \(hostLevelApprovalRisk)\n"
            + "Stdin is closed and output is bounded."
    }
    static let toolName = "terminal"

    /// A resumed run keeps its frozen tools, so the terminal joins only new runs
    /// and runs that already had it.
    static func isAvailable(
        frozenManifest: AgentRuntime.ToolCapabilityManifest?,
        isResuming: Bool
    ) -> Bool {
        guard let frozenManifest else { return !isResuming }
        return frozenManifest.registeredDefinitions.contains { $0.name == toolName }
    }

    static func runtimeError(output: String) -> AgentRuntime.ToolError? {
        let trimmed = output.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed == "The user declined the terminal command" {
            return .permissionDenied("The user declined this operation")
        }
        return nil
    }

    static let toolDescription = "Run a command in the workspace using the user’s shell environment; returns exit status, stdout and stderr. Stdin is closed: never start a program that waits for input or keeps running. A background job (&) is stopped when the run ends. Give commit messages with -m."

    let policy: WorkspacePathPolicy
    let runner: TerminalRunner
    let requestApproval: ToolApprovalRequest
    let onEvent: ToolEventSink
    var onWorkspaceChanges: WorkspaceChangesSink? = nil
    var onStream: SafeShellStreamSink = { _, _ in }
    var terminalFeed: AgentTerminalFeed.Recorder? = nil
    var buildFailureHistory = ModelBuildFailureHistory()
    var commandLogRunID = UUID()
    var backgroundOwner: TerminalBackgroundProcesses.Owner? = nil
    var scratch: TerminalScratch = .shared
    var accessMode: WorkspaceAccessMode = .askEveryTime
    var currentAccessMode: (@MainActor @Sendable () -> WorkspaceAccessMode)? = nil
    var commandsAllowed: (@MainActor @Sendable () -> Bool)? = nil
    /// Whether a run's command-log folder belongs to this chat: an earlier
    /// turn's "Full command output" path is still in the transcript, and
    /// reading it back is a read of the chat's own output. Asked only when a
    /// command names such a folder.
    var chatOwnsCommandLog: (@MainActor @Sendable (UUID) -> Bool)? = nil
    var changedTestPaths: @MainActor @Sendable () -> [String] = { [] }
    /// What the model reads of each command's output (spec 6.6): the harness
    /// configuration this process read once, as the toolbox is made.
    var outputFilters = AgentHarnessConfiguration.processWide.value.outputFilters
    /// The tools' numbers for this run (`AgentHarnessConfiguration.Tools`).
    var tools: AgentHarnessConfiguration.Tools = .forRun()
    /// A Temporary chat's commands: their saved output is marked so that it
    /// never outlives the chat, even when a crash takes the chat's records.
    var temporaryChat = false
    /// Tests only: whether the strict profile is available. Nil asks the helper once.
    var strictConfinementAvailable: (@Sendable () async -> Bool)? = nil

    static var toolSpecs: [ToolSpec] {
        [
            AgentToolbox.spec(
                name: toolName,
                description: toolDescription,
                properties: [
                    "command": [
                        "type": "string",
                        "description": "Complete command line",
                    ],
                    "cwd": [
                        "type": "string",
                        "description": "Optional project-relative folder to start in; defaults to the project root",
                    ],
                    "timeout_seconds": [
                        "type": "integer",
                        "description": "Timeout in seconds; defaults to 600, with no maximum",
                    ],
                ],
                required: ["command"]
            ),
        ]
    }

    static func timeoutSeconds(arguments: [String: JSONValue]) -> TimeInterval {
        func number(_ value: JSONValue?) -> Double? {
            switch value {
            case .int(let value): Double(value)
            case .double(let value): value
            case .string(let value): Double(value)
            default: nil
            }
        }
        let requested = number(arguments["timeout_seconds"]) ?? number(arguments["timeout"])
            ?? number(arguments["timeout_ms"]).map { $0 / 1000 }
            ?? TerminalRunner.defaultTimeoutSeconds
        return requested.isFinite ? max(1, requested) : TerminalRunner.defaultTimeoutSeconds
    }

    /// What the user reads in the terminal feed, in their language, when the
    /// helper refused to run a command; the helper's own message is English
    /// text in the output, which the model reads.
    static func feedNote(for result: TerminalRunner.ExecutionResult) -> String? {
        guard !result.succeeded, result.transcript.contains(UserShellPolicy.snapshotChangedMessage) else { return nil }
        return String(localized: "Not run: the saved shell settings changed on disk after LLMmini wrote them. Run the command again.")
    }

    func typedDispatch(
        arguments: [String: JSONValue],
        taskID: UUID? = nil,
        apiReferenceAvailable: Bool = false
    ) async throws -> AgentRuntime.ToolOutcome {
        try await CommandOutputLog.$temporaryChat.withValue(temporaryChat || CommandOutputLog.temporaryChat) {
            try await dispatchCommand(arguments: arguments, taskID: taskID, apiReferenceAvailable: apiReferenceAvailable)
        }
    }

    private func strictConfinement(temporaryRoots: [URL]) async -> Bool {
        if let strictConfinementAvailable { return await strictConfinementAvailable() }
        return await StrictConfinementProbe.shared.available(runner: runner, root: policy.workspaceRoot,
                                                             temporaryRoots: temporaryRoots)
    }

    private func dispatchCommand(
        arguments: [String: JSONValue],
        taskID: UUID?,
        apiReferenceAvailable: Bool
    ) async throws -> AgentRuntime.ToolOutcome {
        ToolMutationPresentationContext.recordCommand(started: false, incomplete: false)
        guard let command = arguments["command"]?.asString() else {
            return await finish(
                .failed(
                    "Error: \(TerminalPolicyError.emptyCommand.localizedDescription)",
                    error: .missingArguments(["command"])
                ),
                summary: "invalid command"
            )
        }
        let summary = Self.summary(of: command)
        if await commandsAllowed?() == false {
            return await finish(.declined(CommandHandlingPolicy.refusalMessage), summary: summary)
        }
        let timeout = Self.timeoutSeconds(arguments: arguments)
        let normalizedCWD: String?
        do {
            try TerminalCommandPolicy.validate(command)
            normalizedCWD = try SafeShellCommandPolicy.normalizedWorkingDirectory(
                Self.projectRelativeDirectory(arguments["cwd"]?.asString(), root: policy.workspaceRoot)
            )
        } catch {
            return await finish(
                .failed(
                    "Error: \(error.localizedDescription)",
                    error: .invalidArguments(error.localizedDescription)
                ),
                summary: summary
            )
        }

        // The run's private scratch folder, never `/tmp` or the per-user
        // temporary folder: those hold the shell snapshot, command logs, MCP
        // launch copies and other programs' files.
        // The folder is made only for a command that can be confined at all.
        // Every command's output is kept in this run's own log folder, and the
        // result names the file (spec 6.6); reading that file back stays a command
        // the project mode runs by itself. So does reading the log of an
        // earlier turn of this same chat, whose path is still in the
        // transcript. Nothing else outside the project is readable (not
        // another chat's logs, not the folder of all logs), and none of
        // these folders is ever writable.
        let ownLogRun = taskID ?? commandLogRunID
        var logFolders = [CommandOutputLog.folder(forRun: ownLogRun)]
        for run in CommandOutputLog.runs(namedIn: command) where run != ownLogRun {
            if await chatOwnsCommandLog?(run) == true { logFolders.append(CommandOutputLog.folder(forRun: run)) }
        }
        let readOnlyRoots = logFolders
        let mayConfine = ProjectTerminalPolicy.permits(
            command, root: policy.workspaceRoot, cwd: normalizedCWD, temporaryRoots: [], readOnlyRoots: readOnlyRoots)
            || command.contains(TerminalScratch.folderPrefix)
        let temporaryRoots = mayConfine
            ? [scratch.directory(forRun: backgroundOwner?.runID ?? commandLogRunID)].compactMap { $0 } : []
        // A run removes its folder when it ends. A toolbox that belongs to no
        // run (a test, a one-off caller) has nothing to end, so its folder
        // goes with the command.
        let scratchOwner = scratch, ownerlessScratch = backgroundOwner == nil && mayConfine ? commandLogRunID : nil
        defer { if let ownerlessScratch { scratchOwner.endRun(ownerlessScratch) } }
        // The user may change permission mode between actions in the same run.
        let mode: WorkspaceAccessMode
        if let currentAccessMode {
            mode = await currentAccessMode()
        } else {
            mode = accessMode
        }
        let confinable = ProjectTerminalPolicy.permits(
            command, root: policy.workspaceRoot, cwd: normalizedCWD, temporaryRoots: temporaryRoots,
            readOnlyRoots: readOnlyRoots)
        // Runs without a question only under the strict profile. Where this
        // macOS cannot apply it, the command asks like any other command.
        let canConfine = confinable ? await strictConfinement(temporaryRoots: temporaryRoots) : false
        // A git command keeps the repository's hooks, as in the user's own
        // terminal. The approval names the ones this command will run, so the
        // user agrees to those programs too and not only to "git commit".
        // Finding them reads configuration files and a folder, so it is left
        // to the approval path, which does it only for a sheet it will show.
        let workspaceRoot = policy.workspaceRoot
        let sheetNote: @Sendable () -> String? = {
            TerminalGitHooks.approvalSentence(for: command, root: workspaceRoot, cwd: normalizedCWD)
        }
        // A command of the confined kind that is not confined this time for
        // one of the reasons N22 added. Nothing runs because of this value:
        // it lets a run nobody is watching be told no at once.
        let obstacle: ProjectTerminalApprovalScope.Obstacle?
        if confinable {
            obstacle = nil
        } else if ProjectTerminalPolicy.permits(
            command, root: policy.workspaceRoot, cwd: normalizedCWD, temporaryRoots: temporaryRoots,
            readOnlyRoots: readOnlyRoots, ignoringProtection: true) {
            obstacle = .protectedPath
        } else if ProjectTerminalPolicy.permits(
            command, root: policy.workspaceRoot, cwd: normalizedCWD,
            temporaryRoots: temporaryRoots + ProjectTerminalPolicy.sharedTemporaryRoots, readOnlyRoots: readOnlyRoots) {
            obstacle = .sharedTemporaryFolder
        } else if ProjectTerminalPolicy.permits(
            command, root: policy.workspaceRoot, cwd: normalizedCWD,
            temporaryRoots: temporaryRoots + ProjectTerminalPolicy.sharedTemporaryRoots, readOnlyRoots: readOnlyRoots,
            ignoringProtection: true) {
            obstacle = .protectedPath
        } else {
            obstacle = nil
        }
        // Full access must not wipe the project: a command that would remove
        // it, its Git data, `.llmini` or a whole source folder runs only when
        // the user approved this very command. Where commands run without
        // asking, the refusal is the answer; nothing new is asked.
        let wipe = TerminalProjectGuard.danger(in: command, root: policy.workspaceRoot, workingDirectory: normalizedCWD,
                                               configuration: tools.projectGuard)
        if let wipe, WorkspaceAccessPolicy.runsWithoutAsking(.processExecution, mode: mode, confinedCommand: canConfine) {
            return await finish(TerminalProjectGuard.refusal(wipe), summary: summary)
        }
        let decision = ProjectTerminalApprovalScope.Decision(mode: mode)
        let approved = await ProjectTerminalApprovalScope.$decision.withValue(decision) {
        await ProjectTerminalApprovalScope.$confined.withValue(canConfine) {
        await ProjectTerminalApprovalScope.$obstacle.withValue(obstacle) {
        await ProjectTerminalApprovalScope.$sheetNote.withValue(sheetNote) {
            await requestApproval(
            "Run terminal command?",
            Self.approvalDetail(workspace: policy.workspaceRoot.path, directory: normalizedCWD, command: command)
        )
        }
        }
        }
        }
        let confined = canConfine && decision.mode == .fullAccessInFolder
        try Task.checkCancellation()
        if await commandsAllowed?() == false {
            return await finish(.declined(CommandHandlingPolicy.refusalMessage), summary: summary)
        }
        guard approved else {
            return await finish(
                .declined("The user declined the terminal command"),
                summary: summary
            )
        }
        // A mode chosen while the sheet waited approves without the user.
        if let wipe, WorkspaceAccessPolicy.runsWithoutAsking(.processExecution, mode: decision.mode, confinedCommand: canConfine) {
            return await finish(TerminalProjectGuard.refusal(wipe), summary: summary)
        }

        let before = WorkspaceChangeSnapshot.capture(policy: policy)
        let terminalSession = terminalFeed?.begin(command: command, workingDirectory: normalizedCWD,
                                                childID: SubagentPresentationContext.childID)
        let exitLabel = String(localized: "Exit status")
        let result: TerminalRunner.ExecutionResult
        do {
            result = try await runner.run(
                rootURL: policy.workspaceRoot,
                expectedWorkspace: policy,
                workingDirectory: normalizedCWD,
                command: command,
                timeoutSeconds: TimeInterval(timeout),
                onStream: { stream, data in
                    onStream(stream, data)
                    terminalSession?.append(data)
                },
                confinedTemporaryRoots: confined ? temporaryRoots : nil,
                confinedReadOnlyRoots: readOnlyRoots,
                backgroundOwner: backgroundOwner
            )
        } catch let error as GitChildControl.CleanupFailure {
            terminalSession?.finish(status: "\(exitLabel): — · \(String(localized: "Command failed")): \(error.localizedDescription)")
            _ = await recordWorkspaceChanges(since: before)
            return await finish(error.outcome, summary: summary)
        } catch is CancellationError {
            terminalSession?.finish(status: "\(exitLabel): — · \(String(localized: "Cancelled"))")
            _ = await recordWorkspaceChanges(since: before)
            throw CancellationError()
        } catch let error as TerminalError {
            let terminalStatus: String
            if case .timedOut = error {
                terminalStatus = "\(exitLabel): — · \(String(localized: "Timed out"))"
            } else {
                terminalStatus = "\(exitLabel): — · \(String(localized: "Command failed")): \(error.localizedDescription)"
            }
            terminalSession?.finish(status: terminalStatus)
            let started = error != .unavailable && error != .requestTooLarge
            let effect: AgentRuntime.ProjectWorkspaceEffect?
            if started { effect = await recordWorkspaceChanges(since: before) }
            else {
                effect = nil
                ToolMutationPresentationContext.recordCommand(started: false, incomplete: false)
            }
            if case .timedOut(let seconds, let partialOutput) = error {
                return await finish(
                    AgentRuntime.ToolOutcome(
                        kind: .timedOut,
                        payload: "Error: \(error.localizedDescription) Retry with a longer timeout_seconds if needed.\n"
                            + CommandOutputPresentation.compact(
                                partialOutput, runID: taskID ?? commandLogRunID, filters: outputFilters,
                                apiReferenceAvailable: apiReferenceAvailable),
                        error: .timedOut(seconds),
                        processMayHaveStarted: true,
                        projectWorkspaceEffect: effect
                    ),
                    summary: summary
                )
            }
            var failure = "Error: \(error.localizedDescription)"
            if case .outputTooLarge(_, let partialOutput) = error {
                failure += "\n" + CommandOutputPresentation.compact(
                    partialOutput, runID: taskID ?? commandLogRunID, filters: outputFilters,
                    apiReferenceAvailable: apiReferenceAvailable)
            }
            return await finish(
                AgentRuntime.ToolOutcome(
                    kind: .failed,
                    payload: failure,
                    error: .providerFailure(error.localizedDescription),
                    processMayHaveStarted: started,
                    projectWorkspaceEffect: effect
                ),
                summary: summary
            )
        } catch {
            terminalSession?.finish(status: "\(exitLabel): — · \(String(localized: "Command failed")): \(error.localizedDescription)")
            return await finish(
                .failed(
                    "Error: \(error.localizedDescription)",
                    error: .providerFailure(error.localizedDescription)
                ),
                summary: summary
            )
        }

        let terminalStatus = result.exitStatus.map { "\(exitLabel): \($0)" } ?? "\(exitLabel): —"
        terminalSession?.finish(status: terminalStatus + (result.terminationSignal.map {
            " · \(String(localized: "Signal")): \($0)"
        } ?? "") + (Self.feedNote(for: result).map { " · " + $0 } ?? ""))
        let (effect, replacements, nonTestFileEdits) = await recordWorkspaceChangesReportingReplacements(since: before)
        let verificationAction = TerminalBuildVerification.action(command)
        let counts = verificationAction == "test" ? ProjectTestSummaryParser.parse(result.transcript) : nil
        let receipt = verificationAction.map { action in
            AgentRuntime.ProjectCommandReceipt(
                commandKind: "terminal", action: action, packageManifestPath: nil, testFilter: nil,
                processExitStatus: result.exitStatus, terminationSignal: result.terminationSignal,
                executedTests: counts?.executed, passedTests: counts?.passed, workspaceEffect: effect,
                workspaceObservation: WorkspaceDigestObserver.capture(policy: policy))
        }
        let status = result.terminationSignal.map { "signal \($0)" }
            ?? "exit status \(result.exitStatus ?? -1)"
        // A long file replaced whole by the command (a heredoc, `cp`) is not
        // refused — the terminal stays the user's — but the result says so.
        let notes = replacements.map { AgentWriteDiscipline.commandReplacementText(path: $0.path, lines: $0.lines) }
        var testFailures: [TestFailureDigest.Failure]?
        let payload = await Self.modelObservation(
            of: result, command: command, policy: policy, buildFailureHistory: buildFailureHistory,
            verificationSucceeded: receipt?.verificationSucceeded, runID: taskID ?? commandLogRunID,
            apiReferenceAvailable: apiReferenceAvailable, filters: outputFilters,
            apiFacts: apiReferenceAvailable ? CompilerAPIFacts(configuration: tools.apiFacts) : nil, notes: notes,
            failedTests: { testFailures = Array($0.prefix(FailedTestRunRecord.maximumTests)) })
        var modelPayload: String?
        if result.succeeded, TerminalVerificationClassifier.swiftPackageAction(for: command) == "test",
           let passingSummary = TestFailureDigest.lineUnderStatus(payload), passingSummary.hasPrefix(TestFailureDigest.passLead),
           let report = EmptyTestReport.scan(paths: await changedTestPaths(), in: policy) {
            // Preserve the status and its summary line for verification. The
            // next line is an instruction only the model receives.
            modelPayload = String(payload[..<passingSummary.endIndex]) + "\n" + report.note
                + String(payload[passingSummary.endIndex...])
        }
        return await finish(
            AgentRuntime.ToolOutcome(
                kind: result.succeeded ? .succeeded : .failed,
                payload: payload,
                error: result.succeeded ? nil : .providerFailure("the command ended with \(status)"),
                projectCommandReceipt: receipt,
                processMayHaveStarted: true,
                projectWorkspaceEffect: effect,
                testFailures: testFailures,
                nonTestFileEdits: nonTestFileEdits
            ),
            summary: summary,
            modelPayload: modelPayload
        )
    }

    private func recordWorkspaceChanges(since before: WorkspaceChangeSnapshot) async -> AgentRuntime.ProjectWorkspaceEffect {
        await recordWorkspaceChangesReportingReplacements(since: before).effect
    }

    /// Also names the long files the command replaced whole.
    private func recordWorkspaceChangesReportingReplacements(since before: WorkspaceChangeSnapshot) async
        -> (effect: AgentRuntime.ProjectWorkspaceEffect, replacements: [(path: String, lines: Int)], nonTestFileEdits: Int) {
        let after = WorkspaceChangeSnapshot.capture(policy: policy)
        let changes = after.changes(since: before)
        let replacements = changes.compactMap {
            AgentWriteDiscipline.commandReplacement(path: $0.path, previous: $0.previous, resulting: $0.resulting)
        }
        var incomplete = !before.isComplete || !after.isComplete
        if let onWorkspaceChanges {
            do { try await onWorkspaceChanges(changes) }
            catch { incomplete = true }
        }
        ToolMutationPresentationContext.recordCommand(started: true, incomplete: incomplete)
        let nonTestFileEdits = changes.count { !FailedTestRunRecord.isTestPath($0.path) }
        return (!changes.isEmpty ? .changed : (incomplete ? .unverifiable : .unchanged), replacements, nonTestFileEdits)
    }

    /// Models often pass the project's absolute path, or `./Sources`, as cwd.
    static func projectRelativeDirectory(_ cwd: String?, root: URL) -> String? {
        guard var path = cwd?.trimmingCharacters(in: .whitespacesAndNewlines), !path.isEmpty else {
            return nil
        }
        for rootPath in Set([root.path, root.resolvingSymlinksInPath().path]) {
            if path == rootPath { return nil }
            if path.hasPrefix(rootPath + "/") {
                path = String(path.dropFirst(rootPath.count + 1))
                break
            }
        }
        while path.hasPrefix("./") { path.removeFirst(2) }
        while path.count > 1, path.hasSuffix("/") { path.removeLast() }
        return path.isEmpty || path == "." ? nil : path
    }

    static func summary(of command: String) -> String {
        let firstLine = command.split(separator: "\n", omittingEmptySubsequences: true).first.map(String.init) ?? command
        let trimmed = firstLine.trimmingCharacters(in: .whitespaces)
        return trimmed.count > 160 ? String(trimmed.prefix(160)) + "…" : trimmed
    }

    /// What the model reads of a finished command (spec 6.6), for the live tool
    /// and for the replay of recorded runs alike. Local models built with plain
    /// `swift build` and looped on raw, often truncated compiler output: a failed
    /// build reads as its first errors with their source lines and the repeat
    /// note, even through a pipe such as `| head` that hides the build's status;
    /// the raw log stays saved. Everything else reads as `observation` says. The
    /// whole result, `notes` included, stays within `maximumResultBytes`.
    static func modelObservation(
        of result: TerminalRunner.ExecutionResult,
        command: String,
        policy: WorkspacePathPolicy,
        buildFailureHistory: ModelBuildFailureHistory,
        verificationSucceeded: Bool?,
        runID: UUID,
        apiReferenceAvailable: Bool = false,
        filters: AgentHarnessConfiguration.OutputFilters = AgentHarnessConfiguration.default.outputFilters,
        apiFacts: CompilerAPIFacts? = nil,
        notes: [String] = [],
        failedTests: ([TestFailureDigest.Failure]) -> Void = { _ in }
    ) async -> String {
        let verificationAction = TerminalBuildVerification.action(command)
        let looksLikeBuild = verificationAction == "build" || verificationAction == "test"
            || command.range(of: #"\b(swift +(build|test|run)|xcodebuild|swiftc)\b"#, options: .regularExpression) != nil
        if looksLikeBuild {
            let hasErrors = !ModelBuildDiagnostics.report(in: result.transcript, policy: policy, failed: true).errors.isEmpty
            let failed = !result.succeeded || verificationSucceeded == false || hasErrors
            if failed, hasErrors {
                var head = [statusLine(result: result, counts: nil)]
                if let digest = outputView(of: result, command: command, verificationSucceeded: verificationSucceeded,
                                           filters: filters, policy: policy, failedTests: failedTests)?.digest {
                    head.append(digest)
                }
                let fixed = (head + notes).reduce(0) { $0 + $1.utf8.count + 1 }
                let report = await buildFailureHistory.observation(
                    log: result.transcript, command: command, succeeded: false, policy: policy, filters: filters,
                    apiFacts: apiFacts, runID: runID, maximumBytes: filters.maximumResultBytes - fixed)
                return (head + [report] + notes).joined(separator: "\n")
            } else if !failed {
                await buildFailureHistory.reset(command: command)
            }
        }
        return observation(result: result, action: nil, counts: nil, runID: runID,
                           apiReferenceAvailable: apiReferenceAvailable, workspacePath: policy.workspaceRoot.path,
                           command: command, verificationSucceeded: verificationSucceeded, filters: filters,
                           policy: policy, notes: notes, failedTests: failedTests)
    }

    /// The status line comes first so it survives any later summarization of
    /// a long log; the terminal's own summary stands right under it: a failed
    /// test run's failing tests, or "TESTS OK" / "BUILD OK". Then the output as
    /// `CommandOutputPresentation` shows it, or one sentence when there was
    /// none, then `notes`; all of it within `maximumResultBytes`.
    static func observation(
        result: TerminalRunner.ExecutionResult,
        action: String?,
        counts: ProjectTestSummary?,
        runID: UUID = UUID(),
        apiReferenceAvailable: Bool = false,
        workspacePath: String? = nil,
        command: String? = nil,
        verificationSucceeded: Bool? = nil,
        filters: AgentHarnessConfiguration.OutputFilters = AgentHarnessConfiguration.default.outputFilters,
        policy: WorkspacePathPolicy? = nil,
        notes: [String] = [],
        failedTests: ([TestFailureDigest.Failure]) -> Void = { _ in }
    ) -> String {
        var head = [statusLine(result: result, counts: counts)]
        let view = command.flatMap {
            outputView(of: result, command: $0, verificationSucceeded: verificationSucceeded, filters: filters,
                       policy: policy, failedTests: failedTests)
        }
        if let digest = view?.digest { head.append(digest) } else if let summary = view?.summary { head.append(summary) }
        if !result.succeeded, let workspacePath, WorkspacePrivacyAccess.isDenial(result.transcript) {
            head.append(WorkspacePrivacyAccess.guidance(for: workspacePath))
        }
        if action == "test", counts == nil || counts?.executed == 0, result.succeeded {
            head.append("No test count above zero (such as \"Executed 3 tests, with 0 failures\" or \"Ran 3 tests … OK\") was found, so this does not count as a passing test run. Run the tests again without cutting off their final summary.")
        }
        guard !result.transcript.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return (head + [noOutputSentence(result)] + notes).joined(separator: "\n")
        }
        let fixed = (head + notes).reduce(0) { $0 + $1.utf8.count + 1 }
        let output = CommandOutputPresentation.present(
            lead: view?.lead ?? [], shown: view?.shown ?? result.transcript, fullOutput: result.transcript,
            runID: runID, filters: filters, apiReferenceAvailable: apiReferenceAvailable,
            maximumBytes: filters.maximumResultBytes - fixed)
        return (head + [output] + notes).joined(separator: "\n")
    }

    static func statusLine(result: TerminalRunner.ExecutionResult, counts: ProjectTestSummary?) -> String {
        var status = result.terminationSignal.map { "[terminated by signal \($0)" }
            ?? "[exit status \(result.exitStatus ?? -1)"
        if let counts {
            status += " · tests \(counts.passed)/\(counts.executed) passed"
        }
        return status + "]"
    }

    /// What an empty output reads as: the outcome in words, so that an empty
    /// result is never read as a missing one.
    static func noOutputSentence(_ result: TerminalRunner.ExecutionResult) -> String {
        if let signal = result.terminationSignal { return "Command was terminated by signal \(signal) with no output." }
        let status = result.exitStatus ?? -1
        return status == 0 ? "Command succeeded (exit 0) with no output." : "Command failed (exit \(status)) with no output."
    }

    /// How the output of a build or test command reads (spec 6.6), or nil when it
    /// is shown as it is. A failed test run is led by its failing tests and the
    /// crash, if any (the digest); a run that ended with status 0 is reported
    /// failed only when its line hides the status (`|| true`, `; echo done`) and
    /// the runner's own summary says it failed: a passing run may print anything.
    /// For SwiftPM's `swift test` and `swift build` the lines each build and the
    /// test runner print about themselves give way to the runner's totals,
    /// "TESTS OK: …" or "BUILD OK (…)" (the summary): the failing tests are listed
    /// already, and a passing run needs no more. What else the line printed (a
    /// program's output, a test's own prints, `echo "EXIT=$?"`) stays. Other
    /// runners (pytest, unittest, xcodebuild) keep their log under the digest.
    static func outputView(
        of result: TerminalRunner.ExecutionResult,
        command: String,
        verificationSucceeded: Bool?,
        filters: AgentHarnessConfiguration.OutputFilters,
        policy: WorkspacePathPolicy? = nil,
        failedTests: ([TestFailureDigest.Failure]) -> Void = { _ in }
    ) -> (digest: String?, summary: String?, lead: [String], shown: String)? {
        let transcript = result.transcript
        let swiftPackage = TerminalVerificationClassifier.swiftPackageAction(for: command)
        let isTest = TerminalVerificationClassifier.action(for: command) == "test"
            || TerminalBuildVerification.action(command) == "test"
        func programLines(includingTestRunner: Bool) -> String {
            let lines = CommandOutputPresentation.plainLines(transcript)
            var build = IndexSet()
            for segment in ModelBuildDiagnostics.buildSegments(in: lines) { build.insert(integersIn: segment) }
            return lines.indices.filter { index in
                !build.contains(index) && !(includingTestRunner && TestFailureDigest.isRunnerLine(lines[index]))
            }.map { lines[$0] }.joined(separator: "\n")
        }
        if isTest, verificationSucceeded != true,
           !result.succeeded || (TerminalVerificationClassifier.masksTestStatus(command)
               && TestFailureDigest.runnerVerdict(transcript) == .failed),
           let report = TestFailureDigest.report(in: transcript, terminationSignal: result.terminationSignal,
                                                 messageCharacters: filters.failureMessageCharacters) {
            failedTests(report.failures)
            let digest = TestFailureDigest.text(report, filters: filters,
                                                locate: policy.map { testLocations(of: report.failures, in: $0, filters: filters) })
            guard swiftPackage == "test" else { return (digest, nil, [], transcript) }
            // After a crash only the whole run's total counts: an inner suite that
            // finished before it says nothing about the run.
            return (digest, nil, TestFailureDigest.runnerTotals(in: transcript, onlyTopLevel: report.crashed),
                    programLines(includingTestRunner: true))
        }
        if swiftPackage == "test", let passed = TestFailureDigest.passSummary(of: transcript) {
            return (nil, passed, [], programLines(includingTestRunner: true))
        }
        if swiftPackage == "build", let built = ModelBuildDiagnostics.successSummary(of: transcript) {
            return (nil, built, [], programLines(includingTestRunner: false))
        }
        return nil
    }

    /// Where each failing test is, as the project names it ("Tests/AppTests/
    /// AppTests.swift:12"), so that the model and the harness's diagnostic pack can
    /// open it: XCTest prints the whole path, Swift Testing only the file's name,
    /// which is looked for in the project once. Nil keeps the runner's own name.
    static func testLocations(
        of failures: [TestFailureDigest.Failure], in policy: WorkspacePathPolicy,
        filters: AgentHarnessConfiguration.OutputFilters
    ) -> (TestFailureDigest.Failure) -> String? {
        let roots = Set([policy.workspaceRoot.path, policy.workspaceRoot.resolvingSymlinksInPath().path])
            .map { $0.hasSuffix("/") ? $0 : $0 + "/" }
        let names = Set(failures.compactMap(\.file).filter { !$0.contains("/") })
        var byName: [String: String] = [:]
        if !names.isEmpty, let snapshot = try? policy.enumerateRecursively(
            maximumEntries: filters.sourceSearchEntries, maximumDepth: filters.sourceSearchDepth) {
            var found: [String: [String]] = [:]
            for entry in snapshot.entries where entry.kind == .file {
                let name = (entry.relativePath as NSString).lastPathComponent
                if names.contains(name) { found[name, default: []].append(entry.relativePath) }
            }
            for (name, paths) in found where paths.count == 1 { byName[name] = paths[0] }
        }
        return { failure in
            guard let file = failure.file, let location = failure.location else { return nil }
            let place = location.dropFirst((file as NSString).lastPathComponent.count)
            guard place.hasPrefix(":") else { return nil }
            if file.hasPrefix("/") {
                return roots.first { file.hasPrefix($0) }.map { String(file.dropFirst($0.count)) + place }
            }
            return byName[file].map { $0 + place }
        }
    }

    /// Keeps the beginning and the end of a long log; the end holds the error
    /// and the test summary.
    static func boundedTranscript(_ text: String, maximumBytes: Int) -> String {
        guard text.utf8.count > maximumBytes else { return text }
        let marker = "\n\n… \(text.utf8.count - maximumBytes) bytes of output omitted …\n\n"
        let headBytes = max(0, (maximumBytes - marker.utf8.count) / 4)
        let tailBytes = max(0, maximumBytes - marker.utf8.count - headBytes)
        let head = AgentToolbox.boundedUTF8(text, maximumBytes: headBytes)
        var tailData = Data(text.utf8.suffix(tailBytes))
        while !tailData.isEmpty, String(data: tailData, encoding: .utf8) == nil {
            tailData.removeFirst()
        }
        return head + marker + String(decoding: tailData, as: UTF8.self)
    }

    func finish(
        _ outcome: AgentRuntime.ToolOutcome,
        summary: String,
        modelPayload: String? = nil
    ) async -> AgentRuntime.ToolOutcome {
        if ToolMutationPresentationContext.commandObservation == nil {
            ToolMutationPresentationContext.recordCommand(started: outcome.processMayHaveStarted, incomplete: false)
        }
        let finished = AgentRuntime.ToolOutcome(
            kind: outcome.kind,
            payload: AgentToolbox.boundedUTF8(modelPayload ?? outcome.payload, maximumBytes: AgentToolbox.maxToolOutputBytes),
            error: outcome.error,
            projectCommandReceipt: outcome.projectCommandReceipt,
            processMayHaveStarted: outcome.processMayHaveStarted,
            projectWorkspaceEffect: outcome.projectWorkspaceEffect,
            testFailures: outcome.testFailures,
            nonTestFileEdits: outcome.nonTestFileEdits
        )
        await onEvent(Self.toolName, summary,
            AgentToolbox.boundedUTF8(outcome.payload, maximumBytes: AgentToolbox.maxToolOutputBytes), finished.kind)
        return finished
    }
}

/// Which of a repository's own hook scripts a command line will run. The
/// user's git commands keep their hooks (Git LFS uploads in `pre-push`,
/// formatters in `pre-commit`); what the app owes the user is to say so in
/// the approval, because a hook is a program the repository brought along.
/// Only hooks that exist, can be executed and are called for this command
/// are named.
enum TerminalGitHooks {
    /// githooks(5): the hooks each porcelain command calls.
    static let hooksByCommand: [String: [String]] = [
        "commit": ["pre-commit", "prepare-commit-msg", "commit-msg", "post-commit"],
        "merge": ["pre-merge-commit", "prepare-commit-msg", "commit-msg", "post-merge"],
        "pull": ["pre-merge-commit", "prepare-commit-msg", "commit-msg", "post-merge", "pre-rebase", "post-rewrite", "post-checkout"],
        "rebase": ["pre-rebase", "post-rewrite", "post-checkout", "prepare-commit-msg", "commit-msg", "post-commit"],
        "am": ["applypatch-msg", "pre-applypatch", "post-applypatch"],
        "cherry-pick": ["prepare-commit-msg", "commit-msg", "post-commit"],
        "revert": ["prepare-commit-msg", "commit-msg", "post-commit"],
        "checkout": ["post-checkout"],
        "switch": ["post-checkout"],
        "worktree": ["post-checkout"],
        "push": ["pre-push"],
        "gc": ["pre-auto-gc"],
    ]
    /// Commands that move a ref (`reference-transaction`) or write the index
    /// (`post-index-change`); a configured fsmonitor program runs with the
    /// second group and with the commands that only look at the work tree.
    static let refUpdating: Set<String> = [
        "commit", "merge", "pull", "fetch", "push", "rebase", "am", "cherry-pick", "revert", "checkout", "switch",
        "reset", "branch", "tag", "stash", "update-ref", "remote", "worktree",
    ]
    static let indexWriting: Set<String> = [
        "add", "rm", "mv", "commit", "merge", "pull", "rebase", "am", "cherry-pick", "revert", "checkout", "switch",
        "restore", "reset", "stash", "status", "apply", "update-index", "read-tree",
    ]
    static let workTreeReading: Set<String> = ["diff", "ls-files", "clean", "grep", "describe"]
    static let fsmonitor = "fsmonitor"
    /// What `--no-verify` leaves out, for the commands that take it.
    static let skippedByNoVerify: [String: Set<String>] = [
        "commit": ["pre-commit", "commit-msg"],
        "merge": ["pre-merge-commit", "commit-msg"],
        "pull": ["pre-merge-commit", "commit-msg"],
        "push": ["pre-push"],
        "rebase": ["pre-rebase"],
        "am": ["applypatch-msg", "pre-applypatch"],
    ]
    private static let wrappers: Set<String> = ["time", "command", "env", "xcrun", "nohup", "caffeinate", "exec"]
    private static let booleans: Set<String> = ["", "true", "false", "yes", "no", "on", "off", "1", "0"]

    /// `--no-verify`, or for `git commit` its short form `-n`, alone or in a
    /// group of short options before one that takes a value (`-anm "x"`). A
    /// word that is the value of the option before it (`-m -n`) is not an
    /// option, and nothing after `--` is.
    static func skipsVerification(_ subcommand: String, arguments: [String]) -> Bool {
        let longWithValue: Set<String> = ["--message", "--file", "--author", "--date", "--reuse-message",
                                          "--reedit-message", "--template", "--cleanup", "--fixup", "--squash"]
        var isValue = false
        for argument in arguments {
            if isValue { isValue = false; continue }
            if argument == "--" { return false }
            if argument == "--no-verify" { return true }
            guard subcommand == "commit", argument.hasPrefix("-") else { continue }
            if argument.hasPrefix("--") {
                isValue = longWithValue.contains(argument)
                continue
            }
            let options = Array(argument.dropFirst())
            for (index, option) in options.enumerated() {
                if option == "n" { return true }
                // The rest of the group, or the next word, is this option's value.
                if "mFCct".contains(option) { isValue = index == options.count - 1; break }
                if "Su".contains(option) { break }
            }
        }
        return false
    }

    /// The names, sorted, of the hook scripts `command` will run.
    static func triggered(
        by command: String, root: URL, cwd: String?,
        globalConfigurations: [URL] = GitRepositoryLayout.globalConfigurations
    ) -> [String] {
        var names: Set<String> = []
        // `cd Packages/App && git commit`: the repository is where the command went.
        var current = root.appendingPathComponent(cwd ?? ".")
        for words in TerminalVerificationClassifier.simpleCommands(in: command) {
            if words.count == 2, words[0] == "cd", !words[1].hasPrefix("-") {
                current = words[1].hasPrefix("/") ? URL(fileURLWithPath: words[1]) : current.appendingPathComponent(words[1])
                continue
            }
            var remaining = words[...]
            while let first = remaining.first, wrappers.contains(first) || first.contains("=") && !first.hasPrefix("-") {
                remaining = remaining.dropFirst()
            }
            // `GIT` is git where the volume does not tell case apart.
            guard let program = remaining.first,
                  ProtectedWorkspacePaths.canonicalName((program as NSString).lastPathComponent) == "git" else { continue }
            var arguments = Array(remaining.dropFirst()), directory: String?, hooksPath: String?
            var subcommand: String?
            while let argument = arguments.first {
                arguments.removeFirst()
                if argument == "-C", let value = arguments.first { directory = value; arguments.removeFirst() }
                else if argument == "-c", let value = arguments.first {
                    if value.lowercased().hasPrefix("core.hookspath=") { hooksPath = String(value.dropFirst("core.hookspath=".count)) }
                    arguments.removeFirst()
                } else if !argument.hasPrefix("-") { subcommand = argument; break }
            }
            guard let subcommand else { continue }
            var start = current
            if let directory {
                start = directory.hasPrefix("/") ? URL(fileURLWithPath: directory) : start.appendingPathComponent(directory)
            }
            guard let repository = GitRepositoryLayout.enclosingRepository(of: start) else { continue }
            let configuration = repository.common.appendingPathComponent("config")
            // A word git does not know as a command may be the user's alias
            // for anything: nothing is said about it rather than guessed.
            var called = hooksByCommand[subcommand] ?? []
            if skipsVerification(subcommand, arguments: arguments), let skipped = skippedByNoVerify[subcommand] {
                called.removeAll(where: skipped.contains)
            }
            if subcommand == "commit", arguments.contains("--amend") { called.append("post-rewrite") }
            if refUpdating.contains(subcommand) { called.append("reference-transaction") }
            if indexWriting.contains(subcommand) { called.append("post-index-change") }
            // The same resolution the protected hooks folder uses.
            let folder = GitRepositoryLayout.hooksDirectory(of: repository, explicit: hooksPath,
                                                            globalConfigurations: globalConfigurations)
            if let folder { names.formUnion(called.filter { provides($0, in: folder) }) }
            if indexWriting.contains(subcommand) || workTreeReading.contains(subcommand),
               let program = GitRepositoryLayout.value("fsmonitor", section: "core", inConfigurationAt: configuration,
                                                       gitDirectory: repository.common),
               !booleans.contains(program.lowercased()) {
                names.insert(fsmonitor)
            }
        }
        return names.sorted()
    }

    /// Whether `folder` really provides the hook `name`. The folder is
    /// asked the way git asks it, by that name, so a script stored under
    /// another spelling the volume takes for it (`Pre-Commit`) counts, as it
    /// runs. husky points git at a folder named `_` that holds a stub for
    /// every hook name; a stub runs the script of the same name one folder
    /// up and does nothing when there is none. Only the hooks that have
    /// such a script are the repository's.
    private static func provides(_ name: String, in folder: URL) -> Bool {
        var entry = stat()
        guard stat(folder.appendingPathComponent(name).path, &entry) == 0,
              entry.st_mode & S_IFMT == S_IFREG, entry.st_mode & 0o111 != 0 else { return false }
        guard folder.lastPathComponent == "_" else { return true }
        var script = stat()
        return stat(folder.deletingLastPathComponent().appendingPathComponent(name).path, &script) == 0
            && script.st_mode & S_IFMT == S_IFREG
    }

    #if DEBUG
    /// How many times the sentence was looked for: a command that shows no
    /// sheet must not look for it at all.
    static let sentencesBuiltForTesting = OSAllocatedUnfairLock(initialState: 0)
    #endif

    /// One sentence for the approval, in the user's language; nil when the
    /// command runs no hook of the repository.
    static func approvalSentence(for command: String, root: URL, cwd: String?) -> String? {
        #if DEBUG
        sentencesBuiltForTesting.withLock { $0 += 1 }
        #endif
        let names = triggered(by: command, root: root, cwd: cwd)
        guard !names.isEmpty else { return nil }
        return String(localized: "This command runs the repository’s own Git hook scripts: \(names.joined(separator: ", ")).")
    }
}

/// This value can only originate in the terminal provider after grammar and
/// canonical path validation; it is not parsed from model-supplied prose.
enum ProjectTerminalApprovalScope {
    final class Decision: @unchecked Sendable {
        private let lock = NSLock()
        private var value: WorkspaceAccessMode
        init(mode: WorkspaceAccessMode) { value = mode }
        var mode: WorkspaceAccessMode {
            get { lock.withLock { value } }
            set { lock.withLock { value = newValue } }
        }
    }
    @TaskLocal static var decision: Decision?
    @TaskLocal static var confined = false
    /// Why a command of the kind Project folder mode runs by itself is not
    /// confined this time, when the reason is one N22 added: it would change
    /// a protected path, or it uses the temporary folders every program
    /// shares (before N22 such a command ran, or failed, at once).
    enum Obstacle: Sendable, Equatable {
        case protectedPath
        case sharedTemporaryFolder
    }
    @TaskLocal static var obstacle: Obstacle?
    /// One more line for the approval sheet of this command, or nil: which
    /// of the repository's hook scripts it will run. The approval path calls
    /// it only when a sheet will be shown.
    @TaskLocal static var sheetNote: (@Sendable () -> String?)?
}

/// Classifies only literal invocations whose successful shell exit proves the
/// build ran. This supplies diagnostic evidence, never execution policy.
enum TerminalBuildVerification {
    static func action(_ command: String) -> String? {
        guard let invocations = literalInvocations(command),
              let index = invocations.firstIndex(where: { buildAction($0) != nil }),
              invocations[..<index].allSatisfy(isPreparation),
              let action = buildAction(invocations[index]) else { return nil }
        // Compound expansion is for builds. Test counts must still come
        // from the test command alone, without trailing Git output.
        if action == "test" {
            guard (index == 0 || (index == 1 && invocations[0].first == "cd")),
                  invocations.count == index + 1 else { return nil }
        }
        let build = invocations[index]
        let compiler = compilerWords(build)
        var ranOutput = false
        for invocation in invocations.dropFirst(index + 1) {
            if isGitMetadata(invocation) { continue }
            // Only the compiler's literal output may execute after the build;
            // arbitrary shell work could change the source after compilation.
            guard !ranOutput, let outputIndex = compiler.firstIndex(of: "-o"),
                  outputIndex + 1 < compiler.count, let run = invocation.first,
                  run.hasPrefix("./") || run.hasPrefix("/"),
                  (run as NSString).standardizingPath == (compiler[outputIndex + 1] as NSString).standardizingPath,
                  !invocation.contains(">") else { return nil }
            ranOutput = true
        }
        return action
    }

    private static func compilerWords(_ build: [String]) -> [String] {
        var words = build
        if words.first.map({ ($0 as NSString).lastPathComponent }) == "xcrun" {
            words.removeFirst()
            if words.first == "--sdk", words.count >= 3 { words.removeFirst(2) }
        }
        return words
    }

    private static func buildAction(_ build: [String]) -> String? {
        guard !build.contains(">") else { return nil }
        let words = compilerWords(build)
        guard let program = words.first.map({ ($0 as NSString).lastPathComponent }) else { return nil }
        let arguments = Array(words.dropFirst())
        let action: String
        if program == "swift", let verb = arguments.first, ["build", "run", "test"].contains(verb) {
            guard !arguments.contains(where: { ["--help", "-h", "--version", "--show-bin-path", "--skip-build", "--list-tests", "list"].contains($0) }) else { return nil }
            action = verb == "test" ? "test" : "build"
        } else if program == "xcodebuild", let xcodeAction = xcodeAction(arguments) {
            action = xcodeAction
        } else if ["swiftc", "clang", "clang++", "cc", "gcc", "g++"].contains(program) {
            guard !arguments.contains(where: {
                ["--help", "-help", "--version", "-version", "-v", "-###", "-E", "-M", "-MM", "-typecheck", "-parse", "-scan-dependencies"].contains($0)
                    || $0.hasPrefix("-print") || $0.hasPrefix("-dump") || $0.hasPrefix("-driver-print")
            }), arguments.contains(where: {
                !$0.hasPrefix("-") && ["swift", "c", "cc", "cpp", "cxx", "m", "mm", "s"].contains(($0 as NSString).pathExtension.lowercased())
            }) else { return nil }
            action = "build"
        } else { return nil }
        return action
    }

    private static func isPreparation(_ words: [String]) -> Bool {
        guard let program = words.first else { return false }
        let arguments = Array(words.dropFirst())
        if program == "cd" { return arguments.count == 1 && !arguments[0].hasPrefix("-") }
        if program == "mkdir" || program == "/bin/mkdir" {
            return !arguments.isEmpty && arguments.allSatisfy { !$0.hasPrefix("-") || $0 == "-p" || $0 == "--" }
        }
        if program == "printf" || program == "echo" || program == "/usr/bin/printf" || program == "/bin/echo" {
            guard let redirect = words.firstIndex(of: ">"), redirect > 1,
                  redirect == words.count - 2,
                  words.filter({ $0 == ">" }).count == 1 else { return false }
            return true
        }
        return isGitMetadata(words) || gitArguments(words)?.first == "init"
    }

    private static func gitArguments(_ words: [String]) -> [String]? {
        guard words.first == "git" || words.first == "/usr/bin/git", !words.contains(">") else { return nil }
        var arguments = Array(words.dropFirst())
        while arguments.count >= 2, arguments[0] == "-C" || arguments[0] == "-c" {
            if arguments[0] == "-c" {
                // These literals suppress hooks/signing/monitor helpers in QA
                // commands. Arbitrary config or shell aliases are not proof.
                guard ["core.hooksPath=/dev/null", "core.fsmonitor=false", "commit.gpgsign=false"].contains(arguments[1])
                else { return nil }
            }
            arguments.removeFirst(2)
        }
        return arguments
    }

    private static func gitConfigurationOverrides(_ words: [String]) -> Set<String> {
        var arguments = Array(words.dropFirst()), overrides: Set<String> = []
        while arguments.count >= 2, arguments[0] == "-C" || arguments[0] == "-c" {
            if arguments[0] == "-c" { overrides.insert(arguments[1]) }
            arguments.removeFirst(2)
        }
        return overrides
    }

    private static func isGitMetadata(_ words: [String]) -> Bool {
        guard let arguments = gitArguments(words), let action = arguments.first else { return false }
        if action == "config" {
            let values = arguments.dropFirst().filter { $0 != "--local" }
            return values.count == 2 && ["user.name", "user.email"].contains(values.first ?? "")
        }
        let options = Array(arguments.dropFirst())
        switch action {
        case "log":
            // --output writes a working file after compilation. Only the
            // literal read-only summary forms used by build receipts qualify.
            return options.allSatisfy { $0 == "-1" || $0 == "--oneline" || $0.hasPrefix("--format=") || $0.hasPrefix("--pretty=") }
        case "status":
            return options.allSatisfy { ["-s", "--short", "-sb", "--branch", "--porcelain", "--porcelain=v1", "--porcelain=v2"].contains($0) }
        case "add":
            return !options.isEmpty && options.allSatisfy { !$0.hasPrefix("-") || $0 == "--" }
        case "commit":
            // Hooks/signing programs can mutate build inputs after the compiler.
            // Confirmation requires explicit suppression and an index-only commit.
            let overrides = gitConfigurationOverrides(words)
            guard overrides.contains("core.hooksPath=/dev/null"), overrides.contains("commit.gpgsign=false") else { return false }
            var remaining = options, hasMessage = false
            while let option = remaining.first {
                if ["-q", "--quiet", "--allow-empty"].contains(option) { remaining.removeFirst() }
                else if ["-m", "--message", "-qm"].contains(option), remaining.count >= 2 {
                    hasMessage = true; remaining.removeFirst(2)
                } else { return false }
            }
            return hasMessage
        default: return false
        }
    }

    private static func xcodeAction(_ arguments: [String]) -> String? {
        let valueOptions: Set<String> = ["-project", "-workspace", "-scheme", "-configuration", "-destination", "-sdk", "-arch",
            "-xcconfig", "-derivedDataPath", "-resultBundlePath", "-clonedSourcePackagesDirPath", "-jobs"]
        let flags: Set<String> = ["-quiet", "-verbose", "-parallelizeTargets", "-disableAutomaticPackageResolution",
            "-onlyUsePackageVersionsFromResolvedFile", "-skipPackageUpdates", "-skipPackagePluginValidation", "-skipMacroValidation"]
        var index = 0, lastAction: String?
        while index < arguments.count {
            let argument = arguments[index]
            if valueOptions.contains(argument) {
                guard index + 1 < arguments.count else { return nil }
                index += 2; continue
            }
            if ["build", "test", "clean", "archive", "analyze"].contains(argument) { lastAction = argument }
            else if !flags.contains(argument), !argument.contains("=") { return nil }
            index += 1
        }
        return lastAction == "build" || lastAction == "test" ? lastAction : nil
    }

    private static func literalInvocations(_ command: String) -> [[String]]? {
        var calls: [[String]] = [], words: [String] = [], word = ""
        var quote: Character?, hasWord = false
        let characters = Array(command)
        var index = 0
        func flushWord() {
            if hasWord { words.append(word); word = ""; hasWord = false }
        }
        while index < characters.count {
            let character = characters[index]
            if let current = quote {
                if character == current { quote = nil }
                else {
                    if current == "\"", "$`\\".contains(character) { return nil }
                    word.append(character)
                }
            } else if character == "'" || character == "\"" {
                quote = character; hasWord = true
            } else if character == "&", index + 1 < characters.count, characters[index + 1] == "&" {
                flushWord()
                guard !words.isEmpty else { return nil }
                calls.append(words); words = []; index += 1
            } else if character == ">" {
                flushWord(); words.append(">")
            } else if "\n\r;$`|&(){}[]*?~\\<>#".contains(character) {
                return nil
            } else if character.isWhitespace { flushWord() }
            else { word.append(character); hasWord = true }
            index += 1
        }
        flushWord()
        guard quote == nil, !words.isEmpty else { return nil }
        calls.append(words)
        return calls
    }
}

/// Process output is presentation, not a permission or completion decision.
/// The model reads a bounded view of it (spec 6.6); the complete captured bytes
/// go to a private system-temporary log, away from the project being changed,
/// and the view names that log.
enum CommandOutputPresentation {
    typealias Filters = AgentHarnessConfiguration.OutputFilters

    static func compact(
        _ transcript: String,
        runID: UUID,
        filters: Filters = AgentHarnessConfiguration.default.outputFilters,
        apiReferenceAvailable: Bool = false
    ) -> String {
        present(lead: [], shown: transcript, fullOutput: transcript, runID: runID, filters: filters,
                apiReferenceAvailable: apiReferenceAvailable)
    }

    /// `lead` (the app's own summary lines), then `shown`: as it is while it is
    /// at most `longOutputBytes` and fits `maximumBytes` (by default the result's
    /// own bound), otherwise its first and last lines within what is left. The
    /// log keeps `fullOutput` whole, and the view ends with, or marks the cut
    /// with, the log's path.
    static func present(
        lead: [String],
        shown: String,
        fullOutput: String,
        runID: UUID,
        filters: Filters,
        apiReferenceAvailable: Bool,
        maximumBytes: Int? = nil
    ) -> String {
        let needsHint = apiReferenceAvailable && CommandAPIReferenceHint.matches(fullOutput)
        let hasOutput = !fullOutput.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        var body = shown
        if needsHint, body.contains(CommandAPIReferenceHint.text) {
            body = body.split(separator: "\n", omittingEmptySubsequences: false)
                .filter { $0.trimmingCharacters(in: .whitespaces) != CommandAPIReferenceHint.text }
                .joined(separator: "\n")
        }
        // Spec 6.6: the whole output is always saved, and the result names it.
        let log = hasOutput ? CommandOutputLog.save(fullOutput, runID: runID) : nil
        let location = log.map { "Full command output: \($0.path)" } ?? "Full command output could not be saved."
        let limit = max(512, maximumBytes ?? filters.maximumResultBytes)
        func compose(_ parts: [String]) -> String {
            var text = ""
            for part in parts where !part.isEmpty {
                if !text.isEmpty, !text.hasSuffix("\n") { text += "\n" }
                text += part
            }
            return text
        }
        let ends = (lead.joined(separator: "\n"), needsHint ? CommandAPIReferenceHint.text : "")
        if body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return compose([ends.0, hasOutput ? location : "", ends.1])
        }
        // Short output is evidence in its original order, including blank
        // lines and whitespace.
        let whole = compose([ends.0, body, location, ends.1])
        if body.utf8.count <= filters.longOutputBytes, whole.utf8.count <= limit { return whole }
        let room = limit - compose([ends.0, "-", ends.1]).utf8.count
        let cut = compose([ends.0, headAndTail(body, log: log, filters: filters, maximumBytes: room), ends.1])
        return AgentToolbox.boundedUTF8(cut, maximumBytes: limit)
    }

    /// The first `headLines` and the last `tailLines` lines, each cut after
    /// `maximumLineBytes`, and a mark that says how many lines were skipped and
    /// where the whole output is. The two ends together stay within the size
    /// that made the output long (`longOutputBytes`), and the whole cut within
    /// `maximumBytes`: with long lines there are fewer of them, the head taking
    /// at most a third. Error lines among the skipped ones (at most
    /// `skippedErrorLines`, each once, as room allows) are kept in their place,
    /// so a failure in the middle of a long log still shows. Compiler and linker
    /// invocations, kilobytes of flags each, are never shown.
    static func headAndTail(_ text: String, log: URL?, filters: Filters, maximumBytes: Int? = nil) -> String {
        var lines: [String] = []
        for line in plainLines(text) {
            if isLongInvocation(line) {
                if lines.last != invocationMark { lines.append(invocationMark) }
            } else {
                lines.append(line)
            }
        }
        while lines.first?.trimmingCharacters(in: .whitespaces).isEmpty == true { lines.removeFirst() }
        while lines.last?.trimmingCharacters(in: .whitespaces).isEmpty == true { lines.removeLast() }
        let lineBytes = max(16, filters.maximumLineBytes)
        let place = log.map { "full log: \($0.path)" } ?? "the full output could not be saved"
        let limit = maximumBytes ?? Int.max / 2
        // The longest the first mark can be, and the path line of an uncut view.
        let reserve = "[… \(lines.count) lines skipped; \(place)]".utf8.count + 1
        let budget = max(lineBytes, min(filters.longOutputBytes, limit - reserve))
        var head = 0, headBytes = 0
        while head < min(max(0, filters.headLines), lines.count) {
            let size = clipped(lines[head], maximumBytes: lineBytes).utf8.count + 1
            if head > 0, headBytes + size > budget / 3 { break }
            headBytes += size
            head += 1
        }
        var tail = 0, tailBytes = 0
        while tail < min(max(0, filters.tailLines), lines.count - head) {
            let size = clipped(lines[lines.count - 1 - tail], maximumBytes: lineBytes).utf8.count + 1
            if tail > 0, headBytes + tailBytes + size > budget { break }
            tailBytes += size
            tail += 1
        }
        let middle = lines[head..<(lines.count - tail)]
        var shown = lines[..<head].map { clipped($0, maximumBytes: lineBytes) }
        guard !middle.isEmpty else {
            // Few lines, but long ones: every line, each cut.
            shown += lines[head...].map { clipped($0, maximumBytes: lineBytes) }
            return (shown + [log.map { "Full command output: \($0.path)" } ?? "Full command output could not be saved."])
                .joined(separator: "\n")
        }
        var kept = Set<Int>()
        var seen = Set<String>()
        var used = headBytes + tailBytes + reserve
        for index in middle.indices where kept.count < max(0, filters.skippedErrorLines) && isDiagnostic(lines[index]) {
            // The line and the short mark after it.
            let size = clipped(lines[index], maximumBytes: lineBytes).utf8.count + 1 + "[… \(middle.count) lines skipped]".utf8.count + 1
            guard used + size <= limit else { break }
            if seen.insert(lines[index]).inserted {
                kept.insert(index)
                used += size
            }
        }
        var gap = 0
        var marked = false
        func mark() {
            guard gap > 0 else { return }
            shown.append("[… \(gap) line\(gap == 1 ? "" : "s") skipped" + (marked ? "]" : "; \(place)]"))
            marked = true
            gap = 0
        }
        for index in middle.indices {
            if kept.contains(index) {
                mark()
                shown.append(clipped(lines[index], maximumBytes: lineBytes))
            } else {
                gap += 1
            }
        }
        mark()
        if !marked { shown.append("[\(place)]") }
        shown += lines[(lines.count - tail)...].map { clipped($0, maximumBytes: lineBytes) }
        return shown.joined(separator: "\n")
    }

    static let invocationMark = "[compiler invocation omitted]"

    /// The output's lines as a terminal shows them: colour and cursor codes
    /// removed, and a line redrawn with carriage returns read as its last state;
    /// an error drawn over stays.
    static func plainLines(_ text: String) -> [String] {
        var result: [String] = []
        for raw in text.replacingOccurrences(of: "\r\n", with: "\n").split(separator: "\n", omittingEmptySubsequences: false) {
            var line = String(raw)
            if line.contains("\u{1B}") {
                for pattern in [#"\x1B\][^\x07\x1B]*(?:\x07|\x1B\\)"#, #"\x1B\[[0-?]*[ -/]*[@-~]"#, #"\x1B[@-_]"#] {
                    line = line.replacingOccurrences(of: pattern, with: "", options: .regularExpression)
                }
            }
            if line.contains("\r") {
                let frames = line.components(separatedBy: "\r").filter { !$0.isEmpty }
                result += frames.dropLast().filter(isDiagnostic) + [frames.last ?? ""]
            } else {
                result.append(line)
            }
        }
        if result.last == "" { result.removeLast() }
        return result
    }

    /// Seconds as the summaries print them: "12.3", "0.81", "0.004".
    static func seconds(_ value: Double) -> String {
        let value = max(0, value.isFinite ? value : 0)
        return String(format: value >= 10 ? "%.1f" : value >= 0.1 ? "%.2f" : "%.3f", value)
    }

    static func isDiagnostic(_ line: String) -> Bool {
        line.range(of: #"(?i)(\berror(?:\[[^\]]+\])?:|\bfatal\b|\bfailed\b|\bfail\b|\btraceback\b|\bXCTAssert\w*|\bnpm ERR!|\b\w*(?:Error|Exception):)"#,
                   options: .regularExpression) != nil
    }

    private static func isLongInvocation(_ line: String) -> Bool {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        guard trimmed.count > 160 else { return false }
        let prefixes = ["SwiftCompile ", "SwiftDriver ", "SwiftEmitModule ", "CompileC ",
                        "Ld ", "Command line:", "Command line invocation:", "cd ", "$ ", "+ ", "> "]
        if prefixes.contains(where: trimmed.hasPrefix) { return true }
        // Verbose drivers can prefix an invocation with a package warning or
        // phase label, so the executable is not always the first word.
        return trimmed.range(
            of: #"(?:^|\s)(?:[^\s]*/)?(?:swiftc|swift-frontend|clang(?:\+\+)?|cc|gcc|g\+\+|ld|libtool)\s+-"#,
            options: .regularExpression) != nil
    }

    /// At most `maximumBytes` of `line`, whole characters, "…" where it was cut.
    static func clipped(_ line: String, maximumBytes: Int) -> String {
        AgentToolbox.boundedUTF8(line, maximumBytes: maximumBytes)
    }
}

/// Whether this macOS applies the strict confinement profile, asked once per
/// process through the helper with a confined `pwd`. Only the helper's own
/// answer is kept; anything else is asked again next time.
actor StrictConfinementProbe {
    static let shared = StrictConfinementProbe()
    private var known: Bool?

    func available(runner: TerminalRunner, root: URL, temporaryRoots: [URL]) async -> Bool {
        if let known { return known }
        guard let result = try? await runner.run(rootURL: root, workingDirectory: nil, command: "pwd",
                                                 confinedTemporaryRoots: temporaryRoots) else { return false }
        if result.succeeded, result.confinement == .strict { known = true; return true }
        if result.transcript.contains(ProjectTerminalPolicy.strictConfinementUnavailable) { known = false }
        return false
    }
}

enum CommandOutputLog {
    static let directory = FileManager.default.temporaryDirectory
        .appendingPathComponent("LLMmini-command-logs", isDirectory: true)
    static let retentionInterval: TimeInterval = 7 * 24 * 60 * 60
    /// Set while a Temporary chat's command runs. Its run folder then holds
    /// `temporaryMarker`, and the next launch and Erase All remove every
    /// marked folder without the chat's records, which a crash takes with it.
    @TaskLocal static var temporaryChat = false
    static let temporaryMarker = ".temporary-chat"

    /// Where one run's logs are kept; the folder exists once that run has
    /// produced output long enough to be saved.
    static func folder(forRun runID: UUID, in directory: URL = CommandOutputLog.directory) -> URL {
        directory.appendingPathComponent(runID.uuidString.lowercased(), isDirectory: true)
    }

    /// The runs whose log folder a command line names. Whether such a run
    /// is the caller's to read is the caller's question; the path check and
    /// the kernel rule still decide what the command may open.
    static func runs(namedIn command: String, limit: Int = 8) -> [UUID] {
        let marker = directory.lastPathComponent + "/"
        var found: [UUID] = []
        var rest = Substring(command)
        while found.count < limit, let range = rest.range(of: marker) {
            rest = rest[range.upperBound...]
            if let run = UUID(uuidString: String(rest.prefix(36))), !found.contains(run) { found.append(run) }
        }
        return found
    }

    static func save(_ transcript: String, runID: UUID, in directory: URL = CommandOutputLog.directory) -> URL? {
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true,
                                                    attributes: [.posixPermissions: 0o700])
        } catch { return nil }
        let parent = Darwin.open(directory.path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard parent >= 0 else { return nil }
        defer { Darwin.close(parent) }
        var owner = stat()
        guard fstat(parent, &owner) == 0, owner.st_uid == getuid(), owner.st_mode & 0o077 == 0 else { return nil }
        do { try lock(parent) } catch { return nil }
        defer { _ = flock(parent, LOCK_UN) }
        let run = runID.uuidString.lowercased()
        guard mkdirat(parent, run, 0o700) == 0 || errno == EEXIST else { return nil }
        let folder = openat(parent, run, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard folder >= 0 else { return nil }
        defer { Darwin.close(folder) }
        guard fstat(folder, &owner) == 0, owner.st_uid == getuid(), owner.st_mode & 0o077 == 0 else { return nil }
        // The marker is on disk before any output is.
        if temporaryChat {
            let marker = openat(folder, temporaryMarker, O_WRONLY | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0o600)
            guard marker >= 0 else { return nil }
            Darwin.close(marker)
        }
        // Logs are numbered in the run's folder ("12.log"): every command keeps
        // one, and its path is in every result the model reads, so it is short.
        var number = 0
        try? enumerate(folder) { if $0 != temporaryMarker { number += 1 } }
        var name = ""
        var descriptor: Int32 = -1
        for _ in 0..<1_000 {
            number += 1
            name = "\(number).log"
            descriptor = openat(folder, name, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o600)
            if descriptor >= 0 || errno != EEXIST { break }
        }
        guard descriptor >= 0 else { return nil }
        let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        do {
            try handle.write(contentsOf: Data(transcript.utf8))
            try handle.close()
            return directory.appendingPathComponent(run, isDirectory: true).appendingPathComponent(name)
        } catch {
            try? handle.close()
            _ = unlinkat(folder, name, 0)
            return nil
        }
    }

    /// Chat deletion owns these run IDs. Open directories without following
    /// links and unlink only their entries, never a replacement path's target.
    static func erase(runIDs: Set<UUID>, in directory: URL = CommandOutputLog.directory) throws {
        guard !runIDs.isEmpty, let parent = try openOwnedDirectory(directory.path) else { return }
        defer { Darwin.close(parent) }
        try lock(parent)
        defer { _ = flock(parent, LOCK_UN) }
        for id in runIDs { try eraseRun(id.uuidString.lowercased(), parent: parent) }
    }

    /// Called at launch. Unrecognized folders and links are left alone; the
    /// directory's last-write time advances whenever a new command log arrives.
    static func purgeExpired(in directory: URL = CommandOutputLog.directory, now: Date = .now) {
        guard let parent = try? openOwnedDirectory(directory.path) else { return }
        defer { Darwin.close(parent) }
        do { try lock(parent) } catch { return }
        defer { _ = flock(parent, LOCK_UN) }
        let cutoff = now.addingTimeInterval(-retentionInterval).timeIntervalSince1970
        try? enumerate(parent) { name in
            guard UUID(uuidString: name)?.uuidString.lowercased() == name else { return }
            var status = stat()
            guard fstatat(parent, name, &status, AT_SYMLINK_NOFOLLOW) == 0,
                  status.st_mode & S_IFMT == S_IFDIR, status.st_uid == getuid(),
                  Double(status.st_mtimespec.tv_sec) + Double(status.st_mtimespec.tv_nsec) / 1_000_000_000 < cutoff
                    || isTemporary(name, parent: parent)
            else { return }
            try? eraseRun(name, parent: parent)
        }
    }

    /// Erase All: every Temporary chat's log folder, found by its marker.
    static func eraseTemporary(in directory: URL = CommandOutputLog.directory) throws {
        guard let parent = try openOwnedDirectory(directory.path) else { return }
        defer { Darwin.close(parent) }
        try lock(parent)
        defer { _ = flock(parent, LOCK_UN) }
        var marked: [String] = []
        try enumerate(parent) { name in
            if UUID(uuidString: name)?.uuidString.lowercased() == name, isTemporary(name, parent: parent) { marked.append(name) }
        }
        for name in marked { try eraseRun(name, parent: parent) }
    }

    private static func isTemporary(_ run: String, parent: Int32) -> Bool {
        var status = stat()
        return fstatat(parent, run + "/" + temporaryMarker, &status, AT_SYMLINK_NOFOLLOW) == 0
            && status.st_mode & S_IFMT == S_IFREG
    }

    // Serialize writers and erasers across app processes. In particular, an
    // expiry decision and its deletion cannot straddle a new command write.
    private static func lock(_ descriptor: Int32) throws {
        while flock(descriptor, LOCK_EX) != 0 {
            if errno == EINTR { continue }
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }

    private static func openOwnedDirectory(_ path: String) throws -> Int32? {
        let descriptor = Darwin.open(path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard descriptor >= 0 else {
            if errno == ENOENT { return nil }
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        var status = stat()
        guard fstat(descriptor, &status) == 0, status.st_uid == getuid(), status.st_mode & 0o077 == 0 else {
            Darwin.close(descriptor)
            throw POSIXError(.EACCES)
        }
        return descriptor
    }

    private static func eraseRun(_ name: String, parent: Int32) throws {
        let folder = openat(parent, name, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        guard folder >= 0 else {
            if errno == ENOENT { return }
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { Darwin.close(folder) }
        var original = stat()
        guard fstat(folder, &original) == 0, original.st_uid == getuid(), original.st_mode & 0o077 == 0 else {
            throw POSIXError(.EACCES)
        }
        try enumerate(folder) { entry in
            var status = stat()
            guard fstatat(folder, entry, &status, AT_SYMLINK_NOFOLLOW) == 0 else {
                if errno == ENOENT { return }
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            // A log directory has no subdirectories. Refuse unexpected trees
            // rather than recursively following unrelated filesystem content.
            guard status.st_uid == getuid(), status.st_mode & S_IFMT != S_IFDIR else {
                throw POSIXError(.EACCES)
            }
            guard unlinkat(folder, entry, 0) == 0 || errno == ENOENT else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
        }
        var current = stat()
        guard fstatat(parent, name, &current, AT_SYMLINK_NOFOLLOW) == 0 else {
            if errno == ENOENT { return }
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        guard current.st_dev == original.st_dev, current.st_ino == original.st_ino,
              current.st_mode & S_IFMT == S_IFDIR else { throw POSIXError(.EAGAIN) }
        guard unlinkat(parent, name, AT_REMOVEDIR) == 0 || errno == ENOENT else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
    }

    private static func enumerate(_ descriptor: Int32, body: (String) throws -> Void) throws {
        let duplicate = dup(descriptor)
        guard duplicate >= 0, let stream = fdopendir(duplicate) else {
            if duplicate >= 0 { Darwin.close(duplicate) }
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { closedir(stream) }
        while true {
            errno = 0
            guard let entry = readdir(stream) else {
                if errno != 0 { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
                return
            }
            guard let name = DarwinDirectoryEntry.name(entry) else { throw POSIXError(.EIO) }
            if name != ".", name != ".." { try body(name) }
        }
    }
}

/// One local declaration lookup reminder per result, only when the receiving
/// agent actually has the lookup tool. It never changes command execution.
enum CommandAPIReferenceHint {
    static let text = "Check the real declaration with api_reference before changing the code."

    static func matches(_ output: String) -> Bool {
        output.range(of: #"(?i)(has no member|cannot find[^\n]*in scope|no such module|is inaccessible due to|missing argument for parameter)"#,
                     options: .regularExpression) != nil
    }
}
