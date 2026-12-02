import Darwin
import CoreFoundation
import Foundation
import MLXLMCommon

enum GitAutomationError: LocalizedError, Equatable, Sendable {
    case unavailable
    case unsafeRepository(String)
    case requestTooLarge
    case timedOut
    case outputTooLarge(Int)
    case helperFailed(String)
    case invalidUTF8

    var errorDescription: String? {
        switch self {
        case .unavailable:
            return "Secure Git helper is unavailable in this build."
        case .unsafeRepository(let reason):
            return "Git repository is unavailable: \(reason)"
        case .requestTooLarge:
            return "Secure Git request exceeds its size limit."
        case .timedOut:
            return "Git command exceeded the 15-second limit."
        case .outputTooLarge(let limit):
            return "Git output exceeds the \(limit)-byte limit."
        case .helperFailed(let message):
            return WorkspacePrivacyAccess.explaining("Secure Git helper failed: \(message)")
        case .invalidUTF8:
            return "Git returned output that is not valid UTF-8 text."
        }
    }
}

enum GitRepositoryPolicy {
    private static let maximumScannedEntries = 100_000
    private static let maximumDirectoryDepth = 128

    struct ValidatedRepository: Equatable, Sendable {
        let workspace: ValidatedWorkspaceRoot
        let gitDirectory: GitDirectoryIdentity

        var url: URL { workspace.url }
    }

    static func validate(
        rootURL: URL,
        expectedWorkspace: WorkspacePathPolicy? = nil,
        additionalPaths: [String] = []
    ) throws -> ValidatedRepository {
        try WorkspaceRootValidator.withValidatedDirectoryDescriptor(rootURL) { validated, rootFD in
            // Check before inspecting .git or scanning repository files. A
            // replaced root must not inherit a pending command's approval.
            if let expectedWorkspace,
               !expectedWorkspace.matchesValidatedRoot(validated) {
                throw WorkspacePathPolicyError.workspaceIdentityChanged
            }
            let gitFD = ".git".withCString { name in
                Darwin.openat(rootFD, name, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
            }
            guard gitFD >= 0 else {
                if errno == EACCES || errno == EPERM {
                    throw WorkspaceRootValidationError.accessFailed(validated.url.path, errno)
                }
                throw GitAutomationError.unsafeRepository(
                    "only a standalone .git directory inside the selected workspace is supported"
                )
            }
            defer { Darwin.close(gitFD) }

            if entryExists(name: "commondir", directoryFD: gitFD) {
                throw GitAutomationError.unsafeRepository("linked worktrees are not supported")
            }
            let objectsFD = "objects".withCString { name in
                Darwin.openat(gitFD, name, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
            }
            guard objectsFD >= 0 else {
                throw GitAutomationError.unsafeRepository(WorkspacePrivacyAccess.failure(".git/objects is missing or unsafe", code: errno))
            }
            defer { Darwin.close(objectsFD) }
            let infoFD = "info".withCString { name in
                Darwin.openat(objectsFD, name, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
            }
            if infoFD >= 0 {
                defer { Darwin.close(infoFD) }
                if entryExists(name: "alternates", directoryFD: infoFD) {
                    throw GitAutomationError.unsafeRepository("object alternates are not supported")
                }
            } else if errno != ENOENT {
                throw GitAutomationError.unsafeRepository(WorkspacePrivacyAccess.failure(".git/objects/info is unsafe", code: errno))
            }
            var attributeBytes = 0
            let gitInfoFD = "info".withCString { name in
                Darwin.openat(gitFD, name, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
            }
            if gitInfoFD >= 0 {
                defer { Darwin.close(gitInfoFD) }
                if entryExists(name: "attributes", directoryFD: gitInfoFD) {
                    do {
                        attributeBytes += try GitAttributePolicy.validateFile(
                            name: "attributes", directoryFD: gitInfoFD, label: ".git/info/attributes"
                        )
                    } catch {
                        throw GitAutomationError.unsafeRepository(error.localizedDescription)
                    }
                }
            } else if errno != ENOENT {
                throw GitAutomationError.unsafeRepository(WorkspacePrivacyAccess.failure(".git/info is unsafe", code: errno))
            }

            let exclusions = GitAttributeScanExclusions.capture(
                rootFD: rootFD, gitFD: gitFD, additionalPaths: additionalPaths
            )
            var scannedEntries = 0
            try validateWorktreeAttributeFiles(
                directoryFD: rootFD,
                depth: 0,
                excludedRootDirectories: exclusions.rootDirectories,
                scannedEntries: &scannedEntries,
                attributeBytes: &attributeBytes
            )
            do { try exclusions.revalidate(rootFD: rootFD, gitFD: gitFD) }
            catch { throw GitAutomationError.unsafeRepository(error.localizedDescription) }
            return ValidatedRepository(
                workspace: validated,
                gitDirectory: try identity(of: gitFD, label: ".git")
            )
        }
    }

    static func revalidate(
        _ expected: ValidatedRepository,
        expectedWorkspace: WorkspacePathPolicy? = nil
    ) throws {
        let current = try validate(rootURL: expected.url, expectedWorkspace: expectedWorkspace)
        guard current.workspace == expected.workspace,
              current.gitDirectory == expected.gitDirectory
        else {
            throw GitAutomationError.unsafeRepository(
                "workspace or .git identity changed while Git was running"
            )
        }
    }

    private static func identity(of descriptor: Int32, label: String) throws -> GitDirectoryIdentity {
        var status = stat()
        guard Darwin.fstat(descriptor, &status) == 0,
              (status.st_mode & S_IFMT) == S_IFDIR
        else {
            throw GitAutomationError.unsafeRepository("\(label) identity is unavailable")
        }
        return GitDirectoryIdentity(
            device: Int64(status.st_dev),
            inode: UInt64(status.st_ino),
            birthSeconds: Int64(status.st_birthtimespec.tv_sec),
            birthNanoseconds: Int64(status.st_birthtimespec.tv_nsec)
        )
    }

    private static func validateWorktreeAttributeFiles(
        directoryFD: Int32,
        depth: Int,
        excludedRootDirectories: Set<String>,
        scannedEntries: inout Int,
        attributeBytes: inout Int
    ) throws {
        guard depth <= maximumDirectoryDepth else {
            throw GitAutomationError.unsafeRepository("workspace directory depth exceeds the safety limit")
        }
        let duplicated = Darwin.dup(directoryFD)
        guard duplicated >= 0, let directory = Darwin.fdopendir(duplicated) else {
            if duplicated >= 0 { Darwin.close(duplicated) }
            throw GitAutomationError.unsafeRepository("workspace could not be scanned safely")
        }
        defer { Darwin.closedir(directory) }

        while true {
            errno = 0
            guard let entry = Darwin.readdir(directory) else {
                if errno != 0 {
                    throw GitAutomationError.unsafeRepository(WorkspacePrivacyAccess.failure("Could not read the project directory", code: errno))
                }
                break
            }
            guard let name = DarwinDirectoryEntry.name(entry) else {
                throw GitAutomationError.unsafeRepository("workspace could not be scanned safely")
            }
            guard name != ".", name != ".." else { continue }
            scannedEntries += 1
            guard scannedEntries <= maximumScannedEntries else {
                throw GitAutomationError.unsafeRepository("workspace scan exceeds the safety limit")
            }
            if name == ".gitattributes" {
                do {
                    attributeBytes += try GitAttributePolicy.validateFile(
                        name: name, directoryFD: directoryFD, label: ".gitattributes"
                    )
                } catch {
                    throw GitAutomationError.unsafeRepository(error.localizedDescription)
                }
                guard attributeBytes <= GitAttributePolicy.maximumTotalBytes else {
                    throw GitAutomationError.unsafeRepository("Git attributes exceed the total size limit")
                }
                continue
            }
            if depth == 0, name == ".git" { continue }

            var status = stat()
            let statResult = name.withCString { pointer in
                Darwin.fstatat(directoryFD, pointer, &status, AT_SYMLINK_NOFOLLOW)
            }
            guard statResult == 0 else {
                throw GitAutomationError.unsafeRepository(WorkspacePrivacyAccess.failure("workspace changed during the safety scan", code: errno))
            }
            guard (status.st_mode & S_IFMT) == S_IFDIR else { continue }
            if depth == 0, excludedRootDirectories.contains(name) { continue }
            let childFD = name.withCString { pointer in
                Darwin.openat(
                    directoryFD,
                    pointer,
                    O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW
                )
            }
            guard childFD >= 0 else {
                throw GitAutomationError.unsafeRepository(WorkspacePrivacyAccess.failure("workspace changed during the safety scan", code: errno))
            }
            do {
                defer { Darwin.close(childFD) }
                try validateWorktreeAttributeFiles(
                    directoryFD: childFD,
                    depth: depth + 1,
                    excludedRootDirectories: excludedRootDirectories,
                    scannedEntries: &scannedEntries,
                    attributeBytes: &attributeBytes
                )
            }
        }
    }

    private static func entryExists(name: String, directoryFD: Int32) -> Bool {
        var status = stat()
        let result = name.withCString { pointer in
            Darwin.fstatat(directoryFD, pointer, &status, AT_SYMLINK_NOFOLLOW)
        }
        return result == 0 || errno != ENOENT
    }
}

@_silgen_name("proc_listchildpids")
private func llmini_proc_listchildpids(
    _ pid: pid_t,
    _ buffer: UnsafeMutableRawPointer?,
    _ buffersize: Int32
) -> Int32

/// Process reaping and pipe/descendant joins may block even after SIGKILL. Keep
/// that work off Swift's cooperative executor without releasing ownership early.
struct BlockingProcessExecutor: Sendable {
    static let shared = BlockingProcessExecutor(queue: DispatchQueue(
        label: "io.github.abgitdev.llmmini.blocking-processes",
        qos: .utility,
        attributes: .concurrent
    ))

    private let queue: DispatchQueue
#if DEBUG
    private var didSchedule: (@Sendable () -> Void)?
#endif

    init(queue: DispatchQueue) {
        self.queue = queue
    }

#if DEBUG
    init(queue: DispatchQueue, didSchedule: @escaping @Sendable () -> Void) {
        self.queue = queue
        self.didSchedule = didSchedule
    }
#endif

    func run<Value: Sendable>(
        control: GitChildControl,
        operation: @escaping @Sendable () throws -> Value
    ) async throws -> Value {
        try Task.checkCancellation()
        let value: Value = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                queue.async {
                    // A Dispatch work item has no task cancellation context.
                    // The same control records cancellation while it is queued
                    // and stops the owned process if execution has begun.
                    continuation.resume(with: Result {
                        try control.checkCancellationBeforeLaunch()
                        return try operation()
                    })
                }
#if DEBUG
                didSchedule?()
#endif
            }
        } onCancel: {
            control.stop(.caller)
        }
        // Cancellation never resumes the continuation. The operation owns its
        // process, descendant monitor and drains until their cleanup has joined.
        try Task.checkCancellation()
        return value
    }
}

final class GitChildControl: @unchecked Sendable {
    private static let maximumRecordedDescendants = 100_000
    private static let maximumProcessObservers = 1_024

    enum StopReason {
        case caller
        case timeout
        case outputLimit(Int)
        case processFailure
    }

    private struct ProcessIdentity: Hashable, Sendable {
        let pid: pid_t
        let startSeconds: UInt64
        let startMicroseconds: UInt64
    }

    struct CleanupFailure: LocalizedError, Sendable {
        private var diagnostic: String {
            "OUTCOME_UNKNOWN: " + String(localized: "Process cleanup could not be confirmed. Monitoring continues; do not repeat the command.")
        }
        var errorDescription: String? { diagnostic }
        var outcome: AgentRuntime.ToolOutcome {
            let text = diagnostic
            return AgentRuntime.ToolOutcome(kind: .unknown, payload: text,
                error: .unknownOutcome(text), processMayHaveStarted: true)
        }
    }

    private final class PendingCleanup: @unchecked Sendable {
        let lock = NSLock()
        var owners: [ObjectIdentifier: GitChildControl] = [:]
    }
    private static let pendingCleanup = PendingCleanup()
    private let observationQueue: DispatchQueue
    private let joinLimit: TimeInterval
    private let registrationLimit: TimeInterval
    private let preservesBackgroundChildren: Bool
    private let condition = NSCondition()
    private var rootIdentity: ProcessIdentity?
    private var rootOriginalID: (identity: ProcessIdentity, uniqueID: UInt64)?
    // Keep the host's read endpoint alive while recovering missed children.
    // Its kernel pipe handle cannot be recycled, even after EOF and exec.
    private var inputPipeAnchor: FileHandle?
    private var inputPipeID: UInt64?
#if DEBUG
    var ancestryObservationsEnabledForTesting = true
    var beforeFinalDescendantScanForTesting: (@Sendable () -> Void)?
#endif
    private var monitorRequested = false
    private var monitorStopRequested = false
    private var stopDrains = false
    private var pendingDrains: DispatchGroup?
    private var recoveryTimer: DispatchSourceTimer?
    private var process: Process?
    private var terminated = false
    private var reason: StopReason?
    private var monitorStarted = false
    private var monitorFinished = false
    private var knownDescendants = Set<ProcessIdentity>()
    private var descendantsSurvived = false
    private var releasedBackgroundChildren = false
    private var backgroundOwner: (@Sendable ([TerminalBackgroundProcesses.Identity]) -> Bool)?

    func retainBackgroundProcesses(_ owner: @escaping @Sendable ([TerminalBackgroundProcesses.Identity]) -> Bool) {
        condition.lock(); defer { condition.unlock() }
        backgroundOwner = owner
    }
    private var observationWakeRevision: UInt64 = 0
    private var observationPasses = 0
    private var pendingProcessObservers = Set<ProcessIdentity>()
    private var registeredProcessObservers = Set<ProcessIdentity>()
    private var activeProcessObservers = 0
#if DEBUG
    private var backgroundOwnerForTesting: (@Sendable (Process, [MCPProcessTree.Identity]) -> Void)?

    func retainBackgroundProcessesForTesting(_ owner: @escaping @Sendable (Process, [MCPProcessTree.Identity]) -> Void) {
        condition.lock(); defer { condition.unlock() }
        backgroundOwnerForTesting = owner
    }
#endif

    init(preservesBackgroundChildren: Bool = false) {
        observationQueue = .global(qos: .utility)
        joinLimit = 2
        registrationLimit = 5
        self.preservesBackgroundChildren = preservesBackgroundChildren
    }
#if DEBUG
    init(observationQueue: DispatchQueue, joinLimit: TimeInterval = 2,
         registrationLimit: TimeInterval = 0.1, preservesBackgroundChildren: Bool = false) {
        self.observationQueue = observationQueue
        self.joinLimit = joinLimit
        self.registrationLimit = registrationLimit
        self.preservesBackgroundChildren = preservesBackgroundChildren
    }
#endif

#if DEBUG
    func testingRejectCapturedRootIdentity() {
        condition.lock(); defer { condition.unlock() }
        guard let identity = rootIdentity else { return }
        rootIdentity = ProcessIdentity(pid: identity.pid, startSeconds: identity.startSeconds,
                                      startMicroseconds: identity.startMicroseconds &+ 1)
    }
#endif

    static func requireCompletedCleanup() throws {
        pendingCleanup.lock.lock()
        defer { pendingCleanup.lock.unlock() }
        guard pendingCleanup.owners.isEmpty else { throw CleanupFailure() }
    }

    var descendantObserverCounts: (active: Int, pending: Int, registered: Int) {
        condition.lock()
        defer { condition.unlock() }
        return (activeProcessObservers, pendingProcessObservers.count, registeredProcessObservers.count)
    }

    /// Bounded aggregate diagnostics, with no command arguments or output.
    var descendantObservationPasses: Int {
        condition.lock()
        defer { condition.unlock() }
        return observationPasses
    }

    var hadSurvivingDescendants: Bool {
        condition.lock()
        defer { condition.unlock() }
        return descendantsSurvived
    }

    var stopsBackgroundOwner: Bool {
        condition.lock()
        defer { condition.unlock() }
        switch reason {
        case .caller?, .timeout?: return true
        default: return false
        }
    }

    func checkCancellationBeforeLaunch() throws {
        try Self.requireCompletedCleanup()
        condition.lock()
        defer { condition.unlock() }
        if case .caller? = reason { throw CancellationError() }
    }

    /// Helpers read the complete request before executing startup code. Capture
    /// their private input before Foundation closes the parent's read handle.
    func prepareInputPipe(_ input: Pipe) {
        condition.lock(); defer { condition.unlock() }
        let descriptor = fcntl(input.fileHandleForReading.fileDescriptor, F_DUPFD_CLOEXEC, 0)
        guard descriptor >= 0 else { return }
        let anchor = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        guard let pipeID = Self.pipeHandle(pid: getpid(), descriptor: descriptor) else { return }
        inputPipeAnchor = anchor
        inputPipeID = pipeID
    }

    @discardableResult
    func install(_ process: Process) -> Bool {
        condition.lock()
        self.process = process
        // Capture once while the launched Process is still live. Never adopt
        // a later process that happens to reuse the helper PID.
        rootIdentity = process.isRunning ? Self.processIdentity(process.processIdentifier) : nil
        if let identity = rootIdentity,
           let origin = Self.originalParentage(of: identity) {
            rootOriginalID = (identity, origin.uniqueID)
        } else { rootOriginalID = nil }
        if let pipeID = inputPipeID,
           rootIdentity.map({ Self.pipeHandle(pid: $0.pid, descriptor: STDIN_FILENO) == pipeID
               && Self.identityIsLive($0) }) != true {
            inputPipeAnchor = nil
            inputPipeID = nil
        }
        let shouldStartMonitor = !monitorRequested
        monitorRequested = true
        condition.unlock()

        if shouldStartMonitor {
            observationQueue.async { [self] in monitorDescendants() }
            // Helpers wait on stdin until observation is registered. If the
            // barrier expires, withhold the request and stop the owned helper.
            condition.lock()
            let deadline = Date(timeIntervalSinceNow: registrationLimit)
            while !monitorStarted {
                if !condition.wait(until: deadline) {
                    if reason == nil { reason = .processFailure }
                    monitorStopRequested = true
                    condition.broadcast()
                    break
                }
            }
            condition.unlock()
        }
        condition.lock()
        let permitted = monitorStarted && reason == nil
        condition.unlock()
        if !permitted { signal(process, SIGTERM) }
        return permitted
    }

    func writeRequest(_ request: Data, to handle: FileHandle, timeout: TimeInterval,
                      releaseFinalByte: ((() throws -> Void) throws -> Void)? = nil) {
        defer { try? handle.close() }
        let fd = handle.fileDescriptor
        let flags = fcntl(fd, F_GETFL)
        guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0,
              fcntl(fd, F_SETNOSIGPIPE, 1) == 0 else { stop(.processFailure); return }
        // Terminal JSON must remain invalid if Stop rejects the final-byte
        // release. Other helper callers retain their ordinary write behavior.
        if releaseFinalByte != nil, request.last != UInt8(ascii: "}") { stop(.processFailure); return }
        let deadline = ProcessInfo.processInfo.systemUptime + timeout
        var offset = 0
        while offset < request.count {
            condition.lock()
            let stopped = reason != nil || terminationObservedLocked()
            condition.unlock()
            if stopped { return }
            guard ProcessInfo.processInfo.systemUptime < deadline else { stop(.timeout); return }
            var descriptor = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
            let ready = poll(&descriptor, 1, 100)
            if ready < 0 { if errno == EINTR { continue }; stop(.processFailure); return }
            if ready == 0 { continue }
            let finalByte = releaseFinalByte != nil && offset == request.count - 1
            let count = finalByte ? 1 : request.count - offset - (releaseFinalByte == nil ? 0 : 1)
            var written = -1, writeError: Int32 = 0
            var aborted = false
            let write = {
                self.condition.lock()
                let stopped = self.reason != nil || self.terminationObservedLocked()
                self.condition.unlock()
                guard !stopped else { aborted = true; return }
                written = request.withUnsafeBytes {
                    Darwin.write(fd, $0.baseAddress!.advanced(by: offset), count)
                }
                writeError = errno
                // EOF is part of the release, within the same Stop fence.
                if finalByte, written == 1 { try handle.close() }
            }
            do {
                if finalByte, let releaseFinalByte { try releaseFinalByte(write) }
                else { try write() }
            } catch { stop(error is CancellationError ? .caller : .processFailure); return }
            if aborted { return }
            if written < 0 {
                if writeError == EINTR || writeError == EAGAIN { continue }
                stop(.processFailure); return
            }
            offset += written
        }
    }

    func stop(_ reason: StopReason) {
        condition.lock()
        guard !releasedBackgroundChildren else { condition.unlock(); return }
        if self.reason == nil { self.reason = reason }
        let process = self.process
        condition.broadcast()
        condition.unlock()
        if let process { signal(process, SIGTERM) }
    }

    func markTerminated() {
        condition.lock()
        terminated = true
        condition.broadcast()
        condition.unlock()
    }

    func waitForTermination(timeout: TimeInterval) -> StopReason? {
        condition.lock()
        let timeoutDate = Date(timeIntervalSinceNow: timeout)
        while !terminationObservedLocked() && reason == nil {
            let next = min(timeoutDate, Date(timeIntervalSinceNow: 0.05))
            _ = condition.wait(until: next)
            if Date() >= timeoutDate, !terminationObservedLocked() {
                if reason == nil { reason = .timeout }
                break
            }
        }
        var stopReason = reason
        let process = self.process
        condition.unlock()

        if stopReason != nil, let process {
            signal(process, SIGTERM)
            if !awaitTermination(until: Date(timeIntervalSinceNow: 0.3)) {
                signal(process, SIGKILL)
            }
        }
        let rootJoined = awaitTermination(until: Date(timeIntervalSinceNow: joinLimit))
        condition.lock()
        if !rootJoined, reason == nil { reason = .processFailure }
        monitorStopRequested = true
        condition.broadcast()
        let monitorDeadline = Date(timeIntervalSinceNow: joinLimit)
        while monitorRequested && !monitorFinished {
            if !condition.wait(until: monitorDeadline) {
                if reason == nil { reason = .processFailure }
                break
            }
        }
        if monitorFinished {
            inputPipeAnchor = nil
            inputPipeID = nil
        }
        if stopReason == nil { stopReason = reason }
        var recordedDescendants = knownDescendants
        let identity = rootIdentity
        // A terminal command may intentionally launch an app in the background.
        // Successful shells transfer observed descendants to the app registry.
        // Stop and command timeout still clean up while the shell is active.
        if preservesBackgroundChildren, stopReason == nil, rootJoined,
           process?.terminationReason == .exit, process?.terminationStatus == 0 {
            let productionOwner = backgroundOwner
            let background = knownDescendants.compactMap { identity -> TerminalBackgroundProcesses.Identity? in
                guard Self.identityIsLive(identity), let info = Self.processBSDInfo(identity.pid) else { return nil }
                return TerminalBackgroundProcesses.Identity(pid: identity.pid, startSeconds: identity.startSeconds,
                    startMicroseconds: identity.startMicroseconds, processGroup: pid_t(info.pbi_pgid))
            }
#if DEBUG
            let owner = backgroundOwnerForTesting
            let retained = knownDescendants.map {
                MCPProcessTree.Identity(pid: $0.pid, startMicroseconds: $0.startSeconds * 1_000_000 + $0.startMicroseconds)
            }
#endif
            condition.unlock()
            let handedOff = productionOwner?(background) ?? true
            condition.lock()
            if handedOff {
                releasedBackgroundChildren = true
                condition.unlock()
#if DEBUG
                if let process { owner?(process, retained) }
#endif
                return nil
            }
            if reason == nil { reason = .processFailure }
            stopReason = reason
        }
        condition.unlock()

        let hadSurvivors = Self.quiesceRecordedDescendants(&recordedDescendants, rootIdentity: identity)
        condition.lock(); knownDescendants.formUnion(recordedDescendants); condition.unlock()
        if hadSurvivors {
            condition.lock()
            descendantsSurvived = true
            condition.unlock()
            // Existing callers outside this file already fail closed on a
            // timeout reason. Callers in this file use the dedicated flag to
            // surface the more precise helper-containment failure.
            if stopReason == nil { stopReason = preservesBackgroundChildren ? .processFailure : .timeout }
        }
        return stopReason
    }

    // Foundation can update isRunning even when a termination callback is lost.
    // Do not read terminationStatus or claim a join while it still says running.
    private func terminationObservedLocked() -> Bool {
        if let process, !process.isRunning { terminated = true }
        return terminated
    }

    private func awaitTermination(until deadline: Date) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        while !terminationObservedLocked() {
            guard Date() < deadline else { return false }
            _ = condition.wait(until: min(deadline, Date(timeIntervalSinceNow: 0.05)))
        }
        return true
    }

    /// Every runner finishes output through this gate, never waitUntilExit().
    /// Successful terminal shells may hand off background output; failures keep
    /// process/observer/drain ownership until recovery confirms quiescence.
    func finish(drains: DispatchGroup, timeout: TimeInterval,
                releaseBackgroundOutput: () -> Void = {}, interruptOutput: () -> Void = {}) throws -> StopReason? {
        let stopReason = waitForTermination(timeout: timeout)
        condition.lock()
        let released = releasedBackgroundChildren
        condition.unlock()
        if released {
            // Give foreground output time to reach EOF. A background writer
            // can keep the pipe open; its reader then stops recording and the
            // transcript is joined before return.
            if drains.wait(timeout: .now() + 0.2) == .timedOut {
                releaseBackgroundOutput()
                guard drains.wait(timeout: .now() + joinLimit) == .success else { throw CleanupFailure() }
            }
            return stopReason
        }
        let interruptedOutput = drains.wait(timeout: .now() + joinLimit) == .timedOut
        if interruptedOutput {
            condition.lock(); stopDrains = true; condition.unlock()
            interruptOutput()
            _ = drains.wait(timeout: .now() + joinLimit)
        }
        condition.lock(); pendingDrains = drains; condition.unlock()
        let complete = cleanupIsComplete()
        guard complete && !interruptedOutput else {
            if !complete { retainPendingCleanup() }
            throw CleanupFailure()
        }
        return stopReason
    }

    var shouldStopDraining: Bool {
        condition.lock(); defer { condition.unlock() }
        return stopDrains
    }

    private func cleanupIsComplete() -> Bool {
        condition.lock()
        let joined = terminationObservedLocked() && (process?.isRunning != true)
            && (!monitorRequested || monitorFinished)
        let identities = knownDescendants
        let drains = pendingDrains
        condition.unlock()
        return joined && !identities.contains(where: Self.identityIsLive)
            && (drains == nil || drains?.wait(timeout: .now()) == .success)
    }

    private func retainPendingCleanup() {
        Self.pendingCleanup.lock.lock()
        Self.pendingCleanup.owners[ObjectIdentifier(self)] = self
        Self.pendingCleanup.lock.unlock()
        let timer = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
        condition.lock(); recoveryTimer = timer; condition.unlock()
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            self.condition.lock()
            let root = self.rootIdentity
            var identities = self.knownDescendants
            self.stopDrains = true
            self.condition.broadcast()
            self.condition.unlock()
            if let root { identities.insert(root) }
            Self.expandLiveDescendants(in: &identities)
            self.condition.lock()
            self.knownDescendants.formUnion(identities.filter { $0 != root })
            self.condition.unlock()
            for identity in identities { Self.signal(identity, SIGKILL) }
            guard self.cleanupIsComplete() else { return }
            timer.cancel()
            timer.setEventHandler {}
            self.condition.lock(); self.recoveryTimer = nil; self.condition.unlock()
            Self.pendingCleanup.lock.lock()
            Self.pendingCleanup.owners.removeValue(forKey: ObjectIdentifier(self))
            Self.pendingCleanup.lock.unlock()
        }
        timer.schedule(deadline: .now(), repeating: .milliseconds(100))
        timer.activate()
    }

    private func monitorDescendants() {
        // Registration and cancellation are asynchronous. The request barrier
        // waits for the root registration to settle, and source cancellation
        // joins before monitorFinished is published to the process owner.
        let eventQueue = DispatchQueue(label: "io.github.abgitdev.llmmini.child-observation", qos: .utility)
        let cancellationGroup = DispatchGroup()
        var observers: [ProcessIdentity: any DispatchSourceProcess] = [:]
        func observe(_ identities: Set<ProcessIdentity>) -> Bool {
            for identity in Array(observers.keys)
            where Self.processIdentity(identity.pid) != identity {
                observers.removeValue(forKey: identity)?.cancel()
            }
            var uncovered = false
            for identity in identities where observers[identity] == nil {
                guard Self.processIdentity(identity.pid) == identity else { continue }
                condition.lock()
                guard activeProcessObservers < Self.maximumProcessObservers else {
                    condition.unlock()
                    uncovered = true
                    continue
                }
                activeProcessObservers += 1
                pendingProcessObservers.insert(identity)
                condition.unlock()
                cancellationGroup.enter()
                let source = DispatchSource.makeProcessSource(identifier: identity.pid,
                    eventMask: [.fork, .exec, .exit], queue: eventQueue)
                source.setRegistrationHandler { [weak self] in
                    guard let self else { return }
                    self.condition.lock()
                    self.pendingProcessObservers.remove(identity)
                    self.registeredProcessObservers.insert(identity)
                    self.observationWakeRevision &+= 1
                    self.condition.broadcast()
                    self.condition.unlock()
                }
                source.setCancelHandler { [weak self] in
                    defer { cancellationGroup.leave() }
                    guard let self else { return }
                    self.condition.lock()
                    self.pendingProcessObservers.remove(identity)
                    self.registeredProcessObservers.remove(identity)
                    self.activeProcessObservers -= 1
                    self.observationWakeRevision &+= 1
                    self.condition.broadcast()
                    self.condition.unlock()
                }
                source.setEventHandler { [weak self] in
                    guard let self else { return }
                    self.condition.lock()
                    if !self.monitorFinished {
                        self.observationWakeRevision &+= 1
                        self.condition.broadcast()
                    }
                    self.condition.unlock()
                }
                observers[identity] = source
                source.activate()
            }
            return uncovered
        }
        condition.lock()
        let rootIdentity = self.rootIdentity
        let rootOriginalID = self.rootOriginalID
        let inputPipeID = self.inputPipeID
        condition.unlock()
        if let rootIdentity { _ = observe([rootIdentity]) }
        while true {
            condition.lock()
            let wakeRevision = observationWakeRevision
            condition.unlock()
            condition.lock(); let previous = knownDescendants; condition.unlock()
            var discovered = rootIdentity.flatMap {
                Self.identityIsLive($0) ? Self.descendantProcessIdentities(of: $0) : nil
            } ?? []
            for identity in previous where Self.identityIsLive(identity) {
                discovered.formUnion(Self.descendantProcessIdentities(of: identity))
            }
#if DEBUG
            if !ancestryObservationsEnabledForTesting { discovered = [] }
#endif
            let uncovered = observe(discovered)
            condition.lock()
            observationPasses += 1
            let newIdentities = discovered.subtracting(knownDescendants)
            let overflowed = newIdentities.count
                > Self.maximumRecordedDescendants - knownDescendants.count
            if overflowed {
                if reason == nil { reason = .processFailure }
                condition.broadcast()
            } else {
                knownDescendants.formUnion(newIdentities)
            }
            let rootRegistered = rootIdentity.map { registeredProcessObservers.contains($0) } ?? false
            let rootRegistrationCancelled = rootIdentity.map {
                observers[$0] != nil && !pendingProcessObservers.contains($0)
                    && !registeredProcessObservers.contains($0)
            } ?? false
            // A cancelled/unsupported source retains the previous 1ms discovery
            // behavior. A still-pending source cannot release the helper input.
            // An already exited root must also release install so joining can
            // complete even if registration never happened.
            if !monitorStarted,
               rootRegistered || rootRegistrationCancelled || terminated || process?.isRunning == false {
                monitorStarted = true
                condition.broadcast()
            }
            let shouldFinish = terminationObservedLocked() || monitorStopRequested
            if shouldFinish {
                let recorded = knownDescendants
                condition.unlock()
#if DEBUG
                beforeFinalDescendantScanForTesting?()
#endif
                var descendantsOfRecorded = recorded.reduce(into: Set<ProcessIdentity>()) {
                    partial, identity in
                    guard Self.processIdentity(identity.pid) == identity else { return }
                    partial.formUnion(Self.descendantProcessIdentities(of: identity))
                }
                // KERN_PROCARGS2 can omit protected executables' environment,
                // and exec after reparenting can replace p_puniqueid. The
                // inherited input endpoint survives both transitions; its
                // host-held duplicate prevents kernel handle reuse.
                if let origin = rootOriginalID, origin.identity == rootIdentity {
                    descendantsOfRecorded.formUnion(Self.unobservedChildren(
                        of: origin.identity, originalParentID: origin.uniqueID, inputPipeID: inputPipeID))
                } else if let rootIdentity, let inputPipeID {
                    descendantsOfRecorded.formUnion(Self.unobservedChildren(
                        of: rootIdentity, originalParentID: nil, inputPipeID: inputPipeID))
                }
                condition.lock()
                let remainingCapacity = Self.maximumRecordedDescendants - knownDescendants.count
                let newDescendants = descendantsOfRecorded.subtracting(knownDescendants)
                if newDescendants.count > remainingCapacity {
                    if reason == nil { reason = .processFailure }
                    knownDescendants.formUnion(newDescendants.prefix(remainingCapacity))
                } else {
                    knownDescendants.formUnion(newDescendants)
                }
                condition.unlock()
                for source in observers.values { source.cancel() }
                observers.removeAll()
                // Registration/event/cancel handlers run on eventQueue and may
                // briefly take condition. Never hold it while waiting here.
                cancellationGroup.notify(queue: eventQueue) { [self] in
                    condition.lock()
                    monitorFinished = true
                    condition.broadcast()
                    condition.unlock()
                }
                return
            }
            let needsFastFallback = uncovered || !rootRegistered || !pendingProcessObservers.isEmpty
            let processToStop = overflowed ? process : nil
            condition.unlock()
            if let processToStop { signal(processToStop, SIGTERM) }
            condition.lock()
            let nextScan = Date(timeIntervalSinceNow: needsFastFallback ? 0.001 : 0.05)
            while !terminated && !monitorStopRequested && observationWakeRevision == wakeRevision {
                if !condition.wait(until: nextScan) { break }
            }
            condition.unlock()
        }
    }
    private func signal(_ process: Process, _ signal: Int32) {
        condition.lock()
        let identity = self.process === process ? rootIdentity : nil
        condition.unlock()
        if let identity { Self.signal(identity, signal) }
    }

    /// Collects live children and grandchildren *before* the helper is
    /// reaped, so a `setsid` descendant that left the process group is still
    /// known after the helper has died.
    static func descendantProcessIDs(of root: pid_t) -> [pid_t] {
        guard let identity = processIdentity(root) else { return [] }
        return descendantProcessIdentities(of: identity).map(\.pid)
    }

    private static func descendantProcessIdentities(
        of root: ProcessIdentity
    ) -> Set<ProcessIdentity> {
        guard identityIsLive(root) else { return [] }
        var seen = Set<ProcessIdentity>()
        var seenPIDs = Set<pid_t>()
        var queue = [root]
        while let current = queue.popLast() {
            guard identityIsLive(current) else { continue }
            for child in childProcessIDs(of: current.pid)
            where seenPIDs.insert(child).inserted {
                guard let identity = processIdentity(child),
                      processBSDInfo(child)?.pbi_ppid == UInt32(current.pid),
                      identityIsLive(current), identityIsLive(identity) else { continue }
                seen.insert(identity)
                queue.append(identity)
            }
        }
        return seen
    }

    static func processStillExists(_ pid: pid_t) -> Bool {
        processIdentity(pid) != nil
    }

    private static func processIdentity(_ pid: pid_t) -> ProcessIdentity? {
        guard let info = processBSDInfo(pid),
              info.pbi_status != UInt32(SZOMB)
        else { return nil }
        return ProcessIdentity(
            pid: pid,
            startSeconds: info.pbi_start_tvsec,
            startMicroseconds: info.pbi_start_tvusec
        )
    }

    private static func processBSDInfo(_ pid: pid_t) -> proc_bsdinfo? {
        guard pid > 1 else { return nil }
        var info = proc_bsdinfo()
        let expectedSize = Int32(MemoryLayout<proc_bsdinfo>.size)
        let byteCount = withUnsafeMutablePointer(to: &info) { pointer in
            proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, pointer, expectedSize)
        }
        guard byteCount == expectedSize,
              info.pbi_pid == UInt32(pid)
        else { return nil }
        return info
    }

    private static func originalParentage(of identity: ProcessIdentity) -> (uniqueID: UInt64, parentID: UInt64)? {
        guard identityIsLive(identity) else { return nil }
        // PROC_PIDUNIQIDENTIFIERINFO: executable UUID, then process/parent
        // unique IDs. Exec after reparenting can replace the parent ID.
        var words = [UInt64](repeating: 0, count: 8)
        let count = words.withUnsafeMutableBytes { proc_pidinfo(identity.pid, 17, 0, $0.baseAddress, Int32($0.count)) }
        guard count == 56 || count == 64, words[2] != 0, identityIsLive(identity) else { return nil }
        return (words[2], words[3])
    }

    private static func pipeHandle(pid: pid_t, descriptor: Int32) -> UInt64? {
        var info = pipe_fdinfo()
        let size = Int32(MemoryLayout<pipe_fdinfo>.size)
        guard proc_pidfdinfo(pid, descriptor, PROC_PIDFDPIPEINFO, &info, size) == size,
              info.pipeinfo.pipe_handle != 0 else { return nil }
        return info.pipeinfo.pipe_handle
    }

    private static func inheritsPipe(_ pipeID: UInt64, pid: pid_t) -> Bool {
        let needed = proc_pidinfo(pid, PROC_PIDLISTFDS, 0, nil, 0)
        guard needed > 0 else { return false }
        let stride = MemoryLayout<proc_fdinfo>.stride
        var descriptors = [proc_fdinfo](repeating: proc_fdinfo(),
            count: min(Int(needed) / stride + 16, maximumRecordedDescendants))
        let count = descriptors.withUnsafeMutableBytes {
            proc_pidinfo(pid, PROC_PIDLISTFDS, 0, $0.baseAddress, Int32($0.count))
        }
        guard count > 0 else { return false }
        return descriptors.prefix(min(Int(count) / stride, descriptors.count)).contains {
            $0.proc_fdtype == PROX_FDTYPE_PIPE && pipeHandle(pid: pid, descriptor: $0.proc_fd) == pipeID
        }
    }

    private static func unobservedChildren(of root: ProcessIdentity, originalParentID: UInt64?,
                                           inputPipeID: UInt64?) -> Set<ProcessIdentity> {
        let capacity = proc_listallpids(nil, 0)
        guard capacity > 0 else { return [] }
        var pids = [pid_t](repeating: 0, count: Int(capacity) + 256)
        let count = pids.withUnsafeMutableBytes { proc_listallpids($0.baseAddress, Int32($0.count)) }
        guard count > 0, Int(count) < pids.count else { return [] }
        return pids.prefix(Int(count)).reduce(into: []) { result, pid in
            guard pid > 1, pid != root.pid, pid != getpid(),
                  let info = processBSDInfo(pid), info.pbi_uid == getuid(),
                  let identity = processIdentity(pid),
                  identity.startSeconds > root.startSeconds
                    || (identity.startSeconds == root.startSeconds && identity.startMicroseconds >= root.startMicroseconds)
            else { return }
            let parentMatches = originalParentID.map { originalParentage(of: identity)?.parentID == $0 } ?? false
            let pipeMatches = inputPipeID.map { inheritsPipe($0, pid: pid) } ?? false
            guard (parentMatches || pipeMatches), identityIsLive(identity) else { return }
            result.insert(identity)
        }
    }

    private static func childProcessIDs(of parent: pid_t) -> [pid_t] {
        let needed = llmini_proc_listchildpids(parent, nil, 0)
        guard needed > 0 else { return [] }
        var buffer = [pid_t](
            repeating: 0,
            count: max(Int(needed), 1) + 4
        )
        let written = buffer.withUnsafeMutableBytes { raw in
            llmini_proc_listchildpids(parent, raw.baseAddress, Int32(raw.count))
        }
        guard written > 0 else { return [] }
        // Unlike `proc_listpids`, `proc_listchildpids` returns a PID count,
        // not a byte count.
        let count = min(Int(written), buffer.count)
        return buffer.prefix(count).filter { $0 > 1 && $0 != parent }
    }

    private static func processGroupIdentities(
        groupID: pid_t
    ) -> Set<ProcessIdentity> {
        guard groupID > 1 else { return [] }
        let needed = proc_listallpids(nil, 0)
        guard needed > 0 else { return [] }
        var pids = [pid_t](repeating: 0, count: Int(needed) + 64)
        let written = pids.withUnsafeMutableBytes { raw in
            proc_listallpids(raw.baseAddress, Int32(raw.count))
        }
        guard written > 0 else { return [] }
        return pids.prefix(min(Int(written), pids.count)).reduce(into: []) {
            identities, pid in
            guard pid > 1,
                  pid != groupID,
                  let info = processBSDInfo(pid),
                  info.pbi_pgid == UInt32(groupID),
                  info.pbi_status != UInt32(SZOMB)
            else { return }
            identities.insert(ProcessIdentity(
                pid: pid,
                startSeconds: info.pbi_start_tvsec,
                startMicroseconds: info.pbi_start_tvusec
            ))
        }
    }

    /// Gives ordinary child cleanup a short grace period, then terminates any
    /// identity that outlived the helper. The start time check prevents a PID
    /// reused during a long build from targeting an unrelated process.
    private static func quiesceRecordedDescendants(
        _ recorded: inout Set<ProcessIdentity>,
        rootIdentity: ProcessIdentity?
    ) -> Bool {
        var known = recorded
        defer { recorded = known }
        func collectOwnedGroup() {
            guard let rootIdentity else { return }
            // A dead root's group may still contain recorded children. Only
            // enumerate while one captured member anchors that group identity.
            let anchored = identityIsLive(rootIdentity) || known.contains {
                identityIsLive($0) && processBSDInfo($0.pid)?.pbi_pgid == UInt32(rootIdentity.pid)
            }
            guard anchored else { return }
            if identityIsLive(rootIdentity) {
                known.formUnion(descendantProcessIdentities(of: rootIdentity))
            }
            known.formUnion(processGroupIdentities(groupID: rootIdentity.pid))
        }
        collectOwnedGroup()

        let graceDeadline = Date().addingTimeInterval(0.2)
        while Date() < graceDeadline {
            collectOwnedGroup()
            expandLiveDescendants(in: &known)
            guard !known.contains(where: identityIsLive) else {
                Thread.sleep(forTimeInterval: 0.01)
                continue
            }
            return false
        }

        expandLiveDescendants(in: &known)
        var survivors = known.filter(identityIsLive)
        guard !survivors.isEmpty else { return false }
        for identity in survivors {
            signal(identity, SIGTERM)
        }

        let termDeadline = Date().addingTimeInterval(0.3)
        while Date() < termDeadline {
            expandLiveDescendants(in: &known)
            survivors = known.filter(identityIsLive)
            if survivors.isEmpty { return true }
            Thread.sleep(forTimeInterval: 0.01)
        }

        let killDeadline = Date().addingTimeInterval(2)
        while Date() < killDeadline {
            expandLiveDescendants(in: &known)
            survivors = known.filter(identityIsLive)
            guard !survivors.isEmpty else { return true }
            for identity in survivors {
                signal(identity, SIGKILL)
            }
            Thread.sleep(forTimeInterval: 0.02)
        }
        return true
    }

    private static func expandLiveDescendants(
        in known: inout Set<ProcessIdentity>
    ) {
        for identity in known where identityIsLive(identity) {
            known.formUnion(descendantProcessIdentities(of: identity))
        }
    }

    private static func identityIsLive(_ identity: ProcessIdentity) -> Bool {
        processIdentity(identity.pid) == identity
    }

    private static func signal(_ identity: ProcessIdentity, _ signal: Int32) {
        guard identityIsLive(identity) else { return }
        // Broadcast only while the captured live identity still leads this
        // group. Never signal a group by a dead/recycled helper PID.
        if processBSDInfo(identity.pid)?.pbi_pgid == UInt32(identity.pid) {
            Darwin.kill(-identity.pid, signal)
        }
        guard identityIsLive(identity) else { return }
        Darwin.kill(identity.pid, signal)
    }
}

final class GitBoundedDrain: @unchecked Sendable {
    private let lock = NSLock()
    private let limit: Int
    private let control: GitChildControl
    private var storage = Data()

    init(limit: Int, control: GitChildControl) {
        self.limit = limit
        self.control = control
        storage.reserveCapacity(min(limit, 64 * 1024))
    }

    func append(_ data: Data) {
        lock.lock()
        defer { lock.unlock() }
        guard data.count <= limit - storage.count else {
            control.stop(.outputLimit(limit))
            return
        }
        storage.append(data)
    }

    /// Polling and a nonblocking descriptor make the final drain join bounded
    /// even when an uncooperative descendant holds a pipe open. This closure
    /// alone closes its read handle; the runner must not close it underneath us.
    func drain(_ handle: FileHandle, onData: ((Data) -> Void)? = nil) {
        defer { try? handle.close() }
        let fd = handle.fileDescriptor
        let flags = fcntl(fd, F_GETFL)
        guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0 else {
            control.stop(.processFailure)
            return
        }
        var bytes = [UInt8](repeating: 0, count: 16 * 1024)
        while !control.shouldStopDraining {
            var descriptor = pollfd(fd: fd, events: Int16(POLLIN | POLLHUP), revents: 0)
            let ready = poll(&descriptor, 1, 100)
            if ready < 0 { if errno == EINTR { continue }; return }
            if ready == 0 { continue }
            let count = bytes.withUnsafeMutableBytes { Darwin.read(fd, $0.baseAddress, $0.count) }
            if count == 0 { return }
            if count < 0 {
                if errno == EINTR || errno == EAGAIN { continue }
                return
            }
            let data = Data(bytes.prefix(count))
            append(data)
            onData?(data)
        }
    }

    func data() -> Data {
        lock.lock()
        defer { lock.unlock() }
        return storage
    }
}

struct GitSandboxRunner: Sendable {
    static let maxRequestBytes = 64 * 1024
    static let maxStandardOutputBytes = 256 * 1024
    static let maxStandardErrorBytes = 32 * 1024
    static let timeoutSeconds: TimeInterval = 15

    private let helperURL: URL

    init(helperURL: URL) {
        self.helperURL = helperURL
    }

    static func bundledIfAvailable(bundle: Bundle = .main) -> GitSandboxRunner? {
        let url = bundle.bundleURL
            .appendingPathComponent("Contents", isDirectory: true)
            .appendingPathComponent("MacOS", isDirectory: true)
            .appendingPathComponent("LLMiniGitSandboxHelper", isDirectory: false)
        var status = stat()
        guard Darwin.lstat(url.path, &status) == 0,
              (status.st_mode & S_IFMT) == S_IFREG,
              (status.st_mode & (S_IXUSR | S_IXGRP | S_IXOTH)) != 0
        else { return nil }
        return GitSandboxRunner(helperURL: url)
    }

    func run(
        rootURL: URL,
        expectedWorkspace: WorkspacePathPolicy? = nil,
        operation: GitReadOperation
    ) async throws -> String {
        try Task.checkCancellation()
        let validatedRepository = try GitRepositoryPolicy.validate(
            rootURL: rootURL, expectedWorkspace: expectedWorkspace
        )
        let request = try JSONEncoder().encode(
            GitHelperRequest(
                workspacePath: validatedRepository.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validatedRepository.workspace.device,
                    inode: validatedRepository.workspace.inode,
                    birthSeconds: validatedRepository.workspace.birthSeconds,
                    birthNanoseconds: validatedRepository.workspace.birthNanoseconds
                ),
                gitDirectoryIdentity: validatedRepository.gitDirectory,
                operation: operation
            )
        )
        guard request.count <= Self.maxRequestBytes else {
            throw GitAutomationError.requestTooLarge
        }

        let control = GitChildControl()
        let output = try await BlockingProcessExecutor.shared.run(control: control) {
            try Self.execute(
                helperURL: helperURL,
                workspaceURL: validatedRepository.url,
                request: request,
                control: control
            )
        }
        try GitRepositoryPolicy.revalidate(validatedRepository, expectedWorkspace: expectedWorkspace)
        try Task.checkCancellation()
        return output
    }

    func runMutation(
        rootURL: URL,
        expectedWorkspace: WorkspacePathPolicy? = nil,
        kind: GitMutationKind,
        paths: [String] = [],
        message: String? = nil
    ) async throws -> String {
        try Task.checkCancellation()
        try GitMutationPolicy.validate(kind: kind, paths: paths, message: message)
        let validatedRepository = try GitRepositoryPolicy.validate(
            rootURL: rootURL, expectedWorkspace: expectedWorkspace, additionalPaths: paths
        )
        let request = try JSONEncoder().encode(
            GitMutationRequest(
                workspacePath: validatedRepository.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validatedRepository.workspace.device,
                    inode: validatedRepository.workspace.inode,
                    birthSeconds: validatedRepository.workspace.birthSeconds,
                    birthNanoseconds: validatedRepository.workspace.birthNanoseconds
                ),
                gitDirectoryIdentity: validatedRepository.gitDirectory,
                kind: kind,
                paths: paths,
                message: message
            )
        )
        guard request.count <= Self.maxRequestBytes else {
            throw GitAutomationError.requestTooLarge
        }

        let control = GitChildControl()
        let output = try await BlockingProcessExecutor.shared.run(control: control) {
            try Self.execute(
                helperURL: helperURL,
                workspaceURL: validatedRepository.url,
                request: request,
                control: control
            )
        }
        try GitRepositoryPolicy.revalidate(validatedRepository, expectedWorkspace: expectedWorkspace)
        try Task.checkCancellation()
        return output.isEmpty ? "Git mutation completed successfully" : output
    }

    private static func execute(
        helperURL: URL,
        workspaceURL: URL,
        request: Data,
        control: GitChildControl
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
        process.arguments = []
        process.currentDirectoryURL = workspaceURL
        process.environment = [
            "PATH": "/usr/bin:/bin",
            "LANG": "C",
            "LC_ALL": "C",
        ]
        process.standardInput = input
        process.standardOutput = output
        process.standardError = errorPipe
        process.terminationHandler = { _ in control.markTerminated() }

        // No blocking drain is scheduled until launch succeeds. A cancelled or
        // failed launch closes all pipe endpoints through the defer above.
        try control.checkCancellationBeforeLaunch()
        control.prepareInputPipe(input)
        do {
            try process.run()
        } catch {
            if let code = WorkspacePrivacyAccess.denialCode(error) { throw WorkspaceRootValidationError.accessFailed(workspaceURL.path, code) }
            throw GitAutomationError.unavailable
        }

        let stdout = GitBoundedDrain(limit: maxStandardOutputBytes, control: control)
        let stderr = GitBoundedDrain(limit: maxStandardErrorBytes, control: control)
        drainsOwnReadHandles = true
        let drains = DispatchGroup()
        drains.enter()
        DispatchQueue.global(qos: .utility).async {
            drain(output.fileHandleForReading, into: stdout)
            drains.leave()
        }
        drains.enter()
        DispatchQueue.global(qos: .utility).async {
            drain(errorPipe.fileHandleForReading, into: stderr)
            drains.leave()
        }

        let releaseRequest = control.install(process)

        if releaseRequest {
            control.writeRequest(request, to: input.fileHandleForWriting, timeout: timeoutSeconds)
        } else {
            try? input.fileHandleForWriting.close()
        }

        let stopReason = try control.finish(drains: drains, timeout: timeoutSeconds)
        if control.hadSurvivingDescendants {
            throw GitAutomationError.helperFailed(
                "command left child processes running after exit"
            )
        }

        if let reason = stopReason {
            switch reason {
            case .caller: throw CancellationError()
            case .timeout: throw GitAutomationError.timedOut
            case .outputLimit(let limit): throw GitAutomationError.outputTooLarge(limit)
            case .processFailure: throw GitChildControl.CleanupFailure()
            }
        }
        guard process.terminationReason == .exit,
              process.terminationStatus == 0
        else {
            let message = String(data: stderr.data(), encoding: .utf8)?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            throw GitAutomationError.helperFailed(
                message.map { WorkspacePrivacyAccess.isDenial($0) ? $0 + "\n" + WorkspacePrivacyAccess.guidance(for: workspaceURL.path) : $0 }
                    .flatMap { $0.isEmpty ? nil : $0 } ?? "exit status \(process.terminationStatus)"
            )
        }
        guard let text = String(data: stdout.data(), encoding: .utf8) else {
            throw GitAutomationError.invalidUTF8
        }
        return text
    }

    fileprivate static func drain(_ handle: FileHandle, into buffer: GitBoundedDrain) {
        buffer.drain(handle)
    }
}

struct GitToolbox: Sendable {
    static let toolNames: Set<String> = [
        "git_repository_info", "git_status", "git_diff",
        "git_add", "git_commit", "git_restore",
    ]

    static func runtimeError(output: String) -> AgentRuntime.ToolError? {
        let trimmed = output.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed == "The user declined the Git operation"
            || trimmed == "The user declined the Git mutation" {
            return .permissionDenied("The user declined this operation")
        }
        if trimmed.contains("Path does not exist:") {
            return .pathNotFound
        }
        if trimmed.hasPrefix("Error: Git repository is unavailable:") {
            return .policyRejected(
                "The repository is unavailable under the current Git safety policy"
            )
        }
        return nil
    }

    let policy: WorkspacePathPolicy
    let runner: GitSandboxRunner
    let requestApproval: ToolApprovalRequest
    let requestMutationApproval: ToolApprovalRequest
    let onEvent: ToolEventSink
    let onFileCheckpoint: FileCheckpointSink?

    init(
        policy: WorkspacePathPolicy,
        runner: GitSandboxRunner,
        requestApproval: @escaping ToolApprovalRequest,
        requestMutationApproval: ToolApprovalRequest? = nil,
        onEvent: @escaping ToolEventSink,
        onFileCheckpoint: FileCheckpointSink? = nil
    ) {
        self.policy = policy
        self.runner = runner
        self.requestApproval = requestApproval
        self.requestMutationApproval = requestMutationApproval ?? requestApproval
        self.onEvent = onEvent
        self.onFileCheckpoint = onFileCheckpoint
    }

    static var toolSpecs: [ToolSpec] {
        [
            AgentToolbox.spec(
                name: "git_repository_info",
                description: "Show the current standalone Git repository root, HEAD, branch and upstream information.",
                properties: [:],
                required: []
            ),
            AgentToolbox.spec(
                name: "git_status",
                description: "Show bounded Git porcelain-v2 status for the selected project repository.",
                properties: [:],
                required: []
            ),
            AgentToolbox.spec(
                name: "git_diff",
                description: "Show a bounded read-only Git patch for working-tree or staged changes.",
                properties: [
                    "scope": [
                        "type": "string",
                        "description": "working or staged",
                    ],
                ],
                required: ["scope"]
            ),
            AgentToolbox.spec(
                name: "git_add",
                description: "Stage 1–32 explicit existing regular workspace files after separate approval.",
                properties: [
                    "paths": [
                        "type": "array",
                        "description": "1–32 workspace-relative regular file paths",
                        "items": ["type": "string"],
                    ],
                ],
                required: ["paths"]
            ),
            AgentToolbox.spec(
                name: "git_commit",
                description: "Commit the already staged index with an explicit bounded message after separate approval. Hooks and signing are disabled.",
                properties: [
                    "message": ["type": "string"],
                ],
                required: ["message"]
            ),
            AgentToolbox.spec(
                name: "git_restore",
                description: "Restore 1–32 explicit existing regular files from HEAD after separate approval and record rollback checkpoints.",
                properties: [
                    "paths": [
                        "type": "array",
                        "description": "1–32 workspace-relative regular file paths",
                        "items": ["type": "string"],
                    ],
                ],
                required: ["paths"]
            ),
        ]
    }

    func dispatch(name: String, arguments: [String: JSONValue]) async throws -> String {
        try await typedDispatch(name: name, arguments: arguments).payload
    }

    func typedDispatch(
        name: String,
        arguments: [String: JSONValue]
    ) async throws -> AgentRuntime.ToolOutcome {
        try Task.checkCancellation()
        if let kind = GitMutationKind.allCases.first(where: { $0.toolName == name }) {
            return try await dispatchMutation(kind: kind, arguments: arguments)
        }
        let operation: GitReadOperation
        switch name {
        case "git_repository_info":
            operation = .repositoryInfo
        case "git_status":
            operation = .status
        case "git_diff":
            switch arguments["scope"]?.asString() {
            case "working": operation = .diffWorking
            case "staged": operation = .diffStaged
            default:
                return await finish(
                    name: name,
                    summary: "",
                    outcome: .failed(
                        "Error: scope must be either working or staged",
                        error: .invalidArguments("scope")
                    )
                )
            }
        default:
            return .failed(
                "Error: unknown Git tool \(name)",
                error: .unknownTool(name)
            )
        }

        let summary = operationSummary(operation)
        let approved = await requestApproval(
            approvalTitle(operation),
            "Workspace: \(ApprovalTextSanitizer.escaped(policy.workspaceRoot.path))\n"
                + "Operation: \(summary)\n"
                + "This is a bounded read-only Git command executed by LLMmini's bundled helper. The helper is not App Sandbox confined."
        )
        try Task.checkCancellation()
        guard approved else {
            return await finish(
                name: name,
                summary: summary,
                outcome: .declined("The user declined the Git operation")
            )
        }

        let outcome: AgentRuntime.ToolOutcome
        do {
            let raw = try await runner.run(
                rootURL: policy.workspaceRoot, expectedWorkspace: policy, operation: operation
            )
            outcome = .success(format(raw, operation: operation))
        } catch let error as GitChildControl.CleanupFailure {
            outcome = error.outcome
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            outcome = .failed(
                "Error: \(error.localizedDescription)",
                error: .providerFailure(error.localizedDescription)
            )
        }
        return await finish(name: name, summary: summary, outcome: outcome)
    }

    private func dispatchMutation(
        kind: GitMutationKind,
        arguments: [String: JSONValue]
    ) async throws -> AgentRuntime.ToolOutcome {
        let paths = arguments["paths"]?.asStringArray() ?? []
        let message = arguments["message"]?.asString()
        do {
            try GitMutationPolicy.validate(kind: kind, paths: paths, message: message)
        } catch {
            return await finish(
                name: kind.toolName,
                summary: mutationSummary(kind, paths: paths),
                outcome: .failed(
                    "Error: \(error.localizedDescription)",
                    error: .invalidArguments(error.localizedDescription)
                )
            )
        }

        var snapshots: [String: BoundedFileSnapshot] = [:]
        if kind != .commit {
            do {
                for path in paths {
                    let maximumBytes = kind == .restore ? AgentToolbox.maxWriteBytes : 1
                    let snapshot = try policy.readFile(at: path, maximumBytes: maximumBytes)
                    if kind == .restore, snapshot.isTruncated {
                        return await finish(
                            name: kind.toolName,
                            summary: mutationSummary(kind, paths: paths),
                            outcome: .failed(
                                "Error: \(path) exceeds the rollback checkpoint limit",
                                error: .invalidArguments("checkpoint limit")
                            )
                        )
                    }
                    snapshots[path] = snapshot
                }
            } catch {
                return await finish(
                    name: kind.toolName,
                    summary: mutationSummary(kind, paths: paths),
                    outcome: .failed(
                        "Error: Git mutation accepts only existing regular workspace files: \(error.localizedDescription)",
                        error: .pathNotFound
                    )
                )
            }
        }

        let summary = mutationSummary(kind, paths: paths)
        let detail: String
        if kind == .commit {
            detail = "Workspace: \(ApprovalTextSanitizer.escaped(policy.workspaceRoot.path))\n"
                + "Operation: commit the current staged index\n"
                + "Message: \(ApprovalTextSanitizer.escaped(message ?? ""))\n"
                + "Git hooks, global configuration, prompts, and signing are disabled."
        } else {
            detail = "Workspace: \(ApprovalTextSanitizer.escaped(policy.workspaceRoot.path))\n"
                + "Operation: \(summary)\n"
                + "Files:\n"
                + paths.map { "• \(ApprovalTextSanitizer.escaped($0))" }.joined(separator: "\n")
                + "\nOnly these descriptor-validated regular files are in scope."
        }
        let approved = await requestMutationApproval(mutationApprovalTitle(kind), detail)
        try Task.checkCancellation()
        guard approved else {
            return await finish(
                name: kind.toolName,
                summary: summary,
                outcome: .declined("The user declined the Git mutation")
            )
        }

        if kind != .commit {
            do {
                for path in paths {
                    let maximumBytes = kind == .restore ? AgentToolbox.maxWriteBytes : 1
                    let current = try policy.readFile(at: path, maximumBytes: maximumBytes)
                    guard let expected = snapshots[path],
                          current.identity.matchesContents(of: expected.identity),
                          current.data == expected.data
                    else {
                        return await finish(
                            name: kind.toolName,
                            summary: summary,
                            outcome: .conflict(
                                "Conflict: \(path) changed while awaiting approval; Git was not run"
                            )
                        )
                    }
                }
            } catch {
                return await finish(
                    name: kind.toolName,
                    summary: summary,
                    outcome: .conflict(
                        "Conflict: a selected path changed while awaiting approval; Git was not run"
                    )
                )
            }
        }

        let result: String
        do {
            result = try await runner.runMutation(
                rootURL: policy.workspaceRoot,
                expectedWorkspace: policy,
                kind: kind,
                paths: paths,
                message: message
            )
            if kind == .restore {
                for path in paths {
                    guard let previous = snapshots[path] else { continue }
                    let current = try policy.readFile(
                        at: path,
                        maximumBytes: AgentToolbox.maxWriteBytes
                    )
                    guard !current.isTruncated else {
                        return await finish(
                            name: kind.toolName,
                            summary: summary,
                            outcome: .failed(
                                "Error: Git restored \(path), but its result exceeds the rollback checkpoint limit",
                                error: .providerFailure("checkpoint limit")
                            )
                        )
                    }
                    if let onFileCheckpoint {
                        do {
                            try await onFileCheckpoint(path, previous.data, current.data)
                        } catch {
                            return await finish(
                                name: kind.toolName,
                                summary: summary,
                                outcome: .unknown(
                                    "OUTCOME_UNKNOWN: restored \(path) but durable proof could not be saved (\(error.localizedDescription))"
                                )
                            )
                        }
                    }
                }
            }
        } catch let error as GitChildControl.CleanupFailure {
            return await finish(name: kind.toolName, summary: summary, outcome: error.outcome)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            return await finish(
                name: kind.toolName,
                summary: summary,
                outcome: .failed(
                    "Error: \(error.localizedDescription)",
                    error: .providerFailure(error.localizedDescription)
                )
            )
        }
        return await finish(
            name: kind.toolName,
            summary: summary,
            outcome: .success(result)
        )
    }

    private func finish(
        name: String,
        summary: String,
        outcome: AgentRuntime.ToolOutcome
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
        await onEvent(name, summary, finished.payload, finished.kind)
        return finished
    }

    private func format(_ raw: String, operation: GitReadOperation) -> String {
        switch operation {
        case .repositoryInfo:
            let records = raw.split(separator: "\0").map(String.init)
            let headers = records.filter { $0.hasPrefix("# branch.") }
            return (["Repository: \(policy.workspaceRoot.path)", "Git directory: .git"] + headers)
                .joined(separator: "\n")
        case .status:
            let rendered = raw.replacingOccurrences(of: "\0", with: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            return rendered.isEmpty ? "Working tree clean" : rendered
        case .diffWorking:
            return raw.isEmpty ? "No working-tree changes" : raw
        case .diffStaged:
            return raw.isEmpty ? "No staged changes" : raw
        }
    }

    private func operationSummary(_ operation: GitReadOperation) -> String {
        switch operation {
        case .repositoryInfo: return "repository info"
        case .status: return "status --porcelain=v2"
        case .diffWorking: return "diff (working tree)"
        case .diffStaged: return "diff --cached (staged)"
        }
    }

    private func approvalTitle(_ operation: GitReadOperation) -> String {
        switch operation {
        case .repositoryInfo: return "Read Git repository info?"
        case .status: return "Read Git status?"
        case .diffWorking: return "Read working-tree Git diff?"
        case .diffStaged: return "Read staged Git diff?"
        }
    }

    private func mutationSummary(_ kind: GitMutationKind, paths: [String]) -> String {
        switch kind {
        case .add: return "add \(paths.count) file(s)"
        case .commit: return "commit staged changes"
        case .restore: return "restore \(paths.count) file(s) from HEAD"
        }
    }

    private func mutationApprovalTitle(_ kind: GitMutationKind) -> String {
        switch kind {
        case .add: return "Stage selected Git files?"
        case .commit: return "Commit staged Git changes?"
        case .restore: return "Restore selected files from HEAD?"
        }
    }
}

enum WorkspaceCommandError: LocalizedError, Equatable, Sendable {
    case unavailable
    case requestTooLarge
    case timedOut
    case outputTooLarge(Int)
    case helperFailed(String)
    case invalidUTF8

    var errorDescription: String? {
        switch self {
        case .unavailable: return "Secure project command helper is unavailable in this build."
        case .requestTooLarge: return "Project command request exceeds its size limit."
        case .timedOut: return "Project command exceeded the two-hour safety limit."
        case .outputTooLarge(let limit): return "Project command output exceeds the \(limit)-byte safety limit."
        case .helperFailed(let message): return WorkspacePrivacyAccess.explaining("Project command failed: \(message)")
        case .invalidUTF8: return "Project command returned non-UTF-8 output."
        }
    }
}

struct ProjectTestSummary: Equatable, Sendable {
    let executed: Int
    let passed: Int
}

struct WorkspaceCommandRunner: Sendable {
    static let maxRequestBytes = 64 * 1024
    static let maxStandardOutputBytes = 2 * 1024 * 1024
    static let maxStandardErrorBytes = 512 * 1024
    static let maxStructuredTestResultBytes = 4 * 1024 * 1024
    static let timeoutSeconds: TimeInterval = 2 * 60 * 60

    private let helperURL: URL
    private let testingEnvironment: [String: String]

    init(helperURL: URL) {
        self.helperURL = helperURL
        self.testingEnvironment = [:]
    }

#if DEBUG
    init(helperURL: URL, testingEnvironment: [String: String]) {
        self.helperURL = helperURL
        self.testingEnvironment = testingEnvironment.filter {
            $0.key.hasPrefix("LLMINI_TEST_")
        }
    }
#endif

    static func bundledIfAvailable(bundle: Bundle = .main) -> WorkspaceCommandRunner? {
        let url = bundle.bundleURL
            .appendingPathComponent("Contents", isDirectory: true)
            .appendingPathComponent("MacOS", isDirectory: true)
            .appendingPathComponent("LLMiniGitSandboxHelper", isDirectory: false)
        var status = stat()
        guard Darwin.lstat(url.path, &status) == 0,
              (status.st_mode & S_IFMT) == S_IFREG,
              (status.st_mode & (S_IXUSR | S_IXGRP | S_IXOTH)) != 0
        else { return nil }
        return WorkspaceCommandRunner(helperURL: url)
    }

#if DEBUG
    static func bundledIfAvailable(
        bundle: Bundle = .main,
        testingEnvironment: [String: String]
    ) -> WorkspaceCommandRunner? {
        let url = bundle.bundleURL
            .appendingPathComponent("Contents", isDirectory: true)
            .appendingPathComponent("MacOS", isDirectory: true)
            .appendingPathComponent("LLMiniGitSandboxHelper", isDirectory: false)
        var status = stat()
        guard Darwin.lstat(url.path, &status) == 0,
              (status.st_mode & S_IFMT) == S_IFREG,
              (status.st_mode & (S_IXUSR | S_IXGRP | S_IXOTH)) != 0
        else { return nil }
        return WorkspaceCommandRunner(
            helperURL: url,
            testingEnvironment: testingEnvironment
        )
    }
#endif

    struct ExecutionResult: Equatable, Sendable {
        let transcript: String
        let exitStatus: Int32?
        let terminationSignal: Int32?
        let structuredTestSummary: ProjectTestSummary?

        var succeeded: Bool {
            terminationSignal == nil && exitStatus == 0
        }
    }

    func run(
        rootURL: URL,
        expectedWorkspace: WorkspacePathPolicy? = nil,
        request makeRequest: (ValidatedWorkspaceRoot) -> WorkspaceCommandRequest
    ) async throws -> String {
        let result = try await runDetailed(
            rootURL: rootURL, expectedWorkspace: expectedWorkspace, request: makeRequest
        )
        guard result.succeeded else {
            let status = result.exitStatus.map { "exit status \($0)" }
                ?? result.terminationSignal.map { "signal \($0)" }
                ?? "unknown termination"
            throw WorkspaceCommandError.helperFailed(
                result.transcript.isEmpty ? status : result.transcript
            )
        }
        return result.transcript.isEmpty
            ? "Command completed successfully"
            : result.transcript
    }

    func runDetailed(
        rootURL: URL,
        expectedWorkspace: WorkspacePathPolicy? = nil,
        request makeRequest: (ValidatedWorkspaceRoot) -> WorkspaceCommandRequest
    ) async throws -> ExecutionResult {
        try Task.checkCancellation()
        let validated = try WorkspaceRootValidator.validatedDirectory(rootURL)
        if let expectedWorkspace,
           !expectedWorkspace.matchesValidatedRoot(validated) {
            throw WorkspacePathPolicyError.workspaceIdentityChanged
        }
        var commandRequest = makeRequest(validated)
        // A request producer may select the command, never another workspace.
        // The helper receives exactly the identity checked against the policy.
        guard commandRequest.workspacePath == validated.url.path,
              commandRequest.workspaceIdentity == GitDirectoryIdentity(
                device: validated.device,
                inode: validated.inode,
                birthSeconds: validated.birthSeconds,
                birthNanoseconds: validated.birthNanoseconds
              ) else {
            throw WorkspacePathPolicyError.workspaceIdentityChanged
        }
        let structuredResultPaths: (eventStream: String, xUnit: String)?
        if commandRequest.kind == .swift, commandRequest.action == .test {
            let token = UUID().uuidString
                .replacingOccurrences(of: "-", with: "")
                .lowercased()
            commandRequest.testResultToken = token
            structuredResultPaths = Self.structuredResultPaths(
                manifestPath: commandRequest.relativePath,
                token: token
            )
        } else {
            // The request producer cannot choose an output filename. Clear a
            // value even if an internal caller constructed one manually.
            commandRequest.testResultToken = nil
            structuredResultPaths = nil
        }
        let request = try JSONEncoder().encode(commandRequest)
        guard request.count <= Self.maxRequestBytes else {
            throw WorkspaceCommandError.requestTooLarge
        }
        let control = GitChildControl()
        let output = try await BlockingProcessExecutor.shared.run(control: control) {
            try Self.execute(
                helperURL: helperURL,
                workspaceURL: validated.url,
                request: request,
                control: control,
                testingEnvironment: testingEnvironment,
                structuredResultPaths: structuredResultPaths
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
        control: GitChildControl,
        testingEnvironment: [String: String],
        structuredResultPaths: (eventStream: String, xUnit: String)?
    ) throws -> ExecutionResult {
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
        var environment = ["PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C"]
#if DEBUG
        environment.merge(testingEnvironment) { _, testing in testing }
#endif
        process.environment = environment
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
            throw WorkspaceCommandError.unavailable
        }

        let stdout = GitBoundedDrain(limit: maxStandardOutputBytes, control: control)
        let stderr = GitBoundedDrain(limit: maxStandardErrorBytes, control: control)
        drainsOwnReadHandles = true
        let drains = DispatchGroup()
        drains.enter()
        DispatchQueue.global(qos: .utility).async {
            GitSandboxRunner.drain(output.fileHandleForReading, into: stdout)
            drains.leave()
        }
        drains.enter()
        DispatchQueue.global(qos: .utility).async {
            GitSandboxRunner.drain(errorPipe.fileHandleForReading, into: stderr)
            drains.leave()
        }

        let releaseRequest = control.install(process)
        if releaseRequest {
            control.writeRequest(request, to: input.fileHandleForWriting, timeout: timeoutSeconds)
        } else {
            try? input.fileHandleForWriting.close()
        }

        let stopReason = try control.finish(drains: drains, timeout: timeoutSeconds)
        if control.hadSurvivingDescendants {
            throw WorkspaceCommandError.helperFailed(
                "command left child processes running after exit"
            )
        }
        if let reason = stopReason {
            switch reason {
            case .caller: throw CancellationError()
            case .timeout: throw WorkspaceCommandError.timedOut
            case .outputLimit(let limit): throw WorkspaceCommandError.outputTooLarge(limit)
            case .processFailure: throw GitChildControl.CleanupFailure()
            }
        }
        guard let stdoutText = String(data: stdout.data(), encoding: .utf8),
              let stderrText = String(data: stderr.data(), encoding: .utf8)
        else { throw WorkspaceCommandError.invalidUTF8 }
        let diagnostic = stderrText.trimmingCharacters(in: .whitespacesAndNewlines)
        let transcript: String
        if stdoutText.isEmpty {
            transcript = diagnostic.isEmpty
                ? ""
                : boundedTranscript(diagnostic)
        } else {
            transcript = boundedTranscript(
                diagnostic.isEmpty ? stdoutText : stdoutText + "\n\n[stderr]\n" + diagnostic
            )
        }
        return ExecutionResult(
            transcript: WorkspacePrivacyAccess.isDenial(transcript)
                ? WorkspacePrivacyAccess.guidance(for: workspaceURL.path) + "\n" + transcript : transcript,
            exitStatus: process.terminationReason == .exit
                ? process.terminationStatus : nil,
            terminationSignal: process.terminationReason == .uncaughtSignal
                ? process.terminationStatus : nil,
            structuredTestSummary: structuredResultPaths.flatMap {
                structuredTestSummary(
                    workspaceURL: workspaceURL,
                    eventStreamPath: $0.eventStream,
                    xUnitPath: $0.xUnit
                )
            }
        )
    }

    private static func structuredResultPaths(
        manifestPath: String?,
        token: String
    ) -> (eventStream: String, xUnit: String)? {
        guard let manifestPath else { return nil }
        let packageComponents = manifestPath
            .split(separator: "/", omittingEmptySubsequences: false)
            .dropLast()
            .map(String.init)
        let packagePrefix = packageComponents.isEmpty
            ? ""
            : packageComponents.joined(separator: "/") + "/"
        return (
            packagePrefix + SwiftPackageTestResultPolicy.eventStreamPath(token: token),
            packagePrefix + SwiftPackageTestResultPolicy.xUnitPath(token: token)
        )
    }

    private enum StructuredResultFile {
        case missing
        case data(Data)
        case invalid

        var contents: Data? {
            guard case .data(let data) = self else { return nil }
            return data
        }
    }

    private static func structuredTestSummary(
        workspaceURL: URL,
        eventStreamPath: String,
        xUnitPath: String
    ) -> ProjectTestSummary? {
        let policy = WorkspacePathPolicy(rootURL: workspaceURL)
        let eventStream = structuredResultFile(
            policy: policy,
            path: eventStreamPath
        )
        let xUnit = structuredResultFile(policy: policy, path: xUnitPath)
        if case .invalid = eventStream { return nil }
        if case .invalid = xUnit { return nil }
        return SwiftPackageStructuredTestParser.parse(
            eventStream: eventStream.contents,
            xUnit: xUnit.contents
        )
    }

    private static func structuredResultFile(
        policy: WorkspacePathPolicy,
        path: String
    ) -> StructuredResultFile {
        do {
            let snapshot = try policy.readFile(
                at: path,
                maximumBytes: maxStructuredTestResultBytes
            )
            guard !snapshot.isTruncated else { return .invalid }
            return .data(snapshot.data)
        } catch WorkspacePathPolicyError.pathDoesNotExist {
            return .missing
        } catch {
            return .invalid
        }
    }

    private static func boundedTranscript(_ text: String) -> String {
        let limit = AgentToolbox.maxToolOutputBytes
        guard text.utf8.count > limit else { return text }
        let marker = "\n\n… command log truncated; showing beginning and end …\n\n"
        let half = (limit - marker.utf8.count) / 2
        let head = AgentToolbox.boundedUTF8(text, maximumBytes: half)
        var tailData = Data(text.utf8.suffix(half))
        var tail = String(data: tailData, encoding: .utf8)
        while tail == nil, !tailData.isEmpty {
            tailData.removeFirst()
            tail = String(data: tailData, encoding: .utf8)
        }
        return head + marker + (tail ?? "")
    }
}

/// Parses only files named by the app-owned result token. Human-readable
/// stdout/stderr is deliberately outside this trust boundary.
enum SwiftPackageStructuredTestParser {
    static let maximumTestCases = 100_000

    private enum SourceResult: Equatable {
        case summary(ProjectTestSummary)
        case invalid
    }

    private struct TestOccurrence: Hashable {
        let run: Int
        let testID: String
    }

    private struct TestCaseOccurrence: Hashable {
        let test: TestOccurrence
        let caseID: String
    }

    static func parse(
        eventStream: Data?,
        xUnit: Data?
    ) -> ProjectTestSummary? {
        let eventResult = parseEventStreamSource(eventStream)
        let xUnitResult = parseXUnitSource(xUnit)
        switch (eventResult, xUnitResult) {
        case (.invalid, _), (_, .invalid):
            return nil
        case (.summary(let event), .summary(let xUnit)):
            // SwiftPM's requested base XML contains XCTest only. Swift Testing
            // writes a separate `-swift-testing.xml`, which is intentionally
            // ignored because its cases are already represented by JSONL.
            guard event.executed <= maximumTestCases - xUnit.executed,
                  event.passed <= maximumTestCases - xUnit.passed
            else { return nil }
            return ProjectTestSummary(
                executed: event.executed + xUnit.executed,
                passed: event.passed + xUnit.passed
            )
        }
    }

    private static func parseEventStreamSource(_ data: Data?) -> SourceResult {
        guard let data, !data.isEmpty else { return .invalid }
        guard data.last == 0x0A,
              let text = String(data: data, encoding: .utf8)
        else {
            return .invalid
        }

        var functionIDs = Set<String>()
        var parameterizedFunctionIDs = Set<String>()
        var suiteIDs = Set<String>()
        var startedTests = Set<TestOccurrence>()
        var endedTests = Set<TestOccurrence>()
        var failedFunctionTests = Set<TestOccurrence>()
        var startedCases = Set<TestCaseOccurrence>()
        var endedCases = Set<TestCaseOccurrence>()
        var failedCases = Set<TestCaseOccurrence>()
        var parameterizedTestsWithFailedCases = Set<TestOccurrence>()
        var executed = 0
        var passed = 0
        var runIndex = 0
        var runActive = false
        var endedRuns = 0
        let allLines = text.split(
            separator: "\n",
            omittingEmptySubsequences: false
        )
        guard allLines.last?.isEmpty == true else { return .invalid }
        let lines = allLines.dropLast()
        guard !lines.isEmpty else { return .invalid }

        for line in lines {
            guard !line.isEmpty else { return .invalid }
            guard let lineData = String(line).data(using: .utf8),
                  let object = try? JSONSerialization.jsonObject(with: lineData),
                  let record = object as? [String: Any],
                  isEventStreamVersionZero(record["version"]),
                  let recordKind = record["kind"] as? String
            else { return .invalid }

            switch recordKind {
            case "test":
                guard let payload = record["payload"] as? [String: Any] else {
                    return .invalid
                }
                guard let testKind = payload["kind"] as? String,
                      let testID = payload["id"] as? String,
                      !testID.isEmpty
                else { return .invalid }
                if testKind == "function" {
                    guard let isParameterized = payload["isParameterized"] as? Bool,
                          functionIDs.insert(testID).inserted
                    else { return .invalid }
                    if isParameterized {
                        parameterizedFunctionIDs.insert(testID)
                    }
                    guard functionIDs.count <= maximumTestCases else {
                        return .invalid
                    }
                } else if testKind == "suite" {
                    guard suiteIDs.insert(testID).inserted else {
                        return .invalid
                    }
                } else {
                    return .invalid
                }

            case "event":
                guard let payload = record["payload"] as? [String: Any] else {
                    return .invalid
                }
                guard let eventKind = payload["kind"] as? String else {
                    return .invalid
                }
                switch eventKind {
                case "runStarted":
                    guard !runActive, startedTests.isEmpty,
                          startedCases.isEmpty, failedFunctionTests.isEmpty
                    else { return .invalid }
                    runIndex += 1
                    runActive = true
                case "runEnded":
                    guard runActive,
                          startedTests.isEmpty,
                          failedFunctionTests.isEmpty,
                          startedCases.isEmpty,
                          failedCases.isEmpty,
                          parameterizedTestsWithFailedCases.isEmpty,
                          testRunEnded(messages: payload["messages"]) != nil
                    else { return .invalid }
                    runActive = false
                    endedRuns += 1
                case "testStarted":
                    guard runActive,
                          let testID = payload["testID"] as? String
                    else { return .invalid }
                    guard functionIDs.contains(testID) else {
                        guard suiteIDs.contains(testID) else { return .invalid }
                        continue // Suite start events are not test cases.
                    }
                    let occurrence = TestOccurrence(run: runIndex, testID: testID)
                    guard startedTests.insert(occurrence).inserted,
                          !endedTests.contains(occurrence)
                    else { return .invalid }
                case "testCaseStarted":
                    guard runActive,
                          let occurrence = testCaseOccurrence(
                              payload: payload,
                              runIndex: runIndex
                          ),
                          parameterizedFunctionIDs.contains(occurrence.test.testID),
                          startedTests.contains(occurrence.test),
                          startedCases.insert(occurrence).inserted,
                          !endedCases.contains(occurrence)
                    else { return .invalid }
                case "testCaseEnded":
                    guard runActive,
                          let occurrence = testCaseOccurrence(
                              payload: payload,
                              runIndex: runIndex
                          ),
                          parameterizedFunctionIDs.contains(occurrence.test.testID),
                          startedTests.contains(occurrence.test),
                          startedCases.remove(occurrence) != nil,
                          endedCases.insert(occurrence).inserted,
                          let messagePassed = testCasePassed(
                              messages: payload["messages"]
                          )
                    else { return .invalid }
                    let hadRecordedFailure = failedCases.remove(occurrence) != nil
                    let didPass = messagePassed && !hadRecordedFailure
                    if !didPass {
                        parameterizedTestsWithFailedCases.insert(occurrence.test)
                    }
                    executed += 1
                    if didPass { passed += 1 }
                    guard executed <= maximumTestCases else { return .invalid }
                case "issueRecorded":
                    guard runActive,
                          let testID = payload["testID"] as? String,
                          functionIDs.contains(testID),
                          let isFailure = issueRecordsFailure(
                              messages: payload["messages"]
                          )
                    else { return .invalid }
                    guard isFailure else { continue }
                    let test = TestOccurrence(run: runIndex, testID: testID)
                    guard startedTests.contains(test) else { return .invalid }
                    guard parameterizedFunctionIDs.contains(testID) else {
                        failedFunctionTests.insert(test)
                        continue
                    }
                    guard let occurrence = testCaseOccurrence(
                        payload: payload,
                        runIndex: runIndex
                    ), startedCases.contains(occurrence)
                    else {
                        // A failing issue for a parameterized parent cannot be
                        // assigned to a case, so its passed count is ambiguous.
                        return .invalid
                    }
                    failedCases.insert(occurrence)
                case "testEnded":
                    guard runActive,
                          let testID = payload["testID"] as? String
                    else { return .invalid }
                    guard functionIDs.contains(testID) else {
                        guard suiteIDs.contains(testID) else { return .invalid }
                        continue // Suite completion events are not test cases.
                    }
                    let occurrence = TestOccurrence(run: runIndex, testID: testID)
                    guard startedTests.remove(occurrence) != nil,
                          endedTests.insert(occurrence).inserted,
                          let didPass = testPassed(
                              messages: payload["messages"],
                              allowsEmpty: !parameterizedFunctionIDs.contains(testID)
                          )
                    else { return .invalid }
                    if parameterizedFunctionIDs.contains(testID) {
                        guard !startedCases.contains(where: {
                            $0.test == occurrence
                        }),
                        !failedCases.contains(where: {
                            $0.test == occurrence
                        })
                        else { return .invalid }
                        let hadFailedCase = parameterizedTestsWithFailedCases
                            .remove(occurrence) != nil
                        guard didPass == !hadFailedCase else {
                            return .invalid
                        }
                        continue // Individual cases were counted above.
                    }
                    let hadRecordedFailure = failedFunctionTests.remove(occurrence) != nil
                    executed += 1
                    if didPass && !hadRecordedFailure { passed += 1 }
                    guard executed <= maximumTestCases else { return .invalid }
                case "testSkipped":
                    guard runActive,
                          let testID = payload["testID"] as? String
                    else { return .invalid }
                    guard functionIDs.contains(testID) else {
                        guard suiteIDs.contains(testID) else { return .invalid }
                        continue
                    }
                    let occurrence = TestOccurrence(run: runIndex, testID: testID)
                    guard !startedTests.contains(occurrence),
                          endedTests.insert(occurrence).inserted
                    else { return .invalid }
                    executed += 1
                    guard executed <= maximumTestCases else { return .invalid }
                default:
                    continue
                }

            default:
                // Versioned event streams may add metadata record types. Only
                // `test` and `event` records participate in the receipt.
                continue
            }
        }

        guard !runActive, runIndex > 0, endedRuns == runIndex else {
            return .invalid
        }
        return .summary(ProjectTestSummary(executed: executed, passed: passed))
    }

    private static func testCaseOccurrence(
        payload: [String: Any],
        runIndex: Int
    ) -> TestCaseOccurrence? {
        guard let testID = payload["testID"] as? String,
              !testID.isEmpty,
              let testCase = payload["_testCase"] as? [String: Any],
              let caseID = testCase["id"] as? String,
              !caseID.isEmpty
        else { return nil }
        return TestCaseOccurrence(
            test: TestOccurrence(run: runIndex, testID: testID),
            caseID: caseID
        )
    }

    private static func testPassed(messages value: Any?, allowsEmpty: Bool) -> Bool? {
        guard let messages = value as? [[String: Any]] else { return nil }
        // Newer Swift Testing streams omit ordinary success messages. Recorded
        // issues still determine failure; parameterized parents need a result.
        if messages.isEmpty { return allowsEmpty ? true : nil }
        return terminalPassed(in: messages)
    }

    private static func testCasePassed(messages value: Any?) -> Bool? {
        guard let messages = value as? [[String: Any]] else { return nil }
        // Swift Testing version 0 emits an empty message array for an ordinary
        // successful parameterized case. A terminal symbol, when present, must
        // still be unambiguous.
        return messages.isEmpty ? true : terminalPassed(in: messages)
    }

    private static func issueRecordsFailure(messages value: Any?) -> Bool? {
        guard let messages = value as? [[String: Any]], !messages.isEmpty else {
            return nil
        }
        let symbols = Set(messages.compactMap { $0["symbol"] as? String })
        let terminal = symbols.intersection([
            "pass", "passWithKnownIssue", "fail", "skip",
        ])
        if terminal.count > 1 { return nil }
        if let symbol = terminal.first {
            return symbol == "fail"
        }
        // Detail-only issue messages accompany a preceding primary symbol.
        return symbols.isSubset(of: ["default", "details"]) ? false : nil
    }

    private static func terminalPassed(
        in messages: [[String: Any]]
    ) -> Bool? {
        let symbols = Set(messages.compactMap { $0["symbol"] as? String })
        let terminal = symbols.intersection([
            "pass", "passWithKnownIssue", "fail", "skip",
        ])
        guard terminal.count == 1, let symbol = terminal.first else {
            return nil
        }
        return symbol == "pass" || symbol == "passWithKnownIssue"
    }

    private static func isEventStreamVersionZero(_ value: Any?) -> Bool {
        guard let number = value as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID(),
              number.doubleValue == 0,
              let encoding = String(validatingUTF8: number.objCType),
              encoding != "d", encoding != "f"
        else { return false }
        return true
    }

    private static func testRunEnded(messages value: Any?) -> Bool? {
        guard let messages = value as? [[String: Any]], !messages.isEmpty else {
            return nil
        }
        return terminalPassed(in: messages)
    }

    private static func parseXUnitSource(_ data: Data?) -> SourceResult {
        guard let data, !data.isEmpty else { return .invalid }
        guard let text = String(data: data, encoding: .utf8) else {
            return .invalid
        }
        let uppercase = text.uppercased()
        guard !uppercase.contains("<!DOCTYPE"),
              !uppercase.contains("<!ENTITY")
        else { return .invalid }

        let delegate = XUnitDelegate(maximumTestCases: maximumTestCases)
        let parser = XMLParser(data: data)
        parser.shouldResolveExternalEntities = false
        parser.delegate = delegate
        guard parser.parse(), delegate.isValid else { return .invalid }
        return .summary(ProjectTestSummary(
            executed: delegate.executed,
            passed: delegate.passed
        ))
    }

    private final class XUnitDelegate: NSObject, XMLParserDelegate {
        private let maximumTestCases: Int
        private var depth = 0
        private var rootElement: String?
        private var suiteDepths = Set<Int>()
        private var sawSuite = false
        private var currentTestDepth: Int?
        private var currentTestPassed = false
        private(set) var isValid = true
        private(set) var executed = 0
        private(set) var passed = 0

        init(maximumTestCases: Int) {
            self.maximumTestCases = maximumTestCases
        }

        func parser(
            _ parser: XMLParser,
            didStartElement elementName: String,
            namespaceURI: String?,
            qualifiedName qName: String?,
            attributes attributeDict: [String: String] = [:]
        ) {
            depth += 1
            if depth == 1 {
                guard elementName == "testsuites" || elementName == "testsuite" else {
                    isValid = false
                    return
                }
                rootElement = elementName
            }
            if elementName == "testsuite" {
                sawSuite = true
                suiteDepths.insert(depth)
                return
            }
            if elementName == "testcase" {
                guard currentTestDepth == nil, !suiteDepths.isEmpty else {
                    isValid = false
                    return
                }
                currentTestDepth = depth
                let status = attributeDict["status"]?.lowercased()
                currentTestPassed = status != "notrun"
                    && status != "disabled"
                    && status != "skipped"
                return
            }
            if elementName == "failure" || elementName == "error"
                || elementName == "skipped" {
                guard currentTestDepth != nil else {
                    isValid = false
                    return
                }
                currentTestPassed = false
            }
        }

        func parser(
            _ parser: XMLParser,
            didEndElement elementName: String,
            namespaceURI: String?,
            qualifiedName qName: String?
        ) {
            if elementName == "testcase" {
                guard currentTestDepth == depth else {
                    isValid = false
                    depth -= 1
                    return
                }
                executed += 1
                if currentTestPassed { passed += 1 }
                if executed > maximumTestCases { isValid = false }
                currentTestDepth = nil
            }
            if elementName == "testsuite" {
                guard suiteDepths.remove(depth) != nil else {
                    isValid = false
                    depth -= 1
                    return
                }
            }
            if depth == 1, elementName != rootElement {
                isValid = false
            }
            depth -= 1
        }

        func parser(
            _ parser: XMLParser,
            resolveExternalEntityName name: String,
            systemID: String?
        ) -> Data? {
            isValid = false
            return nil
        }

        func parser(_ parser: XMLParser, parseErrorOccurred parseError: Error) {
            isValid = false
        }

        func parserDidEndDocument(_ parser: XMLParser) {
            if depth != 0 || rootElement == nil || !sawSuite || currentTestDepth != nil
                || !suiteDepths.isEmpty {
                isValid = false
            }
        }
    }
}

/// Extracts test runners' aggregate counts for project command receipts.
enum ProjectTestSummaryParser {
    private struct Candidate {
        let location: Int
        let executed: Int
        let passed: Int

        var summary: ProjectTestSummary { .init(executed: executed, passed: passed) }
    }

    static func parse(_ transcript: String) -> ProjectTestSummary? {
        let fullRange = NSRange(transcript.startIndex..., in: transcript)
        let xctest = try? NSRegularExpression(
            pattern: #"Executed ([0-9]+) tests?, with ([0-9]+) failures?"#
        )
        let swiftTesting = try? NSRegularExpression(
            pattern: #"Test run with ([0-9]+) tests?(?: in [^\r\n]+?)? passed"#
        )
        var candidates: [Candidate] = []
        for match in xctest?.matches(in: transcript, range: fullRange) ?? [] {
            guard let executed = integer(match.range(at: 1), in: transcript),
                  let failures = integer(match.range(at: 2), in: transcript),
                  failures <= executed
            else { continue }
            candidates.append(.init(
                location: match.range.location,
                executed: executed,
                passed: executed - failures
            ))
        }
        for match in swiftTesting?.matches(in: transcript, range: fullRange) ?? [] {
            guard let executed = integer(match.range(at: 1), in: transcript)
            else { continue }
            candidates.append(.init(
                location: match.range.location,
                executed: executed,
                passed: executed
            ))
        }
        candidates += pythonCandidates(transcript).filter { $0.executed > 0 }
        return candidates.max(by: { $0.location < $1.location })?.summary
    }

    private static let unittestCount = #"(?:failures|errors|skipped|expected failures|unexpected successes)=[0-9]+"#
    private static let unittest = try! NSRegularExpression(
        pattern: #"(?m)^Ran ([0-9]+) tests? in [0-9]+(?:\.[0-9]+)?s[ \t]*(?:\r?\n[ \t]*)+"#
            + #"(OK(?: \((?:skipped=([0-9]+)(?:, expected failures=[0-9]+)?|expected failures=[0-9]+)\))?"#
            + #"|FAILED(?: \((\#(unittestCount)(?:, \#(unittestCount))*)\))?|NO TESTS RAN)[ \t]*$"#
    )
    private static let pytestCount = #"[0-9]+ (?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected|rerun)"#
    private static let pytest = try! NSRegularExpression(
        pattern: #"(?m)^(?:=+[ \t]+)?(no tests ran|\#(pytestCount)(?:, \#(pytestCount))*) in [0-9]+(?:\.[0-9]+)?s"#
            + #"(?: \([0-9]+:[0-9]{2}:[0-9]{2}\))?(?:[ \t]+=+)?[ \t]*$"#
    )

    /// All Python summaries so a failed run can take precedence in terminal output.
    static func pythonSummaries(_ transcript: String) -> [ProjectTestSummary] {
        pythonCandidates(transcript).map(\.summary)
    }

    private static func pythonCandidates(_ transcript: String) -> [Candidate] {
        let fullRange = NSRange(transcript.startIndex..., in: transcript)
        var candidates: [Candidate] = []
        for match in unittest.matches(in: transcript, range: fullRange) {
            guard let executed = integer(match.range(at: 1), in: transcript),
                  let verdict = Range(match.range(at: 2), in: transcript)
            else { continue }
            var failures = 0
            if transcript[verdict].hasPrefix("FAILED") {
                if let detail = Range(match.range(at: 4), in: transcript) {
                    for part in transcript[detail].split(separator: ",") {
                        let pair = part.split(separator: "=")
                        guard pair.count == 2,
                              let value = Int(pair[1].trimmingCharacters(in: .whitespaces)), (0...1_000_000).contains(value)
                        else { continue }
                        let key = pair[0].trimmingCharacters(in: .whitespaces)
                        if key == "failures" || key == "errors" || key == "unexpected successes" {
                            failures += value
                        }
                    }
                }
                failures = max(failures, 1)
            }
            let skipped = integer(match.range(at: 3), in: transcript) ?? 0
            // A suite setup can report errors before any test case starts.
            let noTests = transcript[verdict] == "NO TESTS RAN" || (failures == 0 && skipped >= executed)
            let total = noTests ? 0 : max(executed, failures)
            candidates.append(.init(
                location: match.range.location,
                executed: total,
                passed: total - failures
            ))
        }
        for match in pytest.matches(in: transcript, range: fullRange) {
            guard let counts = Range(match.range(at: 1), in: transcript) else { continue }
            var passed = 0
            var failed = 0
            for part in transcript[counts].split(separator: ",") {
                let words = part.split(separator: " ")
                guard words.count == 2, let value = Int(words[0]), value <= 1_000_000 else { continue }
                switch words[1] {
                case "passed", "xpassed": passed += value
                case "failed", "error", "errors": failed += value
                default: break
                }
            }
            candidates.append(.init(
                location: match.range.location,
                executed: passed + failed,
                passed: passed
            ))
        }
        return candidates
    }

    /// A `swift test` log read in the terminal ends with both frameworks'
    /// footers: XCTest's "Executed 3 tests, with 0 failures" and then Swift
    /// Testing's "Test run with 0 tests passed". `parse` keeps only the last
    /// footer, which read 0/0, so the terminal's passing test runs never
    /// counted: Qwen3.8 ran the same passing tests four times and Ornith three times.
    /// Here each framework's final footer
    /// counts once and the two are added; a log without either falls back to
    /// `parse` (Python's unittest and pytest).
    static func parseCombiningFrameworks(_ transcript: String) -> ProjectTestSummary? {
        let fullRange = NSRange(transcript.startIndex..., in: transcript)
        let xctest = try? NSRegularExpression(
            pattern: #"Executed ([0-9]+) tests?, with ([0-9]+) failures?"#
        )
        let swiftTesting = try? NSRegularExpression(
            pattern: #"Test run with ([0-9]+) tests?(?: in [^\r\n]+?)? (passed|failed)"#
        )
        var found = false
        var executed = 0
        var passed = 0
        if let match = xctest?.matches(in: transcript, range: fullRange).last,
           let count = integer(match.range(at: 1), in: transcript),
           let failures = integer(match.range(at: 2), in: transcript),
           failures <= count {
            found = true
            executed += count
            passed += count - failures
        }
        if let match = swiftTesting?.matches(in: transcript, range: fullRange).last,
           let count = integer(match.range(at: 1), in: transcript),
           let verdict = Range(match.range(at: 2), in: transcript) {
            found = true
            executed += count
            // A failed Swift Testing footer does not say how many passed;
            // counting none keeps the run from verifying anything.
            passed += transcript[verdict] == "passed" ? count : 0
        }
        guard found else { return parse(transcript) }
        return ProjectTestSummary(executed: executed, passed: passed)
    }

    private static func integer(_ range: NSRange, in text: String) -> Int? {
        guard let range = Range(range, in: text),
              let value = Int(text[range]),
              value <= 1_000_000
        else { return nil }
        return value
    }
}

/// Short app-owned hints appended to a failed command's diagnostics.
enum ProjectCommandDiagnosticHints {
    /// Nex spent two builds and about twenty edits removing macOS 11/12 APIs one
    /// at a time; the package simply declared no platform, so SwiftPM targeted
    /// its macOS default instead.
    static func availability(in transcript: String) -> String {
        guard transcript.contains("is only available in macOS") else { return "" }
        return "\n\nHint: SwiftPM builds for an old macOS unless Package.swift declares platforms. If it has no platforms entry, add `platforms: [.macOS(.v14)]` right after `name:` instead of changing each API."
    }
}

struct WorkspaceCommandToolbox: Sendable {
    static let toolName = "run_project_command"
    private let buildFailureHistory = ModelBuildFailureHistory()

    static func runtimeError(output: String) -> AgentRuntime.ToolError? {
        let trimmed = output.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed == "The user declined the project command" {
            return .permissionDenied("The user declined this operation")
        }
        if trimmed.contains("Path does not exist:") {
            return .pathNotFound
        }
        if trimmed.hasPrefix("Error:") {
            return .providerFailure("The project command reported a failure")
        }
        return nil
    }

    let policy: WorkspacePathPolicy
    let runner: WorkspaceCommandRunner
    let requestApproval: ToolApprovalRequest
    let onEvent: ToolEventSink
    let observesWorkspaceEffects: Bool
    let onCommandEvent: ProjectCommandEventSink?

    init(
        policy: WorkspacePathPolicy,
        runner: WorkspaceCommandRunner,
        requestApproval: @escaping ToolApprovalRequest,
        onEvent: @escaping ToolEventSink,
        observesWorkspaceEffects: Bool = false,
        onCommandEvent: ProjectCommandEventSink? = nil
    ) {
        self.policy = policy
        self.runner = runner
        self.requestApproval = requestApproval
        self.onEvent = onEvent
        self.observesWorkspaceEffects = observesWorkspaceEffects
        self.onCommandEvent = onCommandEvent
    }

    /// Normalize only equivalent structured spellings, never arbitrary argv.
    /// The same projection is used by frozen command checks and replay policy.
    static func normalizedArguments(_ input: [String: JSONValue]) throws -> [String: JSONValue] {
        guard let kind = input["kind"]?.asString(), kind == "swift" || kind == "xcodebuild" else {
            return input
        }
        var arguments = input
        if let raw = input["arguments"] {
            guard let values = raw.asStringArray() else {
                throw AgentRuntime.ToolError.invalidArguments(validCallHint(kind: kind, path: input["path"]?.asString(),
                    reason: "arguments must be an array of strings"))
            }
            if !values.isEmpty {
                guard values.count == 1, ["build", "test"].contains(values[0]),
                      input["action"] == nil || input["action"]?.asString() == values[0] else {
                    throw AgentRuntime.ToolError.invalidArguments(validCallHint(kind: kind, path: input["path"]?.asString(),
                        reason: "arguments accepts only [\"build\"] or [\"test\"] matching action"))
                }
                arguments["action"] = .string(values[0])
            }
            arguments.removeValue(forKey: "arguments")
        }
        if arguments["action"] == nil,
           kind == "xcodebuild" || input["path"]?.asString()?.split(separator: "/").last == "Package.swift" {
            arguments["action"] = .string("build")
        }
        return arguments
    }

    static func schemaError(_ error: AgentRuntime.ToolError, arguments: [String: JSONValue]) -> AgentRuntime.ToolError {
        guard let kind = arguments["kind"]?.asString(), kind == "swift" || kind == "xcodebuild" else { return error }
        let reason: String
        switch error {
        case .invalidArguments(let message): reason = message
        case .missingArguments(let names): reason = "missing " + names.sorted().joined(separator: ", ")
        default: return error
        }
        return .invalidArguments(validCallHint(kind: kind, path: arguments["path"]?.asString(), reason: reason))
    }

    static func validCallHint(kind: String, path: String?, reason: String) -> String {
        let example: [String: String]
        if kind == "xcodebuild" {
            let project = path.flatMap { $0.hasSuffix(".xcodeproj") || $0.hasSuffix(".xcworkspace") ? $0 : nil }
            example = ["kind": kind, "path": project ?? "<project>.xcodeproj", "container": project?.hasSuffix(".xcworkspace") == true ? "workspace" : "project", "scheme": "<scheme>", "action": "build"]
        } else {
            let manifest = path.flatMap { $0.split(separator: "/").last == "Package.swift" ? $0 : nil }
            example = ["kind": "swift", "path": manifest ?? "<folder>/Package.swift", "action": "build"]
        }
        let data = try! JSONSerialization.data(withJSONObject: example, options: [.sortedKeys, .withoutEscapingSlashes])
        return "Error: \(reason). Use \(String(decoding: data, as: UTF8.self))."
    }

    static var toolSpecs: [ToolSpec] {
        [
            AgentToolbox.spec(
                name: toolName,
                description: "Run one approved project-local .sh/.command script, one workspace regular executable, one allowlisted host toolchain binary, build/test/archive an Xcode project, or build/test a Swift package. For Swift use {\"kind\":\"swift\",\"path\":\"<folder>/Package.swift\",\"action\":\"build\"}; action defaults to build only for a Package.swift path. Xcode requires a .xcodeproj/.xcworkspace path, container=project/workspace, and scheme. Arguments are passed byte-for-byte as separate argv; LLMmini does not accept a shell command string or expand ; $() spaces or wildcards. Toolchain commands can execute project-defined code and start child processes. Inline evaluator modes and arbitrary SwiftPM argv are unavailable. Scripts start in the project root; $0 names the verified /dev/fd descriptor. LLMINI_SCRIPT_PATH contains the original workspace-relative script path; use it from the initial project root to locate script-relative files.",
                properties: [
                    "kind": [
                        "type": "string",
                        "description": "script, workspace_executable, toolchain, xcodebuild, or swift",
                        "enum": WorkspaceCommandKind.allCases.map(\.rawValue),
                    ],
                    "path": ["type": "string", "description": "Workspace-relative script, executable, .xcodeproj, .xcworkspace, or Package.swift path"],
                    "tool": [
                        "type": "string",
                        "description": "Allowlisted host binary (toolchain only)",
                        "enum": ToolchainTool.allCases.map(\.rawValue),
                    ],
                    "arguments": [
                        "type": "array",
                        "items": ["type": "string"],
                        "description": "Array of string arguments for script, workspace_executable, and toolchain. Values are passed as distinct argv; LLMmini does not expand them. Swift/Xcode accept omission, [], or exactly [\"build\"]/[\"test\"] as the action; an explicit action must agree. No other flags; put a Swift test selector in filter, never --filter in arguments.",
                    ],
                    "container": ["type": "string", "description": "project or workspace (xcodebuild only)"],
                    "scheme": ["type": "string", "description": "Xcode scheme"],
                    "action": ["type": "string", "enum": ["build", "test", "archive"], "description": "Swift: build/test; Xcode: build/test/archive. Defaults to build for a Package.swift path or Xcode."],
                    "filter": [
                        "type": "string",
                        "description": "Optional Swift Testing/XCTest filter (Swift package test only); passed as one literal --filter argv value",
                    ],
                    "configuration": ["type": "string", "description": "Debug/Release for Xcode; debug/release for Swift packages"],
                    "destination": ["type": "string", "description": "macOS destination; defaults to platform=macOS,arch=arm64"],
                ],
                required: ["kind"]
            ),
        ]
    }

    func dispatch(arguments: [String: JSONValue]) async throws -> String {
        try await typedDispatch(arguments: arguments).payload
    }

    func typedDispatch(
        arguments inputArguments: [String: JSONValue],
        taskID: UUID? = nil
    ) async throws -> AgentRuntime.ToolOutcome {
        let arguments: [String: JSONValue]
        do { arguments = try Self.normalizedArguments(inputArguments) }
        catch let error as AgentRuntime.ToolError {
            if case .invalidArguments(let message) = error {
                return await finish(.failed(message, error: error))
            }
            throw error
        }
        guard let kindRaw = arguments["kind"]?.asString(),
              let kind = WorkspaceCommandKind(rawValue: kindRaw)
        else {
            return await finish(
                .failed(
                    "Error: a supported kind is required",
                    error: .invalidArguments("kind")
                )
            )
        }
        let scriptArguments: [String]
        if let rawArguments = arguments["arguments"] {
            guard let values = rawArguments.asStringArray() else {
                return await finish(.failed("Error: arguments must be an array of strings", error: .invalidArguments("Error: arguments must be an array of strings")))
            }
            scriptArguments = values
        } else {
            scriptArguments = []
        }
        var path = arguments["path"]?.asString()
        let tool = arguments["tool"]?.asString().flatMap(ToolchainTool.init)
        let container = arguments["container"]?.asString().flatMap(XcodeBuildContainerKind.init)
        let action = arguments["action"]?.asString().flatMap(XcodeBuildAction.init)
        let scheme = arguments["scheme"]?.asString()
        let configuration = arguments["configuration"]?.asString()
        let destination = arguments["destination"]?.asString()
        let testFilter = arguments["filter"]?.asString()
        switch kind {
        case .script, .workspaceExecutable:
            let allowedKeys: Set<String> = ["kind", "path", "arguments"]
            guard Set(arguments.keys).isSubset(of: allowedKeys) else {
                return await finish(
                    .failed((kind == .workspaceExecutable
                        ? "Error: workspace executables do not accept container, scheme, action, configuration, destination, or tool"
                        : "Error: script commands accept only kind, path, and arguments")
                        + ". Remove: \(Set(arguments.keys).subtracting(allowedKeys).sorted().joined(separator: ", "))."
                        + " Send exactly {\"kind\": \"\(kind.rawValue)\", \"path\": \"<workspace-relative file>\", \"arguments\": []}; the file runs from the project root.",
                        error: .invalidArguments("invalid project command")),
                    summary: kind == .script ? "project script" : "workspace executable"
                )
            }
            guard path != nil else {
                return await finish(.failed("Error: path is required for \(kind.rawValue)", error: .invalidArguments("Error: path is required for \(kind.rawValue)")))
            }
            // The helper runs only .sh and .command files. A1 sent "ls -la build"
            // and "pwd" as script paths and got an opaque exit 70 three times.
            if kind == .script, let scriptPath = path,
               !(scriptPath.hasSuffix(".sh") || scriptPath.hasSuffix(".command")) {
                return await finish(
                    .failed("Error: a script command runs one .sh or .command file from the workspace, for example {\"kind\": \"script\", \"path\": \"build.sh\"}. \"\(scriptPath)\" is not such a file. LLMmini does not run shell command strings: inspect files with list_files or read_file, or write the commands into a .sh file and run that file.", error: .invalidArguments("invalid project command")),
                    summary: "project script"
                )
            }
        case .toolchain:
            let allowedKeys: Set<String> = ["kind", "tool", "arguments"]
            guard Set(arguments.keys).isSubset(of: allowedKeys) else {
                return await finish(
                    .failed("Error: toolchain commands accept only kind, tool, and arguments. Remove: \(Set(arguments.keys).subtracting(allowedKeys).sorted().joined(separator: ", ")). They run from the project root, so put file paths in arguments, for example {\"kind\": \"toolchain\", \"tool\": \"python3\", \"arguments\": [\"Folder/script.py\"]}.", error: .invalidArguments("invalid project command")),
                    summary: "toolchain command"
                )
            }
            guard let tool else {
                return await finish(
                    .failed("Error: toolchain tool must be python3, make, ruby, node, cargo, or go", error: .invalidArguments("invalid project command")),
                    summary: "toolchain command"
                )
            }
            do {
                try ToolchainCommandPolicy.validate(tool: tool, arguments: scriptArguments)
            } catch {
                return await finish(
                    .failed("Error: \(error.localizedDescription)", error: .invalidArguments("invalid project command")),
                    summary: "toolchain \(tool.rawValue)"
                )
            }
        case .swift:
            let allowedKeys: Set<String> = [
                "kind", "path", "action", "configuration", "filter",
            ]
            guard Set(arguments.keys).isSubset(of: allowedKeys) else {
                return await finish(
                    .failed(Self.validCallHint(kind: kind.rawValue, path: path,
                        reason: "Swift package commands do not accept arguments, flags, container, scheme, or destination"),
                        error: .invalidArguments("invalid project command")), summary: "swift package command")
            }
            if path == nil {
                path = SwiftPackageManifestPath.manifest(forFolder: "", policy: policy)
                    ?? SwiftPackageManifestPath.onlyManifest(policy: policy)
            }
            if let requested = path, requested.split(separator: "/").last != "Package.swift",
               let manifest = SwiftPackageManifestPath.manifest(forFolder: requested, policy: policy) {
                path = manifest
            }
            guard let path else {
                return await finish(
                    .failed(Self.validCallHint(kind: kind.rawValue, path: path, reason: "Swift package path is required"), error: .invalidArguments("invalid project command")),
                    summary: "swift package command"
                )
            }
            guard path.split(separator: "/").last == "Package.swift" else {
                return await finish(
                    .failed(Self.validCallHint(kind: kind.rawValue, path: path, reason: "Swift package path must name Package.swift"), error: .invalidArguments("invalid project command")),
                    summary: "swift package command"
                )
            }
            guard action == .build || action == .test else {
                return await finish(
                    .failed(Self.validCallHint(kind: kind.rawValue, path: path, reason: "Swift package action must be build or test"), error: .invalidArguments("invalid project command")),
                    summary: "swift package command"
                )
            }
            do {
                try SwiftPackageCommandPolicy.validate(
                    kind: kind,
                    action: action,
                    testFilter: testFilter
                )
            } catch {
                return await finish(
                    .failed(
                        "Error: \(error.localizedDescription)",
                        error: .policyRejected(error.localizedDescription)
                    ),
                    summary: "swift package command"
                )
            }
            guard configuration == nil || configuration == "debug" || configuration == "release" else {
                return await finish(
                    .failed("Error: Swift package configuration must be debug or release", error: .invalidArguments("invalid project command")),
                    summary: "swift package command"
                )
            }
            do {
                _ = try policy.readFile(at: path, maximumBytes: 1)
            } catch {
                return await finish(
                    .failed("Error: Swift package path must be a descriptor-validated regular Package.swift file: \(error.localizedDescription)", error: .invalidArguments("invalid project command")),
                    summary: "swift package command"
                )
            }
        case .xcodebuild:
            let allowedKeys: Set<String> = [
                "kind", "path", "container", "scheme", "action",
                "configuration", "destination",
            ]
            guard Set(arguments.keys).isSubset(of: allowedKeys) else {
                return await finish(
                    .failed(Self.validCallHint(kind: kind.rawValue, path: path, reason: "xcodebuild accepts only its structured fields"), error: .invalidArguments("invalid project command")),
                    summary: "xcodebuild command"
                )
            }
            guard path != nil else {
                return await finish(
                    .failed(Self.validCallHint(kind: kind.rawValue, path: path, reason: "Xcode project/workspace path is required"), error: .invalidArguments("invalid project command")),
                    summary: "xcodebuild command"
                )
            }
            guard let path, let container, let scheme, !scheme.isEmpty,
                  path.hasSuffix(container == .project ? ".xcodeproj" : ".xcworkspace"), action != nil else {
                return await finish(.failed(Self.validCallHint(kind: kind.rawValue, path: path,
                    reason: "Xcode requires a project/workspace path, matching container, scheme and build/test/archive action"),
                    error: .invalidArguments("invalid project command")), summary: "xcodebuild command")
            }
            guard testFilter == nil else {
                return await finish(
                    .failed(
                        "Error: filter is available only for Swift package tests",
                        error: .invalidArguments("invalid project command")
                    ),
                    summary: "xcodebuild command"
                )
            }
        }
        let resolvedPath = path ?? ""
        let executableSeal: WorkspaceExecutableSeal?
        if kind == .workspaceExecutable {
            do {
                executableSeal = try policy.sealExecutable(at: resolvedPath)
            } catch {
                return await finish(
                    .failed("Error: workspace executable must be a descriptor-validated owner-executable regular file: \(error.localizedDescription). Symlinked paths such as .build/release are refused; use the path a successful Swift build reports, or the folder printed by \(SwiftPMProductLocator.buildFolderCommand) for a manual build.", error: .invalidArguments("invalid project command")),
                    summary: "workspace executable"
                )
            }
        } else {
            executableSeal = nil
        }
        let summary: String
        switch kind {
        case .script:
            summary = "script \(resolvedPath)"
        case .workspaceExecutable:
            summary = "executable \(resolvedPath)"
        case .toolchain:
            summary = "toolchain \(tool?.rawValue ?? "missing tool")"
        case .xcodebuild:
            summary = "xcodebuild \(action?.rawValue ?? "build") · \(scheme ?? "missing scheme")"
        case .swift:
            summary = "swift \(action?.rawValue ?? "missing action") · \(resolvedPath)"
                + (testFilter.map { " · filter \($0)" } ?? "")
        }
        let normalizedAction = action ?? (kind == .xcodebuild ? .build : nil)
        let risk = WorkspaceCommandPolicy.classify(kind: kind, action: normalizedAction)
        let renderedArguments = ApprovalTextSanitizer.escaped(ApprovalDetailReader.commandLine(scriptArguments))
        let toolchainCommand = tool.map {
            ApprovalTextSanitizer.escaped(ApprovalDetailReader.commandLine([$0.rawValue] + scriptArguments))
        }
        let toolchainArgv = tool.map { tool in
            ([tool.rawValue] + scriptArguments).enumerated().map { index, value in
                "  [\(index)] \(ApprovalTextSanitizer.escaped(value))"
            }.joined(separator: "\n")
        }
        let approved = await requestApproval(
            approvalTitle(kind: kind, action: normalizedAction),
            "Workspace: \(ApprovalTextSanitizer.escaped(policy.workspaceRoot.path))\n"
                + "Operation: \(ApprovalTextSanitizer.escaped(summary))\n"
                + (toolchainCommand.map { "Command: \($0)\n" } ?? "")
                + (toolchainArgv.map { "Command argv:\n\($0)\n" } ?? "")
                + (kind != .toolchain && !renderedArguments.isEmpty
                    ? "Arguments: \(renderedArguments)\n"
                    : "")
                + (testFilter.map {
                    "Swift test filter argv: --filter \(ApprovalTextSanitizer.escaped($0))\n"
                } ?? "")
                + "Risk: \(risk.approvalDescription)\n"
                + "The command runs in LLMmini's bundled helper as this Mac user. There is no App Sandbox confinement; a launched program can read or modify files accessible to this Mac user. LLMmini directs supported Swift and Xcode build outputs to .llmini-build, but launched code is not confined to that directory. This approval applies to this command only."
        )
        if Task.isCancelled {
            return await finish(
                .cancelled("Project command was cancelled before launch"),
                summary: summary
            )
        }
        guard approved else {
            return await finish(
                .declined("The user declined the project command"),
                summary: summary
            )
        }

        let managedBuildDirectoryPath: String
        if kind == .swift {
            let directory = resolvedPath
                .split(separator: "/")
                .dropLast()
                .joined(separator: "/")
            managedBuildDirectoryPath = SwiftPMProductLocator.managedBuildDirectory(in: directory)
        } else {
            managedBuildDirectoryPath = ".llmini-build"
        }
        if observesWorkspaceEffects {
            do {
                // The helper owns this exact scratch root. Create it before
                // the baseline so its first directory entry cannot look like
                // an escaped command mutation in an otherwise fresh package.
                try policy.ensureDirectory(at: managedBuildDirectoryPath)
            } catch {
                return await finish(
                    .failed(
                        "Error: could not prepare managed build storage: \(error.localizedDescription)",
                        error: .providerFailure(
                            "managed build storage is unavailable"
                        )
                    ),
                    summary: summary
                )
            }
        }
        let diagnosticCommand = AgentRuntime.ToolCall(name: Self.toolName, arguments: [
            "task": .string(taskID?.uuidString ?? ""),
            "kind": .string(kind.rawValue), "path": .string(resolvedPath),
            "tool": .string(tool?.rawValue ?? ""), "arguments": .array(scriptArguments.map { .string($0) }),
            "container": .string(container?.rawValue ?? ""), "scheme": .string(scheme ?? ""),
            "action": .string(normalizedAction?.rawValue ?? ""),
            "configuration": .string(configuration ?? (kind == .swift ? "debug" : "Debug")),
            "destination": .string(destination ?? "platform=macOS,arch=arm64"),
            "filter": .string(testFilter ?? ""),
        ]).reliabilitySignature
        let workspaceBeforeProcess = commandWorkspaceObservation(
            excludingManagedBuildPath: managedBuildDirectoryPath
        )
        if let reason = workspaceBeforeProcess?.failureReason {
            return await finish(
                AgentRuntime.ToolOutcome(
                    kind: .failed,
                    payload: "Error: project workspace could not be verified before launch: \(reason)",
                    error: .providerFailure(
                        "project workspace is unverifiable before launch"
                    ),
                    processMayHaveStarted: false
                ),
                summary: summary
            )
        }
        do {
            let result = try await runner.runDetailed(
                rootURL: policy.workspaceRoot, expectedWorkspace: policy
            ) { root in
                WorkspaceCommandRequest(
                    workspacePath: root.url.path,
                    workspaceIdentity: GitDirectoryIdentity(
                        device: root.device,
                        inode: root.inode,
                        birthSeconds: root.birthSeconds,
                        birthNanoseconds: root.birthNanoseconds
                    ),
                    kind: kind,
                    relativePath: kind == .toolchain ? nil : resolvedPath,
                    scriptArguments: scriptArguments,
                    containerKind: container,
                    scheme: scheme,
                    action: normalizedAction,
                    configuration: configuration,
                    destination: destination,
                    testFilter: testFilter,
                    executableSeal: executableSeal,
                    toolchainTool: tool
                )
            }
            let workspaceAfterProcess = commandWorkspaceObservation(
                excludingManagedBuildPath: managedBuildDirectoryPath
            )
            let workspaceEffect = AgentRuntime.ProjectWorkspaceEffect.comparing(
                workspaceBeforeProcess,
                workspaceAfterProcess
            )
            let counts: ProjectTestSummary?
            let countSource: ProjectCommandFeedback.TestCountSource?
            if kind == .swift, normalizedAction == .test {
                counts = result.structuredTestSummary
                countSource = counts == nil ? nil : .swiftPMStructuredArtifacts
            } else if normalizedAction == .test {
                counts = ProjectTestSummaryParser.parse(result.transcript)
                countSource = counts == nil ? nil : .legacyTranscript
            } else {
                counts = nil
                countSource = nil
            }
            let effectiveConfiguration: String?
            switch kind {
            case .swift:
                effectiveConfiguration = configuration ?? "debug"
            case .xcodebuild:
                effectiveConfiguration = configuration ?? "Debug"
            case .script, .workspaceExecutable, .toolchain:
                effectiveConfiguration = nil
            }
            let receipt = AgentRuntime.ProjectCommandReceipt(
                commandKind: kind.rawValue,
                action: normalizedAction?.rawValue,
                packageManifestPath: kind == .swift ? resolvedPath : nil,
                testFilter: testFilter,
                configuration: effectiveConfiguration,
                processExitStatus: result.exitStatus,
                terminationSignal: result.terminationSignal,
                executedTests: counts?.executed,
                passedTests: counts?.passed,
                workspaceEffect: workspaceEffect,
                workspaceObservation: result.succeeded && (normalizedAction == .build || normalizedAction == .test)
                    ? WorkspaceDigestObserver.capture(policy: policy) : nil
            )
            guard receipt.verificationSucceeded else {
                let primaryDiagnostic: String
                if !receipt.processSucceeded {
                    let status = result.exitStatus.map { "exit status \($0)" }
                        ?? result.terminationSignal.map { "signal \($0)" }
                        ?? "unknown termination"
                    primaryDiagnostic = result.transcript + "\n\nProcess result: \(status)"
                } else if normalizedAction == .test {
                    primaryDiagnostic = result.transcript
                        + "\n\nTest result is unverified: no unambiguous non-zero aggregate was reported."
                } else {
                    primaryDiagnostic = result.transcript
                }
                return await finish(
                    AgentRuntime.ToolOutcome(
                        kind: .failed,
                        payload: appendingWorkspaceScopeFailure(
                            to: ProjectCommandDiagnosticHints.compactingManifestInvocation(primaryDiagnostic)
                                + ProjectCommandDiagnosticHints.availability(in: result.transcript)
                                + ProjectCommandDiagnosticHints.swiftCompiler(in: result.transcript)
                                + ProjectCommandDiagnosticHints.manifest(in: result.transcript)
                                + ProjectCommandDiagnosticHints.layout(
                                    in: result.transcript,
                                    manifestPath: kind == .swift ? resolvedPath : nil,
                                    policy: policy
                                )
                                + ProjectCommandDiagnosticHints.misplacedTests(
                                    manifestPath: kind == .swift ? resolvedPath : nil,
                                    policy: policy
                                )
                                + ProjectCommandDiagnosticHints.suggestedManifest(
                                    in: result.transcript,
                                    manifestPath: kind == .swift ? resolvedPath : nil,
                                    policy: policy
                                )
                                + (kind == .script ? ScriptStepFailureHints.scriptPathHint(
                                    in: result.transcript,
                                    scriptPath: resolvedPath,
                                    policy: policy
                                ) : ""),
                            effect: workspaceEffect,
                            afterObservation: workspaceAfterProcess
                        ),
                        error: .providerFailure("project command verification failed"),
                        projectCommandReceipt: receipt,
                        processMayHaveStarted: true,
                        projectWorkspaceEffect: workspaceEffect
                    ),
                    summary: summary,
                    testCountSource: countSource,
                    diagnosticCommand: diagnosticCommand
                )
            }
            if observesWorkspaceEffects, workspaceEffect != .unchanged {
                let verifiedPrefix: String
                if normalizedAction == .test,
                   let executed = receipt.executedTests,
                   let passed = receipt.passedTests {
                    verifiedPrefix = "Tests \(passed)/\(executed) passed"
                } else {
                    verifiedPrefix = "Project command passed"
                }
                return await finish(
                    AgentRuntime.ToolOutcome(
                        kind: .failed,
                        payload: appendingWorkspaceScopeFailure(
                            to: result.transcript,
                            effect: workspaceEffect,
                            afterObservation: workspaceAfterProcess,
                            verifiedPrefix: verifiedPrefix
                        ),
                        error: .providerFailure(
                            "project command changed or obscured the exact workspace scope"
                        ),
                        projectCommandReceipt: receipt,
                        processMayHaveStarted: true,
                        projectWorkspaceEffect: workspaceEffect
                    ),
                    summary: summary,
                    testCountSource: countSource,
                    diagnosticCommand: diagnosticCommand
                )
            }
            return await finish(
                AgentRuntime.ToolOutcome(
                    kind: .succeeded,
                    payload: result.transcript + (kind == .swift
                        ? SwiftBuildProductHints.summary(
                            managedBuildDirectoryPath: managedBuildDirectoryPath,
                            configuration: effectiveConfiguration ?? "debug",
                            transcript: result.transcript,
                            policy: policy
                        ) : kind == .script
                        ? ScriptStepFailureHints.note(in: result.transcript, policy: policy) : ""),
                    error: nil,
                    projectCommandReceipt: receipt,
                    processMayHaveStarted: true,
                    projectWorkspaceEffect: workspaceEffect
                ),
                summary: summary,
                testCountSource: countSource,
                diagnosticCommand: diagnosticCommand
            )
        } catch let error as GitChildControl.CleanupFailure {
            await buildFailureHistory.reset(command: diagnosticCommand)
            return await finish(error.outcome, summary: summary)
        } catch is CancellationError {
            await buildFailureHistory.reset(command: diagnosticCommand)
            // The runner reports cancellation only after reaping the process
            // tree. Observe from a fresh task: the caller remains cancelled,
            // and descriptor enumeration intentionally checks that flag.
            let workspaceAfterProcess = await Task.detached(priority: .utility) {
                self.commandWorkspaceObservation(
                    excludingManagedBuildPath: managedBuildDirectoryPath
                )
            }.value
            let workspaceEffect = AgentRuntime.ProjectWorkspaceEffect.comparing(
                workspaceBeforeProcess,
                workspaceAfterProcess
            )
            return await finish(
                AgentRuntime.ToolOutcome(
                    kind: .cancelled,
                    payload: appendingWorkspaceScopeFailure(
                        to: "Project command was cancelled after launch",
                        effect: workspaceEffect,
                        afterObservation: workspaceAfterProcess
                    ),
                    error: .cancelled,
                    processMayHaveStarted: true,
                    projectWorkspaceEffect: workspaceEffect
                ),
                summary: summary
            )
        } catch let error as WorkspaceCommandError {
            await buildFailureHistory.reset(command: diagnosticCommand)
            let workspaceAfterProcess = commandWorkspaceObservation(
                excludingManagedBuildPath: managedBuildDirectoryPath
            )
            let workspaceEffect = AgentRuntime.ProjectWorkspaceEffect.comparing(
                workspaceBeforeProcess,
                workspaceAfterProcess
            )
            switch error {
            case .timedOut:
                return await finish(
                    AgentRuntime.ToolOutcome(
                        kind: .timedOut,
                        payload: appendingWorkspaceScopeFailure(
                            to: "Error: \(error.localizedDescription)",
                            effect: workspaceEffect,
                            afterObservation: workspaceAfterProcess
                        ),
                        error: .timedOut(WorkspaceCommandRunner.timeoutSeconds),
                        processMayHaveStarted: true,
                        projectWorkspaceEffect: workspaceEffect
                    ),
                    summary: summary
                )
            default:
                return await finish(
                    AgentRuntime.ToolOutcome(
                        kind: .failed,
                        payload: appendingWorkspaceScopeFailure(
                            to: "Error: \(error.localizedDescription)",
                            effect: workspaceEffect,
                            afterObservation: workspaceAfterProcess
                        ),
                        error: .providerFailure(error.localizedDescription),
                        processMayHaveStarted: true,
                        projectWorkspaceEffect: workspaceEffect
                    ),
                    summary: summary
                )
            }
        } catch {
            await buildFailureHistory.reset(command: diagnosticCommand)
            let workspaceAfterProcess = commandWorkspaceObservation(
                excludingManagedBuildPath: managedBuildDirectoryPath
            )
            let workspaceEffect = AgentRuntime.ProjectWorkspaceEffect.comparing(
                workspaceBeforeProcess,
                workspaceAfterProcess
            )
            return await finish(
                AgentRuntime.ToolOutcome(
                    kind: .failed,
                    payload: appendingWorkspaceScopeFailure(
                        to: "Error: \(error.localizedDescription)",
                        effect: workspaceEffect,
                        afterObservation: workspaceAfterProcess
                    ),
                    error: .providerFailure(error.localizedDescription),
                    processMayHaveStarted: true,
                    projectWorkspaceEffect: workspaceEffect
                ),
                summary: summary
            )
        }
    }

    private func appendingWorkspaceScopeFailure(
        to primaryDiagnostic: String,
        effect: AgentRuntime.ProjectWorkspaceEffect?,
        afterObservation: AgentRuntime.WorkspaceVerificationObservation?,
        verifiedPrefix: String? = nil
    ) -> String {
        guard let failure = workspaceScopeFailure(
            effect: effect,
            afterObservation: afterObservation
        ) else { return primaryDiagnostic }
        let scopeDiagnostic: String
        if let verifiedPrefix {
            scopeDiagnostic = "\(verifiedPrefix), but \(failure)."
        } else {
            scopeDiagnostic = "Contract violation after launch: \(failure)."
        }
        let terminalDiagnostic = scopeDiagnostic
            + " The current task can no longer be completed."
        guard !primaryDiagnostic.isEmpty else { return terminalDiagnostic }
        return primaryDiagnostic + "\n\n" + terminalDiagnostic
    }

    private func workspaceScopeFailure(
        effect: AgentRuntime.ProjectWorkspaceEffect?,
        afterObservation: AgentRuntime.WorkspaceVerificationObservation?
    ) -> String? {
        guard observesWorkspaceEffects else { return nil }
        switch effect {
        case .changed:
            return "the exact workspace scope changed"
        case .unverifiable:
            return "the exact workspace scope could not be verified: "
                + (afterObservation?.failureReason
                    ?? "the post-command observation was incomplete")
        case .unchanged, nil:
            return nil
        }
    }

    func finish(
        _ outcome: AgentRuntime.ToolOutcome,
        summary: String = "project command",
        testCountSource: ProjectCommandFeedback.TestCountSource? = nil,
        diagnosticCommand: String? = nil
    ) async -> AgentRuntime.ToolOutcome {
        let hint = outcome.kind.isSuccess
            ? nil : CommandFailureHints.missingPathHint(in: outcome.payload, policy: policy)
        let rawLog = ProjectCommandFeedback.boundedRawLog(
            hint.map { outcome.payload + "\n\n" + $0 } ?? outcome.payload,
            maximumBytes: AgentToolbox.maxToolOutputBytes
        )
        let feedback = ProjectCommandFeedback(
            outcome: outcome,
            testCountSource: testCountSource
        )
        let modelLog: String
        if let diagnosticCommand,
           ["build", "test", "archive"].contains(outcome.projectCommandReceipt?.action ?? "") {
            modelLog = await buildFailureHistory.observation(
                log: hint.map { outcome.payload + "\n\n" + $0 } ?? outcome.payload,
                command: diagnosticCommand,
                succeeded: outcome.projectCommandReceipt?.verificationSucceeded == true,
                policy: policy
            )
        } else {
            modelLog = rawLog
        }
        let finished = AgentRuntime.ToolOutcome(
            kind: outcome.kind,
            payload: feedback.modelObservation(rawLog: modelLog),
            error: outcome.error,
            projectCommandReceipt: outcome.projectCommandReceipt,
            processMayHaveStarted: outcome.processMayHaveStarted,
            projectWorkspaceEffect: outcome.projectWorkspaceEffect
        )
        if let onCommandEvent {
            await onCommandEvent(summary, rawLog, feedback)
        } else {
            await onEvent(Self.toolName, summary, feedback.modelObservation(rawLog: rawLog), finished.kind)
        }
        return finished
    }

    private func commandWorkspaceObservation(
        excludingManagedBuildPath managedBuildDirectoryPath: String
    )
        -> AgentRuntime.WorkspaceVerificationObservation? {
        guard observesWorkspaceEffects else { return nil }
        return WorkspaceDigestObserver.capture(
            policy: policy,
            excludedDirectoryNames: [],
            excludedRelativePaths: [managedBuildDirectoryPath],
            includeFileContents: true
        )
    }

    private func approvalTitle(
        kind: WorkspaceCommandKind,
        action: XcodeBuildAction?
    ) -> String {
        switch kind {
        case .script: return "Run project script?"
        case .workspaceExecutable: return "Run workspace executable?"
        case .toolchain: return "Run project toolchain command?"
        case .xcodebuild: return action == .test ? "Run Xcode tests?" : "Run Xcode build command?"
        case .swift: return action == .test ? "Run Swift package tests?" : "Run Swift package build?"
        }
    }
}

/// Bounded, no-follow discovery for the inspector. Prefer a repository at the
/// selected root; otherwise offer each immediate child, never arbitrary depth.
enum WorkspaceGitRepositories {
    static func discover(policy: WorkspacePathPolicy) throws -> [URL] {
        let root = try WorkspaceRootValidator.validatedDirectory(policy.workspaceRoot)
        guard policy.matchesValidatedRoot(root) else { throw WorkspacePathPolicyError.workspaceIdentityChanged }
        func hasMarker(_ url: URL) throws -> Bool {
            var value = stat()
            let result = url.appendingPathComponent(".git").path.withCString { lstat($0, &value) }
            if result != 0, errno != ENOENT {
                throw WorkspaceRootValidationError.accessFailed(url.path, errno)
            }
            return result == 0
        }
        if try hasMarker(root.url) { return [root.url] }
        let page = try policy.enumerateRecursively(at: nil, maximumEntries: 501, maximumDepth: 0, skipHidden: true)
        guard page.entries.count <= 500 else {
            throw GitAutomationError.unsafeRepository(String(localized: "Too many folders to check. Choose a more specific project folder."))
        }
        return try page.entries.filter { $0.kind == .directory }.compactMap { entry in
            let candidate = root.url.appendingPathComponent(entry.relativePath)
            _ = try WorkspaceRootValidator.validatedDirectory(candidate)
            return try hasMarker(candidate) ? candidate : nil
        }.sorted { $0.lastPathComponent.localizedStandardCompare($1.lastPathComponent) == .orderedAscending }
    }

    static func initialize(policy: WorkspacePathPolicy, approved: Bool) async throws -> Bool {
        guard approved else { return false }
        guard try discover(policy: policy).isEmpty,
              let runner = TerminalRunner.bundledIfAvailable() else { return false }
        guard let git = TrustedDeveloperTool.git.resolve() else { throw GitAutomationError.unavailable }
        func quote(_ value: String) -> String { "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'" }
        // `git init` writes only inside the project; the shared temporary
        // folder holds the shell snapshot and is not opened to any profile.
        let profile = ProjectTerminalPolicy.profile(root: policy.workspaceRoot, temporaryRoots: [],
            protectsRepositoryData: false)
        let command = "GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 /usr/bin/sandbox-exec -p "
            + quote(profile) + " " + quote(git)
            + " -c init.templateDir= -c core.hooksPath=/dev/null init --initial-branch=main"
        let result = try await runner.run(rootURL: policy.workspaceRoot, expectedWorkspace: policy,
            workingDirectory: nil, command: command, timeoutSeconds: 15, useUserShell: false)
        guard result.succeeded else { throw GitAutomationError.helperFailed(result.transcript) }
        _ = try GitRepositoryPolicy.validate(rootURL: policy.workspaceRoot, expectedWorkspace: policy)
        return true
    }
}
