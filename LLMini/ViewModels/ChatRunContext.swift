import Foundation
import Darwin
import Observation
import MLXLMCommon
import CryptoKit
import SwiftData
import CoreImage
import AppKit

/// The MCP server instructions as a run first gave them to the model: kept
/// with the run so Resume repeats the same text, whatever the servers return
/// when they are launched again. An empty block records that they gave none.
struct MCPRunSystemSnapshot: Codable, Hashable, Sendable {
    let toolNames: [String]
    let instructionBlock: String
    let shortened: Bool
    /// The servers whose first call waits for their skill. Nil in runs
    /// without one and in runs frozen by older builds.
    var skillBindings: [MCPRunSkillBinding]? = nil
}

@MainActor
final class ChatRunContext {
    var runControlBoundary: (@MainActor () throws -> Void)?
    /// The harness's view of this Agent run: fingerprints, the per-pass log, the
    /// loop detectors (AgentHarnessRunMonitor).
    var harness: AgentHarnessRunMonitor?
    /// Stops a pass still generating when the run's time budget runs out.
    var harnessDeadline: Task<Void, Never>?
    /// The files as the last passing build left them (harness spec 5.4).
    var harnessGreenPoint: [String: Data?]?
    var checkpointPlanningTime: (@MainActor () async -> Void)?
    let planningClock = AgentPlanning.ActiveClock()
    let diagnosticLane = AgentPromptCachePassDiagnostics.Lane()
    var pendingDeliverNowReceipt: UUID?
    var acknowledgeRepetitionInstruction: (@MainActor () async throws -> Void)?
    var takeRepetitionInstruction: (@MainActor () async throws -> String?)?
    var generationProgress: (@MainActor () async -> UInt64)?
    var actionRecovery: AgentActionRecoveryAuthority?
    var recordRepetition: (@MainActor (UUID, UInt64, AgentRepetitionReceipt, String) async throws -> Int)?
    var agentMemoryReview: (@MainActor () async -> Void)?
    func takeAgentMemoryReview() -> (@MainActor () async -> Void)? {
        defer { agentMemoryReview = nil }
        return agentMemoryReview
    }

    func releaseFinishedRunCallbacks() {
        // finishRun calls this for every outcome, including errors/Stop before
        // a model pass consumes the RAM-only MCP observation.
        mcpImageObservation = MCPImageObservation()
        runControlBoundary = nil
        checkpointPlanningTime = nil
        acknowledgeRepetitionInstruction = nil
        takeRepetitionInstruction = nil
        generationProgress = nil
        actionRecovery = nil
        recordRepetition = nil
    }

    var frozenAgentSystem: String?
    /// The named blocks of `frozenAgentSystem`, by digest: a full read after a
    /// compaction names the block that changed.
    var frozenAgentSystemBlocks: [AgentStableHead.Block]?
    var reviewedTaskContract: AgentTaskContract?
    let thread: ChatThread
    /// Wall-clock origin for the user-visible `Worked for …` total. Unlike
    /// per-generation metrics, this spans the complete supervised run.
    let startedAt: Date
    var userMessage: StoredMessage?
    var agentAttachments: AgentAttachmentSnapshot?
    var attachmentNoticeShown = false
    var agentPreparedImageURLs: [URL] = []
    var agentPreparedVideoURLs: [URL] = []
    var agentImageData: [Data] = []
    var agentVideoFrameData: [Data] = []
    var computerObservation: ComputerAppResponse?
    /// Increments with every new live observation, so an MLX loop can tell a
    /// page it already placed in its transcript from a fresh one.
    var computerObservationSequence = 0
    /// Last confirmed read is report evidence only after an uncertain action.
    var computerReportObservation: ComputerAppResponse?
    var computerEvidence = ComputerAppEvidenceJournal()
    var computerHistoryPromptBytes = ComputerAppEvidenceJournal.maximumBytes
    var computerPartialReportRequested = false
    let computerProgressMonitor = ComputerAppProgressMonitor()
    /// A launch_app window screenshot for a model that reads images; it joins
    /// only the next model pass.
    var appLaunchObservation: AppWindowImageObservation?
    /// What the last launch_app decided about its window picture, until the
    /// pass that follows has completed and recorded it.
    var appLaunchImageDecision: AppLaunchImageDecision?
    /// The prompt of this run's last native Agent pass, in tokens: the size of
    /// the conversation a launch_app picture would join.
    var lastAgentPromptTokens: Int?
    private var appLaunchScreenRecordingNoticeShown = false
    func markAppLaunchPermissionNoticeShown() { appLaunchScreenRecordingNoticeShown = true }
    func takeAppLaunchScreenRecordingNotice(toolName: String, result: String) -> Bool {
        guard toolName == AppLaunchObservationPolicy.toolName,
              result.contains(AppWindowCapture.permissionMessage),
              !appLaunchScreenRecordingNoticeShown else { return false }
        appLaunchScreenRecordingNoticeShown = true
        return true
    }
    var mcpProvider: MCPToolProvider?
    var mcpImageObservation = MCPImageObservation()
    var computerBackend: ComputerAppBackend?
    var scheduledComputerAuthorization: ScheduledComputerRunAuthorization?
    var computerSetupDiagnostic: ComputerAppOwnerDiagnostic?
    var assistantMessage: StoredMessage?
    var currentMessage: StoredMessage?
    var assistantOutputBytes = 0
    var stoppedAgentPassCapture: AgentStoppedPassCapture?
    var stoppedAgentPassDisplayText: String?
    var streamCheckpoint = StreamPersistenceCheckpoint()
    var streamPersistenceFailure: AgentPersistenceIntegrityError?
    var streamCheckpointTask: Task<Void, Never>?
    var mutationOwner: ChatThreadReference?
    /// An unfinished thinking marker may be removed for display after the
    /// model has already encoded it into its KV prefix. That makes the durable
    /// transcript differ from the cache and requires a safe rehydration.
    var displayTranscriptDivergedFromModelCache = false
    /// The request came from a scheduled task, usually while nobody is at the
    /// Mac, so no follow-up is expected and the model unloads on the ordinary
    /// two-minute idle deadline instead of the Agent follow-up window.
    var startedBySchedule = false
    var runRecord: AgentRunRecord?
    /// Exact in-memory descriptor captured when the Agent task starts. It lets
    /// the same supervised run reload its model after an unintended unload
    /// without asking the user or reconstructing model identity from UI state.
    var agentModel: DiscoveredModel?
    /// Automatic compaction, manual Compact & Continue, and relaunch resume all
    /// rebuild from the same persisted AgentContextState when this is set.
    var requiresCanonicalRecovery = false
    /// Immutable origin identity. A fresh Build-165 Agent now seeds durable
    /// pending state before its operation starts, so `runtimeState != nil` and
    /// canonical in-run compaction can no longer be used as aliases for Resume.
    let resumesPersistedRun: Bool
    /// Ephemeral authority to complete exactly one legacy nil-manifest TOFU
    /// migration after its durable pending fence has been written. A relaunch
    /// sees only pending and therefore refuses instead of repeating discovery.
    var migratesLegacyToolCapabilityManifest = false
    var forceCompactionBeforeInference = false
    var forcedCompactionReason: AgentRuntime.TraceStopReason?
    var canonicalRecoveryBackoffLevel = 0
    var compactionLoopGuard = AgentCompactionLoopGuard()
    /// Exact immutable GGUF input determines only the automatic output reserve.
    /// The current pass persists this measured budget with its durable state.
    var ggufAgentBudget: AgentContextBudget?
    var nativeMemoryAdaptation: AgentRuntime.NativeMemoryAdaptation?

    init(
        thread: ChatThread,
        resumesPersistedRun: Bool = false,
        startedAt: Date = .now
    ) {
        self.thread = thread
        self.resumesPersistedRun = resumesPersistedRun
        self.startedAt = startedAt
    }
}

/// Privacy requests are made by the main application at explicit selection or
/// task admission. Path/volume hints choose the request and guidance; only a
/// fresh access probe decides whether work can start.
@MainActor @Observable
final class ProjectProtectedFolderAccess {
    enum Folder: String, CaseIterable, Sendable {
        case desktop = "Desktop", documents = "Documents", downloads = "Downloads"
        case iCloudDrive, fileProvider, networkVolume, removableVolume, fullDiskAccess, other
    }
    struct Volume: Sendable {
        let root: URL
        let isLocal: Bool
        var isInternal: Bool? = nil
        var isRemovable = false
        var isEjectable = false
    }
    struct Location: Equatable, Sendable {
        let kind: Folder
        let requestURL: URL
    }
    struct Presentation {
        let message: String
        let fullDiskAccess: Bool
        var settingsURL: URL {
            URL(string: "x-apple.systempreferences:com.apple.preference.security?" + (fullDiskAccess ? "Privacy_AllFiles" : "Privacy_FilesAndFolders"))!
        }
    }
    struct Denied: LocalizedError {
        let project: URL
        let kind: Folder
        let code: Int32?
        var errorDescription: String? { ProjectProtectedFolderAccess.message(path: project.path, kind: kind) }
    }
    let homeURL: URL
    @ObservationIgnored private let parentProbe: @Sendable (URL) throws -> Void
    @ObservationIgnored private let projectProbe: @Sendable (URL) throws -> Void
    @ObservationIgnored private let volumeInfo: @Sendable (URL) throws -> Volume?
    @ObservationIgnored private weak var deniedThread: ChatThread?
    private var deniedKind: Folder?
    private var deniedPathHash: Int?
    @ObservationIgnored private weak var preparedThread: ChatThread?
    private var preparedPathHash: Int?
    private var requestRevision = UUID()
    @ObservationIgnored private var cancelRequest: (() -> Void)?
    @ObservationIgnored private var workers: [UUID: Task<Void, Never>] = [:]
    private var suspensionCount = 0

    init(homeURL: URL = FileManager.default.homeDirectoryForCurrentUser,
         probe: @escaping @Sendable (URL) throws -> Void = ProjectProtectedFolderAccess.readDirectory,
         projectProbe: @escaping @Sendable (URL) throws -> Void = ProjectProtectedFolderAccess.readProject,
         volumeInfo: @escaping @Sendable (URL) throws -> Volume? = ProjectProtectedFolderAccess.mountedVolume) {
        self.homeURL = homeURL; parentProbe = probe
        self.projectProbe = projectProbe; self.volumeInfo = volumeInfo
    }

    nonisolated static func locations(containing project: URL, home: URL, volume: Volume? = nil) -> [Location] {
        let path = project.standardizedFileURL.pathComponents
        let base = home.standardizedFileURL.pathComponents
        var result: [Location] = []
        func append(_ kind: Folder, _ count: Int) {
            result.append(Location(kind: kind, requestURL: URL(fileURLWithPath: NSString.path(withComponents: Array(path.prefix(count))), isDirectory: true)))
        }
        if path.count > base.count, Array(path.prefix(base.count)) == base {
            let relative = Array(path.dropFirst(base.count))
            if let folder = Folder(rawValue: relative[0]), [.desktop, .documents, .downloads].contains(folder) {
                append(folder, base.count + 1)
            } else if relative.starts(with: ["Library", "Mobile Documents"]) {
                // com~apple~CloudDocs is iCloud Drive; other ubiquity containers
                // still receive a main-process read of their selected root.
                append(.iCloudDrive, min(path.count, base.count + 3))
            } else if relative.starts(with: ["Library", "CloudStorage"]) {
                append(.fileProvider, min(path.count, base.count + 3))
            } else if relative.count >= 2, relative[0] == "Library" {
                let sensitive: Set<String> = ["Mail", "Safari", "Messages", "Accounts", "Calendars", "Reminders", "HomeKit", "IdentityServices", "PersonalizationPortrait", "Suggestions", "Cookies", "Containers", "Group Containers", "Daemon Containers"]
                if sensitive.contains(relative[1]) {
                    let container = ["Containers", "Group Containers", "Daemon Containers"].contains(relative[1])
                    append(.fullDiskAccess, min(path.count, base.count + (container ? 3 : 2)))
                } else if relative.starts(with: ["Library", "Application Support"]), relative.count >= 3 {
                    // App-data protection varies by macOS and application. Do
                    // not refuse an accessible directory based on its name.
                    append(.fullDiskAccess, base.count + 3)
                }
            }
        }
        if let volume {
            if !volume.isLocal { result.append(Location(kind: .networkVolume, requestURL: volume.root)) }
            else if volume.isRemovable || volume.isEjectable || volume.isInternal == false {
                result.append(Location(kind: .removableVolume, requestURL: volume.root))
            }
        }
        return result
    }

    nonisolated static func folder(containing project: URL, home: URL) -> Folder? {
        locations(containing: project, home: home).first?.kind
    }

    func presentation(for thread: ChatThread) -> Presentation? {
        guard deniedThread === thread, !thread.isDeleted, let kind = deniedKind,
              let path = thread.projectPath,
              URL(fileURLWithPath: path).standardizedFileURL.path.hashValue == deniedPathHash else { return nil }
        return Presentation(message: Self.message(path: path, kind: kind), fullDiskAccess: kind == .fullDiskAccess)
    }

    /// Adopt a failed saved bookmark without requesting privacy authorization
    /// during startup. The next explicit selection/Send/Resume probes again.
    func noteRestorationFailure(in thread: ChatThread) {
        cancelPendingRequest()
        guard let path = thread.projectPath else { return }
        recordFailure(project: URL(fileURLWithPath: path), kind: Self.folder(containing: URL(fileURLWithPath: path), home: homeURL) ?? .other, in: thread)
    }

    /// Synchronous compatibility for direct controller callers and injected
    /// tests. UI/queue/Resume preparation performs I/O on a worker and hands
    /// one fresh admission result to Send, rather than repeating it on the UI.
    func request(for project: URL, in thread: ChatThread) throws {
        guard suspensionCount == 0 else { throw CancellationError() }
        if preparedThread === thread, preparedPathHash == project.standardizedFileURL.path.hashValue {
            preparedThread = nil; preparedPathHash = nil
            return
        }
        cancelPendingRequest()
        try apply(Result { try Self.inspect(project: project, home: homeURL, parentProbe: parentProbe,
            projectProbe: projectProbe, volumeInfo: volumeInfo) }, project: project, in: thread)
    }

    private final class ProbeCompletion: @unchecked Sendable {
        private let lock = NSLock()
        private var result: Result<ProjectFolderSelection.Status, Error>?
        private var waiter: CheckedContinuation<ProjectFolderSelection.Status, Error>?
        func wait() async throws -> ProjectFolderSelection.Status {
            try await withCheckedThrowingContinuation { continuation in
                let ready: Result<ProjectFolderSelection.Status, Error>? = lock.withLock {
                    if let result { return result }
                    waiter = continuation
                    return nil
                }
                if let ready { continuation.resume(with: ready) }
            }
        }
        func finish(_ value: Result<ProjectFolderSelection.Status, Error>) {
            let continuation = lock.withLock {
                guard result == nil else { return nil as CheckedContinuation<ProjectFolderSelection.Status, Error>? }
                result = value
                let continuation = waiter; waiter = nil
                return continuation
            }
            continuation?.resume(with: value)
        }
    }

    func requestAsync(for project: URL, in thread: ChatThread, preparesAdmission: Bool = false) async throws {
        guard suspensionCount == 0 else { throw CancellationError() }
        cancelPendingRequest()
        let revision = UUID(); requestRevision = revision
        let home = homeURL, parent = parentProbe, selected = projectProbe, volume = volumeInfo
        let completion = ProbeCompletion()
        let worker = Task.detached(priority: .userInitiated) {
            completion.finish(Result {
                try Self.inspect(project: project, home: home, parentProbe: parent, projectProbe: selected, volumeInfo: volume)
                return ProjectFolderSelection.status(project.path, publishesPresentation: false)
            })
        }
        workers[revision] = worker
        Task { [weak self] in
            await worker.value
            self?.workers[revision] = nil
        }
        cancelRequest = { worker.cancel(); completion.finish(.failure(CancellationError())) }
        defer { if requestRevision == revision { cancelRequest = nil } }
        let result: Result<ProjectFolderSelection.Status, Error>
        do {
            let snapshot = try await withTaskCancellationHandler { try await completion.wait() } onCancel: {
                worker.cancel(); completion.finish(.failure(CancellationError()))
            }
            result = .success(snapshot)
        } catch { result = .failure(error) }
        try Task.checkCancellation()
        guard requestRevision == revision, !thread.isDeleted else { throw CancellationError() }
        do {
            try apply(result.map { _ in () }, project: project, in: thread)
            if case .success(let status) = result { ProjectFolderPresentation.shared.replaceFromAdmission(project.path, status: status) }
        } catch {
            let code = (error as? Denied)?.code ?? Self.denialCode(error)
            let status: ProjectFolderSelection.Status = code == EACCES || code == EPERM
                ? .denied(path: project.path, reason: error.localizedDescription)
                : .unavailable(path: project.path, reason: error.localizedDescription)
            ProjectFolderPresentation.shared.replaceFromAdmission(project.path, status: status)
            throw error
        }
        if preparesAdmission {
            preparedThread = thread; preparedPathHash = project.standardizedFileURL.path.hashValue
        }
    }

    /// Documents has an independent selected source; never changes Agent project
    /// grants, denied-thread state, or prepared command/file admission.
    func requestSourceFolder(_ source: URL) async throws {
        guard suspensionCount == 0 else { throw CancellationError() }
        cancelPendingRequest()
        let revision = UUID(); requestRevision = revision
        let home = homeURL, parent = parentProbe, selected = projectProbe, volume = volumeInfo
        let completion = ProbeCompletion()
        let worker = Task.detached(priority: .userInitiated) {
            completion.finish(Result {
                try Self.inspect(project: source, home: home, parentProbe: parent, projectProbe: selected, volumeInfo: volume)
                return .none
            })
        }
        workers[revision] = worker
        cancelRequest = { worker.cancel(); completion.finish(.failure(CancellationError())) }
        defer { workers[revision] = nil; if requestRevision == revision { cancelRequest = nil } }
        let result: Result<ProjectFolderSelection.Status, Error>
        do {
            let snapshot = try await withTaskCancellationHandler { try await completion.wait() } onCancel: {
                worker.cancel(); completion.finish(.failure(CancellationError()))
            }
            result = .success(snapshot)
        } catch { result = .failure(error) }
        await worker.value
        try Task.checkCancellation()
        guard requestRevision == revision else { throw CancellationError() }
        _ = try result.get()
    }

    func discardPreparedAdmission() {
        preparedThread = nil; preparedPathHash = nil
    }

    func cancelPendingRequest() {
        requestRevision = UUID()
        cancelRequest?(); cancelRequest = nil
        discardPreparedAdmission()
    }

    func suspendRequests() { suspensionCount += 1; cancelPendingRequest() }
    func resumeRequests() { suspensionCount = max(0, suspensionCount - 1) }

    /// Cancellation releases the composer immediately. Store erasure/quit also
    /// joins read-only workers and their helper cleanup before removing data.
    func waitForRequests() async {
        let pending = workers
        for worker in pending.values { await worker.value }
        for revision in pending.keys { workers[revision] = nil }
    }

    private func apply(_ result: Result<Void, Error>, project: URL, in thread: ChatThread) throws {
        deniedThread = nil; deniedKind = nil; deniedPathHash = nil
        preparedThread = nil; preparedPathHash = nil
        do { try result.get() }
        catch let error as Denied {
            recordFailure(project: project, kind: error.kind, in: thread)
            throw error
        }
    }

    nonisolated private static func inspect(project: URL, home: URL,
        parentProbe: @Sendable (URL) throws -> Void, projectProbe: @Sendable (URL) throws -> Void,
        volumeInfo: @Sendable (URL) throws -> Volume?) throws {
        let hints = locations(containing: project, home: home)
        var failureKind = hints.first?.kind ?? .other
        do {
            var requested = Set<String>()
            // A class request can fail because the ancestor has narrower ACLs.
            // The selected-project probe also verifies the actual helper's
            // access, so a usable narrow grant does not require listing it.
            for location in hints where location.kind != .fullDiskAccess {
                try Task.checkCancellation()
                failureKind = location.kind
                if requested.insert(location.requestURL.path).inserted { _ = try? parentProbe(location.requestURL) }
            }
            let volume = try? volumeInfo(project)
            for location in locations(containing: project, home: home, volume: volume) where location.kind != .fullDiskAccess {
                try Task.checkCancellation()
                failureKind = location.kind
                if requested.insert(location.requestURL.path).inserted { _ = try? parentProbe(location.requestURL) }
            }
            failureKind = hints.first?.kind ?? failureKind
            try Task.checkCancellation()
            // FDA/app-data hints only choose denial guidance. An inaccessible
            // enclosing app folder must not reject a readable chosen project.
            try projectProbe(project)
        } catch is CancellationError { throw CancellationError() }
        catch let error as WorkspaceRootValidationError {
            if case .accessFailed(_, let code) = error, [EPERM, EACCES].contains(code) {
                throw Denied(project: project, kind: failureKind, code: code)
            }
            throw error
        } catch {
            let code = denialCode(error)
            throw Denied(project: project, kind: code == nil ? .other : failureKind, code: code)
        }
    }

    private func recordFailure(project: URL, kind: Folder, in thread: ChatThread) {
        deniedThread = thread; deniedKind = kind
        deniedPathHash = project.standardizedFileURL.path.hashValue
    }

    nonisolated static func message(path: String, kind: Folder) -> String {
        if kind == .fullDiskAccess {
            return String(localized: "macOS restricted access to “\(path)”. Allow LLMmini in System Settings › Privacy & Security › Full Disk Access, then try again. Also check the folder’s permissions.")
        }
        return String(localized: "Couldn’t access “\(path)”. Check that the folder or volume is available and that its permissions allow access. Allow LLMmini in System Settings › Privacy & Security › Files and Folders; protected app data may require Full Disk Access.")
    }

    nonisolated static func denialCode(_ error: Error) -> Int32? {
        if case .accessFailed(_, let code) = error as? WorkspaceRootValidationError { return code }
        return WorkspacePrivacyAccess.denialCode(error)
    }

    /// One bounded directory read requests the relevant OS class in the main
    /// app. No directory entry names or file contents are retained/hydrated.
    nonisolated static func readDirectory(_ directoryURL: URL) throws {
        let descriptor = open(directoryURL.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW_ANY)
        guard descriptor >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        guard let directory = fdopendir(descriptor) else {
            let code = errno; Darwin.close(descriptor)
            throw POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO)
        }
        defer { closedir(directory) }
        errno = 0; _ = readdir(directory)
        if errno != 0 { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    }
    nonisolated static func readProject(_ project: URL) throws {
        let root = try WorkspaceRootValidator.validatedDirectory(project)
        try readDirectory(root.url)
        try Task.checkCancellation()
        // Powerbox may admit the main app before the class-wide TCC decision
        // covers its children. Verify the same helper/open/exec path used by
        // commands, with a fixed no-op and no user shell or model involved.
        let helper = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/LLMiniGitSandboxHelper")
        let request = TerminalRequest(workspacePath: root.url.path,
            workspaceIdentity: GitDirectoryIdentity(device: root.device, inode: root.inode,
                birthSeconds: root.birthSeconds, birthNanoseconds: root.birthNanoseconds),
            workingDirectory: nil, terminalCommand: ":")
        let process = Process(), input = Pipe(), output = Pipe()
        process.executableURL = helper; process.currentDirectoryURL = root.url
        process.environment = ["PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C", "TMPDIR": NSTemporaryDirectory()]
        process.standardInput = input; process.standardOutput = output; process.standardError = output
        defer {
            try? input.fileHandleForWriting.close()
            if process.isRunning { Darwin.kill(process.processIdentifier, SIGKILL); process.waitUntilExit() }
            for pipe in [input, output] { try? pipe.fileHandleForReading.close(); try? pipe.fileHandleForWriting.close() }
        }
        try process.run()
        try output.fileHandleForWriting.close()
        try input.fileHandleForWriting.write(contentsOf: JSONEncoder().encode(request))
        try input.fileHandleForWriting.close()
        while process.isRunning {
            try Task.checkCancellation()
            Thread.sleep(forTimeInterval: 0.02)
        }
        process.waitUntilExit()
        guard process.terminationReason == .exit && process.terminationStatus == 0 else {
            let text = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            if WorkspacePrivacyAccess.isDenial(text) { throw WorkspaceRootValidationError.accessFailed(root.url.path, EACCES) }
            throw NSError(domain: "ProjectFolderAccess", code: Int(process.terminationStatus),
                userInfo: [NSLocalizedDescriptionKey: text])
        }
        try Task.checkCancellation()
    }

    /// The cached mount table identifies network mounts without traversing an
    /// unavailable NAS. Local volume metadata distinguishes external media.
    nonisolated static func mountedVolume(_ project: URL) throws -> Volume? {
        var mounts: UnsafeMutablePointer<statfs>?
        let count = getmntinfo_r_np(&mounts, MNT_NOWAIT)
        guard count > 0, let mounts else { return nil }
        defer { free(mounts) }
        let path = project.standardizedFileURL.path
        var selected: (String, Bool)?
        for index in 0..<Int(count) {
            var entry = mounts[index]
            let mount = withUnsafePointer(to: &entry.f_mntonname) {
                $0.withMemoryRebound(to: CChar.self, capacity: Int(MAXPATHLEN)) { String(cString: $0) }
            }
            if path == mount || path.hasPrefix(mount == "/" ? "/" : mount + "/"), mount.count > (selected?.0.count ?? -1) {
                selected = (mount, (entry.f_flags & UInt32(MNT_LOCAL)) != 0)
            }
        }
        guard let (mount, local) = selected else { return nil }
        let root = URL(fileURLWithPath: mount, isDirectory: true)
        if !local { return Volume(root: root, isLocal: false) }
        let values = try root.resourceValues(forKeys: [.volumeIsInternalKey, .volumeIsRemovableKey, .volumeIsEjectableKey])
        return Volume(root: root, isLocal: true, isInternal: values.volumeIsInternal,
            isRemovable: values.volumeIsRemovable == true, isEjectable: values.volumeIsEjectable == true)
    }
}

enum ProjectFolderSelection {
    enum Status: Equatable, Sendable {
        case none
        case available(path: String, isWritable: Bool)
        case unavailable(path: String, reason: String)
        case denied(path: String, reason: String)

        var path: String? {
            if case .available(let path, _) = self { return path }
            return nil
        }

        var permitsAccessRetry: Bool {
            if case .denied = self { return true }
            return false
        }

        var errorMessage: String? {
            if case .unavailable(_, let reason) = self { return reason }
            if case .denied(_, let reason) = self { return reason }
            return nil
        }
    }

    static func status(_ rawPath: String?, validate: (URL) throws -> URL = WorkspaceRootValidator.validatedDirectoryURL,
                       publishesPresentation: Bool = true) -> Status {
        let result = inspect(rawPath, validate: validate)
        if publishesPresentation, let rawPath {
            Task { @MainActor in ProjectFolderPresentation.shared.replaceFromAdmission(rawPath, status: result) }
        }
        return result
    }

    private static func inspect(_ rawPath: String?, validate: (URL) throws -> URL) -> Status {
        guard let rawPath, !rawPath.isEmpty else { return .none }
        // A picker path is filesystem data. Trimming can silently redirect a
        // selected folder whose name ends in whitespace to a different folder.
        let expanded = (rawPath as NSString).expandingTildeInPath
        guard expanded.hasPrefix("/"), !expanded.contains("\0") else {
            return .unavailable(path: rawPath,
                reason: WorkspaceRootValidationError.invalidDirectory(rawPath).localizedDescription)
        }
        do {
            let root = try validate(URL(fileURLWithPath: expanded, isDirectory: true))
            return .available(path: root.path,
                isWritable: FileManager.default.isWritableFile(atPath: root.path))
        } catch {
            if let code = ProjectProtectedFolderAccess.denialCode(error), [EACCES, EPERM].contains(code) {
                return .denied(path: rawPath, reason: error.localizedDescription)
            }
            return .unavailable(path: rawPath, reason: error.localizedDescription)
        }
    }

    static func validatedPath(_ rawPath: String?) -> String? {
        status(rawPath).path
    }

    @MainActor static func presentationStatus(_ rawPath: String?) -> Status {
        ProjectFolderPresentation.shared.status(rawPath)
    }

    @MainActor static func presentationPath(_ rawPath: String?) -> String? {
        presentationStatus(rawPath).path
    }
}

/// Advisory display snapshots never grant workspace access. Every admission
/// still calls the descriptor validator and replaces any old display result.
@MainActor @Observable
final class ProjectFolderPresentation {
    static let shared = ProjectFolderPresentation()
    private struct Entry { let status: ProjectFolderSelection.Status; let root: String }
    private var entries: [String: Entry] = [:]
    @ObservationIgnored private var requests: [String: UUID] = [:]
    @ObservationIgnored private var pending: [String] = []
    @ObservationIgnored private var workers: [UUID: Task<ProjectFolderSelection.Status, Never>] = [:]
    @ObservationIgnored private var observers: [NSObjectProtocol] = []
    @ObservationIgnored private let center: NotificationCenter?
    @ObservationIgnored private let read: @Sendable (String) -> ProjectFolderSelection.Status
    private let maximumEntries = 256
    private let maximumWorkers = 4

    init(observesVolumes: Bool = true, notificationCenter: NotificationCenter? = nil,
         read: @escaping @Sendable (String) -> ProjectFolderSelection.Status = {
             ProjectFolderSelection.status($0, publishesPresentation: false)
         }) {
        self.read = read
        center = observesVolumes ? (notificationCenter ?? NSWorkspace.shared.notificationCenter) : nil
        if let center {
            for name in [NSWorkspace.didMountNotification, NSWorkspace.didUnmountNotification, NSWorkspace.didRenameVolumeNotification] {
                observers.append(center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
                    Task { @MainActor in self?.invalidate() }
                })
            }
        }
    }

    isolated deinit { if let center { for observer in observers { center.removeObserver(observer) } } }

    private func key(_ path: String) -> String {
        WorkspaceRootValidator.normalizedURL(URL(fileURLWithPath: (path as NSString).expandingTildeInPath)).path
    }

    func status(_ path: String?) -> ProjectFolderSelection.Status {
        guard let path, !path.isEmpty else { return .none }
        let expanded = (path as NSString).expandingTildeInPath
        guard expanded.hasPrefix("/"), !expanded.contains("\0") else {
            return .unavailable(path: path, reason: WorkspaceRootValidationError.invalidDirectory(path).localizedDescription)
        }
        let key = key(path)
        if let entry = entries[key] { return entry.status }
        if requests[key] == nil, requests.count < maximumEntries {
            requests[key] = UUID(); pending.append(key); startPending()
        }
        // The first read is pending. No synchronous filesystem query is needed
        // to build the view, and pending display state grants no authority.
        return .none
    }

    private func startPending() {
        while workers.count < maximumWorkers, !pending.isEmpty {
            let path = pending.removeFirst()
            guard let request = requests[path] else { continue }
            let read = read
            let worker = Task.detached(priority: .utility) {
                Task.isCancelled ? ProjectFolderSelection.Status.none : read(path)
            }
            workers[request] = worker
            Task { @MainActor in
                let result = await worker.value
                workers[request] = nil
                if requests[path] == request {
                    requests[path] = nil
                    if !worker.isCancelled { install(path, status: result) }
                }
                startPending()
            }
        }
    }

    private func install(_ path: String, status: ProjectFolderSelection.Status) {
        if entries.count >= maximumEntries, entries[path] == nil { entries.removeAll(keepingCapacity: true) }
        entries[path] = .init(status: status, root: status.path.map(key) ?? entries[path]?.root ?? path)
    }

    func replaceFromAdmission(_ path: String, status: ProjectFolderSelection.Status) {
        let path = key(path), root = status.path.map(key) ?? entries[key(path)]?.root ?? key(path)
        let aliases = Set(entries.filter { $0.key == path || $0.value.root == root }.map(\.key)).union([path])
        for alias in aliases {
            if let request = requests.removeValue(forKey: alias) { workers[request]?.cancel() }
            pending.removeAll { $0 == alias }
            install(alias, status: status)
        }
    }

    func invalidate() {
        entries.removeAll(); pending.removeAll(); requests.removeAll()
        for worker in workers.values { worker.cancel() }
    }

    func waitForIdle() async {
        while !workers.isEmpty || !pending.isEmpty {
            for worker in Array(workers.values) { _ = await worker.value }
            await Task.yield()
        }
    }
}

enum ProjectRunStartPolicy {
    static func permitsStart(
        agentMode: Bool,
        projectContextEnabled: Bool,
        projectPath: String?
    ) -> Bool {
        !(agentMode || projectContextEnabled) || projectPath != nil
    }
}

/// Projects the durable Council receipt into one UI card. The provider must
/// not publish this card itself: cancellation can still turn a returned
/// provider outcome into `.cancelled` before the Agent state store records the
/// successful receipt. Re-materializing by the stable call id also closes the
/// opposite crash window (receipt saved, card not saved) without re-running
/// Expert, Critic, and Chair.
@MainActor
enum CouncilToolCardMaterializer {
    @discardableResult
    static func materialize(
        receipt: AgentRuntime.DurableToolExchange,
        configuration: CouncilConfiguration?,
        thread: ChatThread,
        runIdentifier: UUID,
        session: ChatPersistenceSession
    ) throws -> StoredMessage? {
        guard receipt.call.name == CouncilToolProvider.toolName,
              let result = receipt.result,
              result.succeeded,
              result.toolName == CouncilToolProvider.toolName,
              result.callID == receipt.call.id
        else { return nil }

        try session.update(thread) { _ in }

        let callIdentifier = receipt.call.id.uuidString.lowercased()
        let runIdentifier = runIdentifier.uuidString.lowercased()
        let content = displayContent(result.content)
        let summary = configuration.map {
            "\($0.expert.name) → \($0.critic.name) → \($0.chair.name)"
        } ?? "Expert → Critic → Chair"

        if let exact = thread.messages.first(where: {
            $0.isTool
                && $0.toolName == CouncilToolProvider.toolName
                && $0.toolCallIdentifier == callIdentifier
        }) {
            try session.update(exact) { card in
                normalize(
                card,
                content: content,
                summary: summary,
                runIdentifier: runIdentifier,
                callIdentifier: callIdentifier
                )
            }
            return exact
        }

        // Build 156 could publish the raw provider output immediately before
        // the durable receipt was written, and those legacy cards had no call
        // id. Adopt only the card emitted during this exact tool interval and
        // whose content is contained in the successful receipt.
        if let legacy = thread.messages.last(where: {
            guard $0.isTool,
                  $0.toolName == CouncilToolProvider.toolName,
                  $0.toolCallIdentifier == nil,
                  $0.toolOutcomeKind == .succeeded,
                  !$0.content.isEmpty,
                  $0.timestamp >= result.startedAt.addingTimeInterval(-1),
                  $0.timestamp <= result.finishedAt.addingTimeInterval(5)
            else { return false }
            return content == $0.content
                || result.content.contains($0.content)
        }) {
            try session.update(legacy) { card in
                normalize(
                card,
                content: content,
                summary: summary,
                runIdentifier: runIdentifier,
                callIdentifier: callIdentifier
                )
            }
            return legacy
        }

        let card = StoredMessage(
            role: "tool",
            content: content,
            timestamp: result.finishedAt
        )
        normalize(
            card,
            content: content,
            summary: summary,
            runIdentifier: runIdentifier,
            callIdentifier: callIdentifier
        )
        try session.insert(card)
        try session.mutate([thread, card]) {
            card.thread = thread
            thread.messages.append(card)
        }
        return card
    }

    static func displayContent(_ durableContent: String) -> String {
        // Keep the versioned marker beside the readable transcript. The UI
        // can then use typed byte ranges even when a role answer itself
        // contains strings such as `Chair —`; legacy cards still fall back to
        // their human headings. Strip only AgentRuntime's outer observation
        // header, which is transport metadata rather than Council content.
        guard durableContent.hasPrefix("[tool-result "),
              let newline = durableContent.firstIndex(of: "\n")
        else { return durableContent }
        return String(durableContent[durableContent.index(after: newline)...])
    }

    private static func normalize(
        _ card: StoredMessage,
        content: String,
        summary: String,
        runIdentifier: String,
        callIdentifier: String
    ) {
        card.content = content
        card.toolName = CouncilToolProvider.toolName
        card.toolSummary = summary
        card.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        card.toolRunIdentifier = runIdentifier
        card.toolCallIdentifier = callIdentifier
    }
}

/// Pure transcript rules shared by message actions and their unit tests. A5 v1
/// intentionally permits editing only the latest user turn: older-turn edits
/// create hidden conversation branches and make tool provenance ambiguous.
enum ConversationTurnPolicy {
    static func userForRegeneratingLastResponse(
        _ assistant: StoredMessage,
        in thread: ChatThread
    ) -> StoredMessage? {
        let messages = thread.sortedMessages
        guard let assistantIndex = messages.firstIndex(where: { $0 === assistant }),
              messages.last === assistant,
              !assistant.isUser,
              !assistant.isTool
        else { return nil }
        return messages[..<assistantIndex].last(where: { $0.isUser })
    }

    static func isLatestUser(_ message: StoredMessage, in thread: ChatThread) -> Bool {
        message.isUser && thread.sortedMessages.last(where: { $0.isUser }) === message
    }

    static func suffixStartingAt(
        _ userMessage: StoredMessage,
        in thread: ChatThread
    ) -> [StoredMessage] {
        let messages = thread.sortedMessages
        guard let index = messages.firstIndex(where: { $0 === userMessage }) else {
            return []
        }
        return Array(messages.suffix(from: index))
    }
}

struct ChatRunSettings: Sendable {
    let agentMode: Bool
    let subagentsEnabled: Bool
    let systemPrompt: String
    let thinkingEnabled: Bool
    let reasoningStrength: ReasoningStrength
    let projectContextEnabled: Bool
    let projectPath: String?
    let agentInstructionsEnabled: Bool
    let userMemoryEnabled: Bool
    let projectMemoryEnabled: Bool
    let agentMemoryReviewEnabled: Bool
    let computerTarget: ComputerWindowIdentity?
    let computerAppAccess: ComputerAppAccess?
    let historyLimit: Int
    let generationSettings: ChatGenerationSettings
    let compactionSummary: String?
    let compactedThroughTimestamp: Date?
    let automaticCompactionEnabled: Bool
    let automaticCompactionTriggerRatio: Double
    let automaticLongTaskContinuation: Bool
    let councilConfiguration: CouncilConfiguration?

    @MainActor
    init(
        thread: ChatThread,
        model: DiscoveredModel? = nil,
        computerTarget: ComputerWindowIdentity? = nil,
        computerAppAccess: ComputerAppAccess? = nil,
        personaLibrary: AppPersonaLibrary? = nil,
        scheduledMode: ScheduledTaskMode? = nil
    ) {
        agentMode = scheduledMode.map { $0 == .agent } ?? thread.agentMode
        subagentsEnabled = thread.subagentsEnabled
        systemPrompt = thread.systemPrompt
        thinkingEnabled = thread.thinkingEnabled
        reasoningStrength = thread.thinkingEnabled ? thread.reasoningStrength : .none
        projectContextEnabled = scheduledMode.map { $0 == .agent } ?? thread.projectContextEnabled
        projectPath = scheduledMode.map({ !$0.usesProjectFolder }) == true ? nil : ProjectFolderSelection.validatedPath(thread.projectPath)
        agentInstructionsEnabled = thread.agentInstructionsEnabled
        userMemoryEnabled = thread.userMemoryEnabled
        agentMemoryReviewEnabled = thread.agentMemoryReviewEnabled
        projectMemoryEnabled = thread.projectMemoryEnabled
            && (scheduledMode.map { $0 == .agent } ?? (thread.agentMode || thread.projectContextEnabled))
            && !(computerAppAccess != nil && !(scheduledMode.map { $0 == .agent } ?? thread.agentMode))
        self.computerTarget = thread.agentMode && computerAppAccess == nil ? computerTarget : nil
        self.computerAppAccess = computerAppAccess
        historyLimit = thread.historyLimit
        generationSettings = ChatGenerationSettings(thread: thread, model: model)
        compactionSummary = thread.activeCompactionSummary
        compactedThroughTimestamp = thread.compactedThroughTimestamp
        automaticCompactionEnabled = thread.automaticCompactionEnabled
        automaticCompactionTriggerRatio = thread.automaticCompactionTriggerRatio
        automaticLongTaskContinuation = thread.automaticLongTaskContinuation
        if let scheduledMode, scheduledMode != .council {
            councilConfiguration = nil
        } else if thread.councilEnabled || scheduledMode == .council, let personaLibrary {
            councilConfiguration = personaLibrary.resolvedCouncilConfiguration(
                expertID: thread.councilExpertPresetID,
                criticID: thread.councilCriticPresetID,
                chairID: thread.councilChairPresetID
            )
        } else if scheduledMode == .council {
            councilConfiguration = CouncilConfiguration(expertPresetID: thread.councilExpertPresetID,
                criticPresetID: thread.councilCriticPresetID, chairPresetID: thread.councilChairPresetID)
        } else {
            councilConfiguration = thread.councilConfiguration
        }
    }

    var usesStructuredRuntime: Bool {
        agentMode || computerAppAccess != nil || councilConfiguration != nil
    }

    var parameters: GenerateParameters {
        GenerationPolicy.parameters(for: generationSettings)
    }

    var memorySelection: PersistentMemorySelection {
        PersistentMemorySelection(
            agentMode: agentMode,
            agentInstructionsEnabled: agentInstructionsEnabled,
            userMemoryEnabled: userMemoryEnabled,
            projectMemoryEnabled: projectMemoryEnabled,
            projectRootPath: projectPath
        )
    }
}

/// Owns chat UI state while RuntimeCoordinator owns the single asynchronous run.
enum StreamPresentationPolicy {
    /// Publishing every decoded chunk invalidates the complete SwiftUI
    /// conversation tree. On a long Agent pass Build 134 queued those
    /// invalidations faster than the main actor could render them: the model
    /// process stayed at 100% CPU while the durable run state did not advance
    /// for more than an hour. One update per second keeps the live UI readable
    /// without allowing presentation work to back-pressure inference and its
    /// watchdogs.
    static let minimumInterval: Duration = .seconds(1)
    static let minimumTelemetryInterval: Duration = .seconds(1)
    static let maximumBufferedBytes = 16 * 1024

    static func shouldFlush(elapsed: Duration, bufferedBytes: Int) -> Bool {
        bufferedBytes >= maximumBufferedBytes || elapsed >= minimumInterval
    }

    /// The text that just arrived ends the thought, or opens a tool call. It
    /// is shown at once: a tool call that follows is written privately, and
    /// no further text would come to carry the thought's end to the screen.
    static func leavesThought(_ buffered: String, recentCharacters: Int) -> Bool {
        guard recentCharacters > 0 else { return false }
        let probe = buffered.suffix(recentCharacters + 32)
        guard probe.contains("<") || probe.contains("[") else { return false }
        return (ReasoningSegmentTracker.closings + ReasoningSegmentTracker.tools).contains { probe.contains($0) }
    }

    static func shouldPublishTelemetry(elapsed: Duration) -> Bool {
        elapsed >= minimumTelemetryInterval
    }
}

/// Durable streaming progress is coarser than the live presentation. A pass
/// boundary always flushes, including a short response that never hits a limit.
struct StreamPersistenceCheckpoint {
    static let maximumInterval: Duration = .seconds(5)
    static let maximumUnsavedBytes = 64 * 1024
    private(set) var lastSavedAt = ContinuousClock.now
    private(set) var unsavedBytes = 0
    private(set) var hasUnsavedChanges = false

    mutating func noteMutation(bytes: Int) {
        unsavedBytes += max(0, bytes)
        hasUnsavedChanges = true
    }

    func needsSave(at now: ContinuousClock.Instant, force: Bool) -> Bool {
        hasUnsavedChanges && (force || unsavedBytes >= Self.maximumUnsavedBytes
            || lastSavedAt.duration(to: now) >= Self.maximumInterval)
    }

    mutating func didSave(at now: ContinuousClock.Instant) {
        lastSavedAt = now
        unsavedBytes = 0
        hasUnsavedChanges = false
    }
}

struct GenerationCompletionMetrics: Equatable, Sendable {
    let tokensPerSecond: Double
    let durationSeconds: Double?

    static func completed(
        tokensPerSecond: Double,
        elapsed: Duration
    ) -> GenerationCompletionMetrics {
        let components = elapsed.components
        let seconds = Double(components.seconds)
            + Double(components.attoseconds) / 1_000_000_000_000_000_000
        let duration = tokensPerSecond.isFinite
            && tokensPerSecond > 0
            && seconds.isFinite
            && seconds > 0
            ? seconds : nil
        return GenerationCompletionMetrics(
            tokensPerSecond: tokensPerSecond,
            durationSeconds: duration
        )
    }

    @MainActor
    func persist(to message: StoredMessage, engine: LLMEngine, session: ChatPersistenceSession) throws {
        try session.update(message) {
            $0.tokensPerSecond = tokensPerSecond
            $0.generationDurationSeconds = durationSeconds
        }
        engine.lastTokensPerSecond = tokensPerSecond
    }
}

final class ModelGenerationMeasurement: @unchecked Sendable {
    private let lock = NSLock()
    private let firstStartedAt: ContinuousClock.Instant
    private var continuationStartedAt: ContinuousClock.Instant?
    private var completedPassCount = 0

    init() {
        firstStartedAt = ContinuousClock().now
    }

    func completed(
        tokensPerSecond: Double,
        at completedAt: ContinuousClock.Instant
    ) -> GenerationCompletionMetrics {
        lock.lock()
        let startedAt: ContinuousClock.Instant
        if completedPassCount == 0 {
            startedAt = firstStartedAt
        } else {
            startedAt = continuationStartedAt ?? firstStartedAt
            continuationStartedAt = nil
        }
        completedPassCount += 1
        lock.unlock()
        return GenerationCompletionMetrics.completed(
            tokensPerSecond: tokensPerSecond,
            elapsed: startedAt.duration(to: completedAt)
        )
    }
}

/// Machine state owns all status decisions. Labels are output only: translated
/// words, tool captions and opaque notices can never change a run's phase.
enum RunActivityState: Equatable, Sendable {
    enum CouncilStage: String, Sendable { case expert, critic, chair }
    enum ProjectAction: Equatable, Sendable { case build, test }
    enum ContextPhase: Equatable, Sendable { case processing, prefilling }
    /// Files the app prepares for the model before it reads them.
    enum FilePreparation: Equatable, Sendable { case attachments, videoFrames, indexing(Int) }
    case text(String)
    /// The user paused or stopped the run, or asked for a hand-off: the run
    /// is winding down safely and the model is not working for it any more.
    case pausing, stopping, waitingForHandoff
    case preparingFiles(FilePreparation)
    case waitingForMemory, waitingForApproval, waitingForAnswer
    case reasoning, composing, preparingNextStep, preparingToolCall
    case editingFiles(Int?)
    /// `newTokens`: the part not already in the cache from the previous step.
    case readingContext(tokens: Int, etaSeconds: Int?, phase: ContextPhase = .prefilling, newTokens: Int? = nil)
    case preparingTool(String)
    case runningTool(String, target: String? = nil, action: ProjectAction? = nil)
    case runningTerminal, preparingCouncil, council(CouncilStage)

    static func preparing(tool name: String) -> Self {
        switch name {
        case "write_file", "edit_file", "replace_file_lines", "patch", "git_add", "git_commit": return .editingFiles(nil)
        default: return .preparingTool(name)
        }
    }
    var isWaitingForMemory: Bool { self == .waitingForMemory }
    /// Pause, Stop or a hand-off was asked for; the run is winding down.
    var isWindingDown: Bool { self == .pausing || self == .stopping || self == .waitingForHandoff }
    var isWaitingForUser: Bool { self == .waitingForApproval || self == .waitingForAnswer }
    var observesGenerationProgress: Bool {
        switch self {
        case .reasoning, .composing, .preparingNextStep, .preparingToolCall, .readingContext: true
        default: false
        }
    }
    var isReasoning: Bool { self == .reasoning }
    var isExecutingTool: Bool {
        switch self { case .runningTool, .runningTerminal: true; default: false }
    }
    var isCouncil: Bool {
        switch self {
        case .preparingCouncil, .council: return true
        case .runningTool(let name, _, _): return name == CouncilToolProvider.toolName
        default: return false
        }
    }
    var label: String {
        switch self {
        case .text(let text): return text
        case .pausing: return "Pausing safely…"
        case .stopping: return "Stopping safely…"
        case .waitingForHandoff: return "Waiting for the next tool boundary…"
        case .preparingFiles(.attachments): return "Preparing attached files…"
        case .preparingFiles(.videoFrames): return "Preparing video frames…"
        case .preparingFiles(.indexing(let count)): return "Indexing \(count) files…"
        case .waitingForMemory: return "Waiting for memory…"
        case .waitingForApproval: return "Waiting for approval…"
        case .waitingForAnswer: return "Waiting for answer…"
        case .reasoning: return "Reasoning…"
        case .composing: return "Composing the response…"
        case .preparingNextStep: return "Preparing the next step…"
        case .preparingToolCall: return "Preparing a tool call…"
        case .editingFiles(let count): return count.map { "Editing \($0) files…" } ?? "Editing files…"
        case .readingContext(let tokens, let eta, let phase, _):
            let base = (phase == .prefilling ? "Prefilling " : "Processing ") + tokens.formatted() + " context tokens"
            return base + (eta.map { String(format: " (~%d:%02d)…", $0 / 60, $0 % 60) } ?? "…")
        case .preparingTool(let name):
            switch name {
            case "write_file", "edit_file", "replace_file_lines", "patch", "git_add", "git_commit": return "Editing files…"
            case "read_file", "read_files", "read_skill": return "Searching code…"
            case "list_files", "git_status", "git_repository_info": return "Exploring project…"
            case "run_project_command": return "Building…"
            default: return "Preparing \(ChatController.activityToolName(name))…"
            }
        case .runningTool(let name, let target, _):
            return "Running \(ChatController.activityToolName(name))" + (target.map { " · " + $0 } ?? "") + "…"
        case .runningTerminal: return "Running a terminal command…"
        case .preparingCouncil: return "Preparing Council…"
        case .council(let stage):
            switch stage { case .expert: return "Council 1/3 · Expert…"; case .critic: return "Council 2/3 · Critic…"; case .chair: return "Council 3/3 · Chair…" }
        }
    }
    var displayLabel: String {
        switch self {
        case .readingContext(let tokens, let eta, _, let newTokens):
            let count = tokens.formatted()
            if let newTokens, newTokens < tokens {
                let fresh = newTokens.formatted()
                if let eta { let time = String(format: "%d:%02d", eta / 60, eta % 60)
                    return String(localized: "Reading \(fresh) new tokens of \(count) (~\(time))…") }
                return String(localized: "Reading \(fresh) new tokens of \(count)…")
            }
            if let eta { let time = String(format: "%d:%02d", eta / 60, eta % 60)
                return String(localized: "Reading \(count) context tokens (~\(time))…") }
            return String(localized: "Reading \(count) context tokens…")
        case .runningTool(let name, let target, let action):
            switch name {
            case "list_files": return target.map { String(localized: "Looking through \($0)…") } ?? String(localized: "Looking through the project…")
            case "read_file", "read_files", "read_skill": return target.map { String(localized: "Reading \($0)…") } ?? String(localized: "Reading a file…")
            case "search_code": return target.map { String(localized: "Searching the code for “\($0)”…") } ?? String(localized: "Searching the code…")
            case "write_file": return target.map { String(localized: "Writing \($0)…") } ?? String(localized: "Writing a file…")
            case "edit_file", "replace_file_lines", "patch": return target.map { String(localized: "Editing \($0)…") } ?? String(localized: "Editing a file…")
            case "git_repository_info", "git_status", "git_diff": return String(localized: "Checking Git…")
            case "git_add": return String(localized: "Staging changes…")
            case "git_commit": return String(localized: "Committing changes…")
            case "git_restore": return String(localized: "Restoring files…")
            case "run_project_command":
                switch action { case .test: return String(localized: "Running tests…"); case .build: return String(localized: "Building the project…"); case nil: return target.map { String(localized: "Running \($0)…") } ?? String(localized: "Running a command…") }
            case "terminal", "run_command": return target.map { String(localized: "Running \($0) in Terminal…") } ?? String(localized: "Running a terminal command…")
            case "launch_app": return target.map { String(localized: "Opening \($0)…") } ?? String(localized: "Opening an app…")
            default: let tool = ChatController.activityToolName(name); return String(localized: "Using \(tool)…")
            }
        case .preparingTool(let name):
            switch name {
            case "write_file", "edit_file", "replace_file_lines", "patch", "git_add", "git_commit", "read_file", "read_files", "read_skill", "list_files", "git_status", "git_repository_info", "run_project_command": break
            default: let name = ChatController.activityToolName(name); return String(localized: "Preparing \(name)…")
            }
        case .editingFiles(let count):
            if let count { return String(localized: "Editing \(count) files…") }
        case .preparingFiles(.indexing(let count)):
            return String(localized: "Indexing \(count) files…")
        default: break
        }
        return Bundle.main.localizedString(forKey: label, value: label, table: nil)
    }
}

struct RunActivityPresentation: Equatable, Sendable {
    let state: RunActivityState
    var label: String { state.label }
    let startedAt: Date
    let lastToolActivityAt: Date
    let step: Int?
    let maximumSteps: Int?
    let tasks: [AgentRuntime.TaskItem]
    var planningEnabled = false
    let planStepsSinceUpdate: Int
    var filesCreated = 0
    var filesEdited = 0

    @MainActor struct FileCountCache {
        private struct Key: Equatable {
            let id: UUID
            let revision: UInt64?
            let updatedAt: Date
            let checkpoints: Int
        }
        private var key: Key?
        private var counts = (created: 0, edited: 0)
        mutating func value(_ state: AgentRuntime.AgentState, thread: ChatThread?) -> (created: Int, edited: Int) {
            let next = Key(id: state.id, revision: state.publicationRevisionStorage,
                updatedAt: state.updatedAt, checkpoints: thread?.fileCheckpoints.count ?? 0)
            if key != next { counts = RunActivityPresentation.fileCounts(state, thread: thread); key = next }
            return counts
        }
    }

    static func fileCounts(_ receipts: [MutationReceipt]) -> (created: Int, edited: Int) {
        let paths = RunNetMutationSnapshot(receipts: receipts).paths
        return (paths.filter { $0.baselineDigest == nil }.count,
                paths.filter { $0.baselineDigest != nil && $0.changedContents }.count)
    }

    @MainActor static func fileCounts(_ state: AgentRuntime.AgentState, thread: ChatThread?) -> (created: Int, edited: Int) {
        let net = RunNetMutationSnapshot(receipts: state.mutationReceipts).paths
        var created = Set(net.filter { $0.baselineDigest == nil }.map(\.relativePath))
        var edited = Set(net.filter { $0.baselineDigest != nil && $0.changedContents }.map(\.relativePath))
        let runIDs = Set(([state.id] + Array(state.subagentStepsStorage?.keys ?? Dictionary<UUID, Int>().keys)).map { $0.uuidString.lowercased() })
        for checkpoint in thread?.fileCheckpoints ?? [] where runIDs.contains(checkpoint.runIdentifier) && checkpoint.restoredAt == nil {
            guard checkpoint.resultingSHA256 != nil, checkpoint.previousSHA256 != checkpoint.resultingSHA256 else { continue }
            if checkpoint.previousSHA256 == nil { created.insert(checkpoint.relativePath) }
            else { edited.insert(checkpoint.relativePath) }
        }
        return (created.count, edited.subtracting(created).count)
    }

    var fileCountSuffix: String {
        var parts: [String] = []
        if filesCreated > 0 { parts.append(String(localized: "\(filesCreated) files created")) }
        if filesEdited > 0 { parts.append(String(localized: "\(filesEdited) edited")) }
        return parts.isEmpty ? "" : " · " + parts.joined(separator: " · ")
    }

    init(
        state: RunActivityState,
        startedAt: Date,
        lastToolActivityAt: Date? = nil,
        step: Int? = nil,
        maximumSteps: Int? = nil,
        tasks: [AgentRuntime.TaskItem] = [],
        planningEnabled: Bool = false,
        planStepsSinceUpdate: Int = 0,
        filesCreated: Int = 0, filesEdited: Int = 0
    ) {
        self.state = state
        self.startedAt = startedAt
        self.lastToolActivityAt = lastToolActivityAt ?? startedAt
        self.step = step
        self.maximumSteps = maximumSteps
        self.tasks = tasks
        self.planningEnabled = planningEnabled
        self.planStepsSinceUpdate = max(0, planStepsSinceUpdate)
        self.filesCreated = max(0, filesCreated)
        self.filesEdited = max(0, filesEdited)
    }
}

enum AgentActivityPresentationPolicy {
    static let idleDisclosureSeconds: TimeInterval = 60
    static func liveLabel(_ state: RunActivityState, promptPercentage: Int?,
                          streamActivity: GenerationTokenProgress.Snapshot? = nil) -> String {
        if state.isWaitingForMemory || state.isWaitingForUser { return state.displayLabel }
        guard let promptPercentage, (0..<100).contains(promptPercentage) else {
            return streamActivity?.label() ?? state.displayLabel
        }
        return String(localized: "Processing prompt \(promptPercentage)%")
    }
    static func generationPhase(_ watchdog: AgentGenerationWatchdogPolicy, thinkingEnabled: Bool) -> RunActivityState {
        if watchdog.reachedToolCall { return .preparingToolCall }
        if thinkingEnabled, !watchdog.reachedAnswerChannel { return .reasoning }
        return .composing
    }
    static func generationPhase(parsed: ThinkingParser.Result) -> RunActivityState {
        parsed.isThinkingFinished ? .composing : .reasoning
    }
    static func idleCaption(idleSeconds: TimeInterval, expectsToolCalls: Bool = true) -> String? {
        guard expectsToolCalls, idleSeconds >= idleDisclosureSeconds else { return nil }
        let total = Int(idleSeconds)
        return String(format: "· %d:%02d %@", total / 60, total % 60, String(localized: "since last tool call"))
    }
    static func isReasoning(_ state: RunActivityState?) -> Bool { state?.isReasoning == true }
    static func displayLabel(_ state: RunActivityState) -> String { state.displayLabel }
    static func userFacingLabel(_ state: RunActivityState) -> String { state.label }
    /// What the line says while a call is written: "Writing Blender · Execute
    /// Blender Code…". File, read and search calls keep their own words.
    static func writingToolPhrase(_ name: String?, target: String?) -> String {
        let name = name.map { $0.hasPrefix("functions.") ? String($0.dropFirst(10)) : $0 } ?? ""
        let canonical = AgentToolCallRepairPolicy.nameAliases[name] ?? name
        if let tool = MCPToolLabels.shared.tool(canonical) {
            let label = tool.label
            return String(localized: "Writing \(label)…")
        }
        switch canonical {
        case "terminal", "run_command": return String(localized: "Writing a command…")
        case "ask_user": return String(localized: "Writing a question…")
        case "write_file", "edit_file", "replace_file_lines", "read_file", "read_files", "list_files", "search",
             "search_code", "update_plan", "api_reference":
            return streamingToolPhrase(name, target: target)
        default: return String(localized: "Writing a tool call…")
        }
    }

    static func streamingToolPhrase(_ name: String?, target: String?) -> String {
        let name = name.map { $0.hasPrefix("functions.") ? String($0.dropFirst(10)) : $0 } ?? ""
        let canonical = AgentToolCallRepairPolicy.nameAliases[name] ?? name
        if let tool = MCPToolLabels.shared.tool(canonical) {
            let label = tool.label
            return String(localized: "Preparing \(label)…")
        }
        switch canonical {
        case "write_file": return target.map { String(localized: "Writing \($0)…") } ?? String(localized: "Writing a file…")
        case "edit_file", "replace_file_lines": return target.map { String(localized: "Editing \($0)…") } ?? String(localized: "Editing a file…")
        case "read_file", "read_files": return target.map { String(localized: "Reading \($0)…") } ?? String(localized: "Reading a file…")
        case "terminal", "run_command": return String(localized: "Preparing a command…")
        case "list_files": return String(localized: "Looking through the project…")
        case "search", "search_code": return String(localized: "Searching the code…")
        case "update_plan": return String(localized: "Updating the plan…")
        case "ask_user": return String(localized: "Preparing a question…")
        case "api_reference": return String(localized: "Reading documentation…")
        default: return String(localized: "Preparing an action…")
        }
    }

}

enum AgentContinuityError: LocalizedError {
    case compactionFailed(String)
    case modelUnavailable(String)
    case modelUnloaded(String)

    var errorDescription: String? {
        switch self {
        case .compactionFailed(let detail):
            return "Automatic context recovery failed. \(detail)"
        case .modelUnavailable(let detail):
            return "The saved Agent model could not be restored. \(detail)"
        case .modelUnloaded(let detail):
            return "The Agent model was unloaded during a resumable task. \(detail)"
        }
    }
}

struct AgentPersistenceIntegrityError: LocalizedError, Equatable, Sendable {
    let operation: String
    let detail: String

    var errorDescription: String? {
        "OUTCOME_UNKNOWN: durable Agent state was lost while attempting to \(operation): \(detail)"
    }
}

/// One failed save poisons the current run permanently. A later successful
/// save cannot prove which transitions were skipped, so it must not clear the
/// fence or allow a green completion in memory.
final class AgentPersistenceFence: @unchecked Sendable {
    private let lock = NSLock()
    private var storedFailure: AgentPersistenceIntegrityError?

    func record(_ failure: AgentPersistenceIntegrityError) {
        lock.lock()
        defer { lock.unlock() }
        if storedFailure == nil { storedFailure = failure }
    }

    var failure: AgentPersistenceIntegrityError? {
        lock.lock()
        defer { lock.unlock() }
        return storedFailure
    }

    func requireHealthy() throws {
        if let failure { throw failure }
    }
}

struct AgentCompactionLoopGuard: Sendable {
    static let maximumTotalAttempts = 8
    static let maximumSameProgressAttempts = 2

    private(set) var totalAttempts = 0
    private(set) var sameProgressAttempts = 0
    private(set) var lastProgressKey: String?

    /// Returns the transcript backoff level for an accepted attempt. Repeated
    /// attempts at the same durable checkpoint get one smaller retry, then stop.
    mutating func register(progressKey: String) -> Int? {
        guard totalAttempts < Self.maximumTotalAttempts else { return nil }
        if lastProgressKey == progressKey {
            guard sameProgressAttempts < Self.maximumSameProgressAttempts else {
                return nil
            }
            sameProgressAttempts += 1
        } else {
            lastProgressKey = progressKey
            sameProgressAttempts = 1
        }
        totalAttempts += 1
        return sameProgressAttempts - 1
    }
}

#if DEBUG
struct AgentCompactionFaultInjector {
    private(set) var isArmed = false

    mutating func arm() {
        isArmed = true
    }

    mutating func consume() -> Bool {
        guard isArmed else { return false }
        isArmed = false
        return true
    }
}
#endif

/// Installed once by the app router, separately for each actual controller.
/// Existing isolated test controllers keep their original single-runtime path.
@MainActor
struct ChatControllerModelRouting {
    let authorize: (ChatThread, RuntimeCoordinator, QueuedTurn?, AgentRunRecord?, Bool) -> Bool
    let prepareResume: (ChatThread, RuntimeCoordinator, AgentRunRecord) -> Bool
    let queueChoice: (ChatThread) throws -> ChatModelChoice?
    var handoffAdmission: ((ChatThread, RuntimeCoordinator, AgentRunRecord, DiscoveredModel) -> Bool)? = nil
    var handoffCommitted: (() -> Void)? = nil
    var routeStamp: (ChatThread) throws -> ChatModelRouteStamp? = { _ in nil }
    var selectedModel: (ChatThread) throws -> DiscoveredModel? = { _ in nil }
}

/// Presentation only: these terminal verdicts never satisfy completion gates.
enum AgentProgressLinePolicy {
    enum Phase: Equatable { case thinking, writing, context, tool, waiting }
    struct Verdict: Equatable {
        let passed: Bool
        var failures: Int? = nil
        var symbol: String { passed ? "✓" : "✗" + (failures.map { " " + $0.formatted() } ?? "") }
    }
    struct Checks: Equatable {
        var build: Verdict?
        var tests: Verdict?
        mutating func consume(_ output: String) {
            func last(_ pattern: String) -> NSTextCheckingResult? {
                guard let regex = try? NSRegularExpression(pattern: pattern) else { return nil }
                return regex.matches(in: output, range: NSRange(output.startIndex..., in: output)).last
            }
            func count(_ match: NSTextCheckingResult?) -> Int? {
                guard let match, match.numberOfRanges > 1, let range = Range(match.range(at: 1), in: output) else { return nil }
                return Int(output[range])
            }
            func position(_ match: NSTextCheckingResult?) -> Int { match?.range.location ?? -1 }
            // The terminal's own summary stands right under a result's status line
            // (harness spec 6.6), and counts only there.
            let underStatus = #"\[(?:exit status -?[0-9]+|terminated by signal [0-9]+)[^\]\n]*\]\n"#
            let buildErrors = last(#"Build failed: ([0-9]+) errors?"#)
            let buildFailure = last(#"Build failed: [0-9]+ errors?|\*\* BUILD FAILED \*\*|BUILD_EXIT[= ]+-?[1-9][0-9]*"#)
            let buildSuccess = last(#"Build complete!|"# + underStatus + #"BUILD OK \(|\*\* BUILD SUCCEEDED \*\*|BUILD_EXIT[= ]+0\b"#)
            if position(buildFailure) > position(buildSuccess) {
                build = .init(passed: false, failures: position(buildErrors) >= position(buildSuccess) ? count(buildErrors) : nil)
            } else if buildSuccess != nil { build = .init(passed: true) }
            let skips = #"(?:[0-9]+ tests? skipped and )?"#
            let issues = last(#"Test run with [^\n]* failed[^\n]* with ([0-9]+) issues?"#)
            let failures = last(#"Executed [0-9]+ tests?, with "# + skips + #"([1-9][0-9]*) failures?"#)
            let testFailure = last(#"Test run with [^\n]* failed|Executed [0-9]+ tests?, with "# + skips
                + #"[1-9][0-9]* failures?|\*\* TEST FAILED \*\*|TEST[_ ]EXIT[= ]+-?[1-9][0-9]*"#)
            // Zero-test XCTest footers are ignored: they often precede a
            // failed Swift Testing run. Across several commands, latest wins.
            let testSuccess = last(#"Test run with [1-9][0-9]* tests?[^\n]* passed|Executed [1-9][0-9]* tests?, with "# + skips
                + #"0 failures|"# + underStatus + #"TESTS OK: [1-9][0-9]* passed|\*\* TEST SUCCEEDED \*\*|TEST[_ ]EXIT[= ]+0\b"#)
            if position(testFailure) > position(testSuccess) {
                let summary = position(issues) > position(failures) ? issues : failures
                tests = .init(passed: false, failures: position(summary) >= position(testSuccess) ? count(summary) : nil)
            } else if testSuccess != nil { tests = .init(passed: true) }
            // Its list of failed tests, or its word that the test process crashed,
            // is a failed run whatever the log under it says (a crash can leave an
            // inner suite's passing total behind).
            if TestFailureDigest.leads(output) {
                let listed = last(#"\n"# + NSRegularExpression.escapedPattern(for: TestFailureDigest.failuresLead) + #"([0-9]+)\):"#)
                tests = .init(passed: false, failures: count(listed))
            }
        }
    }
    struct Input {
        var step: Int?
        var phase: Phase
        var elapsed: TimeInterval
        var reasoningTokens: Int?
        var reasoningBudget: Int?
        var answerTokens: Int?
        var tokensPerSecond: Double?
        var promptPercentage: Int?
        var tasks: [AgentRuntime.TaskItem] = []
        var checks = Checks()
    }
    struct Part { let id: String; let text: String }

    static func phase(activity: RunActivityState, stream: GenerationTokenProgress.Snapshot?) -> Phase {
        if activity.isWaitingForUser || activity.isWaitingForMemory || activity.isWindingDown { return .waiting }
        if activity.isExecutingTool { return .tool }
        if stream?.isProcessingPrompt == true { return .context }
        if case .readingContext = activity, (stream?.generatedTokens ?? 0) == 0 { return .context }
        switch stream?.channel {
        case .reasoning: return .thinking
        case .answer, .tool: return .writing
        default: return activity.isReasoning ? .thinking : .writing
        }
    }

    static func parts(_ input: Input) -> [Part] {
        var parts: [Part] = []
        if let step = input.step { parts.append(.init(id: "step", text: String(localized: "Step \(step)"))) }
        let time = clock(input.elapsed)
        let phase: String = switch input.phase {
        case .thinking: String(localized: "thinking \(time)")
        case .writing: String(localized: "writing \(time)")
        case .context: String(localized: "reading context \(time)")
        case .tool: String(localized: "running a tool \(time)")
        case .waiting: String(localized: "Waiting") + " " + time
        }
        parts.append(.init(id: "phase", text: phase))
        if input.phase == .context {
            if let percent = input.promptPercentage { parts.append(.init(id: "tokens", text: "\(min(100, max(0, percent)))%")) }
        } else if input.phase == .thinking || input.phase == .writing {
            let count = input.phase == .thinking ? input.reasoningTokens : input.answerTokens
            if let count {
                let text: String
                if input.phase == .thinking, let budget = input.reasoningBudget, budget > 0 {
                    text = String(localized: "\(count.formatted()) / \(budget.formatted()) tokens")
                } else { text = String(localized: "\(count.formatted()) tokens") }
                parts.append(.init(id: "tokens", text: text))
            }
            if let speed = input.tokensPerSecond, speed.isFinite, speed > 0 {
                parts.append(.init(id: "speed", text: String(format: String(localized: "%.1f tok/s"), locale: Locale.current, speed)))
            }
        }
        if !input.tasks.isEmpty {
            let done = input.tasks.filter { $0.status == .done }.count
            parts.append(.init(id: "plan", text: String(localized: "plan \(done) of \(input.tasks.count)")))
        }
        if let build = input.checks.build { parts.append(.init(id: "build", text: String(localized: "build \(build.symbol)"))) }
        if let tests = input.checks.tests { parts.append(.init(id: "tests", text: String(localized: "tests \(tests.symbol)"))) }
        return parts
    }

    /// Minutes and seconds of the current phase: all the run line shows.
    static func clock(_ elapsed: TimeInterval) -> String {
        let total = Int(max(0, min(elapsed.isFinite ? elapsed : 0, 31_536_000)))
        return String(format: "%d:%02d", total / 60, total % 60)
    }

    static func text(_ parts: [Part]) -> String { parts.map(\.text).joined(separator: " · ") }
    /// Every part, for the clock's tooltip and VoiceOver text.
    static func tooltip(_ input: Input) -> String {
        let title = input.tasks.first { $0.status == .running }?.title
        return text(parts(input)) + (title.map { "\n" + $0 } ?? "")
    }
}

/// The thought of a pass that publishes its text only when it ends (a GGUF
/// Agent pass), as the answer shows it while the pass runs.
enum LiveThoughtProjection {
    /// "<think>…" while the thought is written, "<think>…</think>\n" once it
    /// ended; empty when the display text has no thought.
    static func block(_ display: String) -> String {
        let parsed = ThinkingParser.parse(display)
        guard let thinking = parsed.thinking, !thinking.isEmpty else { return "" }
        return "<think>" + thinking + (parsed.isThinkingFinished ? "</think>\n" : "")
    }
}
