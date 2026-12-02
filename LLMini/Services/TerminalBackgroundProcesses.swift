import Darwin
import Foundation
import OSLog

/// Owns only descendants actually observed by an Agent terminal command. A
/// successful command transfers ownership here; it never transfers to the OS.
final class TerminalBackgroundProcesses: @unchecked Sendable {
    static let shared = TerminalBackgroundProcesses(coalitionContainment: true)
    static let maximumRecords = 8_192
    static let maximumJournalBytes = 4 * 1_024 * 1_024
    static let journalName = "terminal-processes.json"

    private static let cleanupQueue: DispatchQueue = {
        let queue = DispatchQueue(label: "io.github.abgitdev.llmmini.process-cleanup", qos: .utility, attributes: .concurrent)
#if DEBUG
        queue.setSpecific(key: cleanupQueueKey, value: ())
#endif
        return queue
    }()
#if DEBUG
    private static let cleanupQueueKey = DispatchSpecificKey<Void>()
    static var isOnCleanupQueueForTesting: Bool {
        _ = cleanupQueue
        return DispatchQueue.getSpecific(key: cleanupQueueKey) != nil
    }
#endif

    struct Chat: Hashable, Sendable {
        let id: UUID
        let scope: UUID?
    }

    struct Owner: Codable, Hashable, Sendable {
        let runID: UUID
        let taskID: UUID?
        let chatID: UUID
        let chatScope: UUID?
        var chat: Chat { Chat(id: chatID, scope: chatScope) }
    }

    struct Identity: Codable, Hashable, Sendable {
        let pid: pid_t
        let startSeconds: UInt64
        let startMicroseconds: UInt64
        let processGroup: pid_t

        static func == (lhs: Identity, rhs: Identity) -> Bool {
            lhs.pid == rhs.pid && lhs.startSeconds == rhs.startSeconds && lhs.startMicroseconds == rhs.startMicroseconds
        }
        func hash(into hasher: inout Hasher) {
            hasher.combine(pid); hasher.combine(startSeconds); hasher.combine(startMicroseconds)
        }

        static func capture(_ pid: pid_t) -> Identity? {
            guard let info = info(pid), info.pbi_status != UInt32(SZOMB) else { return nil }
            return Identity(pid: pid, startSeconds: info.pbi_start_tvsec,
                startMicroseconds: info.pbi_start_tvusec, processGroup: pid_t(info.pbi_pgid))
        }

        func matches() -> Bool {
            guard let current = Self.capture(pid) else { return false }
            // A child can call setsid/setpgid after observation. Birth, not its
            // mutable group, determines whether it is still the same process.
            return current.startSeconds == startSeconds && current.startMicroseconds == startMicroseconds
        }

        fileprivate static func info(_ pid: pid_t) -> proc_bsdinfo? {
            guard pid > 1, pid != getpid() else { return nil }
            var value = proc_bsdinfo()
            let size = Int32(MemoryLayout<proc_bsdinfo>.size)
            guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &value, size) == size,
                  value.pbi_pid == UInt32(pid) else { return nil }
            return value
        }
    }

    struct Record: Codable, Hashable, Sendable {
        let sessionID: UUID
        let owner: Owner
        let identity: Identity
        var launchToken: UUID? = nil
    }

    private struct Journal: Codable {
        let version: Int
        let records: [Record]
        var launches: [Launch]? = nil
        var coalition: ResourceCoalition.Stamp? = nil
    }

    /// The inherited marker survives setsid/double-fork reparenting. Persist it
    /// before executing startup code, not after a first descendant observation.
    enum LaunchRole: String, Codable, Sendable { case work, helper }

    struct Launch: Codable, Hashable, Sendable {
        let token: UUID
        let owner: Owner
        var role: LaunchRole? = nil
        var environmentEntry: (String, String) { ("LLMINI_PROCESS_OWNER", token.uuidString) }
    }

    private var launches = Set<Launch>()
    private var rootsObserved = Set<UUID>()
    private var finishedLaunches = Set<Launch>()
    private var emptyLaunchSince: [Launch: TimeInterval] = [:]
    // A cleanup intent belongs to one incarnation of this owner's work.
    // Retiring it revokes delayed workers before the owner admits a repair.
    private var stoppingOwners: [Owner: UUID] = [:]
    private var stoppingLaunches = Set<Launch>()
    private struct CleanupScope: Sendable {
        let epochs: [Owner: UUID]
        let launches: Set<Launch>
        var launchOnly: Launch? = nil
    }
    private func markStoppingLocked(_ owner: Owner) {
        if stoppingOwners[owner] == nil { stoppingOwners[owner] = UUID() }
    }
    private func isCurrentLocked(_ scope: CleanupScope, owner: Owner) -> Bool {
        if let launch = scope.launchOnly {
            return launch.owner == owner && stoppingLaunches.contains(launch) && launches.contains(launch)
        }
        guard let epoch = scope.epochs[owner] else { return false }
        return stoppingOwners[owner] == epoch
    }
    private func cleanupScopeLocked(extra: Set<Record> = [], matching: (Owner) -> Bool) -> CleanupScope {
        let selected = Set(launches.filter { matching($0.owner) })
        let owners = Set(selected.map(\.owner)).union(records.union(pending).union(extra).filter { matching($0.owner) }.map(\.owner))
        for owner in owners { markStoppingLocked(owner) }
        startMonitoringLocked()
        return CleanupScope(epochs: stoppingOwners.filter { owners.contains($0.key) }, launches: selected)
    }
    private var lastPersistedLaunches: Set<Launch>?

#if DEBUG
    // Opt-in, bounded lifecycle receipts contain identities/tickets only.
    var lifecycleDiagnosticsEnabledForTesting = false
    private var lifecycleEventsForTesting: [String] = []
    private var launchRootPIDsForTesting: [UUID: pid_t] = [:]
    func takeLifecycleTraceForTesting() -> [String] {
        lock.withLock { defer { lifecycleEventsForTesting.removeAll(keepingCapacity: true) }; return lifecycleEventsForTesting }
    }
    private func traceForTesting(_ event: @autoclosure () -> String) {
        lock.withLock {
            guard lifecycleDiagnosticsEnabledForTesting else { return }
            if lifecycleEventsForTesting.count == 4_096 { lifecycleEventsForTesting.removeFirst() }
            lifecycleEventsForTesting.append("\(ProcessInfo.processInfo.systemUptime) \(event())")
        }
    }
    var automaticMonitoringEnabledForTesting = true
    private var monitorTicksForTesting = 0
    var monitoringPassCountForTesting: Int { lock.withLock { monitorTicksForTesting } }
    var cleanupSelectionCapturedForTesting: (@Sendable () -> Void)?
    var signalForTesting: (@Sendable (pid_t, Int32) -> Int32)?
    var monitorCleanupCapturedForTesting: (@Sendable () -> Void)?
    var cleanupWorkerStartedForTesting: (@Sendable () -> Void)?
    func monitorOnceForTesting() { monitorOnce() }
#endif

#if !LLMINI_PROCESS_REAPER
    func beginLaunch(owner: Owner = .init(runID: UUID(), taskID: nil, chatID: UUID(), chatScope: nil), role: LaunchRole = .work) throws -> Launch {
        try lock.withLock {
            guard !closing, !stoppedRuns.contains(owner.runID), !deletedChats.contains(owner.chat) else { throw CancellationError() }
            guard stoppingOwners[owner] == nil, launches.count < Self.maximumRecords else { throw GitChildControl.CleanupFailure() }
            let launch = Launch(token: UUID(), owner: owner, role: role)
            launches.insert(launch)
#if DEBUG
            traceForTesting("begin \(launch)")
#endif
            guard persistLocked() else { launches.remove(launch); throw GitChildControl.CleanupFailure() }
            return launch
        }
    }

    /// Whether a launch still has a live process other than its root: an
    /// observed descendant, or a detached program that carries its marker.
    /// Nil when the process census could not be completed in time.
    func hasLiveMembers(of launch: Launch, besidesRoot root: pid_t) -> Bool? {
        let deadline = ProcessInfo.processInfo.systemUptime + 0.5
        guard discoverLaunches([launch], until: deadline) else { return nil }
        return lock.withLock {
            refreshLocked(until: deadline)
            return records.union(pending).contains {
                $0.launchToken == launch.token && $0.identity.pid != root && $0.identity.matches()
            }
        }
    }

#endif

    /// Serialize release of startup code with Stop/Delete/Quit fences. A stop
    /// between ticket creation and spawn cannot retire a not-yet-started child.
    func launch(_ launch: Launch, operation: () throws -> Void) throws {
        try lock.withLock {
            guard launches.contains(launch), !stoppingLaunches.contains(launch), !closing,
                  stoppingOwners[launch.owner] == nil,
                  !stoppedRuns.contains(launch.owner.runID), !deletedChats.contains(launch.owner.chat) else {
                throw CancellationError()
            }
            try operation()
        }
    }

    /// Foundation/SwiftTerm retain reaping of their direct child. Persist its
    /// immutable birth immediately, and observe descendants while that parent
    /// is still alive (before closing stdin can make it exit).
    @discardableResult
    func observeLaunchRoot(_ launch: Launch, pid: pid_t) -> Bool {
        lock.withLock {
            guard launches.contains(launch) else { return false }
#if DEBUG
            if lifecycleDiagnosticsEnabledForTesting, launchRootPIDsForTesting.count < Self.maximumRecords {
                launchRootPIDsForTesting[launch.token] = pid
            }
            traceForTesting("root token=\(launch.token) identity=\(String(describing: Identity.capture(pid)))")
#endif
            if !rootsObserved.contains(launch.token) {
                guard let identity = Identity.capture(pid) else {
                    markStoppingLocked(launch.owner)
                    startMonitoringLocked()
                    return false
                }
                records.insert(Record(sessionID: sessionID, owner: launch.owner, identity: identity, launchToken: launch.token))
                rootsObserved.insert(launch.token)
            }
            // Later refreshes may never adopt a new birth at the old root PID.
            refreshLocked(until: ProcessInfo.processInfo.systemUptime + 0.05)
            let saved = persistLocked()
            if !saved { markStoppingLocked(launch.owner) }
            startMonitoringLocked()
            return saved
        }
    }

    @discardableResult
    func terminateLaunch(_ launch: Launch) -> Bool {
        let scope = lock.withLock { () -> CleanupScope? in
            // Another worker may already have retired this exact ticket.
            guard launches.contains(launch) else { return nil }
            return cleanupScopeLocked { $0 == launch.owner }
        }
        guard let scope else { return true }
        return terminate(scope: scope)
    }

    func terminateLaunchAndWait(_ launch: Launch) async -> Bool {
        await Self.performBlockingCleanup { self.terminateLaunch(launch) }
    }

    /// A command that exited with an error joins its launch without revoking
    /// other commands from the same run. Stop/Delete/Quit use the owner fence.
    @discardableResult
    func terminateLaunchTree(_ launch: Launch) -> Bool {
        let scope = lock.withLock { () -> CleanupScope? in
            guard launches.contains(launch) else { return nil }
            stoppingLaunches.insert(launch)
            startMonitoringLocked()
            return CleanupScope(epochs: [:], launches: [launch], launchOnly: launch)
        }
        guard let scope else { return true }
        return terminate(scope: scope)
    }

    /// Called after the direct process has joined. A successful terminal may
    /// transfer any remaining jobs to this launch ticket.
    func finishLaunch(_ launch: Launch) {
#if DEBUG
        traceForTesting("finish-start token=\(launch.token)")
#endif
        let complete = discoverLaunches([launch])
        lock.withLock {
            guard launches.contains(launch) else { return }
            finishedLaunches.insert(launch)
#if DEBUG
            traceForTesting("finish token=\(launch.token) complete=\(complete) records=\(records.union(pending).filter { $0.owner == launch.owner })")
#endif
            if complete && !records.union(pending).contains(where: { $0.launchToken == launch.token }) {
                // A PID census and its individual inspections are not atomic.
                // Require a later complete empty observation before retirement.
                emptyLaunchSince[launch] = ProcessInfo.processInfo.systemUptime
            } else { emptyLaunchSince[launch] = nil }
            _ = persistLocked()
            startMonitoringLocked()
        }
    }

    @discardableResult
    private func discoverLaunches(_ selected: Set<Launch>, until deadline: TimeInterval = .infinity) -> Bool {
        guard !selected.isEmpty else { return true }
        let byToken = Dictionary(selected.map { ($0.token.uuidString, $0) }, uniquingKeysWith: { first, _ in first })
#if DEBUG
        let groups = lock.withLock { lifecycleDiagnosticsEnabledForTesting ? Set(selected.compactMap { launchRootPIDsForTesting[$0.token] }) : [] }
        traceForTesting("scan-start tokens=\(byToken.keys.sorted())")
        let scan = ProcessLaunchDiscovery.members(tokens: Set(byToken.keys), until: deadline, diagnosticGroups: groups)
        traceForTesting("scan-end complete=\(scan.complete) members=\(scan.members) observations=\(scan.observations)")
#else
        let scan = ProcessLaunchDiscovery.members(tokens: Set(byToken.keys), until: deadline)
#endif
        lock.withLock {
            for (identity, token) in scan.members {
                guard let launch = byToken[token], launches.contains(launch),
                      !abandonedIdentities.contains(identity) else { continue }
                emptyLaunchSince[launch] = nil
                let record = Record(sessionID: sessionID, owner: launch.owner, identity: identity, launchToken: launch.token)
                if records.count < Self.maximumRecords { records.insert(record) }
                else { pending.insert(record); markStoppingLocked(launch.owner) }
            }
            startMonitoringLocked()
        }
        return scan.complete
    }

    private let lock = NSRecursiveLock()
    private let sessionID = UUID()
    private var records = Set<Record>()
    private var pending = Set<Record>()
    private var directChildren = Set<Identity>()
    private struct SignalBackoff {
        let attempts: Int
        let retryAt: TimeInterval
    }
    private var signalBackoffs: [Identity: SignalBackoff] = [:]
    private var abandonedIdentities = Set<Identity>()
    private var stoppedRuns = Set<UUID>()
    private var deletedChats = Set<Chat>()
    private var closing = false
    private var lastPersistedRecords: Set<Record>?
    private var storageURL: URL?
    private var monitor: DispatchSourceTimer?
    private var monitorIsStopping = false
    private let coalitionContainment: Bool
    private let coalitionSweep: (ResourceCoalition.Stamp, ResourceCoalition.Selection) -> ResourceCoalition.SweepResult
    private var coalition: ResourceCoalition.Stamp?
    private var lastPersistedCoalition: ResourceCoalition.Stamp?
    private var activeRuns = Set<UUID>()
    private var crashReaper: (process: Process, identity: Identity)?

    private var crashReaperExclusions: Set<Identity> {
        guard let identity = crashReaper?.identity, identity.matches() else { return [] }
        return [identity]
    }

    /// The crash reaper an uninstall must outlive: it reads the journal in Application Support.
    var crashReaperIdentity: Identity? { lock.withLock { crashReaper?.identity } }

    // The registry lock serializes all run/process admission with an idle sweep.
    func beginRun(_ id: UUID) { lock.withLock { _ = activeRuns.insert(id) } }
    func endRun(_ id: UUID) { lock.withLock { _ = activeRuns.remove(id) } }

    /// A last pass after a run ended by Stop or failure, made only while no
    /// other run is active. It can signal exactly one kind of process: one
    /// this registry recorded, by birth identity, for a command of that run,
    /// and that process's current children. Everything else in the app's
    /// coalition is out of reach by construction: the user's shell tabs and
    /// what runs in them, the external worker, a kept `launch_app` program,
    /// MCP servers and other chats' work (other owners), XPC services, the
    /// crash reaper, the relaunch or update helper and any child this registry
    /// never recorded. A run's process that escaped both its ancestry and its
    /// launch marker cannot be told apart from those and is left running; it
    /// ends with the approved Quit sweep.
    @discardableResult
    func sweepWhenIdle(excludingRunID runID: UUID) -> ResourceCoalition.SweepResult? {
        lock.withLock {
            guard coalitionContainment, !closing, let coalition,
                  activeRuns.subtracting([runID]).isEmpty,
                  !launches.contains(where: {
                      $0.role != .helper && $0.owner.runID != runID && !finishedLaunches.contains($0)
                  }) else { return nil }
            let helpers = Set(launches.filter { $0.role == .helper && !finishedLaunches.contains($0) })
            guard helpers.allSatisfy({ rootsObserved.contains($0.token) }) else { return nil }
            // Preserve detached marked helpers as well as live roots. The
            // sweep also follows the roots' current children in each census.
            let deadline = ProcessInfo.processInfo.systemUptime + 0.25
            guard discoverLaunches(helpers, until: deadline) else { return nil }
            refreshLocked(until: deadline)
            let helperTokens = Set(launches.filter { $0.role == .helper }.map(\.token))
            let live = records.union(pending).filter { $0.identity.matches() }
            let liveHelpers = live.filter { $0.launchToken.map(helperTokens.contains) == true }.map(\.identity)
            let commands = live.filter {
                $0.owner.runID == runID && $0.launchToken.map(helperTokens.contains) != true
            }.map(\.identity)
            let result = coalitionSweep(coalition, .init(only: Set(commands),
                protected: crashReaperExclusions.union(liveHelpers)))
            ResourceCoalition.log(result)
            return result
        }
    }

    func sweepWhenIdleAndWait(excludingRunID runID: UUID) async -> ResourceCoalition.SweepResult? {
        await Self.performBlockingCleanup { self.sweepWhenIdle(excludingRunID: runID) }
    }

    /// AppKit calls this only after joined cleanup and irrevocable Quit approval.
    /// Relaunch/update handoffs must be started after this synchronous sweep.
    @discardableResult
    func approvedTerminationSweep() -> ResourceCoalition.SweepResult? {
        lock.withLock {
            guard coalitionContainment, let stamp = coalition else { return nil }
            closing = true
            let result = coalitionSweep(stamp, .init(protected: crashReaperExclusions))
            ResourceCoalition.log(result)
            if result.verified { coalition = nil; _ = persistLocked() }
            return result
        }
    }

    /// Tests supply a private journal. The shared instance stays in memory
    /// until production startup explicitly supplies its container location.
    init(storageURL: URL? = nil, coalitionContainment: Bool = false,
        coalitionSweep: @escaping (ResourceCoalition.Stamp, ResourceCoalition.Selection) -> ResourceCoalition.SweepResult = {
            ResourceCoalition.sweep($0, excluding: $1.protected, only: $1.only)
        }) {
        self.storageURL = storageURL
        self.coalitionContainment = coalitionContainment
        self.coalitionSweep = coalitionSweep
    }

    deinit { monitor?.cancel() }

    var hasOwnedWork: Bool { lock.withLock { !records.isEmpty || !pending.isEmpty || !launches.isEmpty } }

    var snapshot: [Record] { lock.withLock { Array(records.union(pending)) } }

    /// Runs before production services admit any work. Recovered identities
    /// are never adopted as this session's servers, even if a chat was saved.
    @discardableResult
    func recover(at url: URL? = nil) -> Bool {
        var previous: ResourceCoalition.Stamp?
        let loaded = lock.withLock { () -> Bool in
            if let url { storageURL = url; lastPersistedRecords = nil }
            guard let storageURL else { return true }
            let journal: Journal
            do {
                guard let saved = try Self.readJournal(at: storageURL) else { return true }
                journal = saved
            } catch { return false }
            if coalitionContainment, let old = journal.coalition {
                guard old.id > 0, UUID(uuidString: old.bootSession) != nil,
                      old.app.pid > 1, old.app.startSeconds > 0, old.app.startMicroseconds < 1_000_000 else { return false }
                // No PID birth, launch marker or coalition ID from another
                // boot can authorize signals in the current boot.
                guard let boot = ResourceCoalition.bootSession() else { return false }
                if old.bootSession != boot { return true }
                if old.app != ResourceCoalition.stamp()?.app,
                   ResourceCoalition.originIsAlive(old) { return false }
                previous = old
                coalition = old
            }
            records.formUnion(journal.records)
            launches.formUnion(journal.launches ?? [])
            startMonitoringLocked()
            return true
        }
        guard loaded else { return false }
        guard terminate(matching: { _ in true }) else { return false }
        if coalitionContainment {
            if let previous, previous.bootSession == ResourceCoalition.bootSession(),
               previous.app != ResourceCoalition.stamp()?.app, previous.dedicated {
                guard !ResourceCoalition.originIsAlive(previous) else { return false }
                let result = coalitionSweep(previous, .init())
                ResourceCoalition.log(result)
                guard result.verified else { return false }
            }
            return lock.withLock {
                guard let current = ResourceCoalition.stamp() else { return false }
                coalition = current
                return persistLocked()
            }
        }
        return true
    }

    private enum JournalReadFailure: Error { case invalid }

    private static func readJournal(at url: URL) throws -> Journal? {
        let fd = Darwin.open(url.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            if errno == ENOENT { return nil }
            throw JournalReadFailure.invalid
        }
        defer { Darwin.close(fd) }
        var status = stat()
        guard fstat(fd, &status) == 0, status.st_uid == getuid(),
              status.st_mode & S_IFMT == S_IFREG,
              status.st_size > 0, status.st_size <= Self.maximumJournalBytes else { throw JournalReadFailure.invalid }
        var bytes = Data(count: Int(status.st_size)), offset = 0
        while offset < bytes.count {
            let count = bytes.withUnsafeMutableBytes { Darwin.read(fd, $0.baseAddress!.advanced(by: offset), $0.count - offset) }
            if count < 0 && errno == EINTR { continue }
            guard count > 0 else { throw JournalReadFailure.invalid }
            offset += count
        }
        guard let journal = try? JSONDecoder().decode(Journal.self, from: bytes),
              journal.version == 1, journal.records.count <= Self.maximumRecords,
              (journal.launches?.count ?? 0) <= Self.maximumRecords,
              Set((journal.launches ?? []).map(\.token)).count == (journal.launches?.count ?? 0),
              journal.records.allSatisfy({ $0.identity.pid > 1 && $0.identity.pid != getpid()
                  && $0.identity.startSeconds > 0 && $0.identity.startMicroseconds < 1_000_000 }) else { throw JournalReadFailure.invalid }
        return journal
    }

#if !LLMINI_PROCESS_REAPER
    /// How the bundled reaper is started. Tests replace the spawn to fail it.
    struct CrashReaperInstall: Sendable {
        var spawn: @Sendable (Process) throws -> Void = { try $0.run() }
        var readinessSeconds: TimeInterval = 2
        var retryDelays: [TimeInterval] = [1, 5, 20]
    }

    /// The reaper is best effort. Startup neither waits for it nor fails
    /// without it: a helper that cannot start or never reports readiness is
    /// retried in the background, and after the last attempt the app runs as
    /// it did before a reaper existed. It does no journal or process work
    /// while the host is alive.
    @discardableResult
    func installCrashReaper(_ install: CrashReaperInstall = .init()) -> Task<Bool, Never> {
        Task.detached(priority: .utility) {
            for delay in [0] + install.retryDelays {
                if delay > 0 { try? await Task.sleep(for: .seconds(delay)) }
                if await Self.performBlockingCleanup({ self.startCrashReaper(install) }) { return true }
            }
            Logger(subsystem: "io.github.abgitdev.llmmini", category: "process-lifecycle")
                .warning("Crash reaper unavailable after \(install.retryDelays.count + 1) attempts")
            return false
        }
    }

    private func startCrashReaper(_ install: CrashReaperInstall) -> Bool {
        let (installed, origin, journal) = lock.withLock {
            (crashReaper?.identity.matches() == true, coalition?.app, storageURL)
        }
        if installed { return true }
        guard let origin, let journal else { return false }
        let process = Process()
        let ready = Pipe()
        process.executableURL = OwnedProcessLaunchGate.helperURL
        process.arguments = ["--reap-after-host-exit", String(origin.pid),
            String(origin.startSeconds), String(origin.startMicroseconds), journal.path]
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = ready
        process.standardError = FileHandle.nullDevice
        process.environment = ["PATH": "/usr/bin:/bin"]
        do { try install.spawn(process) }
        catch { return false }
        defer {
            try? ready.fileHandleForWriting.close()
            try? ready.fileHandleForReading.close()
        }
        guard Self.readsReadiness(ready.fileHandleForReading.fileDescriptor, within: install.readinessSeconds),
              let identity = Identity.capture(process.processIdentifier) else {
            if process.isRunning { process.terminate() }
            return false
        }
        return lock.withLock {
            if crashReaper?.identity.matches() == true {
                process.terminate()
                return true
            }
            crashReaper = (process, identity)
            return true
        }
    }

    /// One byte within the limit. An interrupted wait resumes with the time left.
    private static func readsReadiness(_ descriptor: Int32, within seconds: TimeInterval) -> Bool {
        let deadline = ProcessInfo.processInfo.systemUptime + seconds
        while true {
            let remaining = deadline - ProcessInfo.processInfo.systemUptime
            guard remaining > 0 else { return false }
            var event = pollfd(fd: descriptor, events: Int16(POLLIN), revents: 0)
            let result = poll(&event, 1, Int32((remaining * 1_000).rounded(.up)))
            if result < 0, errno == EINTR { continue }
            guard result > 0 else { return false }
            var status: UInt8 = 0
            let count = Darwin.read(descriptor, &status, 1)
            if count < 0, errno == EINTR { continue }
            return count == 1 && status == 1
        }
    }
#else
    /// After the host exits the reaper signals only what the journal names:
    /// recorded birth identities and processes carrying a recorded launch
    /// marker. It never sweeps the host's coalition, where the relaunch or
    /// update hand-off helper lives.
    static func reapAfterHostExit(at url: URL, origin: Identity) -> Bool {
        // The exit event can arrive just before the host's birth identity
        // stops matching. A host still alive after a second is not ours to
        // clean up after: never signal on behalf of a running incarnation.
        let deadline = ProcessInfo.processInfo.systemUptime + 1
        while origin.matches() {
            guard ProcessInfo.processInfo.systemUptime < deadline else { return false }
            Thread.sleep(forTimeInterval: 0.02)
        }
        do {
            // A replacement host may already have recovered or replaced the
            // journal. Never change its journal or signal for another host.
            guard let journal = try readJournal(at: url), let stamp = journal.coalition,
                  stamp.app == origin, stamp.bootSession == ResourceCoalition.bootSession() else { return true }
            let registry = TerminalBackgroundProcesses()
            registry.records.formUnion(journal.records)
            registry.launches.formUnion(journal.launches ?? [])
            return registry.terminate(matching: { _ in true })
        } catch { return false }
    }
#endif

    /// Called synchronously before GitChildControl relinquishes the command.
    /// A Stop/Delete/Quit fence also covers a handoff arriving after its snapshot.
    @discardableResult
    func retain(_ identities: [Identity], owner: Owner, launchToken: UUID? = nil) -> Bool {
        var rejected = Set<Record>()
        let scope = lock.withLock { () -> CleanupScope? in
#if DEBUG
            traceForTesting("retain owner=\(owner) identities=\(identities)")
#endif
            pruneLocked()
            for identity in identities where identity.matches() && !abandonedIdentities.contains(identity) {
                if Identity.info(identity.pid)?.pbi_ppid == UInt32(getpid()) { directChildren.insert(identity) }
                let record = Record(sessionID: sessionID, owner: owner, identity: identity, launchToken: launchToken)
                if records.count < Self.maximumRecords { records.insert(record) }
                else { rejected.insert(record) }
            }
            if closing || stoppedRuns.contains(owner.runID) || deletedChats.contains(owner.chat) {
                rejected.formUnion(records.filter { $0.owner == owner })
            }
            if !persistLocked() { rejected.formUnion(records.filter { $0.owner == owner }) }
            // Publish residuals and capture their cleanup incarnation in
            // one critical section; a delayed handoff cannot adopt new work.
            pending.formUnion(rejected)
            let scope = rejected.isEmpty ? nil : cleanupScopeLocked(extra: rejected) { $0 == owner }
            startMonitoringLocked()
            return scope
        }
        if let scope { return terminate(extra: rejected, scope: scope) }
        return true
    }

    @discardableResult
    func stop(runID: UUID, taskID: UUID? = nil, fenceFutureLaunches: Bool = true) -> Task<Bool, Never> {
        let scope = lock.withLock {
            if fenceFutureLaunches { stoppedRuns.insert(runID) }
            let scope = cleanupScopeLocked { $0.runID == runID || (taskID != nil && $0.taskID == taskID) }
#if DEBUG
            traceForTesting("stop run=\(runID) epochs=\(scope.epochs) launches=\(scope.launches)")
#endif
            return scope
        }
        return cleanupTask(scope)
    }

    /// Canonical deletion is synchronous, including completed runs that no
    /// controller owns any longer. The deadline is shared by the whole batch.
    @discardableResult
    func delete(chats: Set<Chat>) -> Bool {
        let scope = lock.withLock {
            deletedChats.formUnion(chats)
            return cleanupScopeLocked { chats.contains($0.chat) }
        }
        return terminate(scope: scope)
    }

    @discardableResult
    func eraseAll() -> Bool {
        let scope = lock.withLock {
            let owners = Set(records.union(pending).map(\.owner)).union(launches.map(\.owner))
            deletedChats.formUnion(owners.map(\.chat))
            stoppedRuns.formUnion(owners.map(\.runID))
            return cleanupScopeLocked { _ in true }
        }
        return terminate(scope: scope)
    }

    @discardableResult
    func shutdown() -> Task<Bool, Never> {
        let scope = lock.withLock {
            closing = true
            return cleanupScopeLocked { _ in true }
        }
        return cleanupTask(scope)
    }

    private func cleanupTask(_ scope: CleanupScope) -> Task<Bool, Never> {
        Task.detached(priority: .utility) {
            await Self.performBlockingCleanup {
#if DEBUG
                self.cleanupWorkerStartedForTesting?()
#endif
                return self.terminate(scope: scope)
            }
        }
    }

    private static func performBlockingCleanup<Value: Sendable>(_ operation: @escaping @Sendable () -> Value) async -> Value {
        await withCheckedContinuation { continuation in
            cleanupQueue.async { continuation.resume(returning: operation()) }
        }
    }

    func cancelShutdown() { lock.withLock { closing = false } }

    private func startMonitoringLocked() {
#if !LLMINI_PROCESS_REAPER
#if DEBUG
        guard automaticMonitoringEnabledForTesting else { return }
#endif
        let stopping = !stoppingOwners.isEmpty || !stoppingLaunches.isEmpty
        guard !records.isEmpty || !pending.isEmpty || !finishedLaunches.isEmpty || stopping else {
            monitor?.cancel()
            monitor = nil
            return
        }
        let interval: DispatchTimeInterval = .milliseconds(stopping ? 100 : 1_500)
        let leeway: DispatchTimeInterval = .milliseconds(stopping ? 25 : 200)
        if let monitor {
            guard monitorIsStopping != stopping else { return }
            monitorIsStopping = stopping
            monitor.schedule(deadline: .now() + interval, repeating: interval, leeway: leeway)
        } else {
            // The monitor joins residual work itself, so it shares the queue
            // every other blocking join runs on.
            let timer = DispatchSource.makeTimerSource(queue: Self.cleanupQueue)
            timer.setEventHandler { [weak self] in self?.monitorOnce() }
            timer.schedule(deadline: .now() + interval, repeating: interval, leeway: leeway)
            monitorIsStopping = stopping
            monitor = timer
            timer.activate()
        }
#endif
    }

    private func monitorOnce() {
        let idle = self.lock.withLock {
#if DEBUG
            self.monitorTicksForTesting += 1
#endif
            return Set(self.finishedLaunches.filter { launch in
                self.stoppingOwners[launch.owner] == nil && !self.stoppingLaunches.contains(launch) &&
                !self.records.union(self.pending).contains { $0.launchToken == launch.token && $0.identity.matches() }
            })
        }
        let scanned = self.discoverLaunches(idle)
        let (cleanup, scope, launchesToRetry) = self.lock.withLock { () -> (Set<Record>, CleanupScope, Set<Launch>) in
            for launch in idle where scanned && !self.stoppingLaunches.contains(launch)
                && !self.records.union(self.pending).contains(where: { $0.launchToken == launch.token && $0.identity.matches() }) {
                let now = ProcessInfo.processInfo.systemUptime
                if let since = self.emptyLaunchSince[launch], now - since >= 0.1 {
#if DEBUG
                    self.traceForTesting("retire-empty token=\(launch.token)")
#endif
                    self.launches.remove(launch); self.finishedLaunches.remove(launch); self.rootsObserved.remove(launch.token)
                    self.emptyLaunchSince[launch] = nil
                } else { self.emptyLaunchSince[launch] = now }
            }
            self.refreshLocked(until: ProcessInfo.processInfo.systemUptime + 0.025)
            let saved = self.persistLocked()
            let targetedTokens = Set(self.stoppingLaunches.map(\.token))
            let unscopedPending = self.pending.filter { $0.launchToken.map { !targetedTokens.contains($0) } ?? true }
            let cleanup = saved ? unscopedPending.union(self.records.filter {
                self.closing || self.stoppingOwners[$0.owner] != nil || self.stoppedRuns.contains($0.owner.runID) || self.deletedChats.contains($0.owner.chat)
            }) : self.records.union(self.pending)
            let owners = Set(cleanup.map(\.owner)).union(self.launches.filter { self.stoppingOwners[$0.owner] != nil }.map(\.owner))
            let scope = self.cleanupScopeLocked(extra: cleanup) { owners.contains($0) }
            return (cleanup, scope, self.stoppingLaunches.subtracting(scope.launches))
        }
#if DEBUG
        if !scope.epochs.isEmpty { monitorCleanupCapturedForTesting?() }
#endif
        if !scope.epochs.isEmpty { _ = self.terminate(extra: cleanup, scope: scope) }
        for launch in launchesToRetry {
            _ = self.terminate(scope: CleanupScope(epochs: [:], launches: [launch], launchOnly: launch))
        }
    }

    private func pruneLocked(until deadline: TimeInterval = .infinity) {
        signalBackoffs = signalBackoffs.filter { $0.key.matches() }
        abandonedIdentities = abandonedIdentities.filter { identity in
            if identity.matches() { return true }
            reap(identity)
            return directChildren.contains(identity)
        }
        records = records.filter { record in
            if ProcessInfo.processInfo.systemUptime >= deadline { return true }
            if record.identity.matches() { return true }
            reap(record.identity)
            return directChildren.contains(record.identity)
        }
        pending = pending.filter { record in
            if ProcessInfo.processInfo.systemUptime >= deadline { return true }
            if record.identity.matches() { return true }
            reap(record.identity)
            return directChildren.contains(record.identity)
        }
        if records.isEmpty && pending.isEmpty && finishedLaunches.isEmpty && stoppingLaunches.isEmpty
            && !launches.contains(where: { stoppingOwners[$0.owner] != nil }) { monitor?.cancel(); monitor = nil }
    }

    private func refreshLocked(until deadline: TimeInterval = .infinity) {
        pruneLocked(until: deadline)
        var queue = Array(records.union(pending))
        var seen = Set(queue.map(\.identity))
        while let parent = queue.popLast(), seen.count < 100_000,
              ProcessInfo.processInfo.systemUptime < deadline {
            guard parent.identity.matches() else { continue }
            var pids = [pid_t](repeating: 0, count: 1_024)
            let count = pids.withUnsafeMutableBytes {
                proc_listchildpids(parent.identity.pid, $0.baseAddress, Int32($0.count))
            }
            guard count > 0 else { continue }
            for pid in pids.prefix(min(Int(count), pids.count)) {
                if ProcessInfo.processInfo.systemUptime >= deadline { break }
                guard let child = Identity.capture(pid), !seen.contains(child), !abandonedIdentities.contains(child),
                      let info = Identity.info(pid), info.pbi_ppid == UInt32(parent.identity.pid),
                      parent.identity.matches(), child.matches() else { continue }
                let record = Record(sessionID: parent.sessionID, owner: parent.owner, identity: child,
                    launchToken: parent.launchToken)
                seen.insert(child)
                if records.count < Self.maximumRecords { records.insert(record) }
                else { pending.insert(record) }
                queue.append(record)
                if seen.count == 100_000 { break }
            }
        }
    }

    /// Aggregate grace/escalation is bounded, independent of process/run count.
    /// Reparented descendants are reaped by launchd; waitpid joins any children
    /// still belonging to us. A zombie is never mistaken for a running process.
    private func terminate(extra: Set<Record> = [], matching: (Owner) -> Bool) -> Bool {
        let scope = lock.withLock { cleanupScopeLocked(extra: extra, matching: matching) }
        return terminate(extra: extra, scope: scope)
    }

    private func terminate(extra: Set<Record> = [], scope: CleanupScope) -> Bool {
#if DEBUG
        // The test can delay execution after intent capture without spending
        // the production cleanup budget while its interleaving is arranged.
        cleanupSelectionCapturedForTesting?()
#endif
#if DEBUG
        traceForTesting("cleanup-start epochs=\(scope.epochs) launches=\(scope.launches)")
        defer { traceForTesting("cleanup-end epochs=\(scope.epochs) snapshot=\(snapshot)") }
#endif
        let start = ProcessInfo.processInfo.systemUptime
        let termUntil = start + 0.25, deadline = start + 1.5
        var owned = extra
        var emptyPasses = 0
        var abandoned = false
        let selected = scope.launches
        // Called only while holding lock. An old scope never selects a new
        // command or clears a newer Stop fence for the same Owner value.
        func matching(_ owner: Owner) -> Bool { isCurrentLocked(scope, owner: owner) }
        func matchingRecord(_ record: Record) -> Bool {
            matching(record.owner) && (scope.launchOnly.map { record.launchToken == $0.token } ?? true)
        }
        func retired() -> Bool {
            if let launch = scope.launchOnly { return !matching(launch.owner) }
            return !scope.epochs.isEmpty && !scope.epochs.keys.contains(where: matching)
        }
        if lock.withLock({ retired() }) { return true }
        if selected.isEmpty, extra.isEmpty,
           lock.withLock({ !records.union(pending).contains(where: matchingRecord) }) {
            return lock.withLock { persistLocked() }
        }
        if lock.withLock({ cleanupIsDelayedLocked(records.union(pending).filter(matchingRecord)) }) {
            return false
        }
        let initialScanComplete = discoverLaunches(selected, until: deadline)
        repeat {
            let remaining = deadline - ProcessInfo.processInfo.systemUptime
            guard remaining > 0, lock.lock(before: Date(timeIntervalSinceNow: remaining)) else { return false }
            if retired() { lock.unlock(); return true }
            refreshLocked(until: deadline)
            owned.formUnion(records.union(pending).filter(matchingRecord))
            // Live residuals already remain in records/pending for retries.
            // Another cleanup may have retired births in our local snapshot;
            // never restore those quiescent records to global ownership.
            _ = persistLocked()
            lock.unlock()
            let signal = ProcessInfo.processInfo.systemUptime < termUntil ? SIGTERM : SIGKILL
            for record in owned {
                guard ProcessInfo.processInfo.systemUptime < deadline else { return false }
                let identity = record.identity
                abandoned = signalForCleanup(signal, identity: identity) || abandoned
                reap(identity)
            }
            let survivors = owned.filter { !quiescent($0.identity) }
            if survivors.isEmpty, ProcessInfo.processInfo.systemUptime < deadline {
                guard initialScanComplete || ProcessInfo.processInfo.systemUptime < deadline else { return false }
                guard discoverLaunches(selected, until: deadline) else { return false }
                let complete = lock.withLock { () -> Bool in
                    if retired() { return true }
                    let late = records.union(pending).filter { matchingRecord($0) && $0.identity.matches() }
                    if !late.isEmpty { emptyPasses = 0; pending.formUnion(late); return false }
                    emptyPasses += 1
                    guard emptyPasses >= 2 else { return false }
                    let currentSelected = selected.filter { matching($0.owner) && launches.contains($0) }
                    launches.subtract(currentSelected)
                    rootsObserved.subtract(currentSelected.map(\.token))
                    finishedLaunches.subtract(currentSelected)
                    for launch in currentSelected { emptyLaunchSince[launch] = nil }
                    pruneLocked(until: deadline)
                    guard persistLocked() else {
                        launches.formUnion(currentSelected)
                        startMonitoringLocked()
                        return false
                    }
                    stoppingLaunches.subtract(currentSelected)
                    if scope.launchOnly == nil { stoppingOwners = stoppingOwners.filter { !matching($0.key) } }
                    startMonitoringLocked()
                    return true
                }
                if complete { return !abandoned }
            } else if lock.withLock({ cleanupIsDelayedLocked(survivors) }) {
                return false
            }
            Thread.sleep(forTimeInterval: 0.01)
        } while ProcessInfo.processInfo.systemUptime < deadline
        return false
    }

    private func cleanupIsDelayedLocked(_ targets: Set<Record>) -> Bool {
        let now = ProcessInfo.processInfo.systemUptime
        return !targets.isEmpty && targets.allSatisfy { (signalBackoffs[$0.identity]?.retryAt ?? 0) > now }
    }

    /// Returns true only when this attempt exhausted the permission retries.
    private func signalForCleanup(_ signal: Int32, identity: Identity) -> Bool {
        lock.withLock {
            let now = ProcessInfo.processInfo.systemUptime
            guard !abandonedIdentities.contains(identity), identity.matches(),
                  (signalBackoffs[identity]?.retryAt ?? 0) <= now else { return false }
            let result = sendSignal(signal, to: identity.pid)
            let denied = result < 0 && errno == EPERM
#if DEBUG
            traceForTesting("signal identity=\(identity) signal=\(signal) result=\(result)")
#endif
            guard denied else {
                signalBackoffs[identity] = nil
                return false
            }
            let attempts = (signalBackoffs[identity]?.attempts ?? 0) + 1
            if attempts < 3 {
                signalBackoffs[identity] = SignalBackoff(attempts: attempts, retryAt: now + Double(attempts))
                return false
            }
            signalBackoffs[identity] = nil
            abandonedIdentities.insert(identity)
            records = records.filter { $0.identity != identity }
            pending = pending.filter { $0.identity != identity }
            Logger(subsystem: "io.github.abgitdev.llmmini", category: "process-lifecycle")
                .warning("Dropping process \(identity.pid, privacy: .public) after \(attempts) signal attempts returned EPERM")
            return true
        }
    }

    private func sendSignal(_ signal: Int32, to pid: pid_t) -> Int32 {
#if DEBUG
        if let signalForTesting { return signalForTesting(pid, signal) }
#endif
        return Darwin.kill(pid, signal)
    }

    private func quiescent(_ identity: Identity) -> Bool {
        lock.withLock {
            abandonedIdentities.contains(identity) || (!identity.matches() && !directChildren.contains(identity))
        }
    }

    private func reap(_ identity: Identity) {
        lock.withLock {
            // A direct child is claimed while its birth and parent are live.
            // Darwin may stop returning BSD info once it is a zombie. Its PID
            // cannot be recycled until waitpid consumes that exclusive child.
            guard directChildren.contains(identity) else { return }
            if let info = Identity.info(identity.pid),
               info.pbi_start_tvsec != identity.startSeconds || info.pbi_start_tvusec != identity.startMicroseconds {
                directChildren.remove(identity)
                return
            }
            var status: Int32 = 0
            let result = waitpid(identity.pid, &status, WNOHANG)
            if result == identity.pid || (result < 0 && errno == ECHILD) { directChildren.remove(identity) }
        }
    }

    private func persistLocked() -> Bool {
        guard let storageURL else { return true }
        do {
            if records.isEmpty && pending.isEmpty && launches.isEmpty && coalition == nil {
                if FileManager.default.fileExists(atPath: storageURL.path) { try FileManager.default.removeItem(at: storageURL) }
                lastPersistedRecords = nil
                return true
            }
            let all = records.union(pending)
            if lastPersistedRecords == all, lastPersistedLaunches == launches, lastPersistedCoalition == coalition, FileManager.default.fileExists(atPath: storageURL.path) { return true }
            guard all.count <= Self.maximumRecords else { return false }
            let ordered = all.sorted {
                if $0.identity.pid != $1.identity.pid { return $0.identity.pid < $1.identity.pid }
                if $0.identity.startSeconds != $1.identity.startSeconds { return $0.identity.startSeconds < $1.identity.startSeconds }
                if $0.identity.startMicroseconds != $1.identity.startMicroseconds { return $0.identity.startMicroseconds < $1.identity.startMicroseconds }
                if $0.owner.runID != $1.owner.runID { return $0.owner.runID.uuidString < $1.owner.runID.uuidString }
                return $0.sessionID.uuidString < $1.sessionID.uuidString
            }
            let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
            let data = try encoder.encode(Journal(version: 1, records: ordered, launches: Array(launches), coalition: coalition))
            guard data.count <= Self.maximumJournalBytes else { return false }
            try FileManager.default.createDirectory(at: storageURL.deletingLastPathComponent(), withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700])
            try data.write(to: storageURL, options: [.atomic, .completeFileProtectionUnlessOpen])
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: storageURL.path)
            lastPersistedRecords = all
            lastPersistedLaunches = launches
            lastPersistedCoalition = coalition
            return true
        } catch { return false }
    }
}


/// Supplement birth-checked ancestry with an exact inherited launch marker.
/// No command arguments or other environment values are retained/published.
/// This is lifecycle bookkeeping for cooperative child programs, not a sandbox
/// against code deliberately stripping its environment and hiding its lineage.
private enum ProcessLaunchDiscovery {
    static func members(tokens: Set<String>, until deadline: TimeInterval, diagnosticGroups: Set<pid_t> = []) -> (members: [(TerminalBackgroundProcesses.Identity, String)], complete: Bool, observations: [String]) {
#if DEBUG
        var observations: [String] = []
#else
        let observations: [String] = []
#endif
        let capacity = proc_listallpids(nil, 0)
        guard capacity > 0 else { return ([], false, observations) }
        var pids = [pid_t](repeating: 0, count: Int(capacity) + 256)
        let count = pids.withUnsafeMutableBytes { proc_listallpids($0.baseAddress, Int32($0.count)) }
        var result: [(TerminalBackgroundProcesses.Identity, String)] = []
        var bytes = [UInt8](repeating: 0, count: 512 * 1024)
        guard count >= 0, Int(count) < pids.count else { return ([], false, observations) }
        for pid in pids.prefix(max(0, min(Int(count), pids.count))) {
            guard ProcessInfo.processInfo.systemUptime < deadline else { return (result, false, observations) }
            guard let identity = TerminalBackgroundProcesses.Identity.capture(pid),
                  let info = TerminalBackgroundProcesses.Identity.info(pid), info.pbi_uid == getuid() else { continue }
            errno = 0
            let observedToken = token(pid: pid, bytes: &bytes)
#if DEBUG
            if diagnosticGroups.contains(pid_t(info.pbi_pgid)) || diagnosticGroups.contains(pid) {
                observations.append("identity=\(identity) parent=\(info.pbi_ppid) token=\(observedToken ?? "nil") errno=\(errno)")
            }
#endif
            guard let token = observedToken, tokens.contains(token), identity.matches() else { continue }
            result.append((identity, token))
        }
        return (result, true, observations)
    }

    private static func token(pid: pid_t, bytes: inout [UInt8]) -> String? {
        var mib: [Int32] = [CTL_KERN, KERN_PROCARGS2, pid]
        var size = bytes.count
        guard sysctl(&mib, UInt32(mib.count), &bytes, &size, nil, 0) == 0,
              size >= MemoryLayout<Int32>.size else { return nil }
        let argc = bytes.withUnsafeBytes { $0.loadUnaligned(as: Int32.self) }
        guard argc >= 0, argc <= 65_536 else { return nil }
        var cursor = MemoryLayout<Int32>.size
        func skipString() -> Bool {
            while cursor < size && bytes[cursor] != 0 { cursor += 1 }
            guard cursor < size else { return false }
            cursor += 1
            return true
        }
        guard skipString() else { return nil } // executable path
        while cursor < size && bytes[cursor] == 0 { cursor += 1 }
        for _ in 0..<argc { guard skipString() else { return nil } }
        let prefix = Array("LLMINI_PROCESS_OWNER=".utf8)
        while cursor < size, bytes[cursor] != 0 {
            let start = cursor
            guard skipString() else { return nil }
            let entry = bytes[start..<(cursor - 1)]
            if entry.starts(with: prefix) {
                let value = String(decoding: entry.dropFirst(prefix.count), as: UTF8.self)
                return UUID(uuidString: value)?.uuidString
            }
        }
        return nil
    }
}


/// Foundation owns reaping. Register before run(), then await its termination
/// callback rather than moving waitUntilExit's private run loop across Swift
/// executor threads. The callback also settles an exit that precedes wait().
final class FoundationProcessExit: @unchecked Sendable {
    private let group = DispatchGroup()
    private let lock = NSLock()
    private var completed = false
    init() { group.enter() }
    deinit { signal() }
    func signal() {
        lock.withLock {
            guard !completed else { return }
            completed = true
            group.leave()
        }
    }
    func wait() async {
        await withCheckedContinuation { continuation in
            group.notify(queue: .global(qos: .utility)) { continuation.resume() }
        }
    }
    func wait(seconds: TimeInterval) -> Bool { group.wait(timeout: .now() + seconds) == .success }
}


#if !LLMINI_PROCESS_REAPER
/// The bundled helper waits for one byte before exec. The host can therefore
/// persist the exact root birth/group before any approved startup code runs;
/// a fast launcher cannot disappear between Process.run and observation.
enum OwnedProcessLaunchGate {
    static var helperURL: URL { Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/LLMiniGitSandboxHelper") }
    static func prepare(_ process: Process) throws {
        guard let executable = process.executableURL else { throw POSIXError(.ENOENT) }
        let helper = helperURL
        guard FileManager.default.isExecutableFile(atPath: helper.path) else { throw POSIXError(.ENOENT) }
#if DEBUG
        // The test host's helper exec exception must not remove preference
        // isolation from an MCP/runtime child after the handshake.
        let inherited = ProcessInfo.processInfo.environment
        if AppLaunchPolicy.isIsolatedTestHost(environment: inherited), inherited["LLMINI_TEST_PREF_ISOLATION"] == "1" {
            for key in ["LLMINI_TEST_HOST", "LLMINI_TEST_PREF_ISOLATION", "LLMINI_TEST_FS_SANDBOX_PROFILE", "HOME", "CFFIXED_USER_HOME"] {
                if let value = inherited[key] { process.environment?[key] = value }
            }
        }
#endif
        process.arguments = ["--owned-exec", executable.path] + (process.arguments ?? [])
        process.executableURL = helper
    }

    static func release(to handle: FileHandle) throws {
        let fd = handle.fileDescriptor, flags = fcntl(handle.fileDescriptor, F_GETFL)
        guard flags >= 0, fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0,
              fcntl(fd, F_SETNOSIGPIPE, 1) == 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        defer { _ = fcntl(fd, F_SETFL, flags) }
        var byte: UInt8 = 0
        guard Darwin.write(fd, &byte, 1) == 1 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    }
}

#endif
