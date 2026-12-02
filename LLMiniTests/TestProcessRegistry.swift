import AppKit
import Darwin
import Foundation
import XCTest
@testable import LLMini

/// Physical tests use explicitly selected local fixtures; no machine-specific defaults.
enum PhysicalTestPaths {
    static func required(_ key: String, environment: [String: String]) throws -> URL {
        guard let path = environment[key], !path.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw XCTSkip("Set \(key) to an absolute local fixture path for this physical test")
        }
        guard path.hasPrefix("/"), path == path.trimmingCharacters(in: .whitespacesAndNewlines) else {
            throw NSError(domain: "PhysicalTestPaths", code: 1,
                userInfo: [NSLocalizedDescriptionKey: "\(key) must be an absolute local fixture path"])
        }
        return URL(fileURLWithPath: path).standardizedFileURL
    }

    static func package(named name: String, environment: [String: String]) throws -> URL {
        try required("LLMINI_TEST_MODELS_ROOT", environment: environment)
            .appendingPathComponent(name, isDirectory: true)
    }
}

/// Test-only ownership. A Process is registered before spawn; its immutable
/// kernel birth is captured as soon as it starts, before fixture validation.
final class TestProcessLease: @unchecked Sendable {
    private let lock = NSRecursiveLock()
    private let cleanupLock = NSLock()
    private var process: Process?
    private var application: NSRunningApplication?
    private var roots = Set<MCPProcessTree.Identity>()
    private var members = Set<MCPProcessTree.Identity>()
    private var captured = false
    private let reapRawChild: Bool
    private let rawPID: pid_t?
    private var rawJoined = false
    private let applicationLaunch: TestApplicationLaunchScope?

    init(process: Process? = nil, application: NSRunningApplication? = nil, pid: pid_t? = nil, identity: MCPProcessTree.Identity? = nil, applicationLaunch: TestApplicationLaunchScope? = nil) {
        self.process = process; self.application = application; self.reapRawChild = pid != nil; self.rawPID = pid; self.applicationLaunch = applicationLaunch
        if let identity { roots.insert(identity); members.insert(identity); captured = true }
        if let pid, let identity = Self.captureIncludingZombie(pid) {
            roots.insert(identity); members.insert(identity); captured = true
        }
        refresh()
    }

    func refresh() {
        applicationLaunch?.refresh()
        lock.withLock {
            if !captured {
                let pid = process?.processIdentifier ?? application?.processIdentifier ?? 0
                if pid > 1, process?.isRunning != false, application?.isTerminated != true, let identity = MCPProcessTree.identity(of: pid) {
                    roots.insert(identity); members.insert(identity); captured = true
                }
            }
            for root in roots { members.formUnion(MCPProcessTree.descendants(of: root, limit: 8192)) }
        }
    }

    private static func captureIncludingZombie(_ pid: pid_t) -> MCPProcessTree.Identity? {
        guard pid > 1 else { return nil }
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size else { return nil }
        return .init(pid: pid, startMicroseconds: UInt64(info.pbi_start_tvsec) * 1_000_000 + UInt64(info.pbi_start_tvusec))
    }

    private static func matchesIncludingZombie(_ identity: MCPProcessTree.Identity) -> Bool {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(identity.pid, PROC_PIDTBSDINFO, 0, &info, size) == size else {
            // Unknown/denied identity is unresolved, never proof of absence.
            return Darwin.kill(identity.pid, 0) == 0 || errno != ESRCH
        }
        return UInt64(info.pbi_start_tvsec) * 1_000_000 + UInt64(info.pbi_start_tvusec) == identity.startMicroseconds
    }

    var survivors: [pid_t] {
        refresh()
        return lock.withLock {
            (members.filter { Self.matchesIncludingZombie($0) }.map(\.pid) + (applicationLaunch?.survivors ?? [])).sorted()
        }
    }

    /// Detached cleanup cannot inherit the failed test's cancellation.
    func cleanup() async -> Bool { await Task.detached { self.cleanupSynchronously() }.value }

    func cleanupSynchronously() -> Bool {
        cleanupLock.lock(); defer { cleanupLock.unlock() }
        let (process, application) = lock.withLock { (self.process, self.application) }
        refresh()
        if let application, !application.isTerminated { _ = application.terminate() }
        let launchJoined = applicationLaunch?.cleanupSynchronously() ?? true
        let start = ProcessInfo.processInfo.systemUptime
        // Signal exact births only. A Process handle remains authoritative if
        // the kernel identity query failed immediately after its own spawn.
        repeat {
            refresh()
            let signal = ProcessInfo.processInfo.systemUptime - start < 0.25 ? SIGTERM : SIGKILL
            let targets = lock.withLock { members }
            for member in targets where MCPProcessTree.identity(of: member.pid) == member {
                _ = Darwin.kill(member.pid, signal)
            }
            if !lock.withLock({ captured }), let process, process.isRunning {
                if signal == SIGTERM { process.terminate() }
                else { _ = Darwin.kill(process.processIdentifier, SIGKILL) }
            }
            if reapRawChild, let rawPID, !rawJoined {
                var status: Int32 = 0
                let result = waitpid(rawPID, &status, WNOHANG)
                if result == rawPID { rawJoined = true }
                else if result < 0 && errno == ECHILD {
                    rawJoined = lock.withLock({ captured }) || (Darwin.kill(rawPID, 0) < 0 && errno == ESRCH)
                }
                else if result == 0, !lock.withLock({ captured }) {
                    // An unreaped direct child cannot recycle its PID.
                    _ = Darwin.kill(rawPID, signal)
                }
            }
            if !lock.withLock({ captured }), let application, !application.isTerminated, signal == SIGKILL {
                _ = application.forceTerminate()
            }
            if survivors.isEmpty, process?.isRunning != true, application?.isTerminated != false, !reapRawChild || rawJoined { break }
            Thread.sleep(forTimeInterval: 0.02)
        } while ProcessInfo.processInfo.systemUptime - start < 5
        // isRunning is Foundation's exit/reap observation. Kernel absence
        // below also proves no zombie remains. waitUntilExit can wait forever
        // on an unrelated launch-thread run loop even after that observation.
        let joined = launchJoined && survivors.isEmpty && process?.isRunning != true && application?.isTerminated != false && (!reapRawChild || rawJoined)
        if joined { lock.withLock { self.process = nil; self.application = nil } }
        return joined
    }
}

/// A prelaunch lease for the exact private test bundle passed to /usr/bin/open.
/// Its new app may register with LaunchServices before the readiness receipt.
final class TestApplicationLaunchScope: @unchecked Sendable {
    private let lock = NSRecursiveLock()
    private let url: URL
    private let existing: Set<pid_t>
    private let start = Date()
    private var applications: [pid_t: TestProcessLease] = [:]
    private var closed = false

    init(url: URL) {
        self.url = url.standardizedFileURL.resolvingSymlinksInPath()
        existing = Set(NSWorkspace.shared.runningApplications.map(\.processIdentifier))
    }
    func refresh() {
        lock.withLock {
            guard !closed else { return }
            for app in NSWorkspace.shared.runningApplications where !existing.contains(app.processIdentifier) {
                guard !app.isTerminated, app.bundleURL?.standardizedFileURL.resolvingSymlinksInPath() == url,
                      let launched = app.launchDate, launched >= start.addingTimeInterval(-1),
                      applications[app.processIdentifier] == nil else { continue }
                applications[app.processIdentifier] = TestProcessLease(application: app)
            }
        }
    }
    var survivors: [pid_t] { lock.withLock { applications.values.flatMap(\.survivors) } }
    func cleanupSynchronously() -> Bool {
        let deadline = ProcessInfo.processInfo.systemUptime + 0.5
        var joined = true
        repeat {
            refresh()
            for lease in lock.withLock({ Array(applications.values) }) {
                if !lease.cleanupSynchronously() { joined = false }
            }
            Thread.sleep(forTimeInterval: 0.02)
        } while ProcessInfo.processInfo.systemUptime < deadline
        lock.withLock { closed = true }
        return joined && survivors.isEmpty
    }
}

/// One observer covers private runtime launches as well as explicitly leased
/// Processes/apps. No process is selected by executable or bundle name.
final class TestProcessRegistry: NSObject, XCTestObservation, @unchecked Sendable {
    static let shared = TestProcessRegistry()
    private let lock = NSRecursiveLock()
    private var leases: [TestProcessLease] = []
    private var allLeases: [TestProcessLease] = []
    private var baseline = Set<MCPProcessTree.Identity>()
    private var scopeMembers = Set<MCPProcessTree.Identity>()
    private var active = false
    private var timer: DispatchSourceTimer?
    private var registeredCount = 0

    private override init() {
        super.init()
        XCTestObservationCenter.shared.addTestObserver(self)
    }
    func install() {}

    @discardableResult func register(_ process: Process) -> TestProcessLease {
        append(TestProcessLease(process: process))
    }
    @discardableResult func register(_ application: NSRunningApplication) -> TestProcessLease {
        append(TestProcessLease(application: application))
    }
    @discardableResult func register(pid: pid_t) -> TestProcessLease { append(TestProcessLease(pid: pid)) }
    @discardableResult func registerApplicationLaunch(at url: URL) -> TestProcessLease {
        append(TestProcessLease(applicationLaunch: TestApplicationLaunchScope(url: url)))
    }
    private func append(_ lease: TestProcessLease) -> TestProcessLease {
        lock.withLock { leases.append(lease); allLeases.append(lease); registeredCount += 1 }
        return lease
    }
    private func descendants() -> Set<MCPProcessTree.Identity> {
        guard let root = MCPProcessTree.identity(of: getpid()) else { return [] }
        return Set(MCPProcessTree.descendants(of: root, limit: 8192))
    }
    private func refresh() {
        lock.withLock {
            guard active else { return }
            scopeMembers.formUnion(descendants().subtracting(baseline))
            for lease in leases { lease.refresh() }
        }
    }
    func testCaseWillStart(_ testCase: XCTestCase) {
        testCase.addTeardownBlock {
            let survivors = await Task.detached { self.finishScope() }.value
            XCTAssertTrue(survivors.isEmpty, "Owned test processes survived teardown: \(survivors)")
        }
        lock.withLock {
            baseline = descendants(); scopeMembers = []; active = true
            let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .utility))
            timer.schedule(deadline: .now(), repeating: .milliseconds(10))
            timer.setEventHandler { [weak self] in self?.refresh() }
            self.timer = timer; timer.resume()
        }
    }
    private func finishScope() -> [pid_t] {
        refresh()
        let owned: [TestProcessLease] = lock.withLock {
            active = false; timer?.cancel(); timer = nil
            let implicit = scopeMembers.map { TestProcessLease(identity: $0) }
            let result = leases + implicit
            allLeases.append(contentsOf: implicit); leases = []; scopeMembers = []
            return result
        }
        // Keep unknown cleanup failures visible even if no birth could be read.
        return owned.reversed().flatMap { lease -> [pid_t] in
            if lease.cleanupSynchronously() { return [] }
            let pids = lease.survivors
            return pids.isEmpty ? [-1] : pids
        }
    }
    func testCaseDidFinish(_ testCase: XCTestCase) {
        let survivors = finishScope()
        if !survivors.isEmpty {
            testCase.record(XCTIssue(type: .assertionFailure,
                compactDescription: "Owned test processes survived fallback cleanup: \(survivors)"))
        }
    }
    func testBundleDidFinish(_ testBundle: Bundle) {
        let survivors = lock.withLock { allLeases.flatMap(\.survivors) }
        print("TEST PROCESS GUARD registered=\(registeredCount) survivors=\(survivors)")
        // Suite results are already closed here. Fail the command for any survivor
        // that persisted beyond the per-test teardown checks.
        if !survivors.isEmpty { fflush(nil); Darwin.exit(1) }
    }
}

extension XCTestCase {
    @discardableResult func registerOwnedProcess(_ process: Process) -> TestProcessLease {
        let lease = TestProcessRegistry.shared.register(process)
        addTeardownBlock { let joined = await lease.cleanup(); XCTAssertTrue(joined, "Owned Process must stop and reap") }
        return lease
    }
    @discardableResult func registerOwnedApplication(_ app: NSRunningApplication) -> TestProcessLease {
        let lease = TestProcessRegistry.shared.register(app)
        addTeardownBlock { let joined = await lease.cleanup(); XCTAssertTrue(joined, "Owned app must stop") }
        return lease
    }
}

final class TestProcessRegistryTests: XCTestCase {
    func testPhysicalFixturePathsRequireExplicitAbsoluteConfiguration() throws {
        XCTAssertThrowsError(try PhysicalTestPaths.required("MODEL", environment: [:])) {
            XCTAssertTrue($0 is XCTSkip)
        }
        XCTAssertThrowsError(try PhysicalTestPaths.required("MODEL", environment: ["MODEL": "relative/model"])) {
            XCTAssertFalse($0 is XCTSkip)
        }
        XCTAssertThrowsError(try PhysicalTestPaths.package(named: "Fixture", environment: [:])) {
            XCTAssertTrue($0 is XCTSkip)
        }
        XCTAssertEqual(try PhysicalTestPaths.package(named: "Fixture", environment:
            ["LLMINI_TEST_MODELS_ROOT": "/Users/example/Models"]).path, "/Users/example/Models/Fixture")
    }

    override class func setUp() { super.setUp(); TestProcessRegistry.shared.install() }

    func testEarlyPostSpawnValidationFailureStillStopsAndReapsProcess() async throws {
        let process = Process()
        let lease = registerOwnedProcess(process)
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", "trap '' TERM; exec /bin/sleep 30"]
        process.standardOutput = FileHandle.nullDevice; process.standardError = FileHandle.nullDevice
        enum FixtureError: Error { case validation }
        do {
            try process.run()
            throw FixtureError.validation
        } catch FixtureError.validation {
            let joined = await lease.cleanup()
            XCTAssertTrue(joined)
            XCTAssertFalse(process.isRunning)
            XCTAssertTrue(lease.survivors.isEmpty)
        }
    }

    func testCancelledCleanupStillEscalatesAndPreservesUnrelatedProcess() async throws {
        let owned = Process(), unrelated = Process()
        let lease = registerOwnedProcess(owned)
        let unrelatedLease = registerOwnedProcess(unrelated)
        for process in [owned, unrelated] {
            process.executableURL = URL(fileURLWithPath: "/bin/sh")
            process.arguments = ["-c", "trap '' TERM; exec /bin/sleep 30"]
            process.standardOutput = FileHandle.nullDevice; process.standardError = FileHandle.nullDevice
            try process.run()
        }
        let cancelled = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return await lease.cleanup()
        }
        let joined = await cancelled.value
        XCTAssertTrue(joined); XCTAssertFalse(owned.isRunning)
        XCTAssertTrue(unrelated.isRunning)
        let unrelatedJoined = await unrelatedLease.cleanup()
        XCTAssertTrue(unrelatedJoined)
    }
}
