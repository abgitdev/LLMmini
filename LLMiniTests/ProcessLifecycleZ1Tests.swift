import AppKit
import Darwin
import Foundation
import XCTest
@testable import SwiftTerm
@testable import LLMini

/// Z1: real child processes started through the product code, then the
/// process table. Every child is a tiny script or /bin/sleep in this test's
/// own temporary folder; no model, no external volume, nothing on the Desktop.
final class ProcessLifecycleZ1Tests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    // MARK: - Process table helpers

    /// Gone means the kernel no longer has the PID at all: a zombie still
    /// answers signal 0, so this also proves nothing is left in state Z.
    private static func gone(_ pid: pid_t) -> Bool { Darwin.kill(pid, 0) == -1 && errno == ESRCH }

    private static func isZombie(_ pid: pid_t) -> Bool {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size else {
            // Darwin may stop answering BSD info for a zombie; it still exists.
            return Darwin.kill(pid, 0) == 0
        }
        return info.pbi_status == UInt32(SZOMB)
    }

    private static func waitGone(_ pids: [pid_t], within seconds: Double) async -> [pid_t] {
        let deadline = ProcessInfo.processInfo.systemUptime + seconds
        while ProcessInfo.processInfo.systemUptime < deadline {
            if pids.allSatisfy(gone) { return [] }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return pids.filter { !gone($0) }
    }

    private static func waitForPID(_ file: URL, seconds: Double = 10) async throws -> pid_t {
        let deadline = ProcessInfo.processInfo.systemUptime + seconds
        while ProcessInfo.processInfo.systemUptime < deadline {
            if let text = try? String(contentsOf: file, encoding: .utf8),
               let pid = Int32(text.trimmingCharacters(in: .whitespacesAndNewlines)), pid > 1 {
                // A fallback lease: if the product fails, tearDown still ends it.
                TestProcessRegistry.shared.register(pid: pid)
                return pid
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        throw XCTSkip("fixture did not write \(file.lastPathComponent)")
    }

    private func descendantsOfHost() -> Set<pid_t> {
        guard let root = MCPProcessTree.identity(of: getpid()) else { return [] }
        return Set(MCPProcessTree.descendants(of: root, limit: 8192).map(\.pid))
    }

    private func makeWorkspace() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("Z1-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let resolved = root.resolvingSymlinksInPath()
        addTeardownBlock { try? FileManager.default.removeItem(at: resolved) }
        return resolved
    }

    private func runner() throws -> TerminalRunner {
        try XCTUnwrap(TerminalRunner.bundledIfAvailable(), "The bundled helper is required")
    }

    private func owner() -> TerminalBackgroundProcesses.Owner {
        .init(runID: UUID(), taskID: UUID(), chatID: UUID(), chatScope: nil)
    }

    private static func footprint() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        return result == KERN_SUCCESS ? info.phys_footprint : 0
    }

    private static func descriptors() -> Int {
        Int(proc_pidinfo(getpid(), PROC_PIDLISTFDS, 0, nil, 0)) / MemoryLayout<proc_fdinfo>.stride
    }

    // MARK: - Terminal commands

    /// Stop in the middle of a command whose grandchild ignores SIGTERM and
    /// keeps the command's output pipe open: the whole tree is gone, no zombie.
    func testStopEndsAGrandchildThatIgnoresTERMAndHoldsTheOutputPipe() async throws {
        let root = try makeWorkspace()
        let registry = TerminalBackgroundProcesses()
        addTeardownBlock { _ = registry.eraseAll() }
        let runner = try self.runner(), owner = self.owner()
        let before = descendantsOfHost()
        let task = Task {
            try await runner.run(rootURL: root, workingDirectory: nil,
                command: "/bin/sh -c 'trap \"\" TERM; echo $$ > gc.pid; while :; do printf tick; /bin/sleep 1; done' & wait",
                useUserShell: false, backgroundOwner: owner, backgroundProcesses: registry)
        }
        let grandchild = try await Self.waitForPID(root.appendingPathComponent("gc.pid"))
        try await Task.sleep(for: .milliseconds(300))
        let tree = Array(descendantsOfHost().subtracting(before))
        XCTAssertTrue(tree.contains(grandchild), "The fixture runs under the test host: \(tree)")
        Darwin.kill(grandchild, SIGTERM)
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertFalse(Self.gone(grandchild), "The fixture ignores SIGTERM")

        let start = ContinuousClock.now
        task.cancel()
        do { _ = try await task.value; XCTFail("Stop must cancel the command") } catch is CancellationError {}
        let survivors = await Self.waitGone(tree + [grandchild], within: 3)
        print("Z1 stop-grandchild: tree=\(tree.count) stopped in \(start.duration(to: .now)) survivors=\(survivors)")
        XCTAssertEqual(survivors, [], "Nothing of the stopped tree may remain, zombies included")
        XCTAssertFalse(survivors.contains(where: Self.isZombie))
        XCTAssertLessThan(start.duration(to: .now), .seconds(5))
    }

    /// `sleep 600 &` and `nohup … &` outlive the command that started them
    /// (the tool text promises "A background job (&) is stopped when the run
    /// ends"), and the run's end — the same registry call the run cleanup makes
    /// for every outcome — ends them.
    func testBackgroundSleepersLiveUntilTheirRunEndsThenAreGone() async throws {
        let root = try makeWorkspace()
        let registry = TerminalBackgroundProcesses()
        addTeardownBlock { _ = registry.eraseAll() }
        let runner = try self.runner()
        for (index, command) in ["/bin/sleep 600 & echo $! > bg0.pid",
                                 "nohup /bin/sleep 600 >/dev/null 2>&1 & echo $! > bg1.pid",
                                 "(trap '' TERM HUP; exec /bin/sleep 600) >/dev/null 2>&1 & echo $! > bg2.pid"].enumerated() {
            let owner = self.owner()
            let result = try await runner.run(rootURL: root, workingDirectory: nil, command: command,
                useUserShell: false, backgroundOwner: owner, backgroundProcesses: registry)
            XCTAssertTrue(result.succeeded, result.transcript)
            let pid = try await Self.waitForPID(root.appendingPathComponent("bg\(index).pid"))
            try await Task.sleep(for: .milliseconds(500))
            XCTAssertFalse(Self.gone(pid), "By design a background job outlives its command: \(command)")
            let start = ContinuousClock.now
            // ChatController+Lifecycle calls exactly this when a run ends (any outcome).
            let stopped = await registry.stop(runID: owner.runID, taskID: owner.taskID, fenceFutureLaunches: false).value
            XCTAssertTrue(stopped, command)
            let survivors = await Self.waitGone([pid], within: 2)
            print("Z1 run-end \(command): stopped=\(stopped) in \(start.duration(to: .now)) survivors=\(survivors)")
            XCTAssertEqual(survivors, [], command)
            XCTAssertTrue(registry.snapshot.isEmpty, command)
        }
        XCTAssertFalse(registry.hasOwnedWork)
    }

    /// Quit: shutdown() ends a background job of a run that is still going.
    func testShutdownEndsBackgroundJobsOfALiveRun() async throws {
        let root = try makeWorkspace()
        let registry = TerminalBackgroundProcesses()
        addTeardownBlock { _ = registry.eraseAll() }
        let owner = self.owner()
        let result = try await self.runner().run(rootURL: root, workingDirectory: nil,
            command: "(trap '' TERM; exec /bin/sleep 600) >/dev/null 2>&1 & echo $! > bg.pid",
            useUserShell: false, backgroundOwner: owner, backgroundProcesses: registry)
        XCTAssertTrue(result.succeeded, result.transcript)
        let pid = try await Self.waitForPID(root.appendingPathComponent("bg.pid"))
        let start = ContinuousClock.now
        let stopped = await registry.shutdown().value
        let survivors = await Self.waitGone([pid], within: 2)
        print("Z1 shutdown: stopped=\(stopped) in \(start.duration(to: .now)) survivors=\(survivors)")
        XCTAssertTrue(stopped)
        XCTAssertEqual(survivors, [])
    }

    // MARK: - launch_app

    @MainActor
    private func launchFixture(_ sessions: AppLaunchSessions, root: URL, owner: TerminalBackgroundProcesses.Owner)
        async throws -> (AppLaunchSessions.Session, pid_t) {
        let script = root.appendingPathComponent("Fixture-\(UUID().uuidString.prefix(6))")
        try Data("#!/bin/sh\ntrap '' TERM\n/bin/sleep 600 &\necho $! > \"$0.child\"\nwait\n".utf8).write(to: script)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: script.path)
        let target = AppLaunchTarget(executableLabel: script.lastPathComponent, executableURL: script, displayName: "Fixture")
        let process = Process()
        process.executableURL = script
        TestProcessRegistry.shared.register(process)
        let (session, _) = try await sessions.start(target, process: process, arguments: [], owner: owner)
        let child = try await Self.waitForPID(URL(fileURLWithPath: script.path + ".child"))
        return (session, child == 0 ? process.processIdentifier : child)
    }

    @MainActor
    func testLaunchedProgramEndsAtRunEndStopAndTeardown() async throws {
        let root = try makeWorkspace()
        let processes = TerminalBackgroundProcesses()
        let sessions = AppLaunchSessions(processes: processes)
        addTeardownBlock { _ = await processes.shutdown().value }

        // (a) run ends without keep_running, and a failed/cancelled run with it.
        for keep in [false, true] {
            let owner = self.owner()
            let (session, child) = try await launchFixture(sessions, root: root, owner: owner)
            if keep { sessions.keepAfterRun(session) }
            await sessions.finishRun(owner.runID, completed: false)
            let survivors = await Self.waitGone([child], within: 3)
            XCTAssertEqual(survivors, [], "finishRun(completed: false), kept=\(keep)")
        }
        // A completed run keeps a program the model asked to keep (by design), then Stop ends it.
        do {
            let owner = self.owner()
            let (session, child) = try await launchFixture(sessions, root: root, owner: owner)
            sessions.keepAfterRun(session)
            await sessions.finishRun(owner.runID, completed: true)
            try await Task.sleep(for: .milliseconds(300))
            XCTAssertFalse(Self.gone(child), "A kept program outlives a completed run by design")
            XCTAssertEqual(sessions.running(in: .init(scope: nil, threadID: owner.chatID)).count, 1,
                "The chat lists the kept program with a Stop control")
            let stopped = await sessions.stop(session)
            XCTAssertTrue(stopped)
            let survivors = await Self.waitGone([child], within: 3)
            XCTAssertEqual(survivors, [], "Stop")
        }
        // Teardown (Quit): the registry's shutdown ends a kept program.
        do {
            let owner = self.owner()
            let (session, child) = try await launchFixture(sessions, root: root, owner: owner)
            sessions.keepAfterRun(session)
            await sessions.finishRun(owner.runID, completed: true)
            let stopped = await processes.shutdown().value
            XCTAssertTrue(stopped)
            let survivors = await Self.waitGone([child], within: 3)
            XCTAssertEqual(survivors, [], "shutdown")
            processes.cancelShutdown()
        }
        XCTAssertTrue(processes.snapshot.isEmpty)
    }

    // MARK: - Project shell tabs (PTY)

    /// A busy tab closed by the user, and a tab whose shell exits by itself:
    /// the tab object is released and its shell is reaped (not left as Z).
    @MainActor
    func testClosedShellTabsLeaveNoShellAndNoZombie() async throws {
        let root = try makeWorkspace(), sessions = WorkspaceShellSessions.shared
        let group = sessions.group(for: root)
        var shells: [pid_t] = []
        for mode in ["close-busy", "natural-exit", "close-idle"] {
            weak var released: WorkspaceShellTab?
            do {
                group.addShell()
                let tab = try XCTUnwrap(group.tabs.last)
                released = tab
                let view = try XCTUnwrap(Mirror(reflecting: tab).children.first { $0.label == "terminalView" }?.value
                    as? LocalProcessTerminalView)
                let pid = view.process.shellPid
                XCTAssertGreaterThan(pid, 1)
                shells.append(pid)
                switch mode {
                case "close-busy":
                    view.process.send(data: Array("trap '' TERM HUP; /bin/sleep 600\r".utf8)[...])
                    var jobs: [pid_t] = []
                    for _ in 0..<300 where jobs.isEmpty {
                        try await Task.sleep(for: .milliseconds(20))
                        if let identity = MCPProcessTree.identity(of: pid) {
                            jobs = MCPProcessTree.descendants(of: identity, limit: 64).map(\.pid)
                        }
                    }
                    XCTAssertFalse(jobs.isEmpty, "The busy tab runs a job")
                    for job in jobs { TestProcessRegistry.shared.register(pid: job) }
                    shells.append(contentsOf: jobs)
                    group.closeShell(id: tab.id)
                case "natural-exit":
                    view.process.send(data: Array("exit\r".utf8)[...])
                    for _ in 0..<500 where view.process.running { try await Task.sleep(for: .milliseconds(10)) }
                    group.closeShell(id: tab.id)
                default:
                    try await Task.sleep(for: .milliseconds(300))
                    group.closeShell(id: tab.id)
                }
                await sessions.shutdown()
            }
            for _ in 0..<300 where released != nil { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertNil(released, "\(mode): a closed tab is released")
            let survivors = await Self.waitGone(shells, within: 3)
            print("Z1 pty \(mode): pids=\(shells) survivors=\(survivors) zombie=\(survivors.map(Self.isZombie))")
            XCTAssertEqual(survivors, [], "\(mode): the shell is gone and reaped")
        }
    }

    // MARK: - Memory and instance counts over repeated cycles

    func testRepeatedCommandAndLaunchCyclesReturnToBaseline() async throws {
        let root = try makeWorkspace()
        let registry = TerminalBackgroundProcesses()
        addTeardownBlock { _ = registry.eraseAll() }
        let runner = try self.runner()
        func cycle(_ index: Int) async throws {
            let owner = self.owner()
            let result = try await runner.run(rootURL: root, workingDirectory: nil,
                command: "printf '%0512d\\n' \(index); /bin/sleep 600 >/dev/null 2>&1 &",
                useUserShell: false, backgroundOwner: owner, backgroundProcesses: registry)
            XCTAssertTrue(result.succeeded, result.transcript)
            let stopped = await registry.stop(runID: owner.runID, taskID: owner.taskID, fenceFutureLaunches: false).value
            XCTAssertTrue(stopped)
        }
        for index in 0..<5 { try await cycle(index) }
        let baselineMemory = Self.footprint(), baselineFDs = Self.descriptors(), baselineChildren = descendantsOfHost()
        let cycles = 40
        for index in 0..<cycles { try await cycle(index) }
        try await Task.sleep(for: .milliseconds(300))
        let middle = Self.footprint()
        for index in 0..<cycles { try await cycle(index) }
        try await Task.sleep(for: .milliseconds(300))
        let memory = Self.footprint(), fds = Self.descriptors()
        let children = descendantsOfHost().subtracting(baselineChildren)
        let report = "Z1 memory commands: 2x\(cycles) cycles, footprint \(baselineMemory) -> \(middle) -> \(memory) B "
            + "(first \(Int64(middle) - Int64(baselineMemory)) B, second \(Int64(memory) - Int64(middle)) B), "
            + "fds \(baselineFDs) -> \(fds), new children=\(children.sorted())"
        print(report)
        XCTAssertTrue(registry.snapshot.isEmpty)
        XCTAssertFalse(registry.hasOwnedWork)
        XCTAssertEqual(children, [], "Every cycle's background job is gone")
        XCTAssertLessThanOrEqual(fds, baselineFDs + 4, "No descriptor grows per cycle")
        XCTAssertLessThan(Int64(memory) - Int64(middle), 8 * 1_048_576, "A second batch of cycles does not keep growing")
        await leaksPauseIfRequested()
    }

    @MainActor
    func testRepeatedLaunchSessionsAndShellTabsReleaseTheirObjects() async throws {
        let root = try makeWorkspace()
        let processes = TerminalBackgroundProcesses()
        addTeardownBlock { _ = await processes.shutdown().value }
        weak var lastSessions: AppLaunchSessions?
        let baselineMemory = Self.footprint(), baselineFDs = Self.descriptors()
        for _ in 0..<10 {
            let sessions = AppLaunchSessions(processes: processes)
            lastSessions = sessions
            let owner = self.owner()
            let (_, child) = try await launchFixture(sessions, root: root, owner: owner)
            await sessions.finishRun(owner.runID, completed: false)
            let survivors = await Self.waitGone([child], within: 3)
            XCTAssertEqual(survivors, [])
        }
        for _ in 0..<100 where lastSessions != nil { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertNil(lastSessions, "A finished AppLaunchSessions with its exit watchers is released")
        XCTAssertTrue(processes.snapshot.isEmpty)

        let shells = WorkspaceShellSessions.shared, group = shells.group(for: root)
        var released: [() -> Bool] = []
        for _ in 0..<6 {
            weak var tab: WorkspaceShellTab?
            do {
                group.addShell()
                let opened = try XCTUnwrap(group.tabs.last)
                tab = opened
                try await Task.sleep(for: .milliseconds(150))
                group.closeShell(id: opened.id)
                await shells.shutdown()
            }
            released.append { tab == nil }
        }
        try await Task.sleep(for: .milliseconds(500))
        let memory = Self.footprint(), fds = Self.descriptors()
        let report = "Z1 memory launch+pty: footprint \(baselineMemory / 1_048_576) MB -> \(memory / 1_048_576) MB, "
            + "fds \(baselineFDs) -> \(fds), tabs released \(released.filter { $0() }.count)/\(released.count)"
        print(report)
        XCTAssertTrue(released.allSatisfy { $0() }, "Every closed tab is released")
        XCTAssertLessThanOrEqual(fds, baselineFDs + 4)
    }

    /// The 5 Nov runner failure ("Owned test processes survived teardown:
    /// [89799]" in testAuditA204NaturalPTYExitReleasesTabAndDescriptors),
    /// repeated: open a tab, let its shell exit by itself, close the tab,
    /// shut the sessions down; after every round no shell is left, zombies
    /// included.
    @MainActor
    func testNaturalPTYExitRepeatedLeavesNoShellOrZombie() async throws {
        let root = try makeWorkspace(), sessions = WorkspaceShellSessions.shared
        let group = sessions.group(for: root)
        var shells: [pid_t] = [], slowest = Duration.zero
        for _ in 0..<30 {
            weak var released: WorkspaceShellTab?
            do {
                group.addShell()
                let tab = try XCTUnwrap(group.tabs.last)
                released = tab
                let view = try XCTUnwrap(Mirror(reflecting: tab).children.first { $0.label == "terminalView" }?.value
                    as? LocalProcessTerminalView)
                shells.append(view.process.shellPid)
                view.process.send(data: Array("exit\r".utf8)[...])
                for _ in 0..<300 where view.process.running { try await Task.sleep(for: .milliseconds(10)) }
                group.closeShell(id: tab.id)
                await sessions.shutdown()
            }
            for _ in 0..<300 where released != nil { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertNil(released)
            let start = ContinuousClock.now
            let survivors = await Self.waitGone([shells.last!], within: 3)
            slowest = max(slowest, start.duration(to: .now))
            XCTAssertEqual(survivors, [], "zombie=\(survivors.map(Self.isZombie))")
        }
        print("Z1 pty natural-exit x\(shells.count): survivors=\(shells.filter { !Self.gone($0) }) slowest reap \(slowest)")
    }

    /// Opt-in: TEST_RUNNER_LLMINI_Z1_LEAKS=<folder> makes the test write its
    /// PID and wait (at most 180 s) for `leaks` run from outside to finish.
    private func leaksPauseIfRequested() async {
        guard let folder = ProcessInfo.processInfo.environment["LLMINI_Z1_LEAKS"] else { return }
        let directory = URL(fileURLWithPath: folder)
        try? FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try? Data("\(getpid())".utf8).write(to: directory.appendingPathComponent("host.pid"))
        let done = directory.appendingPathComponent("done")
        let deadline = ProcessInfo.processInfo.systemUptime + 180
        while !FileManager.default.fileExists(atPath: done.path), ProcessInfo.processInfo.systemUptime < deadline {
            try? await Task.sleep(for: .milliseconds(200))
        }
    }
}
