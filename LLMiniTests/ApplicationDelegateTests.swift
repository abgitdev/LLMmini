import AppKit
import XCTest
@testable import LLMini

@MainActor
private final class ApplicationDelegateTestGate {
    private var isOpen = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func wait() async {
        guard !isOpen else { return }
        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
    }

    func open() {
        guard !isOpen else { return }
        isOpen = true
        let pending = waiters
        waiters.removeAll()
        pending.forEach { $0.resume() }
    }
}

final class ApplicationDelegateTests: XCTestCase {
    override func setUpWithError() throws {
        try super.setUpWithError()
        ProcessLifecycleEvidence.snapshot(name: name, phase: "before")
    }
    override func tearDown() async throws {
        await ProcessLifecycleEvidence.idle(name: name)
        try await super.tearDown()
    }

    func testWindowCanFitAndRestoreOnASevenHundredTwentyPointDisplay() {
        XCTAssertLessThanOrEqual(AppWindowLayoutPolicy.minimumWidth, 720)
        XCTAssertLessThanOrEqual(AppWindowLayoutPolicy.minimumHeight, 680)
        XCTAssertGreaterThanOrEqual(
            AppWindowLayoutPolicy.defaultWidth,
            AppWindowLayoutPolicy.minimumWidth
        )
        XCTAssertGreaterThanOrEqual(
            AppWindowLayoutPolicy.defaultHeight,
            AppWindowLayoutPolicy.minimumHeight
        )
    }

    func testSidebarRowsAlwaysNameChatOrCouncilKind() {
        XCTAssertEqual(
            ChatSidebarRowPolicy.kindLabel(councilEnabled: false),
            "Chat"
        )
        XCTAssertEqual(
            ChatSidebarRowPolicy.kindLabel(councilEnabled: true),
            "Council"
        )
        XCTAssertEqual(
            ChatSidebarRowPolicy.subtitle(
                councilEnabled: false,
                hasMessages: false,
                timestamp: "Yesterday"
            ),
            "Chat · Start a conversation"
        )
        XCTAssertEqual(
            ChatSidebarRowPolicy.subtitle(
                councilEnabled: true,
                hasMessages: false,
                timestamp: "Yesterday"
            ),
            "Council · Start a conversation"
        )
        XCTAssertEqual(
            ChatSidebarRowPolicy.subtitle(
                councilEnabled: false,
                hasMessages: true,
                timestamp: "Yesterday"
            ),
            "Chat · Yesterday"
        )
        XCTAssertEqual(
            ChatSidebarRowPolicy.subtitle(
                councilEnabled: true,
                hasMessages: true,
                timestamp: "Yesterday"
            ),
            "Council · Yesterday"
        )
        XCTAssertEqual(
            ChatSidebarRowPolicy.symbol(
                councilEnabled: true,
                isTemporary: true,
                isPinned: false,
                hasProject: true
            ),
            "person.3.sequence"
        )
        XCTAssertEqual(
            ChatSidebarRowPolicy.symbol(
                councilEnabled: false,
                isTemporary: true,
                isPinned: false,
                hasProject: false
            ),
            "timer"
        )
    }

    func testConversationPaneWidthAccountsForFixedColumnsAndSplit() {
        // Shell columns have no separator; only the resizable conversation split consumes a divider.
        XCTAssertEqual(
            ConversationPaneWidthPolicy.narrowestPaneWidth(
                totalWidth: 1_440,
                showsInlineSidebar: true,
                showsInlineInspector: false,
                paneCount: 1
            ),
            1_208
        )
        XCTAssertEqual(
            ConversationPaneWidthPolicy.narrowestPaneWidth(
                totalWidth: 1_440,
                showsInlineSidebar: true,
                showsInlineInspector: true,
                paneCount: 1
            ),
            908
        )
        XCTAssertEqual(
            ConversationPaneWidthPolicy.narrowestPaneWidth(
                totalWidth: 1_440,
                showsInlineSidebar: true,
                showsInlineInspector: false,
                paneCount: 2
            ),
            600
        )
        XCTAssertEqual(
            ConversationPaneWidthPolicy.narrowestPaneWidth(
                totalWidth: 1_440,
                showsInlineSidebar: false,
                showsInlineInspector: false,
                paneCount: 1
            ),
            1_440
        )
    }

    func testLegacyAgentBarLayoutCompatibilityUsesFixedPaneInputs() {
        // Older native reproduction fixtures retain this layout enum. The
        // unified189 controls adapt inside each actual conversation pane.
        XCTAssertEqual(AgentBarLayoutPolicy.inlineMinimumWidth, 900)
        XCTAssertEqual(
            AgentBarLayoutPolicy.resolved(
                showsWorkspaceControls: true,
                availableContentWidth: 900
            ),
            .inlineWorkspace
        )
        XCTAssertEqual(
            AgentBarLayoutPolicy.resolved(
                showsWorkspaceControls: true,
                availableContentWidth: 899
            ),
            .stackedWorkspace
        )
        XCTAssertEqual(
            AgentBarLayoutPolicy.resolved(
                showsWorkspaceControls: false,
                availableContentWidth: 0
            ),
            .modesOnly
        )
        XCTAssertEqual(
            AgentBarLayoutPolicy.resolved(
                showsWorkspaceControls: true,
                availableContentWidth: 1_000,
                hasResizableSiblingPane: true
            ),
            .stackedWorkspace
        )

        let reportedWindowWidth = ConversationPaneWidthPolicy.agentBarContentWidth(
            totalWidth: 1_170,
            showsInlineSidebar: true,
            showsInlineInspector: false,
            paneCount: 1
        )
        XCTAssertEqual(reportedWindowWidth, 882)
        XCTAssertEqual(
            AgentBarLayoutPolicy.resolved(
                showsWorkspaceControls: true,
                availableContentWidth: reportedWindowWidth
            ),
            .stackedWorkspace
        )

        let wideWindowWidth = ConversationPaneWidthPolicy.agentBarContentWidth(
            totalWidth: 1_220,
            showsInlineSidebar: true,
            showsInlineInspector: false,
            paneCount: 1
        )
        XCTAssertEqual(wideWindowWidth, 932)
        XCTAssertEqual(
            AgentBarLayoutPolicy.resolved(
                showsWorkspaceControls: true,
                availableContentWidth: wideWindowWidth
            ),
            .inlineWorkspace
        )

        let compactWindowWidth = ConversationPaneWidthPolicy.agentBarContentWidth(
            totalWidth: 700,
            showsInlineSidebar: false,
            showsInlineInspector: false,
            paneCount: 1
        )
        XCTAssertEqual(compactWindowWidth, 644)
        XCTAssertEqual(
            AgentBarLayoutPolicy.resolved(
                showsWorkspaceControls: true,
                availableContentWidth: compactWindowWidth
            ),
            .stackedWorkspace
        )

        let beforeInlineSidebar = ConversationPaneWidthPolicy.agentBarContentWidth(
            totalWidth: 1_039,
            showsInlineSidebar: false,
            showsInlineInspector: false,
            paneCount: 1
        )
        let afterInlineSidebar = ConversationPaneWidthPolicy.agentBarContentWidth(
            totalWidth: 1_040,
            showsInlineSidebar: true,
            showsInlineInspector: false,
            paneCount: 1
        )
        XCTAssertEqual(
            AgentBarLayoutPolicy.resolved(
                showsWorkspaceControls: true,
                availableContentWidth: beforeInlineSidebar
            ),
            .inlineWorkspace
        )
        XCTAssertEqual(
            AgentBarLayoutPolicy.resolved(
                showsWorkspaceControls: true,
                availableContentWidth: afterInlineSidebar
            ),
            .stackedWorkspace
        )
    }

    @MainActor
    func testMissingShutdownHandlerTerminatesImmediatelyWithoutReply() {
        let applicationDelegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10), backgroundProcesses: TerminalBackgroundProcesses())
        var replies: [Bool] = []

        let result = applicationDelegate.beginTermination { replies.append($0) }

        XCTAssertEqual(result, .terminateNow)
        XCTAssertTrue(replies.isEmpty)
    }

    @MainActor
    func testRepeatedPendingRequestStartsOneShutdownAndRepliesOnce() async {
        let applicationDelegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10), backgroundProcesses: TerminalBackgroundProcesses())
        let shutdownStarted = ApplicationDelegateTestGate()
        let releaseShutdown = ApplicationDelegateTestGate()
        let replyObserved = ApplicationDelegateTestGate()
        var shutdownCount = 0
        var replies: [Bool] = []

        applicationDelegate.install {
            shutdownCount += 1
            shutdownStarted.open()
            await releaseShutdown.wait()
            return true
        }

        let first = applicationDelegate.beginTermination {
            replies.append($0)
            replyObserved.open()
        }
        let second = applicationDelegate.beginTermination {
            replies.append($0)
            replyObserved.open()
        }

        XCTAssertEqual(first, .terminateLater)
        XCTAssertEqual(second, .terminateLater)
        await shutdownStarted.wait()
        XCTAssertEqual(shutdownCount, 1)
        XCTAssertTrue(replies.isEmpty)

        releaseShutdown.open()
        await replyObserved.wait()

        XCTAssertEqual(shutdownCount, 1)
        XCTAssertEqual(replies, [true])
    }

    @MainActor
    func testApprovedTerminationReturnsTerminateNowWithoutSecondReply() async {
        let applicationDelegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10), backgroundProcesses: TerminalBackgroundProcesses())
        let replyObserved = ApplicationDelegateTestGate()
        var replies: [Bool] = []

        applicationDelegate.install { true }
        XCTAssertEqual(
            applicationDelegate.beginTermination {
                replies.append($0)
                replyObserved.open()
            },
            .terminateLater
        )
        await replyObserved.wait()

        let result = applicationDelegate.beginTermination { replies.append($0) }

        XCTAssertEqual(result, .terminateNow)
        XCTAssertEqual(replies, [true])
    }

    @MainActor
    func testReplyWaitsForShutdownGate() async {
        let applicationDelegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10), backgroundProcesses: TerminalBackgroundProcesses())
        let shutdownStarted = ApplicationDelegateTestGate()
        let releaseShutdown = ApplicationDelegateTestGate()
        let replyObserved = ApplicationDelegateTestGate()
        var replies: [Bool] = []

        applicationDelegate.install {
            shutdownStarted.open()
            await releaseShutdown.wait()
            return true
        }

        XCTAssertEqual(
            applicationDelegate.beginTermination {
                replies.append($0)
                replyObserved.open()
            },
            .terminateLater
        )
        await shutdownStarted.wait()
        XCTAssertTrue(replies.isEmpty)

        releaseShutdown.open()
        await replyObserved.wait()

        XCTAssertEqual(replies, [true])
    }

    @MainActor
    func testFailedSaveCancelsTerminationAndAllowsRetry() async {
        let applicationDelegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10), backgroundProcesses: TerminalBackgroundProcesses())
        let firstReply = ApplicationDelegateTestGate()
        let secondReply = ApplicationDelegateTestGate()
        var shouldTerminate = false
        var replies: [Bool] = []

        applicationDelegate.install { shouldTerminate }
        XCTAssertEqual(
            applicationDelegate.beginTermination {
                replies.append($0)
                firstReply.open()
            },
            .terminateLater
        )
        await firstReply.wait()
        XCTAssertEqual(replies, [false])

        shouldTerminate = true
        XCTAssertEqual(
            applicationDelegate.beginTermination {
                replies.append($0)
                secondReply.open()
            },
            .terminateLater
        )
        await secondReply.wait()
        XCTAssertEqual(replies, [false, true])
    }

    @MainActor
    func testQuitDeadlineCancelsAppKitRequestWhileKeepingOneShutdownOwned() async {
        let delegate = ApplicationDelegate(terminationReplyTimeout: .milliseconds(20), backgroundProcesses: TerminalBackgroundProcesses())
        let release = ApplicationDelegateTestGate()
        let noticed = ApplicationDelegateTestGate()
        let finished = ApplicationDelegateTestGate()
        var starts = 0
        var replies: [Bool] = []
        delegate.install {
            starts += 1
            await release.wait()
            finished.open()
            return true
        }
        XCTAssertEqual(delegate.beginTermination(onDelay: { noticed.open() }) {
            replies.append($0)
        }, .terminateLater)
        await noticed.wait()
        XCTAssertEqual(replies, [false])
        XCTAssertEqual(starts, 1)
        XCTAssertEqual(delegate.beginTermination { replies.append($0) }, .terminateCancel)
        release.open()
        await finished.wait()
        // Cleanup also awaits the journal flush. Scheduler yields do not prove
        // it has joined; repeated explicit Quit remains cancelled until then.
        let deadline = ContinuousClock.now.advanced(by: .seconds(5))
        var retry = delegate.beginTermination { replies.append($0) }
        while retry == .terminateCancel && ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(1))
            retry = delegate.beginTermination { replies.append($0) }
        }
        XCTAssertEqual(retry, .terminateLater)
        XCTAssertEqual(replies, [false], "Late cleanup must not reply twice or force a cancelled Quit")
        while replies.count < 2 && ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(1))
        }
        XCTAssertEqual(replies, [false, true])
        XCTAssertEqual(starts, 2)
    }

    @MainActor
    func testFailedCleanupAfterQuitDeadlineStillAllowsAnExplicitRetry() async {
        let delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10), backgroundProcesses: TerminalBackgroundProcesses())
        let started = ApplicationDelegateTestGate()
        let release = ApplicationDelegateTestGate()
        let noticed = ApplicationDelegateTestGate()
        let reset = ApplicationDelegateTestGate()
        let retried = ApplicationDelegateTestGate()
        var starts = 0
        var replies: [Bool] = []
        delegate.install(cancelled: { reset.open() }) {
            starts += 1
            if starts == 1 { started.open(); await release.wait(); return false }
            return true
        }
        XCTAssertEqual(delegate.beginTermination(onDelay: { noticed.open() }) {
            replies.append($0)
        }, .terminateLater)
        await started.wait()
        delegate.expirePendingQuitForTesting()
        await noticed.wait()
        XCTAssertEqual(replies, [false])
        XCTAssertEqual(delegate.beginTermination { replies.append($0) }, .terminateCancel)
        XCTAssertEqual(starts, 1, "A deadline must not start overlapping cleanup")
        release.open()
        await reset.wait()
        XCTAssertEqual(replies, [false], "Late failed cleanup must not reply twice")
        XCTAssertEqual(delegate.beginTermination { replies.append($0); retried.open() }, .terminateLater)
        await retried.wait()
        XCTAssertEqual(replies, [false, true])
        XCTAssertEqual(starts, 2)
    }

    @MainActor
    func testQuitDeadlinePreservesTemporaryChatsAndSessionFactsUntilApprovedRetry() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("QuitDeadline-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        let temporary = try store.createThread(mode: .temporary)
        temporary.title = "Temporary conversation remains usable"
        let archived = try store.createThread(mode: .temporary)
        try store.archive([archived])
        let access = try store.memoryFactAccess(for: temporary, scope: .personal)
        let fact = try store.structuredMemoryFacts.remember("Session survives rejected Quit", access: access, origin: .manual).fact
        let runtime = RuntimeCoordinator(engine: LLMEngine())
        let delegate = ApplicationDelegate(terminationReplyTimeout: .milliseconds(100), backgroundProcesses: TerminalBackgroundProcesses())
        let release = ApplicationDelegateTestGate(), noticed = ApplicationDelegateTestGate(), restored = ApplicationDelegateTestGate()
        var replies: [Bool] = [], preparations = 0, finalizations = 0, approvedCleanups = 0
        delegate.install(finalize: {
            finalizations += 1
            try store.shutdown()
        }, cancelled: {
            runtime.resumeUpdateAdmission()
            restored.open()
        }, approved: {
            approvedCleanups += 1
        }) {
            preparations += 1
            runtime.suspendUpdateAdmission()
            if preparations == 1 { await release.wait() }
            do {
                try await runtime.prepareForTermination()
                try store.saveLocalChanges()
                return true
            } catch { XCTFail("Preparation failed: \(error)"); return false }
        }
        XCTAssertEqual(delegate.beginTermination(onDelay: { noticed.open() }) { replies.append($0) }, .terminateLater)
        await noticed.wait()
        XCTAssertEqual(replies, [false])
        release.open()
        await restored.wait()
        XCTAssertEqual(finalizations, 0)
        XCTAssertEqual(approvedCleanups, 0)
        XCTAssertTrue(store.threads.contains { $0 === temporary })
        XCTAssertEqual(temporary.title, "Temporary conversation remains usable")
        XCTAssertTrue(store.archivedThreads.contains { $0 === archived })
        XCTAssertEqual(try store.structuredMemoryFacts.list(access), [fact])
        XCTAssertFalse(runtime.updateAdmissionSuspended)
        XCTAssertEqual(runtime.runSupervisor.state, .idle)
        let resumedRun = try runtime.startRun(operation: { _ in })
        let resumedOutcome = try await runtime.runSupervisor.wait(for: resumedRun)
        XCTAssertEqual(resumedOutcome, .completed)
        // Retry after restoration is an explicit new request, never late approval.
        let retried = ApplicationDelegateTestGate()
        XCTAssertEqual(delegate.beginTermination { replies.append($0); retried.open() }, .terminateLater)
        await retried.wait()
        XCTAssertEqual(replies, [false, true])
        XCTAssertEqual(finalizations, 1)
        XCTAssertEqual(approvedCleanups, 1)
        XCTAssertTrue(store.threads.allSatisfy { !$0.isTemporary })
        let local = try store.createThread(mode: .local)
        let newAccess = try store.memoryFactAccess(for: local, scope: .personal)
        XCTAssertTrue(try store.structuredMemoryFacts.list(newAccess).isEmpty)
    }

    @MainActor
    func testFailedPreparationDoesNotFinalizeOrDiscardVolatileData() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("QuitRejected-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let temporary = try store.createThread(mode: .temporary)
        let access = try store.memoryFactAccess(for: temporary, scope: .personal)
        let fact = try store.structuredMemoryFacts.remember("Keep this session", access: access, origin: .manual).fact
        let delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10), backgroundProcesses: TerminalBackgroundProcesses())
        let observed = ApplicationDelegateTestGate()
        var replies: [Bool] = [], finalizations = 0, restorations = 0
        delegate.install(finalize: { finalizations += 1; try store.shutdown() }, cancelled: { restorations += 1 }) { false }
        XCTAssertEqual(delegate.beginTermination { replies.append($0); observed.open() }, .terminateLater)
        await observed.wait()
        XCTAssertEqual(replies, [false])
        XCTAssertEqual(finalizations, 0)
        XCTAssertEqual(restorations, 1)
        XCTAssertTrue(store.threads.contains { $0 === temporary })
        XCTAssertEqual(try store.structuredMemoryFacts.list(access), [fact])
    }

    @MainActor
    func testBackgroundCleanupRejectionDoesNotFinalizeTemporaryChatsOrSessionFacts() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("QuitChildrenRejected-\(UUID())")
        let journalDirectory = root.appendingPathComponent("locked-journal")
        try FileManager.default.createDirectory(at: journalDirectory, withIntermediateDirectories: true)
        let journal = journalDirectory.appendingPathComponent("terminal-processes.json")
        try Data("owned test journal".utf8).write(to: journal)
        try FileManager.default.setAttributes([.posixPermissions: 0o500], ofItemAtPath: journalDirectory.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: journalDirectory.path) }
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let temporary = try store.createThread(mode: .temporary)
        let access = try store.memoryFactAccess(for: temporary, scope: .personal)
        let fact = try store.structuredMemoryFacts.remember("Keep after process cleanup failure", access: access, origin: .manual).fact
        let processes = TerminalBackgroundProcesses(storageURL: journal)
        let delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10), backgroundProcesses: processes)
        let observed = ApplicationDelegateTestGate()
        var replies: [Bool] = [], finalizations = 0, restorations = 0
        delegate.install(finalize: { finalizations += 1; try store.shutdown() }, cancelled: { restorations += 1 }) { true }
        XCTAssertEqual(delegate.beginTermination { replies.append($0); observed.open() }, .terminateLater)
        await observed.wait()
        XCTAssertEqual(replies, [false])
        XCTAssertEqual(finalizations, 0)
        XCTAssertEqual(restorations, 1)
        XCTAssertTrue(store.threads.contains { $0 === temporary })
        XCTAssertEqual(try store.structuredMemoryFacts.list(access), [fact])
        XCTAssertTrue(processes.snapshot.isEmpty)
    }

    @MainActor
    func testThrowingFinalizerRejectsQuitAndRestoresAdmission() async {
        enum Failure: Error { case injected }
        let delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10), backgroundProcesses: TerminalBackgroundProcesses())
        let observed = ApplicationDelegateTestGate()
        var replies: [Bool] = [], restorations = 0
        delegate.install(finalize: { throw Failure.injected }, cancelled: { restorations += 1 }) { true }
        XCTAssertEqual(delegate.beginTermination { replies.append($0); observed.open() }, .terminateLater)
        await observed.wait()
        XCTAssertEqual(replies, [false])
        XCTAssertEqual(restorations, 1)
    }


    @MainActor
    func testFailedStoreFinalizationPreservesTemporaryChatsAndSessionFacts() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("QuitSaveRejected-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let temporary = try store.createThread(mode: .temporary)
        let access = try store.memoryFactAccess(for: temporary, scope: .personal)
        let fact = try store.structuredMemoryFacts.remember("Keep after failed final save", access: access, origin: .manual).fact
        let delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10), backgroundProcesses: TerminalBackgroundProcesses())
        let observed = ApplicationDelegateTestGate()
        var replies: [Bool] = [], restorations = 0
        delegate.install(finalize: {
            store.persistence.simulateSaveFailure(operation: "save local chats")
            try store.shutdown()
        }, cancelled: { restorations += 1 }) { true }
        XCTAssertEqual(delegate.beginTermination { replies.append($0); observed.open() }, .terminateLater)
        await observed.wait()
        XCTAssertEqual(replies, [false])
        XCTAssertEqual(restorations, 1)
        XCTAssertTrue(store.threads.contains { $0 === temporary })
        XCTAssertEqual(try store.structuredMemoryFacts.list(access), [fact])
    }

    func testShellEnvironmentCanServeNewCommandsAfterRejectedQuitDrain() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("QuitShellRestart-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let environment = UserShellEnvironment(snapshotDirectory: root.appendingPathComponent("snapshots"))
        await environment.shutdown()
        let expected = UserShellLaunch(shellPath: "/bin/zsh", environment: ["PATH": "/usr/bin:/bin"], snapshotPath: nil)
        await environment._installForTesting(expected, workspace: root)
        let actual = await environment.launch(forWorkspace: root)
        XCTAssertEqual(actual?.shellPath, expected.shellPath)
        XCTAssertEqual(actual?.environment, expected.environment)
        await environment.shutdown()
    }

}


extension ApplicationDelegateTests {
    @MainActor func testAuditA4a02RefusedAndDelayedQuitNeverLaunchRelaunchHelper() async throws {
        for delayed in [false, true] {
            let delegate = ApplicationDelegate(terminationReplyTimeout: .milliseconds(20), backgroundProcesses: TerminalBackgroundProcesses())
            let gate = ApplicationDelegateTestGate(), replied = ApplicationDelegateTestGate()
            var launches = 0, allowed: Bool?
            delegate.install { if delayed { await gate.wait() }; return false }
            for _ in 0..<100 { delegate.requestRelaunch { launches += 1 } }
            _ = delegate.beginTermination { allowed = $0; replied.open() }
            await replied.wait()
            XCTAssertEqual(allowed, false)
            XCTAssertEqual(launches, 0)
            gate.open()
            try await Task.sleep(for: .milliseconds(50))
            delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
            XCTAssertEqual(launches, 0, "A later unrelated Quit must not revive a refused restart")
        }
    }

    @MainActor func testAuditA4a02ApprovedRestartStartsOneHelperOnlyAtWillTerminate() async {
        let delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(1), backgroundProcesses: TerminalBackgroundProcesses())
        let replied = ApplicationDelegateTestGate()
        var launches = 0
        delegate.install { true }
        for _ in 0..<100 { delegate.requestRelaunch { launches += 1 } }
        _ = delegate.beginTermination { allowed in XCTAssertTrue(allowed); replied.open() }
        await replied.wait()
        XCTAssertEqual(launches, 0)
        delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
        delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
        XCTAssertEqual(launches, 1)
    }
}

extension ApplicationDelegateTests {
    @MainActor func testAuditA204bHandoffStartsOnlyAfterApprovedSweepAndOwnsRestart() async throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent("QuitHandoff-\(UUID())")
        var events: [String] = []
        let registry = TerminalBackgroundProcesses(storageURL: directory.appendingPathComponent("journal.json"),
            coalitionContainment: true, coalitionSweep: { _, _ in events.append("sweep"); return .init(selected: 0, remaining: 0, verified: true) })
        XCTAssertTrue(registry.recover())
        let delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(1), backgroundProcesses: registry)
        let replied = ApplicationDelegateTestGate()
        delegate.install { events.append("joined"); return true }
        delegate.requestRelaunch { events.append("language") }
        try delegate.requestTerminationHandoff(launch: { events.append("handoff") }, cancelled: { events.append("cancelled") })
        _ = delegate.beginTermination { allowed in XCTAssertTrue(allowed); replied.open() }
        await replied.wait(); XCTAssertEqual(events, ["joined"])
        delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
        XCTAssertEqual(events, ["joined", "sweep", "handoff"])
        try? FileManager.default.removeItem(at: directory)
    }

    @MainActor func testAuditA204bRejectedQuitCancelsPendingUpdateWithoutStartingHelper() async throws {
        let delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(1), backgroundProcesses: TerminalBackgroundProcesses())
        let replied = ApplicationDelegateTestGate(); var starts = 0, cancelled = 0
        delegate.install { false }
        try delegate.requestTerminationHandoff(launch: { starts += 1 }, cancelled: { cancelled += 1 })
        _ = delegate.beginTermination { allowed in XCTAssertFalse(allowed); replied.open() }
        await replied.wait()
        delegate.applicationWillTerminate(Notification(name: NSApplication.willTerminateNotification))
        XCTAssertEqual(starts, 0); XCTAssertEqual(cancelled, 1)
    }
}

// Every answer that keeps LLMmini open says why. Before, a shutdown that
// returned false, a program that did not stop, a throwing finalizer and a Quit
// repeated while earlier work was still stopping all replied "do not
// terminate" and showed nothing unless a caller happened to.
extension ApplicationDelegateTests {
    @MainActor private final class RefusalLog {
        var shown: [QuitRefusal] = []
        var replies: [Bool] = []
    }

    @MainActor
    private func explainingDelegate(
        _ log: RefusalLog, processes: TerminalBackgroundProcesses = TerminalBackgroundProcesses()
    ) -> ApplicationDelegate {
        let delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(10), backgroundProcesses: processes)
        delegate.actions.explain = { log.shown.append($0) }
        return delegate
    }

    @MainActor func testN29ShutdownThatTurnsTheQuitDownIsExplained() async {
        let log = RefusalLog(), replied = ApplicationDelegateTestGate()
        let delegate = explainingDelegate(log)
        delegate.install { false }

        XCTAssertEqual(delegate.decideTermination { log.replies.append($0); replied.open() }, .terminateLater)
        await replied.wait()

        XCTAssertEqual(log.replies, [false])
        XCTAssertEqual(log.shown, [.workDidNotStop(detail: nil)])
        XCTAssertEqual(log.shown.first?.titleKey, "LLMmini did not quit")
        XCTAssertEqual(log.shown.first?.messageKey,
            "LLMmini stayed open because work it started has not stopped yet. Choose Quit again in a moment.")
    }

    @MainActor func testN29RefusalShowsTheReasonTheAppsOwnHandlerGave() async {
        let log = RefusalLog(), replied = ApplicationDelegateTestGate()
        let delegate = explainingDelegate(log)
        delegate.install { [weak delegate] in
            delegate?.noteRefusalReason("The chat store is read-only.")
            return false
        }

        XCTAssertEqual(delegate.decideTermination { log.replies.append($0); replied.open() }, .terminateLater)
        await replied.wait()

        XCTAssertEqual(log.shown, [.workDidNotStop(detail: "The chat store is read-only.")])
        XCTAssertNil(log.shown.first?.messageKey)
        XCTAssertEqual(log.shown.first?.message, "The chat store is read-only.")
    }

    @MainActor func testN29FinalizerThatThrowsIsExplained() async {
        enum Failure: Error { case injected }
        let log = RefusalLog(), replied = ApplicationDelegateTestGate()
        let delegate = explainingDelegate(log)
        delegate.install(finalize: { throw Failure.injected }) { true }

        XCTAssertEqual(delegate.decideTermination { log.replies.append($0); replied.open() }, .terminateLater)
        await replied.wait()

        XCTAssertEqual(log.replies, [false])
        XCTAssertEqual(log.shown, [.workDidNotStop(detail: nil)])
    }

    @MainActor func testN29ProgramsThatDidNotStopAreExplained() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("QuitNotice-\(UUID())")
        let journalDirectory = root.appendingPathComponent("locked-journal")
        try FileManager.default.createDirectory(at: journalDirectory, withIntermediateDirectories: true)
        let journal = journalDirectory.appendingPathComponent("terminal-processes.json")
        try Data("owned test journal".utf8).write(to: journal)
        try FileManager.default.setAttributes([.posixPermissions: 0o500], ofItemAtPath: journalDirectory.path)
        defer { try? FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: journalDirectory.path) }
        let log = RefusalLog(), replied = ApplicationDelegateTestGate()
        let delegate = explainingDelegate(log, processes: TerminalBackgroundProcesses(storageURL: journal))
        delegate.install { true }

        XCTAssertEqual(delegate.decideTermination { log.replies.append($0); replied.open() }, .terminateLater)
        await replied.wait()

        XCTAssertEqual(log.replies, [false])
        XCTAssertEqual(log.shown, [.workDidNotStop(detail: nil)])
    }

    /// The deadline explains itself once. A Quit repeated while that work was
    /// still stopping used to be turned down without a word.
    @MainActor func testN29QuitRepeatedWhileWorkIsStillStoppingIsExplainedEachTime() async {
        let log = RefusalLog()
        let delegate = explainingDelegate(log)
        let started = ApplicationDelegateTestGate(), release = ApplicationDelegateTestGate(), ended = ApplicationDelegateTestGate()
        delegate.install(cancelled: { ended.open() }) {
            started.open()
            await release.wait()
            return false
        }
        XCTAssertEqual(delegate.decideTermination { log.replies.append($0) }, .terminateLater)
        await started.wait()
        delegate.expirePendingQuitForTesting()
        XCTAssertEqual(log.replies, [false])
        XCTAssertEqual(log.shown, [.stillStopping])
        XCTAssertEqual(log.shown.first?.titleKey, "LLMmini is still stopping")

        XCTAssertEqual(delegate.decideTermination { log.replies.append($0) }, .terminateCancel)
        XCTAssertEqual(log.shown, [.stillStopping, .stillStopping])
        var notices = 0
        XCTAssertEqual(delegate.beginTermination(onDelay: { notices += 1 }) { log.replies.append($0) }, .terminateCancel)
        XCTAssertEqual(notices, 1)

        // The late end of that work is not a second refusal of the same quit.
        release.open()
        await ended.wait()
        XCTAssertEqual(log.shown, [.stillStopping, .stillStopping])
        XCTAssertEqual(log.replies, [false])
    }

    @MainActor func testN29ApprovedQuitAndKeepWorkingExplainNothing() async {
        let saved = ApplicationDelegate.workInProgress
        defer { ApplicationDelegate.workInProgress = saved }
        let log = RefusalLog(), replied = ApplicationDelegateTestGate()
        let delegate = explainingDelegate(log)
        delegate.install { true }
        var questions = 0

        // "Keep Working" is the user's own answer.
        ApplicationDelegate.workInProgress = { true }
        delegate.actions.confirmStoppingWork = { questions += 1; return false }
        XCTAssertEqual(delegate.decideTermination { log.replies.append($0) }, .terminateCancel)
        XCTAssertEqual(questions, 1)
        XCTAssertTrue(log.replies.isEmpty)

        delegate.actions.confirmStoppingWork = { questions += 1; return true }
        XCTAssertEqual(delegate.decideTermination { log.replies.append($0); replied.open() }, .terminateLater)
        await replied.wait()
        XCTAssertEqual(questions, 2)
        XCTAssertEqual(log.replies, [true])
        XCTAssertTrue(log.shown.isEmpty)
    }

    func testN29RefusalTextsAreTranslatedInEveryShippedLanguage() throws {
        let refusals: [QuitRefusal] = [.stillStopping, .workDidNotStop(detail: nil)]
        let keys = refusals.flatMap { [$0.titleKey, $0.messageKey].compactMap { $0 } }
        XCTAssertEqual(keys.count, 4)
        for language in ["ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr",
                         "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"] {
            let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj").flatMap(Bundle.init(url:)))
            for key in keys {
                let translated = bundle.localizedString(forKey: key, value: "MISSING_N29_TRANSLATION", table: nil)
                XCTAssertNotEqual(translated, "MISSING_N29_TRANSLATION", language + ": " + key)
                XCTAssertNotEqual(translated, key, language + ": " + key)
                XCTAssertFalse(translated.isEmpty)
            }
        }
        for refusal in refusals {
            XCTAssertFalse(refusal.title.isEmpty)
            XCTAssertFalse(refusal.message.isEmpty)
        }
    }
}
