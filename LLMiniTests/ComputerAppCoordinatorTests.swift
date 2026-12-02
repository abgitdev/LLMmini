import os
import XCTest
@testable import LLMini

@MainActor
final class ComputerAppCoordinatorTests: XCTestCase {
    private final class Permissions: ComputerPermissionProviding {
        var state = ComputerPermissionState(screenCapture: true, accessibility: true)
        func currentState() -> ComputerPermissionState { state }
        func requestScreenCapture() -> Bool { state.screenCapture }
        func requestAccessibility() -> Bool { state.accessibility }
    }
    private let textEdit = ComputerAppChoice(bundleIdentifier: "com.apple.TextEdit", applicationName: "TextEdit")

    private func runIdentity() async throws -> RunSupervisor.RunID {
        let supervisor = RunSupervisor()
        let handle = try supervisor.start(operation: { _ in })
        _ = try await supervisor.wait(for: handle)
        return handle.id
    }

    func testAppGrantNeedsNoModelOrFolderAndIsIsolatedToItsChat() throws {
        let app = textEdit
        let coordinator = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] })
        let first = ChatThread(title: "First")
        let second = ChatThread(title: "Second")
        XCTAssertFalse(first.agentMode)
        XCTAssertNil(first.projectPath)
        try coordinator.allow(app, for: first.runtimeDescriptor)
        XCTAssertEqual(coordinator.access(for: first.runtimeDescriptor)?.bundleIdentifier, app.bundleIdentifier)
        XCTAssertNil(coordinator.access(for: second.runtimeDescriptor))
        XCTAssertFalse(first.agentMode)
        XCTAssertNil(first.projectPath)
    }

    func testUnavailableAppAndMissingOSPermissionCannotCreateGrant() throws {
        let permissions = Permissions()
        let app = textEdit
        let coordinator = ComputerAppCoordinator(permissions: permissions, appCatalog: { [] },
                                                 installedApplication: { _ in nil })
        let thread = ChatThread(title: "Test")
        XCTAssertThrowsError(try coordinator.allow(app, for: thread.runtimeDescriptor))
        XCTAssertNil(coordinator.access(for: thread.runtimeDescriptor))
        permissions.state = .init(screenCapture: true, accessibility: false)
        let denied = ComputerAppCoordinator(permissions: permissions, appCatalog: { [app] })
        XCTAssertThrowsError(try denied.allow(app, for: thread.runtimeDescriptor))
        XCTAssertNil(denied.access(for: thread.runtimeDescriptor))
    }

    /// The composer may allow an app that is installed and not running: its
    /// run starts it. Computer's exclusions still hold, and an app that is
    /// neither running nor installed is still unavailable.
    func testAnInstalledAppThatIsNotRunningCanBeAllowedAndTheGrantRemembersWhereItIs() throws {
        let notes = ComputerAppChoice(bundleIdentifier: "com.apple.Notes", applicationName: "Notes")
        let password = ComputerAppChoice(bundleIdentifier: "com.1password.1password", applicationName: "1Password")
        let own = ComputerAppChoice(bundleIdentifier: try XCTUnwrap(Bundle.main.bundleIdentifier), applicationName: "LLMmini")
        let installed = [textEdit, password, own]
        let locations = ["com.apple.Notes": "/Applications/Notes.app", "com.apple.TextEdit": "/System/Applications/TextEdit.app"]
        let coordinator = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [notes] },
            scheduledApplicationURL: { bundle in locations[bundle].map { URL(fileURLWithPath: $0) } },
            installedApplication: { bundle in installed.first { $0.bundleIdentifier == bundle } })
        let thread = ChatThread(title: "Installed")
        try coordinator.allow(textEdit, for: thread.runtimeDescriptor)
        let grant = try XCTUnwrap(coordinator.access(for: thread.runtimeDescriptor))
        XCTAssertEqual(grant.bundleIdentifier, textEdit.bundleIdentifier)
        XCTAssertEqual(grant.applicationURL, URL(fileURLWithPath: "/System/Applications/TextEdit.app"))
        try coordinator.setObservationMode(.visual, for: thread.runtimeDescriptor)
        XCTAssertEqual(coordinator.access(for: thread.runtimeDescriptor)?.applicationURL, grant.applicationURL,
                       "A changed input keeps where the app is")
        try coordinator.allow(notes, for: thread.runtimeDescriptor)
        XCTAssertEqual(coordinator.access(for: thread.runtimeDescriptor)?.applicationURL,
                       URL(fileURLWithPath: "/Applications/Notes.app"))

        let other = ChatThread(title: "Refused")
        for app in [password, own, ComputerAppChoice(bundleIdentifier: "com.example.not-installed", applicationName: "Missing")] {
            XCTAssertThrowsError(try coordinator.allow(app, for: other.runtimeDescriptor), app.applicationName) {
                XCTAssertEqual($0 as? ComputerAppAccessError, .unavailable)
            }
        }
        XCTAssertNil(coordinator.access(for: other.runtimeDescriptor))
    }

    /// A chat run starts its app only through a launcher; a test host gets
    /// none unless its test supplies one, and that one is given the grant.
    func testAChatLauncherIsNeverMadeInATestHostUnlessTheTestSuppliesOne() throws {
        let app = textEdit
        let access = ComputerAppAccess(bundleIdentifier: app.bundleIdentifier, applicationName: app.applicationName,
            revision: UUID(), applicationURL: URL(fileURLWithPath: "/System/Applications/TextEdit.app"))
        XCTAssertNil(ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] }).chatLauncher(for: access))
        let asked = OSAllocatedUnfairLock(initialState: [ComputerAppAccess]())
        let supplied = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] }, chatLauncher: { access in
            asked.withLock { $0.append(access) }
            return ComputerAppLauncher(isRunning: { true }, location: { throw ComputerAppLauncher.failed },
                                       open: { _, completion in completion(nil) }, isReady: { true })
        })
        XCTAssertNotNil(supplied.chatLauncher(for: access))
        XCTAssertEqual(asked.withLock { $0 }, [access])
    }

    func testDiscoveryHidesUpstreamBlockedPasswordManagersAndKeepsOtherApps() {
        let blockedBundleIdentifiers = [
            "com.1password.1password",
            "com.1password.safari",
            "com.bitwarden.desktop",
            "com.dashlane.dashlanephonefinal",
            "com.lastpass.LastPass",
            "com.nordsec.nordpass",
            "me.proton.pass.electron",
            "me.proton.pass.catalyst",
        ]
        let blocked = blockedBundleIdentifiers.map {
            ComputerAppChoice(bundleIdentifier: $0, applicationName: "Password Manager")
        }
        let safari = ComputerAppChoice(
            bundleIdentifier: "com.apple.Safari",
            applicationName: "Safari"
        )
        let coordinator = ComputerAppCoordinator(
            permissions: Permissions(),
            appCatalog: { blocked + [self.textEdit, safari] }
        )

        XCTAssertEqual(coordinator.availableApps(), [textEdit, safari])
    }

    func testChangedGrantCannotStartUsingStaleRevision() async throws {
        let app = textEdit
        let coordinator = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] })
        let thread = ChatThread(title: "Test")
        try coordinator.allow(app, for: thread.runtimeDescriptor)
        let old = try XCTUnwrap(coordinator.access(for: thread.runtimeDescriptor))
        try coordinator.revoke(for: thread.runtimeDescriptor)
        try coordinator.allow(app, for: thread.runtimeDescriptor)
        XCTAssertNotEqual(coordinator.access(for: thread.runtimeDescriptor), old)
        let runID = try await runIdentity()
        do {
            _ = try await coordinator.begin(runID: runID, access: old, thread: thread.runtimeDescriptor)
            XCTFail("A revoked grant must never become execution authority")
        } catch ComputerAppAccessError.changed {} catch { XCTFail("Unexpected error: \(error)") }
        XCTAssertFalse(coordinator.isRunning)
    }

    func testObservationModeChangeRevisesGrantAndFailedSaveRestoresExactAuthority() throws {
        enum SaveFailure: Error { case failed }
        let app = textEdit
        let coordinator = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] })
        let thread = ChatThread(title: "Mode")
        try coordinator.allow(app, for: thread.runtimeDescriptor)
        let original = try XCTUnwrap(coordinator.access(for: thread.runtimeDescriptor))
        XCTAssertEqual(original.observationMode, .accessibleText)
        XCTAssertThrowsError(try coordinator.setObservationMode(.visual, for: thread.runtimeDescriptor) {
            throw SaveFailure.failed
        })
        XCTAssertEqual(coordinator.access(for: thread.runtimeDescriptor), original)
        try coordinator.setObservationMode(.visual, for: thread.runtimeDescriptor)
        let visual = try XCTUnwrap(coordinator.access(for: thread.runtimeDescriptor))
        XCTAssertEqual(visual.observationMode, .visual)
        XCTAssertNotEqual(visual.revision, original.revision)
        try coordinator.setObservationMode(.visual, for: thread.runtimeDescriptor)
        XCTAssertEqual(coordinator.access(for: thread.runtimeDescriptor), visual)
    }

    func testBackendModeMustMatchCurrentGrantAndCannotChangeWhileRunning() async throws {
        let app = textEdit
        let coordinator = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] })
        let thread = ChatThread(title: "Mode")
        try coordinator.allow(app, for: thread.runtimeDescriptor)
        let access = try XCTUnwrap(coordinator.access(for: thread.runtimeDescriptor))
        let runID = try await runIdentity()
        do {
            _ = try await coordinator.begin(runID: runID, access: access, thread: thread.runtimeDescriptor,
                observationMode: .visual)
            XCTFail("A backend override must not widen the selected mode")
        } catch ComputerAppAccessError.changed {} catch { XCTFail("Unexpected error: \(error)") }
        XCTAssertFalse(coordinator.isRunning)
        let backend = try await coordinator.begin(runID: runID, access: access, thread: thread.runtimeDescriptor)
        XCTAssertEqual(backend.observationMode, .accessibleText)
        XCTAssertThrowsError(try coordinator.setObservationMode(.visual, for: thread.runtimeDescriptor))
        await coordinator.finish(runID: runID)
        try coordinator.setObservationMode(.visual, for: thread.runtimeDescriptor)
        let visual = try XCTUnwrap(coordinator.access(for: thread.runtimeDescriptor))
        let visualBackend = try await coordinator.begin(runID: runID, access: visual, thread: thread.runtimeDescriptor)
        XCTAssertEqual(visualBackend.observationMode, .visual)
        await coordinator.finish(runID: runID)
    }

    func testNativeCleanupKeepsChatGrantButShutdownClearsIt() async throws {
        let app = textEdit
        let coordinator = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] })
        let thread = ChatThread(title: "Test")
        try coordinator.allow(app, for: thread.runtimeDescriptor)
        let access = try XCTUnwrap(coordinator.access(for: thread.runtimeDescriptor))
        let runID = try await runIdentity()
        let staleRunID = try await runIdentity()
        _ = try await coordinator.begin(runID: runID, access: access, thread: thread.runtimeDescriptor)
        XCTAssertTrue(coordinator.isRunning)
        XCTAssertThrowsError(try coordinator.revoke(for: thread.runtimeDescriptor))
        await coordinator.finish(runID: staleRunID)
        XCTAssertTrue(coordinator.isRunning, "Stale cleanup cannot end a newer task")
        await coordinator.finish(runID: runID)
        XCTAssertFalse(coordinator.isRunning)
        XCTAssertEqual(coordinator.access(for: thread.runtimeDescriptor), access)
        await coordinator.shutdown()
        XCTAssertNil(coordinator.access(for: thread.runtimeDescriptor))
    }

    func testLiveResultsAreBoundedChatLocalAndClearedBeforeNewRunAndRevocation() async throws {
        let app = textEdit
        let coordinator = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] })
        let thread = ChatThread(title: "Live results"), sibling = ChatThread(title: "Other chat")
        try coordinator.allow(app, for: thread.runtimeDescriptor)
        let access = try XCTUnwrap(coordinator.access(for: thread.runtimeDescriptor))
        let first = try await runIdentity(), old = UUID(), recent = UUID()
        _ = try await coordinator.begin(runID: first, access: access, thread: thread.runtimeDescriptor)
        coordinator.recordLiveResult(.init(callID: old, text: "old"), for: thread.runtimeDescriptor)
        for _ in 0..<ComputerAppEvidenceJournal.maximumEntries {
            coordinator.recordLiveResult(.init(callID: UUID(), text: "intermediate"), for: thread.runtimeDescriptor)
        }
        coordinator.recordLiveResult(.init(callID: recent, text: String(repeating: "界", count: 2_048)), for: thread.runtimeDescriptor)
        XCTAssertNil(coordinator.liveResult(callIdentifier: old.uuidString, for: thread.runtimeDescriptor))
        let text = try XCTUnwrap(coordinator.liveResult(callIdentifier: recent.uuidString, for: thread.runtimeDescriptor))
        XCTAssertLessThanOrEqual(text.utf8.count, 2_048)
        XCTAssertNil(coordinator.liveResult(callIdentifier: recent.uuidString, for: sibling.runtimeDescriptor))
        await coordinator.finish(runID: first)
        XCTAssertEqual(coordinator.liveResult(callIdentifier: recent.uuidString, for: thread.runtimeDescriptor), text)
        let second = try await runIdentity()
        _ = try await coordinator.begin(runID: second, access: access, thread: thread.runtimeDescriptor)
        XCTAssertNil(coordinator.liveResult(callIdentifier: recent.uuidString, for: thread.runtimeDescriptor))
        coordinator.recordLiveResult(.init(callID: recent, text: "new"), for: thread.runtimeDescriptor)
        await coordinator.finish(runID: second)
        try coordinator.revoke(for: thread.runtimeDescriptor)
        XCTAssertNil(coordinator.liveResult(callIdentifier: recent.uuidString, for: thread.runtimeDescriptor))
    }

    func testQuitPreparationJoinsBackendButRetainsGrantMemoryAndRuntimeAdmission() async throws {
        let app = textEdit
        let coordinator = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] })
        let thread = ChatThread(title: "Rejected Quit")
        try coordinator.allow(app, for: thread.runtimeDescriptor)
        let access = try XCTUnwrap(coordinator.access(for: thread.runtimeDescriptor))
        let runID = try await runIdentity()
        let backend = try await coordinator.begin(runID: runID, access: access, thread: thread.runtimeDescriptor)
        let memory = PersistentMemoryStore()
        _ = try await memory.saveDocument(.userMemory, content: "Session document survives rejected Quit", expectedIdentity: nil)
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor(), memoryStore: memory, computerApps: coordinator)
        try await runtime.prepareForTermination()
        let stopped = await backend.isStopped
        let document = try await memory.loadDocument(.userMemory)
        XCTAssertTrue(stopped)
        XCTAssertFalse(coordinator.isRunning)
        XCTAssertFalse(coordinator.isStopping)
        XCTAssertEqual(coordinator.access(for: thread.runtimeDescriptor), access)
        XCTAssertEqual(document.content, "Session document survives rejected Quit")
        XCTAssertEqual(runtime.runSupervisor.state, .idle)
        let resumed = try runtime.startRun(operation: { _ in })
        let outcome = try await runtime.runSupervisor.wait(for: resumed)
        XCTAssertEqual(outcome, .completed)
        await memory.clearAll()
    }

}

/// The Security API can remain inside an uninterruptible synchronous query.
/// Tests release this gate explicitly; its fallback only prevents a failed
/// implementation from leaving an unjoined worker in the test host.
private final class ScheduledAuthorizationQueryGate: @unchecked Sendable {
    enum Kind: Equatable { case strict, live }
    enum QueryError: Error { case expected }
    struct Snapshot {
        var strictQueries = 0
        var liveQueries = 0
        var blockedEntries = 0
        var blockedExits = 0
        var timedOut = 0
        var mainThreadQueries = 0
    }

    let entered = XCTestExpectation(description: "Scheduled authorization query entered")
    private let lock = NSLock()
    private let releaseGate = DispatchSemaphore(value: 0)
    private var state = Snapshot()
    private var blockedKind: Kind?
    private var didBlock = false
    private let fails: Bool

    init(blocking kind: Kind? = .strict, fails: Bool = false) {
        blockedKind = kind
        self.fails = fails
    }

    var snapshot: Snapshot { lock.withLock { state } }
    func arm(_ kind: Kind) { lock.withLock { blockedKind = kind } }
    func release() { releaseGate.signal() }

    func query(_ kind: Kind) throws {
        let blocks = lock.withLock {
            switch kind {
            case .strict: state.strictQueries += 1
            case .live: state.liveQueries += 1
            }
            if Thread.isMainThread { state.mainThreadQueries += 1 }
            guard blockedKind == kind, !didBlock else { return false }
            didBlock = true
            state.blockedEntries += 1
            return true
        }
        guard blocks else { return }
        entered.fulfill()
        defer { lock.withLock { state.blockedExits += 1 } }
        if releaseGate.wait(timeout: .now() + 2) == .timedOut {
            lock.withLock { state.timedOut += 1 }
        }
        if fails { throw QueryError.expected }
    }
}

@MainActor
final class ScheduledAuthorizationPreparationTests: XCTestCase {
    private final class Permissions: ComputerPermissionProviding {
        var state = ComputerPermissionState(screenCapture: true, accessibility: true)
        func currentState() -> ComputerPermissionState { state }
        func requestScreenCapture() -> Bool { state.screenCapture }
        func requestAccessibility() -> Bool { state.accessibility }
    }
    private final class CurrentState {
        var persistentCurrent = true
        var persistentChecks = 0
        var backendStarts = 0
        let recordID = UUID()
    }
    private struct Fixture {
        let coordinator: ComputerAppCoordinator
        let authorization: ScheduledComputerRunAuthorization
        let thread: ChatThread
        let access: ComputerAppAccess
        let runID: RunSupervisor.RunID
        let permissions: Permissions
        let state: CurrentState
    }

    private func runIdentity() async throws -> RunSupervisor.RunID {
        let supervisor = RunSupervisor()
        let handle = try supervisor.start(operation: { _ in })
        _ = try await supervisor.wait(for: handle)
        return handle.id
    }

    private func makeFixture(_ gate: ScheduledAuthorizationQueryGate) async throws -> Fixture {
        let app = ComputerAppChoice(bundleIdentifier: "fixture.scheduled.authorization", applicationName: "Authorization Fixture")
        let identity = ScheduledAppCodeIdentity(applicationPath: "/synthetic/Authorization.app",
            bundleIdentifier: app.bundleIdentifier, signingIdentifier: "fixture.scheduled.authorization",
            teamIdentifier: "FIXTURE", codeHash: Data([4, 3, 2, 1]))
        let process = ComputerAppProcessIdentity(bundleIdentifier: app.bundleIdentifier, processID: 101,
            startSeconds: 1, startMicroseconds: 0, executablePath: "/synthetic/Authorization.app/Contents/MacOS/Fixture")
        let validator = ScheduledComputerLiveValidator(identity: identity, process: { process },
            strict: { try gate.query(.strict) }, live: { try gate.query(.live) })
        let thread = ChatThread(title: "Scheduled authorization owner")
        let grant = ScheduledComputerGrant(selection: .init(app: app, identity: identity, observationMode: .accessibleText),
            taskID: UUID(), ownerChatID: thread.id)
        let state = CurrentState(), permissions = Permissions()
        let authorization = ScheduledComputerRunAuthorization(grant: grant, liveValidator: validator) { recordID in
            state.persistentChecks += 1
            guard state.persistentCurrent, recordID == state.recordID else { throw ScheduledTaskError.computerAccessMissing }
        }
        try authorization.bindRecord(state.recordID)
        let coordinator = ComputerAppCoordinator(permissions: permissions, appCatalog: { [app] },
            modeAwareBackendFactory: { bundle, mode in
                state.backendStarts += 1
                return try ComputerAppBackend(allowedBundleIdentifier: bundle, observationMode: mode)
            })
        return Fixture(coordinator: coordinator, authorization: authorization, thread: thread,
            access: try grant.access, runID: try await runIdentity(), permissions: permissions, state: state)
    }

    private func begin(_ fixture: Fixture) -> Task<Result<Void, Error>, Never> {
        Task { @MainActor in
            do {
                _ = try await fixture.coordinator.begin(runID: fixture.runID, access: fixture.access,
                    thread: fixture.thread.runtimeDescriptor, scheduledAuthorization: fixture.authorization)
                return .success(())
            } catch { return .failure(error) }
        }
    }

    private func validate(_ fixture: Fixture) -> Task<Result<Void, Error>, Never> {
        Task { @MainActor in
            do {
                try await fixture.coordinator.validateScheduledAuthorization(fixture.authorization, runID: fixture.runID,
                    access: fixture.access, thread: fixture.thread.runtimeDescriptor, strictCode: false)
                return .success(())
            } catch { return .failure(error) }
        }
    }

    private func heartbeatWhileBlocked(_ gate: ScheduledAuthorizationQueryGate,
                                       file: StaticString = #filePath, line: UInt = #line) async {
        let heartbeat = expectation(description: "MainActor runs during blocked scheduled authorization")
        let pulse = Task { @MainActor in
            let state = gate.snapshot
            XCTAssertEqual(state.blockedEntries, 1, file: file, line: line)
            XCTAssertEqual(state.blockedExits, 0, "The UI must respond before the expensive query completes", file: file, line: line)
            heartbeat.fulfill()
        }
        await fulfillment(of: [heartbeat], timeout: 1)
        await pulse.value
    }

    private func assertJoined(_ gate: ScheduledAuthorizationQueryGate,
                              file: StaticString = #filePath, line: UInt = #line) {
        let state = gate.snapshot
        XCTAssertEqual(state.blockedEntries, 1, file: file, line: line)
        XCTAssertEqual(state.blockedExits, 1, "The owner must join the blocked query", file: file, line: line)
        XCTAssertEqual(state.timedOut, 0, "The query must be released explicitly", file: file, line: line)
        XCTAssertEqual(state.mainThreadQueries, 0, "Both strict and live signing queries must stay off MainActor", file: file, line: line)
    }

    private func assertRejected(_ result: Result<Void, Error>,
                                file: StaticString = #filePath, line: UInt = #line) {
        if case .success = result {
            XCTFail("Stale or cancelled authorization must not admit an operation", file: file, line: line)
        }
    }

    func testScheduledBeginKeepsMainActorResponsiveAndPublishesOnlyAfterSuccessfulQuery() async throws {
        let gate = ScheduledAuthorizationQueryGate(), fixture = try await makeFixture(gate)
        let operation = begin(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        await heartbeatWhileBlocked(gate)
        XCTAssertTrue(fixture.coordinator.isRunning, "The preparing run reserves native admission")
        XCTAssertEqual(fixture.state.backendStarts, 0)
        gate.release()
        if case .failure(let error) = await operation.value { XCTFail("Unexpected authorization failure: \(error)") }
        XCTAssertEqual(fixture.state.backendStarts, 1)
        XCTAssertEqual(fixture.state.persistentChecks, 2, "Persistent ownership must be checked after the worker returns")
        assertJoined(gate)
        await fixture.coordinator.finish(runID: fixture.runID)
        await fixture.coordinator.shutdown()
    }

    func testScheduledBeginQueryErrorKeepsMainActorResponsiveAndNeverCreatesBackend() async throws {
        let gate = ScheduledAuthorizationQueryGate(fails: true), fixture = try await makeFixture(gate)
        let operation = begin(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        await heartbeatWhileBlocked(gate)
        gate.release()
        let result = await operation.value
        assertRejected(result)
        if case .failure(let error) = result { XCTAssertTrue(error is ScheduledAuthorizationQueryGate.QueryError) }
        XCTAssertEqual(fixture.state.backendStarts, 0)
        XCTAssertFalse(fixture.coordinator.isRunning)
        assertJoined(gate)
        await fixture.coordinator.shutdown()
    }

    func testCancelledScheduledBeginJoinsQueryAndNeverCreatesBackend() async throws {
        let gate = ScheduledAuthorizationQueryGate(), fixture = try await makeFixture(gate)
        let operation = begin(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        operation.cancel()
        let returned = expectation(description: "Cancellation waits for the blocked authorization worker")
        returned.isInverted = true
        let observer = Task { @MainActor in _ = await operation.value; returned.fulfill() }
        await fulfillment(of: [returned], timeout: 0.1)
        await heartbeatWhileBlocked(gate)
        gate.release()
        let result = await operation.value
        await observer.value
        assertRejected(result)
        if case .failure(let error) = result { XCTAssertTrue(error is CancellationError) }
        XCTAssertEqual(fixture.state.backendStarts, 0)
        XCTAssertFalse(fixture.coordinator.isRunning)
        assertJoined(gate)
        await fixture.coordinator.shutdown()
    }

    func testTaskRevocationDuringScheduledBeginRejectsPreparedAuthority() async throws {
        let gate = ScheduledAuthorizationQueryGate(), fixture = try await makeFixture(gate)
        let operation = begin(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertEqual(fixture.coordinator.revokeScheduledTask(fixture.authorization.taskID), fixture.runID)
        gate.release()
        assertRejected(await operation.value)
        XCTAssertEqual(fixture.state.backendStarts, 0)
        XCTAssertFalse(fixture.coordinator.isRunning)
        assertJoined(gate)
        await fixture.coordinator.shutdown()
    }

    func testChatDeletionDuringScheduledBeginRejectsPreparedAuthority() async throws {
        let gate = ScheduledAuthorizationQueryGate(), fixture = try await makeFixture(gate)
        let operation = begin(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        fixture.coordinator.removeAccess(forDeletedChatID: fixture.thread.runtimeDescriptor.identity)
        gate.release()
        assertRejected(await operation.value)
        XCTAssertEqual(fixture.state.backendStarts, 0)
        XCTAssertFalse(fixture.coordinator.isRunning)
        assertJoined(gate)
        await fixture.coordinator.shutdown()
    }

    func testPersistentRebindDuringScheduledBeginRejectsPreparedAuthority() async throws {
        let gate = ScheduledAuthorizationQueryGate(), fixture = try await makeFixture(gate)
        let operation = begin(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        fixture.state.persistentCurrent = false
        gate.release()
        assertRejected(await operation.value)
        XCTAssertEqual(fixture.state.persistentChecks, 2)
        XCTAssertEqual(fixture.state.backendStarts, 0)
        XCTAssertFalse(fixture.coordinator.isRunning)
        assertJoined(gate)
        await fixture.coordinator.shutdown()
    }

    func testPermissionLossDuringScheduledBeginRejectsPreparedAuthority() async throws {
        let gate = ScheduledAuthorizationQueryGate(), fixture = try await makeFixture(gate)
        let operation = begin(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        fixture.permissions.state = .init(screenCapture: true, accessibility: false)
        gate.release()
        let result = await operation.value
        assertRejected(result)
        if case .failure(let error) = result {
            if case .permissionRequired? = error as? ComputerAppAccessError {
            } else {
                XCTFail("Expected permission loss, received \(error)")
            }
        }
        XCTAssertEqual(fixture.state.backendStarts, 0)
        XCTAssertFalse(fixture.coordinator.isRunning)
        assertJoined(gate)
        await fixture.coordinator.shutdown()
    }

    func testCompetingBeginCannotReplacePendingScheduledRun() async throws {
        let gate = ScheduledAuthorizationQueryGate(), fixture = try await makeFixture(gate)
        let competingRunID = try await runIdentity()
        let operation = begin(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        do {
            _ = try await fixture.coordinator.begin(runID: competingRunID, access: fixture.access,
                thread: fixture.thread.runtimeDescriptor, scheduledAuthorization: fixture.authorization)
            XCTFail("The pending run must retain its admission reservation")
        } catch ComputerAppAccessError.busy {
        } catch { XCTFail("Expected busy admission, received \(error)") }
        XCTAssertEqual(fixture.state.backendStarts, 0)
        await heartbeatWhileBlocked(gate)
        gate.release()
        if case .failure(let error) = await operation.value { XCTFail("Reserved run failed: \(error)") }
        XCTAssertEqual(fixture.state.backendStarts, 1)
        assertJoined(gate)
        await fixture.coordinator.finish(runID: fixture.runID)
        await fixture.coordinator.shutdown()
    }

    func testFinishJoinsPendingScheduledBeginAndPreventsBackendCreation() async throws {
        let gate = ScheduledAuthorizationQueryGate(), fixture = try await makeFixture(gate)
        let operation = begin(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        let returned = expectation(description: "Finish joins pending authorization")
        returned.isInverted = true
        let finish = Task { @MainActor in await fixture.coordinator.finish(runID: fixture.runID); returned.fulfill() }
        await fulfillment(of: [returned], timeout: 0.1)
        XCTAssertTrue(fixture.coordinator.isStopping)
        await heartbeatWhileBlocked(gate)
        gate.release()
        await finish.value
        assertRejected(await operation.value)
        XCTAssertEqual(fixture.state.backendStarts, 0)
        XCTAssertFalse(fixture.coordinator.isRunning)
        XCTAssertFalse(fixture.coordinator.isStopping)
        assertJoined(gate)
        await fixture.coordinator.shutdown()
    }

    func testShutdownJoinsPendingScheduledBeginAndPreventsBackendCreation() async throws {
        let gate = ScheduledAuthorizationQueryGate(), fixture = try await makeFixture(gate)
        let operation = begin(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        let returned = expectation(description: "Shutdown joins pending authorization")
        returned.isInverted = true
        let shutdown = Task { @MainActor in await fixture.coordinator.shutdown(); returned.fulfill() }
        await fulfillment(of: [returned], timeout: 0.1)
        XCTAssertThrowsError(try fixture.authorization.token.check(), "Quit must revoke native admission before waiting for identity workers")
        await heartbeatWhileBlocked(gate)
        gate.release()
        await shutdown.value
        assertRejected(await operation.value)
        XCTAssertEqual(fixture.state.backendStarts, 0)
        XCTAssertFalse(fixture.coordinator.isRunning)
        XCTAssertFalse(fixture.coordinator.isStopping)
        assertJoined(gate)
    }

    func testPerToolLiveQueryStaysOffMainActorAndRechecksPersistentAuthority() async throws {
        let gate = ScheduledAuthorizationQueryGate(blocking: nil), fixture = try await makeFixture(gate)
        _ = try await fixture.coordinator.begin(runID: fixture.runID, access: fixture.access,
            thread: fixture.thread.runtimeDescriptor, scheduledAuthorization: fixture.authorization)
        gate.arm(.live)
        let operation = validate(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        await heartbeatWhileBlocked(gate)
        fixture.state.persistentCurrent = false
        gate.release()
        assertRejected(await operation.value)
        XCTAssertEqual(fixture.state.persistentChecks, 4)
        XCTAssertEqual(fixture.state.backendStarts, 1)
        XCTAssertEqual(gate.snapshot.strictQueries, 1, "Repeated actions retain the validated process birth")
        assertJoined(gate)
        await fixture.coordinator.finish(runID: fixture.runID)
        await fixture.coordinator.shutdown()
    }

    func testPerToolLiveQuerySucceedsOnlyAfterItsWorkerJoins() async throws {
        let gate = ScheduledAuthorizationQueryGate(blocking: nil), fixture = try await makeFixture(gate)
        _ = try await fixture.coordinator.begin(runID: fixture.runID, access: fixture.access,
            thread: fixture.thread.runtimeDescriptor, scheduledAuthorization: fixture.authorization)
        gate.arm(.live)
        let operation = validate(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        await heartbeatWhileBlocked(gate)
        gate.release()
        if case .failure(let error) = await operation.value { XCTFail("Valid per-tool authority failed: \(error)") }
        XCTAssertEqual(fixture.state.persistentChecks, 4)
        XCTAssertEqual(fixture.state.backendStarts, 1)
        XCTAssertEqual(gate.snapshot.strictQueries, 1)
        assertJoined(gate)
        await fixture.coordinator.finish(runID: fixture.runID)
        await fixture.coordinator.shutdown()
    }

    func testPerToolLiveQueryCannotOutliveTaskRevocation() async throws {
        let gate = ScheduledAuthorizationQueryGate(blocking: nil), fixture = try await makeFixture(gate)
        _ = try await fixture.coordinator.begin(runID: fixture.runID, access: fixture.access,
            thread: fixture.thread.runtimeDescriptor, scheduledAuthorization: fixture.authorization)
        gate.arm(.live)
        let operation = validate(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        XCTAssertEqual(fixture.coordinator.revokeScheduledTask(fixture.authorization.taskID), fixture.runID)
        gate.release()
        assertRejected(await operation.value)
        XCTAssertEqual(fixture.state.backendStarts, 1)
        assertJoined(gate)
        await fixture.coordinator.finish(runID: fixture.runID)
        await fixture.coordinator.shutdown()
    }

    func testPerToolLiveQueryErrorKeepsMainActorResponsiveAndRejectsAuthority() async throws {
        let gate = ScheduledAuthorizationQueryGate(blocking: nil, fails: true), fixture = try await makeFixture(gate)
        _ = try await fixture.coordinator.begin(runID: fixture.runID, access: fixture.access,
            thread: fixture.thread.runtimeDescriptor, scheduledAuthorization: fixture.authorization)
        gate.arm(.live)
        let operation = validate(fixture)
        await fulfillment(of: [gate.entered], timeout: 3)
        await heartbeatWhileBlocked(gate)
        gate.release()
        let result = await operation.value
        assertRejected(result)
        if case .failure(let error) = result { XCTAssertTrue(error is ScheduledAuthorizationQueryGate.QueryError) }
        XCTAssertEqual(fixture.state.backendStarts, 1)
        assertJoined(gate)
        await fixture.coordinator.finish(runID: fixture.runID)
        await fixture.coordinator.shutdown()
    }
}

/// A deliberately uninterruptible signing query models Security's synchronous
/// APIs. The timeout only releases a broken implementation so its worker can
/// still be joined; every passing case explicitly releases the query first.
private final class ScheduledIdentityWorkerGate: @unchecked Sendable {
    enum QueryError: Error { case expected }
    struct Snapshot {
        var entered = 0
        var exited = 0
        var timedOut = 0
        var mainThreadEntries = 0
    }

    let entered = XCTestExpectation(description: "Identity query entered")
    private let lock = NSLock()
    private let releaseGate = DispatchSemaphore(value: 0)
    private var state = Snapshot()
    private let fails: Bool

    init(fails: Bool = false) { self.fails = fails }

    var snapshot: Snapshot { lock.withLock { state } }
    func release() { releaseGate.signal() }

    func query(_ url: URL, _ bundleIdentifier: String) throws -> ScheduledAppCodeIdentity {
        lock.withLock {
            state.entered += 1
            if Thread.isMainThread { state.mainThreadEntries += 1 }
        }
        entered.fulfill()
        defer { lock.withLock { state.exited += 1 } }
        if releaseGate.wait(timeout: .now() + 2) == .timedOut {
            lock.withLock { state.timedOut += 1 }
        }
        if fails { throw QueryError.expected }
        return .init(applicationPath: url.path, bundleIdentifier: bundleIdentifier,
                     signingIdentifier: "fixture.scheduled.identity", teamIdentifier: "FIXTURE",
                     codeHash: Data([1, 2, 3, 4]))
    }
}

@MainActor
final class ScheduledIdentityPreparationTests: XCTestCase {
    private final class Permissions: ComputerPermissionProviding {
        var state = ComputerPermissionState(screenCapture: true, accessibility: true)
        func currentState() -> ComputerPermissionState { state }
        func requestScreenCapture() -> Bool { state.screenCapture }
        func requestAccessibility() -> Bool { state.accessibility }
    }
    private final class Resolution {
        var url: URL? = URL(fileURLWithPath: "/synthetic/ScheduledIdentity.app")
    }
    private let app = ComputerAppChoice(bundleIdentifier: "fixture.scheduled.identity", applicationName: "Identity Fixture")

    private func makeCoordinator(_ gate: ScheduledIdentityWorkerGate, permissions: Permissions,
                                 resolution: Resolution) -> ComputerAppCoordinator {
        let app = app
        return ComputerAppCoordinator(permissions: permissions, appCatalog: { [app] },
            scheduledApplicationURL: { _ in resolution.url },
            scheduledIdentityQuery: { try gate.query($0, $1) })
    }

    private func select(_ coordinator: ComputerAppCoordinator,
                        isCurrent: @escaping @MainActor () -> Bool = { true }) -> Task<Result<ScheduledComputerSelection, Error>, Never> {
        let app = app
        return Task { @MainActor in
            do {
                return .success(try await coordinator.scheduledSelection(app, observationMode: .accessibleText,
                                                                       isCurrent: isCurrent))
            } catch { return .failure(error) }
        }
    }

    private func heartbeatWhileBlocked(_ gate: ScheduledIdentityWorkerGate,
                                       file: StaticString = #filePath, line: UInt = #line) async {
        let heartbeat = expectation(description: "MainActor heartbeat while signing query is blocked")
        let pulse = Task { @MainActor in
            let state = gate.snapshot
            XCTAssertEqual(state.entered, 1, file: file, line: line)
            XCTAssertEqual(state.exited, 0, "MainActor must run before the blocked query completes", file: file, line: line)
            heartbeat.fulfill()
        }
        await fulfillment(of: [heartbeat], timeout: 1)
        await pulse.value
    }

    private func assertJoined(_ gate: ScheduledIdentityWorkerGate,
                              file: StaticString = #filePath, line: UInt = #line) {
        let state = gate.snapshot
        XCTAssertEqual(state.entered, 1, file: file, line: line)
        XCTAssertEqual(state.exited, 1, "The owning operation must join its identity worker", file: file, line: line)
        XCTAssertEqual(state.timedOut, 0, "Passing tests must release the query without its fallback", file: file, line: line)
        XCTAssertEqual(state.mainThreadEntries, 0, "Expensive signing work must stay off MainActor", file: file, line: line)
    }

    private func assertRejected(_ result: Result<ScheduledComputerSelection, Error>,
                                file: StaticString = #filePath, line: UInt = #line) {
        if case .success = result {
            XCTFail("Stale or cancelled identity work must not publish a selection", file: file, line: line)
        }
    }

    func testMainActorRemainsResponsiveDuringScheduledIdentitySuccess() async {
        let gate = ScheduledIdentityWorkerGate(), resolution = Resolution()
        let coordinator = makeCoordinator(gate, permissions: Permissions(), resolution: resolution)
        let operation = select(coordinator)
        await fulfillment(of: [gate.entered], timeout: 3)
        await heartbeatWhileBlocked(gate)
        gate.release()
        switch await operation.value {
        case .success(let selection):
            XCTAssertEqual(selection.app, app)
            XCTAssertEqual(selection.identity.applicationPath, resolution.url?.path)
            XCTAssertEqual(selection.observationMode, .accessibleText)
        case .failure(let error): XCTFail("Unexpected signing failure: \(error)")
        }
        assertJoined(gate)
        await coordinator.shutdown()
    }

    func testMainActorRemainsResponsiveDuringScheduledIdentityError() async {
        let gate = ScheduledIdentityWorkerGate(fails: true)
        let coordinator = makeCoordinator(gate, permissions: Permissions(), resolution: Resolution())
        let operation = select(coordinator)
        await fulfillment(of: [gate.entered], timeout: 3)
        await heartbeatWhileBlocked(gate)
        gate.release()
        switch await operation.value {
        case .success: XCTFail("A failed signing query cannot publish a selection")
        case .failure(let error): XCTAssertTrue(error is ScheduledIdentityWorkerGate.QueryError)
        }
        assertJoined(gate)
        await coordinator.shutdown()
    }

    func testCancelledScheduledIdentityJoinsWorkerBeforeReturning() async {
        let gate = ScheduledIdentityWorkerGate()
        let coordinator = makeCoordinator(gate, permissions: Permissions(), resolution: Resolution())
        let operation = select(coordinator)
        await fulfillment(of: [gate.entered], timeout: 3)
        operation.cancel()
        let returned = expectation(description: "Cancelled preparation cannot return before its worker")
        returned.isInverted = true
        let observer = Task { @MainActor in
            _ = await operation.value
            returned.fulfill()
        }
        await fulfillment(of: [returned], timeout: 0.1)
        await heartbeatWhileBlocked(gate)
        gate.release()
        let result = await operation.value
        await observer.value
        assertRejected(result)
        if case .failure(let error) = result { XCTAssertTrue(error is CancellationError) }
        assertJoined(gate)
        await coordinator.shutdown()
    }

    func testShutdownCancelsAndJoinsScheduledIdentityWithoutPublishing() async {
        let gate = ScheduledIdentityWorkerGate()
        let coordinator = makeCoordinator(gate, permissions: Permissions(), resolution: Resolution())
        let operation = select(coordinator)
        await fulfillment(of: [gate.entered], timeout: 3)
        let returned = expectation(description: "Shutdown cannot return before the identity worker")
        returned.isInverted = true
        let shutdown = Task { @MainActor in
            await coordinator.shutdown()
            returned.fulfill()
        }
        await fulfillment(of: [returned], timeout: 0.1)
        await heartbeatWhileBlocked(gate)
        gate.release()
        await shutdown.value
        assertRejected(await operation.value)
        assertJoined(gate)
        XCTAssertFalse(coordinator.isRunning)
    }

    func testQuitPreparationJoinsScheduledIdentityAndRetainsOrdinaryGrant() async throws {
        let gate = ScheduledIdentityWorkerGate()
        let coordinator = makeCoordinator(gate, permissions: Permissions(), resolution: Resolution())
        let thread = ChatThread(title: "Identity preparation owner")
        try coordinator.allow(app, for: thread.runtimeDescriptor)
        let grant = coordinator.access(for: thread.runtimeDescriptor)
        let operation = select(coordinator)
        await fulfillment(of: [gate.entered], timeout: 3)
        let returned = expectation(description: "Quit preparation cannot abandon the identity worker")
        returned.isInverted = true
        let quit = Task { @MainActor in
            await coordinator.prepareForTermination()
            returned.fulfill()
        }
        await fulfillment(of: [returned], timeout: 0.1)
        await heartbeatWhileBlocked(gate)
        gate.release()
        await quit.value
        assertRejected(await operation.value)
        assertJoined(gate)
        XCTAssertEqual(coordinator.access(for: thread.runtimeDescriptor), grant)
        await coordinator.shutdown()
    }

    func testOrdinaryRunFinishDoesNotCancelIndependentScheduledSelection() async throws {
        let gate = ScheduledIdentityWorkerGate(), resolution = Resolution()
        let coordinator = makeCoordinator(gate, permissions: Permissions(), resolution: resolution)
        let thread = ChatThread(title: "Ordinary run with separate scheduled selection")
        try coordinator.allow(app, for: thread.runtimeDescriptor)
        let access = try XCTUnwrap(coordinator.access(for: thread.runtimeDescriptor))
        let supervisor = RunSupervisor()
        let handle = try supervisor.start(operation: { _ in })
        _ = try await supervisor.wait(for: handle)
        let backend = try await coordinator.begin(runID: handle.id, access: access, thread: thread.runtimeDescriptor)
        let operation = select(coordinator)
        await fulfillment(of: [gate.entered], timeout: 3)
        await coordinator.finish(runID: handle.id)
        await heartbeatWhileBlocked(gate)
        XCTAssertFalse(coordinator.isRunning)
        XCTAssertFalse(coordinator.isStopping)
        XCTAssertEqual(coordinator.access(for: thread.runtimeDescriptor), access)
        let stopped = await backend.isStopped
        XCTAssertTrue(stopped)
        gate.release()
        switch await operation.value {
        case .success(let selection):
            XCTAssertEqual(selection.app, app)
            XCTAssertEqual(selection.identity.applicationPath, resolution.url?.path)
        case .failure(let error):
            XCTFail("Finishing an unrelated ordinary run must retain the pending app selection: \(error)")
        }
        assertJoined(gate)
        await coordinator.shutdown()
    }

    func testChangedApplicationResolutionCannotPublishPreparedIdentity() async {
        let gate = ScheduledIdentityWorkerGate(), resolution = Resolution()
        let coordinator = makeCoordinator(gate, permissions: Permissions(), resolution: resolution)
        let operation = select(coordinator)
        await fulfillment(of: [gate.entered], timeout: 3)
        resolution.url = URL(fileURLWithPath: "/synthetic/ReplacementIdentity.app")
        gate.release()
        assertRejected(await operation.value)
        assertJoined(gate)
        await coordinator.shutdown()
    }

    func testMissingPermissionRejectsSelectionWithoutStartingIdentityQuery() async {
        let gate = ScheduledIdentityWorkerGate(), permissions = Permissions()
        permissions.state = .init(screenCapture: true, accessibility: false)
        let coordinator = makeCoordinator(gate, permissions: permissions, resolution: Resolution())
        assertRejected(await select(coordinator).value)
        XCTAssertEqual(gate.snapshot.entered, 0)
        XCTAssertEqual(gate.snapshot.exited, 0)
        await coordinator.shutdown()
    }

    func testPermissionRevokedDuringIdentityQueryCannotPublishSelection() async {
        let gate = ScheduledIdentityWorkerGate(), permissions = Permissions()
        let coordinator = makeCoordinator(gate, permissions: permissions, resolution: Resolution())
        let operation = select(coordinator)
        await fulfillment(of: [gate.entered], timeout: 3)
        permissions.state = .init(screenCapture: false, accessibility: true)
        gate.release()
        assertRejected(await operation.value)
        assertJoined(gate)
        await coordinator.shutdown()
    }

    func testAlreadyOutdatedSelectionDoesNotStartIdentityQuery() async {
        let gate = ScheduledIdentityWorkerGate()
        let coordinator = makeCoordinator(gate, permissions: Permissions(), resolution: Resolution())
        assertRejected(await select(coordinator, isCurrent: { false }).value)
        XCTAssertEqual(gate.snapshot.entered, 0)
        XCTAssertEqual(gate.snapshot.exited, 0)
        await coordinator.shutdown()
    }

    func testSelectionReboundDuringIdentityQueryCannotPublishOldResult() async {
        let gate = ScheduledIdentityWorkerGate()
        let coordinator = makeCoordinator(gate, permissions: Permissions(), resolution: Resolution())
        var current = true
        let operation = select(coordinator, isCurrent: { current })
        await fulfillment(of: [gate.entered], timeout: 3)
        current = false
        gate.release()
        assertRejected(await operation.value)
        assertJoined(gate)
        await coordinator.shutdown()
    }
}
