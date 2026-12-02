import Foundation
import AppKit
import SwiftData
import XCTest
import os
@testable import LLMini

@MainActor
final class ProjectAccessPersistenceTests: XCTestCase {
    func testP1CFreshAsyncPrivacyDenialKeepsPresentationAccessRetry() async throws {
        let path = TestFixtureDirectory.root.appendingPathComponent("p1c-private-root-\(UUID())")
        let thread = ChatThread(); thread.projectPath = path.path
        let access = ProjectProtectedFolderAccess(probe: { _ in }, projectProbe: { _ in throw POSIXError(.EACCES) }, volumeInfo: { _ in nil })
        ProjectFolderPresentation.shared.replaceFromAdmission(path.path, status: .available(path: path.path, isWritable: true))
        do { try await access.requestAsync(for: path, in: thread); XCTFail("Privacy denial must fail admission") }
        catch { XCTAssertNotNil(error as? ProjectProtectedFolderAccess.Denied) }
        XCTAssertTrue(ProjectFolderSelection.presentationStatus(path.path).permitsAccessRetry)
        XCTAssertNil(ProjectFolderSelection.presentationPath(path.path))
        await access.waitForRequests()
    }

    func testP1CFreshAsyncAdmissionReplacesPublishedRootAndRefusalWithoutRenderReads() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("p1c-admission-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let main = OSAllocatedUnfairLock(initialState: false)
        let access = ProjectProtectedFolderAccess(probe: { _ in }, projectProbe: { url in
            main.withLock { $0 = $0 || Thread.isMainThread }
            _ = try WorkspaceRootValidator.validatedDirectory(url)
        }, volumeInfo: { _ in nil })
        let thread = ChatThread(); thread.projectPath = root.path
        ProjectFolderPresentation.shared.replaceFromAdmission(root.path, status: .denied(path: root.path, reason: "old refusal"))
        try await access.requestAsync(for: root, in: thread, preparesAdmission: true)
        XCTAssertEqual(ProjectFolderSelection.presentationPath(root.path), root.path)
        XCTAssertFalse(main.withLock { $0 })
        try FileManager.default.removeItem(at: root)
        do { try await access.requestAsync(for: root, in: thread); XCTFail("Fresh admission must still refuse a missing root") }
        catch { XCTAssertFalse(error is CancellationError) }
        XCTAssertNil(ProjectFolderSelection.presentationPath(root.path))
        XCTAssertNotNil(ProjectFolderSelection.presentationStatus(root.path).errorMessage)
        await access.waitForRequests()
    }

    func testAllProtectedLocationHintsAndVolumeKindsUseFixtureURLs() throws {
        typealias Access = ProjectProtectedFolderAccess
        let home = TestFixtureDirectory.root.appendingPathComponent("FakeHome-\(UUID())")
        let paths: [(String, Access.Folder, String)] = [
            ("Desktop/Project", .desktop, "Desktop"), ("Documents/Project", .documents, "Documents"),
            ("Downloads/Project", .downloads, "Downloads"),
            ("Library/Mobile Documents/com~apple~CloudDocs/Project", .iCloudDrive, "Library/Mobile Documents/com~apple~CloudDocs"),
            ("Library/CloudStorage/Provider/Project", .fileProvider, "Library/CloudStorage/Provider"),
            ("Library/Mail/Project", .fullDiskAccess, "Library/Mail"),
            ("Library/Safari/Project", .fullDiskAccess, "Library/Safari"),
            ("Library/Containers/other.app/Data/Project", .fullDiskAccess, "Library/Containers/other.app"),
            ("Library/Group Containers/other.group/Project", .fullDiskAccess, "Library/Group Containers/other.group"),
            ("Library/Application Support/OtherApp/Data/Project", .fullDiskAccess, "Library/Application Support/OtherApp")
        ]
        for (path, kind, request) in paths {
            let classified = Access.locations(containing: home.appendingPathComponent(path), home: home)
            XCTAssertEqual(classified.map(\.kind), [kind], path)
            XCTAssertEqual(classified.first?.requestURL.path, home.appendingPathComponent(request).path)
        }
        for path in ["Developer/Project", "DesktopBackup/Project", "Library/CloudStorageBackup/Project", "Desktop/../Developer/Project"] {
            XCTAssertTrue(Access.locations(containing: home.appendingPathComponent(path), home: home).isEmpty, path)
        }
        let volume = TestFixtureDirectory.root.appendingPathComponent("FakeVolumes/Share")
        let project = volume.appendingPathComponent("Project")
        XCTAssertEqual(Access.locations(containing: project, home: home, volume: .init(root: volume, isLocal: false)).map(\.kind), [.networkVolume])
        for external in [Access.Volume(root: volume, isLocal: true, isInternal: false),
                         .init(root: volume, isLocal: true, isRemovable: true), .init(root: volume, isLocal: true, isEjectable: true)] {
            XCTAssertEqual(Access.locations(containing: project, home: home, volume: external).map(\.kind), [.removableVolume])
        }
        XCTAssertTrue(Access.locations(containing: project, home: home, volume: .init(root: volume, isLocal: true, isInternal: true)).isEmpty)
        let desktop = home.appendingPathComponent("Desktop/Project")
        XCTAssertEqual(Access.locations(containing: desktop, home: home, volume: .init(root: home, isLocal: false)).map(\.kind), [.desktop, .networkVolume])
    }

    func testOrdinaryFoldersOnlyProbeSelectedDirectoryAndUnknownDenialsGetOneCard() throws {
        let home = TestFixtureDirectory.root.appendingPathComponent("FakeHome-\(UUID())")
        let parents = OSAllocatedUnfairLock(initialState: [URL]())
        let projects = OSAllocatedUnfairLock(initialState: [URL]())
        let denied = OSAllocatedUnfairLock(initialState: false)
        let access = ProjectProtectedFolderAccess(homeURL: home, probe: { parent in parents.withLock { $0.append(parent) } }, projectProbe: { project in
            projects.withLock { $0.append(project) }
            if denied.withLock({ $0 }) { throw POSIXError(.EACCES) }
        }, volumeInfo: { _ in nil })
        let thread = ChatThread(), other = ChatThread()
        let project = home.appendingPathComponent("Developer/Project")
        thread.projectPath = project.path
        try access.request(for: project, in: thread)
        XCTAssertTrue(parents.withLock { $0.isEmpty })
        XCTAssertEqual(projects.withLock { $0 }, [project])
        denied.withLock { $0 = true }
        XCTAssertThrowsError(try access.request(for: project, in: thread))
        let card = try XCTUnwrap(access.presentation(for: thread))
        XCTAssertTrue(card.message.contains(project.path))
        XCTAssertTrue(card.settingsURL.absoluteString.hasSuffix("Privacy_FilesAndFolders"))
        XCTAssertNil(access.presentation(for: other))
        thread.projectPath = nil; XCTAssertNil(access.presentation(for: thread))
        thread.projectPath = home.appendingPathComponent("Developer/Other").path; XCTAssertNil(access.presentation(for: thread))
        thread.projectPath = project.path
        denied.withLock { $0 = false }
        try access.request(for: project, in: thread)
        XCTAssertNil(access.presentation(for: thread))
    }

    func testClassRequestThenSelectedProbeRetriesRevokedGrantsAndRelaunch() throws {
        let home = TestFixtureDirectory.root.appendingPathComponent("FakeHome-\(UUID())")
        let project = home.appendingPathComponent("Desktop/Project")
        let seen = OSAllocatedUnfairLock(initialState: [String]())
        let denied = OSAllocatedUnfairLock(initialState: false)
        func access() -> ProjectProtectedFolderAccess {
            ProjectProtectedFolderAccess(homeURL: home, probe: { parent in
                XCTAssertTrue(Thread.isMainThread)
                seen.withLock { $0.append("class:" + parent.path) }
            }, projectProbe: { child in
                seen.withLock { $0.append("project:" + child.path) }
                if denied.withLock({ $0 }) { throw POSIXError(.EPERM) }
            }, volumeInfo: { _ in nil })
        }
        let first = access(), thread = ChatThread(); thread.projectPath = project.path
        try first.request(for: project, in: thread)
        denied.withLock { $0 = true }
        XCTAssertThrowsError(try first.request(for: project, in: thread))
        XCTAssertNotNil(first.presentation(for: thread))
        let relaunched = access()
        relaunched.noteRestorationFailure(in: thread)
        XCTAssertNotNil(relaunched.presentation(for: thread))
        XCTAssertThrowsError(try relaunched.request(for: project, in: thread))
        denied.withLock { $0 = false }
        try relaunched.request(for: project, in: thread)
        XCTAssertNil(relaunched.presentation(for: thread))
        XCTAssertEqual(seen.withLock { $0 }, Array(repeating: ["class:" + home.appendingPathComponent("Desktop").path, "project:" + project.path], count: 4).flatMap { $0 })
    }

    func testSelectedDenialAfterClassRequestUsesFullDiskAccessCardForSensitiveData() throws {
        let home = TestFixtureDirectory.root.appendingPathComponent("FakeHome-\(UUID())")
        let thread = ChatThread(), childCalls = OSAllocatedUnfairLock(initialState: 0)
        for path in ["Desktop/Project", "Library/Mail/Project", "Library/Safari/Project", "Library/Containers/other.app/Project"] {
            let project = home.appendingPathComponent(path); thread.projectPath = project.path
            let access = ProjectProtectedFolderAccess(homeURL: home, probe: { _ in throw POSIXError(.EPERM) },
                projectProbe: { _ in childCalls.withLock { $0 += 1 }; throw POSIXError(.EPERM) }, volumeInfo: { _ in nil })
            XCTAssertThrowsError(try access.request(for: project, in: thread))
            let card = try XCTUnwrap(access.presentation(for: thread))
            XCTAssertEqual(card.fullDiskAccess, path.hasPrefix("Library/"))
            XCTAssertTrue(card.settingsURL.absoluteString.hasSuffix(path.hasPrefix("Library/") ? "Privacy_AllFiles" : "Privacy_FilesAndFolders"))
        }
        XCTAssertEqual(childCalls.withLock { $0 }, 4, "A broader ancestor denial must not decide access to the selected folder")
        // Classifying a sensitive location is guidance, never an unconditional refusal.
        let accessible = ProjectProtectedFolderAccess(homeURL: home, probe: { _ in XCTFail("FDA has no grantable ancestor request") }, projectProbe: { _ in }, volumeInfo: { _ in nil })
        try accessible.request(for: home.appendingPathComponent("Library/Mail/Project"), in: thread)
    }

    func testAncestorOrMetadataDenialDoesNotRejectAUsableNarrowProjectGrant() throws {
        let home = TestFixtureDirectory.root.appendingPathComponent("FakeHome-\(UUID())")
        let project = home.appendingPathComponent("Desktop/Project"), thread = ChatThread()
        thread.projectPath = project.path
        let checks = OSAllocatedUnfairLock(initialState: 0)
        let access = ProjectProtectedFolderAccess(homeURL: home, probe: { _ in throw POSIXError(.EACCES) },
            projectProbe: { _ in checks.withLock { $0 += 1 } }, volumeInfo: { _ in throw POSIXError(.EACCES) })
        try access.request(for: project, in: thread)
        XCTAssertEqual(checks.withLock { $0 }, 1)
        XCTAssertNil(access.presentation(for: thread))
    }

    func testMetadataDenialAndDisconnectedVolumeCannotSilentlyAdmit() throws {
        let home = TestFixtureDirectory.root.appendingPathComponent("FakeHome-\(UUID())")
        let thread = ChatThread(); thread.projectPath = home.appendingPathComponent("Developer/Project").path
        let access = ProjectProtectedFolderAccess(homeURL: home, probe: { _ in XCTFail("No class root is known") },
            projectProbe: { _ in throw POSIXError(.EACCES) }, volumeInfo: { _ in throw POSIXError(.EACCES) })
        XCTAssertThrowsError(try access.request(for: URL(fileURLWithPath: thread.projectPath!), in: thread))
        XCTAssertNotNil(access.presentation(for: thread))
        let missing = ProjectProtectedFolderAccess(homeURL: home, probe: { _ in }, projectProbe: { _ in throw POSIXError(.ENOENT) }, volumeInfo: { _ in nil })
        XCTAssertThrowsError(try missing.request(for: URL(fileURLWithPath: thread.projectPath!), in: thread))
        XCTAssertTrue(try XCTUnwrap(missing.presentation(for: thread)).message.contains("available"))
    }

    func testDeniedSavedSelectionCanRetryWithoutWeakeningMissingOrSymlinkStatus() throws {
        let path = TestFixtureDirectory.root.appendingPathComponent("DeniedProject").path
        let denied = ProjectFolderSelection.status(path, validate: { _ in throw WorkspaceRootValidationError.accessFailed(path, EPERM) })
        XCTAssertTrue(denied.permitsAccessRetry)
        XCTAssertNil(denied.path)
        let missing = ProjectFolderSelection.status(path, validate: { _ in throw POSIXError(.ENOENT) })
        XCTAssertFalse(missing.permitsAccessRetry)
        XCTAssertNil(missing.path)
    }

    func testAccessProbesUseMainAppProcessOffUIThreadAndAdmissionResultIsConsumedOnce() async throws {
        let home = TestFixtureDirectory.root.appendingPathComponent("FakeHome-\(UUID())")
        let project = home.appendingPathComponent("Desktop/Project")
        let thread = ChatThread(); thread.projectPath = project.path
        let hostPID = getpid(), allowed = OSAllocatedUnfairLock(initialState: true)
        let calls = OSAllocatedUnfairLock(initialState: 0)
        let access = ProjectProtectedFolderAccess(homeURL: home, probe: { _ in
            XCTAssertEqual(getpid(), hostPID, "The main application owns the OS request")
            XCTAssertFalse(Thread.isMainThread, "Network/protected reads must not stall the UI")
        }, projectProbe: { _ in
            calls.withLock { $0 += 1 }
            if !allowed.withLock({ $0 }) { throw POSIXError(.EACCES) }
        }, volumeInfo: { _ in nil })
        try await access.requestAsync(for: project, in: thread, preparesAdmission: true)
        try access.request(for: project, in: thread)
        XCTAssertEqual(calls.withLock { $0 }, 1, "Send consumes only this admission's already-finished probe")
        allowed.withLock { $0 = false }
        do { try await access.requestAsync(for: project, in: thread); XCTFail("Revoked access must be rechecked") }
        catch is ProjectProtectedFolderAccess.Denied { }
        XCTAssertEqual(calls.withLock { $0 }, 2)
        XCTAssertNotNil(access.presentation(for: thread))
    }

    func testStaleAsyncAccessResultCannotReplaceNewSelectionDenial() async throws {
        let home = TestFixtureDirectory.root.appendingPathComponent("FakeHome-\(UUID())")
        let first = home.appendingPathComponent("Developer/First"), second = home.appendingPathComponent("Developer/Second")
        let entered = OSAllocatedUnfairLock(initialState: false), release = DispatchSemaphore(value: 0)
        let access = ProjectProtectedFolderAccess(homeURL: home, probe: { _ in }, projectProbe: { project in
            if project.path == first.path {
                entered.withLock { $0 = true }
                _ = release.wait(timeout: .now() + 3)
            } else { throw POSIXError(.EPERM) }
        }, volumeInfo: { _ in nil })
        let thread = ChatThread(); thread.projectPath = first.path
        let pending = Task { try await access.requestAsync(for: first, in: thread) }
        for _ in 0..<100 where !entered.withLock({ $0 }) { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertTrue(entered.withLock { $0 })
        thread.projectPath = second.path
        XCTAssertThrowsError(try access.request(for: second, in: thread))
        release.signal()
        do { try await pending.value; XCTFail("The earlier selection must be superseded") } catch is CancellationError { }
        XCTAssertTrue(try XCTUnwrap(access.presentation(for: thread)).message.contains(second.path))
    }

    func testCancellingAReadDoesNotWaitForUnavailableFilesystemOrPublishLateResult() async throws {
        let home = TestFixtureDirectory.root.appendingPathComponent("FakeHome-\(UUID())")
        let project = home.appendingPathComponent("Developer/Project"), thread = ChatThread()
        thread.projectPath = project.path
        let entered = OSAllocatedUnfairLock(initialState: false), release = DispatchSemaphore(value: 0)
        let access = ProjectProtectedFolderAccess(homeURL: home, probe: { _ in }, projectProbe: { _ in
            entered.withLock { $0 = true }
            _ = release.wait(timeout: .now() + 3)
        }, volumeInfo: { _ in nil })
        let pending = Task { try await access.requestAsync(for: project, in: thread) }
        for _ in 0..<100 where !entered.withLock({ $0 }) { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertTrue(entered.withLock { $0 })
        pending.cancel()
        let start = ContinuousClock.now
        do { try await pending.value; XCTFail("Cancellation must propagate") } catch is CancellationError { }
        XCTAssertLessThan(start.duration(to: .now), .seconds(1))
        release.signal()
        XCTAssertNil(access.presentation(for: thread))
    }

    func testWorkspaceBoundaryFailuresKeepTheirActualExplanation() throws {
        let home = TestFixtureDirectory.root.appendingPathComponent("FakeHome-\(UUID())")
        let project = home.appendingPathComponent("Developer/Project"), thread = ChatThread()
        thread.projectPath = project.path
        for error in [WorkspaceRootValidationError.symbolicLink(project.path), .invalidDirectory(project.path)] {
            let access = ProjectProtectedFolderAccess(homeURL: home, probe: { _ in }, projectProbe: { _ in throw error }, volumeInfo: { _ in nil })
            XCTAssertThrowsError(try access.request(for: project, in: thread)) { XCTAssertEqual($0 as? WorkspaceRootValidationError, error) }
            XCTAssertNil(access.presentation(for: thread), "Workspace boundary errors must not be labelled privacy denials")
        }
    }

    func testSuspendedServiceRejectsLateSelectionAndShellRequestsUntilFullyResumed() async throws {
        let calls = OSAllocatedUnfairLock(initialState: 0)
        let access = ProjectProtectedFolderAccess(probe: { _ in }, projectProbe: { _ in
            calls.withLock { $0 += 1 }
        }, volumeInfo: { _ in nil })
        let project = TestFixtureDirectory.root.appendingPathComponent("LateSelection"), thread = ChatThread()
        thread.projectPath = project.path
        access.suspendRequests(); access.suspendRequests()
        for _ in 0..<2 {
            do { try await access.requestAsync(for: project, in: thread); XCTFail("The drain must be closed to new workers") }
            catch is CancellationError { }
            XCTAssertThrowsError(try access.request(for: project, in: thread)) { XCTAssertTrue($0 is CancellationError) }
            access.resumeRequests()
        }
        XCTAssertEqual(calls.withLock { $0 }, 0)
        try await access.requestAsync(for: project, in: thread)
        await access.waitForRequests()
        XCTAssertEqual(calls.withLock { $0 }, 1)
    }

    func testEndingRunDoesNotCheckpointErasedDestination() async throws {
        for kind in 0..<3 {
            let f = try Fixture()
            let record = AgentRunRecord(kind: "agent", goal: "Build", status: .running, thread: f.thread)
            let state = AgentRuntime.AgentState(id: record.id, task: "Build")
            f.thread.modelContext!.insert(record)
            try f.thread.modelContext!.save()
            let reference = try f.store.persistence.reference(to: f.thread, operation: "test checkpoint").run(id: record.id)
            var writes = 0
            let fence = AgentPersistenceFence()
            let adapter = AgentTurnAdapter(generate: { _ in
                if kind == 0 { _ = try f.store.delete([f.thread]) }
                else if kind == 1 { _ = try await f.store.deletePermanently([f.thread]) }
                else { _ = try await f.store.eraseAllChats(includingManualMemoryFacts: false) }
                throw CancellationError()
            }, apply: { _ in }, finishPass: { _ in })
            do {
                _ = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter,
                    authority: .init(dispatch: { _ in "unused" }), activeClock: AgentPlanning.ActiveClock(),
                    checkpointActiveTime: {
                        ChatController.checkpointPlanningTime(state, destination: reference) { _ in
                            writes += 1
                            fence.record(.init(operation: "unexpected checkpoint", detail: "erased chat"))
                        }
                    })
                XCTFail("Cancellation must propagate")
            } catch is CancellationError { }
            XCTAssertEqual(writes, 0)
            XCTAssertNoThrow(try fence.requireHealthy())
            let fresh = try LocalChatStore.makeContainer(at: f.storeURL)
            XCTAssertTrue(try ModelContext(fresh).fetch(FetchDescriptor<ChatThread>()).isEmpty)
            XCTAssertTrue(try ModelContext(fresh).fetch(FetchDescriptor<AgentRunRecord>()).isEmpty)
        }
    }

    func testComposerAndProjectSymbolInventoryResolves() throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let expression = try NSRegularExpression(pattern: #"(?:systemName:|systemImage:)\s*"([^"]+)""#)
        for symbol in ProjectAccessMode.allCases.map(\.symbol) + ["mic", "mic.fill", "checkmark", "checkmark.circle", "exclamationmark.circle", "photo", "video", "doc.text", LLMiniUI.memorySymbol, "doc.badge.gearshape", "display", "arrow.triangle.branch", "terminal", "shippingbox.and.arrow.backward", "calendar.badge.clock"] {
            XCTAssertNotNil(NSImage(systemSymbolName: symbol, accessibilityDescription: nil), symbol)
        }
        for name in ["AgentControls.swift", "PromptField.swift"] {
            let source = try String(contentsOf: root.appendingPathComponent("LLMini/Views/" + name), encoding: .utf8)
            let matches = expression.matches(in: source, range: NSRange(source.startIndex..., in: source))
            for match in matches {
                let symbol = String(source[Range(match.range(at: 1), in: source)!])
                XCTAssertNotNil(NSImage(systemSymbolName: symbol, accessibilityDescription: nil), symbol)
            }
        }
    }

    private final class Permissions: ComputerPermissionProviding {
        func currentState() -> ComputerPermissionState { .init(screenCapture: true, accessibility: true) }
        func requestScreenCapture() -> Bool { true }
        func requestAccessibility() -> Bool { true }
    }

    // SwiftData can retain SQLite handles beyond a test scope. Keep these
    // owned fixture files until the external runner has joined the test host.
    @MainActor
    private final class Fixture {
        let directory: URL
        let storeURL: URL
        let project: URL
        let store: ChatStore
        let thread: ChatThread
        let app = ComputerAppChoice(bundleIdentifier: "test.project-access", applicationName: "Fixture App")
        let apps: ComputerAppCoordinator

        init() throws {
            directory = TestFixtureDirectory.root.appendingPathComponent("ProjectAccess-\(UUID().uuidString)", isDirectory: true)
            project = directory.appendingPathComponent("Project", isDirectory: true)
            try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
            storeURL = directory.appendingPathComponent("Chats.store")
            store = try ChatStore(localStoreURL: storeURL)
            thread = try store.createThread(mode: .local)
            thread.modelContext?.autosaveEnabled = false
            let available = [app]
            apps = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { available })
        }

        func chooseProject(switchingFromApp: Bool = false) throws {
            let selected = ProjectAccessPolicy.selection(for: thread, path: project.path, switchingFromApp: switchingFromApp)
            try store.authorizeProjectRoot(
                WorkspaceRootValidator.validatedSelectedDirectory(project), for: thread,
                projectAccessMode: selected.0, workspaceAccessMode: selected.1
            )
        }

        func savedSnapshot() throws -> ChatSettingsSnapshot {
            let context = ModelContext(try LocalChatStore.makeContainer(at: storeURL))
            let saved = try XCTUnwrap(context.fetch(FetchDescriptor<ChatThread>()).first { $0.id == thread.id })
            return ChatSettingsSnapshot(saved)
        }

        func setAccess(_ access: ProjectAccessMode, invalidate: () -> Void = {}) throws {
            try ChatModeSettingsPersistence.setProjectAccess(access, for: thread, store: store,
                coordinator: apps, invalidateSession: invalidate)
        }
    }

    func testLiveAccessSaveKeepsContextAndLatestModeAcrossStoreReopen() throws {
        let f = try Fixture()
        try f.chooseProject()
        f.thread.contextTokens = 321
        try f.store.saveLocalChanges()
        for mode in [ProjectAccessMode.allowCommands, .allowFileEdits, .askBeforeChanges] {
            try ChatModeSettingsPersistence.setProjectAccess(mode, for: f.thread, store: f.store, coordinator: f.apps,
                duringRun: true, invalidateSession: { XCTFail("Live changes must keep the session") })
            XCTAssertEqual(f.thread.contextTokens, 321)
            XCTAssertEqual(try f.savedSnapshot(), ChatSettingsSnapshot(f.thread))
        }
        XCTAssertThrowsError(try ChatModeSettingsPersistence.setProjectAccess(.chatOnly, for: f.thread,
            store: f.store, coordinator: f.apps, duringRun: true, invalidateSession: {}))
    }

    func testOneProjectChoiceEnablesAskingToolsAndChatOnlyCyclePreservesTrustedReads() throws {
        let f = try Fixture()
        XCTAssertFalse(f.thread.agentMode)
        try f.chooseProject()
        XCTAssertTrue(f.thread.agentMode)
        XCTAssertTrue(f.thread.projectContextEnabled)
        XCTAssertEqual(ProjectAccessPolicy.intent(for: f.thread), .askBeforeChanges)
        XCTAssertEqual(f.thread.workspaceAccessMode, .trustReads)
        try f.setAccess(.chatOnly)
        XCTAssertFalse(f.thread.agentMode)
        XCTAssertFalse(f.thread.projectContextEnabled)
        XCTAssertEqual(f.thread.workspaceAccessMode, .trustReads)
        try f.setAccess(.askBeforeChanges)
        XCTAssertTrue(f.thread.agentMode)
        XCTAssertEqual(f.thread.workspaceAccessMode, .trustReads)
        XCTAssertEqual(try f.savedSnapshot(), ChatSettingsSnapshot(f.thread))
    }

    func testProjectSelectionCannotEnableAgentForTextOnlyModel() throws {
        let f = try Fixture()
        for prior in [ProjectAccessMode.chatOnly, .askBeforeChanges, .allowCommands] {
            try f.chooseProject()
            try f.setAccess(prior)
            for switchingFromApp in [false, true] {
                let selected = ProjectAccessPolicy.selection(for: f.thread, path: f.project.path,
                    switchingFromApp: switchingFromApp, supportsAgent: false)
                XCTAssertEqual(selected.0, .chatOnly)
                try f.store.authorizeProjectRoot(WorkspaceRootValidator.validatedSelectedDirectory(f.project),
                    for: f.thread, projectAccessMode: selected.0, workspaceAccessMode: selected.1)
                XCTAssertFalse(f.thread.agentMode)
                XCTAssertFalse(f.thread.projectContextEnabled)
                XCTAssertFalse(f.thread.workspaceAccessMode == .fullAccessAndCommands)
                XCTAssertEqual(try f.savedSnapshot(), ChatSettingsSnapshot(f.thread))
            }
        }
    }

    func testLegacyStrictAndUnrecognizedPermissionsNeverSilentlyTrustReads() throws {
        let f = try Fixture()
        f.thread.projectPath = f.project.path
        f.thread.projectAccessModeStorage = nil
        f.thread.agentMode = true
        for backing in [nil, WorkspaceAccessMode.askEveryTime.rawValue, "future-strict-policy"] as [String?] {
            f.thread.workspaceAccessModeStorage = backing
            let before = ChatSettingsSnapshot(f.thread)
            XCTAssertEqual(ProjectAccessPolicy.intent(for: f.thread), .askBeforeChanges)
            XCTAssertEqual(ChatSettingsSnapshot(f.thread), before, "Reading legacy intent must not change saved flags")
            ProjectAccessPolicy.apply(.chatOnly, to: f.thread)
            ProjectAccessPolicy.apply(.askBeforeChanges, to: f.thread)
            XCTAssertEqual(f.thread.workspaceAccessMode, .askEveryTime)
            f.thread.projectAccessModeStorage = nil
        }
    }

    func testExplicitChatOnlySurvivesNewFolderButAppToProjectStartsWithAsking() throws {
        let f = try Fixture()
        try f.setAccess(.chatOnly)
        XCTAssertEqual(ProjectAccessPolicy.selection(for: f.thread, path: f.project.path).0, .chatOnly)
        try ChatModeSettingsPersistence.allowApplication(f.app, for: f.thread, store: f.store,
            coordinator: f.apps, invalidateSession: {})
        let selection = ProjectAccessPolicy.selection(for: f.thread, path: f.project.path, switchingFromApp: true)
        XCTAssertEqual(selection.0, .askBeforeChanges)
        XCTAssertEqual(selection.1, .trustReads)
        try ChatModeSettingsPersistence.changingProjectAccess(for: f.thread, store: f.store,
            coordinator: f.apps, invalidateSession: {}) { try f.chooseProject(switchingFromApp: true) }
        XCTAssertNil(f.apps.access(for: f.thread.runtimeDescriptor))
        XCTAssertTrue(f.thread.agentMode)
        XCTAssertEqual(f.thread.workspaceAccessMode, .trustReads)
    }

    func testElevatedAccessDoesNotFollowChangedOrRemovedProject() throws {
        let f = try Fixture()
        try f.chooseProject()
        try f.setAccess(.allowCommands)
        XCTAssertEqual(ProjectAccessPolicy.selection(for: f.thread, path: f.project.path).0, .askBeforeChanges)
        let different = f.directory.appendingPathComponent("Other").path
        let next = ProjectAccessPolicy.selection(for: f.thread, path: different)
        XCTAssertEqual(next.0, .askBeforeChanges)
        XCTAssertEqual(next.1, .trustReads)
        try f.store.updateProjectPath(nil, for: f.thread)
        XCTAssertEqual(ProjectAccessPolicy.intent(for: f.thread), .askBeforeChanges)
        XCTAssertFalse(f.thread.agentMode)
        XCTAssertFalse(f.thread.projectContextEnabled)
        XCTAssertEqual(try f.savedSnapshot(), ChatSettingsSnapshot(f.thread))
    }

    func testSelectingReplacementDirectoryAtSamePathRequiresAskingAgain() throws {
        let f = try Fixture()
        try f.chooseProject()
        try f.setAccess(.allowCommands)
        let previousRoot = try WorkspaceRootValidator.validatedSelectedDirectory(f.project)
        let moved = f.directory.appendingPathComponent("OldProject", isDirectory: true)
        try FileManager.default.moveItem(at: f.project, to: moved)
        try FileManager.default.createDirectory(at: f.project, withIntermediateDirectories: true)
        let replacementRoot = try WorkspaceRootValidator.validatedSelectedDirectory(f.project)
        XCTAssertNotEqual(previousRoot, replacementRoot)
        let selection = ProjectAccessPolicy.selection(for: f.thread, path: replacementRoot.url.path)
        XCTAssertEqual(selection.0, .askBeforeChanges)
        XCTAssertEqual(selection.1, .trustReads)
        try f.chooseProject()
        XCTAssertEqual(ProjectAccessPolicy.intent(for: f.thread), .askBeforeChanges)
        XCTAssertEqual(f.thread.workspaceAccessMode, .trustReads)
        XCTAssertEqual(try f.savedSnapshot(), ChatSettingsSnapshot(f.thread))
    }

    func testFilePermissionsNeverGrantAnApplication() throws {
        let f = try Fixture()
        try f.chooseProject()
        for mode in ProjectAccessMode.allCases {
            try f.setAccess(mode)
            XCTAssertNil(f.apps.access(for: f.thread.runtimeDescriptor))
        }
    }

#if DEBUG
    func testFailedAccessSaveRestoresIntentFlagsAndContextThenRetryCommitsBeforeInvalidation() throws {
        let f = try Fixture()
        try f.chooseProject()
        try f.setAccess(.chatOnly)
        f.thread.contextTokens = 123
        try f.store.saveLocalChanges()
        let before = ChatSettingsSnapshot(f.thread)
        var invalidations = 0
        f.store.persistence.simulateSaveFailure(operation: "save project access")
        XCTAssertThrowsError(try f.setAccess(.askBeforeChanges) { invalidations += 1 })
        XCTAssertEqual(ChatSettingsSnapshot(f.thread), before)
        XCTAssertEqual(try f.savedSnapshot(), before)
        XCTAssertEqual(invalidations, 0)
        try f.setAccess(.askBeforeChanges) {
            invalidations += 1
            do { XCTAssertEqual(try f.savedSnapshot(), ChatSettingsSnapshot(f.thread)) }
            catch { XCTFail("Saved settings unavailable: \(error)") }
        }
        XCTAssertEqual(invalidations, 1)
        XCTAssertTrue(f.thread.agentMode)
        XCTAssertEqual(f.thread.workspaceAccessMode, .trustReads)
        XCTAssertEqual(f.thread.contextTokens, 0)
    }

    func testFailedAccessSaveAfterAppRevocationCannotRestoreGrantAndRetryIsDurable() throws {
        let f = try Fixture()
        try f.chooseProject()
        try ChatModeSettingsPersistence.allowApplication(f.app, for: f.thread, store: f.store,
            coordinator: f.apps, invalidateSession: {})
        f.thread.contextTokens = 456
        try f.store.saveLocalChanges()
        f.store.persistence.simulateSaveFailure(operation: "save project access")
        var invalidations = 0
        XCTAssertThrowsError(try f.setAccess(.askBeforeChanges) { invalidations += 1 })
        XCTAssertEqual(invalidations, 1)
        XCTAssertNil(f.apps.access(for: f.thread.runtimeDescriptor))
        XCTAssertFalse(f.thread.agentMode)
        XCTAssertEqual(ProjectAccessPolicy.intent(for: f.thread), .chatOnly)
        XCTAssertEqual(f.thread.contextTokens, 0)
        XCTAssertEqual(try f.savedSnapshot(), ChatSettingsSnapshot(f.thread))
        try f.setAccess(.askBeforeChanges) { invalidations += 1 }
        XCTAssertEqual(invalidations, 2)
        XCTAssertTrue(f.thread.agentMode)
        XCTAssertNil(f.apps.access(for: f.thread.runtimeDescriptor))
        XCTAssertEqual(try f.savedSnapshot(), ChatSettingsSnapshot(f.thread))
    }

    func testChatOnlyExplicitlyRevokesAppAccess() throws {
        let f = try Fixture()
        try f.apps.allow(f.app, for: f.thread.runtimeDescriptor)
        try f.setAccess(.chatOnly)
        XCTAssertNil(f.apps.access(for: f.thread.runtimeDescriptor))
        XCTAssertFalse(f.thread.agentMode)
        XCTAssertFalse(f.thread.projectContextEnabled)
    }

    func testFailedProjectAuthorizationRestoresIntentAndExistingFolder() throws {
        let f = try Fixture()
        try f.chooseProject()
        try f.setAccess(.allowCommands)
        let before = ChatSettingsSnapshot(f.thread)
        let bookmark = f.thread.projectBookmarkData
        let other = f.directory.appendingPathComponent("Other", isDirectory: true)
        try FileManager.default.createDirectory(at: other, withIntermediateDirectories: true)
        let root = try WorkspaceRootValidator.validatedSelectedDirectory(other)
        f.store.persistence.simulateSaveFailure(operation: "authorize project folder")
        XCTAssertThrowsError(try f.store.authorizeProjectRoot(root, for: f.thread,
            projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads))
        XCTAssertEqual(f.thread.projectPath, f.project.path)
        XCTAssertEqual(f.thread.projectBookmarkData, bookmark)
        XCTAssertEqual(ChatSettingsSnapshot(f.thread), before)
        XCTAssertEqual(try f.savedSnapshot(), before)
        try f.store.authorizeProjectRoot(root, for: f.thread,
            projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads)
        XCTAssertEqual(f.thread.projectPath, other.path)
        XCTAssertEqual(ProjectAccessPolicy.intent(for: f.thread), .askBeforeChanges)
        XCTAssertEqual(try f.savedSnapshot(), ChatSettingsSnapshot(f.thread))
    }
#endif
}

extension ProjectAccessPersistenceTests {
    func testBuild293DocumentsSourceProbesProtectedParentWithoutChangingAgentAdmission() async throws {
        let home = TestFixtureDirectory.root.appendingPathComponent("DocumentsPrivacy-\(UUID())")
        let parents = OSAllocatedUnfairLock(initialState: [URL]())
        let sources = OSAllocatedUnfairLock(initialState: [URL]())
        let access = ProjectProtectedFolderAccess(homeURL: home, probe: { url in parents.withLock { $0.append(url) } }, projectProbe: { url in sources.withLock { $0.append(url) } }, volumeInfo: { _ in nil })
        let thread = ChatThread(); thread.projectPath = home.appendingPathComponent("Developer/Agent").path
        let source = home.appendingPathComponent("Desktop/DocumentsFixture")
        try await access.requestSourceFolder(source)
        XCTAssertEqual(parents.withLock { $0.map(\.path) }, [home.appendingPathComponent("Desktop").path])
        XCTAssertEqual(sources.withLock { $0 }, [source])
        XCTAssertEqual(thread.projectPath, home.appendingPathComponent("Developer/Agent").path)
        XCTAssertNil(access.presentation(for: thread))
        await access.waitForRequests()
    }
}
