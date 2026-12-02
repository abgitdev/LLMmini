import AppKit
import ApplicationServices
import CryptoKit
import Darwin
import Foundation
import Observation
import MLXLMCommon
@preconcurrency import ScreenCaptureKit
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// No AX or Screen Recording grant is needed to own and stop these private apps.
final class NativeFixtureProcessCleanupTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }
    private struct Failure: Error {}

    @MainActor
    func testRefusedQuitIsKilledAndJoinedEvenWhenCleanupTaskIsCancelled() async throws {
        let fixture = try await makeFixture()
        let sibling = try launch(fixture.executable, marker: fixture.root.appendingPathComponent("sibling-ready"))
        let target = try launch(fixture.executable, marker: fixture.root.appendingPathComponent("target-ready"))
        let app = try await application(for: target.process)
        let lease = registerOwnedApplication(app)
        _ = app.terminate()
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertTrue(target.process.isRunning, "The fixture refuses AppKit Quit and ignores TERM")
        let joined = await Task { @MainActor in
            withUnsafeCurrentTask { $0?.cancel() }
            return await lease.cleanup()
        }.value
        XCTAssertTrue(joined)
        let childJoined = await target.lease.cleanup()
        XCTAssertTrue(childJoined, "Direct child is reaped as well as its app disappearing")
        XCTAssertFalse(target.process.isRunning)
        XCTAssertTrue(sibling.process.isRunning, "An unrelated owned sibling must survive targeted cleanup")
        let siblingJoined = await sibling.lease.cleanup()
        XCTAssertTrue(siblingJoined)
    }

    @MainActor
    func testPostLaunchValidationFailureStillCleansRegisteredApplicationInTeardown() async throws {
        let fixture = try await makeFixture()
        let target = try launch(fixture.executable, marker: fixture.root.appendingPathComponent("early-ready"))
        // Registered first, so this assertion runs after the launch leases have
        // cleaned up. The deliberate error exits before returning an app handle.
        addTeardownBlock {
            XCTAssertFalse(target.process.isRunning, "Validation failure must not leave its launched process alive")
        }
        do {
            let app = try await application(for: target.process)
            registerOwnedApplication(app)
            throw Failure()
        } catch is Failure {
            // Simulate a guard/receipt failure after launch and before return.
        }
    }

    private struct Fixture {
        let root: URL
        let executable: URL
    }

    @MainActor
    private func makeFixture() async throws -> Fixture {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .resolvingSymlinksInPath()
        let root = repository.appendingPathComponent(".local/verification/f5-native-cleanup/\(UUID().uuidString)", isDirectory: true)
        let app = root.appendingPathComponent("CleanupFixture.app", isDirectory: true)
        let contents = app.appendingPathComponent("Contents", isDirectory: true)
        let executable = contents.appendingPathComponent("MacOS/CleanupFixture")
        try FileManager.default.createDirectory(at: executable.deletingLastPathComponent(), withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: root) }
        let info: [String: Any] = ["CFBundleIdentifier": "io.github.abgitdev.llmmini.test-cleanup.\(UUID().uuidString.lowercased())",
            "CFBundleExecutable": "CleanupFixture", "CFBundlePackageType": "APPL", "LSUIElement": true]
        try PropertyListSerialization.data(fromPropertyList: info, format: .xml, options: 0)
            .write(to: contents.appendingPathComponent("Info.plist"))
        let source = root.appendingPathComponent("main.swift")
        try Data(Self.fixtureSource.utf8).write(to: source)
        let compiler = Process()
        compiler.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        compiler.arguments = ["swiftc", "-parse-as-library", source.path, "-o", executable.path, "-framework", "AppKit"]
        compiler.standardOutput = FileHandle.nullDevice
        compiler.standardError = FileHandle.nullDevice
        try compiler.run()
        registerOwnedProcess(compiler)
        try await wait { !compiler.isRunning }
        compiler.waitUntilExit()
        guard compiler.terminationStatus == 0 else { throw Failure() }
        return Fixture(root: root, executable: executable)
    }

    @MainActor
    private func launch(_ executable: URL, marker: URL) throws -> (process: Process, lease: TestProcessLease) {
        let process = Process()
        process.executableURL = executable
        process.arguments = [marker.path]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
        return (process, registerOwnedProcess(process))
    }

    @MainActor
    private func application(for process: Process) async throws -> NSRunningApplication {
        let marker = URL(fileURLWithPath: try XCTUnwrap(process.arguments?.first))
        try await wait { FileManager.default.fileExists(atPath: marker.path) && NSRunningApplication(processIdentifier: process.processIdentifier) != nil }
        return try XCTUnwrap(NSRunningApplication(processIdentifier: process.processIdentifier))
    }

    @MainActor
    private func wait(_ condition: () -> Bool) async throws {
        let deadline = ContinuousClock.now + .seconds(30)
        while !condition() {
            guard ContinuousClock.now < deadline else { throw Failure() }
            try await Task.sleep(for: .milliseconds(20))
        }
    }

    private static let fixtureSource = #"""
    import AppKit
    import Darwin
    @MainActor final class Delegate: NSObject, NSApplicationDelegate {
        func applicationDidFinishLaunching(_ notification: Notification) {
            try! Data("ready".utf8).write(to: URL(fileURLWithPath: CommandLine.arguments[1]))
        }
        func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply { .terminateCancel }
    }
    @main struct Main {
        @MainActor static func main() {
            signal(SIGTERM, SIG_IGN)
            DispatchQueue.global().asyncAfter(deadline: .now() + 45) { _exit(124) }
            let app = NSApplication.shared
            let delegate = Delegate()
            app.setActivationPolicy(.prohibited)
            app.delegate = delegate
            app.run()
            withExtendedLifetime(delegate) {}
        }
    }
    """#
}

/// Real native quit dispatch against a separate, disposable AppKit target.
/// No model, owner application, permission request or injected worker is used.
final class PhysicalComputerAppQuitAcceptanceTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }
    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }

    private struct Birth: Equatable {
        let seconds: UInt64
        let microseconds: UInt64

        static func capture(_ pid: pid_t) -> Self? {
            var info = proc_bsdinfo()
            let size = Int32(MemoryLayout<proc_bsdinfo>.size)
            let count = withUnsafeMutablePointer(to: &info) { proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, $0, size) }
            guard count == size, info.pbi_pid == UInt32(pid), info.pbi_status != UInt32(SZOMB),
                  info.pbi_start_tvsec > 0 else { return nil }
            return .init(seconds: info.pbi_start_tvsec, microseconds: info.pbi_start_tvusec)
        }
    }

    @MainActor
    func testNativeQuitTargetsOnlyOwnedFixtureAndNeverRelaunchesIt() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_COMPUTER_NATIVE_QUIT"] == "1" else {
            throw XCTSkip("Explicit native owned-fixture quit acceptance opt-in required")
        }
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let appPath = env["LLMINI_COMPUTER_FIXTURE_APP"],
              let evidencePath = env["LLMINI_COMPUTER_EVIDENCE_ROOT"] else {
            throw Failure("Exclusive test host and explicit owned fixture/evidence paths required")
        }
        executionTimeAllowance = 90
        let app = try localURL(appPath), evidence = try localURL(evidencePath)
        let bundle = "io.github.abgitdev.llmmini.computer-use-fixture"
        guard Bundle(url: app)?.bundleIdentifier == bundle,
              let executable = Bundle(url: app)?.executableURL?.standardizedFileURL.resolvingSymlinksInPath(),
              (try? evidence.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
              NSRunningApplication.runningApplications(withBundleIdentifier: bundle).isEmpty else {
            throw Failure("Existing owned app bundle and empty fixture process slot required")
        }
        let permissions = ComputerPermissionState(screenCapture: CGPreflightScreenCaptureAccess(),
                                                   accessibility: AXIsProcessTrusted())
        guard permissions.isReady else { throw XCTSkip("Existing native permissions are unavailable; none requested") }
        let nonce = "quit-" + UUID().uuidString.lowercased()
        let statusURL = evidence.appendingPathComponent("\(nonce)-status.json")
        let resultURL = evidence.appendingPathComponent("\(nonce)-result.json")
        let fixtureURL = evidence.appendingPathComponent("fixture-\(nonce).json")
        for url in [statusURL, resultURL, fixtureURL] {
            guard !FileManager.default.fileExists(atPath: url.path) else { throw Failure("Fresh evidence paths required") }
        }
        let hostPID = getpid()
        guard let hostBirth = Birth.capture(hostPID) else { throw Failure("Host kernel identity unavailable") }
        try write(["status": "starting", "nonce": nonce, "hostPID": Int(hostPID)], to: statusURL)
        print("[NativeQuit] result: \(resultURL.path)")
        let launch = NSWorkspace.OpenConfiguration()
        launch.arguments = ["--receipt-directory", evidence.path, "--nonce", nonce]
        launch.createsNewApplicationInstance = true
        launch.activates = true
        let target = try await NSWorkspace.shared.openApplication(at: app, configuration: launch)
        let targetLease = registerOwnedApplication(target)
        var activeBackend: ComputerAppBackend?
        addTeardownBlock { @MainActor in await activeBackend?.stopAndWait() }
        let pid = target.processIdentifier
        guard pid != hostPID, let birth = Birth.capture(pid),
              target.bundleIdentifier == bundle,
              target.bundleURL?.standardizedFileURL.resolvingSymlinksInPath() == app,
              target.executableURL?.standardizedFileURL.resolvingSymlinksInPath() == executable else {
            throw Failure("Launched fixture does not match its separate owned process")
        }
        var failure: Error?
        var eventsBeforeCleanup: [String] = []
        var quitDispatches = 0
        do {
            let backend = try ComputerAppBackend(allowedBundleIdentifier: bundle, observationMode: .accessibleText)
            activeBackend = backend
            for _ in 0..<100 where !FileManager.default.fileExists(atPath: fixtureURL.path) {
                try await Task.sleep(for: .milliseconds(50))
            }
            let before = try fixtureReceipt(fixtureURL, nonce: nonce, pid: pid, birth: birth)
            guard eventNames(before) == ["launched"], Birth.capture(pid) == birth else {
                throw Failure("Fresh independently observed fixture launch required")
            }
            let observed = try await backend.execute(.init(name: "get_app_state", argumentsJSON: Data("{}".utf8)))
            guard !observed.isError, !observed.applicationTerminated, observed.images.isEmpty,
                  observed.text.contains(nonce) else { throw Failure("Real native fixture observation missing") }
            quitDispatches += 1
            let result = try await backend.execute(.init(name: "press_key", argumentsJSON: Data(#"{"key":"Cmd+Q"}"#.utf8)))
            guard result.applicationTerminated, !result.isError, result.images.isEmpty,
                  result.text == ComputerAppDiagnostic.applicationTerminated.message else {
                throw Failure("Native quit did not return confirmed termination")
            }
            let verified = try await backend.execute(.init(name: "get_app_state", argumentsJSON: Data("{}".utf8)))
            guard verified.applicationTerminated, !verified.isError else { throw Failure("Terminal re-observation failed") }
            // Give an accidental upstream relaunch time to become observable.
            for _ in 0..<20 {
                guard Birth.capture(pid) == nil,
                      NSRunningApplication.runningApplications(withBundleIdentifier: bundle).isEmpty,
                      Birth.capture(hostPID) == hostBirth else { throw Failure("Target relaunched or host identity changed") }
                try await Task.sleep(for: .milliseconds(100))
            }
            let after = try fixtureReceipt(fixtureURL, nonce: nonce, pid: pid, birth: birth)
            eventsBeforeCleanup = eventNames(after)
            guard eventsBeforeCleanup == ["launched", "quit-menu-action", "terminating"],
                  after["primaryCounter"] as? Int == before["primaryCounter"] as? Int,
                  after["text"] as? String == "" else { throw Failure("Expected exactly one Quit menu action and no unrelated effect") }
        } catch {
            failure = error
            eventsBeforeCleanup = (try? fixtureReceipt(fixtureURL, nonce: nonce, pid: pid, birth: birth)).map(eventNames) ?? []
        }
        await activeBackend?.stopAndWait()
        // Cleanup can only address the exact process launched above. It never
        // retries Computer input and cannot terminate an owner application.
        var cleanupRequested = false
        if Birth.capture(pid) == birth,
           target.bundleURL?.standardizedFileURL.resolvingSymlinksInPath() == app {
            cleanupRequested = target.terminate()
        }
        let joined = await targetLease.cleanup()
        if !joined, failure == nil { failure = Failure("Owned fixture cleanup did not join") }
        // Evidence writes can fail too; all owned native work has joined first.
        if let failure {
            try write(["status": "failed-after-cleanup", "failure": String(describing: failure),
                       "events": eventsBeforeCleanup, "quitDispatches": quitDispatches,
                       "cleanupJoined": joined], to: statusURL)
        }
        try write(["status": failure == nil ? "passed" : "failed",
                   "failure": failure.map(String.init(describing:)) ?? "",
                   "nonce": nonce, "hostPID": Int(hostPID), "fixturePID": Int(pid),
                   "hostIdentityPreserved": Birth.capture(hostPID) == hostBirth,
                   "quitDispatches": quitDispatches, "eventsBeforeCleanup": eventsBeforeCleanup,
                   "fixtureReceipt": fixtureURL.path, "cleanupRequested": cleanupRequested,
                   "cleanupJoined": joined, "modelInference": false, "workerInjected": false,
                   "permissionRequests": 0], to: resultURL)
        if let failure { throw failure }
    }

    @MainActor
    func testNativeCalculatorButtonsRecreateAndReturnVerified84WithoutModel() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_COMPUTER_NATIVE_CALCULATOR"] == "1" else {
            throw XCTSkip("Explicit native owned-fixture calculator opt-in required")
        }
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let appPath = env["LLMINI_COMPUTER_FIXTURE_APP"],
              let evidencePath = env["LLMINI_COMPUTER_EVIDENCE_ROOT"] else {
            throw Failure("Exclusive host and explicit fixture/evidence paths required")
        }
        let app = try localURL(appPath), evidence = try localURL(evidencePath)
        let bundle = "io.github.abgitdev.llmmini.computer-use-fixture"
        guard Bundle(url: app)?.bundleIdentifier == bundle,
              NSRunningApplication.runningApplications(withBundleIdentifier: bundle).isEmpty else {
            throw Failure("A separate owned fixture with no existing process is required")
        }
        let permission = ComputerPermissionState(screenCapture: CGPreflightScreenCaptureAccess(), accessibility: AXIsProcessTrusted())
        guard permission.isReady else {
            try write(["status": "unavailable-existing-permissions", "screenCapture": permission.screenCapture,
                       "accessibility": permission.accessibility, "permissionRequests": 0],
                      to: evidence.appendingPathComponent("calculator-permissions.json"))
            throw XCTSkip("Native fixture requires existing test-host grants; none requested")
        }
        executionTimeAllowance = 90
        let nonce = "calculator-" + UUID().uuidString.lowercased()
        let receiptURL = evidence.appendingPathComponent("fixture-\(nonce).json")
        let launch = NSWorkspace.OpenConfiguration()
        launch.arguments = ["--receipt-directory", evidence.path, "--nonce", nonce, "--calculator"]
        launch.createsNewApplicationInstance = true
        let target = try await NSWorkspace.shared.openApplication(at: app, configuration: launch)
        let lease = registerOwnedApplication(target)
        guard target.bundleURL?.standardizedFileURL.resolvingSymlinksInPath() == app,
              let birth = Birth.capture(target.processIdentifier) else { throw Failure("Fixture identity mismatch") }
        let backend = try ComputerAppBackend(allowedBundleIdentifier: bundle, observationMode: .accessibleText)
        addTeardownBlock { await backend.stopAndWait() }
        do {
            for _ in 0..<100 where !FileManager.default.fileExists(atPath: receiptURL.path) {
                try await Task.sleep(for: .milliseconds(50))
            }
            let before = try fixtureReceipt(receiptURL, nonce: nonce, pid: target.processIdentifier, birth: birth)
            guard before["calculatorPresses"] as? [String] == [] else { throw Failure("Fresh calculator required") }
            var observation = try await backend.execute(.init(name: "get_app_state", argumentsJSON: Data("{}".utf8)))
            var observations = [observation.text]
            for (title, display) in zip(["1", "2", "Multiply", "7", "Equals"], ["1", "12", "12×", "12×7", "84"]) {
                let line = try XCTUnwrap(observation.text.split(separator: "\n").first {
                    $0.contains("ID: fixture.calculator." + title + " ") || $0.hasSuffix("ID: fixture.calculator." + title)
                })
                let index = try XCTUnwrap(Int(try XCTUnwrap(line.split(whereSeparator: \.isWhitespace).first)))
                let arguments = try JSONSerialization.data(withJSONObject: ["element_index": index])
                observation = try await backend.execute(.init(name: "click", argumentsJSON: arguments))
                guard observation.text.contains("role=AXButton; title=\"\(title)\"") else {
                    throw Failure("Native action did not identify the exact pressed button")
                }
                observations.append(observation.text)
                // The independent fixture receipt records actual AppKit actions.
                var receipt = try fixtureReceipt(receiptURL, nonce: nonce, pid: target.processIdentifier, birth: birth)
                for _ in 0..<100 where receipt["calculatorDisplay"] as? String != display {
                    try await Task.sleep(for: .milliseconds(20))
                    receipt = try fixtureReceipt(receiptURL, nonce: nonce, pid: target.processIdentifier, birth: birth)
                }
                guard receipt["calculatorDisplay"] as? String == display,
                      observation.text.split(separator: "\n").contains(where: {
                          $0.contains("ID: fixture.calculatorDisplay") && $0.contains(display)
                      }) else { throw Failure("Native observation and independent calculator display disagree") }
            }
            let after = try fixtureReceipt(receiptURL, nonce: nonce, pid: target.processIdentifier, birth: birth)
            guard after["calculatorPresses"] as? [String] == ["1", "2", "Multiply", "7", "Equals"],
                  after["calculatorDisplay"] as? String == "84" else { throw Failure("Actual button sequence did not produce 84") }
            try write(["status": "passed", "observations": observations, "fixtureReceipt": receiptURL.path,
                       "modelInference": false, "workerInjected": false, "permissionRequests": 0],
                      to: evidence.appendingPathComponent("\(nonce)-result.json"))
        } catch {
            await backend.stopAndWait(); _ = await lease.cleanup(); throw error
        }
        await backend.stopAndWait()
        let joined = await lease.cleanup()
        XCTAssertTrue(joined)
    }

    private func localURL(_ path: String) throws -> URL {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .resolvingSymlinksInPath().appendingPathComponent(".local")
        let url = URL(fileURLWithPath: path).standardizedFileURL
        guard path.hasPrefix("/"), url == url.resolvingSymlinksInPath(),
              url.pathComponents.count > root.pathComponents.count,
              Array(url.pathComponents.prefix(root.pathComponents.count)) == root.pathComponents else {
            throw Failure("Canonical repository .local paths required")
        }
        return url
    }

    private func fixtureReceipt(_ url: URL, nonce: String, pid: pid_t, birth: Birth) throws -> [String: Any] {
        let bytes = try BoundedFileReader.read(at: url, maximumBytes: 1_048_576)
        guard !bytes.isTruncated,
              let value = try JSONSerialization.jsonObject(with: bytes.data) as? [String: Any],
              value["nonce"] as? String == nonce, value["processID"] as? Int == Int(pid),
              (value["processStartSeconds"] as? NSNumber)?.uint64Value == birth.seconds,
              (value["processStartMicroseconds"] as? NSNumber)?.uint64Value == birth.microseconds else {
            throw Failure("Independent fixture receipt identity mismatch")
        }
        return value
    }

    private func eventNames(_ receipt: [String: Any]) -> [String] {
        (receipt["events"] as? [[String: Any]] ?? []).compactMap { $0["event"] as? String }
    }

    private func write(_ value: [String: Any], to url: URL) throws {
        let bytes = try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys])
        guard bytes.count <= 1_048_576 else { throw Failure("Bounded report required") }
        try bytes.write(to: url, options: .atomic)
    }
}

/// Opt-in only. Real system clients and an independent fixture process are
/// exercised through production setup and approval views; no model is loaded.
/// Keep an external process deadline because native AX/TCC calls can stall.
final class PhysicalComputerUseAcceptanceTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }
    /// Collection only: a missing fixture is useful diagnostic evidence, not
    /// acceptance of selection, capture, actions, permissions or recovery.
    @MainActor
    func testNativeOwnedWindowDiscoveryDiagnostic() async throws {
        let config = try Configuration.require("LLMINI_COMPUTER_WINDOW_DISCOVERY_DIAGNOSTIC")
        let fixture = try Harness(config: config)
        let permissions = fixture.runtime.computerUse.permissionState
        guard permissions.isReady else {
            try await fixture.cleanup(removeWorkspace: true)
            try config.write(["case": "owned-window-discovery", "status": "unavailable-existing-permissions",
                              "hostPID": ProcessInfo.processInfo.processIdentifier,
                              "screenCapture": permissions.screenCapture, "accessibility": permissions.accessibility,
                              "nativeAcceptanceClaimed": false])
            throw XCTSkip("Discovery preserves existing macOS permission state; no grants were requested")
        }
        do {
            let request = try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor)
            _ = try await fixture.runtime.listComputerWindows(for: request, thread: fixture.thread.runtimeDescriptor)
            guard await fixture.windows.discoveryReceiptCount == 1,
                  await fixture.windows.availableWindowCallCount == 1,
                  await fixture.windows.captureCount == 0,
                  await fixture.accessibility.inspectionCount == 0,
                  await fixture.accessibility.actionCount == 0,
                  fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor) == nil,
                  fixture.runtime.computerUse.preview(for: fixture.thread.runtimeDescriptor) == nil else {
                throw Failure("Discovery did not preserve the read-only, single-provider-call boundary")
            }
        } catch {
            try await fixture.cleanup(removeWorkspace: true)
            throw error
        }
        try await fixture.cleanup(removeWorkspace: true)
        try config.write(["case": "owned-window-discovery", "status": "diagnostic-collected",
                          "hostPID": ProcessInfo.processInfo.processIdentifier,
                          "nativeAcceptanceClaimed": false, "baseProviderCalls": 1,
                          "captureCount": 0, "AXInspectionCount": 0, "AXActionCount": 0,
                          "modelStreams": 0, "selectionPerformed": false, "permissionRequests": 0])
    }

    @MainActor
    func testNativeDeniedPermissionsFailClosed() async throws {
        let config = try Configuration.require("LLMINI_COMPUTER_NATIVE_DENIED")
        let fixture = try Harness(config: config)
        defer { fixture.closeWindow() }
        fixture.state.stage = "Confirm macOS access is Required, then Continue verification. Do not grant access for this case."
        fixture.present(requiresTarget: false)
        try await fixture.waitForContinue(seconds: 180)
        let permissions = fixture.runtime.computerUse.permissionState
        if permissions.isReady {
            try await fixture.cleanup(removeWorkspace: true)
            try config.write(["case": "native-denied-permissions", "status": "unavailable-already-granted",
                              "screenCapture": permissions.screenCapture, "accessibility": permissions.accessibility])
            throw XCTSkip("Existing macOS grants were preserved; the negative permission state is unavailable")
        }
        let request = try fixture.runtime.beginComputerWindowSelection(for: fixture.thread.runtimeDescriptor)
        do {
            _ = try await fixture.runtime.listComputerWindows(for: request, thread: fixture.thread.runtimeDescriptor)
            throw Failure("Window selection succeeded without both macOS permissions")
        } catch ComputerUseError.permissionRequired {}
        guard fixture.runtime.computerUse.target(for: fixture.thread.runtimeDescriptor) == nil,
              fixture.runtime.computerUse.preview(for: fixture.thread.runtimeDescriptor) == nil else {
            throw Failure("Denied permissions left a target or preview")
        }
        try await fixture.cleanup(removeWorkspace: true)
        try config.write(["case": "native-denied-permissions", "status": "passed",
                          "screenCapture": permissions.screenCapture, "accessibility": permissions.accessibility,
                          "permissionStateMeaning": "Not ready; denied versus not yet requested requires external native UI evidence."])
    }

    @MainActor
    func testNativeSelectedFixtureInspectionAndExplicitActionApprovals() async throws {
        let config = try Configuration.require("LLMINI_COMPUTER_NATIVE_ACTION")
        let fixture = try Harness(config: config)
        defer { fixture.closeWindow() }
        fixture.present()
        try await fixture.waitForContinue(seconds: 240)
        let target = try fixture.selectedTarget()
        let before = try config.fixtureReceipt()
        let initialCounter = try Self.int(before, "primaryCounter")
        let handle = try fixture.runtime.startRun(operation: { runID in
            try await fixture.runtime.computerUse.session.begin(runID: runID, target: target)
            let toolbox = fixture.toolbox(runID: runID, target: target)
            fixture.state.stage = "DENY this inspection."
            let denied = try await toolbox.typedDispatch(name: "computer_inspect", arguments: [:])
            guard denied.kind == .declined, fixture.state.preview == nil else { throw Failure("Denied inspection produced data") }
            fixture.state.stage = "ALLOW ONCE: inspect the selected harmless fixture."
            let inspected = try await toolbox.typedDispatch(name: "computer_inspect", arguments: [:])
            let button = try Self.element(in: inspected, title: "Increment primary counter")
            try fixture.saveInspection(inspected)
            fixture.state.stage = "DENY this counter action."
            let refused = try await toolbox.typedDispatch(name: "computer_perform_action", arguments: button)
            guard refused.kind == .declined,
                  try Self.int(config.fixtureReceipt(), "primaryCounter") == initialCounter else {
                throw Failure("Denied action changed the independent target counter")
            }
            let denialApprovalCount = fixture.state.approvals.count
            let deniedSnapshotRetry = try await toolbox.typedDispatch(name: "computer_perform_action", arguments: button)
            guard deniedSnapshotRetry.kind != .succeeded, fixture.state.approvals.count == denialApprovalCount else {
                throw Failure("A denied action left its old AX snapshot usable")
            }
            fixture.state.stage = "ALLOW ONCE: fresh inspection after the denied action."
            let renewed = try await toolbox.typedDispatch(name: "computer_inspect", arguments: [:])
            let renewedButton = try Self.element(in: renewed, title: "Increment primary counter")
            fixture.state.stage = "ALLOW ONCE: increment the harmless primary counter exactly once."
            let allowed = try await toolbox.typedDispatch(name: "computer_perform_action", arguments: renewedButton)
            guard allowed.kind == .succeeded else { throw Failure("Approved counter action failed: \(allowed.payload)") }
            try await fixture.waitForCounter(initialCounter + 1)
            let priorApprovalCount = fixture.state.approvals.count
            let stale = try await toolbox.typedDispatch(name: "computer_perform_action", arguments: renewedButton)
            guard stale.kind != .succeeded, fixture.state.approvals.count == priorApprovalCount,
                  try Self.int(config.fixtureReceipt(), "primaryCounter") == initialCounter + 1 else {
                throw Failure("A consumed AX snapshot could execute again")
            }
            fixture.state.stage = "ALLOW ONCE: inspect again before setting harmless text."
            let textInspection = try await toolbox.typedDispatch(name: "computer_inspect", arguments: [:])
            var textArgs = try Self.element(in: textInspection, title: nil)
            textArgs.removeValue(forKey: "action")
            textArgs["text"] = .string("native-\(config.nonce)")
            fixture.state.stage = "ALLOW ONCE: set the exact harmless fixture text."
            let textResult = try await toolbox.typedDispatch(name: "computer_set_text", arguments: textArgs)
            guard textResult.kind == .succeeded else { throw Failure("Approved text set failed: \(textResult.payload)") }
            try await fixture.waitForText("native-\(config.nonce)")
            if config.change != "none" {
                fixture.state.stage = "ALLOW ONCE: inspect for the target-change check."
                let changeInspection = try await toolbox.typedDispatch(name: "computer_inspect", arguments: [:])
                let oldButton = try Self.element(in: changeInspection, title: "Increment primary counter")
                fixture.state.stage = "Operator: perform the configured \(config.change) change, then Continue verification."
                try await fixture.waitForContinue(seconds: 180)
                let approvalsBeforeChange = fixture.state.approvals.count
                let changed = try await toolbox.typedDispatch(name: "computer_perform_action", arguments: oldButton)
                guard changed.kind != .succeeded,
                      fixture.state.approvals.count == approvalsBeforeChange,
                      try Self.int(config.fixtureReceipt(), "primaryCounter") == initialCounter + 1 else {
                    throw Failure("A changed target/permission accepted an old AX action")
                }
            }
        }, cleanup: { runID, _ in
            await fixture.runtime.computerUse.finish(runID: runID, thread: fixture.thread.runtimeDescriptor)
        }, onCancel: { _ in fixture.state.resolve(false) })
        let outcome = try await fixture.waitForRun(handle, seconds: 540)
        let finalReceipt = try config.fixtureReceipt()
        try await fixture.cleanup(removeWorkspace: true)
        try config.write(["case": "native-real-system-client-action", "status": outcome == .completed ? "passed" : "failed",
                          "outcome": String(describing: outcome), "target": target.id, "initialCounter": initialCounter,
                          "finalCounter": try Self.int(finalReceipt, "primaryCounter"), "text": finalReceipt["text"] ?? "",
                          "change": config.change, "approvals": fixture.state.approvals, "events": fixture.state.events,
                          "modelInference": false, "cleanupJoined": true])
        guard outcome == .completed else { throw Failure("Native operation sequence failed: \(outcome)") }
    }

    @MainActor
    func testComputerSetupRestartPhaseOnePersistsIsolatedProbe() async throws {
        let config = try Configuration.require("LLMINI_COMPUTER_RESTART_PHASE1")
        let storeURL = try config.restartStore()
        guard !FileManager.default.fileExists(atPath: storeURL.path) else { throw Failure("Phase one requires a new isolated store") }
        let store = try ChatStore(localStoreURL: storeURL)
        let fixture = try Harness(config: config, store: store)
        defer { fixture.closeWindow() }
        fixture.present()
        try await fixture.waitForContinue(seconds: 240)
        let target = try fixture.selectedTarget()
        fixture.installScriptedController()
        fixture.state.stage = "PAUSE TASK at the real inspection approval. Do not allow the inspection in phase one."
        fixture.state.allowsControllerPause = true
        guard fixture.controller.send(prompt: "Inspect the selected harmless fixture window once, then give a short confirmation. Do not perform actions, change text, use files or run commands.",
            images: [], videos: [], docs: [], thread: fixture.thread, runtime: fixture.runtime) else { throw Failure("Real controller Send was rejected") }
        try await fixture.waitForControllerIdle(seconds: 240)
        for _ in 0..<40 where fixture.state.lastPausedApprovalID == nil {
            try await Task.sleep(for: .milliseconds(50))
        }
        let record = try XCTUnwrap(fixture.thread.runRecords.first)
        let frozen = try XCTUnwrap(record.runtimeState)
        let binding = try XCTUnwrap(AgentRuntime.ComputerTargetBinding(target: target))
        let manifest = try XCTUnwrap(frozen.toolCapabilityManifestStorage)
        let digest = try XCTUnwrap(frozen.toolCapabilityManifestSHA256Storage)
        guard record.status == .pausedByUser, fixture.thread.runRecords.count == 1,
              frozen.toolCapabilityManifestPreparationStorage == .frozen,
              manifest.computerTarget == binding, try manifest.canonicalSHA256() == digest,
              !fixture.controller.interruptedRunRequiresManualReview(record),
              fixture.state.lastPausedApprovalID != nil,
              await fixture.script.passCount == 1,
              await fixture.windows.captureCount == 0,
              await fixture.accessibility.inspectionCount == 0,
              await fixture.accessibility.actionCount == 0 else {
            throw Failure("A genuine frozen controller task was not safely paused before inspection")
        }
        try store.saveLocalChanges()
        let report: [String: Any] = ["case": "setup-restart-phase1", "status": "passed",
            "hostPID": ProcessInfo.processInfo.processIdentifier, "threadID": fixture.thread.id.uuidString,
            "runID": record.id.uuidString, "workspace": fixture.workspace.path,
            "targetBinding": try JSONSerialization.jsonObject(with: JSONEncoder().encode(binding)),
            "manifestDigest": digest, "pausedApprovalID": fixture.state.lastPausedApprovalID ?? "",
            "storePath": storeURL.path, "scriptedModelPasses": await fixture.script.passCount,
            "captureCount": await fixture.windows.captureCount, "AXInspectionCount": await fixture.accessibility.inspectionCount,
            "modelIdentifier": fixture.runtime.engine.loadedModel?.id ?? "", "runStatus": record.status.rawValue,
            "probeKind": "real-ChatController-durable-pause-scripted-model-real-system-clients"]
        try config.writeFixed(report, name: "computer-restart-phase1.json")
        try await fixture.cleanup(removeWorkspace: false)
    }

    @MainActor
    func testComputerSetupRestartPhaseTwoRequiresFreshSelection() async throws {
        let config = try Configuration.require("LLMINI_COMPUTER_RESTART_PHASE2")
        let previous = try config.read("computer-restart-phase1.json")
        let oldPID = try Self.int(previous, "hostPID")
        guard oldPID != Int(ProcessInfo.processInfo.processIdentifier), NSRunningApplication(processIdentifier: pid_t(oldPID)) == nil else {
            throw Failure("Phase one host must have exited; object recreation is not process restart")
        }
        let store = try ChatStore(localStoreURL: config.restartStore())
        guard store.threads.count == 1, let thread = store.threads.first,
              thread.id.uuidString == previous["threadID"] as? String,
              thread.runRecords.count == 1, thread.runRecords[0].id.uuidString == previous["runID"] as? String,
              thread.runRecords[0].status == .pausedByUser else { throw Failure("The same durable setup record did not survive restart") }
        let fixture = try Harness(config: config, store: store, restored: thread)
        defer { fixture.closeWindow() }
        fixture.installScriptedController()
        guard fixture.runtime.computerUse.selectedTarget == nil,
              fixture.runtime.computerUse.preview(for: thread.runtimeDescriptor) == nil else { throw Failure("Computer state was automatically rearmed on restart") }
        let record = thread.runRecords[0]
        guard record.runtimeState?.toolCapabilityManifestSHA256Storage == previous["manifestDigest"] as? String,
              fixture.runtime.engine.loadedModel?.id == previous["modelIdentifier"] as? String else {
            throw Failure("The exact saved manifest or synthetic model identity changed across host restart")
        }
        let unarmedResume = await fixture.controller.resumeInterruptedRun(in: thread, runtime: fixture.runtime)
        guard !unarmedResume, record.status == .pausedByUser,
              fixture.controller.pendingApproval == nil, !fixture.controller.isActive(thread: thread),
              await fixture.script.passCount == 0, await fixture.windows.captureCount == 0,
              await fixture.accessibility.inspectionCount == 0, await fixture.accessibility.actionCount == 0 else {
            throw Failure("Unarmed Resume ran a backend pass, inspected a window, or changed the saved task")
        }
        let unarmedRefusal = record.lastError ?? ""
        let permissionState = fixture.runtime.computerUse.permissionState
        fixture.state.stage = "Restart verified: Computer is OFF. Explicitly choose the original fixture window, then Continue verification."
        fixture.present()
        try await fixture.waitForContinue(seconds: 240)
        let target = try fixture.selectedTarget()
        let binding = try XCTUnwrap(AgentRuntime.ComputerTargetBinding(target: target))
        let oldBinding = try JSONDecoder().decode(AgentRuntime.ComputerTargetBinding.self,
            from: JSONSerialization.data(withJSONObject: try XCTUnwrap(previous["targetBinding"])))
        guard binding == oldBinding else { throw Failure("The original target process/window changed; positive reselection cannot pass") }
        fixture.state.stage = "ALLOW ONCE the fresh real inspection approval after Resume. No action or text changes are requested."
        fixture.state.allowsControllerPause = false
        guard await fixture.controller.resumeInterruptedRun(in: thread, runtime: fixture.runtime) else {
            throw Failure("Reselected same-target Resume was rejected: \(record.lastError ?? "unknown")")
        }
        try await fixture.waitForControllerIdle(seconds: 240)
        guard record.status == .completed, thread.runRecords.count == 1,
              record.id.uuidString == previous["runID"] as? String,
              record.runtimeState?.toolCapabilityManifestSHA256Storage == previous["manifestDigest"] as? String,
              fixture.state.approvals.count == 1,
              fixture.state.approvals[0]["approved"] as? Bool == true,
              fixture.state.approvals[0]["requestID"] as? String != previous["pausedApprovalID"] as? String,
              await fixture.script.passCount == 2, await fixture.windows.captureCount == 1,
              await fixture.accessibility.inspectionCount == 1, await fixture.accessibility.actionCount == 0,
              fixture.controller.pendingApproval == nil,
              fixture.runtime.computerUse.target(for: thread.runtimeDescriptor) == nil else {
            throw Failure("Same-run Resume did not finish through exactly one fresh approved native inspection")
        }
        let finalAnswers = thread.sortedMessages.filter { $0.role == "assistant" }.map(\.content)
        try store.saveLocalChanges()
        try await fixture.cleanup(removeWorkspace: true)
        try config.write(["case": "setup-restart-phase2", "status": "passed", "previousHostPID": oldPID,
                          "hostPID": ProcessInfo.processInfo.processIdentifier, "runID": thread.runRecords[0].id.uuidString,
                          "screenCaptureAtRelaunch": permissionState.screenCapture, "accessibilityAtRelaunch": permissionState.accessibility,
                          "explicitSameTargetReselection": true, "unarmedResumeRefused": true, "unarmedRefusal": unarmedRefusal,
                          "runStatus": record.status.rawValue, "manifestDigest": previous["manifestDigest"] ?? "",
                          "approvals": fixture.state.approvals, "scriptedModelPasses": await fixture.script.passCount,
                          "captureCount": await fixture.windows.captureCount, "AXInspectionCount": await fixture.accessibility.inspectionCount,
                          "AXActionCount": await fixture.accessibility.actionCount, "assistantMessages": finalAnswers,
                          "probeKind": "real-ChatController-same-durable-run-two-process-restart-scripted-model-real-system-clients"])
    }

    private static func int(_ object: [String: Any], _ key: String) throws -> Int {
        guard let number = object[key] as? NSNumber else { throw Failure("Receipt missing numeric \(key)") }
        return number.intValue
    }

    private static func element(in outcome: AgentRuntime.ToolOutcome, title: String?) throws -> [String: JSONValue] {
        guard outcome.kind == .succeeded,
              let data = outcome.payload.data(using: .utf8),
              let object = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let snapshot = object["snapshotID"] as? String,
              let nodes = object["elements"] as? [[String: Any]] else { throw Failure("No real AX snapshot") }
        let matches = nodes.filter { node in
            if let title { return node["title"] as? String == title && node["role"] as? String == "AXButton" }
            return node["role"] as? String == "AXTextField" && node["valueSettable"] as? Bool == true && node["secure"] as? Bool == false
        }
        guard matches.count == 1, let id = matches[0]["id"] as? String else { throw Failure("Expected one exact fixture AX element") }
        return ["snapshot_id": .string(snapshot), "element_id": .string(id), "action": .string("press")]
    }

    @MainActor private struct Configuration {
        static let bundleID = "io.github.abgitdev.llmmini.computer-use-fixture"
        let evidence: URL
        let app: URL
        let nonce: String
        let change: String
        let operatorCheckpointEnabled: Bool
        static func require(_ key: String) throws -> Self {
            let env = ProcessInfo.processInfo.environment
            guard let value = env[key] else { throw XCTSkip("Private \(key)=1 opt-in required") }
            guard value == "1", env["LLMINI_TEST_HOST"] == "1",
                  let output = env["LLMINI_COMPUTER_EVIDENCE_ROOT"], let app = env["LLMINI_COMPUTER_FIXTURE_APP"],
                  let nonce = env["LLMINI_COMPUTER_FIXTURE_NONCE"], (1...64).contains(nonce.utf8.count),
                  nonce.utf8.allSatisfy({ (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0) || $0 == 45 }) else {
                throw Failure("Missing explicit isolated Computer acceptance configuration")
            }
            let change = env["LLMINI_COMPUTER_TARGET_CHANGE"] ?? "none"
            guard ["none", "reparent", "close-window", "revoke"].contains(change) else { throw Failure("Unknown target-change case") }
            let operatorCheckpointEnabled = env["LLMINI_COMPUTER_OPERATOR_CHECKPOINT"] != nil
            if operatorCheckpointEnabled {
                guard env["LLMINI_COMPUTER_OPERATOR_CHECKPOINT"] == "1",
                      env["LLMINI_COMPUTER_NATIVE_ACTION"] == "1", key == "LLMINI_COMPUTER_NATIVE_ACTION" else {
                    throw Failure("Operator checkpoint requires the explicit native-action acceptance test")
                }
            }
            let config = Self(evidence: try localURL(output), app: try localURL(app), nonce: nonce,
                              change: change, operatorCheckpointEnabled: operatorCheckpointEnabled)
            if operatorCheckpointEnabled {
                let checkpoint = try localURL(config.evidence.appendingPathComponent("operator-checkpoint.json").path)
                var info = stat()
                guard lstat(checkpoint.path, &info) != 0, errno == ENOENT,
                      (try? config.evidence.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else {
                    throw Failure("Operator checkpoint requires a fresh file in the owned evidence directory")
                }
            }
            guard Bundle(url: config.app)?.bundleIdentifier == bundleID else { throw Failure("Wrong fixture app bundle") }
            _ = try config.fixtureReceipt()
            return config
        }
        static func localURL(_ raw: String) throws -> URL {
            let url = URL(fileURLWithPath: raw).standardizedFileURL
            let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
            let allowed = repository.appendingPathComponent(".local").pathComponents
            guard raw.hasPrefix("/"), url == url.resolvingSymlinksInPath(), url.pathComponents.count > allowed.count,
                  Array(url.pathComponents.prefix(allowed.count)) == allowed else { throw Failure("Acceptance paths must remain under real repository .local") }
            return url
        }
        func fixtureReceipt() throws -> [String: Any] {
            let value = try read("fixture-\(nonce).json")
            guard value["nonce"] as? String == nonce, value["bundleIdentifier"] as? String == Self.bundleID,
                  let pid = value["processID"] as? NSNumber,
                  let running = NSRunningApplication(processIdentifier: pid.int32Value),
                  running.bundleURL?.standardizedFileURL == app else { throw Failure("Independent fixture identity is missing or changed") }
            return value
        }
        func read(_ name: String) throws -> [String: Any] {
            let snapshot = try BoundedFileReader.read(at: evidence.appendingPathComponent(name), maximumBytes: 1_048_576)
            guard !snapshot.isTruncated, let value = try JSONSerialization.jsonObject(with: snapshot.data) as? [String: Any] else { throw Failure("Invalid bounded acceptance receipt") }
            return value
        }
        func restartStore() throws -> URL {
            guard let value = ProcessInfo.processInfo.environment["LLMINI_COMPUTER_RESTART_STORE"] else { throw Failure("An explicit isolated restart store is required") }
            return try Self.localURL(value)
        }
        func write(_ value: [String: Any]) throws { try writeFixed(value, name: "computer-acceptance-\(UUID().uuidString).json") }
        func writeFixed(_ value: [String: Any], name: String) throws {
            let url = evidence.appendingPathComponent(name)
            try JSONSerialization.data(withJSONObject: value, options: [.prettyPrinted, .sortedKeys]).write(to: url, options: .withoutOverwriting)
            print("[ComputerAcceptance] RECEIPT: \(url.path)")
        }
    }

    @MainActor @Observable fileprivate final class State {
        var stage = "Use Request Access only if needed. Choose the exact fixture window, then Continue verification."
        var proceed = false
        var approval: ApprovalRequest?
        var approvals: [[String: Any]] = []
        var events: [[String: Any]] = []
        var preview: ComputerPreview?
        var controller: ChatController?
        var controllerRuntime: RuntimeCoordinator?
        var allowsControllerPause = false
        var lastPausedApprovalID: String?
        var presentedApproval: ApprovalRequest? { controller?.pendingApproval ?? approval }
        func resolve(_ allowed: Bool) {
            guard let current = presentedApproval else { return }
            approvals.append(["title": current.title, "approved": allowed, "requestID": current.id.uuidString])
            if let controller {
                controller.respond(to: current, approved: allowed)
            } else {
                approval = nil
                current.resolve(allowed)
            }
        }
        func pause(_ request: ApprovalRequest) async -> Bool {
            guard allowsControllerPause, let controller, let controllerRuntime else { return false }
            let paused = await controller.pauseTaskAndWait(for: request, using: controllerRuntime)
            if paused { lastPausedApprovalID = request.id.uuidString }
            return paused
        }
        func request(_ title: String, detail: String, runID: RunSupervisor.RunID) async -> Bool {
            guard !Task.isCancelled else { return false }
            return await withTaskCancellationHandler(operation: {
                await withCheckedContinuation { continuation in
                    approval = ApprovalRequest(runID: runID, scope: .computerUse, title: title,
                        detail: "Native acceptance instruction: \(stage)\n\n" + detail,
                        responder: { continuation.resume(returning: $0) })
                }
            }, onCancel: { Task { @MainActor in self.resolve(false) } })
        }
    }

    @MainActor private final class Harness {
        let config: Configuration
        let workspace: URL
        let workspaceBinding: AgentRuntime.WorkspaceRootBinding
        let store: ChatStore
        let thread: ChatThread
        let runtime: RuntimeCoordinator
        let controller: ChatController
        let modelLibrary = ModelLibrary(rootPaths: [], persistRootPaths: false)
        let script = RestartScript()
        let windows: ObservedWindows
        let accessibility = ObservedAccessibility()
        let state = State()
        let retainedContext: SwiftData.ModelContext
        var window: NSWindow?
        private var operatorCheckpointTimer: Timer?
        private var operatorCheckpointRevision = 0
        private var operatorCheckpointCreated = false
        private var operatorCheckpointClosed = false
        private var operatorCheckpointFailure: String?
        private var operatorWindowID: Int?
        private var operatorWindowTitle: String?
        init(config: Configuration, store: ChatStore? = nil, restored: ChatThread? = nil) throws {
            self.config = config
            windows = ObservedWindows(discovery: try WindowDiscoveryConfiguration.optional(config))
            if let restored, let path = restored.projectPath { workspace = try Configuration.localURL(path) }
            else {
                workspace = TestFixtureDirectory.root.appendingPathComponent("computer-native-\(UUID().uuidString)", isDirectory: true)
                try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
            }
            workspaceBinding = try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path)
            if let store {
                self.store = store
                thread = try restored ?? store.createThread(mode: .local)
            }
            else {
                guard restored == nil else { throw Failure("A restored thread requires its owning isolated store") }
                let ramStore = try ChatStore(unavailableReason: "Explicit isolated RAM-only Computer acceptance")
                self.store = ramStore
                thread = try ramStore.createThread(mode: .temporary)
            }
            guard let context = thread.modelContext else { throw Failure("Computer acceptance thread has no context") }
            retainedContext = context
            if store == nil { context.autosaveEnabled = false }
            // The production access controls and controller must share the exact
            // registered owner, including the persisted two-host restart fixture.
            let persistence = self.store.persistence
            _ = try persistence.reference(to: thread, operation: "bind Computer acceptance thread")
            thread.projectPath = workspace.path
            thread.projectContextEnabled = true
            thread.agentMode = true
            thread.workspaceAccessMode = .askEveryTime
            thread.agentInstructionsEnabled = false
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            thread.reasoningStrength = .none
            thread.kvCacheMode = .off
            thread.councilEnabled = false
            thread.automaticLongTaskContinuation = false
            let engine = LLMEngine(packageProbe: { _ in throw Failure("No model I/O permitted") }, modelLoader: { _ in throw Failure("No model loading permitted") })
            engine._installLoadedMetadataForTesting(DiscoveredModel(name: "Synthetic native Computer test — no model", inspection: .init(
                canonicalURL: workspace.appendingPathComponent("nonexistent-model"), format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"), sizeBytes: 1,
                incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true)), tokensPerSecond: 0, simulatesLoadedContainer: true)
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore(),
                computerUse: ComputerUseCoordinator(permissions: SystemComputerPermissionClient(), windows: windows, accessibility: accessibility))
            controller = ChatController(persistence: persistence)
            runtime.chatAccess = persistence
        }
        func installScriptedController() {
            state.controller = controller
            state.controllerRuntime = runtime
            runtime.engine._installMLXFullHistoryTestingRuntime { [script] _, _, _ in
                try await script.stream()
            }
        }
        func present(requiresTarget: Bool = true) {
            let content = NativeContent(state: state, thread: thread, runtime: runtime, requiresTarget: requiresTarget)
            let window = NSWindow(contentRect: NSRect(x: 70, y: 70, width: 730, height: 720), styleMask: [.titled, .closable], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.title = config.operatorCheckpointEnabled
                ? "LLMmini native Computer acceptance — \(config.nonce)" : "LLMmini native Computer acceptance"
            window.contentView = NSHostingView(rootView: content.environment(store).environment(modelLibrary))
            self.window = window
            window.makeKeyAndOrderFront(nil)
            if config.operatorCheckpointEnabled {
                operatorWindowID = window.windowNumber
                operatorWindowTitle = window.title
                writeOperatorCheckpoint(status: "awaiting-operator")
                if operatorCheckpointFailure == nil {
                    let timer = Timer(timeInterval: 0.5, repeats: true) { [weak self] _ in
                        MainActor.assumeIsolated { self?.writeOperatorCheckpoint(status: "awaiting-operator") }
                    }
                    operatorCheckpointTimer = timer
                    RunLoop.main.add(timer, forMode: .common)
                }
            }
            print("[ComputerAcceptance] NATIVE READY: \(state.stage)")
        }
        func closeWindow() {
            state.resolve(false)
            window?.contentView = nil
            window?.close()
            if config.operatorCheckpointEnabled, !operatorCheckpointClosed {
                writeOperatorCheckpoint(status: "closed")
                operatorCheckpointClosed = true
            }
            operatorCheckpointTimer?.invalidate()
            operatorCheckpointTimer = nil
            window = nil
        }
        private func writeOperatorCheckpoint(status: String) {
            guard config.operatorCheckpointEnabled, !operatorCheckpointClosed else { return }
            do {
                let url = try Configuration.localURL(config.evidence.appendingPathComponent("operator-checkpoint.json").path)
                guard let windowID = operatorWindowID, windowID > 0,
                      let windowTitle = operatorWindowTitle,
                      windowTitle == "LLMmini native Computer acceptance — \(config.nonce)" else {
                    throw Failure("Operator checkpoint has no exact live host window identity")
                }
                if status == "awaiting-operator" {
                    guard let window, window.isVisible, window.windowNumber == windowID, window.title == windowTitle else {
                        throw Failure("Operator checkpoint host window changed or closed")
                    }
                }
                if !operatorCheckpointCreated {
                    var info = stat()
                    guard lstat(url.path, &info) != 0, errno == ENOENT else {
                        throw Failure("Operator checkpoint initial destination already exists")
                    }
                }
                let hostPID = ProcessInfo.processInfo.processIdentifier
                let identity = try DiscoveryProcessIdentity.capture(hostPID)
                let approval = state.presentedApproval
                let selected = runtime.computerUse.target(for: thread.runtimeDescriptor)
                let now = Date().timeIntervalSince1970
                operatorCheckpointRevision += 1
                let value: [String: Any] = [
                    "schemaVersion": 1, "revision": operatorCheckpointRevision,
                    "status": operatorCheckpointFailure == nil ? status : "failed",
                    "fixtureNonce": config.nonce, "hostPID": Int(hostPID), "hostProcessIdentity": identity.report,
                    "windowID": windowID, "windowTitle": windowTitle,
                    "stageText": state.stage,
                    "pendingApprovalID": approval.map { $0.id.uuidString as Any } ?? NSNull(),
                    "pendingApprovalTitle": approval.map { $0.title as Any } ?? NSNull(),
                    "selectedFixturePID": selected.map { Int($0.processID) as Any } ?? NSNull(),
                    "selectedFixtureWindowID": selected.map { Int($0.windowID) as Any } ?? NSNull(),
                    "refreshedAtEpochSeconds": now, "expiresAtEpochSeconds": now + 3,
                ]
                let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
                guard data.count <= 16 * 1024 else { throw Failure("Operator checkpoint exceeded its bounded output") }
                if operatorCheckpointCreated {
                    try data.write(to: url, options: .atomic)
                } else {
                    // Foundation forbids combining atomic and withoutOverwriting.
                    // Publish the complete first payload with an exclusive link;
                    // subsequent revisions may atomically replace our own file.
                    let temporary = url.deletingLastPathComponent()
                        .appendingPathComponent(".operator-checkpoint-\(UUID().uuidString).tmp")
                    try data.write(to: temporary, options: .withoutOverwriting)
                    defer { try? FileManager.default.removeItem(at: temporary) }
                    try FileManager.default.linkItem(at: temporary, to: url)
                }
                operatorCheckpointCreated = true
            } catch {
                // Sticky failure: never resume issuing accepted checkpoints or
                // convert a write failure into a successful close receipt.
                if operatorCheckpointFailure == nil {
                    operatorCheckpointFailure = "Operator checkpoint unavailable: \(String(reflecting: type(of: error))) code \((error as NSError).code)"
                    print("[ComputerAcceptance] OPERATOR CHECKPOINT FAILED: \(operatorCheckpointFailure ?? "unavailable")")
                }
                operatorCheckpointTimer?.invalidate()
                operatorCheckpointTimer = nil
            }
        }
        func waitForContinue(seconds: Int) async throws {
            state.proceed = false
            let deadline = ContinuousClock.now.advanced(by: .seconds(seconds))
            while !state.proceed {
                guard window?.isVisible == true, ContinuousClock.now < deadline else { throw Failure("Native operator window closed or timed out") }
                try await Task.sleep(for: .milliseconds(100))
            }
        }
        func selectedTarget() throws -> ComputerWindowIdentity {
            let receipt = try config.fixtureReceipt()
            guard let target = runtime.computerUse.target(for: thread.runtimeDescriptor), target.bundleIdentifier == Configuration.bundleID,
                  Int(target.processID) == (try PhysicalComputerUseAcceptanceTests.int(receipt, "processID")),
                  Int(target.windowID) == (try PhysicalComputerUseAcceptanceTests.int(receipt, "primaryWindowID")),
                  target.windowTitle == "LLMmini Computer Use Fixture \(config.nonce)" else { throw Failure("Select the exact primary fixture window") }
            return target
        }
        func toolbox(runID: RunSupervisor.RunID, target: ComputerWindowIdentity) -> ComputerToolbox {
            ComputerToolbox(session: runtime.computerUse.session, runID: runID, target: target,
                requestApproval: { [state] title, detail in await state.request(title, detail: detail, runID: runID) },
                onEvent: { [state] name, _, _, outcome in state.events.append(["tool": name, "outcome": outcome.rawValue]) },
                onPreview: { [state] preview in state.preview = preview })
        }
        func saveInspection(_ outcome: AgentRuntime.ToolOutcome) throws {
            guard outcome.kind == .succeeded, let preview = state.preview,
                  preview.imageData.count <= ComputerUsePolicy.maxPreviewBytes,
                  max(preview.width, preview.height) <= ComputerUsePolicy.maxPreviewDimension else { throw Failure("Missing real bounded preview") }
            try preview.imageData.write(to: config.evidence.appendingPathComponent("computer-preview-\(UUID().uuidString).jpg"), options: .withoutOverwriting)
            try Data(outcome.payload.utf8).write(to: config.evidence.appendingPathComponent("computer-AX-\(UUID().uuidString).json"), options: .withoutOverwriting)
        }
        func waitForCounter(_ expected: Int) async throws {
            for _ in 0..<30 {
                if try PhysicalComputerUseAcceptanceTests.int(config.fixtureReceipt(), "primaryCounter") == expected { return }
                try await Task.sleep(for: .milliseconds(100))
            }
            throw Failure("Independent target did not observe the expected counter")
        }
        func waitForText(_ expected: String) async throws {
            for _ in 0..<30 {
                if try config.fixtureReceipt()["text"] as? String == expected { return }
                try await Task.sleep(for: .milliseconds(100))
            }
            throw Failure("Independent target did not observe the exact text")
        }
        func waitForRun(_ handle: RunSupervisor.RunHandle, seconds: Int) async throws -> RunSupervisor.Outcome {
            let deadline = ContinuousClock.now.advanced(by: .seconds(seconds))
            while runtime.runSupervisor.state != .idle {
                if window?.isVisible != true || ContinuousClock.now >= deadline {
                    state.resolve(false)
                    _ = runtime.cancel(runID: handle.id)
                    _ = try await runtime.wait(for: handle)
                    throw Failure("Native operation deadline expired")
                }
                try await Task.sleep(for: .milliseconds(100))
            }
            return try await runtime.wait(for: handle)
        }
        func waitForControllerIdle(seconds: Int) async throws {
            let deadline = ContinuousClock.now.advanced(by: .seconds(seconds))
            while controller.isActive(thread: thread) || runtime.runSupervisor.state != .idle {
                if window?.isVisible != true || ContinuousClock.now >= deadline {
                    await controller.stopAndWait(using: runtime)
                    throw Failure("Real controller native approval/completion exceeded its deadline")
                }
                try await Task.sleep(for: .milliseconds(100))
            }
            // Pause's native button callback records its identity after the
            // controller's joined wait returns. Give that callback a turn.
            await Task.yield()
        }
        func cleanup(removeWorkspace: Bool) async throws {
            await controller.stopAndWait(using: runtime)
            state.resolve(false)
            try await runtime.unload()
            guard runtime.runSupervisor.state == .idle, !runtime.engine.isModelLoaded,
                  runtime.engine._generationStreamStartCountForTesting == 0,
                  try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path) == workspaceBinding else {
                throw Failure("Computer fixture cleanup did not safely join")
            }
            if removeWorkspace { try FileManager.default.removeItem(at: workspace) }
            if config.operatorCheckpointEnabled {
                // Finish the observation receipt before the caller can write
                // successful acceptance evidence; the deferred close is inert.
                closeWindow()
                guard operatorCheckpointCreated, operatorCheckpointFailure == nil else {
                    throw Failure(operatorCheckpointFailure ?? "Operator checkpoint was never created")
                }
            }
        }
    }

    @MainActor private struct NativeContent: View {
        @Bindable var state: State
        @Bindable var thread: ChatThread
        @Bindable var runtime: RuntimeCoordinator
        let requiresTarget: Bool
        var body: some View {
            let presented = state.presentedApproval
            VStack(alignment: .leading, spacing: 12) {
                Text("Native Computer Use acceptance — no model weights").font(.headline)
                Text(state.stage).fixedSize(horizontal: false, vertical: true).accessibilityIdentifier("computerAcceptance.stage")
                TaskAccessPanel(thread: thread)
                Button("Continue verification") { state.proceed = true }
                    .disabled(requiresTarget && runtime.computerUse.target(for: thread.runtimeDescriptor) == nil)
            }.padding(16).frame(width: 730, height: 720)
                .environment(runtime)
                .sheet(item: Binding(get: { presented }, set: { _ in })) { request in
                    ApprovalSheet(request: request, onResolve: { allowed, _ in state.resolve(allowed) },
                                  onPause: pauseAction(for: request))
                }
        }
        private func pauseAction(for request: ApprovalRequest) -> (@MainActor () async -> Bool)? {
            guard state.allowsControllerPause else { return nil }
            return { await state.pause(request) }
        }
    }

    private actor RestartScript {
        private(set) var passCount = 0
        func stream() throws -> AsyncThrowingStream<Generation, Error> {
            passCount += 1
            guard passCount <= 2 else { throw Failure("Unexpected additional scripted backend pass") }
            let inspect = passCount == 1
            return AsyncThrowingStream { continuation in
                if inspect {
                    continuation.yield(.toolCall(MLXLMCommon.ToolCall(function: .init(name: "computer_inspect", arguments: [:]), id: UUID().uuidString)))
                } else {
                    continuation.yield(.chunk("The explicitly selected fixture was inspected successfully."))
                }
                continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 16, generationTokenCount: 4,
                    promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                continuation.finish()
            }
        }
    }

    /// Fixed runner-owned identity, independent of the legacy optional AppKit
    /// launch date and of the product's newer app-instance identity adapter.
    private struct DiscoveryProcessIdentity: Equatable, Sendable {
        let pid: pid_t
        let seconds: UInt64
        let microseconds: UInt64
        let executablePath: String

        static func capture(_ pid: pid_t) throws -> Self {
            guard pid > 1 else { throw Failure("Invalid owned discovery PID") }
            func birth() throws -> (UInt64, UInt64) {
                var info = proc_bsdinfo()
                let size = Int32(MemoryLayout<proc_bsdinfo>.size)
                let count = withUnsafeMutablePointer(to: &info) { proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, $0, size) }
                guard count == size, info.pbi_pid == UInt32(pid), info.pbi_status != UInt32(SZOMB),
                      info.pbi_start_tvsec > 0, info.pbi_start_tvusec < 1_000_000 else {
                    throw Failure("Independent discovery kernel birth unavailable")
                }
                return (info.pbi_start_tvsec, info.pbi_start_tvusec)
            }
            let before = try birth()
            var buffer = [UInt8](repeating: 0, count: 4 * Int(PATH_MAX))
            let count = buffer.withUnsafeMutableBytes { proc_pidpath(pid, $0.baseAddress, UInt32($0.count)) }
            guard count > 0, count < buffer.count, let end = buffer.firstIndex(of: 0), end > 0, end <= count,
                  let path = String(bytes: buffer[..<end], encoding: .utf8), path.hasPrefix("/"),
                  try birth() == before else { throw Failure("Independent discovery executable identity unavailable or changed") }
            return Self(pid: pid, seconds: before.0, microseconds: before.1,
                        executablePath: URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath().path)
        }
        var report: [String: Any] {
            ["pid": Int(pid), "startSeconds": seconds, "startMicroseconds": microseconds,
             "executablePath": executablePath, "source": "independent-proc_pidinfo-and-proc_pidpath"]
        }
    }

    private struct WindowDiscoveryConfiguration: Sendable {
        let evidence: URL
        let app: URL
        let bundleIdentifier: String
        let nonce: String
        let process: DiscoveryProcessIdentity
        let windowID: CGWindowID

        @MainActor static func optional(_ config: Configuration) throws -> Self? {
            let env = ProcessInfo.processInfo.environment
            guard let flag = env["LLMINI_COMPUTER_WINDOW_DISCOVERY_DIAGNOSTIC"] else { return nil }
            guard flag == "1", env["LLMINI_TEST_HOST"] == "1",
                  let pidText = env["LLMINI_COMPUTER_FIXTURE_PID"], let pid = Int32(pidText), pid > 1,
                  let secondsText = env["LLMINI_COMPUTER_FIXTURE_START_SECONDS"], let seconds = UInt64(secondsText), seconds > 0,
                  let microsText = env["LLMINI_COMPUTER_FIXTURE_START_MICROSECONDS"], let micros = UInt64(microsText), micros < 1_000_000,
                  let executable = Bundle(url: config.app)?.executableURL?.absoluteURL else {
                throw Failure("Discovery requires the exact runner-owned PID and kernel birth")
            }
            let path = try Configuration.localURL(executable.path).path
            let receipt = try config.fixtureReceipt()
            guard (receipt["processID"] as? NSNumber)?.int32Value == pid,
                  let rawWindowID = receipt["primaryWindowID"] as? NSNumber,
                  let windowID = CGWindowID(exactly: rawWindowID.uint64Value), windowID != 0 else {
                throw Failure("Discovery runner and independent fixture receipt disagree")
            }
            let value = Self(evidence: config.evidence, app: config.app, bundleIdentifier: Configuration.bundleID, nonce: config.nonce,
                             process: .init(pid: pid, seconds: seconds, microseconds: micros, executablePath: path), windowID: windowID)
            guard value.hostSnapshot().matchesExpected else { throw Failure("Discovery fixture identity is not the exact live runner-owned process") }
            return value
        }

        func hostSnapshot() -> (report: [String: Any], matchesExpected: Bool, permissions: ComputerPermissionState) {
            let capturedAt = Date().timeIntervalSince1970
            let kernel = try? DiscoveryProcessIdentity.capture(process.pid)
            let running = NSRunningApplication(processIdentifier: process.pid)
            let bundlePath = running?.bundleURL?.absoluteURL.standardizedFileURL.resolvingSymlinksInPath().path
            let executablePath = running?.executableURL?.absoluteURL.standardizedFileURL.resolvingSymlinksInPath().path
            let uniqueInstance = NSRunningApplication.runningApplications(withBundleIdentifier: bundleIdentifier)
                .filter { !$0.isTerminated }.map(\.processIdentifier) == [process.pid]
            let receiptMatches = receiptMatchesExpected()
            let permissions = ComputerPermissionState(screenCapture: CGPreflightScreenCaptureAccess(), accessibility: AXIsProcessTrusted())
            let matches = kernel == process && receiptMatches && uniqueInstance && running?.isTerminated == false
                && running?.bundleIdentifier == bundleIdentifier && bundlePath == app.path && executablePath == process.executablePath
            // A recycled PID must not make another application's path or
            // metadata part of this own-fixture-only diagnostic receipt.
            let metadataIsOwned = kernel == process && running?.bundleIdentifier == bundleIdentifier
                && bundlePath == app.path && executablePath == process.executablePath
            return (["timestamp": capturedAt, "kernel": metadataIsOwned ? Self.value(kernel?.report) : NSNull(),
                     "NSRAExists": running != nil, "NSRABundleIdentifier": metadataIsOwned ? Self.value(running?.bundleIdentifier) : NSNull(),
                     "NSRABundlePath": metadataIsOwned ? Self.value(bundlePath) : NSNull(),
                     "NSRAExecutablePath": metadataIsOwned ? Self.value(executablePath) : NSNull(),
                     "NSRAIsTerminated": metadataIsOwned ? Self.value(running?.isTerminated) : NSNull(),
                     "NSRALaunchDateSeconds": metadataIsOwned ? Self.value(running?.launchDate?.timeIntervalSince1970) : NSNull(),
                     "metadataWithheldAfterIdentityMismatch": !metadataIsOwned,
                     "uniqueFixtureInstance": uniqueInstance, "fixtureReceiptMatches": receiptMatches,
                     "matchesRunnerIdentity": matches, "screenCapture": permissions.screenCapture,
                     "accessibility": permissions.accessibility], matches, permissions)
        }

        private func receiptMatchesExpected() -> Bool {
            guard let bytes = try? BoundedFileReader.read(at: evidence.appendingPathComponent("fixture-\(nonce).json"), maximumBytes: 1_048_576),
                  !bytes.isTruncated, let value = (try? JSONSerialization.jsonObject(with: bytes.data)) as? [String: Any] else { return false }
            return value["nonce"] as? String == nonce && value["bundleIdentifier"] as? String == bundleIdentifier
                && (value["processID"] as? NSNumber)?.int32Value == process.pid
                && (value["primaryWindowID"] as? NSNumber)?.uint64Value == UInt64(windowID)
                && value["processBirthSource"] as? String == "proc_pidinfo-PROC_PIDTBSDINFO"
                && (value["processStartSeconds"] as? NSNumber)?.uint64Value == process.seconds
                && (value["processStartMicroseconds"] as? NSNumber)?.uint64Value == process.microseconds
        }

        func rows(_ windows: [SCWindow]) -> [[String: Any]] {
            windows.prefix(ComputerUsePolicy.maxWindowCandidates).compactMap { window in
                guard let owner = window.owningApplication, owner.processID == process.pid,
                      owner.bundleIdentifier == bundleIdentifier,
                      (try? DiscoveryProcessIdentity.capture(process.pid)) == process else { return nil }
                // Mirrors the private production SC mapping, including its
                // real foreign-process launchDate lookup. Policy itself is
                // invoked below; no synthetic date or admission is substituted.
                let identity = ComputerWindowIdentity(processID: owner.processID,
                    bundleIdentifier: ComputerUsePolicy.boundedString(owner.bundleIdentifier),
                    applicationName: ComputerUsePolicy.boundedString(owner.applicationName),
                    launchDate: NSRunningApplication(processIdentifier: owner.processID)?.launchDate,
                    windowID: window.windowID, windowTitle: ComputerUsePolicy.boundedString(window.title ?? ""),
                    frame: window.frame, isOnScreen: window.isOnScreen,
                    processIdentity: ComputerAppProcessIdentity.live(
                        bundleIdentifier: owner.bundleIdentifier, processID: owner.processID))
                let result = row(identity)
                guard (try? DiscoveryProcessIdentity.capture(process.pid)) == process else { return nil }
                return result
            }
        }

        func row(_ identity: ComputerWindowIdentity) -> [String: Any] {
            let frame = identity.frame
            let title = ComputerUsePolicy.boundedString(identity.windowTitle)
            let finite = frame.origin.x.isFinite && frame.origin.y.isFinite && frame.width.isFinite
                && frame.height.isFinite && (frame.width * frame.height).isFinite
            let predicates: [String: Bool] = [
                "positivePID": identity.processID > 0,
                "differentHostPID": identity.processID != ProcessInfo.processInfo.processIdentifier,
                "nonzeroWindowID": identity.windowID != 0, "nonemptyBundleID": !identity.bundleIdentifier.isEmpty,
                "processAuthorityValid": ComputerUsePolicy.hasValidProcessAuthority(identity), "finiteGeometry": finite,
                "minimumWidth": frame.width >= 64, "minimumHeight": frame.height >= 64,
                "onScreen": identity.isOnScreen, "differentHostBundle": identity.bundleIdentifier != Bundle.main.bundleIdentifier,
                "notProtectedBundle": !ComputerUsePolicy.protectedBundleIdentifiers.contains(identity.bundleIdentifier)]
            return ["processID": Int(identity.processID), "windowID": Int(identity.windowID),
                    "bundleIdentifier": identity.bundleIdentifier, "onScreen": identity.isOnScreen,
                    "frame": Self.geometry(frame), "launchDateSeconds": Self.value(identity.launchDate?.timeIntervalSince1970),
                    "kernelIdentity": Self.value(identity.processIdentity.map {
                        ["processID": Int($0.processID), "startSeconds": $0.startSeconds,
                         "startMicroseconds": $0.startMicroseconds, "executablePath": $0.executablePath] as [String: Any]
                    }),
                    "boundedTitleSHA256": SHA256.hash(data: Data(title.utf8)).map { String(format: "%02x", $0) }.joined(),
                    "boundedTitleBytes": title.utf8.count, "titleContainsNonce": title.contains(nonce),
                    "titleIsExactPrimary": title == "LLMmini Computer Use Fixture \(nonce)",
                    "policyPredicates": predicates, "actualPolicyPermits": ComputerUsePolicy.permitsTarget(identity),
                    "isExactFixtureWindowID": identity.windowID == windowID]
        }

        func coreGraphicsRows() -> [[String: Any]]? {
            guard let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] else { return nil }
            // Filter by the verified owned PID before reading any title or
            // geometry. Never persist other applications' window metadata.
            guard (try? DiscoveryProcessIdentity.capture(process.pid)) == process else { return nil }
            let rows = Array(windows.lazy.filter { ($0[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value == process.pid }
                .prefix(ComputerUsePolicy.maxWindowCandidates)).map { item in
                    var row: [String: Any] = ["processID": Int(process.pid),
                        "windowID": Self.value(item[kCGWindowNumber as String]),
                        "onScreen": Self.value(item[kCGWindowIsOnscreen as String])]
                    if let bounds = item[kCGWindowBounds as String] as? [String: Any],
                       let frame = CGRect(dictionaryRepresentation: bounds as CFDictionary) { row["frame"] = Self.geometry(frame) }
                    return row
                }
            guard (try? DiscoveryProcessIdentity.capture(process.pid)) == process else { return nil }
            return rows
        }

        private static func geometry(_ frame: CGRect) -> [String: Any] {
            ["x": number(frame.origin.x), "y": number(frame.origin.y), "width": number(frame.width), "height": number(frame.height)]
        }
        private static func number(_ value: CGFloat) -> Any { value.isFinite ? (Double(value) as Any) : NSNull() }
        private static func value(_ value: Any?) -> Any { value ?? NSNull() }
    }

    /// Observes invocation counts while forwarding exactly once to the real
    /// native clients. These are not fake window or accessibility providers.
    private actor ObservedWindows: ComputerWindowProviding {
        private let base = ScreenCaptureComputerClient()
        private let discovery: WindowDiscoveryConfiguration?
        private(set) var captureCount = 0
        private(set) var availableWindowCallCount = 0
        private(set) var discoveryReceiptCount = 0
        init(discovery: WindowDiscoveryConfiguration? = nil) { self.discovery = discovery }
        func availableWindows() async throws -> [ComputerWindowIdentity] {
            availableWindowCallCount += 1
            // One bounded sample per test harness; subsequent UI refreshes keep
            // the unchanged provider path and cannot grow diagnostic output.
            guard let discovery, availableWindowCallCount == 1 else { return try await base.availableWindows() }
            var report: [String: Any] = ["case": "owned-window-discovery-detail", "nativeAcceptanceClaimed": false,
                "hostPID": ProcessInfo.processInfo.processIdentifier,
                "fixturePID": Int(discovery.process.pid), "fixtureNonce": discovery.nonce,
                "fixtureWindowID": Int(discovery.windowID), "queriesAreAtomic": false]
            let before = discovery.hostSnapshot()
            report["before"] = before.report
            var rawOwnIDs: [CGWindowID] = []
            var rawSucceeded = false
            if before.matchesExpected, before.permissions.isReady {
                report["rawQueryStartedAt"] = Date().timeIntervalSince1970
                do {
                    let content = try await SCShareableContent.excludingDesktopWindows(true, onScreenWindowsOnly: true)
                    let own = content.windows.filter { $0.owningApplication?.processID == discovery.process.pid
                        && $0.owningApplication?.bundleIdentifier == discovery.bundleIdentifier }
                    rawOwnIDs = own.map(\.windowID)
                    report["rawOwnWindows"] = discovery.rows(own)
                    report["rawOwnRowsTruncated"] = own.count > ComputerUsePolicy.maxWindowCandidates
                    rawSucceeded = true
                } catch { report["rawQueryError"] = Self.errorCode(error) }
                report["rawQueryFinishedAt"] = Date().timeIntervalSince1970
            } else { report["rawQuerySkipped"] = "owned-identity-or-existing-permissions-unavailable" }
            // Call the original provider exactly once regardless of whether
            // the extra diagnostic query succeeded, and preserve its result.
            report["baseQueryStartedAt"] = Date().timeIntervalSince1970
            let result: Result<[ComputerWindowIdentity], Error>
            do { result = .success(try await base.availableWindows()) }
            catch { result = .failure(error) }
            report["baseQueryFinishedAt"] = Date().timeIntervalSince1970
            report["baseProviderCalls"] = 1
            switch result {
            case .success(let windows):
                let own = windows.filter { $0.processID == discovery.process.pid && $0.bundleIdentifier == discovery.bundleIdentifier }
                report["baseOwnWindows"] = own.map { discovery.row($0) }
                report["baseHasExactFixtureWindow"] = own.contains { $0.windowID == discovery.windowID }
            case .failure(let error): report["baseQueryError"] = Self.errorCode(error)
            }
            let afterBase = discovery.hostSnapshot()
            report["afterBase"] = afterBase.report
            // Enumeration alternatives are relevant only if the exact owned
            // fixture window was absent. No image or AX APIs are used here.
            if rawSucceeded, !rawOwnIDs.contains(discovery.windowID), before.matchesExpected,
               afterBase.matchesExpected, before.permissions == afterBase.permissions, afterBase.permissions.isReady {
                report["fallbackCGStartedAt"] = Date().timeIntervalSince1970
                if let rows = discovery.coreGraphicsRows() { report["fallbackCGOwnWindows"] = rows }
                else { report["fallbackCGUnavailable"] = true }
                report["fallbackCGFinishedAt"] = Date().timeIntervalSince1970
                report["fallbackSCStartedAt"] = Date().timeIntervalSince1970
                do {
                    let all = try await SCShareableContent.current
                    let own = all.windows.filter { $0.owningApplication?.processID == discovery.process.pid
                        && $0.owningApplication?.bundleIdentifier == discovery.bundleIdentifier }
                    report["fallbackSCCurrentOwnWindows"] = discovery.rows(own)
                    report["fallbackSCOwnRowsTruncated"] = own.count > ComputerUsePolicy.maxWindowCandidates
                } catch { report["fallbackSCError"] = Self.errorCode(error) }
                report["fallbackSCFinishedAt"] = Date().timeIntervalSince1970
            }
            let final = discovery.hostSnapshot()
            report["afterAllQueries"] = final.report
            report["stableExpectedIdentity"] = before.matchesExpected && afterBase.matchesExpected && final.matchesExpected
            report["stableReadyPermissions"] = before.permissions.isReady
                && before.permissions == afterBase.permissions && before.permissions == final.permissions
            report["rawHasExactFixtureWindow"] = rawSucceeded ? (rawOwnIDs.contains(discovery.windowID) as Any) : NSNull()
            do {
                let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
                guard data.count <= 512 * 1024 else { throw Failure("Bounded discovery receipt exceeded its limit") }
                let url = discovery.evidence.appendingPathComponent("computer-window-discovery-\(UUID().uuidString).json")
                try data.write(to: url, options: .withoutOverwriting)
                discoveryReceiptCount += 1
                print("[ComputerAcceptance] DISCOVERY RECEIPT: \(url.path)")
            } catch {
                // Preserve provider behavior. The diagnostic entry point also
                // requires one saved receipt and fails if writing was refused.
                print("[ComputerAcceptance] DISCOVERY RECEIPT FAILED")
            }
            return try result.get()
        }
        private static func errorCode(_ error: Error) -> [String: Any] {
            ["type": String(reflecting: type(of: error)), "code": (error as NSError).code]
        }
        func validate(_ target: ComputerWindowIdentity) async throws { try await base.validate(target) }
        func capture(_ target: ComputerWindowIdentity) async throws -> ComputerPreview {
            captureCount += 1
            return try await base.capture(target)
        }
    }

    private actor ObservedAccessibility: ComputerAccessibilityProviding {
        private let base = SystemComputerAccessibilityClient()
        private(set) var inspectionCount = 0
        private(set) var actionCount = 0
        func inspect(_ target: ComputerWindowIdentity) async throws -> ComputerAXSnapshot {
            inspectionCount += 1
            return try await base.inspect(target)
        }
        func describe(snapshotID: String, elementID: String, target: ComputerWindowIdentity) async throws -> ComputerElementDescription {
            try await base.describe(snapshotID: snapshotID, elementID: elementID, target: target)
        }
        func perform(_ action: ComputerAXAction, snapshotID: String, elementID: String, target: ComputerWindowIdentity) async throws {
            actionCount += 1
            try await base.perform(action, snapshotID: snapshotID, elementID: elementID, target: target)
        }
        func setText(_ text: String, snapshotID: String, elementID: String, target: ComputerWindowIdentity) async throws {
            actionCount += 1
            try await base.setText(text, snapshotID: snapshotID, elementID: elementID, target: target)
        }
        func clear() async { await base.clear() }
    }

    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }
}
