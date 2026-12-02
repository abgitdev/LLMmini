import AppKit
import Darwin
import Foundation
import SwiftUI

// LaunchServices gives the GUI its own responsibility identity. The returned
// application, rather than a bundle-name lookup, owns exactly this new instance.
@MainActor func launch(_ url: URL, arguments: [String]) async throws -> NSRunningApplication {
    let configuration = NSWorkspace.OpenConfiguration()
    configuration.createsNewApplicationInstance = true
    configuration.allowsRunningApplicationSubstitution = false
    configuration.promptsUserIfNeeded = false
    configuration.addsToRecentItems = false
    configuration.arguments = arguments
    // Keep the caller's home/temp routing (also used by isolated app installs),
    // rather than silently switching to LaunchServices' login environment.
    let environment = ProcessInfo.processInfo.environment
    var launchEnvironment = environment.filter {
        ["HOME", "CFFIXED_USER_HOME", "TMPDIR"].contains($0.key)
    }
    #if DEBUG
    // Full-bundle acceptance must reopen the isolated dev host without ever
    // constructing owner services. This explicit test route is absent Release.
    if environment["LLMINI_PROCESS_UPDATE_FULL_PROOF"] == "1" {
        guard environment["LLMINI_TEST_HOST"] == "1", environment["LLMINI_TEST_PREF_ISOLATION"] == "1",
              ProcessLifecycleProofGate.permits(bundleIdentifier: Bundle(url: url)?.bundleIdentifier, environment: environment),
              let root = environment["LLMINI_PROCESS_LIFECYCLE_DIRECTORY"],
              let profile = environment["LLMINI_TEST_FS_SANDBOX_PROFILE"] else { throw AppUpdateFailure.invalidRecord }
        let rootURL = URL(fileURLWithPath: root, isDirectory: true), profileURL = URL(fileURLWithPath: profile)
        let home = rootURL.appendingPathComponent("home", isDirectory: true)
        guard rootURL.path == root, rootURL.standardizedFileURL.path == root,
              url.standardizedFileURL.path == rootURL.appendingPathComponent("Installed.app").path,
              profileURL.path == profile, profileURL.standardizedFileURL.path == profile,
              profileURL == rootURL.deletingLastPathComponent().appendingPathComponent("host.sb"),
              environment["HOME"] == home.path, environment["CFFIXED_USER_HOME"] == home.path,
              environment["TMPDIR"] == home.appendingPathComponent("tmp").path + "/",
              (try? AppUpdateDirectory(rootURL)) != nil,
              (try? AppUpdateDirectory(rootURL.deletingLastPathComponent()).read("host.sb", maximum: AppUpdateLimits.record))?.isEmpty == false
        else { throw AppUpdateFailure.invalidRecord }
        launchEnvironment["LLMINI_TEST_HOST"] = "1"
        launchEnvironment["LLMINI_TEST_PREF_ISOLATION"] = "1"
        launchEnvironment["LLMINI_TEST_FS_SANDBOX_PROFILE"] = profile
        launchEnvironment[ProcessLifecycleProofGate.optInKey] = "1"
        launchEnvironment["LLMINI_PROCESS_UPDATE_FULL_PROOF"] = "1"
        launchEnvironment["LLMINI_PROCESS_LIFECYCLE_PROOF"] = "update-relaunched"
        launchEnvironment["LLMINI_PROCESS_LIFECYCLE_DIRECTORY"] = root
    }
    #endif
    configuration.environment = launchEnvironment
    return try await NSWorkspace.shared.openApplication(at: url, configuration: configuration)
}

func install() async throws {
    guard CommandLine.arguments.count == 3, CommandLine.arguments[1] == "--transaction" else { throw AppUpdateFailure.invalidRecord }
    let stage = try AppUpdateDirectory(URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true))
    let transaction = try AppUpdateTransaction(stage: stage)
    guard transaction.record.phase == .armed, transaction.record.parent.pid == getppid(), transaction.record.parent.matches else { throw AppUpdateFailure.parentAlive }
    guard let own = AppUpdateProcessIdentity.read(getpid()) else { throw AppUpdateFailure.launch }
    try stage.write(try JSONEncoder().encode(own), name: "ready.json")
    let deadline = ContinuousClock.now + .seconds(20)
    while transaction.record.parent.alive {
        guard ContinuousClock.now < deadline else { throw AppUpdateFailure.parentAlive }
        try await Task.sleep(for: .milliseconds(100))
    }
    // A fresh app may recover an interrupted preparation after parent death.
    // Hold the same directory lock before any swap, and revalidate the pinned
    // path if recovery won that race. A removed stage can never install itself.
    guard flock(stage.fd, LOCK_EX | LOCK_NB) == 0 else { throw AppUpdateFailure.busy }
    try stage.verify()
    var launched: NSRunningApplication?
    var launchedIdentity: AppUpdateProcessIdentity?
    do {
        try transaction.swap(); try transaction.validateInstalled()
        let app = try AppUpdateDirectory(transaction.installedURL)
        let metadata = try AppUpdateCodeIdentity.metadata(app)
        try transaction.save(.launching)
        let process = try await launch(transaction.installedURL,
            arguments: ["--update-ack", stage.url.path, "--update-nonce", transaction.record.nonce.uuidString])
        launched = process // Ownership precedes every fallible observation/save.
        guard process.bundleURL?.standardizedFileURL == transaction.installedURL,
              process.bundleIdentifier == transaction.record.bundleIdentifier,
              process.executableURL?.standardizedFileURL == transaction.installedURL.appendingPathComponent("Contents/MacOS").appendingPathComponent(metadata.executable) else { throw AppUpdateFailure.launch }
        guard let identity = AppUpdateProcessIdentity.read(process.processIdentifier) else { throw AppUpdateFailure.launch }
        launchedIdentity = identity
        try transaction.save(.launching, launched: identity)
        let deadline = ContinuousClock.now + .seconds(30)
        while !process.isTerminated, identity.alive, ContinuousClock.now < deadline {
            if let bytes = try? stage.read("ack.json", maximum: AppUpdateLimits.record),
               let acknowledgement = try? JSONDecoder().decode(AppUpdateAcknowledgement.self, from: bytes),
               acknowledgement.nonce == transaction.record.nonce,
               acknowledgement.process == identity, acknowledgement.build == transaction.record.newBuild {
                try transaction.acceptAcknowledgement(acknowledgement)
                try? AppUpdateRecovery.prune(after: transaction)
                return // A successfully launched app outlives this short helper.
            }
            try await Task.sleep(for: .milliseconds(100))
        }
        throw AppUpdateFailure.acknowledgement
    } catch {
        if transaction.record.phase == .acknowledged {
            try? AppUpdateRecovery.prune(after: transaction)
            return
        }
        if let launched {
            // The returned application still owns the launch if recording its birth failed.
            if let identity = launchedIdentity { if identity.matches { _ = launched.terminate() } }
            else { _ = launched.terminate() }
            let deadline = ContinuousClock.now + .seconds(3)
            while launchedIdentity?.alive ?? !launched.isTerminated, ContinuousClock.now < deadline { try? await Task.sleep(for: .milliseconds(50)) }
            if launchedIdentity?.alive ?? !launched.isTerminated {
                if let identity = launchedIdentity { if identity.matches { _ = launched.forceTerminate() } }
                else { _ = launched.forceTerminate() }
            }
            let join = ContinuousClock.now + .seconds(3)
            while launchedIdentity?.alive ?? !launched.isTerminated, ContinuousClock.now < join { try? await Task.sleep(for: .milliseconds(50)) }
            guard !(launchedIdentity?.alive ?? !launched.isTerminated) else { throw AppUpdateFailure.busy }
        }
        try transaction.rollback()
        try transaction.validateRestored()
        _ = try await launch(transaction.installedURL, arguments: [])
        throw error
    }
}

/// After the app has quit: remove what the plan names, then say what happened.
/// Every outcome, a refused or unreadable plan included, ends in a notice.
@MainActor func uninstall(_ ending: UninstallNoticeEnding) async -> Never {
    var dependencies = UninstallHelperRun.Dependencies()
    let own = getpid()
    // LaunchServices keeps the exited app listed while this helper, which it
    // started, runs: processes are told apart by pid, not by identifier.
    dependencies.remover.runningBundleIDs = { plan in
        UninstallHandoff.otherBundleIDs(NSWorkspace.shared.runningApplications.filter { !$0.isTerminated }
            .map { ($0.processIdentifier, $0.bundleIdentifier) },
            excluding: Set([own] + [plan.app, plan.reaper].compactMap { $0?.pid }))
    }
    dependencies.ran = { ending.ran($0) }
    ending.remover = dependencies.remover
    let model = await UninstallHelperRun.perform(arguments: CommandLine.arguments, dependencies: dependencies)
    if ending.workEnded(code: model.rows.isEmpty && model.primary != nil ? 0 : 4) {
        let kept = model.rows.map { URL(fileURLWithPath: $0.path) }.filter { FileManager.default.fileExists(atPath: $0.path) }
        let panel = UninstallNoticeView.panel(UninstallNoticeView(model: model, primary: {
            if model.opensPrivacy, let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy") {
                NSWorkspace.shared.open(url)
            } else if !kept.isEmpty {
                NSWorkspace.shared.activateFileViewerSelecting(kept)
            }
        }, done: { ending.end() }))
        panel.center()
        // On screen whether or not macOS lets the helper become the active app.
        panel.orderFrontRegardless()
        NSApp.activate()
        panel.makeKey()
    }
    // The notice waits for the user; Done ends the helper.
    while true { try? await Task.sleep(for: .seconds(3_600)) }
}

if CommandLine.arguments.count > 1, CommandLine.arguments[1] == "--uninstall" {
    // Set before the run loop starts: a Quit that arrives first finds it.
    let ending = UninstallNoticeEnding()
    NSApplication.shared.delegate = ending
    // No Dock tile and no menu: the notice is the helper's only handle.
    NSApplication.shared.setActivationPolicy(.accessory)
    Task { @MainActor in await uninstall(ending) }
    NSApplication.shared.run()
} else {
    Task {
        do { try await install(); exit(0) }
        catch { exit(1) }
    }
    RunLoop.main.run()
}
