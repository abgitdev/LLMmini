import AppKit
import Darwin
import Foundation
import Observation
import SwiftUI

@MainActor
final class AppUpdateInstaller {
    private let configuration: AppUpdateConfiguration
    private let network: AppUpdateNetwork
    private let prepare: @MainActor () async throws -> AppUpdateWorkLease
    private let terminate: @MainActor () -> Void
    private let runningRequirement: @Sendable () throws -> AppUpdateCodeRequirement
    private var helper: Process?
    private var inFlight = false
    var prepared: (@MainActor () -> Void)?
    var handoffFailed: (@MainActor () -> Void)?
    init(configuration: AppUpdateConfiguration, network: AppUpdateNetwork = .init(),
         prepare: @escaping @MainActor () async throws -> AppUpdateWorkLease,
         runningRequirement: @escaping @Sendable () throws -> AppUpdateCodeRequirement = AppUpdateCodeIdentity.runningRequirement,
         // Through the quit request path: an update is often started from
         // Settings, and AppKit ignores `terminate` while that sheet is open.
         // When that path has to give the quit up, it cancels the hand-off
         // and tells the user that the update was not installed.
         terminate: @escaping @MainActor () -> Void = { _ = ApplicationDelegate.current?.requestQuit(.app) }) {
        self.configuration = configuration; self.network = network; self.prepare = prepare; self.terminate = terminate
        self.runningRequirement = runningRequirement
    }
    func install(_ release: AppUpdateRelease) async throws {
        guard helper == nil, !inFlight, let key = configuration.publicKey, key.count == 32 else { throw AppUpdateFailure.signature }
        inFlight = true; defer { inFlight = false }
        let capture = Task.detached(priority: .utility) { [runningRequirement] in try runningRequirement() }
        let requirement = try await withTaskCancellationHandler { try await capture.value } onCancel: { capture.cancel() }
        try Task.checkCancellation()
        let current = try AppUpdateDirectory(configuration.bundleURL)
        let running = AppUpdateCodeIdentity.Metadata(build: configuration.build, identifier: configuration.bundleIdentifier, executable: "LLMmini")
        let initialValidation = Task.detached(priority: .utility) {
            guard try AppUpdateCodeIdentity.metadata(current) == running else { throw AppUpdateFailure.build }
            try AppUpdateCodeIdentity.validate(current, requirement: requirement)
        }
        try await withTaskCancellationHandler { try await initialValidation.value } onCancel: { initialValidation.cancel() }
        try Task.checkCancellation()
        let parent = try AppUpdateDirectory(configuration.bundleURL.deletingLastPathComponent())
        let lease = try await prepare()
        prepared?()
        var handedOff = false
        defer { if !handedOff { lease.release() } }
        try AppOwnedInstallationDirectory.recover(in: parent, kind: "app-update", eligible: {
            let prefix = ".LLMmini-update-"
            return $0.hasPrefix(prefix) && UUID(uuidString: String($0.dropFirst(prefix.count))) != nil
        }, mayDiscard: { stage in
            let info: stat
            do {
                guard let found = try stage.info(AppUpdateRecord.filename) else { return true }
                info = found
            } catch { return false }
            guard info.st_mode & S_IFMT == S_IFREG, let record = try? AppUpdateRecord.read(in: stage),
                  record.phase == .armed, !record.parent.alive else { return false }
            if let bytes = try? stage.read("ready.json", maximum: AppUpdateLimits.record) {
                guard let helper = try? JSONDecoder().decode(AppUpdateProcessIdentity.self, from: bytes), !helper.alive else { return false }
            } else if (try? stage.info("ready.json")) != nil { return false }
            return true
        })
        let owned = try AppOwnedInstallationDirectory(parent: parent, name: ".LLMmini-update-" + UUID().uuidString, kind: "app-update")
        let stage = owned.directory
        defer { if !handedOff { try? owned.discard() } }
        let archive = try stage.createFile("update.zip")
        defer { close(archive) }
        let response = try await network.fetch(release.archiveURL, policy: configuration.policy, purpose: .asset, maximum: release.size, fileDescriptor: archive)
        guard response.count == release.size else { throw AppUpdateFailure.size }
        let signatureResponse = try await network.fetch(release.signatureURL, policy: configuration.policy, purpose: .asset, maximum: 1_024)
        guard let encoded = String(data: signatureResponse.data, encoding: .utf8),
              let signature = Data(base64Encoded: encoded.trimmingCharacters(in: .whitespacesAndNewlines)), signature.count == 64 else { throw AppUpdateFailure.signature }
        let extraction = Task.detached(priority: .utility) {
            let bytes = try AppUpdateArchive.snapshot(archive, expectedBytes: release.size)
            let candidate = try AppUpdateArchive.extractVerified(bytes, signature: signature, publicKey: key, into: stage)
            let replacementRequirement = try AppUpdateCodeIdentity.approveReplacement(candidate, requirement: requirement)
            try AppUpdateCodeIdentity.verifyNewer(candidate, current: current, expected: release.build, running: running)
            return (candidate, replacementRequirement)
        }
        let (candidate, replacementRequirement) = try await withTaskCancellationHandler { try await extraction.value } onCancel: { extraction.cancel() }
        try Task.checkCancellation()
        try current.verify(); try stage.verify(); try candidate.verify(); try parent.verify()
        guard let identity = AppUpdateProcessIdentity.read(getpid()) else { throw AppUpdateFailure.invalidRecord }
        let record = AppUpdateRecord(nonce: UUID(), parent: identity, parentDirectory: parent.identity, stageDirectory: stage.identity,
            appName: configuration.bundleURL.lastPathComponent, oldApp: current.identity, newApp: candidate.identity,
            requirement: requirement, runningBuild: running.build, bundleIdentifier: running.identifier, newBuild: release.build,
            replacementRequirement: requirement.adHoc == nil ? nil : replacementRequirement)
        try stage.write(try record.encoded(), name: AppUpdateRecord.filename)
        let finalValidation = Task.detached(priority: .utility) { try AppUpdateCodeIdentity.validate(current, requirement: requirement) }
        try await withTaskCancellationHandler { try await finalValidation.value } onCancel: { finalValidation.cancel() }
        try Task.checkCancellation(); try current.verify()
        guard let delegate = ApplicationDelegate.current else { throw AppUpdateFailure.launch }
        helper = try Self.stageHandoff(delegate: delegate, current: current, stage: stage, owned: owned,
            helperURL: configuration.bundleURL.appendingPathComponent("Contents/MacOS/LLMiniUpdateHelper"), lease: lease,
            failed: { [self] in helper = nil; handoffFailed?() })
        handedOff = true
        terminate()
    }

    /// Registers preparation only. The intentional child starts in the app
    /// delegate's final callback, after Quit approval and the coalition sweep.
    static func stageHandoff(delegate: ApplicationDelegate, current: AppUpdateDirectory,
        stage: AppUpdateDirectory, owned: AppOwnedInstallationDirectory, helperURL: URL,
        lease: AppUpdateWorkLease, failed: @escaping @MainActor () -> Void) throws -> Process {
        let process = Process()
        process.executableURL = helperURL
        process.arguments = ["--transaction", stage.url.path]
        process.standardInput = FileHandle.nullDevice; process.standardOutput = FileHandle.nullDevice; process.standardError = FileHandle.nullDevice
        try delegate.requestTerminationHandoff(launch: {
            let exit = FoundationProcessExit()
            process.terminationHandler = { _ in exit.signal() }
            do {
                try current.verify(); try stage.verify(); try process.run()
                let deadline = ProcessInfo.processInfo.systemUptime + 3
                var ready = false
                while process.isRunning, ProcessInfo.processInfo.systemUptime < deadline {
                    if let bytes = try? stage.read("ready.json", maximum: AppUpdateLimits.record),
                       let child = try? JSONDecoder().decode(AppUpdateProcessIdentity.self, from: bytes),
                       child.pid == process.processIdentifier, child.alive { ready = true; break }
                    Thread.sleep(forTimeInterval: 0.025)
                }
                guard ready else { throw AppUpdateFailure.launch }
                try owned.commit()
            } catch {
                if process.isRunning, let identity = AppUpdateProcessIdentity.read(process.processIdentifier), identity.matches {
                    _ = kill(identity.pid, SIGKILL)
                    _ = exit.wait(seconds: 1)
                }
                try? owned.discard()
                lease.release(); failed()
            }
        }, cancelled: {
            try? owned.discard()
            lease.release(); failed()
        })
        return process
    }

}

/// Production calls only from mounted ContentView with a usable visible main
/// window. Explicit DEBUG acceptance mounts the isolated native scene first;
/// neither process startup nor a test-host label acknowledges an update.
@MainActor
enum AppUpdateLaunchAcknowledgement {
    static func writeIfRequested(bundle: Bundle = .main, arguments: [String] = CommandLine.arguments) async -> Bool {
        guard arguments.count >= 5, let index = arguments.firstIndex(of: "--update-ack"), index + 1 < arguments.count,
              let nonceIndex = arguments.firstIndex(of: "--update-nonce"), nonceIndex + 1 < arguments.count,
              let nonce = UUID(uuidString: arguments[nonceIndex + 1]), let own = AppUpdateProcessIdentity.read(getpid()),
              let build = bundle.object(forInfoDictionaryKey: "CFBundleVersion") as? String,
              let identifier = bundle.bundleIdentifier else { return false }
        let stageURL = URL(fileURLWithPath: arguments[index + 1], isDirectory: true)
        guard let stage = try? AppUpdateDirectory(stageURL),
              let helperBytes = try? stage.read("ready.json", maximum: AppUpdateLimits.record),
              let helper = try? JSONDecoder().decode(AppUpdateProcessIdentity.self, from: helperBytes) else { return false }
        var observedHelperExit = false
        var validated = false
        repeat {
            do {
                let stage = try AppUpdateDirectory(stageURL)
                let transaction = try AppUpdateTransaction(stage: stage)
                let record = transaction.record
                guard record.nonce == nonce, record.newBuild == build, record.bundleIdentifier == identifier,
                      transaction.installedURL.path == bundle.bundleURL.path else { return false }
                guard record.phase == .launching || record.phase == .acknowledged else { return false }
                if record.launched == own {
                    if !validated {
                        let validation = Task.detached(priority: .utility) {
                            try AppUpdateTransaction(stage: stage).validateInstalled()
                        }
                        try await withTaskCancellationHandler { try await validation.value } onCancel: { validation.cancel() }
                        try Task.checkCancellation(); validated = true
                    }
                    if record.phase == .acknowledged { return true }
                    let acknowledgement = AppUpdateAcknowledgement(nonce: nonce, process: own, build: build)
                    let bytes = try JSONEncoder().encode(acknowledgement)
                    if try stage.info("ack.json") == nil { try stage.write(bytes, name: "ack.json") }
                    else {
                        let existing = try JSONDecoder().decode(AppUpdateAcknowledgement.self, from: stage.read("ack.json", maximum: AppUpdateLimits.record))
                        guard existing == acknowledgement else { return false }
                    }
                }
            } catch {
                // The helper atomically replaces this journal during its own
                // launch handshake. Retry bounded reads; never release admission
                // on an unreadable, mismatched or unacknowledged transaction.
            }
            do { try await Task.sleep(for: .milliseconds(50)) } catch { return false }
            if !helper.alive {
                // Read once more after proven helper exit: a successful commit
                // may have been published during our preceding read/validation.
                if observedHelperExit { return false }
                observedHelperExit = true
            }
        } while !Task.isCancelled
        return false
    }
}

@Observable @MainActor
final class AppUpdateStartupGate {
    private(set) var pending = true
    @ObservationIgnored private let lease: AppUpdateWorkLease
    @ObservationIgnored private let usable: @MainActor () -> Bool
    @ObservationIgnored private let acknowledge: @MainActor () async -> Bool
    @ObservationIgnored private var task: Task<Void, Never>?
    init(lease: AppUpdateWorkLease, usable: @escaping @MainActor () -> Bool,
         acknowledge: @escaping @MainActor () async -> Bool = { await AppUpdateLaunchAcknowledgement.writeIfRequested() }) {
        self.lease = lease; self.usable = usable; self.acknowledge = acknowledge
    }
    deinit { task?.cancel() }
    func windowReady() {
        guard pending, task == nil, usable() else { return }
        task = Task { @MainActor [self] in
            if await acknowledge(), usable() { lease.release(); pending = false }
        }
    }
}

private struct AppUpdateStartupGateKey: EnvironmentKey { static let defaultValue: AppUpdateStartupGate? = nil }
extension EnvironmentValues {
    var appUpdateStartupGate: AppUpdateStartupGate? {
        get { self[AppUpdateStartupGateKey.self] }
        set { self[AppUpdateStartupGateKey.self] = newValue }
    }
}
