import AppKit
import CoreServices
import Darwin
import Foundation
import Observation
import Security

struct ComputerAppChoice: Identifiable, Equatable, Sendable {
    var id: String { bundleIdentifier }
    let bundleIdentifier: String
    let applicationName: String
}

/// An explicit application grant for one chat. It is independent of the model
/// and folder, survives ordinary turns, and is never persisted to disk.
struct ComputerAppAccess: Equatable, Sendable {
    let bundleIdentifier: String
    let applicationName: String
    let revision: UUID
    let observationMode: ComputerAppObservationMode
    /// Where the application was when it was allowed. A run of this chat that
    /// finds it closed opens it there first; the model never names a location.
    let applicationURL: URL?

    init(bundleIdentifier: String, applicationName: String, revision: UUID,
         observationMode: ComputerAppObservationMode = .accessibleText, applicationURL: URL? = nil) {
        self.bundleIdentifier = bundleIdentifier
        self.applicationName = applicationName
        self.revision = revision
        self.observationMode = observationMode
        self.applicationURL = applicationURL
    }
}

enum ComputerAppAccessError: LocalizedError, CaseIterable {
    case unavailable, changed, busy, permissionRequired, capacity

    var errorDescription: String? {
        switch self {
        case .unavailable: String(localized: "Open the app you want to use, then choose it in Computer.")
        case .changed: String(localized: "App access changed. Choose the app in Computer and send your task again.")
        case .busy: String(localized: "Stop the current task before changing app access.")
        case .permissionRequired: String(localized: "Enable Accessibility and Screen Recording for LLMmini in macOS Settings.")
        case .capacity: String(localized: "Turn off app access in an unused chat before allowing another app.")
        }
    }

    /// The English catalog key, for matching a note saved in any app language.
    var sourceText: String {
        switch self {
        case .unavailable: "Open the app you want to use, then choose it in Computer."
        case .changed: "App access changed. Choose the app in Computer and send your task again."
        case .busy: "Stop the current task before changing app access."
        case .permissionRequired: "Enable Accessibility and Screen Recording for LLMmini in macOS Settings."
        case .capacity: "Turn off app access in an unused chat before allowing another app."
        }
    }

    /// The text in every app language, so a saved note matches whatever language it was saved in.
    var textsInEveryLanguage: [String] {
        [sourceText] + AppLanguagePolicy.languages.compactMap { language in
            Bundle.main.path(forResource: language.id, ofType: "lproj").flatMap(Bundle.init(path:))?
                .localizedString(forKey: sourceText, value: sourceText, table: nil)
        }
    }
}

@Observable @MainActor
final class ComputerAppCoordinator {
    /// Mirrors OpenComputerUseKit's pinned AppSafetyPolicy so apps that the
    /// backend will always reject are never offered as grantable choices.
    private static let blockedBundleIdentifiers: Set<String> = [
        "com.1password.1password",
        "com.1password.safari",
        "com.bitwarden.desktop",
        "com.dashlane.dashlanephonefinal",
        "com.lastpass.LastPass",
        "com.nordsec.nordpass",
        "me.proton.pass.electron",
        "me.proton.pass.catalyst",
    ]

    @ObservationIgnored private let permissions: any ComputerPermissionProviding
    @ObservationIgnored private let selectionPreparation = ScheduledComputerIdentityPreparation()
    @ObservationIgnored private let identityPreparation = ScheduledComputerIdentityPreparation()
    @ObservationIgnored private let scheduledApplicationURL: @MainActor (String) -> URL?
    @ObservationIgnored private let scheduledIdentityQuery: @Sendable (URL, String) throws -> ScheduledAppCodeIdentity
    @ObservationIgnored private let scheduledCodeValidator: @Sendable (ScheduledAppCodeIdentity, Bool) throws -> Void
    @ObservationIgnored private let scheduledProcess: @Sendable (String) -> ComputerAppProcessIdentity?
    @ObservationIgnored private let makeScheduledLauncher: @Sendable (ScheduledAppCodeIdentity) -> ComputerAppLauncher?
    @ObservationIgnored private let makeChatLauncher: @Sendable (ComputerAppAccess) -> ComputerAppLauncher?
    @ObservationIgnored private let installedApplication: @MainActor (String) -> ComputerAppChoice?
    @ObservationIgnored private let appCatalog: @MainActor () -> [ComputerAppChoice]
    @ObservationIgnored private let backendFactory: @MainActor (String, ComputerAppObservationMode) throws -> ComputerAppBackend
    private var grants: [ChatRuntimeIdentity: ComputerAppAccess] = [:]
    struct LiveResult: Sendable {
        let callID: UUID
        let text: String
    }
    /// Bounded presentation evidence, owned by this runtime rather than by
    /// faultable SwiftData rows. Never serialized or used as action authority.
    private var liveResults: [ChatRuntimeIdentity: [LiveResult]] = [:]

    func recordLiveResult(_ result: LiveResult, for thread: ChatRuntimeDescriptor) {
        guard activeThreadIdentity == thread.identity else { return }
        var rows = liveResults[thread.identity] ?? []
        rows.append(.init(callID: result.callID, text: AgentToolbox.boundedUTF8(result.text, maximumBytes: 2_048)))
        liveResults[thread.identity] = Array(rows.suffix(ComputerAppEvidenceJournal.maximumEntries))
    }

    func liveResult(callIdentifier: String?, for thread: ChatRuntimeDescriptor) -> String? {
        guard let callIdentifier, let id = UUID(uuidString: callIdentifier) else { return nil }
        return liveResults[thread.identity]?.last(where: { $0.callID == id })?.text
    }
    private var activeRunID: RunSupervisor.RunID?
    private var activeThreadIdentity: ChatRuntimeIdentity?
    @ObservationIgnored private var activeScheduledAuthorization: ScheduledComputerRunAuthorization?
    @ObservationIgnored private var activeBackend: ComputerAppBackend?
    private var stopPreparationCount = 0
    var isStopping: Bool { stopPreparationCount > 0 }

    init(
        permissions: (any ComputerPermissionProviding)? = nil,
        appCatalog: @escaping @MainActor () -> [ComputerAppChoice] = ComputerAppCoordinator.runningApps,
        backendFactory: (@MainActor (String) throws -> ComputerAppBackend)? = nil,
        modeAwareBackendFactory: (@MainActor (String, ComputerAppObservationMode) throws -> ComputerAppBackend)? = nil,
        scheduledApplicationURL: @escaping @MainActor (String) -> URL? = ComputerAppCoordinator.applicationURL,
        scheduledIdentityQuery: @escaping @Sendable (URL, String) throws -> ScheduledAppCodeIdentity = { url, bundle in
            let identity = try ScheduledAppCodeIdentity.capture(applicationURL: url, bundleIdentifier: bundle)
            try identity.validateResolution()
            return identity
        },
        scheduledCodeValidator: @escaping @Sendable (ScheduledAppCodeIdentity, Bool) throws -> Void = { identity, strict in
            if strict { try identity.validateResolution() }
            else { try identity.validateLive() }
        },
        scheduledProcess: @escaping @Sendable (String) -> ComputerAppProcessIdentity? = {
            ComputerAppProcessIdentity.live(bundleIdentifier: $0)
        },
        scheduledLauncher: (@Sendable (ScheduledAppCodeIdentity) -> ComputerAppLauncher?)? = nil,
        installedApplication: @escaping @MainActor (String) -> ComputerAppChoice? = ComputerAppCoordinator.installedApplicationChoice,
        chatLauncher: (@Sendable (ComputerAppAccess) -> ComputerAppLauncher?)? = nil
    ) {
        self.permissions = permissions ?? SystemComputerPermissionClient.shared
        self.appCatalog = appCatalog
        self.scheduledApplicationURL = scheduledApplicationURL
        self.scheduledIdentityQuery = scheduledIdentityQuery
        self.scheduledCodeValidator = scheduledCodeValidator
        self.scheduledProcess = scheduledProcess
        // A test host never opens an application unless its test supplies how.
        makeScheduledLauncher = scheduledLauncher ?? { identity in
            AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment)
                ? nil : ComputerAppLauncher.system(for: identity)
        }
        makeChatLauncher = chatLauncher ?? { access in
            AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment)
                ? nil : ComputerAppLauncher.system(bundleIdentifier: access.bundleIdentifier,
                                                   allowedLocation: access.applicationURL)
        }
        self.installedApplication = installedApplication
        if let modeAwareBackendFactory {
            self.backendFactory = modeAwareBackendFactory
        } else if let backendFactory {
            self.backendFactory = { bundle, _ in try backendFactory(bundle) }
        } else {
            self.backendFactory = { bundle, mode in
                try ComputerAppBackend(allowedBundleIdentifier: bundle, observationMode: mode)
            }
        }
    }

    var permissionState: ComputerPermissionState { permissions.currentState() }
    var isRunning: Bool { activeRunID != nil }

    func access(for thread: ChatRuntimeDescriptor) -> ComputerAppAccess? { grants[thread.identity] }

    func availableApps() -> [ComputerAppChoice] {
        Array(appCatalog().lazy.filter {
            !Self.blockedBundleIdentifiers.contains($0.bundleIdentifier)
        }.prefix(100))
    }

    /// What a scheduled task or a chat may be given: the running apps, and the
    /// installed browsers whether they run or not. The app need not be open
    /// when it is allowed; its run starts it.
    func schedulableApps() -> [ComputerAppChoice] {
        var apps = availableApps()
        for bundle in ComputerAppBrowserPolicy.bundleIdentifiers.sorted()
        where !apps.contains(where: { $0.bundleIdentifier == bundle }) {
            if let app = schedulableApp(bundleIdentifier: bundle) { apps.append(app) }
        }
        return apps.sorted { $0.applicationName.localizedStandardCompare($1.applicationName) == .orderedAscending }
    }

    /// An installed application the user named, when Computer may use it.
    func schedulableApp(bundleIdentifier: String) -> ComputerAppChoice? {
        guard !Self.blockedBundleIdentifiers.contains(bundleIdentifier),
              bundleIdentifier != Bundle.main.bundleIdentifier else { return nil }
        return installedApplication(bundleIdentifier)
    }

    /// The application chosen in an Open panel, when Computer may use it.
    func schedulableApp(at url: URL) -> ComputerAppChoice? {
        guard let bundle = Bundle(url: url)?.bundleIdentifier else { return nil }
        return availableApps().first { $0.bundleIdentifier == bundle } ?? schedulableApp(bundleIdentifier: bundle)
    }

    private static func installedApplicationChoice(_ bundle: String) -> ComputerAppChoice? {
        guard let url = NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundle) else { return nil }
        let name = FileManager.default.displayName(atPath: url.path)
        return ComputerAppChoice(bundleIdentifier: bundle,
            applicationName: name.hasSuffix(".app") ? String(name.dropLast(4)) : name)
    }

    func allow(_ app: ComputerAppChoice, for thread: ChatRuntimeDescriptor) throws {
        guard !isRunning, !isStopping else { throw ComputerAppAccessError.busy }
        guard permissionState.isReady else { throw ComputerAppAccessError.permissionRequired }
        // A running app, or an installed one Computer may use: its run starts it.
        guard availableApps().contains(app) || schedulableApp(bundleIdentifier: app.bundleIdentifier) == app else {
            throw ComputerAppAccessError.unavailable
        }
        // Bound RAM-only grants even across very long application lifetimes.
        guard grants.count < 100 || grants[thread.identity] != nil else { throw ComputerAppAccessError.capacity }
        // Where the app is now: its running copy, otherwise where LaunchServices
        // has it. A run of this chat that finds it closed opens it there.
        grants[thread.identity] = .init(bundleIdentifier: app.bundleIdentifier,
                                  applicationName: app.applicationName, revision: UUID(),
                                  applicationURL: scheduledApplicationURL(app.bundleIdentifier))
        liveResults[thread.identity] = nil
    }

    /// The mode save and transient grant form one synchronous UI action. A
    /// failed save removes a new grant or restores the previous exact revision;
    /// no task can observe the intermediate grant across an actor suspension.
    func allow(
        _ app: ComputerAppChoice,
        for thread: ChatRuntimeDescriptor,
        persist: () throws -> Void
    ) throws {
        let previous = grants[thread.identity]
        try allow(app, for: thread)
        do {
            try persist()
        } catch {
            grants[thread.identity] = previous
            throw error
        }
    }

    func revoke(for thread: ChatRuntimeDescriptor) throws {
        guard !isRunning, !isStopping else { throw ComputerAppAccessError.busy }
        grants.removeValue(forKey: thread.identity)
        liveResults[thread.identity] = nil
    }

    func setObservationMode(_ mode: ComputerAppObservationMode,
                            for thread: ChatRuntimeDescriptor,
                            persist: () throws -> Void = {}) throws {
        guard !isRunning, !isStopping else { throw ComputerAppAccessError.busy }
        guard let previous = grants[thread.identity] else { throw ComputerAppAccessError.unavailable }
        guard previous.observationMode != mode else { return }
        grants[thread.identity] = .init(bundleIdentifier: previous.bundleIdentifier,
            applicationName: previous.applicationName, revision: UUID(), observationMode: mode,
            applicationURL: previous.applicationURL)
        do {
            try persist()
        } catch {
            grants[thread.identity] = previous
            throw error
        }
    }

    func removeAccess(forDeletedChatID identity: ChatRuntimeIdentity) {
        liveResults[identity] = nil
        if activeThreadIdentity == identity { activeScheduledAuthorization?.token.revoke() }
        guard activeThreadIdentity != identity else { return }
        grants.removeValue(forKey: identity)
    }

    func scheduledSelection(_ app: ComputerAppChoice, observationMode: ComputerAppObservationMode,
                            isCurrent: @MainActor () -> Bool = { true }) async throws -> ScheduledComputerSelection {
        try Task.checkCancellation()
        guard isCurrent(), !isStopping,
              !Self.blockedBundleIdentifiers.contains(app.bundleIdentifier),
              let url = scheduledApplicationURL(app.bundleIdentifier) else {
            throw ComputerAppAccessError.unavailable
        }
        guard permissionState.isReady else { throw ComputerAppAccessError.permissionRequired }
        let running = try ScheduledAppRunningSnapshot.capture(bundleIdentifier: app.bundleIdentifier)
        let query = scheduledIdentityQuery
        let identity = try await selectionPreparation.run { try query(url, app.bundleIdentifier) }
        try Task.checkCancellation()
        guard isCurrent(), !isStopping, scheduledApplicationURL(app.bundleIdentifier) == url else {
            throw ComputerAppAccessError.changed
        }
        guard permissionState.isReady else { throw ComputerAppAccessError.permissionRequired }
        guard try ScheduledAppRunningSnapshot.capture(bundleIdentifier: app.bundleIdentifier) == running else {
            throw ComputerAppAccessError.changed
        }
        return .init(app: app, identity: identity, observationMode: observationMode)
    }

    func validateScheduledIdentity(_ identity: ScheduledAppCodeIdentity, strict: Bool) throws {
        try scheduledCodeValidator(identity, strict)
    }

    /// The saved grant of a task, checked again without blocking the window:
    /// the dialog says "allowed" only for an application that still is.
    func validateScheduledGrant(_ identity: ScheduledAppCodeIdentity) async throws {
        let validate = scheduledCodeValidator
        try await selectionPreparation.run { try validate(identity, true) }
    }

    func scheduledLauncher(for identity: ScheduledAppCodeIdentity) -> ComputerAppLauncher? {
        makeScheduledLauncher(identity)
    }

    /// Starts the app of a chat's grant when its run finds it closed.
    func chatLauncher(for access: ComputerAppAccess) -> ComputerAppLauncher? {
        makeChatLauncher(access)
    }

    func scheduledLiveValidator(for identity: ScheduledAppCodeIdentity) -> ScheduledComputerLiveValidator {
        let process = scheduledProcess, validate = scheduledCodeValidator
        return ScheduledComputerLiveValidator(identity: identity, process: { process(identity.bundleIdentifier) },
            strict: { try validate(identity, true) }, live: { try validate(identity, false) })
    }

    private static func applicationURL(_ bundle: String) -> URL? {
        NSRunningApplication.runningApplications(withBundleIdentifier: bundle).first?.bundleURL
            ?? NSWorkspace.shared.urlForApplication(withBundleIdentifier: bundle)
    }

    @discardableResult
    func revokeScheduledTask(_ taskID: UUID) -> RunSupervisor.RunID? {
        guard activeScheduledAuthorization?.taskID == taskID else { return nil }
        activeScheduledAuthorization?.token.revoke()
        return activeRunID
    }

    func requestAccessibility() { _ = permissions.requestAccessibility() }
    func requestScreenCapture() { _ = permissions.requestScreenCapture() }

    func begin(runID: RunSupervisor.RunID, access: ComputerAppAccess,
               thread: ChatRuntimeDescriptor,
               observationMode: ComputerAppObservationMode? = nil,
               scheduledAuthorization: ScheduledComputerRunAuthorization? = nil) async throws -> ComputerAppBackend {
        try Task.checkCancellation()
        guard !isRunning, !isStopping else { throw ComputerAppAccessError.busy }
        liveResults.removeAll()
        if let scheduledAuthorization {
            // Reserve this exact run before suspension so Stop, task revocation
            // and chat deletion can revoke preparation as well as a live backend.
            activeScheduledAuthorization = scheduledAuthorization
            activeRunID = runID
            activeThreadIdentity = thread.identity
            do {
                try await validateScheduledAuthorization(scheduledAuthorization, runID: runID,
                    access: access, thread: thread)
                try Task.checkCancellation()
                guard activeRunID == runID, !isStopping else { throw CancellationError() }
                let mode = observationMode ?? access.observationMode
                guard mode == access.observationMode else { throw ComputerAppAccessError.changed }
                guard permissionState.isReady else { throw ComputerAppAccessError.permissionRequired }
                let backend = try backendFactory(access.bundleIdentifier, mode)
                activeBackend = backend
                return backend
            } catch {
                if activeRunID == runID, !isStopping {
                    activeScheduledAuthorization = nil
                    activeRunID = nil
                    activeThreadIdentity = nil
                }
                throw error
            }
        }
        guard self.access(for: thread) == access else { throw ComputerAppAccessError.changed }
        let mode = observationMode ?? access.observationMode
        guard mode == access.observationMode else { throw ComputerAppAccessError.changed }
        guard permissionState.isReady else { throw ComputerAppAccessError.permissionRequired }
        let backend = try backendFactory(access.bundleIdentifier, mode)
        activeRunID = runID
        activeThreadIdentity = thread.identity
        activeBackend = backend
        return backend
    }

    func validateScheduledAuthorization(_ authorization: ScheduledComputerRunAuthorization,
                                        runID: RunSupervisor.RunID, access: ComputerAppAccess,
                                        thread: ChatRuntimeDescriptor, strictCode: Bool = true) async throws {
        guard activeRunID == runID, activeScheduledAuthorization === authorization, !isStopping else {
            throw CancellationError()
        }
        guard permissionState.isReady else { throw ComputerAppAccessError.permissionRequired }
        try await authorization.validate(runID: runID, access: access, thread: thread,
            strictCode: strictCode, preparation: identityPreparation)
        try Task.checkCancellation()
        guard activeRunID == runID, activeScheduledAuthorization === authorization, !isStopping else {
            throw CancellationError()
        }
        guard permissionState.isReady else { throw ComputerAppAccessError.permissionRequired }
    }

    func finish(runID: RunSupervisor.RunID) async {
        guard activeRunID == runID else { return }
        stopPreparationCount += 1
        defer { stopPreparationCount -= 1 }
        activeScheduledAuthorization?.token.revoke()
        await identityPreparation.cancelAndWait()
        if let activeBackend { await activeBackend.stopAndWait() }
        guard activeRunID == runID else { return }
        activeBackend = nil
        activeScheduledAuthorization = nil
        activeRunID = nil
        activeThreadIdentity = nil
    }

    /// Join any backend without discarding chat grants if Quit is rejected.
    func prepareForTermination() async {
        // New preparation cannot join a Quit that is already draining workers.
        stopPreparationCount += 1
        defer { stopPreparationCount -= 1 }
        activeScheduledAuthorization?.token.revoke()
        await selectionPreparation.cancelAndWait()
        await identityPreparation.cancelAndWait()
        if let activeRunID { await finish(runID: activeRunID) }
    }

    func shutdown() async {
        grants.removeAll()
        liveResults.removeAll()
        await prepareForTermination()
    }

    static func runningApps() -> [ComputerAppChoice] {
        let ownBundle = Bundle.main.bundleIdentifier
        var seen = Set<String>()
        return NSWorkspace.shared.runningApplications.compactMap { app in
            guard app.activationPolicy == .regular, !app.isTerminated,
                  let bundle = app.bundleIdentifier, bundle != ownBundle,
                  let name = app.localizedName, !name.isEmpty,
                  seen.insert(bundle).inserted else { return nil }
            return ComputerAppChoice(bundleIdentifier: bundle, applicationName: name)
        }.sorted { $0.applicationName.localizedStandardCompare($1.applicationName) == .orderedAscending }
    }
}

/// Cheap publication fence: raw AppKit URLs and kernel births only. Canonical
/// path resolution and signing checks remain in the immutable worker query.
struct ScheduledAppRunningSnapshot: Equatable {
    let pid: pid_t
    let seconds: UInt64
    let microseconds: UInt64
    let bundleURL: URL?
    let executableURL: URL?

    @MainActor static func capture(bundleIdentifier: String) throws -> [Self] {
        try NSRunningApplication.runningApplications(withBundleIdentifier: bundleIdentifier)
            .filter { !$0.isTerminated }
            .map { application in
                var info = proc_bsdinfo()
                let size = Int32(MemoryLayout<proc_bsdinfo>.size)
                let pid = application.processIdentifier
                guard pid > 1, proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size,
                      info.pbi_pid == UInt32(pid), info.pbi_status != UInt32(SZOMB),
                      info.pbi_start_tvsec > 0, info.pbi_start_tvusec < 1_000_000 else {
                    throw ComputerAppAccessError.changed
                }
                return Self(pid: pid, seconds: info.pbi_start_tvsec, microseconds: info.pbi_start_tvusec,
                    bundleURL: application.bundleURL, executableURL: application.executableURL)
            }.sorted { $0.pid < $1.pid }
    }
}

/// Unlike a live process binding, this identity survives a host or target
/// restart. Strict signature validation also checks the sealed app resources.
/// The application is the signed code: its signing identifier, team and code
/// hashes. Where it is found and whether it runs are not part of it.
struct ScheduledAppCodeIdentity: Codable, Equatable, Sendable {
    /// Where the application was when it was allowed: the first place to look
    /// for it, never a reason to refuse it.
    let applicationPath: String
    let bundleIdentifier: String
    let signingIdentifier: String
    let teamIdentifier: String?
    /// The hash of the slice Security reads from the bundle by default.
    let codeHash: Data
    /// The hash of every architecture slice of the main executable. macOS runs
    /// the slice that fits the Mac, which need not be the one `codeHash` names:
    /// the system apps of macOS 27 carry x86_64, arm64e and arm64e.x1, Security
    /// reads arm64e.x1 and an M4 runs arm64e. Nil in a grant saved before the
    /// slices were kept; they are then read from the bundle that holds `codeHash`.
    let sliceHashes: [Data]?

    init(applicationPath: String, bundleIdentifier: String, signingIdentifier: String,
         teamIdentifier: String?, codeHash: Data, sliceHashes: [Data]? = nil) {
        self.applicationPath = applicationPath
        self.bundleIdentifier = bundleIdentifier
        self.signingIdentifier = signingIdentifier
        self.teamIdentifier = teamIdentifier
        self.codeHash = codeHash
        self.sliceHashes = sliceHashes
    }

    /// The complete sealed bundle at this location, checked strictly.
    static func capture(applicationURL: URL, bundleIdentifier: String) throws -> Self {
        try read(applicationURL: applicationURL, bundleIdentifier: bundleIdentifier, strict: true)
    }

    /// `strict` validates the sealed bundle in every architecture. Without it
    /// only the signing information is read, for a process the kernel already
    /// holds to that signature.
    private static func read(applicationURL: URL, bundleIdentifier: String, strict: Bool) throws -> Self {
        let url = applicationURL.resolvingSymlinksInPath().standardizedFileURL
        let changed = ScheduledTaskError.computerAppChanged(url.deletingPathExtension().lastPathComponent)
        guard url.isFileURL, Bundle(url: url)?.bundleIdentifier == bundleIdentifier else { throw changed }
        var code: SecStaticCode?
        guard SecStaticCodeCreateWithPath(url as CFURL, [], &code) == errSecSuccess, let code else { throw changed }
        if strict {
            guard SecStaticCodeCheckValidity(code, SecCSFlags(rawValue: kSecCSStrictValidate | kSecCSCheckAllArchitectures), nil) == errSecSuccess else {
                throw changed
            }
        }
        guard let primary = Slice(code) else { throw changed }
        var hashes = [primary.hash]
        for offset in ScheduledAppExecutableSlices.offsets(of: primary.executable) {
            var slice: SecStaticCode?
            let attributes = [kSecCodeAttributeUniversalFileOffset as String: NSNumber(value: offset)] as CFDictionary
            // A slice signed as something else is never one of this application's.
            guard SecStaticCodeCreateWithPathAndAttributes(url as CFURL, [], attributes, &slice) == errSecSuccess,
                  let slice, let other = Slice(slice), other.identifier == primary.identifier,
                  other.team == primary.team, !hashes.contains(other.hash) else { continue }
            hashes.append(other.hash)
        }
        return .init(applicationPath: url.path, bundleIdentifier: bundleIdentifier,
                     signingIdentifier: primary.identifier, teamIdentifier: primary.team,
                     codeHash: primary.hash, sliceHashes: hashes)
    }

    private struct Slice {
        let hash: Data
        let identifier: String
        let team: String?
        let executable: URL?

        init?(_ code: SecStaticCode) {
            var info: CFDictionary?
            guard SecCodeCopySigningInformation(code, SecCSFlags(rawValue: kSecCSSigningInformation), &info) == errSecSuccess,
                  let fields = info as? [String: Any], let hash = fields[kSecCodeInfoUnique as String] as? Data,
                  !hash.isEmpty, hash.count <= 128,
                  let identifier = fields[kSecCodeInfoIdentifier as String] as? String, !identifier.isEmpty else { return nil }
            self.hash = hash
            self.identifier = identifier
            team = fields[kSecCodeInfoTeamIdentifier as String] as? String
            executable = fields[kSecCodeInfoMainExecutable as String] as? URL
        }
    }

    var changedError: ScheduledTaskError {
        .computerAppChanged(URL(fileURLWithPath: applicationPath).deletingPathExtension().lastPathComponent)
    }

    /// Every code hash a process of this application may run with.
    var knownHashes: [Data] { sliceHashes.flatMap { $0.isEmpty ? nil : $0 } ?? [codeHash] }

    /// True when `self`, read from a bundle now, is the application `allowed`
    /// names: the same signer and identifier and the same code. A path is not
    /// compared, so a moved or differently spelled copy is still that application
    /// and a different or modified binary never is.
    func isSameCode(as allowed: Self) -> Bool {
        guard bundleIdentifier == allowed.bundleIdentifier, signingIdentifier == allowed.signingIdentifier,
              teamIdentifier == allowed.teamIdentifier else { return false }
        // A grant without slices names one of them; a grant with slices names all.
        guard allowed.sliceHashes?.isEmpty == false else { return knownHashes.contains(allowed.codeHash) }
        return Set(knownHashes) == Set(allowed.knownHashes)
    }

    struct LiveGuest {
        let pid: pid_t
        let bundleURL: URL?
    }

    private static func runningGuests(_ bundleIdentifier: String) -> [LiveGuest] {
        NSRunningApplication.runningApplications(withBundleIdentifier: bundleIdentifier)
            .filter { !$0.isTerminated }
            .map { LiveGuest(pid: $0.processIdentifier, bundleURL: $0.bundleURL) }
    }

    private static func registeredApplications(_ bundleIdentifier: String) -> [URL]? {
        LSCopyApplicationURLsForBundleIdentifier(bundleIdentifier as CFString, nil)?.takeRetainedValue() as? [URL]
    }

    /// Where the allowed application is now, after its sealed bundle was
    /// checked there: every running copy when it runs; otherwise where it was
    /// allowed, and then wherever LaunchServices has that same code.
    func resolvedLocation(
        capture: (URL, String) throws -> Self = { try Self.capture(applicationURL: $0, bundleIdentifier: $1) },
        resolveApplications: (String) -> [URL]? = Self.registeredApplications,
        runningGuests: (String) -> [LiveGuest] = Self.runningGuests
    ) throws -> URL {
        let guests = runningGuests(bundleIdentifier)
        guard guests.isEmpty else {
            // A running copy is judged by its code, wherever it runs from. A
            // different application with this bundle identifier is refused.
            var checked: [URL] = []
            for guest in guests {
                guard let url = guest.bundleURL else { throw changedError }
                guard !checked.contains(url) else { continue }
                guard (try? capture(url, bundleIdentifier))?.isSameCode(as: self) == true else { throw changedError }
                checked.append(url)
            }
            return checked[0]
        }
        for url in [URL(fileURLWithPath: applicationPath)] + (resolveApplications(bundleIdentifier) ?? []) {
            if (try? capture(url, bundleIdentifier))?.isSameCode(as: self) == true { return url }
        }
        throw changedError
    }

    /// Strict boundary check: creation/save, occurrence admission, run start,
    /// Resume, a fresh host and every new process of the application validate
    /// the complete sealed bundle, then the processes that run from it.
    func validateResolution(
        capture: (URL, String) throws -> Self = { try Self.capture(applicationURL: $0, bundleIdentifier: $1) },
        resolveApplications: (String) -> [URL]? = Self.registeredApplications,
        runningGuests: (String) -> [LiveGuest] = Self.runningGuests,
        validateGuest: ((pid_t) throws -> Void)? = nil
    ) throws {
        _ = try resolvedLocation(capture: capture, resolveApplications: resolveApplications, runningGuests: runningGuests)
        try validateLive(runningGuests: runningGuests, validateGuest: validateGuest)
    }

    /// Per-action check without rehashing sealed resources: every running
    /// process with this bundle identifier must run this application's code.
    /// An application that is not running has nothing to check here; its bundle
    /// is validated strictly before its next process is used.
    func validateLive(runningGuests: (String) -> [LiveGuest] = Self.runningGuests,
                      validateGuest: ((pid_t) throws -> Void)? = nil) throws {
        for guest in runningGuests(bundleIdentifier) {
            if let validateGuest { try validateGuest(guest.pid) }
            else { try validateLiveGuest(guest) }
        }
    }

    private func validateLiveGuest(_ guest: LiveGuest) throws {
        let allowed: [Data]
        if let sliceHashes, !sliceHashes.isEmpty {
            allowed = sliceHashes
        } else {
            // A grant saved without slices: they are those of the bundle this
            // process runs from, when that bundle holds the saved hash.
            guard let url = guest.bundleURL,
                  let current = try? Self.read(applicationURL: url, bundleIdentifier: bundleIdentifier, strict: false),
                  current.isSameCode(as: self) else { throw changedError }
            allowed = current.knownHashes
        }
        var live: SecCode?
        let attributes = [kSecGuestAttributePid as String: NSNumber(value: guest.pid)] as CFDictionary
        var requirement: SecRequirement?
        let expression = allowed.map { hash in
            "cdhash H\"" + hash.map { String(format: "%02x", $0) }.joined() + "\""
        }.joined(separator: " or ") as CFString
        guard SecRequirementCreateWithString(expression, [], &requirement) == errSecSuccess, let requirement,
              SecCodeCopyGuestWithAttributes(nil, attributes, [], &live) == errSecSuccess, let live,
              SecCodeCheckValidity(live, [], requirement) == errSecSuccess else { throw changedError }
        var liveStatic: SecStaticCode?
        guard SecCodeCopyStaticCode(live, [], &liveStatic) == errSecSuccess, let liveStatic,
              let running = Slice(liveStatic), allowed.contains(running.hash),
              running.identifier == signingIdentifier, running.team == teamIdentifier else {
            throw changedError
        }
    }

}

/// Where the architecture slices of a universal executable begin. A thin
/// executable has none to list: its only code is the one Security reads.
enum ScheduledAppExecutableSlices {
    static let maximumSlices = 32

    static func offsets(of executable: URL?) -> [UInt64] {
        guard let executable, let handle = try? FileHandle(forReadingFrom: executable) else { return [] }
        defer { try? handle.close() }
        guard let header = try? handle.read(upToCount: 8), header.count == 8 else { return [] }
        let wide: Bool
        switch bigEndian(header, at: 0, bytes: 4) {
        case 0xcafe_babe: wide = false
        case 0xcafe_babf: wide = true
        default: return []
        }
        let count = Int(bigEndian(header, at: 4, bytes: 4)), entry = wide ? 32 : 20
        guard count > 0, count <= maximumSlices,
              let table = try? handle.read(upToCount: count * entry), table.count == count * entry else { return [] }
        return offsets(inTable: table, count: count, wide: wide)
    }

    /// fat_arch: cputype, cpusubtype, offset, size, align (32-bit fields);
    /// fat_arch_64: cputype, cpusubtype, then 64-bit offset and size.
    static func offsets(inTable table: Data, count: Int, wide: Bool) -> [UInt64] {
        let entry = wide ? 32 : 20
        guard count > 0, table.count >= count * entry else { return [] }
        return (0..<count).map { bigEndian(table, at: $0 * entry + 8, bytes: wide ? 8 : 4) }
    }

    private static func bigEndian(_ data: Data, at offset: Int, bytes: Int) -> UInt64 {
        data.dropFirst(offset).prefix(bytes).reduce(0) { $0 << 8 | UInt64($1) }
    }
}

/// A UI click prepares a selection; only create binds it to a particular task.
/// No model-authored tool arguments can construct or transfer this capability.
struct ScheduledComputerSelection: Equatable, Sendable {
    let app: ComputerAppChoice
    let identity: ScheduledAppCodeIdentity
    let observationMode: ComputerAppObservationMode
}
struct ScheduledComputerGrant: Codable, Equatable, Sendable {
    let version: Int
    let taskID: UUID
    let ownerChatID: UUID
    let bundleIdentifier: String
    let applicationName: String
    let identity: ScheduledAppCodeIdentity
    let observationModeStorage: String
    let revision: UUID

    init(selection: ScheduledComputerSelection, taskID: UUID, ownerChatID: UUID) {
        version = 1; self.taskID = taskID; self.ownerChatID = ownerChatID
        bundleIdentifier = selection.app.bundleIdentifier; applicationName = selection.app.applicationName
        identity = selection.identity; observationModeStorage = selection.observationMode.rawValue; revision = UUID()
    }
    var access: ComputerAppAccess {
        get throws {
            guard version == 1, bundleIdentifier == identity.bundleIdentifier,
                  let mode = ComputerAppObservationMode(rawValue: observationModeStorage) else {
                throw ScheduledTaskError.computerAccessMissing
            }
            return .init(bundleIdentifier: bundleIdentifier, applicationName: applicationName,
                         revision: revision, observationMode: mode)
        }
    }
    static func decode(_ data: Data?) throws -> Self? {
        guard let data else { return nil }
        guard data.count <= 16 * 1_024, let value = try? JSONDecoder().decode(Self.self, from: data),
              value.version == 1 else { throw ScheduledTaskError.computerAccessMissing }
        _ = try value.access
        return value
    }
}

/// SwiftData is checked on MainActor. Native queues use this independent,
/// synchronous token so revoke prevents a new native entry after a queue wait.
final class ScheduledComputerRevocation: @unchecked Sendable {
    private let lock = NSLock()
    private var revoked = false
    func revoke() { lock.withLock { revoked = true } }
    func check() throws {
        try withAdmission { }
    }
    func withAdmission<T>(_ body: () throws -> T) throws -> T {
        try lock.withLock {
            guard !revoked else { throw ScheduledTaskError.computerAccessMissing }
            return try body()
        }
    }
}
@MainActor
final class ScheduledComputerRunAuthorization {
    let taskID: UUID
    let ownerChatID: UUID
    let grant: ScheduledComputerGrant
    let token = ScheduledComputerRevocation()
    private let validatePersistent: @MainActor (UUID?) throws -> Void
    private var boundRunID: RunSupervisor.RunID?
    private var recordID: UUID?
    private let liveValidator: ScheduledComputerLiveValidator
    /// Starts the allowed application when a run of this task finds it closed.
    let launcher: ComputerAppLauncher?
    init(grant: ScheduledComputerGrant, liveValidator: ScheduledComputerLiveValidator? = nil,
         launcher: ComputerAppLauncher? = nil,
         validate: @escaping @MainActor (UUID?) throws -> Void) {
        self.grant = grant; taskID = grant.taskID; ownerChatID = grant.ownerChatID
        validatePersistent = validate
        self.liveValidator = liveValidator ?? ScheduledComputerLiveValidator(identity: grant.identity)
        self.launcher = launcher
    }
    func bindRecord(_ id: UUID) throws {
        guard recordID == nil || recordID == id else { throw ScheduledTaskError.computerAccessMissing }
        recordID = id
    }
    func validate(runID: RunSupervisor.RunID, access: ComputerAppAccess, thread: ChatRuntimeDescriptor,
                  strictCode: Bool = true, preparation: ScheduledComputerIdentityPreparation) async throws {
        func validateCurrent() throws {
            try Task.checkCancellation()
            guard boundRunID == nil || boundRunID == runID,
                  thread.identity.threadID == ownerChatID, try grant.access == access else {
                throw ScheduledTaskError.computerAccessMissing
            }
            try validatePersistent(recordID)
            try self.token.check()
        }
        try validateCurrent()
        let validator = liveValidator, token = token
        try await preparation.run {
            try token.check()
            if strictCode { try validator.validateStrict() }
            else { try validator.validate() }
            try token.check()
        }
        // No persistent object or native authority crosses the worker boundary.
        // Revocation, erasure and a different record/run all defeat stale work.
        try validateCurrent()
        boundRunID = runID
    }

    var nativeValidation: @Sendable () throws -> Void {
        let token = token, validator = liveValidator
        return { try token.check(); try validator.validate(); try token.check() }
    }
}


/// A target relaunch needs one strict check before its first new observation.
/// Repeated actions against the same PID/birth use only live code metadata.
final class ScheduledComputerLiveValidator: @unchecked Sendable {
    private let lock = NSLock()
    private let identity: ScheduledAppCodeIdentity
    private let process: @Sendable () -> ComputerAppProcessIdentity?
    private let strict: @Sendable () throws -> Void
    private let live: @Sendable () throws -> Void
    private var validated: ComputerAppProcessIdentity?
    private var hasStrictCheck = false

    init(identity: ScheduledAppCodeIdentity,
         process: (@Sendable () -> ComputerAppProcessIdentity?)? = nil,
         strict: (@Sendable () throws -> Void)? = nil,
         live: (@Sendable () throws -> Void)? = nil) {
        self.identity = identity
        self.process = process ?? { ComputerAppProcessIdentity.live(bundleIdentifier: identity.bundleIdentifier) }
        self.strict = strict ?? { try identity.validateResolution() }
        self.live = live ?? { try identity.validateLive() }
    }
    /// The application may start, quit or be relaunched while its code is
    /// being checked. That is a new process, not a changed application: the
    /// check is repeated for the process that is there now, and a receipt is
    /// published only for a process that stayed through its own check.
    private static let attempts = 3

    func validateStrict() throws {
        try lock.withLock {
            for _ in 0..<Self.attempts {
                let current = process()
                try strict(); try live()
                guard process() == current else { continue }
                validated = current; hasStrictCheck = true
                return
            }
            throw identity.changedError
        }
    }
    func validate() throws {
        try lock.withLock {
            for _ in 0..<Self.attempts {
                let current = process()
                if !hasStrictCheck || current != validated {
                    try strict()
                    guard process() == current else { continue }
                    validated = current; hasStrictCheck = true
                }
                try live()
                if process() == current { return }
            }
            throw identity.changedError
        }
    }
}


/// Security queries are synchronous and may not observe cancellation while in
/// the framework. Their owner always joins them, then discards cancelled results.
/// AppKit selection, permissions, persistence and native publication stay on
/// MainActor; this owner moves only immutable identity work off that actor.
@MainActor
final class ScheduledComputerIdentityPreparation {
    private struct Pending {
        let cancel: @Sendable () -> Void
        let join: @Sendable () async -> Void
    }
    private var pending: [UUID: Pending] = [:]
    private var drainCount = 0
    private var generation = UUID()
#if DEBUG
    /// Orders a completed detached worker before actor validation in focused
    /// lifecycle tests. Nil in every ordinary run; never changes its result.
    var completedWorkerReturnForTesting: (@MainActor () async -> Void)?
#endif

    func run<Value: Sendable>(_ query: @escaping @Sendable () throws -> Value) async throws -> Value {
        try Task.checkCancellation()
        guard drainCount == 0 else { throw CancellationError() }
        let id = UUID(), capturedGeneration = generation
        let worker = Task.detached(priority: .userInitiated) {
            try Task.checkCancellation()
            let result = try query()
            try Task.checkCancellation()
            return result
        }
        pending[id] = Pending(cancel: { worker.cancel() }, join: { _ = await worker.result })
        defer { pending[id] = nil }
        return try await withTaskCancellationHandler {
            let result = await worker.result
#if DEBUG
            // Awaiting result is the completion acknowledgement, including a
            // thrown query. The hook cannot mistake a nearly-returning query
            // for a completed Task or bypass the validation below.
            await completedWorkerReturnForTesting?()
#endif
            try Task.checkCancellation()
            // Cancellation of a completed Task does not rewrite its result.
            // A drain still revokes that result before its actor hop publishes.
            guard generation == capturedGeneration, !worker.isCancelled else { throw CancellationError() }
            return try result.get()
        } onCancel: {
            worker.cancel()
        }
    }

    func cancel() {
        generation = UUID()
        for worker in pending.values { worker.cancel() }
    }

    func cancelAndWait() async {
        drainCount += 1
        defer { drainCount -= 1 }
        let workers = Array(pending.values)
        cancel()
        for worker in workers { await worker.join() }
    }
}
