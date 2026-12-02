import Foundation
import AppKit
import Observation

private final class RuntimeMonitorNotifications {
    private var tokens: [(NotificationCenter, NSObjectProtocol)] = []
    @MainActor init(wake: @escaping @MainActor @Sendable () -> Void) {
        for (center, name) in [(NotificationCenter.default, NSApplication.didBecomeActiveNotification),
                               (NotificationCenter.default, Notification.Name.NSSystemClockDidChange),
                               (NSWorkspace.shared.notificationCenter, NSWorkspace.didWakeNotification)] {
            let token = center.addObserver(forName: name, object: nil, queue: .main) { _ in
                MainActor.assumeIsolated { wake() }
            }
            tokens.append((center, token))
        }
    }
    deinit { for (center, token) in tokens { center.removeObserver(token) } }
}

@MainActor
@Observable
private final class RuntimeMonitorObservationLifetime {
    var revision = 0
}

/// A one-shot, cancellable wait. The owned observable invalidates registrations
/// when a timer or cancellation ends the wait before the observed graph changes.
@MainActor
final class RuntimeMonitorWakeup {
    private let changes: AsyncStream<Void>
    private let continuation: AsyncStream<Void>.Continuation
    private var signalled = false
    private var notifications: RuntimeMonitorNotifications?
    private let observationLifetime = RuntimeMonitorObservationLifetime()

    init(observe: () -> Void) {
        let pair = AsyncStream<Void>.makeStream(bufferingPolicy: .bufferingNewest(1))
        changes = pair.stream
        continuation = pair.continuation
        notifications = RuntimeMonitorNotifications { [weak self] in self?.signal() }
        withObservationTracking {
            _ = observationLifetime.revision
            observe()
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in self?.signal() }
        }
    }

    isolated deinit { observationLifetime.revision &+= 1 }

    func signal() {
        guard !signalled else { return }
        signalled = true
        continuation.yield(())
        continuation.finish()
    }

    func wait(until deadline: Date? = nil, tolerance: TimeInterval = 0.5) async {
        defer { observationLifetime.revision &+= 1; continuation.finish() }
        guard !Task.isCancelled else { return }
        var timer: Timer?
        if let deadline, !signalled {
            if deadline <= Date() { return }
            let next = Timer(fire: deadline, interval: 0, repeats: false) { [weak self] _ in
                Task { @MainActor [weak self] in self?.signal() }
            }
            next.tolerance = min(tolerance, max(0, deadline.timeIntervalSinceNow / 10))
            RunLoop.main.add(next, forMode: .common)
            timer = next
        }
        defer { timer?.invalidate() }
        for await _ in changes { break }
    }
}

@MainActor
private final class RunCancellationRelay {
    private let supervisor: RunSupervisor
    private var runID: RunSupervisor.RunID?
    private var cancellationRequested = false

    init(supervisor: RunSupervisor) {
        self.supervisor = supervisor
    }

    func attach(to id: RunSupervisor.RunID) {
        runID = id
        if cancellationRequested {
            _ = supervisor.requestCancellation(for: id)
        }
    }

    func requestCancellation() {
        cancellationRequested = true
        if let runID {
            _ = supervisor.requestCancellation(for: runID)
        }
    }
}

@MainActor
private final class MemorySaveResultBox {
    var document: PersistentMemoryDocument?
    var error: Error?
}

@MainActor
private final class SkillDraftResultBox {
    var draft: String?
    var error: Error?
}

@Observable
@MainActor
final class RuntimeCoordinator {
    let mcpProjectSettings: MCPProjectSettings
    let mcpStatusLane = UUID()

    static let modelIdleUnloadInterval: TimeInterval = 2 * 60
    static let modelIdleUnloadMinutes = Int(modelIdleUnloadInterval / 60)
    /// A follow-up in an Agent chat usually comes after the owner has looked
    /// at the result. Unloading two minutes after the answer discarded the
    /// whole prompt cache, and each next message re-read about 30K tokens
    /// (93-104 s for Ornith 35B on 14 September 2026).
    static let agentFollowUpIdleUnloadInterval: TimeInterval = 15 * 60
    static let maximumSkillDraftRequestBytes = 8 * 1_024
    private static let maximumSkillDraftOutputTokens = 2_048
    private static let maximumRawSkillDraftBytes =
        WorkspaceSkillRuntime.maximumBytesPerFile * 4

    enum LoadError: LocalizedError, Equatable {
        case failed(String)

        var errorDescription: String? {
            switch self {
            case .failed(let message): return message
            }
        }
    }

    enum MemorySaveError: LocalizedError, Equatable {
        case busy
        case failed(String)

        var errorDescription: String? {
            switch self {
            case .busy:
                return String(localized: "Wait for the current model operation to finish before saving memory.")
            case .failed(let message): return message
            }
        }
    }

    enum SkillDraftError: LocalizedError, Equatable {
        case emptyRequest
        case requestTooLarge(maximumBytes: Int)
        case busy
        case modelNotLoaded
        case outputTooLarge(maximumBytes: Int)
        case emptyOutput
        case unexpectedToolCall
        case failed(String)

        var errorDescription: String? {
            switch self {
            case .emptyRequest:
                return String(localized: "Describe the recurring workflow before creating a skill.")
            case .requestTooLarge(let maximumBytes):
                return String(localized: "The skill request exceeds the \(maximumBytes)-byte limit.")
            case .busy:
                return String(localized: "Wait for the current model operation to finish before creating a skill.")
            case .modelNotLoaded:
                return String(localized: "Load a local model before creating a skill.")
            case .outputTooLarge(let maximumBytes):
                return String(localized: "The generated SKILL.md exceeds the \(maximumBytes)-byte limit.")
            case .emptyOutput:
                return String(localized: "The local model did not produce a usable SKILL.md draft.")
            case .unexpectedToolCall:
                return String(localized: "The local model attempted a tool call during tool-free skill creation.")
            case .failed(let message):
                return message
            }
        }
    }

    enum ComputerResumeError: LocalizedError, Equatable {
        case selectionRequired
        case differentTarget
        case unexpectedTarget
        case permissionRequired

        var errorDescription: String? {
            switch self {
            case .selectionRequired:
                String(localized: "This task is paused. Open Task access, choose the same still-open window, then Resume. Window access is never restored automatically.")
            case .differentTarget:
                String(localized: "This task is paused because the selected Computer Use window differs from its original target. Select the original still-open window, or start a new task if that window or application was restarted.")
            case .unexpectedTarget:
                String(localized: "This task started without Computer Use. Disarm the selected window before Resume, or start a new task to use it.")
            case .permissionRequired:
                String(localized: "This task is paused because Screen Recording or Accessibility access is missing. Open Task access, request the missing access, then choose the original window and Resume.")
            }
        }
    }

    struct LifecycleTraceEvent: Identifiable, Equatable, Sendable {
        enum Kind: String, Equatable, Sendable {
            case agentState
            case idleUnload
            case modelLifecycle
        }

        enum IdleUnloadDecision: String, Equatable, Sendable {
            case requested
            case blocked
            case cancelled
            case executed
        }

        let id: UUID
        let timestamp: Date
        let kind: Kind
        let agentRunID: UUID?
        let fromAgentStatus: AgentRunStatus?
        let toAgentStatus: AgentRunStatus?
        let idleUnloadDecision: IdleUnloadDecision?
        let reason: String

        init(
            id: UUID = UUID(),
            timestamp: Date = .now,
            kind: Kind,
            agentRunID: UUID? = nil,
            fromAgentStatus: AgentRunStatus? = nil,
            toAgentStatus: AgentRunStatus? = nil,
            idleUnloadDecision: IdleUnloadDecision? = nil,
            reason: String
        ) {
            self.id = id
            self.timestamp = timestamp
            self.kind = kind
            self.agentRunID = agentRunID
            self.fromAgentStatus = fromAgentStatus
            self.toAgentStatus = toAgentStatus
            self.idleUnloadDecision = idleUnloadDecision
            self.reason = AgentToolbox.boundedUTF8(reason, maximumBytes: 2 * 1_024)
        }
    }

    let engine: LLMEngine
    let resources = ModelResourceState()
    enum WatchdogNotice { case offerUnload, unloading, unloaded, releasePending }
    private(set) var watchdogNotice: WatchdogNotice?
    private(set) var watchdogModelName: String?
    private(set) var consecutiveWatchdogInterruptions = 0

    var canUnloadForResources: Bool {
        engine.isModelLoaded && !runtimeOperationActive && !runSupervisor.hasActiveRun
            && runSupervisor.state == .idle && !hasAgentContinuityLease
    }

    func waitForHeavyOperation() async throws {
        try Task.checkCancellation()
    }

    // Kept for callers decoding older run records. Agent replies no longer
    // accumulate a resource-stall budget or close model admission.
    func observeModelPass(_ pass: AgentTurnPassResult) {}
    func noteGenerationWatchdog(_ interruption: AgentGenerationWatchdogPolicy.Interruption) {}

    func unloadForResources() async throws {
        // Revalidate at the action boundary; a status card can outlive the idle
        // snapshot that displayed its button. Never cancel another owner task.
        guard canUnloadForResources else { throw MemorySaveError.busy }
        try await unload()
        consecutiveWatchdogInterruptions = 0
        watchdogNotice = nil
    }

    func refreshResourceState() {
        resources.refreshThermalState()
        resources.observeMemoryPressure(systemMemoryPressure())
    }

    let runSupervisor: RunSupervisor
    let memoryStore: PersistentMemoryStore
    private(set) var structuredMemory: StructuredMemoryCoordinator?
    func bindStructuredMemory(_ owner: StructuredMemoryCoordinator) {
        precondition(structuredMemory == nil, "Bind one structured memory owner for this runtime")
        structuredMemory = owner
    }

    let computerUse: ComputerUseCoordinator
    let computerApps: ComputerAppCoordinator
    @ObservationIgnored var chatAccess: (any ChatRuntimeAccess)? {
        didSet { computerUse.chatAccess = chatAccess }
    }
    private(set) var computerPersistenceWarning: String?
    private(set) var runtimeOperationActive = false
    private(set) var lastAutomaticUnloadAt: Date?
    private(set) var lifecycleTrace: [LifecycleTraceEvent] = []
    /// `nil` means model work is active and there is no unload deadline.
    /// A concrete value is installed only after the operation has finished.
    private var modelIdleSince: Date?
    /// End of the most recent Agent run on the loaded model. Automatic unload
    /// waits for its follow-up window as well as the ordinary idle deadline.
    private var lastAgentRunFinishedAt: Date?
    /// Whether macOS reports memory pressure (warning or critical). Under
    /// pressure the follow-up window no longer holds the model: it unloads at
    /// the ordinary idle deadline. The app owner connects this to its memory
    /// owner's pressure source; a standalone coordinator reports none.
    @ObservationIgnored var systemMemoryPressure: @MainActor () -> Bool = { false }
    /// Every Agent continuity transition invalidates an automatic unload that
    /// was requested from an older lifecycle snapshot. The revision is checked
    /// again after suspension and after the unload finishes.
    @ObservationIgnored private var idleUnloadRevision: UInt64 = 0
    @ObservationIgnored private var pendingIdleUnloadID: UUID?
    /// A supervised operation can briefly end while an Agent is compacting or
    /// waiting in a resumable recovery state. These durable leases keep the
    /// two-minute idle policy from unloading the model between continuity
    /// phases.
    /// Authoritative live Agent lifecycle registry. SwiftData mirrors these
    /// values for recovery/UI, but idle-unload never reads a record snapshot.
    private var agentLifecycleStates: [UUID: AgentRunStatus] = [:]

    var loadedCapabilities: ModelCapabilities? {
        engine.loadedModel?.capabilities
    }

    private var updateAdmissionCount = 0
    func suspendUpdateAdmission() { updateAdmissionCount += 1 }
    func resumeUpdateAdmission() { updateAdmissionCount = max(0, updateAdmissionCount - 1) }
    var updateAdmissionSuspended: Bool { updateAdmissionCount > 0 }

    var canStartMemorySave: Bool {
        !updateAdmissionSuspended && !runtimeOperationActive
            && !runSupervisor.hasActiveRun
            && runSupervisor.state == .idle
    }

    init(
        engine: LLMEngine,
        runSupervisor: RunSupervisor,
        memoryStore: PersistentMemoryStore = PersistentMemoryStore(),
        computerApps: ComputerAppCoordinator? = nil,
        mcpProjectSettings: MCPProjectSettings? = nil
    ) {
        self.mcpProjectSettings = mcpProjectSettings ?? MCPProjectSettings()
        self.engine = engine
        self.runSupervisor = runSupervisor
        self.memoryStore = memoryStore
        self.computerUse = ComputerUseCoordinator()
        self.computerApps = computerApps ?? ComputerAppCoordinator()
        bindResourceAdmission()
        bindComputerSelectionLifecycle()
    }

    init(
        engine: LLMEngine,
        runSupervisor: RunSupervisor,
        memoryStore: PersistentMemoryStore,
        computerUse: ComputerUseCoordinator,
        computerApps: ComputerAppCoordinator? = nil,
        mcpProjectSettings: MCPProjectSettings? = nil
    ) {
        self.mcpProjectSettings = mcpProjectSettings ?? MCPProjectSettings()
        self.engine = engine
        self.runSupervisor = runSupervisor
        self.memoryStore = memoryStore
        self.computerUse = computerUse
        self.computerApps = computerApps ?? ComputerAppCoordinator()
        bindResourceAdmission()
        bindComputerSelectionLifecycle()
    }

    convenience init() {
        self.init(engine: LLMEngine(), runSupervisor: RunSupervisor())
    }

    private func bindResourceAdmission() {
        engine.waitForResourceAdmission = { [weak self] in try await self?.waitForHeavyOperation() }
        engine.requireResourceAdmission = { try Task.checkCancellation() }
    }

    convenience init(engine: LLMEngine) {
        self.init(engine: engine, runSupervisor: RunSupervisor())
    }

    convenience init(runSupervisor: RunSupervisor) {
        self.init(engine: LLMEngine(), runSupervisor: runSupervisor)
    }

    /// Atomically replaces the current work with a load and passes cancellation to the owned task.
    func load(_ model: DiscoveredModel, memoryConfirmation: ModelLoadMemory.Confirmation? = nil) async throws {
        guard !updateAdmissionSuspended else { throw MemorySaveError.busy }
        if engine.loadedModel?.id != model.id { lastAgentRunFinishedAt = nil }
        try Task.checkCancellation()
        lastAutomaticUnloadAt = nil

        // This guard must run before `replace`: an invalid replacement request
        // must not cancel an active generation owned by the working model.
        if engine.isModelLoaded {
            guard engine.loadedModel?.id != model.id else { return }
            throw LoadError.failed(LLMEngine.replacementRequiresExplicitUnload)
        }

        suspendIdleCountdown()
        runtimeOperationActive = true
        computerUse.cancelPreparation()
        defer {
            runtimeOperationActive = false
            if engine.isModelLoaded,
               modelIdleSince == nil,
               !hasAgentContinuityLease {
                noteModelActivity()
            }
        }

        let cancellationRelay = RunCancellationRelay(supervisor: runSupervisor)

        let outcome = try await withTaskCancellationHandler(
            operation: {
                let handle = try await runSupervisor.replace(operation: { [self, engine, computerUse] _ in
                    try await waitForHeavyOperation()
                    await computerUse.shutdown()
                    let loaded = await engine.load(model, from: model.sourceURL, memoryConfirmation: memoryConfirmation)
                    try Task.checkCancellation()
                    guard loaded else {
                        throw LoadError.failed(
                            engine.errorMessage ?? String(localized: "Model loading did not complete")
                        )
                    }
                })
                cancellationRelay.attach(to: handle.id)
                return try await wait(for: handle)
            },
            onCancel: {
                Task { @MainActor in
                    cancellationRelay.requestCancellation()
                }
            }
        )

        switch outcome {
        case .completed:
            guard engine.loadedModel?.id == model.id else {
                throw LoadError.failed(
                    engine.errorMessage ?? String(localized: "Loaded model does not match the request")
                )
            }
            noteModelActivity()
            watchdogNotice = nil
            consecutiveWatchdogInterruptions = 0
        case .cancelled:
            throw CancellationError()
        case .failed(let message):
            throw LoadError.failed(message)
        }
    }

    func unload() async throws {
        try await unload(automatically: false)
    }

    static func agentFollowUpWindowHasEnded(
        lastAgentRunFinishedAt: Date?,
        now: Date,
        memoryPressure: Bool = false
    ) -> Bool {
        guard let lastAgentRunFinishedAt, !memoryPressure else { return true }
        return now.timeIntervalSince(lastAgentRunFinishedAt) >= agentFollowUpIdleUnloadInterval
    }

    private func unload(automatically: Bool) async throws {
        guard !updateAdmissionSuspended else { throw MemorySaveError.busy }
        engine.cancelContextDiagnostics()
        lastAgentRunFinishedAt = nil
        suspendIdleCountdown()
        runtimeOperationActive = true
        computerUse.cancelPreparation()
        defer { runtimeOperationActive = false }
        _ = try await runSupervisor.cancelAndWait {
            await computerUse.shutdown()
            await engine.unload()
        }
        lastAutomaticUnloadAt = automatically ? Date() : nil
        consecutiveWatchdogInterruptions = 0
    }

    @discardableResult
    func startRun(
        beforeStart: () throws -> Void = {},
        operation: @escaping RunSupervisor.Operation,
        runsOperationWhenInitiallyCancelled: Bool = false,
        cleanup: @escaping RunSupervisor.Cleanup = { _, _ in },
        onCancel: @escaping RunSupervisor.Cancellation = { _ in },
        onCompletion: @escaping RunSupervisor.Completion = { _, _ in }
    ) throws -> RunSupervisor.RunHandle {
        guard !updateAdmissionSuspended else { throw MemorySaveError.busy }
        return try runSupervisor.start(
            beforeStart: {
                // Refused slots and failed admissions leave the previous
                // runtime operation, idle timer and Computer picker intact.
                try beforeStart()
                suspendIdleCountdown()
                runtimeOperationActive = true
                computerUse.cancelPreparation()
            },
            operation: { [self] id in
                // Council may need its cancelled initial frame to freeze the
                // original context before recording Pause. Its producers keep
                // their own cancellation/admission checks below that boundary.
                if !runsOperationWhenInitiallyCancelled || !Task.isCancelled {
                    try await waitForHeavyOperation()
                }
                try await operation(id)
            },
            runsOperationWhenInitiallyCancelled:
                runsOperationWhenInitiallyCancelled,
            cleanup: cleanup,
            onCancel: onCancel,
            onCompletion: { [weak self] id, outcome in
                self?.runtimeOperationActive = false
                if self?.hasAgentContinuityLease == false {
                    self?.noteModelActivity()
                }
                onCompletion(id, outcome)
            }
        )
    }

    @discardableResult
    func cancel(runID: RunSupervisor.RunID) -> Bool {
        engine.cancelContextDiagnostics(runID: runID.uuid)
        return runSupervisor.requestCancellation(for: runID)
    }

    func wait(
        for handle: RunSupervisor.RunHandle
    ) async throws -> RunSupervisor.Outcome {
        try await runSupervisor.wait(for: handle)
    }

    @discardableResult
    func performIfRunning(
        _ runID: RunSupervisor.RunID,
        _ update: () -> Void
    ) -> Bool {
        runSupervisor.performIfRunning(runID, update)
    }

    func samplingSettingsDidChange(for thread: ChatRuntimeDescriptor) {
        cancelPendingIdleUnload(for: nil, reason: "Sampling settings changed")
        noteModelActivity()
        engine.invalidateSamplingSession(for: thread)
    }

    func invalidateSession(for thread: ChatRuntimeDescriptor) {
        engine.invalidateSession(for: thread)
    }

    func invalidateAllSessions() {
        engine.invalidateAllSessions()
    }

    /// Read-only availability. A saved paused run is allowed: Resume may need
    /// the user to explicitly reselect the same still-valid Computer window.
    func computerPreparationUnavailableReason(for descriptor: ChatRuntimeDescriptor) -> String? {
        do {
            return computerPreparationUnavailableReason(forCurrent: try currentComputerDescriptor(for: descriptor), presentationOnly: true)
        } catch {
            return error.localizedDescription
        }
    }

    private func computerPreparationUnavailableReason(forCurrent thread: ChatRuntimeDescriptor, presentationOnly: Bool = false) -> String? {
        guard canStartMemorySave else { return String(localized: "Wait for the active task or model operation to finish before changing Computer Use.") }
        guard engine.isModelLoaded else { return String(localized: "Load a local model to use Computer Use.") }
        guard !engine.usesDefaultToolProtocol,
              engine.loadedModel.map({ !DefaultToolProtocol.selected(for: $0) }) == true
        else { return String(localized: "Computer Use requires a detected native tool protocol.") }
        guard loadedCapabilities?.toolCalling == .declared else { return String(localized: "Computer Use requires a detected native tool protocol.") }
        guard thread.agentMode else { return String(localized: "Select Folder and turn on Agent to use Computer Use.") }
        let path = presentationOnly ? ProjectFolderSelection.presentationPath(thread.projectPath)
            : ProjectFolderSelection.validatedPath(thread.projectPath)
        guard path != nil else { return String(localized: "Select a valid workspace with Folder before choosing a window.") }
        return nil
    }

    private func currentComputerDescriptor(for descriptor: ChatRuntimeDescriptor) throws -> ChatRuntimeDescriptor {
        guard let chatAccess else {
            throw ComputerPreparationError.unavailable(String(localized: "Chat storage is unavailable. Reopen the chat before changing Computer Use."))
        }
        let current = try chatAccess.runtimeDescriptor(for: descriptor.identity)
        guard current.identity == descriptor.identity else { throw ComputerPreparationError.expired }
        return current
    }

    private func computerPreparationContext(for descriptor: ChatRuntimeDescriptor) throws -> ComputerPreparationContext {
        let thread = try currentComputerDescriptor(for: descriptor)
        if let reason = computerPreparationUnavailableReason(forCurrent: thread) {
            throw ComputerPreparationError.unavailable(reason)
        }
        guard let model = engine.loadedModel,
              let path = ProjectFolderSelection.validatedPath(thread.projectPath) else {
            throw ComputerPreparationError.expired
        }
        return ComputerPreparationContext(
            threadIdentity: thread.identity, modelIdentifier: model.id,
            workspace: try AgentRuntime.WorkspaceRootBinding.capture(path: path),
            folderEnabled: thread.projectContextEnabled, accessMode: thread.workspaceAccessMode
        )
    }

    func requestComputerAccess(for thread: ChatRuntimeDescriptor) throws -> ComputerPermissionState {
        let original = try computerPreparationContext(for: thread)
        let state = computerUse.requestMissingPermissions()
        guard try computerPreparationContext(for: thread) == original else { throw ComputerPreparationError.expired }
        return state
    }

    func beginComputerWindowSelection(for thread: ChatRuntimeDescriptor) throws -> ComputerWindowPreparation {
        computerUse.beginPreparation(context: try computerPreparationContext(for: thread))
    }

    func listComputerWindows(for request: ComputerWindowPreparation, thread: ChatRuntimeDescriptor) async throws -> [ComputerWindowIdentity] {
        guard try computerPreparationContext(for: thread) == request.context else { throw ComputerPreparationError.expired }
        let windows = try await computerUse.listWindows(for: request)
        guard try computerPreparationContext(for: thread) == request.context else { throw ComputerPreparationError.expired }
        return windows
    }

    func armComputerTarget(_ target: ComputerWindowIdentity, preparation: ComputerWindowPreparation,
                           for thread: ChatRuntimeDescriptor) async throws {
        guard try computerPreparationContext(for: thread) == preparation.context else { throw ComputerPreparationError.expired }
        try await computerUse.validateSelection(target, for: preparation)
        let current = try computerPreparationContext(for: thread)
        try computerUse.commitSelection(target, for: preparation, currentContext: current, thread: thread)
        invalidateSession(for: thread)
        try resetComputerContextUsage(for: thread.identity)
    }

    func disarmComputerUse(for thread: ChatRuntimeDescriptor) throws {
        guard canStartMemorySave else {
            throw ComputerPreparationError.unavailable("Stop the active task before disarming its window.")
        }
        computerUse.disarm(for: thread)
        invalidateSession(for: thread)
        try resetComputerContextUsage(for: thread.identity)
    }

    /// A saved target is a restriction, never a restored permission. Refuse
    /// recoverably before starting another Agent pass; the manifest comparison
    /// inside the run remains the independent authority gate.
    func validateComputerUseForResume(
        for descriptor: ChatRuntimeDescriptor,
        frozenTarget: AgentRuntime.ComputerTargetBinding?,
        didRevokeSelection: @MainActor (_ resetContextUsage: Bool, _ previousRevision: UUID) -> Void = { _, _ in }
    ) async throws {
        guard canStartMemorySave else { throw MemorySaveError.busy }
        let thread = try currentComputerDescriptor(for: descriptor)
        let selected = computerUse.target(for: thread)
        guard let frozenTarget else {
            guard selected == nil else { throw ComputerResumeError.unexpectedTarget }
            return
        }
        guard computerUse.permissionState.isReady else {
            let selectionRevision = computerUse.resumeSelectionRevision
            invalidateComputerUse(for: thread)
            didRevokeSelection(true, selectionRevision)
            throw ComputerResumeError.permissionRequired
        }
        guard let selected else { throw ComputerResumeError.selectionRequired }
        guard frozenTarget.isValid,
              AgentRuntime.ComputerTargetBinding(target: selected, matchingFrozenIdentity: frozenTarget) == frozenTarget else {
            throw ComputerResumeError.differentTarget
        }
        try await computerUse.validateSelectedTarget(for: thread, didRevokeSelection: { didRevokeSelection(false, $0) })
        try Task.checkCancellation()
        guard canStartMemorySave else { throw MemorySaveError.busy }
        let latest = try currentComputerDescriptor(for: thread)
        guard let current = computerUse.target(for: latest),
              AgentRuntime.ComputerTargetBinding(target: current, matchingFrozenIdentity: frozenTarget) == frozenTarget else {
            throw ComputerResumeError.differentTarget
        }
    }

    /// UI mode/workspace changes revoke future setup without rebinding the
    /// immutable target of a running task. Its supervised cleanup still joins
    /// the active Computer operation before releasing the runtime owner.
    func invalidateComputerUse(for thread: ChatRuntimeDescriptor) {
        computerUse.disarm(for: thread)
        invalidateSession(for: thread)
        // Revocation and KV invalidation already happened. A failed meter
        // save cannot restore either; retain the error for the current UI.
        do { try resetComputerContextUsage(for: thread.identity) }
        catch { /* resetComputerContextUsage records the persistence warning. */ }
    }

    private func resetComputerContextUsage(for identity: ChatRuntimeIdentity) throws {
        do {
            guard let chatAccess else {
                throw ComputerPreparationError.unavailable("Chat storage is unavailable. The model context was cleared, but its usage could not be saved.")
            }
            try chatAccess.resetContextUsage(for: identity)
            computerPersistenceWarning = nil
        } catch {
            computerPersistenceWarning = error.localizedDescription
            throw error
        }
    }

    /// Resource safety follows pressure notifications even with no visible labels.
    func monitorSystemMemory() async {
        while !Task.isCancelled {
            let wakeup = RuntimeMonitorWakeup { _ = self.systemMemoryPressure() }
            refreshResourceState()
            await wakeup.wait()
        }
    }

    /// The presenting view owns sampling. Reopening it refreshes immediately;
    /// steady idle values have no timer, and changing work samples coarsely.
    func monitorVisibleMemory() async {
        while !Task.isCancelled {
            let wakeup = RuntimeMonitorWakeup {
                _ = self.engine.phase; _ = self.runtimeOperationActive
                _ = self.systemMemoryPressure()
            }
            engine.refreshSystemMemory()
            let changing = runtimeOperationActive || engine.phase == .generating || engine.phase == .loading
            await wakeup.wait(until: changing ? Date().addingTimeInterval(15) : nil, tolerance: 3)
        }
    }

    var nextModelIdleUnloadAt: Date? {
        guard !updateAdmissionSuspended, engine.isModelLoaded,
              !runtimeOperationActive, !runSupervisor.hasActiveRun,
              !hasAgentContinuityLease, !hasComputerSetupLease,
              let modelIdleSince else { return nil }
        let ordinary = modelIdleSince.addingTimeInterval(Self.modelIdleUnloadInterval)
        guard let lastAgentRunFinishedAt, !systemMemoryPressure() else { return ordinary }
        return max(ordinary, lastAgentRunFinishedAt.addingTimeInterval(Self.agentFollowUpIdleUnloadInterval))
    }

    func monitorModelIdleUnload() async {
        while !Task.isCancelled {
            let wakeup = RuntimeMonitorWakeup { _ = self.nextModelIdleUnloadAt }
            _ = await unloadModelIfIdle(now: Date())
            let deadline = nextModelIdleUnloadAt.map { max($0, Date().addingTimeInterval(1)) }
            await wakeup.wait(until: deadline, tolerance: 1)
        }
    }

    func noteModelActivity(at date: Date = Date()) {
        guard !hasAgentContinuityLease, !hasComputerSetupLease else {
            suspendIdleCountdown()
            return
        }
        modelIdleSince = date
        lastAutomaticUnloadAt = nil
    }

    func updateAgentContinuity(
        runID: UUID,
        status: AgentRunStatus
    ) {
        let previous = agentLifecycleStates[runID]
        if previous != status {
            appendLifecycleTrace(.init(
                kind: .agentState,
                agentRunID: runID,
                fromAgentStatus: previous,
                toAgentStatus: status,
                reason: previous.map { "\($0.rawValue) → \(status.rawValue)" }
                    ?? "registered → \(status.rawValue)"
            ))
        }
        if status.retainsLoadedModel {
            agentLifecycleStates[runID] = status
            cancelPendingIdleUnload(
                for: runID,
                reason: "agentEntered:\(status.rawValue)"
            )
        } else {
            let removed = agentLifecycleStates.removeValue(forKey: runID) != nil
            if removed,
               engine.isModelLoaded,
               !runtimeOperationActive,
               !runSupervisor.hasActiveRun,
               agentLifecycleStates.isEmpty {
                noteModelActivity()
            }
        }
    }

    /// `keepsModelForFollowUp` is set for runs that ended with an answer or a
    /// failure the user will reply to. Pause and Stop keep the two-minute unload.
    func releaseAgentContinuity(runID: UUID, keepsModelForFollowUp: Bool = false) {
        if keepsModelForFollowUp, engine.isModelLoaded { lastAgentRunFinishedAt = Date() }
        let removed = agentLifecycleStates.removeValue(forKey: runID) != nil
        if removed,
           engine.isModelLoaded,
           !runtimeOperationActive,
           !runSupervisor.hasActiveRun,
           agentLifecycleStates.isEmpty {
            noteModelActivity()
        }
    }

    func forgetDeletedRuns(_ runIDs: Set<UUID>) {
        for runID in runIDs { releaseAgentContinuity(runID: runID) }
        lifecycleTrace.removeAll { event in
            event.agentRunID.map(runIDs.contains) == true
        }
    }

    func forgetAllChatRuns() {
        for runID in Array(agentLifecycleStates.keys) { releaseAgentContinuity(runID: runID) }
        lifecycleTrace.removeAll()
    }

    var hasAgentContinuityLease: Bool {
        agentLifecycleStates.values.contains(where: \.retainsLoadedModel)
    }

    private var hasComputerSetupLease: Bool {
        engine.isModelLoaded && computerUse.retainsLoadedModel(engine.loadedModel?.id)
    }

    private func bindComputerSelectionLifecycle() {
        computerUse.selectionDidChange = { [weak self] in
            guard let self else { return }
            self.cancelPendingIdleUnload(for: nil, reason: "computerSelectionChanged")
            if self.engine.isModelLoaded, !self.runtimeOperationActive,
               !self.runSupervisor.hasActiveRun {
                self.noteModelActivity()
            }
        }
    }

    func lifecycleTrace(for runID: UUID) -> [LifecycleTraceEvent] {
        lifecycleTrace.filter { $0.agentRunID == nil || $0.agentRunID == runID }
    }

    func agentContinuityStatus(for runID: UUID) -> AgentRunStatus? {
        agentLifecycleStates[runID]
    }

    private func suspendIdleCountdown() {
        modelIdleSince = nil
        lastAutomaticUnloadAt = nil
    }

    private func cancelPendingIdleUnload(for runID: UUID?, reason: String) {
        let hadPendingDeadline = modelIdleSince != nil || pendingIdleUnloadID != nil
        idleUnloadRevision &+= 1
        pendingIdleUnloadID = nil
        suspendIdleCountdown()
        if hadPendingDeadline {
            appendLifecycleTrace(.init(
                kind: .idleUnload,
                agentRunID: runID,
                idleUnloadDecision: .cancelled,
                reason: reason
            ))
        }
    }

    private func appendLifecycleTrace(_ event: LifecycleTraceEvent) {
        lifecycleTrace.append(event)
        if lifecycleTrace.count > 512 {
            lifecycleTrace.removeFirst(lifecycleTrace.count - 512)
        }
    }

    @discardableResult
    func unloadModelIfIdle(now: Date) async -> Bool {
        await unloadModelIfIdle(now: now, revalidationDelay: nil)
    }

    private func unloadModelIfIdle(
        now: Date,
        revalidationDelay: Duration?
    ) async -> Bool {
        guard !updateAdmissionSuspended else { return false }
        if computerUse.selectedTarget != nil {
            if hasComputerSetupLease { return false }
            // Revoked grants or changed model/thread/workspace invalidate the
            // preparation; none of them may silently retain or re-arm access.
            computerUse.disarm()
            if engine.isModelLoaded, !runtimeOperationActive, !runSupervisor.hasActiveRun {
                noteModelActivity(at: now)
            }
            return false
        }
        guard engine.isModelLoaded, let modelIdleSince else { return false }
        let memoryPressure = systemMemoryPressure()
        guard now.timeIntervalSince(modelIdleSince) >= Self.modelIdleUnloadInterval,
              Self.agentFollowUpWindowHasEnded(
                  lastAgentRunFinishedAt: lastAgentRunFinishedAt, now: now, memoryPressure: memoryPressure
              )
        else { return false }
        let pressureEndedFollowUpWindow = memoryPressure
            && !Self.agentFollowUpWindowHasEnded(lastAgentRunFinishedAt: lastAgentRunFinishedAt, now: now)

        let requestID = UUID()
        let revision = idleUnloadRevision
        let modelSnapshot = engine.loadedModel
        pendingIdleUnloadID = requestID
        appendLifecycleTrace(.init(
            kind: .idleUnload,
            idleUnloadDecision: .requested,
            reason: pressureEndedFollowUpWindow ? "memoryPressureEndedFollowUpWindow" : "idleDeadlineReached"
        ))

        // Deliberately cross one suspension boundary, then revalidate the
        // authoritative coordinator state. This fences the exact race where an
        // Agent enters running/compacting/recovering while the idle monitor has
        // already requested an unload from an older snapshot.
        if let revalidationDelay {
            try? await Task.sleep(for: revalidationDelay)
        } else {
            await Task.yield()
        }
        guard pendingIdleUnloadID == requestID,
              idleUnloadRevision == revision
        else {
            appendLifecycleTrace(.init(
                kind: .idleUnload,
                idleUnloadDecision: .cancelled,
                reason: "lifecycleRevisionChanged"
            ))
            return false
        }
        guard !runtimeOperationActive else {
            pendingIdleUnloadID = nil
            suspendIdleCountdown()
            appendLifecycleTrace(.init(
                kind: .idleUnload,
                idleUnloadDecision: .blocked,
                reason: "runtimeOperationActive"
            ))
            return false
        }
        guard !runSupervisor.hasActiveRun else {
            pendingIdleUnloadID = nil
            suspendIdleCountdown()
            appendLifecycleTrace(.init(
                kind: .idleUnload,
                idleUnloadDecision: .blocked,
                reason: "supervisedRunActive"
            ))
            return false
        }
        guard !hasAgentContinuityLease else {
            pendingIdleUnloadID = nil
            suspendIdleCountdown()
            appendLifecycleTrace(.init(
                kind: .idleUnload,
                idleUnloadDecision: .blocked,
                reason: "agentContinuityLease"
            ))
            return false
        }
        guard !hasComputerSetupLease else {
            pendingIdleUnloadID = nil
            suspendIdleCountdown()
            appendLifecycleTrace(.init(
                kind: .idleUnload,
                idleUnloadDecision: .blocked,
                reason: "computerSetupLease"
            ))
            return false
        }
        do {
            try await unload(automatically: true)
            let requestStayedCurrent = pendingIdleUnloadID == requestID
                && idleUnloadRevision == revision
            pendingIdleUnloadID = nil
            if !requestStayedCurrent, hasAgentContinuityLease,
               !engine.isModelLoaded, let modelSnapshot {
                appendLifecycleTrace(.init(
                    kind: .idleUnload,
                    idleUnloadDecision: .cancelled,
                    reason: "agentBecameResumableDuringUnload; restoringModel"
                ))
                try await load(modelSnapshot)
                appendLifecycleTrace(.init(
                    kind: .modelLifecycle,
                    reason: "Automatically restored model after stale idle unload"
                ))
                return false
            }
            guard requestStayedCurrent else { return false }
            appendLifecycleTrace(.init(
                kind: .idleUnload,
                idleUnloadDecision: .executed,
                reason: "idleDeadlineConfirmed"
            ))
            return !engine.isModelLoaded
        } catch {
            pendingIdleUnloadID = nil
            appendLifecycleTrace(.init(
                kind: .idleUnload,
                idleUnloadDecision: .blocked,
                reason: error.localizedDescription
            ))
            return false
        }
    }

#if DEBUG
    struct IdleStateForTesting: Equatable {
        let since: Date?
        let followUpSince: Date?
        let revision: UInt64
        let pendingRequest: UUID?
    }

    var _idleStateForTesting: IdleStateForTesting {
        .init(since: modelIdleSince, followUpSince: lastAgentRunFinishedAt,
              revision: idleUnloadRevision, pendingRequest: pendingIdleUnloadID)
    }

    @discardableResult
    func _unloadModelIfIdleForTesting(
        now: Date,
        revalidationDelay: Duration
    ) async -> Bool {
        await unloadModelIfIdle(
            now: now,
            revalidationDelay: revalidationDelay
        )
    }
#endif

    /// Generates an editable SKILL.md draft with the one already-loaded local
    /// model. This operation deliberately owns no file or library authority:
    /// validation and an explicit user save happen at the caller boundary.
    func generateSkillDraft(request: String) async throws -> String {
        try Task.checkCancellation()
        let trimmedRequest = request.trimmingCharacters(
            in: .whitespacesAndNewlines
        )
        guard !trimmedRequest.isEmpty else {
            throw SkillDraftError.emptyRequest
        }
        guard trimmedRequest.utf8.count <= Self.maximumSkillDraftRequestBytes else {
            throw SkillDraftError.requestTooLarge(
                maximumBytes: Self.maximumSkillDraftRequestBytes
            )
        }
        guard !runtimeOperationActive,
              !runSupervisor.hasActiveRun,
              runSupervisor.state == .idle
        else { throw SkillDraftError.busy }
        guard engine.isModelLoaded else { throw SkillDraftError.modelNotLoaded }

        let result = SkillDraftResultBox()
        let cancellationRelay = RunCancellationRelay(supervisor: runSupervisor)
        let handle: RunSupervisor.RunHandle
        do {
            handle = try startRun(
                operation: { [engine] _ in
                    do {
                        result.draft = try await Self.produceSkillDraft(
                            engine: engine,
                            request: trimmedRequest
                        )
                    } catch {
                        result.error = error
                        throw error
                    }
                },
                cleanup: { [engine] _, _ in
                    await engine.generationFinished()
                }
            )
        } catch is RunSupervisor.StartError {
            throw SkillDraftError.busy
        } catch {
            throw SkillDraftError.failed(error.localizedDescription)
        }
        cancellationRelay.attach(to: handle.id)

        let outcome = try await withTaskCancellationHandler(
            operation: { try await wait(for: handle) },
            onCancel: {
                Task { @MainActor in
                    cancellationRelay.requestCancellation()
                }
            }
        )
        switch outcome {
        case .completed:
            guard let draft = result.draft else {
                throw SkillDraftError.emptyOutput
            }
            return draft
        case .cancelled:
            throw CancellationError()
        case .failed(let message):
            if let typed = result.error as? SkillDraftError { throw typed }
            if result.error is CancellationError { throw CancellationError() }
            throw SkillDraftError.failed(
                result.error?.localizedDescription ?? message
            )
        }
    }

    private static func produceSkillDraft(
        engine: LLMEngine,
        request: String
    ) async throws -> String {
        var raw = ""
        if engine.isGGUFLoaded {
            let stream = try engine.ggufStream(
                messages: [
                    GGUFChatMessage(
                        role: "system",
                        content: LLMEngine.skillDraftInstructions
                    ),
                    GGUFChatMessage(role: "user", content: request),
                ],
                temperature: 0.1,
                topP: 0.9,
                maximumOutputTokens: Self.maximumSkillDraftOutputTokens,
                reasoningStrength: .none
            )
            for try await event in stream {
                try Task.checkCancellation()
                if case .chunk(let chunk) = event {
                    try appendSkillDraftFragment(chunk, to: &raw)
                }
            }
            raw = engine.usesNativeGemmaTools
                ? GemmaToolProtocol.displayText(raw, thinkingEnabled: false)
                : GGUFOutputNormalizer.displayText(from: raw, thinkingEnabled: false)
        } else {
            var normalizer = MLXOutputNormalizer.Stream()
            let stream = try engine.skillDraftStream(
                request: request,
                maximumOutputTokens: Self.maximumSkillDraftOutputTokens
            )
            for try await generation in stream {
                try Task.checkCancellation()
                switch generation {
                case .chunk(let chunk):
                    try appendSkillDraftFragment(
                        normalizer.consume(chunk),
                        to: &raw
                    )
                case .toolCall:
                    throw SkillDraftError.unexpectedToolCall
                case .info:
                    break
                }
            }
            try appendSkillDraftFragment(normalizer.finish(), to: &raw)
            raw = MLXOutputNormalizer.sanitizedText(raw)
        }
        return try finalizedSkillDraft(raw)
    }

    private static func appendSkillDraftFragment(
        _ fragment: String,
        to output: inout String
    ) throws {
        guard output.utf8.count + fragment.utf8.count
                <= Self.maximumRawSkillDraftBytes
        else {
            throw SkillDraftError.outputTooLarge(
                maximumBytes: WorkspaceSkillRuntime.maximumBytesPerFile
            )
        }
        output += fragment
    }

    private static func finalizedSkillDraft(_ raw: String) throws -> String {
        let visible = ThinkingParser.parse(raw).answer
        let draft = strippingSingleOuterMarkdownFence(from: visible)
        guard !draft.isEmpty else { throw SkillDraftError.emptyOutput }
        guard draft.utf8.count <= WorkspaceSkillRuntime.maximumBytesPerFile else {
            throw SkillDraftError.outputTooLarge(
                maximumBytes: WorkspaceSkillRuntime.maximumBytesPerFile
            )
        }
        return draft
    }

    /// Removes only the common model wrapper around a Markdown document. It
    /// does not search for fences inside the draft or unwrap arbitrary code.
    private static func strippingSingleOuterMarkdownFence(
        from value: String
    ) -> String {
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let openingLineEnd = trimmed.firstIndex(of: "\n") else {
            return trimmed
        }
        let opening = trimmed[..<openingLineEnd]
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        guard opening == "```" || opening == "```md" || opening == "```markdown",
              let closingLineStart = trimmed.range(
                of: "\n",
                options: .backwards
              )?.lowerBound,
              closingLineStart > openingLineEnd,
              trimmed[trimmed.index(after: closingLineStart)...]
                .trimmingCharacters(in: .whitespacesAndNewlines) == "```"
        else { return trimmed }

        let contentStart = trimmed.index(after: openingLineEnd)
        return trimmed[contentStart..<closingLineStart]
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Memory mutations share the app's single supervised lifecycle slot.
    /// Shutdown therefore cancels and joins an in-flight fsync/rename before
    /// AppKit is told that termination may continue.
    func saveMemoryDocument(
        _ kind: PersistentMemoryKind,
        content: String,
        expectedIdentity: RegularFileIdentity?,
        projectRootPath: String? = nil
    ) async throws -> PersistentMemoryDocument {
        try Task.checkCancellation()
        guard canStartMemorySave else { throw MemorySaveError.busy }
        computerUse.cancelPreparation()
        let result = MemorySaveResultBox()
        let relay = RunCancellationRelay(supervisor: runSupervisor)
        let handle: RunSupervisor.RunHandle
        do {
            handle = try runSupervisor.start(operation: { [memoryStore] _ in
                do {
                    result.document = try await memoryStore.saveDocument(
                        kind,
                        content: content,
                        expectedIdentity: expectedIdentity,
                        projectRootPath: projectRootPath
                    )
                } catch {
                    result.error = error
                    throw error
                }
            })
        } catch is RunSupervisor.StartError {
            throw MemorySaveError.busy
        }
        runtimeOperationActive = true
        defer { runtimeOperationActive = false }
        relay.attach(to: handle.id)
        let outcome = try await withTaskCancellationHandler(
            operation: { try await wait(for: handle) },
            onCancel: {
                Task { @MainActor in relay.requestCancellation() }
            }
        )

        // A cancellation can arrive after the atomic commit. In that case the
        // store returns the committed descriptor identity and callers must
        // still invalidate sessions and report Save as successful.
        if let document = result.document { return document }
        if let error = result.error { throw error }
        switch outcome {
        case .cancelled:
            throw CancellationError()
        case .failed(let message):
            throw MemorySaveError.failed(message)
        case .completed:
            throw MemorySaveError.failed("Memory save completed without a document result")
        }
    }

    @discardableResult
    func cancelCurrentRun() -> Bool {
        engine.cancelContextDiagnostics()
        return runSupervisor.requestCancellation()
    }

    func cancelCurrentRunAndWait() async throws {
        engine.cancelContextDiagnostics()
        _ = try await runSupervisor.cancelAndWait()
    }

    func waitForCurrentRun() async throws -> RunSupervisor.Outcome? {
        try await runSupervisor.waitForCurrentRun()
    }

    /// A rejected Quit must keep the supervisor, memory and model owners usable.
    /// Drain native work without installing their permanent shutdown fences.
    func prepareForTermination() async throws {
        engine.cancelContextDiagnostics()
        computerUse.cancelPreparation()
        _ = try await runSupervisor.cancelAndWait {
            await computerUse.shutdown()
            await computerApps.prepareForTermination()
            await engine.unload()
        }
    }

    func shutdown(clearSharedMemory: Bool = true) async throws {
        engine.cancelContextDiagnostics()
        try await runSupervisor.shutdown()
        await computerUse.shutdown()
        await computerApps.shutdown()
        await engine.unload()
        if clearSharedMemory { await memoryStore.clearAll() }
    }
}
