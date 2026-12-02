import Foundation
import Observation

actor ComputerUseSession {
    private let permissions: any ComputerPermissionProviding
    private let windows: any ComputerWindowProviding
    private let accessibility: any ComputerAccessibilityProviding

    private struct Lease {
        let generation: UUID
        let runID: RunSupervisor.RunID
        let target: ComputerWindowIdentity
    }

    private struct Observation {
        let snapshotID: String
        let target: ComputerWindowIdentity
    }

    private var activeLease: Lease?
    private var observation: Observation?
    private var activeOperationID: UUID?
    /// Every lifecycle/registry clear holds admission across its await. An old
    /// end or failed operation must finish clearing before a new lease starts.
    private var lifecycleWorkCount = 0

    init(
        permissions: any ComputerPermissionProviding,
        windows: any ComputerWindowProviding,
        accessibility: any ComputerAccessibilityProviding
    ) {
        self.permissions = permissions
        self.windows = windows
        self.accessibility = accessibility
    }

    func begin(
        runID: RunSupervisor.RunID,
        target: ComputerWindowIdentity
    ) async throws {
        guard activeOperationID == nil, lifecycleWorkCount == 0 else {
            throw ComputerUseError.operationInProgress
        }
        guard ComputerUsePolicy.permitsTarget(target) else {
            throw ComputerUseError.invalidTarget
        }
        lifecycleWorkCount += 1
        defer { lifecycleWorkCount -= 1 }
        let lease = Lease(generation: UUID(), runID: runID, target: target)
        activeLease = lease
        observation = nil
        do {
            try await verifyPermissions(for: lease)
            await accessibility.clear()
            _ = try await currentTarget(for: lease)
        } catch {
            if activeLease?.generation == lease.generation {
                activeLease = nil
            }
            await accessibility.clear()
            throw error
        }
    }

    func inspect(
        runID: RunSupervisor.RunID
    ) async throws -> (snapshot: ComputerAXSnapshot, preview: ComputerPreview) {
        let (lease, operationID) = try beginOperation(runID: runID)
        defer { finishOperation(operationID) }
        do {
            observation = nil
            // Only a fresh, approved inspection may refresh descriptive
            // attributes. The selected process/window authority stays fixed.
            let target = try await currentTarget(for: lease)
            async let snapshot = accessibility.inspect(target)
            async let preview = windows.capture(target)
            let result = try await (snapshot: snapshot, preview: preview)
            // Neither permissions nor the selected window may change while
            // the two native providers prepare their observations.
            try await validateAccess(for: lease, target: target)
            observation = Observation(snapshotID: result.snapshot.snapshotID, target: target)
            return result
        } catch {
            await clearRegistry()
            throw error
        }
    }

    func describe(
        runID: RunSupervisor.RunID,
        snapshotID: String,
        elementID: String
    ) async throws -> ComputerElementDescription {
        let (lease, operationID) = try beginOperation(runID: runID)
        defer { finishOperation(operationID) }
        do {
            let target = try observedTarget(snapshotID: snapshotID)
            try await validateAccess(for: lease, target: target)
            let description = try await accessibility.describe(
                snapshotID: snapshotID,
                elementID: elementID,
                target: target
            )
            try await validateAccess(for: lease, target: target)
            return description
        } catch {
            await clearRegistry()
            throw error
        }
    }

    func perform(
        runID: RunSupervisor.RunID,
        action: ComputerAXAction,
        snapshotID: String,
        elementID: String
    ) async throws {
        let (lease, operationID) = try beginOperation(runID: runID)
        defer { finishOperation(operationID) }
        do {
            // Fresh permissions are checked again after async window
            // validation, immediately before the approved native operation.
            let target = try observedTarget(snapshotID: snapshotID)
            try await validateAccess(for: lease, target: target)
            observation = nil
            AgentRuntime.ComputerMutationExecutionScope.current?.markNativeEntry()
            try await accessibility.perform(
                action,
                snapshotID: snapshotID,
                elementID: elementID,
                target: target
            )
            // A successful AX call is a committed effect. Later permission or
            // window changes must not relabel that effect as an action failure.
            try requireCurrent(lease)
        } catch {
            await clearRegistry()
            throw error
        }
    }

    func setText(
        runID: RunSupervisor.RunID,
        text: String,
        snapshotID: String,
        elementID: String
    ) async throws {
        let (lease, operationID) = try beginOperation(runID: runID)
        defer { finishOperation(operationID) }
        do {
            let target = try observedTarget(snapshotID: snapshotID)
            try await validateAccess(for: lease, target: target)
            observation = nil
            AgentRuntime.ComputerMutationExecutionScope.current?.markNativeEntry()
            try await accessibility.setText(
                text,
                snapshotID: snapshotID,
                elementID: elementID,
                target: target
            )
            try requireCurrent(lease)
        } catch {
            await clearRegistry()
            throw error
        }
    }

    func end(runID: RunSupervisor.RunID) async {
        guard activeLease?.runID == runID else { return }
        activeLease = nil
        await clearRegistry()
    }

    func shutdown() async {
        activeLease = nil
        await clearRegistry()
    }

    /// A denial invalidates only this run's observations, without granting or
    /// transferring its target. A subsequent action requires a new inspect.
    func invalidateSnapshot(runID: RunSupervisor.RunID) async {
        guard activeLease?.runID == runID else { return }
        await clearRegistry()
    }

    private func beginOperation(
        runID: RunSupervisor.RunID
    ) throws -> (Lease, UUID) {
        guard let lease = activeLease, lease.runID == runID else {
            throw ComputerUseError.noActiveRun
        }
        guard activeOperationID == nil, lifecycleWorkCount == 0 else {
            throw ComputerUseError.operationInProgress
        }
        let id = UUID()
        activeOperationID = id
        return (lease, id)
    }

    private func finishOperation(_ id: UUID) {
        guard activeOperationID == id else { return }
        activeOperationID = nil
    }

    private func requireCurrent(_ lease: Lease) throws {
        try Task.checkCancellation()
        guard activeLease?.generation == lease.generation,
              activeLease?.runID == lease.runID else {
            throw ComputerUseError.noActiveRun
        }
    }

    private func verifyPermissions(for lease: Lease) async throws {
        try requireCurrent(lease)
        let state = await permissions.currentState()
        try requireCurrent(lease)
        guard state.isReady else {
            throw ComputerUseError.permissionRequired
        }
    }

    private func currentTarget(for lease: Lease) async throws -> ComputerWindowIdentity {
        try await verifyPermissions(for: lease)
        let target = try await windows.currentTarget(for: lease.target)
        try await verifyPermissions(for: lease)
        guard ComputerUsePolicy.matchesTargetAuthority(lease.target, current: target),
              ComputerUsePolicy.permitsTarget(target) else {
            throw ComputerUseError.targetChanged
        }
        return target
    }

    private func observedTarget(snapshotID: String) throws -> ComputerWindowIdentity {
        guard let observation, observation.snapshotID == snapshotID else {
            throw ComputerUseError.staleSnapshot
        }
        return observation.target
    }

    private func validateAccess(for lease: Lease, target: ComputerWindowIdentity) async throws {
        try await verifyPermissions(for: lease)
        guard ComputerUsePolicy.matchesTargetAuthority(lease.target, current: target) else {
            throw ComputerUseError.targetChanged
        }
        try await windows.validate(target)
        try await verifyPermissions(for: lease)
    }

    private func clearRegistry() async {
        observation = nil
        lifecycleWorkCount += 1
        defer { lifecycleWorkCount -= 1 }
        await accessibility.clear()
    }
}

/// Ephemeral setup identity, never persisted as permission or restored on Resume.
struct ComputerPreparationContext: Equatable, Sendable {
    let threadIdentity: ChatRuntimeIdentity
    let modelIdentifier: String
    let workspace: AgentRuntime.WorkspaceRootBinding
    let folderEnabled: Bool
    let accessMode: WorkspaceAccessMode
}

struct ComputerWindowPreparation: Identifiable, Equatable, Sendable {
    let id: UUID
    let context: ComputerPreparationContext
}

enum ComputerPreparationError: LocalizedError, Equatable, Sendable {
    case unavailable(String)
    case expired

    var errorDescription: String? {
        switch self {
        case .unavailable(let reason): reason
        case .expired: String(localized: "Window selection expired because the chat, model, workspace or task changed. Choose the window again.")
        }
    }
}

@Observable
@MainActor
final class ComputerUseCoordinator {
    private let permissions: any ComputerPermissionProviding
    private let windows: any ComputerWindowProviding
    let session: ComputerUseSession

    private var selectedThreadIdentity: ChatRuntimeIdentity?
    @ObservationIgnored var chatAccess: (any ChatRuntimeAccess)?
    @ObservationIgnored var selectionDidChange: (@MainActor () -> Void)?
    private var selectedContext: ComputerPreparationContext?
    private var preparation: ComputerWindowPreparation?
    private var preparedWindows: [ComputerWindowIdentity] = []
    private var validatedTarget: ComputerWindowIdentity?
    private var selectionRevision = UUID()
    var resumeSelectionRevision: UUID { selectionRevision }
    private(set) var selectedTarget: ComputerWindowIdentity?
    private(set) var preview: ComputerPreview?

    init(
        permissions: any ComputerPermissionProviding,
        windows: any ComputerWindowProviding,
        accessibility: any ComputerAccessibilityProviding
    ) {
        self.permissions = permissions
        self.windows = windows
        self.session = ComputerUseSession(
            permissions: permissions,
            windows: windows,
            accessibility: accessibility
        )
    }

    convenience init() {
        self.init(
            permissions: SystemComputerPermissionClient.shared,
            windows: ScreenCaptureComputerClient(),
            accessibility: SystemComputerAccessibilityClient()
        )
    }

    var permissionState: ComputerPermissionState {
        permissions.currentState()
    }

    /// Only an explicit Request Access action may call this. Status rendering
    /// and Choose Window deliberately use separate, non-prompting methods.
    @discardableResult
    func requestMissingPermissions() -> ComputerPermissionState {
        var state = permissions.currentState()
        if !state.screenCapture {
            _ = permissions.requestScreenCapture()
        }
        if !state.accessibility {
            _ = permissions.requestAccessibility()
        }
        state = permissions.currentState()
        return state
    }

    private func permittedWindows() async throws -> [ComputerWindowIdentity] {
        let state = permissions.currentState()
        guard state.isReady else { throw ComputerUseError.permissionRequired }
        let candidates = try await windows.availableWindows()
        try Task.checkCancellation()
        guard permissions.currentState().isReady else { throw ComputerUseError.permissionRequired }
        return Array(candidates.filter { ComputerUsePolicy.permitsTarget($0) }
            .prefix(ComputerUsePolicy.maxWindowCandidates))
    }

    /// Retained for the explicit preparation API's existing policy tests.
    /// This never arms a target; the UI uses the split actions above/below.
    func requestPermissionsAndListWindows() async throws -> [ComputerWindowIdentity] {
        _ = requestMissingPermissions()
        return try await permittedWindows()
    }

    func beginPreparation(context: ComputerPreparationContext) -> ComputerWindowPreparation {
        let request = ComputerWindowPreparation(id: UUID(), context: context)
        preparation = request
        preparedWindows = []
        validatedTarget = nil
        return request
    }

    func listWindows(for request: ComputerWindowPreparation) async throws -> [ComputerWindowIdentity] {
        try requireCurrent(request)
        validatedTarget = nil
        let result = try await permittedWindows()
        try requireCurrent(request)
        preparedWindows = result
        return result
    }

    func validateSelection(_ target: ComputerWindowIdentity, for request: ComputerWindowPreparation) async throws {
        try requireCurrent(request)
        guard preparedWindows.contains(target), ComputerUsePolicy.permitsTarget(target) else {
            throw ComputerUseError.invalidTarget
        }
        guard permissions.currentState().isReady else { throw ComputerUseError.permissionRequired }
        try await windows.validate(target)
        try Task.checkCancellation()
        try requireCurrent(request)
        guard permissions.currentState().isReady else { throw ComputerUseError.permissionRequired }
        validatedTarget = target
    }

    /// RuntimeCoordinator rechecks its live owner after async window validation
    /// and commits synchronously, leaving no approval-to-arm suspension gap.
    func commitSelection(_ target: ComputerWindowIdentity, for request: ComputerWindowPreparation,
                         currentContext: ComputerPreparationContext, thread: ChatRuntimeDescriptor) throws {
        try requireCurrent(request)
        guard request.context == currentContext,
              currentContext.threadIdentity == thread.identity else {
            throw ComputerPreparationError.expired
        }
        guard permissions.currentState().isReady else { throw ComputerUseError.permissionRequired }
        guard validatedTarget == target, preparedWindows.contains(target), ComputerUsePolicy.permitsTarget(target) else {
            throw ComputerUseError.invalidTarget
        }
        selectedThreadIdentity = currentContext.threadIdentity
        selectedContext = currentContext
        selectedTarget = target
        selectionRevision = UUID()
        preview = nil
        cancelPreparation(request)
        selectionDidChange?()
    }

    func cancelPreparation(_ request: ComputerWindowPreparation? = nil, for thread: ChatRuntimeDescriptor? = nil) {
        if let request, preparation != request { return }
        if let thread, preparation?.context.threadIdentity != thread.identity { return }
        preparation = nil
        preparedWindows = []
        validatedTarget = nil
    }

    private func requireCurrent(_ request: ComputerWindowPreparation) throws {
        guard preparation == request else { throw ComputerPreparationError.expired }
    }

    func disarm(for thread: ChatRuntimeDescriptor? = nil) {
        cancelPreparation(for: thread)
        if let thread,
           selectedThreadIdentity != thread.identity {
            return
        }
        let hadSelection = selectedTarget != nil
        selectedThreadIdentity = nil
        selectedContext = nil
        selectedTarget = nil
        selectionRevision = UUID()
        preview = nil
        if hadSelection { selectionDidChange?() }
    }

    /// Only an explicit still-valid selection holds its loaded model while
    /// the user prepares a Computer task. Agent mode alone grants no lease.
    func retainsLoadedModel(_ modelIdentifier: String?) -> Bool {
        guard let modelIdentifier,
              selectedContext?.modelIdentifier == modelIdentifier,
              let selectedThreadIdentity,
              let thread = currentDescriptor(for: selectedThreadIdentity),
              permissions.currentState().isReady else { return false }
        return target(for: thread) != nil
    }

    /// Revalidates an explicitly armed selection for Resume. This never
    /// restores a persisted target or prompts for a macOS permission.
    func validateSelectedTarget(for thread: ChatRuntimeDescriptor,
                                didRevokeSelection: @MainActor (_ previousRevision: UUID) -> Void = { _ in }) async throws {
        let revision = selectionRevision
        let threadIdentity = thread.identity
        do {
            guard let expectedTarget = target(for: thread),
                  let expectedContext = selectedContext else {
                throw ComputerUseError.targetUnavailable
            }
            guard permissions.currentState().isReady else {
                throw ComputerUseError.permissionRequired
            }
            let current = try await windows.currentTarget(for: expectedTarget)
            try Task.checkCancellation()
            guard ComputerUsePolicy.matchesTargetAuthority(expectedTarget, current: current),
                  ComputerUsePolicy.permitsTarget(current) else {
                throw ComputerUseError.targetChanged
            }
            guard selectionRevision == revision,
                  selectedThreadIdentity == threadIdentity,
                  selectedContext == expectedContext,
                  target(for: thread) == expectedTarget else {
                throw ComputerUseError.targetChanged
            }
            guard permissions.currentState().isReady else {
                throw ComputerUseError.permissionRequired
            }
        } catch {
            // A late failure belongs to the selection it inspected. Never
            // disarm a new target or another chat selected during the await.
            if selectionRevision == revision,
               selectedThreadIdentity == threadIdentity {
                disarm(for: thread)
                didRevokeSelection(revision)
            }
            throw error
        }
    }

    /// A display fingerprint, never a submission or action authorization.
    func presentationTarget(for descriptor: ChatRuntimeDescriptor) -> ComputerWindowIdentity? {
        selectedThreadIdentity == descriptor.identity ? selectedTarget : nil
    }

    func target(for descriptor: ChatRuntimeDescriptor) -> ComputerWindowIdentity? {
        guard selectedThreadIdentity == descriptor.identity,
              let thread = currentDescriptor(for: descriptor.identity), thread.agentMode,
              let selectedContext,
              let path = ProjectFolderSelection.validatedPath(thread.projectPath),
              let currentRoot = try? AgentRuntime.WorkspaceRootBinding.capture(path: path),
              currentRoot == selectedContext.workspace,
              thread.projectContextEnabled == selectedContext.folderEnabled,
              thread.workspaceAccessMode == selectedContext.accessMode else { return nil }
        return selectedTarget
    }

    private func currentDescriptor(for identity: ChatRuntimeIdentity) -> ChatRuntimeDescriptor? {
        guard let chatAccess,
              let descriptor = try? chatAccess.runtimeDescriptor(for: identity),
              descriptor.identity == identity else { return nil }
        return descriptor
    }

    func publish(
        _ preview: ComputerPreview,
        for thread: ChatRuntimeDescriptor
    ) {
        guard target(for: thread) != nil else { return }
        self.preview = preview
    }

    func preview(for thread: ChatRuntimeDescriptor) -> ComputerPreview? {
        guard target(for: thread) != nil else { return nil }
        return preview
    }

    func finish(runID: RunSupervisor.RunID, thread: ChatRuntimeDescriptor) async {
        let revision = selectionRevision
        await session.end(runID: runID)
        if selectionRevision == revision {
            disarm(for: thread)
        }
    }

    func shutdown() async {
        disarm()
        await session.shutdown()
    }
}
