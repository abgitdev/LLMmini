// Local item11 draft. Do not mount in production until shared load/stream
// admission and durable per-chat routing are wired into the supplied engines.
import Foundation
import Observation

@MainActor
@Observable
final class DualModelRuntimeOwners {
    struct Lane {
        let id: UUID
        let slot: ModelRuntimeAdmissionLedger.Slot
        let runtime: RuntimeCoordinator
        let controller: ChatController
    }
    enum Failure: LocalizedError, Equatable {
        case sharedEngine
        case shutdownFailed([String])
        case nativeReleaseStillPending

        var errorDescription: String? {
            switch self {
            case .sharedEngine:
                String(localized: "Comparison requires separate model runtimes.")
            case .shutdownFailed(let details):
                String(localized: "Could not finish stopping the models: \(details.joined(separator: "; "))")
            case .nativeReleaseStillPending:
                String(localized: "Wait for current tasks to finish and unload both models before changing model mode.")
            }
        }
    }

    let primary: Lane
    let secondary: Lane
    private let memoryOwner: ManagedModelMemoryOwner
    let encoderMemoryBridge: ManagedEncoderMemoryBridge
    struct KnowledgeLifecycle {
        let hasActiveWork: @MainActor () -> Bool
        let requestCancellation: @MainActor () -> Void
        let shutdownAfterCancellation: @MainActor () async throws -> Void
    }
    @ObservationIgnored private var knowledgeLifecycle: KnowledgeLifecycle?
    private(set) var isRetrievalTextMode = false
    private var lexicalAnswerIdentifier: String?
    var isLexicalRetrievalMode: Bool { isRetrievalTextMode && lexicalAnswerIdentifier != nil }
    var admission: ModelRuntimeAdmissionLedger { memoryOwner.ledger }
    private(set) var isComparisonMode = false
    /// The shared context this Mac gave the current comparison or folder
    /// questions; nil outside those modes.
    private(set) var sharedContextTokens: Int?
    private let sharedMemoryStore: PersistentMemoryStore
    let structuredMemory: StructuredMemoryCoordinator
    private(set) var isClosing = false
    private(set) var hasShutDown = false
    @ObservationIgnored private var shutdownTask: Task<Void, Error>?

    /// Both real engines are constructed here with immutable bridges. Missing
    /// aggregate telemetry disables comparison admission, not the primary app.
    init(store: ChatStore,
         appSkillLibrary: AppSkillLibrary, appPersonaLibrary: AppPersonaLibrary,
         sharedMemoryStore: PersistentMemoryStore, mcpProjectSettings: MCPProjectSettings? = nil,
         computerAppCoordinators: (primary: ComputerAppCoordinator, secondary: ComputerAppCoordinator)? = nil) throws {
        let mcpProjectSettings = mcpProjectSettings ?? MCPProjectSettings()
        let memoryOwner = try ManagedModelMemoryOwner(chatAccess: store.persistence)
        let primaryEngine = LLMEngine(managedMemoryBridge: try memoryOwner.bridge(for: .primary))
        let secondaryEngine = LLMEngine(managedMemoryBridge: try memoryOwner.bridge(for: .secondary))
        self.memoryOwner = memoryOwner
        encoderMemoryBridge = try memoryOwner.makeTransientEncoderBridge()
        memoryOwner.startPressureMonitoring()
        self.sharedMemoryStore = sharedMemoryStore
        let persistence = store.persistence
        func makeLane(_ slot: ModelRuntimeAdmissionLedger.Slot, _ engine: LLMEngine) -> Lane {
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(),
                memoryStore: sharedMemoryStore,
                computerApps: slot == .primary ? computerAppCoordinators?.primary : computerAppCoordinators?.secondary,
                mcpProjectSettings: mcpProjectSettings)
            runtime.chatAccess = persistence
            runtime.systemMemoryPressure = { [weak resources = runtime.resources] in resources?.fallbackMemoryPressure ?? false }
            return Lane(id: UUID(), slot: slot, runtime: runtime,
                controller: ChatController(appSkillLibrary: appSkillLibrary,
                    appPersonaLibrary: appPersonaLibrary, persistence: persistence))
        }
        let left = makeLane(.primary, primaryEngine)
        let right = makeLane(.secondary, secondaryEngine)
        memoryOwner.memoryPressureDidChange = { [weak leftResources = left.runtime.resources,
                                                  weak rightResources = right.runtime.resources] pressure in
            leftResources?.noteSystemMemoryPressure(pressure)
            rightResources?.noteSystemMemoryPressure(pressure)
        }
        let leftRuntime = left.runtime
        let rightRuntime = right.runtime
        let shared = StructuredMemoryCoordinator(store: store, invalidateSessions: {
            [weak leftRuntime, weak rightRuntime] in
            leftRuntime?.invalidateAllSessions()
            rightRuntime?.invalidateAllSessions()
        })
        memoryOwner.cancelOwnedRunsForPressure = { [weak leftRuntime, weak rightRuntime] in
            _ = leftRuntime?.runSupervisor.requestCancellation()
            _ = rightRuntime?.runSupervisor.requestCancellation()
        }
        leftRuntime.bindStructuredMemory(shared)
        rightRuntime.bindStructuredMemory(shared)
        primary = left
        secondary = right
        structuredMemory = shared
    }

    var anyRuntimeOperationActive: Bool {
        isClosing || primary.runtime.runtimeOperationActive || secondary.runtime.runtimeOperationActive
            || knowledgeLifecycle?.hasActiveWork() == true
    }

    func startResourceMonitoring() {
        primary.runtime.resources.startSystemMonitoring()
        secondary.runtime.resources.startSystemMonitoring()
        memoryOwner.requireResourceAdmission = { [weak resources = primary.runtime.resources] in
            try resources?.requireHeavyWorkAdmission()
        }
    }

    private func lane(_ slot: ModelRuntimeAdmissionLedger.Slot) -> Lane {
        slot == .primary ? primary : secondary
    }

    /// Structural pre-save admission; it does not load, create ledger residency,
    /// or invent a persisted choice revision. Concurrent choice may be prepared
    /// before explicit comparison mode is entered.
    func validateModelRouteChange(slot: ModelRuntimeAdmissionLedger.Slot,
        chat: ChatRuntimeIdentity, model: DiscoveredModel, allowsConcurrentText: Bool,
        allowsRetrievalText: Bool = false, prospectiveAgentMode: Bool? = nil) throws {
        guard !isClosing, !hasShutDown, knowledgeLifecycle?.hasActiveWork() != true, chat.scope != nil,
              let access = lane(slot).runtime.chatAccess else { throw ManagedModelMemoryError.staleLease }
        let descriptor = try access.runtimeDescriptor(for: chat)
        guard descriptor.identity == chat, model.canLoadInChat,
              model.id == model.sourceURL.standardizedFileURL.path,
              !lane(slot).runtime.runtimeOperationActive,
              !lane(slot).runtime.runSupervisor.hasActiveRun else { throw ManagedModelMemoryError.staleLease }
        if isComparisonMode || isRetrievalTextMode, let loaded = lane(slot).runtime.engine.loadedModel, loaded.id != model.id {
            throw ManagedModelMemoryError.staleLease
        }
        guard !allowsConcurrentText || !allowsRetrievalText else { throw ManagedModelMemoryError.staleLease }
        if model.externalEngine != nil, allowsConcurrentText || allowsRetrievalText {
            throw ManagedModelMemoryError.textOnly
        }
        if allowsConcurrentText || allowsRetrievalText {
            guard !(prospectiveAgentMode ?? descriptor.agentMode) else { throw ManagedModelMemoryError.textOnly }
            if allowsConcurrentText || (isRetrievalTextMode && !isLexicalRetrievalMode) {
                _ = try ManagedModelMemoryPlan.precheck(model: model)
            }
            if allowsRetrievalText {
                guard slot == .primary, !isComparisonMode else { throw ManagedModelMemoryError.staleLease }
            } else {
                guard !isRetrievalTextMode else { throw ManagedModelMemoryError.staleLease }
            }
        } else {
            guard slot == .primary, !isComparisonMode, !isRetrievalTextMode else { throw ManagedModelMemoryError.staleLease }
        }
        if isComparisonMode || isRetrievalTextMode {
            try memoryOwner.validatePlannedModel(slot: slot, modelIdentifier: model.id)
        }
    }

    /// Router first verifies its exact saved choice/UUID and resolved identity.
    /// This second gate verifies the loaded native lane and explicit mode.
    func validateRoutedModelEntry(slot: ModelRuntimeAdmissionLedger.Slot,
        modelIdentifier: String, allowsConcurrentText: Bool, allowsRetrievalText: Bool = false) throws {
        guard !isClosing, !hasShutDown,
              lane(slot).runtime.engine.isModelLoaded,
              lane(slot).runtime.engine.loadedModel?.id == modelIdentifier,
              allowsConcurrentText == isComparisonMode, allowsRetrievalText == isRetrievalTextMode else { throw ManagedModelMemoryError.staleLease }
        try memoryOwner.validatePlannedModel(slot: slot, modelIdentifier: modelIdentifier)
        guard (!allowsConcurrentText || lane(slot).runtime.engine.isManagedComparisonModel),
              (!allowsRetrievalText || (slot == .primary && (isLexicalRetrievalMode || lane(slot).runtime.engine.usesManagedTextGeneration))) else {
            throw ManagedModelMemoryError.staleLease
        }
    }

    func enterComparisonMode(models: [ModelRuntimeAdmissionLedger.Slot: DiscoveredModel]) throws {
        try requireBothUnloadedAndIdle()
        try memoryOwner.enterComparisonMode(models: models)
        isComparisonMode = true
        sharedContextTokens = memoryOwner.plannedSequenceTokens
        invalidateAllSessions()
    }
    func bindKnowledgeLifecycle(_ lifecycle: KnowledgeLifecycle) throws {
        guard knowledgeLifecycle == nil, !isClosing, !hasShutDown else { throw Failure.nativeReleaseStillPending }
        knowledgeLifecycle = lifecycle
        memoryOwner.cancelEncoderForPressure = lifecycle.requestCancellation
    }
    func enterRetrievalTextMode(answerModel: DiscoveredModel, encoderPackage: KnowledgeEmbeddingPackage? = nil) throws {
        guard knowledgeLifecycle != nil, !isComparisonMode, !isRetrievalTextMode else { throw Failure.nativeReleaseStillPending }
        try requireBothUnloadedAndIdle()
        if let encoderPackage {
            try memoryOwner.enterRetrievalTextMode(answerModel: answerModel, encoderPackage: encoderPackage)
            sharedContextTokens = memoryOwner.plannedSequenceTokens
        } else {
            // Built-in CPU retrieval has one ordinary answer model. Its normal
            // loader/context/memory policy remains the sole model admission.
            lexicalAnswerIdentifier = answerModel.id
            sharedContextTokens = nil
        }
        isRetrievalTextMode = true
        invalidateAllSessions()
    }
    func matchesRetrievalConfiguration(answerModel: DiscoveredModel, encoderPackage: KnowledgeEmbeddingPackage?) -> Bool {
        if encoderPackage == nil {
            return isLexicalRetrievalMode && lexicalAnswerIdentifier == answerModel.id
        }
        return isRetrievalTextMode && !isLexicalRetrievalMode && memoryOwner.matchesRetrievalConfiguration(answerModel: answerModel, encoderPackage: encoderPackage)
    }
    func leaveRetrievalTextMode() throws {
        try requireBothUnloadedAndIdle()
        if !isLexicalRetrievalMode { try memoryOwner.leaveRetrievalTextMode() }
        lexicalAnswerIdentifier = nil
        isRetrievalTextMode = false
        sharedContextTokens = nil
        invalidateAllSessions()
    }
    private func requireBothUnloadedAndIdle() throws {
        guard !isClosing, !hasShutDown, !anyRuntimeOperationActive,
              !primary.runtime.runSupervisor.hasActiveRun, !secondary.runtime.runSupervisor.hasActiveRun,
              primary.runtime.engine.isModelLifecycleFullyReleased,
              secondary.runtime.engine.isModelLifecycleFullyReleased,
              !memoryOwner.hasReservations else { throw Failure.nativeReleaseStillPending }
    }
    func noteMemoryPressure(_ hasPressure: Bool) { memoryOwner.noteMemoryPressure(hasPressure) }
    func monitorSystemMemory() async {
        async let left: Void = primary.runtime.monitorSystemMemory()
        async let right: Void = secondary.runtime.monitorSystemMemory()
        _ = await (left, right)
    }

    /// Feed this one app-owned callback to item10's StructuredMemoryCoordinator.
    /// The fact repository/revision remains singular and owned by ChatStore.
    func invalidateAllSessions() {
        primary.runtime.invalidateAllSessions()
        secondary.runtime.invalidateAllSessions()
    }

    /// Shutdown signals both owners before joining either, so a slow first
    /// producer cannot leave the second one generating until its turn to stop.
    /// Failed/deferred join retains all ownership; a later caller may retry.
    func shutdown() async throws {
        if hasShutDown { return }
        if let shutdownTask { return try await shutdownTask.value }
        isClosing = true
        let task = Task { @MainActor [self] in
            defer { shutdownTask = nil }
            primary.runtime.engine.cancelContextDiagnostics()
            secondary.runtime.engine.cancelContextDiagnostics()
            _ = primary.runtime.runSupervisor.requestCancellation()
            _ = secondary.runtime.runSupervisor.requestCancellation()
            knowledgeLifecycle?.requestCancellation()
            primary.controller.agentMemoryReviewTask?.cancel()
            secondary.controller.agentMemoryReviewTask?.cancel()
            await primary.controller.cancelAgentMemoryReviewAndWait()
            await secondary.controller.cancelAgentMemoryReviewAndWait()
            var failures: [String] = []
            do { try await primary.runtime.runSupervisor.shutdown() }
            catch { failures.append("Primary: \(error.localizedDescription)") }
            do { try await secondary.runtime.runSupervisor.shutdown() }
            catch { failures.append("Secondary: \(error.localizedDescription)") }
            guard failures.isEmpty else { throw Failure.shutdownFailed(failures) }

            try GitChildControl.requireCompletedCleanup()

            // Encoder work and its dedicated persistence owner join before
            // native model release and the final process-wide cache/ticket end.
            do { try await knowledgeLifecycle?.shutdownAfterCancellation() }
            catch { failures.append("Knowledge: \(error.localizedDescription)") }
            guard failures.isEmpty else { throw Failure.shutdownFailed(failures) }

            // Neither lane clears shared memory, even after its own join.
            do { try await primary.runtime.shutdown(clearSharedMemory: false) }
            catch { failures.append("Primary release: \(error.localizedDescription)") }
            do { try await secondary.runtime.shutdown(clearSharedMemory: false) }
            catch { failures.append("Secondary release: \(error.localizedDescription)") }
            guard failures.isEmpty else { throw Failure.shutdownFailed(failures) }
            guard primary.runtime.engine.isModelLifecycleFullyReleased,
                  secondary.runtime.engine.isModelLifecycleFullyReleased else {
                throw Failure.nativeReleaseStillPending
            }
            memoryOwner.stopPressureMonitoringAfterJoin()
            await sharedMemoryStore.clearAll()
            hasShutDown = true
        }
        shutdownTask = task
        try await task.value
    }
}
