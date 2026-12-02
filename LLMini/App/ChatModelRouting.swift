import Foundation
import Observation
import SwiftUI

/// A saved user choice, never a native residency, run or process-slot handle.
struct ChatModelChoice: Codable, Equatable, Sendable {
    enum Use: String, Codable, Sendable { case single, concurrentText, retrievalText }
    let schemaVersion: Int
    let modelIdentifier: String
    let format: ModelPackageFormat
    let revision: UUID
    let use: Use
    /// Missing in older choices and ordinary native selections.
    let prefersExternalEngine: Bool?

    init(model: DiscoveredModel, use: Use, revision: UUID = UUID()) throws {
        schemaVersion = 1
        modelIdentifier = model.id
        format = model.packageFormat
        self.revision = revision
        self.use = use
        prefersExternalEngine = model.isLoadable && model.externalEngine != nil ? true : nil
        try validate()
    }

    func validate() throws {
        guard schemaVersion == 1, !modelIdentifier.isEmpty,
              modelIdentifier.utf8.count <= 4096,
              modelIdentifier.first == "/", !modelIdentifier.utf8.contains(0),
              URL(fileURLWithPath: modelIdentifier).standardizedFileURL.path == modelIdentifier,
              format == .mlxSafetensors || format == .gguf,
              prefersExternalEngine != true || (format == .mlxSafetensors && use == .single) else {
            throw ChatModelRoutingError.invalidChoice
        }
    }

    static func decode(_ data: Data?) throws -> Self? {
#if DEBUG
        ConversationRenderProbe.record("routing.decode")
#endif
        guard let data else { return nil }
        guard data.count <= 8192 else { throw ChatModelRoutingError.invalidChoice }
        let value = try JSONDecoder().decode(Self.self, from: data)
        try value.validate()
        return value
    }
}

enum ChatModelRoutingError: Error, Equatable, LocalizedError {
    case invalidChoice, unregisteredChat, foreignChat, staleRoute, busy
    case unavailableModel, noFreeLane, concurrentTextOnly, savedTaskNeedsOriginalModel, knowledgeNeedsSetup
    case sameComputerApplicationRequired

    var errorDescription: String? {
        switch self {
        case .invalidChoice: String(localized: "The saved model choice is unavailable. Choose a model again.")
        case .unregisteredChat, .foreignChat: String(localized: "This conversation is no longer available.")
        case .staleRoute: String(localized: "The conversation's model changed. Review it and try again.")
        case .busy: String(localized: "Wait for this model's current task to finish before changing it.")
        case .knowledgeNeedsSetup: String(localized: "Choose a source folder or attach a document before asking in Documents.")
        case .unavailableModel: String(localized: "The model selected for this conversation is unavailable.")
        case .noFreeLane: String(localized: "Both model slots are assigned. Finish their tasks before choosing another model.")
        case .concurrentTextOnly: String(localized: "Comparison and document questions work in text chat. Turn off Agent, the project folder and Computer for this conversation, then choose again.")
        case .savedTaskNeedsOriginalModel: String(localized: "This conversation has a saved task that needs its original model. Resume it or start a new conversation.")
        case .sameComputerApplicationRequired: "Resume requires the same application access. Allow the original app in Computer, or start a new task."
        }
    }
}

enum ChatModelRoutingPolicy {
    static func preventsReassignment(_ status: AgentRunStatus) -> Bool {
        switch status {
        case .completed, .incomplete, .cancelled, .failed: false
        case .queued, .running, .compacting, .recovering, .retryBackoff,
             .waitingForApproval, .pausedResumable, .pausedForContext,
             .pausedByUser, .interruptedByShutdown: true
        }
    }

    @MainActor
    static func hasBlockingSavedTask(in thread: ChatThread) -> Bool {
        thread.runRecords.contains { preventsReassignment($0.status) }
    }

    @MainActor
    static func savedComputerApp(for mode: ComposerWorkMode, modelIdentifier: String?,
                                 in thread: ChatThread) throws -> AgentRuntime.ComputerAppBinding? {
        let blocking = thread.runRecords.filter { preventsReassignment($0.status) }
        guard let first = blocking.first else { return nil }
        guard mode == .computer, let modelIdentifier,
              let binding = first.runtimeState?.toolCapabilityManifestStorage?.computerApp,
              blocking.allSatisfy({
                  $0.thread === thread && $0.scheduledTaskIDStorage == nil && $0.scheduledOccurrenceIDStorage == nil
                      && $0.modelIdentifier == modelIdentifier
                      && $0.runtimeState?.toolCapabilityManifestStorage?.computerApp == binding
              }) else { throw ChatModelRoutingError.savedTaskNeedsOriginalModel }
        return binding
    }

    @MainActor
    static func restoreComputerApp(_ application: ComputerAppChoice?, matching binding: AgentRuntime.ComputerAppBinding,
                                   for thread: ChatThread, using coordinator: ComputerAppCoordinator) throws {
        guard let application else { throw ComputerAppAccessError.unavailable }
        guard application.bundleIdentifier == binding.bundleIdentifier else {
            throw ChatModelRoutingError.sameComputerApplicationRequired
        }
        // A missing mode is the original visual binding. Roll the grant back if
        // the current backend cannot reproduce the exact saved binding.
        let mode = binding.observationMode.flatMap(ComputerAppObservationMode.init(rawValue:)) ?? .visual
        let descriptor = thread.runtimeDescriptor
        try coordinator.allow(application, for: descriptor) {
            try coordinator.setObservationMode(mode, for: descriptor)
            guard coordinator.access(for: descriptor).map(ComputerAppToolProvider.binding) == binding else {
                throw ChatModelRoutingError.sameComputerApplicationRequired
            }
        }
    }
}

@MainActor
extension ChatStore {
    func modelChoice(for thread: ChatThread) throws -> ChatModelChoice? {
        let reference = try persistence.reference(to: thread, operation: "read chat model choice")
        guard try reference.resolve() === thread else { throw ChatModelRoutingError.foreignChat }
        return try ChatModelChoice.decode(thread.modelChoiceData)
    }

    /// A scheduled occurrence may already name the chat's model but carry its
    /// task's older revision. Bind only that request to the unchanged choice;
    /// ordinary queued input and the live chat session retain their identities.
    func saveQueuedModelChoice(_ choice: ChatModelChoice, for turn: QueuedTurn,
                               in thread: ChatThread) throws {
        try choice.validate()
        let reference = try persistence.reference(to: thread, operation: "bind scheduled task model")
        guard try reference.resolve() === thread,
              try ChatModelChoice.decode(thread.modelChoiceData) == choice,
              !turn.isDeleted, turn.thread === thread,
              turn.modelContext === thread.modelContext, turn.admittedRunID == nil,
              turn.modelIdentifier == choice.modelIdentifier else {
            throw ChatModelRoutingError.staleRoute
        }
        let session = reference.session
        try session.update(turn) { _ in }
        try session.save(operation: "prepare scheduled task model")
        let oldRevision = turn.modelChoiceRevision
        let oldIdentifier = turn.modelIdentifier
        try session.update(turn) {
            $0.modelChoiceRevision = choice.revision
            $0.modelIdentifier = choice.modelIdentifier
        }
        do { try session.save(operation: "bind scheduled task model") }
        catch {
            try session.update(turn) {
                $0.modelChoiceRevision = oldRevision
                $0.modelIdentifier = oldIdentifier
            }
            throw error
        }
    }

    /// Flush earlier owner changes before preparing this delta. A failed save
    /// restores only these fields, without discarding a sibling chat's changes.
    /// There is no suspension between the successful save and route publication.
    func saveModelChoice(_ choice: ChatModelChoice, for thread: ChatThread,
                         preparingQueuedTurn: QueuedTurn? = nil,
                         switchToChat: Bool = false,
                         resetAgentAccess: Bool = false,
                         settingsChange: ((ChatThread) -> Void)? = nil,
                         commit: () -> Void) throws {
        try choice.validate()
        let reference = try persistence.reference(to: thread, operation: "save chat model choice")
        guard try reference.resolve() === thread else { throw ChatModelRoutingError.foreignChat }
        let session = reference.session
        if let turn = preparingQueuedTurn {
            guard !turn.isDeleted, turn.thread === thread,
                  turn.modelContext === thread.modelContext, turn.admittedRunID == nil,
                  turn.modelIdentifier == choice.modelIdentifier else {
                throw ChatModelRoutingError.staleRoute
            }
            try session.update(turn) { _ in }
        }
        let data = try JSONEncoder().encode(choice)
        guard data.count <= 8192 else { throw ChatModelRoutingError.invalidChoice }
        try session.save(operation: "prepare chat model choice")
        let previous = thread.modelChoiceData
        let oldContextTokens = thread.contextTokens
        let oldMaxTokens = thread.maxTokens
        let oldSettings = ChatSettingsSnapshot(thread)
        let oldQueuedRevision = preparingQueuedTurn?.modelChoiceRevision
        let oldQueuedIdentifier = preparingQueuedTurn?.modelIdentifier
        do {
            try session.update(thread) {
                $0.modelChoiceData = data
                $0.contextTokens = 0
                if switchToChat {
                    ProjectAccessPolicy.apply(.chatOnly, to: $0)
                    $0.councilEnabled = false
                    $0.comparisonEnabledStorage = false
                } else if resetAgentAccess, $0.agentMode {
                    ProjectAccessPolicy.apply(.askBeforeChanges, to: $0)
                }
                if resetAgentAccess { $0.automaticLongTaskContinuation = false }
                settingsChange?($0)
            }
            if let turn = preparingQueuedTurn {
                try session.update(turn) {
                    $0.modelChoiceRevision = choice.revision
                    $0.modelIdentifier = choice.modelIdentifier
                }
            }
            try session.save(operation: "save chat model choice")
        } catch {
            try session.update(thread) {
                $0.modelChoiceData = previous
                $0.contextTokens = oldContextTokens
                $0.maxTokens = oldMaxTokens
                if switchToChat || resetAgentAccess || settingsChange != nil { oldSettings.restore(on: $0) }
            }
            if let turn = preparingQueuedTurn {
                try session.update(turn) {
                    $0.modelChoiceRevision = oldQueuedRevision
                    $0.modelIdentifier = oldQueuedIdentifier
                }
            }
            throw error
        }
        commit()
    }
}

/// The visible pane has immutable origin metadata. Focus is deliberately absent.
struct ChatModelRouteStamp: Hashable, Sendable {
    let chat: ChatRuntimeIdentity
    let laneID: UUID
    let choiceRevision: UUID?
    let modelIdentifier: String?
    let libraryRevision: UInt64?
}

/// Resolves the native metadata for this conversation's exact selected model.
/// A loaded package in another lane or a stale global selection cannot supply
/// its reasoning controls or defaults to this chat.
@MainActor
enum ChatModelReadiness {
    static func presentationLoadedModel(for thread: ChatThread, runtime: RuntimeCoordinator,
                                        library: ModelLibrary, routing: ChatModelRouting?) -> DiscoveredModel? {
        guard runtime.engine.isModelLoaded, let loaded = runtime.engine.loadedModel else { return nil }
        if let routing {
            guard let selected = routing.presentationModel(for: thread, library: library),
                  let stamp = routing.presentationRoute(for: thread, library: library),
                  let lane = try? routing.lane(for: stamp), lane.runtime === runtime,
                  selected.hasSameRuntime(as: loaded) else { return nil }
            return loaded
        }
        guard thread.modelChoiceData == nil, let selected = library.selectedModel,
              selected.hasSameRuntime(as: loaded) else { return nil }
        return loaded
    }

    static func loadedModel(
        for thread: ChatThread,
        runtime: RuntimeCoordinator,
        library: ModelLibrary,
        routing: ChatModelRouting?
    ) -> DiscoveredModel? {
        guard runtime.engine.isModelLoaded, let loaded = runtime.engine.loadedModel else { return nil }
        if let routing {
            do {
                guard let selected = try routing.model(for: thread, library: library) else { return nil }
                let stamp = try routing.route(for: thread, library: library)
                let lane = try routing.lane(for: stamp)
                guard lane.runtime === runtime,
                      selected.hasSameRuntime(as: loaded) else { return nil }
                try routing.validate(stamp, thread: thread, library: library)
                return loaded
            } catch { return nil }
        }
        guard thread.modelChoiceData == nil, let selected = library.selectedModel,
              selected.hasSameRuntime(as: loaded) else { return nil }
        return loaded
    }
}

@MainActor
extension QueuedTurn {
    /// Presentation only; the controller independently checks the exact route
    /// again before selecting and admitting any queued input.
    var needsModelChoiceReview: Bool {
        guard disposition != .steerCurrentRun else { return false }
        guard let thread else { return true }
        do {
            let selected = try ChatModelChoice.decode(thread.modelChoiceData)
            return modelChoiceRevision != selected?.revision
                || modelIdentifier != selected?.modelIdentifier
        } catch { return true }
    }

    var correctionDeliveryStatus: String? {
        guard disposition == .steerCurrentRun else { return nil }
        if let correction = thread?.runRecords.first(where: { $0.id == steeringRunID })?
            .runtimeState?.steeringCorrectionsStorage?.first(where: { $0.id == id }) {
            return String(localized: "Delivered after step \(correction.appliedAfterStep)")
        }
        return String(localized: "Will be delivered after the current step")
    }

    func matchesModelRoute(_ stamp: ChatModelRouteStamp) -> Bool {
        thread?.runtimeDescriptor.identity == stamp.chat
            && modelChoiceRevision == stamp.choiceRevision
            && modelIdentifier == (stamp.choiceRevision == nil ? nil : stamp.modelIdentifier)
    }
}

@MainActor
@Observable
final class ChatModelRouting {
    typealias Slot = ModelRuntimeAdmissionLedger.Slot
    typealias Lane = DualModelRuntimeOwners.Lane
    /// Required owner gate. This cannot default to success: budget/mode/native
    /// admission belongs to the shared owner, never to a view or saved JSON.
    let owners: DualModelRuntimeOwners
    static let maximumSavedRoutesInProcess = 512
    private let store: ChatStore
    var pendingProjectChoosers: Set<ChatRuntimeIdentity> = []
    private var slots: [ChatRuntimeIdentity: Slot] = [:]
    private(set) var revision: UInt64 = 0

    init(owners: DualModelRuntimeOwners, store: ChatStore) {
        self.owners = owners
        self.store = store
    }

    func lane(_ slot: Slot) -> Lane { slot == .primary ? owners.primary : owners.secondary }

    /// A chat without its own choice runs on the library's selection in the
    /// primary lane; a pick changes that selection while the lane is idle or
    /// works for a chat with its own choice, whose stamp (`routeStamp`), model
    /// (`model(for:)`) and admission never read the selection. A lane busy for
    /// a chat that follows the selection, or for no known chat, keeps it.
    var canChangeLibrarySelection: Bool {
        guard !owners.isClosing else { return false }
        let primary = owners.primary
        let running = primary.controller.isGenerating || primary.runtime.runSupervisor.hasActiveRun
            || primary.controller.pendingApproval != nil
        guard running || primary.runtime.runtimeOperationActive else { return true }
        guard running, let active = primary.controller.activeThread, !active.isDeleted else { return false }
        return (try? choice(for: active)) != nil
    }

    func choice(for thread: ChatThread) throws -> ChatModelChoice? { try store.modelChoice(for: thread) }

    private struct ChoicePresentation {
        weak var thread: ChatThread?
        let data: Data?
        let value: ChatModelChoice?
    }
    private struct ModelPresentation {
        weak var library: ModelLibrary?
        let data: Data?
        let modelsRevision: UInt64
        let selectionRevision: UInt64
        let value: DiscoveredModel?
    }
    @ObservationIgnored private var displayChoices: [ObjectIdentifier: ChoicePresentation] = [:]
    @ObservationIgnored private var displayModels: [ObjectIdentifier: ModelPresentation] = [:]

    /// Display metadata only. Submission, persistence and permission boundaries
    /// continue to resolve their exact owner through choice/model/route.
    func presentationChoice(for thread: ChatThread) -> ChatModelChoice? {
        guard !thread.isDeleted, thread.modelContext != nil else { return nil }
        let key = ObjectIdentifier(thread), data = thread.modelChoiceData
        if let cached = displayChoices[key], cached.thread === thread, cached.data == data { return cached.value }
        let value = try? ChatModelChoice.decode(data)
        if displayChoices.count >= Self.maximumSavedRoutesInProcess { displayChoices.removeAll() }
        displayChoices[key] = .init(thread: thread, data: data, value: value)
        return value
    }

    func presentationModel(for thread: ChatThread, library: ModelLibrary) -> DiscoveredModel? {
        guard !thread.isDeleted, thread.modelContext != nil else { return nil }
        let choice = presentationChoice(for: thread)
        guard thread.modelChoiceData == nil || choice != nil else { return nil }
        let key = ObjectIdentifier(thread)
        if let cached = displayModels[key], cached.library === library,
           cached.data == thread.modelChoiceData, cached.modelsRevision == library.modelsRevision,
           cached.selectionRevision == library.selectionRevision { return cached.value }
#if DEBUG
        ConversationRenderProbe.record("presentation.model")
#endif
        let value: DiscoveredModel?
        if let choice {
            let model = library.models.first { $0.id == choice.modelIdentifier && $0.packageFormat == choice.format }
            let selected = choice.prefersExternalEngine == true ? (try? model?.selectingExternalFallback()) : model
            value = selected.flatMap { $0.canLoadInChat || (choice.prefersExternalEngine == true && $0.externalEngine != nil) ? $0 : nil }
        } else { value = library.selectedModel }
        if displayModels.count >= Self.maximumSavedRoutesInProcess { displayModels.removeAll() }
        displayModels[key] = .init(library: library, data: thread.modelChoiceData,
            modelsRevision: library.modelsRevision, selectionRevision: library.selectionRevision, value: value)
        return value
    }

    func presentationRoute(for thread: ChatThread, library: ModelLibrary) -> ChatModelRouteStamp? {
        let choice = presentationChoice(for: thread)
        guard !thread.isDeleted, thread.modelContext != nil,
              thread.modelChoiceData == nil || choice != nil else { return nil }
        return try? routeStamp(for: thread, library: library, selected: choice)
    }


    func model(for thread: ChatThread, library: ModelLibrary) throws -> DiscoveredModel? {
#if DEBUG
        ConversationRenderProbe.record("routing.model")
#endif
        guard let choice = try choice(for: thread) else { return library.selectedModel }
        guard let model = library.models.first(where: {
            $0.id == choice.modelIdentifier && $0.packageFormat == choice.format
        }) else { throw ChatModelRoutingError.unavailableModel }
        let selected = choice.prefersExternalEngine == true ? try model.selectingExternalFallback() : model
        // Restored fallback choices must remain visible for renewed code
        // consent. Load and send still require the binding to be authorized.
        guard selected.canLoadInChat || (choice.prefersExternalEngine == true && selected.externalEngine != nil)
        else { throw ChatModelRoutingError.unavailableModel }
        return selected
    }

    /// Restoration publishes process routes only. It never loads a model or
    /// changes a saved choice. Invalid/unavailable routes stay visibly refused.
    /// Launch covers chats in use; a chat restored from the Archive passes itself.
    func restoreRoutes(for restoredThreads: [ChatThread]? = nil) {
        for thread in (restoredThreads ?? store.threads).sorted(by: { $0.id.uuidString < $1.id.uuidString }) {
            let identity = thread.runtimeDescriptor.identity
            guard slots.count < Self.maximumSavedRoutesInProcess, slots[identity] == nil,
                  let selected = try? choice(for: thread) else { continue }
            if selected.use != .concurrentText { slots[identity] = .primary }
            else if let target = try? chooseSlot(for: thread, choice: selected) {
                slots[identity] = target
            }
        }
        revision &+= 1
    }

    func route(for thread: ChatThread, library: ModelLibrary) throws -> ChatModelRouteStamp {
        let selected = try choice(for: thread)
        return try routeStamp(for: thread, library: library, selected: selected)
    }

    private func routeStamp(for thread: ChatThread, library: ModelLibrary,
                            selected: ChatModelChoice?) throws -> ChatModelRouteStamp {
        let identity = thread.runtimeDescriptor.identity
        guard identity.scope != nil else { throw ChatModelRoutingError.unregisteredChat }
        let slot: Slot
        if selected == nil { slot = .primary }
        else if let assigned = slots[identity] { slot = assigned }
        else { throw ChatModelRoutingError.staleRoute }
        return .init(chat: identity, laneID: lane(slot).id,
            choiceRevision: selected?.revision, modelIdentifier: selected?.modelIdentifier ?? library.selectedModel?.id,
            libraryRevision: selected == nil ? library.selectionRevision : nil)
    }

    func lane(for stamp: ChatModelRouteStamp) throws -> Lane {
        if stamp.laneID == owners.primary.id { return owners.primary }
        if stamp.laneID == owners.secondary.id { return owners.secondary }
        throw ChatModelRoutingError.staleRoute
    }

    func validate(_ stamp: ChatModelRouteStamp, thread: ChatThread, library: ModelLibrary) throws {
        guard !owners.isClosing, try route(for: thread, library: library) == stamp else {
            throw ChatModelRoutingError.staleRoute
        }
    }

    /// Runs before either native load. A saved retrieval preference never turns
    /// a new legacy primary load into unaccounted resident weight.
    func validateLoading(_ stamp: ChatModelRouteStamp, thread: ChatThread, library: ModelLibrary) throws {
        try validate(stamp, thread: thread, library: library)
        let selected = try choice(for: thread)
        if selected?.use == .retrievalText {
            guard owners.isRetrievalTextMode, !owners.isComparisonMode,
                  stamp.laneID == owners.primary.id,
                  let model = try model(for: thread, library: library) else { throw ChatModelRoutingError.knowledgeNeedsSetup }
            try owners.validateModelRouteChange(slot: .primary, chat: stamp.chat, model: model,
                allowsConcurrentText: false, allowsRetrievalText: true)
        } else if owners.isRetrievalTextMode { throw ChatModelRoutingError.knowledgeNeedsSetup }
    }

    func validateLoaded(_ stamp: ChatModelRouteStamp, thread: ChatThread, library: ModelLibrary) throws {
        try validate(stamp, thread: thread, library: library)
        guard let identifier = stamp.modelIdentifier else { throw ChatModelRoutingError.unavailableModel }
        let selected = try choice(for: thread)
        let routedLane = try lane(for: stamp)
        guard let expected = try model(for: thread, library: library),
              let loaded = routedLane.runtime.engine.loadedModel,
              expected.hasSameRuntime(as: loaded) else { throw ChatModelRoutingError.staleRoute }
        if selected?.use == .concurrentText || selected?.use == .retrievalText {
            guard !thread.agentMode, !thread.councilEnabled, !thread.projectContextEnabled,
                  routedLane.runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
                  routedLane.runtime.computerUse.target(for: thread.runtimeDescriptor) == nil else {
                throw ChatModelRoutingError.concurrentTextOnly
            }
        }
        try owners.validateRoutedModelEntry(slot: routedLane.slot, modelIdentifier: identifier,
            allowsConcurrentText: selected?.use == .concurrentText,
            allowsRetrievalText: selected?.use == .retrievalText)
    }

    /// Both choices have already saved. This synchronous, unloaded-only owner
    /// transition neither changes their settings nor unloads a running model.
    func beginComparison(library: ModelLibrary) throws {
        var models: [Slot: DiscoveredModel] = [:]
        for thread in store.threads {
            guard let selected = try choice(for: thread), selected.use == .concurrentText else { continue }
            guard slots[thread.runtimeDescriptor.identity] != nil else { continue }
            let stamp = try route(for: thread, library: library)
            let slot = try lane(for: stamp).slot
            guard let candidate = try model(for: thread, library: library) else {
                throw ChatModelRoutingError.unavailableModel
            }
            if let existing = models[slot], existing.id != candidate.id { throw ChatModelRoutingError.noFreeLane }
            models[slot] = candidate
        }
        guard models.count == 2 else { throw ChatModelRoutingError.noFreeLane }
        try owners.enterComparisonMode(models: models)
    }

    func installControllerAdmission(library: ModelLibrary) {
        for slot in Slot.allCases {
            let owned = lane(slot)
            let laneID = owned.id
            owned.controller.modelRouting = ChatControllerModelRouting(
                authorize: { [weak self, weak library, weak runtime = owned.runtime] thread, actualRuntime, queued, resuming, attachments in
                    guard let self, let library, let runtime, actualRuntime === runtime,
                          let stamp = try? self.route(for: thread, library: library), stamp.laneID == laneID else { return false }
                    let selected: ChatModelChoice?
                    do { selected = try self.choice(for: thread) } catch { return false }
                    if selected?.use == .concurrentText && attachments { return false }
                    if let resuming {
                        guard self.permitsResume(thread: thread, laneID: laneID, record: resuming),
                              runtime.engine.loadedModel?.id == resuming.modelIdentifier,
                              let actualModel = runtime.engine.loadedModel?.id,
                              (try? self.owners.validateRoutedModelEntry(slot: slot, modelIdentifier: actualModel,
                                  allowsConcurrentText: false)) != nil else { return false }
                    } else if (try? self.validateLoaded(stamp, thread: thread, library: library)) == nil { return false }
                    if let queued {
                        guard queued.matchesModelRoute(stamp) else { return false }
                    }
                    return true
                },
                prepareResume: { [weak self, weak runtime = owned.runtime] thread, actualRuntime, record in
                    guard let self, let runtime, actualRuntime === runtime else { return false }
                    return self.permitsResume(thread: thread, laneID: laneID, record: record)
                },
                queueChoice: { [weak self] thread in
                    guard let self else { throw ChatModelRoutingError.staleRoute }
                    return try self.choice(for: thread)
                }, handoffAdmission: { [weak self, weak runtime = owned.runtime] thread, actualRuntime, record, model in
                    guard let self, let runtime, actualRuntime === runtime,
                          self.permitsResume(thread: thread, laneID: laneID, record: record),
                          (self.slots[thread.runtimeDescriptor.identity] ?? .primary) == .primary,
                          (try? self.owners.validateModelRouteChange(slot: .primary,
                            chat: thread.runtimeDescriptor.identity, model: model,
                            allowsConcurrentText: false, allowsRetrievalText: false)) != nil else { return false }
                    return true
                }, handoffCommitted: { [weak self] in self?.revision &+= 1 },
                routeStamp: { [weak self, weak library] thread in
                    guard let self, let library else { throw ChatModelRoutingError.staleRoute }
                    return try self.route(for: thread, library: library)
                }, selectedModel: { [weak self, weak library] thread in
                    guard let self, let library else { throw ChatModelRoutingError.staleRoute }
                    return try self.model(for: thread, library: library)
                })
        }
    }

    private func permitsResume(thread: ChatThread, laneID: UUID, record: AgentRunRecord) -> Bool {
        guard record.thread === thread, laneID == owners.primary.id,
              !owners.isComparisonMode, !owners.isRetrievalTextMode else { return false }
        do {
            let selected = try choice(for: thread)
            return selected == nil || (selected?.use == .single && selected?.modelIdentifier == record.modelIdentifier)
        } catch { return false }
    }

    func pendingApproval(library: ModelLibrary) -> RoutedApproval? {
        for slot in Slot.allCases {
            let origin = lane(slot)
            guard let request = origin.controller.pendingApproval,
                  !origin.controller.offersFirstCommandChoice(for: request),
                  let identity = origin.controller.approvalOriginIdentity(for: request),
                  let thread = store.threads.first(where: { $0.runtimeDescriptor.identity == identity }),
                  let reference = try? store.persistence.reference(to: thread, operation: "bind approval origin"),
                  let stamp = try? route(for: thread, library: library), stamp.laneID == origin.id else { continue }
            return RoutedApproval(stamp: stamp, request: request, controller: origin.controller,
                runtime: origin.runtime, isCurrent: { [weak self, weak controller = origin.controller] in
                    guard let self, let controller, let current = try? reference.resolve(),
                          controller.pendingApproval === request,
                          controller.approvalOriginIdentity(for: request) == stamp.chat else { return false }
                    let selected: ChatModelChoice?
                    do { selected = try self.choice(for: current) } catch { return false }
                    guard current.runtimeDescriptor.identity == stamp.chat,
                          selected?.revision == stamp.choiceRevision,
                          (self.slots[stamp.chat] ?? .primary) == slot else { return false }
                    return true
                })
        }
        return nil
    }

    private struct PreparedSelection {
        let next: ChatModelChoice
        let target: Slot
        let origin: Lane, destination: Lane
        let affected: [RuntimeCoordinator]
        let resetsMode: Bool
    }

    /// The menu and action use the same read-only admission. No settings or
    /// transient authority change while computing a visible disabled reason.
    func validateComposerSelection(_ mode: ComposerWorkMode, model: DiscoveredModel, for thread: ChatThread) throws {
        if mode == .computer, try computerAppToRestore(model, for: thread) != nil { return }
        _ = try prepareSelection(model, use: mode.modelUse, for: thread, composerMode: mode)
    }

    private func computerAppToRestore(_ model: DiscoveredModel, for thread: ChatThread) throws -> AgentRuntime.ComputerAppBinding? {
        guard let binding = try? ChatModelRoutingPolicy.savedComputerApp(for: .computer, modelIdentifier: model.id, in: thread)
        else { return nil }
        if let selected = try choice(for: thread) {
            guard selected.use == .single, selected.modelIdentifier == model.id,
                  selected.format == model.packageFormat, selected.prefersExternalEngine != true else {
                return nil
            }
        }
        try ComposerWorkMode.computer.validate(model: model)
        let primary = owners.primary
        guard !owners.isClosing, primary.runtime.canStartMemorySave, !primary.controller.isGenerating,
              primary.controller.pendingApproval == nil, !primary.runtime.computerApps.isRunning else {
            throw ChatModelRoutingError.busy
        }
        return binding
    }

    private func prepareSelection(_ model: DiscoveredModel, use: ChatModelChoice.Use,
                                  for thread: ChatThread, preparingQueuedTurn: QueuedTurn? = nil,
                                  switchToChat: Bool = false, composerMode: ComposerWorkMode? = nil) throws -> PreparedSelection {
        guard !owners.isClosing, model.canLoadInChat else { throw ChatModelRoutingError.unavailableModel }
        _ = try store.persistence.reference(to: thread, operation: "select chat model")
        let identity = thread.runtimeDescriptor.identity
        guard identity.scope != nil else { throw ChatModelRoutingError.unregisteredChat }
        guard slots[identity] != nil || slots.count < Self.maximumSavedRoutesInProcess else {
            throw ChatModelRoutingError.noFreeLane
        }
        let resetsMode = switchToChat && model.externalEngine != nil && use == .single
        if let composerMode {
            guard composerMode.modelUse == use, preparingQueuedTurn == nil else { throw ChatModelRoutingError.invalidChoice }
            try composerMode.validate(model: model)
        }
        if model.externalEngine != nil, !resetsMode {
            guard use == .single, !(composerMode.map { $0 == .agent } ?? thread.agentMode) || model.externalEngine?.agent != nil,
                  !(composerMode.map { $0 == .council } ?? thread.councilEnabled),
                  composerMode != nil || (owners.primary.runtime.computerApps.access(for: thread.runtimeDescriptor) == nil
                    && owners.primary.runtime.computerUse.target(for: thread.runtimeDescriptor) == nil)
            else { throw RuntimeCoordinator.LoadError.failed(ExternalAgentProtocol.projectOnly) }
        }
        let next = try ChatModelChoice(model: model, use: use)
        let target = try chooseSlot(for: thread, choice: next)
        let oldSlot = slots[identity] ?? .primary
        let origin = lane(oldSlot), destination = lane(target)
        guard !origin.runtime.runtimeOperationActive, !origin.controller.isGenerating,
              origin.controller.pendingApproval == nil,
              !destination.runtime.runtimeOperationActive, !destination.controller.isGenerating,
              destination.controller.pendingApproval == nil else { throw ChatModelRoutingError.busy }
        guard !ChatModelRoutingPolicy.hasBlockingSavedTask(in: thread) else {
            throw ChatModelRoutingError.savedTaskNeedsOriginalModel
        }
        if use != .single, composerMode == nil {
            guard !thread.agentMode, !thread.councilEnabled, !thread.projectContextEnabled,
                  origin.runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
                  origin.runtime.computerUse.target(for: thread.runtimeDescriptor) == nil else {
                throw ChatModelRoutingError.concurrentTextOnly
            }
        }
        try owners.validateModelRouteChange(slot: target, chat: identity, model: model,
            allowsConcurrentText: use == .concurrentText, allowsRetrievalText: use == .retrievalText,
            prospectiveAgentMode: composerMode.map { $0 == .agent })
        let routeRuntimes = origin.id == destination.id ? [origin.runtime] : [origin.runtime, destination.runtime]
        let affected = composerMode == nil ? routeRuntimes : [owners.primary.runtime, owners.secondary.runtime].filter { candidate in
            routeRuntimes.contains { $0 === candidate }
                || candidate.computerApps.access(for: thread.runtimeDescriptor) != nil
                || candidate.computerUse.target(for: thread.runtimeDescriptor) != nil
        }
        if composerMode != nil {
            guard affected.allSatisfy({ $0.canStartMemorySave && !$0.computerApps.isRunning }) else {
                throw ChatModelRoutingError.busy
            }
        }
        return .init(next: next, target: target, origin: origin, destination: destination, affected: affected, resetsMode: resetsMode)
    }

    func select(_ model: DiscoveredModel, use: ChatModelChoice.Use,
                for thread: ChatThread, preparingQueuedTurn: QueuedTurn? = nil,
                switchToChat: Bool = false, composerMode: ComposerWorkMode? = nil,
                application: ComputerAppChoice? = nil, comparisonPair: ComparisonConfiguration? = nil) throws {
        if composerMode == .computer, use == .single, preparingQueuedTurn == nil, !switchToChat, comparisonPair == nil,
           let binding = try computerAppToRestore(model, for: thread) {
            try ChatModelRoutingPolicy.restoreComputerApp(application, matching: binding, for: thread,
                using: owners.primary.runtime.computerApps)
            return
        }
        let comparisonData = try comparisonPair.map { pair in
            guard composerMode == .comparison else { throw ChatModelRoutingError.invalidChoice }
            try pair.validate()
            let data = try JSONEncoder().encode(pair)
            guard data.count <= 20_480 else { throw ChatModelRoutingError.invalidChoice }
            return data
        }
        let prepared = try prepareSelection(model, use: use, for: thread, preparingQueuedTurn: preparingQueuedTurn,
            switchToChat: switchToChat, composerMode: composerMode)
        let next = prepared.next, target = prepared.target
        let origin = prepared.origin, destination = prepared.destination
        let affected = prepared.affected, resetsMode = prepared.resetsMode
        let identity = thread.runtimeDescriptor.identity
        // Explicit picker selection may reduce authority to text chat. Queued
        // tasks and restoration never opt in to changing their saved mode.
        func saveChoice() throws {
            try store.saveModelChoice(next, for: thread, preparingQueuedTurn: preparingQueuedTurn,
                                  switchToChat: resetsMode,
                                  resetAgentAccess: model.externalEngine != nil && preparingQueuedTurn == nil,
                                  settingsChange: composerMode.map { mode in { thread in
                                      mode.apply(to: thread, model: model)
                                      if let comparisonData { thread.comparisonConfigurationData = comparisonData }
                                  } }) {
                if use == .concurrentText {
                    // A newly selected package may replace an idle process route;
                    // other saved choices are retained and become unavailable
                    // until explicitly selected again, never silently converted.
                    for other in store.threads where other.runtimeDescriptor.identity != identity {
                        let otherID = other.runtimeDescriptor.identity
                        if slots[otherID] == target,
                           let choice = try? self.choice(for: other), choice.use == .concurrentText,
                           choice.modelIdentifier != next.modelIdentifier { slots[otherID] = nil }
                    }
                }
                slots[identity] = target
                revision &+= 1
                if composerMode != nil {
                    for runtime in affected { runtime.computerUse.disarm(for: thread.runtimeDescriptor) }
                }
                for runtime in affected { runtime.invalidateSession(for: thread.runtimeDescriptor) }
            }
        }
        if composerMode == .computer {
            guard let application else { throw ComputerAppAccessError.unavailable }
            // Single-model Computer always belongs to primary, even when the
            // chooser was opened in a conversation routed to the other lane.
            try destination.runtime.computerApps.allow(application, for: thread.runtimeDescriptor, persist: saveChoice)
            for runtime in affected where runtime !== destination.runtime {
                try runtime.computerApps.revoke(for: thread.runtimeDescriptor)
            }
        } else if composerMode != nil {
            // Explicitly leaving an app revokes by grant presence, including
            // pure Computer chats whose persisted Agent/Council flags are off.
            func revokeAndSave(_ remaining: ArraySlice<RuntimeCoordinator>) throws {
                guard let runtime = remaining.first else { return try saveChoice() }
                guard runtime.computerApps.access(for: thread.runtimeDescriptor) != nil else {
                    return try revokeAndSave(remaining.dropFirst())
                }
                try ChatModeSettingsPersistence.changingProjectAccess(for: thread, store: store,
                    coordinator: runtime.computerApps, invalidateSession: {
                        runtime.computerUse.disarm(for: thread.runtimeDescriptor)
                        runtime.invalidateSession(for: thread.runtimeDescriptor)
                    }, change: { try revokeAndSave(remaining.dropFirst()) })
            }
            try revokeAndSave(affected[...])
        } else if resetsMode {
            try ChatModeSettingsPersistence.changingProjectAccess(for: thread, store: store,
                coordinator: origin.runtime.computerApps, invalidateSession: {
                    origin.runtime.computerUse.disarm(for: thread.runtimeDescriptor)
                    origin.runtime.invalidateSession(for: thread.runtimeDescriptor)
                }, change: saveChoice)
        } else {
            try saveChoice()
        }
    }

    private func chooseSlot(for thread: ChatThread, choice: ChatModelChoice) throws -> Slot {
        if choice.use != .concurrentText { return .primary }
        let identity = thread.runtimeDescriptor.identity
        var packages: [Slot: Set<String>] = [:]
        for other in store.threads where other.runtimeDescriptor.identity != identity {
            guard let otherChoice = try self.choice(for: other),
                  otherChoice.use == .concurrentText,
                  let slot = slots[other.runtimeDescriptor.identity] else { continue }
            packages[slot, default: []].insert(otherChoice.modelIdentifier)
        }
        for slot in Slot.allCases {
            if packages[slot] == Set([choice.modelIdentifier]) { return slot }
        }
        for slot in Slot.allCases {
            let candidate = lane(slot)
            if packages[slot, default: []].isEmpty,
               candidate.runtime.engine.loadedModel == nil,
               !candidate.runtime.runtimeOperationActive,
               !candidate.controller.isGenerating { return slot }
        }
        // An explicit new choice can replace this chat's idle unloaded lane.
        if let previous = slots[identity] {
            let candidate = lane(previous)
            if candidate.runtime.engine.isModelLifecycleFullyReleased,
               !candidate.runtime.runtimeOperationActive, !candidate.controller.isGenerating {
                return previous
            }
        }
        throw ChatModelRoutingError.noFreeLane
    }

    /// A scheduling hint from the already-owned graph, not an admission grant.
    /// Avoid resolving every conversation through SwiftData on each idle tick.
    /// Send/Resume still resolve the registered owner and validate the current
    /// route immediately before loading, spending a retry or claiming a queue.
    func queuedThreads(for slot: Slot, library: ModelLibrary) -> [ChatThread] {
        guard !owners.isClosing else { return [] }
        let laneID = lane(slot).id
        return store.threads.filter { thread in
            guard !thread.isDeleted else { return false }
            do {
                let selected = try ChatModelChoice.decode(thread.modelChoiceData)
                return try routeStamp(for: thread, library: library, selected: selected).laneID == laneID
            } catch { return false }
        }
    }

    func removeDeleted(_ identities: [ChatRuntimeIdentity]) {
        for identity in identities { slots[identity] = nil }
        revision &+= 1
    }
}

/// One envelope remains tied to one request and one owner while the sheet is
/// visible. Dismissing another sheet cannot resolve a replacement request.
@MainActor
final class RoutedApproval: Identifiable {
    let id: UUID
    let stamp: ChatModelRouteStamp
    let request: ApprovalRequest
    private let controller: ChatController
    private let runtime: RuntimeCoordinator
    private let isCurrent: @MainActor () -> Bool

    init(stamp: ChatModelRouteStamp, request: ApprovalRequest, controller: ChatController,
         runtime: RuntimeCoordinator, isCurrent: @escaping @MainActor () -> Bool) {
        id = request.id
        self.stamp = stamp
        self.request = request
        self.controller = controller
        self.runtime = runtime
        self.isCurrent = isCurrent
    }

    var isPending: Bool { controller.pendingApproval === request }
    var canPause: Bool { isCurrent() && controller.canPauseTask(for: request) }
    func respond(approved: Bool, allowAll: Bool = false) {
        controller.respond(to: request, approved: approved && isCurrent(),
            allowAll: allowAll && isCurrent())
    }
    func decline(instruction: String) {
        guard isCurrent() else {
            controller.respond(to: request, approved: false)
            return
        }
        controller.decline(to: request, instruction: instruction)
    }
    func pause() async -> Bool {
        guard canPause else { return false }
        return await controller.pauseTaskAndWait(for: request, using: runtime)
    }
}

private struct ChatModelRoutingEnvironmentKey: EnvironmentKey {
    static let defaultValue: ChatModelRouting? = nil
}
private struct ModelComparisonUnavailableEnvironmentKey: EnvironmentKey {
    static let defaultValue: String? = nil
}
extension EnvironmentValues {
    var modelComparisonUnavailableReason: String? {
        get { self[ModelComparisonUnavailableEnvironmentKey.self] }
        set { self[ModelComparisonUnavailableEnvironmentKey.self] = newValue }
    }
    var chatModelRouting: ChatModelRouting? {
        get { self[ChatModelRoutingEnvironmentKey.self] }
        set { self[ChatModelRoutingEnvironmentKey.self] = newValue }
    }
}

extension ChatModelRouting {
    func selectComparisonSide(_ model: DiscoveredModel, side: Int, for thread: ChatThread, library: ModelLibrary) throws {
        guard side == 0 || side == 1 else { throw ChatModelRoutingError.invalidChoice }
        var pair = (try? ComparisonConfiguration.decode(thread.comparisonConfigurationData)) ?? .init()
        let selected = try ChatModelChoice(model: model, use: .single)
        if side == 0 { pair.left = selected } else { pair.right = selected }
        pair.revision = UUID()
        let primary: DiscoveredModel
        if let left = pair.left {
            guard let candidate = library.models.first(where: { $0.id == left.modelIdentifier && $0.packageFormat == left.format }) else {
                throw ChatModelRoutingError.unavailableModel
            }
            primary = left.prefersExternalEngine == true ? try candidate.selectingExternalFallback() : candidate
        } else { primary = model }
        try select(primary, use: .single, for: thread, composerMode: .comparison, comparisonPair: pair)
    }

    @discardableResult
    func startComparison(prompt: String, in thread: ChatThread, library: ModelLibrary) throws -> Bool {
        let pair = try ComparisonConfiguration.decode(thread.comparisonConfigurationData)
        let models = try pair.models(in: library)
        let stamp = try route(for: thread, library: library)
        guard stamp.laneID == owners.primary.id, thread.comparisonEnabledStorage == true,
              !thread.agentMode, !thread.councilEnabled, !thread.projectContextEnabled,
              models[0].id == stamp.modelIdentifier,
              !owners.isComparisonMode, !owners.isRetrievalTextMode else { throw ChatModelRoutingError.staleRoute }
        let runtime = owners.primary.runtime
        guard runtime.canStartMemorySave, !owners.primary.controller.isGenerating,
              runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
              runtime.computerUse.target(for: thread.runtimeDescriptor) == nil else { throw ChatModelRoutingError.busy }
        return owners.primary.controller.sendComparison(prompt: prompt, pair: pair, models: models, in: thread, runtime: runtime)
    }

    /// The same start for a request a schedule queued in a chat the scheduler
    /// has already set up for its comparison: the composer's checks, then the
    /// two-model run with the queue's claim saved in its first transaction.
    @discardableResult
    func startScheduledComparison(_ turn: QueuedTurn, in thread: ChatThread, library: ModelLibrary,
                                  prepared: ScheduledRequestPolicy.PreparedQueueExecution) throws -> Bool {
        let pair = try ComparisonConfiguration.decode(thread.comparisonConfigurationData)
        let models = try pair.models(in: library)
        let stamp = try route(for: thread, library: library)
        guard stamp.laneID == owners.primary.id, thread.comparisonEnabledStorage == true,
              !thread.agentMode, !thread.councilEnabled, !thread.projectContextEnabled,
              models[0].id == stamp.modelIdentifier, turn.matchesModelRoute(stamp),
              !owners.isComparisonMode, !owners.isRetrievalTextMode else { throw ChatModelRoutingError.staleRoute }
        let runtime = owners.primary.runtime
        guard runtime.canStartMemorySave, !owners.primary.controller.isGenerating,
              runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
              runtime.computerUse.target(for: thread.runtimeDescriptor) == nil else { throw ChatModelRoutingError.busy }
        return owners.primary.controller.sendComparison(prompt: turn.prompt, pair: pair, models: models, in: thread,
            runtime: runtime, consumingQueuedTurn: turn, preparedScheduledExecution: prepared)
    }
}
