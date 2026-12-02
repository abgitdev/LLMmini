import Foundation
import Observation
import SwiftUI

/// App composition only. The Models owner retains persistence and the encoder
/// actor retains/join its actual native work; this object holds each caller task.
@MainActor
@Observable
final class KnowledgeApplicationCoordinator {
    private let store: ChatStore
    private let owners: DualModelRuntimeOwners
    private let routing: ChatModelRouting
    private let library: ModelLibrary
    let coordinator: KnowledgeOwnerCoordinator
    let sourceFolderAccess = ProjectProtectedFolderAccess()
    private(set) var revision: UInt64 = 0
    private(set) var configurationBusy = false
    private(set) var workChat: ChatRuntimeIdentity?
    @ObservationIgnored private var work: (UUID, Task<WorkResult, Error>)?
    @ObservationIgnored private var inspection: (UUID, Task<KnowledgeEmbeddingPackage, Error>)?
    private var closing = false
    private var updateAdmissionCount = 0
    func suspendUpdateAdmission() { updateAdmissionCount += 1; requestCancellation() }
    func resumeUpdateAdmission() { updateAdmissionCount = max(0, updateAdmissionCount - 1) }
    private enum WorkResult: Sendable { case refreshed, receipt(KnowledgeRetrievalReceipt) }
    private var previews: [UUID: (chat: ChatRuntimeIdentity, task: Task<KnowledgePreview, Error>)] = [:]
    private var previewAdmissionSuspensions = 0
    private struct PreviewCompletionWaiter {
        let id: UUID
        let ids: Set<UUID>
        let continuation: CheckedContinuation<Void, Never>
    }
    @ObservationIgnored private var previewCompletionWaiters: [PreviewCompletionWaiter] = []
#if DEBUG
    var _previewCompletionWaiterCountForTesting: Int { previewCompletionWaiters.count }
#endif
    var hasActiveWork: Bool { work != nil || inspection != nil || !previews.isEmpty || coordinator.hasActiveSourceWork }
    var busy: Bool { updateAdmissionCount > 0 || configurationBusy || hasActiveWork || closing }

    init(store: ChatStore, owners: DualModelRuntimeOwners, routing: ChatModelRouting,
         library: ModelLibrary, localDirectory: URL?,
         observeSourceWork: @escaping @Sendable (String) throws -> Void = { _ in }) throws {
        self.store = store; self.owners = owners; self.routing = routing; self.library = library
        let local = try localDirectory.map { try KnowledgeIndexDatabase(storage: .local, ownedDirectory: $0) }
        let temporary = try KnowledgeIndexDatabase(storage: .temporary)
        let left = owners.primary.runtime, right = owners.secondary.runtime
        coordinator = try KnowledgeOwnerCoordinator(store: store, local: local, temporary: temporary,
            encoder: KnowledgeEncoderService(admission: owners.encoderMemoryBridge), invalidateSessions: {
                [weak left, weak right] in left?.invalidateAllSessions(); right?.invalidateAllSessions()
            }, observeSourceWork: observeSourceWork)
        do {
            try owners.bindKnowledgeLifecycle(.init(hasActiveWork: { [weak self] in self?.hasActiveWork == true },
                requestCancellation: { [weak self] in self?.requestCancellation() },
                shutdownAfterCancellation: { [weak self] in try await self?.shutdown() }))
            try store.bindKnowledgeDeletion { [weak self] identities in
                guard let self, !self.hasActiveWork, !self.configurationBusy, !self.closing else { throw KnowledgeError.busy }
                for identity in identities { try self.coordinator.eraseForDeletedChat(identity) }
                self.revision &+= 1
            }
            try store.bindKnowledgeEraseAll { [weak self] in
                guard let self, !self.hasActiveWork, !self.configurationBusy, !self.closing else { throw KnowledgeError.busy }
                try self.coordinator.eraseAll()
                self.revision &+= 1
            }
        } catch {
            try temporary.closeAfterJoin(); try local?.closeAfterJoin(); throw error
        }
        owners.primary.controller.knowledge = .init(prepare: { [weak self] chat, runID, query, hasDocumentContext in
            guard let self else { throw KnowledgeError.unavailable }
            // Attached documents already have a frozen, bounded text context.
            // They do not require an unrelated source-folder index.
            if hasDocumentContext { return nil }
            return try await self.prepare(chat: chat, runID: runID, query: query)
        })
        // Secondary never borrows the primary's Knowledge owner or encoder lease.
        owners.secondary.controller.knowledge = .init(prepare: { _, _, _, _ in nil })
    }

    func storage(_ chat: ChatRuntimeIdentity) throws -> KnowledgeStorage { try store.knowledgeStorage(for: chat) }
    func state(_ chat: ChatRuntimeIdentity) throws -> KnowledgeStoredState { try coordinator.state(for: chat) }
    func preview(reference: KnowledgeCitationReference, citationID: String,
                 for chat: ChatRuntimeIdentity) async throws -> KnowledgePreview {
        try Task.checkCancellation()
        guard !closing, updateAdmissionCount == 0, !configurationBusy,
              previewAdmissionSuspensions == 0 else { throw KnowledgeError.busy }
        let id = UUID(), owner = coordinator
        let task = Task { @MainActor in
            try Task.checkCancellation()
            return try await owner.preview(reference: reference, citationID: citationID, for: chat)
        }
        previews[id] = (chat, task)
        defer { finishPreview(id) }
        let result = try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
        try Task.checkCancellation()
        guard !task.isCancelled, !closing, updateAdmissionCount == 0, !configurationBusy else { throw KnowledgeError.stale }
        return result
    }
    private func finishPreview(_ id: UUID) {
        previews.removeValue(forKey: id)
        let active = Set(previews.keys)
        let ready = previewCompletionWaiters.filter { $0.ids.isDisjoint(with: active) }
        previewCompletionWaiters.removeAll { $0.ids.isDisjoint(with: active) }
        for waiter in ready { waiter.continuation.resume() }
    }
    private func cancelPreviewCompletionWaiter(_ id: UUID) {
        guard let index = previewCompletionWaiters.firstIndex(where: { $0.id == id }) else { return }
        previewCompletionWaiters.remove(at: index).continuation.resume()
    }
    private func waitForPreviewCompletion(_ ids: Set<UUID>, cancellableID: UUID? = nil) async {
        if cancellableID != nil, Task.isCancelled { return }
        guard !ids.isDisjoint(with: previews.keys) else { return }
        await withCheckedContinuation {
            previewCompletionWaiters.append(.init(id: cancellableID ?? UUID(), ids: ids, continuation: $0))
        }
    }
    private func waitForPreviews() async throws {
        try Task.checkCancellation()
        previewAdmissionSuspensions += 1
        defer { previewAdmissionSuspensions -= 1 }
        let id = UUID(), currentPreviews = Set(previews.keys)
        await withTaskCancellationHandler {
            await waitForPreviewCompletion(currentPreviews, cancellableID: id)
        } onCancel: {
            Task { @MainActor [weak self] in self?.cancelPreviewCompletionWaiter(id) }
        }
        try Task.checkCancellation()
    }
    private func requireIdle() throws {
        guard !busy, !owners.anyRuntimeOperationActive,
              !owners.primary.runtime.runSupervisor.hasActiveRun,
              !owners.secondary.runtime.runSupervisor.hasActiveRun,
              !owners.primary.controller.isGenerating, !owners.secondary.controller.isGenerating else { throw KnowledgeError.busy }
    }
    func selectFolder(_ url: URL, chat: ChatRuntimeIdentity) throws {
        try requireIdle(); _ = try coordinator.selectFolder(url, for: chat); revision &+= 1
    }
    func requestSourceFolderAccess(_ url: URL) async throws {
        guard url.llminiBeginWorkspaceAccess() else { throw KnowledgeError.unavailable }
        defer { url.llminiEndWorkspaceAccess() }
        try await sourceFolderAccess.requestSourceFolder(url)
    }
    func selectLexical(chat: ChatRuntimeIdentity) throws {
        try requireIdle()
        guard !owners.isRetrievalTextMode else { throw KnowledgeError.busy }
        try coordinator.selectLexical(for: chat); revision &+= 1
    }
    func deleteIndex(chat: ChatRuntimeIdentity) throws {
        try requireIdle(); try coordinator.deleteIndex(for: chat); revision &+= 1
    }
    func removeFolder(chat: ChatRuntimeIdentity) throws {
        try requireIdle(); try coordinator.removeFolder(for: chat); revision &+= 1
    }
    func selectEncoder(_ url: URL, chat: ChatRuntimeIdentity) async throws {
        try requireIdle()
        // Changing the package is an explicit unloaded-only reconfiguration.
        guard !owners.isComparisonMode, !owners.isRetrievalTextMode else { throw KnowledgeError.busy }
        let old = try state(chat)
        guard url.llminiBeginWorkspaceAccess() else { throw KnowledgeError.unavailable }
        defer { url.llminiEndWorkspaceAccess() }
        let bookmark = try url.bookmarkData(options: WorkspaceBookmarkPolicy.creationOptions,
            includingResourceValuesForKeys: nil, relativeTo: nil)
        let id = UUID()
        let task = Task.detached(priority: .userInitiated) { try KnowledgeEmbeddingPackage.inspect(selectedURL: url) }
        inspection = (id, task)
        defer { if inspection?.0 == id { inspection = nil } }
        let package = try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
        try Task.checkCancellation(); guard !closing, updateAdmissionCount == 0, inspection?.0 == id else { throw KnowledgeError.stale }
        try coordinator.commitEncoderSelection(.init(id: UUID(), package: package, bookmark: bookmark), for: chat,
            expectedBindingRevision: old.binding?.revision, expectedGenerationID: old.generation?.id,
            expectedEncoderID: old.encoderSelection?.id)
        revision &+= 1
    }

    func needsSourceFolder(for chat: ChatRuntimeIdentity) throws -> Bool {
        try state(chat).binding == nil
    }

    /// The ordinary Send path configures retrieval before its normal model load.
    /// An attached document supplies its own source and needs no folder selection.
    func prepareSubmission(for thread: ChatThread, hasDocumentContext: Bool) async throws {
        guard (try routing.choice(for: thread))?.use == .retrievalText else {
            try await prepareForOrdinaryConversation()
            return
        }
        if !hasDocumentContext, try needsSourceFolder(for: thread.runtimeDescriptor.identity) {
            throw KnowledgeError.unavailable
        }
        try await configureAnswerModel(for: thread)
    }

    /// Selection may change while another chat is running. The shell retries
    /// this preparation when its owner becomes idle; it never stops that run.
    var canPrepareForOrdinaryConversation: Bool {
        guard owners.isRetrievalTextMode else { return false }
        do { try requireIdle(); return true } catch { return false }
    }

    func prepareForOrdinaryConversation() async throws {
        guard owners.isRetrievalTextMode else { return }
        try await disable()
    }

    func prepareConversationSelection(for threads: [ChatThread]) async throws {
        guard owners.isRetrievalTextMode, !threads.isEmpty else { return }
        for thread in threads {
            if try routing.choice(for: thread)?.use == .retrievalText { return }
        }
        try await prepareForOrdinaryConversation()
    }

    /// A visible row may offer a joined mode exit. This is read-only planning;
    /// the actual selection still passes the unchanged owner memory fence.
    func validateComposerSelection(_ mode: ComposerWorkMode, model: DiscoveredModel, for thread: ChatThread) throws {
        do { try routing.validateComposerSelection(mode, model: model, for: thread) }
        catch ManagedModelMemoryError.staleLease {
            guard mode.modelUse == .single, owners.isRetrievalTextMode else { throw ManagedModelMemoryError.staleLease }
            try requireIdle()
        }
    }

    func selectComposerMode(_ mode: ComposerWorkMode, for thread: ChatThread, runtime: RuntimeCoordinator) async throws {
        guard let model = try routing.model(for: thread, library: library) else { throw ChatModelRoutingError.unavailableModel }
        try validateComposerSelection(mode, model: model, for: thread)
        if mode.modelUse == .single { try await prepareForOrdinaryConversation() }
        try Task.checkCancellation()
        try ComposerWorkModeSelection.select(mode, thread: thread, runtime: runtime, store: store, routing: routing, library: library)
    }

    private func configureAnswerModel(for thread: ChatThread) async throws {
        // Source previews are read-only and finish before model setup instead
        // of turning an ordinary Send into a transient busy failure.
        try await waitForPreviews()
        try requireIdle()
        guard !owners.isComparisonMode,
              let selected = try routing.choice(for: thread), selected.use == .retrievalText,
              let answer = try routing.model(for: thread, library: library) else { throw KnowledgeError.unavailable }
        let snapshot = try state(thread.runtimeDescriptor.identity)
        let encoder = snapshot.backend == .e5 ? snapshot.encoderSelection : nil
        guard snapshot.backend == .lexical || encoder != nil else { throw KnowledgeError.unavailable }
        let stamp = try routing.route(for: thread, library: library)
        configurationBusy = true; defer { configurationBusy = false }
        if !owners.matchesRetrievalConfiguration(answerModel: answer, encoderPackage: encoder?.package) {
            try await owners.primary.runtime.unload()
            try await owners.secondary.runtime.unload()
            try Task.checkCancellation(); guard updateAdmissionCount == 0 else { throw KnowledgeError.busy }; try routing.validate(stamp, thread: thread, library: library)
            guard try state(stamp.chat).backend == snapshot.backend, try state(stamp.chat).encoderSelection?.id == snapshot.encoderSelection?.id else { throw KnowledgeError.stale }
            if owners.isRetrievalTextMode { try owners.leaveRetrievalTextMode() }
            if let encoder {
                try encoder.withPackageAccess { package in
                    try package.revalidate()
                    try owners.enterRetrievalTextMode(answerModel: answer, encoderPackage: package)
                }
            } else { try owners.enterRetrievalTextMode(answerModel: answer) }
        }
        guard updateAdmissionCount == 0 else { throw KnowledgeError.busy }
        revision &+= 1
    }
    func enableAndLoad(for thread: ChatThread) async throws {
        try await configureAnswerModel(for: thread)
        let stamp = try routing.route(for: thread, library: library)
        try routing.validateLoading(stamp, thread: thread, library: library)
        guard let answer = try routing.model(for: thread, library: library) else { throw KnowledgeError.unavailable }
        if owners.primary.runtime.engine.loadedModel == nil { try await owners.primary.runtime.load(answer) }
        try Task.checkCancellation(); guard updateAdmissionCount == 0 else { throw KnowledgeError.busy }
        try routing.validateLoaded(stamp, thread: thread, library: library)
    }
    func disable() async throws {
        try requireIdle(); guard owners.isRetrievalTextMode else { return }
        configurationBusy = true; defer { configurationBusy = false }
        try await owners.primary.runtime.unload(); try Task.checkCancellation()
        guard updateAdmissionCount == 0 else { throw KnowledgeError.busy }
        try owners.leaveRetrievalTextMode(); revision &+= 1
    }
    func refresh(chat: ChatRuntimeIdentity) async throws {
        try requireIdle()
        let snapshot = try state(chat)
        if snapshot.backend == .e5 {
            let thread = try store.knowledgeThread(for: chat)
            guard let answer = try routing.model(for: thread, library: library),
                  owners.matchesRetrievalConfiguration(answerModel: answer, encoderPackage: snapshot.encoderSelection?.package) else { throw ChatModelRoutingError.knowledgeNeedsSetup }
        }
        let access = try coordinator.access(for: chat), owner = coordinator
        _ = try await perform(chat: chat) {
            try await access.binding.withSourceAccess { try await self.requestSourceFolderAccess($0) }
            if snapshot.backend == .lexical {
                _ = try await owner.refreshLexical(access); return .refreshed
            }
            guard let selection = snapshot.encoderSelection else { throw KnowledgeError.unavailable }
            return try await selection.withPackageAccess { package in
                _ = try await owner.refresh(access, package: package); return .refreshed
            }
        }
        revision &+= 1
    }
    private func prepare(chat: ChatRuntimeIdentity, runID: RunSupervisor.RunID,
                         query: String) async throws -> KnowledgePreparedPass? {
        let thread = try store.knowledgeThread(for: chat)
        guard (try routing.choice(for: thread))?.use == .retrievalText else { return nil }
        guard work == nil, inspection == nil, !configurationBusy, !closing, updateAdmissionCount == 0,
              owners.isRetrievalTextMode,
              owners.primary.runtime.runSupervisor.performIfRunning(runID, {}) else { throw KnowledgeError.busy }
        let snapshot = try state(chat)
        let selection = snapshot.backend == .e5 ? snapshot.encoderSelection : nil
        guard snapshot.backend == .lexical || snapshot.generation?.retrievalBackend == snapshot.backend,
              snapshot.backend == .lexical || selection != nil else { throw KnowledgeError.unavailable }
        guard let answer = try routing.model(for: thread, library: library),
              owners.matchesRetrievalConfiguration(answerModel: answer, encoderPackage: selection?.package) else { throw ChatModelRoutingError.knowledgeNeedsSetup }
        let stamp = try routing.route(for: thread, library: library)
        try routing.validateLoaded(stamp, thread: thread, library: library)
        var access = try coordinator.access(for: chat)
        let owner = coordinator
        if snapshot.backend == .lexical, snapshot.generation == nil {
            let initialAccess = access
            _ = try await perform(chat: chat) {
                try await initialAccess.binding.withSourceAccess { try await self.requestSourceFolderAccess($0) }
                _ = try await owner.refreshLexical(initialAccess) { count in
                    self.owners.primary.runtime.runSupervisor.performIfRunning(runID) {
                        self.owners.primary.controller.setRunActivity(.preparingFiles(.indexing(count)))
                    }
                }
                return .refreshed
            }
            revision &+= 1
            access = try coordinator.access(for: chat)
            try routing.validateLoaded(stamp, thread: thread, library: library)
        }
        let preparedAccess = access
        let result = try await perform(chat: chat) {
            if let selection {
                return try await selection.withPackageAccess { package in
                    .receipt(try await owner.retrieve(query, runID: runID.uuid, access: preparedAccess, package: package))
                }
            }
            return .receipt(try await owner.retrieveLexical(query, runID: runID.uuid, access: preparedAccess))
        }
        guard case .receipt(let receipt) = result else { throw KnowledgeError.corrupt }
        return try await makePass(receipt, access: access, selection: selection, stamp: stamp, runID: runID)
    }
    private func makePass(_ receipt: KnowledgeRetrievalReceipt, access: KnowledgeAccess,
        selection: KnowledgeEncoderSelection?, stamp: ChatModelRouteStamp, runID: RunSupervisor.RunID) async throws -> KnowledgePreparedPass {
        let sourceFence = try await validate(receipt, access: access, selection: selection, stamp: stamp, runID: runID)
        return .init(receipt: receipt, validatePreparedInput: { [weak self] in
            guard let self else { throw KnowledgeError.stale }
            _ = try await self.validate(receipt, access: access, selection: selection, stamp: stamp, runID: runID)
        }, validateSourceImmediatelyBeforeDispatch: sourceFence, reducingToHitCount: { [weak self] count in
            guard let self else { throw KnowledgeError.stale }
            return try await self.narrow(receipt, count: count, access: access, selection: selection, stamp: stamp, runID: runID)
        })
    }
    @discardableResult
    private func validate(_ receipt: KnowledgeRetrievalReceipt, access: KnowledgeAccess,
        selection: KnowledgeEncoderSelection?, stamp: ChatModelRouteStamp, runID: RunSupervisor.RunID) async throws -> @Sendable () throws -> Void {
        try validateAuthority(access: access, selection: selection, stamp: stamp, runID: runID)
        let fence = try await coordinator.validatePreparedReceipt(receipt, runID: runID.uuid, access: access)
        try validateAuthority(access: access, selection: selection, stamp: stamp, runID: runID)
        return fence
    }
    private func validateAuthority(access: KnowledgeAccess, selection: KnowledgeEncoderSelection?,
        stamp: ChatModelRouteStamp, runID: RunSupervisor.RunID) throws {
        try Task.checkCancellation()
        guard !closing, updateAdmissionCount == 0, !configurationBusy, work == nil,
              owners.primary.runtime.runSupervisor.performIfRunning(runID, {}),
              (try state(access.chat).backend == .lexical ? selection == nil : try state(access.chat).encoderSelection == selection) else { throw KnowledgeError.stale }
        let thread = try store.knowledgeThread(for: access.chat)
        try routing.validateLoaded(stamp, thread: thread, library: library)
    }
    private func narrow(_ receipt: KnowledgeRetrievalReceipt, count: Int, access: KnowledgeAccess,
        selection: KnowledgeEncoderSelection?, stamp: ChatModelRouteStamp, runID: RunSupervisor.RunID) async throws -> KnowledgePreparedPass {
        try await validate(receipt, access: access, selection: selection, stamp: stamp, runID: runID)
        let next = try await coordinator.narrowReceipt(receipt, hitCount: count, runID: runID.uuid, access: access)
        return try await makePass(next, access: access, selection: selection, stamp: stamp, runID: runID)
    }
    private func perform(chat: ChatRuntimeIdentity,
        _ operation: @escaping @MainActor () async throws -> WorkResult) async throws -> WorkResult {
        guard work == nil, !closing, updateAdmissionCount == 0 else { throw KnowledgeError.busy }
        let id = UUID(), task = Task { @MainActor in try await operation() }
        work = (id, task); workChat = chat
        defer { if work?.0 == id { work = nil; workChat = nil } }
        return try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
    }
    func requestCancellation() {
        work?.1.cancel(); inspection?.1.cancel()
        for preview in previews.values { preview.task.cancel() }
        coordinator.requestSourceCancellation(); sourceFolderAccess.cancelPendingRequest()
    }
    func cancelAndJoin(ifChat identities: Set<ChatRuntimeIdentity>? = nil) async {
        previewAdmissionSuspensions += 1
        defer { previewAdmissionSuspensions -= 1 }
        let joiningPreviews = previews.filter { identities == nil || identities!.contains($0.value.chat) }
        for preview in joiningPreviews.values { preview.task.cancel() }
        let joinsWork = identities == nil || workChat.map { identities!.contains($0) } != false
        if joinsWork {
            work?.1.cancel(); inspection?.1.cancel(); sourceFolderAccess.cancelPendingRequest()
        }
        await coordinator.cancelSourceWorkAndJoin(ifChat: identities)
        for preview in joiningPreviews.values { _ = await preview.task.result }
        await waitForPreviewCompletion(Set(joiningPreviews.keys))
        guard joinsWork else { return }
        await sourceFolderAccess.waitForRequests()
        if let (id, task) = work {
            _ = await task.result
            if work?.0 == id { work = nil; workChat = nil }
        }
        if let (id, task) = inspection {
            _ = await task.result
            if inspection?.0 == id { inspection = nil }
        }
    }
    private func shutdown() async throws {
        closing = true; await cancelAndJoin(); try await coordinator.shutdown()
    }
}

extension KnowledgeApplicationCoordinator {
    /// What the composer does for a Documents chat before it sends, done for
    /// a request a schedule queued: the folder the task names, the model that
    /// answers as Documents' own choice, and the runtime's Documents set-up.
    /// The folder is selected only when the chat reads another one, so an
    /// unchanged task keeps its index between runs.
    func prepareScheduledDocuments(thread: ChatThread, turn: QueuedTurn, choice: ChatModelChoice,
                                   folder: ScheduledTaskRunSettings.Documents,
                                   isCurrent: @escaping @MainActor () -> Bool) async throws {
        guard isCurrent() else { throw CancellationError() }
        let chat = thread.runtimeDescriptor.identity
        if try state(chat).binding?.root.path != folder.path {
            var stale = false
            let url = try URL(resolvingBookmarkData: folder.bookmark, options: WorkspaceBookmarkPolicy.resolutionOptions,
                              relativeTo: nil, bookmarkDataIsStale: &stale)
            guard WorkspaceRootValidator.normalizedURL(url).path == folder.path else {
                throw ScheduledTaskError.documentsNeedFolder
            }
            try selectFolder(url, chat: chat)
        }
        guard let model = library.models.first(where: {
            $0.id == choice.modelIdentifier && $0.packageFormat == choice.format && $0.isLoadable
        }) else { throw ScheduledTaskError.unavailableModel }
        let current = try routing.choice(for: thread)
        if current?.use != .retrievalText || current?.modelIdentifier != choice.modelIdentifier
            || current?.format != choice.format {
            try routing.select(model, use: .retrievalText, for: thread, composerMode: .documents)
        }
        guard let selected = try routing.choice(for: thread) else { throw ChatModelRoutingError.staleRoute }
        // Only this request is bound to the chat's Documents choice; other
        // queued input keeps the choice it was queued with.
        if !turn.matchesModelRoute(try routing.route(for: thread, library: library)) {
            try store.saveQueuedModelChoice(selected, for: turn, in: thread)
        }
        try await prepareSubmission(for: thread, hasDocumentContext: false)
        guard isCurrent() else { throw CancellationError() }
    }
}

private struct KnowledgeApplicationEnvironmentKey: EnvironmentKey {
    static let defaultValue: KnowledgeApplicationCoordinator? = nil
}
extension EnvironmentValues {
    var knowledgeApplication: KnowledgeApplicationCoordinator? {
        get { self[KnowledgeApplicationEnvironmentKey.self] }
        set { self[KnowledgeApplicationEnvironmentKey.self] = newValue }
    }
}
