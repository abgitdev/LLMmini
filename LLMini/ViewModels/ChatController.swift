import Foundation
import Observation
import CryptoKit
import SwiftData
import CoreImage
import AppKit

/// Ephemeral authority for one immediate transaction. Only the file input is
/// persisted; Queue and Resume acquire fresh owner/admission checks.
@MainActor
struct AttachmentAdmissionReceipt {
    let input: PreparedAttachmentInput
    let controller: ObjectIdentifier
    let thread: ObjectIdentifier
    let runtime: ObjectIdentifier
    let isCurrent: @MainActor () -> Bool
    var snapshot: AgentAttachmentSnapshot { input.snapshot }
    func matches(images: [URL], videos: [URL], documents: [URL]) -> Bool {
        isCurrent() && input.matches(images: images, videos: videos, documents: documents)
    }
    func permits(controller: ChatController, thread: ChatThread, runtime: RuntimeCoordinator) -> Bool {
        self.controller == ObjectIdentifier(controller) && self.thread == ObjectIdentifier(thread)
            && self.runtime == ObjectIdentifier(runtime) && isCurrent()
    }
}

// Shared implementation is organized in ChatController extensions. Members
// used across files stay module-internal; the controller remains MainActor-bound.
@Observable
@MainActor
final class ChatController {
    @ObservationIgnored var agentMemoryReviewTask: Task<Void, Never>?
    @ObservationIgnored var agentMemoryReviewID: UUID?
    @ObservationIgnored var projectProgressSession: AgentProjectProgressSession?
    @ObservationIgnored var projectProgressReadPreparation = ProjectProgressReadPreparation()
    @ObservationIgnored var attachmentReadPreparation = AttachmentReadPreparation()
    var isGenerating = false
    var pendingApproval: ApprovalRequest?
    var pendingQuestion: AgentChoiceRequest?
    var activeAgentPass: AgentPassControl?
    var activeAgentPassRunID: RunSupervisor.RunID?
    @ObservationIgnored var questionPresentationChats: Set<ChatRuntimeIdentity> = []
    @ObservationIgnored var modelRoutingRevision = UUID()
    @ObservationIgnored var modelRouting: ChatControllerModelRouting? {
        didSet { modelRoutingRevision = UUID() }
    }
    @ObservationIgnored var knowledge: ChatControllerKnowledge?
    /// Installed by the app. Without it (tests, fallback hosts) no schedule tools are offered.
    @ObservationIgnored var scheduledTaskTools: (@MainActor (ChatThread, ScheduledTaskToolService.Owner) throws -> ScheduledTaskToolService)?
    private var admissionSuspensionCount = 0
    @ObservationIgnored var pendingResumePreparations = 0
    @ObservationIgnored var resumePreparationRequests: [ChatRuntimeIdentity: UUID] = [:]
    /// Kept through cancellation until the owning caller drains. A replacement
    /// attempt permanently revokes older checkpoint compensation as well.
    @ObservationIgnored var resumePreparationGenerations: [ChatRuntimeIdentity: UUID] = [:]
    @ObservationIgnored let scheduledQueueIdentityPreparation = ScheduledComputerIdentityPreparation()
    @ObservationIgnored var scheduledQueueRequests: [ChatRuntimeIdentity: UUID] = [:]
    @ObservationIgnored var scheduledQueueProjectOwner: UUID?
    @ObservationIgnored var pendingScheduledQueuePreparations = 0
    @ObservationIgnored var scheduledQueueDrainCount = 0
    @ObservationIgnored var scheduledQueueWaiters: [CheckedContinuation<Void, Never>] = []
    @ObservationIgnored let scheduledQueueIdentityQuery: @Sendable (ScheduledAppCodeIdentity) throws -> Void
    @ObservationIgnored let scheduledResumeApplicationURL: @MainActor (String) -> URL?
    @ObservationIgnored private var pendingProjectAccessPreparations = 0
    @ObservationIgnored var resumePreparationWaiters: [CheckedContinuation<Void, Never>] = []

    enum RunControlPreparationKind: Equatable { case queue, resume }
    struct RunControlToken: Hashable {
        fileprivate enum Attempt: Hashable { case preparation(UUID), run(RunSupervisor.RunID) }
        fileprivate let controller: ObjectIdentifier
        fileprivate let runtime: ObjectIdentifier
        fileprivate let thread: ObjectIdentifier
        fileprivate let identity: ChatRuntimeIdentity
        fileprivate let attempt: Attempt
    }
    private struct RunControlPreparation {
        let request: UUID
        let kind: RunControlPreparationKind
        let thread: ChatThread
        let reference: ChatThreadReference?
        let runtime: ObjectIdentifier
    }
    // Observed so the real composer offers Stop before a run handle exists.
    private var runControlPreparations: [ChatRuntimeIdentity: RunControlPreparation] = [:]

    func beginRunControlPreparation(thread: ChatThread, runtime: RuntimeCoordinator, request: UUID,
                                    kind: RunControlPreparationKind) {
        runControlPreparations[thread.runtimeDescriptor.identity] = .init(request: request, kind: kind,
            thread: thread, reference: try? persistence.reference(to: thread, operation: "capture run control"),
            runtime: ObjectIdentifier(runtime))
    }

    func finishRunControlPreparation(thread: ChatThread, request: UUID) {
        if let identity = runControlPreparations.first(where: { $0.value.request == request && $0.value.thread === thread })?.key {
            runControlPreparations[identity] = nil
        }
    }

    private func currentRunControlPreparation(for thread: ChatThread, using runtime: RuntimeCoordinator) -> RunControlPreparation? {
        guard !thread.isDeleted, thread.modelContext != nil else { return nil }
        let identity = thread.runtimeDescriptor.identity
        guard let preparation = runControlPreparations[identity], preparation.thread === thread,
              preparation.runtime == ObjectIdentifier(runtime),
              preparation.reference?.isReadableForPresentation(thread) == true else { return nil }
        let request = preparation.kind == .queue ? scheduledQueueRequests[identity] : resumePreparationRequests[identity]
        return request == preparation.request ? preparation : nil
    }

    func presentationIsPreparing(thread: ChatThread, using runtime: RuntimeCoordinator) -> Bool {
        currentRunControlPreparation(for: thread, using: runtime) != nil
    }

    func presentationRunControlToken(for thread: ChatThread, using runtime: RuntimeCoordinator) -> RunControlToken? {
        let attempt: RunControlToken.Attempt
        if ownsPresentation(of: thread), let id = activeHandle?.id, runtime.runSupervisor.currentRunID == id {
            attempt = .run(id)
        } else if let preparation = currentRunControlPreparation(for: thread, using: runtime) {
            attempt = .preparation(preparation.request)
        } else { return nil }
        return .init(controller: ObjectIdentifier(self), runtime: ObjectIdentifier(runtime),
            thread: ObjectIdentifier(thread), identity: thread.runtimeDescriptor.identity, attempt: attempt)
    }

    // Erasure yields while joining work and retrying SQLite. Keep monitors
    // from admitting another turn during that interval.
    var admissionSuspended: Bool { admissionSuspensionCount > 0 }

    func suspendAdmission() {
        admissionSuspensionCount += 1
        projectProgressReadPreparation.cancel()
        attachmentReadPreparation.cancelAndJoin()
        cancelScheduledQueuePreparations()
        projectFolderAccess.suspendRequests()
        agentMemoryReviewTask?.cancel()
    }
    func resumeAdmission() {
        guard admissionSuspensionCount > 0 else { return }
        admissionSuspensionCount -= 1
        projectFolderAccess.resumeRequests()
    }

    func waitForResumePreparation() async {
        scheduledQueueDrainCount += 1
        defer { scheduledQueueDrainCount -= 1 }
        cancelScheduledQueuePreparations()
        await cancelAgentMemoryReviewAndWait()
        await projectProgressReadPreparation.cancelAndWait()
        await attachmentReadPreparation.cancelAndWait()
        await cancelScheduledQueuePreparationsAndWait()
        await projectFolderAccess.waitForRequests()
        guard pendingResumePreparations + pendingProjectAccessPreparations > 0 else { return }
        await withCheckedContinuation { resumePreparationWaiters.append($0) }
    }

    func finishResumePreparation() {
        pendingResumePreparations -= 1
        finishPreparationWaiters()
    }

    private func finishPreparationWaiters() {
        guard pendingResumePreparations + pendingProjectAccessPreparations == 0 else { return }
        let waiters = resumePreparationWaiters
        resumePreparationWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }

    func cancelScheduledQueuePreparations() {
        scheduledQueueRequests.removeAll()
        resumePreparationRequests.removeAll()
        runControlPreparations.removeAll()
        scheduledQueueIdentityPreparation.cancel()
    }

    func cancelScheduledQueuePreparationsAndWait() async {
        scheduledQueueDrainCount += 1
        defer { scheduledQueueDrainCount -= 1 }
        cancelScheduledQueuePreparations()
        await scheduledQueueIdentityPreparation.cancelAndWait()
        guard pendingScheduledQueuePreparations > 0 else { return }
        await withCheckedContinuation { scheduledQueueWaiters.append($0) }
    }

    func finishScheduledQueuePreparation() {
        pendingScheduledQueuePreparations -= 1
        guard pendingScheduledQueuePreparations == 0 else { return }
        let waiters = scheduledQueueWaiters
        scheduledQueueWaiters.removeAll()
        for waiter in waiters { waiter.resume() }
    }

    func approvalOriginIdentity(for request: ApprovalRequest) -> ChatRuntimeIdentity? {
        guard pendingApproval === request, activeHandle?.id == request.runID else { return nil }
        return activeThread?.runtimeDescriptor.identity
    }
    func runControlID(for thread: ChatThread) -> RunSupervisor.RunID? {
        activeThread === thread ? activeHandle?.id : nil
    }

    @discardableResult
    func stop(thread: ChatThread, expectedRunID: RunSupervisor.RunID?, using runtime: RuntimeCoordinator) -> Bool {
        guard let expectedRunID, runControlID(for: thread) == expectedRunID,
              runtime.runSupervisor.currentRunID == expectedRunID else { return false }
        return stop(using: runtime)
    }

    @discardableResult
    func stop(thread: ChatThread, expectedToken: RunControlToken?, using runtime: RuntimeCoordinator) -> Bool {
        guard let expectedToken,
              presentationRunControlToken(for: thread, using: runtime) == expectedToken else { return false }
        switch expectedToken.attempt {
        case .run(let runID):
            return stop(thread: thread, expectedRunID: runID, using: runtime)
        case .preparation(let request):
            guard let preparation = currentRunControlPreparation(for: thread, using: runtime),
                  preparation.request == request else { return false }
            // Revoke this attempt only. Its entered worker remains retained by
            // the preparation owner and counted until the actual caller joins.
            let identity = expectedToken.identity
            if preparation.kind == .queue { scheduledQueueRequests[identity] = nil }
            else { resumePreparationRequests[identity] = nil }
            finishRunControlPreparation(thread: thread, request: request)
            return true
        }
    }

    func pauseAndWait(thread: ChatThread, expectedRunID: RunSupervisor.RunID?, using runtime: RuntimeCoordinator) async {
        guard let expectedRunID, runControlID(for: thread) == expectedRunID,
              runtime.runSupervisor.currentRunID == expectedRunID else { return }
        await pauseAndWait(using: runtime)
    }

    /// Transient chat presentation only: never a message, tool call or history row.
    struct AppObservationNotice {
        let chat: ChatRuntimeIdentity
        let missing: AppObservationPermissionPolicy.Missing
    }
    var appObservationNotice: AppObservationNotice?
    @ObservationIgnored let appObservationPermissionCheck: @MainActor () -> AppObservationPermissionPolicy.Missing

    func checkAppObservationPermissions(offersLaunch: Bool, thread: ChatThread) {
        appObservationNotice = nil
        guard offersLaunch else { return }
        let missing = appObservationPermissionCheck()
        if missing.any { appObservationNotice = .init(chat: thread.runtimeDescriptor.identity, missing: missing) }
    }

    func appObservationNotice(for thread: ChatThread) -> AppObservationPermissionPolicy.Missing? {
        appObservationNotice?.chat == thread.runtimeDescriptor.identity ? appObservationNotice?.missing : nil
    }

    func dismissAppObservationNotice(for thread: ChatThread) {
        if appObservationNotice?.chat == thread.runtimeDescriptor.identity { appObservationNotice = nil }
    }

    @ObservationIgnored var planFileCountCache = RunActivityPresentation.FileCountCache()
    var runActivity: RunActivityPresentation?
    var activeRunStartedAt: Date?
    /// Set when a durable SwiftData save of agent state fails. Cleared on the
    /// next successful persist. The in-memory run may be ahead of disk.
    var agentPersistenceWarning: String?

    @ObservationIgnored var activeDiagnosticLane: AgentPromptCachePassDiagnostics.Lane?
    @ObservationIgnored var backgroundStopTask: Task<Bool, Never>?
    @ObservationIgnored var activeComparisonSide: ComparisonSideControl?
    var activeHandle: RunSupervisor.RunHandle?
    var activeThreadReference: ChatThreadReference? {
        didSet { activePresentationThread = try? activeThreadReference?.resolve() }
    }
    @ObservationIgnored private weak var activePresentationThread: ChatThread?
    func ownsPresentation(of thread: ChatThread) -> Bool {
        guard let reference = activeThreadReference, activePresentationThread === thread else { return false }
        return reference.isReadableForPresentation(thread)
    }
    func presentationIsGenerating(thread: ChatThread) -> Bool { isGenerating && ownsPresentation(of: thread) }
    func presentationRunControlID(for thread: ChatThread) -> RunSupervisor.RunID? {
        ownsPresentation(of: thread) ? activeHandle?.id : nil
    }
    func presentationActivity(for thread: ChatThread) -> RunActivityPresentation? {
        presentationIsGenerating(thread: thread) ? runActivity : nil
    }
    func presentationRunStartedAt(for thread: ChatThread) -> Date? {
        presentationIsGenerating(thread: thread) ? activeRunStartedAt : nil
    }
    var activeRunReference: ChatRunReference?
    var ownedMutationFailure: AgentPersistenceIntegrityError?
    var runtimeMutationOwners: [ObjectIdentifier: ChatThreadReference] = [:]
    var activeThread: ChatThread? { try? activeThreadReference?.resolve() }
    /// Frozen at run start so Pause does not depend on controls the user may
    /// toggle while a structured Agent or Council operation is running.
    var activeRunUsesStructuredRuntime = false
    /// Cancellation is the transport for both Stop and Pause. This intent is
    /// keyed to the exact supervisor run so a late cleanup from an older run
    /// can never turn a different cancellation into a resumable pause.
    var userPauseIntentRunID: RunSupervisor.RunID?
    var handoffPauseIntentRunID: RunSupervisor.RunID?
    var pausedGitReadIntent: (
        runID: RunSupervisor.RunID, pending: AgentRuntime.PendingGitReadApproval
    )?
    var autoApprovals = RunScopedApprovalCache()
    var automaticUnloadObservation: Task<Void, Never>?
    /// The exact transcript each chat's last MLX Agent run ended with.
    @ObservationIgnored let agentContinuationCache = AgentContinuationCache()
    var agentTranscriptContinuations: AgentContinuationCache.Native { agentContinuationCache.native }
    /// The exact transcript each chat's last GGUF Agent run ended with.
    var ggufAgentTranscriptContinuations: AgentContinuationCache.GGUF { agentContinuationCache.gguf }

    func observeAgentContinuationInvalidation(engine: LLMEngine) {
        engine.observeAgentContinuations(owner: self) { [weak self] identity in
            self?.agentContinuationCache.invalidate(identity)
        }
    }

    /// Keep only weak persistence/controller references in cache activity.
    /// Read the queue at eviction time so scheduled turns added after this
    /// conversation finished receive the same protection as foreground turns.
    func observeConversationCacheActivity(for thread: ChatThread, engine: LLMEngine) {
        let identity = thread.runtimeIdentity
        let isLiveOrQueued: @MainActor () -> Bool = { [weak self, weak thread] in
            guard let thread, !thread.isDeleted else { return false }
            return self?.activeHandle != nil && self?.activeThread === thread
                || thread.queuedTurns.contains { !$0.isDeleted && $0.admittedRunID == nil }
        }
        engine.observeResidentChatActivity(for: identity, owner: thread, isLiveOrQueued: isLiveOrQueued)
        agentContinuationCache.observeActivity(for: identity, owner: thread, isLiveOrQueued: isLiveOrQueued)
    }
    let appSkillLibrary: AppSkillLibrary?
    let appPersonaLibrary: AppPersonaLibrary?
    let persistence: ChatPersistenceCoordinator
    let projectFolderAccess: ProjectProtectedFolderAccess
#if DEBUG
    var compactionFaultInjector = AgentCompactionFaultInjector()
    var streamCheckpointIntervalForTesting: Duration?
    var activeStreamCheckpointTimersForTesting = 0
    @ObservationIgnored var cleanupCompletionBarrierForTesting: (@MainActor @Sendable () async -> Void)?
    @ObservationIgnored var backgroundStopForTesting: (@MainActor @Sendable (UUID, UUID?) -> Task<Bool, Never>)?

    func simulateAgentPersistenceFailure(operation: String) {
        persistence.simulateSaveFailure(operation: operation)
    }

#endif

    @ObservationIgnored let scheduledAdmissionClock: @MainActor () -> Date
    init(
        appSkillLibrary: AppSkillLibrary? = nil,
        appPersonaLibrary: AppPersonaLibrary? = nil,
        persistence: ChatPersistenceCoordinator? = nil,
        projectFolderAccess: ProjectProtectedFolderAccess? = nil,
        appObservationPermissionCheck: (@MainActor () -> AppObservationPermissionPolicy.Missing)? = nil,
        scheduledAdmissionClock: @escaping @MainActor () -> Date = { Date() },
        scheduledQueueIdentityQuery: @escaping @Sendable (ScheduledAppCodeIdentity) throws -> Void = { try $0.validateResolution() },
        scheduledResumeApplicationURL: @escaping @MainActor (String) -> URL? = { NSWorkspace.shared.urlForApplication(withBundleIdentifier: $0) }
    ) {
        self.appObservationPermissionCheck = appObservationPermissionCheck
            ?? AppObservationPermissions.agentRunChecker(environment: ProcessInfo.processInfo.environment)
        self.scheduledQueueIdentityQuery = scheduledQueueIdentityQuery
        self.scheduledResumeApplicationURL = scheduledResumeApplicationURL
        self.scheduledAdmissionClock = scheduledAdmissionClock
        self.projectFolderAccess = projectFolderAccess ?? ProjectProtectedFolderAccess()
        self.appSkillLibrary = appSkillLibrary
        self.appPersonaLibrary = appPersonaLibrary
        if let persistence {
            self.persistence = persistence
        } else {
#if DEBUG
            self.persistence = AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment)
                ? .isolatedTestCoordinator() : .init()
#else
            self.persistence = .init()
#endif
        }
    }

    func preflightProjectFolder(in thread: ChatThread, resumedState: AgentRuntime.AgentState? = nil) -> Bool {
        guard thread.agentMode || thread.projectContextEnabled || resumedState?.workspaceRootBindingStorage != nil,
              let path = thread.projectPath else { return true }
        do { try projectFolderAccess.request(for: URL(fileURLWithPath: path), in: thread); return true }
        catch is ProjectProtectedFolderAccess.Denied { return false }
        catch is CancellationError { return false }
        catch { agentPersistenceWarning = error.localizedDescription; return false }
    }

    func prepareProjectFolder(in thread: ChatThread, resumedState: AgentRuntime.AgentState? = nil, forAdmission: Bool = false,
                              isCurrent: @escaping @MainActor () -> Bool = { true }) async -> Bool {
        guard !admissionSuspended, !thread.isDeleted, !Task.isCancelled, isCurrent() else { return false }
        guard thread.agentMode || thread.projectContextEnabled || resumedState?.workspaceRootBindingStorage != nil,
              let path = thread.projectPath else { return true }
        pendingProjectAccessPreparations += 1
        let previousWarning = agentPersistenceWarning
        defer { pendingProjectAccessPreparations -= 1; finishPreparationWaiters() }
        do {
            try await projectFolderAccess.requestAsync(for: URL(fileURLWithPath: path), in: thread, preparesAdmission: forAdmission)
            guard !admissionSuspended, !thread.isDeleted, !Task.isCancelled, thread.projectPath == path, isCurrent() else {
                projectFolderAccess.discardPreparedAdmission(); return false
            }
            return true
        } catch is ProjectProtectedFolderAccess.Denied { return false }
        catch is CancellationError { return false }
        catch {
            guard !admissionSuspended, !thread.isDeleted, !Task.isCancelled,
                  thread.projectPath == path, isCurrent(), agentPersistenceWarning == previousWarning else { return false }
            agentPersistenceWarning = error.localizedDescription; return false
        }
    }

    /// Freeze input off the UI actor, then revalidate every owner/admission
    /// binding before a synchronous Send or Queue transaction may consume it.
    func prepareAttachmentInput(images: [URL], videos: [URL], documents: [URL], thread: ChatThread,
                                runtime: RuntimeCoordinator, existing: PreparedAttachmentInput? = nil,
                                isCurrent: @escaping @MainActor () -> Bool = { true }) async throws -> AttachmentAdmissionReceipt? {
        guard !admissionSuspended, !Task.isCancelled, !thread.isDeleted, isCurrent() else { throw CancellationError() }
        guard !images.isEmpty || !videos.isEmpty || !documents.isEmpty || existing != nil else { return nil }
        guard let modelContext = thread.modelContext else { throw CancellationError() }
        _ = try persistenceSession(modelContext, operation: "prepare attachment input")
        let reference = try persistence.reference(to: thread, operation: "prepare attachment input")
        let descriptor = thread.runtimeDescriptor, model = runtime.engine.loadedModel, routing = modelRoutingRevision
        let run = runtime.runSupervisor.currentRunID
        let admission = runtime.runSupervisor.admissionRevision, lifecycle = runtime.engine.modelLifecycleRevision
        let council = [thread.councilExpertPresetID, thread.councilCriticPresetID, thread.councilChairPresetID]
        let councilEnabled = thread.councilEnabled, bookmark = thread.projectBookmarkData
        let projectIdentifier = thread.projectIdentifierStorage
        let route = ScheduledPreparationBinding { try modelRouting?.routeStamp(thread) }
        let selectedModel = ScheduledPreparationBinding { try modelRouting?.selectedModel(thread) }
        let current: @MainActor () -> Bool = { [self] in
            !self.admissionSuspended && !Task.isCancelled && !thread.isDeleted && isCurrent()
                && (try? reference.resolve()) === thread && descriptor == thread.runtimeDescriptor
                && runtime.engine.loadedModel == model && self.modelRoutingRevision == routing
                && runtime.engine.modelLifecycleRevision == lifecycle && runtime.runSupervisor.admissionRevision == admission
                && runtime.runSupervisor.currentRunID == run && thread.projectBookmarkData == bookmark
                && thread.projectIdentifierStorage == projectIdentifier
                && ScheduledPreparationBinding({ try self.modelRouting?.routeStamp(thread) }) == route
                && ScheduledPreparationBinding({ try self.modelRouting?.selectedModel(thread) }) == selectedModel
                && councilEnabled == thread.councilEnabled
                && council == [thread.councilExpertPresetID, thread.councilCriticPresetID, thread.councilChairPresetID]
        }
        let result: PreparedAttachmentInput
        do {
            result = try await attachmentReadPreparation.prepare(owner: descriptor.identity, images: images, videos: videos,
                documents: documents, existing: existing)
        } catch {
            guard current() else { throw CancellationError() }
            if case AgentAttachmentSnapshot.SnapshotError.changed = error, existing == nil { throw CancellationError() }
            throw error
        }
        guard current(),
              result.matches(images: images, videos: videos, documents: documents) else { throw CancellationError() }
        return AttachmentAdmissionReceipt(input: result, controller: ObjectIdentifier(self), thread: ObjectIdentifier(thread),
            runtime: ObjectIdentifier(runtime), isCurrent: current)
    }

    @discardableResult
    func send(
        prompt originalPrompt: String,
        images: [URL],
        videos: [URL],
        docs: [URL],
        thread: ChatThread,
        runtime: RuntimeCoordinator,
        reusingAttachmentPromptBlock: String? = nil,
        resumingRunRecord: AgentRunRecord? = nil,
        explicitForegroundSegmentGrant: Bool = false,
        consumingQueuedTurn: QueuedTurn? = nil,
        reviewedTaskContract: AgentTaskContract? = nil,
        preparedScheduledExecution: ScheduledRequestPolicy.PreparedQueueExecution? = nil,
        preparedScheduledResume: ScheduledRequestPolicy.PreparedResumeExecution? = nil,
        attachmentReceipt: AttachmentAdmissionReceipt? = nil
    ) -> Bool {
        guard attachmentReceipt?.permits(controller: self, thread: thread, runtime: runtime) ?? true else { return false }
        defer { projectFolderAccess.discardPreparedAdmission() }
        agentMemoryReviewTask?.cancel()
        let pendingMemoryReview = agentMemoryReviewTask
        guard preparedScheduledExecution == nil || consumingQueuedTurn != nil else { return false }
        guard preparedScheduledResume == nil || (resumingRunRecord != nil && consumingQueuedTurn == nil) else { return false }
        guard !admissionSuspended, thread.comparisonEnabledStorage != true || resumingRunRecord != nil else { return false }
        guard modelRouting?.authorize(thread, runtime, consumingQueuedTurn, resumingRunRecord,
            !images.isEmpty || !videos.isEmpty || !docs.isEmpty) ?? true else { return false }
        let scheduledExecution: ScheduledRequestPolicy.Execution?
        let preparedScheduledClock: ScheduledRequestPolicy.PreparedExecutionClock?
        let prompt: String
        do {
            if let consumingQueuedTurn {
                guard originalPrompt == consumingQueuedTurn.prompt else { throw ScheduledTaskError.invalidAccessConfiguration }
                try ScheduledRequestPolicy.validateReviewedContract(consumingQueuedTurn)
                if let preparedScheduledExecution {
                    scheduledExecution = try preparedScheduledExecution.resolve(consumingQueuedTurn, runtime: runtime)
                } else {
                    scheduledExecution = try ScheduledRequestPolicy.resolveExecution(consumingQueuedTurn, runtime: runtime)
                }
                preparedScheduledClock = try ScheduledRequestPolicy.prepareExecutionClock(consumingQueuedTurn, now: scheduledAdmissionClock())
                prompt = preparedScheduledClock?.prompt ?? originalPrompt
            } else if let resumingRunRecord {
                if let preparedScheduledResume {
                    scheduledExecution = try preparedScheduledResume.resolve(resumingRunRecord, thread: thread, runtime: runtime)
                } else {
                    scheduledExecution = try ScheduledRequestPolicy.resolveResume(resumingRunRecord, thread: thread, runtime: runtime)
                }
                preparedScheduledClock = nil; prompt = originalPrompt
            } else { scheduledExecution = nil; preparedScheduledClock = nil; prompt = originalPrompt }
        } catch { agentPersistenceWarning = error.localizedDescription; return false }
        if runtime.chatAccess == nil { runtime.chatAccess = persistence }
        let engine = runtime.engine
        if isGenerating {
            guard consumingQueuedTurn == nil else { return false }
            guard activeThread !== thread else { return false }
            return enqueue(
                prompt: prompt,
                images: images,
                videos: videos,
                docs: docs,
                scheduledFor: nil,
                disposition: .afterCurrentRun,
                thread: thread,
                runtime: runtime,
                reviewedTaskContract: reviewedTaskContract,
                attachmentReceipt: attachmentReceipt
            )
        }
        guard engine.isModelLoaded,
              let loadedModel = engine.loadedModel
        else { return false }
        guard ChatContentPolicy.isWithin(
            prompt,
            maximumBytes: ChatContentPolicy.maxUserPromptBytes
        ) else { return false }
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return false }
        guard ChatContentPolicy.isWithin(
            trimmed,
            maximumBytes: ChatContentPolicy.maxUserPromptBytes
        ), ChatContentPolicy.isWithin(
            thread.systemPrompt,
            maximumBytes: ChatContentPolicy.maxSystemPromptBytes
        ) else { return false }
        let acceptedAttachmentBlock = attachmentReceipt?.snapshot.documentPromptBlock ?? reusingAttachmentPromptBlock
        let reusesAttachmentSnapshot = acceptedAttachmentBlock.map {
            !$0.isEmpty
        } ?? false
        guard !reusesAttachmentSnapshot
                || FileTextExtractor.isValidPromptBlock(
                    acceptedAttachmentBlock ?? ""
                )
        else { return false }
        if let attachmentReceipt {
            guard attachmentReceipt.matches(images: images, videos: videos, documents: docs) else { return false }
        } else {
            guard AttachmentPolicy.fileValidationError(
                images: images,
                videos: videos,
                // A regenerate/edit with an accepted immutable snapshot must not
                // re-open a deleted or changed document. Images and videos still
                // receive their normal point-of-use checks below.
                documents: reusesAttachmentSnapshot ? [] : docs
            ) == nil else { return false }
        }

        // A queued occurrence can also enter through the ordinary queue monitor.
        // Follow-chat choices must retain the scheduler's foreground-only rule
        // even if the selected external package was loaded after materialization.
        if scheduledExecution != nil, loadedModel.externalEngine != nil {
            agentPersistenceWarning = ExternalAgentProtocol.foregroundOnly
            return false
        }
        if engine.isExternalMLXLoaded {
            do {
                try ExternalAgentProtocol.validate(model: loadedModel, agent: thread.agentMode || (!thread.councilEnabled && runtime.mcpProjectSettings.registry.hasSelection(chat: thread.id, projectPath: thread.projectPath)),
                    council: thread.councilEnabled,
                    computer: runtime.computerApps.access(for: thread.runtimeDescriptor) != nil
                        || runtime.computerUse.target(for: thread.runtimeDescriptor) != nil,
                    media: !images.isEmpty || !videos.isEmpty)
                // Long Task is on by default; on the external engine it simply
                // does not apply, rather than refusing the task.
                if resumingRunRecord != nil || (thread.agentMode && consumingQueuedTurn != nil) {
                    throw RuntimeCoordinator.LoadError.failed(ExternalAgentProtocol.foregroundOnly)
                }
            } catch { agentPersistenceWarning = error.localizedDescription; return false }
        }
        // A comparison a schedule placed here starts only as a comparison.
        guard scheduledExecution?.mode != .comparison else { return false }
        guard scheduledExecution.map({ !$0.mode.usesProjectFolder }) == true
                || preflightProjectFolder(in: thread, resumedState: resumingRunRecord?.runtimeState) else { return false }
        let modelName = loadedModel.name
        let resumedStatusStorage = resumingRunRecord?.statusStorage
        let resumedUpdatedAt = resumingRunRecord?.updatedAt
        let resumedLastError = resumingRunRecord?.lastError
        let resumedAttemptNumber = resumingRunRecord?.attemptNumber
        let resumedNextRetryAt = resumingRunRecord?.nextRetryAt
        if ModelProfileDefaults.needsAdoption(thread) {
            do {
                let session = try persistenceSession(thread.modelContext, operation: "apply model card defaults")
                let snapshot = ChatSettingsSnapshot(thread)
                try session.update(thread) {
                    ModelProfileDefaults.applyIfNeeded(to: $0, model: loadedModel)
                }
                do { try session.save(operation: "apply model card defaults") }
                catch {
                    try session.update(thread) { snapshot.restore(on: $0) }
                    throw error
                }
            } catch { agentPersistenceWarning = error.localizedDescription; return false }
        }
        let settings = ChatRunSettings(
            thread: thread,
            model: loadedModel,
            computerTarget: scheduledExecution == nil ? runtime.computerUse.target(for: thread.runtimeDescriptor) : nil,
            computerAppAccess: scheduledExecution != nil ? scheduledExecution?.access : runtime.computerApps.access(for: thread.runtimeDescriptor),
            personaLibrary: appPersonaLibrary,
            scheduledMode: scheduledExecution?.mode
        )
        let resumedState = resumingRunRecord?.runtimeState
        let resumedStateData = resumingRunRecord?.runtimeStateData
        let retriesUnstartedPreparation = explicitForegroundSegmentGrant
            && resumingRunRecord.map(Self.canRetryUnstartedPreparation) == true
        guard !retriesUnstartedPreparation || (settings.councilConfiguration == nil
            && settings.computerAppAccess == nil && settings.computerTarget == nil) else { return false }
        let resumesFrozenGeneralCouncil = CouncilExecutionPolicy
            .isGeneralCouncilState(resumedState)
        let resumesStructuredRun = resumingRunRecord.map {
            $0.kind == "agent" || $0.kind == "agent-resume"
        } ?? false
        let effectiveCouncilConfiguration = resumedState?
            .councilConfigurationStorage
            ?? settings.councilConfiguration
        let effectiveAgentMode = resumesFrozenGeneralCouncil
            ? false
            : (resumesStructuredRun
                ? (resumedState?.toolCapabilityManifestStorage?.computerApp != nil
                    ? resumedState?.workspaceRootBindingStorage != nil : true)
                : settings.agentMode)
        let usesSelectedMCP = !resumesFrozenGeneralCouncil
            && (effectiveCouncilConfiguration == nil || effectiveAgentMode)
            && runtime.mcpProjectSettings.registry.hasSelection(chat: thread.id, projectPath: thread.projectPath)
        let computerOnly = settings.computerAppAccess != nil && !effectiveAgentMode
        guard reviewedTaskContract == nil || (effectiveAgentMode
            && effectiveCouncilConfiguration == nil && settings.computerAppAccess == nil
            && settings.computerTarget == nil) else { return false }
        if runtime.engine.usesDefaultToolProtocol || DefaultToolProtocol.selected(for: loadedModel) {
            guard settings.computerAppAccess == nil, settings.computerTarget == nil,
                  !effectiveAgentMode || (images.isEmpty && videos.isEmpty) else { return false }
        }
        guard ModelCapabilityAdmissionPolicy.failure(
            capabilities: loadedModel.runtimeCapabilities,
            requiresTools: effectiveAgentMode || usesSelectedMCP,
            requiresComputer: settings.computerAppAccess != nil
                || settings.computerTarget != nil,
            computerRequiresVision: settings.computerAppAccess?.observationMode == .visual
                || settings.computerTarget != nil,
            hasImages: !images.isEmpty,
            hasVideos: !videos.isEmpty
        ) == nil else { return false }
        let context = ChatRunContext(
            thread: thread,
            resumesPersistedRun: resumingRunRecord != nil
        )
        context.scheduledComputerAuthorization = scheduledExecution?.authorization
        context.startedBySchedule = scheduledExecution != nil
        activeDiagnosticLane = context.diagnosticLane
        context.requiresCanonicalRecovery = resumingRunRecord != nil
        context.reviewedTaskContract = reviewedTaskContract
        context.forceCompactionBeforeInference = false
        context.forcedCompactionReason = nil
        guard resumesFrozenGeneralCouncil || usesSelectedMCP || ProjectRunStartPolicy.permitsStart(
            agentMode: effectiveAgentMode,
            projectContextEnabled: computerOnly ? false : settings.projectContextEnabled,
            projectPath: settings.projectPath
        ) else { return false }
        let agentProjectPath = effectiveAgentMode ? settings.projectPath : nil
        let usesAgentExecution = agentProjectPath != nil || settings.computerAppAccess != nil || usesSelectedMCP
        let currentWorkspaceBinding = agentProjectPath.flatMap {
            try? AgentRuntime.WorkspaceRootBinding.capture(path: $0)
        }
        if resumesStructuredRun,
           !resumesFrozenGeneralCouncil,
           let frozenBinding = resumedState?.workspaceRootBindingStorage {
            guard currentWorkspaceBinding == frozenBinding else { return false }
        }
        if effectiveCouncilConfiguration != nil,
           agentProjectPath != nil,
           currentWorkspaceBinding == nil {
            return false
        }
        let usesStructuredRuntime = resumesStructuredRun || usesSelectedMCP
            || settings.agentMode
            || settings.computerAppAccess != nil
            || effectiveCouncilConfiguration != nil
        if effectiveCouncilConfiguration != nil {
            // Council remains a text-only review mode. It must not absorb an
            // application's action authority or silently omit its observations.
            guard settings.computerAppAccess == nil else { return false }
            // Council owns a strict, smaller question budget than ordinary
            // chat. Reject it before creating the user turn or durable run so
            // Resume cannot loop forever on an invalid saved question.
            guard !trimmed.isEmpty, trimmed.utf8.count <= ChatContentPolicy.maxUserPromptBytes
            else { return false }
            // Council is deliberately text-only in both general and project
            // modes. Silently discarding a programmatic or queued attachment
            // would change the user's question.
            guard images.isEmpty,
                  videos.isEmpty,
                  docs.isEmpty,
                  !reusesAttachmentSnapshot
            else { return false }
        }

        var admittedMessages: [StoredMessage] = []
        var admissionRefusal: String?
        let titleBeforeAdmission = thread.title
        let titleKindBeforeAdmission = thread.automaticTitleKindStorage
        ownedMutationFailure = nil
        do {
            let session: ChatPersistenceSession
            do {
                session = try persistenceSession(thread.modelContext, operation: "prepare chat task")
                try session.update(thread) { _ in }
                if let consumingQueuedTurn {
                    guard resumingRunRecord == nil,
                          consumingQueuedTurn.thread === thread,
                          consumingQueuedTurn.admittedRunID == nil,
                          !consumingQueuedTurn.isDeleted else {
                        throw ChatPersistenceError.foreignModel
                    }
                    try session.update(consumingQueuedTurn) { _ in }
                }
                if let resumingRunRecord {
                    guard resumingRunRecord.thread === thread else {
                        throw ChatPersistenceError.foreignModel
                    }
                    try session.update(resumingRunRecord) { _ in }
                }
            } catch {
                let failure = savePersistedContext(failing: "prepare chat task") { throw error }
                if let failure { throw failure }
                throw error
            }
            let loadedAgentModel = usesStructuredRuntime
                ? runtime.engine.loadedModel : nil
            let runRecord = resumingRunRecord ?? AgentRunRecord(
                kind: usesStructuredRuntime ? "agent" : "chat",
                goal: trimmed,
                maximumAttempts: usesAgentExecution ? 3 : 1,
                modelIdentifier: loadedAgentModel?.id,
                modelSourcePath: loadedAgentModel?.sourceURL.path,
                modelDisplayName: loadedAgentModel?.name
            )
            if resumingRunRecord == nil, usesStructuredRuntime {
                // Seed every structured run's incomplete capability lifecycle
                // and project authority before the supervisor Task can be
                // paused or cancelled. Resume may migrate a legacy nil state
                // once, but a Build-165 pending freeze always fails closed.
                var state = AgentRuntime.AgentState(
                    id: runRecord.id,
                    task: trimmed,
                    maximumSteps: !usesAgentExecution
                        ? 1
                        : RunToolCallBudget.defaultLimit
                )
                if usesAgentExecution {
                    state.toolCapabilityManifestPreparationStorage = .pending
                    state.completionRequirements = []
                }
                if !usesAgentExecution, let effectiveCouncilConfiguration {
                    state.councilConfiguration = effectiveCouncilConfiguration
                    // Council role inputs have their own independent freeze.
                    state.councilRoleContextPreparationStorage = .pending
                }
                if let agentProjectPath {
                    state.workspaceRootPathStorage = agentProjectPath
                    state.workspaceRootBindingStorage = currentWorkspaceBinding
                } else if effectiveCouncilConfiguration != nil {
                    state.permissionProfile = [.readOnly]
                    state.completionRequirements = []
                }
                // A new unattached record has no persisted owner until insert.
                runRecord.runtimeState = state
            }
            if resumingRunRecord == nil {
                try session.insert(runRecord)
                try session.mutate([thread, runRecord]) { runRecord.thread = thread }
            }
            if var state = resumingRunRecord?.runtimeState {
                state.taskContract = nil
                state.goalProgress = nil
                state.completionRequirements = []
                state.stopReason = nil
                state.finalAnswer = nil
                state.contextMemoryShortageStorage = nil
                // Queue/model-unload recovery shares this admission path.
                // Only an explicit foreground Resume may exceed the automatic
                // 256 ceiling; both paths preserve cumulative progress.
                let expandedMaximum = explicitForegroundSegmentGrant
                    ? AgentActionBudgetPolicy.manuallyExpandedMaximumSteps(for: state)
                    : AgentActionBudgetPolicy.expandedMaximumSteps(for: state)
                if let expandedMaximum {
                    state.maximumSteps = expandedMaximum
                }
                state.transition(to: .planning, summary: "Resuming interrupted task")
                try session.update(runRecord) { $0.runtimeState = state }
            }
            if resumingRunRecord != nil,
               usesAgentExecution,
               var state = runRecord.runtimeState,
               (state.toolCapabilityManifestPreparationStorage == nil || retriesUnstartedPreparation),
               state.toolCapabilityManifestStorage == nil,
               state.toolCapabilityManifestSHA256Storage == nil {
                state.toolCapabilityManifestPreparationStorage = .pending
                try session.update(runRecord) { $0.runtimeState = state }
                context.migratesLegacyToolCapabilityManifest = true
            }
            context.runRecord = runRecord
            context.agentModel = loadedAgentModel
            if usesStructuredRuntime || consumingQueuedTurn != nil {
                // Publish the authoritative lifecycle state before the
                // supervisor Task is created. This synchronously cancels any
                // pending idle-unload decision from an older snapshot.
                updateAgentRunStatus(
                    runRecord,
                    status: .running,
                    runtime: runtime
                )
            }
            if consumingQueuedTurn == nil,
               usesStructuredRuntime,
               resumingRunRecord == nil
                    || context.migratesLegacyToolCapabilityManifest {
                // The pending capability fence must reach SwiftData before the
                // supervisor can be registered. A crash in the scheduling gap
                // must leave a fail-closed run, never an unrecorded fresh one.
                try requireModelContext(
                    runRecord.modelContext ?? thread.modelContext,
                    operation: "save Agent capability fence"
                )
            }
            // A sent image belongs to its chat: the message, and the input
            // accepted for it, read the chat's own copy from here on. A
            // resumed task keeps the input it froze.
            let kept: ChatImageStore.Kept
            if resumingRunRecord == nil {
                do { kept = try ChatImageStore.shared.keep(images, accepted: attachmentReceipt?.input, chatID: thread.id) }
                catch { agentPersistenceWarning = error.localizedDescription; throw error }
            } else {
                kept = .init(images: images, input: attachmentReceipt?.input)
            }
            let turn: (user: StoredMessage, assistant: StoredMessage)
            let frozenAttachmentMessageID = runRecord.runtimeState?
                .attachmentSnapshotStorage?.sourceUserMessageID
            let originalUser = resumingRunRecord == nil ? nil
                : thread.sortedMessages.last(where: { message in
                    guard message.isUser else { return false }
                    if let frozenAttachmentMessageID {
                        return (try? Self.attachmentMessageID(message))
                            == frozenAttachmentMessageID
                    }
                    return message.content == runRecord.goal
                })
            if frozenAttachmentMessageID != nil, originalUser == nil {
                let failure = Self.attachmentError("The original attached message is unavailable. Start a new task and attach the files again.")
                admissionRefusal = failure.localizedDescription
                throw failure
            }
            var reusesSavedChairMessage = false
            if let originalUser {
                if let chair = resumingRunRecord?.runtimeState?.councilFlowStorage?.chairAnswer,
                   let saved = ConversationTurnPolicy.suffixStartingAt(originalUser, in: thread).last(where: {
                       !$0.isUser && !$0.isTool && $0.content == chair
                           && $0.toolRunIdentifier == runRecord.id.uuidString.lowercased()
                   }) {
                    // Reconcile a crash after the Chair message save but before
                    // terminal cleanup, without adding a duplicate to history.
                    reusesSavedChairMessage = true
                    turn = (originalUser, saved)
                } else {
                    turn = (originalUser, try appendAssistantContinuation(thread: thread, modelName: modelName))
                }
            } else {
                turn = try appendTurn(
                    prompt: trimmed,
                    images: kept.images,
                    videos: videos,
                    docs: docs,
                    thread: thread,
                    modelName: modelName,
                    deferringSave: consumingQueuedTurn != nil,
                    title: consumingQueuedTurn.flatMap(ScheduledRequestPolicy.chatTitle(forQueued:)),
                    turnMode: !usesAgentExecution && effectiveCouncilConfiguration != nil ? .council
                        : settings.computerAppAccess != nil || settings.computerTarget != nil ? .computer
                        : effectiveAgentMode ? .agent
                        : ((try? ChatModelChoice.decode(thread.modelChoiceData))?.use == .retrievalText ? .documents : .chat)
                )
            }
            admittedMessages = reusesSavedChairMessage ? [] : originalUser == nil ? [turn.user, turn.assistant] : [turn.assistant]
            let assistantMessage = turn.assistant
            if usesStructuredRuntime {
                try session.update(assistantMessage) { $0.toolRunIdentifier = runRecord.id.uuidString.lowercased() }
                if consumingQueuedTurn == nil { try requireModelContext(thread.modelContext, operation: "save transcript run identity") }
            }
            context.userMessage = turn.user
            context.assistantMessage = assistantMessage
            context.currentMessage = assistantMessage
            if let accepted = kept.input?.snapshot {
                let snapshot: AgentAttachmentSnapshot
                if resumingRunRecord != nil {
                    snapshot = accepted
                    guard try Self.attachmentMessageID(turn.user) == snapshot.sourceUserMessageID else {
                        throw Self.attachmentError("The original attached message is unavailable. Start a new task and attach the files again.")
                    }
                } else {
                    try session.update(turn.user) { $0.attachmentSourceIdentifier = $0.attachmentSourceIdentifier ?? UUID().uuidString }
                    snapshot = try accepted.bound(to: Self.attachmentMessageID(turn.user))
                }
                context.agentAttachments = snapshot
                try session.update(turn.user) { $0.attachmentPromptBlock = snapshot.documentPromptBlock.isEmpty ? nil : snapshot.documentPromptBlock }
                if usesAgentExecution, var state = runRecord.runtimeState {
                    state.attachmentSnapshotStorage = snapshot
                    try session.update(runRecord) { $0.runtimeState = state }
                }
            }

            if let consumingQueuedTurn {
                if let preparedScheduledClock { try ScheduledRequestPolicy.commitExecutionClock(preparedScheduledClock, turn: consumingQueuedTurn, session: session) }
                if let occurrence = try ScheduledRequestPolicy.occurrence(for: consumingQueuedTurn) {
                    try session.update(runRecord) { $0.scheduledTaskIDStorage = occurrence.task?.id; $0.scheduledOccurrenceIDStorage = occurrence.id }
                }
                try session.update(consumingQueuedTurn) { $0.admittedRunID = runRecord.id }
                context.startedBySchedule = ScheduledRequestPolicy.isScheduled(consumingQueuedTurn)
            }
            // Resolve every throwing identity check before registering work.
            // Nothing after startRun may compensate an already-owned Task.
            let retainedThread = try persistence.reference(to: thread, operation: "retain active chat")
            // A run a schedule started reasons with its task's own limit,
            // also after it was paused and resumed.
            let scheduledReasoningLimit = ScheduledRequestPolicy.settings(forRun: runRecord, in: thread)?.reasoningLimit
            let handle = try runtime.startRun(
                beforeStart: {
                    if consumingQueuedTurn != nil {
                        // One SwiftData transaction commits the capability
                        // fence, run, messages and queue claim before any Task
                        // can execute, after all supervisor refusal guards.
                        try requireModelContext(thread.modelContext, operation: "save chat turn")
                    }
                    // The window this run counts against is this chat's.
                    runtime.engine.contextCapTokens = thread.contextCapTokens
                },
                operation: ReasoningRunLimit.scoped(scheduledReasoningLimit) { [self, runtime] runID in
                    await pendingMemoryReview?.value
                    try Task.checkCancellation()
                    runtime.engine.beginContextInspection(runID: runID.uuid, threadID: thread.runtimeDescriptor.identity.threadID)
                    runtime.engine.contextInspection?.attribute([
                        .init(text: trimmed, kind: .request, source: .owner, role: "user", originalBytes: trimmed.utf8.count)
                    ])
                    updateAgentRunStatus(
                        runRecord,
                        status: .running,
                        runtime: runtime
                    )
                    if resumingRunRecord == nil {
                        try session.update(runRecord) { $0.attemptNumber = 1 }
                        // Only the latest task can Resume. A newly admitted
                        // task retires copies belonging to earlier tasks.
                        let retired = thread.runRecords.filter { $0.id != runRecord.id }
                            .compactMap { $0.runtimeState?.attachmentSnapshotStorage }
                        await Task.detached(priority: .utility) {
                            for snapshot in retired { try? snapshot.removeOwnedCopies() }
                        }.value
                    }
                    try requireModelContext(
                        thread.modelContext,
                        operation: "save agent run start"
                    )
                    if Task.isCancelled,
                       !(effectiveCouncilConfiguration != nil
                            && agentProjectPath == nil) {
                        throw CancellationError()
                    }


                    do {
                        try await context.agentAttachments?.validateSourcesAsync()
                        if usesAgentExecution {
                            try await prepareAgentAttachments(
                                context: context,
                                runtime: runtime,
                                reusingDocumentPromptBlock: acceptedAttachmentBlock
                            )
                            try await performAgentRunWithContinuity(
                                prompt: trimmed, projectPath: agentProjectPath,
                                settings: settings, context: context, runID: runID, runtime: runtime)
                        } else if effectiveCouncilConfiguration != nil {
                            try await performGeneralCouncilRun(
                                prompt: trimmed,
                                settings: settings,
                                context: context,
                                runID: runID,
                                runtime: runtime
                            )
                        } else {
                            if let snapshot = context.agentAttachments { showUnavailableAttachmentNotice(snapshot, context: context) }
                            try await performChatRun(
                                prompt: trimmed + (context.agentAttachments?.unavailableMediaNote ?? ""),
                                images: context.agentAttachments?.availableImages.map(\.url) ?? kept.images,
                                videos: context.agentAttachments?.availableVideos.map(\.url) ?? videos,
                                docs: docs,
                                reusingAttachmentPromptBlock:
                                    reusesAttachmentSnapshot
                                    ? acceptedAttachmentBlock
                                    : nil,
                                settings: settings,
                                context: context,
                                runID: runID,
                                runtime: runtime
                            )
                        }
                    } catch is CancellationError {
                        runtime.invalidateSession(for: thread.runtimeDescriptor)
                        throw CancellationError()
                    } catch {
                        // Drain observability before saving the durable pause/error
                        // envelope, so an older actor snapshot cannot replace it.
                        await runtime.engine.generationFinished()
                        await context.diagnosticLane.finishAndFlush()
                        runtime.invalidateSession(for: thread.runtimeDescriptor)
                        if settings.computerAppAccess != nil {
                            let diagnostic = context.computerSetupDiagnostic
                                ?? ((error is AgentRuntime.ToolCapabilityManifestError || error is AgentToolExposureError)
                                    ? .preparation(error, stage: .capabilityPreparation) : nil)
                            if let diagnostic {
                                appendToolCard(name: "computer_preparation", summary: "Computer",
                                    result: diagnostic.diagnostic.message, outcomeKind: .failed,
                                    computerDiagnostic: diagnostic, thread: thread,
                                    runIdentifier: runID.uuid)
                                context.computerSetupDiagnostic = nil
                            }
                        }
                        let computerRecovery: AgentRuntime.ComputerRecoveryReason? = {
                            guard let toolError = error as? ToolExecutionError else { return nil }
                            switch toolError {
                            case .computerRecoveryRequired(let reason): return reason
                            case .unverifiedCompletion:
                                return runRecord.runtimeState?.computerRecoveryStorage
                            default: return nil
                            }
                        }()
                        let computerUnknownOutcome: String? = {
                            guard let toolError = error as? ToolExecutionError else { return nil }
                            switch toolError {
                            case .computerOutcomeUnknown(let detail): return detail
                            // A pause after an action of unknown outcome is
                            // still that outcome's review, not a lost access.
                            case .unverifiedCompletion, .computerRecoveryRequired:
                                return runRecord.runtimeState?.computerUnknownOutcomeStorage.map {
                                    AgentRuntime.InterruptedToolCallPolicy.manualReviewMessage(for: $0)
                                }
                            default: return nil
                            }
                        }()
                        let reportedError: Error
                        if let computerUnknownOutcome {
                            reportedError = ToolExecutionError.computerOutcomeUnknown(computerUnknownOutcome)
                        } else if let computerRecovery {
                            reportedError = ToolExecutionError.computerRecoveryRequired(computerRecovery)
                        } else {
                            reportedError = error
                        }
                        if computerRecovery != nil || computerUnknownOutcome != nil,
                           var state = runRecord.runtimeState {
                            state.finalAnswer = nil
                            state.stopReason = nil
                            state.transition(to: .recovering, summary: reportedError.localizedDescription,
                                             stopReason: .toolFailure)
                            try session.update(runRecord) { $0.runtimeState = state }
                        }
                        if error is AgentRepetitionPause, var state = runRecord.runtimeState {
                            state.finalAnswer = nil
                            state.stopReason = nil
                            state.transition(to: .recovering, summary: error.localizedDescription, stopReason: .repetitiveGeneration)
                            try session.update(runRecord) { $0.runtimeState = state }
                        }
                        let emptyGenerationIsResumable = (error as? ToolExecutionError) == .noUsableFinalResponse
                            && runRecord.runtimeState?.taskContract?.goalPolicy == nil
                            && runRecord.runtimeState?.councilConfiguration == nil
                            && runRecord.runtimeState.map { Self.capabilityManifestResumeFailure(in: $0) == nil } == true
                        if emptyGenerationIsResumable, var state = runRecord.runtimeState {
                            state.finalAnswer = nil
                            state.stopReason = nil
                            state.transition(to: .recovering, summary: error.localizedDescription,
                                             stopReason: .emptyGeneration)
                            try session.update(runRecord) { $0.runtimeState = state }
                        }
                        var actionBudgetIsResumable = false
                        if case .callLimitReached = error as? ToolExecutionError,
                           var state = runRecord.runtimeState {
                            state.stopReason = .maximumSteps
                            state.transition(
                                to: .failed,
                                summary: error.localizedDescription,
                                stopReason: .maxSteps
                            )
                            actionBudgetIsResumable = AgentActionBudgetPolicy
                                .isResumableExhaustion(state)
                            try session.update(runRecord) { $0.runtimeState = state }
                        }
                        let councilFailureDetail: String? = {
                            guard let toolError = error as? ToolExecutionError,
                                  case .requiredCouncilReviewFailed(let detail) = toolError
                            else { return nil }
                            return detail
                        }()
                        let councilFailureIsResumable = councilFailureDetail != nil
                            && CouncilExecutionPolicy.failureDisposition(
                                state: runRecord.runtimeState
                            ) == .resumable
                        let councilFailureIsTerminal = councilFailureDetail != nil
                            && !councilFailureIsResumable
                        if let councilFailureDetail,
                           var state = runRecord.runtimeState {
                            let summaryPrefix = councilFailureIsTerminal
                                ? "Council cannot resume safely; start a new Council: "
                                : "Council paused before all three roles completed: "
                            let summary = summaryPrefix
                                + ChatContentPolicy.boundedFragment(
                                    councilFailureDetail,
                                    maximumBytes: 1_024
                                ).value
                            state.errors.append(.init(
                                step: state.currentStep,
                                message: summary,
                                occurredAt: .now
                            ))
                            state.transition(
                                to: councilFailureIsTerminal
                                    ? .failed
                                    : .recovering,
                                summary: summary,
                                stopReason: .toolFailure
                            )
                            try session.update(runRecord) { $0.runtimeState = state }
                        }
                        if usesStructuredRuntime,
                           Self.isContextLimitError(error)
                            || error is AgentContinuityError
                            || error is AgentRepetitionPause
                            || emptyGenerationIsResumable
                            || councilFailureIsResumable
                            || actionBudgetIsResumable
                            || computerRecovery != nil
                            || computerUnknownOutcome != nil
                            || (runRecord.runtimeState?.goalProgress?.outcome?.kind == .blocked && !context.startedBySchedule) {
                            if var state = runRecord.runtimeState {
                                state.nativeMemoryAdaptationStorage = context.nativeMemoryAdaptation
                                let memoryShortage: AgentRuntime.ContextMemoryShortage?
                                if case .contextMemoryShortage(_, let needed, let available) = error as? ChatContentLimitError {
                                    memoryShortage = .init(neededBytes: needed, availableBytes: available)
                                } else { memoryShortage = (error as? AgentMemoryRetryPause)?.shortage }
                                if let memoryShortage {
                                    if let model = runtime.engine.loadedModel, !runtime.engine.isExternalMLXLoaded {
                                        context.nativeMemoryAdaptation = AgentRuntime.NativeMemoryAdaptation(
                                            modelIdentifier: model.id, settings: settings.generationSettings,
                                            effectiveKVBits: runtime.engine.agentEffectiveKVBits)
                                        state.nativeMemoryAdaptationStorage = context.nativeMemoryAdaptation
                                    }
                                    state.contextMemoryShortageStorage = memoryShortage
                                } else {
                                    state.contextMemoryShortageStorage = nil
                                }
                                try session.update(runRecord) { $0.runtimeState = state }
                            }
                            updateAgentRunStatus(
                                runRecord,
                                status: .pausedResumable,
                                runtime: runtime
                            )
                            try session.update(runRecord) {
                                $0.lastError = ChatContentPolicy.boundedFragment(
                                    reportedError.localizedDescription,
                                    maximumBytes: ChatContentPolicy.maxErrorBytes
                                ).value
                            }
                            try requireModelContext(
                                thread.modelContext,
                                operation: "save paused agent run"
                            )
                        }
                        let reachedOutputLimit = (error as? ChatContentLimitError)
                            .map {
                                if case .assistantOutputTooLarge = $0 { return true }
                                return false
                            } ?? false
                        if !reachedOutputLimit {
                            _ = runtime.performIfRunning(runID) {
                                let target = context.currentMessage ?? assistantMessage
                                let remaining = max(
                                    0,
                                    ChatContentPolicy.maxAssistantOutputBytes
                                        - context.assistantOutputBytes
                                )
                                let fragment = ChatContentPolicy.boundedFragment(
                                    Self.friendlyError(
                                        reportedError,
                                        usedTools: usesAgentExecution,
                                        state: runRecord.runtimeState
                                    ),
                                    maximumBytes: remaining
                                )
                                updateOwnedModel(target, operation: "append run failure") {
                                    $0.content += fragment.value
                                    context.assistantOutputBytes += fragment.value.utf8.count
                                }
                            }
                        }
                        throw reportedError
                    }
                },
                runsOperationWhenInitiallyCancelled:
                    effectiveCouncilConfiguration != nil
                        && agentProjectPath == nil,
                cleanup: { [self, runtime] runID, outcome in
                    await finishRun(
                        runID: runID,
                        outcome: outcome,
                        context: context,
                        runtime: runtime
                    )
#if DEBUG
                    await cleanupCompletionBarrierForTesting?()
#endif
                },
                onCancel: { [self] runID in
                    context.diagnosticLane.cancelAndDrop()
                    cancelApproval(for: runID)
                },
                onCompletion: { [weak self, weak runtime,
                                 destination = ChatThreadReference(session: session, id: thread.id),
                                 completedRecordID = runRecord.id] runID, _ in
                    guard let self else { return }
                    // Cleanup has joined. Keep the exact handle and busy state
                    // until this synchronous supervisor completion boundary,
                    // including when the persisted destination is unavailable.
                    self.completeRun(runID: runID)
                    let review = context.takeAgentMemoryReview()
                    guard let runtime,
                          let runRecord = try? destination.run(id: completedRecordID).resolve() else { return }
                    // Pause is an explicit suspension of this task, not an
                    // invitation to silently start the next queued turn.
                    guard runRecord.status != .pausedByUser,
                          runRecord.status != .interruptedByShutdown,
                          runRecord.runtimeState?.computerRecoveryStorage == nil,
                          runRecord.runtimeState?.computerUnknownOutcomeStorage == nil
                    else { return }
                    Task { @MainActor in
                        await Task.yield()
                        guard let thread = try? destination.resolve() else { return }
                        if !(await self.processNextQueuedTurnWithProjectAccess(in: thread, runtime: runtime)),
                           !self.isGenerating, !self.admissionSuspended,
                           let review {
                            let reviewID = UUID()
                            self.agentMemoryReviewID = reviewID
                            self.agentMemoryReviewTask = Task(priority: .background) {
                                defer {
                                    if self.agentMemoryReviewID == reviewID {
                                        self.agentMemoryReviewTask = nil
                                        self.agentMemoryReviewID = nil
                                    }
                                }
                                await review()
                            }
                        }
                    }
                }
            )

            // A later run owns its own idle-unload lifecycle. Its eventual
            // unload must never be attributed to the previously completed
            // response whose automatic-unload window it superseded.
            automaticUnloadObservation?.cancel()
            automaticUnloadObservation = nil
            activeHandle = handle
            // The run reads the chat's own copies; a pasted image's file can go.
            kept.releaseImportedSources()
            agentMemoryReviewTask = nil
            agentMemoryReviewID = nil
            activeRunUsesStructuredRuntime = usesStructuredRuntime
            userPauseIntentRunID = nil
            activeThreadReference = retainedThread
            observeConversationCacheActivity(for: thread, engine: engine)
            activeRunReference = retainedThread.run(id: runRecord.id)
            activeRunStartedAt = context.startedAt
            autoApprovals.reset()
            isGenerating = true
            setRunActivity(
                effectiveCouncilConfiguration != nil
                    ? .preparingCouncil
                    : .text(computerOnly ? "Preparing Computer task…" : usesAgentExecution ? "Exploring project…" : "Preparing response…")
            )
            if resumingRunRecord != nil {
                savePersistedContext(failing: "clear resumed Agent error") {
                    try session.update(runRecord) { $0.lastError = nil }
                    try saveContext(runRecord.modelContext, operation: "clear resumed Agent error")
                }
            }
            return true
        } catch {
            // The supervisor commits a queued admission only after its guards
            // and cannot throw after that commit. Thus every catch is still
            // unscheduled; clearing this pending claim cannot replay started
            // work, even if the bounded cleanup save also fails.
            if let consumingQueuedTurn, let preparedScheduledClock {
                _ = savePersistedContext(failing: "restore unadmitted schedule clock") {
                    let clockSession = try persistenceSession(consumingQueuedTurn.modelContext, operation: "restore unadmitted schedule clock")
                    try ScheduledRequestPolicy.restoreUnadmittedClock(preparedScheduledClock, turn: consumingQueuedTurn, session: clockSession)
                }
            }
            if let consumingQueuedTurn,
               let unstartedRunID = context.runRecord?.id,
               consumingQueuedTurn.admittedRunID == unstartedRunID {
                _ = savePersistedContext(failing: "restore unstarted queued turn") {
                    try persistenceSession(consumingQueuedTurn.modelContext, operation: "restore unstarted queued turn")
                        .update(consumingQueuedTurn) { $0.admittedRunID = nil }
                }
            }
            if !admittedMessages.isEmpty {
                _ = savePersistedContext(failing: "restore rejected chat turn") {
                    try persistenceSession(thread.modelContext, operation: "restore rejected chat turn")
                        .update(thread) {
                            $0.messages.removeAll { message in admittedMessages.contains { $0 === message } }
                            $0.title = titleBeforeAdmission
                            $0.automaticTitleKindStorage = titleKindBeforeAdmission
                        }
                }
                for message in admittedMessages {
                    _ = savePersistedContext(failing: "discard rejected chat turn") {
                        try persistenceSession(message.modelContext, operation: "discard rejected chat turn").delete(message)
                    }
                }
            }
            if let runRecord = context.runRecord {
                runtime.releaseAgentContinuity(runID: runRecord.id)
            }
            if let runRecord = context.runRecord {
                if resumingRunRecord == nil,
                   let modelContext = runRecord.modelContext {
                    savePersistedContext(failing: "save discarded agent run") {
                        try persistenceSession(modelContext, operation: "save discarded agent run").delete(runRecord)
                        try saveContext(modelContext, operation: "save discarded agent run")
                    }
                } else if resumingRunRecord != nil {
                    // A synchronous supervisor refusal never owns the existing
                    // durable Resume. Restore its exact suspended snapshot
                    // instead of deleting the user's only recovery point.
                    // A refused supervisor preserves the old recovery point.
                    // Missing frozen input additionally needs a visible reason
                    // so Resume does not silently repeat the same refusal.
                    savePersistedContext(
                        failing: "restore Agent after rejected Resume start"
                    ) {
                        try persistenceSession(runRecord.modelContext, operation: "restore Agent after rejected Resume start")
                            .update(runRecord) {
                                $0.runtimeStateData = resumedStateData
                                $0.lastError = admissionRefusal ?? resumedLastError
                                if let resumedAttemptNumber { $0.attemptNumber = resumedAttemptNumber }
                                $0.nextRetryAt = resumedNextRetryAt
                                if let resumedStatusStorage { $0.statusStorage = resumedStatusStorage }
                                if let resumedUpdatedAt { $0.updatedAt = resumedUpdatedAt }
                            }
                        try saveContext(runRecord.modelContext, operation: "restore Agent after rejected Resume start")
                    }
                }
            }
            return false
        }
    }
}
