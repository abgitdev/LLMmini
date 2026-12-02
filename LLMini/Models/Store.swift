import Foundation
import Darwin
import Observation
import SwiftData

enum ChatStorageMode: String, CaseIterable, Identifiable, Sendable {
    case local
    case temporary

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .local: String(localized: "Local")
        case .temporary: String(localized: "Temporary")
        }
    }
}

enum ChatCreationIntent: Sendable {
    case chat
    case council

    func apply(to thread: ChatThread) {
        switch self {
        case .chat:
            break
        case .council:
            thread.title = "New Council"
            thread.automaticTitleKindStorage = "council"
            thread.councilEnabled = true
            thread.councilExpertPresetID = PersonaPresetLibrary.defaultExpertID
            thread.councilCriticPresetID = PersonaPresetLibrary.defaultCriticID
            thread.councilChairPresetID = PersonaPresetLibrary.defaultChairID
        }
    }
}

enum LocalChatStore {
    static let directoryName = storageNamespace(bundleIdentifier: Bundle.main.bundleIdentifier)

    /// Development hosts must never resolve the production chat store, legacy
    /// sandbox migration source, skills, or erasure helper target.
    static func storageNamespace(bundleIdentifier: String?) -> String {
        guard let bundleIdentifier, !bundleIdentifier.isEmpty,
              bundleIdentifier != ".", bundleIdentifier != "..",
              bundleIdentifier.unicodeScalars.allSatisfy({
                  CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-_").contains($0)
              }) else {
            #if DEBUG || LLMINI_RELEASE_ACCEPTANCE
            return "io.github.abgitdev.llmmini.dev"
            #else
            return "io.github.abgitdev.llmmini"
            #endif
        }
        return bundleIdentifier
    }
    static let fileName = "Chats.store"

    /// Inject locations and the opener together so failure tests never resolve
    /// or open the user's default store, even when exercising default migration.
    struct OpeningDependencies {
        let defaultStoreURL: (FileManager) throws -> URL
        let makeContainer: (URL) throws -> ModelContainer

        static var live: OpeningDependencies { OpeningDependencies(
            defaultStoreURL: { try LocalChatStore.defaultStoreURL(fileManager: $0) },
            makeContainer: { try LocalChatStore.makeContainer(at: $0) }
        ) }
    }

    static func defaultStoreURL(fileManager: FileManager = .default) throws -> URL {
        let applicationSupport = try fileManager.url(
            for: .applicationSupportDirectory,
            in: .userDomainMask,
            appropriateFor: nil,
            create: true
        )
        let directory = applicationSupport.appendingPathComponent(
            directoryName,
            isDirectory: true
        )
        try fileManager.createDirectory(
            at: directory,
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        return directory.appendingPathComponent(fileName, isDirectory: false)
    }

    static func makeContainer(at storeURL: URL) throws -> ModelContainer {
        let schema = chatSchema()
        let configuration = ModelConfiguration(
            "LocalChats",
            schema: schema,
            url: storeURL,
            allowsSave: true,
            cloudKitDatabase: .none
        )
        return try ModelContainer(for: schema, configurations: [configuration])
    }
}

enum TemporaryChatStore {
    static func makeContainer() throws -> ModelContainer {
        let schema = chatSchema()
        let configuration = ModelConfiguration(
            "TemporaryChats",
            schema: schema,
            isStoredInMemoryOnly: true,
            cloudKitDatabase: .none
        )
        return try ModelContainer(
            for: schema,
            configurations: [configuration]
        )
    }
}

private func chatSchema() -> Schema {
    Schema([
        ChatThread.self,
        StoredMessage.self,
        ProjectRecord.self,
        QueuedTurn.self,
        ContextCompactionRecord.self,
        AgentRunRecord.self,
        FileCheckpointRecord.self,
        StoredMemoryFact.self,
        ScheduledTask.self,
        ScheduledTaskRun.self,
    ])
}

@MainActor
private final class MemoryFactAccessOwner {
    weak var store: ChatStore?
    func validate(_ access: MemoryFactAccess) throws {
        guard let store else { throw MemoryFactError.foreignAccess }
        try store.validateMemoryFactAccess(access)
    }
}

/// Owns two deliberately separate SwiftData graphs. Local chats use the
/// unsandboxed Application Support store; temporary chats never enter that store.
@Observable
@MainActor
final class ChatStore {
    let persistence: ChatPersistenceCoordinator
    let structuredMemoryFacts: StructuredMemoryFactRepository
    private let memoryFactContext: ModelContext
    private let localFactStoreAvailable: Bool
    private let localContainer: ModelContainer
    private let temporaryContainer: ModelContainer
    private let localContext: ModelContext
    private let temporaryContext: ModelContext
    private var knowledgeDeletion: (@MainActor ([ChatRuntimeIdentity]) throws -> Void)?
    private var knowledgeEraseAll: (@MainActor () throws -> Void)?
    private let localStoreURL: URL
    private let erasure: ChatStoreErasure.Dependencies
    private let backgroundProcesses: TerminalBackgroundProcesses
    private let commandLogDirectory: URL
    private let promptCacheStore: AgentPromptCacheStore
    private let chatImages: ChatImageStore
    private(set) var erasureDetail: ChatStoreErasure.Detail?
    private(set) var erasureOutcome: ChatStoreErasure.Outcome?
    private(set) var isErasingChats = false
    private var historyErased = false
    private let fileManager: FileManager
    private var activeProjectRoots: [UUID: URL] = [:]
    /// Failed bookmark restoration belongs to its conversation, so the
    /// project selector can explain why the saved folder needs choosing again.
    private(set) var projectAccessRestorationErrors: [UUID: String] = [:]

    /// Chats in use. The sidebar, queues, model routes and scheduled tasks
    /// see only these; archived chats wait in `archivedThreads`.
    private(set) var threads: [ChatThread] = []

    /// Every project folder LLMmini knows, for the uninstall sheet's build files.
    func uninstallProjectRoots() -> [String] {
        let records = (try? localContext.fetch(FetchDescriptor<ProjectRecord>())) ?? []
        return Array(Set(records.map(\.rootPath) + threads.compactMap(\.projectPath))).sorted()
    }
    /// Most recently archived first.
    private(set) var archivedThreads: [ChatThread] = []
    /// Non-nil when the on-disk store could not be opened or a durable save
    /// of interrupted-run recovery failed. The UI must show this; it is not
    /// a silent fallback.
    private(set) var persistenceError: String?

    init(
        localStoreURL: URL? = nil,
        fileManager: FileManager = .default,
        opening: LocalChatStore.OpeningDependencies = .live,
        erasure: ChatStoreErasure.Dependencies = .live,
        commandLogDirectory: URL = CommandOutputLog.directory,
        promptCacheStore: AgentPromptCacheStore? = nil,
        chatImages: ChatImageStore? = nil,
        backgroundProcesses: TerminalBackgroundProcesses? = nil
    ) throws {
        self.fileManager = fileManager
        self.backgroundProcesses = backgroundProcesses ?? (localStoreURL == nil ? .shared : TerminalBackgroundProcesses())
        self.erasure = erasure
        self.commandLogDirectory = commandLogDirectory
        let resolvedStoreURL = try localStoreURL
            ?? opening.defaultStoreURL(fileManager)
        self.promptCacheStore = promptCacheStore ?? (localStoreURL == nil ? .shared
            : AgentPromptCacheStore(rootURL: resolvedStoreURL.deletingLastPathComponent()
                .appendingPathComponent("PromptCache", isDirectory: true)))
        self.chatImages = chatImages ?? (localStoreURL == nil ? .shared
            : ChatImageStore(rootURL: resolvedStoreURL.deletingLastPathComponent()
                .appendingPathComponent("ChatImages", isDirectory: true)))
        try fileManager.createDirectory(
            at: resolvedStoreURL.deletingLastPathComponent(),
            withIntermediateDirectories: true,
            attributes: [.posixPermissions: 0o700]
        )
        self.localStoreURL = resolvedStoreURL
        // Never remove an established store because opening it failed.
        // Preserve the files and propagate the error to the existing visible
        // unavailable-store fallback.
        // Erase before this store's ModelContainer opens. Keep the post-open
        // attempt too: it also removes SwiftData history.
        let wasPending = ChatStoreErasure.hasPendingErasure(at: resolvedStoreURL)
        if ChatStoreErasure.isRecognizableStore(at: resolvedStoreURL),
           ChatStoreErasure.needsErasure(at: resolvedStoreURL) {
            let marker = ChatStoreErasure.markPending(at: resolvedStoreURL)
            let report = marker == 0 ? erasure.attempt(resolvedStoreURL, 1_000)
                : .init(outcome: .failed(marker), detail: .init(step: .marker, code: marker))
            erasureDetail = report.detail
            erasureOutcome = report.outcome
            LocalLifecycleJournal.shared.recordErasure(report.detail)
            if report.outcome == .erased { _ = ChatStoreErasure.removePending(at: resolvedStoreURL) }
        }
        localContainer = try opening.makeContainer(resolvedStoreURL)
        temporaryContainer = try TemporaryChatStore.makeContainer()
        localContext = ModelContext(localContainer)
        temporaryContext = ModelContext(temporaryContainer)
        memoryFactContext = ModelContext(localContainer)
        memoryFactContext.autosaveEnabled = false
        persistence = ChatPersistenceCoordinator(
            contexts: [localContext, temporaryContext, memoryFactContext],
            didSave: {
                Self.hardenLocalStorePermissions(at: resolvedStoreURL, fileManager: fileManager)
            }
        )
        localContext.autosaveEnabled = true
        temporaryContext.autosaveEnabled = true
        localFactStoreAvailable = !localContainer.configurations.allSatisfy(\.isStoredInMemoryOnly)
        let memoryOwner = MemoryFactAccessOwner()
        structuredMemoryFacts = try StructuredMemoryFactRepository(context: memoryFactContext,
            persistence: persistence, validateAccess: { try memoryOwner.validate($0) })
        memoryOwner.store = self
        try refresh()
        migrateLegacyCouncilAgentCoupling()
        recoverInterruptedRuns()
        restoreProjectAccess(for: threads)
        if wasPending {
            try structuredMemoryFacts.deleteOrphanedChatFacts(retaining: Set((threads + archivedThreads).map(\.id)))
        }
        // Images leave with their chat. A temporary chat lost with its process
        // has no row here, so its folder goes now.
        try? self.chatImages.removeOrphans(retaining: Set((threads + archivedThreads).map(\.id)))
        // Chats deleted before this launch, including by builds that did not
        // erase them, must not survive in freed pages or the WAL.
        eraseDeletedChatContent()
        hardenLocalStorePermissions()
    }

    /// In-memory local+temporary graphs so a failed on-disk open does not
    /// abort launch. History from disk is not loaded.
    init(unavailableReason: String, fileManager: FileManager = .default,
         commandLogDirectory: URL = CommandOutputLog.directory,
         promptCacheStore: AgentPromptCacheStore = .shared,
         chatImages: ChatImageStore = .shared,
         backgroundProcesses: TerminalBackgroundProcesses = .shared) throws {
        self.fileManager = fileManager
        self.backgroundProcesses = backgroundProcesses
        self.erasure = .live
        self.commandLogDirectory = commandLogDirectory
        self.promptCacheStore = promptCacheStore
        self.chatImages = chatImages
        self.persistenceError = unavailableReason
        self.localStoreURL = fileManager.temporaryDirectory
            .appendingPathComponent("llmini-unavailable-\(UUID().uuidString).store")
        localContainer = try TemporaryChatStore.makeContainer()
        temporaryContainer = try TemporaryChatStore.makeContainer()
        localContext = ModelContext(localContainer)
        temporaryContext = ModelContext(temporaryContainer)
        memoryFactContext = ModelContext(localContainer)
        memoryFactContext.autosaveEnabled = false
        persistence = ChatPersistenceCoordinator(contexts: [localContext, temporaryContext, memoryFactContext])
        localContext.autosaveEnabled = true
        temporaryContext.autosaveEnabled = true
        localFactStoreAvailable = false
        let memoryOwner = MemoryFactAccessOwner()
        structuredMemoryFacts = try StructuredMemoryFactRepository(context: memoryFactContext,
            persistence: persistence, validateAccess: { try memoryOwner.validate($0) })
        memoryOwner.store = self
        threads = []
    }

    @discardableResult
    func createThread(
        mode: ChatStorageMode,
        intent: ChatCreationIntent = .chat
    ) throws -> ChatThread {
        let thread = ChatDefaults.makeThread()
        thread.isTemporaryStorage = mode == .temporary
        intent.apply(to: thread)
        let context = mode == .temporary ? temporaryContext : localContext
        let session = try persistence.session(for: context, operation: "create chat")
        try session.insert(thread)
        do {
            try session.save(operation: "create chat")
            try refresh()
            hardenLocalStorePermissions()
            return thread
        } catch {
            // A failed new chat must not discard another chat's unsaved
            // response or task receipts in this shared context.
            try? session.delete(thread)
            try? refresh()
            throw error
        }
    }

    /// Deletes chats for good: their rows, knowledge data, SwiftData history
    /// and the freed bytes in the store files. The app offers this only in the
    /// Archive, or to undo a chat it created a moment ago.
    @discardableResult
    func delete(_ threadsToDelete: Set<ChatThread>) throws -> ChatStoreErasure.Outcome {
        guard !threadsToDelete.isEmpty else { return .notNeeded }
        guard backgroundProcesses.delete(chats: Set(threadsToDelete.map {
            let identity = $0.runtimeDescriptor.identity
            return TerminalBackgroundProcesses.Chat(id: identity.threadID, scope: identity.scope)
        })) else { throw GitChildControl.CleanupFailure() }
        for thread in threadsToDelete {
            let session = try persistence.session(for: thread.modelContext, operation: "delete chats")
            try session.update(thread) { _ in }
        }
        for thread in threadsToDelete {
            let evidenceOwners = Set([thread.runtimeDescriptor.identity.threadID] + thread.runRecords.map(\.id))
            SavedContextPresentation.erase(ids: evidenceOwners)
            ContextEvidencePaging.erase(owners: evidenceOwners)
            for message in thread.messages { message.clearPresentationCache() }
            for run in thread.runRecords { run.clearPresentationCache() }
        }
        let local = threadsToDelete.filter { $0.modelContext === localContext }
        let temporary = threadsToDelete.filter { $0.modelContext === temporaryContext }
        let localIDs = local.map(\.id)
        let temporaryIDs = temporary.map(\.id)
        if !local.isEmpty { try markErasurePending() }
        try requireKnowledgeDeletionIfPresent()
        // Remove content-bearing command caches while their owning run IDs
        // still exist. A failure leaves the chat available for a deletion retry.
        try CommandOutputLog.erase(runIDs: Self.commandLogRunIDs(in: Array(threadsToDelete)), in: commandLogDirectory)
        try ContextEvidenceArchive.erase(owners: Set(threadsToDelete.flatMap { [$0.runtimeDescriptor.identity.threadID] + $0.runRecords.map(\.id) }))
        for id in localIDs + temporaryIDs { try promptCacheStore.delete(chatID: id) }
        for thread in threadsToDelete {
            for run in thread.runRecords { try run.runtimeState?.attachmentSnapshotStorage?.removeOwnedCopies() }
            for turn in thread.queuedTurns {
                if let bytes = turn.attachmentReceiptData, let input = try? PreparedAttachmentInput.decode(bytes) {
                    try input.snapshot.removeOwnedCopies()
                }
            }
        }
        try knowledgeDeletion?(threadsToDelete.map { $0.runtimeDescriptor.identity })
        try structuredMemoryFacts.deleteSavedByChats(Set(localIDs + temporaryIDs))
        let localSession = try persistence.session(for: localContext, operation: "delete local chats")
        let temporarySession = try persistence.session(for: temporaryContext, operation: "delete temporary chats")
        // Flush only participating contexts before their synchronous deletion.
        // No task can interleave between this save and the deletion/rollback,
        // so rollback cannot erase a sibling's pending answer or effect receipt.
        if !local.isEmpty { try localSession.save(operation: "prepare local chat deletion") }
        if !temporary.isEmpty { try temporarySession.save(operation: "prepare temporary chat deletion") }
        // Images are the last content removed ahead of the rows: a refusal
        // above leaves them with the chat.
        for id in localIDs + temporaryIDs { try chatImages.delete(chatID: id) }
        Self.removeImportedAttachments(of: threadsToDelete)
        Self.removeMCPWorkingFolders(of: threadsToDelete)
        var localDeletionSaved = false
        var temporaryDeletionSaved = false
        do {
            if !local.isEmpty {
                let deletedIDs = Set(localIDs)
                let queuedIDs = Set(local.flatMap { $0.queuedTurns.map(\.id) })
                let runIDs = Set(local.flatMap { $0.runRecords.map(\.id) })
                let ownedTasks = local.flatMap(\.scheduledTasks)
                let ownedRuns = Set(ownedTasks.flatMap { $0.runs.map(\.id) })
                // The chat's own schedules and their runs go with its cascade.
                // Another chat's run history keeps its row without our IDs.
                for run in try localContext.fetch(FetchDescriptor<ScheduledTaskRun>()) where
                    !ownedRuns.contains(run.id) && (run.targetThreadID.map(deletedIDs.contains) == true
                    || run.queuedTurnID.map(queuedIDs.contains) == true
                    || run.agentRunID.map(runIDs.contains) == true) {
                    try eraseScheduledRunContent(run, session: localSession)
                }
            }
            for thread in local { try localSession.delete(thread) }
            if !local.isEmpty {
                try localSession.save(operation: "delete local chats")
                localDeletionSaved = true
                AgentTerminalFeed.shared.erase(chatIDs: Set(localIDs))
                for id in localIDs {
                    activeProjectRoots.removeValue(forKey: id)?.llminiEndWorkspaceAccess()
                    projectAccessRestorationErrors.removeValue(forKey: id)
                }
            }
            for thread in temporary { try temporarySession.delete(thread) }
            if !temporary.isEmpty {
                try temporarySession.save(operation: "delete temporary chats")
                temporaryDeletionSaved = true
                AgentTerminalFeed.shared.erase(chatIDs: Set(temporaryIDs))
                for id in temporaryIDs {
                    activeProjectRoots.removeValue(forKey: id)?.llminiEndWorkspaceAccess()
                    projectAccessRestorationErrors.removeValue(forKey: id)
                }
            }
            try refresh()
            hardenLocalStorePermissions()
        } catch {
            if !local.isEmpty && !localDeletionSaved { localContext.rollback() }
            if !temporary.isEmpty && !temporaryDeletionSaved { temporaryContext.rollback() }
            try? refresh()
            throw error
        }
        // The in-memory transcript needs no SQLite erasure; its command logs
        // were removed with the same run ownership above.
        return local.isEmpty ? .notNeeded : eraseDeletedChatContent()
    }

    /// Removing a chat from the sidebar archives it. Nothing is deleted:
    /// restore returns the chat with its messages, runs and tasks.
    func archive(_ threadsToArchive: Set<ChatThread>, at date: Date = .now) throws {
        try setArchivedDate(date, for: threadsToArchive.filter { !$0.isArchived }, operation: "archive chats")
        for thread in threadsToArchive {
            activeProjectRoots.removeValue(forKey: thread.id)?.llminiEndWorkspaceAccess()
            projectAccessRestorationErrors.removeValue(forKey: thread.id)
        }
    }

    func restore(_ threadsToRestore: Set<ChatThread>) throws {
        let restored = threadsToRestore.filter(\.isArchived)
        try setArchivedDate(nil, for: restored, operation: "restore chats")
        restoreProjectAccess(for: Array(restored))
    }

    private func setArchivedDate(_ date: Date?, for targets: Set<ChatThread>, operation: String) throws {
        guard !targets.isEmpty else { return }
        // Resolve every owner before the first change, so a foreign chat
        // cannot leave the selection half archived.
        let owned: [(thread: ChatThread, session: ChatPersistenceSession, previous: Date?)] =
            try targets.map { thread in
                let session = try persistence.session(for: thread.modelContext, operation: operation)
                try session.update(thread) { _ in }
                return (thread, session, thread.archivedAtStorage)
            }
        do {
            for entry in owned { try entry.session.update(entry.thread) { $0.archivedAtStorage = date } }
            for entry in owned { try entry.session.save(operation: operation) }
        } catch {
            // A context-wide rollback would also drop another chat's pending
            // answer; put back only the dates changed here.
            for entry in owned { try? entry.session.update(entry.thread) { $0.archivedAtStorage = entry.previous } }
            try? refresh()
            throw error
        }
        try refresh()
    }

    /// SQLite keeps deleted rows in freed pages and old WAL frames, and
    /// SwiftData keeps deleted objects' IDs and dates in its change history.
    @discardableResult
    private func eraseDeletedChatContent() -> ChatStoreErasure.Outcome {
        guard !localContainer.configurations.allSatisfy(\.isStoredInMemoryOnly) else { return .notNeeded }
        do { try markErasurePending() }
        catch {
            return publishErasure(.init(outcome: .failed(erasureDetail?.code ?? 1),
                                       detail: erasureDetail ?? .init(step: .marker, code: 1)))
        }
        do {
            historyErased = false
            try localContext.deleteHistory(HistoryDescriptor<DefaultHistoryTransaction>())
            historyErased = true
        } catch {
            return publishErasure(.init(outcome: .failed(1), detail: .init(step: .history, code: 1)))
        }
        return publishErasure(erasure.attempt(localStoreURL, 1_000))
    }

    func memoryFactCount(savedBy threads: Set<ChatThread>) throws -> Int {
        try structuredMemoryFacts.count(savedBy: Set(threads.map(\.id)))
    }

    /// Archive and Privacy share this path. The UI joins model/Knowledge work
    /// first; SQLite retries never carry a ModelContext off the main actor.
    func deletePermanently(_ threads: Set<ChatThread>) async throws -> ChatStoreErasure.Outcome {
        guard !isErasingChats else { throw KnowledgeError.busy }
        isErasingChats = true
        defer { isErasingChats = false }
        let outcome = try delete(threads)
        return await finishErasure(after: outcome)
    }

    func eraseAllChats(includingManualMemoryFacts: Bool) async throws -> ChatStoreErasure.Outcome {
        guard !isErasingChats else { throw KnowledgeError.busy }
        isErasingChats = true
        defer { isErasingChats = false }
        guard backgroundProcesses.eraseAll() else { throw GitChildControl.CleanupFailure() }
        try markErasurePending()
        try requireKnowledgeDeletionIfPresent()
        if knowledgeDeletion != nil && knowledgeEraseAll == nil { throw KnowledgeError.unavailable }
        try knowledgeEraseAll?()
        // Include orphaned snapshots even when no chat rows remain.
        try promptCacheStore.clearAll()
        try chatImages.clearAll()
        // Temporary chats' command output, including what a crash left behind.
        try CommandOutputLog.eraseTemporary(in: commandLogDirectory)
        try AgentPassLog.eraseAll()
        try structuredMemoryFacts.eraseAll(includingManual: includingManualMemoryFacts)
        // Every schedule belongs to a chat, so its runs leave with the chats.
        // Runs already detached from any schedule have nothing left to keep.
        let session = try persistence.session(for: localContext, operation: "erase all chat run references")
        for run in try localContext.fetch(FetchDescriptor<ScheduledTaskRun>()) where run.task == nil {
            try session.delete(run)
        }
        try session.save(operation: "erase all chat run references")
        let all = Set(threads + archivedThreads)
        AgentTerminalFeed.shared.eraseAll()
        // Even an empty chat list may have orphaned facts/history to erase.
        let outcome = try delete(all)
        return await finishErasure(after: outcome == .notNeeded ? eraseDeletedChatContent() : outcome)
    }

    private func finishErasure(after initial: ChatStoreErasure.Outcome) async -> ChatStoreErasure.Outcome {
        if initial == .erased || initial == .notNeeded { return initial }
        let url = localStoreURL, dependencies = erasure
        for delay in dependencies.retryDelays {
            do { try await Task.sleep(for: delay); try Task.checkCancellation() }
            catch { return initial }
            // History is a separate success condition; a VACUUM cannot remove
            // still-live history rows when deleteHistory failed earlier.
            do {
                try localContext.deleteHistory(HistoryDescriptor<DefaultHistoryTransaction>())
                historyErased = true
            }
            catch { continue }
            let report = await Task.detached(priority: .utility) { dependencies.attempt(url, 100) }.value
            if publishErasure(report) == .erased { return .erased }
        }
        do {
            try localContext.deleteHistory(HistoryDescriptor<DefaultHistoryTransaction>())
            historyErased = true
        }
        catch { return publishErasure(.init(outcome: .failed(1), detail: .init(step: .history, code: 1))) }
        let report = await Task.detached(priority: .utility) { dependencies.child(url) }.value
        return publishErasure(report)
    }

    private func eraseScheduledRunContent(_ run: ScheduledTaskRun, session: ChatPersistenceSession) throws {
        try session.update(run) {
            $0.targetThreadID = nil; $0.queuedTurnID = nil; $0.agentRunID = nil
            $0.detail = nil; $0.reviewedTaskContractData = nil; $0.accessConfigurationData = nil
            $0.modelChoiceData = nil; $0.requiredComputerBundleIdentifier = nil
            $0.modeStorage = nil; $0.computerGrantRevision = nil; $0.executionDate = nil; $0.executionTimeZone = nil
        }
    }

    private func markErasurePending() throws {
        guard localFactStoreAvailable else { return }
        let code = ChatStoreErasure.markPending(at: localStoreURL)
        guard code == 0 else {
            erasureDetail = .init(step: .marker, code: code)
            erasureOutcome = .failed(code)
            LocalLifecycleJournal.shared.recordErasure(.init(step: .marker, code: code))
            throw CocoaError(.fileWriteUnknown)
        }
    }

    private func publishErasure(_ report: ChatStoreErasure.Report) -> ChatStoreErasure.Outcome {
        var report = report
        if report.outcome == .erased {
            let code = ChatStoreErasure.removePending(at: localStoreURL)
            if code != 0 { report = .init(outcome: .failed(code), detail: .init(step: .marker, code: code)) }
        }
        erasureDetail = report.detail
        erasureOutcome = report.outcome
        LocalLifecycleJournal.shared.recordErasure(report.detail)
        hardenLocalStorePermissions()
        return report.outcome
    }

    private func requireKnowledgeDeletionIfPresent() throws {
        let index = localStoreURL.deletingLastPathComponent().appendingPathComponent("Knowledge/Knowledge.sqlite")
        guard knowledgeDeletion != nil || !fileManager.fileExists(atPath: index.path) else { throw KnowledgeError.unavailable }
    }

    /// Explicit storage choice. Actual owner context decides whether Local is
    /// available; mutable presentation metadata cannot route data onto disk.
    func setMemoryFactStorage(_ storage: MemoryFactStorage, for thread: ChatThread) throws {
        let session = try memoryFactOwnerSession(thread)
        if storage == .local {
            guard thread.modelContext === localContext && localFactStoreAvailable else {
                throw MemoryFactError.localUnavailable
            }
        }
        let current = try memoryFactStorage(thread)
        guard current != storage else { return }
        let previous = thread.memoryFactStorageRaw
        let revision = thread.memoryFactSelectionRevision
        try session.update(thread) {
            $0.memoryFactStorageRaw = storage.rawValue
            $0.memoryFactSelectionRevision = UUID()
        }
        do {
            try session.save(operation: "save structured memory storage")
        } catch {
            try session.update(thread) {
                $0.memoryFactStorageRaw = previous
                $0.memoryFactSelectionRevision = revision
            }
            throw error
        }
    }

    func memoryFactAccess(for thread: ChatThread, scope: MemoryFactScope) throws -> MemoryFactAccess {
        _ = try memoryFactOwnerSession(thread)
        let storage = try memoryFactStorage(thread)
        if storage == .local {
            guard thread.modelContext === localContext && localFactStoreAvailable else {
                throw MemoryFactError.localUnavailable
            }
        }
        try MemoryFactPolicy.validateScope(scope)
        if case .workspace(let expected) = scope {
            guard thread.projectPath == expected.path,
                  let current = try? AgentRuntime.WorkspaceRootBinding.capture(path: expected.path),
                  current == expected else { throw MemoryFactError.workspaceChanged }
        }
        return MemoryFactAccess(repositoryID: structuredMemoryFacts.repositoryID,
            chat: thread.runtimeDescriptor.identity, storage: storage, scope: scope,
            selectionRevision: thread.memoryFactSelectionRevision)
    }

    // Runtime adapters carry only the registered immutable identity.
    private func memoryFactThread(for identity: ChatRuntimeIdentity) throws -> ChatThread {
        guard let scope = identity.scope,
              let context = [localContext, temporaryContext].first(where: {
                  ChatRuntimeScope.identity(for: $0) == scope
              }) else { throw MemoryFactError.foreignAccess }
        let owner = try persistence.session(for: context, operation: "resolve structured memory chat")
        let thread = try owner.thread(id: identity.threadID)
        _ = try memoryFactOwnerSession(thread)
        return thread
    }

    /// Resolve knowledge routing through the same registered context boundary.
    func knowledgeThread(for identity: ChatRuntimeIdentity) throws -> ChatThread {
        try memoryFactThread(for: identity)
    }

    /// Explicit actual-owner boundary; never a derived path in a source folder.
    func knowledgeStorage(for identity: ChatRuntimeIdentity) throws -> KnowledgeStorage {
        let thread = try memoryFactThread(for: identity)
        return thread.modelContext === localContext && localFactStoreAvailable ? .local : .temporary
    }
    func makeKnowledgeOwnedDirectory() throws -> URL? {
        guard localFactStoreAvailable else { return nil }
        let parent = localStoreURL.deletingLastPathComponent()
        let child = parent.appendingPathComponent("Knowledge", isDirectory: true)
        try WorkspaceRootValidator.withValidatedDirectoryDescriptor(parent) { _, fd in
            if mkdirat(fd, "Knowledge", 0o700) != 0, errno != EEXIST { throw KnowledgeError.storage }
        }
        // Existing directories are checked, not chmod'd or replaced.
        let root = try WorkspaceRootValidator.validatedDirectory(child)
        try WorkspaceRootValidator.withValidatedDirectoryDescriptor(root.url) { _, fd in
            var info = stat()
            guard fstat(fd, &info) == 0, info.st_uid == getuid(), info.st_mode & 0o777 == 0o700 else { throw KnowledgeError.storage }
        }
        return root.url
    }
    func bindKnowledgeDeletion(_ callback: @escaping @MainActor ([ChatRuntimeIdentity]) throws -> Void) throws {
        guard knowledgeDeletion == nil else { throw KnowledgeError.storage }
        knowledgeDeletion = callback
    }

    func bindKnowledgeEraseAll(_ callback: @escaping @MainActor () throws -> Void) throws {
        guard knowledgeEraseAll == nil else { throw KnowledgeError.storage }
        knowledgeEraseAll = callback
    }

    func memoryFactStorage(for identity: ChatRuntimeIdentity) throws -> MemoryFactStorage {
        try memoryFactStorage(memoryFactThread(for: identity))
    }

    func canUseLocalMemoryFacts(for identity: ChatRuntimeIdentity) throws -> Bool {
        let thread = try memoryFactThread(for: identity)
        return thread.modelContext === localContext && localFactStoreAvailable
    }

    func setMemoryFactStorage(_ storage: MemoryFactStorage, for identity: ChatRuntimeIdentity) throws {
        try setMemoryFactStorage(storage, for: memoryFactThread(for: identity))
    }

    func memoryFactAccess(for identity: ChatRuntimeIdentity, scope: MemoryFactScope) throws -> MemoryFactAccess {
        try memoryFactAccess(for: memoryFactThread(for: identity), scope: scope)
    }

    fileprivate func validateMemoryFactAccess(_ access: MemoryFactAccess) throws {
        guard access.repositoryID == structuredMemoryFacts.repositoryID,
              let scope = access.chat.scope,
              let context = [localContext, temporaryContext].first(where: {
                  ChatRuntimeScope.identity(for: $0) == scope
              }) else { throw MemoryFactError.foreignAccess }
        let session = try persistence.session(for: context, operation: "resolve structured memory chat")
        let thread = try session.thread(id: access.chat.threadID)
        let current = try memoryFactAccess(for: thread, scope: access.scope)
        guard current == access else { throw MemoryFactError.accessChanged }
    }

    private func memoryFactOwnerSession(_ thread: ChatThread) throws -> ChatPersistenceSession {
        guard let context = thread.modelContext, context === localContext || context === temporaryContext else {
            throw MemoryFactError.foreignAccess
        }
        let session = try persistence.session(for: context, operation: "validate structured memory chat")
        try session.update(thread) { _ in }
        guard try session.thread(id: thread.id) === thread else { throw ChatPersistenceError.ambiguousIdentity }
        return session
    }

    private func memoryFactStorage(_ thread: ChatThread) throws -> MemoryFactStorage {
        guard let raw = thread.memoryFactStorageRaw else { return .session }
        guard let storage = MemoryFactStorage(rawValue: raw) else { throw MemoryFactError.invalidStorageSelection }
        return storage
    }

    func saveLocalChanges() throws {
        try save(localContext, operation: "save local chats")
        hardenLocalStorePermissions()
    }

    func setChatSetting<Value>(
        _ thread: ChatThread,
        keyPath: ReferenceWritableKeyPath<ChatThread, Value>,
        value: Value,
        operation: String
    ) throws {
        guard ChatSettingsSnapshot.supports(keyPath) else {
            throw ChatSettingsMutationError.unsupportedSetting
        }
        try updateChatSettings(thread, operation: operation) {
            $0[keyPath: keyPath] = value
        }
    }

    /// `change` may edit chat settings only. Keep transcript/run mutations and
    /// project authorization in their dedicated operations. Save synchronously
    /// before callers invalidate the model session or acknowledge the edit.
    func updateChatSettings(
        _ thread: ChatThread,
        operation: String,
        change: (ChatThread) -> Void
    ) throws {
        let session = try persistence.session(for: thread.modelContext, operation: operation)
        let snapshot = ChatSettingsSnapshot(thread)
        try session.update(thread, change)
        do {
            try session.save(operation: operation)
        } catch {
            // A context-wide rollback would erase unrelated pending transcript
            // changes or already recorded workspace effects in another task.
            try session.update(thread) { snapshot.restore(on: $0) }
            throw error
        }
    }

    /// Call only after the runtime has already invalidated its KV session.
    /// Retain the true zero usage in memory if saving fails; restoring a stale
    /// token count cannot restore the discarded runtime cache.
    func resetContextUsage(_ thread: ChatThread, operation: String) throws {
        let session = try persistence.session(for: thread.modelContext, operation: operation)
        try session.update(thread) { $0.contextTokens = 0 }
        try session.save(operation: operation)
    }

    /// Path entry changes metadata, never carries authority from the prior
    /// folder. Publish the saved change before releasing its security scope.
    func updateProjectPath(_ path: String?, for thread: ChatThread) throws {
        let operation = "save project path"
        let session = try persistence.session(for: thread.modelContext, operation: operation)
        try session.update(thread) { _ in }
        guard thread.projectPath != path else {
            if path == nil {
                activeProjectRoots.removeValue(forKey: thread.id)?.llminiEndWorkspaceAccess()
                projectAccessRestorationErrors.removeValue(forKey: thread.id)
            }
            return
        }
        let settings = ChatSettingsSnapshot(thread)
        let oldPath = thread.projectPath
        let oldBookmark = thread.projectBookmarkData
        let oldIdentifier = thread.projectIdentifierStorage
        let oldMemoryFactRevision = thread.memoryFactSelectionRevision
        try session.update(thread) {
            $0.projectPath = path
            $0.memoryFactSelectionRevision = UUID()
            $0.projectBookmarkData = nil
            $0.projectIdentifierStorage = nil
            $0.workspaceAccessModeStorage = nil
            if $0.projectAccessModeStorage != ProjectAccessMode.chatOnly.rawValue {
                $0.projectAccessModeStorage = ProjectAccessMode.askBeforeChanges.rawValue
            }
            $0.agentMode = false
            $0.projectContextEnabled = false
            $0.contextTokens = 0
        }
        do {
            try session.save(operation: operation)
        } catch {
            try session.update(thread) {
                settings.restore(on: $0)
                $0.projectPath = oldPath
                $0.projectBookmarkData = oldBookmark
                $0.projectIdentifierStorage = oldIdentifier
                $0.memoryFactSelectionRevision = oldMemoryFactRevision
            }
            throw error
        }
        AppLaunchSessions.shared.removeProject(from: thread.runtimeDescriptor.identity)
        activeProjectRoots.removeValue(forKey: thread.id)?.llminiEndWorkspaceAccess()
        projectAccessRestorationErrors.removeValue(forKey: thread.id)
    }

    func authorizeProjectRoot(
        _ root: ValidatedWorkspaceRoot,
        for thread: ChatThread,
        enableFolderAfterRebind: Bool = false,
        enableAgentAfterRebind: Bool = false,
        projectAccessMode: ProjectAccessMode? = nil,
        workspaceAccessMode: WorkspaceAccessMode? = nil,
        accessURL: URL? = nil
    ) throws {
        let operation = "authorize project folder"
        let session = try persistence.session(for: thread.modelContext, operation: operation)
        try session.update(thread) { _ in }
        let url = root.url
        // Keep the original Powerbox/bookmark URL alive. Standardizing it can
        // discard the capability carried by that URL; only its path is used
        // for the canonical workspace identity.
        let scopeURL = accessURL ?? root.url
        guard WorkspaceRootValidator.normalizedURL(scopeURL).path == root.url.path else {
            throw WorkspaceRootValidationError.invalidDirectory(scopeURL.path)
        }
        guard scopeURL.llminiBeginWorkspaceAccess() else {
            throw WorkspaceRootValidationError.accessFailed(scopeURL.path, EACCES)
        }
        var published = false
        defer { if !published { scopeURL.llminiEndWorkspaceAccess() } }
        guard try WorkspaceRootValidator.validatedDirectory(scopeURL) == root,
              let context = thread.modelContext else {
            throw WorkspaceRootValidationError.invalidDirectory(url.path)
        }
        let bookmark = try scopeURL.bookmarkData(
            options: WorkspaceBookmarkPolicy.creationOptions,
            includingResourceValuesForKeys: nil,
            relativeTo: nil
        )
        let settings = ChatSettingsSnapshot(thread)
        let oldPath = thread.projectPath
        let oldBookmark = thread.projectBookmarkData
        let oldIdentifier = thread.projectIdentifierStorage
        let oldMemoryFactRevision = thread.memoryFactSelectionRevision
        let projects = try context.fetch(FetchDescriptor<ProjectRecord>())
        let existing = projects.first { !$0.isDeleted && $0.rootPath == url.path }
        let project = existing ?? ProjectRecord(
            name: url.lastPathComponent, rootPath: url.path, bookmarkData: bookmark
        )
        let oldProjectName = project.name
        let oldProjectBookmark = project.bookmarkData
        let oldProjectUpdatedAt = project.updatedAt
        if existing == nil { try session.insert(project) }
        do {
            try session.update(project) {
                $0.name = url.lastPathComponent
                $0.bookmarkData = bookmark
                $0.updatedAt = .now
            }
            try session.update(thread) {
                if $0.projectPath != url.path { $0.workspaceAccessModeStorage = nil }
                $0.projectBookmarkData = bookmark
                $0.projectPath = url.path
                $0.memoryFactSelectionRevision = UUID()
                $0.projectIdentifierStorage = project.id.uuidString.lowercased()
                if enableFolderAfterRebind { $0.projectContextEnabled = true }
                if enableAgentAfterRebind { $0.agentMode = true }
                if let projectAccessMode {
                    $0.projectAccessModeStorage = projectAccessMode.rawValue
                    $0.agentMode = projectAccessMode != .chatOnly
                    $0.projectContextEnabled = projectAccessMode != .chatOnly
                }
                if let workspaceAccessMode { $0.workspaceAccessMode = workspaceAccessMode }
                if $0.agentMode { AgentSamplingDefaults.applyIfNeeded(to: $0) }
                $0.contextTokens = 0
            }
            // Recheck the selected directory identity after bookmark creation.
            guard try WorkspaceRootValidator.validatedDirectory(scopeURL) == root else {
                throw WorkspaceRootValidationError.invalidDirectory(url.path)
            }
            try session.save(operation: operation)
        } catch {
            try session.update(thread) {
                settings.restore(on: $0)
                $0.projectPath = oldPath
                $0.projectBookmarkData = oldBookmark
                $0.projectIdentifierStorage = oldIdentifier
                $0.memoryFactSelectionRevision = oldMemoryFactRevision
            }
            if existing == nil {
                try session.delete(project)
            } else {
                try session.update(project) {
                    $0.name = oldProjectName
                    $0.bookmarkData = oldProjectBookmark
                    $0.updatedAt = oldProjectUpdatedAt
                }
            }
            throw error
        }
        if oldPath != url.path { AppLaunchSessions.shared.removeProject(from: thread.runtimeDescriptor.identity) }
        let previousRoot = activeProjectRoots.updateValue(scopeURL, forKey: thread.id)
        published = true
        previousRoot?.llminiEndWorkspaceAccess()
        projectAccessRestorationErrors.removeValue(forKey: thread.id)
        hardenLocalStorePermissions()
    }

    func shutdown() throws {
        // Complete every throwing operation before releasing project access or
        // clearing volatile data. A failed Quit keeps its chats and facts.
        try eraseTemporaryCommandLogs()
        try saveLocalChanges()
        try discardTemporaryChats()
        for url in activeProjectRoots.values {
            url.llminiEndWorkspaceAccess()
        }
        activeProjectRoots.removeAll()
        projectAccessRestorationErrors.removeAll()
        structuredMemoryFacts.clearSession()
        if localFactStoreAvailable, ChatStoreErasure.hasPendingErasure(at: localStoreURL) {
            // Quit has a separate, short budget and never launches a child.
            let report = erasure.attempt(localStoreURL, 800)
            _ = publishErasure(historyErased ? report
                : .init(outcome: .failed(1), detail: .init(step: .history, code: 1)))
        }
    }

    func discardTemporaryChats() throws {
        try eraseTemporaryCommandLogs()
        for thread in (threads + archivedThreads).filter(\.isTemporary) { try chatImages.delete(chatID: thread.id) }
        Self.removeImportedAttachments(of: (threads + archivedThreads).filter(\.isTemporary))
        Self.removeMCPWorkingFolders(of: (threads + archivedThreads).filter(\.isTemporary))
        AgentTerminalFeed.shared.erase(chatIDs: Set((threads + archivedThreads).filter(\.isTemporary).map(\.id)))
        temporaryContext.rollback()
        threads.removeAll(where: \.isTemporary)
        archivedThreads.removeAll(where: \.isTemporary)
    }

    /// Pasted and dropped files a chat sent are kept in the attachment store
    /// under their own names; they go with the chat rather than days later.
    private static func removeImportedAttachments(of threads: some Sequence<ChatThread>) {
        for thread in threads {
            var paths: [String] = []
            for message in thread.messages { paths += message.imagePaths; paths += message.videoPaths; paths += message.docPaths }
            for turn in thread.queuedTurns { paths += turn.imagePaths; paths += turn.videoPaths; paths += turn.documentPaths }
            for path in paths { AgentAttachmentStore.shared.removeImported(URL(fileURLWithPath: path)) }
        }
    }

    /// The folder an MCP server of a chat without a project ran in holds what
    /// that server wrote; it goes with the chat. A link there is removed, not followed.
    private static func removeMCPWorkingFolders(of threads: some Sequence<ChatThread>) {
        for thread in threads {
            let folder = MCPChatSession.workingFolder(chat: thread.id)
            var info = stat()
            guard lstat(folder.path, &info) == 0 else { continue }
            try? FileManager.default.removeItem(at: folder)
        }
    }

    private func eraseTemporaryCommandLogs() throws {
        let temporary = (threads + archivedThreads).filter(\.isTemporary)
        try CommandOutputLog.erase(runIDs: Self.commandLogRunIDs(in: temporary), in: commandLogDirectory)
        let evidenceOwners = Set(temporary.flatMap { [$0.runtimeDescriptor.identity.threadID] + $0.runRecords.map(\.id) })
        SavedContextPresentation.erase(ids: evidenceOwners); ContextEvidencePaging.erase(owners: evidenceOwners)
        try ContextEvidenceArchive.erase(owners: evidenceOwners)
        for thread in temporary { try promptCacheStore.delete(chatID: thread.id) }
    }

    private static func commandLogRunIDs(in threads: [ChatThread]) -> Set<UUID> {
        Set(threads.flatMap { thread in
            thread.runRecords.flatMap { record in
                [record.id, record.runtimeState?.id].compactMap { $0 }
            }
        })
    }

    /// Every scheduled task in one fetch; temporary chats never own tasks.
    /// Tasks of an archived chat stay saved but neither show nor run until
    /// the chat is restored.
    func fetchScheduledTasks() throws -> [ScheduledTask] {
        try localContext.fetch(FetchDescriptor<ScheduledTask>())
            .filter { !$0.isDeleted && $0.thread?.isArchived != true }
    }

    @discardableResult
    func enqueue(
        prompt: String,
        images: [URL],
        videos: [URL],
        documents: [URL],
        scheduledFor: Date? = nil,
        disposition: QueuedTurnDisposition = .afterCurrentRun,
        in thread: ChatThread
    ) throws -> QueuedTurn {
        guard let context = thread.modelContext else {
            throw CocoaError(.persistentStoreOperation)
        }
        let session = try persistence.session(for: context, operation: "enqueue turn")
        try session.update(thread) { _ in }
        let turn = QueuedTurn(
            prompt: prompt,
            imagePaths: images.map(\.path),
            videoPaths: videos.map(\.path),
            documentPaths: documents.map(\.path),
            scheduledFor: scheduledFor,
            disposition: disposition,
            thread: thread
        )
        try session.insert(turn)
        do {
            try session.save(operation: "enqueue turn")
        } catch {
            // Rejected input must not silently join the queue on a later save.
            try session.delete(turn)
            throw error
        }
        hardenLocalStorePermissions()
        return turn
    }

    func removeQueuedTurn(_ turn: QueuedTurn) throws {
        guard let context = turn.modelContext else { return }
        let session = try persistence.session(for: context, operation: "remove queued turn")
        try session.removeQueuedTurn(turn)
        hardenLocalStorePermissions()
    }

    private func refresh() throws {
        // The two stores are merged and sorted together immediately below.
        // Passing a non-Sendable model key path into Foundation's comparator
        // adds no ordering guarantee to that combined result.
        let descriptor = FetchDescriptor<ChatThread>()
        let stored = try (localContext.fetch(descriptor) + temporaryContext.fetch(descriptor))
            .sorted { $0.createdAt > $1.createdAt }
        threads = stored.filter { !$0.isArchived }
        archivedThreads = stored.filter(\.isArchived)
            .sorted { ($0.archivedAtStorage ?? .distantPast) > ($1.archivedAtStorage ?? .distantPast) }
    }

    /// Builds before Council and Agent became independent created every
    /// Council with `agentMode = true`. The optional marker distinguishes that
    /// legacy auto-coupling from an explicit Agent + Council choice made by a
    /// current build. Migrate once, without requiring a heavyweight store
    /// schema version or changing ordinary Agent chats.
    private func migrateLegacyCouncilAgentCoupling() {
        var changed = false
        for context in [localContext, temporaryContext] {
            let storedThreads: [ChatThread]
            do {
                storedThreads = try context.fetch(FetchDescriptor<ChatThread>())
            } catch {
                persistenceError = persistenceError
                    ?? "Could not inspect legacy Council settings: \(error.localizedDescription)"
                continue
            }
            var contextChanged = false
            for thread in storedThreads
                where thread.councilEnabledStorage == true
                    && thread.councilAgentChoiceExplicitStorage == nil {
                thread.agentMode = false
                thread.councilAgentChoiceExplicitStorage = true
                contextChanged = true
            }
            guard contextChanged else { continue }
            do {
                try save(context, operation: "migrate legacy Council settings")
                changed = true
            } catch {
                context.rollback()
                persistenceError = persistenceError
                    ?? "Could not migrate legacy Council settings: \(error.localizedDescription)"
            }
        }
        if changed {
            try? refresh()
            hardenLocalStorePermissions()
        }
    }

    private func recoverInterruptedRuns() {
        var changed = false
        for context in [localContext, temporaryContext] {
            let records: [AgentRunRecord]
            do {
                records = try context.fetch(FetchDescriptor<AgentRunRecord>())
            } catch {
                persistenceError = persistenceError
                    ?? "Could not inspect interrupted runs: \(error.localizedDescription)"
                continue
            }
            let checkpointsByRun: [String: [FileCheckpointRecord]]
            do {
                let checkpoints = try context.fetch(FetchDescriptor<FileCheckpointRecord>())
                checkpointsByRun = Dictionary(grouping: checkpoints, by: \.runIdentifier)
            } catch {
                persistenceError = persistenceError
                    ?? "Could not inspect file checkpoints: \(error.localizedDescription)"
                checkpointsByRun = [:]
            }
            for record in records {
                if record.kind == "comparison", [.queued, .running, .compacting, .recovering, .retryBackoff,
                    .waitingForApproval, .interruptedByShutdown].contains(record.status) {
                    // Comparisons have no Agent Resume. Preserve each answer
                    // and permit a fresh pair or mode after an interrupted host.
                    var flow = record.comparisonState
                    for index in flow?.sides.indices ?? 0..<0 {
                        if flow?.sides[index].status == .loading || flow?.sides[index].status == .running {
                            flow?.sides[index].status = .interrupted
                        }
                    }
                    record.comparisonState = flow; record.status = .cancelled
                    record.nextRetryAt = nil; changed = true
                    continue
                }
                switch record.status {
                case .running, .compacting, .recovering,
                     .retryBackoff, .waitingForApproval:
                    record.status = .interruptedByShutdown
                    record.lastError = "The previous app process ended before this run completed."
                    record.nextRetryAt = nil
                    let runID = record.id.uuidString.lowercased()
                    let orphanedCheckpoints = !(checkpointsByRun[runID] ?? []).isEmpty
                        && (record.runtimeState?.mutationReceipts.isEmpty ?? true)
                    if orphanedCheckpoints {
                        record.lastError =
                            "A workspace write may have landed before shutdown, but durable run proof is missing."
                    }
                    if var runtimeState = record.runtimeState {
                        let pendingSideEffect = AgentRuntime
                            .InterruptedToolCallPolicy
                            .firstUnknownSideEffect(in: runtimeState)
                        if let pendingSideEffect {
                            record.lastError = AgentRuntime
                                .InterruptedToolCallPolicy
                                .manualReviewMessage(for: pendingSideEffect)
                        }
                        runtimeState.stopReason = nil
                        if orphanedCheckpoints {
                            runtimeState.noteDiagnostic(
                                "OUTCOME_UNKNOWN: file checkpoints exist without mutation receipts after an interrupted run"
                            )
                        }
                        runtimeState.transition(
                            to: .recovering,
                            summary: pendingSideEffect != nil
                                ? "Interrupted with unknown tool outcome"
                                : orphanedCheckpoints
                                    ? "Interrupted with unknown mutation outcome"
                                    : "Interrupted by application shutdown"
                        )
                        record.runtimeState = runtimeState
                    }
                    changed = true
                case .queued, .completed, .incomplete, .cancelled, .failed,
                     .pausedResumable, .pausedForContext, .pausedByUser,
                     .interruptedByShutdown:
                    break
                }
            }
            if changed {
                do {
                    try save(context, operation: "save interrupted-run recovery")
                } catch {
                    persistenceError = persistenceError
                        ?? "Could not save interrupted-run recovery: \(error.localizedDescription)"
                }
            }
        }
        if changed { hardenLocalStorePermissions() }
    }

    private func restoreProjectAccess(for candidates: [ChatThread]) {
        for thread in candidates where !thread.isTemporary {
            guard activeProjectRoots[thread.id] == nil,
                  let bookmark = thread.projectBookmarkData else { continue }
            do {
                var isStale = false
                let scopeURL = try URL(
                    resolvingBookmarkData: bookmark,
                    options: WorkspaceBookmarkPolicy.resolutionOptions,
                    relativeTo: nil,
                    bookmarkDataIsStale: &isStale
                )
                guard scopeURL.llminiBeginWorkspaceAccess() else {
                    throw WorkspaceRootValidationError.accessFailed(scopeURL.path, EACCES)
                }
                var published = false
                defer { if !published { scopeURL.llminiEndWorkspaceAccess() } }
                let root = try WorkspaceRootValidator.validatedDirectory(scopeURL)
                let refreshedBookmark: Data
                if isStale {
                    refreshedBookmark = try scopeURL.bookmarkData(
                        options: WorkspaceBookmarkPolicy.creationOptions,
                        includingResourceValuesForKeys: nil,
                        relativeTo: nil
                    )
                } else {
                    refreshedBookmark = bookmark
                }
                guard try WorkspaceRootValidator.validatedDirectory(scopeURL) == root else {
                    throw WorkspaceRootValidationError.invalidDirectory(scopeURL.path)
                }
                if thread.projectPath != root.url.path || isStale {
                    let operation = "save restored project bookmarks"
                    let session = try persistence.session(for: thread.modelContext, operation: operation)
                    let oldPath = thread.projectPath
                    let oldBookmark = thread.projectBookmarkData
                    let oldRevision = thread.memoryFactSelectionRevision
                    do {
                        try session.update(thread) {
                            if $0.projectPath != root.url.path {
                                $0.projectPath = root.url.path
                                $0.memoryFactSelectionRevision = UUID()
                            }
                            $0.projectBookmarkData = refreshedBookmark
                        }
                        try session.save(operation: operation)
                    } catch {
                        // Restore only this bookmark change, never another
                        // conversation's pending transcript or settings.
                        try session.update(thread) {
                            $0.projectPath = oldPath
                            $0.projectBookmarkData = oldBookmark
                            $0.memoryFactSelectionRevision = oldRevision
                        }
                        throw error
                    }
                }
                activeProjectRoots[thread.id] = scopeURL
                published = true
                projectAccessRestorationErrors.removeValue(forKey: thread.id)
            } catch {
                projectAccessRestorationErrors[thread.id] = String(localized:
                    "Couldn’t restore access to this project. Choose the folder again. \(error.localizedDescription)")
            }
        }
    }

    private func hardenLocalStorePermissions() {
        Self.hardenLocalStorePermissions(at: localStoreURL, fileManager: fileManager)
    }

    private func save(_ context: ModelContext, operation: String) throws {
        try persistence.session(for: context, operation: operation).save(operation: operation)
    }

    private static func hardenLocalStorePermissions(at localStoreURL: URL, fileManager: FileManager) {
        for suffix in ["", "-wal", "-shm"] {
            let url = URL(fileURLWithPath: localStoreURL.path + suffix)
            guard fileManager.fileExists(atPath: url.path) else { continue }
            try? fileManager.setAttributes(
                [.posixPermissions: 0o600],
                ofItemAtPath: url.path
            )
        }
    }
}

/// Reasoning effort understood by Onyx/Muse chat templates. Other runtimes
/// continue to use the legacy Thinking Boolean; the optional backing below
/// keeps existing SwiftData stores migration-safe.
enum ReasoningStrength: String, Codable, CaseIterable, Identifiable, Hashable, Sendable {
    case none
    /// The shortest thought (2K). A template that does not declare this word
    /// receives the lowest level it does (`ThinkingModePolicy.templateWord`).
    case minimal
    case low
    case medium
    case high
    case xhigh

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .none: String(localized: "Off")
        case .minimal: String(localized: "Minimal")
        case .low: String(localized: "Low")
        case .medium: String(localized: "Medium")
        case .high: String(localized: "High")
        case .xhigh: String(localized: "Extra High")
        }
    }

    /// The length of one thought this level allows where the app limits
    /// thinking (a model whose template takes no effort word): an Agent step
    /// and a Chat reply alike. Nil for Off and for Extra High, which has none.
    var thoughtTokens: Int? {
        switch self {
        case .minimal: 2_048
        case .low: 4_096
        case .medium: 8_192
        case .high: 16_384
        case .none, .xhigh: nil
        }
    }

    /// The levels that carry a number, shortest first.
    static let limited: [ReasoningStrength] = [.minimal, .low, .medium, .high]

    /// The level that thinks as long as a former fixed limit did:
    /// 2,048 Minimal … 16,384 High, no limit Extra High; any other
    /// number the highest level whose thought is not longer, at least
    /// Minimal. Nil for Automatic, which left the level as it was.
    static func carrying(limit: Int) -> ReasoningStrength? {
        if limit == ReasoningBudgetPolicy.unlimited { return .xhigh }
        guard limit > 0 else { return nil }
        return limited.last { ($0.thoughtTokens ?? 0) <= limit } ?? .minimal
    }
}

/// The mutually-exclusive MLX KV-cache strategy for one chat.
///
/// `RotatingKVCache` cannot be converted to a quantized cache in the pinned
/// mlx-swift-lm runtime, so rolling and quantized modes must never be active
/// together. The enum is deliberately stored as an optional raw string on
/// `ChatThread`, keeping existing SwiftData stores migration-safe.
enum KVCacheMode: String, Codable, Hashable, CaseIterable, Identifiable, Sendable {
    case off
    case quantized4Bit
    case quantized8Bit
    case rollingWindow

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .off:
            String(localized: "Off")
        case .quantized4Bit:
            String(localized: "Quantized (4-bit)")
        case .quantized8Bit:
            String(localized: "Quantized (8-bit)")
        case .rollingWindow:
            String(localized: "Rolling window")
        }
    }

    var isQuantized: Bool {
        switch self {
        case .quantized4Bit, .quantized8Bit:
            true
        case .off, .rollingWindow:
            false
        }
    }

    var quantizationBits: Int? {
        switch self {
        case .quantized4Bit:
            4
        case .quantized8Bit:
            8
        case .off, .rollingWindow:
            nil
        }
    }
}

/// Defaults used when creating a *new* chat. Existing chats always keep their
/// own saved values, even when the app-wide defaults change later.
enum ChatGenerationDefaults {
    static let temperature = 0.7
    static let topP = 1.0
    static let topK = 0
    static let minP = 0.0
    /// `-1` represents an unset/random seed in SwiftData and UserDefaults.
    static let seed: Int64 = -1
    static let repetitionPenalty = 0.0
    static let repetitionContextSize = 20
    static let presencePenalty = 0.0
    static let presenceContextSize = 20
    static let frequencyPenalty = 0.0
    static let frequencyContextSize = 20
    static let maxTokens = 0
    static let historyLimit = 0
    /// Legacy compatibility flag. New code uses `kvCacheMode` instead.
    static let quantizedKV = false
    static let kvCacheMode = KVCacheMode.off
    static let kvGroupSize = 64
    static let quantizedKVStart = 0
    static let maxKVSize = 4_096
}

/// A value-only snapshot lets the controller and engine share exactly one
/// generation-parameter mapping without passing a SwiftData model across an
/// async boundary.
struct ChatGenerationSettings: Codable, Hashable, Sendable {
    let automaticSampling: Bool
    let samplingAgentMode: Bool
    let samplingThinkingEnabled: Bool
    let samplingSource: String
    let samplingFieldSources: String
    let temperature: Double
    let topP: Double
    let topK: Int
    let minP: Double
    let seed: Int64
    let repetitionPenalty: Double
    let repetitionContextSize: Int
    let presencePenalty: Double
    let presenceContextSize: Int
    let frequencyPenalty: Double
    let frequencyContextSize: Int
    let maxTokens: Int
    /// Retained for old persisted chats. New callers should use
    /// `kvCacheMode` to distinguish 4-bit from 8-bit.
    let quantizedKV: Bool
    let kvCacheMode: KVCacheMode
    let kvGroupSize: Int
    let quantizedKVStart: Int
    let maxKVSize: Int

    init(thread: ChatThread, model: DiscoveredModel? = nil) {
        automaticSampling = ModelProfileDefaults.isUntouched(thread)
        samplingAgentMode = thread.agentMode
        samplingThinkingEnabled = thread.thinkingEnabled
        let resolved = automaticSampling
            ? model?.automaticSampling(agent: thread.agentMode, thinking: thread.thinkingEnabled) : nil
        let values = resolved?.values
        samplingSource = resolved?.mainSource ?? String(localized: "Custom")
        samplingFieldSources = resolved?.sourceSummary ?? "custom"
        temperature = values?.temperature ?? thread.temperature
        topP = values?.topP ?? thread.topP
        topK = values?.topK ?? thread.topK
        minP = values?.minP ?? thread.minP
        seed = thread.seed
        repetitionPenalty = values?.repetitionPenalty ?? thread.repetitionPenalty
        repetitionContextSize = thread.repetitionContextSize
        presencePenalty = values?.presencePenalty ?? thread.presencePenalty
        presenceContextSize = thread.presenceContextSize
        frequencyPenalty = thread.frequencyPenalty
        frequencyContextSize = thread.frequencyContextSize
        maxTokens = thread.maxTokens
        quantizedKV = thread.quantizedKV
        kvCacheMode = thread.kvCacheMode
        kvGroupSize = thread.kvGroupSize
        quantizedKVStart = thread.quantizedKVStart
        maxKVSize = thread.maxKVSize
    }
}

enum ChatDefaults {
    enum Key {
        static let temperature = "chatDefaults.temperature"
        static let topP = "chatDefaults.topP"
        static let topK = "chatDefaults.topK"
        static let minP = "chatDefaults.minP"
        static let seed = "chatDefaults.seed"
        static let repetitionPenalty = "chatDefaults.repetitionPenalty"
        static let repetitionContextSize = "chatDefaults.repetitionContextSize"
        static let presencePenalty = "chatDefaults.presencePenalty"
        static let presenceContextSize = "chatDefaults.presenceContextSize"
        static let frequencyPenalty = "chatDefaults.frequencyPenalty"
        static let frequencyContextSize = "chatDefaults.frequencyContextSize"
        static let maxTokens = "chatDefaults.maxTokens"
        static let historyLimit = "chatDefaults.historyLimit"
        /// Optional raw enum backing. An absent value falls back to the old
        /// boolean key so existing installations keep their 8-bit choice.
        static let kvCacheMode = "chatDefaults.kvCacheMode"
        static let kvGroupSize = "chatDefaults.kvGroupSize"
        static let quantizedKVStart = "chatDefaults.quantizedKVStart"
        static let maxKVSize = "chatDefaults.maxKVSize"
        /// Legacy key retained so an update does not silently change a user's
        /// previous quantized-KV preference.
        static let quantizedKV = "chatDefaults.quantizedKV"
    }

    static let obsoleteSamplingKeys = [Key.temperature, Key.topP, Key.topK, Key.minP, Key.seed,
        Key.repetitionPenalty, Key.repetitionContextSize, Key.presencePenalty, Key.presenceContextSize,
        Key.frequencyPenalty, Key.frequencyContextSize, Key.maxTokens]
    static let samplingMigrationKey = "chatDefaults.samplingMovedToChats.v1"

    static func removeObsoleteSamplingPreferences(defaults: UserDefaults = .standard) {
        guard (defaults.object(forKey: samplingMigrationKey) as? NSNumber)?.boolValue != true else { return }
        for key in obsoleteSamplingKeys { defaults.removeObject(forKey: key) }
        defaults.set(true, forKey: samplingMigrationKey)
    }

    static func makeThread(defaults: UserDefaults = .standard) -> ChatThread {
        let thread = ChatThread()
        thread.historyLimit = integer(
            defaults, Key.historyLimit, ChatGenerationDefaults.historyLimit)
        thread.kvCacheMode = cacheMode(defaults: defaults)
        thread.kvGroupSize = integer(
            defaults, Key.kvGroupSize, ChatGenerationDefaults.kvGroupSize
        )
        thread.quantizedKVStart = integer(
            defaults, Key.quantizedKVStart, ChatGenerationDefaults.quantizedKVStart
        )
        thread.maxKVSize = integer(
            defaults, Key.maxKVSize, ChatGenerationDefaults.maxKVSize
        )
        return thread
    }

    private static func integer(_ defaults: UserDefaults, _ key: String, _ fallback: Int) -> Int {
        guard let number = defaults.object(forKey: key) as? NSNumber else { return fallback }
        return number.intValue
    }

    private static func bool(_ defaults: UserDefaults, _ key: String, _ fallback: Bool) -> Bool {
        guard let number = defaults.object(forKey: key) as? NSNumber else { return fallback }
        return number.boolValue
    }

    static func cacheMode(defaults: UserDefaults = .standard) -> KVCacheMode {
        if let raw = defaults.object(forKey: Key.kvCacheMode) as? String,
           let mode = KVCacheMode(rawValue: raw) {
            return mode
        }
        // Before explicit modes existed, the sole toggle selected the 8-bit
        // quantized cache. Preserve that behavior for migrated preferences.
        return bool(defaults, Key.quantizedKV, ChatGenerationDefaults.quantizedKV)
            ? .quantized8Bit
            : ChatGenerationDefaults.kvCacheMode
    }
}

/// One Thinking menu. A level carries its own thought limit
/// (`ReasoningStrength.thoughtTokens`); the app-wide fixed limit is gone from
/// the interface. The owner's choice must survive it: every chat of his
/// thought with 4K (Medium under a fixed 4K) and thinks with exactly 4K
/// after (Low). Once, at launch, before any chat is shown: a fixed app-wide
/// limit becomes the level of every chat whose thinking is on (and the
/// remembered level of one whose thinking is off) and the level new chats
/// start with; a scheduled task's own frozen limit becomes its level; then
/// the app-wide value is Automatic. The store is saved before the app-wide
/// value changes: until then the engine still applies the fixed limit, so a
/// failed save changes nothing.
enum ThinkingLevelMigration {
    static let doneKey = "thinking.levelCarriesLimit.v1"
    /// The level new chats start with when the owner had a fixed limit.
    static let defaultLevelKey = "thinking.defaultLevel"

    static func defaultLevel(_ defaults: UserDefaults = .standard) -> ReasoningStrength? {
        defaults.string(forKey: defaultLevelKey).flatMap(ReasoningStrength.init(rawValue:)).flatMap { $0 == .none ? nil : $0 }
    }

    /// The level a chat without a choice of its own thinks at.
    static func newChatLevel(_ defaults: UserDefaults = .standard) -> ReasoningStrength {
        defaultLevel(defaults) ?? .medium
    }

    /// One chat. Returns whether it changed.
    @MainActor
    static func migrate(_ thread: ChatThread, to level: ReasoningStrength) -> Bool {
        let stored = thread.thinkingEnabled ? level.rawValue : "off:" + level.rawValue
        guard thread.reasoningStrengthStorage != stored else { return false }
        thread.reasoningStrengthStorage = stored
        return true
    }

    /// One task's settings; nil when they stay as they are. Thinking on takes
    /// the level of the task's own frozen limit, else of the app-wide one,
    /// and the frozen limit is cleared. A task that leaves thinking to its
    /// chat, or turns it off, keeps a frozen limit: the engine still reads it.
    static func migrated(_ settings: ScheduledTaskRunSettings, appLimit: Int) -> ScheduledTaskRunSettings? {
        guard let thinking = settings.thinkingStrength, thinking != .none else { return nil }
        let limit: Int
        switch settings.reasoningLimit {
        case .some(ReasoningBudgetPolicy.automaticLimit): return nil
        case .some(let own): limit = own
        case .none: limit = appLimit
        }
        guard let level = ReasoningStrength.carrying(limit: limit) else { return nil }
        var result = settings
        result.thinking = level.rawValue
        result.reasoningLimit = nil
        return result == settings ? nil : result
    }

    /// Everything in the store, once. Returns whether a record changed; the
    /// caller saves the store and only then calls `finish`.
    @MainActor
    static func run(threads: [ChatThread], carriers: [any ThinkingSettingsCarrier], defaults: UserDefaults) -> Bool {
        guard !defaults.bool(forKey: doneKey) else { return false }
        let appLimit = defaults.object(forKey: ReasoningBudgetPolicy.limitKey) as? Int ?? ReasoningBudgetPolicy.automaticLimit
        var changed = false
        if let level = ReasoningStrength.carrying(limit: appLimit) {
            for thread in threads where migrate(thread, to: level) { changed = true }
            defaults.set(level.rawValue, forKey: defaultLevelKey)
        }
        for carrier in carriers {
            guard let settings = try? ScheduledTaskRunSettings.decode(carrier.runSettingsData),
                  let migrated = migrated(settings, appLimit: appLimit),
                  let data = try? migrated.encoded() else { continue }
            carrier.runSettingsData = data
            changed = true
        }
        return changed
    }

    /// After the store is saved: the app-wide value is Automatic, for good.
    static func finish(_ defaults: UserDefaults) {
        defaults.set(ReasoningBudgetPolicy.automaticLimit, forKey: ReasoningBudgetPolicy.limitKey)
        defaults.set(true, forKey: doneKey)
    }
}

/// A record that keeps a scheduled task's run settings: the task, and each
/// run that froze them.
protocol ThinkingSettingsCarrier: AnyObject {
    var runSettingsData: Data? { get set }
}

extension ScheduledTask: ThinkingSettingsCarrier {}
extension ScheduledTaskRun: ThinkingSettingsCarrier {}

extension ChatStore {
    /// Runs `ThinkingLevelMigration` on the store on disk, once. A store
    /// that did not open (or failed a recovery save) is left for a later
    /// launch: the fixed limit stays in force meanwhile.
    func migrateThinkingLimitIfNeeded(defaults: UserDefaults = .standard) {
        guard persistenceError == nil, !defaults.bool(forKey: ThinkingLevelMigration.doneKey) else { return }
        do {
            let threads = try localContext.fetch(FetchDescriptor<ChatThread>())
            let tasks: [any ThinkingSettingsCarrier] = try localContext.fetch(FetchDescriptor<ScheduledTask>())
            let runs: [any ThinkingSettingsCarrier] = try localContext.fetch(FetchDescriptor<ScheduledTaskRun>())
            if ThinkingLevelMigration.run(threads: threads, carriers: tasks + runs, defaults: defaults) {
                let operation = "carry the reasoning limit in each chat's level"
                try persistence.session(for: localContext, operation: operation).save(operation: operation)
            }
            ThinkingLevelMigration.finish(defaults)
        } catch {
            localContext.rollback()
        }
    }
}

@Model
final class ChatThread {
    #Index<ChatThread>([\.id])

    // The index alone leaves the old model hash unchanged. Keep this version
    // marker stable so lightweight migration installs it in existing stores.
    @Attribute(hashModifier: "chat-id-index-v1") var id: UUID = UUID()
    var title: String
    /// The title's origin, independent of its localized presentation. Optional
    /// for existing stores; explicitly supplied titles use "custom", even if
    /// their text happens to match an automatic placeholder.
    var automaticTitleKindStorage: String?
    var createdAt: Date
    /// Local chats use false/nil. Temporary chats live in the separate
    /// in-memory container and are marked for clear UI disclosure.
    var isTemporaryStorage: Bool?
    /// Optional keeps existing SwiftData stores migration-safe.
    var isPinnedStorage: Bool?
    /// Set when the user removes the chat from the sidebar. An archived chat
    /// keeps all its data until it is restored or deleted permanently.
    var archivedAtStorage: Date?
    /// Nil preserves the legacy primary model route. Native slot IDs never persist.
    var modelChoiceData: Data?
    var comparisonEnabledStorage: Bool?
    var comparisonConfigurationData: Data?
    var systemPrompt: String
    var agentMode: Bool = false
    var projectContextEnabled: Bool = false
    /// New chats declare an access intent; migrated rows remain nil until an
    /// explicit selection so their stricter legacy flags are never elevated.
    var projectAccessModeStorage: String?
    var commandHandlingChosenStorage: Bool?
    var commandsDisabledStorage: Bool?
    var projectPath: String?
    var projectBookmarkData: Data?
    /// Stable project identity. Existing chats without this value continue to
    /// group by `projectPath` until ChatStore lazily promotes that folder to a
    /// first-class ProjectRecord.
    var projectIdentifierStorage: String?
    /// Optional persisted backing keeps lightweight migration safe for chat
    /// databases created before persistent-memory settings existed.
    var agentInstructionsEnabledStorage: Bool?
    var userMemoryEnabledStorage: Bool?
    var projectMemoryEnabledStorage: Bool?
    /// Post-answer inference is optional; legacy and new chats stay idle by default.
    var agentMemoryReviewEnabledStorage: Bool?
    /// Nil preserves the legacy session-only fact boundary.
    var memoryFactStorageRaw: String?
    var memoryFactSelectionRevision: UUID?

    var agentInstructionsEnabled: Bool {
        get { agentInstructionsEnabledStorage ?? true }
        set { agentInstructionsEnabledStorage = newValue }
    }

    var userMemoryEnabled: Bool {
        get { userMemoryEnabledStorage ?? true }
        set { userMemoryEnabledStorage = newValue }
    }

    var projectMemoryEnabled: Bool {
        get { projectMemoryEnabledStorage ?? true }
        set { projectMemoryEnabledStorage = newValue }
    }

    var agentMemoryReviewEnabled: Bool {
        get { agentMemoryReviewEnabledStorage ?? false }
        set { agentMemoryReviewEnabledStorage = newValue }
    }

    var temperature: Double = ChatGenerationDefaults.temperature
    var topP: Double = ChatGenerationDefaults.topP
    /// Nil preserves all legacy chats; "default" marks a new untouched chat.
    var samplingStyleChoiceStorage: String?
    /// 0 disables top-k sampling.
    var topK: Int = ChatGenerationDefaults.topK
    /// 0 disables min-p sampling.
    var minP: Double = ChatGenerationDefaults.minP
    /// -1 is random; non-negative values select a reproducible sampler seed.
    var seed: Int64 = ChatGenerationDefaults.seed
    /// 0 disables the corresponding penalty.
    var repetitionPenalty: Double = ChatGenerationDefaults.repetitionPenalty
    var repetitionContextSize: Int = ChatGenerationDefaults.repetitionContextSize
    var presencePenalty: Double = ChatGenerationDefaults.presencePenalty
    var presenceContextSize: Int = ChatGenerationDefaults.presenceContextSize
    var frequencyPenalty: Double = ChatGenerationDefaults.frequencyPenalty
    var frequencyContextSize: Int = ChatGenerationDefaults.frequencyContextSize
    /// 0 selects the safe default; positive values are clamped to the hard cap.
    var maxTokens: Int = ChatGenerationDefaults.maxTokens
    /// Number of recent messages to keep; 0 selects the safe bounded default.
    var historyLimit: Int = ChatGenerationDefaults.historyLimit
    /// Legacy on-disk migration flag. New code must use `kvCacheMode`, which
    /// can represent 4-bit, 8-bit, rolling, or off independently.
    var quantizedKV: Bool = ChatGenerationDefaults.quantizedKV
    /// Optional raw backing avoids a mandatory enum-column migration for
    /// existing local SwiftData stores. Missing means the legacy Boolean
    /// policy (true = 8-bit quantized, false = off).
    var kvCacheModeStorage: String?
    var kvGroupSizeStorage: Int?
    var quantizedKVStartStorage: Int?
    var maxKVSizeStorage: Int?
    var thinkingEnabled: Bool = true
    /// Nil legacy chats retain Planning off; only new chats opt in.
    var schedulingToolsEnabledStorage: Bool?
    var schedulingToolsEnabled: Bool {
        get { schedulingToolsEnabledStorage ?? false }
        set { schedulingToolsEnabledStorage = newValue }
    }
    /// Optional backing preserves existing stores; delegation defaults on.
    var subagentsEnabledStorage: Bool?
    var subagentsEnabled: Bool {
        get { subagentsEnabledStorage ?? true }
        set { subagentsEnabledStorage = newValue }
    }
    /// Per-thread disclosure choice; nil keeps older chats compact.
    var livePlanExpandedStorage: Bool?
    var planningEnabledStorage: Bool?
    var planningEnabled: Bool {
        get { planningEnabledStorage ?? false }
        set { planningEnabledStorage = newValue }
    }
    /// Optional so chats created before Muse/Onyx effort control migrate
    /// without a schema rewrite. Missing follows the legacy Thinking toggle.
    var reasoningStrengthStorage: String?
    var contextTokens: Int = 0
    /// The user's upper bound for the context window in tokens; 0 leaves it automatic.
    var contextCapTokens: Int = 0
    /// Latest submitted-context receipt; sizes and hashes only, never prompt text.
    var contextInspectionData: Data?
    /// Semantic compaction affects only the active model context. The original
    /// transcript remains intact and visible in SwiftData.
    var activeCompactionSummary: String?
    var compactedThroughTimestamp: Date?
    var automaticCompactionEnabledStorage: Bool?
    var automaticCompactionTriggerRatioStorage: Double?
    var compactionCountStorage: Int?
    /// Optional for lightweight migration. Missing means enabled: segments
    /// continue automatically up to the lifetime cap. Explicitly disabling
    /// continuation pauses after 64 steps.
    var automaticLongTaskContinuationStorage: Bool?
    /// Optional backing keeps existing stores migration-safe. Council roles
    /// are local preset identifiers; the complete preset is frozen into the
    /// Agent run before the first model pass.
    var councilEnabledStorage: Bool?
    /// Nil identifies a Council saved before Agent became an explicit,
    /// independent choice. Current setters stamp true before persistence so a
    /// deliberate Agent + Council combination survives future launches.
    var councilAgentChoiceExplicitStorage: Bool?
    var councilExpertPresetIDStorage: String?
    var councilCriticPresetIDStorage: String?
    var councilChairPresetIDStorage: String?

    @Relationship(deleteRule: .cascade, inverse: \StoredMessage.thread)
    var messages: [StoredMessage] = []

    @Relationship(deleteRule: .cascade, inverse: \QueuedTurn.thread)
    var queuedTurns: [QueuedTurn] = []

    @Relationship(deleteRule: .cascade, inverse: \ContextCompactionRecord.thread)
    var compactionRecords: [ContextCompactionRecord] = []

    @Relationship(deleteRule: .cascade, inverse: \AgentRunRecord.thread)
    var runRecords: [AgentRunRecord] = []

    @Relationship(deleteRule: .cascade, inverse: \FileCheckpointRecord.thread)
    var fileCheckpoints: [FileCheckpointRecord] = []

    /// Tasks this chat scheduled. Deleting the chat deletes them.
    @Relationship(deleteRule: .cascade, inverse: \ScheduledTask.thread)
    var scheduledTasks: [ScheduledTask] = []

    init(title: String? = nil,
         createdAt: Date = .now,
         systemPrompt: String = "You are a helpful assistant. Always reply in the user's language.") {
        self.planningEnabledStorage = true
        self.samplingStyleChoiceStorage = "automatic"
        self.title = title ?? "New Chat"
        self.automaticTitleKindStorage = title == nil ? "chat" : "custom"
        self.createdAt = createdAt
        self.systemPrompt = systemPrompt
        self.projectAccessModeStorage = ProjectAccessMode.askBeforeChanges.rawValue
        self.commandHandlingChosenStorage = false
    }

    var sortedMessages: [StoredMessage] {
        messages.sorted { $0.timestamp < $1.timestamp }
    }

    var isAutomaticTitlePlaceholder: Bool {
        automaticTitleKind != nil
    }

    /// Localize the presentation only. Never rewrite a stored title on a
    /// language change or treat an explicitly supplied title as a catalog key.
    var displayTitle: String {
        switch automaticTitleKind {
        case "chat": String(localized: "New conversation")
        case "council": String(localized: "New Council")
        default: title
        }
    }

    private var automaticTitleKind: String? {
        switch automaticTitleKindStorage {
        case "chat" where title == "New Chat": return "chat"
        case "council" where title == "New Council": return "council"
        case .some: return nil
        case .none:
            // Older builds had no title-origin field or title editor. Only an
            // untouched, empty conversation can be presented as their default.
            // A populated or otherwise active legacy conversation retains its
            // exact saved title, including a title that says "New Chat".
            guard messages.isEmpty, queuedTurns.isEmpty, runRecords.isEmpty,
                  scheduledTasks.isEmpty, fileCheckpoints.isEmpty,
                  compactionRecords.isEmpty else { return nil }
            switch title {
            case "New Chat", "Новый чат": return "chat"
            case "New Council": return "council"
            default: return nil
            }
        }
    }

    var sortedQueuedTurns: [QueuedTurn] {
        queuedTurns.filter { !$0.isDeleted && $0.admittedRunID == nil && $0.disposition != .steerCurrentRun }.sorted {
            let lhs = $0.scheduledFor ?? $0.createdAt
            let rhs = $1.scheduledFor ?? $1.createdAt
            if lhs == rhs { return $0.createdAt < $1.createdAt }
            return lhs < rhs
        }
    }

    var visibleQueuedTurns: [QueuedTurn] {
        (sortedQueuedTurns + queuedTurns.filter { !$0.isDeleted && $0.admittedRunID == nil && $0.disposition == .steerCurrentRun })
            .sorted { $0.createdAt < $1.createdAt }
    }

    var automaticCompactionEnabled: Bool {
        get { automaticCompactionEnabledStorage ?? true }
        set { automaticCompactionEnabledStorage = newValue }
    }

    /// Configurable fraction of the effective context window; ordinary Agent
    /// passes compare the actual tokenizer count before summarizing history.
    var automaticCompactionTriggerRatio: Double {
        get {
            let value = automaticCompactionTriggerRatioStorage ?? ContextCompactionPolicy.defaultTriggerRatio
            return min(max(value, 0.50), 0.98)
        }
        set {
            automaticCompactionTriggerRatioStorage = min(max(newValue, 0.50), 0.98)
        }
    }

    var compactionCount: Int {
        get { max(0, compactionCountStorage ?? 0) }
        set { compactionCountStorage = max(0, newValue) }
    }

    var automaticLongTaskContinuation: Bool {
        get { automaticLongTaskContinuationStorage ?? true }
        set { automaticLongTaskContinuationStorage = newValue }
    }

    var councilEnabled: Bool {
        get { councilEnabledStorage ?? false }
        set {
            councilEnabledStorage = newValue
            if newValue {
                councilAgentChoiceExplicitStorage = true
            }
        }
    }

    var councilExpertPresetID: String {
        get {
            let raw = councilExpertPresetIDStorage
                ?? PersonaPresetLibrary.defaultExpertID
            return PersonaPreset.isValidIdentifier(raw)
                ? raw : PersonaPresetLibrary.defaultExpertID
        }
        set {
            councilExpertPresetIDStorage = PersonaPreset.isValidIdentifier(newValue)
                ? newValue : PersonaPresetLibrary.defaultExpertID
        }
    }

    var councilCriticPresetID: String {
        get {
            let raw = councilCriticPresetIDStorage
                ?? PersonaPresetLibrary.defaultCriticID
            return PersonaPreset.isValidIdentifier(raw)
                ? raw : PersonaPresetLibrary.defaultCriticID
        }
        set {
            councilCriticPresetIDStorage = PersonaPreset.isValidIdentifier(newValue)
                ? newValue : PersonaPresetLibrary.defaultCriticID
        }
    }

    var councilChairPresetID: String {
        get {
            let raw = councilChairPresetIDStorage
                ?? PersonaPresetLibrary.defaultChairID
            return PersonaPreset.isValidIdentifier(raw)
                ? raw : PersonaPresetLibrary.defaultChairID
        }
        set {
            councilChairPresetIDStorage = PersonaPreset.isValidIdentifier(newValue)
                ? newValue : PersonaPresetLibrary.defaultChairID
        }
    }

    var councilConfiguration: CouncilConfiguration? {
        guard councilEnabled else { return nil }
        return CouncilConfiguration(
            expertPresetID: councilExpertPresetID,
            criticPresetID: councilCriticPresetID,
            chairPresetID: councilChairPresetID
        )
    }

    var kvCacheMode: KVCacheMode {
        get {
            if let raw = kvCacheModeStorage,
               let mode = KVCacheMode(rawValue: raw) {
                return mode
            }
            // A chat created before mode storage had a single 8-bit toggle.
            return quantizedKV ? .quantized8Bit : .off
        }
        set {
            kvCacheModeStorage = newValue.rawValue
            // Keep the old column in sync for safe rollback and to make the
            // migration path deterministic if an old build is opened again.
            quantizedKV = newValue.isQuantized
        }
    }

    var kvGroupSize: Int {
        get { kvGroupSizeStorage ?? ChatGenerationDefaults.kvGroupSize }
        set { kvGroupSizeStorage = newValue }
    }

    var quantizedKVStart: Int {
        get { quantizedKVStartStorage ?? ChatGenerationDefaults.quantizedKVStart }
        set { quantizedKVStartStorage = newValue }
    }

    var maxKVSize: Int {
        get { maxKVSizeStorage ?? ChatGenerationDefaults.maxKVSize }
        set { maxKVSizeStorage = newValue }
    }

    var workspaceAccessModeStorage: String?

    /// How much work inside the selected folder runs without a prompt. Resets to
    /// asking whenever the folder changes, and is never migrated silently.
    var workspaceAccessMode: WorkspaceAccessMode {
        get {
            guard let raw = workspaceAccessModeStorage,
                  let mode = WorkspaceAccessMode(rawValue: raw)
            else { return .askEveryTime }
            return mode
        }
        set { workspaceAccessModeStorage = newValue.rawValue }
    }

    var reasoningStrength: ReasoningStrength {
        get {
            if let raw = reasoningStrengthStorage,
               let strength = ReasoningStrength(rawValue: raw.hasPrefix("recommended:")
                    ? String(raw.dropFirst("recommended:".count)) : raw) {
                return strength
            }
            // A chat that never chose a strength defaults to medium: high burns
            // several hundred extra reasoning tokens per Agent pass, and at the
            // measured local decode rate every extra thousand tokens costs about
            // two and a half minutes of wall clock. An explicit user choice is
            // stored and always wins over this default. The owner's former
            // fixed limit, carried into a level, is the default where it exists.
            return thinkingEnabled ? ThinkingLevelMigration.newChatLevel() : .none
        }
        set {
            reasoningStrengthStorage = newValue.rawValue
            thinkingEnabled = newValue != .none
        }
    }

    var isPinned: Bool {
        get { isPinnedStorage ?? false }
        set { isPinnedStorage = newValue }
    }

    var isTemporary: Bool {
        isTemporaryStorage ?? false
    }

    var isArchived: Bool {
        archivedAtStorage != nil
    }

    var storageMode: ChatStorageMode {
        isTemporary ? .temporary : .local
    }
}

extension ChatThread: Hashable {
    static func == (lhs: ChatThread, rhs: ChatThread) -> Bool {
        lhs.id == rhs.id
    }

    func hash(into hasher: inout Hasher) {
        hasher.combine(id)
    }
}

/// A first-class local project. The bookmark is the sole persisted capability;
/// the path is metadata for display and must be revalidated before every use.
@Model
final class ProjectRecord {
    var id: UUID = UUID()
    var name: String
    var rootPath: String
    var bookmarkData: Data
    var createdAt: Date
    var updatedAt: Date

    init(
        name: String,
        rootPath: String,
        bookmarkData: Data,
        createdAt: Date = .now
    ) {
        self.name = name
        self.rootPath = rootPath
        self.bookmarkData = bookmarkData
        self.createdAt = createdAt
        self.updatedAt = createdAt
    }
}

enum QueuedTurnDisposition: String, Codable, CaseIterable, Sendable {
    case afterCurrentRun
    case interruptAndApply
    case steerCurrentRun
}

/// Durable follow-up input. Attachments are stored as paths for the current
/// security-scoped app lifetime; point-of-use validation still fails closed if
/// an external attachment is no longer accessible after relaunch.
@Model
final class QueuedTurn {
    var id: UUID = UUID()
    var prompt: String
    var imagePaths: [String]
    var videoPaths: [String]
    var documentPaths: [String]
    var createdAt: Date
    var scheduledFor: Date?
    var dispositionStorage: String
    var isBeingEdited: Bool
    /// Written with the admitted run and messages in one save. A retained
    /// claimed input must never become executable again after a restart.
    var admittedRunID: UUID?
    /// Corrections never become a separately scheduled task.
    var steeringRunID: UUID?
    /// Exact explicit choice at enqueue; nil preserves legacy queued input.
    var modelChoiceRevision: UUID?
    var modelIdentifier: String?
    /// The reviewed constraints travel with delayed input; nil is a legacy turn.
    var reviewedTaskContractData: Data?
    /// Accepted documents and media identities travel with delayed input.
    /// nil keeps old stores/legacy programmatic queue callers readable.
    var attachmentReceiptData: Data?
    var thread: ChatThread?

    init(
        prompt: String,
        imagePaths: [String] = [],
        videoPaths: [String] = [],
        documentPaths: [String] = [],
        scheduledFor: Date? = nil,
        disposition: QueuedTurnDisposition = .afterCurrentRun,
        thread: ChatThread? = nil
    ) {
        self.prompt = prompt
        self.imagePaths = imagePaths
        self.videoPaths = videoPaths
        self.documentPaths = documentPaths
        self.createdAt = .now
        self.scheduledFor = scheduledFor
        self.dispositionStorage = disposition.rawValue
        self.isBeingEdited = false
        self.thread = thread
    }

    var disposition: QueuedTurnDisposition {
        get { QueuedTurnDisposition(rawValue: dispositionStorage) ?? .afterCurrentRun }
        set { dispositionStorage = newValue.rawValue }
    }
}

@Model
final class ContextCompactionRecord {
    var id: UUID = UUID()
    var createdAt: Date
    var sourceThroughTimestamp: Date
    var summary: String
    var inputTokenEstimate: Int
    var outputTokenCount: Int
    var thread: ChatThread?

    init(
        sourceThroughTimestamp: Date,
        summary: String,
        inputTokenEstimate: Int,
        outputTokenCount: Int,
        thread: ChatThread? = nil
    ) {
        self.createdAt = .now
        self.sourceThroughTimestamp = sourceThroughTimestamp
        self.summary = summary
        self.inputTokenEstimate = max(0, inputTokenEstimate)
        self.outputTokenCount = max(0, outputTokenCount)
        self.thread = thread
    }
}

enum AgentRunStatus: String, Codable, Sendable {
    case queued
    case running
    case compacting
    case recovering
    case retryBackoff
    case waitingForApproval
    case completed
    /// The model ended its turn before the app confirmed the required work.
    case incomplete
    case cancelled
    case failed
    case pausedResumable
    /// Build 84 migration value. New context-recovery failures use
    /// `pausedResumable` and keep the automatic continuity lease alive.
    case pausedForContext
    /// A cooperative user pause. Unlike recovery pauses, it deliberately
    /// releases the loaded-model continuity lease while retaining the durable
    /// Agent snapshot for an explicit Resume.
    case pausedByUser
    case interruptedByShutdown

    var retainsLoadedModel: Bool {
        switch self {
        case .running, .compacting, .recovering, .retryBackoff,
             .waitingForApproval, .pausedResumable, .pausedForContext:
            true
        case .queued, .completed, .incomplete, .cancelled, .failed, .pausedByUser,
             .interruptedByShutdown:
            false
        }
    }
}

@Model
final class AgentRunRecord {
    #Index<AgentRunRecord>([\.id])

    // The index alone leaves the old model hash unchanged. Keep this version
    // marker stable so lightweight migration installs it in existing stores.
    @Attribute(hashModifier: "run-id-index-v1") var id: UUID = UUID()
    /// Provenance only. A deleted schedule cannot fall back to ordinary app authority.
    var scheduledTaskIDStorage: UUID?
    var scheduledOccurrenceIDStorage: UUID?
    var parentRunIdentifier: String?
    var kind: String
    var goal: String
    var statusStorage: String
    var attemptNumber: Int
    var maximumAttempts: Int
    var createdAt: Date
    var updatedAt: Date
    var lastError: String?
    var nextRetryAt: Date?
    /// Stable canonical package identity used to reload the same local model
    /// before resuming a persisted Agent run.
    var modelIdentifier: String?
    var modelSourcePath: String?
    var modelDisplayName: String?
    /// Codable runtime snapshot survives semantic context compaction and makes
    /// an interrupted run diagnosable without reconstructing state from UI
    /// strings. Optional storage keeps existing SwiftData stores migratable.
    var runtimeStateData: Data?
    /// Content-free per-pass measurements for this run.
    var generationMetricsData: Data?
    var comparisonStateData: Data?
    /// Every plan this run had and when each took effect (`PlanJournal`): what
    /// tells the feed which plan step a message belongs to. Optional storage
    /// keeps existing stores migratable; a run saved before it has none.
    var planJournalData: Data?
    var thread: ChatThread?

    init(
        parentRunIdentifier: UUID? = nil,
        kind: String = "primary",
        goal: String,
        status: AgentRunStatus = .queued,
        maximumAttempts: Int = 10,
        modelIdentifier: String? = nil,
        modelSourcePath: String? = nil,
        modelDisplayName: String? = nil,
        thread: ChatThread? = nil
    ) {
        self.parentRunIdentifier = parentRunIdentifier?.uuidString.lowercased()
        self.kind = kind
        self.goal = goal
        self.statusStorage = status.rawValue
        self.attemptNumber = 0
        self.maximumAttempts = max(1, maximumAttempts)
        self.modelIdentifier = modelIdentifier
        self.modelSourcePath = modelSourcePath
        self.modelDisplayName = modelDisplayName
        self.createdAt = .now
        self.updatedAt = .now
        self.thread = thread
    }

    var status: AgentRunStatus {
        get {
            let storedStatus = AgentRunStatus(rawValue: statusStorage) ?? .failed
            // Older runs already recorded the missing evidence but still
            // stored Completed. Correct their read view without rewriting
            // owner data or reassessing a historical workspace.
            if storedStatus == .completed,
               runtimeState?.unconfirmedAtFinishStorage?.isEmpty == false {
                return .incomplete
            }
            return storedStatus
        }
        set {
            statusStorage = newValue.rawValue
            updatedAt = .now
        }
    }

    @Transient private var decodedRuntimeData: Data?
    @Transient private var decodedRuntimeState: AgentRuntime.AgentState?
    @Transient private(set) var runtimeStateDecodeCount = 0

    var runtimeState: AgentRuntime.AgentState? {
        get {
            guard let data = runtimeStateData else {
                decodedRuntimeData = nil; decodedRuntimeState = nil
                return nil
            }
            // Retaining the data key makes an in-place mutation copy its bytes.
            // Compare backing identity, not all 100–580 KB on every redraw.
            let same = decodedRuntimeData.map { cached in
                cached.count == data.count && cached.withUnsafeBytes { old in
                    data.withUnsafeBytes { new in old.baseAddress == new.baseAddress }
                }
            } ?? false
            if !same {
                runtimeStateDecodeCount &+= 1
                decodedRuntimeState = try? JSONDecoder().decode(AgentRuntime.AgentState.self, from: data)
                decodedRuntimeData = data
            }
            return decodedRuntimeState
        }
        set {
            let data = newValue.flatMap { try? JSONEncoder().encode($0) }
            runtimeStateData = data
            decodedRuntimeData = data
            decodedRuntimeState = newValue
            updatedAt = .now
        }
    }

    @Transient private var decodedComparisonData: Data?
    @Transient private var decodedComparisonState: ComparisonFlowState?
    var comparisonState: ComparisonFlowState? {
        get {
            guard let data = comparisonStateData else { decodedComparisonData = nil; decodedComparisonState = nil; return nil }
            let same = decodedComparisonData.map { cached in
                cached.count == data.count && cached.withUnsafeBytes { old in data.withUnsafeBytes { old.baseAddress == $0.baseAddress } }
            } ?? false
            if !same {
                decodedComparisonState = try? JSONDecoder().decode(ComparisonFlowState.self, from: data)
                decodedComparisonData = data
            }
            return decodedComparisonState
        }
        set {
            let data = newValue.flatMap { try? JSONEncoder().encode($0) }
            comparisonStateData = data; decodedComparisonData = data; decodedComparisonState = newValue
            updatedAt = .now
        }
    }

    @Transient private var decodedPlanJournalData: Data?
    @Transient private var decodedPlanJournal: PlanJournal?
    /// The run's plans over time. A run saved before the journal existed gets
    /// the part its saved tool history still holds.
    var planJournal: PlanJournal {
        guard let data = planJournalData else {
            decodedPlanJournalData = nil; decodedPlanJournal = nil
            guard let state = runtimeState, state.councilConfiguration == nil else { return PlanJournal() }
            return PlanJournal.reconstructed(tasks: state.tasks, toolHistory: state.toolHistory, updatedAt: state.updatedAt)
        }
        if decodedPlanJournalData != data || decodedPlanJournal == nil {
            decodedPlanJournal = PlanJournal(data: data); decodedPlanJournalData = data
        }
        return decodedPlanJournal ?? PlanJournal()
    }

    /// Adds the state's plan to the journal when it changed. A run saved by an
    /// earlier build starts from what its tool history still holds.
    func recordPlan(of state: AgentRuntime.AgentState, at now: Date = .now) {
        guard state.councilConfiguration == nil, !state.tasks.isEmpty else { return }
        var journal = planJournalData == nil
            ? PlanJournal.reconstructed(tasks: runtimeState?.tasks ?? [], toolHistory: runtimeState?.toolHistory ?? [],
                                        updatedAt: runtimeState?.updatedAt ?? now)
            : planJournal
        let seeded = planJournalData == nil && !journal.entries.isEmpty
        guard journal.record(tasks: state.tasks, toolHistory: state.toolHistory, at: now) || seeded else { return }
        let data = journal.encoded
        planJournalData = data; decodedPlanJournalData = data; decodedPlanJournal = journal
    }

    func clearPresentationCache() {
        decodedComparisonData = nil; decodedComparisonState = nil
        decodedRuntimeData = nil; decodedRuntimeState = nil
        decodedPlanJournalData = nil; decodedPlanJournal = nil
    }

    /// Distinguishes a legacy run with no snapshot from a snapshot whose
    /// durable bytes no longer decode. Resume must surface the latter as a
    /// terminal integrity failure instead of silently hiding the task.
    var hasCorruptRuntimeState: Bool {
        runtimeStateData != nil && runtimeState == nil
    }
}

enum FileCheckpointChangeKind: String, Codable, Sendable {
    case created
    case modified
    case deleted
}

@Model
final class FileCheckpointRecord {
    var id: UUID = UUID()
    var runIdentifier: String
    var relativePath: String
    var changeKindStorage: String
    var previousSHA256: String?
    var resultingSHA256: String?
    var previousContents: Data?
    var resultingContents: Data?
    var createdAt: Date
    var restoredAt: Date?
    var thread: ChatThread?

    init(
        runIdentifier: UUID,
        relativePath: String,
        changeKind: FileCheckpointChangeKind,
        previousSHA256: String? = nil,
        resultingSHA256: String? = nil,
        previousContents: Data? = nil,
        resultingContents: Data? = nil,
        thread: ChatThread? = nil
    ) {
        self.runIdentifier = runIdentifier.uuidString.lowercased()
        self.relativePath = relativePath
        self.changeKindStorage = changeKind.rawValue
        self.previousSHA256 = previousSHA256
        self.resultingSHA256 = resultingSHA256
        self.previousContents = previousContents
        self.resultingContents = resultingContents
        self.createdAt = .now
        self.thread = thread
    }

    var changeKind: FileCheckpointChangeKind {
        get { FileCheckpointChangeKind(rawValue: changeKindStorage) ?? .modified }
        set { changeKindStorage = newValue.rawValue }
    }
}

@Model
final class StoredMessage {
    var role: String        // "user" | "assistant" | "tool"
    var content: String
    @Transient private var parsedContentKey: String?
    @Transient private var parsedContentValue: ThinkingParser.Result?
    @Transient private var parsedDisplayKey: String?
    @Transient private var parsedDisplayValue: ThinkingParser.Result?

    func clearPresentationCache() {
        parsedContentKey = nil; parsedContentValue = nil
        parsedDisplayKey = nil; parsedDisplayValue = nil
    }

    var parsedThinking: ThinkingParser.Result { thinking(for: content) }

    func thinking(for text: String) -> ThinkingParser.Result {
        if text != content {
            if parsedDisplayKey != text || parsedDisplayValue == nil {
                parsedDisplayKey = text; parsedDisplayValue = ThinkingParser.parse(text)
            }
            return parsedDisplayValue!
        }
        if parsedContentKey != text || parsedContentValue == nil {
            parsedContentKey = text
            parsedContentValue = ThinkingParser.parse(text)
        }
        return parsedContentValue!
    }

    /// A stopped pass keeps its bounded raw text in content. This optional
    /// projection was filtered before truncation, so a tail beginning inside
    /// tool arguments cannot expose their envelope as ordinary answer text.
    var stoppedAgentPassDisplayText: String?
    /// Presentation receipt for an admitted run message; never model content.
    var deliveredAfterStepStorage: Int?
    /// Frozen at admission; the composer may select a different next-send mode.
    var turnModeStorage: String?
    /// Plain Chat's producer length receipt; never inserted into model text.
    /// Optional preserves older stores. Unfinished thought remains visible only.
    var chatOutputLimitStorage: String?
    /// Per-pass producer receipts travel with saved reasoning, never model history.
    var reasoningLimitData: Data?
    var reasoningLimitReceipts: [ReasoningLimitReceipt] {
        reasoningLimitData.flatMap { try? JSONDecoder().decode([ReasoningLimitReceipt].self, from: $0) } ?? []
    }
    var chatOutputEndedInsideReasoning: Bool {
        let parsed = parsedThinking
        return !parsed.isThinkingFinished || (!(parsed.thinking?.isEmpty ?? true)
            && parsed.answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }
    var chatHistoryContent: String {
        chatOutputLimitStorage == "reasoning" ? parsedThinking.answer : content
    }
    var timestamp: Date
    var imagePaths: [String]
    var videoPaths: [String]
    var docPaths: [String] = []
    /// The exact bounded wrapper that was accepted for a document attachment.
    /// It is deliberately separate from `content`: the latter remains the
    /// user-visible wording, while this private snapshot lets a rebuilt chat
    /// session retain the same document context after the source file changes,
    /// disappears, or the app is relaunched. Optional keeps existing SwiftData
    /// stores migration-safe.
    var attachmentPromptBlock: String?
    /// Stable before the first save, unlike a temporary SwiftData identifier.
    /// Legacy snapshots keep their existing persistent-identifier binding.
    var attachmentSourceIdentifier: String?
    /// Labels/hash only. Source excerpts stay in the bounded derived index and
    /// are erased by Delete index, Remove folder and chat deletion.
    var knowledgeCitationData: Data?
    var tokensPerSecond: Double
    /// Duration of the same successful model generation call represented by
    /// `tokensPerSecond`. Optional keeps existing stores migration-safe and is
    /// presentation-only: it never participates in model history.
    var generationDurationSeconds: Double?
    /// Full wall-clock time from accepting the user turn until its terminal
    /// state, including every model pass, tool call, approval wait, recovery,
    /// and finalization. This is the owner-facing `Worked for …` duration and
    /// freezes on completion, cancellation, or failure.
    var totalDurationSeconds: Double?
    /// Diagnostic wall-clock through the automatic post-answer model unload.
    /// It is not presented as response work: idle retention after completion
    /// must never make `Worked for …` continue growing. Optional keeps old
    /// stores migratable.
    var fullLifecycleDurationSeconds: Double?
    /// Human-readable model snapshot for assistant messages. It intentionally
    /// remains optional so existing local SwiftData stores migrate safely.
    var modelName: String?
    var toolName: String?
    var toolSummary: String?
    /// Presentation-only notice, optional for migration of existing stores.
    var toolScreenRecordingNotice: Bool?
    /// Bounded project-tool arguments for the Request tab, never model history.
    /// Older chats retain their saved summary when no request was captured.
    var toolRequestText: String?
    /// Legacy storage only: retained for migration/erasure, never presented or used.
    var toolSelectorSummary: String?
    /// An explicit user approval observed during this call. Nil means no saved
    /// evidence, including historical calls and calls using automatic access.
    var toolApprovalGranted: Bool?
    /// Typed tool outcome for UI projection. Optional so existing stores migrate.
    var toolOutcomeKindStorage: String?
    /// The owner's response to this approval. Nil keeps older stores migratable.
    var toolUserInstruction: String?
    /// Presentation only; the answer enters model history through its tool result.
    /// Optional fields preserve chats saved before choice questions were available.
    var toolChoiceQuestion: String?
    var toolChoiceAnswer: String?
    var toolChoiceUsedFallback: Bool?

    var toolChoiceRecord: AgentChoiceRecord? {
        guard let question = toolChoiceQuestion, let answer = toolChoiceAnswer,
              let usedFallback = toolChoiceUsedFallback else { return nil }
        return AgentChoiceRecord(question: question, answer: answer, usedFallback: usedFallback)
    }
    /// App-owned command evidence for presentation. Never reconstructed from
    /// process output or used as the authority for task completion.
    var toolCommandFeedbackStorage: Data?
    /// Fixed owner-only stage/reason codes; excluded from model history.
    var toolComputerDiagnosticStorage: String?
    /// Durable, bounded review history for a direct write/edit call. These
    /// optional presentation fields are deliberately excluded from model
    /// messages, compaction and canonical Agent state.
    var toolDiffText: String?
    var toolResultingFileText: String?
    var toolResultingFileTruncated: Bool?
    /// Stable task identity spans multiple supervisor attempts and Resume.
    var toolTaskIdentifier: String?
    var toolRelativePath: String?
    var toolRunIdentifier: String?
    /// Presentation grouping only; task/run ownership still belongs to the parent.
    var toolChildRunIdentifier: String?
    var toolWorkspaceChangesIncomplete: Bool?
    var toolProcessMayHaveStarted: Bool?
    var toolCallIdentifier: String?
    var thread: ChatThread?

    init(role: String,
         content: String,
         timestamp: Date = .now,
         imagePaths: [String] = [],
         videoPaths: [String] = []) {
        self.role = role
        self.content = content
        self.timestamp = timestamp
        self.imagePaths = imagePaths
        self.videoPaths = videoPaths
        self.tokensPerSecond = 0
    }

    var isUser: Bool { role == "user" }
    var isTool: Bool { role == "tool" }

    var toolOutcomeKind: AgentRuntime.ToolOutcomeKind? {
        toolOutcomeKindStorage.flatMap(AgentRuntime.ToolOutcomeKind.init(rawValue:))
    }

    var toolCommandFeedback: ProjectCommandFeedback? {
        ProjectCommandFeedback.decode(toolCommandFeedbackStorage)
    }

    var toolComputerDiagnostic: ComputerAppOwnerDiagnostic? {
        ComputerAppOwnerDiagnostic(storageToken: toolComputerDiagnosticStorage)
    }
}
