import Darwin
import Foundation
import Observation

enum ModelSourceSelection {
    /// Settings accepts either a package directory or one of its files. The
    /// catalog itself remains directory-based so discovery, bounds and symlink
    /// policy stay centralized in FileSystemModelCatalogScanner.
    static func catalogRoot(for selectedURL: URL) throws -> URL {
        let values = try selectedURL.resourceValues(forKeys: [
            .isDirectoryKey,
            .isRegularFileKey,
        ])
        let root: URL
        if values.isDirectory == true {
            root = selectedURL
        } else if values.isRegularFile == true {
            root = selectedURL.deletingLastPathComponent()
        } else {
            throw ModelCatalogScanError.unreadableDirectory
        }
        return root.standardizedFileURL
    }
}

struct ModelCatalogLimits: Hashable, Sendable {
    let maximumRoots: Int
    let maximumDepth: Int
    let maximumDirectories: Int
    let maximumEntries: Int
    let maximumEntriesPerDirectory: Int
    let maximumModels: Int

    static let standard = ModelCatalogLimits(
        maximumRoots: 128,
        maximumDepth: 4,
        maximumDirectories: 20_000,
        maximumEntries: 100_000,
        maximumEntriesPerDirectory: 10_000,
        maximumModels: 5_000
    )
}

enum ModelCatalogScanError: Error, Equatable, Sendable {
    case tooManyRoots(limit: Int)
    case tooManyDirectories(limit: Int)
    case tooManyEntries(limit: Int)
    case tooManyEntriesInDirectory(limit: Int)
    case tooManyModels(limit: Int)
    case unreadableDirectory
    case rootIdentityChanged
}

extension ModelCatalogScanError: LocalizedError {
    var errorDescription: String? {
        switch self {
        case .tooManyRoots(let limit):
            return String(localized: "Model scan exceeded the \(limit)-root limit.")
        case .tooManyDirectories(let limit):
            return String(localized: "Model scan exceeded the \(limit)-directory limit.")
        case .tooManyEntries(let limit):
            return String(localized: "Model scan exceeded the \(limit)-entry limit.")
        case .tooManyEntriesInDirectory(let limit):
            return String(localized: "A model folder exceeded the \(limit)-entry limit.")
        case .tooManyModels(let limit):
            return String(localized: "Model scan exceeded the \(limit)-model limit.")
        case .unreadableDirectory:
            return String(localized: "A model folder could not be read.")
        case .rootIdentityChanged:
            return String(localized: "A configured model folder changed while it was being scanned.")
        }
    }
}

struct ModelCatalogSnapshot: Hashable, Sendable {
    let models: [DiscoveredModel]
    let hasReachableRoot: Bool

    init(models: [DiscoveredModel], hasReachableRoot: Bool? = nil) {
        self.models = models
        self.hasReachableRoot = hasReachableRoot ?? !models.isEmpty
    }
}

protocol ModelCatalogScanning: Sendable {
    func scan(roots: [URL]) async throws -> ModelCatalogSnapshot
}

struct FileSystemModelCatalogScanner: ModelCatalogScanning, Sendable {
    typealias RootObservationHook = @Sendable (URL) async throws -> Void

    let limits: ModelCatalogLimits
    private let rootObservationHook: RootObservationHook

    init(
        limits: ModelCatalogLimits = .standard,
        rootObservationHook: @escaping RootObservationHook = { _ in }
    ) {
        self.limits = limits
        self.rootObservationHook = rootObservationHook
    }

    func scan(roots: [URL]) async throws -> ModelCatalogSnapshot {
        let limits = limits
        let rootObservationHook = rootObservationHook
        let worker = Task.detached(priority: .userInitiated) {
            try await Self.scanDetached(
                roots: roots,
                limits: limits,
                rootObservationHook: rootObservationHook
            )
        }
        return try await withTaskCancellationHandler(
            operation: {
                let snapshot = try await worker.value
                try Task.checkCancellation()
                return snapshot
            },
            onCancel: { worker.cancel() }
        )
    }

    private static func scanDetached(
        roots: [URL],
        limits: ModelCatalogLimits,
        rootObservationHook: RootObservationHook
    ) async throws -> ModelCatalogSnapshot {
        guard roots.count <= limits.maximumRoots else {
            throw ModelCatalogScanError.tooManyRoots(limit: limits.maximumRoots)
        }
        var bestRemainingDepthByDirectory: [String: Int] = [:]
        var modelIDs = Set<String>()
        var results: [DiscoveredModel] = []
        var directoryCount = 0
        var entryCount = 0
        var observedRoots: [(configuredURL: URL, identity: RootIdentity)] = []

        func visit(_ directory: URL, boundary: URL, depth: Int) async throws {
            try Task.checkCancellation()
            let canonicalDirectory = directory.standardizedFileURL.resolvingSymlinksInPath()
            guard contains(canonicalDirectory, in: boundary) else { return }
            let remainingDepth = max(0, limits.maximumDepth - depth)
            if let previousRemaining = bestRemainingDepthByDirectory[canonicalDirectory.path],
               previousRemaining >= remainingDepth {
                return
            }
            bestRemainingDepthByDirectory[canonicalDirectory.path] = remainingDepth

            directoryCount += 1
            guard directoryCount <= limits.maximumDirectories else {
                throw ModelCatalogScanError.tooManyDirectories(limit: limits.maximumDirectories)
            }

            let package = try await ModelPackageProbe.probe(at: canonicalDirectory)
            guard directory.standardizedFileURL.resolvingSymlinksInPath().path
                    == canonicalDirectory.path,
                  package.canonicalURL.path == canonicalDirectory.path,
                  contains(package.canonicalURL, in: boundary)
            else { return }

            var traversalEntries: [URL] = []
            if !package.isModelPackage, depth < limits.maximumDepth {
                guard directory.standardizedFileURL.resolvingSymlinksInPath().path
                        == canonicalDirectory.path else { return }
                traversalEntries = try immediateEntries(
                    in: canonicalDirectory,
                    limits: limits
                )
                guard directory.standardizedFileURL.resolvingSymlinksInPath().path
                        == canonicalDirectory.path else { return }
            }

            let observedEntryCount = max(
                package.directEntryCount,
                traversalEntries.count
            )
            guard observedEntryCount <= limits.maximumEntriesPerDirectory else {
                throw ModelCatalogScanError.tooManyEntriesInDirectory(
                    limit: limits.maximumEntriesPerDirectory
                )
            }
            let (newEntryCount, entryOverflow) = entryCount.addingReportingOverflow(
                observedEntryCount
            )
            guard !entryOverflow,
                  newEntryCount <= limits.maximumEntries
            else {
                throw ModelCatalogScanError.tooManyEntries(limit: limits.maximumEntries)
            }
            entryCount = newEntryCount
            if package.isModelPackage {
                if modelIDs.insert(package.canonicalURL.path).inserted {
                    guard results.count < limits.maximumModels else {
                        throw ModelCatalogScanError.tooManyModels(limit: limits.maximumModels)
                    }
                    results.append(DiscoveredModel(inspection: package))
                }
                return
            }

            guard depth < limits.maximumDepth else { return }
            for entry in traversalEntries {
                try Task.checkCancellation()
                guard directory.standardizedFileURL.resolvingSymlinksInPath().path
                        == canonicalDirectory.path else { return }
                let values: URLResourceValues
                do {
                    values = try entry.resourceValues(forKeys: [
                        .isDirectoryKey,
                        .isSymbolicLinkKey,
                    ])
                } catch {
                    continue
                }
                guard values.isSymbolicLink != true,
                      values.isDirectory == true
                else { continue }

                let child = entry.standardizedFileURL.resolvingSymlinksInPath()
                guard contains(child, in: boundary) else { continue }
                try await visit(child, boundary: boundary, depth: depth + 1)
            }
        }

        for root in roots {
            try Task.checkCancellation()
            guard let identity = rootIdentity(for: root) else { continue }
            try await rootObservationHook(root)
            try Task.checkCancellation()
            guard rootIdentity(for: root) == identity else {
                throw ModelCatalogScanError.rootIdentityChanged
            }

            observedRoots.append((root, identity))
            try await visit(
                identity.canonicalURL,
                boundary: identity.canonicalURL,
                depth: 0
            )
            guard rootIdentity(for: root) == identity else {
                throw ModelCatalogScanError.rootIdentityChanged
            }
        }

        let sorted = results.sorted { lhs, rhs in
            let lhsName = lhs.name.lowercased()
            let rhsName = rhs.name.lowercased()
            if lhsName == rhsName {
                if lhs.name == rhs.name { return lhs.id < rhs.id }
                return lhs.name < rhs.name
            }
            return lhsName < rhsName
        }
        try Task.checkCancellation()
        for observation in observedRoots {
            guard rootIdentity(for: observation.configuredURL) == observation.identity else {
                throw ModelCatalogScanError.rootIdentityChanged
            }
        }
        return ModelCatalogSnapshot(models: sorted, hasReachableRoot: !observedRoots.isEmpty)
    }

    /// Captures both the configured root's current canonical target and the identity
    /// of that exact directory. Rechecking the original URL catches symlink retargets;
    /// device/inode also catches replacement of a directory at the same path.
    private static func rootIdentity(for configuredURL: URL) -> RootIdentity? {
        let canonicalURL = configuredURL.standardizedFileURL.resolvingSymlinksInPath()
        let descriptor = canonicalURL.path.withCString { path in
            Darwin.open(
                path,
                O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW
            )
        }
        guard descriptor >= 0 else { return nil }
        defer { Darwin.close(descriptor) }

        var information = stat()
        guard Darwin.fstat(descriptor, &information) == 0,
              (information.st_mode & S_IFMT) == S_IFDIR
        else { return nil }

        return RootIdentity(
            canonicalURL: canonicalURL,
            device: UInt64(bitPattern: Int64(information.st_dev)),
            inode: UInt64(information.st_ino)
        )
    }

    private static func immediateEntries(
        in directory: URL,
        limits: ModelCatalogLimits
    ) throws -> [URL] {
        let errors = DirectoryEnumerationErrorBox()
        guard let enumerator = FileManager.default.enumerator(
            at: directory,
            includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey],
            options: [
                .skipsHiddenFiles,
                .skipsPackageDescendants,
                .skipsSubdirectoryDescendants,
            ],
            errorHandler: { _, _ in
                errors.markFailed()
                return false
            }
        ) else {
            throw ModelCatalogScanError.unreadableDirectory
        }

        var entries: [URL] = []
        while let entry = enumerator.nextObject() as? URL {
            try Task.checkCancellation()
            guard entries.count < limits.maximumEntriesPerDirectory else {
                throw ModelCatalogScanError.tooManyEntriesInDirectory(
                    limit: limits.maximumEntriesPerDirectory
                )
            }
            entries.append(entry)
        }
        guard !errors.hasFailed else { throw ModelCatalogScanError.unreadableDirectory }
        return entries.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    private static func contains(_ candidate: URL, in root: URL) -> Bool {
        let rootComponents = root.standardizedFileURL.pathComponents
        let candidateComponents = candidate.standardizedFileURL.pathComponents
        guard candidateComponents.count >= rootComponents.count else { return false }
        return Array(candidateComponents.prefix(rootComponents.count)) == rootComponents
    }

    private struct RootIdentity: Equatable, Sendable {
        let canonicalURL: URL
        let device: UInt64
        let inode: UInt64
    }

    private final class DirectoryEnumerationErrorBox: @unchecked Sendable {
        private let lock = NSLock()
        private var failed = false

        var hasFailed: Bool {
            lock.lock()
            defer { lock.unlock() }
            return failed
        }

        func markFailed() {
            lock.lock()
            failed = true
            lock.unlock()
        }
    }
}

struct ComposerDraftSnapshot: Equatable {
    let text: String
    let images: [URL]
    let videos: [URL]
    let documents: [URL]
}

/// A draft survives view replacement and a cancelled model load, but never
/// writes conversation content or attachment paths to UserDefaults.
@Observable
@MainActor
final class ComposerDraft {
    var text = ""
    var images: [URL] = []
    var videos: [URL] = []
    var documents: [URL] = []
    /// Drops and pastes wait here until the composer finishes checking earlier files.
    var incomingAttachments: [IncomingAttachmentDelivery] = []

    var snapshot: ComposerDraftSnapshot {
        .init(text: text, images: images, videos: videos, documents: documents)
    }

    func clear(ifMatching submitted: ComposerDraftSnapshot) {
        guard snapshot == submitted else { return }
        text = ""
        images = []
        videos = []
        documents = []
    }
}

@Observable
@MainActor
final class ModelLibrary {
    static let rootPathsKey = "modelLibraryRootPaths"
    static let rootBookmarksKey = "modelLibrarySecurityScopedBookmarks"
    /// The identifier of the model picked last, in any picker; nothing else.
    static let lastPickedModelKey = "modelLibraryLastPickedModel"

    // A fresh profile has no folder grant. NSOpenPanel supplies the first
    // source; previously saved roots remain authoritative in init below.
    static let defaultRootPaths: [String] = []

    /// Folder summaries describe discovery in progress, even before the first
    /// catalog has arrived. Rendering never opens a source directory.
    func sourceSummary(for path: String) -> String {
        if isScanning { return String(localized: "Scanning for models…") }
        let expanded = (path as NSString).expandingTildeInPath
        let prefix = expanded.hasSuffix("/") ? expanded : expanded + "/"
        let count = models.filter { $0.sourceURL.path == expanded || $0.sourceURL.path.hasPrefix(prefix) }.count
        guard count > 0 else { return String(localized: "no models found") }
        return count == 1 ? String(localized: "1 model") : String(localized: "\(count) models")
    }

    var rootPaths: [String] {
        didSet {
            if persistRootPaths {
                defaults.set(rootPaths, forKey: Self.rootPathsKey)
            }
            invalidateRunningScan()
        }
    }

    private(set) var models: [DiscoveredModel] = [] {
        didSet { modelsRevision &+= 1 }
    }
    private(set) var modelsRevision: UInt64 = 0
    private var externalConfirmations: Set<String> = []
    private var nativeFallbackModelIDs: Set<String> = []
    private var requestedNativeFallbacks: Set<String> = []
    private(set) var externalEngineInstalled = false
    @ObservationIgnored let externalEngineLayout: ExternalMLXEngine.Layout?

    func confirmExternalCode(for model: DiscoveredModel) throws -> DiscoveredModel {
        guard let binding = model.externalEngine,
              let index = models.firstIndex(where: { $0.id == model.id }),
              models[index].externalEngine == binding || models[index].externalFallback == binding
        else { throw ChatModelRoutingError.staleRoute }
        externalConfirmations.insert(binding.consentKey)
        if models[index].externalFallback == binding {
            models[index].externalFallback?.confirmed = true
            return try models[index].selectingExternalFallback()
        } else {
            models[index].externalEngine?.confirmed = true
            return models[index]
        }
    }

    func offersExternalFallback(for model: DiscoveredModel) -> Bool {
        model.externalFallback != nil || nativeFallbackModelIDs.contains(model.id)
    }

    func requestExternalFallback(for modelIdentifier: String) {
        requestedNativeFallbacks.insert(modelIdentifier)
    }

    func prepareExternalFallback(for model: DiscoveredModel) async throws -> DiscoveredModel {
        guard model.isLoadable, model.architecture == BonsaiNativeLoader.modelType else {
            throw ChatModelRoutingError.unavailableModel
        }
        let revision = scanRevision
        requestExternalFallback(for: model.id)
        await refreshExternalEngine()
        try Task.checkCancellation()
        guard revision == scanRevision, let current = models.first(where: { $0.id == model.id }) else {
            throw ChatModelRoutingError.staleRoute
        }
        return try current.selectingExternalFallback()
    }

    func refreshExternalEngine(
        bundledAdapters: [ExternalModelAdapters.Package]? = nil,
        describe: (ExternalMLXEngine.Layout) async -> ExternalMLXEngine.Status = { await ExternalMLXEngine.status(of: $0) }
    ) async {
        guard let layout = externalEngineLayout else { return }
        let revision = scanRevision
        let snapshot = models
        let candidates = bundledAdapters ?? ExternalModelAdapters.bundled()
        let installedAdapters = ExternalModelAdapters.installed(beside: layout)
        nativeFallbackModelIDs = Set(snapshot.filter { model in
            model.isLoadable && model.architecture == BonsaiNativeLoader.modelType
                && installedAdapters.contains { $0.manifest.matches["model_type"] == model.architecture }
        }.map(\.id))
        // Inspecting an installed manifest is read-only. Do not start Python
        // merely to advertise an optional fallback for a native model.
        guard snapshot.contains(where: { model in
            (requestedNativeFallbacks.contains(model.id) && nativeFallbackModelIDs.contains(model.id))
                || model.suggestsGGUFAlternative || model.incompatibilities.contains {
                if case .requiresDedicatedRuntime = $0 { return true }; return false
            }
        }) else {
            models = snapshot.map { model in
                var result = model
                if !nativeFallbackModelIDs.contains(model.id) { result.externalFallback = nil }
                return result
            }
            return
        }
        let selectedLayout = try? ExternalEngineVersions.selected(beside: layout)
        let status: ExternalMLXEngine.Status
        if let selectedLayout { status = await describe(selectedLayout) }
        else { status = .unusable(ExternalModelAdapters.Failure.changed.localizedDescription) }
        var adapters: [(ExternalMLXEngine.Layout, ExternalMLXEngine.Description)] = []
        for package in installedAdapters {
            if case .installed(let description) = await describe(package.layout) {
                adapters.append((package.layout, description))
            }
        }
        let availableAdapters = adapters
        let refreshed = await Task.detached {
            snapshot.map { model in
                var result = model
                result.externalEngine = nil
                result.externalFallback = nil
                if case .installed(let description) = status, let selectedLayout {
                    result.externalEngine = ExternalMLXEngine.chatBinding(for: model, layout: selectedLayout, description: description)
                }
                if result.externalEngine == nil {
                    let matches = availableAdapters.compactMap { layout, description in
                        ExternalMLXEngine.chatBinding(for: model, layout: layout, description: description)
                    }
                    // Overlapping providers need an explicit resolution; never
                    // pick executable code based on directory enumeration order.
                    if matches.count == 1 { result.externalEngine = matches[0] }
                }
                if result.isLoadable {
                    result.externalFallback = result.externalEngine
                    result.externalEngine = nil
                }
                result.suggestedExternalAdapter = ExternalModelAdapters.installation(for: result, candidates: candidates)
                return result
            }
        }.value
        guard revision == scanRevision, !Task.isCancelled else { return }
        if case .installed = status { externalEngineInstalled = true }
        else { externalEngineInstalled = false }
        models = refreshed.map { model in
            var result = model
            if let binding = result.externalEngine {
                result.externalEngine?.confirmed = externalConfirmations.contains(binding.consentKey)
            }
            if let binding = result.externalFallback {
                result.externalFallback?.confirmed = externalConfirmations.contains(binding.consentKey)
            }
            return result
        }
    }
    var selectedModelID: String? {
        didSet {
            if oldValue != selectedModelID { selectionRevision &+= 1 }
        }
    }
    private(set) var selectionRevision: UInt64 = 0
    private(set) var isScanning = false
    private(set) var hasReachableModelRoot: Bool?
    var scanError: String?

    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let persistRootPaths: Bool
    @ObservationIgnored private let scanner: any ModelCatalogScanning
    @ObservationIgnored private var scanTail: Task<ModelCatalogSnapshot, Error>?
    @ObservationIgnored private var scanRevision: UInt64 = 0
    @ObservationIgnored private var activeSecurityScopedRoots: [String: URL] = [:]
    @ObservationIgnored private var composerDrafts: [UUID: ComposerDraft] = [:]
    private var preparingComposerThreads: Set<UUID> = []
    var hasComposerPreparation: Bool { !preparingComposerThreads.isEmpty }

    var selectedModel: DiscoveredModel? {
        models.first { $0.id == selectedModelID }
    }

    /// A chat without its own choice starts with the model picked last when
    /// it is still here and loadable; else the loaded one, else the first.
    func reconcileSelection(preferredModelID: String? = nil) {
        guard selectedModel == nil else { return }
        let picked = persistRootPaths ? defaults.string(forKey: Self.lastPickedModelKey) : nil
        selectedModelID = models.first { $0.id == picked && $0.isLoadable }?.id
            ?? models.first { $0.id == preferredModelID }?.id
            ?? models.first(where: \.isLoadable)?.id ?? models.first?.id
    }

    /// A pick in any picker, also for a chat with its own choice, is kept
    /// for the next start. `selectingNow` also makes it the selection of
    /// the chats without a choice, when the library can load it.
    func rememberPick(_ modelID: String, selectingNow: Bool) {
        if persistRootPaths { defaults.set(modelID, forKey: Self.lastPickedModelKey) }
        if selectingNow, !hasComposerPreparation, models.contains(where: { $0.id == modelID && $0.isLoadable }) {
            selectedModelID = modelID
        }
    }

    /// A pick in a picker of the library's own selection.
    func pick(_ modelID: String) {
        selectedModelID = modelID
        rememberPick(modelID, selectingNow: false)
    }

    func composerDraft(for threadID: UUID) -> ComposerDraft {
        if let existing = composerDrafts[threadID] { return existing }
        let draft = ComposerDraft()
        composerDrafts[threadID] = draft
        return draft
    }

    func removeComposerDraft(for threadID: UUID) {
        composerDrafts.removeValue(forKey: threadID)
    }

    func removeAllComposerDrafts() {
        composerDrafts.removeAll()
    }

    func isPreparingComposer(for threadID: UUID) -> Bool {
        preparingComposerThreads.contains(threadID)
    }

    func beginComposerPreparation(for threadID: UUID) -> Bool {
        preparingComposerThreads.insert(threadID).inserted
    }

    func endComposerPreparation(for threadID: UUID) {
        preparingComposerThreads.remove(threadID)
    }

    init(
        rootPaths: [String]? = nil,
        defaults: UserDefaults = .standard,
        persistRootPaths: Bool = true,
        scanner: any ModelCatalogScanning = FileSystemModelCatalogScanner(),
        externalEngineLayout: ExternalMLXEngine.Layout? = .applicationSupport()
    ) {
        self.defaults = defaults
        self.persistRootPaths = persistRootPaths
        self.scanner = scanner
        self.externalEngineLayout = externalEngineLayout
        self.rootPaths = rootPaths
            ?? defaults.stringArray(forKey: Self.rootPathsKey)
            ?? Self.defaultRootPaths
        restoreSecurityScopedAccess()
    }

    deinit {
        scanTail?.cancel()
        for url in activeSecurityScopedRoots.values {
            url.llminiEndWorkspaceAccess()
        }
    }

    /// Persists the sandbox extension created by NSOpenPanel. Model folders
    /// contain multiple metadata and weight files, so the directory itself is
    /// bookmarked rather than a single selected file.
    func authorizeModelRoot(_ root: URL) throws {
        guard persistRootPaths else { return }
        let normalized = root.standardizedFileURL
        let bookmark = try normalized.bookmarkData(
            options: WorkspaceBookmarkPolicy.creationOptions,
            includingResourceValuesForKeys: nil,
            relativeTo: nil
        )
        guard normalized.llminiBeginWorkspaceAccess() else {
            throw ModelCatalogScanError.unreadableDirectory
        }
        activeSecurityScopedRoots[normalized.path]?.llminiEndWorkspaceAccess()
        activeSecurityScopedRoots[normalized.path] = normalized
        var bookmarks = storedBookmarks()
        bookmarks[normalized.path] = bookmark
        defaults.set(bookmarks, forKey: Self.rootBookmarksKey)
    }

    func replaceRootPaths(_ paths: [String]) {
        rootPaths = paths
        guard persistRootPaths else { return }
        let retained = Set(paths.map {
            URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath)
                .standardizedFileURL.path
        })
        let removedPaths = activeSecurityScopedRoots.keys.filter {
            !retained.contains($0)
        }
        for path in removedPaths {
            activeSecurityScopedRoots.removeValue(forKey: path)?
                .llminiEndWorkspaceAccess()
        }
        let bookmarks = storedBookmarks().filter { retained.contains($0.key) }
        defaults.set(bookmarks, forKey: Self.rootBookmarksKey)
    }

    func scan() async {
        scanRevision &+= 1
        let revision = scanRevision
        guard rootPaths.count <= ModelCatalogLimits.standard.maximumRoots else {
            scanTail?.cancel()
            isScanning = false
            hasReachableModelRoot = false
            scanError = ModelCatalogScanError.tooManyRoots(
                limit: ModelCatalogLimits.standard.maximumRoots
            ).localizedDescription
            return
        }
        var seenRootPaths = Set<String>()
        let roots = rootPaths.compactMap { rawPath -> URL? in
            let expanded = (rawPath as NSString).expandingTildeInPath
            guard expanded.hasPrefix("/") else { return nil }
            let root = URL(fileURLWithPath: expanded, isDirectory: true).standardizedFileURL
            guard seenRootPaths.insert(root.path).inserted else { return nil }
            return root
        }

        let previous = scanTail
        previous?.cancel()
        let scanner = scanner
        let task = Task<ModelCatalogSnapshot, Error> {
            if let previous {
                _ = await previous.result
            }
            try Task.checkCancellation()
            return try await scanner.scan(roots: roots)
        }
        scanTail = task
        isScanning = true
        scanError = nil

        do {
            let snapshot = try await withTaskCancellationHandler(
                operation: { try await task.value },
                onCancel: { task.cancel() }
            )
            try Task.checkCancellation()
            guard revision == scanRevision else { return }
            hasReachableModelRoot = snapshot.hasReachableRoot
            models = snapshot.models
            await refreshExternalEngine()
            guard revision == scanRevision else { return }
            reconcileSelection()
        } catch is CancellationError {
            // Cancellation and supersession preserve the previous catalog.
        } catch {
            guard revision == scanRevision else { return }
            hasReachableModelRoot = false
            scanError = error.localizedDescription
        }

        if revision == scanRevision {
            isScanning = false
        }
    }

    private func invalidateRunningScan() {
        scanRevision &+= 1
        scanTail?.cancel()
        isScanning = false
        hasReachableModelRoot = nil
    }

    private func restoreSecurityScopedAccess() {
        guard persistRootPaths else { return }
        var bookmarks = storedBookmarks()
        let configuredPaths = Set(rootPaths.map {
            URL(fileURLWithPath: ($0 as NSString).expandingTildeInPath)
                .standardizedFileURL.path
        })
        var changed = false

        for (path, data) in bookmarks where configuredPaths.contains(path) {
            var isStale = false
            guard let url = try? URL(
                resolvingBookmarkData: data,
                options: WorkspaceBookmarkPolicy.resolutionOptions,
                relativeTo: nil,
                bookmarkDataIsStale: &isStale
            ),
            url.llminiBeginWorkspaceAccess()
            else { continue }

            activeSecurityScopedRoots[path] = url
            if isStale,
               let refreshed = try? url.bookmarkData(
                   options: WorkspaceBookmarkPolicy.creationOptions,
                   includingResourceValuesForKeys: nil,
                   relativeTo: nil
               ) {
                bookmarks[path] = refreshed
                changed = true
            }
        }
        if changed {
            defaults.set(bookmarks, forKey: Self.rootBookmarksKey)
        }
    }

    private func storedBookmarks() -> [String: Data] {
        guard let values = defaults.dictionary(forKey: Self.rootBookmarksKey) else {
            return [:]
        }
        return values.reduce(into: [:]) { result, entry in
            if let data = entry.value as? Data {
                result[entry.key] = data
            }
        }
    }
}
