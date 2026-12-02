import Foundation
import Observation
import SwiftUI
import SwiftData
import AppKit

/// Committed workspace writes invalidate both file enumeration and Git status.
/// The root scopes notifications across windows and conversations.
enum WorkspaceWriteNotification {
    static let name = Notification.Name("io.github.abgitdev.llmmini.workspaceWrite")
    static func post(rootPath: String) {
        NotificationCenter.default.post(name: name, object: rootPath)
    }
}

enum WorkspaceInspectorAvailability {
    static func isAvailable(
        hasCurrentThread: Bool,
        hasValidProjectPath: Bool,
        isSplitView: Bool
    ) -> Bool {
        hasCurrentThread && hasValidProjectPath && !isSplitView
    }
}

struct WorkspaceTreePage: Equatable, Sendable {
    static let fetchLimit = 501
    static let displayLimit = 500

    let entries: [WorkspaceEnumerationEntry]
    let isTruncated: Bool

    static func make(from snapshot: WorkspaceEnumerationSnapshot) -> Self {
        let visible = snapshot.entries.filter {
            let name = URL(fileURLWithPath: $0.relativePath).lastPathComponent
            return name != ".git" && name != ".DS_Store"
        }
        let ordered = visible.filter { $0.kind == .directory }
            + visible.filter { $0.kind == .file }
        return Self(
            entries: Array(ordered.prefix(displayLimit)),
            // At depth zero the policy can report traversal truncation for
            // reasons unrelated to this visible level. The 501st entry is the
            // only authoritative pagination sentinel for the inspector.
            isTruncated: visible.count > displayLimit
        )
    }
}

enum WorkspaceInspectorSection: String, CaseIterable, Identifiable {
    case files = "Files"
    case git = "Git"
    case terminal = "Terminal"
    var id: String { rawValue }

    var title: String {
        switch self {
        case .files: String(localized: "Files")
        case .git: "Git"
        case .terminal: String(localized: "Terminal")
        }
    }
}

private struct InspectorFailure: Error, Sendable {
    let message: String
}

private struct WorkspaceContentSearchFile: Identifiable, Sendable {
    struct Hit: Identifiable, Sendable {
        let line: Int
        let preview: String
        var id: Int { line }
    }

    let path: String
    var hits: [Hit]
    var id: String { path }
}

private struct WorkspaceFileSearchResults: Sendable {
    var names: [WorkspaceEnumerationEntry] = []
    var contents: [WorkspaceContentSearchFile] = []
    var isTruncated = false
    var isIncomplete = false
}

private enum WorkspaceFilesSearch {
    static func run(text: String, policy: WorkspacePathPolicy) throws -> WorkspaceFileSearchResults {
        if text.hasPrefix("?") {
            let query = String(text.dropFirst()).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !query.isEmpty else { return WorkspaceFileSearchResults() }
            let pattern = NSRegularExpression.escapedPattern(for: query)
            guard pattern.utf8.count <= CodeSearchRuntime.Limits.production.maximumQueryBytes else {
                throw InspectorFailure(message: String(localized: "Search text is too long."))
            }
            let output = try CodeSearchRuntime(policy: policy).search(query: pattern, path: nil, glob: nil)
            try Task.checkCancellation()
            return contentResults(from: output)
        }

        let snapshot = try policy.enumerateRecursively(
            maximumEntries: CodeSearchRuntime.Limits.production.maximumFiles,
            maximumDepth: CodeSearchRuntime.Limits.production.maximumDepth,
            skipHidden: false,
            excludedDirectoryNames: [".git"]
        )
        var result = WorkspaceFileSearchResults()
        result.isIncomplete = snapshot.entriesTruncated || snapshot.depthLimited
        for entry in snapshot.entries {
            try Task.checkCancellation()
            let name = URL(fileURLWithPath: entry.relativePath).lastPathComponent
            guard name != ".git", name != ".DS_Store", name.localizedCaseInsensitiveContains(text) else { continue }
            if result.names.count == WorkspaceTreePage.displayLimit {
                result.isTruncated = true
                break
            }
            result.names.append(entry)
        }
        result.names.sort {
            if $0.kind != $1.kind { return $0.kind == .directory }
            return $0.relativePath < $1.relativePath
        }
        return result
    }

    // Adapt the existing bounded search rendering without changing the tool's
    // search contract, exclusions or production limits.
    private static func contentResults(from output: String) -> WorkspaceFileSearchResults {
        var result = WorkspaceFileSearchResults()
        var lines = output.components(separatedBy: "\n")
        if lines.last?.hasPrefix("… Search incomplete:") == true {
            result.isIncomplete = true
            result.isTruncated = lines.last?.contains("match limit reached") == true
                || lines.last?.contains("output limit reached") == true
            lines.removeLast()
        }
        if lines.last?.hasPrefix("Note: skipped ") == true {
            result.isIncomplete = true
            lines.removeLast()
        }

        var path: String?
        for line in lines {
            if line.hasPrefix("  Line "), let separator = line.range(of: ": "),
               let number = Int(line[line.index(line.startIndex, offsetBy: 7)..<separator.lowerBound]),
               number > 0, let path {
                if result.contents.last?.path != path {
                    result.contents.append(WorkspaceContentSearchFile(path: path, hits: []))
                }
                let index = result.contents.count - 1
                if result.contents[index].hits.last?.line != number {
                    result.contents[index].hits.append(.init(line: number, preview: String(line[separator.upperBound...])))
                }
            } else {
                path = line
            }
        }
        return result
    }
}

@MainActor
@Observable
final class WorkspaceInspectorModel {
    var openDocument: ((String, Int?) -> Void)?
    var selectedFilePath: String?
    var selectedFileLine: Int?
    var section = WorkspaceInspectorSection.files
    var pages: [String: WorkspaceTreePage] = [:]
    var expandedPaths: Set<String> = []
    var loadingPaths: Set<String> = []
    var treeErrors: [String: String] = [:]
    private(set) var fileSearchText = ""
    fileprivate var fileSearchResults = WorkspaceFileSearchResults()
    private(set) var fileSearchIsLoading = false
    private(set) var fileSearchError: String?

    var gitStatus: GitStatusPresentation?
    var gitError: String?
    var gitIsLoading = false
    var repositories: [URL] = []
    var selectedRepository: URL?
    var noRepository = false

    var detailTitle: String?
    var detailNote: String?
    var detailDocument: WorkspaceFileDocument?
    var detailRevision = UUID()
    var detailLine: Int?
    var detailIsLoading = false

    @ObservationIgnored private var rootURL: URL
    @ObservationIgnored private var policy: WorkspacePathPolicy
    @ObservationIgnored private let gitRunner: GitSandboxRunner?
    @ObservationIgnored private var threadKey: String
    @ObservationIgnored private var treeTasks: [String: Task<Void, Never>] = [:]
    @ObservationIgnored private var gitTask: Task<Void, Never>?
    @ObservationIgnored private var detailTask: Task<Void, Never>?
    @ObservationIgnored private var fileSearchTask: Task<Void, Never>?
    @ObservationIgnored private var writeObserver: NSObjectProtocol?

    init(rootURL: URL, threadKey: String) {
        self.rootURL = rootURL
        self.policy = WorkspacePathPolicy(rootURL: rootURL)
        self.threadKey = threadKey
        self.gitRunner = GitSandboxRunner.bundledIfAvailable()
    }

    isolated deinit {
        if let writeObserver { NotificationCenter.default.removeObserver(writeObserver) }
    }

    func start() {
        if writeObserver == nil {
            writeObserver = NotificationCenter.default.addObserver(forName: WorkspaceWriteNotification.name,
                object: nil, queue: .main) { [weak self] notification in
                guard let path = notification.object as? String else { return }
                Task { @MainActor [weak self] in
                    guard let self,
                          WorkspaceRootValidator.normalizedURL(self.rootURL).path
                            == WorkspaceRootValidator.normalizedURL(URL(fileURLWithPath: path)).path
                    else { return }
                    self.refreshAfterWrite()
                }
            }
        }
        if pages[""] == nil, !loadingPaths.contains("") { loadLevel(nil) }
        for path in expandedPaths where pages[path] == nil && !loadingPaths.contains(path) {
            loadLevel(path)
        }
        if section == .git { refreshGit() }
        if section == .files { scheduleFileSearch() }
    }

    func configure(rootURL newRootURL: URL, threadKey newThreadKey: String) {
        let normalized = WorkspaceRootValidator.normalizedURL(newRootURL)
        if normalized.path != rootURL.path {
            cancelAll()
            rootURL = normalized
            policy = WorkspacePathPolicy(rootURL: normalized)
            pages.removeAll()
            expandedPaths.removeAll()
            treeErrors.removeAll()
            clearDetail()
            resetGit()
            setFileSearchText("")
            loadLevel(nil)
        } else if newThreadKey != threadKey {
            for task in treeTasks.values { task.cancel() }
            let interruptedPaths = Array(treeTasks.keys)
            treeTasks.removeAll()
            loadingPaths.removeAll()
            gitTask?.cancel()
            detailTask?.cancel()
            clearDetail()
            resetGit()
            setFileSearchText("")
            for key in interruptedPaths where pages[key] == nil {
                loadLevel(key.isEmpty ? nil : key)
            }
        }
        threadKey = newThreadKey
    }

    func close() {
        cancelAll()
        if let writeObserver { NotificationCenter.default.removeObserver(writeObserver) }
        writeObserver = nil
    }

    private func refreshAfterWrite() {
        for task in treeTasks.values { task.cancel() }
        treeTasks.removeAll()
        loadingPaths.removeAll()
        pages.removeAll()
        treeErrors.removeAll()
        loadLevel(nil)
        for path in expandedPaths { loadLevel(path) }
        refreshGit()
        if section == .files { scheduleFileSearch() }
    }

    func select(_ newSection: WorkspaceInspectorSection) {
        section = newSection
        if newSection == .git { refreshGit() }
        if newSection == .files {
            scheduleFileSearch()
        } else {
            fileSearchTask?.cancel()
            fileSearchIsLoading = false
        }
    }

    func refresh() {
        for task in treeTasks.values { task.cancel() }
        treeTasks.removeAll()
        loadingPaths.removeAll()
        pages.removeAll()
        expandedPaths.removeAll()
        treeErrors.removeAll()
        clearDetail()
        loadLevel(nil)
        refreshGit()
        if section == .files { scheduleFileSearch() }
    }

    func setFileSearchText(_ text: String) {
        fileSearchText = text
        scheduleFileSearch()
    }

    func selectFileSearchEntry(_ entry: WorkspaceEnumerationEntry) {
        if entry.kind == .directory {
            setFileSearchText("")
            revealFile(entry.relativePath)
            setExpanded(true, path: entry.relativePath)
        } else {
            selectTreeFile(entry.relativePath)
        }
    }

    private func scheduleFileSearch() {
        fileSearchTask?.cancel()
        fileSearchTask = nil
        fileSearchResults = WorkspaceFileSearchResults()
        fileSearchError = nil
        let text = fileSearchText
        let isEmptyContentQuery = text.hasPrefix("?")
            && text.dropFirst().trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        fileSearchIsLoading = !text.isEmpty && !isEmptyContentQuery && section == .files
        guard fileSearchIsLoading else { return }
        let policy = policy
        fileSearchTask = Task { [weak self] in
            do {
                try await Task.sleep(for: .milliseconds(250))
                let worker = Task.detached(priority: .userInitiated) {
                    try WorkspaceFilesSearch.run(text: text, policy: policy)
                }
                let result = try await withTaskCancellationHandler {
                    try await worker.value
                } onCancel: {
                    worker.cancel()
                }
                try Task.checkCancellation()
                self?.fileSearchResults = result
                self?.fileSearchIsLoading = false
                self?.fileSearchTask = nil
            } catch is CancellationError {
                return
            } catch {
                guard !Task.isCancelled else { return }
                self?.fileSearchError = (error as? InspectorFailure)?.message
                    ?? String(localized: "Could not search files.")
                self?.fileSearchIsLoading = false
                self?.fileSearchTask = nil
            }
        }
    }

    func setExpanded(_ expanded: Bool, path: String) {
        if expanded {
            expandedPaths.insert(path)
            if pages[path] == nil { loadLevel(path) }
        } else {
            expandedPaths.remove(path)
        }
    }

    func selectTreeFile(_ path: String, line: Int? = nil) {
        selectedFilePath = path
        selectedFileLine = line
        if let openDocument { section = .files; openDocument(path, line); return }
        gitTask?.cancel()
        detailTask?.cancel()
        gitIsLoading = false
        clearDetail()
        section = .files
        detailLine = line
        loadPreview(path)
    }

    func open(_ request: WorkspaceFileOpenRequest?) {
        guard let request, request.threadKey == threadKey,
              request.rootPath == rootURL.path else { return }
        if openDocument != nil {
            selectedFilePath = request.path
            section = .files
            revealFile(request.path)
        } else { selectTreeFile(request.path, line: request.line) }
    }

    func refreshGit() {
        gitTask?.cancel()
        detailTask?.cancel()
        clearDetail()
        resetGit()
        guard let gitRunner else { gitError = String(localized: "Secure Git helper is unavailable in this build."); return }
        let policy = policy
        let preferred = selectedRepository
        gitIsLoading = true
        gitTask = Task { [weak self] in
            let worker = Task.detached(priority: .userInitiated) {
                let repositories = try WorkspaceGitRepositories.discover(policy: policy)
                guard let root = repositories.first(where: { $0.path == preferred?.path }) ?? repositories.first else {
                    return (repositories, Optional<URL>.none, Optional<GitStatusPresentation>.none)
                }
                let raw = try await gitRunner.run(rootURL: root,
                    expectedWorkspace: WorkspacePathPolicy(rootURL: root), operation: .status)
                return (repositories, Optional(root), Optional(GitStatusPresentation.parse(raw)))
            }
            do {
                let result = try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
                try Task.checkCancellation()
                self?.repositories = result.0
                self?.selectedRepository = result.1
                self?.gitStatus = result.2
                self?.noRepository = result.0.isEmpty
                self?.gitIsLoading = false
            } catch is CancellationError {} catch {
                guard !Task.isCancelled else { return }
                self?.gitError = error.localizedDescription
                self?.gitIsLoading = false
            }
        }
    }

    func initializeRepository() {
        guard noRepository, !gitIsLoading else { return }
        let policy = policy
        gitIsLoading = true
        gitTask = Task { [weak self] in
            do {
                _ = try await WorkspaceGitRepositories.initialize(policy: policy, approved: true)
                try Task.checkCancellation()
                self?.refreshGit()
            } catch {
                guard !Task.isCancelled else { return }
                self?.gitError = error.localizedDescription
                self?.gitIsLoading = false
            }
        }
    }

    private func projectPath(for repositoryPath: String) -> String {
        guard let repository = selectedRepository, repository.path != rootURL.path else { return repositoryPath }
        return repository.lastPathComponent + "/" + repositoryPath
    }

    func selectGitChange(_ change: GitStatusPresentation.Change) {
        loadDetail(for: change)
    }

    private func loadLevel(_ path: String?) {
        let key = path ?? ""
        treeTasks[key]?.cancel()
        loadingPaths.insert(key)
        treeErrors[key] = nil
        let policy = policy
        treeTasks[key] = Task { [weak self] in
            let detached = Task.detached(priority: .userInitiated) {
                do {
                    let snapshot = try policy.enumerateRecursively(
                        at: path,
                        // Leave room for the two excluded names before pagination.
                        maximumEntries: WorkspaceTreePage.fetchLimit + 2,
                        maximumDepth: 0,
                        skipHidden: false,
                        excludedDirectoryNames: [".git"]
                    )
                    return Result<WorkspaceEnumerationSnapshot, InspectorFailure>.success(snapshot)
                } catch {
                    return Result<WorkspaceEnumerationSnapshot, InspectorFailure>.failure(
                        InspectorFailure(message: error.localizedDescription)
                    )
                }
            }
            let result = await withTaskCancellationHandler {
                await detached.value
            } onCancel: {
                detached.cancel()
            }
            guard !Task.isCancelled else { return }
            self?.loadingPaths.remove(key)
            self?.treeTasks[key] = nil
            switch result {
            case .success(let snapshot):
                self?.pages[key] = WorkspaceTreePage.make(from: snapshot)
            case .failure(let failure):
                self?.treeErrors[key] = failure.message
            }
        }
    }

    private func loadDetail(for change: GitStatusPresentation.Change) {
        gitTask?.cancel()
        detailTask?.cancel()
        clearDetail()
        detailTitle = change.originalPath.map { "\($0) → \(change.path)" } ?? change.path

        if change.kind == .untrackedDirectory {
            detailNote = String(localized: "Untracked directory. Expand it in Files to inspect its contents.")
            return
        }
        if change.kind == .untrackedFile || change.kind == .ignored {
            loadPreview(projectPath(for: change.path))
            return
        }
        if change.isDeleted { detailNote = String(localized: "Deleted") }

        guard let gitRunner else {
            detailNote = String(localized: "Secure Git helper is unavailable in this build.")
            return
        }
        let rootURL = selectedRepository ?? rootURL
        let policy = WorkspacePathPolicy(rootURL: rootURL)
        detailIsLoading = true
        gitTask = Task { [weak self] in
            do {
                var staged: String?
                var working: String?
                var diagnostics: [String] = []
                if change.hasStagedChanges {
                    let patch = try await gitRunner.run(
                        rootURL: rootURL, expectedWorkspace: policy, operation: .diffStaged
                    )
                    try Task.checkCancellation()
                    let selection = await Task.detached(priority: .userInitiated) {
                        GitPatchSections.section(for: change.path, originalPath: change.originalPath, in: patch)
                    }.value
                    staged = selection.section
                    if let diagnostic = selection.diagnostic { diagnostics.append(diagnostic) }
                }
                if change.hasWorkingChanges {
                    let patch = try await gitRunner.run(
                        rootURL: rootURL, expectedWorkspace: policy, operation: .diffWorking
                    )
                    try Task.checkCancellation()
                    let selection = await Task.detached(priority: .userInitiated) {
                        GitPatchSections.section(for: change.path, originalPath: change.originalPath, in: patch)
                    }.value
                    working = selection.section
                    if let diagnostic = selection.diagnostic { diagnostics.append(diagnostic) }
                }
                let parts = [staged.map { String(localized: "Staged") + "\n" + $0 },
                             working.map { String(localized: "Working Tree") + "\n" + $0 }].compactMap { $0 }
                if !parts.isEmpty {
                    let text = parts.joined(separator: "\n\n")
                    let document = await Task.detached(priority: .userInitiated) {
                        WorkspaceFileDocument.diff(path: change.path, text: text)
                    }.value
                    try Task.checkCancellation()
                    self?.detailDocument = document
                    self?.detailRevision = UUID()
                    if document.isTruncated { diagnostics.append(String(localized: "Preview is truncated.")) }
                }
                if !diagnostics.isEmpty {
                    self?.detailNote = diagnostics.joined(separator: "\n")
                }
                self?.detailIsLoading = false
                if staged == nil, working == nil, diagnostics.isEmpty, !change.isDeleted {
                    if let self { self.loadPreview(self.projectPath(for: change.path)) }
                }
            } catch is CancellationError {
                return
            } catch {
                guard !Task.isCancelled else { return }
                self?.detailNote = error.localizedDescription
                self?.detailIsLoading = false
            }
        }
    }

    private func loadPreview(_ path: String) {
        detailTask?.cancel()
        detailIsLoading = true
        let policy = policy
        detailTask = Task { [weak self] in
            let detached = Task.detached(priority: .userInitiated) {
                do {
                    return Result<WorkspaceFileDocument, InspectorFailure>.success(
                        try WorkspaceFileDocument.read(path: path, policy: policy)
                    )
                } catch {
                    return Result<WorkspaceFileDocument, InspectorFailure>.failure(
                        InspectorFailure(message: String(localized: "This file can’t be opened in this project."))
                    )
                }
            }
            let result = await withTaskCancellationHandler {
                await detached.value
            } onCancel: {
                detached.cancel()
            }
            guard !Task.isCancelled else { return }
            self?.detailIsLoading = false
            switch result {
            case .success(let preview):
                self?.detailTitle = preview.path
                self?.detailDocument = preview
                self?.detailRevision = UUID()
                if self?.section == .files { self?.revealFile(preview.path) }
                if preview.isTruncated {
                    self?.detailNote = String(localized: "Preview truncated at \(AgentToolbox.maxReadBytes.formatted()) bytes.")
                }
            case .failure(let failure):
                self?.detailNote = failure.message
            }
        }
    }

    private func revealFile(_ path: String) {
        let components = path.split(separator: "/")
        var parent = ""
        for component in components.dropLast() {
            parent = parent.isEmpty ? String(component) : parent + "/" + component
            setExpanded(true, path: parent)
        }
    }

    private func clearDetail() {
        detailTitle = nil
        detailNote = nil
        detailDocument = nil
        detailLine = nil
        detailIsLoading = false
    }

    private func resetGit() {
        gitStatus = nil
        gitError = nil
        gitIsLoading = false
        noRepository = false
    }

    private func cancelAll() {
        for task in treeTasks.values { task.cancel() }
        treeTasks.removeAll()
        loadingPaths.removeAll()
        gitTask?.cancel()
        detailTask?.cancel()
        fileSearchTask?.cancel()
        fileSearchIsLoading = false
    }
}

struct WorkspaceInspector: View {
    let rootURL: URL
    let threadKey: String
    let openRequest: WorkspaceFileOpenRequest?
    let thread: ChatThread?
    let selectedDocumentPath: String?
    let selectedDocumentLine: Int?
    var authorizeShell: (() async -> Bool)?
    var onSectionChange: ((WorkspaceInspectorSection) -> Void)?
    @State private var model: WorkspaceInspectorModel
    @State private var showsFullFile = false
    @State private var wrapsLines = true
    @State private var treeHeight: CGFloat = 240
    @State private var confirmsInitialization = false

    init(rootURL: URL, threadKey: String, openRequest: WorkspaceFileOpenRequest? = nil,
         initialSection: WorkspaceInspectorSection = .files, thread: ChatThread? = nil,
         openDocument: ((String, Int?) -> Void)? = nil,
         selectedDocumentPath: String? = nil, selectedDocumentLine: Int? = nil,
         onSectionChange: ((WorkspaceInspectorSection) -> Void)? = nil,
         authorizeShell: (() async -> Bool)? = nil) {
        self.rootURL = rootURL
        self.threadKey = threadKey
        self.openRequest = openRequest
        self.thread = thread
        self.selectedDocumentPath = selectedDocumentPath
        self.selectedDocumentLine = selectedDocumentLine
        self.authorizeShell = authorizeShell
        self.onSectionChange = onSectionChange
        let initial = WorkspaceInspectorModel(rootURL: rootURL, threadKey: threadKey)
        initial.section = initialSection
        initial.openDocument = openDocument
        _model = State(initialValue: initial)
    }

    var body: some View {
        GeometryReader { geometry in
            VStack(spacing: 0) {
                if let thread {
                    WorkspaceChatSummaryCard(thread: thread, rootURL: rootURL) { path in
                        model.selectTreeFile(path)
                    }
                    .id(thread.id)
                }
                VStack(alignment: .leading, spacing: LLMiniUI.Space.md) {
                    HStack(spacing: LLMiniUI.Space.md) {
                        Picker("Inspector section", selection: Binding(
                            get: { model.section },
                            set: { model.select($0) }
                        )) {
                            ForEach(WorkspaceInspectorSection.allCases) { section in
                                Text(section.title).tag(section)
                            }
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .accessibilityIdentifier("workspace.inspector.section")

                        if model.section != .terminal {
                            Button { model.refresh() } label: {
                                Image(systemName: "arrow.clockwise")
                                    .frame(width: 26, height: 28)
                            }
                            .buttonStyle(.plain)
                            .foregroundStyle(LLMiniUI.textSecondary)
                            .help("Refresh files and Git status")
                            .accessibilityLabel("Refresh files and Git status")
                        }
                    }

                    Text(inspectorSummary)
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.textTertiary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .help(rootURL.path)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 12)
                .padding(.top, 10)
                .padding(.bottom, 8)
                .background(LLMiniUI.surfaceSidebar)
                .contextMenu {
                    if model.section != .terminal {
                        Button("Refresh") { model.refresh() }
                    }
                }

                Group {
                    switch model.section {
                    case .files:
                        filesContent
                    case .git:
                        gitContent
                    case .terminal:
                        WorkspaceTerminalPanel(rootURL: rootURL, threadKey: threadKey, authorizeShell: authorizeShell)
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .background(LLMiniUI.surfaceSidebar)
            .frame(width: geometry.size.width, height: geometry.size.height, alignment: .topLeading)
            .clipped()
        }
        .task {
            model.configure(rootURL: rootURL, threadKey: threadKey)
            model.start()
            model.open(openRequest)
        }
        .onChange(of: model.section, initial: true) { _, section in onSectionChange?(section) }
        .onChange(of: rootURL.path) { _, _ in
            model.configure(rootURL: rootURL, threadKey: threadKey)
        }
        .onChange(of: threadKey) { _, _ in
            model.configure(rootURL: rootURL, threadKey: threadKey)
        }
        .onChange(of: selectedDocumentPath, initial: true) { _, path in
            if model.openDocument != nil { model.selectedFilePath = path }
        }
        .onChange(of: selectedDocumentLine) { _, line in model.selectedFileLine = line }
        .onChange(of: openRequest?.id) { _, _ in
            model.configure(rootURL: rootURL, threadKey: threadKey)
            model.open(openRequest)
        }
        .onDisappear { model.close() }
        .confirmationDialog("Initialize repository?", isPresented: $confirmsInitialization, titleVisibility: .visible) {
            Button("Initialize repository") { model.initializeRepository() }
            Button("Cancel", role: .cancel) {}
        } message: { Text("Create Git history in this project folder.") }
        .sheet(isPresented: $showsFullFile) {
            if let document = model.detailDocument {
                WorkspaceLargePreview(document: document, line: model.detailLine, wrapsLines: $wrapsLines) { showsFullFile = false }
                    .closesForQuitRequest { showsFullFile = false }
            }
        }
    }

    private var inspectorSummary: String {
        if model.section == .terminal { return rootURL.lastPathComponent }
        let count = model.pages[""]?.entries.count
        let suffix = count.map { " · " + String(localized: "\($0) items") }
            ?? " · " + String(localized: "Loading")
        return rootURL.lastPathComponent + suffix
    }

    private var filesContent: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("Project Files").font(LLMiniType.control).foregroundStyle(LLMiniUI.textSecondary)
                .padding(.horizontal, 16).padding(.top, 12).padding(.bottom, 4)
            fileSearchField
            Group {
                if model.detailDocument != nil || model.detailIsLoading || model.detailNote != nil {
                    WorkspaceFileSplit(treeHeight: $treeHeight) {
                        fileTree
                    } detail: {
                        fileDetailView
                    }
                } else {
                    fileTree
                }
            }
        }
    }

    private var fileSearchField: some View {
        HStack(spacing: 6) {
            Image(systemName: "magnifyingglass")
                .foregroundStyle(LLMiniUI.textSecondary)
                .accessibilityHidden(true)
            TextField("Filter, or ? to search in files", text: Binding(
                get: { model.fileSearchText }, set: { model.setFileSearchText($0) }
            ))
            .textFieldStyle(.plain)
            .onExitCommand { model.setFileSearchText("") }
            .accessibilityIdentifier("workspace.files.search")
            if !model.fileSearchText.isEmpty {
                Button { model.setFileSearchText("") } label: {
                    Image(systemName: "xmark.circle.fill")
                        .foregroundStyle(LLMiniUI.textSecondary)
                }
                .buttonStyle(.plain)
                .help("Clear search")
                .accessibilityLabel("Clear search")
            }
        }
        .font(LLMiniType.caption)
        .padding(.horizontal, 8)
        .frame(height: LLMiniUI.fieldHeight)
        .background(LLMiniUI.field, in: RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm))
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
    }

    private var fileTree: some View {
        ScrollView {
            Group {
                if model.fileSearchText.isEmpty {
                    WorkspaceTreeLevel(model: model, parentPath: nil)
                } else {
                    fileSearchResults
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
        }
    }

    private var fileSearchResults: some View {
        LazyVStack(alignment: .leading, spacing: 1) {
            if model.fileSearchIsLoading {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text("Searching files…")
                }
                .padding(.vertical, 6)
            } else if let error = model.fileSearchError {
                Text(error).padding(.vertical, 6)
            } else if model.fileSearchText.hasPrefix("?"),
                      model.fileSearchText.dropFirst().trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Text("Enter text after ? to search in files.").padding(.vertical, 6)
            } else {
                ForEach(model.fileSearchResults.names, id: \.relativePath) { entry in
                    Button { model.selectFileSearchEntry(entry) } label: {
                        WorkspaceEntryLabel(entry: entry, showsRelativePath: true)
                    }
                    .buttonStyle(.plain)
                    .background((model.selectedFilePath ?? model.detailDocument?.path) == entry.relativePath
                        ? LLMiniUI.selectedFill : .clear, in: RoundedRectangle(cornerRadius: 4))
                    .accessibilityAddTraits((model.selectedFilePath ?? model.detailDocument?.path) == entry.relativePath ? .isSelected : [])
                }
                ForEach(model.fileSearchResults.contents) { file in
                    WorkspaceContentSearchRows(model: model, file: file)
                }
                if model.fileSearchResults.names.isEmpty && model.fileSearchResults.contents.isEmpty
                    && !model.fileSearchResults.isIncomplete {
                    Text("No matches found").padding(.vertical, 6)
                }
                if model.fileSearchResults.isTruncated {
                    Text("More results not shown").padding(.vertical, 6)
                }
                if model.fileSearchResults.isIncomplete {
                    Text("Search incomplete. Some files or matches were skipped.")
                        .padding(.vertical, 6)
                }
            }
        }
        .font(LLMiniType.caption)
        .foregroundStyle(LLMiniUI.textSecondary)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var fileDetailView: some View {
        VStack(alignment: .leading, spacing: 0) {
            if let document = model.detailDocument {
                HStack {
                Text(document.path)
                    .font(LLMiniType.toolTarget)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                    .help(rootURL.appendingPathComponent(document.path).path)
                Spacer(minLength: 4)
                WorkspaceWrapToggle(wrapsLines: $wrapsLines)
                Button {
                    if model.section != .git, let open = model.openDocument { open(document.path, model.detailLine) }
                    else { showsFullFile = true }
                } label: { Image(systemName: "arrow.up.left.and.arrow.down.right") }
                    .buttonStyle(.plain).help("Open large preview")
                    .accessibilityLabel("Open large preview")
                    .accessibilityIdentifier("workspace.preview.expand")
                }.padding(LLMiniUI.Space.md)
                Divider()
                if document.text != nil {
                    WorkspaceFileViewer(document: document, revision: model.detailRevision, line: model.detailLine, wrapsLines: wrapsLines)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    Text("Binary or non-text file")
                        .font(LLMiniType.body)
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .padding(LLMiniUI.Space.md)
                }
            }
            if model.detailIsLoading {
                ProgressView().controlSize(.small).padding(LLMiniUI.Space.md)
            }
            if let note = model.detailNote {
                Text(note)
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.textSecondary)
                    .textSelection(.enabled)
                    .padding(LLMiniUI.Space.md)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(LLMiniUI.surfaceBase)
    }

    private var gitContent: some View {
        Group {
            if model.detailDocument != nil || model.detailTitle != nil || model.detailIsLoading {
                WorkspaceFileSplit(treeHeight: $treeHeight) {
                    gitOverview
                } detail: {
                    detailView
                }
            } else {
                gitOverview
            }
        }
    }

    private var gitOverview: some View {
        VStack(spacing: 0) {
            if model.gitIsLoading {
                ProgressView().controlSize(.small).padding()
            }
            if let error = model.gitError {
                ScrollView {
                    WorkspaceGitUnavailableView(error: error, retry: { model.refreshGit() })
                        .padding(LLMiniUI.Space.lg)
                }
            } else if model.noRepository {
                WorkspaceNoRepositoryView(initialize: { confirmsInitialization = true })
                    .padding(LLMiniUI.Space.lg)
            } else if let status = model.gitStatus {
                VStack(alignment: .leading, spacing: 4) {
                    if model.repositories.count > 1 {
                        Picker("Repository", selection: Binding(get: { model.selectedRepository ?? rootURL }, set: {
                            model.selectedRepository = $0; model.refreshGit()
                        })) {
                            ForEach(model.repositories, id: \.path) { repository in
                                Text(repository.lastPathComponent).tag(repository)
                            }
                        }
                    } else if let repository = model.selectedRepository, repository.path != rootURL.path {
                        Text(repository.lastPathComponent).font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                    }
                    Text(status.branch.displayName).font(LLMiniType.section)
                        .lineLimit(1).truncationMode(.middle)
                    HStack(spacing: 8) {
                        if let upstream = status.branch.upstream {
                            Text(upstream)
                        }
                        if let ahead = status.branch.ahead { Text("↑\(ahead)") }
                        if let behind = status.branch.behind { Text("↓\(behind)") }
                    }
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.textSecondary)
                    if status.hasUnparsedRecords {
                        Label(
                            "\(status.unparsedRecordCount) status record(s) could not be parsed.",
                            systemImage: "exclamationmark.triangle"
                        )
                        .font(LLMiniType.caption)
                        .foregroundStyle(LLMiniUI.warning)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 12)
                .padding(.vertical, 10)

                Divider()
                if status.isClean {
                    Label("No uncommitted changes", systemImage: "checkmark.circle")
                        .font(LLMiniType.body)
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(LLMiniUI.Space.lg)
                } else {
                    ScrollView {
                        LazyVStack(spacing: 2) {
                            ForEach(status.changes) { change in
                                Button { model.selectGitChange(change) } label: {
                                    GitChangeRow(change: change)
                                }
                                .buttonStyle(.plain)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                    }
                }
            } else if !model.gitIsLoading {
                Button("Check Git status") { model.refreshGit() }
                    .font(LLMiniType.body)
                    .padding(LLMiniUI.Space.lg)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }

    @ViewBuilder
    private var detailView: some View {
        VStack(alignment: .leading, spacing: 0) {
            if model.detailDocument != nil {
                Divider()
                fileDetailView
            } else if model.detailTitle != nil || model.detailIsLoading {
                Divider()
                VStack(alignment: .leading, spacing: 8) {
                    if let title = model.detailTitle {
                        Text(title).font(.system(size: 11, weight: .semibold)).textSelection(.enabled)
                    }
                    if model.detailIsLoading { ProgressView().controlSize(.small) }
                    if let note = model.detailNote {
                        Text(note).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary).textSelection(.enabled)
                    }

                }
                .padding(10)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }
}

private struct WorkspaceTreeLevel: View {
    @Bindable var model: WorkspaceInspectorModel
    let parentPath: String?

    private var key: String { parentPath ?? "" }

    var body: some View {
        LazyVStack(alignment: .leading, spacing: 1) {
            if model.loadingPaths.contains(key) {
                ProgressView().controlSize(.small).padding(6)
            } else if let error = model.treeErrors[key] {
                Text(error).font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary).padding(6)
            } else if let page = model.pages[key] {
                ForEach(page.entries, id: \.relativePath) { entry in
                    if entry.kind == .directory {
                        DisclosureGroup(isExpanded: Binding(
                            get: { model.expandedPaths.contains(entry.relativePath) },
                            set: { model.setExpanded($0, path: entry.relativePath) }
                        )) {
                            WorkspaceTreeLevel(model: model, parentPath: entry.relativePath)
                                .padding(.leading, 12)
                        } label: {
                            WorkspaceEntryLabel(entry: entry)
                        }
                    } else {
                        Button { model.selectTreeFile(entry.relativePath) } label: {
                            WorkspaceEntryLabel(entry: entry)
                        }
                        .buttonStyle(.plain)
                        .background((model.selectedFilePath ?? model.detailDocument?.path) == entry.relativePath
                            ? LLMiniUI.selectedFill : .clear, in: RoundedRectangle(cornerRadius: 4))
                        .accessibilityAddTraits((model.selectedFilePath ?? model.detailDocument?.path) == entry.relativePath ? .isSelected : [])
                    }
                }
                if page.isTruncated {
                    Text("Showing first \(WorkspaceTreePage.displayLimit) items.")
                        .font(LLMiniType.micro)
                        .foregroundStyle(LLMiniUI.textSecondary)
                        .padding(.leading, 20)
                        .padding(.vertical, 4)
                }
            }
        }
    }
}

/// Compact enough for the narrow inspector. The original diagnostic stays
/// selectable and available on demand; a failed read never presents clean state.
struct WorkspaceGitUnavailableView: View {
    let error: String
    let retry: () -> Void

    private var reason: String {
        if error.contains("filter") {
            return String(localized: "This repository selects external Git filters, which the inspector keeps disabled.")
        }
        if error.contains("attr.tree") {
            return String(localized: "This repository selects a separate Git attribute tree, which the inspector does not support.")
        }
        if error.contains(".gitattributes") || error.contains("attribute") {
            return String(localized: "Some Git attributes could not be checked safely. Open the details for the affected file.")
        }
        if error.contains("helper") {
            return String(localized: "The secure Git helper is unavailable in this build.")
        }
        let prefix = "Git repository is unavailable: "
        if error.hasPrefix(prefix) { return String(error.dropFirst(prefix.count)) }
        return String(localized: "Git could not read this project's status. Open the details for the reported cause.")
    }

    var body: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.lg) {
            Label("Git status unavailable", systemImage: "exclamationmark.circle")
                .font(LLMiniType.controlStrong)
                .foregroundStyle(LLMiniUI.textPrimary)
            Text(reason)
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.textSecondary)
                .fixedSize(horizontal: false, vertical: true)
            DisclosureGroup("Technical details") {
                Text(error)
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.textSecondary)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.top, LLMiniUI.Space.xs)
            }
            .font(LLMiniType.caption)
            Button("Retry", action: retry)
                .controlSize(.small)
                .accessibilityIdentifier("workspace.git.retry")
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct WorkspaceEntryLabel: View {
    let entry: WorkspaceEnumerationEntry
    var showsRelativePath = false

    var body: some View {
        HStack(spacing: 6) {
            if entry.kind == .file {
                WorkspaceFileIcon(path: entry.relativePath)
            } else {
                Image(systemName: "folder")
                    .foregroundStyle(LLMiniUI.textSecondary)
                    .frame(width: 16)
                    .accessibilityHidden(true)
            }
            Text(showsRelativePath ? entry.relativePath : URL(fileURLWithPath: entry.relativePath).lastPathComponent)
                .lineLimit(1)
                .truncationMode(showsRelativePath ? .middle : .tail)
            Spacer(minLength: 4)
        }
        .font(LLMiniType.body)
        .foregroundStyle(entry.kind == .directory
            ? LLMiniUI.textPrimary
            : LLMiniUI.textSecondary)
        .contentShape(Rectangle())
        .padding(.horizontal, 6)
        .frame(height: 32)
        .help(entry.relativePath)
    }
}

private struct WorkspaceContentSearchRows: View {
    @Bindable var model: WorkspaceInspectorModel
    let file: WorkspaceContentSearchFile

    var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            Button { model.selectTreeFile(file.path) } label: {
                HStack(spacing: 6) {
                    WorkspaceFileIcon(path: file.path)
                    Text(file.path)
                        .font(LLMiniType.body)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    Spacer(minLength: 4)
                }
                .frame(height: 28)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(file.path)
            ForEach(file.hits) { hit in
                Button { model.selectTreeFile(file.path, line: hit.line) } label: {
                    HStack(spacing: 6) {
                        Text(verbatim: String(hit.line))
                            .font(LLMiniType.micro.monospacedDigit())
                            .foregroundStyle(LLMiniUI.textTertiary)
                            .frame(minWidth: 28, alignment: .trailing)
                        Text(verbatim: hit.preview)
                            .font(LLMiniType.toolTarget)
                            .lineLimit(1)
                            .truncationMode(.tail)
                        Spacer(minLength: 0)
                    }
                    .frame(height: 28)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .background((model.selectedFilePath ?? model.detailDocument?.path) == file.path && (model.selectedFileLine ?? model.detailLine) == hit.line
                    ? LLMiniUI.selectedFill : .clear, in: RoundedRectangle(cornerRadius: 4))
                .accessibilityAddTraits((model.selectedFilePath ?? model.detailDocument?.path) == file.path && (model.selectedFileLine ?? model.detailLine) == hit.line ? .isSelected : [])
            }
        }
    }
}

private struct WorkspaceFileIcon: View {
    let path: String

    private var style: (symbol: String, color: Color) {
        let url = URL(fileURLWithPath: path)
        let name = url.lastPathComponent.lowercased()
        if WorkspaceInstructionRuntime.rankedPaths.contains(where: {
            URL(fileURLWithPath: $0).lastPathComponent.lowercased() == name
        }) {
            return ("sparkle", LLMiniUI.accent)
        }
        if name == ".gitignore" || name == ".gitattributes" { return ("point.3.connected.trianglepath.dotted", LLMiniUI.agent) }
        if name == "package.swift" { return ("shippingbox", LLMiniUI.agent) }
        if name == "license" || name.hasPrefix("license.") { return ("doc.plaintext", LLMiniUI.textSecondary) }
        switch url.pathExtension.lowercased() {
        case "md", "markdown": return ("doc.richtext", LLMiniUI.ok)
        case "swift": return ("swift", LLMiniUI.agent)
        case "py": return ("chevron.left.forwardslash.chevron.right", LLMiniUI.warn)
        case "js", "ts", "tsx", "jsx": return ("curlybraces", LLMiniUI.accent)
        case "json": return ("curlybraces", LLMiniUI.warn)
        case "yml", "yaml", "toml", "plist": return ("list.bullet.indent", LLMiniUI.danger)
        case "sh", "zsh": return ("terminal", LLMiniUI.ok)
        case "c", "h", "cpp", "hpp", "cc", "m", "mm": return ("chevron.left.forwardslash.chevron.right", LLMiniUI.accent)
        case "rs": return ("gearshape", LLMiniUI.agent)
        case "go": return ("chevron.left.forwardslash.chevron.right", LLMiniUI.accent)
        case "html", "htm", "css", "scss": return ("chevron.left.forwardslash.chevron.right", LLMiniUI.danger)
        case "png", "jpg", "jpeg", "gif", "webp", "heic", "tiff", "tif", "svg", "ico", "bmp": return ("photo", LLMiniUI.ok)
        case "pdf": return ("doc.fill", LLMiniUI.danger)
        case "txt", "text": return ("doc.plaintext", LLMiniUI.textSecondary)
        default: return ("doc", LLMiniUI.textSecondary)
        }
    }

    var body: some View {
        let style = style
        Image(systemName: style.symbol)
            .font(.system(size: 12))
            .foregroundStyle(style.color)
            .frame(width: 16)
            .accessibilityHidden(true)
    }
}

struct ChatSummaryTranscriptRequest {
    static let notification = Notification.Name("io.github.abgitdev.llmmini.chatSummaryTranscriptRequest")
    let threadID: UUID
    let childIdentifier: String
}

private struct WorkspaceChatSummary {
    struct Child: Identifiable {
        enum Status: CaseIterable {
            case done, running, failed, stopped

            var symbol: String {
                switch self {
                case .done: "checkmark.circle.fill"
                case .running: "circle.dotted"
                case .failed: "xmark.circle.fill"
                case .stopped: "stop.circle"
                }
            }

            var color: Color {
                switch self {
                case .done: LLMiniUI.success
                case .running: LLMiniUI.accent
                case .failed: LLMiniUI.danger
                case .stopped: LLMiniUI.textSecondary
                }
            }

            func summary(_ count: Int) -> String {
                switch self {
                case .done: String(localized: "\(count) done")
                case .running: String(localized: "\(count) running")
                case .failed: String(localized: "\(count) failed")
                case .stopped: String(localized: "\(count) stopped")
                }
            }
        }

        let id: UUID
        let label: String
        let status: Status
        let scrollIdentifier: String?
    }

    struct Source: Identifiable {
        enum Kind: String { case image, video, document, skill, instruction }
        let kind: Kind
        let path: String
        var id: String { kind.rawValue + ":" + path }
        var label: String { kind == .skill ? path : URL(fileURLWithPath: path).lastPathComponent }
    }

    var outputs: [String] = []
    var children: [Child] = []
    var sources: [Source] = []
    var isEmpty: Bool { outputs.isEmpty && children.isEmpty && sources.isEmpty }

    // Decode only source labels and the child's presentation identity, never
    // hydrate AgentState's tool history or workspace instruction bodies.
    struct RunSources: Decodable {
        struct Instructions: Decodable {
            struct Source: Decodable { let path: String }
            let sources: [Source]
        }
        let id: UUID
        let workspaceInstructionSnapshotStorage: Instructions?
        let unconfirmedAtFinishStorage: [String]?
    }

    struct CachedRun {
        let updatedAt: Date
        let sources: RunSources
    }

    @MainActor
    static func load(thread: ChatThread, cache: inout [UUID: CachedRun]) throws -> Self {
        guard !thread.isDeleted, let context = thread.modelContext else { return Self() }
        let threadID: UUID? = thread.id
        var result = Self()
        var seenSources = Set<String>()
        var lastWrites: [String: Date] = [:]
        var childCards: [String: String] = [:]

        func addSource(_ kind: Source.Kind, _ path: String) {
            guard !path.isEmpty else { return }
            let source = Source(kind: kind, path: path)
            if seenSources.insert(source.id).inserted { result.sources.append(source) }
        }

        var attachments = FetchDescriptor<StoredMessage>(predicate: #Predicate { row in
            row.thread?.id == threadID && row.role == "user"
        }, sortBy: [SortDescriptor(\.timestamp, order: .reverse)])
        attachments.propertiesToFetch = [\.imagePaths, \.videoPaths, \.docPaths]
        for row in try fetchRows(attachments, limit: 256, context: context) {
            for path in row.imagePaths { addSource(.image, path) }
            for path in row.videoPaths { addSource(.video, path) }
            for path in row.docPaths { addSource(.document, path) }
        }

        let toolNames: [String?] = ["read_skill", "delegate_task", "write_file", "edit_file"]
        var tools = FetchDescriptor<StoredMessage>(predicate: #Predicate { row in
            row.thread?.id == threadID && row.role == "tool"
                && toolNames.contains(row.toolName)
        }, sortBy: [SortDescriptor(\.timestamp, order: .reverse)])
        tools.propertiesToFetch = [\.toolName, \.toolSummary, \.toolRequestText, \.toolOutcomeKindStorage,
            \.toolChildRunIdentifier, \.toolRelativePath, \.timestamp]
        for row in try fetchRows(tools, limit: 512, context: context) {
            if row.toolName == "delegate_task", let identifier = row.toolChildRunIdentifier {
                if childCards[identifier] == nil { childCards[identifier] = row.toolSummary ?? "" }
            } else if row.toolOutcomeKind == .succeeded {
                if row.toolName == "read_skill" {
                    let arguments = row.toolRequestText.flatMap {
                        (try? JSONSerialization.jsonObject(with: Data($0.utf8))) as? [String: Any]
                    }
                    let name = arguments?["name"] as? String
                        ?? row.toolSummary.map { $0.hasPrefix("Skill ") ? String($0.dropFirst(6)) : $0 }
                    if let name { addSource(.skill, name) }
                } else if let path = row.toolRelativePath, lastWrites[path] == nil {
                    lastWrites[path] = row.timestamp
                }
            }
        }

        var checkpoints = FetchDescriptor<FileCheckpointRecord>(predicate: #Predicate { row in
            row.thread?.id == threadID
        }, sortBy: [SortDescriptor(\.createdAt, order: .reverse), SortDescriptor(\.relativePath)])
        checkpoints.propertiesToFetch = [\.relativePath, \.previousSHA256, \.resultingSHA256, \.restoredAt, \.createdAt]
        var latestPaths = Set<String>()
        var changedPaths = Set<String>()
        var outputDates: [String: Date] = [:]
        for row in try fetchRows(checkpoints, limit: 512, context: context) {
            if row.previousSHA256 != row.resultingSHA256 { changedPaths.insert(row.relativePath) }
            // Deduplicate before excluding deletions so an older creation can
            // never bring a subsequently deleted output back into the card.
            guard latestPaths.insert(row.relativePath).inserted,
                  row.resultingSHA256 != nil, row.restoredAt == nil else { continue }
            outputDates[row.relativePath] = max(row.createdAt, lastWrites[row.relativePath] ?? row.createdAt)
        }
        result.outputs = outputDates.keys.filter { changedPaths.contains($0) }.sorted {
            let left = outputDates[$0]!, right = outputDates[$1]!
            return left == right ? $0 < $1 : left > right
        }

        var runs = FetchDescriptor<AgentRunRecord>(predicate: #Predicate { row in
            row.thread?.id == threadID
        }, sortBy: [SortDescriptor(\.createdAt, order: .reverse), SortDescriptor(\.goal)])
        runs.propertiesToFetch = [\.id, \.parentRunIdentifier, \.kind, \.goal, \.statusStorage, \.createdAt, \.updatedAt]
        var retainedRuns = Set<UUID>()
        let runRows = try fetchRows(runs, limit: 128, context: context).sorted {
            $0.createdAt == $1.createdAt ? $0.goal < $1.goal : $0.createdAt < $1.createdAt
        }
        for row in runRows {
            retainedRuns.insert(row.id)
            let storedStatus = AgentRunStatus(rawValue: row.statusStorage) ?? .failed
            let cached = cache[row.id]
            let needsSources = cached == nil
                || (cached?.updatedAt != row.updatedAt
                    && ((cached?.sources.workspaceInstructionSnapshotStorage == nil && row.kind != "subagent")
                        || storedStatus == .completed))
            if needsSources, let data = row.runtimeStateData,
               let sources = try? JSONDecoder().decode(RunSources.self, from: data) {
                cache[row.id] = CachedRun(updatedAt: row.updatedAt, sources: sources)
            }
            let sources = cache[row.id]?.sources
            for source in sources?.workspaceInstructionSnapshotStorage?.sources ?? [] {
                addSource(.instruction, source.path)
            }
            guard row.parentRunIdentifier != nil else { continue }
            let identifier = sources?.id.uuidString.lowercased()
            let label = identifier.flatMap { childCards[$0] }.flatMap { $0.isEmpty ? nil : $0 } ?? row.goal
            let status: Child.Status
            switch storedStatus {
            case .completed:
                status = sources?.unconfirmedAtFinishStorage?.isEmpty == false ? .failed : .done
            case .failed, .incomplete: status = .failed
            case .cancelled, .pausedByUser, .interruptedByShutdown: status = .stopped
            default: status = .running
            }
            result.children.append(Child(id: row.id, label: label, status: status,
                scrollIdentifier: identifier.flatMap { childCards[$0] == nil ? nil : $0 }))
        }
        cache = cache.filter { retainedRuns.contains($0.key) }
        return result
    }

    @MainActor
    private static func fetchRows<T: PersistentModel>(
        _ descriptor: FetchDescriptor<T>, limit: Int, context: ModelContext
    ) throws -> [T] {
        var bounded = descriptor
        bounded.fetchLimit = limit
        bounded.includePendingChanges = true
        return try context.fetch(bounded).filter { !$0.isDeleted }
    }
}

private struct WorkspaceChatSummaryCard: View {
    let thread: ChatThread
    let rootURL: URL
    let openFile: (String) -> Void
    @AppStorage("workspaceChatSummaryCollapsed") private var collapsed = false
    @State private var summary = WorkspaceChatSummary()
    @State private var runCache: [UUID: WorkspaceChatSummary.CachedRun] = [:]
    @State private var refreshTask: Task<Void, Never>?
    @State private var showsOutputs = false
    @State private var showsSources = false

    var body: some View {
        Group {
            if !summary.isEmpty && !thread.isDeleted {
                VStack(alignment: .leading, spacing: 12) {
                    Button { collapsed.toggle() } label: {
                        HStack {
                            Text("Chat summary").font(LLMiniType.captionStrong)
                            Spacer(minLength: 4)
                            Image(systemName: collapsed ? "chevron.right" : "chevron.down")
                                .font(.system(size: 10, weight: .medium))
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityValue(collapsed ? String(localized: "Collapsed") : String(localized: "Expanded"))
                    if !collapsed {
                        if !summary.outputs.isEmpty { outputsBlock }
                        if !summary.children.isEmpty { childrenBlock }
                        if !summary.sources.isEmpty { sourcesBlock }
                    }
                }
                .foregroundStyle(LLMiniUI.textPrimary)
                .padding(10)
                .background(LLMiniUI.surfaceRaised, in: RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
                .overlay(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md).strokeBorder(LLMiniUI.divider))
                .padding(.horizontal, 12)
                .padding(.top, 10)
                .accessibilityIdentifier("workspace.chatSummary")
            }
        }
        .task(id: thread.id) { refreshImmediately() }
        .onChange(of: rootURL.path) { _, _ in refreshImmediately() }
        .onReceive(NotificationCenter.default.publisher(for: ModelContext.didSave)) { notification in
            if let context = notification.object as? ModelContext, context !== thread.modelContext { return }
            // The first save opens a fixed window. Later saves are included in
            // its trailing refresh without restarting the wait or starving it.
            guard refreshTask == nil else { return }
            refreshTask = Task { @MainActor in
                do { try await Task.sleep(for: .seconds(2)) }
                catch { return }
                guard !Task.isCancelled else { return }
                refresh()
                refreshTask = nil
            }
        }
        .onDisappear {
            refreshTask?.cancel()
            refreshTask = nil
            summary = WorkspaceChatSummary()
            runCache.removeAll()
        }
    }

    private func refreshImmediately() {
        refreshTask?.cancel()
        refreshTask = nil
        refresh()
    }

    private func refresh() {
        do { summary = try WorkspaceChatSummary.load(thread: thread, cache: &runCache) }
        catch { summary = WorkspaceChatSummary() }
    }

    private var outputsBlock: some View {
        VStack(alignment: .leading, spacing: 3) {
            blockHeader("Outputs")
            ForEach(Array(summary.outputs.prefix(5)), id: \.self) { outputRow($0) }
            if summary.outputs.count > 5 {
                Button("View all") { showsOutputs = true }
                    .buttonStyle(.plain).foregroundStyle(LLMiniUI.accent)
                    .popover(isPresented: $showsOutputs) {
                        summaryList("Outputs") {
                            ForEach(summary.outputs, id: \.self) { outputRow($0) }
                        }
                    }
            }
        }
        .font(LLMiniType.caption)
    }

    private var childrenBlock: some View {
        VStack(alignment: .leading, spacing: 5) {
            blockHeader("Subagents")
            ScrollView(.horizontal) {
                HStack(spacing: 4) {
                    ForEach(summary.children) { child in
                        if let identifier = child.scrollIdentifier {
                            Button {
                                guard !thread.isDeleted else { return }
                                NotificationCenter.default.post(name: ChatSummaryTranscriptRequest.notification,
                                    object: ChatSummaryTranscriptRequest(threadID: thread.id, childIdentifier: identifier))
                            } label: { childGlyph(child) }
                            .buttonStyle(.plain)
                        } else {
                            childGlyph(child)
                        }
                    }
                }
            }
            .scrollIndicators(.hidden)
            .frame(height: 20)
            Text(verbatim: WorkspaceChatSummary.Child.Status.allCases.compactMap { status in
                let count = summary.children.filter { $0.status == status }.count
                return count == 0 ? nil : status.summary(count)
            }.joined(separator: " · "))
            .font(LLMiniType.caption)
            .foregroundStyle(LLMiniUI.textSecondary)
            .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var sourcesBlock: some View {
        VStack(alignment: .leading, spacing: 3) {
            blockHeader("Sources")
            ForEach(Array(summary.sources.prefix(3))) { sourceRow($0) }
            if summary.sources.count > 3 {
                Button("View all") { showsSources = true }
                    .buttonStyle(.plain).foregroundStyle(LLMiniUI.accent)
                    .popover(isPresented: $showsSources) {
                        summaryList("Sources") {
                            ForEach(summary.sources) { sourceRow($0) }
                        }
                    }
            }
        }
        .font(LLMiniType.caption)
    }

    private func blockHeader(_ title: LocalizedStringKey) -> some View {
        Text(title).font(LLMiniType.captionStrong).foregroundStyle(LLMiniUI.textSecondary)
    }

    private func outputRow(_ path: String) -> some View {
        Button {
            guard !thread.isDeleted else { return }
            showsOutputs = false
            openFile(path)
        } label: {
            HStack(spacing: 6) {
                WorkspaceFileIcon(path: path)
                Text(verbatim: path).lineLimit(1).truncationMode(.middle)
                Spacer(minLength: 0)
            }
            .frame(minHeight: 22)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(path)
    }

    private func childGlyph(_ child: WorkspaceChatSummary.Child) -> some View {
        Image(systemName: child.status.symbol)
            .font(.system(size: 14))
            .foregroundStyle(child.status.color)
            .frame(width: 20, height: 20)
            .help(child.label)
            .accessibilityLabel(Text(verbatim: child.label))
            .accessibilityValue(child.status.summary(1))
    }

    @ViewBuilder
    private func sourceRow(_ source: WorkspaceChatSummary.Source) -> some View {
        if source.kind == .instruction {
            Button {
                guard !thread.isDeleted else { return }
                showsSources = false
                openFile(source.path)
            } label: { sourceLabel(source) }
            .buttonStyle(.plain)
        } else if source.kind != .skill,
                  let url = try? WorkspacePathPolicy(rootURL: rootURL).existingFileURL(for: source.path) {
            // Message attachments currently have no full-file preview. The
            // existing workspace policy also rejects escaped symlinks here.
            Button {
                guard !thread.isDeleted,
                      let currentURL = try? WorkspacePathPolicy(rootURL: rootURL).existingFileURL(for: source.path),
                      currentURL == url else { return }
                showsSources = false
                NSWorkspace.shared.activateFileViewerSelecting([currentURL])
            } label: { sourceLabel(source) }
            .buttonStyle(.plain)
        } else {
            sourceLabel(source)
        }
    }

    private func sourceLabel(_ source: WorkspaceChatSummary.Source) -> some View {
        HStack(spacing: 6) {
            Group {
                switch source.kind {
                case .image: Image(systemName: "photo")
                case .video: Image(systemName: "video")
                case .skill: Image(systemName: "sparkles")
                case .instruction, .document: WorkspaceFileIcon(path: source.path)
                }
            }
            .foregroundStyle(LLMiniUI.textSecondary)
            .frame(width: 16)
            .accessibilityHidden(true)
            Text(verbatim: source.label).lineLimit(1).truncationMode(.middle)
            Spacer(minLength: 0)
        }
        .frame(minHeight: 22)
        .contentShape(Rectangle())
        .help(source.path)
    }

    private func summaryList<Rows: View>(_ title: LocalizedStringKey, @ViewBuilder rows: () -> Rows) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            blockHeader(title)
            ScrollView { LazyVStack(alignment: .leading, spacing: 3, content: rows) }
        }
        .font(LLMiniType.caption)
        .padding(12)
        .frame(width: 300, height: 280)
    }
}

private struct GitChangeRow: View {
    let change: GitStatusPresentation.Change

    var body: some View {
        HStack(spacing: 7) {
            Image(systemName: icon)
                .foregroundStyle(LLMiniUI.textSecondary)
                .frame(width: 16)
            VStack(alignment: .leading, spacing: 1) {
                Text(change.path).lineLimit(1).truncationMode(.middle)
                if let original = change.originalPath {
                    Text(original).font(LLMiniType.micro).foregroundStyle(LLMiniUI.textTertiary).lineLimit(1)
                }
            }
            Spacer(minLength: 4)
            if change.kind == .untrackedFile || change.kind == .untrackedDirectory {
                statusBadge(String(localized: "New file"), color: LLMiniUI.warn)
            } else if change.kind == .unmerged {
                statusBadge(String(localized: "Conflict"), color: LLMiniUI.warn)
            } else {
                if change.hasStagedChanges { statusBadge(String(localized: "Staged"), color: LLMiniUI.accent) }
                if change.hasWorkingChanges {
                    statusBadge(change.isDeleted ? String(localized: "Deleted") : String(localized: "Changed"), color: LLMiniUI.warn)
                }
            }
        }
        .font(LLMiniType.body)
        .padding(.horizontal, 6)
        .padding(.vertical, 5)
        .contentShape(Rectangle())
    }

    private var icon: String {
        switch change.kind {
        case .renamed: return "arrow.right"
        case .untrackedDirectory: return "folder.badge.questionmark"
        case .untrackedFile: return "doc.badge.plus"
        case .unmerged: return "exclamationmark.triangle"
        case .ignored: return "eye.slash"
        case .ordinary: return change.isDeleted ? "trash" : "doc.text"
        }
    }

    private func statusBadge(_ text: String, color: Color) -> some View {
        Text(text)
            .font(.system(size: 10, weight: .semibold, design: .monospaced))
            .padding(.horizontal, 4)
            .frame(height: 18)
            .background(
                RoundedRectangle(cornerRadius: LLMiniUI.Radius.xs)
                    .fill(color.opacity(0.13))
            )
            .foregroundStyle(color)
            .fixedSize(horizontal: true, vertical: false)
    }
}

struct WorkspaceNoRepositoryView: View {
    let initialize: () -> Void
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("No repository").font(LLMiniType.bodyStrong)
            Button("Initialize repository", action: initialize)
                .accessibilityIdentifier("workspace.git.initialize")
        }.frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// Each pane receives an explicit, clipped viewport. TextKit's document size
/// must never become a minimum size for the inspector's vertical stack.
struct WorkspaceFileSplit<Tree: View, Detail: View>: View {
    @Binding var treeHeight: CGFloat
    @ViewBuilder var tree: () -> Tree
    @ViewBuilder var detail: () -> Detail
    @State private var dragStart: CGFloat?

    var body: some View {
        GeometryReader { geometry in
            let height = max(0, geometry.size.height)
            let divider = min(5, height)
            let available = height - divider
            let minimumTree = min(80, available * 0.4)
            let minimumDetail = min(200, available * 0.6)
            let actualTree = min(max(minimumTree, treeHeight), available - minimumDetail)
            VStack(spacing: 0) {
                tree()
                    .frame(width: geometry.size.width, height: actualTree, alignment: .topLeading)
                    .clipped()
                Rectangle()
                    .fill(LLMiniUI.inkMuted.opacity(0.25))
                    .frame(height: divider)
                    .contentShape(Rectangle())
                    .onHover { inside in
                        if inside { NSCursor.resizeUpDown.push() } else { NSCursor.pop() }
                    }
                    .gesture(DragGesture(minimumDistance: 0, coordinateSpace: .global).onChanged { value in
                        if dragStart == nil { dragStart = actualTree }
                        treeHeight = min(max(minimumTree, (dragStart ?? actualTree) + value.translation.height),
                                         available - minimumDetail)
                    }.onEnded { _ in dragStart = nil })
                    .accessibilityLabel("Resize file tree")
                detail()
                    .frame(width: geometry.size.width, height: available - actualTree, alignment: .topLeading)
                    .clipped()
            }
            .frame(width: geometry.size.width, height: height, alignment: .top)
            .clipped()
        }
    }
}
