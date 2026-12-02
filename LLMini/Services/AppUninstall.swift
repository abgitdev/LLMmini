import AppKit
import Darwin
import Foundation
import Security

/// Where LLMmini lives on this Mac. Tests pass a temporary home, temp and
/// cache folder, so a scan never sees the real ones.
struct UninstallEnvironment: Sendable {
    var home: String
    var temporary: String
    var cache: String
    var bundlePath: String
    var bundleIdentifier: String
    /// The folders the model library reads, and the packages it lists in them.
    var modelRoots: [String] = []
    var modelPackages: [String] = []
    /// Projects known from the chat store.
    var projectRoots: [String] = []
    var runningBundleIDs: @Sendable () -> Set<String> = { [] }

    static func live(modelRoots: [String], modelPackages: [String], projectRoots: [String]) -> UninstallEnvironment {
        let own = getpid()
        return UninstallEnvironment(
            home: canonical(NSHomeDirectory()),
            temporary: canonical(UninstallPlan.userDirectory(_CS_DARWIN_USER_TEMP_DIR)),
            cache: canonical(UninstallPlan.userDirectory(_CS_DARWIN_USER_CACHE_DIR)),
            bundlePath: canonical(Bundle.main.bundleURL.path),
            bundleIdentifier: Bundle.main.bundleIdentifier ?? UninstallPlan.bundleFamily,
            modelRoots: modelRoots.map { canonical(($0 as NSString).expandingTildeInPath) },
            modelPackages: modelPackages.map(canonical),
            projectRoots: projectRoots.map(canonical),
            runningBundleIDs: {
                Set(NSWorkspace.shared.runningApplications.filter { $0.processIdentifier != own }.compactMap(\.bundleIdentifier))
            })
    }

    static func canonical(_ path: String) -> String { UninstallPlan.canonical(path) }

    var library: String { home + "/Library" }
    var applicationSupport: String { library + "/Application Support" }
    var support: String { applicationSupport + "/" + bundleIdentifier }
}

/// Every place LLMmini leaves something, as one table. A new storage location
/// in the sources that is not named here fails `scripts/test-uninstall-inventory.py`.
enum UninstallLocations {
    /// Inside `Application Support/<bundle id>`: name → group and kind.
    static let support: [(name: String, group: UninstallGroup, kind: UninstallKind)] = [
        ("Chats.store", .chats, .trash), ("Knowledge", .chats, .trash), ("ChatImages", .chats, .trash),
        ("Attachments", .chats, .trash), ("Personas", .chats, .trash), ("ModelProfiles", .chats, .trash),
        ("PromptCache", .chats, .delete),
        ("Skills", .skills, .trash), ("SkillLibraryLocation", .skills, .trash),
        ("Diagnostics", .diagnostics, .delete), ("LifecycleJournal", .diagnostics, .delete),
        ("terminal-processes.json", .diagnostics, .delete),
        ("engines", .engine, .trash),
    ]
    /// Folders in the user's temporary folder, removed whole.
    static let temporaryFolders = ["LLMmini-shell", "LLMmini-scratch", "LLMmini-command-logs", "LLMini-MCP-working", "LLMini-MCP-test"]
    /// Name prefixes of single items in the temporary folder.
    static let temporaryPrefixes = ["llmmini-launch-", "llmmini-verify-", "LLMini-MCP-executable-", "LLMini-runtime-model-", "LLMmini-uninstall-"]
    /// Crash and resource reports macOS writes for the app and its helpers.
    static let reportPrefixes = ["LLMmini-", "LLMmini_", "LLMiniGitSandboxHelper-", "LLMiniGitSandboxHelper_", "LLMiniUpdateHelper-", "LLMiniUpdateHelper_"]
    /// The app-level MCP folder every build shares, and the keychain service of its secrets.
    static let sharedFolder = "LLMmini"
    static let mcpFiles = ["servers.json", "servers.json.lock"]
    static let legacyFolders = ["LifecycleJournal", "ModelProfiles"]
    /// LLMmini's own items in a project.
    static let projectFolders = [WorkspaceGitExclude.buildDirectory, WorkspaceGitExclude.commandLogDirectory]
    static let projectFilePrefixes = [".llmini-write-", ".llmini-rejected-"]
    static let updateStagePrefix = ".LLMmini-update-"
    static let planFolderPrefix = "LLMmini-uninstall-"
    /// Model folders other apps fill, shown with a mark.
    static let sharedModelFolders: [(fragment: String, owner: String)] = [
        ("/.lmstudio/", "LM Studio"), ("/.cache/huggingface/", "Hugging Face"), ("/.ollama/", "Ollama"),
    ]

    static func family(_ name: String) -> Bool {
        name == UninstallPlan.bundleFamily || name.hasPrefix(UninstallPlan.bundleFamily + ".")
    }
}

enum UninstallStatus: Equatable, Sendable {
    case present, absent, notConnected, openNow
}

struct UninstallModelFolder: Equatable, Sendable, Identifiable {
    var id: String { path }
    let path: String
    let bytes: Int64
    let status: UninstallStatus
    /// The other app that also uses this folder, if any.
    let sharedWith: String?
}

/// What a scan found: sizes per group, and the items behind them.
struct UninstallScan: Equatable, Sendable {
    var environment: Snapshot
    var items: [UninstallItem] = []
    var excludeEdits: [UninstallExcludeEdit] = []
    var modelFolders: [UninstallModelFolder] = []
    var projectCount = 0
    /// Other builds that are open now, and other builds whose data was found.
    var otherBuildsOpen: [String] = []
    var otherBuildIDs: [String] = []
    /// A developer build found the release build's data, which always stays.
    var releaseDataRemains = false
    /// Projects whose disk is not connected: their build files stay.
    var projectsNotConnected: [String] = []
    var skillsNotConnected: String?
    /// Skills folders the person chose. They stay, and the sheet names them.
    var skillsFolders: [String] = []
    /// The app's folder cannot be a removal root (a volume root, the home folder).
    var appStays: String?
    /// Places left as they are because their folder cannot be a removal root
    /// (a disk or the home folder itself, a folder reached through a link).
    var stays: [String] = []
    var preferenceDomains: [String] = []
    var otherPreferenceDomains: [String] = []
    var registrations: [String] = []
    /// Another process of this same build is open: nothing may be removed.
    var sameBuildOpen = false

    struct Snapshot: Equatable, Sendable {
        var home, temporary, cache, bundlePath, bundleIdentifier: String
    }

    func bytes(_ group: UninstallGroup) -> Int64 {
        items.filter { $0.group == group }.reduce(0) { $0 + $1.bytes }
    }
    func has(_ group: UninstallGroup) -> Bool { items.contains { $0.group == group } }

    /// The groups the sheet lists every time, then the optional ones.
    static let listed: [UninstallGroup] = [.chats, .skills, .settings, .mcp, .engine, .diagnostics, .app]

    /// The MCP servers and secrets every build shares go only when no other
    /// build is open and no other build's data stays behind.
    func sharedRemovable(otherBuilds: Bool) -> Bool {
        otherBuildsOpen.isEmpty && !releaseDataRemains && (otherBuildIDs.isEmpty || otherBuilds)
    }

    /// What one group would remove with these choices.
    /// A folder that holds a model the person keeps stays, with the model.
    func holdsKeptModels(_ item: UninstallItem, models: Bool) -> Bool {
        !models && item.group != .models && items.contains { $0.group == .models && $0.path.hasPrefix(item.path + "/") }
    }

    func removedBytes(_ group: UninstallGroup, otherBuilds: Bool = true, models: Bool = false) -> Int64 {
        let shared = sharedRemovable(otherBuilds: otherBuilds)
        return items.filter { $0.group == group && (group != .mcp || shared) && !holdsKeptModels($0, models: models)
            && (otherBuildsOpen.isEmpty || $0.root != environment.temporary)
            && !($0.bundleIdentifier.map { otherBuildsOpen.contains($0) } ?? false) }.reduce(0) { $0 + $1.bytes }
    }

    func total(models: Bool, projects: Bool, otherBuilds: Bool = true) -> Int64 {
        Self.listed.reduce(0) { $0 + removedBytes($1, otherBuilds: otherBuilds, models: models) } + (models ? bytes(.models) : 0)
            + (projects ? bytes(.projectBuildFiles) : 0) + (otherBuilds ? removedBytes(.otherBuilds, models: models) : 0)
    }

    func plan(models: Bool, projects: Bool, otherBuilds: Bool = true, app: UninstallProcess?, reaper: UninstallProcess?) -> UninstallPlan {
        let shared = sharedRemovable(otherBuilds: otherBuilds)
        let chosen = items.filter {
            ($0.group != .models || models) && ($0.group != .projectBuildFiles || projects)
                && ($0.group != .otherBuilds || otherBuilds) && ($0.group != .mcp || shared)
                // An open build still uses the temporary folders every build shares.
                && (otherBuildsOpen.isEmpty || $0.root != environment.temporary)
                && !holdsKeptModels($0, models: models)
        }
        let support = environment.home + "/Library/Application Support/" + environment.bundleIdentifier
        var external = Set(chosen.filter { $0.listed || ($0.group == .skills && $0.root != support) }.map(\.root))
        if projects { external.formUnion(excludeEdits.map(\.root)); external.formUnion(chosen.filter { $0.group == .projectBuildFiles }.map(\.root)) }
        var notConnected: [UninstallKeptItem] = []
        if models {
            notConnected += modelFolders.filter { $0.status == .notConnected }.map { .init(path: $0.path, group: .models, reason: .notConnected) }
        }
        if let skillsNotConnected { notConnected.append(.init(path: skillsNotConnected, group: .skills, reason: .notConnected)) }
        if let appStays { notConnected.append(.init(path: appStays, group: .app, reason: .couldNotMove)) }
        if let bundle = stays.first(where: { $0 == environment.bundlePath }), appStays == nil {
            notConnected.append(.init(path: bundle, group: .app, reason: .couldNotMove))
        }
        return UninstallPlan(home: environment.home, temporary: environment.temporary, cache: environment.cache,
            bundleIdentifier: environment.bundleIdentifier, bundlePath: environment.bundlePath,
            externalRoots: external.sorted(), items: chosen, excludeEdits: projects ? excludeEdits : [],
            preferenceDomains: preferenceDomains + (otherBuilds ? otherPreferenceDomains : []), registrations: registrations,
            notConnected: notConnected, app: app, reaper: reaper, removesSharedSecrets: shared)
    }
}

/// Reads the disk only: lists, stats and sizes. Runs off the main thread.
struct UninstallScanner: Sendable {
    let environment: UninstallEnvironment

    func scan() -> UninstallScan {
        let e = environment
        var scan = UninstallScan(environment: .init(home: e.home, temporary: e.temporary, cache: e.cache,
            bundlePath: e.bundlePath, bundleIdentifier: e.bundleIdentifier))
        let running = UninstallRemover.running(e.runningBundleIDs())
        // Another copy of this very build would lose the data it is using.
        scan.sameBuildOpen = running.contains(e.bundleIdentifier)
        func add(_ path: String, root: String, _ group: UninstallGroup, _ kind: UninstallKind,
                 listed: Bool = false, bundle: String? = nil) {
            guard let identity = UninstallFileIdentity.read(path) else { return }
            scan.items.append(UninstallItem(path: path, root: root, kind: kind, group: group, identity: identity,
                bytes: identity.isLink ? 0 : Self.size(path), listed: listed, bundleIdentifier: bundle))
        }

        // This build's own folder: its children first, then the folder itself.
        let support = e.support
        for name in Self.children(support) {
            let match = UninstallLocations.support.first { name == $0.name || name.hasPrefix($0.name + "-") || name.hasPrefix($0.name + ".") }
            add(support + "/" + name, root: support, match?.group ?? .chats, match?.kind ?? .trash)
        }
        scanSkillLibrary(&scan, support: support)
        add(support, root: e.applicationSupport, .chats, .trash)

        // Caches, URL and window state, crash reports.
        let lib = e.library
        add(e.cache + "/" + e.bundleIdentifier, root: e.cache, .diagnostics, .delete)
        for folder in ["Caches", "HTTPStorages", "WebKit"] {
            add(lib + "/" + folder + "/" + e.bundleIdentifier, root: lib + "/" + folder, .diagnostics, .delete)
        }
        add(lib + "/Cookies/" + e.bundleIdentifier + ".binarycookies", root: lib + "/Cookies", .diagnostics, .delete)
        add(lib + "/Saved Application State/" + e.bundleIdentifier + ".savedState", root: lib + "/Saved Application State", .diagnostics, .delete)
        add(e.temporary + "/" + e.bundleIdentifier + ".savedState", root: e.temporary, .diagnostics, .delete)
        // What this build's helpers left, such as the notice of an earlier uninstall.
        for helper in UninstallPlan.helperSuffixes.map({ e.bundleIdentifier + $0 }) {
            add(e.cache + "/" + helper, root: e.cache, .diagnostics, .delete)
            for folder in ["Caches", "HTTPStorages", "WebKit"] {
                add(lib + "/" + folder + "/" + helper, root: lib + "/" + folder, .diagnostics, .delete)
            }
            add(lib + "/Saved Application State/" + helper + ".savedState", root: lib + "/Saved Application State", .diagnostics, .delete)
            add(lib + "/Preferences/" + helper + ".plist", root: lib + "/Preferences", .diagnostics, .delete)
        }
        let reports = lib + "/Logs/DiagnosticReports"
        for root in [reports, reports + "/Retired"] {
            for name in Self.children(root) where UninstallLocations.reportPrefixes.contains(where: name.hasPrefix) {
                add(root + "/" + name, root: root, .diagnostics, .trash)
            }
        }
        for name in Self.children(e.temporary) {
            if UninstallLocations.temporaryFolders.contains(name) || UninstallLocations.temporaryPrefixes.contains(where: name.hasPrefix) {
                // MCP servers may have written the person's files there: Trash, not delete.
                add(e.temporary + "/" + name, root: e.temporary, .diagnostics, name == "LLMini-MCP-working" ? .trash : .delete)
            }
        }

        // Settings.
        let preferences = lib + "/Preferences"
        add(preferences + "/" + e.bundleIdentifier + ".plist", root: preferences, .settings, .delete)
        for name in Self.children(preferences + "/ByHost") where UninstallPlan.isByHostFile(name, of: e.bundleIdentifier) {
            add(preferences + "/ByHost/" + name, root: preferences + "/ByHost", .settings, .delete)
        }
        scan.preferenceDomains = [e.bundleIdentifier]

        // MCP servers every build shares.
        let shared = e.applicationSupport + "/" + UninstallLocations.sharedFolder
        for name in UninstallLocations.mcpFiles { add(shared + "/MCP/" + name, root: shared + "/MCP", .mcp, .trash) }

        // Other builds and older versions.
        scanOtherBuilds(&scan, running: running, shared: shared)
        add(shared + "/MCP", root: shared, .mcp, .removeIfEmpty)
        add(shared, root: e.applicationSupport, .mcp, .removeIfEmpty)

        // The app, and the previous version kept beside it after an update.
        let parent = (e.bundlePath as NSString).deletingLastPathComponent
        for name in Self.children(parent) where name.hasPrefix(UninstallLocations.updateStagePrefix) {
            let path = parent + "/" + name
            guard UUID(uuidString: String(name.dropFirst(UninstallLocations.updateStagePrefix.count))) != nil,
                  Self.stageBelongs(path, to: e.bundleIdentifier) else { continue }
            add(path, root: parent, .app, .trash)
            let copy = path + "/" + (e.bundlePath as NSString).lastPathComponent
            if scan.items.last?.path == path, UninstallFileIdentity.read(copy) != nil { scan.registrations.append(copy) }
        }
        if Self.safeRoot(parent, home: e.home) {
            add(e.bundlePath, root: parent, .app, .trash)
            if scan.items.last?.path == e.bundlePath { scan.registrations.append(e.bundlePath) }
        } else {
            scan.appStays = e.bundlePath
        }

        scanModels(&scan)
        scanProjects(&scan)
        // Every planned item passes the remover's root rule, or it is not planned at all.
        let safe = Dictionary(uniqueKeysWithValues: Set(scan.items.map(\.root)).map { ($0, Self.safeRoot($0, home: e.home)) })
        for item in scan.items where safe[item.root] != true && !scan.stays.contains(item.path) { scan.stays.append(item.path) }
        scan.items.removeAll { safe[$0.root] != true }
        Self.countOnce(&scan.items)
        let apps = scan.items.filter { $0.group == .app }.map(\.path)
        scan.registrations.removeAll { path in !apps.contains { path == $0 || path.hasPrefix($0 + "/") } }
        return scan
    }

    /// A skills folder the person chose stays, with everything in it, except
    /// the staging folders the app itself names with a UUID. Only the default
    /// library inside the app's own folder is removed (with the support folder).
    private func scanSkillLibrary(_ scan: inout UninstallScan, support: String) {
        struct Selection: Decodable { let current: String; let previous: String }
        let control = support + "/SkillLibraryLocation"
        var chosen: [String] = []
        if let data = FileManager.default.contents(atPath: control + "/selection.json"),
           let selection = try? JSONDecoder().decode(Selection.self, from: data) {
            chosen = [selection.current, selection.previous]
        }
        for (index, raw) in chosen.enumerated() where raw.hasPrefix("/") {
            let folder = UninstallEnvironment.canonical(raw)
            guard !folder.hasPrefix(support + "/"), !scan.skillsFolders.contains(folder) else { continue }
            guard Self.isDirectory(folder) else {
                if index == 0, !Self.volumeConnected(folder) { scan.skillsNotConnected = raw }
                continue
            }
            scan.skillsFolders.append(folder)
            for name in Self.children(folder) where UninstallRemover.isSkillRecoveryName(name) {
                appendListed(&scan, path: folder + "/" + name, root: folder, group: .skills, listed: false)
            }
        }
        if let data = FileManager.default.contents(atPath: control + "/preserved.json"),
           let preserved = try? JSONDecoder().decode([String].self, from: data) {
            for raw in preserved.prefix(128) where raw.hasPrefix("/") {
                let path = UninstallEnvironment.canonical(raw)
                let name = (path as NSString).lastPathComponent
                guard !path.hasPrefix(support + "/"), UninstallRemover.isSkillRecoveryName(name) else { continue }
                appendListed(&scan, path: path, root: (path as NSString).deletingLastPathComponent, group: .skills, listed: false)
            }
        }
        // The library's records go after the library they describe.
        if let index = scan.items.firstIndex(where: { $0.path == control }) {
            scan.items.append(scan.items.remove(at: index))
        }
    }

    private func appendListed(_ scan: inout UninstallScan, path: String, root: String, group: UninstallGroup, listed: Bool = true) {
        guard let identity = UninstallFileIdentity.read(path), !scan.items.contains(where: { $0.path == path }) else { return }
        scan.items.append(UninstallItem(path: path, root: root, kind: .trash, group: group, identity: identity,
            bytes: identity.isLink ? 0 : Self.size(path), listed: listed))
    }

    private func scanOtherBuilds(_ scan: inout UninstallScan, running: Set<String>, shared: String) {
        let e = environment, lib = e.library
        var seen: Set<String> = [], domains: Set<String> = []
        let isRelease = e.bundleIdentifier == UninstallPlan.bundleFamily
        func other(_ root: String, _ name: String, id: String, kind: UninstallKind) {
            // A helper's data belongs to the build it ships in.
            let base = UninstallPlan.baseIdentifier(id)
            guard base != e.bundleIdentifier, UninstallLocations.family(base), !id.hasSuffix(".mcp.environment") else { return }
            // A developer or test build never offers to remove the release build's data;
            // the release helpers' leftovers alone do not hold back the shared MCP files.
            guard isRelease || base != UninstallPlan.bundleFamily else {
                if id == base, UninstallFileIdentity.read(root + "/" + name) != nil { scan.releaseDataRemains = true }
                return
            }
            let path = root + "/" + name
            guard let identity = UninstallFileIdentity.read(path) else { return }
            seen.insert(base)
            domains.insert(id)
            scan.items.append(UninstallItem(path: path, root: root, kind: kind, group: .otherBuilds, identity: identity,
                bytes: identity.isLink ? 0 : Self.size(path), bundleIdentifier: base))
        }
        for name in Self.children(e.applicationSupport) { other(e.applicationSupport, name, id: name, kind: .trash) }
        for name in Self.children(lib + "/Preferences") where name.hasSuffix(".plist") {
            other(lib + "/Preferences", name, id: String(name.dropLast(6)), kind: .delete)
        }
        for folder in ["Caches", "HTTPStorages", "WebKit", "Containers"] {
            for name in Self.children(lib + "/" + folder) {
                other(lib + "/" + folder, name, id: name, kind: folder == "Containers" ? .trash : .delete)
            }
        }
        for name in Self.children(lib + "/Saved Application State") where name.hasSuffix(".savedState") {
            other(lib + "/Saved Application State", name, id: String(name.dropLast(11)), kind: .delete)
        }
        for name in Self.children(lib + "/Cookies") where name.hasSuffix(".binarycookies") {
            other(lib + "/Cookies", name, id: String(name.dropLast(14)), kind: .delete)
        }
        for name in Self.children(e.cache) { other(e.cache, name, id: name, kind: .delete) }
        for name in Self.children(e.temporary) where name.hasSuffix(".savedState") {
            other(e.temporary, name, id: String(name.dropLast(11)), kind: .delete)
        }
        // A sandboxed build of this identifier kept its data in a container.
        let container = lib + "/Containers/" + e.bundleIdentifier
        if let identity = UninstallFileIdentity.read(container) {
            scan.items.append(UninstallItem(path: container, root: lib + "/Containers", kind: .trash, group: .chats,
                identity: identity, bytes: Self.size(container)))
        }
        // Folders older release versions left; a developer build leaves them to the release build.
        for name in UninstallLocations.legacyFolders where isRelease {
            let path = shared + "/" + name
            if let identity = UninstallFileIdentity.read(path) {
                scan.items.append(UninstallItem(path: path, root: shared, kind: .trash, group: .otherBuilds,
                    identity: identity, bytes: Self.size(path)))
            }
        }
        let open = running.filter {
            $0 != e.bundleIdentifier && UninstallLocations.family($0) && (isRelease || $0 != UninstallPlan.bundleFamily)
        }
        if !isRelease, running.contains(UninstallPlan.bundleFamily) { scan.otherBuildsOpen.append(UninstallPlan.bundleFamily) }
        scan.otherBuildsOpen = Array(Set(scan.otherBuildsOpen).union(open)).sorted()
        scan.otherBuildIDs = seen.subtracting(open).sorted()
        scan.otherPreferenceDomains = domains.filter { !open.contains(UninstallPlan.baseIdentifier($0)) }.sorted()
    }

    private func scanModels(_ scan: inout UninstallScan) {
        let e = environment
        for root in e.modelRoots {
            guard Self.safeRoot(root, home: e.home) else {
                if !scan.stays.contains(root) { scan.stays.append(root) }
                continue
            }
            let shared = UninstallLocations.sharedModelFolders.first { (root + "/").contains($0.fragment) }?.owner
            guard FileManager.default.fileExists(atPath: root) else {
                if !Self.volumeConnected(root) {
                    scan.modelFolders.append(.init(path: root, bytes: 0, status: .notConnected, sharedWith: shared))
                }
                continue
            }
            var bytes: Int64 = 0
            for package in e.modelPackages where package.hasPrefix(root + "/") {
                guard !scan.items.contains(where: { $0.path == package }), let identity = UninstallFileIdentity.read(package) else { continue }
                let size = identity.isLink ? 0 : Self.size(package)
                bytes += size
                scan.items.append(UninstallItem(path: package, root: root, kind: .trash, group: .models,
                    identity: identity, bytes: size, listed: true))
            }
            scan.modelFolders.append(.init(path: root, bytes: bytes, status: .present, sharedWith: shared))
        }
    }

    private func scanProjects(_ scan: inout UninstallScan) {
        var count = 0
        for project in environment.projectRoots {
            guard FileManager.default.fileExists(atPath: project) else {
                if !Self.volumeConnected(project) { scan.projectsNotConnected.append(project) }
                continue
            }
            guard Self.safeRoot(project, home: environment.home) else { scan.stays.append(project); continue }
            let before = scan.items.count, edits = scan.excludeEdits.count
            var folders = [project]
            for child in Self.children(project) where !child.hasPrefix(".") {
                let path = project + "/" + child
                if Self.isDirectory(path) {
                    folders.append(path)
                    for grandchild in Self.children(path) where !grandchild.hasPrefix(".") && Self.isDirectory(path + "/" + grandchild) {
                        folders.append(path + "/" + grandchild)
                    }
                }
            }
            for folder in folders {
                for name in UninstallLocations.projectFolders where Self.isDirectory(folder + "/" + name) {
                    addProject(&scan, folder + "/" + name, root: project)
                }
            }
            for name in Self.children(project)
            where UninstallLocations.projectFilePrefixes.contains(where: name.hasPrefix) && name.hasSuffix(".tmp") {
                addProject(&scan, project + "/" + name, root: project)
            }
            let exclude = project + "/" + WorkspaceGitExclude.excludePath
            if let data = FileManager.default.contents(atPath: exclude), data.count <= WorkspaceGitExclude.maximumExcludeBytes,
               String(decoding: data, as: UTF8.self).components(separatedBy: "\n").contains(WorkspaceGitExclude.heading) {
                scan.excludeEdits.append(.init(path: exclude, root: project, heading: WorkspaceGitExclude.heading,
                    lines: WorkspaceGitExclude.patterns, identity: UninstallFileIdentity.read(exclude)))
            }
            if scan.items.count > before || scan.excludeEdits.count > edits { count += 1 }
        }
        scan.projectCount = count
    }

    private func addProject(_ scan: inout UninstallScan, _ path: String, root: String) {
        // A project inside another listed project names the same folders twice.
        guard !scan.items.contains(where: { $0.path == path }),
              let identity = UninstallFileIdentity.read(path), !identity.isLink else { return }
        scan.items.append(UninstallItem(path: path, root: root, kind: .trash, group: .projectBuildFiles,
            identity: identity, bytes: Self.size(path)))
    }

    /// Every byte once: a folder removed after items inside it counts only what
    /// they do not, and a folder removed only when empty frees nothing more.
    static func countOnce(_ items: inout [UninstallItem]) {
        let raw = items.map(\.bytes), paths = items.map(\.path)
        for index in items.indices {
            if items[index].kind == .removeIfEmpty { items[index].bytes = 0; continue }
            let inside = paths.indices.filter { paths[$0].hasPrefix(paths[index] + "/") }
            guard !inside.isEmpty else { continue }
            let outermost = inside.filter { j in !inside.contains { $0 != j && paths[j].hasPrefix(paths[$0] + "/") } }
            items[index].bytes = max(0, raw[index] - outermost.reduce(0) { $0 + raw[$1] })
        }
    }

    /// A folder the remover would refuse as a root is never planned: its items stay.
    static func safeRoot(_ root: String, home: String) -> Bool {
        (try? UninstallRemover.checkRoot(root, home: home, allowHome: false)) != nil
    }

    static func stageBelongs(_ stage: String, to bundleIdentifier: String) -> Bool {
        struct Record: Decodable { let bundleIdentifier: String }
        guard let data = FileManager.default.contents(atPath: stage + "/" + AppUpdateRecord.filename),
              data.count <= AppUpdateLimits.record,
              let record = try? JSONDecoder().decode(Record.self, from: data) else { return false }
        return record.bundleIdentifier == bundleIdentifier
    }

    static func children(_ path: String) -> [String] {
        var info = stat()
        guard lstat(path, &info) == 0, info.st_mode & S_IFMT == S_IFDIR else { return [] }
        return ((try? FileManager.default.contentsOfDirectory(atPath: path)) ?? []).sorted()
    }

    /// Whether the disk a path lives on is mounted. A missing folder on a
    /// mounted disk was deleted; only one under an absent `/Volumes/<name>` is
    /// "not connected". Paths outside `/Volumes` live on the startup disk.
    static func volumeConnected(_ path: String) -> Bool {
        let path = throughLinks(path)
        let parts = path.split(separator: "/")
        guard path.hasPrefix("/Volumes/"), parts.count >= 2 else { return true }
        let volume = "/Volumes/" + parts[1]
        var fs = statfs()
        guard statfs(volume, &fs) == 0 else { return false }
        let mount = withUnsafePointer(to: &fs.f_mntonname) {
            $0.withMemoryRebound(to: CChar.self, capacity: Int(MAXPATHLEN)) { String(cString: $0) }
        }
        return mount == volume || mount == UninstallEnvironment.canonical(volume)
    }

    /// The path with every link along it replaced by its target, as far as
    /// the disk can tell: a link to a disk that is not mounted cannot be
    /// resolved by `realpath`, but its target still names that disk.
    static func throughLinks(_ path: String) -> String {
        var parts = path.split(separator: "/").map(String.init), hops = 0
        var index = 0, current = ""
        while index < parts.count, hops < 16 {
            let next = current + "/" + parts[index]
            var info = stat()
            guard lstat(next, &info) == 0 else { break }
            if info.st_mode & S_IFMT == S_IFLNK, let target = try? FileManager.default.destinationOfSymbolicLink(atPath: next) {
                hops += 1
                let base = target.hasPrefix("/") ? target : current + "/" + target
                parts = base.split(separator: "/").map(String.init) + parts[(index + 1)...]
                index = 0; current = ""
                continue
            }
            current = next; index += 1
        }
        return "/" + parts.joined(separator: "/")
    }

    static func isDirectory(_ path: String) -> Bool {
        var info = stat()
        return lstat(path, &info) == 0 && info.st_mode & S_IFMT == S_IFDIR
    }

    /// Allocated size, never following links.
    static func size(_ path: String) -> Int64 {
        var info = stat()
        guard lstat(path, &info) == 0 else { return 0 }
        if info.st_mode & S_IFMT != S_IFDIR { return Int64(info.st_blocks) * 512 }
        var total: Int64 = 0
        let url = URL(fileURLWithPath: path)
        let keys: [URLResourceKey] = [.totalFileAllocatedSizeKey, .isRegularFileKey]
        guard let walker = FileManager.default.enumerator(at: url, includingPropertiesForKeys: keys, options: [], errorHandler: { _, _ in true }) else { return 0 }
        for case let child as URL in walker {
            guard let values = try? child.resourceValues(forKeys: Set(keys)), values.isRegularFile == true else { continue }
            total += Int64(values.totalFileAllocatedSize ?? 0)
        }
        return total
    }
}

/// The two removals that must run inside the app, after Quit is approved: the
/// helper is another program, and these belong to this one.
struct UninstallAppRemovals: Sendable {
    var deleteKeychainService: @Sendable (String) -> OSStatus
    var removePreferences: @Sendable (String) -> Void

    static let live = UninstallAppRemovals(
        deleteKeychainService: { service in
            SecItemDelete([kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service] as CFDictionary)
        },
        removePreferences: { domain in
            UserDefaults.standard.removePersistentDomain(forName: domain)
            UserDefaults.standard.synchronize()
        })

    func run(bundleIdentifier: String, removesSharedSecrets: Bool = true) {
        if removesSharedSecrets { _ = deleteKeychainService(UninstallPlan.keychainService) }
        removePreferences(bundleIdentifier)
    }
}

/// Starts an uninstall: writes the plan, asks for the normal Quit, and hands
/// over to the helper only if that Quit is approved.
@MainActor
enum AppUninstaller {
    struct Handoff {
        var register: (_ launch: @escaping @MainActor () -> Void, _ cancelled: @escaping @MainActor () -> Void) throws -> Void
        var quit: @MainActor () -> Void
        var startHelper: (_ executable: URL, _ arguments: [String]) throws -> Void
        var removals: UninstallAppRemovals
        /// The helper did not start: nothing was removed, and the person is told.
        var helperFailed: @MainActor () -> Void
    }

    enum StartError: Error, Equatable {
        case invalidPlan(UninstallPlanError)
    }

    static func live() -> Handoff? {
        guard let delegate = ApplicationDelegate.current else { return nil }
        return Handoff(
            register: { launch, cancelled in
                try delegate.requestTerminationHandoff(purpose: .uninstall, launch: launch, cancelled: cancelled)
            },
            quit: { _ = ApplicationDelegate.current?.requestQuit(.app) },
            startHelper: { executable, arguments in
                let process = Process()
                process.executableURL = executable
                process.arguments = arguments
                process.standardInput = FileHandle.nullDevice
                process.standardOutput = FileHandle.nullDevice
                process.standardError = FileHandle.nullDevice
                try process.run()
            },
            removals: .live,
            helperFailed: {
                let alert = NSAlert()
                alert.messageText = String(localized: "LLMmini was not removed")
                alert.informativeText = String(localized: "The uninstall helper could not start, so nothing was removed.")
                alert.runModal()
            })
    }

    /// `cancelled` runs when Quit was refused: the plan folder is gone and nothing was removed.
    static func start(_ plan: UninstallPlan, handoff: Handoff, cancelled: @escaping @MainActor () -> Void) throws {
        // The helper's own check, before anything is asked of the app.
        do { try UninstallRemover.live().validate(plan) }
        catch let error as UninstallPlanError { throw StartError.invalidPlan(error) }
        let folder = URL(fileURLWithPath: plan.temporary).appendingPathComponent(UninstallLocations.planFolderPrefix + UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false, attributes: [.posixPermissions: 0o700])
        let planURL = folder.appendingPathComponent("plan.json")
        do {
            try JSONEncoder().encode(plan).write(to: planURL, options: [.withoutOverwriting])
            guard let app = plan.app else { throw CocoaError(.fileWriteUnknown) }
            let helper = URL(fileURLWithPath: plan.bundlePath).appendingPathComponent("Contents/MacOS/LLMiniUpdateHelper")
            try handoff.register({
                // Settings and secrets go only once the helper that removes the rest runs.
                do {
                    try handoff.startHelper(helper, ["--uninstall", planURL.path, String(app.pid), String(app.seconds), String(app.microseconds)])
                } catch {
                    try? FileManager.default.removeItem(at: folder)
                    handoff.helperFailed()
                    return
                }
                handoff.removals.run(bundleIdentifier: plan.bundleIdentifier, removesSharedSecrets: plan.removesSharedSecrets)
            }, {
                try? FileManager.default.removeItem(at: folder)
                cancelled()
            })
        } catch {
            try? FileManager.default.removeItem(at: folder)
            throw error
        }
        handoff.quit()
    }
}
