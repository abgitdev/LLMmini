import Darwin
import Foundation

/// Shared by the app, which scans and writes the plan, and by the update helper,
/// which carries it out after the app has quit. The plan is the only input the
/// helper trusts, and it re-checks every item against the disk before acting.
enum UninstallGroup: String, Codable, CaseIterable, Sendable {
    case chats, skills, settings, mcp, engine, diagnostics, otherBuilds, app, models, projectBuildFiles
}

enum UninstallKind: String, Codable, Sendable {
    /// May hold work or is large: only ever moved to the Trash.
    case trash
    /// A cache or temporary file that holds no work: removed for good.
    case delete
    /// A folder removed only when it is already empty.
    case removeIfEmpty
}

struct UninstallFileIdentity: Codable, Equatable, Sendable {
    let device: Int64
    let inode: UInt64
    let owner: UInt32
    let isLink: Bool

    static func read(_ path: String) -> UninstallFileIdentity? {
        var info = stat()
        guard lstat(path, &info) == 0 else { return nil }
        return .init(device: Int64(info.st_dev), inode: UInt64(info.st_ino), owner: info.st_uid,
                     isLink: info.st_mode & S_IFMT == S_IFLNK)
    }
}

struct UninstallItem: Codable, Equatable, Sendable {
    var path: String
    /// The folder the item must lie in. Never `/`, the home folder or a volume root.
    var root: String
    var kind: UninstallKind
    var group: UninstallGroup
    var identity: UninstallFileIdentity?
    var bytes: Int64 = 0
    /// A model package or skills folder named by the app's own records rather
    /// than by an LLMmini name. Allowed only below a declared external root.
    var listed = false
    /// For another build's data: skipped while that build runs.
    var bundleIdentifier: String?
}

/// The `# LLMmini:` block the app added to a project's `.git/info/exclude`.
struct UninstallExcludeEdit: Codable, Equatable, Sendable {
    var path: String
    var root: String
    var heading: String
    var lines: [String]
    var identity: UninstallFileIdentity?
}

struct UninstallProcess: Codable, Equatable, Hashable, Sendable {
    let pid: Int32
    let seconds: UInt64
    let microseconds: UInt64
}

struct UninstallPlan: Codable, Equatable, Sendable {
    static let bundleFamily = "io.github.abgitdev.llmmini"
    static let keychainService = "io.github.abgitdev.llmmini.mcp.environment"
    static let lsregister = "/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister"

    /// The update helper inside a build's bundle, which also shows the final notice.
    static func helperIdentifier(for bundleIdentifier: String) -> String { bundleIdentifier + ".update-helper" }
    static let helperSuffixes = [".update-helper", ".git-helper"]

    static func isHelper(_ identifier: String) -> Bool { helperSuffixes.contains { identifier.hasSuffix($0) } }

    /// A helper's data belongs to the build whose bundle it ships in.
    static func baseIdentifier(_ identifier: String) -> String {
        for suffix in helperSuffixes where identifier.hasSuffix(suffix) { return String(identifier.dropLast(suffix.count)) }
        return identifier
    }

    static func inFamily(_ identifier: String) -> Bool {
        (identifier == bundleFamily || identifier.hasPrefix(bundleFamily + ".")) && !identifier.contains("/")
    }

    /// `<domain>.<host>.plist` in `ByHost`: the host is a UUID, or twelve hex
    /// digits on older systems. Another domain that only starts with the same
    /// words (`<domain>.dev.<host>.plist`) never matches.
    static func isByHostFile(_ name: String, of domain: String) -> Bool {
        guard name.hasPrefix(domain + "."), name.hasSuffix(".plist") else { return false }
        let host = String(name.dropFirst(domain.count + 1).dropLast(".plist".count))
        return UUID(uuidString: host) != nil || (host.count == 12 && host.allSatisfy(\.isHexDigit))
    }

    var version = 1
    var home: String
    var temporary: String
    var cache: String
    var bundleIdentifier: String
    var bundlePath: String
    /// User-chosen folders that hold planned items: model folders, a chosen
    /// skills library, projects. Each passes the same root checks.
    var externalRoots: [String] = []
    var items: [UninstallItem] = []
    var excludeEdits: [UninstallExcludeEdit] = []
    /// Each domain is deleted, then its files are removed by name and checked.
    var preferenceDomains: [String] = []
    /// `lsregister -u` for each app copy, before it goes to the Trash.
    var registrations: [String] = []
    /// What the sheet already said stays (a disk that is not connected).
    var notConnected: [UninstallKeptItem] = []
    var app: UninstallProcess?
    var reaper: UninstallProcess?
    /// False while another LLMmini build still uses the shared MCP servers and secrets.
    var removesSharedSecrets = true
}

extension UninstallPlan {
    /// Resolved through links, without a trailing slash; a missing path is kept as written.
    static func canonical(_ path: String) -> String {
        var path = path
        while path.count > 1, path.hasSuffix("/") { path.removeLast() }
        guard let real = realpath(path, nil) else { return path }
        defer { free(real) }
        return String(cString: real)
    }

    /// The user's temporary or cache folder as macOS gives it to this process.
    static func userDirectory(_ name: Int32) -> String {
        var buffer = [CChar](repeating: 0, count: Int(PATH_MAX))
        guard confstr(name, &buffer, buffer.count) > 0 else { return NSTemporaryDirectory() }
        return String(cString: buffer)
    }
}

/// Where macOS keeps the running helper's own caches, window state and
/// preferences: under the identifier it runs with and the folders it was given,
/// whatever the plan says, and whether or not a plan was carried out.
struct UninstallHelperSelf: Equatable, Sendable {
    var identifier: String
    var home: String
    var temporary: String
    var cache: String

    /// Nil unless this process is an LLMmini update helper.
    static func live() -> UninstallHelperSelf? {
        guard let identifier = Bundle.main.bundleIdentifier, UninstallPlan.inFamily(identifier),
              identifier.hasSuffix(".update-helper") else { return nil }
        return .init(identifier: identifier, home: UninstallPlan.canonical(NSHomeDirectory()),
                     temporary: UninstallPlan.canonical(UninstallPlan.userDirectory(_CS_DARWIN_USER_TEMP_DIR)),
                     cache: UninstallPlan.canonical(UninstallPlan.userDirectory(_CS_DARWIN_USER_CACHE_DIR)))
    }
}

enum UninstallPlanError: Error, Equatable {
    case unsupportedVersion
    case bundleIdentifier
    case unsafeRoot(String)
    case outsideRoot(String)
    case throughLink(String)
    case notOwned(String)
}

extension UninstallPlanError {
    /// The path the check stopped at, for the person to see.
    var path: String {
        switch self {
        case .unsupportedVersion, .bundleIdentifier: ""
        case .unsafeRoot(let path), .outsideRoot(let path), .throughLink(let path), .notOwned(let path): path
        }
    }
}

enum UninstallKeepReason: String, Codable, Sendable {
    case inUse, needsAdministrator, noTrash, changed, notConnected, openNow, couldNotMove
}

struct UninstallKeptItem: Codable, Equatable, Sendable {
    var path: String
    var group: UninstallGroup
    var reason: UninstallKeepReason
}

struct UninstallOutcome: Codable, Equatable, Sendable {
    var kept: [UninstallKeptItem] = []
    var trashedBytes: Int64 = 0
    var commands: [[String]] = []
    var refused: UninstallPlanError?
    /// The preference domains this run deleted with all their files: the only
    /// ones a later check may clear again.
    var removedDomains: [String] = []
}

extension UninstallPlanError: Codable {
    init(from decoder: Decoder) throws { self = .unsupportedVersion }
    func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        try container.encode(String(describing: self))
    }
}

/// Carries out a plan. Every side effect goes through an injected closure, so
/// tests run the same code inside a temporary folder.
struct UninstallRemover: Sendable {
    /// Returns where the item landed in the Trash, when the system says.
    var trash: @Sendable (URL) throws -> URL?
    var delete: @Sendable (URL) throws -> Void
    var runCommand: @Sendable (String, [String]) -> Int32
    /// Bundle identifiers of live processes other than this helper and the
    /// plan's app and crash reaper, which are known to have exited.
    var runningBundleIDs: @Sendable (UninstallPlan) -> Set<String>
    var userID: UInt32 = getuid()

    static func live() -> UninstallRemover {
        UninstallRemover(
            trash: { url in
                var landed: NSURL?
                try FileManager.default.trashItem(at: url, resultingItemURL: &landed)
                return landed as URL?
            },
            delete: { try FileManager.default.removeItem(at: $0) },
            runCommand: { executable, arguments in
                let process = Process()
                process.executableURL = URL(fileURLWithPath: executable)
                process.arguments = arguments
                process.standardInput = FileHandle.nullDevice
                process.standardOutput = FileHandle.nullDevice
                process.standardError = FileHandle.nullDevice
                do { try process.run() } catch { return -1 }
                process.waitUntilExit()
                return process.terminationStatus
            },
            runningBundleIDs: { _ in [] })
    }

    // MARK: Validation — the whole plan, before anything is touched

    static func ownsByName(_ name: String, group: UninstallGroup) -> Bool {
        let lower = name.lowercased()
        if lower.contains("llmmini") || lower.contains("llmini") { return true }
        return group == .skills && isSkillRecoveryName(name)
    }

    /// The only names the app itself creates in a skills folder the person
    /// chose: a move's staging folder, a stage set aside after a failed move,
    /// and an install's staging folder. Each ends in a UUID the app generated.
    static func isSkillRecoveryName(_ name: String) -> Bool {
        for prefix in [".library-move-", ".library-recovered-", ".install-"] where name.hasPrefix(prefix) {
            return UUID(uuidString: String(name.dropFirst(prefix.count))) != nil
        }
        return false
    }

    static func fixedRoots(of plan: UninstallPlan) -> Set<String> {
        let library = plan.home + "/Library"
        let support = library + "/Application Support"
        var roots: Set<String> = [
            support, support + "/LLMmini", support + "/LLMmini/MCP", support + "/" + plan.bundleIdentifier,
            library + "/Caches", library + "/Preferences", library + "/Preferences/ByHost", library + "/HTTPStorages",
            library + "/WebKit", library + "/Cookies", library + "/Saved Application State",
            library + "/Logs/DiagnosticReports", library + "/Logs/DiagnosticReports/Retired", library + "/Containers",
            plan.temporary, plan.cache,
            (plan.bundlePath as NSString).deletingLastPathComponent,
        ]
        roots.remove("")
        return roots
    }

    func validate(_ plan: UninstallPlan) throws {
        guard plan.version == 1 else { throw UninstallPlanError.unsupportedVersion }
        let family = UninstallPlan.bundleFamily
        guard plan.bundleIdentifier == family || plan.bundleIdentifier.hasPrefix(family + "."),
              !plan.bundleIdentifier.contains("/") else { throw UninstallPlanError.bundleIdentifier }
        try Self.checkRoot(plan.home, home: plan.home, allowHome: true)
        for root in [plan.temporary, plan.cache] + plan.externalRoots {
            try Self.checkRoot(root, home: plan.home, allowHome: false)
        }
        let fixed = Self.fixedRoots(of: plan)
        let external = Set(plan.externalRoots)
        let support = plan.home + "/Library/Application Support"
        // Folders LLMmini itself made: everything in them is its own.
        let owned: Set<String> = [support + "/" + plan.bundleIdentifier, support + "/LLMmini", support + "/LLMmini/MCP"]
        for item in plan.items {
            try Self.checkRoot(item.root, home: plan.home, allowHome: false)
            guard fixed.contains(item.root) || external.contains(item.root) else { throw UninstallPlanError.unsafeRoot(item.root) }
            let relative = try Self.relative(item.path, under: item.root)
            try Self.checkNoLinks(from: item.root, through: relative.dropLast())
            if item.listed {
                guard item.group == .models, external.contains(item.root) else {
                    throw UninstallPlanError.notOwned(item.path)
                }
            } else if item.path != plan.bundlePath, !owned.contains(item.root) {
                let names = [(item.root as NSString).lastPathComponent] + relative
                guard names.contains(where: { Self.ownsByName($0, group: item.group) }) else {
                    throw UninstallPlanError.notOwned(item.path)
                }
            }
            if item.path == plan.bundlePath { guard item.group == .app else { throw UninstallPlanError.notOwned(item.path) } }
        }
        for edit in plan.excludeEdits {
            guard external.contains(edit.root) else { throw UninstallPlanError.unsafeRoot(edit.root) }
            let relative = try Self.relative(edit.path, under: edit.root)
            guard relative == [".git", "info", "exclude"] else { throw UninstallPlanError.notOwned(edit.path) }
            try Self.checkNoLinks(from: edit.root, through: relative.dropLast())
            guard edit.heading.hasPrefix("# LLMmini:") else { throw UninstallPlanError.notOwned(edit.path) }
        }
        for domain in plan.preferenceDomains {
            guard domain == family || domain.hasPrefix(family + "."), !domain.contains("/") else { throw UninstallPlanError.bundleIdentifier }
        }
        for path in plan.registrations {
            guard plan.items.contains(where: { $0.group == .app && (path == $0.path || path.hasPrefix($0.path + "/")) }) else {
                throw UninstallPlanError.notOwned(path)
            }
        }
    }

    /// `/`, the home folder (unless it is the plan's own home), a volume root, a
    /// relative or non-canonical path, and a link are never roots.
    static func checkRoot(_ root: String, home: String, allowHome: Bool) throws {
        guard root.hasPrefix("/"), root != "/", !root.hasSuffix("/"), !root.contains("\0"),
              !root.contains("//"),
              !root.split(separator: "/").contains(where: { $0 == "." || $0 == ".." }) else { throw UninstallPlanError.unsafeRoot(root) }
        if !allowHome, root == home { throw UninstallPlanError.unsafeRoot(root) }
        let parts = root.split(separator: "/")
        if parts.first == "Volumes", parts.count <= 2 { throw UninstallPlanError.unsafeRoot(root) }
        if ["/Users", "/System", "/Library", "/private", "/var", "/Applications"].contains(root), !allowHome {
            // `/Applications` holds the app itself; every other system folder is refused.
            if root != "/Applications" { throw UninstallPlanError.unsafeRoot(root) }
        }
        var fs = statfs()
        if statfs(root, &fs) == 0 {
            let mount = withUnsafePointer(to: &fs.f_mntonname) {
                $0.withMemoryRebound(to: CChar.self, capacity: Int(MAXPATHLEN)) { String(cString: $0) }
            }
            if mount == root { throw UninstallPlanError.unsafeRoot(root) }
        }
        var info = stat()
        if lstat(root, &info) == 0 {
            guard info.st_mode & S_IFMT == S_IFDIR else { throw UninstallPlanError.throughLink(root) }
            guard let real = realpath(root, nil) else { throw UninstallPlanError.throughLink(root) }
            defer { free(real) }
            guard String(cString: real) == root else { throw UninstallPlanError.throughLink(root) }
        }
    }

    static func relative(_ path: String, under root: String) throws -> [String] {
        guard path.hasPrefix(root + "/"), !path.contains("\0") else { throw UninstallPlanError.outsideRoot(path) }
        let parts = path.dropFirst(root.count + 1).split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        guard !parts.isEmpty, !parts.contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }) else {
            throw UninstallPlanError.outsideRoot(path)
        }
        return parts
    }

    /// Every folder between the root and the item must be a real folder, not a link.
    static func checkNoLinks(from root: String, through parts: ArraySlice<String>) throws {
        var current = root
        for part in parts {
            current += "/" + part
            var info = stat()
            if lstat(current, &info) != 0 { continue }
            guard info.st_mode & S_IFMT == S_IFDIR else { throw UninstallPlanError.throughLink(current) }
        }
    }

    // MARK: Execution

    func run(_ plan: UninstallPlan) -> UninstallOutcome {
        var outcome = UninstallOutcome()
        do { try validate(plan) } catch {
            outcome.refused = error as? UninstallPlanError ?? .unsupportedVersion
            return outcome
        }
        let running = Self.running(runningBundleIDs(plan))
        let sameBuildOpen = running.contains(plan.bundleIdentifier)
        let familyOpen = running.contains { UninstallPlan.inFamily($0) }
        func record(_ executable: String, _ arguments: [String]) {
            outcome.commands.append([executable] + arguments)
            _ = runCommand(executable, arguments)
        }
        let domains = Self.deletableDomains(plan, running: running)
        for domain in domains { record("/usr/bin/defaults", ["delete", domain]) }
        for path in plan.registrations where FileManager.default.fileExists(atPath: path) {
            record(UninstallPlan.lsregister, ["-u", path])
        }
        for item in plan.items {
            // Another copy of this build uses its data, and any open build uses the shared MCP files.
            let open = (sameBuildOpen && Self.ownGroups.contains(item.group)) || (familyOpen && item.group == .mcp)
                || item.bundleIdentifier.map { running.contains(UninstallPlan.baseIdentifier($0)) } == true
            if open {
                if item.kind != .removeIfEmpty, UninstallFileIdentity.read(item.path) != nil {
                    outcome.kept.append(.init(path: item.path, group: item.group, reason: .openNow))
                }
                continue
            }
            guard let now = UninstallFileIdentity.read(item.path) else { continue }
            // A folder that still holds an item left in place stays with it.
            if outcome.kept.contains(where: { $0.path.hasPrefix(item.path + "/") }) { continue }
            let same = item.identity == nil || item.identity == now
                || (Self.ownedByPath(item, plan: plan) && item.identity?.isLink == false && !now.isLink
                    && item.identity?.device == now.device)
            guard (try? Self.checkNoLinks(from: item.root, through: Self.relative(item.path, under: item.root).dropLast())) != nil,
                  now.owner == userID, same else {
                outcome.kept.append(.init(path: item.path, group: item.group, reason: .changed))
                continue
            }
            let url = URL(fileURLWithPath: item.path)
            do {
                switch item.kind {
                case .trash:
                    let landed = try trash(url)
                    outcome.trashedBytes += item.bytes
                    // Moving an app registers it again where it lands.
                    if item.group == .app, let landed {
                        for path in plan.registrations where path == item.path || path.hasPrefix(item.path + "/") {
                            record(UninstallPlan.lsregister, ["-u", landed.path + path.dropFirst(item.path.count)])
                        }
                    }
                case .delete:
                    try delete(url)
                case .removeIfEmpty:
                    // rmdir refuses a folder that still holds anything.
                    if rmdir(item.path) != 0, errno != ENOTEMPTY, errno != ENOENT {
                        outcome.kept.append(.init(path: item.path, group: item.group, reason: Self.reason(errno: errno)))
                    }
                }
            } catch {
                outcome.kept.append(.init(path: item.path, group: item.group, reason: Self.reason(for: error)))
            }
        }
        for edit in plan.excludeEdits {
            if let reason = Self.removeBlock(edit, userID: userID) {
                outcome.kept.append(.init(path: edit.path, group: .projectBuildFiles, reason: reason))
            }
        }
        for kept in removePreferenceFiles(domains, plan: plan) where !outcome.kept.contains(where: { $0.path == kept.path }) {
            outcome.kept.append(kept)
        }
        outcome.removedDomains = domains.filter { domain in
            !outcome.kept.contains { Self.isPreferenceFile($0.path, of: domain, plan: plan) }
        }
        outcome.kept += plan.notConnected
        return outcome
    }

    /// `<domain>.plist` in the plan's Preferences folder, or one of its ByHost files.
    static func isPreferenceFile(_ path: String, of domain: String, plan: UninstallPlan) -> Bool {
        let folder = plan.home + "/Library/Preferences", name = (path as NSString).lastPathComponent
        return path == folder + "/" + domain + ".plist"
            || ((path as NSString).deletingLastPathComponent == folder + "/ByHost" && UninstallPlan.isByHostFile(name, of: domain))
    }

    static let ownGroups: Set<UninstallGroup> = [.chats, .skills, .settings, .mcp, .engine, .diagnostics]

    /// Open builds by their own identifier; a helper alone (this notice of an
    /// earlier run, an update) does not use the build's data.
    static func running(_ identifiers: Set<String>) -> Set<String> {
        Set(identifiers.filter { !UninstallPlan.isHelper($0) })
    }

    static func deletableDomains(_ plan: UninstallPlan, running: Set<String>) -> [String] {
        plan.preferenceDomains.filter { !running.contains(UninstallPlan.baseIdentifier($0)) }
    }

    /// The last check before the notice: a preferences file written again
    /// after the run goes now, or becomes a row.
    func recheck(_ plan: UninstallPlan) -> [UninstallKeptItem] {
        removePreferenceFiles(Self.deletableDomains(plan, running: Self.running(runningBundleIDs(plan))), plan: plan)
    }

    /// Where the path alone proves an item is LLMmini's, so a file the app or
    /// the system replaced after the scan (an atomic save, a database's `-wal`,
    /// a preferences file cfprefsd rewrote) still goes: inside the app's own
    /// folders, and items named by an LLMmini bundle identifier directly in the
    /// Library's per-app folders. Everywhere else (the app bundle, models, a
    /// chosen skills folder, projects, the temporary folder, crash reports,
    /// containers) the item must still be the file the scan saw. Links are
    /// never followed, the root and the folders below it are checked again, and
    /// the item must belong to the user in either case.
    static func ownedByPath(_ item: UninstallItem, plan: UninstallPlan) -> Bool {
        guard !item.listed, ![.app, .models, .projectBuildFiles].contains(item.group) else { return false }
        let library = plan.home + "/Library", support = library + "/Application Support"
        if [support + "/" + plan.bundleIdentifier, support + "/LLMmini", support + "/LLMmini/MCP"].contains(item.root) { return true }
        let name = (item.path as NSString).lastPathComponent
        guard item.path == item.root + "/" + name,
              name == UninstallPlan.bundleFamily || name.hasPrefix(UninstallPlan.bundleFamily + ".") else { return false }
        if [library + "/Preferences", library + "/Preferences/ByHost"].contains(item.root) {
            return name.hasSuffix(".plist") && isRegularFile(item.path)
        }
        return [support, library + "/Caches", library + "/HTTPStorages", library + "/WebKit", library + "/Cookies",
                library + "/Saved Application State", plan.cache].contains(item.root)
    }

    static func isRegularFile(_ path: String) -> Bool {
        var info = stat()
        return lstat(path, &info) == 0 && info.st_mode & S_IFMT == S_IFREG
    }

    /// The files of each preferences domain, by name. A domain whose keys
    /// cfprefsd will not delete (one key name over about 1 KB, which SwiftUI's
    /// window frames have, makes `defaults delete` succeed without a change)
    /// still goes once its file is gone. Whatever is still there afterwards is
    /// named, never claimed as removed.
    /// With `cameBackBy`, a file made or changed after that moment belongs to
    /// a copy installed since the run: it stays and is not named.
    func removePreferenceFiles(_ domains: [String], plan: UninstallPlan, cameBackBy: Date? = nil) -> [UninstallKeptItem] {
        let folder = plan.home + "/Library/Preferences", byHost = folder + "/ByHost"
        var kept: [UninstallKeptItem] = []
        for domain in domains {
            guard UninstallPlan.inFamily(domain) else { continue }
            var paths = [folder + "/" + domain + ".plist"]
            for name in Self.childNames(byHost) where UninstallPlan.isByHostFile(name, of: domain) { paths.append(byHost + "/" + name) }
            for path in paths {
                guard let now = UninstallFileIdentity.read(path) else { continue }
                if let cameBackBy {
                    guard let times = Self.times(path), times.born <= cameBackBy, times.changed <= cameBackBy else { continue }
                }
                let root = (path as NSString).deletingLastPathComponent
                guard (try? Self.checkRoot(root, home: plan.home, allowHome: false)) != nil,
                      !now.isLink, Self.isRegularFile(path), now.owner == userID else {
                    kept.append(.init(path: path, group: .settings, reason: .changed))
                    continue
                }
                do { try delete(URL(fileURLWithPath: path)) }
                catch { kept.append(.init(path: path, group: .settings, reason: Self.reason(for: error))); continue }
                if UninstallFileIdentity.read(path) != nil { kept.append(.init(path: path, group: .settings, reason: .inUse)) }
            }
        }
        return kept
    }

    /// How long after the run a preferences file may come back and still be
    /// the removed copy's: written back by cfprefsd as the app exited.
    static let comeBackWindow: TimeInterval = 60

    /// When the notice closes, however it closes: preferences files of a
    /// carried-out plan that came back right after the run, and the helper's
    /// own caches, state and preferences. Best effort, under the same root
    /// rules; the helper exits right after.
    func finish(_ plan: UninstallPlan?, ranAt: Date?, own: UninstallHelperSelf?) {
        if let plan, let ranAt {
            _ = removePreferenceFiles(Self.deletableDomains(plan, running: Self.running(runningBundleIDs(plan))), plan: plan,
                                      cameBackBy: ranAt.addingTimeInterval(Self.comeBackWindow))
        }
        guard let own, UninstallPlan.inFamily(own.identifier), own.identifier.hasSuffix(".update-helper"),
              (try? Self.checkRoot(own.home, home: own.home, allowHome: true)) != nil else { return }
        let helper = own.identifier, library = own.home + "/Library"
        let traces = [(own.cache, helper), (library + "/Caches", helper), (library + "/HTTPStorages", helper),
                      (library + "/WebKit", helper), (library + "/Saved Application State", helper + ".savedState"),
                      (own.temporary, helper + ".savedState"), (library + "/Preferences", helper + ".plist")]
        for (root, name) in traces {
            let path = root + "/" + name
            // A volume mounted at the trace's path is not the helper's trace.
            guard (try? Self.checkRoot(root, home: own.home, allowHome: false)) != nil,
                  let rootIdentity = UninstallFileIdentity.read(root),
                  let now = UninstallFileIdentity.read(path), !now.isLink, now.owner == userID,
                  now.device == rootIdentity.device else { continue }
            try? delete(URL(fileURLWithPath: path))
        }
    }

    /// When the file was made and last changed, links not followed.
    static func times(_ path: String) -> (born: Date, changed: Date)? {
        var info = stat()
        guard lstat(path, &info) == 0 else { return nil }
        func date(_ time: timespec) -> Date { Date(timeIntervalSince1970: TimeInterval(time.tv_sec) + TimeInterval(time.tv_nsec) / 1e9) }
        return (date(info.st_birthtimespec), date(info.st_mtimespec))
    }

    static func childNames(_ path: String) -> [String] {
        var info = stat()
        guard lstat(path, &info) == 0, info.st_mode & S_IFMT == S_IFDIR else { return [] }
        return ((try? FileManager.default.contentsOfDirectory(atPath: path)) ?? []).sorted()
    }

    /// Removes only the heading and the app's own lines right after it.
    static func removeBlock(_ edit: UninstallExcludeEdit, userID: UInt32) -> UninstallKeepReason? {
        guard let now = UninstallFileIdentity.read(edit.path) else { return nil }
        guard !now.isLink, now.owner == userID, edit.identity == nil || edit.identity == now,
              let data = FileManager.default.contents(atPath: edit.path), data.count <= 1_048_576,
              let text = String(data: data, encoding: .utf8) else { return .changed }
        var lines = text.components(separatedBy: "\n")
        guard let start = lines.firstIndex(of: edit.heading) else { return nil }
        var end = start + 1
        while end < lines.count, edit.lines.contains(lines[end]) { end += 1 }
        lines.removeSubrange(start..<end)
        do { try Data(lines.joined(separator: "\n").utf8).write(to: URL(fileURLWithPath: edit.path)) }
        catch { return reason(for: error) }
        return nil
    }

    static func reason(errno code: Int32) -> UninstallKeepReason {
        switch code {
        case EACCES, EPERM, EROFS: .needsAdministrator
        case EBUSY, ETXTBSY: .inUse
        case ENOTSUP, EXDEV: .noTrash
        default: .couldNotMove
        }
    }

    static func reason(for error: Error) -> UninstallKeepReason {
        let ns = error as NSError
        if let posix = ns.userInfo[NSUnderlyingErrorKey] as? NSError, posix.domain == NSPOSIXErrorDomain {
            return reason(errno: Int32(posix.code))
        }
        if ns.domain == NSPOSIXErrorDomain { return reason(errno: Int32(ns.code)) }
        if ns.domain == NSCocoaErrorDomain {
            switch ns.code {
            case NSFileWriteNoPermissionError, NSFileReadNoPermissionError, NSFileWriteVolumeReadOnlyError: return .needsAdministrator
            case NSFeatureUnsupportedError: return .noTrash
            case NSFileLockingError: return .inUse
            default: break
            }
        }
        return .couldNotMove
    }
}

/// The helper starts only for the exact app process named in the plan, and
/// acts only after that process and the crash reaper have ended.
enum UninstallHandoff {
    static func arguments(_ arguments: [String]) -> (plan: String, app: UninstallProcess)? {
        guard arguments.count == 6, arguments[1] == "--uninstall", arguments[2].hasPrefix("/"),
              let pid = Int32(arguments[3]), pid > 1,
              let seconds = UInt64(arguments[4]), let microseconds = UInt64(arguments[5]) else { return nil }
        return (arguments[2], .init(pid: pid, seconds: seconds, microseconds: microseconds))
    }

    /// Nil when the arguments name another process than the plan does.
    static func admit(_ arguments: [String], plan: UninstallPlan) -> UninstallProcess? {
        guard let parsed = self.arguments(arguments), let app = plan.app, parsed.app == app else { return nil }
        return app
    }

    /// True once every process has ended; false at the deadline.
    static func waitForExit(of processes: [UninstallProcess], alive: (UninstallProcess) -> Bool,
                            deadline: Duration, pause: () async -> Void) async -> Bool {
        let end = ContinuousClock.now + deadline
        while processes.contains(where: alive) {
            guard ContinuousClock.now < end else { return false }
            await pause()
        }
        return true
    }

    static func isAlive(_ process: UninstallProcess) -> Bool {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        if proc_pidinfo(process.pid, PROC_PIDTBSDINFO, 0, &info, size) == size {
            if info.pbi_status == UInt32(SZOMB) { return false }
            return info.pbi_start_tvsec == process.seconds && info.pbi_start_tvusec == process.microseconds
        }
        return !(kill(process.pid, 0) == -1 && errno == ESRCH)
    }

    /// Bundle identifiers of running applications other than this process: the
    /// helper lives in the app's bundle and would otherwise count as the app.
    static func otherBundleIDs(_ applications: [(pid: Int32, bundleIdentifier: String?)], excluding: Set<Int32>) -> Set<String> {
        Set(applications.filter { !excluding.contains($0.pid) }.compactMap(\.bundleIdentifier))
    }

    static func identity(of pid: Int32) -> UninstallProcess? {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard pid > 1, proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size else { return nil }
        return .init(pid: pid, seconds: info.pbi_start_tvsec, microseconds: info.pbi_start_tvusec)
    }
}

/// Everything the helper does after it starts, with its side effects injected,
/// so tests run the same steps. It always ends in a notice, and it always
/// removes its own plan folder.
enum UninstallHelperRun {
    struct Dependencies {
        var readPlan: (String) -> Data? = { path in
            guard let data = FileManager.default.contents(atPath: path), data.count <= 16 * 1_024 * 1_024 else { return nil }
            return data
        }
        var isAlive: (UninstallProcess) -> Bool = UninstallHandoff.isAlive
        var parentPID: () -> Int32 = { getppid() }
        var deadline: Duration = .seconds(60)
        var pause: () async -> Void = { try? await Task.sleep(for: .milliseconds(100)) }
        var remover: UninstallRemover = .live()
        var removePlanFolder: (String) -> Void = { try? FileManager.default.removeItem(atPath: $0) }
        var bundle: (UninstallPlan) -> Bundle = { Bundle(url: URL(fileURLWithPath: $0.bundlePath)) ?? .main }
        /// The plan the remover carried out, its preference domains narrowed to
        /// those the run removed, for the last sweep when the notice closes.
        var ran: (UninstallPlan) -> Void = { _ in }
        /// A moment for cfprefsd to write back before the last check.
        var settle: () async -> Void = { try? await Task.sleep(for: .seconds(1)) }
    }

    /// The plan's folder, when the path has the shape the app writes.
    static func planFolder(_ planPath: String) -> String? {
        let folder = (planPath as NSString).deletingLastPathComponent
        let name = (folder as NSString).lastPathComponent
        guard (planPath as NSString).lastPathComponent == "plan.json", name.hasPrefix("LLMmini-uninstall-"),
              UUID(uuidString: String(name.dropFirst("LLMmini-uninstall-".count))) != nil else { return nil }
        return folder
    }

    static func perform(arguments: [String], dependencies d: Dependencies) async -> UninstallNoticeModel {
        guard let parsed = UninstallHandoff.arguments(arguments), let folder = planFolder(parsed.plan) else {
            return .notRemoved(.unreadable, plan: nil, bundle: .main)
        }
        defer { d.removePlanFolder(folder) }
        guard let data = d.readPlan(parsed.plan), let plan = try? JSONDecoder().decode(UninstallPlan.self, from: data),
              folder == plan.temporary + "/" + (folder as NSString).lastPathComponent else {
            return .notRemoved(.unreadable, plan: nil, bundle: .main)
        }
        let bundle = d.bundle(plan)
        UninstallNoticeModel.preload(plan: plan, bundle: bundle)
        guard let app = UninstallHandoff.admit(arguments, plan: plan), d.parentPID() == app.pid || !d.isAlive(app) else {
            return .notRemoved(.unreadable, plan: plan, bundle: bundle)
        }
        let waited = await UninstallHandoff.waitForExit(of: [app] + (plan.reaper.map { [$0] } ?? []),
            alive: d.isAlive, deadline: d.deadline, pause: d.pause)
        guard waited else { return .notRemoved(.stillRunning, plan: plan, bundle: bundle) }
        var outcome = d.remover.run(plan)
        if let refused = outcome.refused { return .notRemoved(.refused(refused.path), plan: plan, bundle: bundle) }
        // Later checks clear again only the domains this run removed: one it
        // kept (a copy was open) stays even after that copy quits.
        var carriedOut = plan
        carriedOut.preferenceDomains = outcome.removedDomains
        d.ran(carriedOut)
        await d.settle()
        for kept in d.remover.recheck(carriedOut) where !outcome.kept.contains(where: { $0.path == kept.path }) {
            outcome.kept.insert(kept, at: 0)
        }
        return .make(outcome: outcome, plan: plan, bundle: bundle)
    }
}
