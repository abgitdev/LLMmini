import AppKit
import SwiftUI
import XCTest
@testable import LLMini

/// Uninstall runs only inside a temporary root here: a synthetic home, temp,
/// cache, model disk, Applications folder and project, with every removal
/// going through recorded seams. Nothing outside that root is ever touched.
final class AppUninstallTests: XCTestCase {
    private let bundleID = "io.github.abgitdev.llmmini"
    private let devID = "io.github.abgitdev.llmmini.dev"
    private let stageID = "8F1C3A52-6B1D-4E0A-9C61-2B7D7C0F4A11"
    private let hostID = "5A1C3B22-7D4E-4F60-8A91-0B2C3D4E5F60"
    private var root = ""
    private var testDomainsBefore: Set<String> = []

    /// Preferences files a test of this suite would leave in the real Library (read only).
    private static func realTestDomains() -> Set<String> {
        let folder = NSHomeDirectory() + "/Library/Preferences"
        return Set(((try? FileManager.default.contentsOfDirectory(atPath: folder)) ?? []).filter { $0.hasPrefix("llmmini-uninstall-test-") })
    }

    override func setUpWithError() throws {
        testDomainsBefore = Self.realTestDomains()
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("uninstall-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: base, withIntermediateDirectories: true)
        root = UninstallEnvironment.canonical(base.path)
        for folder in Self.skeleton { try FileManager.default.createDirectory(atPath: root + "/" + folder, withIntermediateDirectories: true) }
    }

    override func tearDownWithError() throws {
        XCTAssertEqual(Self.realTestDomains().subtracting(testDomainsBefore), [], "a test left a preferences domain in the real Library")
        if root.hasPrefix(UninstallEnvironment.canonical(FileManager.default.temporaryDirectory.path)) {
            try? FileManager.default.removeItem(atPath: root)
        }
    }

    static let skeleton = [
        "home/Library/Application Support", "home/Library/Caches", "home/Library/Preferences/ByHost",
        "home/Library/HTTPStorages", "home/Library/WebKit", "home/Library/Cookies", "home/Library/Saved Application State",
        "home/Library/Logs/DiagnosticReports/Retired", "home/Library/Containers",
        "var/T", "var/C", "disks/Models", "Applications", "projects/p1", "Trash",
    ]

    // MARK: Fixture

    private var home: String { root + "/home" }
    private var support: String { home + "/Library/Application Support/" + bundleID }
    private var lib: String { home + "/Library" }
    private var T: String { root + "/var/T" }
    private var C: String { root + "/var/C" }
    private var app: String { root + "/Applications/LLMmini.app" }
    private var project: String { root + "/projects/p1" }

    /// A file whose bytes name it; a JSON record is written exactly as given.
    private func file(_ path: String, _ text: String = "x") throws {
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        let bytes = path.hasSuffix(".json") && text.hasPrefix("{") || text.hasPrefix("[") ? text : text + " " + (path as NSString).lastPathComponent
        try Data(bytes.utf8).write(to: URL(fileURLWithPath: path))
    }

    /// A disk that is not connected: a name under the volumes folder that nothing mounts.
    private func absentVolume() -> String {
        URL(fileURLWithPath: "/Volumes").appendingPathComponent("LLMmini-absent-" + UUID().uuidString).path
    }

    private func link(_ path: String, to target: String) throws {
        try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(atPath: path, withDestinationPath: target)
    }

    private func environment(models: [String]? = nil, running: Set<String> = [], bundle: String? = nil,
                             bundlePath: String? = nil, projects: [String]? = nil) -> UninstallEnvironment {
        UninstallEnvironment(home: home, temporary: T, cache: C, bundlePath: bundlePath ?? app, bundleIdentifier: bundle ?? bundleID,
            modelRoots: models ?? [root + "/disks/Models", home + "/.lmstudio/models"],
            modelPackages: [root + "/disks/Models/org/model-a", root + "/disks/Models/model-b", home + "/.lmstudio/models/pkg-a"],
            projectRoots: projects ?? [project], runningBundleIDs: { running })
    }

    /// Other apps' files and the user's own, in the same folders as LLMmini's.
    private func seedDecoys() throws {
        try file(lib + "/Application Support/com.example.other/data.db")
        try file(lib + "/Caches/com.example.other/cache.bin")
        try file(lib + "/Preferences/com.example.other.plist")
        try file(lib + "/Preferences/ByHost/com.example.other.0000.plist")
        try file(lib + "/HTTPStorages/com.example.other/state")
        try file(lib + "/Cookies/com.example.other.binarycookies")
        try file(lib + "/Saved Application State/com.example.other.savedState/window")
        try file(lib + "/Containers/com.example.other/Data/file")
        try file(lib + "/Logs/DiagnosticReports/Safari-sample.ips")
        try file(lib + "/Logs/DiagnosticReports/Retired/Mail-sample.ips")
        try file(T + "/other-app.log")
        try file(T + "/package_.llmini-build_resolve.lock")
        try file(C + "/com.example.other/blob")
        try file(home + "/.local/share/uv/python/bin/python3.12", "interpreter")
        try seedChosenSkillsFolder(home + "/SkillsHere")
        try file(root + "/disks/Models/readme.txt")
        try FileManager.default.createDirectory(atPath: root + "/disks/Models/org", withIntermediateDirectories: true)
        try file(root + "/disks/Models/unlisted/weights.bin")
        try file(home + "/.lmstudio/models/other/weights.gguf")
        try file(root + "/Applications/Other.app/Contents/MacOS/Other")
        let foreignStage = root + "/Applications/.LLMmini-update-0B4E2D7C-1E57-4C7E-9E45-3F1B6B2A9D10"
        try file(foreignStage + "/transaction.json", #"{"bundleIdentifier":"com.example.other"}"#)
        try file(project + "/main.swift", "print(1)")
        try file(project + "/.llmini/local/progress.md", "progress")
        try file(project + "/.llmini/local/.gitignore", "*")
        try file(project + "/.git/HEAD", "ref: refs/heads/main")
        try FileManager.default.createDirectory(atPath: project + "/.git/info", withIntermediateDirectories: true)
        try Data("build/\n".utf8).write(to: URL(fileURLWithPath: project + "/.git/info/exclude"))
    }

    /// A folder the person chose for skills and also uses for their own things.
    private func seedChosenSkillsFolder(_ folder: String) throws {
        try file(folder + "/notes.txt", "mine")
        try file(folder + "/drafts/idea.md", "idea")
        try file(folder + "/.git/HEAD", "ref: refs/heads/main")
        try file(folder + "/.git/config", "[core]")
        try file(folder + "/my-skill/SKILL.md", "written by hand")
        try file(folder + "/installed-guide/SKILL.md", "installed by the app")
        try file(folder + "/installed-guide/.llmini-skill-id", "6E1F2A44-0C1B-4C55-8D2E-6A0E3C1D2B11")
        try file(folder + "/state.json", #"{"version":1}"#)
        // An original folder the app set aside during a move: it may be the person's own, so it stays.
        try file(folder + "/.moved-1C2B-42/SKILL.md", "set aside")
    }

    /// The staging folders only the app creates, each named with a UUID.
    private func seedSkillRecoveryItems(in folder: String) throws -> [String] {
        let names = [".install-0F5E8A51-4C2D-4F1B-9E2A-7D3C6B1A0E22", ".library-move-3A9C1E44-7B2D-4E6F-8A1C-5D0B2E9F4C33",
                     ".library-recovered-5B7D2F66-9C4E-4A1B-8D3F-1E2A3B4C5D44"]
        for name in names { try file(folder + "/" + name + "/partial") }
        return names.map { folder + "/" + $0 }
    }

    private struct Expected {
        var trash: Set<String> = []
        var delete: Set<String> = []
        var emptied: Set<String> = []
    }

    /// Every place LLMmini leaves something, with the removal each must get.
    private func seedEverything() throws -> Expected {
        var e = Expected()
        func t(_ path: String) { e.trash.insert(path) }
        func d(_ path: String) { e.delete.insert(path) }
        let S = support
        // Chats, memory and personas.
        for name in ["Chats.store", "Chats.store-wal", "Chats.store-shm", "Chats.store.erase-pending"] { try file(S + "/" + name); t(S + "/" + name) }
        try file(S + "/Knowledge/Knowledge.sqlite"); try file(S + "/Knowledge/Knowledge.sqlite-wal"); try file(S + "/Knowledge/Knowledge.sqlite-shm"); t(S + "/Knowledge")
        try file(S + "/PromptCache/chat-1/cache.safetensors"); try file(S + "/PromptCache/chat-1/.pending-1.safetensors"); d(S + "/PromptCache")
        try file(S + "/ChatImages/chat-1/abc123/photo.png"); t(S + "/ChatImages")
        try file(S + "/Attachments/2D3C/draft.png"); t(S + "/Attachments")
        try file(S + "/Personas/personas-v1.json"); try file(S + "/Personas/.personas-1.tmp"); t(S + "/Personas")
        try file(S + "/ModelProfiles/custom.json"); t(S + "/ModelProfiles")
        // Skills: the default library, and only the app's own staging folders in the chosen one.
        try file(S + "/Skills/state.json"); try file(S + "/Skills/.install-7A1B/partial"); try file(S + "/Skills/guide/SKILL.md"); t(S + "/Skills")
        let library = home + "/SkillsHere"
        for path in try seedSkillRecoveryItems(in: library) { t(path) }
        try file(S + "/SkillLibraryLocation/selection.json", #"{"current":"\#(library)","previous":"\#(S)/Skills"}"#)
        try file(S + "/SkillLibraryLocation/move.json"); try file(S + "/SkillLibraryLocation/preserved.json", "[]")
        t(S + "/SkillLibraryLocation")
        // Diagnostics inside the app's folder.
        try file(S + "/Diagnostics/Generation/run.json"); try file(S + "/Diagnostics/Passes/chat-1/run.jsonl")
        try file(S + "/Diagnostics/ContextEvidence/run/evidence.json"); d(S + "/Diagnostics")
        try file(S + "/LifecycleJournal/events.jsonl"); d(S + "/LifecycleJournal")
        try file(S + "/terminal-processes.json"); d(S + "/terminal-processes.json")
        // The Python engine; its interpreter links into uv's own Python, which stays.
        try file(S + "/engines/mlx/pyvenv.cfg"); try link(S + "/engines/mlx/bin/python3", to: home + "/.local/share/uv/python/bin/python3.12")
        try file(S + "/engines/mlx-selection.json"); try file(S + "/engines/adapters/active.json"); try file(S + "/engines/.llmmini-installation.json")
        t(S + "/engines")
        t(S)
        // Caches and state outside it.
        try file(C + "/\(bundleID)/com.apple.metal/shader.bin"); try file(C + "/\(bundleID)/com.apple.metalfe/x"); try file(C + "/\(bundleID)/com.apple.gpuarchiver/x"); d(C + "/" + bundleID)
        try file(lib + "/Caches/\(bundleID)/com.apple.e5rt.e5bundlecache/x"); d(lib + "/Caches/" + bundleID)
        try file(lib + "/HTTPStorages/\(bundleID)/httpstorages.sqlite"); d(lib + "/HTTPStorages/" + bundleID)
        try file(lib + "/WebKit/\(bundleID)/WebsiteData/x"); d(lib + "/WebKit/" + bundleID)
        try file(lib + "/Cookies/\(bundleID).binarycookies"); d(lib + "/Cookies/\(bundleID).binarycookies")
        try file(lib + "/Saved Application State/\(bundleID).savedState/windows.plist"); d(lib + "/Saved Application State/\(bundleID).savedState")
        for name in ["LLMmini-sample.ips", "LLMiniGitSandboxHelper-sample.ips", "LLMiniUpdateHelper-sample.diag"] {
            try file(lib + "/Logs/DiagnosticReports/" + name); t(lib + "/Logs/DiagnosticReports/" + name)
        }
        try file(lib + "/Logs/DiagnosticReports/Retired/LLMmini-old.ips"); t(lib + "/Logs/DiagnosticReports/Retired/LLMmini-old.ips")
        // Temporary files.
        try file(T + "/LLMmini-shell/snapshot-10-a.sh"); d(T + "/LLMmini-shell")
        try file(T + "/LLMmini-scratch/scratch-10-2-a/out"); try file(T + "/LLMmini-scratch/profile-10-a"); d(T + "/LLMmini-scratch")
        try file(T + "/LLMmini-command-logs/run-1/command.log"); d(T + "/LLMmini-command-logs")
        try file(T + "/llmmini-launch-1C2D.log"); d(T + "/llmmini-launch-1C2D.log")
        try file(T + "/llmmini-verify-3E4F.log"); d(T + "/llmmini-verify-3E4F.log")
        try file(T + "/LLMini-MCP-executable-5A6B/server"); d(T + "/LLMini-MCP-executable-5A6B")
        try file(T + "/LLMini-MCP-working/chat-1/notes.txt"); t(T + "/LLMini-MCP-working")
        try file(T + "/LLMini-MCP-test/7C8D/probe"); d(T + "/LLMini-MCP-test")
        try file(T + "/LLMini-runtime-model-9E0F/config.json"); d(T + "/LLMini-runtime-model-9E0F")
        // Settings.
        try file(lib + "/Preferences/\(bundleID).plist"); d(lib + "/Preferences/\(bundleID).plist")
        let host = "\(bundleID).\(hostID).plist"
        try file(lib + "/Preferences/ByHost/" + host); d(lib + "/Preferences/ByHost/" + host)
        // MCP servers every build shares; their folders go once empty.
        let shared = lib + "/Application Support/LLMmini"
        try file(shared + "/MCP/servers.json"); try file(shared + "/MCP/servers.json.lock")
        t(shared + "/MCP/servers.json"); t(shared + "/MCP/servers.json.lock")
        e.emptied = [shared + "/MCP", shared]
        // Other builds and older versions.
        try file(lib + "/Application Support/\(devID)/Chats.store"); t(lib + "/Application Support/" + devID)
        try file(lib + "/Preferences/\(devID).plist"); d(lib + "/Preferences/\(devID).plist")
        try file(lib + "/Caches/\(devID)/x"); d(lib + "/Caches/" + devID)
        try file(C + "/\(devID)271/x"); d(C + "/\(devID)271")
        try file(shared + "/LifecycleJournal/events.jsonl"); t(shared + "/LifecycleJournal")
        try file(lib + "/Containers/\(bundleID)/Data/x"); t(lib + "/Containers/" + bundleID)
        // The app and the previous version kept after an update.
        try file(app + "/Contents/MacOS/LLMmini"); try file(app + "/Contents/MacOS/LLMiniUpdateHelper"); t(app)
        let stage = root + "/Applications/.LLMmini-update-" + stageID
        try file(stage + "/transaction.json", #"{"bundleIdentifier":"\#(bundleID)"}"#)
        try file(stage + "/LLMmini.app/Contents/MacOS/LLMmini"); try file(stage + "/update.zip"); try file(stage + "/ack.json"); t(stage)
        // Models the library lists.
        try file(root + "/disks/Models/org/model-a/config.json"); t(root + "/disks/Models/org/model-a")
        try file(root + "/disks/Models/model-b/model.safetensors"); t(root + "/disks/Models/model-b")
        try file(home + "/.lmstudio/models/pkg-a/model.gguf"); t(home + "/.lmstudio/models/pkg-a")
        // LLMmini's own files in a project.
        try file(project + "/.llmini-build/exec-snap/bin"); t(project + "/.llmini-build")
        try file(project + "/Package/.llmini-build/TestResults/r"); t(project + "/Package/.llmini-build")
        try file(project + "/.llmini-command-logs/a.log"); t(project + "/.llmini-command-logs")
        try file(project + "/.llmini-write-1.tmp"); t(project + "/.llmini-write-1.tmp")
        try file(project + "/.llmini-rejected-2.tmp"); t(project + "/.llmini-rejected-2.tmp")
        let block = ([WorkspaceGitExclude.heading] + WorkspaceGitExclude.patterns).joined(separator: "\n") + "\n"
        if UninstallFileIdentity.read(project + "/.git/info/exclude") == nil { try file(project + "/.git/info/exclude", "") }
        let handle = try FileHandle(forWritingTo: URL(fileURLWithPath: project + "/.git/info/exclude"))
        try handle.seekToEnd(); try handle.write(contentsOf: Data(block.utf8)); try handle.close()
        return e
    }

    /// The decoy project folder: `Package` holds only LLMmini's build folder.
    private func seedProjectFolder() throws { try FileManager.default.createDirectory(atPath: project + "/Package", withIntermediateDirectories: true) }

    private enum Entry: Equatable { case folder, file(Data), link(String) }

    private func tree() throws -> [String: Entry] {
        var result: [String: Entry] = [:]
        let walker = FileManager.default.enumerator(atPath: root)!
        while let relative = walker.nextObject() as? String {
            if relative == "Trash" || relative.hasPrefix("Trash/") { if relative == "Trash" { result[relative] = .folder }; continue }
            let path = root + "/" + relative
            let attributes = try FileManager.default.attributesOfItem(atPath: path)
            switch attributes[.type] as? FileAttributeType {
            case .typeSymbolicLink: result[relative] = .link(try FileManager.default.destinationOfSymbolicLink(atPath: path))
            case .typeDirectory: result[relative] = .folder
            default: result[relative] = .file(try Data(contentsOf: URL(fileURLWithPath: path)))
            }
        }
        return result
    }

    private final class Recorder: @unchecked Sendable {
        let lock = NSLock()
        var trashed: [String] = []
        var deleted: [String] = []
        var commands: [[String]] = []
        var trashFailure: Error?
        func add(_ keyPath: ReferenceWritableKeyPath<Recorder, [String]>, _ value: String) { lock.withLock { self[keyPath: keyPath].append(value) } }
    }

    private func remover(_ recorder: Recorder, running: Set<String> = []) -> UninstallRemover {
        let trashFolder = root + "/Trash"
        return UninstallRemover(
            trash: { url in
                if let failure = recorder.trashFailure { throw failure }
                recorder.add(\.trashed, url.path)
                let target = trashFolder + "/\(recorder.trashed.count)-" + url.lastPathComponent
                try FileManager.default.moveItem(atPath: url.path, toPath: target)
                return URL(fileURLWithPath: target)
            },
            delete: { url in
                recorder.add(\.deleted, url.path)
                try FileManager.default.removeItem(at: url)
            },
            runCommand: { executable, arguments in
                recorder.lock.withLock { recorder.commands.append([executable] + arguments) }
                return 0
            },
            runningBundleIDs: { _ in running })
    }

    // MARK: 1. Nothing is left

    func testUninstallLeavesTheSkeletonAndTheDecoysByteForByte() throws {
        let skeleton = try tree()
        try seedDecoys(); try seedProjectFolder()
        let decoys = try tree()
        XCTAssertGreaterThan(decoys.count, skeleton.count + 20)
        let expected = try seedEverything()

        let scan = UninstallScanner(environment: environment()).scan()
        let plan = scan.plan(models: true, projects: true, app: nil, reaper: nil)
        let recorder = Recorder()
        let outcome = remover(recorder).run(plan)

        XCTAssertNil(outcome.refused)
        XCTAssertEqual(outcome.kept, [])
        let after = try tree()
        XCTAssertEqual(Set(after.keys).subtracting(decoys.keys).sorted(), [], "left behind")
        XCTAssertEqual(Set(decoys.keys).subtracting(after.keys).sorted(), [], "a decoy was removed")
        XCTAssertEqual(after, decoys)
        XCTAssertEqual(Set(recorder.trashed), expected.trash)
        XCTAssertEqual(recorder.trashed.count, expected.trash.count)
        XCTAssertEqual(Set(recorder.deleted), expected.delete)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: root + "/Trash").count, expected.trash.count)
        for path in expected.delete.union(expected.emptied) {
            XCTAssertNil(UninstallFileIdentity.read(path), path)
        }
        let trashed = try FileManager.default.contentsOfDirectory(atPath: root + "/Trash")
        let store = try XCTUnwrap(trashed.first { $0.hasSuffix("-Chats.store") })
        XCTAssertEqual(try String(contentsOfFile: root + "/Trash/" + store, encoding: .utf8), "x Chats.store")
        XCTAssertEqual(try String(contentsOfFile: project + "/.git/info/exclude", encoding: .utf8), "build/\n")
        XCTAssertEqual(try String(contentsOfFile: project + "/.llmini/local/progress.md", encoding: .utf8), "progress progress.md")
        XCTAssertTrue(recorder.commands.contains(["/usr/bin/defaults", "delete", bundleID]))
        XCTAssertTrue(recorder.commands.contains(["/usr/bin/defaults", "delete", devID]))
        XCTAssertTrue(recorder.commands.contains([UninstallPlan.lsregister, "-u", app]))
        XCTAssertTrue(recorder.commands.contains([UninstallPlan.lsregister, "-u", root + "/Applications/.LLMmini-update-\(stageID)/LLMmini.app"]))
        XCTAssertEqual(outcome.trashedBytes, plan.items.filter { $0.kind == .trash }.reduce(0) { $0 + $1.bytes })
        // Each app copy is unregistered where it was and where it landed in the Trash.
        let landed = recorder.commands.filter { $0.first == UninstallPlan.lsregister && $0.last?.hasPrefix(root + "/Trash/") == true }
        XCTAssertEqual(landed.count, 2, "\(landed)")
        XCTAssertTrue(landed.allSatisfy { FileManager.default.fileExists(atPath: $0[2]) && $0[2].hasSuffix("LLMmini.app") })
    }

    // MARK: 1b. A skills folder the person chose stays

    private func assertChosenSkillsFolderStays(_ folder: String, line: UInt = #line) throws {
        try FileManager.default.createDirectory(atPath: (folder as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
        try seedChosenSkillsFolder(folder)
        try file(support + "/Skills/state.json")
        let before = try tree()
        let recovery = try seedSkillRecoveryItems(in: folder)
        try file(support + "/SkillLibraryLocation/selection.json", #"{"current":"\#(folder)","previous":"\#(support)/Skills"}"#)
        try file(support + "/SkillLibraryLocation/preserved.json", #"["\#(folder)", "\#(folder)/.moved-1C2B-42", "\#(recovery[1])"]"#)
        let scan = UninstallScanner(environment: environment()).scan()
        XCTAssertEqual(scan.skillsFolders, [folder], line: line)
        let plan = scan.plan(models: false, projects: false, app: nil, reaper: nil)
        XCTAssertFalse(plan.externalRoots.contains((folder as NSString).deletingLastPathComponent), line: line)
        let recorder = Recorder()
        let outcome = remover(recorder).run(plan)
        XCTAssertNil(outcome.refused, line: line)
        XCTAssertEqual(Set(recorder.trashed).intersection(Set(recovery)), Set(recovery), line: line)
        let after = try tree().filter { !$0.key.hasPrefix("home/Library/") }
        XCTAssertEqual(after, before.filter { !$0.key.hasPrefix("home/Library/") }, line: line)
    }

    func testAChosenSkillsFolderThatHoldsThePersonsOwnFilesStays() throws {
        try assertChosenSkillsFolderStays(home + "/Documents/AI")
    }

    func testAChosenSkillsFolderDirectlyInTheHomeFolderStays() throws {
        try assertChosenSkillsFolderStays(home + "/Skills")
    }

    func testAChosenSkillsFolderDirectlyOnAnotherDiskStays() throws {
        // A synthetic disk folder in the temporary root; its parent stands for the disk's root.
        try assertChosenSkillsFolderStays(root + "/disks/Archive/Skills")
    }

    // MARK: 2. Options off

    func testModelsAndProjectBuildFilesStayWhenNotTicked() throws {
        _ = try seedEverything()
        let plan = UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
        XCTAssertFalse(plan.items.contains { $0.group == .models || $0.group == .projectBuildFiles })
        XCTAssertEqual(plan.excludeEdits, [])
        let outcome = remover(Recorder()).run(plan)
        XCTAssertNil(outcome.refused)
        for path in [root + "/disks/Models/org/model-a", root + "/disks/Models/model-b", home + "/.lmstudio/models/pkg-a",
                     project + "/.llmini-build", project + "/.llmini-command-logs", project + "/.llmini-write-1.tmp"] {
            XCTAssertNotNil(UninstallFileIdentity.read(path), path)
        }
        XCTAssertTrue(try String(contentsOfFile: project + "/.git/info/exclude", encoding: .utf8).contains(WorkspaceGitExclude.heading))
    }

    // MARK: 3. Safety

    func testALinkedSkillsFolderIsRemovedAsALinkAndItsTargetIsUntouched() throws {
        try file(home + "/Elsewhere/skills/keep.md", "keep")
        try link(support + "/Skills", to: home + "/Elsewhere/skills")
        let plan = UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
        let recorder = Recorder()
        XCTAssertNil(remover(recorder).run(plan).refused)
        XCTAssertTrue(recorder.trashed.contains(support + "/Skills"))
        XCTAssertEqual(try String(contentsOfFile: home + "/Elsewhere/skills/keep.md", encoding: .utf8), "keep keep.md")
    }

    func testAnItemOutsideTheOwnFoldersReplacedAfterTheScanStaysAndIsReported() throws {
        let working = T + "/LLMini-MCP-working"
        try file(working + "/chat-1/notes.txt")
        let plan = UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
        try FileManager.default.removeItem(atPath: working)
        try file(working + "/chat-1/notes.txt", "new")
        let recorder = Recorder()
        let outcome = remover(recorder).run(plan)
        XCTAssertTrue(outcome.kept.contains(.init(path: working, group: .diagnostics, reason: .changed)))
        XCTAssertEqual(try String(contentsOfFile: working + "/chat-1/notes.txt", encoding: .utf8), "new notes.txt")
        XCTAssertFalse(recorder.trashed.contains(working))
    }

    func testOwnFilesTheAppReplacedAfterTheScanAreStillRemoved() throws {
        try file(support + "/Personas/personas-v1.json")
        try file(support + "/terminal-processes.json")
        try file(lib + "/Application Support/LLMmini/MCP/servers.json")
        let plan = UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
        try FileManager.default.removeItem(atPath: support + "/Personas")
        try file(support + "/Personas/personas-v1.json", "new")
        for path in [support + "/terminal-processes.json", lib + "/Application Support/LLMmini/MCP/servers.json"] {
            try FileManager.default.removeItem(atPath: path)
            try file(path, "rewritten")
        }
        let recorder = Recorder()
        let outcome = remover(recorder).run(plan)
        XCTAssertEqual(outcome.kept, [])
        XCTAssertTrue(recorder.trashed.contains(support + "/Personas"))
        XCTAssertTrue(recorder.deleted.contains(support + "/terminal-processes.json"))
        XCTAssertTrue(recorder.trashed.contains(lib + "/Application Support/LLMmini/MCP/servers.json"))
        XCTAssertNil(UninstallFileIdentity.read(support))
    }

    func testThePreferencesFileCfprefsdRewroteAfterTheScanIsDeletedWithItsDomain() throws {
        let plist = lib + "/Preferences/\(bundleID).plist"
        try file(plist, "scanned")
        try file(support + "/Chats.store")
        try file(lib + "/Preferences/com.example.other.plist", "theirs")
        let plan = UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
        // cfprefsd replaces the file whole; a per-host file appears only after the scan.
        try FileManager.default.removeItem(atPath: plist)
        try file(plist, "rewritten")
        let byHost = lib + "/Preferences/ByHost/\(bundleID).5A1C3B22-7D4E-4F60-8A91-0B2C3D4E5F60.plist"
        try file(byHost, "host")
        let recorder = Recorder()
        let outcome = remover(recorder).run(plan)
        XCTAssertEqual(outcome.kept, [])
        XCTAssertTrue(recorder.commands.contains(["/usr/bin/defaults", "delete", bundleID]))
        XCTAssertTrue(recorder.deleted.contains(plist))
        XCTAssertTrue(recorder.deleted.contains(byHost))
        XCTAssertFalse(recorder.trashed.contains(plist))
        XCTAssertNil(UninstallFileIdentity.read(plist))
        XCTAssertNil(UninstallFileIdentity.read(byHost))
        XCTAssertEqual(try String(contentsOfFile: lib + "/Preferences/com.example.other.plist", encoding: .utf8), "theirs com.example.other.plist")
    }

    func testALinkPutInPlaceOfThePreferencesFileIsNotFollowedAndIsNamed() throws {
        let plist = lib + "/Preferences/\(bundleID).plist"
        try file(plist)
        let plan = UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
        try file(home + "/Documents/precious.plist", "precious")
        try FileManager.default.removeItem(atPath: plist)
        try link(plist, to: home + "/Documents/precious.plist")
        let recorder = Recorder()
        let outcome = remover(recorder).run(plan)
        XCTAssertEqual(outcome.kept.filter { $0.path == plist }, [.init(path: plist, group: .settings, reason: .changed)])
        XCTAssertEqual(try FileManager.default.destinationOfSymbolicLink(atPath: plist), home + "/Documents/precious.plist")
        XCTAssertEqual(try String(contentsOfFile: home + "/Documents/precious.plist", encoding: .utf8), "precious precious.plist")
        XCTAssertFalse(recorder.deleted.contains(plist))
    }

    func testANoticeClaimsTheSettingsOnlyWhenTheirFileIsGone() throws {
        let plan = try basePlan()
        try file(lib + "/Preferences/\(bundleID).plist")
        let kept = UninstallNoticeModel.notRemoved(.stillRunning, plan: plan, bundle: .main)
        XCTAssertEqual(kept.lines.last, "Its Keychain secrets were deleted.")
        try FileManager.default.removeItem(atPath: lib + "/Preferences/\(bundleID).plist")
        let gone = UninstallNoticeModel.notRemoved(.stillRunning, plan: plan, bundle: .main)
        XCTAssertEqual(gone.lines.last, "Its settings and Keychain secrets were deleted.")
    }

    private func basePlan() throws -> UninstallPlan {
        try file(support + "/Chats.store")
        return UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
    }

    private func assertRefused(_ plan: UninstallPlan, file: StaticString = #filePath, line: UInt = #line) {
        let recorder = Recorder()
        let outcome = remover(recorder).run(plan)
        XCTAssertNotNil(outcome.refused, file: file, line: line)
        XCTAssertEqual(recorder.trashed + recorder.deleted, [], file: file, line: line)
        XCTAssertEqual(recorder.commands, [], file: file, line: line)
        XCTAssertNotNil(UninstallFileIdentity.read(support + "/Chats.store"), file: file, line: line)
    }

    private func item(_ path: String, root: String, group: UninstallGroup = .chats, listed: Bool = false) -> UninstallItem {
        UninstallItem(path: path, root: root, kind: .trash, group: group, identity: UninstallFileIdentity.read(path), listed: listed)
    }

    func testAPlanWithAPathOutsideItsRootIsRefusedBeforeAnythingIsTouched() throws {
        var plan = try basePlan()
        try file(home + "/Documents/thesis.md")
        plan.items.append(item(home + "/Documents/thesis.md", root: home + "/Library/Application Support/" + bundleID + "/../../../Documents"))
        assertRefused(plan)
        plan = try basePlan()
        plan.items.append(item(support + "/../../../Documents/thesis.md", root: support))
        assertRefused(plan)
    }

    func testAPlanWhoseRootIsTheDiskRootIsRefused() throws {
        var plan = try basePlan()
        plan.externalRoots.append("/")
        plan.items.append(item("/LLMmini-anything", root: "/", group: .models, listed: true))
        assertRefused(plan)
    }

    func testAPlanWhoseRootIsTheHomeFolderIsRefused() throws {
        var plan = try basePlan()
        try file(home + "/LLMmini-notes.txt")
        plan.externalRoots.append(home)
        plan.items.append(item(home + "/LLMmini-notes.txt", root: home))
        assertRefused(plan)
    }

    func testAPlanWhoseRootIsAVolumeRootIsRefused() throws {
        for volume in ["/Volumes/Models", "/System/Volumes/Data"] {
            var plan = try basePlan()
            plan.externalRoots.append(volume)
            plan.items.append(item(volume + "/model", root: volume, group: .models, listed: true))
            assertRefused(plan)
        }
    }

    func testAPlanThatGoesThroughALinkIsRefused() throws {
        var plan = try basePlan()
        try file(home + "/Documents/LLMmini-work/report.md")
        try link(support + "/Through", to: home + "/Documents")
        plan.items.append(item(support + "/Through/LLMmini-work", root: support))
        assertRefused(plan)
        // A root that is itself a link.
        plan = try basePlan()
        try link(root + "/disks/Linked", to: home + "/Documents")
        plan.externalRoots.append(root + "/disks/Linked")
        plan.items.append(item(root + "/disks/Linked/LLMmini-work", root: root + "/disks/Linked", group: .models, listed: true))
        assertRefused(plan)
    }

    func testAPlanNamingAFolderLLMminiDoesNotOwnIsRefused() throws {
        var plan = try basePlan()
        try file(lib + "/Application Support/com.example.other/data.db")
        plan.items.append(item(lib + "/Application Support/com.example.other", root: lib + "/Application Support"))
        assertRefused(plan)
        // A model package outside the folders the library reads.
        plan = try basePlan()
        try file(home + "/Documents/model/w.bin")
        plan.items.append(item(home + "/Documents/model", root: home + "/Documents", group: .models, listed: true))
        assertRefused(plan)
    }

    // MARK: 1c. Another copy, another build, another disk

    func testAnotherOpenCopyOfTheSameBuildKeepsItsDataAndSettings() throws {
        let plist = lib + "/Preferences/\(bundleID).plist"
        try file(support + "/Chats.store"); try file(plist)
        try file(lib + "/Application Support/LLMmini/MCP/servers.json")
        let scanned = UninstallScanner(environment: environment(running: [bundleID])).scan()
        XCTAssertTrue(scanned.sameBuildOpen)
        XCTAssertNotNil(UninstallSheetContent(scan: scanned, models: .constant(false), projects: .constant(false),
            otherBuilds: .constant(true)).blockReason)
        // The copy opened after the scan: the helper still sees it by its process.
        let plan = UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
        try FileManager.default.removeItem(atPath: plist); try file(plist, "rewritten by the open copy")
        let recorder = Recorder()
        let remover = remover(recorder, running: [bundleID, UninstallPlan.helperIdentifier(for: bundleID)])
        let outcome = remover.run(plan)
        XCTAssertTrue(outcome.kept.contains(.init(path: support + "/Chats.store", group: .chats, reason: .openNow)))
        XCTAssertTrue(outcome.kept.contains(.init(path: plist, group: .settings, reason: .openNow)))
        XCTAssertFalse(recorder.commands.contains(["/usr/bin/defaults", "delete", bundleID]))
        remover.finish(plan, ranAt: Date(), own: nil)
        XCTAssertEqual(recorder.trashed + recorder.deleted, [])
        for path in [support + "/Chats.store", plist, lib + "/Application Support/LLMmini/MCP/servers.json"] {
            XCTAssertNotNil(UninstallFileIdentity.read(path), path)
        }
    }

    func testABuildOpenedAfterTheScanKeepsTheSharedMCPFiles() throws {
        let servers = lib + "/Application Support/LLMmini/MCP/servers.json"
        try file(support + "/Chats.store"); try file(servers)
        let plan = UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
        try FileManager.default.removeItem(atPath: servers); try file(servers, "saved by the dev build")
        let recorder = Recorder()
        let outcome = remover(recorder, running: [devID]).run(plan)
        XCTAssertTrue(outcome.kept.contains(.init(path: servers, group: .mcp, reason: .openNow)))
        XCTAssertEqual(try String(contentsOfFile: servers, encoding: .utf8), "saved by the dev build servers.json")
        XCTAssertTrue(recorder.trashed.contains(support + "/Chats.store"))
        // A helper alone is not an open build.
        XCTAssertEqual(UninstallRemover.running([UninstallPlan.helperIdentifier(for: devID), devID + ".git-helper"]), [])
    }

    func testAnOwnItemNowOnAnotherDiskStays() throws {
        try file(lib + "/Caches/\(bundleID)/blob")
        var plan = UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
        let index = try XCTUnwrap(plan.items.firstIndex { $0.path == lib + "/Caches/" + bundleID })
        let seen = try XCTUnwrap(plan.items[index].identity)
        // As if a disk image had been mounted there after the scan.
        plan.items[index].identity = .init(device: seen.device + 1, inode: seen.inode, owner: seen.owner, isLink: false)
        let recorder = Recorder()
        let outcome = remover(recorder).run(plan)
        XCTAssertTrue(outcome.kept.contains(.init(path: lib + "/Caches/" + bundleID, group: .diagnostics, reason: .changed)))
        XCTAssertNotNil(UninstallFileIdentity.read(lib + "/Caches/\(bundleID)/blob"))
    }

    func testAnotherBuildsPerHostSettingsAreNotTheReleaseBuildsOwn() throws {
        let own = lib + "/Preferences/ByHost/\(bundleID).\(hostID).plist"
        let older = lib + "/Preferences/ByHost/\(bundleID).0123456789AB.plist"
        let dev = lib + "/Preferences/ByHost/\(devID).\(hostID).plist"
        let helper = lib + "/Preferences/ByHost/\(bundleID).update-helper.\(hostID).plist"
        for path in [own, older, dev, helper] { try file(path) }
        let scan = UninstallScanner(environment: environment()).scan()
        XCTAssertEqual(Set(scan.items.filter { $0.group == .settings }.map(\.path)), [own, older])
        let recorder = Recorder()
        _ = remover(recorder).run(scan.plan(models: false, projects: false, otherBuilds: false, app: nil, reaper: nil))
        XCTAssertNil(UninstallFileIdentity.read(own))
        XCTAssertNil(UninstallFileIdentity.read(older))
        XCTAssertNotNil(UninstallFileIdentity.read(dev))
        XCTAssertNotNil(UninstallFileIdentity.read(helper))
    }

    func testHelperDataBelongsToItsBuild() throws {
        try file(lib + "/Caches/\(bundleID).update-helper/x")
        try file(lib + "/Preferences/\(bundleID).git-helper.plist")
        try file(lib + "/Caches/\(devID).update-helper/x")
        try file(C + "/\(devID)271.git-helper/x")
        let dev = UninstallScanner(environment: environment(bundle: devID)).scan()
        XCTAssertEqual(dev.otherBuildIDs, [devID + "271"])
        XCTAssertFalse(dev.releaseDataRemains)
        XCTAssertFalse(dev.items.contains { $0.path.contains("\(bundleID).update-helper") || $0.path.contains("\(bundleID).git-helper") })
        XCTAssertEqual(dev.items.first { $0.path == lib + "/Caches/\(devID).update-helper" }?.group, .diagnostics)
        let release = UninstallScanner(environment: environment()).scan()
        XCTAssertEqual(release.otherBuildIDs, [devID, devID + "271"])
        XCTAssertEqual(release.items.first { $0.path == lib + "/Caches/\(devID).update-helper" }?.bundleIdentifier, devID)
        XCTAssertEqual(release.items.first { $0.path == lib + "/Preferences/\(bundleID).git-helper.plist" }?.group, .diagnostics)
    }

    func testANestedProjectCountsItsBuildFolderOnce() throws {
        try FileManager.default.createDirectory(atPath: project + "/Package/.llmini-build", withIntermediateDirectories: true)
        try Data(repeating: 1, count: 20_000).write(to: URL(fileURLWithPath: project + "/Package/.llmini-build/out"))
        let scan = UninstallScanner(environment: environment(models: [], projects: [project, project + "/Package"])).scan()
        XCTAssertEqual(scan.items.filter { $0.path == project + "/Package/.llmini-build" }.count, 1)
        XCTAssertEqual(scan.bytes(.projectBuildFiles), allocated(project + "/Package/.llmini-build/out"))
    }

    func testModelsInsideTheAppsFolderStayWithItWhenModelsStay() throws {
        let models = support + "/Models", package = support + "/Models/m1"
        try file(support + "/Chats.store"); try file(package + "/weights.bin")
        var environment = environment(models: [models], projects: [])
        environment.modelPackages = [package]
        let scan = UninstallScanner(environment: environment).scan()
        let whole = allocatedFiles(under: support)
        let keep = scan.plan(models: false, projects: false, app: nil, reaper: nil)
        XCTAssertFalse(keep.items.contains { $0.path == support })
        XCTAssertEqual(scan.total(models: false, projects: false), allocated(support + "/Chats.store"))
        let recorder = Recorder()
        XCTAssertEqual(remover(recorder).run(keep).kept, [])
        XCTAssertNotNil(UninstallFileIdentity.read(package + "/weights.bin"))
        XCTAssertTrue(recorder.trashed.contains(support + "/Chats.store"))
        XCTAssertTrue(scan.plan(models: true, projects: false, app: nil, reaper: nil).items.contains { $0.path == support })
        XCTAssertEqual(scan.total(models: true, projects: false), whole)
    }

    func testALinkToADiskThatIsNotMountedIsNotConnected() throws {
        let absent = absentVolume()
        try link(home + "/LinkedProject", to: absent + "/Project")
        XCTAssertFalse(UninstallScanner.volumeConnected(home + "/LinkedProject"))
        let scan = UninstallScanner(environment: environment(models: [], projects: [home + "/LinkedProject"])).scan()
        XCTAssertEqual(scan.projectsNotConnected, [home + "/LinkedProject"])
        let volumes = (try? FileManager.default.contentsOfDirectory(atPath: "/Volumes")) ?? []
        let startup = try XCTUnwrap(volumes.first { UninstallEnvironment.canonical("/Volumes/" + $0) == "/" },
            "no link to the startup disk in the volumes folder")
        XCTAssertTrue(UninstallScanner.volumeConnected("/Volumes/" + startup + "/Users"))
    }

    func testAPreferencesFileThatCannotBeRemovedIsARowInTheNotice() async throws {
        let plist = lib + "/Preferences/\(bundleID).plist"
        try file(support + "/Chats.store"); try file(plist)
        var plan = UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
        plan.app = .init(pid: 4242, seconds: 7, microseconds: 9)
        let (arguments, _) = try writtenPlan(plan)
        let recorder = Recorder()
        var dependencies = helperDependencies(recorder, alive: { _ in false })
        dependencies.remover.delete = { url in
            if url.path.hasSuffix(".plist") { throw CocoaError(.fileWriteNoPermission) }
            try FileManager.default.removeItem(at: url)
        }
        let notice = await UninstallHelperRun.perform(arguments: arguments, dependencies: dependencies)
        XCTAssertEqual(notice.title, "LLMmini is removed, except 1 item")
        XCTAssertEqual(notice.rows.map(\.path), [plist])
        XCTAssertEqual(notice.rows.first?.reason, "Moving it needs an administrator.")
    }

    func testAPreferencesFileWrittenBackBeforeTheNoticeIsRemovedThen() async throws {
        let plist = lib + "/Preferences/\(bundleID).plist"
        try file(support + "/Chats.store"); try file(plist)
        var plan = UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
        plan.app = .init(pid: 4242, seconds: 7, microseconds: 9)
        let (arguments, _) = try writtenPlan(plan)
        let recorder = Recorder()
        var dependencies = helperDependencies(recorder, alive: { _ in false })
        let back = lib + "/Preferences/ByHost/\(bundleID).\(hostID).plist"
        dependencies.settle = { try? Data("back".utf8).write(to: URL(fileURLWithPath: back)) }
        let notice = await UninstallHelperRun.perform(arguments: arguments, dependencies: dependencies)
        XCTAssertEqual(notice.title, "LLMmini is removed")
        XCTAssertNil(UninstallFileIdentity.read(back))
        XCTAssertTrue(recorder.deleted.contains(back))
    }

    // MARK: 4. Not connected and open now

    func testADiskThatIsNotConnectedAndAnOpenBuildStay() throws {
        _ = try seedEverything()
        let missing = absentVolume() + "/Models"
        let environment = environment(models: [root + "/disks/Models", missing], running: [devID])
        let scan = UninstallScanner(environment: environment).scan()
        XCTAssertEqual(scan.modelFolders.first { $0.path == missing }?.status, .notConnected)
        XCTAssertEqual(scan.otherBuildsOpen, [devID])
        let plan = scan.plan(models: true, projects: false, app: nil, reaper: nil)
        let recorder = Recorder()
        let outcome = remover(recorder, running: [devID]).run(plan)
        XCTAssertTrue(outcome.kept.contains(.init(path: missing, group: .models, reason: .notConnected)))
        XCTAssertTrue(outcome.kept.contains(.init(path: lib + "/Application Support/" + devID, group: .otherBuilds, reason: .openNow)))
        XCTAssertNotNil(UninstallFileIdentity.read(lib + "/Application Support/" + devID))
        XCTAssertNotNil(UninstallFileIdentity.read(lib + "/Preferences/\(devID).plist"))
        XCTAssertFalse(recorder.commands.contains(["/usr/bin/defaults", "delete", devID]))
        XCTAssertFalse(FileManager.default.fileExists(atPath: missing))
    }

    func testASkillsFolderOnADiskThatIsNotConnectedStays() throws {
        let gone = absentVolume() + "/Skills"
        try file(support + "/SkillLibraryLocation/selection.json", #"{"current":"\#(gone)","previous":"\#(support)/Skills"}"#)
        let scan = UninstallScanner(environment: environment()).scan()
        XCTAssertEqual(scan.skillsNotConnected, gone)
        let outcome = remover(Recorder()).run(scan.plan(models: false, projects: false, app: nil, reaper: nil))
        XCTAssertTrue(outcome.kept.contains(.init(path: gone, group: .skills, reason: .notConnected)))
    }

    // MARK: 4b. Other builds

    func testOtherBuildsAreAnOptionAndTheSharedItemsStayWhileTheirDataStays() throws {
        _ = try seedEverything()
        let scan = UninstallScanner(environment: environment()).scan()
        XCTAssertEqual(scan.otherBuildIDs, [devID, devID + "271"])
        XCTAssertTrue(scan.sharedRemovable(otherBuilds: true))
        XCTAssertFalse(scan.sharedRemovable(otherBuilds: false))
        let kept = scan.plan(models: false, projects: false, otherBuilds: false, app: nil, reaper: nil)
        XCTAssertFalse(kept.items.contains { $0.group == .otherBuilds || $0.group == .mcp })
        XCTAssertFalse(kept.preferenceDomains.contains(devID))
        XCTAssertFalse(kept.removesSharedSecrets)
        let recorder = Recorder()
        XCTAssertNil(remover(recorder).run(kept).refused)
        for path in [lib + "/Application Support/" + devID, lib + "/Preferences/\(devID).plist",
                     lib + "/Application Support/LLMmini/MCP/servers.json"] {
            XCTAssertNotNil(UninstallFileIdentity.read(path), path)
        }
        let removed = scan.plan(models: false, projects: false, otherBuilds: true, app: nil, reaper: nil)
        XCTAssertTrue(removed.removesSharedSecrets)
        XCTAssertTrue(removed.items.contains { $0.path == lib + "/Application Support/LLMmini/MCP/servers.json" })
        XCTAssertTrue(removed.preferenceDomains.contains(devID))
    }

    func testADeveloperBuildNeverOffersTheReleaseBuildsData() throws {
        try file(support + "/Chats.store", "release chats")
        try file(lib + "/Preferences/\(bundleID).plist")
        try file(lib + "/Caches/\(bundleID)/x")
        try file(C + "/\(bundleID)/x")
        try file(lib + "/Application Support/\(devID)/Chats.store")
        try file(lib + "/Application Support/LLMmini/MCP/servers.json")
        let scan = UninstallScanner(environment: environment(bundle: devID)).scan()
        XCTAssertFalse(scan.items.contains { $0.path.contains("/" + bundleID + "/") || $0.path.hasSuffix("/" + bundleID)
            || $0.path.hasSuffix(bundleID + ".plist") || $0.bundleIdentifier == bundleID }, "\(scan.items.map(\.path))")
        XCTAssertEqual(scan.otherBuildIDs, [])
        // The release build's data remains, so the shared servers and secrets stay.
        XCTAssertFalse(scan.sharedRemovable(otherBuilds: true))
        XCTAssertTrue(scan.releaseDataRemains)
        let plan = scan.plan(models: false, projects: false, app: nil, reaper: nil)
        XCTAssertFalse(plan.preferenceDomains.contains(bundleID))
        XCTAssertFalse(plan.removesSharedSecrets)
        XCTAssertNil(remover(Recorder()).run(plan).refused)
        XCTAssertEqual(try String(contentsOfFile: support + "/Chats.store", encoding: .utf8), "release chats Chats.store")
        XCTAssertNotNil(UninstallFileIdentity.read(lib + "/Application Support/LLMmini/MCP/servers.json"))
        XCTAssertNotNil(UninstallFileIdentity.read(lib + "/Preferences/\(bundleID).plist"))
        XCTAssertNil(UninstallFileIdentity.read(lib + "/Application Support/" + devID))
    }

    func testAnOpenBuildKeepsItsDataTheSharedItemsAndTheTemporaryFolders() throws {
        _ = try seedEverything()
        let scan = UninstallScanner(environment: environment(running: [devID])).scan()
        XCTAssertEqual(scan.otherBuildsOpen, [devID])
        let plan = scan.plan(models: false, projects: false, otherBuilds: true, app: nil, reaper: nil)
        XCTAssertFalse(plan.removesSharedSecrets)
        XCTAssertFalse(plan.items.contains { $0.root == T || $0.group == .mcp })
        let outcome = remover(Recorder(), running: [devID]).run(plan)
        XCTAssertNil(outcome.refused)
        for path in [lib + "/Application Support/" + devID, T + "/LLMmini-scratch", T + "/LLMini-MCP-working",
                     lib + "/Application Support/LLMmini/MCP/servers.json"] {
            XCTAssertNotNil(UninstallFileIdentity.read(path), path)
        }
        XCTAssertNil(UninstallFileIdentity.read(C + "/\(devID)271"))
    }

    // MARK: 4c. Places that stay are named

    func testAModelFolderThatIsTheHomeFolderAndADisconnectedProjectAreShownAsStaying() throws {
        let gone = absentVolume() + "/Project"
        let scan = UninstallScanner(environment: environment(models: [home], projects: [project, gone])).scan()
        XCTAssertTrue(scan.stays.contains(home))
        XCTAssertEqual(scan.projectsNotConnected, [gone])
    }

    func testAFolderDeletedFromAConnectedDiskIsNotListedAsNotConnected() throws {
        let deletedProject = root + "/projects/deleted-long-ago"
        let deletedModels = home + "/Models-deleted"
        let absent = absentVolume()
        try file(support + "/SkillLibraryLocation/selection.json", #"{"current":"\#(home)/SkillsDeleted","previous":"\#(support)/Skills"}"#)
        let scan = UninstallScanner(environment: environment(models: [deletedModels, absent + "/Models"],
            projects: [project, deletedProject, absent + "/Project"])).scan()
        XCTAssertEqual(scan.projectsNotConnected, [absent + "/Project"])
        XCTAssertEqual(scan.modelFolders.map(\.path), [absent + "/Models"])
        XCTAssertEqual(scan.modelFolders.first?.status, .notConnected)
        XCTAssertNil(scan.skillsNotConnected)
        XCTAssertTrue(UninstallScanner.volumeConnected(home))
        XCTAssertFalse(UninstallScanner.volumeConnected(absent + "/x"))
    }

    func testOptionsWithNothingToRemoveAreNotOffered() {
        var scan = UninstallScan(environment: .init(home: home, temporary: T, cache: C, bundlePath: app, bundleIdentifier: bundleID))
        let empty = UninstallSheetContent(scan: scan, models: .constant(false), projects: .constant(false), otherBuilds: .constant(true))
        XCTAssertFalse(empty.offersModels)
        XCTAssertFalse(empty.offersProjects)
        XCTAssertFalse(empty.offersOtherBuilds)
        scan.modelFolders = [.init(path: home + "/Models", bytes: 1, status: .present, sharedWith: nil)]
        scan.projectCount = 2
        let full = UninstallSheetContent(scan: scan, models: .constant(false), projects: .constant(false), otherBuilds: .constant(true))
        XCTAssertTrue(full.offersModels)
        XCTAssertTrue(full.offersProjects)
    }

    // MARK: 4e. Sizes

    private func allocated(_ path: String) -> Int64 {
        var info = stat()
        guard lstat(path, &info) == 0, info.st_mode & S_IFMT == S_IFREG else { return 0 }
        return Int64(info.st_blocks) * 512
    }

    private func allocatedFiles(under folder: String) -> Int64 {
        var total: Int64 = 0
        let walker = FileManager.default.enumerator(atPath: folder)
        while let relative = walker?.nextObject() as? String { total += allocated(folder + "/" + relative) }
        return total
    }

    func testEveryByteIsCountedOnceAndInAllIsTheWholeFixture() throws {
        func big(_ path: String, _ kilobytes: Int) throws {
            try FileManager.default.createDirectory(atPath: (path as NSString).deletingLastPathComponent, withIntermediateDirectories: true)
            try Data(repeating: 7, count: kilobytes * 1_024).write(to: URL(fileURLWithPath: path))
        }
        let shared = lib + "/Application Support/LLMmini/MCP"
        try big(support + "/Chats.store", 40)
        try big(support + "/Unknown/thing.bin", 12)
        try big(support + "/engines/mlx/lib/python.dylib", 900)
        try big(support + "/engines/mlx-selection.json", 1)
        try big(support + "/Diagnostics/run.json", 20)
        try big(shared + "/servers.json", 29)
        try big(shared + "/servers.json.lock", 1)
        try big(lib + "/Preferences/\(bundleID).plist", 14)
        let scan = UninstallScanner(environment: environment(models: [], projects: [])).scan()

        XCTAssertEqual(scan.removedBytes(.chats), allocated(support + "/Chats.store") + allocated(support + "/Unknown/thing.bin"))
        XCTAssertEqual(scan.removedBytes(.engine), allocatedFiles(under: support + "/engines"))
        XCTAssertEqual(scan.removedBytes(.diagnostics), allocated(support + "/Diagnostics/run.json"))
        XCTAssertEqual(scan.removedBytes(.mcp), allocatedFiles(under: shared))
        XCTAssertEqual(scan.removedBytes(.settings), allocated(lib + "/Preferences/\(bundleID).plist"))
        let rows = UninstallScan.listed.reduce(0) { $0 + scan.removedBytes($1) } + scan.removedBytes(.otherBuilds)
        XCTAssertEqual(scan.total(models: false, projects: false), rows)
        XCTAssertEqual(scan.total(models: false, projects: false), allocatedFiles(under: home))
    }

    // MARK: 4f. The helper's own traces

    func testTheHelpersOwnLeftoversAreTheAppsOwnAndGoWhenTheNoticeCloses() throws {
        let helper = UninstallPlan.helperIdentifier(for: bundleID)
        try file(C + "/\(helper)/com.apple.metal/x")
        try file(T + "/\(bundleID).savedState/windows.plist")
        try file(T + "/\(devID).savedState/windows.plist")
        try file(support + "/Chats.store")
        let scan = UninstallScanner(environment: environment()).scan()
        XCTAssertEqual(scan.otherBuildIDs, [devID])
        XCTAssertEqual(scan.items.first { $0.path == C + "/" + helper }?.group, .diagnostics)
        XCTAssertEqual(scan.items.first { $0.path == T + "/\(bundleID).savedState" }?.group, .diagnostics)
        XCTAssertEqual(scan.items.first { $0.path == T + "/\(devID).savedState" }?.group, .otherBuilds)
        let plan = scan.plan(models: false, projects: false, app: nil, reaper: nil)
        let recorder = Recorder()
        let remover = remover(recorder)
        XCTAssertEqual(remover.run(plan).kept, [])
        XCTAssertNil(UninstallFileIdentity.read(C + "/" + helper))

        // While the notice is open the helper writes again; Done removes it, and a settings file that came back.
        try file(C + "/\(helper)/com.apple.metalfe/y")
        try file(lib + "/Saved Application State/\(helper).savedState/windows.plist")
        try file(lib + "/Preferences/\(helper).plist")
        try file(lib + "/Preferences/\(bundleID).plist", "back")
        try file(home + "/Elsewhere/cache/keep", "keep")
        try link(lib + "/Caches/" + helper, to: home + "/Elsewhere/cache")
        try file(C + "/com.example.other/blob")
        remover.finish(plan, ranAt: Date(), own: .init(identifier: helper, home: home, temporary: T, cache: C))
        for path in [C + "/" + helper, lib + "/Saved Application State/\(helper).savedState", lib + "/Preferences/\(helper).plist",
                     lib + "/Preferences/\(bundleID).plist"] {
            XCTAssertNil(UninstallFileIdentity.read(path), path)
        }
        XCTAssertEqual(try FileManager.default.destinationOfSymbolicLink(atPath: lib + "/Caches/" + helper), home + "/Elsewhere/cache")
        XCTAssertEqual(try String(contentsOfFile: home + "/Elsewhere/cache/keep", encoding: .utf8), "keep keep")
        XCTAssertNotNil(UninstallFileIdentity.read(C + "/com.example.other/blob"))
    }

    /// Everything macOS makes for the helper while its notice is open.
    private func helperTraces(_ helper: String) throws -> [String] {
        let paths = [C + "/\(helper)/com.apple.metal/x", C + "/\(helper)/com.apple.metalfe/y", lib + "/Caches/\(helper)/blob",
                     lib + "/HTTPStorages/\(helper)/blob", lib + "/WebKit/\(helper)/blob",
                     lib + "/Saved Application State/\(helper).savedState/windows.plist", T + "/\(helper).savedState/windows.plist",
                     lib + "/Preferences/\(helper).plist"]
        for path in paths { try file(path) }
        return [C + "/" + helper, lib + "/Caches/" + helper, lib + "/HTTPStorages/" + helper, lib + "/WebKit/" + helper,
                lib + "/Saved Application State/\(helper).savedState", T + "/\(helper).savedState", lib + "/Preferences/\(helper).plist"]
    }

    /// An ending wired the way the helper wires it, with a plan the remover
    /// really carried out through `UninstallHelperRun.perform`.
    @MainActor
    private func endingAfterARun(_ recorder: Recorder, ranAt: Date? = nil,
                                 running: RunningSet? = nil) async throws -> (UninstallNoticeEnding, ExitLog) {
        var plan = try basePlan()
        plan.app = .init(pid: 4242, seconds: 7, microseconds: 9)
        XCTAssertTrue(plan.preferenceDomains.contains(bundleID))
        let (arguments, _) = try writtenPlan(plan)
        let ending = UninstallNoticeEnding()
        if let ranAt { ending.now = { ranAt } }
        var dependencies = helperDependencies(recorder, alive: { _ in false })
        if let running { dependencies.remover.runningBundleIDs = { _ in running.ids } }
        dependencies.ran = { ending.ran($0) }
        ending.remover = dependencies.remover
        ending.own = .init(identifier: UninstallPlan.helperIdentifier(for: bundleID), home: home, temporary: T, cache: C)
        let exits = ExitLog()
        ending.exit = { exits.codes.append($0) }
        let notice = await UninstallHelperRun.perform(arguments: arguments, dependencies: dependencies)
        if running == nil { XCTAssertEqual(notice.title, "LLMmini is removed") }
        XCTAssertNotNil(ending.carriedOut)
        return (ending, exits)
    }

    private final class ExitLog { var codes: [Int32] = [] }
    /// Builds that are open, changed by a test between the run and the end of the notice.
    private final class RunningSet: @unchecked Sendable {
        var ids: Set<String>
        init(_ ids: Set<String>) { self.ids = ids }
    }

    /// A copy of the same build was open during the run, so its settings
    /// stayed and the notice said so. It quits before the notice ends: Done
    /// and a Quit from outside still leave its settings alone.
    @MainActor
    func testSettingsAnOpenCopyKeptStayAfterThatCopyQuits() async throws {
        let settings = [lib + "/Preferences/\(bundleID).plist", lib + "/Preferences/ByHost/\(bundleID).\(hostID).plist"]
        for path in settings { try file(path) }
        let running = RunningSet([bundleID])
        let (ending, exits) = try await endingAfterARun(Recorder(), running: running)
        XCTAssertEqual(ending.carriedOut?.preferenceDomains.contains(bundleID), false)
        for path in settings { XCTAssertNotNil(UninstallFileIdentity.read(path), path) }
        running.ids = []
        XCTAssertTrue(ending.workEnded(code: 4))
        ending.end()
        for path in settings { XCTAssertNotNil(UninstallFileIdentity.read(path), path) }
        XCTAssertEqual(ending.applicationShouldTerminate(NSApplication.shared), .terminateCancel)
        XCTAssertEqual(exits.codes, [4, 4])
        for path in settings { XCTAssertNotNil(UninstallFileIdentity.read(path), path) }
    }

    /// Another ticked build was open during the run and kept its settings; it
    /// quits before the notice ends. Only the domains the run removed are
    /// cleared again.
    @MainActor
    func testSettingsOfAnotherBuildOpenDuringTheRunStayAfterItQuits() async throws {
        let dev = [lib + "/Preferences/\(devID).plist", lib + "/Preferences/ByHost/\(devID).\(hostID).plist"]
        for path in dev { try file(path) }
        try file(lib + "/Application Support/\(devID)/Chats.store")
        let running = RunningSet([devID])
        let (ending, exits) = try await endingAfterARun(Recorder(), running: running)
        let carried = try XCTUnwrap(ending.carriedOut)
        XCTAssertTrue(carried.preferenceDomains.contains(bundleID))
        XCTAssertFalse(carried.preferenceDomains.contains(devID))
        running.ids = []
        let own = try settingsWrittenBack()
        XCTAssertTrue(ending.workEnded(code: 4))
        ending.end()
        for path in dev { XCTAssertNotNil(UninstallFileIdentity.read(path), path) }
        for path in own { XCTAssertNil(UninstallFileIdentity.read(path), path) }
        XCTAssertEqual(ending.applicationShouldTerminate(NSApplication.shared), .terminateCancel)
        XCTAssertEqual(exits.codes, [4, 4])
        for path in dev { XCTAssertNotNil(UninstallFileIdentity.read(path), path) }
    }

    /// Settings files cfprefsd writes back as the removed app exits.
    private func settingsWrittenBack() throws -> [String] {
        let paths = [lib + "/Preferences/\(bundleID).plist", lib + "/Preferences/ByHost/\(bundleID).\(hostID).plist"]
        for path in paths { try file(path, "back") }
        return paths
    }

    /// macOS ends the notice with a Quit Apple Event when the person quits it
    /// from the Dock (or logs out), not through Done; AppKit asks the
    /// application's delegate first. Both clear the helper's own traces and
    /// settings written back right after the run.
    @MainActor
    func testAQuitSentToTheNoticeFromOutsideClearsTheHelpersOwnTraces() async throws {
        let helper = UninstallPlan.helperIdentifier(for: bundleID)
        let (ending, exits) = try await endingAfterARun(Recorder())
        XCTAssertTrue(ending.workEnded(code: 0))
        XCTAssertEqual(exits.codes, [])

        var traces = try helperTraces(helper)
        var settings = try settingsWrittenBack()
        ending.end()
        XCTAssertEqual(exits.codes, [0])
        for path in traces + settings { XCTAssertNil(UninstallFileIdentity.read(path), path) }

        traces = try helperTraces(helper)
        settings = try settingsWrittenBack()
        try file(C + "/com.example.other/blob")
        try file(C + "/\(bundleID)/com.apple.metalfe/z")
        XCTAssertEqual(ending.applicationShouldTerminate(NSApplication.shared), .terminateCancel)
        XCTAssertEqual(exits.codes, [0, 0])
        for path in traces + settings { XCTAssertNil(UninstallFileIdentity.read(path), path) }
        XCTAssertNotNil(UninstallFileIdentity.read(C + "/com.example.other/blob"))
        XCTAssertNotNil(UninstallFileIdentity.read(C + "/" + bundleID))
    }

    /// LLMmini installed again while the notice was up, used and quit: its new
    /// settings were made after the run had ended, so neither Done nor a Quit
    /// (a logout) removes them, and they are not named.
    @MainActor
    func testSettingsOfACopyInstalledAfterTheRunStayWhenTheNoticeEnds() async throws {
        let helper = UninstallPlan.helperIdentifier(for: bundleID)
        let ranAt = Date().addingTimeInterval(-(UninstallRemover.comeBackWindow + 60))
        let (ending, exits) = try await endingAfterARun(Recorder(), ranAt: ranAt)
        XCTAssertEqual(ending.ranAt, ranAt)
        XCTAssertTrue(ending.workEnded(code: 0))
        let settings = try settingsWrittenBack()

        var traces = try helperTraces(helper)
        ending.end()
        for path in settings { XCTAssertEqual(try String(contentsOfFile: path, encoding: .utf8), "back " + (path as NSString).lastPathComponent) }
        for path in traces { XCTAssertNil(UninstallFileIdentity.read(path), path) }

        traces = try helperTraces(helper)
        XCTAssertEqual(ending.applicationShouldTerminate(NSApplication.shared), .terminateCancel)
        XCTAssertEqual(exits.codes, [0, 0])
        for path in settings { XCTAssertNotNil(UninstallFileIdentity.read(path), path) }
        for path in traces { XCTAssertNil(UninstallFileIdentity.read(path), path) }

        // The rule itself: a file made before the limit and changed after it stays too.
        let plist = lib + "/Preferences/\(bundleID).plist"
        let plan = try XCTUnwrap(ending.carriedOut)
        XCTAssertEqual(ending.remover.removePreferenceFiles([bundleID], plan: plan, cameBackBy: Date().addingTimeInterval(-1)), [])
        XCTAssertNotNil(UninstallFileIdentity.read(plist))
        XCTAssertEqual(ending.remover.removePreferenceFiles([bundleID], plan: plan, cameBackBy: Date().addingTimeInterval(1)), [])
        XCTAssertNil(UninstallFileIdentity.read(plist))
    }

    /// A logout during the work is answered "later", not refused: the work is
    /// never cut short, and once it is done the helper sweeps and exits once,
    /// with no notice.
    @MainActor
    func testAQuitDuringTheWorkEndsTheHelperOnceTheWorkIsDone() throws {
        let helper = UninstallPlan.helperIdentifier(for: bundleID)
        let ending = UninstallNoticeEnding()
        ending.remover = remover(Recorder())
        ending.own = .init(identifier: helper, home: home, temporary: T, cache: C)
        var exits: [Int32] = []
        ending.exit = { exits.append($0) }
        let traces = try helperTraces(helper)
        XCTAssertEqual(ending.applicationShouldTerminate(NSApplication.shared), .terminateLater)
        XCTAssertTrue(ending.quitPending)
        XCTAssertEqual(exits, [])
        for path in traces { XCTAssertNotNil(UninstallFileIdentity.read(path), path) }

        XCTAssertFalse(ending.workEnded(code: 4))
        XCTAssertEqual(exits, [4])
        for path in traces { XCTAssertNil(UninstallFileIdentity.read(path), path) }
    }

    /// A notice that removed nothing (the app did not finish quitting, a
    /// refused or unreadable plan) was still drawn by the helper, so its own
    /// traces go too; nothing of the plan is touched.
    @MainActor
    func testANoticeThatRemovedNothingStillClearsTheHelpersOwnTraces() async throws {
        XCTAssertNil(UninstallHelperSelf.live(), "only an update helper sweeps its own traces")
        let helper = UninstallPlan.helperIdentifier(for: bundleID)
        var plan = try basePlan()
        plan.app = .init(pid: 4242, seconds: 7, microseconds: 9)
        try file(lib + "/Preferences/\(bundleID).plist")
        let (arguments, _) = try writtenPlan(plan)
        let recorder = Recorder()
        let ending = UninstallNoticeEnding()
        var dependencies = helperDependencies(recorder, alive: { _ in true })
        dependencies.ran = { ending.ran($0) }
        ending.remover = dependencies.remover
        ending.own = .init(identifier: helper, home: home, temporary: T, cache: C)
        var exits: [Int32] = []
        ending.exit = { exits.append($0) }
        let notice = await UninstallHelperRun.perform(arguments: arguments, dependencies: dependencies)
        XCTAssertEqual(notice.title, "LLMmini was not removed")
        XCTAssertNil(ending.carriedOut)
        let traces = try helperTraces(helper)
        XCTAssertTrue(ending.workEnded(code: 4))
        ending.end()
        XCTAssertEqual(exits, [4])
        for path in traces { XCTAssertNil(UninstallFileIdentity.read(path), path) }
        XCTAssertNotNil(UninstallFileIdentity.read(support + "/Chats.store"))
        XCTAssertNotNil(UninstallFileIdentity.read(lib + "/Preferences/\(bundleID).plist"))
        XCTAssertEqual(recorder.trashed, [])
        XCTAssertEqual(recorder.commands, [])

        // Another identifier is never a trace of this helper.
        try file(C + "/\(bundleID)/blob")
        ending.own = .init(identifier: bundleID, home: home, temporary: T, cache: C)
        ending.end()
        XCTAssertNotNil(UninstallFileIdentity.read(C + "/" + bundleID))
    }

    /// The sweep's own roots pass the same checks as a plan's: a cache folder
    /// that is a link, a temporary folder that is the home, and a home of `/`
    /// remove nothing.
    func testTheHelpersSweepRemovesNothingUnderAnUnsafeRootOfItsOwn() throws {
        let helper = UninstallPlan.helperIdentifier(for: bundleID)
        let recorder = Recorder()
        let remover = remover(recorder)
        try file(home + "/Elsewhere/C/\(helper)/blob")
        try link(root + "/var/CL", to: home + "/Elsewhere/C")
        remover.finish(nil, ranAt: nil, own: .init(identifier: helper, home: home, temporary: T, cache: root + "/var/CL"))
        XCTAssertNotNil(UninstallFileIdentity.read(home + "/Elsewhere/C/" + helper))

        try file(home + "/\(helper).savedState/windows.plist")
        remover.finish(nil, ranAt: nil, own: .init(identifier: helper, home: home, temporary: home, cache: C))
        XCTAssertNotNil(UninstallFileIdentity.read(home + "/\(helper).savedState"))

        try file(C + "/\(helper)/blob")
        remover.finish(nil, ranAt: nil, own: .init(identifier: helper, home: "/", temporary: T, cache: C))
        XCTAssertNotNil(UninstallFileIdentity.read(C + "/" + helper))
        XCTAssertEqual(recorder.deleted, [])
    }

    /// The helper has no Dock tile and no menu, and macOS may refuse to make it
    /// the active app: its notice must stay on screen and take a click anyway.
    @MainActor
    func testTheNoticeStaysOnScreenAndReachableWhicheverAppIsActive() {
        let model = UninstallNoticeModel.notRemoved(.unreadable, plan: nil, bundle: .main)
        let panel = UninstallNoticeView.panel(UninstallNoticeView(model: model))
        XCTAssertFalse(panel.hidesOnDeactivate)
        XCTAssertFalse(panel.canHide)
        XCTAssertGreaterThanOrEqual(panel.level.rawValue, NSWindow.Level.floating.rawValue)
        XCTAssertTrue(panel.collectionBehavior.contains(.canJoinAllSpaces))
        XCTAssertTrue(panel.collectionBehavior.contains(.fullScreenAuxiliary))
        XCTAssertTrue(panel.styleMask.contains(.nonactivatingPanel))
        XCTAssertTrue(panel.canBecomeKey)
        XCTAssertFalse(panel.isReleasedWhenClosed)
        XCTAssertFalse(panel.isVisible)
        // The look stays: a borderless-looking titled panel as wide as the notice.
        XCTAssertTrue(panel.styleMask.isSuperset(of: [.titled, .fullSizeContentView]))
        XCTAssertFalse(panel.styleMask.contains(.closable))
        XCTAssertEqual(panel.titleVisibility, .hidden)
        XCTAssertTrue(panel.titlebarAppearsTransparent)
        XCTAssertEqual(panel.contentLayoutRect.width, 340, accuracy: 0.5)
    }

    // MARK: 4d. The words are true

    func testTheFooterAlwaysSaysWhatIsDeletedAndBusyIsNotAnUpdate() {
        XCTAssertEqual(UninstallSheetContent.footerNote(sharedRemovable: true),
                       "Caches, settings and Keychain secrets are deleted. Everything else goes to the Trash.")
        XCTAssertEqual(UninstallSheetContent.footerNote(sharedRemovable: false),
                       "Caches and settings are deleted. Everything else goes to the Trash.")
    }

    // MARK: 4e. The helper is not another running build

    func testTheHelperDoesNotCountItselfAsARunningBuild() throws {
        let own: Int32 = 5000
        let running = UninstallHandoff.otherBundleIDs([(own, bundleID), (5001, devID), (5002, nil)], excluding: [own])
        XCTAssertEqual(running, [devID])
        try file(support + "/Chats.store")
        try file(lib + "/Application Support/\(devID)/Chats.store")
        let plan = UninstallScanner(environment: environment()).scan().plan(models: false, projects: false, app: nil, reaper: nil)
        let recorder = Recorder()
        _ = remover(recorder, running: running).run(plan)
        XCTAssertTrue(recorder.commands.contains(["/usr/bin/defaults", "delete", bundleID]))
        XCTAssertFalse(recorder.commands.contains(["/usr/bin/defaults", "delete", devID]))
        XCTAssertNotNil(UninstallFileIdentity.read(lib + "/Application Support/" + devID))
    }

    // MARK: 5. No silent permanent deletion

    func testAnItemThatCannotGoToTheTrashStaysAndTheNoticeSaysWhy() throws {
        _ = try seedEverything()
        let plan = UninstallScanner(environment: environment()).scan().plan(models: true, projects: false, app: nil, reaper: nil)
        for (failure, reason) in [(CocoaError(.fileWriteNoPermission) as Error, UninstallKeepReason.needsAdministrator),
                                  (CocoaError(.featureUnsupported) as Error, .noTrash),
                                  (NSError(domain: NSPOSIXErrorDomain, code: Int(EBUSY)) as Error, .inUse)] {
            let recorder = Recorder()
            recorder.trashFailure = failure
            let outcome = remover(recorder).run(plan)
            let trashItems = plan.items.filter { $0.kind == .trash }
            for item in trashItems where UninstallFileIdentity.read(item.path) != nil || item.path.hasPrefix(support + "/") {
                XCTAssertFalse(recorder.deleted.contains(item.path), "\(item.path) deleted instead")
            }
            XCTAssertTrue(outcome.kept.contains(.init(path: app, group: .app, reason: reason)))
            XCTAssertNotNil(UninstallFileIdentity.read(app))
            XCTAssertNotNil(UninstallFileIdentity.read(support + "/Chats.store"))
            XCTAssertNotNil(UninstallFileIdentity.read(root + "/disks/Models/model-b"))
            let notice = UninstallNoticeModel.make(outcome: outcome, plan: plan)
            XCTAssertFalse(notice.rows.isEmpty)
            let appRow = try XCTUnwrap(notice.rows.first { $0.name == "LLMmini.app" })
            XCTAssertTrue(appRow.reason.hasPrefix(UninstallNoticeModel.reason(reason, bundle: .main)))
            XCTAssertEqual(notice.rows.filter { $0.name.contains(root + "/disks/Models") }.count, 1)
        }
        XCTAssertEqual(UninstallNoticeModel.reason(.noTrash, bundle: .main), String(localized: "This disk has no Trash. Nothing was deleted."))
    }

    // MARK: 6. Steps through system interfaces

    func testKeychainAndPreferencesAreRemovedThroughTheirInterfaces() throws {
        final class Calls: @unchecked Sendable { var services: [String] = []; var domains: [String] = [] }
        let calls = Calls()
        let removals = UninstallAppRemovals(deleteKeychainService: { calls.services.append($0); return errSecSuccess },
                                            removePreferences: { calls.domains.append($0) })
        removals.run(bundleIdentifier: bundleID)
        XCTAssertEqual(calls.services, ["io.github.abgitdev.llmmini.mcp.environment"])
        XCTAssertEqual(calls.domains, [bundleID])
    }

    func testTheAppRemovesTheSharedSecretsOnlyWhenThePlanSays() {
        final class Calls: @unchecked Sendable { var services: [String] = []; var domains: [String] = [] }
        let calls = Calls()
        let removals = UninstallAppRemovals(deleteKeychainService: { calls.services.append($0); return errSecSuccess },
                                            removePreferences: { calls.domains.append($0) })
        removals.run(bundleIdentifier: devID, removesSharedSecrets: false)
        XCTAssertEqual(calls.services, [])
        XCTAssertEqual(calls.domains, [devID])
    }

    // MARK: 7. A refused Quit removes nothing

    @MainActor
    func testARefusedQuitRunsNoRemovalAndRemovesThePlanFolder() throws {
        final class State { var launch: (@MainActor () -> Void)?; var cancelled: (@MainActor () -> Void)?; var helper: [String]?; var removals = 0; var told = 0 }
        let state = State()
        func handoff(refuse: Bool) -> AppUninstaller.Handoff {
            AppUninstaller.Handoff(
                register: { state.launch = $0; state.cancelled = $1 },
                quit: { if refuse { state.cancelled?() } else { state.launch?() } },
                startHelper: { _, arguments in state.helper = arguments },
                removals: .init(deleteKeychainService: { _ in state.removals += 1; return 0 }, removePreferences: { _ in state.removals += 1 }),
                helperFailed: { XCTFail("the helper started") })
        }
        var plan = try basePlan()
        plan.app = .init(pid: 4242, seconds: 7, microseconds: 9)
        try AppUninstaller.start(plan, handoff: handoff(refuse: true), cancelled: { state.told += 1 })
        XCTAssertEqual(state.removals, 0)
        XCTAssertNil(state.helper)
        XCTAssertEqual(state.told, 1)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: T).filter { $0.hasPrefix("LLMmini-uninstall-") }, [])

        try AppUninstaller.start(plan, handoff: handoff(refuse: false), cancelled: { state.told += 1 })
        XCTAssertEqual(state.removals, 2)
        let arguments = try XCTUnwrap(state.helper)
        XCTAssertEqual(arguments.count, 5)
        XCTAssertEqual(Array(arguments.suffix(3)), ["4242", "7", "9"])
        let written = try JSONDecoder().decode(UninstallPlan.self, from: Data(contentsOf: URL(fileURLWithPath: arguments[1])))
        XCTAssertEqual(written, plan)
        try FileManager.default.removeItem(atPath: (arguments[1] as NSString).deletingLastPathComponent)
    }

    // MARK: 7b. Nothing permanent before the plan is good and the helper runs

    private final class Calls {
        var registered = 0, removals = 0, failures = 0
        var launch: (@MainActor () -> Void)?
    }

    @MainActor
    private func handoff(_ calls: Calls, helperStarts: Bool) -> AppUninstaller.Handoff {
        AppUninstaller.Handoff(
            register: { launch, _ in calls.registered += 1; calls.launch = launch },
            quit: { calls.launch?() },
            startHelper: { _, _ in if !helperStarts { throw CocoaError(.fileNoSuchFile) } },
            removals: .init(deleteKeychainService: { _ in calls.removals += 1; return 0 }, removePreferences: { _ in calls.removals += 1 }),
            helperFailed: { calls.failures += 1 })
    }

    @MainActor
    func testAPlanThatFailsTheHelpersCheckNeverStarts() throws {
        var plan = try basePlan()
        plan.app = .init(pid: 4242, seconds: 7, microseconds: 9)
        plan.externalRoots.append(home)
        plan.items.append(item(home + "/LLMmini-notes.txt", root: home))
        let calls = Calls()
        XCTAssertThrowsError(try AppUninstaller.start(plan, handoff: handoff(calls, helperStarts: true), cancelled: {})) { error in
            XCTAssertEqual(error as? AppUninstaller.StartError, .invalidPlan(.unsafeRoot(home)))
        }
        XCTAssertEqual(calls.registered, 0)
        XCTAssertEqual(calls.removals, 0)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: T).filter { $0.hasPrefix("LLMmini-uninstall-") }, [])
        XCTAssertTrue(UninstallSettingsSection.invalidPlanMessage(.unsafeRoot(home)).contains(home))
    }

    @MainActor
    func testAHelperThatCannotStartLeavesSettingsAndSecretsAlone() throws {
        var plan = try basePlan()
        plan.app = .init(pid: 4242, seconds: 7, microseconds: 9)
        let calls = Calls()
        try AppUninstaller.start(plan, handoff: handoff(calls, helperStarts: false), cancelled: {})
        XCTAssertEqual(calls.removals, 0)
        XCTAssertEqual(calls.failures, 1)
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: T).filter { $0.hasPrefix("LLMmini-uninstall-") }, [])
        XCTAssertNotNil(UninstallFileIdentity.read(support + "/Chats.store"))
    }

    @MainActor
    func testSharedSecretsStayWhenThePlanKeepsThem() throws {
        var plan = try basePlan()
        plan.app = .init(pid: 4242, seconds: 7, microseconds: 9)
        plan.removesSharedSecrets = false
        final class Seen { var services: [String] = []; var domains: [String] = [] }
        let seen = Seen()
        var started = handoff(Calls(), helperStarts: true)
        started.removals = .init(deleteKeychainService: { seen.services.append($0); return 0 }, removePreferences: { seen.domains.append($0) })
        try AppUninstaller.start(plan, handoff: started, cancelled: {})
        XCTAssertEqual(seen.services, [])
        XCTAssertEqual(seen.domains, [bundleID])
        for name in try FileManager.default.contentsOfDirectory(atPath: T) where name.hasPrefix("LLMmini-uninstall-") {
            try FileManager.default.removeItem(atPath: T + "/" + name)
        }
    }

    /// Writes a plan where the app would, and returns the helper's arguments.
    private func writtenPlan(_ plan: UninstallPlan, bytes: Data? = nil) throws -> (arguments: [String], folder: String) {
        let folder = T + "/LLMmini-uninstall-" + UUID().uuidString
        try FileManager.default.createDirectory(atPath: folder, withIntermediateDirectories: false)
        try (bytes ?? JSONEncoder().encode(plan)).write(to: URL(fileURLWithPath: folder + "/plan.json"))
        let app = try XCTUnwrap(plan.app)
        return (["helper", "--uninstall", folder + "/plan.json", String(app.pid), String(app.seconds), String(app.microseconds)], folder)
    }

    private func helperDependencies(_ recorder: Recorder, alive: @escaping (UninstallProcess) -> Bool) -> UninstallHelperRun.Dependencies {
        var dependencies = UninstallHelperRun.Dependencies()
        dependencies.isAlive = alive
        dependencies.parentPID = { 4242 }
        dependencies.deadline = .milliseconds(60)
        dependencies.pause = { try? await Task.sleep(for: .milliseconds(10)) }
        dependencies.remover = remover(recorder)
        dependencies.bundle = { _ in .main }
        dependencies.settle = {}
        return dependencies
    }

    func testTheHelperSaysNotRemovedWhenTheAppDoesNotFinishQuitting() async throws {
        var plan = try basePlan()
        plan.app = .init(pid: 4242, seconds: 7, microseconds: 9)
        let (arguments, folder) = try writtenPlan(plan)
        let recorder = Recorder()
        let notice = await UninstallHelperRun.perform(arguments: arguments, dependencies: helperDependencies(recorder, alive: { _ in true }))
        XCTAssertEqual(notice.title, "LLMmini was not removed")
        XCTAssertEqual(notice.lines.first, "LLMmini did not finish quitting, so its files were not removed.")
        XCTAssertEqual(recorder.trashed + recorder.deleted, [])
        XCTAssertEqual(recorder.commands, [])
        XCTAssertNil(UninstallFileIdentity.read(folder))
        XCTAssertNotNil(UninstallFileIdentity.read(support + "/Chats.store"))
    }

    func testTheHelperSaysNotRemovedForARefusedOrUnreadablePlan() async throws {
        var plan = try basePlan()
        plan.app = .init(pid: 4242, seconds: 7, microseconds: 9)
        plan.externalRoots.append("/")
        let recorder = Recorder()
        let refused = try writtenPlan(plan)
        let notice = await UninstallHelperRun.perform(arguments: refused.arguments, dependencies: helperDependencies(recorder, alive: { _ in false }))
        XCTAssertEqual(notice.title, "LLMmini was not removed")
        XCTAssertNil(notice.primary)
        XCTAssertNil(UninstallFileIdentity.read(refused.folder))
        let unreadable = try writtenPlan(plan, bytes: Data("not a plan".utf8))
        let second = await UninstallHelperRun.perform(arguments: unreadable.arguments, dependencies: helperDependencies(recorder, alive: { _ in false }))
        XCTAssertEqual(second.lines, ["The uninstall plan could not be used, so nothing was removed."])
        XCTAssertNil(UninstallFileIdentity.read(unreadable.folder))
        XCTAssertEqual(recorder.trashed + recorder.deleted, [])
        XCTAssertEqual(recorder.commands, [])
        // The notice reads a refusal even when handed one directly.
        XCTAssertEqual(UninstallNoticeModel.make(outcome: .init(refused: .unsafeRoot("/")), plan: plan).title, "LLMmini was not removed")
    }

    func testTheHelperRemovesAGoodPlanAndItsOwnFolder() async throws {
        var plan = try basePlan()
        plan.app = .init(pid: 4242, seconds: 7, microseconds: 9)
        let (arguments, folder) = try writtenPlan(plan)
        let recorder = Recorder()
        let notice = await UninstallHelperRun.perform(arguments: arguments, dependencies: helperDependencies(recorder, alive: { _ in false }))
        XCTAssertEqual(notice.title, "LLMmini is removed")
        XCTAssertTrue(recorder.trashed.contains(support + "/Chats.store"))
        XCTAssertNil(UninstallFileIdentity.read(folder))
    }

    func testEveryPlannedItemPassesTheRootRule() throws {
        // The app and an update copy directly in the home folder, and a cache folder reached through a link.
        let homeApp = home + "/LLMmini.app"
        try file(homeApp + "/Contents/MacOS/LLMmini")
        let stage = home + "/.LLMmini-update-" + stageID
        try file(stage + "/transaction.json", #"{"bundleIdentifier":"\#(bundleID)"}"#)
        try FileManager.default.removeItem(atPath: lib + "/Caches")
        try file(home + "/Elsewhere/Caches/\(bundleID)/blob")
        try link(lib + "/Caches", to: home + "/Elsewhere/Caches")
        try file(support + "/Chats.store")
        let scan = UninstallScanner(environment: environment(bundlePath: homeApp)).scan()
        XCTAssertFalse(scan.items.contains { $0.path == stage || $0.path == homeApp || $0.root == lib + "/Caches" })
        XCTAssertTrue(scan.stays.contains(stage))
        XCTAssertTrue(scan.stays.contains(lib + "/Caches/" + bundleID))
        let plan = scan.plan(models: true, projects: true, app: nil, reaper: nil)
        XCTAssertNoThrow(try UninstallRemover.live().validate(plan))
        XCTAssertTrue(plan.notConnected.contains { $0.path == homeApp })
    }

    @MainActor
    func testTheDelegateCancelsAnUninstallHandoffWhenTheUserKeepsWorking() throws {
        let delegate = ApplicationDelegate(terminationReplyTimeout: .seconds(2))
        var cancelled = 0, launched = 0
        try delegate.requestTerminationHandoff(purpose: .uninstall, launch: { launched += 1 }, cancelled: { cancelled += 1 })
        XCTAssertThrowsError(try delegate.requestTerminationHandoff(launch: {}, cancelled: {}))
        let previous = ApplicationDelegate.workInProgress
        ApplicationDelegate.workInProgress = { true }
        defer { ApplicationDelegate.workInProgress = previous }
        XCTAssertEqual(delegate.decideTermination { _ in }, .terminateCancel)
        XCTAssertEqual(cancelled, 1)
        XCTAssertEqual(launched, 0)
        XCTAssertFalse(delegate.hasPendingHandoff)
        XCTAssertEqual(QuitRefusal.blockedByOpenRequest(.uninstall).messageKey,
                       "LLMmini stayed open, so nothing was removed. Try again when the work has stopped.")
    }

    // MARK: 8. The helper waits for the exact process

    func testTheHelperAdmitsOnlyThePlansProcessAndWaitsForItAndTheReaper() async throws {
        var plan = try basePlan()
        let appProcess = UninstallProcess(pid: 4242, seconds: 7, microseconds: 9)
        let reaper = UninstallProcess(pid: 4343, seconds: 8, microseconds: 1)
        plan.app = appProcess; plan.reaper = reaper
        XCTAssertEqual(UninstallHandoff.admit(["helper", "--uninstall", "/p/plan.json", "4242", "7", "9"], plan: plan), appProcess)
        XCTAssertNil(UninstallHandoff.admit(["helper", "--uninstall", "/p/plan.json", "4242", "7", "10"], plan: plan))
        XCTAssertNil(UninstallHandoff.admit(["helper", "--uninstall", "/p/plan.json", "4243", "7", "9"], plan: plan))
        XCTAssertNil(UninstallHandoff.admit(["helper", "--uninstall", "plan.json", "4242", "7", "9"], plan: plan))

        final class Clock: @unchecked Sendable { var ticks = 0 }
        let clock = Clock()
        let ended = await UninstallHandoff.waitForExit(of: [appProcess, reaper], alive: {
            $0 == appProcess ? clock.ticks < 2 : clock.ticks < 5
        }, deadline: .seconds(30), pause: { clock.ticks += 1 })
        XCTAssertTrue(ended)
        XCTAssertEqual(clock.ticks, 5)
        let timedOut = await UninstallHandoff.waitForExit(of: [appProcess], alive: { _ in true }, deadline: .milliseconds(50),
            pause: { try? await Task.sleep(for: .milliseconds(10)) })
        XCTAssertFalse(timedOut)
        // The live check knows this process, and no other with its pid.
        let own = try XCTUnwrap(UninstallHandoff.identity(of: getpid()))
        XCTAssertTrue(UninstallHandoff.isAlive(own))
        XCTAssertFalse(UninstallHandoff.isAlive(.init(pid: own.pid, seconds: own.seconds + 1, microseconds: own.microseconds)))
    }

    // MARK: Plan file

    func testThePlanRoundTripsAndTheScanSizesEveryGroup() throws {
        _ = try seedEverything()
        let scan = UninstallScanner(environment: environment()).scan()
        for group in UninstallGroup.allCases {
            XCTAssertTrue(scan.has(group), "\(group)")
        }
        XCTAssertEqual(scan.projectCount, 1)
        XCTAssertEqual(scan.modelFolders.first { $0.path.hasSuffix("/.lmstudio/models") }?.sharedWith, "LM Studio")
        let plan = scan.plan(models: true, projects: true, app: nil, reaper: nil)
        XCTAssertEqual(try JSONDecoder().decode(UninstallPlan.self, from: JSONEncoder().encode(plan)), plan)
        XCTAssertGreaterThan(scan.total(models: true, projects: true), scan.total(models: false, projects: false))
    }

    // MARK: Pictures from the real views

    private func fixtureScan() -> UninstallScan {
        var scan = UninstallScan(environment: .init(home: NSHomeDirectory(), temporary: "/tmp/T", cache: "/tmp/C",
            bundlePath: "/Applications/LLMmini.app", bundleIdentifier: bundleID))
        let sizes: [(UninstallGroup, Int64)] = [(.chats, 14_800_000), (.skills, 152_000), (.settings, 16_000), (.mcp, 32_000),
            (.engine, 389_300_000), (.diagnostics, 112_700_000), (.otherBuilds, 313_100_000), (.app, 98_300_000),
            (.models, 214_600_000_000), (.projectBuildFiles, 1_300_000_000)]
        for (group, bytes) in sizes {
            scan.items.append(.init(path: "/x/\(group)", root: "/x", kind: .trash, group: group, bytes: bytes))
        }
        scan.modelFolders = [
            .init(path: NSHomeDirectory() + "/Models", bytes: 29_200_000_000, status: .present, sharedWith: nil),
            .init(path: "/Volumes/Models SSD/LLM", bytes: 173_400_000_000, status: .present, sharedWith: nil),
            .init(path: NSHomeDirectory() + "/.lmstudio/models", bytes: 12_000_000_000, status: .present, sharedWith: "LM Studio"),
            .init(path: "/Volumes/Archive/Models", bytes: 0, status: .notConnected, sharedWith: nil),
        ]
        scan.projectCount = 4
        scan.otherBuildIDs = [devID]
        scan.skillsFolders = [NSHomeDirectory() + "/Documents/Skills"]
        return scan
    }

    @MainActor
    func testPicturesOfEveryUninstallState() throws {
        let scan = fixtureScan()
        let plan = UninstallPlan(home: NSHomeDirectory(), temporary: "/tmp/T", cache: "/tmp/C", bundleIdentifier: bundleID,
            bundlePath: "/Applications/LLMmini.app",
            items: [.init(path: "/Volumes/Models SSD/LLM/model", root: "/Volumes/Models SSD/LLM", kind: .trash, group: .models, listed: true)])
        let done = UninstallNoticeModel.make(outcome: .init(trashedBytes: 928_400_000), plan: plan)
        let stayed = UninstallNoticeModel.make(outcome: .init(kept: [
            .init(path: "/Applications/LLMmini.app", group: .app, reason: .needsAdministrator),
            .init(path: "/Volumes/Models SSD/LLM/model", group: .models, reason: .noTrash)]), plan: plan)
        XCTAssertEqual(done.title, "LLMmini is removed")
        XCTAssertEqual(stayed.rows.map(\.reason), ["Moving it needs an administrator. Drag it to the Trash in Finder.",
                                                    "This disk has no Trash. Nothing was deleted."])
        XCTAssertEqual(stayed.rows.last?.name, "Models in /Volumes/Models SSD/LLM")
        for dark in [false, true] {
            let suffix = dark ? "dark" : "light"
            try picture(UninstallSettingsSection(open: {}).frame(width: 560), "settings-\(suffix)", dark: dark)
            try picture(UninstallSettingsSection(blockReason: UninstallSettingsSection.blockReason(updating: true, erasingChats: false), open: {})
                .frame(width: 560), "settings-updating-\(suffix)", dark: dark)
            try picture(UninstallSheetContent(scan: scan, models: .constant(false), projects: .constant(false), otherBuilds: .constant(true)),
                "sheet-\(suffix)", dark: dark)
            try picture(UninstallSheetContent(scan: scan, models: .constant(true), projects: .constant(false), otherBuilds: .constant(true)),
                "sheet-models-\(suffix)", dark: dark)
            try picture(UninstallNoticeView(model: done), "notice-\(suffix)", dark: dark)
            try picture(UninstallNoticeView(model: stayed), "notice-stayed-\(suffix)", dark: dark)
        }
    }

    @MainActor
    private func picture(_ view: some View, _ name: String, dark: Bool) throws {
        let root = view.fixedSize(horizontal: false, vertical: true)
            .background(dark ? Color(red: 0.098, green: 0.098, blue: 0.094) : Color(red: 0.98, green: 0.976, blue: 0.965))
            .environment(\.colorScheme, dark ? .dark : .light)
        let host = NSHostingView(rootView: root)
        host.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        host.setFrameSize(host.fittingSize)
        host.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
        attachment.name = "uninstall-" + name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    // MARK: Every language fits

    /// The catalog's text for one key in every language, English first.
    private func translations(_ key: String) throws -> [(language: String, text: String)] {
        let catalog = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("LLMini/Localizable.xcstrings")
        let json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: catalog)) as? [String: Any])
        let entry = try XCTUnwrap((json["strings"] as? [String: Any])?[key] as? [String: Any], key)
        let localizations = entry["localizations"] as? [String: Any] ?? [:]
        var result = [("en", key)]
        for (language, value) in localizations.sorted(by: { $0.key < $1.key }) {
            let unit = (value as? [String: Any])?["stringUnit"] as? [String: Any]
            result.append((language, try XCTUnwrap(unit?["value"] as? String, "\(key) \(language)")))
        }
        XCTAssertEqual(result.count, 19, key)
        return result
    }

    @MainActor
    private func fitting(_ view: some View, width: CGFloat? = nil) -> CGSize {
        let host = NSHostingView(rootView: view.frame(width: width).fixedSize(horizontal: width == nil, vertical: true))
        return host.fittingSize
    }

    /// The footer's note, the privacy line and the button titles are never cut,
    /// in any language: the footer is as tall as its whole note needs, and the
    /// buttons keep their full width beside it.
    @MainActor
    func testTheSheetFooterAndPrivacyLineFitInEveryLanguage() throws {
        let sheet: CGFloat = 500, padding: CGFloat = 16
        let cancel = try translations("Cancel"), uninstall = try translations("Uninstall")
        let permissions = try translations("Permissions in System Settings → Privacy & Security.")
        let link = try translations("Open Privacy & Security")
        for note in [try translations("Caches, settings and Keychain secrets are deleted. Everything else goes to the Trash."),
                     try translations("Caches and settings are deleted. Everything else goes to the Trash.")] {
            for (index, (language, text)) in note.enumerated() {
                let buttons = HStack(spacing: 10) {
                    LLMiniSecondaryButton(title: cancel[index].text, action: {})
                    LLMiniSecondaryButton(title: uninstall[index].text, action: {})
                }
                let buttonsWidth = fitting(buttons).width
                let column = sheet - 2 * padding - 10 - buttonsWidth
                XCTAssertGreaterThan(column, 120, "\(language): the buttons leave no room for the note")
                let noteHeight = fitting(Text(text).font(LLMiniType.caption), width: column).height
                let footer = LLMiniSheetFooter(note: text) {
                    LLMiniSecondaryButton(title: cancel[index].text, action: {})
                    LLMiniSecondaryButton(title: uninstall[index].text, action: {})
                }
                let footerHeight = fitting(footer, width: sheet).height
                XCTAssertGreaterThanOrEqual(footerHeight + 0.5, noteHeight + 24, "\(language): the note is cut")
            }
        }
        for index in permissions.indices {
            let line = HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(permissions[index].text).font(LLMiniType.caption).fixedSize()
                Text(link[index].text).font(LLMiniType.caption).fixedSize()
            }
            let lineWidth = fitting(line).width
            let available = sheet - 2 * padding - 13
            if lineWidth > available {
                // ViewThatFits puts the link on its own line, and each part fits there.
                XCTAssertLessThanOrEqual(fitting(Text(link[index].text).font(LLMiniType.caption).fixedSize()).width, available,
                    permissions[index].language)
            }
        }
        for language in ["de", "ru"] {
            let index = try XCTUnwrap(cancel.firstIndex { $0.language == language })
            let note = try translations("Caches, settings and Keychain secrets are deleted. Everything else goes to the Trash.")[index].text
            try picture(LLMiniSheetFooter(note: note) {
                LLMiniSecondaryButton(title: cancel[index].text, action: {})
                LLMiniSecondaryButton(title: uninstall[index].text, action: {})
            }.frame(width: sheet), "footer-\(language)", dark: false)
        }
    }

    func testSettingsSearchFindsUninstall() {
        for query in ["uninstall", "remove", "trash", "Uninstall LLMmini"] {
            XCTAssertEqual(SettingsView.Section.allCases.filter { $0.searchTerms.localizedCaseInsensitiveContains(query) }.contains(.privacy), true, query)
        }
    }

    func testUninstallIsOffWhileAnUpdateInstallsOrChatsAreErased() {
        XCTAssertEqual(UninstallSettingsSection.blockReason(updating: true, erasingChats: false), "Wait until the update is installed.")
        XCTAssertEqual(UninstallSettingsSection.blockReason(updating: false, erasingChats: true), "Wait until the chats are erased.")
        XCTAssertNil(UninstallSettingsSection.blockReason(updating: false, erasingChats: false))
    }
}
