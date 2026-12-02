import Foundation
import Darwin
import CoreGraphics
import CoreText
import MLXLMCommon
import XCTest
@testable import LLMini

/// Policy fixtures need typed defaults behavior without registering a suite or
/// touching cfprefsd. Persisted-restart tests use their own explicitly cleaned suite.
final class MemoryOnlyTestDefaults: UserDefaults, @unchecked Sendable {
    private let valuesLock = NSLock()
    private var values: [String: Any] = [:]
    private var registered: [String: Any] = [:]

    init(values: [String: Any] = [:]) {
        self.values = values
        super.init(suiteName: nil)!
    }
    override func object(forKey key: String) -> Any? { valuesLock.withLock { values[key] ?? registered[key] } }
    override func set(_ value: Any?, forKey key: String) { valuesLock.withLock { values[key] = value } }
    override func set(_ value: Bool, forKey key: String) { set(value as Any, forKey: key) }
    override func set(_ value: Int, forKey key: String) { set(value as Any, forKey: key) }
    override func set(_ value: Float, forKey key: String) { set(value as Any, forKey: key) }
    override func set(_ value: Double, forKey key: String) { set(value as Any, forKey: key) }
    override func removeObject(forKey key: String) { set(nil, forKey: key) }
    override func register(defaults: [String: Any]) { valuesLock.withLock { registered.merge(defaults) { _, new in new } } }
    override func bool(forKey key: String) -> Bool { (object(forKey: key) as? NSNumber)?.boolValue ?? false }
    override func integer(forKey key: String) -> Int { (object(forKey: key) as? NSNumber)?.intValue ?? 0 }
    override func float(forKey key: String) -> Float { (object(forKey: key) as? NSNumber)?.floatValue ?? 0 }
    override func double(forKey key: String) -> Double { (object(forKey: key) as? NSNumber)?.doubleValue ?? 0 }
    override func string(forKey key: String) -> String? { object(forKey: key) as? String }
    override func data(forKey key: String) -> Data? { object(forKey: key) as? Data }
    override func array(forKey key: String) -> [Any]? { object(forKey: key) as? [Any] }
    override func dictionary(forKey key: String) -> [String: Any]? { object(forKey: key) as? [String: Any] }
    override func stringArray(forKey key: String) -> [String]? { object(forKey: key) as? [String] }
    override func dictionaryRepresentation() -> [String: Any] { valuesLock.withLock { registered.merging(values) { _, new in new } } }
    override func persistentDomain(forName name: String) -> [String: Any]? { nil }
    override func removePersistentDomain(forName name: String) {}
}

/// Explicit test artifacts belong to the repository, independent of Darwin's
/// system-managed temporary directory. Initialization has no system-temp fallback.
enum TestFixtureDirectory {
    /// Every test process gets its own directory. Tests run in parallel host
    /// processes, so a run may only ever delete what it created itself.
    static let root: URL = {
        do {
            let shared = try prepareRoot()
            let run = shared.appendingPathComponent(
                "run-\(ProcessInfo.processInfo.processIdentifier)-\(UUID().uuidString.prefix(8))",
                isDirectory: true)
            try FileManager.default.createDirectory(at: run, withIntermediateDirectories: false)
            sweepAbandonedRuns(in: shared)
            return run
        } catch {
            preconditionFailure("Cannot prepare repository .local/fixtures: \(error)")
        }
    }()

    enum ProcessStatus: Equatable, Sendable { case running, gone, unknown }

    static func processStatus(_ pid: Int32) -> ProcessStatus {
        if Darwin.kill(pid, 0) == 0 { return .running }
        return errno == ESRCH ? .gone : .unknown
    }

    /// SwiftData may keep SQLite handles beyond testBundleDidFinish. Files stay
    /// until a later host observes both an old creation date and a proven-dead
    /// owning PID. EPERM, PID reuse, malformed names and retained evidence stay.
    static func sweepAbandonedRuns(in shared: URL, olderThan age: TimeInterval = 86_400,
                                  processStatus: (Int32) -> ProcessStatus = TestFixtureDirectory.processStatus) {
        let keys: [URLResourceKey] = [.creationDateKey, .isDirectoryKey, .isSymbolicLinkKey]
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: shared, includingPropertiesForKeys: keys, options: [.skipsHiddenFiles]
        ) else { return }
        for entry in entries where entry.lastPathComponent.hasPrefix("run-") {
            let parts = entry.lastPathComponent.split(separator: "-", omittingEmptySubsequences: false)
            guard parts.count == 3, parts[0] == "run", let pid = Int32(parts[1]), pid > 0,
                  parts[2].count == 8, parts[2].utf8.allSatisfy({
                      (48...57).contains($0) || (65...70).contains($0) || (97...102).contains($0)
                  }), let values = try? entry.resourceValues(forKeys: Set(keys)),
                  values.isDirectory == true,
                  values.isSymbolicLink != true,
                  let created = values.creationDate,
                  Date().timeIntervalSince(created) > age,
                  !FileManager.default.fileExists(atPath: entry.appendingPathComponent(".retain-fixtures").path),
                  processStatus(pid) == .gone
            else { continue }
            try? FileManager.default.removeItem(at: entry)
        }
    }

    static func prepareRoot() throws -> URL {
        let repository = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .standardizedFileURL.resolvingSymlinksInPath()
        let repositoryFD = repository.path.withCString {
            Darwin.open($0, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        }
        guard repositoryFD >= 0 else { throw currentPOSIXError() }
        defer { Darwin.close(repositoryFD) }
        let localFD = try openOrCreateDirectory(".local", relativeTo: repositoryFD)
        defer { Darwin.close(localFD) }
        let fixturesFD = try openOrCreateDirectory("fixtures", relativeTo: localFD)
        defer { Darwin.close(fixturesFD) }
        let expected = repository.appendingPathComponent(".local", isDirectory: true)
            .appendingPathComponent("fixtures", isDirectory: true).standardizedFileURL
        let canonical = expected.resolvingSymlinksInPath()
        guard canonical.path == expected.path else { throw POSIXError(.ELOOP) }
        return canonical
    }

    private static func openOrCreateDirectory(_ name: String, relativeTo parent: Int32) throws -> Int32 {
        let creation = name.withCString { Darwin.mkdirat(parent, $0, 0o700) }
        guard creation == 0 || errno == EEXIST else { throw currentPOSIXError() }
        // Descriptor-relative operations never follow a .local/fixtures symlink
        // into another location, including when an existing component is unsafe.
        let descriptor = name.withCString {
            Darwin.openat(parent, $0, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
        }
        guard descriptor >= 0 else { throw currentPOSIXError() }
        return descriptor
    }

    private static func currentPOSIXError() -> POSIXError {
        POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
    }
}

private actor MLXDispatchMutationEpoch {
    private var value: UInt64 = 0

    func current() -> UInt64 { value }

    func advance() {
        value &+= 1
    }
}

final class TestTargetSmokeTests: XCTestCase {
    func testBuild293PolicyDefaultsStayInMemoryAndRegistrationSurvivesRemovingAnOverride() {
        let first = MemoryOnlyTestDefaults(), second = MemoryOnlyTestDefaults()
        first.register(defaults: ["window": 8192, "enabled": true])
        first.set(32768, forKey: "window"); first.set(0.42, forKey: "temperature")
        first.set(["model": 65536], forKey: "choices")
        XCTAssertEqual(first.integer(forKey: "window"), 32768)
        XCTAssertEqual(first.double(forKey: "temperature"), 0.42)
        XCTAssertTrue(first.bool(forKey: "enabled"))
        XCTAssertEqual(first.dictionary(forKey: "choices")?["model"] as? Int, 65536)
        first.removeObject(forKey: "window")
        XCTAssertEqual(first.integer(forKey: "window"), 8192)
        XCTAssertNil(first.persistentDomain(forName: "policy-only-fixture"))
        XCTAssertTrue(second.dictionaryRepresentation().isEmpty)
    }

    func testEachRunOwnsItsOwnFixtureDirectory() throws {
        let run = TestFixtureDirectory.root
        XCTAssertTrue(run.lastPathComponent.hasPrefix("run-"), run.lastPathComponent)
        XCTAssertTrue(run.lastPathComponent.contains("-\(ProcessInfo.processInfo.processIdentifier)-"),
                      "A parallel host must not be able to claim another run's directory")
        XCTAssertEqual(run.deletingLastPathComponent().lastPathComponent, "fixtures")
        var isDirectory: ObjCBool = false
        XCTAssertTrue(FileManager.default.fileExists(atPath: run.path, isDirectory: &isDirectory))
        XCTAssertTrue(isDirectory.boolValue)
    }

    func testSweepRemovesOnlyAbandonedRunDirectories() throws {
        let shared = TestFixtureDirectory.root.appendingPathComponent("Sweep-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: shared, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: shared) }
        let abandoned = shared.appendingPathComponent("run-999999-abcdef12")
        let live = shared.appendingPathComponent("run-\(ProcessInfo.processInfo.processIdentifier)-00000000")
        let seeded = shared.appendingPathComponent("test-models")
        for url in [abandoned, live, seeded] {
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        }

        // Nothing here is a day old yet, so nothing is swept.
        TestFixtureDirectory.sweepAbandonedRuns(in: shared)
        for url in [abandoned, live, seeded] {
            XCTAssertTrue(FileManager.default.fileExists(atPath: url.path), url.lastPathComponent)
        }

        TestFixtureDirectory.sweepAbandonedRuns(in: shared, olderThan: -1, processStatus: {
            $0 == ProcessInfo.processInfo.processIdentifier ? .running : .gone
        })
        XCTAssertFalse(FileManager.default.fileExists(atPath: abandoned.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: live.path), "An old but live host may still own SQLite handles")
        XCTAssertTrue(FileManager.default.fileExists(atPath: seeded.path),
                      "Seeded assets are not run directories and are never swept")
    }

    func testSweepPreservesUnknownProcessesMalformedNamesAndRetainedEvidence() throws {
        let shared = TestFixtureDirectory.root.appendingPathComponent("PreservedSweep-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: shared, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: shared) }
        let unknown = shared.appendingPathComponent("run-999998-abcdef12")
        let retained = shared.appendingPathComponent("run-999997-abcdef12")
        let malformed = shared.appendingPathComponent("run-not-an-owned-pid")
        for url in [unknown, retained, malformed] {
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        }
        try Data().write(to: retained.appendingPathComponent(".retain-fixtures"))
        TestFixtureDirectory.sweepAbandonedRuns(in: shared, olderThan: -1,
            processStatus: { $0 == 999998 ? .unknown : .gone })
        for url in [unknown, retained, malformed] {
            XCTAssertTrue(FileManager.default.fileExists(atPath: url.path), url.lastPathComponent)
        }
    }


    @MainActor
    func testStoreOpeningKeepsSuccessfulPrimaryAndExistingUnavailableFallback() throws {
        XCTAssertEqual(try AppChatStoreOpening.open(primary: { "local" }, fallback: { _ in
            XCTFail("A healthy primary store must not open a fallback")
            return "unexpected"
        }), "local")
        let failure = NSError(domain: "StoreFixture", code: 1, userInfo: [NSLocalizedDescriptionKey: "PRIMARY_ONLY"])
        XCTAssertEqual(try AppChatStoreOpening.open(primary: { () throws -> String in throw failure },
            fallback: { reason in
                XCTAssertTrue(reason.contains("PRIMARY_ONLY"))
                return "existing unavailable-store behavior"
            }), "existing unavailable-store behavior")
    }

    @MainActor
    func testDoubleStoreOpeningFailureReturnsAnErrorInsteadOfTerminatingHost() {
        let primary = NSError(domain: "StoreFixture", code: 1, userInfo: [NSLocalizedDescriptionKey: "PRIMARY_FIXTURE"])
        let fallback = NSError(domain: "StoreFixture", code: 2, userInfo: [NSLocalizedDescriptionKey: "FALLBACK_FIXTURE"])
        XCTAssertThrowsError(try AppChatStoreOpening.open(primary: { () throws -> String in throw primary },
            fallback: { reason in
                XCTAssertTrue(reason.contains("PRIMARY_FIXTURE"))
                throw fallback
            })) { error in
                XCTAssertTrue(error.localizedDescription.contains("PRIMARY_FIXTURE"))
                XCTAssertTrue(error.localizedDescription.contains("FALLBACK_FIXTURE"))
            }
    }

    func testTestTargetCanImportAppModule() {
        XCTAssertTrue(true)
    }

    func testExplicitTestFixtureDirectoryUsesRepositoryFixtures() throws {
        let fileManager = FileManager.default
        let repository = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent()
            .standardizedFileURL.resolvingSymlinksInPath()
        let localRoot = repository.appendingPathComponent(".local", isDirectory: true)
        let expectedRoot = localRoot.appendingPathComponent("fixtures", isDirectory: true)
            .standardizedFileURL.resolvingSymlinksInPath()
        let rawTMPDIR = ProcessInfo.processInfo.environment["TMPDIR"] ?? "<unset>"
        let systemTemporaryRoot = fileManager.temporaryDirectory
            .standardizedFileURL.resolvingSymlinksInPath()
        let fixtureRoot = try TestFixtureDirectory.prepareRoot()
        let diagnostic = "fixture root=\(fixtureRoot.path); expected=\(expectedRoot.path); Foundation system temporaryDirectory=\(systemTemporaryRoot.path); TMPDIR=\(rawTMPDIR)"
        print("[TestTargetSmoke] \(diagnostic). Foundation remains system-managed; explicit test artifacts use TestFixtureDirectory.")
        guard fixtureRoot.path == expectedRoot.path,
              fixtureRoot.pathComponents.starts(with: localRoot.pathComponents) else {
            return XCTFail("Explicit fixtures must remain in repository .local/fixtures. \(diagnostic)")
        }
        // This run writes into its own directory inside that shared root.
        XCTAssertEqual(TestFixtureDirectory.root.deletingLastPathComponent().path, fixtureRoot.path)
        XCTAssertTrue(TestFixtureDirectory.root.lastPathComponent.hasPrefix("run-"))

        let ownedFixture = TestFixtureDirectory.root.appendingPathComponent(
            "HostedTemporaryDirectory-\(UUID().uuidString)", isDirectory: true
        )
        guard ownedFixture.path.withCString({ Darwin.mkdir($0, 0o700) }) == 0 else {
            return XCTFail("Could not exclusively create the owned fixture (errno \(errno)). \(diagnostic)")
        }
        do {
            defer { XCTAssertNoThrow(try fileManager.removeItem(at: ownedFixture)) }
            let probe = ownedFixture.appendingPathComponent("probe.txt")
            let bytes = Data("Synthetic hosted temporary-directory probe\n".utf8)
            try bytes.write(to: probe, options: .withoutOverwriting)
            XCTAssertEqual(try Data(contentsOf: probe), bytes)
        }
        XCTAssertFalse(fileManager.fileExists(atPath: ownedFixture.path))
    }

    #if DEBUG
    func testExplicitFilesystemSandboxRequiresOptedInTestHost() throws {
        let key = "LLMINI_TEST_FS_SANDBOX_PROFILE", path = "/synthetic/test-profile.sb"
        var reads = 0
        for environment in [[key: path], [key: path, "LLMINI_TEST_HOST": "1"],
            [key: path, "LLMINI_TEST_PREF_ISOLATION": "1"]] {
            XCTAssertNil(try AppLaunchPolicy.testIsolationProfile(environment: environment) { _ in
                reads += 1
                return "unused"
            })
        }
        XCTAssertEqual(reads, 0)
        let profile = "(version 1)(allow default)(deny file-write*)"
        let selected = try AppLaunchPolicy.testIsolationProfile(environment: [key: path,
            "LLMINI_TEST_HOST": "1", "LLMINI_TEST_PREF_ISOLATION": "1"]) { requested in
                XCTAssertEqual(requested, path)
                reads += 1
                return profile
            }
        XCTAssertEqual(selected, profile)
        XCTAssertEqual(reads, 1)
    }

    func testExplicitFilesystemSandboxFailureCannotFallBackToPreferenceOnly() throws {
        enum Failure: Error { case unreadable }
        let environment = ["LLMINI_TEST_HOST": "1", "LLMINI_TEST_PREF_ISOLATION": "1",
            "LLMINI_TEST_FS_SANDBOX_PROFILE": "/synthetic/missing-profile.sb"]
        XCTAssertThrowsError(try AppLaunchPolicy.testIsolationProfile(environment: environment) { _ in
            throw Failure.unreadable
        })
        XCTAssertThrowsError(try AppLaunchPolicy.testIsolationProfile(environment: environment) { _ in " \n" })
        let preferenceOnly = try AppLaunchPolicy.testIsolationProfile(environment: [
            "LLMINI_TEST_HOST": "1", "LLMINI_TEST_PREF_ISOLATION": "1"]) { _ in
                XCTFail("No explicit filesystem profile was requested")
                return ""
            }
        XCTAssertTrue(preferenceOnly?.contains("deny user-preference-write") == true)
    }

    func testDebugSandboxBootstrapPrecedesApplicationMain() throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let source = try String(contentsOf: root.appendingPathComponent("LLMini/App/LLMiniApp.swift"), encoding: .utf8)
        let entry = try XCTUnwrap(source.range(of: "enum LLMiniEntryPoint"))
        let bootstrap = try XCTUnwrap(source.range(of: "AppLaunchPolicy.testIsolationProfile(",
            range: entry.upperBound..<source.endIndex))
        let install = try XCTUnwrap(source.range(of: "initializeTestPreferenceIsolation(",
            range: bootstrap.upperBound..<source.endIndex))
        let application = try XCTUnwrap(source.range(of: "LLMiniApp.main()", range: install.upperBound..<source.endIndex))
        XCTAssertLessThan(bootstrap.lowerBound, install.lowerBound)
        XCTAssertLessThan(install.lowerBound, application.lowerBound)
        XCTAssertTrue(source[install.upperBound..<application.lowerBound].contains("preconditionFailure"))
    }
    #endif

    func testHostedTestDetectionDoesNotTreatOrdinaryDebugLaunchAsTesting() {
        XCTAssertFalse(AppLaunchPolicy.isIsolatedTestHost(environment: [:]))
        XCTAssertFalse(AppLaunchPolicy.isIsolatedTestHost(environment: [
            "LLMINI_TEST_HOST": "0",
            "CONFIGURATION": "Debug",
            "DYLD_INSERT_LIBRARIES": "/tmp/ordinary-debug-library.dylib",
            "XCTestConfigurationFilePath": "",
            "XCTestBundlePath": "",
            "XCTestSessionIdentifier": "",
            "XCInjectBundle": "",
        ]))
    }

    func testHostedTestDetectionUsesExplicitFlagAndXCTestFallbackInEveryConfiguration() {
        for configuration in ["Debug", "Release"] {
            XCTAssertTrue(AppLaunchPolicy.isIsolatedTestHost(environment: [
                "LLMINI_TEST_HOST": "1",
                "CONFIGURATION": configuration,
            ]))
            for key in [
                "XCTestConfigurationFilePath",
                "XCTestBundlePath",
                "XCTestSessionIdentifier",
                "XCInjectBundle",
            ] {
                // A disabled/missing explicit flag cannot override evidence
                // that XCTest is launching the host through another route.
                XCTAssertTrue(AppLaunchPolicy.isIsolatedTestHost(environment: [
                    "LLMINI_TEST_HOST": "0",
                    "CONFIGURATION": configuration,
                    key: "test-host-fixture",
                ]), key)
            }
        }
    }

    @MainActor
    func testActualHostedTestProcessCannotInitializeProductionServices() {
        let environment = ProcessInfo.processInfo.environment
        XCTAssertTrue(AppLaunchPolicy.isIsolatedTestHost(environment: environment))
        var productionInitializations = 0
        let services = AppLaunchPolicy.makeProductionServicesIfAllowed(
            environment: environment,
            factory: {
                productionInitializations += 1
                return "production"
            }
        )
        XCTAssertNil(services)
        XCTAssertEqual(productionInitializations, 0)
    }

    @MainActor
    func testHostedTestLaunchNeverInvokesProductionServiceFactory() {
        var productionInitializations = 0
        for environment in [
            ["LLMINI_TEST_HOST": "1"],
            ["XCTestConfigurationFilePath": "/tmp/fixture.xctestconfiguration"],
            ["XCTestBundlePath": "/tmp/fixture.xctest", "CONFIGURATION": "Release"],
        ] {
            let services = AppLaunchPolicy.makeProductionServicesIfAllowed(
                environment: environment,
                factory: {
                    productionInitializations += 1
                    return "production"
                }
            )
            XCTAssertNil(services)
            XCTAssertEqual(productionInitializations, 0)
        }
        let ordinary = AppLaunchPolicy.makeProductionServicesIfAllowed(
            environment: [:],
            factory: {
                productionInitializations += 1
                return "production"
            }
        )
        XCTAssertEqual(ordinary, "production")
        XCTAssertEqual(productionInitializations, 1)
    }

    @MainActor
    func testFilesystemToolboxCannotBypassDedicatedSafeShellProvider() async throws {
        let toolNames: [String] = AgentToolbox.toolSpecs.compactMap { spec in
            guard
                let function = spec["function"] as? [String: any Sendable],
                let name = function["name"] as? String
            else {
                return nil
            }
            return name
        }

        XCTAssertEqual(
            toolNames,
            ["read_file", "read_files", "write_file", "edit_file", "search", "api_reference", "ask_user"]
        )

        let toolbox = AgentToolbox(
            root: TestFixtureDirectory.root,
            requestApproval: { _, _ in
                XCTFail("Filesystem toolbox must not request command approval")
                return false
            },
            onEvent: { _, _, _, _ in }
        )

        let result = try await toolbox.dispatch(
            name: "run_command",
            arguments: [:]
        )

        XCTAssertEqual(result, "Error: unknown tool run_command")
    }

    @MainActor
    func testAllEditToolsReturnCommittedRegionBeyondFormerReadLimit() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("EditFeedback-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let initial = "old\n" + String(repeating: "context line\n", count: 7000)
        let url = root.appendingPathComponent("source.txt")
        try Data(initial.utf8).write(to: url)
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        for (tool, old, new) in [("patch", "old", "patched"), ("edit_file", "patched", "edited")] {
            let result = try await toolbox.dispatch(name: tool, arguments: ["path": .string("source.txt"),
                "old_string": .string(old), "new_string": .string(new)])
            XCTAssertTrue(result.contains("1 | \(new)"), result)
            XCTAssertTrue(try String(contentsOf: url, encoding: .utf8).hasPrefix(new + "\n"))
        }
        let replaced = try await toolbox.dispatch(name: "replace_file_lines", arguments: ["path": .string("source.txt"),
            "start_line": .int(1), "end_line": .int(1), "expected_first_line": .string("edited"), "new_text": .string("replaced")])
        XCTAssertTrue(replaced.contains("1 | replaced"), replaced)
        XCTAssertTrue(try String(contentsOf: url, encoding: .utf8).hasPrefix("replaced\n"))
    }

    @MainActor
    func testApprovedDirectEditPublishesRollbackCheckpoint() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("CheckpointSink-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("before".utf8).write(to: root.appendingPathComponent("note.txt"))
        var checkpoint: (String, Data?, Data)?
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in },
            onFileCheckpoint: { path, previous, resulting in
                checkpoint = (path, previous, resulting)
            }
        )

        let result = try await toolbox.dispatch(
            name: "edit_file",
            arguments: [
                "path": .string("note.txt"),
                "old_string": .string("before"),
                "new_string": .string("after"),
            ]
        )

        XCTAssertTrue(result.hasPrefix("OK:"), result)
        XCTAssertEqual(checkpoint?.0, "note.txt")
        XCTAssertEqual(checkpoint?.1, Data("before".utf8))
        XCTAssertEqual(checkpoint?.2, Data("after".utf8))
        XCTAssertTrue(result.contains("1 | after"))
    }

    @MainActor
    func testAgentRouterContainsOnlyAvailableLocalTools() async throws {
        let agent = AgentToolbox(
            root: TestFixtureDirectory.root,
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )
        let router = AgentToolRouter(agent: agent, git: nil)
        let toolNames: [String] = router.toolSpecs.compactMap { spec in
            guard
                let function = spec["function"] as? [String: any Sendable],
                let name = function["name"] as? String
            else { return nil }
            return name
        }

        XCTAssertEqual(
            toolNames,
            ["read_file", "read_files", "write_file", "edit_file", "search", "api_reference", "ask_user"]
        )
    }

    func testGGUFToolProtocolParsesJSONAndATEMCalls() throws {
        let json = #"<llmini_tool_call>{"name":"read_file","arguments":{"path":"Sources/App.swift"}}</llmini_tool_call>"#
        let jsonCall = try XCTUnwrap(GGUFToolProtocol.calls(in: json).first)
        XCTAssertEqual(jsonCall.function.name, "read_file")
        XCTAssertEqual(jsonCall.function.arguments["path"], .string("Sources/App.swift"))

        let atem = """
            <atem:function_calls>
            <atem:invoke name="write_file">
            <atem:parameter name="path">notes.json</atem:parameter>
            <atem:parameter name="content">{"ok":true}</atem:parameter>
            </atem:invoke>
            </atem:function_calls>
            """
        let atemCall = try XCTUnwrap(GGUFToolProtocol.calls(in: atem).first)
        XCTAssertEqual(atemCall.function.name, "write_file")
        XCTAssertEqual(atemCall.function.arguments["path"], .string("notes.json"))
        XCTAssertEqual(
            atemCall.function.arguments["content"],
            .object(["ok": .bool(true)])
        )
    }

    func testGGUFToolProtocolRejectsUntaggedAndUnsafeCalls() {
        XCTAssertTrue(GGUFToolProtocol.calls(
            in: #"{"name":"read_file","arguments":{"path":"secret"}}"#
        ).isEmpty)
        XCTAssertTrue(GGUFToolProtocol.calls(
            in: #"<llmini_tool_call>{"name":"../read_file","arguments":{}}</llmini_tool_call>"#
        ).isEmpty)
    }

    func testGGUFATEMArgumentsPreserveJSONScalarTypes() throws {
        let fixtures: [(String, JSONValue)] = [
            ("0", .int(0)), ("1", .int(1)), ("2", .int(2)),
            ("-1", .int(-1)), ("true", .bool(true)), ("false", .bool(false)),
            ("null", .null), ("1.5", .double(1.5)),
            (#""1""#, .string("1")), (#""true""#, .string("true")),
            (#""null""#, .string("null")), (#""line\nnext""#, .string("line\nnext")),
        ]
        for (payload, expected) in fixtures {
            let output = """
                <atem:function_calls><atem:invoke name="probe">
                <atem:parameter name="value">\(payload)</atem:parameter>
                </atem:invoke></atem:function_calls>
                """
            let calls = GGUFToolProtocol.calls(in: output)
            XCTAssertEqual(calls.count, 1, payload)
            XCTAssertEqual(calls.first?.function.arguments["value"], expected, payload)
        }
    }

    func testGGUFATEMArgumentsPreserveNestedJSONTypes() throws {
        let output = #"""
            <atem:function_calls><atem:invoke name="probe">
            <atem:parameter name="payload">{"zero":0,"one":1,"array":[0,1,2,true,false,null,1.5,"1",{"enabled":true,"count":1,"label":"quoted \"text\""}]}</atem:parameter>
            </atem:invoke></atem:function_calls>
            """#
        let expected: JSONValue = .object([
            "zero": .int(0), "one": .int(1),
            "array": .array([
                .int(0), .int(1), .int(2), .bool(true), .bool(false), .null,
                .double(1.5), .string("1"),
                .object(["enabled": .bool(true), "count": .int(1), "label": .string("quoted \"text\"")]),
            ]),
        ])
        let calls = GGUFToolProtocol.calls(in: output)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls.first?.function.arguments["payload"], expected)
    }

    func testGGUFJSONEnvelopePreservesScalarAndNestedJSONTypes() throws {
        // This route already uses JSONDecoder; keep parity with native ATEM.
        let output = #"""
            <llmini_tool_call>{"name":"probe","arguments":{"zero":0,"one":1,"two":2,"yes":true,"no":false,"empty":null,"fraction":1.5,"quoted":"1","nested":{"values":[0,1,true,false,null,{"count":1}]}}}</llmini_tool_call>
            """#
        let calls = GGUFToolProtocol.calls(in: output)
        XCTAssertEqual(calls.count, 1)
        XCTAssertEqual(calls.first?.function.arguments, [
            "zero": .int(0), "one": .int(1), "two": .int(2),
            "yes": .bool(true), "no": .bool(false), "empty": .null,
            "fraction": .double(1.5), "quoted": .string("1"),
            "nested": .object(["values": .array([
                .int(0), .int(1), .bool(true), .bool(false), .null,
                .object(["count": .int(1)]),
            ])]),
        ])
    }

    func testGGUFATEMNonJSONStringsRetainOriginalBytes() throws {
        for value in ["switch-marker.probe", "  unquoted text\nwith whitespace  ", "{invalid}"] {
            let output = """
                <atem:invoke name="probe"><atem:parameter name="value">\(value)</atem:parameter></atem:invoke>
                """
            XCTAssertEqual(GGUFToolProtocol.calls(in: output).first?.function.arguments["value"], .string(value))
        }
    }

    @MainActor
    func testGGUFReadFileIntegerArgumentsReachProductionProvider() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent(
            "GGUF-Integer-Read-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let bytes = Data("FIRST-LINE\nSECOND-LINE-MUST-NOT-BE-RETURNED\n".utf8)
        let fixture = root.appendingPathComponent("switch-marker.probe")
        try bytes.write(to: fixture)
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in
            XCTFail("A read must not request mutation approval")
            return false
        }, onEvent: { _, _, _, _ in })
        let runtime = try AgentToolRouter(agent: toolbox).makeUnifiedRuntime()
        let outputs = [
            """
            <atem:function_calls><atem:invoke name="read_file">
            <atem:parameter name="path">switch-marker.probe</atem:parameter>
            <atem:parameter name="start_line">1</atem:parameter>
            <atem:parameter name="line_count">1</atem:parameter>
            </atem:invoke></atem:function_calls>
            """,
            #"<llmini_tool_call>{"name":"read_file","arguments":{"path":"switch-marker.probe","start_line":1,"line_count":1}}</llmini_tool_call>"#,
        ]
        for output in outputs {
            let parsed = try XCTUnwrap(GGUFToolProtocol.calls(in: output).first)
            XCTAssertEqual(parsed.function.arguments["start_line"], .int(1))
            XCTAssertEqual(parsed.function.arguments["line_count"], .int(1))
            let call = AgentRuntime.ToolCall(parsed)
            let result = await runtime.execute(call, context: .init(
                taskID: UUID(), workspaceRoot: root, permissionProfile: [.readOnly]
            ), maximumAttempts: 1)
            XCTAssertTrue(result.succeeded, result.content)
            XCTAssertEqual(result.providerWasInvokedStorage, true)
            XCTAssertEqual(result.callID, call.id)
            XCTAssertTrue(result.content.contains("FIRST-LINE"))
            XCTAssertFalse(result.content.contains("SECOND-LINE-MUST-NOT-BE-RETURNED"))
        }
        XCTAssertEqual(try Data(contentsOf: fixture), bytes)
    }

    @MainActor
    func testGGUFATEMReadFileStillRejectsNonIntegerTypesBeforeProvider() async throws {
        let toolbox = AgentToolbox(root: TestFixtureDirectory.root,
                                  requestApproval: { _, _ in
            XCTFail("Invalid arguments must not request approval")
            return false
        }, onEvent: { _, _, _, _ in
            XCTFail("Invalid arguments must not reach a file provider")
        })
        let runtime = try AgentToolRouter(agent: toolbox).makeUnifiedRuntime()
        for value in ["true", "false", "null", "1.5", #""1""#, "[1]", #"{"count":1}"#] {
            let output = """
                <atem:invoke name="read_file">
                <atem:parameter name="path">must-not-read.probe</atem:parameter>
                <atem:parameter name="line_count">\(value)</atem:parameter>
                </atem:invoke>
                """
            let parsed = try XCTUnwrap(GGUFToolProtocol.calls(in: output).first)
            let result = await runtime.execute(AgentRuntime.ToolCall(parsed), context: .init(
                taskID: UUID(), permissionProfile: [.readOnly]
            ), maximumAttempts: 1)
            XCTAssertFalse(result.succeeded, value)
            guard case .invalidArguments(let message)? = result.error else {
                return XCTFail("Expected an invalid-argument refusal for \(value)")
            }
            XCTAssertTrue(message.hasPrefix("Argument line_count must be integer, received "), message)
            XCTAssertEqual(result.providerWasInvokedStorage, false, value)
        }
    }

    func testAvailabilityBuildFailureSuggestsPackagePlatforms() {
        let failure = "MinesweeperApp.swift:4:1: error: 'main()' is only available in macOS 11.0 or newer"
        XCTAssertTrue(ProjectCommandDiagnosticHints.availability(in: failure).contains("platforms: [.macOS(.v14)]"))
        XCTAssertEqual(ProjectCommandDiagnosticHints.availability(in: "error: cannot find 'x' in scope"), "")
    }

    func testGGUFToolProtocolBuildsLazyConstrainedGrammarAndDetectsMalformedIntent() throws {
        // By name: the catalog's order changes as tools are added (read_files).
        let metadata = try GGUFToolProtocol.promptMetadata(
            for: AgentToolbox.toolSpecs.filter({ (spec: ToolSpec) -> Bool in
                ["read_file", "write_file"].contains((spec["function"] as? [String: any Sendable])?["name"] as? String ?? "")
            })
        )

        XCTAssertTrue(metadata.lazyGrammar.contains("<llmini_tool_call>"))
        XCTAssertTrue(metadata.lazyGrammar.contains(#"\"write_file\""#))
        XCTAssertTrue(metadata.lazyGrammar.contains(#"\"read_file\""#))
        XCTAssertTrue(metadata.lazyGrammar.contains("object ::="))
        XCTAssertTrue(GGUFToolProtocol.containsMalformedCallIntent(
            #"<llmini_tool_call>{"name":"read_file","arguments": }"#
        ))
        XCTAssertFalse(GGUFToolProtocol.containsMalformedCallIntent(
            #"<llmini_tool_call>{"name":"read_file","arguments":{}}</llmini_tool_call>"#
        ))
    }

    func testToolSpecsAreClosedJSONSchemas() throws {
        for spec in AgentToolbox.toolSpecs {
            let function = try XCTUnwrap(spec["function"] as? [String: any Sendable])
            let parameters = try XCTUnwrap(
                function["parameters"] as? [String: any Sendable]
            )
            XCTAssertEqual(parameters["additionalProperties"] as? Bool, false)
        }
    }

    func testGGUFOutputNormalizerSeparatesOnyxReasoningAndAnswer() {
        let raw = """
             to=self<|message|>Internal reasoning.<|eom|><|start|>assistant to=user<|message|>Final answer<|eot|>
            """
        XCTAssertEqual(
            GGUFOutputNormalizer.displayText(from: raw, thinkingEnabled: true),
            "<think>Internal reasoning.</think>\nFinal answer"
        )
        XCTAssertEqual(
            GGUFOutputNormalizer.displayText(from: raw, thinkingEnabled: false),
            "Final answer"
        )
        XCTAssertEqual(
            GGUFOutputNormalizer.displayText(
                from: " to=self<|message|>Still thinking",
                thinkingEnabled: true
            ),
            "<think>Still thinking"
        )
    }

    func testGGUFOutputNormalizerCanPreserveContinuationBoundary() {
        XCTAssertEqual(
            GGUFOutputNormalizer.displayText(
                from: " finished  ",
                thinkingEnabled: false,
                preservingLeadingWhitespace: true
            ),
            " finished"
        )
    }

    func testGGUFOutputNormalizerRemovesGemmaChannelMarkers() {
        let raw = """
            <|channel>thought
            <channel|>В папке проекта находится структура приложения.
            """
        XCTAssertEqual(
            GGUFOutputNormalizer.displayText(from: raw, thinkingEnabled: true),
            "В папке проекта находится структура приложения."
        )
        XCTAssertEqual(
            GGUFOutputNormalizer.displayText(from: raw, thinkingEnabled: false),
            "В папке проекта находится структура приложения."
        )
    }

    /// The Onyx/Muse structural split must keep working: routing markers are
    /// delimiters there, not noise, and stripping them early would destroy the
    /// reasoning/answer boundary.
    func testGGUFOutputNormalizerStillSplitsOnyxAfterMarkerSweep() {
        let raw = " to=self<|message|>Internal reasoning.<|eom|>"
            + "<|start|>assistant to=user<|message|>Final answer<|eot|>"
        XCTAssertEqual(
            GGUFOutputNormalizer.displayText(from: raw, thinkingEnabled: true),
            "<think>Internal reasoning.</think>\nFinal answer"
        )
        XCTAssertEqual(
            GGUFOutputNormalizer.displayText(from: raw, thinkingEnabled: false),
            "Final answer"
        )
    }

    func testMLXOutputNormalizerRemovesGemmaChannelProtocolMarkers() {
        var stream = MLXOutputNormalizer.Stream()
        let shown = stream.consume("<channel|><|channel>thoughtWorking<|channel>finalYES") + stream.finish()
        XCTAssertEqual(shown, "WorkingYES")
    }

    /// Gemma 4's thought channel is shown as the reasoning block,
    /// never as answer text; the history stream still strips it.
    func testMLXDisplayNormalizerTurnsGemmaThoughtIntoReasoning() {
        var display = MLXOutputNormalizer.Stream(mapsThoughtChannel: true)
        var shown = ""
        for chunk in ["<|channel>", "thought", "\nPlan: list files", "<channel|>", "<|channel>thought\n\n<channel|>",
                      "Проект PocketTasks."] {
            shown += display.consume(chunk)
        }
        shown += display.finish()
        XCTAssertEqual(shown, "<think>\nPlan: list files</think><think>\n\n</think>Проект PocketTasks.")
        XCTAssertEqual(ThinkingParser.parse(shown).answer.trimmingCharacters(in: .whitespacesAndNewlines),
                       "Проект PocketTasks.")
        var history = MLXOutputNormalizer.Stream()
        XCTAssertEqual(history.consume("<|channel>thought\nPlan<channel|>Answer") + history.finish(), "\nPlanAnswer")
    }

    func testRepeatedReasoningLineStopsThePassButAnAnswerMayRepeat() {
        var looping = AgentGenerationWatchdogPolicy(stopsComputerWhitespace: false)
        looping.observe("<think>Plan the overview.\n")
        for _ in 0..<4 { looping.observe("Wait, I need to check the same folder again.\n") }
        XCTAssertNil(looping.streamInterruption, "Four repeated lines alone are not a loop")
        for _ in 0..<200 { looping.observe("Wait, I need to check the same folder again.\n") }
        XCTAssertEqual(looping.streamInterruption, .repeatingReasoning(times: 8))

        var answering = AgentGenerationWatchdogPolicy(stopsComputerWhitespace: false)
        answering.observe("<think>Short plan.</think>\n")
        for _ in 0..<5 { answering.observe("- [ ] Not implemented yet in this stage\n") }
        XCTAssertNil(answering.streamInterruption, "a checklist in the answer may repeat")

        var acting = AgentGenerationWatchdogPolicy(stopsComputerWhitespace: false)
        acting.observeToolCall()
        for _ in 0..<5 { acting.observe("        XCTAssertEqual(value, expected)\n") }
        XCTAssertNil(acting.streamInterruption, "tool payloads are not reasoning")
    }

    /// Default sampling follows the loaded package; explicit user values and
    /// deliberate pass temperatures stay unchanged.
    func testDefaultSamplingFollowsTheLoadedPackage() {
        let gemma = ModelSamplingRecommendations(temperature: 1.0, topP: 0.95, topK: 64)
        let defaults = GenerationPolicy.parameters(for: ChatGenerationSettings(thread: ChatThread()))
        let followed = GenerationPolicy.followingModelSampling(defaults, recommendation: gemma)
        XCTAssertEqual(followed.temperature, 1.0)
        XCTAssertEqual(followed.topP, 0.95, accuracy: 0.0001)
        XCTAssertEqual(followed.topK, 64)
        XCTAssertEqual(GenerationPolicy.followingModelSampling(defaults, recommendation: nil).topK, defaults.topK)
        let chosen = ChatThread()
        chosen.temperature = 0.3
        let custom = GenerationPolicy.parameters(for: ChatGenerationSettings(thread: chosen))
        XCTAssertEqual(GenerationPolicy.followingModelSampling(custom, recommendation: gemma).temperature, 0.3)
        var recovery = defaults
        recovery.temperature = 0
        XCTAssertEqual(GenerationPolicy.followingModelSampling(recovery, recommendation: gemma).temperature, 0)
        let family = try! XCTUnwrap(ModelSamplingRecommendations.familyDefault(architecture: "qwen3_5"))
        let a1 = GenerationPolicy.followingModelSampling(defaults, recommendation: family)
        XCTAssertEqual(a1.topK, 20)
        XCTAssertEqual(a1.presencePenalty ?? 0, 1.1, accuracy: 0.0001)
        XCTAssertNil(ModelSamplingRecommendations.familyDefault(architecture: "gemma4"))
        let chosenPenalty = ChatThread()
        chosenPenalty.presencePenalty = 0.4
        XCTAssertEqual(GenerationPolicy.followingModelSampling(
            GenerationPolicy.parameters(for: ChatGenerationSettings(thread: chosenPenalty)),
            recommendation: family).presencePenalty ?? 0, 0.4, accuracy: 0.0001)
        let settings = ChatGenerationSettings(thread: ChatThread())
        XCTAssertEqual(GenerationPolicy.followingModelTemperature(0.7, settings: settings, recommendation: gemma), 1.0)
        XCTAssertEqual(GenerationPolicy.followingModelTemperature(0.7, settings: ChatGenerationSettings(thread: chosen),
                                                                  recommendation: gemma), 0.7)
    }

    func testModelSamplingKeepsEveryExplicitSamplingOverride() {
        let recommendation = ModelSamplingRecommendations(temperature: 1, topP: 0.95, topK: 64)
        for field in ["temperature", "topP", "topK"] {
            let thread = ChatThread()
            if field == "temperature" { thread.temperature = 0.3 }
            if field == "topP" { thread.topP = 0.8 }
            if field == "topK" { thread.topK = 20 }
            let parameters = GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread))
            let resolved = GenerationPolicy.followingModelSampling(parameters, recommendation: recommendation)
            XCTAssertEqual(resolved.temperature, parameters.temperature, field)
            XCTAssertEqual(resolved.topP, parameters.topP, field)
            XCTAssertEqual(resolved.topK, parameters.topK, field)
        }
    }

    func testMLXOutputNormalizerFinalCleanupRejectsProtocolOnlyOutput() {
        let raw = Array(repeating: "<|channel>thought\n", count: 20).joined()
        XCTAssertTrue(
            MLXOutputNormalizer.sanitizedText(raw)
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .isEmpty
        )
    }

    func testMLXOutputNormalizerKeepsAnswerBesideProtocolOnlyLines() {
        XCTAssertEqual(
            MLXOutputNormalizer.sanitizedText("thought\nthought\nYES\nfinal"),
            "YES"
        )
    }

    func testMLXOutputNormalizerRemovesSeparatelyTokenizedChannelLabel() {
        var stream = MLXOutputNormalizer.Stream()
        XCTAssertEqual(stream.consume("<|channel>"), "")
        XCTAssertEqual(stream.consume("thought"), "")
        XCTAssertEqual(stream.consume("\nYES"), "\nYES")
        XCTAssertEqual(stream.finish(), "")
    }

    func testMLXOutputNormalizerRemovesMarkersSplitAcrossChunks() {
        var stream = MLXOutputNormalizer.Stream()
        var output = ""
        output += stream.consume("<|channel>")
        output += stream.consume("thought")
        output += stream.consume("Working")
        output += stream.consume("<|channel>")
        output += stream.consume("final")
        output += stream.consume("YES")
        output += stream.finish()
        XCTAssertEqual(output, "WorkingYES")
    }

    func testMLXAgentDispatchGateExecutesEveryRequestedCall() async throws {
        let gate = MLXAgentToolDispatchGate()
        let function = ToolCall.Function(name: "terminal", arguments: ["command": .string("swift test")])
        let first = ToolCall(function: function, id: "first")
        let initial = try await gate.dispatch(first) { _ in "unknown outcome" }
        XCTAssertEqual(initial, "unknown outcome")
        let duplicate = try await gate.dispatch(first) { _ in "fresh duplicate" }
        XCTAssertEqual(duplicate, "fresh duplicate")
        for index in 0..<10 {
            let result = try await gate.dispatch(ToolCall(function: function, id: "fresh-\(index)")) { _ in "fresh \(index)" }
            XCTAssertEqual(result, "fresh \(index)")
        }
        let prompt = await gate.finalizationPrompt(for: "Verify")
        XCTAssertNil(prompt)
    }

    func testMLXAgentDispatchGateReexecutesSameCallAfterCommittedMutation()
        async throws {
        let epoch = MLXDispatchMutationEpoch()
        let gate = MLXAgentToolDispatchGate(
            committedContentMutationEpoch: { await epoch.current() }
        )
        let function = ToolCall.Function(
            name: "run_project_command",
            arguments: [
                "kind": .string("swift"),
                "path": .string("Package.swift"),
                "action": .string("test"),
                "filter": .string("MigrationTests/testRepair"),
            ]
        )

        let red = try await gate.dispatch(
            ToolCall(function: function, id: "red")
        ) { _ in
            "test failed"
        }
        XCTAssertEqual(red, "test failed")

        await epoch.advance()

        let green = try await gate.dispatch(
            ToolCall(function: function, id: "green")
        ) { _ in
            "1 test passed"
        }
        XCTAssertEqual(green, "1 test passed")
    }

    func testCommittedContentMutationEpochCountsChangedCallsNotReceiptRows() {
        var state = AgentRuntime.AgentState(task: "Repair and retest")
        let oneMutationCall = UUID()
        state.mutationReceipts = [
            MutationReceipt(
                callID: UUID(),
                relativePath: "Sources/NoOp.swift",
                previousContents: Data("same".utf8),
                resultingContents: Data("same".utf8)
            ),
            MutationReceipt(
                callID: oneMutationCall,
                relativePath: "Sources/First.swift",
                previousContents: Data("before".utf8),
                resultingContents: Data("after".utf8)
            ),
            MutationReceipt(
                callID: oneMutationCall,
                relativePath: "Sources/Second.swift",
                previousContents: Data("before".utf8),
                resultingContents: Data("after".utf8)
            ),
        ]

        XCTAssertEqual(state.committedContentMutationEpoch, 1)

        state.mutationReceipts.append(MutationReceipt(
            callID: UUID(),
            relativePath: "Sources/Repair.swift",
            previousContents: Data("red".utf8),
            resultingContents: Data("green".utf8)
        ))
        XCTAssertEqual(state.committedContentMutationEpoch, 2)
    }

    func testProjectFolderSelectionRejectsEmptyRelativeAndNonDirectoryPaths() throws {
        XCTAssertNil(ProjectFolderSelection.validatedPath(nil))
        XCTAssertNil(ProjectFolderSelection.validatedPath(""))
        XCTAssertNil(ProjectFolderSelection.validatedPath("   \n"))
        XCTAssertNil(ProjectFolderSelection.validatedPath("relative/project"))

        let root = TestFixtureDirectory.root
            .appendingPathComponent("ProjectFolderSelection-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("not-a-folder.txt")
        try "x".write(to: file, atomically: true, encoding: .utf8)

        XCTAssertEqual(
            ProjectFolderSelection.validatedPath(root.path),
            WorkspaceRootValidator.normalizedURL(root).path
        )
        XCTAssertNil(ProjectFolderSelection.validatedPath("  \(root.path)  "))
        XCTAssertNil(ProjectFolderSelection.validatedPath(file.path))

        let linked = root.deletingLastPathComponent().appendingPathComponent(
            "ProjectFolderSelectionLink-\(UUID().uuidString)",
            isDirectory: true
        )
        defer { try? FileManager.default.removeItem(at: linked) }
        try FileManager.default.createSymbolicLink(
            at: linked,
            withDestinationURL: root
        )
        XCTAssertNil(ProjectFolderSelection.validatedPath(linked.path))

        let external = root.deletingLastPathComponent().appendingPathComponent(
            "ProjectFolderSelectionExternal-\(UUID().uuidString)",
            isDirectory: true
        )
        try FileManager.default.createDirectory(
            at: external.appendingPathComponent("Workspace"),
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(at: external) }
        let intermediateLink = root.appendingPathComponent("linked-parent")
        try FileManager.default.createSymbolicLink(
            at: intermediateLink,
            withDestinationURL: external
        )
        XCTAssertNil(
            ProjectFolderSelection.validatedPath(
                intermediateLink.appendingPathComponent("Workspace").path
            )
        )
    }

    func testAttachmentPolicyRejectsExcessiveCountsLargeFilesAndSymlinks() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AttachmentPolicy-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let valid = root.appendingPathComponent("image.png")
        let onePixelPNG = Data(base64Encoded:
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4////fwAJ+wP9KobjigAAAABJRU5ErkJggg=="
        )!
        XCTAssertTrue(FileManager.default.createFile(
            atPath: valid.path,
            contents: onePixelPNG
        ))
        XCTAssertNil(
            AttachmentPolicy.fileValidationError(
                images: [valid],
                videos: [],
                documents: []
            )
        )
        XCTAssertNotNil(
            AttachmentPolicy.fileValidationError(
                images: Array(
                    repeating: valid,
                    count: AttachmentPolicy.maxImageCount + 1
                ),
                videos: [],
                documents: []
            )
        )

        let large = root.appendingPathComponent("large.mov")
        XCTAssertTrue(FileManager.default.createFile(atPath: large.path, contents: Data()))
        let handle = try FileHandle(forWritingTo: large)
        try handle.truncate(atOffset: UInt64(AttachmentPolicy.maxVideoBytes + 1))
        try handle.close()
        XCTAssertNotNil(
            AttachmentPolicy.fileValidationError(
                images: [],
                videos: [large],
                documents: []
            )
        )

        let alias = root.appendingPathComponent("alias.png")
        try FileManager.default.createSymbolicLink(at: alias, withDestinationURL: valid)
        XCTAssertNotNil(
            AttachmentPolicy.fileValidationError(
                images: [alias],
                videos: [],
                documents: []
            )
        )

        XCTAssertTrue(AttachmentPolicy.dimensionsAreAllowed(
            width: 4_000,
            height: 3_000,
            maximumDimension: AttachmentPolicy.maxImageDimension,
            maximumPixels: AttachmentPolicy.maxImagePixels
        ))
        XCTAssertFalse(AttachmentPolicy.dimensionsAreAllowed(
            width: AttachmentPolicy.maxImageDimension + 1,
            height: 1,
            maximumDimension: AttachmentPolicy.maxImageDimension,
            maximumPixels: AttachmentPolicy.maxImagePixels
        ))
        XCTAssertFalse(AttachmentPolicy.dimensionsAreAllowed(
            width: Int.max,
            height: Int.max,
            maximumDimension: Int.max,
            maximumPixels: AttachmentPolicy.maxImagePixels
        ))
    }

    @MainActor
    func testAgentDispatchAwaitsMainActorEventSink() async throws {
        var recordedEvent: (String, String)?
        let toolbox = AgentToolbox(
            root: TestFixtureDirectory.root,
            requestApproval: { _, _ in
                XCTFail("Unknown tools must not request approval")
                return false
            },
            onEvent: { name, _, result, _ in
                await Task.yield()
                recordedEvent = (name, result)
            }
        )

        let result = try await toolbox.dispatch(name: "unknown", arguments: [:])

        XCTAssertEqual(result, "Error: unknown tool unknown")
        XCTAssertEqual(recordedEvent?.0, "unknown")
        XCTAssertEqual(recordedEvent?.1, result)
    }

    @MainActor
    func testAgentToolInputsAndEventsHaveUTF8Budgets() async throws {
        var recordedEvent: (String, String, String)?
        var requestedApproval = false
        let toolbox = AgentToolbox(
            root: TestFixtureDirectory.root,
            requestApproval: { _, _ in
                requestedApproval = true
                return false
            },
            onEvent: { name, summary, result, _ in
                recordedEvent = (name, summary, result)
            }
        )

        let longName = String(repeating: "🧰", count: AgentToolbox.maxToolNameBytes)
        let nameResult = try await toolbox.dispatch(name: longName, arguments: [:])
        XCTAssertLessThanOrEqual(recordedEvent?.0.utf8.count ?? .max, AgentToolbox.maxToolNameBytes)
        XCTAssertLessThanOrEqual(nameResult.utf8.count, AgentToolbox.maxToolOutputBytes)

        let longPath = String(repeating: "p", count: AgentToolbox.maxPathBytes + 1)
        let pathResult = try await toolbox.dispatch(
            name: "read_file",
            arguments: ["path": .string(longPath)]
        )
        XCTAssertTrue(pathResult.contains("path exceeds"))
        XCTAssertLessThanOrEqual(
            recordedEvent?.1.utf8.count ?? .max,
            AgentToolbox.maxEventSummaryBytes
        )

        let editResult = try await toolbox.dispatch(
            name: "edit_file",
            arguments: [
                "path": .string("missing.txt"),
                "old_string": .string("x"),
                "new_string": .string(
                    String(repeating: "n", count: AgentToolbox.maxWriteBytes + 1)
                ),
            ]
        )
        XCTAssertTrue(editResult.contains("new_string exceeds"))

        let emptyOldResult = try await toolbox.dispatch(
            name: "edit_file",
            arguments: [
                "path": .string("missing.txt"),
                "old_string": .string(""),
                "new_string": .string("replacement"),
            ]
        )
        XCTAssertTrue(emptyOldResult.contains("must not be empty"))
        XCTAssertFalse(requestedApproval)
    }

    @MainActor
    func testCancellationAfterApprovalPreventsWriteEditAndEvent() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentToolboxCancellation-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        var emittedEvent = false
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                withUnsafeCurrentTask { currentTask in
                    currentTask?.cancel()
                }
                return true
            },
            onEvent: { _, _, _, _ in
                emittedEvent = true
            }
        )

        let operation = Task {
            try await toolbox.dispatch(
                name: "write_file",
                arguments: [
                    "path": .string("cancelled.txt"),
                    "content": .string("must not be written"),
                ]
            )
        }

        do {
            _ = try await operation.value
            XCTFail("Cancelled write must throw")
        } catch is CancellationError {
            // Expected: cancellation after approval is fenced before filesystem mutation.
        } catch {
            XCTFail("Expected CancellationError, got \(error)")
        }

        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("cancelled.txt").path))
        XCTAssertFalse(emittedEvent)

        let existingFile = root.appendingPathComponent("existing.txt")
        try "original".write(to: existingFile, atomically: true, encoding: .utf8)
        let editOperation = Task {
            try await toolbox.dispatch(
                name: "edit_file",
                arguments: [
                    "path": .string("existing.txt"),
                    "old_string": .string("original"),
                    "new_string": .string("changed"),
                ]
            )
        }

        do {
            _ = try await editOperation.value
            XCTFail("Cancelled edit must throw")
        } catch is CancellationError {
            // Expected: cancellation after approval is fenced before file replacement.
        } catch {
            XCTFail("Expected CancellationError, got \(error)")
        }

        XCTAssertEqual(try String(contentsOf: existingFile, encoding: .utf8), "original")
        XCTAssertFalse(emittedEvent)
    }

    @MainActor
    func testDeniedWriteDoesNotCreateParentDirectories() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentToolboxDenied-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )

        let result = try await toolbox.dispatch(
            name: "write_file",
            arguments: [
                "path": .string("nested/pending/denied.txt"),
                "content": .string("must not be written"),
            ]
        )

        XCTAssertEqual(result, "The user declined the operation")
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: root.appendingPathComponent("nested").path
            )
        )
    }

    @MainActor
    func testApprovedWriteRejectsParentSymlinkSwap() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentToolboxParentRace-\(UUID().uuidString)", isDirectory: true)
        let external = TestFixtureDirectory.root
            .appendingPathComponent("AgentToolboxExternal-\(UUID().uuidString)", isDirectory: true)
        let parent = root.appendingPathComponent("Sources", isDirectory: true)
        let movedParent = root.appendingPathComponent("MovedSources", isDirectory: true)
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: external, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: external)
        }

        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                try! FileManager.default.moveItem(at: parent, to: movedParent)
                try! FileManager.default.createSymbolicLink(
                    at: parent,
                    withDestinationURL: external
                )
                return true
            },
            onEvent: { _, _, _, _ in }
        )
        let result = try await toolbox.dispatch(
            name: "write_file",
            arguments: [
                "path": .string("Sources/generated.swift"),
                "content": .string("blocked"),
            ]
        )

        XCTAssertTrue(result.contains("Write error") || result.contains("Conflict"))
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: external.appendingPathComponent("generated.swift").path
            )
        )
    }

    @MainActor
    func testReadsAreBoundedAndEditsRejectOversizedFilesBeforeApproval() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentToolboxBounds-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let oversized = root.appendingPathComponent("oversized.txt")
        try Data(
            repeating: 0x61,
            count: AgentToolbox.maxReadBytes + 10_000
        ).write(to: oversized)
        var requestedApproval = false
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                requestedApproval = true
                return true
            },
            onEvent: { _, _, _, _ in }
        )

        let readResult = try await toolbox.dispatch(
            name: "read_file",
            arguments: ["path": .string("oversized.txt")]
        )
        XCTAssertTrue(readResult.contains("more available"))
        XCTAssertLessThan(
            readResult.utf8.count,
            AgentToolbox.maxReadPageBytes + 300
        )

        let editResult = try await toolbox.dispatch(
            name: "edit_file",
            arguments: [
                "path": .string("oversized.txt"),
                "old_string": .string("a"),
                "new_string": .string("b"),
            ]
        )
        XCTAssertTrue(editResult.contains("edit limit"))
        XCTAssertFalse(requestedApproval)
    }

    @MainActor
    func testReadFilePagesThroughLargeSourceByLine() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentToolboxPaging-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let source = (1...500).map { "line-\($0)" }.joined(separator: "\n") + "\n"
        try source.write(
            to: root.appendingPathComponent("Large.swift"),
            atomically: true,
            encoding: .utf8
        )
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )

        let page = try await toolbox.dispatch(
            name: "read_file",
            arguments: [
                "path": .string("Large.swift"),
                "start_line": .int(151),
                "line_count": .int(10),
            ]
        )

        XCTAssertTrue(page.contains("lines 151-160"), page)
        XCTAssertTrue(page.contains("line-151\n"), page)
        XCTAssertTrue(page.contains("line-160\n"), page)
        XCTAssertFalse(page.contains("line-150\n"), page)
        XCTAssertFalse(page.contains("line-161\n"), page)
        XCTAssertTrue(page.contains("start_line 161"), page)
    }

    @MainActor
    func testReadFileRejectsInvalidPageArguments() async throws {
        let toolbox = AgentToolbox(
            root: TestFixtureDirectory.root,
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )

        let invalidStart = try await toolbox.dispatch(
            name: "read_file",
            arguments: [
                "path": .string("missing.txt"),
                "start_line": .int(0),
            ]
        )
        let invalidCount = try await toolbox.dispatch(
            name: "read_file",
            arguments: [
                "path": .string("missing.txt"),
                "line_count": .int(0),
            ]
        )

        XCTAssertTrue(invalidStart.contains("positive 1-based"))
        XCTAssertTrue(invalidCount.contains("between 1 and"))
    }

    @MainActor
    func testProjectMemoryFileWriteUsesOrdinaryApproval() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentProjectMemory-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        var approvalCount = 0
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                approvalCount += 1
                return true
            },
            onEvent: { _, _, _, _ in }
        )

        let result = try await toolbox.dispatch(
            name: "write_file",
            arguments: [
                "path": .string("PROJECT_MEMORY.md"),
                "content": .string("ordinary workspace note"),
            ]
        )

        XCTAssertTrue(result.contains("OK: wrote"), result)
        XCTAssertEqual(approvalCount, 1)
        XCTAssertEqual(try String(contentsOf: root.appendingPathComponent("PROJECT_MEMORY.md"),
            encoding: .utf8), "ordinary workspace note")
    }

    @MainActor
    func testAgentApprovalEscapesContentControlsAndRejectsUnsafePath() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentApprovalControls-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        var detail = ""
        var approvalCount = 0
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, receivedDetail in
                approvalCount += 1
                detail = receivedDetail
                return false
            },
            onEvent: { _, _, _, _ in }
        )

        _ = try await toolbox.dispatch(
            name: "write_file",
            arguments: [
                "path": .string("safe.txt"),
                "content": .string(
                    "literal\\n actual\nseparator\u{2028}bidi\u{2066}VISIBLE"
                ),
            ]
        )
        XCTAssertEqual(approvalCount, 1)
        // N22 (F13): a literal backslash-n is shown as the two characters it
        // is, not doubled; the real line break stays a line break.
        XCTAssertEqual(detail, "literal\\n actual\nseparator\\u{2028}bidi\\u{2066}VISIBLE")
        XCTAssertTrue(detail.contains("literal\\n actual\n"))
        XCTAssertTrue(detail.contains("separator\\u{2028}bidi"))
        XCTAssertTrue(detail.contains("\\u{2066}VISIBLE"))
        XCTAssertFalse(detail.contains("\u{2028}"))
        XCTAssertFalse(detail.contains("\u{2066}"))

        let unsafePathResult = try await toolbox.dispatch(
            name: "write_file",
            arguments: [
                "path": .string("hidden\nname.txt"),
                "content": .string("payload"),
            ]
        )
        XCTAssertTrue(unsafePathResult.contains("unsafe control"))
        XCTAssertEqual(approvalCount, 1)

        let separatorPathResult = try await toolbox.dispatch(
            name: "write_file",
            arguments: [
                "path": .string("hidden\u{2028}name.txt"),
                "content": .string("payload"),
            ]
        )
        XCTAssertTrue(separatorPathResult.contains("unsafe control"))
        XCTAssertEqual(approvalCount, 1)
    }

    @MainActor
    func testDeniedProjectMemoryWriteDoesNotCreateFile() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("DeniedProjectMemory-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        var approvalCount = 0
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                approvalCount += 1
                return false
            },
            onEvent: { _, _, _, _ in }
        )
        let result = try await toolbox.dispatch(
            name: "write_file",
            arguments: [
                "path": .string("project_memory.md"),
                "content": .string("do not save"),
            ]
        )

        XCTAssertTrue(result.contains("declined"))
        XCTAssertEqual(approvalCount, 1)
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: root.appendingPathComponent("project_memory.md").path
            )
        )
    }

    @MainActor
    func testMemoryNamedFileUsesOrdinaryFilePermission() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ProjectMemoryApprovalScope-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        var ordinaryApprovals = 0
        var memoryApprovals = 0
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                ordinaryApprovals += 1
                return true
            },
            requestProjectMemoryApproval: { _, _ in
                memoryApprovals += 1
                return true
            },
            onEvent: { _, _, _, _ in }
        )

        _ = try await toolbox.dispatch(
            name: "write_file",
            arguments: [
                "path": .string("ordinary.txt"),
                "content": .string("ordinary"),
            ]
        )
        _ = try await toolbox.dispatch(
            name: "write_file",
            arguments: [
                "path": .string("project_memory.md"),
                "content": .string("memory"),
            ]
        )

        XCTAssertEqual(ordinaryApprovals, 2)
        XCTAssertEqual(memoryApprovals, 0)
    }

    @MainActor
    func testCommittedAgentWriteIsReportedWhenCancellationArrivesAfterCommit() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("CommittedWriteCancellation-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let policy = WorkspacePathPolicy(
            rootURL: root,
            _afterCommitForTesting: {
                withUnsafeCurrentTask { task in task?.cancel() }
            }
        )
        var committedEvent: String?
        let toolbox = AgentToolbox(
            policy: policy,
            projectMemoryEnabled: true,
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in
                XCTFail("A committed mutation must use the cancellation-safe audit sink")
            },
            onCommittedMutationEvent: { _, _, result, _ in
                committedEvent = result
            }
        )

        let operation = Task { @MainActor in
            try await toolbox.dispatch(
                name: "write_file",
                arguments: [
                    "path": .string("committed.txt"),
                    "content": .string("committed"),
                ]
            )
        }
        let result = try await operation.value

        XCTAssertTrue(result.hasPrefix("OK:"))
        XCTAssertEqual(committedEvent, result)
        XCTAssertEqual(
            try String(
                contentsOf: root.appendingPathComponent("committed.txt"),
                encoding: .utf8
            ),
            "committed"
        )
    }

    @MainActor
    func testDisabledMemoryDoesNotHideLiteralWorkspaceFile() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("DisabledProjectMemory-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let memoryURL = root.appendingPathComponent("PROJECT_MEMORY.md")
        try Data("private memory".utf8).write(to: memoryURL)
        var approvalCount = 0
        let toolbox = AgentToolbox(
            root: root,
            projectMemoryEnabled: false,
            requestApproval: { _, _ in
                approvalCount += 1
                return true
            },
            onEvent: { _, _, _, _ in }
        )

        let readResult = try await toolbox.dispatch(
            name: "read_file",
            arguments: ["path": .string("project_memory.md")]
        )
        let writeResult = try await toolbox.dispatch(
            name: "write_file",
            arguments: [
                "path": .string("PROJECT_MEMORY.md"),
                "content": .string("replacement"),
            ]
        )
        let editResult = try await toolbox.dispatch(
            name: "edit_file",
            arguments: [
                "path": .string("project_memory.md"),
                "old_string": .string("replacement"),
                "new_string": .string("public"),
            ]
        )
        XCTAssertTrue(readResult.contains("private memory"), readResult)
        XCTAssertTrue(writeResult.hasPrefix("OK:"), writeResult)
        XCTAssertTrue(editResult.hasPrefix("OK:"), editResult)
        XCTAssertEqual(approvalCount, 2)
        XCTAssertEqual(try String(contentsOf: memoryURL, encoding: .utf8), "public")
    }

    @MainActor
    func testReadFileRejectsFIFOWithoutBlocking() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentToolboxFIFO-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let fifo = root.appendingPathComponent("pipe")
        let result = fifo.path.withCString { Darwin.mkfifo($0, 0o600) }
        XCTAssertEqual(result, 0)

        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )
        let readResult = try await toolbox.dispatch(
            name: "read_file",
            arguments: ["path": .string("pipe")]
        )

        XCTAssertTrue(readResult.contains("not a regular file"))
    }

    @MainActor
    func testCreateApprovalDoesNotOverwriteFileCreatedWhileSheetIsOpen() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentToolboxCreateRace-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let target = root.appendingPathComponent("race.txt")

        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                try! "external change".write(
                    to: target,
                    atomically: true,
                    encoding: .utf8
                )
                return true
            },
            onEvent: { _, _, _, _ in }
        )
        let result = try await toolbox.dispatch(
            name: "write_file",
            arguments: [
                "path": .string("race.txt"),
                "content": .string("model content"),
            ]
        )

        XCTAssertTrue(result.contains("Conflict"))
        XCTAssertEqual(
            try String(contentsOf: target, encoding: .utf8),
            "external change"
        )
    }

    @MainActor
    func testEditApprovalDoesNotOverwriteConcurrentUserEdit() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentToolboxEditRace-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let target = root.appendingPathComponent("race.txt")
        try "original value".write(to: target, atomically: true, encoding: .utf8)

        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                try! "user changed it".write(
                    to: target,
                    atomically: true,
                    encoding: .utf8
                )
                return true
            },
            onEvent: { _, _, _, _ in }
        )
        let result = try await toolbox.dispatch(
            name: "edit_file",
            arguments: [
                "path": .string("race.txt"),
                "old_string": .string("original"),
                "new_string": .string("model"),
            ]
        )

        XCTAssertTrue(result.contains("Conflict"))
        XCTAssertEqual(
            try String(contentsOf: target, encoding: .utf8),
            "user changed it"
        )
    }

    @MainActor
    func testOverwriteApprovalRejectsConcurrentReplacement() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentToolboxOverwriteRace-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let target = root.appendingPathComponent("race.txt")
        try "old content".write(to: target, atomically: true, encoding: .utf8)

        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                try! "replacement from user".write(
                    to: target,
                    atomically: true,
                    encoding: .utf8
                )
                return true
            },
            onEvent: { _, _, _, _ in }
        )
        let result = try await toolbox.dispatch(
            name: "write_file",
            arguments: [
                "path": .string("race.txt"),
                "content": .string("model replacement"),
            ]
        )

        XCTAssertTrue(result.contains("Conflict"))
        XCTAssertEqual(
            try String(contentsOf: target, encoding: .utf8),
            "replacement from user"
        )
    }

    @MainActor
    func testProjectContextIsBoundedAndSkipsSymlinkAndFIFO() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ProjectContextBounds-\(UUID().uuidString)", isDirectory: true)
        let outside = TestFixtureDirectory.root
            .appendingPathComponent("ProjectContextOutside-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }

        try Data(repeating: 0x61, count: ProjectContext.maxFileBytes + 10_000)
            .write(to: root.appendingPathComponent("huge.txt"))
        let secret = outside.appendingPathComponent("secret.txt")
        try "OUTSIDE_SECRET".write(to: secret, atomically: true, encoding: .utf8)
        try FileManager.default.createSymbolicLink(
            at: root.appendingPathComponent("secrets.txt"),
            withDestinationURL: secret
        )
        let fifo = root.appendingPathComponent("notes")
        XCTAssertEqual(
            fifo.path.withCString { Darwin.mkfifo($0, 0o600) },
            0
        )
        for index in 0..<140 {
            let name = String(repeating: "x", count: 180) + "-\(index).txt"
            try "ok".write(
                to: root.appendingPathComponent(name),
                atomically: true,
                encoding: .utf8
            )
        }

        let snapshot = try await ProjectContext.snapshot(rootPath: root.path)

        XCTAssertLessThanOrEqual(
            snapshot.promptBlock.count,
            ProjectContext.maxTotalChars
        )
        XCTAssertTrue(snapshot.promptBlock.contains("tree truncated"))
        XCTAssertTrue(snapshot.promptBlock.contains("huge.txt"))
        XCTAssertTrue(snapshot.promptBlock.contains("truncated"))
        XCTAssertFalse(snapshot.promptBlock.contains("OUTSIDE_SECRET"))
        XCTAssertFalse(snapshot.promptBlock.contains("secrets.txt"))
        XCTAssertFalse(snapshot.promptBlock.contains("## notes"))
    }

    func testProjectContextSignatureChangesAfterSameSizeRewriteWithRestoredMTime() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ProjectContextSignature-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("state.txt")
        try Data("aaaa".utf8).write(to: file)
        let originalDate = try XCTUnwrap(
            try FileManager.default.attributesOfItem(atPath: file.path)[.modificationDate]
                as? Date
        )
        let before = try await ProjectContext.snapshot(rootPath: root.path)

        usleep(10_000)
        let handle = try FileHandle(forWritingTo: file)
        try handle.seek(toOffset: 0)
        try handle.write(contentsOf: Data("bbbb".utf8))
        try handle.synchronize()
        try handle.close()
        try FileManager.default.setAttributes(
            [.modificationDate: originalDate],
            ofItemAtPath: file.path
        )

        let after = try await ProjectContext.snapshot(rootPath: root.path)
        XCTAssertNotEqual(before.signature, after.signature)
    }

    func testProjectContextSignatureIgnoresMetadataOnlyXattr() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ProjectContextXattr-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("state.txt")
        try Data("aaaa".utf8).write(to: file)
        let before = try await ProjectContext.snapshot(rootPath: root.path)
        let stamp = try TestMetadataStamp.apply(to: file)
        XCTAssertNotEqual(stamp.before, stamp.after)
        XCTAssertTrue(stamp.after.matchesContents(of: stamp.before))
        let after = try await ProjectContext.snapshot(rootPath: root.path)
        XCTAssertEqual(before.signature, after.signature)
        XCTAssertTrue(after.promptBlock.contains("aaaa"))
    }

    func testProjectContextRanksExplicitlyNamedFileIntoBoundedSnapshot() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ProjectContextQuery-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        for index in 0..<12 {
            try String(repeating: "noise-\(index) ", count: 500)
                .write(
                    to: root.appendingPathComponent("noise-\(index).txt"),
                    atomically: true,
                    encoding: .utf8
                )
        }
        try "QUERY_AWARE_FOLDER_PROOF".write(
            to: root.appendingPathComponent("ROADMAP.md"),
            atomically: true,
            encoding: .utf8
        )

        let snapshot = try await ProjectContext.snapshot(
            rootPath: root.path,
            query: "Read the exact heading from ROADMAP.md"
        )

        XCTAssertLessThanOrEqual(snapshot.promptBlock.count, ProjectContext.maxTotalChars)
        XCTAssertTrue(snapshot.promptBlock.contains("## ROADMAP.md"))
        XCTAssertTrue(snapshot.promptBlock.contains("QUERY_AWARE_FOLDER_PROOF"))
    }

    @MainActor
    func testAttachmentTextIsBoundedAndFIFOIsRejected() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AttachmentBounds-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let huge = root.appendingPathComponent("huge.txt")
        try Data(
            repeating: 0x62,
            count: FileTextExtractor.maxTextBytesPerFile + 10_000
        ).write(to: huge)
        let fifo = root.appendingPathComponent("pipe.txt")
        XCTAssertEqual(
            fifo.path.withCString { Darwin.mkfifo($0, 0o600) },
            0
        )

        let block = try await FileTextExtractor.promptBlock(
            for: [huge, fifo]
        )

        XCTAssertLessThanOrEqual(
            block.count,
            FileTextExtractor.maxTotalChars
        )
        XCTAssertTrue(block.contains("huge.txt (truncated)"))
        XCTAssertTrue(block.contains("pipe.txt: could not extract text"))
    }

    @MainActor
    func testAttachmentPDFExtractsPageTextWithPageCitation() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AttachmentPDF-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let pdfURL = root.appendingPathComponent("notes.pdf", isDirectory: false)
        var mediaBox = CGRect(x: 0, y: 0, width: 300, height: 200)
        let context = try XCTUnwrap(
            CGContext(pdfURL as CFURL, mediaBox: &mediaBox, nil)
        )
        context.beginPDFPage([:] as CFDictionary)
        let attributes: [NSAttributedString.Key: Any] = [
            NSAttributedString.Key(kCTFontAttributeName as String): CTFontCreateWithName(
                "Helvetica" as CFString,
                16,
                nil
            )
        ]
        let line = CTLineCreateWithAttributedString(
            NSAttributedString(string: "Local PDF attachment", attributes: attributes)
        )
        context.textPosition = CGPoint(x: 32, y: 100)
        CTLineDraw(line, context)
        context.endPDFPage()
        context.closePDF()

        let block = try await FileTextExtractor.promptBlock(for: [pdfURL])

        XCTAssertTrue(block.contains("Attached file: notes.pdf"))
        XCTAssertTrue(block.contains("[page 1]"))
        XCTAssertTrue(block.contains("Local PDF attachment"))
    }

    @MainActor
    func testExplicitCodeSaveWorkerKeepsExclusiveCreateAndWorkspaceBoundary() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("AsyncCodeSaver-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("original".utf8).write(to: root.appendingPathComponent("result.swift"))
        let result = await CodeSaver.writeResultAsync(.init(path: "result.swift", code: "saved"), projectRoot: root.path)
        guard case .saved(let path, let count) = result else { return XCTFail("The explicit save must finish") }
        XCTAssertEqual(path, "result-2.swift")
        XCTAssertEqual(count, 5)
        XCTAssertEqual(try String(contentsOf: root.appendingPathComponent("result.swift"), encoding: .utf8), "original")
        XCTAssertEqual(try String(contentsOf: root.appendingPathComponent(path), encoding: .utf8), "saved")
        let escape = await CodeSaver.writeResultAsync(.init(path: "../escaped.txt", code: "denied"), projectRoot: root.path)
        guard case .failure = escape else { return XCTFail("The worker must retain workspace enforcement") }
    }

    func testExplicitCodeSaveUsesStableSuffixAndBoundedExclusiveCreate() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("CodeSaver-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try "first".write(
            to: root.appendingPathComponent("result.swift"),
            atomically: true,
            encoding: .utf8
        )
        try "second".write(
            to: root.appendingPathComponent("result-2.swift"),
            atomically: true,
            encoding: .utf8
        )

        let result = CodeSaver.writeResult(
            .init(path: "result.swift", code: "third"),
            projectRoot: root.path
        )
        guard case .saved(let relativePath, let byteCount) = result else {
            return XCTFail("Expected a securely created suffixed file")
        }
        XCTAssertEqual(relativePath, "result-3.swift")
        XCTAssertEqual(byteCount, 5)
        XCTAssertEqual(
            try String(
                contentsOf: root.appendingPathComponent(relativePath),
                encoding: .utf8
            ),
            "third"
        )

        let oversized = CodeSaver.writeResult(
            .init(
                path: "too-large.txt",
                code: String(repeating: "x", count: CodeSaver.maxWriteBytes + 1)
            ),
            projectRoot: root.path
        )
        guard case .failure(let message) = oversized else {
            return XCTFail("Oversized explicit saves must fail closed")
        }
        XCTAssertTrue(message.contains("save limit"))
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: root.appendingPathComponent("too-large.txt").path
            )
        )

        let reserved = CodeSaver.writeResult(
            .init(path: "PROJECT_MEMORY.md", code: "bypass"),
            projectRoot: root.path
        )
        guard case .failure(let reservedMessage) = reserved else {
            return XCTFail("Managed project memory must not use generic code saving")
        }
        XCTAssertTrue(reservedMessage.contains("never written to disk"))
        XCTAssertFalse(
            FileManager.default.fileExists(
                atPath: root.appendingPathComponent("PROJECT_MEMORY.md").path
            )
        )
    }

    @MainActor
    func testListFilesHasUTF8OutputBudget() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentListBounds-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        for index in 0..<300 {
            let name = String(repeating: "y", count: 210) + "-\(index).txt"
            FileManager.default.createFile(
                atPath: root.appendingPathComponent(name).path,
                contents: Data()
            )
        }

        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )
        let result = try await toolbox.dispatch(
            name: "list_files",
            arguments: [:]
        )

        XCTAssertLessThanOrEqual(
            result.utf8.count,
            AgentToolbox.maxListOutputBytes
        )
        XCTAssertTrue(result.contains("list truncated"))
    }

    @MainActor
    func testListFilesUsesDirectDirectoryPagesInsteadOfGlobalTreeDump() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AgentListPages-\(UUID().uuidString)", isDirectory: true)
        let nested = root.appendingPathComponent("Nested", isDirectory: true)
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data().write(to: root.appendingPathComponent("A.txt"))
        try Data().write(to: root.appendingPathComponent("B.txt"))
        try Data().write(to: nested.appendingPathComponent("inside.txt"))

        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )
        let first = try await toolbox.dispatch(
            name: "list_files",
            arguments: ["limit": .int(1)]
        )
        let second = try await toolbox.dispatch(
            name: "list_files",
            arguments: ["offset": .int(1), "limit": .int(1)]
        )
        let nestedPage = try await toolbox.dispatch(
            name: "list_files",
            arguments: ["path": .string("Nested")]
        )
        let emptyOptionalPath = try await toolbox.dispatch(
            name: "list_files",
            arguments: ["path": .string("")]
        )
        let omittedPath = try await toolbox.dispatch(
            name: "list_files",
            arguments: [:]
        )

        XCTAssertTrue(first.contains("offset 1"))
        XCTAssertNotEqual(first.split(separator: "\n").first, second.split(separator: "\n").first)
        XCTAssertFalse(first.contains("inside.txt"))
        XCTAssertTrue(nestedPage.contains("inside.txt"))
        XCTAssertEqual(emptyOptionalPath, omittedPath)
    }

}
