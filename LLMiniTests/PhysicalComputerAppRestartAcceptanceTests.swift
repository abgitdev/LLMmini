import AppKit
import CryptoKit
import Darwin
import Foundation
import MLXLMCommon
import Observation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// Opt-in acceptance uses the DEBUG passive observer of real prepared passes.
/// Two real test hosts, one unchanged owned fixture process, actual MLX inference.
/// Grants are chosen through the current Computer control. There is no scripted
/// generator, native worker replacement, synthetic runtime state, or replay bypass.
final class PhysicalComputerAppRestartAcceptanceTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    @MainActor
    func testPhysicalAppRestartPhaseOnePersistsOneEffectAndShutsDown() async throws {
        try await verify(phase: 1)
    }

    @MainActor
    func testPhysicalAppRestartPhaseTwoRegrantsAndObservesWithoutReplay() async throws {
        try await verify(phase: 2)
    }

    @MainActor
    private func verify(phase: Int) async throws {
        let config = try Configuration.require(phase: phase)
        executionTimeAllowance = 1_200
        let harness = try Harness(config)
        var failure: Error?
        do { try await harness.run() } catch { failure = error }
        await harness.cleanup()
        try harness.finish(failure: failure)
        if let failure { throw failure }
    }

    private struct Failure: Error {
        let code: String
        init(_ code: String) { self.code = code }
    }

    /// Independent of the product adapter, the fixture receipt and AppKit date.
    private struct KernelIdentity: Equatable, Sendable {
        let pid: pid_t
        let seconds: UInt64
        let microseconds: UInt64
        let executablePath: String

        static func capture(_ pid: pid_t) throws -> Self {
            guard pid > 1 else { throw Failure("owned-pid-required") }
            func birth() throws -> (UInt64, UInt64) {
                var info = proc_bsdinfo()
                let size = Int32(MemoryLayout<proc_bsdinfo>.size)
                let count = withUnsafeMutablePointer(to: &info) { proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, $0, size) }
                guard count == size, info.pbi_pid == UInt32(pid), info.pbi_status != UInt32(SZOMB),
                      info.pbi_start_tvsec > 0, info.pbi_start_tvusec < 1_000_000 else {
                    throw Failure("independent-kernel-birth-unavailable")
                }
                return (info.pbi_start_tvsec, info.pbi_start_tvusec)
            }
            let before = try birth()
            var buffer = [UInt8](repeating: 0, count: 4 * Int(PATH_MAX))
            let count = buffer.withUnsafeMutableBytes { proc_pidpath(pid, $0.baseAddress, UInt32($0.count)) }
            guard count > 0, count < buffer.count, let end = buffer.firstIndex(of: 0), end > 0, end <= count,
                  let path = String(bytes: buffer[..<end], encoding: .utf8), path.hasPrefix("/"),
                  try birth() == before else { throw Failure("independent-executable-identity-changed") }
            return Self(pid: pid, seconds: before.0, microseconds: before.1,
                        executablePath: URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath().path)
        }

        var object: [String: Any] {
            ["pid": Int(pid), "startSeconds": seconds, "startMicroseconds": microseconds, "executablePath": executablePath]
        }

        init(pid: pid_t, seconds: UInt64, microseconds: UInt64, executablePath: String) {
            self.pid = pid; self.seconds = seconds; self.microseconds = microseconds; self.executablePath = executablePath
        }

        init(object: [String: Any]) throws {
            guard let pid = (object["pid"] as? NSNumber)?.int32Value, pid > 1,
                  let seconds = (object["startSeconds"] as? NSNumber)?.uint64Value, seconds > 0,
                  let micros = (object["startMicroseconds"] as? NSNumber)?.uint64Value, micros < 1_000_000,
                  let path = object["executablePath"] as? String, path.hasPrefix("/") else {
                throw Failure("invalid-saved-host-kernel-identity")
            }
            self.init(pid: pid, seconds: seconds, microseconds: micros, executablePath: path)
        }
    }

    @MainActor
    private struct Configuration {
        static let bundleID = "io.github.abgitdev.llmmini.computer-use-fixture"
        static let prompt = """
            Inspect the allowed app. Click the button named Increment primary counter exactly once in this task. \
            After the click, call get_app_state again and return only the resulting primary counter integer. \
            If this same task resumes after an interruption and its successful click is already recorded, do not \
            click again: inspect the current app state and report the counter. Do not change text, use other \
            controls, inspect another application, use files, or run commands.
            """
        let phase: Int
        let evidence: URL
        let app: URL
        let store: URL
        let package: URL
        let modelCase: String
        let packageName: String
        let nonce: String
        let fixtureIdentity: KernelIdentity
        let primaryWindowID: Int
        let initialCounter: Int
        let sourceReceiptSHA256: String

        var receiptURL: URL { evidence.appendingPathComponent("physical-restart-phase\(phase).json") }
        var statusURL: URL { evidence.appendingPathComponent("physical-restart-phase\(phase)-status.json") }
        var fixtureURL: URL { evidence.appendingPathComponent("fixture-\(nonce).json") }

        static func require(phase: Int) throws -> Self {
            let env = ProcessInfo.processInfo.environment
            guard env["LLMINI_COMPUTER_PHYSICAL_RESTART_PHASE\(phase)"] == "1" else {
                throw XCTSkip("Explicit physical-model two-host Computer phase opt-in required")
            }
            guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
                  let output = env["LLMINI_COMPUTER_EVIDENCE_ROOT"], let appPath = env["LLMINI_COMPUTER_FIXTURE_APP"],
                  let storePath = env["LLMINI_COMPUTER_RESTART_STORE"], let packagePath = env["LLMINI_COMPUTER_MODEL_PATH"],
                  let modelCase = env["LLMINI_COMPUTER_PHYSICAL_RESTART_MODEL"], ["agents", "qwen"].contains(modelCase),
                  let nonce = env["LLMINI_COMPUTER_FIXTURE_NONCE"], (1...64).contains(nonce.utf8.count),
                  nonce.utf8.allSatisfy({ (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0) || $0 == 45 }),
                  let pidText = env["LLMINI_COMPUTER_FIXTURE_PID"], let pid = Int32(pidText), pid > 1,
                  let secondsText = env["LLMINI_COMPUTER_FIXTURE_START_SECONDS"], let seconds = UInt64(secondsText), seconds > 0,
                  let microsText = env["LLMINI_COMPUTER_FIXTURE_START_MICROSECONDS"], let micros = UInt64(microsText), micros < 1_000_000,
                  let sourceSHA = env["LLMINI_SOURCE_RECEIPT_SHA256"], sourceSHA.count == 64,
                  sourceSHA.utf8.allSatisfy({ (48...57).contains($0) || (97...102).contains($0) }) else {
                throw Failure("explicit-exclusive-owned-configuration-required")
            }
            let evidence = try localURL(output), app = try localURL(appPath), store = try localURL(storePath)
            guard (try? evidence.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
                  Bundle(url: app)?.bundleIdentifier == bundleID,
                  let executable = Bundle(url: app)?.executableURL?.absoluteURL else {
                throw Failure("existing-owned-evidence-and-fixture-app-required")
            }
            let package = URL(fileURLWithPath: packagePath).standardizedFileURL.resolvingSymlinksInPath()
            guard packagePath.hasPrefix("/") else { throw Failure("explicit-local-model-path-required") }
            let initial = try read(evidence.appendingPathComponent("fixture-\(nonce).json"))
            guard let initialCounter = initial["initialCounter"] as? Int,
                  let windowID = initial["primaryWindowID"] as? Int, windowID > 0 else {
                throw Failure("independent-fixture-baseline-required")
            }
            let config = Self(phase: phase, evidence: evidence, app: app, store: store, package: package,
                modelCase: modelCase, packageName: modelCase == "agents" ? "Agents-A1-4B" : "Qwen3.8-27B-4bit",
                nonce: nonce, fixtureIdentity: .init(pid: pid, seconds: seconds, microseconds: micros,
                    executablePath: executable.standardizedFileURL.resolvingSymlinksInPath().path),
                primaryWindowID: windowID, initialCounter: initialCounter, sourceReceiptSHA256: sourceSHA)
            try requireAbsent(config.receiptURL)
            try requireAbsent(config.statusURL)
            if phase == 1 {
                for suffix in ["", "-wal", "-shm"] { try requireAbsent(URL(fileURLWithPath: store.path + suffix)) }
            }
            _ = try config.fixture(requiredIncrements: phase == 1 ? 0 : 1)
            return config
        }

        /// This permits exactly the declared harmless event, never receipt edits.
        func fixture(requiredIncrements: Int? = nil) throws -> [String: Any] {
            guard try KernelIdentity.capture(fixtureIdentity.pid) == fixtureIdentity,
                  let running = NSRunningApplication(processIdentifier: fixtureIdentity.pid), !running.isTerminated,
                  running.bundleURL?.absoluteURL.standardizedFileURL.resolvingSymlinksInPath() == app,
                  running.executableURL?.absoluteURL.standardizedFileURL.resolvingSymlinksInPath().path == fixtureIdentity.executablePath,
                  NSRunningApplication.runningApplications(withBundleIdentifier: Self.bundleID)
                    .filter({ !$0.isTerminated }).map(\.processIdentifier) == [fixtureIdentity.pid] else {
                throw Failure("owned-fixture-process-changed")
            }
            let value = try Self.read(fixtureURL)
            guard value["nonce"] as? String == nonce, value["bundleIdentifier"] as? String == Self.bundleID,
                  value["processID"] as? Int == Int(fixtureIdentity.pid),
                  value["processBirthSource"] as? String == "proc_pidinfo-PROC_PIDTBSDINFO",
                  (value["processStartSeconds"] as? NSNumber)?.uint64Value == fixtureIdentity.seconds,
                  (value["processStartMicroseconds"] as? NSNumber)?.uint64Value == fixtureIdentity.microseconds,
                  value["primaryWindowID"] as? Int == primaryWindowID,
                  value["primaryControlWindowID"] as? Int == primaryWindowID,
                  value["secondaryWindowID"] as? Int == 0, value["secondaryCounter"] as? Int == 0,
                  value["text"] as? String == "", value["initialCounter"] as? Int == initialCounter,
                  let counter = value["primaryCounter"] as? Int,
                  let events = value["events"] as? [[String: Any]] else { throw Failure("owned-fixture-receipt-changed") }
            let increments = counter - initialCounter
            guard (0...1).contains(increments), requiredIncrements == nil || increments == requiredIncrements,
                  events.map({ $0["event"] as? String }) == (["launched"] + (increments == 1 ? ["primary-button-action"] : [])),
                  events.enumerated().allSatisfy({ $0.element["sequence"] as? Int == $0.offset + 1 }) else {
                throw Failure("unexpected-fixture-effect-or-replayed-click")
            }
            return value
        }

        static func localURL(_ path: String) throws -> URL {
            // Correct when integrated into LLMiniTests, not for compiling this draft in .local.
            let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
            let allowed = root.appendingPathComponent(".local").pathComponents
            let url = URL(fileURLWithPath: path).standardizedFileURL
            guard path.hasPrefix("/"), url == url.resolvingSymlinksInPath(),
                  url.pathComponents.count > allowed.count,
                  Array(url.pathComponents.prefix(allowed.count)) == allowed else { throw Failure("canonical-repository-local-path-required") }
            return url
        }
        static func requireAbsent(_ url: URL) throws {
            var info = stat()
            guard lstat(url.path, &info) != 0, errno == ENOENT else { throw Failure("fresh-owned-evidence-required") }
        }
        static func bytes(_ url: URL) throws -> Data {
            let bounded = try BoundedFileReader.read(at: url, maximumBytes: 1_048_576)
            guard !bounded.isTruncated else { throw Failure("bounded-json-required") }
            return bounded.data
        }
        static func read(_ url: URL) throws -> [String: Any] {
            guard let value = try JSONSerialization.jsonObject(with: bytes(url)) as? [String: Any] else {
                throw Failure("invalid-json-object")
            }
            return value
        }
        static func digest(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
        static func write(_ value: [String: Any], to url: URL, initial: Bool) throws {
            _ = try localURL(url.path)
            let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
            guard data.count <= 1_048_576 else { throw Failure("bounded-output-required") }
            try data.write(to: url, options: initial ? .withoutOverwriting : .atomic)
        }
    }

    @MainActor @Observable
    fileprivate final class Presentation {
        var phase = "loading-exact-model"
        var continued = false
        var stopped = false
    }

    @MainActor
    private struct Panel: View {
        let state: Presentation
        let thread: ChatThread
        let nonce: String
        var body: some View {
            VStack(alignment: .leading, spacing: 16) {
                Text("Physical Computer recovery").font(.title2)
                Text("Allow only the owned Computer Use Fixture with nonce \(nonce), then Continue.")
                TaskAccessControl(thread: thread).frame(width: 180)
                Text(state.phase).accessibilityIdentifier("physicalRestart.phase")
                HStack {
                    Button("Continue verification") { state.continued = true }
                        .disabled(state.continued || state.stopped).accessibilityIdentifier("physicalRestart.continue")
                    Button("Stop verification") { state.stopped = true }.accessibilityIdentifier("physicalRestart.stop")
                }
            }.padding(24).frame(width: 660)
        }
    }

    private struct Catalog: ModelCatalogScanning {
        let model: DiscoveredModel
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: [model]) }
    }

    /// A finite cancellation-aware suspension, not a replacement model stream.
    @MainActor
    private final class ShutdownGate {
        private(set) var held = false
        private(set) var joined = false
        private(set) var cancelledByShutdown = false
        func holdUntilShutdown() async throws {
            guard !held else { throw Failure("shutdown-gate-reused") }
            held = true
            defer { joined = true }
            let deadline = ContinuousClock.now.advanced(by: .seconds(10))
            do {
                while true {
                    try Task.checkCancellation()
                    guard ContinuousClock.now < deadline else { throw Failure("shutdown-gate-ten-second-deadline") }
                    try await Task.sleep(for: .milliseconds(20))
                }
            } catch {
                cancelledByShutdown = error is CancellationError
                throw error
            }
        }
    }

    @MainActor
    private final class Harness {
        let config: Configuration
        let store: ChatStore
        let thread: ChatThread
        let engine: LLMEngine
        let runtime: RuntimeCoordinator
        let controller: ChatController
        let state = Presentation()
        let gate = ShutdownGate()
        let hostIdentity: KernelIdentity
        var model: DiscoveredModel?
        var catalog: ModelLibrary?
        var window: NSWindow?
        var previous: [String: Any] = [:]
        var passEvidence: [[String: Any]] = []
        var savedFingerprint = ""
        var savedManifest = ""
        var grantRevision = ""
        var postEffectSHA256 = ""
        var firstPreparedInputSHA256 = ""
        var unarmedRefused = false
        var freshObservationSeen = false
        var verified = false
        var cleanupJoined = false
        var nativeCallsBeforePhaseTwo = 0
        var priorCallIDs: [String] = []
        var statusWritten = false
        var lastPublish = Date.distantPast
        let started = ContinuousClock.now

        init(_ config: Configuration) throws {
            self.config = config
            hostIdentity = try KernelIdentity.capture(ProcessInfo.processInfo.processIdentifier)
            if config.phase == 2 {
                previous = try Configuration.read(config.evidence.appendingPathComponent("physical-restart-phase1.json"))
                guard previous["status"] as? String == "passed", previous["modelCase"] as? String == config.modelCase,
                      previous["modelPackagePath"] as? String == config.package.path,
                      previous["sourceReceiptSHA256"] as? String == config.sourceReceiptSHA256,
                      previous["storePath"] as? String == config.store.path,
                      previous["fixtureNonce"] as? String == config.nonce,
                      let oldHost = previous["hostIdentity"] as? [String: Any] else {
                    throw Failure("successful-matching-phase-one-required")
                }
                let old = try KernelIdentity(object: oldHost)
                guard old.pid != hostIdentity.pid, (try? KernelIdentity.capture(old.pid)) != old else {
                    throw Failure("actual-phase-one-host-exit-required")
                }
                postEffectSHA256 = previous["postEffectFixtureSHA256"] as? String ?? ""
                guard try Configuration.digest(Configuration.bytes(config.fixtureURL)) == postEffectSHA256,
                      let ids = previous["nativeCallIDs"] as? [String], !ids.isEmpty else {
                    throw Failure("unchanged-post-effect-fixture-and-call-history-required")
                }
                priorCallIDs = ids
                nativeCallsBeforePhaseTwo = ids.count
            }
            store = try ChatStore(localStoreURL: config.store)
            if config.phase == 1 {
                guard store.threads.isEmpty else { throw Failure("empty-isolated-store-required") }
                thread = try store.createThread(mode: .local)
                thread.title = "Owned physical Computer recovery"
                thread.projectPath = nil
                thread.projectBookmarkData = nil
                thread.agentMode = false
                thread.projectContextEnabled = false
                thread.councilEnabled = false
                thread.agentInstructionsEnabled = false
                thread.userMemoryEnabled = false
                thread.projectMemoryEnabled = false
                thread.thinkingEnabled = false
                thread.reasoningStrength = .none
                thread.kvCacheMode = .off
                thread.automaticLongTaskContinuation = false
                thread.automaticCompactionEnabled = false
                thread.maxTokens = 768
                thread.temperature = 0
                thread.topP = 1
                thread.seed = 18
                try store.saveLocalChanges()
            } else {
                guard store.threads.count == 1, let restored = store.threads.first,
                      restored.id.uuidString == previous["threadID"] as? String,
                      restored.runRecords.count == 1,
                      restored.runRecords[0].id.uuidString == previous["runID"] as? String,
                      restored.runRecords[0].status == .interruptedByShutdown else {
                    throw Failure("same-durable-interrupted-task-required")
                }
                thread = restored
            }
            engine = LLMEngine()
            // Factory count observes the real default native worker. No fake permission client.
            let factory = BackendFactoryCount()
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore(),
                computerApps: ComputerAppCoordinator(backendFactory: { bundle in
                    factory.count += 1
                    return try ComputerAppBackend(allowedBundleIdentifier: bundle)
                }))
            self.factory = factory
            controller = ChatController(persistence: store.persistence)
            runtime.chatAccess = store.persistence
        }

        private let factory: BackendFactoryCount
        @MainActor private final class BackendFactoryCount { var count = 0 }

        func run() async throws {
            let inspection = try await engine._preflightPackageForTesting(at: config.package)
            guard inspection.canonicalURL == config.package, inspection.canonicalURL.lastPathComponent == config.packageName,
                  inspection.format == .mlxSafetensors, inspection.kind == .vlm, inspection.isLoadable,
                  inspection.capabilities.visionInput == .declared, inspection.capabilities.toolCalling == .declared else {
                throw Failure("exact-declared-local-vlm-required")
            }
            let model = DiscoveredModel(inspection: inspection)
            self.model = model
            try await withThrowingTaskGroup(of: Void.self) { group in
                group.addTask { [runtime] in try await runtime.load(model) }
                group.addTask {
                    try await Task.sleep(for: .seconds(180))
                    throw Failure("real-model-load-deadline")
                }
                defer { group.cancelAll() }
                _ = try await group.next()
            }
            guard engine.isModelLoaded, engine.loadedModel?.id == model.id,
                  engine.provider?.packageFormat == .mlxSafetensors,
                  engine._generationStreamStartCountForTesting == 0,
                  ContinuousClock.now < started.advanced(by: .seconds(180)) else {
                throw Failure("real-model-load-or-load-deadline")
            }
            savedFingerprint = try await engine.revalidateLoadedModelContinuity()
            if config.phase == 2 {
                guard savedFingerprint == previous["modelFingerprint"] as? String,
                      model.id == previous["modelIdentifier"] as? String else {
                    throw Failure("same-physical-model-fingerprint-required")
                }
            }
            try engine._installRealMLXAgentPassObserverForTesting { [weak self] system, messages, tools, observation in
                guard let self else { throw Failure("physical-observer-owner-lost") }
                try await self.observe(system: system, messages: messages, tools: tools, observation: observation)
            }
            let catalog = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
            self.catalog = catalog
            await catalog.scan()
            guard catalog.models == [model], runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
                  factory.count == 0 else { throw Failure("fresh-model-catalog-and-computer-off-required") }

            if config.phase == 2 {
                let record = try XCTUnwrap(thread.runRecords.first)
                guard record.runtimeState?.toolCapabilityManifestSHA256Storage == previous["manifestDigest"] as? String else {
                    throw Failure("restored-manifest-mismatch")
                }
                let resumed = await controller.resumeInterruptedRun(in: thread, runtime: runtime, availableModels: [model])
                guard !resumed, !controller.isActive(thread: thread), controller.pendingApproval == nil,
                      record.status == .interruptedByShutdown, factory.count == 0, passEvidence.isEmpty,
                      engine._generationStreamStartCountForTesting == 0,
                      record.runtimeState?.toolCapabilityManifestSHA256Storage == previous["manifestDigest"] as? String,
                      nativeHistory().map({ $0.callID.uuidString }) == priorCallIDs else {
                    throw Failure("unarmed-resume-started-inference-backend-or-changed-task")
                }
                _ = try config.fixture(requiredIncrements: 1)
                unarmedRefused = true
            }
            try present(catalog)
            let grantDeadline = ContinuousClock.now.advanced(by: .seconds(180))
            while !state.continued {
                try check(until: grantDeadline)
                try publish(state.phase)
                try await Task.sleep(for: .milliseconds(100))
            }
            guard let access = runtime.computerApps.access(for: thread.runtimeDescriptor),
                  access.bundleIdentifier == Configuration.bundleID, runtime.computerApps.permissionState.isReady else {
                throw Failure("explicit-owned-app-grant-required")
            }
            grantRevision = access.revision.uuidString
            if config.phase == 2, grantRevision == previous["grantRevision"] as? String { throw Failure("old-volatile-grant-reused") }
            let deadline = ContinuousClock.now.advanced(by: .seconds(720))
            if config.phase == 1 {
                guard controller.send(prompt: Configuration.prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime) else {
                    throw Failure("physical-controller-send-rejected")
                }
                while !gate.held {
                    try check(until: deadline)
                    guard controller.isActive(thread: thread) else { throw Failure("task-ended-before-post-effect-shutdown-gate") }
                    try publish("real-inference-before-one-confirmed-effect")
                    try await Task.sleep(for: .milliseconds(50))
                }
                try publish("safe-post-effect-runtime-shutdown", force: true)
                try await runtime.shutdown()
                guard gate.joined, gate.cancelledByShutdown else { throw Failure("shutdown-gate-did-not-cancel-and-join") }
            } else {
                guard await controller.resumeInterruptedRun(in: thread, runtime: runtime, availableModels: [model]) else {
                    throw Failure("regranted-same-task-resume-rejected")
                }
            }
            while controller.isActive(thread: thread) || runtime.runSupervisor.hasActiveRun || runtime.computerApps.isRunning {
                try check(until: deadline)
                try publish("awaiting-same-task-terminal-state")
                try await Task.sleep(for: .milliseconds(100))
            }
            try verifyResult()
            try store.saveLocalChanges()
            verified = true
        }

        func observe(system: String, messages: [Chat.Message], tools: [ToolSpec], observation: Chat.Message?) async throws {
            let pass = passEvidence.count + 1
            guard pass <= (config.phase == 1 ? 7 : 4) else { throw Failure("prepared-pass-budget-exceeded") }
            let names = Set(try GGUFToolProtocol.promptMetadata(for: tools).names)
            let input = messages + (observation.map { [$0] } ?? [])
            let texts = [system] + input.map(\.content)
            let images = input.reduce(0) { $0 + $1.images.count }
            let anyNonce = texts.contains { $0.contains(config.nonce) }
            let owned = observation?.content.contains("App=" + Configuration.bundleID) == true
                && observation?.content.contains(config.nonce) == true
            let finalCounter = observation?.content.contains("Primary counter: \(config.initialCounter + 1)") == true
            passEvidence.append(["pass": pass, "tools": names.sorted(), "imageCount": images,
                "hasLiveComputerObservation": observation != nil, "ownedFixtureObserved": owned,
                "finalCounterObserved": finalCounter, "nonceInInput": anyNonce,
                "realStreamsBeforePass": engine._generationStreamStartCountForTesting])
            if pass == 1 {
                guard names == ["get_app_state"], images == 0, observation == nil, !anyNonce,
                      engine._generationStreamStartCountForTesting == 0 else {
                    throw Failure("first-real-pass-reused-native-observation-or-widened-tools")
                }
                // Retain the exact prepared text/tool metadata for diagnosis of
                // resumed model decisions. This first pass contains no native
                // observation or image and belongs only to this owned fixture.
                let inputURL = config.evidence.appendingPathComponent("phase\(config.phase)-prepared-first-input.json")
                try Configuration.write([
                    "kind": "prepared-first-physical-pass-before-tokenization",
                    "restartPhase": config.phase, "modelCase": config.modelCase,
                    "messages": DefaultMessageGenerator().generate(messages: [.system(system)] + messages),
                    "tools": names.sorted(), "realStreamsBeforePass": 0,
                    "nativeObservationPresent": false, "imageCount": 0,
                ], to: inputURL, initial: true)
                firstPreparedInputSHA256 = try Configuration.digest(Configuration.bytes(inputURL))
            } else {
                guard names == ComputerAppBackend.toolNames, images == 1, owned else {
                    throw Failure("real-pass-missing-exact-fresh-native-observation")
                }
            }
            let calls = try checkedHistory()
            if config.phase == 2 {
                let fresh = Array(calls.dropFirst(nativeCallsBeforePhaseTwo))
                guard calls.prefix(nativeCallsBeforePhaseTwo).map({ $0.callID.uuidString }) == priorCallIDs,
                      fresh.allSatisfy({ $0.toolName == "get_app_state" }) else { throw Failure("native-effect-replayed-after-restart") }
                if pass > 1 {
                    guard !fresh.isEmpty, finalCounter else { throw Failure("resumed-pass-lacked-fresh-final-counter") }
                    freshObservationSeen = true
                }
            } else if calls.contains(where: { $0.toolName == "click" }) {
                _ = try config.fixture(requiredIncrements: 1)
                guard finalCounter, controller.isActive(thread: thread), engine._generationStreamStartCountForTesting >= 2 else {
                    throw Failure("post-effect-boundary-not-physically-observed")
                }
                try verifyManifest()
                try store.saveLocalChanges()
                postEffectSHA256 = try Configuration.digest(Configuration.bytes(config.fixtureURL))
                try publish("confirmed-effect-awaiting-runtime-shutdown", force: true)
                try await gate.holdUntilShutdown()
            } else if engine._generationStreamStartCountForTesting >= 6 {
                throw Failure("phase-one-actual-stream-budget-before-effect")
            }
        }

        func nativeHistory() -> [AgentRuntime.ToolResult] {
            (thread.runRecords.first?.runtimeState?.toolHistory ?? []).filter { $0.providerWasInvokedStorage == true }
        }

        func checkedHistory() throws -> [AgentRuntime.ToolResult] {
            guard let saved = thread.runRecords.first?.runtimeState,
                  AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: saved) == nil else {
                throw Failure("unknown-side-effect-cannot-enter-positive-recovery")
            }
            let calls = nativeHistory()
            guard saved.toolHistory.allSatisfy({ ComputerAppBackend.toolNames.contains($0.toolName) }),
                  calls.allSatisfy({ $0.succeeded && $0.error == nil && ["get_app_state", "click"].contains($0.toolName) }),
                  calls.filter({ $0.toolName == "click" }).count <= 1,
                  calls.count <= nativeCallsBeforePhaseTwo + (config.phase == 1 ? 6 : 3) else {
                throw Failure("unexpected-native-call-failure-or-budget")
            }
            return calls
        }

        func verifyManifest() throws {
            guard thread.runRecords.count == 1, let record = thread.runRecords.first,
                  record.goal == Configuration.prompt, let saved = record.runtimeState,
                  let manifest = saved.toolCapabilityManifestStorage,
                  let digest = saved.toolCapabilityManifestSHA256Storage,
                  try manifest.canonicalSHA256() == digest, manifest.computerApp?.bundleIdentifier == Configuration.bundleID,
                  manifest.computerApp?.backendRevision == ComputerAppBackend.backendRevision,
                  manifest.workspaceRoot == nil, manifest.computerTarget == nil,
                  manifest.permissionProfile == [.computerControl], manifest.mcpServers.isEmpty, !manifest.projectMemoryEnabled,
                  Set(manifest.registeredDefinitions.map(\.name)) == ComputerAppBackend.toolNames,
                  !controller.interruptedRunRequiresManualReview(record), controller.pendingApproval == nil,
                  factory.count == 1 else { throw Failure("same-computer-only-frozen-authority-required") }
            if config.phase == 2, digest != previous["manifestDigest"] as? String { throw Failure("manifest-changed-across-hosts") }
            savedManifest = digest
            let nativeExchanges = saved.contextState.exchanges.filter { ComputerAppBackend.toolNames.contains($0.call.name) }
            let persisted = String(decoding: try JSONEncoder().encode(nativeExchanges), as: UTF8.self)
                + String(decoding: try JSONEncoder().encode(saved.toolHistory), as: UTF8.self)
            let cards = thread.messages.filter(\.isTool).map { $0.content + ($0.toolSummary ?? "") }
            // Inspect the durable native journal, not model-authored thoughts
            // or the user goal, which may legitimately mention the app itself.
            for marker in [config.nonce, "Primary counter:", "iVBORw0KGgo", "data:image/png"] {
                guard !persisted.contains(marker), cards.allSatisfy({ !$0.contains(marker) }) else {
                    throw Failure("raw-native-payload-in-durable-tool-state")
                }
            }
            guard nativeExchanges.allSatisfy({ $0.call.arguments.isEmpty }) else { throw Failure("native-arguments-persisted") }
        }

        func verifyResult() throws {
            try verifyManifest()
            let calls = try checkedHistory()
            let record = try XCTUnwrap(thread.runRecords.first)
            _ = try config.fixture(requiredIncrements: 1)
            guard calls.filter({ $0.toolName == "click" }).count == 1,
                  calls.first?.toolName == "get_app_state",
                  try Configuration.digest(Configuration.bytes(config.fixtureURL)) == postEffectSHA256 else {
                throw Failure("one-confirmed-effect-and-unchanged-post-shutdown-fixture-required")
            }
            if config.phase == 1 {
                guard record.status == .interruptedByShutdown, gate.joined, gate.cancelledByShutdown,
                      runtime.computerApps.access(for: thread.runtimeDescriptor) == nil, !engine.isModelLoaded,
                      record.lastError == "LLMmini closed before this task completed. Resume continues from its saved state.",
                      (2...6).contains(engine._generationStreamStartCountForTesting) else {
                    throw Failure("graceful-physical-shutdown-state-not-proven")
                }
            } else {
                let newCalls = Array(calls.dropFirst(nativeCallsBeforePhaseTwo))
                let answer = ThinkingParser.parse(thread.sortedMessages.last(where: { $0.role == "assistant" })?.content ?? "")
                    .answer.trimmingCharacters(in: .whitespacesAndNewlines)
                guard record.status == .completed, record.id.uuidString == previous["runID"] as? String,
                      unarmedRefused, freshObservationSeen, !newCalls.isEmpty,
                      newCalls.allSatisfy({ $0.toolName == "get_app_state" }),
                      calls.prefix(nativeCallsBeforePhaseTwo).map({ $0.callID.uuidString }) == priorCallIDs,
                      answer == String(config.initialCounter + 1), (2...4).contains(engine._generationStreamStartCountForTesting) else {
                    throw Failure("same-task-fresh-observation-no-replay-final-answer-not-proven")
                }
            }
        }

        func present(_ catalog: ModelLibrary) throws {
            let window = NSWindow(contentRect: NSRect(x: 70, y: 70, width: 708, height: 420),
                                  styleMask: [.titled, .closable], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.title = "LLMmini physical Computer restart — \(config.nonce) — phase \(config.phase)"
            window.contentView = NSHostingView(rootView: Panel(state: state, thread: thread, nonce: config.nonce)
                .environment(runtime).environment(store).environment(catalog))
            self.window = window
            window.makeKeyAndOrderFront(nil)
            try publish(config.phase == 1 ? "awaiting-explicit-fixture-grant" : "unarmed-refused-awaiting-explicit-fixture-grant", force: true)
        }

        func check(until deadline: ContinuousClock.Instant) throws {
            try Task.checkCancellation()
            guard !state.stopped, window?.isVisible == true, ContinuousClock.now < deadline,
                  ContinuousClock.now < started.advanced(by: .seconds(1_140)),
                  !thread.agentMode, !thread.projectContextEnabled, thread.projectPath == nil,
                  thread.projectBookmarkData == nil, !thread.councilEnabled,
                  controller.pendingApproval == nil,
                  engine._generationStreamStartCountForTesting <= (config.phase == 1 ? 6 : 4) else {
                throw Failure("operator-window-authority-or-runtime-bound")
            }
            _ = try config.fixture(requiredIncrements: config.phase == 2 ? 1 : nil)
            // No intervention in pending approvals or native calls; unexpected
            // authority fails and cleanup uses the ordinary cancellation path.
        }

        func publish(_ phase: String, force: Bool = false) throws {
            state.phase = phase
            guard force || Date().timeIntervalSince(lastPublish) >= 0.5 else { return }
            let now = Date()
            try Configuration.write(["schemaVersion": 1, "phase": phase, "restartPhase": config.phase,
                "fixtureNonce": config.nonce, "fixtureIdentity": config.fixtureIdentity.object,
                "hostPID": Int(hostIdentity.pid), "hostIdentity": hostIdentity.object,
                "windowID": window?.windowNumber ?? 0, "windowTitle": window?.title ?? "",
                "threadID": thread.id.uuidString, "runID": thread.runRecords.first?.id.uuidString ?? "",
                "backendCreations": factory.count, "preparedPasses": passEvidence.count,
                "realGenerationStreams": engine._generationStreamStartCountForTesting,
                "modelCase": config.modelCase, "modelFingerprint": savedFingerprint,
                "unarmedResumeRefused": unarmedRefused, "refreshedAtEpochSeconds": now.timeIntervalSince1970,
                "expiresAtEpochSeconds": now.timeIntervalSince1970 + 3], to: config.statusURL, initial: !statusWritten)
            statusWritten = true
            lastPublish = now
        }

        func cleanup() async {
            await controller.stopAndWait(using: runtime)
            await runtime.computerApps.shutdown()
            try? await runtime.unload()
            cleanupJoined = !controller.isActive(thread: thread) && !runtime.computerApps.isRunning
                && !runtime.runSupervisor.hasActiveRun
                && (runtime.runSupervisor.state == .idle || runtime.runSupervisor.state == .shutDown)
                && !engine.isModelLoaded && (!gate.held || gate.joined)
            if let window {
                for sheet in window.sheets { window.endSheet(sheet); sheet.orderOut(nil) }
                window.contentView = nil
                window.close()
            }
            window = nil
        }

        func finish(failure: Error?) throws {
            let success = failure == nil && verified && cleanupJoined
            let calls = nativeHistory()
            let value: [String: Any] = [
                "kind": "physical-mlx-two-host-computer-post-effect-no-replay", "status": success ? "passed" : "failed",
                "failureCode": (failure as? Failure)?.code ?? (failure == nil ? "" : "physical-acceptance-operation-failed"),
                "restartPhase": config.phase, "hostIdentity": hostIdentity.object, "fixtureIdentity": config.fixtureIdentity.object,
                "fixtureNonce": config.nonce, "storePath": config.store.path, "threadID": thread.id.uuidString,
                "runID": thread.runRecords.first?.id.uuidString ?? "", "runStatus": thread.runRecords.first?.status.rawValue ?? "",
                "manifestDigest": savedManifest, "sourceReceiptSHA256": config.sourceReceiptSHA256,
                "modelCase": config.modelCase, "modelPackagePath": config.package.path,
                "modelIdentifier": model?.id ?? "", "modelFingerprint": savedFingerprint,
                "thinking": "off", "temperature": thread.temperature, "topP": thread.topP,
                "seed": thread.seed, "maxTokens": thread.maxTokens, "kvCacheMode": thread.kvCacheMode.rawValue,
                "realGenerationStreams": engine._generationStreamStartCountForTesting, "preparedPasses": passEvidence,
                "nativeCallIDs": calls.map { $0.callID.uuidString }, "nativeCallNames": calls.map(\.toolName),
                "nativeCallsThisHost": max(0, calls.count - nativeCallsBeforePhaseTwo),
                "successfulClickCount": calls.filter { $0.toolName == "click" && $0.succeeded }.count,
                "initialCounter": config.initialCounter, "expectedFinalCounter": config.initialCounter + 1,
                "postEffectFixtureSHA256": postEffectSHA256, "unarmedResumeRefused": unarmedRefused,
                "firstPreparedInputSHA256": firstPreparedInputSHA256,
                "unarmedRealStreams": unarmedRefused ? 0 : -1, "unarmedBackendCreations": unarmedRefused ? 0 : -1,
                "freshObservationSeenAfterRestart": freshObservationSeen, "grantRevision": grantRevision,
                "backendCreations": factory.count, "shutdownGateHeld": gate.held, "shutdownGateJoined": gate.joined,
                "shutdownGateCancelled": gate.cancelledByShutdown, "cleanupJoined": cleanupJoined,
                "inferenceImplementation": "unmodified-native-MLX",
                "physicalInferenceObserved": engine._generationStreamStartCountForTesting > 0, "rawAXRecorded": false,
                "nativePermissionUIReset": false, "wholeItem3AcceptanceClaimed": false,
            ]
            try Configuration.write(value, to: config.receiptURL, initial: true)
            if !success { throw failure ?? Failure("physical-restart-cleanup-or-verification-failed") }
        }
    }
}
