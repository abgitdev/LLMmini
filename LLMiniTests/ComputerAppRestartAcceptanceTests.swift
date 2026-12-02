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

/// Two explicitly opted-in test-host processes, an isolated durable store and
/// the same independent AppKit fixture. Only model generation is scripted:
/// Computer selection, permissions, capture and AX use production components.
/// Phase one uses the graceful runtime shutdown path; this is not a crash test.
/// Keep an external process watchdog because synchronous native calls may stall.
final class ComputerAppRestartAcceptanceTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }
    @MainActor
    func testNativeAppRestartPhaseOneShutsDownSameDurableTask() async throws {
        try await verify(phase: 1)
    }

    @MainActor
    func testNativeAppRestartPhaseTwoRequiresExplicitGrantAndFreshObservation() async throws {
        try await verify(phase: 2)
    }

    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ code: String) { description = code }
    }

    @MainActor
    private func verify(phase: Int) async throws {
        let config = try Configuration.require(phase: phase)
        executionTimeAllowance = 600
        let harness = try Harness(config: config)
        var failure: Error?
        do { try await harness.run() }
        catch { failure = error }
        await harness.cleanup()
        try await harness.finish(failure: failure)
        if let failure { throw failure }
    }

    @MainActor
    private struct Configuration {
        nonisolated static let bundleID = "io.github.abgitdev.llmmini.computer-use-fixture"
        let phase: Int
        let evidence: URL
        let app: URL
        let store: URL
        let nonce: String
        let fixtureHash: String
        let fixturePID: pid_t
        let initialCounter: Int

        var statusURL: URL { evidence.appendingPathComponent("computer-app-restart-phase\(phase)-status.json") }
        var receiptURL: URL { evidence.appendingPathComponent("computer-app-restart-phase\(phase).json") }
        var fixtureURL: URL { evidence.appendingPathComponent("fixture-\(nonce).json") }
        var expectedAnswer: String { "Fresh fixture state verified." }

        static func require(phase: Int) throws -> Self {
            let env = ProcessInfo.processInfo.environment
            guard env["LLMINI_COMPUTER_APP_RESTART_PHASE\(phase)"] == "1" else {
                throw XCTSkip("Explicit isolated native app-restart phase \(phase) opt-in required")
            }
            guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
                  let evidencePath = env["LLMINI_COMPUTER_EVIDENCE_ROOT"],
                  let appPath = env["LLMINI_COMPUTER_FIXTURE_APP"],
                  let storePath = env["LLMINI_COMPUTER_RESTART_STORE"],
                  let nonce = env["LLMINI_COMPUTER_FIXTURE_NONCE"],
                  (1...64).contains(nonce.utf8.count),
                  nonce.utf8.allSatisfy({ (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0) || $0 == 45 }) else {
                throw Failure("exclusive-isolated-host-and-explicit-owned-paths-required")
            }
            let evidence = try localURL(evidencePath)
            let app = try localURL(appPath)
            let store = try localURL(storePath)
            guard (try? evidence.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
                  Bundle(url: app)?.bundleIdentifier == bundleID else {
                throw Failure("existing-owned-evidence-and-exact-fixture-app-required")
            }
            let data = try readData(evidence.appendingPathComponent("fixture-\(nonce).json"))
            let fixture = try object(data)
            guard fixture["nonce"] as? String == nonce,
                  fixture["bundleIdentifier"] as? String == bundleID,
                  let pid = fixture["processID"] as? NSNumber,
                  let count = fixture["primaryCounter"] as? NSNumber,
                  let running = NSRunningApplication(processIdentifier: pid.int32Value),
                  running.bundleURL?.standardizedFileURL == app else {
                throw Failure("independent-running-fixture-identity-required")
            }
            let config = Self(phase: phase, evidence: evidence, app: app, store: store, nonce: nonce,
                fixtureHash: digest(data), fixturePID: pid.int32Value, initialCounter: count.intValue)
            guard !FileManager.default.fileExists(atPath: config.statusURL.path),
                  !FileManager.default.fileExists(atPath: config.receiptURL.path) else {
                throw Failure("fresh-phase-evidence-required")
            }
            if phase == 1 {
                guard !FileManager.default.fileExists(atPath: store.path),
                      !FileManager.default.fileExists(atPath: store.path + "-wal"),
                      !FileManager.default.fileExists(atPath: store.path + "-shm") else {
                    throw Failure("phase-one-requires-new-isolated-store")
                }
            }
            return config
        }

        func verifyFixture() throws {
            guard let running = NSRunningApplication(processIdentifier: fixturePID), !running.isTerminated,
                  running.bundleURL?.standardizedFileURL == app,
                  try Self.digest(Self.readData(fixtureURL)) == fixtureHash else {
                throw Failure("independent-fixture-process-or-receipt-changed")
            }
        }

        static func localURL(_ path: String) throws -> URL {
            let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
            let allowed = repository.appendingPathComponent(".local").pathComponents
            let url = URL(fileURLWithPath: path).standardizedFileURL
            guard path.hasPrefix("/"), url == url.resolvingSymlinksInPath(),
                  url.pathComponents.count > allowed.count,
                  Array(url.pathComponents.prefix(allowed.count)) == allowed else {
                throw Failure("canonical-repository-local-path-required")
            }
            return url
        }

        static func readData(_ url: URL) throws -> Data {
            let snapshot = try BoundedFileReader.read(at: url, maximumBytes: 1_048_576)
            guard !snapshot.isTruncated else { throw Failure("bounded-evidence-required") }
            return snapshot.data
        }

        static func object(_ data: Data) throws -> [String: Any] {
            guard let value = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw Failure("invalid-evidence-object")
            }
            return value
        }

        static func digest(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
    }

    private actor Script {
        struct Pass: Sendable {
            let tools: Set<String>
            let imageCount: Int
            let ownedFixtureObserved: Bool
            let counterObserved: Bool
        }
        let nonce: String
        let counter: Int
        let answer: String
        let holds: Bool
        private(set) var passes: [Pass] = []

        init(nonce: String, counter: Int, answer: String, holds: Bool) {
            self.nonce = nonce; self.counter = counter; self.answer = answer; self.holds = holds
        }

        func stream(texts: [String], imageCount: Int, tools: Set<String>) throws -> AsyncThrowingStream<Generation, Error> {
            let observed = texts.contains { $0.contains("App=" + Configuration.bundleID) && $0.contains(nonce) }
            let counterObserved = texts.contains { $0.contains("Primary counter: \(counter)") }
            passes.append(.init(tools: tools, imageCount: imageCount,
                                ownedFixtureObserved: observed, counterObserved: counterObserved))
            guard passes.count <= 2 else { throw Failure("unexpected-extra-scripted-pass") }
            let first = passes.count == 1
            if first {
                guard tools == ["get_app_state"], imageCount == 0, !observed, !counterObserved,
                      texts.allSatisfy({ !$0.contains(nonce) }) else {
                    throw Failure("first-pass-reused-observation-or-widened-tools")
                }
            } else {
                guard observed, counterObserved, imageCount == 1, tools == ComputerAppBackend.toolNames else {
                    throw Failure("fresh-real-native-fixture-observation-not-proven")
                }
            }
            return AsyncThrowingStream { continuation in
                if first {
                    continuation.yield(.toolCall(ToolCall(function: .init(name: "get_app_state", arguments: [:]),
                                                         id: UUID().uuidString)))
                } else if holds {
                    continuation.yield(.chunk("The scripted model is waiting for graceful runtime shutdown."))
                    return
                } else {
                    continuation.yield(.chunk(answer))
                }
                continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 16, generationTokenCount: 4,
                    promptTime: 0.01, generationTime: 0.01, stopReason: .stop)))
                continuation.finish()
            }
        }
    }

    @MainActor @Observable
    final class Presentation {
        var phase = "awaiting-explicit-fixture-grant"
        var continued = false
        var stopped = false
    }

    @MainActor
    private struct Panel: View {
        let state: Presentation
        let thread: ChatThread
        let nonce: String
        let phase: Int
        var body: some View {
            VStack(alignment: .leading, spacing: 16) {
                Text("Computer app restart — phase \(phase)").font(.title2)
                Text("Allow only the independent Computer Use Fixture with nonce \(nonce). The model is scripted; this test reads the real fixture through native Computer tools.")
                TaskAccessControl(thread: thread).frame(width: 180)
                Text(state.phase).font(.headline).accessibilityIdentifier("computerAppRestart.phase")
                Text(phase == 1
                     ? "Continue starts one native inspection, then graceful shutdown of this isolated runtime. Keep the fixture running."
                     : "Restart must show Computer Off. Allow the same fixture, then Continue resumes the same durable task with one fresh inspection.")
                HStack {
                    Button("Continue verification") { state.continued = true }
                        .disabled(state.continued || state.stopped)
                        .accessibilityIdentifier("computerAppRestart.continue")
                    Button("Stop verification") { state.stopped = true }
                        .accessibilityIdentifier("computerAppRestart.stop")
                }
            }.padding(24).frame(width: 660)
        }
    }

    @MainActor
    private final class FactoryProbe {
        var creations = 0
    }

    @MainActor
    private final class Harness {
        let config: Configuration
        let store: ChatStore
        let thread: ChatThread
        let engine: LLMEngine
        let model: DiscoveredModel
        let runtime: RuntimeCoordinator
        let controller = ChatController()
        let state = Presentation()
        let script: Script
        let factory = FactoryProbe()
        let started = Date()
        var window: NSWindow?
        var previous: [String: Any] = [:]
        var verified = false
        var cleanupJoined = false
        var unarmedResumeRefused = false
        var unarmedFactoryCreations = -1
        var initialGrantRevision = ""
        var nativeCalls: [String] = []
        var savedManifest = ""
        var finalRunStatus = ""
        var recordedRunID = ""
        var shutdownDiagnostic = ""

        init(config: Configuration) throws {
            self.config = config
            if config.phase == 2 {
                previous = try Configuration.object(Configuration.readData(config.evidence.appendingPathComponent("computer-app-restart-phase1.json")))
                guard previous["status"] as? String == "passed",
                      let oldPID = previous["hostPID"] as? NSNumber,
                      oldPID.int32Value != ProcessInfo.processInfo.processIdentifier,
                      NSRunningApplication(processIdentifier: oldPID.int32Value) == nil,
                      previous["fixturePID"] as? Int == Int(config.fixturePID),
                      previous["fixtureSHA256"] as? String == config.fixtureHash,
                      previous["storePath"] as? String == config.store.path else {
                    throw Failure("successful-phase-one-host-exit-and-unchanged-fixture-required")
                }
            }
            store = try ChatStore(localStoreURL: config.store)
            if config.phase == 1 {
                guard store.threads.isEmpty else { throw Failure("new-empty-isolated-store-required") }
                thread = try store.createThread(mode: .local)
                thread.title = "Isolated native app restart acceptance"
                thread.agentMode = false
                thread.projectContextEnabled = false
                thread.projectPath = nil
                thread.projectBookmarkData = nil
                thread.thinkingEnabled = false
                thread.councilEnabled = false
                thread.agentInstructionsEnabled = false
                thread.userMemoryEnabled = false
                thread.projectMemoryEnabled = false
                thread.kvCacheMode = .off
                thread.automaticLongTaskContinuation = false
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
            model = DiscoveredModel(name: "Scripted native app restart model — no weights", inspection: .init(
                canonicalURL: config.store.deletingLastPathComponent().appendingPathComponent("nonexistent-scripted-model"),
                format: .mlxSafetensors, architecture: "qwen3_5", kind: .vlm,
                capabilities: .init(visionInput: .declared, toolCalling: .declared),
                weightLayout: .single("model.safetensors"), sizeBytes: 1,
                incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
            engine = LLMEngine(packageProbe: { _ in throw Failure("model-package-io-forbidden") },
                modelLoader: { _ in throw Failure("real-model-loading-forbidden") })
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            let script = Script(nonce: config.nonce, counter: config.initialCounter, answer: config.expectedAnswer, holds: config.phase == 1)
            self.script = script
            engine._installMLXFullHistoryTestingRuntime { _, messages, tools in
                let metadata = try GGUFToolProtocol.promptMetadata(for: tools)
                return try await script.stream(texts: messages.map(\.content),
                    imageCount: messages.reduce(0) { $0 + $1.images.count }, tools: Set(metadata.names))
            }
            let probe = factory
            let apps = ComputerAppCoordinator(backendFactory: { bundle in
                probe.creations += 1
                return try ComputerAppBackend(allowedBundleIdentifier: bundle)
            })
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(),
                                         memoryStore: PersistentMemoryStore(), computerApps: apps)
        }

        func run() async throws {
            try config.verifyFixture()
            if config.phase == 2 {
                let record = try XCTUnwrap(thread.runRecords.first)
                guard runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
                      record.runtimeState?.toolCapabilityManifestSHA256Storage == previous["manifestDigest"] as? String,
                      model.id == previous["modelIdentifier"] as? String else {
                    throw Failure("restart-restored-grant-or-changed-frozen-identity")
                }
                let resumed = await controller.resumeInterruptedRun(in: thread, runtime: runtime, availableModels: [model])
                unarmedFactoryCreations = factory.creations
                let passes = await script.passes
                guard !resumed, passes.isEmpty, factory.creations == 0,
                      !controller.isActive(thread: thread), controller.pendingApproval == nil,
                      record.status == .interruptedByShutdown,
                      record.runtimeState?.toolCapabilityManifestSHA256Storage == previous["manifestDigest"] as? String else {
                    throw Failure("unarmed-resume-started-work-or-changed-durable-task")
                }
                unarmedResumeRefused = true
            }
            try present()
            try await waitForGrant()
            if config.phase == 1 {
                guard controller.send(prompt: "Inspect the allowed app and report its current state. Do not click, type, change anything, use files or run commands.",
                    images: [], videos: [], docs: [], thread: thread, runtime: runtime) else {
                    throw Failure("production-controller-send-rejected")
                }
                try publish("waiting-for-native-inspection-and-held-scripted-pass")
                try await waitForPasses(2)
                try publish("graceful-isolated-runtime-shutdown")
                try await runtime.shutdown()
                try await waitForIdle()
            } else {
                guard await controller.resumeInterruptedRun(in: thread, runtime: runtime, availableModels: [model]) else {
                    throw Failure("explicit-same-app-resume-rejected")
                }
                try publish("resumed-same-task-awaiting-fresh-native-inspection")
                try await waitForIdle()
            }
            try verifyResult()
            try store.saveLocalChanges()
            verified = true
            try publish("verified-persisted-result")
        }

        func present() throws {
            let host = NSWindow(contentRect: NSRect(x: 70, y: 70, width: 708, height: 420),
                styleMask: [.titled, .closable], backing: .buffered, defer: false)
            host.title = "LLMmini — Computer app restart phase \(config.phase)"
            host.isReleasedWhenClosed = false
            host.contentView = NSHostingView(rootView: Panel(state: state, thread: thread, nonce: config.nonce, phase: config.phase)
                .environment(runtime))
            window = host
            host.makeKeyAndOrderFront(nil)
            try publish(config.phase == 1 ? "awaiting-explicit-fixture-grant" : "unarmed-resume-refused-awaiting-explicit-fixture-grant", initial: true)
            print("[ComputerAppRestart] STATUS: \(config.statusURL.path)")
        }

        func waitForGrant() async throws {
            while !state.continued { try check(); try await Task.sleep(for: .milliseconds(200)) }
            try check()
            guard let access = runtime.computerApps.access(for: thread.runtimeDescriptor),
                  access.bundleIdentifier == Configuration.bundleID,
                  runtime.computerApps.permissionState.isReady else {
                throw Failure("explicit-fixture-grant-and-live-os-permissions-required")
            }
            initialGrantRevision = access.revision.uuidString
            if config.phase == 2 {
                guard initialGrantRevision != previous["grantRevision"] as? String else {
                    throw Failure("prior-volatile-grant-reused")
                }
            }
        }

        func waitForPasses(_ expected: Int) async throws {
            while await script.passes.count < expected {
                try check()
                guard controller.isActive(thread: thread) else { throw Failure("controller-ended-before-scripted-hold") }
                try await Task.sleep(for: .milliseconds(100))
            }
        }

        func waitForIdle() async throws {
            while controller.isActive(thread: thread) || runtime.runSupervisor.hasActiveRun
                    || !supervisorJoined || runtime.computerApps.isRunning {
                try check(); try await Task.sleep(for: .milliseconds(100))
            }
        }

        var supervisorJoined: Bool {
            runtime.runSupervisor.state == .idle || runtime.runSupervisor.state == .shutDown
        }

        func check() throws {
            try Task.checkCancellation()
            guard !state.stopped, window?.isVisible == true, Date().timeIntervalSince(started) < 480 else {
                throw Failure("operator-stopped-window-closed-or-deadline")
            }
            guard !thread.agentMode, !thread.projectContextEnabled, thread.projectPath == nil,
                  thread.projectBookmarkData == nil, !thread.councilEnabled else {
                throw Failure("unexpected-workspace-or-council-authority")
            }
            try config.verifyFixture()
        }

        func verifyResult() throws {
            try config.verifyFixture()
            guard thread.runRecords.count == 1, let record = thread.runRecords.first,
                  let saved = record.runtimeState, let manifest = saved.toolCapabilityManifestStorage,
                  let digest = saved.toolCapabilityManifestSHA256Storage,
                  try manifest.canonicalSHA256() == digest,
                  manifest.computerApp?.bundleIdentifier == Configuration.bundleID,
                  manifest.computerApp?.backendRevision == ComputerAppBackend.backendRevision,
                  manifest.workspaceRoot == nil, manifest.computerTarget == nil,
                  manifest.permissionProfile == [.computerControl], manifest.mcpServers.isEmpty,
                  !manifest.projectMemoryEnabled,
                  Set(manifest.registeredDefinitions.map(\.name)) == ComputerAppBackend.toolNames,
                  factory.creations == 1, controller.pendingApproval == nil,
                  !controller.interruptedRunRequiresManualReview(record) else {
                throw Failure("frozen-computer-only-native-task-not-proven")
            }
            let calls = saved.toolHistory.filter { $0.providerWasInvokedStorage == true }
            guard calls.allSatisfy({ $0.toolName == "get_app_state" && $0.succeeded && $0.error == nil }),
                  calls.count == config.phase else { throw Failure("unexpected-native-provider-call-history") }
            nativeCalls = calls.map(\.toolName)
            savedManifest = digest
            recordedRunID = record.id.uuidString
            finalRunStatus = record.status.rawValue
            if config.phase == 1 {
                guard record.status == .interruptedByShutdown, runtime.computerApps.access(for: thread.runtimeDescriptor) == nil,
                      !engine.isModelLoaded,
                      record.lastError == "LLMmini closed before this task completed. Resume continues from its saved state." else {
                    throw Failure("graceful-shutdown-state-or-diagnostic-invalid")
                }
                shutdownDiagnostic = record.lastError ?? ""
            } else {
                guard record.status == .completed, record.id.uuidString == previous["runID"] as? String,
                      digest == previous["manifestDigest"] as? String,
                      thread.sortedMessages.contains(where: { $0.role == "assistant" && $0.content == config.expectedAnswer }) else {
                    throw Failure("same-task-fresh-native-resume-completion-not-proven")
                }
            }
            let persisted = String(decoding: try XCTUnwrap(record.runtimeStateData), as: UTF8.self)
            let cards = thread.messages.filter(\.isTool).map { $0.content + ($0.toolSummary ?? "") }
            for privateValue in [config.nonce, "Increment primary counter", "Primary counter:",
                                 "iVBORw0KGgo", "data:image/png"] {
                guard !persisted.contains(privateValue), cards.allSatisfy({ !$0.contains(privateValue) }) else {
                    throw Failure("native-observation-leaked-into-durable-tool-state")
                }
            }
            guard saved.contextState.exchanges.filter({ ComputerAppBackend.toolNames.contains($0.call.name) })
                .allSatisfy({ $0.call.arguments.isEmpty }) else {
                throw Failure("native-arguments-persisted")
            }
        }

        func publish(_ phase: String, initial: Bool = false) throws {
            state.phase = phase
            try Self.write(["phase": phase, "restartPhase": config.phase,
                "hostPID": ProcessInfo.processInfo.processIdentifier, "fixturePID": config.fixturePID,
                "threadID": thread.id.uuidString, "runID": thread.runRecords.first?.id.uuidString ?? "",
                "backendCreations": factory.creations, "unarmedResumeRefused": unarmedResumeRefused,
                "elapsedSeconds": Date().timeIntervalSince(started)], to: config.statusURL, initial: initial)
        }

        func cleanup() async {
            await controller.stopAndWait(using: runtime)
            await runtime.computerApps.shutdown()
            try? await runtime.unload()
            cleanupJoined = !controller.isActive(thread: thread) && !runtime.computerApps.isRunning
                && !runtime.runSupervisor.hasActiveRun && supervisorJoined && !engine.isModelLoaded
            if let window {
                for sheet in window.sheets { window.endSheet(sheet); sheet.orderOut(nil) }
                window.contentView = nil
                window.close()
            }
        }

        func finish(failure: Error?) async throws {
            let passes = await script.passes
            let passEvidence = passes.map { ["tools": $0.tools.sorted(), "imageCount": $0.imageCount,
                "ownedFixtureObserved": $0.ownedFixtureObserved, "counterObserved": $0.counterObserved] as [String: Any] }
            let persistedNativeCalls = thread.runRecords.first?.runtimeState?.toolHistory.filter {
                $0.providerWasInvokedStorage == true && ComputerAppBackend.toolNames.contains($0.toolName)
            }.map(\.toolName) ?? []
            let priorNativeCount = (previous["nativeCallsAcrossDurableTask"] as? [String])?.count ?? 0
            let success = failure == nil && verified && cleanupJoined && passes.count == 2
            let receipt: [String: Any] = ["kind": "two-host-app-restart-scripted-model-real-native-backend",
                "status": success ? "passed" : "failed", "restartPhase": config.phase,
                "failureCode": (failure as? Failure)?.description ?? (failure == nil ? "" : "acceptance-operation-failed"),
                "hostPID": ProcessInfo.processInfo.processIdentifier,
                "previousHostPID": previous["hostPID"] ?? 0,
                "fixturePID": config.fixturePID, "fixtureSHA256": config.fixtureHash,
                "fixtureReceiptUnchanged": (try? Configuration.digest(Configuration.readData(config.fixtureURL))) == config.fixtureHash,
                "storePath": config.store.path, "threadID": thread.id.uuidString,
                "runID": recordedRunID, "runStatus": finalRunStatus, "manifestDigest": savedManifest,
                "modelIdentifier": model.id, "modelGeneration": "scripted-no-model-weights",
                "backendRevision": ComputerAppBackend.backendRevision, "backendCreations": factory.creations,
                "nativeCallsAcrossDurableTask": persistedNativeCalls,
                "nativeCallsThisHost": max(0, persistedNativeCalls.count - priorNativeCount),
                "nativeCallCountEvidence": "persisted providerWasInvoked receipts; phase-two count subtracts phase one",
                "freshNativeObservationsSeenByScript": passes.filter { $0.ownedFixtureObserved && $0.counterObserved && $0.imageCount == 1 }.count,
                "scriptedPasses": passEvidence, "unarmedResumeRefused": unarmedResumeRefused,
                "unarmedBackendCreations": unarmedFactoryCreations, "grantRevision": initialGrantRevision,
                "shutdownMethod": config.phase == 1 ? "RuntimeCoordinator.shutdown" : "phase-one-host-exited",
                "shutdownDiagnostic": shutdownDiagnostic,
                "durableNativePayloadScrubbed": verified, "rawAXRecorded": false,
                "cleanupJoined": cleanupJoined, "elapsedSeconds": Date().timeIntervalSince(started)]
            try Self.write(receipt, to: config.receiptURL, initial: true)
            try publish(success ? "finished-passed" : "finished-failed")
            guard success else { throw Failure("native-app-restart-phase-failed") }
        }

        static func write(_ object: [String: Any], to url: URL, initial: Bool = false) throws {
            try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
                .write(to: url, options: initial ? .withoutOverwriting : .atomic)
        }
    }
}


/// Opt-in native target-process replacement check. The controlling test host
/// remains alive. Only the owned, harmless fixture is launched and asked to Quit.
/// The grant is selected through the coordinator API under an explicit test
/// opt-in; this is not physical Computer-menu or model reliability evidence.
final class ComputerAppTargetRelaunchAcceptanceTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }
    @MainActor
    func testNativeTargetQuitRelaunchInvalidatesObservationAndKeepsBundleGrant() async throws {
        let config = try RelaunchConfiguration.require()
        executionTimeAllowance = 240
        let harness = RelaunchHarness(config: config, owner: self)
        addTeardownBlock { @MainActor in await harness.cleanup() }
        var failure: Error?
        do { try await harness.run() } catch { failure = error }
        await harness.cleanup()
        try harness.finish(failure: failure)
        if let failure { throw failure }
    }

    private struct RelaunchFailure: Error, CustomStringConvertible {
        let description: String
        init(_ code: String) { description = code }
    }

    @MainActor
    private struct RelaunchConfiguration {
        static let bundleID = "io.github.abgitdev.llmmini.computer-use-fixture"
        let evidence: URL
        let app: URL
        let executable: URL
        let executableSHA256: String
        let firstNonce: String
        let secondNonce: String
        var statusURL: URL { evidence.appendingPathComponent("target-app-relaunch-status.json") }
        var resultURL: URL { evidence.appendingPathComponent("target-app-relaunch.json") }
        func receiptURL(_ nonce: String) -> URL { evidence.appendingPathComponent("fixture-\(nonce).json") }

        static func require() throws -> Self {
            let env = ProcessInfo.processInfo.environment
            guard env["LLMINI_COMPUTER_TARGET_RELAUNCH"] == "1" else {
                throw XCTSkip("Explicit owned-fixture native target Quit/relaunch opt-in required")
            }
            guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
                  let evidencePath = env["LLMINI_COMPUTER_EVIDENCE_ROOT"],
                  let appPath = env["LLMINI_COMPUTER_FIXTURE_APP"],
                  let first = env["LLMINI_COMPUTER_FIXTURE_NONCE"],
                  let second = env["LLMINI_COMPUTER_RELAUNCH_NONCE"], first != second,
                  !first.contains(second), !second.contains(first),
                  [first, second].allSatisfy({ value in
                      (1...64).contains(value.utf8.count) && value.utf8.allSatisfy {
                          (48...57).contains($0) || (65...90).contains($0) || (97...122).contains($0) || $0 == 45
                      }
                  }),
                  env.keys.allSatisfy({ !$0.hasPrefix("OPEN_COMPUTER_USE_") }) else {
                throw RelaunchFailure("exclusive-host-owned-paths-two-fresh-nonces-and-no-upstream-fixture-or-fallback-overrides-required")
            }
            let evidence = try localURL(evidencePath), app = try localURL(appPath)
            guard (try? evidence.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true,
                  try FileManager.default.contentsOfDirectory(atPath: evidence.path).isEmpty else {
                throw RelaunchFailure("empty-owned-evidence-directory-required")
            }
            // Bundle may return a relative executable URL with a base URL.
            // Materialize its absolute representation before comparing URLs;
            // this does not resolve symlinks or relax the canonical boundary.
            guard let bundle = Bundle(url: app), bundle.bundleIdentifier == bundleID,
                  let executable = bundle.executableURL?.absoluteURL, executable.isFileURL,
                  executable.lastPathComponent == "ComputerUseFixture",
                  bundle.object(forInfoDictionaryKey: "CFBundleName") as? String != "OpenComputerUseFixture" else {
                throw RelaunchFailure("exact-independent-fixture-bundle-and-executable-required")
            }
            guard executable == executable.resolvingSymlinksInPath(),
                  executable.deletingLastPathComponent().deletingLastPathComponent()
                    == app.appendingPathComponent("Contents", isDirectory: true) else {
                throw RelaunchFailure("canonical-fixture-executable-inside-owned-bundle-required")
            }
            guard FileManager.default.isExecutableFile(atPath: executable.path) else {
                throw RelaunchFailure("runnable-independent-fixture-executable-required")
            }
            guard NSRunningApplication.runningApplications(withBundleIdentifier: bundleID).isEmpty else {
                throw RelaunchFailure("no-existing-fixture-process-required")
            }
            return Self(evidence: evidence, app: app, executable: executable,
                executableSHA256: try digest(read(executable, maximumBytes: 16 * 1_048_576)),
                firstNonce: first, secondNonce: second)
        }

        static func localURL(_ path: String) throws -> URL {
            let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
            let allowed = repository.appendingPathComponent(".local").pathComponents
            let url = URL(fileURLWithPath: path).standardizedFileURL
            guard path.hasPrefix("/"), url == url.resolvingSymlinksInPath(),
                  url.pathComponents.count > allowed.count,
                  Array(url.pathComponents.prefix(allowed.count)) == allowed else {
                throw RelaunchFailure("canonical-repository-local-path-required")
            }
            return url
        }

        static func read(_ url: URL, maximumBytes: Int = 1_048_576) throws -> Data {
            let value = try BoundedFileReader.read(at: url, maximumBytes: maximumBytes)
            guard !value.isTruncated else { throw RelaunchFailure("bounded-fixture-evidence-required") }
            return value.data
        }
        static func digest(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
        static func object(_ data: Data) throws -> [String: Any] {
            guard let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw RelaunchFailure("invalid-independent-fixture-receipt")
            }
            return object
        }
    }

    /// Read independently from the target receipt and the product identity
    /// adapter. AppKit launchDate is optional and may be nil at didFinishLaunching.
    private struct RelaunchProcessBirth: Equatable {
        let seconds: UInt64
        let microseconds: UInt64

        static func capture(_ pid: pid_t) throws -> Self {
            guard pid > 1 else { throw RelaunchFailure("live-owned-target-pid-required") }
            var info = proc_bsdinfo()
            let size = Int32(MemoryLayout<proc_bsdinfo>.size)
            let count = withUnsafeMutablePointer(to: &info) {
                proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, $0, size)
            }
            guard count == size, info.pbi_pid == UInt32(pid), info.pbi_status != UInt32(SZOMB),
                  info.pbi_start_tvsec > 0, info.pbi_start_tvusec < 1_000_000 else {
                throw RelaunchFailure("independent-kernel-target-birth-unavailable")
            }
            return Self(seconds: info.pbi_start_tvsec, microseconds: info.pbi_start_tvusec)
        }

        func isNewer(than other: Self) -> Bool {
            seconds > other.seconds || (seconds == other.seconds && microseconds > other.microseconds)
        }
    }

    @MainActor
    private final class RelaunchHarness {
        struct OwnedFixture {
            let process: Process
            let lease: TestProcessLease
            let nonce: String
            let birth: RelaunchProcessBirth
            let initialCounter: Int
            let initialSHA256: String
        }
        let config: RelaunchConfiguration
        unowned let owner: XCTestCase
        let coordinator = ComputerAppCoordinator()
        let thread = ChatThread(title: "Isolated target Quit/relaunch native acceptance")
        let started = Date()
        var owned: [OwnedFixture] = []
        var launching: (process: Process, lease: TestProcessLease, birth: RelaunchProcessBirth?)?
        var runID: RunSupervisor.RunID?
        var backend: ComputerAppBackend?
        var access: ComputerAppAccess?
        var firstTerminalSHA256 = ""
        var staleError = ""
        var staleReturned = false
        var staleNativeEntry = false
        var verified = false
        var cleanupJoined = false
        var phases: [String] = []
        var cleanupFailures: [String] = []

        init(config: RelaunchConfiguration, owner: XCTestCase) {
            self.config = config
            self.owner = owner
        }

        func run() async throws {
            guard coordinator.permissionState.isReady else {
                throw RelaunchFailure("existing-native-accessibility-and-screen-recording-grants-required")
            }
            try publish("launch-first-owned-fixture")
            let first = try await launch(config.firstNonce)
            let choice = try XCTUnwrap(coordinator.availableApps().first { $0.bundleIdentifier == RelaunchConfiguration.bundleID })
            try coordinator.allow(choice, for: thread.runtimeDescriptor)
            let access = try XCTUnwrap(coordinator.access(for: thread.runtimeDescriptor))
            self.access = access
            let supervisor = RunSupervisor()
            let handle = try supervisor.start(operation: { _ in })
            _ = try await supervisor.wait(for: handle)
            runID = handle.id
            let backend = try await coordinator.begin(runID: handle.id, access: access, thread: thread.runtimeDescriptor)
            self.backend = backend
            try publish("observe-first-target")
            let old = try await backend.execute(request("get_app_state"))
            let oldIndex = try inspect(old, fixture: first)
            try requireReceipt(first, counter: first.initialCounter, events: ["launched"])

            try publish("graceful-quit-first-target-and-join")
            try await quit(first)
            try requireReceipt(first, counter: first.initialCounter, events: ["launched", "terminating"])
            firstTerminalSHA256 = try RelaunchConfiguration.digest(RelaunchConfiguration.read(config.receiptURL(first.nonce)))
            try requireSameGrant()
            try publish("launch-new-process-same-bundle")
            let second = try await launch(config.secondNonce)
            guard second.process.processIdentifier != first.process.processIdentifier,
                  second.birth.isNewer(than: first.birth) else {
                throw RelaunchFailure("different-target-pid-and-kernel-process-birth-required")
            }
            try requireSameGrant()
            try publish("reject-old-ax-capability-before-native-entry")
            let proof = AgentRuntime.ComputerMutationExecutionProof()
            do {
                _ = try await AgentRuntime.ComputerMutationExecutionScope.$current.withValue(proof) {
                    try await backend.execute(request("click", ["element_index": oldIndex]))
                }
                staleReturned = true
            } catch let error as ComputerAppBackendError {
                staleError = error.safeDiagnostic.rawValue
                guard error == .observationRequired, !error.mutationOutcomeUnknown else {
                    staleNativeEntry = proof.mayHaveChangedWindow
                    throw RelaunchFailure("stale-target-action-must-be-clean-observation-required-not-unknown-or-stopped")
                }
            } catch {
                staleNativeEntry = proof.mayHaveChangedWindow
                throw error
            }
            staleNativeEntry = proof.mayHaveChangedWindow
            try requireReceipt(second, counter: second.initialCounter, events: ["launched"])
            guard try RelaunchConfiguration.digest(RelaunchConfiguration.read(config.receiptURL(second.nonce))) == second.initialSHA256 else {
                throw RelaunchFailure("stale-action-changed-new-target-receipt")
            }
            try requireOldReceiptUnchanged()
            guard !staleReturned, !staleNativeEntry, !(await backend.isStopped) else {
                throw RelaunchFailure("old-target-capability-entered-native-returned-success-or-destroyed-recoverable-backend")
            }
            // Rejection must clear observation. An identical second request
            // cannot silently refresh or become authorized without an explicit read.
            do {
                _ = try await backend.execute(request("click", ["element_index": oldIndex]))
                throw RelaunchFailure("stale-capability-became-admissible-without-explicit-observation")
            } catch ComputerAppBackendError.observationRequired {}
            try requireReceipt(second, counter: second.initialCounter, events: ["launched"])
            guard try RelaunchConfiguration.digest(RelaunchConfiguration.read(config.receiptURL(second.nonce))) == second.initialSHA256 else {
                throw RelaunchFailure("second-stale-action-changed-new-target-receipt")
            }
            try requireSameGrant()
            try publish("explicitly-observe-relaunched-target")
            let fresh = try await backend.execute(request("get_app_state"))
            let freshIndex = try inspect(fresh, fixture: second)
            // Numeric indices may coincide across snapshots. Fresh authority is
            // established by this read, never by inequality of numeric labels.
            try publish("one-fresh-counter-action-and-independent-receipt")
            let actionProof = AgentRuntime.ComputerMutationExecutionProof()
            _ = try await AgentRuntime.ComputerMutationExecutionScope.$current.withValue(actionProof) {
                try await backend.execute(request("click", ["element_index": freshIndex]))
            }
            guard actionProof.mayHaveChangedWindow else { throw RelaunchFailure("fresh-action-did-not-enter-real-native-worker") }
            try await wait { try self.receipt(second)["primaryCounter"] as? Int == second.initialCounter + 1 }
            try requireReceipt(second, counter: second.initialCounter + 1, events: ["launched", "primary-button-action"])
            try requireOldReceiptUnchanged()
            let final = try await backend.execute(request("get_app_state"))
            _ = try inspect(final, fixture: second, counter: second.initialCounter + 1)
            try requireSameGrant()
            verified = true
            try publish("target-relaunch-native-oracles-verified")
        }

        func request(_ name: String, _ fields: [String: Any] = [:]) throws -> ComputerAppRequest {
            ComputerAppRequest(name: name, argumentsJSON: try JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys]))
        }

        func launch(_ nonce: String) async throws -> OwnedFixture {
            guard NSRunningApplication.runningApplications(withBundleIdentifier: RelaunchConfiguration.bundleID).isEmpty,
                  !FileManager.default.fileExists(atPath: config.receiptURL(nonce).path),
                  try RelaunchConfiguration.digest(RelaunchConfiguration.read(config.executable, maximumBytes: 16 * 1_048_576)) == config.executableSHA256 else {
                throw RelaunchFailure("target-launch-identity-or-freshness-changed")
            }
            let process = Process()
            process.executableURL = config.executable
            process.arguments = ["--receipt-directory", config.evidence.path, "--nonce", nonce]
            process.standardOutput = FileHandle.nullDevice
            process.standardError = FileHandle.nullDevice
            // The fixture has no input IPC. Only its AppKit button can change
            // its counter; this test never writes fixture-<nonce>.json.
            try process.run()
            let lease = owner.registerOwnedProcess(process)
            launching = (process, lease, try? RelaunchProcessBirth.capture(process.processIdentifier))
            try await wait { FileManager.default.fileExists(atPath: self.config.receiptURL(nonce).path) }
            let data = try RelaunchConfiguration.read(config.receiptURL(nonce))
            let object = try RelaunchConfiguration.object(data)
            guard process.isRunning,
                  let running = NSRunningApplication(processIdentifier: process.processIdentifier),
                  running.bundleURL?.standardizedFileURL == config.app,
                  running.localizedName != "OpenComputerUseFixture",
                  running.executableURL?.standardizedFileURL == config.executable,
                  object["processID"] as? Int == Int(process.processIdentifier),
                  let initialCounter = object["initialCounter"] as? Int else {
                throw RelaunchFailure("native-target-process-and-independent-launch-receipt-disagree")
            }
            let birth = try RelaunchProcessBirth.capture(process.processIdentifier)
            let fixture = OwnedFixture(process: process, lease: lease, nonce: nonce, birth: birth,
                initialCounter: initialCounter, initialSHA256: RelaunchConfiguration.digest(data))
            owned.append(fixture)
            launching = nil
            try requireReceipt(fixture, counter: initialCounter, events: ["launched"])
            return fixture
        }

        func receipt(_ fixture: OwnedFixture) throws -> [String: Any] {
            let object = try RelaunchConfiguration.object(RelaunchConfiguration.read(config.receiptURL(fixture.nonce)))
            guard object["nonce"] as? String == fixture.nonce,
                  object["bundleIdentifier"] as? String == RelaunchConfiguration.bundleID,
                  object["processID"] as? Int == Int(fixture.process.processIdentifier),
                  object["processBirthSource"] as? String == "proc_pidinfo-PROC_PIDTBSDINFO",
                  (object["processStartSeconds"] as? NSNumber)?.uint64Value == fixture.birth.seconds,
                  (object["processStartMicroseconds"] as? NSNumber)?.uint64Value == fixture.birth.microseconds else {
                throw RelaunchFailure("independent-receipt-identity-changed")
            }
            return object
        }

        func requireReceipt(_ fixture: OwnedFixture, counter: Int, events: [String]) throws {
            let object = try receipt(fixture)
            guard object["primaryCounter"] as? Int == counter,
                  object["secondaryCounter"] as? Int == 0, object["text"] as? String == "",
                  (object["events"] as? [[String: Any]])?.compactMap({ $0["event"] as? String }) == events else {
                throw RelaunchFailure("independent-counter-or-exact-fixture-events-disagree")
            }
        }

        func requireLive(_ fixture: OwnedFixture) throws -> NSRunningApplication {
            guard fixture.process.isRunning,
                  let running = NSRunningApplication(processIdentifier: fixture.process.processIdentifier),
                  !running.isTerminated,
                  try RelaunchProcessBirth.capture(fixture.process.processIdentifier) == fixture.birth,
                  running.bundleURL?.standardizedFileURL == config.app,
                  running.executableURL?.standardizedFileURL == config.executable,
                  NSRunningApplication.runningApplications(withBundleIdentifier: RelaunchConfiguration.bundleID)
                    .map(\.processIdentifier) == [fixture.process.processIdentifier] else {
                throw RelaunchFailure("owned-target-process-changed-or-duplicate-bundle-running")
            }
            return running
        }

        func quit(_ fixture: OwnedFixture) async throws {
            let running = try requireLive(fixture)
            guard running.terminate() else { throw RelaunchFailure("owned-target-graceful-quit-refused") }
            try await wait { !fixture.process.isRunning && running.isTerminated }
            guard fixture.process.terminationStatus == 0,
                  (try receipt(fixture)["events"] as? [[String: Any]])?.last?["event"] as? String == "terminating" else {
                throw RelaunchFailure("real-nsapplication-quit-and-normal-process-exit-not-proven")
            }
        }

        func inspect(_ response: ComputerAppResponse, fixture: OwnedFixture, counter: Int? = nil) throws -> String {
            _ = try requireLive(fixture)
            guard !response.isError, response.images.count == 1,
                  response.text.contains("App=" + RelaunchConfiguration.bundleID),
                  response.text.contains(fixture.nonce),
                  response.text.contains("Primary counter: \(counter ?? fixture.initialCounter)"),
                  !response.text.contains(fixture.nonce == config.firstNonce ? config.secondNonce : config.firstNonce) else {
                throw RelaunchFailure("fresh-native-target-observation-not-proven")
            }
            let lines = response.text.components(separatedBy: .newlines).filter {
                $0.contains("Increment primary counter") && !$0.hasPrefix("The focused UI element")
            }
            guard lines.count == 1, let line = lines.first else { throw RelaunchFailure("unique-fresh-counter-element-required") }
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            let index = trimmed.prefix { $0.isASCII && $0.isNumber }
            guard !index.isEmpty, index.count <= 6,
                  trimmed.dropFirst(index.count).first?.isWhitespace == true else {
                throw RelaunchFailure("fresh-native-element-index-required")
            }
            return String(index)
        }

        func requireSameGrant() throws {
            guard let access, coordinator.access(for: thread.runtimeDescriptor) == access,
                  access.bundleIdentifier == RelaunchConfiguration.bundleID,
                  coordinator.isRunning, coordinator.permissionState.isReady,
                  !thread.agentMode, thread.projectPath == nil, thread.projectBookmarkData == nil else {
                throw RelaunchFailure("bundle-scoped-grant-or-computer-only-authority-changed")
            }
        }

        func requireOldReceiptUnchanged() throws {
            guard try RelaunchConfiguration.digest(RelaunchConfiguration.read(config.receiptURL(config.firstNonce))) == firstTerminalSHA256 else {
                throw RelaunchFailure("terminated-old-target-receipt-changed")
            }
        }

        func wait(_ condition: () throws -> Bool) async throws {
            let deadline = Date().addingTimeInterval(15)
            while !(try condition()) {
                try Task.checkCancellation()
                guard Date() < deadline, Date().timeIntervalSince(started) < 180 else {
                    throw RelaunchFailure("bounded-native-target-wait-expired")
                }
                try await Task.sleep(for: .milliseconds(100))
            }
        }

        func publish(_ phase: String) throws {
            phases.append(phase)
            try write(["phase": phase, "hostPID": ProcessInfo.processInfo.processIdentifier,
                "fixturePIDs": owned.map { Int($0.process.processIdentifier) },
                "fixtureNonces": owned.map(\.nonce), "bundleID": RelaunchConfiguration.bundleID,
                "fixtureExecutable": config.executable.path], to: config.statusURL)
        }

        func cleanup() async {
            if let runID { await coordinator.finish(runID: runID) }
            runID = nil
            for fixture in owned.reversed() {
                if let app = try? requireLive(fixture) { _ = app.terminate() }
                if !(await fixture.lease.cleanup()) { cleanupFailures.append("owned-fixture-quit-not-joined") }
            }
            // A launch failing before a receipt is verified remains our exact
            // Process child even if AppKit never registers an application.
            if let launching {
                if launching.process.isRunning,
                   let birth = launching.birth,
                   (try? RelaunchProcessBirth.capture(launching.process.processIdentifier)) == birth,
                   let app = NSRunningApplication(processIdentifier: launching.process.processIdentifier),
                   app.executableURL?.standardizedFileURL == config.executable,
                   app.bundleURL?.standardizedFileURL == config.app {
                    _ = app.terminate()
                }
                if !(await launching.lease.cleanup()) { cleanupFailures.append("unverified-owned-launch-not-joined") }
            }
            cleanupJoined = !coordinator.isRunning && owned.allSatisfy { !$0.process.isRunning }
                && launching?.process.isRunning != true && cleanupFailures.isEmpty
        }

        func finish(failure: Error?) throws {
            let fixtureEvidence: [[String: Any]] = owned.map { fixture in
                let data = try? RelaunchConfiguration.read(config.receiptURL(fixture.nonce))
                return ["nonce": fixture.nonce, "processID": Int(fixture.process.processIdentifier),
                    "processStartSeconds": fixture.birth.seconds,
                    "processStartMicroseconds": fixture.birth.microseconds,
                    "processBirthSource": "independent-proc_pidinfo-PROC_PIDTBSDINFO",
                    "initialCounter": fixture.initialCounter, "initialReceiptSHA256": fixture.initialSHA256,
                    "finalReceiptSHA256": data.map(RelaunchConfiguration.digest) ?? ""]
            }
            let sourceUnchanged = (try? RelaunchConfiguration.digest(
                RelaunchConfiguration.read(config.executable, maximumBytes: 16 * 1_048_576))) == config.executableSHA256
            let success = failure == nil && verified && cleanupJoined && sourceUnchanged
            try write(["kind": "native-target-quit-relaunch-same-host-same-bundle-grant",
                "status": success ? "passed" : "failed",
                "failureCode": (failure as? RelaunchFailure)?.description ?? (failure == nil ? "" : "native-acceptance-operation-failed"),
                "backendRevision": ComputerAppBackend.backendRevision,
                "hostPID": ProcessInfo.processInfo.processIdentifier,
                "grantSelection": "explicit-opt-in-test-coordinator-api", "grantRevision": access?.revision.uuidString ?? "",
                "modelGeneration": "none", "physicalComputerMenuClaimed": false,
                "fixtureBundle": config.app.path, "fixtureExecutableSHA256": config.executableSHA256,
                "fixtureExecutableUnchanged": sourceUnchanged,
                "quitMethod": "NSRunningApplication.terminate-and-independent-terminating-receipt-and-normal-child-exit",
                "fixtureLaunchMethod": "exact-owned-app-executable-Process-child",
                "fixtures": fixtureEvidence, "staleDiagnostic": staleError,
                "staleActionReturned": staleReturned, "staleActionEnteredNative": staleNativeEntry,
                "firstTerminalReceiptSHA256": firstTerminalSHA256,
                "sameBackendFreshObservationAndSingleCounterIncrementVerified": verified,
                "rawNativeObservationPersisted": false, "phases": phases,
                "cleanupJoined": cleanupJoined, "cleanupFailures": cleanupFailures,
                "elapsedSeconds": Date().timeIntervalSince(started)], to: config.resultURL)
            guard success else { throw RelaunchFailure("native-target-relaunch-gate-failed") }
        }

        func write(_ object: [String: Any], to url: URL) throws {
            let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys, .prettyPrinted])
            guard data.count <= 1_048_576 else { throw RelaunchFailure("bounded-native-gate-evidence-required") }
            try data.write(to: url, options: .atomic)
        }
    }
}

/// Two isolated test-host processes over one owned store. Phase one persists an
/// explicit task-only grant; phase two uses real A1 generation/native AX only.
final class Build293ScheduledRelaunchAcceptanceTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }
    @MainActor func testBuild293ScheduledGrantPhaseOnePersistsWithoutOrdinaryAccess() async throws { try await verify(phase: 1) }
    @MainActor func testBuild293ScheduledGrantPhaseTwoRunsChatAndComputerAfterRelaunch() async throws { try await verify(phase: 2) }
    private struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }
    private struct Catalog: ModelCatalogScanning {
        let model: DiscoveredModel
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: [model]) }
    }
    @MainActor private func verify(phase: Int) async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              env["LLMINI_BUILD293_SCHEDULE_PHASE"] == String(phase),
              let raw = env["LLMINI_BUILD293_SCHEDULE_ROOT"], let package = env["LLMINI_BUILD293_MODEL"] else {
            throw XCTSkip("Explicit isolated scheduled relaunch/model fixture opt-in required")
        }
        executionTimeAllowance = 1500
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        let root = URL(fileURLWithPath: raw).standardizedFileURL
        guard root.path.hasPrefix(repository.appendingPathComponent(".local/").path + "/"), root == root.resolvingSymlinksInPath(),
              ProcessLifecycleProofGate.permits(bundleIdentifier: Bundle.main.bundleIdentifier,
                                                environment: ProcessInfo.processInfo.environment)
        else { throw Failure(message: "Owned paths and an opted-in Debug test host required") }
        let launch = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("fixture/launch.json"))) as? [String: Any])
        let appURL = URL(fileURLWithPath: try XCTUnwrap(launch["app"] as? String)), nonce = try XCTUnwrap(launch["nonce"] as? String)
        let fixturePID = try XCTUnwrap((launch["pid"] as? NSNumber)?.int32Value)
        let fixture = try XCTUnwrap(NSRunningApplication(processIdentifier: fixturePID))
        XCTAssertEqual(fixture.bundleURL?.standardizedFileURL, appURL)
        let fixtureReceipt = URL(fileURLWithPath: try XCTUnwrap(launch["receipt"] as? String)), originalFixtureBytes = try Data(contentsOf: fixtureReceipt)
        let reportURL = root.appendingPathComponent("phase\(phase).json")
        XCTAssertFalse(FileManager.default.fileExists(atPath: reportURL.path))
        var previous: [String: Any] = [:]
        if phase == 2 {
            previous = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: root.appendingPathComponent("phase1.json"))) as? [String: Any])
            let oldPID = try XCTUnwrap((previous["hostPID"] as? NSNumber)?.int32Value)
            XCTAssertNotEqual(oldPID, ProcessInfo.processInfo.processIdentifier)
            XCTAssertNil(NSRunningApplication(processIdentifier: oldPID), "The first isolated host has exited")
            XCTAssertEqual(previous["status"] as? String, "passed")
        }
        let directory = root.appendingPathComponent("schedule-store")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let store = try ChatStore(localStoreURL: directory.appendingPathComponent("Chats.store"))
        let model = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: URL(fileURLWithPath: package)))
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")), sharedMemoryStore: PersistentMemoryStore())
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(model: model))
        await library.scan(); library.selectedModelID = model.id
        let routing = ChatModelRouting(owners: owners, store: store); routing.installControllerAdmission(library: library)
        routing.restoreRoutes()
        let runtime = owners.primary.runtime, controller = owners.primary.controller
        var controlledNow = Date()
        let coordinator = ScheduledTaskCoordinator(store: store, environment: .init(
            lane: { chat in
                guard let stamp = try? routing.route(for: chat, library: library), let lane = try? routing.lane(for: stamp) else { return nil }
                return .init(runtime: lane.runtime, controller: lane.controller)
            },
            model: { try? routing.model(for: $0, library: library) },
            validateLoading: { chat in try routing.validateLoading(routing.route(for: chat, library: library), thread: chat, library: library) },
            validateLoaded: { chat in try routing.validateLoaded(routing.route(for: chat, library: library), thread: chat, library: library) },
            publishRoutes: { routing.restoreRoutes() },
            beginPreparation: { library.beginComposerPreparation(for: $0) }, endPreparation: { library.endComposerPreparation(for: $0) },
            modelForChoice: { choice in library.models.first { $0.id == choice.modelIdentifier && $0.packageFormat == choice.format && $0.isLoadable } },
            selectModelChoice: { choice, chat, turn in
                guard let selected = library.models.first(where: { $0.id == choice.modelIdentifier && $0.packageFormat == choice.format }) else { throw ScheduledTaskError.unavailableModel }
                if let current = try routing.choice(for: chat), current.modelIdentifier == choice.modelIdentifier, current.use == .single,
                   let stamp = try? routing.route(for: chat, library: library) {
                    if !turn.matchesModelRoute(stamp) { try store.saveQueuedModelChoice(current, for: turn, in: chat) }
                } else { try routing.select(selected, use: .single, for: chat, preparingQueuedTurn: turn) }
            }, routeStamp: { try routing.route(for: $0, library: library) }),
            defaults: MemoryOnlyTestDefaults(), managesPower: false, clock: { controlledNow })
        var failure: Error?, report: [String: Any] = ["phase": phase, "hostPID": ProcessInfo.processInfo.processIdentifier,
            "bundleID": Bundle.main.bundleIdentifier ?? "", "home": NSHomeDirectory(), "fixturePID": fixturePID,
            "model": package, "clock": "wall-clock due wait after relaunch; actual admission date frozen by production send", "grantSelection": "explicit coordinator API under test opt-in; native Allow click separately exercised in specimens"]
        report["macOSAccessibility"] = runtime.computerApps.permissionState.accessibility
        report["macOSScreenCapture"] = runtime.computerApps.permissionState.screenCapture
        let started = Date()
        do {
            let thread: ChatThread
            let computer: ScheduledTask
            if phase == 1 {
                XCTAssertTrue(store.threads.isEmpty)
                thread = try store.createThread(mode: .local)
                try routing.select(model, use: .single, for: thread)
                try store.updateChatSettings(thread, operation: "isolated scheduled acceptance settings") {
                    $0.thinkingEnabled = true; $0.maxTokens = 0; $0.userMemoryEnabled = false
                    $0.projectMemoryEnabled = false; $0.agentInstructionsEnabled = false; $0.councilEnabled = false
                    $0.agentMode = false; $0.projectContextEnabled = false; $0.historyLimit = 0
                }
                let firstRun = controlledNow.addingTimeInterval(2)
                let choice = try JSONEncoder().encode(ChatModelChoice(model: model, use: .single))
                let app = ComputerAppChoice(bundleIdentifier: "io.github.abgitdev.llmmini.computer-use-fixture", applicationName: "Scheduled Computer Fixture")
                let selection = try await runtime.computerApps.scheduledSelection(app, observationMode: .accessibleText)
                _ = try await coordinator.create(.init(title: "Scheduled Chat", instructions: "Reply exactly READY.", firstRunAt: firstRun,
                    recurrence: .once, destination: .thisChat, modelChoiceData: choice, mode: .chat), origin: .user, in: thread)
                computer = try await coordinator.create(.init(title: "Scheduled Computer", instructions: "Inspect the application allowed for this task. Call get_app_state to read its current window. Report the exact fresh fixture nonce and Primary counter shown in the app. Do not modify the app. State what tomorrow means relative to the frozen execution date.", firstRunAt: firstRun.addingTimeInterval(1),
                    recurrence: .once, destination: .thisChat, modelChoiceData: choice, mode: .computer, computerSelection: selection), origin: .user, in: thread)
                XCTAssertTrue(computer.runs.isEmpty); XCTAssertFalse(runtime.engine.isModelLoaded)
                report["firstRun"] = firstRun.timeIntervalSince1970
            } else {
                thread = try XCTUnwrap(store.threads.first)
                computer = try XCTUnwrap(coordinator.tasks.first { $0.title == "Scheduled Computer" })
                let lastDue = Date(timeIntervalSince1970: try XCTUnwrap(previous["firstRun"] as? Double)).addingTimeInterval(1)
                while Date() < lastDue { try await Task.sleep(for: .milliseconds(100)) }
                controlledNow = Date()
                XCTAssertEqual(thread.id.uuidString, previous["threadID"] as? String)
                XCTAssertEqual(computer.id.uuidString, previous["taskID"] as? String)
                let before = runtime.engine._generationStreamStartCountForTesting
                let deadline = Date().addingTimeInterval(1200)
                while coordinator.tasks.contains(where: { $0.latestRun?.status != .completed }) || controller.isGenerating {
                    guard Date() < deadline else { throw Failure(message: "Scheduled native/model acceptance deadline: \(coordinator.tasks.map { $0.latestRun?.detail ?? $0.title })") }
                    await coordinator.tick()
                    if coordinator.tasks.contains(where: { $0.latestRun?.status.isTerminal == true && $0.latestRun?.status != .completed }) {
                        throw Failure(message: "Scheduled task ended without success: \(coordinator.tasks.map { "\($0.title): \($0.latestRun?.status.rawValue ?? "none") \($0.latestRun?.detail ?? "")" })")
                    }
                    try await Task.sleep(for: .milliseconds(250))
                }
                _ = try await runtime.waitForCurrentRun()
                let chat = try XCTUnwrap(coordinator.tasks.first { $0.title == "Scheduled Chat" }), run = try XCTUnwrap(computer.latestRun)
                XCTAssertEqual(chat.latestRun?.status, .completed); XCTAssertEqual(run.status, .completed)
                let recordID = try XCTUnwrap(run.agentRunID), record = try XCTUnwrap(thread.runRecords.first { $0.id == recordID })
                let saved = try XCTUnwrap(record.runtimeState), manifest = try XCTUnwrap(saved.toolCapabilityManifestStorage)
                let calls = saved.toolHistory.filter { $0.providerWasInvokedStorage == true }
                XCTAssertTrue(calls.contains { $0.toolName == "get_app_state" && $0.succeeded })
                XCTAssertEqual(manifest.computerApp?.bundleIdentifier, "io.github.abgitdev.llmmini.computer-use-fixture")
                XCTAssertNil(manifest.workspaceRoot); XCTAssertNil(manifest.computerTarget)
                XCTAssertEqual(manifest.permissionProfile, [.computerControl]); XCTAssertTrue(manifest.mcpServers.isEmpty)
                let answers = thread.sortedMessages.filter { $0.role == "assistant" }.map(\.content)
                XCTAssertTrue(answers.contains { ThinkingParser.parse($0).answer.contains("READY") })
                XCTAssertTrue(answers.contains { ThinkingParser.parse($0).answer.contains(nonce) }, "Nonce exists only in the real fixture observation")
                XCTAssertNotNil(run.executionDate); XCTAssertNotNil(run.executionTimeZone)
                let count = computer.runs.count; await coordinator.tick(); XCTAssertEqual(computer.runs.count, count)
                let generations = runtime.engine._generationStreamStartCountForTesting
                try coordinator.revokeAppAccess(computer)
                try await coordinator.runNow(computer)
                XCTAssertEqual(computer.latestRun?.status, .skipped)
                XCTAssertEqual(runtime.engine._generationStreamStartCountForTesting, generations)
                XCTAssertGreaterThan(generations, before)
                XCTAssertTrue(thread.thinkingEnabled); XCTAssertEqual(thread.maxTokens, 0)
                report["answers"] = answers; report["nativeCalls"] = calls.map(\.toolName)
                report["successfulRunID"] = run.id.uuidString; report["agentRecordID"] = recordID.uuidString
                report["frozenExecutionDate"] = run.executionDate?.timeIntervalSince1970
                report["frozenTimeZone"] = run.executionTimeZone
                report["revokedRunStatus"] = computer.latestRun?.status.rawValue
                report["firstRun"] = previous["firstRun"]
            }
            XCTAssertNil(runtime.computerApps.access(for: thread.runtimeDescriptor))
            XCTAssertNil(owners.secondary.runtime.computerApps.access(for: thread.runtimeDescriptor))
            XCTAssertEqual(try Data(contentsOf: fixtureReceipt), originalFixtureBytes)
            report["threadID"] = thread.id.uuidString; report["taskID"] = computer.id.uuidString
            report["grantPersisted"] = computer.computerGrantData != nil; report["ordinaryGrant"] = false
            report["tasks"] = coordinator.tasks.map { ["id": $0.id.uuidString, "mode": $0.modeStorage ?? "legacy", "policy": $0.missedRunPolicyStorage ?? "legacy", "runs": $0.runs.map { $0.status.rawValue }] as [String: Any] }
        } catch { failure = error }
        await controller.stopAndWait(using: runtime); try await owners.shutdown(); try store.shutdown()
        report["elapsedSeconds"] = Date().timeIntervalSince(started); report["released"] = runtime.engine.isModelLifecycleFullyReleased
        report["status"] = failure == nil ? "passed" : "failed"; report["error"] = failure?.localizedDescription ?? NSNull()
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: reportURL, options: .withoutOverwriting)
        if let failure { throw failure }
    }
}

extension Build293ScheduledRelaunchAcceptanceTests {
    @MainActor func testBuild293RealScheduledChatUsesTheQueueAndFrozenAdmissionClock() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_SCHEDULE_CHAT_LIVE"] == "1",
              let path = env["LLMINI_BUILD293_MODEL"], let raw = env["LLMINI_BUILD293_LIVE_OUTPUT"] else {
            throw XCTSkip("Explicit isolated real scheduled Chat opt-in required")
        }
        executionTimeAllowance = 1200
        let output = URL(fileURLWithPath: raw); try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let model = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: URL(fileURLWithPath: path)))
        let store = try ChatStore(localStoreURL: output.appendingPathComponent("Chats.store"))
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: PersistentMemoryStore())
        let controller = ChatController(appSkillLibrary: AppSkillLibrary(rootURL: output.appendingPathComponent("skills")), persistence: store.persistence)
        let thread = try store.createThread(mode: .local)
        try store.updateChatSettings(thread, operation: "isolated scheduled Chat live settings") {
            $0.thinkingEnabled = true; $0.maxTokens = 0; $0.userMemoryEnabled = false
            $0.projectMemoryEnabled = false; $0.agentInstructionsEnabled = false
        }
        var now = Date(), failure: Error?, answer = ""
        let coordinator = ScheduledTaskCoordinator(store: store, environment: .init(
            lane: { _ in .init(runtime: runtime, controller: controller) }, model: { _ in model }),
            defaults: MemoryOnlyTestDefaults(), managesPower: false, clock: { now })
        let task = try await coordinator.create(.init(title: "Scheduled Chat live", instructions: "Reply exactly READY.", firstRunAt: now.addingTimeInterval(2),
            recurrence: .once, destination: .thisChat, mode: .chat), origin: .user, in: thread)
        // A real cold load ultimately admits through the ordinary wall-clock
        // queue. Wait for the real due time instead of materializing the future.
        while Date() < task.anchorDate { try await Task.sleep(for: .milliseconds(100)) }
        now = Date()
        let started = Date()
        do {
            await coordinator.tick()
            let deadline = Date().addingTimeInterval(1000)
            while controller.isGenerating || runtime.runSupervisor.state != .idle {
                guard Date() < deadline else { throw Failure(message: "Real scheduled Chat deadline") }
                try await Task.sleep(for: .milliseconds(250))
            }
            coordinator.synchronizeRuns()
            let run = try XCTUnwrap(task.latestRun)
            XCTAssertEqual(run.status, .completed, run.detail ?? "")
            XCTAssertEqual(run.modeStorage, "chat"); XCTAssertNotNil(run.executionDate); XCTAssertNotNil(run.executionTimeZone)
            answer = thread.sortedMessages.last(where: { $0.role == "assistant" })?.content ?? ""
            XCTAssertTrue(ThinkingParser.parse(answer).answer.contains("READY"), answer)
            XCTAssertTrue(thread.messages.filter(\.isTool).isEmpty)
            let record = try XCTUnwrap(thread.runRecords.first)
            XCTAssertEqual(record.scheduledTaskIDStorage, task.id); XCTAssertEqual(record.scheduledOccurrenceIDStorage, run.id)
            XCTAssertEqual(record.goal, thread.sortedMessages.first(where: \.isUser)?.content)
            XCTAssertTrue(record.goal.hasPrefix("Execution local date/time:"))
            XCTAssertTrue(thread.thinkingEnabled); XCTAssertEqual(thread.maxTokens, 0)
            let count = task.runs.count; await coordinator.tick(); XCTAssertEqual(task.runs.count, count)
            try Data(answer.utf8).write(to: output.appendingPathComponent("answer.md"))
        } catch { failure = error }
        await controller.stopAndWait(using: runtime); _ = try? await runtime.runSupervisor.cancelAndWait(); try await runtime.shutdown()
        let report: [String: Any] = ["elapsedSeconds": Date().timeIntervalSince(started), "answer": answer,
            "status": task.latestRun?.status.rawValue ?? "none", "detail": task.latestRun?.detail ?? "", "bundleID": Bundle.main.bundleIdentifier ?? "",
            "home": NSHomeDirectory(), "model": path, "thinking": thread.thinkingEnabled, "output": thread.maxTokens,
            "executionDate": task.latestRun?.executionDate?.timeIntervalSince1970 ?? 0, "executionTimeZone": task.latestRun?.executionTimeZone ?? "",
            "clock": "wall-clock due wait; actual production admission time", "released": engine.isModelLifecycleFullyReleased,
            "error": failure?.localizedDescription ?? NSNull()]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: output.appendingPathComponent("run.json"))
        try store.shutdown()
        if let failure { throw failure }
    }
}
