import Foundation
import AppKit
import SwiftUI
import SwiftData
import XCTest
import MLX
import MLXLMCommon
@testable import LLMini

/// Hosted by the real optimized app, without DEBUG-only dependency seams.
/// JSON decoding and fresh paths prevent compile-time literal evaluation.
final class OptimizedAuditTests: XCTestCase {
    func testOptimizedHostUsesDevelopmentStorageAndPreferences() throws {
        XCTAssertEqual(Bundle.main.bundleIdentifier, "io.github.abgitdev.llmmini.dev")
        XCTAssertEqual(LocalChatStore.directoryName, "io.github.abgitdev.llmmini.dev")
        XCTAssertEqual(LocalChatStore.storageNamespace(bundleIdentifier: nil), "io.github.abgitdev.llmmini.dev")
        XCTAssertTrue(AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment))
        guard ProcessInfo.processInfo.environment["LLMINI_TEST_PREF_ISOLATION"] == "1" else {
            throw XCTSkip("Explicit preference sandbox required for the standard-defaults write probe")
        }
        let key = "optimizedBundleIdentityProbe." + UUID().uuidString
        UserDefaults.standard.set("development", forKey: key)
        defer { UserDefaults.standard.removeObject(forKey: key) }
        XCTAssertEqual(UserDefaults.standard.persistentDomain(forName: "io.github.abgitdev.llmmini.dev")?[key] as? String, "development")
        XCTAssertFalse(UserDefaults.standard.synchronize())
    }

    func testReleaseFileMutationIgnoresDebugFaultsAndCallbacks() throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let root = repository.appendingPathComponent(".local/verification/release-hooks-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let marker = root.appendingPathComponent("callback-ran")
        let policy = WorkspacePathPolicy(rootURL: root, _directorySyncErrorForTesting: EIO,
            _afterCommitForTesting: { try? Data("unexpected".utf8).write(to: marker) })
        let original = try policy.createFileExclusively(at: "file", data: Data("before".utf8),
            _beforeCommitForTesting: { throw CancellationError() })
        _ = try policy.overwriteFile(at: "file", data: Data("after".utf8), expectedIdentity: original,
            _beforeCommitForTesting: { throw CancellationError() })
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent("file")), Data("after".utf8))
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
    }

    func testReleaseWorkspaceDigestIgnoresDebugCoherenceAndTraversalOverrides() throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let root = repository.appendingPathComponent(".local/verification/release-digest-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("target/child"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createSymbolicLink(atPath: root.appendingPathComponent("link").path,
            withDestinationPath: "target/child")
        let policy = WorkspacePathPolicy(rootURL: root)
        let enumeration = try policy.enumerateRecursively(maximumEntries: 20, skipHidden: false,
            excludedDirectoryNames: [], _maximumResolvedSymbolicLinkTargetComponentsForTesting: 0)
        XCTAssertFalse(enumeration.symbolicLinkTargetResolutionLimited)
        let observation = WorkspaceDigestObserver.capture(policy: policy, maximumEntries: 20,
            excludedDirectoryNames: [], includeFileContents: true,
            _beforeCoherenceCheckForTesting: { throw CancellationError() },
            _maximumResolvedSymbolicLinkTargetComponentsForTesting: 0)
        XCTAssertTrue(observation.isComplete, observation.failureReason ?? "")
    }

    func testReleaseRawProtocolTraceIsInert() {
        XCTAssertFalse(RawProtocolTrace.shared.isEnabled)
        XCTAssertFalse(RawProtocolTrace.shared.record(UUID().uuidString, backend: "release", finishReason: nil))
        XCTAssertFalse(GGUFPrefixTrace.isEnabled)
    }

    func testReleaseProjectPolicyCapacityIgnoresDebugOverride() async throws {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let root = repository.appendingPathComponent(".local/verification/release-policies-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("first"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("second"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let memory = PersistentMemoryStore(_maximumCachedProjectPoliciesForTesting: 1)
        _ = try await memory.projectPolicy(for: root.appendingPathComponent("first").path)
        _ = try await memory.projectPolicy(for: root.appendingPathComponent("second").path)
    }

    @MainActor
    func testNativeStartupFailureWindow() async throws {
        guard ProcessInfo.processInfo.environment["LLMINI_BUILD226_STARTUP_UI"] == "1" else {
            throw XCTSkip("Opt in to the isolated optimized startup error window inspection")
        }
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let evidence = repository.appendingPathComponent(".local/verification/2026-09-21/build226/startup-ui")
        guard !FileManager.default.fileExists(atPath: evidence.path) else { return XCTFail("Keep previous UI evidence") }
        try FileManager.default.createDirectory(at: evidence, withIntermediateDirectories: false)
        let failure: AppStartupFailure
        do {
            let _: String = try AppChatStoreOpening.open(primary: {
                throw NSError(domain: "StartupFixture", code: 1, userInfo: [NSLocalizedDescriptionKey: "PRIMARY_FIXTURE: local store unavailable"])
            }, fallback: { _ in
                throw NSError(domain: "StartupFixture", code: 2, userInfo: [NSLocalizedDescriptionKey: "FALLBACK_FIXTURE: temporary store unavailable"])
            })
            return XCTFail("The injected double failure must reach the error view")
        } catch let error as AppStartupFailure { failure = error }
        var inspected: [String] = []
        for language in ["en", "ru"] {
            for dark in [false, true] {
                let label = language + (dark ? "-dark" : "-light")
                var quitPressed = false
                let window = NSWindow(contentRect: NSRect(x: 120, y: 160, width: 640, height: 420),
                    styleMask: [.titled, .closable], backing: .buffered, defer: false)
                window.isReleasedWhenClosed = false
                window.title = "Build226 Startup Failure Fixture " + label
                window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
                window.contentView = NSHostingView(rootView: AppStartupFailureView(failure: failure, quit: {
                    quitPressed = true
                    window.close()
                }).environment(\.locale, Locale(identifier: language)))
                window.makeKeyAndOrderFront(nil)
                NSApplication.shared.activate()
                try Data(label.utf8).write(to: evidence.appendingPathComponent("current.txt"), options: .atomic)
                let deadline = Date().addingTimeInterval(600)
                while !quitPressed, Date() < deadline { try await Task.sleep(for: .milliseconds(200)) }
                window.close()
                window.contentView = nil
                XCTAssertTrue(quitPressed, "Inspect this isolated window and activate its Quit button")
                guard quitPressed else { return }
                inspected.append(label)
            }
        }
        try JSONEncoder().encode(inspected).write(to: evidence.appendingPathComponent("inspected.json"), options: .withoutOverwriting)
    }

    private struct Input: Decodable {
        let tools: [String]
        let start: Int
        let end: Int
    }

    private func inputs() throws -> [Input] {
        #if DEBUG
        XCTFail("Run this target in OptimizedTests")
        #endif
        XCTAssertEqual(Bundle.main.bundleIdentifier, "io.github.abgitdev.llmmini.dev")
        XCTAssertTrue(AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment))
        let url = try XCTUnwrap(Bundle(for: Self.self).url(forResource: "predicates", withExtension: "json"))
        return try JSONDecoder().decode([Input].self, from: Data(contentsOf: url))
    }

    func testRuntimeToolCatalogSurvivesOptimizedPromptEncoding() throws {
        for input in try inputs() {
            let specs: [ToolSpec] = input.tools.map { name in
                ["type": "function", "function": [
                    "name": name, "description": "Runtime fixture " + name,
                    "parameters": ["type": "object", "properties": [:] as [String: String]] as [String: any Sendable]
                ] as [String: any Sendable]]
            }
            let metadata = try GGUFToolProtocol.promptMetadata(for: specs)
            XCTAssertEqual(metadata.names, input.tools)
            let decoded = try XCTUnwrap(try JSONSerialization.jsonObject(
                with: Data(metadata.schemaJSON.utf8)) as? [[String: Any]])
            XCTAssertEqual(decoded.compactMap { ($0["function"] as? [String: Any])?["name"] as? String }, input.tools)
            let prompt = try GGUFToolProtocol.instructions(for: specs)
            XCTAssertTrue(prompt.contains(metadata.schemaJSON))
            XCTAssertFalse(metadata.names.contains(UUID().uuidString))
        }
    }

    func testRuntimeLineSetsDistinguishCoveredRangesAndHoles() async throws {
        for input in try inputs() {
            let coverage = RunReadCoverage()
            let path = "Sources/\(UUID().uuidString).swift"
            func read(_ start: Int, _ count: Int) -> ToolCall {
                .init(function: .init(name: "read_file", arguments: [
                    "path": .string(path), "start_line": .int(start), "line_count": .int(count)]))
            }
            await coverage.record(result: "[\(path) · lines \(input.start)-\(input.end)]\nfixture")
            let count = input.end - input.start + 1
            var covered = await coverage.isFullyCovered(read(input.start, count))
            XCTAssertTrue(covered)
            covered = await coverage.isFullyCovered(read(input.start, count + 1))
            XCTAssertFalse(covered)
            await coverage.record(result: "[\(path) · lines \(input.end + 2)-\(input.end + 8)]\nfixture")
            covered = await coverage.isFullyCovered(read(input.start, count + 8))
            XCTAssertFalse(covered, "A one-line hole is not full coverage")
            await coverage.record(result: "[\(path) · lines \(input.end + 1)-\(input.end + 1)]\nfixture")
            covered = await coverage.isFullyCovered(read(input.start, count + 8))
            XCTAssertTrue(covered)
            await coverage.invalidateEverything()
            covered = await coverage.isFullyCovered(read(input.start, count))
            XCTAssertFalse(covered)
        }
    }

    @MainActor
    func testOptimizedCompletionDistinguishesMissingOutputsFromQuotedExplanations() async throws {
        for input in try inputs() {
            for backend in [AgentTurnBackend.mlx, .gguf] {
                let name = try XCTUnwrap(input.tools.first) + ".swift"
                XCTAssertEqual(AgentRuntime.AgentState(task: "Create " + name).requiredArtifactPaths, [name])
                let creation = try await finishOrdinaryRun(task: "Create " + name,
                    answer: "Created the requested file.", backend: backend, missing: ["files"])
                XCTAssertTrue(creation.requiredArtifactPaths.isEmpty, "Execution requirements stay removed")
                _ = try await finishOrdinaryRun(task:
                    "Explain what the phrase build passed means for example " + String(input.start)
                    + ". Do not run commands or modify files.",
                    answer: "The phrase `build passed` means the compiler reported a successful build.",
                    backend: backend, missing: [])
                _ = try await finishOrdinaryRun(task: "Describe example " + String(input.end),
                    answer: "I built the app. Build passed.", backend: backend, missing: ["build"])
                _ = try await finishOrdinaryRun(task: "Run tests for example " + String(input.end),
                    answer: "Tests passed.", backend: backend, missing: ["test"])
            }
        }
    }

    @MainActor
    func testOptimizedFinishConfirmsCurrentFilesWithoutRestoringExecutionRequirements() async throws {
        let input = try XCTUnwrap(try inputs().first)
        let name = try XCTUnwrap(input.tools.first) + ".swift"
        for backend in [AgentTurnBackend.mlx, .gguf] {
            let state = try await finishOrdinaryRun(task: "Create " + name,
                answer: "Created the requested file.", backend: backend, missing: [], confirmedFile: name)
            XCTAssertEqual(state.requiredArtifactReceipts.first?.status, .present)
            XCTAssertTrue(state.completionRequirements.isEmpty)
        }
    }

    /// Real driver, supervisor cleanup, durable record and the view's
    /// finish-line label, with scripted generation and no tools or model weights.
    @MainActor
    private func finishOrdinaryRun(task: String, answer: String, backend: AgentTurnBackend,
                                   missing: [String], confirmedFile: String? = nil) async throws -> AgentRuntime.AgentState {
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let root = repository.appendingPathComponent(".local/verification/p2b/fixtures/\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        let session = try store.persistence.session(for: thread.modelContext, operation: "completion fixture")
        let controller = ChatController(persistence: store.persistence)
        defer { controller.automaticUnloadObservation?.cancel() }
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor())
        let context = ChatRunContext(thread: thread)
        let record = AgentRunRecord(kind: "agent", goal: task, status: .running, thread: thread)
        let message = StoredMessage(role: "assistant", content: answer)
        try session.insert(record)
        try session.insert(message)
        try session.update(thread) {
            $0.agentMode = true
            $0.userMemoryEnabled = false
            $0.projectMemoryEnabled = false
            $0.runRecords.append(record)
            $0.messages.append(message)
        }
        context.runRecord = record
        context.currentMessage = message
        context.assistantMessage = message
        var initial = AgentRuntime.AgentState(task: task)
        initial.completionRequirements = []
        initial.requiredArtifactPathsStorage = []
        initial.workspaceRootPathStorage = root.path
        initial.workspaceRootBindingStorage = try AgentRuntime.WorkspaceRootBinding.capture(path: root.path)
        if let confirmedFile {
            let contents = Data("struct ConfirmedOutput {}\n".utf8)
            try contents.write(to: root.appendingPathComponent(confirmedFile))
            initial.mutationReceipts = [.init(callID: UUID(), relativePath: confirmedFile,
                previousContents: nil, resultingContents: contents)]
            initial.advanceWorkspaceRevision(with: initial.mutationReceipts)
            initial.unconfirmedAtFinishStorage = ["files"]
        }
        try session.update(record) { $0.runtimeState = initial }
        try session.save(operation: "save completion fixture")
        context.mutationOwner = try store.persistence.reference(to: thread, operation: "completion fixture owner")
        controller.activeThreadReference = context.mutationOwner
        let loop = AgentRuntime.AgentLoop(toolRuntime: try .init(providers: []), initialState: initial)
        var passes = 0
        var joins = 0
        var reviews = 0
        let handle = try runtime.runSupervisor.start(operation: { _ in
            let returned = try await AgentTurnDriver.run(profile: .parent(backend: backend),
                adapter: .init(generate: { _ in
                    passes += 1
                    XCTAssertEqual(passes, 1, "Missing evidence must not request another model pass")
                    return .init(transcriptText: answer, visibleText: answer, stop: .stop)
                }, apply: { event in
                    if case .instruction = event { XCTFail("No completion nudge") }
                    if case .planningInstruction = event { XCTFail("No completion continuation") }
                }, finishPass: { _ in joins += 1 }),
                authority: .init(dispatch: { _ in XCTFail("No tool was requested"); return "" },
                    reviewTextCompletion: { text in
                        reviews += 1
                        return await loop.reviewTextCompletion(text, onState: { state in
                            await MainActor.run {
                                try? session.update(record) { $0.runtimeState = state }
                            }
                        })
                    }))
            XCTAssertEqual(returned, answer)
        }, cleanup: { id, outcome in
            XCTAssertEqual(outcome, .completed, "Unconfirmed work is a label, not a producer failure")
            await controller.finishRun(runID: id, outcome: outcome, context: context, runtime: runtime)
        }, onCompletion: { id, _ in controller.completeRun(runID: id) })
        controller.activeHandle = handle
        let outcome = try await runtime.runSupervisor.wait(for: handle)
        XCTAssertEqual(outcome, .completed)
        XCTAssertEqual(passes, 1)
        XCTAssertEqual(joins, 1)
        XCTAssertEqual(reviews, 0, "Ordinary answers bypass legacy completion review")
        XCTAssertFalse(runtime.engine.isModelLoaded)
        XCTAssertNil(controller.pendingApproval)
        let state = try XCTUnwrap(record.runtimeState)
        XCTAssertEqual(state.phase, .finished)
        XCTAssertEqual(state.stopReason, .success)
        XCTAssertEqual(state.finalAnswer, answer)
        XCTAssertEqual(state.unconfirmedAtFinishStorage ?? [], missing)
        XCTAssertTrue(state.completionRequirements.isEmpty)
        XCTAssertNil(state.completionCorrectionState)
        XCTAssertTrue(state.toolHistory.isEmpty)
        XCTAssertTrue(state.errors.isEmpty)
        XCTAssertEqual(record.status, missing.isEmpty ? .completed : .incomplete)
        XCTAssertEqual(record.statusStorage, missing.isEmpty ? "completed" : "incomplete")
        XCTAssertNil(record.lastError)
        let card = try XCTUnwrap(thread.messages.first { $0.toolName == "agent_completed" })
        let line = AgentCompletionLine(summary: card.toolSummary)
        if missing.isEmpty {
            XCTAssertEqual(card.toolSummary, "Task finished")
            XCTAssertEqual(line.label, String(localized: "Finished"))
        } else {
            XCTAssertEqual(card.toolSummary, "unconfirmed:" + missing.joined(separator: ","))
            XCTAssertEqual(line.label, AgentRuntime.AgentCompletionGate.unconfirmedMessage(missing))
            XCTAssertEqual(ToolActivityPresentation.make(toolName: card.toolName, summary: card.toolSummary).action,
                           String(localized: "Incomplete"))
        }
        let persisted = ModelContext(try XCTUnwrap(record.modelContext).container)
        let saved = try XCTUnwrap(persisted.fetch(FetchDescriptor<AgentRunRecord>()).first { $0.id == record.id })
        XCTAssertEqual(saved.statusStorage, record.statusStorage)
        XCTAssertEqual(saved.runtimeState?.unconfirmedAtFinishStorage, state.unconfirmedAtFinishStorage)
        XCTAssertEqual(saved.runtimeState?.stopReason, .success)
        return state
    }

    @MainActor
    func testOptimizedCancelledProducerJoinsBeforeHybridCheckpointReuse() async throws {
        let input = try XCTUnwrap(try inputs().first)
        let events = OptimizedCancellationEvents()
        let worker = GGUFGeneration { _ in
            await events.record("started")
            do {
                try await Task.sleep(for: .seconds(60))
            } catch {
                await events.record("cancelled")
                // Cleanup deliberately remains in progress after cancellation.
                await events.waitFor("release-cleanup")
                await events.record("worker-exited")
                throw error
            }
        }
        await events.waitFor("started")
        worker.cancel()
        await events.waitFor("cancelled")
        let join = Task {
            await events.record("join-started")
            let joined = await worker.waitForCompletion()
            let cleanupFinished = await events.recordJoined()
            return joined && cleanupFinished
        }
        await events.waitFor("join-started")
        try? await Task.sleep(for: .milliseconds(10))
        let held = await events.snapshot()
        XCTAssertFalse(held.contains("joined"), "Cancelled stream termination must not imply producer cleanup has joined")
        await events.record("release-cleanup")
        let cleanupJoined = await join.value
        XCTAssertTrue(cleanupJoined)

        let prompt = Array(input.start...input.end)
        let tokenCount = prompt.count
        let attention = KVCacheSimple()
        let tensor = MLXArray.zeros([1, 1, tokenCount, 1])
        _ = attention.update(keys: tensor, values: tensor)
        let cache: [KVCache] = [MambaCache(), CacheList(attention)]
        let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(
            system: String(input.start), toolsSignature: input.tools.joined(separator: ","),
            thinkingEnabled: true, reasoningStrength: .high)
        let nextPrompt = prompt + [input.end + 1, input.end + 2]
        let proposed = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: prompt, promptTokens: nextPrompt,
            cachedFingerprint: fingerprint, fingerprint: fingerprint)
        let live = MLXAgentCacheReusePolicy.validated(proposed, cache: cache,
                                                    promptTokenCount: nextPrompt.count)
        XCTAssertFalse(live.reusesPrefix, "Mamba-first live state cannot be trimmed into a prompt checkpoint")
        XCTAssertTrue(MLXPromptCheckpointPolicy.restorable(tokenCount: tokenCount,
            cachedPrompt: prompt, prompt: nextPrompt))
        XCTAssertTrue(MLXAgentCacheReusePolicy.checkpointIsAligned(cache, to: tokenCount))
        attention.offset -= 1
        XCTAssertFalse(MLXAgentCacheReusePolicy.checkpointIsAligned(cache, to: tokenCount),
                       "A nested attention offset must also match the exact checkpoint")
        var divergent = nextPrompt
        divergent[0] += 1
        XCTAssertFalse(MLXPromptCheckpointPolicy.restorable(tokenCount: tokenCount,
            cachedPrompt: prompt, prompt: divergent))
    }
}

private actor OptimizedCancellationEvents {
    private var events: [String] = []
    private var waiters: [String: [CheckedContinuation<Void, Never>]] = [:]

    func record(_ event: String) {
        events.append(event)
        for waiter in waiters.removeValue(forKey: event) ?? [] { waiter.resume() }
    }

    func waitFor(_ event: String) async {
        guard !events.contains(event) else { return }
        await withCheckedContinuation { waiters[event, default: []].append($0) }
    }

    func recordJoined() -> Bool {
        let cleanupFinished = events.contains("worker-exited")
        record("joined")
        return cleanupFinished
    }

    func snapshot() -> [String] { events }
}

extension OptimizedAuditTests {
    @MainActor
    func testN16OptimizedHostHasDevNameAndCannotRequestPermissions() async {
        XCTAssertEqual(Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String, "LLMmini Dev")
        XCTAssertTrue(AppLaunchPolicy.suppressesPermissionRequests())
        XCTAssertTrue(AppLaunchPolicy.suppressesPermissionRequests(environment: [:]))
        // The production client itself must refuse every request in this host.
        // Stop before calling it if suppression is off, so no dialog can appear.
        guard AppLaunchPolicy.suppressesPermissionRequests() else { return }
        let production = SystemComputerPermissionClient.shared
        XCTAssertFalse(production.requestScreenCapture())
        XCTAssertFalse(production.requestAccessibility())
        for permission in MacOSPermission.allCases {
            let granted = await production.request(permission)
            XCTAssertFalse(granted, "\(permission.rawValue) must not be requested in the isolated host")
        }
        let check = AppObservationPermissions.agentRunChecker(
            environment: [:], client: OptimizedHostPermissionSpy())
        XCTAssertFalse(check().any)
        XCTAssertTrue(MacOSPermissions.shared.statuses.isEmpty)
        XCTAssertTrue(MacOSPermissions.shared.lostAfterUpdate.isEmpty)
    }
}

@MainActor
private final class OptimizedHostPermissionSpy: ComputerPermissionProviding {
    func currentState() -> ComputerPermissionState {
        XCTFail("The isolated host must skip startup and agent permission checks")
        return .init(screenCapture: false, accessibility: false)
    }

    func requestScreenCapture() -> Bool {
        XCTFail("The isolated host must never request screen recording")
        return false
    }

    func requestAccessibility() -> Bool {
        XCTFail("The isolated host must never request Accessibility")
        return false
    }
}
