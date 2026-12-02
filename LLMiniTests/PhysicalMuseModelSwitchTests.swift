import CryptoKit
import Foundation
import MLXLMCommon
import SwiftData
import XCTest

@testable import LLMini

/// Real, serial Muse -> MLX -> Muse production-controller acceptance.
/// NOT installed-UI, relaunch, OS allocator-residency, or native-stream-count proof.
/// LLMINI_PHYSICAL_MUSE_SWITCH=1 and LLMINI_MATRIX_EXCLUSIVE_HOST=1 are required;
/// LLMINI_MATRIX_MODELS must name ONE MLX partner: agents|nemotron|ornith|qwen.
/// Package overrides use LLMINI_MATRIX_MUSE_PACKAGE and LLMINI_MATRIX_<ID>_PACKAGE.
/// Otherwise set LLMINI_TEST_MODELS_ROOT to the directory of registered packages.
/// Run with the installed app closed and Xcode test timeouts enabled. Cooperative
/// cancellation cannot forcibly preempt a stalled native Metal operation.
final class PhysicalMuseModelSwitchTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    func testMuseWorkspaceBindingOracleAcceptsMacCompatibilityAliases() throws {
        let expected = try AgentRuntime.WorkspaceRootBinding.capture(path: "/var")
        let actual = try AgentRuntime.WorkspaceRootBinding.capture(path: "/private/var")
        XCTAssertEqual(expected.path, "/private/var")
        XCTAssertTrue(MuseSwitchWorkspaceIdentity.matches(actual, frozen: expected))
        XCTAssertFalse(MuseSwitchWorkspaceIdentity.matches(nil, frozen: expected))
    }

    func testMuseWorkspaceBindingOracleRejectsSiblingAndReplacedDirectory() throws {
        let parent = TestFixtureDirectory.root.appendingPathComponent(
            "Muse-Workspace-Oracle-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: parent, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: parent) }
        let selected = parent.appendingPathComponent("selected", isDirectory: true)
        let sibling = parent.appendingPathComponent("sibling", isDirectory: true)
        try FileManager.default.createDirectory(at: selected, withIntermediateDirectories: false)
        try FileManager.default.createDirectory(at: sibling, withIntermediateDirectories: false)
        let expected = try AgentRuntime.WorkspaceRootBinding.capture(path: selected.path)
        let different = try AgentRuntime.WorkspaceRootBinding.capture(path: sibling.path)
        XCTAssertFalse(MuseSwitchWorkspaceIdentity.matches(different, frozen: expected))

        // Keep the original directory alive so its inode cannot be recycled.
        // A matching canonical path must not accept a different authority owner.
        try FileManager.default.moveItem(at: selected, to: parent.appendingPathComponent("retained-original"))
        try FileManager.default.createDirectory(at: selected, withIntermediateDirectories: false)
        let replacement = try AgentRuntime.WorkspaceRootBinding.capture(path: selected.path)
        XCTAssertEqual(replacement.path, expected.path)
        XCTAssertNotEqual(replacement.inode, expected.inode)
        XCTAssertFalse(MuseSwitchWorkspaceIdentity.matches(replacement, frozen: expected))
    }

    func testMuseWorkspaceBindingOracleComparesEveryFrozenIdentityField() throws {
        let validated = try WorkspaceRootValidator.validatedDirectory(
            TestFixtureDirectory.root
        )
        let expected = AgentRuntime.WorkspaceRootBinding(validatedRoot: validated)
        // Start from the real production validator's snapshot, then individually
        // perturb each persisted identity field. No path-only or inode-only
        // comparator is an acceptable substitute for the complete binding.
        let altered = [
            ValidatedWorkspaceRoot(url: validated.url.appendingPathComponent("different"),
                                   device: validated.device, inode: validated.inode,
                                   birthSeconds: validated.birthSeconds, birthNanoseconds: validated.birthNanoseconds),
            ValidatedWorkspaceRoot(url: validated.url, device: validated.device + 1,
                                   inode: validated.inode, birthSeconds: validated.birthSeconds,
                                   birthNanoseconds: validated.birthNanoseconds),
            ValidatedWorkspaceRoot(url: validated.url, device: validated.device,
                                   inode: validated.inode + 1, birthSeconds: validated.birthSeconds,
                                   birthNanoseconds: validated.birthNanoseconds),
            ValidatedWorkspaceRoot(url: validated.url, device: validated.device,
                                   inode: validated.inode, birthSeconds: validated.birthSeconds + 1,
                                   birthNanoseconds: validated.birthNanoseconds),
            ValidatedWorkspaceRoot(url: validated.url, device: validated.device,
                                   inode: validated.inode, birthSeconds: validated.birthSeconds,
                                   birthNanoseconds: (validated.birthNanoseconds + 1) % 1_000_000_000),
        ]
        for value in altered {
            XCTAssertFalse(MuseSwitchWorkspaceIdentity.matches(
                AgentRuntime.WorkspaceRootBinding(validatedRoot: value), frozen: expected
            ))
        }
    }

    func testMuseCancellationSelectionRequiresExplicitExclusiveHost() throws {
        XCTAssertFalse(try MuseCancellationSelection.isEnabled([:]))
        let base = [
            "LLMINI_PHYSICAL_MUSE_CANCELLATION": "1",
            "LLMINI_MATRIX_EXCLUSIVE_HOST": "1",
        ]
        XCTAssertTrue(try MuseCancellationSelection.isEnabled(base), "No MLX partner is required")
        for (key, value) in [
            ("LLMINI_PHYSICAL_MUSE_CANCELLATION", "yes"),
            ("LLMINI_PHYSICAL_MUSE_CANCELLATION", "0"),
            ("LLMINI_MATRIX_EXCLUSIVE_HOST", "0"),
        ] {
            var environment = base
            environment[key] = value
            XCTAssertThrowsError(try MuseCancellationSelection.isEnabled(environment))
        }
        XCTAssertThrowsError(try MuseCancellationSelection.isEnabled([
            "LLMINI_PHYSICAL_MUSE_CANCELLATION": "1",
        ]))
    }

    /// Dedicated real-worker cancellation regression. Partial text is diagnostic
    /// evidence of generation only, NEVER accepted as an answer or completed run.
    /// Opt in independently with LLMINI_PHYSICAL_MUSE_CANCELLATION=1 and exclusive
    /// host confirmation. Only the exact existing Muse package is loaded.
    @MainActor
    func testPhysicalMuseCancellationJoinsNativeWorkerAcrossThreeLoadCycles() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard try MuseCancellationSelection.isEnabled(environment) else {
            throw XCTSkip("Opt in with LLMINI_PHYSICAL_MUSE_CANCELLATION=1 and LLMINI_MATRIX_EXCLUSIVE_HOST=1")
        }
        if environment["LLMINI_MATRIX_MUSE_PACKAGE"] == nil {
            _ = try PhysicalTestPaths.required("LLMINI_TEST_MODELS_ROOT", environment: environment)
        }
        executionTimeAllowance = 1_500
        let artifacts = TestFixtureDirectory.root.appendingPathComponent(
            "LLMini-MuseCancellation-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: artifacts, withIntermediateDirectories: false)
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        var report = MuseCancellationReport()
        var failure: Error?
        do {
            let muse = try await inspect(.muse, environment: environment)
            report.package = muse.id
            try writeAndAttach(report, artifacts: artifacts, name: "physical-muse-cancellation-start")
            for cycle in 1...3 {
                try await cancellationCycle(cycle, model: muse,
                                            runtime: runtime, report: &report, artifacts: artifacts)
            }
            report.completed = report.cycles.count == 3 && report.cycles.allSatisfy(\.passed)
        } catch {
            failure = error
            report.failure = String(describing: error)
        }
        // Joining is mandatory on failure too. External Xcode test timeouts are
        // the final backstop for a non-cooperative native call; never claim that
        // cancelling a Swift stream alone means its underlying worker stopped.
        await engine.generationFinished()
        await engine.unload()
        report.finalWorkers = cancellationWorkers(engine)
        report.unloaded = !engine.isModelLoaded && !engine.isGGUFLoaded && engine.provider == nil
        report.passed = failure == nil && report.completed && report.unloaded
            && report.finalWorkers?.activeWorkerCount == 0
            && report.finalWorkers?.hasActiveGenerationOwner == false
            && report.finalWorkers?.startedCount == report.finalWorkers?.joinedCount
        try writeAndAttach(report, artifacts: artifacts, name: "physical-muse-cancellation-final")
        XCTAssertTrue(report.passed, "\(report.failure ?? "incomplete cancellation cycles"); evidence retained at \(artifacts.path)")
    }

    func testMuseSwitchSelectionRequiresExclusiveKnownMLXPartner() throws {
        XCTAssertNil(try MuseSwitchSelection.parse([:]))
        let base = [
            "LLMINI_PHYSICAL_MUSE_SWITCH": "1",
            "LLMINI_MATRIX_EXCLUSIVE_HOST": "1",
            "LLMINI_MATRIX_MODELS": "agents",
        ]
        XCTAssertEqual(try MuseSwitchSelection.parse(base)?.partner, .agents)
        for (key, value) in [
            ("LLMINI_PHYSICAL_MUSE_SWITCH", "yes"),
            ("LLMINI_MATRIX_EXCLUSIVE_HOST", "0"),
            ("LLMINI_MATRIX_MODELS", ""),
            ("LLMINI_MATRIX_MODELS", "muse"),
            ("LLMINI_MATRIX_MODELS", "qwen,agents"),
            ("LLMINI_MATRIX_MODELS", "unknown"),
            ("LLMINI_MATRIX_WORKFLOW_TIMEOUT_SECONDS", "0"),
            ("LLMINI_MATRIX_WORKFLOW_TIMEOUT_SECONDS", "unbounded"),
        ] {
            var environment = base
            environment[key] = value
            XCTAssertThrowsError(try MuseSwitchSelection.parse(environment), key)
        }
        var missing = base
        missing.removeValue(forKey: "LLMINI_MATRIX_MODELS")
        XCTAssertThrowsError(try MuseSwitchSelection.parse(missing))
    }

    @MainActor
    func testPhysicalMuseToSelectedMLXAndBackIsolatesSessions() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let selection = try MuseSwitchSelection.parse(environment) else {
            throw XCTSkip("Opt in with LLMINI_PHYSICAL_MUSE_SWITCH=1 and an exclusive single-MLX partner")
        }
        for model in [MuseSwitchModel.muse, selection.partner] where environment["LLMINI_MATRIX_\(model.rawValue.uppercased())_PACKAGE"] == nil {
            _ = try PhysicalTestPaths.required("LLMINI_TEST_MODELS_ROOT", environment: environment)
        }
        executionTimeAllowance = TimeInterval(5 * selection.caseSeconds + 1_200)
        let artifacts = TestFixtureDirectory.root.appendingPathComponent(
            "LLMini-MuseSwitch-\(selection.partner.rawValue)-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: artifacts, withIntermediateDirectories: false)
        let workspaceDirectory = artifacts.appendingPathComponent("fixture", isDirectory: true)
        try FileManager.default.createDirectory(at: workspaceDirectory, withIntermediateDirectories: false)
        let workspace = workspaceDirectory.resolvingSymlinksInPath()
        let folderMarker = "FOLDER-" + UUID().uuidString
        let readMarker = "READ-" + UUID().uuidString
        let personalMarker = "PERSONAL-" + UUID().uuidString
        let projectMarker = "PROJECT-" + UUID().uuidString
        let instructionMarker = "INSTRUCTIONS-" + UUID().uuidString
        let reconfiguredAnswer = "RECONFIGURED-" + UUID().uuidString
        let mlxAnswer = "MLX-" + UUID().uuidString
        let returnedAnswer = "RETURNED-" + UUID().uuidString
        let oldSystem = "Original Muse context label: " + UUID().uuidString
        let fixtureBytes = [
            "README.md": Data("Folder acceptance code: \(folderMarker)\n".utf8),
            // Not among automatic Folder-content extensions; the model must read it.
            "switch-marker.probe": Data((readMarker + "\n").utf8),
        ]
        for (name, bytes) in fixtureBytes {
            try bytes.write(to: workspace.appendingPathComponent(name))
        }
        let persistence = try TemporaryChatStore.makeContainer()
        let context = ModelContext(persistence)
        let memory = PersistentMemoryStore() // isolated virtual store, never the app's user memory
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: memory)
        let persistenceOwner = ChatPersistenceCoordinator(contexts: [context])
        runtime.chatAccess = persistenceOwner
        let controller = ChatController(persistence: persistenceOwner)
        var report = MuseSwitchReport(partner: selection.partner.rawValue, fixture: workspace.path)
        report.fixtureHashes = fixtureBytes.mapValues(Self.sha256)
        var threads: [ChatThread] = []
        var failure: Error?
        do {
            // Resolve BOTH exact packages before inference. Missing selected weights
            // are a failed acceptance run, never a convenient per-model XCTSkip.
            let muse = try await inspect(.muse, environment: environment)
            let mlx = try await inspect(selection.partner, environment: environment)
            _ = try await memory.saveDocument(.userMemory, content: personalMarker, expectedIdentity: nil)
            _ = try await memory.saveDocument(.projectMemory, content: projectMarker,
                                             expectedIdentity: nil, projectRootPath: workspace.path)
            _ = try await memory.saveDocument(.agentInstructions, content: instructionMarker, expectedIdentity: nil)

            try await load(muse, runtime: runtime)
            report.initialMuseFingerprint = try await engine.revalidateLoadedModelContinuity()
            report.initialMuseEffectiveContext = engine.effectiveContextTokens
            try assertLoaded(muse, engine: engine)
            let original = makeThread(title: "Physical Muse selected Folder", system: oldSystem, effort: .low)
            original.projectContextEnabled = true
            original.projectPath = workspace.path
            original.workspaceAccessMode = .trustReads
            original.userMemoryEnabled = true
            original.projectMemoryEnabled = true
            original.agentInstructionsEnabled = true
            original.historyLimit = 8
            original.kvCacheMode = .quantized4Bit
            context.insert(original)
            threads.append(original)
            try context.save()
            let selectedMemory = try await memory.promptSnapshot(selection: .init(
                agentMode: false, agentInstructionsEnabled: true, userMemoryEnabled: true,
                projectMemoryEnabled: true, projectRootPath: workspace.path
            ))
            try require(selectedMemory.promptBlock.contains(personalMarker)
                        && selectedMemory.promptBlock.contains(projectMarker)
                        && !selectedMemory.promptBlock.contains(instructionMarker), "folder-memory-policy")
            let folderSnapshot = try await ProjectContext.snapshot(rootPath: workspace.path, query: "Folder acceptance code")
            try require(folderSnapshot.promptBlock.contains(folderMarker)
                        && !folderSnapshot.promptBlock.contains(readMarker), "required-marker-must-not-be-in-folder-snapshot")
            try await run(
                "muse.folder-only", prompt: "Read the supplied Folder context. Return only the Folder acceptance code from README.md, with no explanation.",
                expected: folderMarker, forbidden: [readMarker], thread: original,
                runtime: runtime, controller: controller, selection: selection,
                persistence: persistence, report: &report, artifacts: artifacts
            ) { record, _, _ in
                try self.require(record.kind == "chat" && record.runtimeState == nil, "folder-only-was-not-ordinary-chat")
            }

            original.agentMode = true
            runtime.invalidateSession(for: original.runtimeDescriptor) // same eager invalidation used by settings UI
            try context.save()
            let agentMemory = try await memory.promptSnapshot(selection: .init(
                agentMode: true, agentInstructionsEnabled: true, userMemoryEnabled: true,
                projectMemoryEnabled: true, projectRootPath: workspace.path
            ))
            try require(agentMemory.promptBlock.contains(instructionMarker), "agent-instructions-not-selected")
            // Foundation can present /private/var as /var. Freeze the same
            // descriptor-backed canonical identity production uses BEFORE send;
            // never rederive the expected owner from a possibly replaced root.
            let expectedWorkspace = try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path)
            report.expectedWorkspaceBinding = expectedWorkspace
            var requiredReadRunID: UUID?
            try await run(
                "muse.folder-agent-required-read",
                prompt: "Use read_file to read switch-marker.probe, start_line 1, line_count 1. Return only the marker from its successful result. Do not write or edit files, run commands, use Computer Use, or delegate.",
                expected: readMarker, forbidden: [], thread: original,
                runtime: runtime, controller: controller, selection: selection,
                persistence: persistence, report: &report, artifacts: artifacts
            ) { record, state, starts in
                guard let state, let manifest = state.toolCapabilityManifestStorage else {
                    throw MuseSwitchFailure("missing-frozen-agent-manifest")
                }
                try self.require(starts >= 2, "required-read-needs-real-call-and-synthesis")
                try self.require(record.kind == "agent" && record.id == state.id, "required-read-durable-run-identity")
                try self.require(record.modelIdentifier == muse.id && manifest.modelRuntime.modelIdentifier == muse.id
                                 && manifest.modelRuntime.format == .gguf, "agent-runtime-binding")
                try self.require(state.toolCapabilityManifestPreparationStorage == .frozen
                                 && MuseSwitchWorkspaceIdentity.matches(manifest.workspaceRoot, frozen: expectedWorkspace)
                                 && manifest.modelVisibleToolNames.contains("read_file")
                                 && manifest.computerTarget == nil && manifest.mcpServers.isEmpty, "agent-tool-workspace-binding")
                try self.require(state.taskContract?.requiredReadPaths == ["switch-marker.probe"]
                                 && state.verifiedRequiredReadPaths == ["switch-marker.probe"]
                                 && state.requiredReadReceiptsStorage?.count == 1, "required-read-proof")
                try self.require(state.requiredReadReceiptsStorage?.first?.runID == record.id
                                 && state.requiredReadReceiptsStorage?.first?.exchange.result?.providerWasInvokedStorage == true,
                                 "required-read-must-have-owned-provider-execution")
                try self.require(state.toolHistory.count == 1 && state.toolHistory.first?.toolName == "read_file"
                                 && state.toolHistory.first?.succeeded == true, "exact-successful-read-receipt")
                try self.require(!state.contextState.originalTask.contains(readMarker), "read-marker-was-supplied-in-prompt")
                requiredReadRunID = record.id
            }

            // Exercise unload while the original chat is STILL Folder + Agent.
            // Optional same-chat reconfiguration must not weaken this boundary.
            try await unload("muse.unload", thread: original, runtime: runtime, report: &report, artifacts: artifacts)
            try require(original.agentMode && original.projectContextEnabled && original.projectPath == workspace.path,
                        "unload-redefined-original-folder-agent-chat")

            try await load(mlx, runtime: runtime)
            report.mlxFingerprint = try await engine.revalidateLoadedModelContinuity()
            try assertLoaded(mlx, engine: engine)
            try require(report.mlxFingerprint != report.initialMuseFingerprint, "distinct-packages-share-continuity-identity")
            let fresh = makeThread(title: "Physical fresh selected MLX", system: "Fresh MLX context. Follow only the current direct request.", effort: .none)
            context.insert(fresh)
            threads.append(fresh)
            try context.save()
            try assertFresh(fresh, excluding: original)
            try await assertMutedMemory(memory, personal: personalMarker)
            let forbidden = [folderMarker, readMarker, personalMarker, projectMarker,
                             instructionMarker, oldSystem]
            try await run(
                "mlx.fresh-tool-free", prompt: "Return exactly \(mlxAnswer) and nothing else. No tools are needed.",
                expected: mlxAnswer, forbidden: forbidden, thread: fresh,
                runtime: runtime, controller: controller, selection: selection,
                persistence: persistence, report: &report, artifacts: artifacts
            ) { record, state, _ in
                try self.require(record.kind == "chat" && state == nil, "fresh-mlx-inherited-agent-state")
                // Native ordinary ChatSession streams are intentionally not covered
                // by the DEBUG full-history/GGUF generation counter.
            }
            report.nativeSessionInspection = try inspectNativeSession(fresh, engine: engine, forbidden: forbidden)
            try await unload("mlx.unload", thread: fresh, runtime: runtime, report: &report, artifacts: artifacts)

            try await load(muse, runtime: runtime)
            report.returnedMuseFingerprint = try await engine.revalidateLoadedModelContinuity()
            try require(report.returnedMuseFingerprint == report.initialMuseFingerprint, "return-trip-loaded-different-muse-package")
            try require(engine.effectiveContextTokens == report.initialMuseEffectiveContext, "return-trip-context-allocation-changed")
            try assertLoaded(muse, engine: engine)
            let returned = makeThread(title: "Physical fresh returned Muse", system: "Fresh returned Muse context. Follow only the current direct request.", effort: .low)
            context.insert(returned)
            threads.append(returned)
            try context.save()
            try assertFresh(returned, excluding: fresh)
            try await assertMutedMemory(memory, personal: personalMarker)
            try await run(
                "muse.return-fresh-tool-free", prompt: "Return exactly \(returnedAnswer) and nothing else. No tools are needed.",
                expected: returnedAnswer, forbidden: forbidden + [mlxAnswer, fresh.systemPrompt], thread: returned,
                runtime: runtime, controller: controller, selection: selection,
                persistence: persistence, report: &report, artifacts: artifacts
            ) { record, state, starts in
                try self.require(record.kind == "chat" && state == nil && starts == 1, "returned-muse-not-one-fresh-tool-free-chat")
            }

            // Revisit the original chat only AFTER both fresh-chat boundaries.
            // Its stored history is intentionally retained, not classified as a leak.
            let oldMessageIDs = Set(original.messages.map(\.persistentModelID))
            let beforeReconfigure = engine._sessionIsolationSnapshotForTesting
            original.agentMode = false
            original.projectContextEnabled = false
            original.projectPath = nil
            original.workspaceAccessMode = .askEveryTime
            original.systemPrompt = "This chat now has no selected workspace. Follow the current direct request."
            original.userMemoryEnabled = false
            original.projectMemoryEnabled = false
            original.agentInstructionsEnabled = false
            original.reasoningStrength = .medium // Muse has no supported Off option
            original.historyLimit = 2
            original.kvCacheMode = .off
            runtime.invalidateSession(for: original.runtimeDescriptor)
            try assertRetired(engine._sessionIsolationSnapshotForTesting, after: beforeReconfigure)
            try context.save()
            try await assertMutedMemory(memory, personal: personalMarker)
            try await run(
                "muse.same-chat-no-folder", prompt: "Independent new task: return exactly \(reconfiguredAnswer) and nothing else. No tools are needed.",
                expected: reconfiguredAnswer, forbidden: [mlxAnswer, returnedAnswer], thread: original,
                runtime: runtime, controller: controller, selection: selection,
                persistence: persistence, report: &report, artifacts: artifacts
            ) { record, state, _ in
                try self.require(record.id != requiredReadRunID && record.kind == "chat" && state == nil, "old-agent-state-reused-after-reconfigure")
            }
            try require(oldMessageIDs.isSubset(of: Set(original.messages.map(\.persistentModelID))), "reconfigure-erased-retained-history")
            try require(original.runRecords.first(where: { $0.id == requiredReadRunID })?.runtimeState?.verifiedRequiredReadPaths == ["switch-marker.probe"], "old-durable-read-evidence-was-erased")
            try await unload("muse.return-unload", thread: original, runtime: runtime, report: &report, artifacts: artifacts)
            try await assertMutedMemory(memory, personal: personalMarker)
            report.personalMemoryPreserved = true
            report.completed = true
        } catch {
            failure = error
            report.failure = String(describing: error)
        }
        await controller.pauseAndWait(using: runtime)
        await engine.generationFinished()
        await engine.unload()
        do {
            let names = try FileManager.default.contentsOfDirectory(atPath: workspace.path)
            try require(Set(names) == Set(fixtureBytes.keys), "fixture-file-set-changed")
            let policy = WorkspacePathPolicy(rootURL: workspace)
            for (name, expected) in fixtureBytes {
                let actual = try policy.readFile(at: name, maximumBytes: 8 * 1_024)
                report.finalFixtureHashes[name] = Self.sha256(actual.data)
                try require(!actual.isTruncated && actual.data == expected, "fixture-bytes-changed: \(name)")
            }
            report.fixtureUnchanged = true
        } catch {
            failure = failure ?? error
            report.failure = report.failure ?? String(describing: error)
        }
        report.finalThreads = threads.map(threadSnapshot)
        report.unloaded = !engine.isModelLoaded && engine.provider == nil
        report.passed = failure == nil && report.completed && report.fixtureUnchanged && report.unloaded
        try writeAndAttach(report, artifacts: artifacts, name: "physical-muse-switch-final")
        XCTAssertTrue(report.passed, "\(report.failure ?? "incomplete round trip"); evidence retained at \(artifacts.path)")
        // Intentionally retain disposable fixtures and reports on success AND failure.
    }

    @MainActor
    private func makeThread(title: String, system: String, effort: ReasoningStrength) -> ChatThread {
        let thread = ChatThread(title: title)
        thread.systemPrompt = system
        thread.agentMode = false
        thread.councilEnabled = false
        thread.projectContextEnabled = false
        thread.projectPath = nil
        thread.workspaceAccessMode = .askEveryTime
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        thread.agentInstructionsEnabled = false
        thread.reasoningStrength = effort
        thread.historyLimit = 2
        thread.kvCacheMode = .off
        thread.temperature = 0
        thread.topP = 1
        thread.maxTokens = 2_048
        thread.automaticCompactionEnabled = false
        return thread
    }

    @MainActor
    private func inspect(_ model: MuseSwitchModel, environment: [String: String]) async throws -> DiscoveredModel {
        let url = try model.packageURL(environment: environment)
        let inspection = try await ModelPackageProbe.probe(at: url)
        try require(inspection.isLoadable, "selected-package-incompatible: \(inspection.incompatibilityDescription)")
        try require(inspection.canonicalURL.lastPathComponent == model.displayName && inspection.format == model.format, "selected-package-identity-or-format")
        return DiscoveredModel(inspection: inspection)
    }

    @MainActor
    private func load(_ model: DiscoveredModel, runtime: RuntimeCoordinator) async throws {
        try require(!runtime.engine.isModelLoaded, "previous-model-not-unloaded-before-load")
        var result: Bool?
        let worker = Task { @MainActor in result = await runtime.engine.load(model, from: model.sourceURL) }
        defer { worker.cancel() }
        let deadline = Date().addingTimeInterval(300)
        while result == nil && Date() < deadline { try await Task.sleep(for: .milliseconds(250)) }
        guard result != nil else {
            worker.cancel()
            await runtime.engine.unload()
            await worker.value
            throw MuseSwitchFailure("model-load-deadline")
        }
        await worker.value
        try require(result == true && runtime.engine.isModelLoaded, "model-load-failed: \(runtime.engine.errorMessage ?? "unknown")")
    }

    @MainActor
    private func cancellationCycle(_ index: Int, model: DiscoveredModel,
                                   runtime: RuntimeCoordinator, report: inout MuseCancellationReport,
                                   artifacts: URL) async throws {
        let engine = runtime.engine
        let cycleStartedAt = Date()
        let capture = MuseCancellationCapture()
        var consumer: Task<Void, Never>?
        var row = MuseCancellationCycle(index: index, workersBeforeLoad: cancellationWorkers(engine))
        var failure: Error?
        do {
            try require(row.workersBeforeLoad.activeWorkerCount == 0
                        && !row.workersBeforeLoad.hasActiveGenerationOwner
                        && row.workersBeforeLoad.startedCount == row.workersBeforeLoad.joinedCount,
                        "previous-native-worker-not-joined-before-reload")
            try await load(model, runtime: runtime)
            row.loadSeconds = Date().timeIntervalSince(cycleStartedAt)
            try assertLoaded(model, engine: engine)
            let fingerprint = try await engine.revalidateLoadedModelContinuity()
            if let previous = report.packageFingerprint {
                try require(previous == fingerprint, "muse-package-changed-between-cancellation-cycles")
            } else {
                report.packageFingerprint = fingerprint
            }
            row.effectiveContextTokens = engine.effectiveContextTokens
            let oldSessions = engine._sessionIsolationSnapshotForTesting
            let streamStarts = engine._generationStreamStartCountForTesting
            row.workersAfterLoad = cancellationWorkers(engine)
            report.cycles.append(row)
            try writeAndAttach(report, artifacts: artifacts, name: "physical-muse-cancellation-cycle-\(index)-loaded")
            report.cycles.removeLast()

            let generationStartedAt = Date()
            consumer = Task { @MainActor in
                defer {
                    capture.consumerWasCancelled = Task.isCancelled
                    capture.consumerFinishedAt = Date()
                }
                do {
                    let stream = try engine.ggufStream(
                        messages: [
                            .init(role: "system", content: "This is a synthetic local cancellation test. No tools are available."),
                            .init(role: "user", content: "List the integers from 1 through 100, one integer per line. Continue through 100."),
                        ],
                        temperature: 0, topP: 1, maximumOutputTokens: 256,
                        reasoningStrength: .low
                    )
                    for try await event in stream {
                        try Task.checkCancellation()
                        switch event {
                        case .chunk(let chunk):
                            guard !chunk.isEmpty else { continue }
                            capture.firstChunkAt = capture.firstChunkAt ?? Date()
                            capture.chunkCount += 1
                            capture.outputBytes += chunk.utf8.count
                            if capture.prefix.utf8.count < 1_024 {
                                capture.prefix += AgentToolbox.boundedUTF8(
                                    chunk, maximumBytes: 1_024 - capture.prefix.utf8.count
                                )
                            }
                            if capture.outputBytes > 8 * 1_024 {
                                throw MuseSwitchFailure("cancellation-output-budget-exceeded")
                            }
                        case .info:
                            capture.completionInfoCount += 1
                        case .progress:
                            break
                        }
                    }
                } catch {
                    capture.error = AgentToolbox.boundedUTF8(String(describing: error), maximumBytes: 2_048)
                    capture.caughtCancellation = error is CancellationError
                }
            }
            let startupDeadline = generationStartedAt.addingTimeInterval(120)
            while capture.chunkCount < 3 && capture.consumerFinishedAt == nil {
                try require(Date() < startupDeadline, "native-generation-first-chunks-deadline")
                try await Task.sleep(for: .milliseconds(10))
            }
            row.firstChunkSeconds = capture.firstChunkAt.map { $0.timeIntervalSince(generationStartedAt) }
            try require(capture.chunkCount >= 3 && capture.consumerFinishedAt == nil
                        && capture.completionInfoCount == 0, "generation-ended-before-cancellation-window")
            row.workersAtCancellation = cancellationWorkers(engine)
            try require(row.workersAtCancellation?.activeWorkerCount == 1
                        && row.workersAtCancellation?.hasActiveGenerationOwner == true
                        && row.workersAtCancellation?.startedCount == row.workersBeforeLoad.startedCount + 1,
                        "cancellation-did-not-observe-one-real-active-native-worker")
            row.chunksAtCancellation = capture.chunkCount
            row.cancelRequested = true
            let cancelStartedAt = Date()
            consumer?.cancel()
            // Keep the exact cancellation boundary even if a broken native join
            // later needs the test host's external timeout to terminate it.
            row.chunkCount = capture.chunkCount
            row.outputBytes = capture.outputBytes
            row.outputPrefix = capture.prefix
            report.cycles.append(row)
            try writeAndAttach(report, artifacts: artifacts, name: "physical-muse-cancellation-cycle-\(index)-cancel-requested")
            report.cycles.removeLast()
            await engine.generationFinished()
            await consumer?.value
            row.cancelAndJoinSeconds = Date().timeIntervalSince(cancelStartedAt)
            row.workersAfterJoin = cancellationWorkers(engine)
            try require(row.cancelAndJoinSeconds <= 30, "native-cancellation-join-deadline")
            try require(capture.consumerWasCancelled && capture.consumerFinishedAt != nil,
                        "cancelled-stream-consumer-not-finished")
            try require(row.workersAfterJoin?.activeWorkerCount == 0
                        && row.workersAfterJoin?.hasActiveGenerationOwner == false
                        && row.workersAfterJoin?.startedCount == row.workersBeforeLoad.startedCount + 1
                        && row.workersAfterJoin?.joinedCount == row.workersBeforeLoad.joinedCount + 1,
                        "native-worker-not-joined-at-generation-finished")
            try require(engine._generationStreamStartCountForTesting - streamStarts == 1,
                        "unexpected-extra-gguf-stream-in-cancellation-cycle")
            let unloadStartedAt = Date()
            try await runtime.unload()
            row.unloadSeconds = Date().timeIntervalSince(unloadStartedAt)
            try require(row.unloadSeconds <= 30, "native-unload-deadline")
            row.workersAfterUnload = cancellationWorkers(engine)
            row.sessionsAfterUnload = .init(engine._sessionIsolationSnapshotForTesting)
            row.unloaded = !engine.isModelLoaded && !engine.isGGUFLoaded && engine.loadedModel == nil
                && engine.provider == nil && engine.effectiveContextTokens == nil && engine.phase == .idle
            try require(row.unloaded, "model-survived-cancel-unload")
            try assertRetired(engine._sessionIsolationSnapshotForTesting, after: oldSessions)
            try require(row.workersAfterUnload == row.workersAfterJoin, "unload-changed-worker-completion-proof")
            let chunksAfterUnload = capture.chunkCount
            try await Task.sleep(for: .milliseconds(200))
            row.quietAfterUnload = capture.chunkCount == chunksAfterUnload
                && cancellationWorkers(engine) == row.workersAfterUnload
            try require(row.quietAfterUnload, "generation-continued-after-unload")
            row.passed = true
        } catch {
            failure = error
            row.failure = String(describing: error)
        }
        consumer?.cancel()
        await engine.generationFinished()
        await consumer?.value
        await engine.unload()
        row.totalSeconds = Date().timeIntervalSince(cycleStartedAt)
        row.chunkCount = capture.chunkCount
        row.outputBytes = capture.outputBytes
        row.outputPrefix = capture.prefix
        row.completionInfoCount = capture.completionInfoCount
        row.consumerWasCancelled = capture.consumerWasCancelled
        row.caughtCancellation = capture.caughtCancellation
        row.consumerError = capture.error
        row.workersAfterCleanup = cancellationWorkers(engine)
        report.cycles.append(row)
        try writeAndAttach(report, artifacts: artifacts, name: "physical-muse-cancellation-cycle-\(index)-final")
        if let failure { throw failure }
    }

    @MainActor
    private func cancellationWorkers(_ engine: LLMEngine) -> MuseCancellationWorkers {
        let snapshot = engine._ggufWorkerSnapshotForTesting
        return .init(startedCount: snapshot.startedCount, joinedCount: snapshot.joinedCount,
                     activeWorkerCount: snapshot.activeWorkerCount,
                     hasActiveGenerationOwner: snapshot.hasActiveGenerationOwner)
    }

    @MainActor
    private func assertLoaded(_ model: DiscoveredModel, engine: LLMEngine) throws {
        guard let provider = engine.provider else { throw MuseSwitchFailure("no-loaded-provider") }
        try require(engine.loadedModel?.id == model.id && provider.packageFormat == model.packageFormat
                    && provider.capabilities == model.capabilities, "loaded-identity-capabilities-do-not-match-selected-package")
        try require(provider.format == (model.packageFormat == .gguf ? .gguf : .mlx), "loaded-runtime-format")
        try require(provider.contextWindow == model.capabilities.contextWindow, "old-context-metadata-retained")
        if model.packageFormat == .gguf {
            // GGUF's real allocated context is deliberately smaller than the
            // package's advertised training window on memory-constrained hosts.
            try require((engine.effectiveContextTokens ?? 0) > 0
                        && (engine.effectiveContextTokens ?? Int.max) <= (provider.contextWindow ?? Int.max), "invalid-gguf-context-availability")
        } else {
            try require(engine.effectiveContextTokens == provider.contextWindow, "old-mlx-context-availability-retained")
        }
        let clean = engine._sessionIsolationSnapshotForTesting
        try require(clean.chatSessionCount == 0 && clean.contextSignatureCount == 0
                    && !clean.hasQwenContinuation && !clean.hasQwenMetrics, "newly-loaded-model-has-old-session-owners")
        try require(provider.declaredReasoningStrengths == model.capabilities.reasoningStrengths, "old-reasoning-vocabulary-retained")
        if model.packageFormat == .gguf {
            try require(provider.promptFamily == .onyxATEM && provider.supportsReasoningStrengthSelection
                        && !provider.supportsTemplateReasoningEffort
                        && !provider.selectableReasoningStrengths.contains(.none), "muse-reasoning-route")
        } else {
            try require(provider.promptFamily == nil && provider.supportsExactPrefillPreflight
                        && provider.supportsTemplateReasoningEffort == (model.capabilities.reasoningEffortControl == .declared), "mlx-runtime-capability-route")
        }
    }

    @MainActor
    private func assertFresh(_ thread: ChatThread, excluding old: ChatThread) throws {
        try require(thread.persistentModelID != old.persistentModelID && thread.messages.isEmpty
                    && thread.runRecords.isEmpty && thread.contextTokens == 0
                    && thread.activeCompactionSummary == nil && thread.compactedThroughTimestamp == nil, "fresh-chat-has-old-history-or-state")
        try require(!thread.agentMode && !thread.councilEnabled && !thread.projectContextEnabled
                    && thread.projectPath == nil && thread.workspaceAccessMode == .askEveryTime
                    && !thread.userMemoryEnabled && !thread.projectMemoryEnabled && !thread.agentInstructionsEnabled
                    && thread.historyLimit == 2 && thread.kvCacheMode == .off, "fresh-chat-inherited-context-policy")
    }

    @MainActor
    private func assertMutedMemory(_ memory: PersistentMemoryStore, personal: String) async throws {
        let muted = try await memory.promptSnapshot(selection: .init(
            agentMode: false, agentInstructionsEnabled: false, userMemoryEnabled: false,
            projectMemoryEnabled: false, projectRootPath: nil
        ))
        try require(muted.promptBlock.isEmpty && muted.includedKinds.isEmpty, "disabled-memory-still-injected")
        let saved = try await memory.loadDocument(.userMemory)
        try require(saved.content == personal, "switch-erased-authorized-personal-memory")
    }

    @MainActor
    private func inspectNativeSession(_ thread: ChatThread, engine: LLMEngine, forbidden: [String]) throws -> String {
        let previous = engine._sessionIsolationSnapshotForTesting
        let instructions = thread.systemPrompt + ThinkingModePolicy.responseInstruction(thinkingEnabled: false)
        guard let result = engine.chatSession(for: thread.runtimeDescriptor, history: [], thinkingEnabled: false,
                                             reasoningStrength: .none, instructions: instructions, tools: nil) else {
            throw MuseSwitchFailure("native-session-unavailable")
        }
        // If output normalization retired the live cache, rehydration is correct.
        // Otherwise the exact production policy must match and reuse its owner.
        let expected: ChatSessionSource = previous.chatSessionCount == 0 ? .rehydratedHistory : .reused
        try require(result.source == expected, "native-policy-did-not-match-production-session")
        try require(result.session.instructions == instructions && result.session.tools == nil
                    && result.session.toolDispatch == nil
                    && result.session.additionalContext?["enable_thinking"] as? Bool == false, "native-session-inherited-instructions-tools-or-thinking")
        for value in forbidden { try require(!instructions.contains(value), "native-instructions-contain-old-context") }
        return previous.chatSessionCount == 0 ? "no retained session; clean rehydration inspected" : "production owner reused; exact tool-free instructions and Thinking Off inspected"
        // No ChatSession handle escapes this scope to keep old weights alive.
    }

    @MainActor
    private func assertRetired(_ after: LLMEngine.SessionIsolationSnapshot, after before: LLMEngine.SessionIsolationSnapshot) throws {
        try require(after.chatSessionCount == 0 && after.contextSignatureCount == 0
                    && !after.hasQwenContinuation && !after.hasQwenMetrics
                    && after.ggufPrefixEpoch > before.ggufPrefixEpoch, "session-owners-or-context-signatures-survived-invalidation")
    }

    @MainActor
    private func unload(_ id: String, thread: ChatThread, runtime: RuntimeCoordinator,
                        report: inout MuseSwitchReport, artifacts: URL) async throws {
        let before = runtime.engine._sessionIsolationSnapshotForTesting
        let beforeSettings = settingsSnapshot(thread)
        try await runtime.unload()
        let after = runtime.engine._sessionIsolationSnapshotForTesting
        report.unloads.append(.init(id: id, before: .init(before), after: .init(after)))
        try writeAndAttach(report, artifacts: artifacts, name: "physical-switch-\(id)")
        try require(!runtime.engine.isModelLoaded && !runtime.engine.isGGUFLoaded
                    && runtime.engine.loadedModel == nil && runtime.engine.provider == nil
                    && runtime.engine.effectiveContextTokens == nil, "unload-kept-model-owner-or-context-window")
        try assertRetired(after, after: before)
        try require(settingsSnapshot(thread) == beforeSettings, "unload-mutated-retained-chat-settings")
    }

    @MainActor
    private func run(_ id: String, prompt: String, expected: String, forbidden: [String], thread: ChatThread,
                     runtime: RuntimeCoordinator, controller: ChatController, selection: MuseSwitchSelection,
                     persistence: SwiftData.ModelContainer, report: inout MuseSwitchReport, artifacts: URL,
                     validate: (AgentRunRecord, AgentRuntime.AgentState?, Int) throws -> Void) async throws {
        let began = Date()
        let priorRuns = Set(thread.runRecords.map(\.id))
        let priorMessages = Set(thread.messages.map(\.persistentModelID))
        let starts = runtime.engine._generationStreamStartCountForTesting
        var row = MuseSwitchRow(id: id, prompt: prompt, expectedAnswer: expected,
                                modelID: runtime.engine.loadedModel?.id, settings: settingsSnapshot(thread),
                                capabilities: runtime.engine.loadedModel?.capabilities,
                                runtimeFormat: runtime.engine.provider?.format.rawValue,
                                effectiveContextTokens: runtime.engine.effectiveContextTokens,
                                selectableEfforts: runtime.engine.provider?.selectableReasoningStrengths.map(\.rawValue) ?? [],
                                sessionBefore: .init(runtime.engine._sessionIsolationSnapshotForTesting))
        do {
            try require(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime), "controller-send-rejected")
            let deadline = began.addingTimeInterval(TimeInterval(selection.caseSeconds))
            while controller.isActive(thread: thread) {
                try require(controller.pendingApproval == nil, "unexpected-approval-required")
                try require(Date() < deadline, "controller-scenario-deadline")
                try await Task.sleep(for: .milliseconds(250))
            }
            try require(controller.pendingApproval == nil && controller.agentPersistenceWarning == nil, "approval-or-persistence-warning")
            let records = thread.runRecords.filter { !priorRuns.contains($0.id) }
            guard records.count == 1, let record = records.first else { throw MuseSwitchFailure("one-durable-run-required") }
            try require(record.status == .completed, "run-not-completed: \(record.lastError ?? record.status.rawValue)")
            let state = record.runtimeState
            if let state {
                try require(state.phase == .finished && state.stopReason == .success && state.mutationReceipts.isEmpty, "agent-not-clean-completed")
            }
            let newMessages = thread.sortedMessages.filter { !priorMessages.contains($0.persistentModelID) }
            guard let final = newMessages.last(where: { !$0.isUser && !$0.isTool }) else { throw MuseSwitchFailure("missing-final-assistant") }
            let parsed = ThinkingParser.parse(final.content)
            // Thinking-enabled Muse may store a separate hidden reasoning block.
            // The visible/copy answer must still be exact; Agent runtime must point
            // to THIS last synthesis message, not earlier tool narration.
            try require(parsed.isThinkingFinished && parsed.answer == expected, "final-visible-and-copy-answer-not-exact")
            if let state { try require(state.finalAnswer == final.content, "runtime-final-is-not-last-synthesis") }
            for token in ["<llmini_tool_call", "<atem:", "<|", "<think>", "</think>"] {
                try require(!parsed.answer.contains(token), "protocol-noise-in-final-answer")
            }
            for value in forbidden { try require(!final.content.contains(value), "fresh-answer-contains-prior-context-marker") }
            if state == nil { try require(newMessages.allSatisfy { !$0.isTool }, "ordinary-chat-used-old-tools") }
            try validate(record, state, runtime.engine._generationStreamStartCountForTesting - starts)
            let verification = ModelContext(persistence)
            guard let savedRun = try verification.fetch(FetchDescriptor<AgentRunRecord>()).first(where: { $0.id == record.id }),
                  let savedFinal = try verification.fetch(FetchDescriptor<StoredMessage>()).first(where: { $0.persistentModelID == final.persistentModelID }) else {
                throw MuseSwitchFailure("durable-run-or-message-not-saved")
            }
            try require(savedRun.status == .completed && savedFinal.content == final.content
                        && savedRun.runtimeState?.finalAnswer == state?.finalAnswer, "fresh-persistence-context-final-mismatch")
            row.persistedFinalMatched = true
            row.runID = record.id.uuidString
            row.answer = parsed.answer
            row.passed = true
        } catch {
            row.failure = String(describing: error)
        }
        row.durationSeconds = Date().timeIntervalSince(began)
        row.fullHistoryOrGGUFStreamStarts = runtime.engine._generationStreamStartCountForTesting - starts
        row.sessionAfter = .init(runtime.engine._sessionIsolationSnapshotForTesting)
        row.thread = threadSnapshot(thread)
        report.rows.append(row)
        try writeAndAttach(report, artifacts: artifacts, name: "physical-switch-\(id)")
        if !row.passed { throw MuseSwitchFailure(row.failure ?? "scenario-failed") }
    }

    @MainActor
    private func settingsSnapshot(_ thread: ChatThread) -> MuseSwitchSettings {
        .init(system: thread.systemPrompt, agent: thread.agentMode, council: thread.councilEnabled,
              folder: thread.projectContextEnabled, projectPath: thread.projectPath,
              access: thread.workspaceAccessMode.rawValue, personalMemory: thread.userMemoryEnabled,
              projectMemory: thread.projectMemoryEnabled, agentInstructions: thread.agentInstructionsEnabled,
              thinking: thread.thinkingEnabled, effort: thread.reasoningStrength.rawValue,
              historyLimit: thread.historyLimit, kvMode: thread.kvCacheMode.rawValue)
    }

    @MainActor
    private func threadSnapshot(_ thread: ChatThread) -> MuseSwitchThread {
        .init(title: thread.title, settings: settingsSnapshot(thread), contextTokens: thread.contextTokens,
              runs: thread.runRecords.prefix(12).map { .init(id: $0.id.uuidString, kind: $0.kind, status: $0.status.rawValue, state: $0.runtimeState) },
              messages: thread.sortedMessages.prefix(32).map { .init(role: $0.role, tool: $0.toolName, content: AgentToolbox.boundedUTF8($0.content, maximumBytes: 16 * 1_024)) })
    }

    private func require(_ condition: Bool, _ message: String) throws {
        if !condition { throw MuseSwitchFailure(message) }
    }

    private static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private func writeAndAttach<Report: Encodable>(_ report: Report, artifacts: URL, name: String) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(report)
        try data.write(to: artifacts.appendingPathComponent(name + ".json"), options: .atomic)
        let attachment = XCTAttachment(data: data, uniformTypeIdentifier: "public.json")
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
        print("Physical Muse switch evidence retained: \(artifacts.path)/\(name).json")
    }
}

@MainActor
private final class MuseCancellationCapture {
    var chunkCount = 0
    var outputBytes = 0
    var prefix = ""
    var completionInfoCount = 0
    var firstChunkAt: Date?
    var consumerFinishedAt: Date?
    var consumerWasCancelled = false
    var caughtCancellation = false
    var error: String?
}

private enum MuseCancellationSelection {
    static func isEnabled(_ environment: [String: String]) throws -> Bool {
        guard let enabled = environment["LLMINI_PHYSICAL_MUSE_CANCELLATION"] else { return false }
        guard enabled == "1", environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1" else {
            throw MuseSwitchFailure("explicit-exclusive-muse-cancellation-selection-required")
        }
        return true
    }
}

private struct MuseCancellationWorkers: Codable, Equatable {
    let startedCount: UInt64
    let joinedCount: UInt64
    let activeWorkerCount: Int
    let hasActiveGenerationOwner: Bool
}

private struct MuseCancellationReport: Encodable {
    let evidenceKind = "real-native-GGUF-worker-cancellation-not-installed-UI-or-answer-acceptance"
    let injectedModelStreams = false
    let expectedCycles = 3
    let cancellationAfterAtLeastChunks = 3
    let startupDeadlineSeconds = 120
    let joinDeadlineSeconds = 30
    let outputTokenLimit = 256
    var package: String?
    var packageFingerprint: String?
    var cycles: [MuseCancellationCycle] = []
    var finalWorkers: MuseCancellationWorkers?
    var completed = false
    var unloaded = false
    var passed = false
    var failure: String?
}

private struct MuseCancellationCycle: Codable {
    let index: Int
    let workersBeforeLoad: MuseCancellationWorkers
    var workersAfterLoad: MuseCancellationWorkers?
    var workersAtCancellation: MuseCancellationWorkers?
    var workersAfterJoin: MuseCancellationWorkers?
    var workersAfterUnload: MuseCancellationWorkers?
    var workersAfterCleanup: MuseCancellationWorkers?
    var sessionsAfterUnload: MuseSwitchSessions?
    var effectiveContextTokens: Int?
    var loadSeconds = 0.0
    var firstChunkSeconds: Double?
    var cancelAndJoinSeconds = 0.0
    var unloadSeconds = 0.0
    var totalSeconds = 0.0
    var chunkCount = 0
    var chunksAtCancellation = 0
    var outputBytes = 0
    var outputPrefix = ""
    var completionInfoCount = 0
    var cancelRequested = false
    var consumerWasCancelled = false
    var caughtCancellation = false
    var consumerError: String?
    var quietAfterUnload = false
    var unloaded = false
    var passed = false
    var failure: String?
}

private struct MuseSwitchFailure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

private enum MuseSwitchWorkspaceIdentity {
    static func matches(_ actual: AgentRuntime.WorkspaceRootBinding?,
                        frozen expected: AgentRuntime.WorkspaceRootBinding) -> Bool {
        actual == expected
    }
}

private enum MuseSwitchModel: String {
    case agents, muse, nemotron, ornith, qwen
    var displayName: String {
        switch self {
        case .agents: "Agents-A1-4B"
        case .muse: "Muse-Glimmer-30B-GGUF"
        case .nemotron: "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit"
        case .ornith: "Ornith-1.5-9B-MLX-4bit"
        case .qwen: "Qwen3.8-27B-4bit"
        }
    }
    var format: ModelPackageFormat { self == .muse ? .gguf : .mlxSafetensors }
    func packageURL(environment: [String: String]) throws -> URL {
        let selected: URL
        if let path = environment["LLMINI_MATRIX_\(rawValue.uppercased())_PACKAGE"] {
            guard path.hasPrefix("/"), path == path.trimmingCharacters(in: .whitespacesAndNewlines) else {
                throw MuseSwitchFailure("invalid-explicit-package-path")
            }
            selected = URL(fileURLWithPath: path)
        } else {
            selected = try PhysicalTestPaths.package(named: displayName, environment: environment)
        }
        let root = try ModelSourceSelection.catalogRoot(for: selected)
        guard root.lastPathComponent == displayName else { throw MuseSwitchFailure("wrong-selected-package") }
        return root
    }
}

private struct MuseSwitchSelection {
    let partner: MuseSwitchModel
    let caseSeconds: Int
    static func parse(_ environment: [String: String]) throws -> Self? {
        guard let enabled = environment["LLMINI_PHYSICAL_MUSE_SWITCH"] else { return nil }
        guard enabled == "1", environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let raw = environment["LLMINI_MATRIX_MODELS"], let partner = MuseSwitchModel(rawValue: raw), partner != .muse else {
            throw MuseSwitchFailure("exclusive-explicit-single-mlx-partner-required")
        }
        guard let seconds = Int(environment["LLMINI_MATRIX_WORKFLOW_TIMEOUT_SECONDS"] ?? "900"),
              (60...1_800).contains(seconds) else { throw MuseSwitchFailure("timeout-must-be-60-through-1800-seconds") }
        return .init(partner: partner, caseSeconds: seconds)
    }
}

private struct MuseSwitchSettings: Codable, Equatable {
    let system: String
    let agent: Bool
    let council: Bool
    let folder: Bool
    let projectPath: String?
    let access: String
    let personalMemory: Bool
    let projectMemory: Bool
    let agentInstructions: Bool
    let thinking: Bool
    let effort: String
    let historyLimit: Int
    let kvMode: String
}

private struct MuseSwitchSessions: Codable {
    let chatSessionCount: Int
    let contextSignatureCount: Int
    let hasQwenContinuation: Bool
    let hasQwenMetrics: Bool
    let ggufPrefixEpoch: UInt64
    init(_ snapshot: LLMEngine.SessionIsolationSnapshot) {
        chatSessionCount = snapshot.chatSessionCount
        contextSignatureCount = snapshot.contextSignatureCount
        hasQwenContinuation = snapshot.hasQwenContinuation
        hasQwenMetrics = snapshot.hasQwenMetrics
        ggufPrefixEpoch = snapshot.ggufPrefixEpoch
    }
}

private struct MuseSwitchReport: Encodable {
    let evidenceKind = "real-production-controller-model-switch-not-installed-UI"
    let injectedModelStreams = false
    let counterScope = "full-history MLX and GGUF only; not native ordinary ChatSession"
    let partner: String
    let fixture: String
    var expectedWorkspaceBinding: AgentRuntime.WorkspaceRootBinding?
    var initialMuseFingerprint: String?
    var initialMuseEffectiveContext: Int?
    var mlxFingerprint: String?
    var returnedMuseFingerprint: String?
    var nativeSessionInspection: String?
    var fixtureHashes: [String: String] = [:]
    var finalFixtureHashes: [String: String] = [:]
    var fixtureUnchanged = false
    var personalMemoryPreserved = false
    var rows: [MuseSwitchRow] = []
    var unloads: [MuseSwitchUnload] = []
    var finalThreads: [MuseSwitchThread] = []
    var completed = false
    var unloaded = false
    var passed = false
    var failure: String?
}

private struct MuseSwitchUnload: Codable {
    let id: String
    let before: MuseSwitchSessions
    let after: MuseSwitchSessions
}

private struct MuseSwitchRow: Codable {
    let id: String
    let prompt: String
    let expectedAnswer: String
    let modelID: String?
    let settings: MuseSwitchSettings
    let capabilities: ModelCapabilities?
    let runtimeFormat: String?
    let effectiveContextTokens: Int?
    let selectableEfforts: [String]
    let sessionBefore: MuseSwitchSessions
    var sessionAfter: MuseSwitchSessions?
    var fullHistoryOrGGUFStreamStarts = 0
    var runID: String?
    var answer: String?
    var persistedFinalMatched = false
    var durationSeconds = 0.0
    var thread: MuseSwitchThread?
    var passed = false
    var failure: String?
}

private struct MuseSwitchThread: Codable {
    let title: String
    let settings: MuseSwitchSettings
    let contextTokens: Int
    let runs: [MuseSwitchRun]
    let messages: [MuseSwitchMessage]
}

private struct MuseSwitchRun: Codable {
    let id: String
    let kind: String
    let status: String
    let state: AgentRuntime.AgentState?
}

private struct MuseSwitchMessage: Codable {
    let role: String
    let tool: String?
    let content: String
}
