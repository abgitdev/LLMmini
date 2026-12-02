// Opt-in actual Qwen + production owner/controller memory acceptance.
// Local draft only: no fake provider, direct tool execution or native UI claim.
import CryptoKit
import Foundation
import SwiftData
import XCTest
@testable import LLMini

#if DEBUG
final class PhysicalStructuredMemoryAcceptanceTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    @MainActor
    func testRealQwenSeparatelyApprovesDeduplicatesForgetsAndRefreshesMemory() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_PHYSICAL_STRUCTURED_MEMORY"] == "1" else {
            throw XCTSkip("Explicit isolated actual Qwen memory selection required")
        }
        let source = URL(fileURLWithPath: #filePath)
        let repo = source.deletingLastPathComponent().deletingLastPathComponent()
        let sourceSHA = sha(try Data(contentsOf: source))
        let nonce = try XCTUnwrap(env["LLMINI_MEMORY_MODEL_NONCE"])
        try demand(env["LLMINI_TEST_HOST"] == "1" && env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1"
            && nonce.range(of: "^[a-f0-9]{32}$", options: .regularExpression) != nil
            && env["LLMINI_MEMORY_MODEL_SOURCE_SHA256"] == sourceSHA, "fresh-exclusive-source-bound-host-required")
        let output = URL(fileURLWithPath: try XCTUnwrap(env["LLMINI_MEMORY_MODEL_OUTPUT"])).standardizedFileURL
        let campaign = repo.appendingPathComponent(".local/verification/2026-09-08/continuation192")
        try demand(output == output.resolvingSymlinksInPath() && output.lastPathComponent == "harness-output"
            && output.deletingLastPathComponent().deletingLastPathComponent().path == campaign.path
            && output.deletingLastPathComponent().lastPathComponent.range(of: "^item10-memory-qwen[1-9][0-9]*$", options: .regularExpression) != nil
            && (try FileManager.default.contentsOfDirectory(atPath: output.path)).isEmpty, "fresh-owned-output-required")
        let package = try PhysicalTestPaths.required("LLMINI_MEMORY_MODEL_PATH", environment: env)
        let expectedPackage = try PhysicalTestPaths.package(named: "Qwen3.8-27B-4bit", environment: env)
        try demand(package == package.resolvingSymlinksInPath()
            && package == expectedPackage,
            "exact-preserved-qwen-package-required")
        let identity = try XCTUnwrap(ComputerAppProcessIdentity.live(
            bundleIdentifier: try XCTUnwrap(Bundle.main.bundleIdentifier), processID: ProcessInfo.processInfo.processIdentifier))
        let executable = try XCTUnwrap(Bundle.main.executableURL?.absoluteURL)
        try demand(executable.resolvingSymlinksInPath().path == identity.executablePath, "exact-host-executable-required")
        let executableSHA = sha(try Data(contentsOf: executable))
        executionTimeAllowance = 1_920 // Runner owns an additional finite ≤2000 s process watchdog.
        let fixture = output.appendingPathComponent("fixture-" + nonce, isDirectory: true)
        let workspace = fixture.appendingPathComponent("workspace", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        let storeURL = fixture.appendingPathComponent("Chats.store")
        let store = try ChatStore(localStoreURL: storeURL)
        let thread = try store.createThread(mode: .local)
        thread.title = "Owned structured memory Qwen " + nonce
        thread.projectPath = workspace.path
        thread.projectBookmarkData = nil
        thread.projectContextEnabled = false
        thread.agentMode = true
        thread.workspaceAccessMode = .askEveryTime
        thread.councilEnabled = false
        thread.agentInstructionsEnabled = false
        thread.projectMemoryEnabled = false
        thread.userMemoryEnabled = true
        thread.automaticCompactionEnabled = false
        thread.automaticLongTaskContinuation = false
        thread.kvCacheMode = .off
        thread.temperature = 0; thread.topP = 1; thread.topK = 0; thread.minP = 0; thread.seed = 192
        thread.repetitionPenalty = 1; thread.repetitionContextSize = ChatGenerationDefaults.repetitionContextSize
        thread.presencePenalty = 0; thread.presenceContextSize = ChatGenerationDefaults.presenceContextSize
        thread.frequencyPenalty = 0; thread.frequencyContextSize = ChatGenerationDefaults.frequencyContextSize
        thread.maxTokens = 2_048; thread.thinkingEnabled = false; thread.reasoningStrength = .none
        thread.historyLimit = ChatGenerationDefaults.historyLimit
        thread.kvGroupSize = ChatGenerationDefaults.kvGroupSize
        thread.quantizedKVStart = ChatGenerationDefaults.quantizedKVStart
        thread.maxKVSize = ChatGenerationDefaults.maxKVSize
        thread.contextTokens = 0; thread.activeCompactionSummary = nil
        thread.compactedThroughTimestamp = nil; thread.compactionCount = 0
        thread.systemPrompt = "Use real local tools for the requested memory operations. Wait for each tool result before the next operation. Never invent a successful action, a memory UUID or a tool result."
        try store.saveLocalChanges()
        let memory = PersistentMemoryStore()
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor(), memoryStore: memory)
        runtime.chatAccess = store.persistence
        runtime.bindStructuredMemory(to: store)
        let owner = try XCTUnwrap(runtime.structuredMemory)
        let controller = ChatController(appSkillLibrary: AppSkillLibrary(rootURL: fixture.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: fixture.appendingPathComponent("personas"), mutationAllowed: { false }),
            persistence: store.persistence)
        let recorder = MemoryPreparedRecorder(output: output)
        let factText = "Owned test preference: use the label MEMORY_" + nonce + "."
        let deadline = ContinuousClock.now.advanced(by: .seconds(1_800))
        var failure: String?, fingerprint = ""
        var approvals: [ApprovalEvidence] = []
        var fact: MemoryFactSnapshot?
        var finalState: AgentRuntime.AgentState?
        var verified = false, joined = false, durableReopen = false
        var initialOwnerRevision: UUID?, createdOwnerRevision: UUID?
        do {
            try demand(store.threads.count == 1 && thread.memoryFactStorageRaw == nil
                && thread.memoryFactSelectionRevision == nil
                && (try owner.storage(for: thread.runtimeDescriptor.identity)) == .session,
                "new-conversation-must-default-to-session")
            let initialAccess = try owner.access(for: thread.runtimeDescriptor.identity, scope: .personal)
            try demand(try owner.list(initialAccess).isEmpty, "new-session-must-be-empty")
            let selected = try owner.selectStorage(.local, for: thread.runtimeDescriptor.identity)
            try demand(selected.value == .local && selected.contextResetError == nil, "explicit-local-selection-must-commit")
            let access = try owner.access(for: thread.runtimeDescriptor.identity, scope: .personal)
            try demand(access.storage == .local && access.selectionRevision != nil, "explicit-local-access-required")
            try checkpoint("facts-initial", rows: [], store: store, thread: thread, access: access, output: output)
            initialOwnerRevision = owner.revision
            let inspection = try await engine._preflightPackageForTesting(at: package)
            try demand(inspection.isLoadable && inspection.canonicalURL.path == package.path
                && inspection.format == .mlxSafetensors && inspection.capabilities.toolCalling == .declared,
                "actual-compatible-qwen-required")
            let model = DiscoveredModel(inspection: inspection)
            try await loadWithin180Seconds(runtime, model: model)
            fingerprint = try await engine.revalidateLoadedModelContinuity()
            try demand(engine.isModelLoaded && !engine.isGGUFLoaded && engine.loadedModel?.id == model.id
                && engine._generationStreamStartCountForTesting == 0, "fresh-real-mlx-provider-required")
            try await engine._installRealCompactPreparedInputObserverForTesting { try recorder.observe($0) }
            let prompt = Self.fixturePrompt(fact: factText)
            let contract = try XCTUnwrap(AgentTaskContractResolver.resolve(explicitUserPrompt: prompt))
            try demand(contract.hardLifetimeActionLimit == 8 && (contract.requiredReadPaths ?? []).isEmpty,
                "finite-no-file-work-contract-required")
            try demand(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime),
                "actual-controller-send-refused")
            while controller.isActive(thread: thread) {
                try demand(ContinuousClock.now < deadline && engine._generationStreamStartCountForTesting <= 8
                    && store.persistenceError == nil && thread.runRecords.count == 1
                    && ComputerAppProcessIdentity.live(bundleIdentifier: identity.bundleIdentifier, processID: identity.processID) == identity,
                    "finite-owner-source-process-boundary-failed")
                if let request = controller.pendingApproval {
                    let state = try XCTUnwrap(thread.runRecords.first?.runtimeState)
                    let call = try XCTUnwrap(state.contextState.exchanges.last(where: { $0.result == nil })?.call)
                    let pass = try XCTUnwrap(recorder.snapshot().last)
                    var allowed = request.scope == .structuredMemoryMutation && !request.allowsTaskWideApproval
                        && !approvals.contains(where: { $0.callID == call.id || $0.approvalID == request.id })
                        && request.detail.contains(factText) && request.detail.contains("Storage: Local memory (saved on this Mac)")
                        && pass.toolNames.contains(call.name)
                    let rows = try owner.list(access)
                    switch approvals.count {
                    case 0:
                        allowed = allowed && call.name == "remember" && call.arguments == ["fact": .string(factText), "scope": .string("personal")]
                            && rows.isEmpty && owner.revision == initialOwnerRevision
                            && state.toolHistory.isEmpty
                        try checkpoint("facts-before-remember-1", rows: [], store: store, thread: thread, access: access, output: output)
                    case 1:
                        let first = try XCTUnwrap(rows.first)
                        let previous = try XCTUnwrap(state.toolHistory.first(where: { $0.callID == approvals[0].callID }))
                        allowed = allowed && call.name == "remember" && call.arguments == ["fact": .string(factText), "scope": .string("personal")]
                            && rows.count == 1 && first.text == factText && first.storage == .local && first.scope == .personal
                            && first.origin == .agentTool(threadID: thread.id, callID: approvals[0].callID)
                            && previous.succeeded && previous.providerWasInvokedStorage == true
                            && previous.finishedAt < pass.preparedAt && pass.ordinal > approvals[0].preparedOrdinal
                            && owner.revision != initialOwnerRevision
                        fact = first; createdOwnerRevision = owner.revision
                        try checkpoint("facts-before-remember-2", rows: rows, store: store, thread: thread, access: access, output: output)
                    case 2:
                        let first = try XCTUnwrap(fact)
                        let previous = try XCTUnwrap(state.toolHistory.first(where: { $0.callID == approvals[1].callID }))
                        let suppliedID: UUID?
                        if case .string(let raw)? = call.arguments["id"] { suppliedID = UUID(uuidString: raw) }
                        else { suppliedID = nil }
                        allowed = allowed && call.name == "forget" && Set(call.arguments.keys) == Set(["id", "scope"])
                            && suppliedID == first.id && call.arguments["scope"] == .string("personal")
                            && rows == [first] && owner.revision == createdOwnerRevision
                            && previous.succeeded && previous.providerWasInvokedStorage == true
                            && previous.content.contains("identical memory already exists")
                            && previous.finishedAt < pass.preparedAt && pass.ordinal > approvals[1].preparedOrdinal
                            && request.detail.contains(first.id.uuidString)
                        try checkpoint("facts-before-forget", rows: rows, store: store, thread: thread, access: access, output: output)
                    default: allowed = false
                    }
                    // This is a real pending controller approval on owned data.
                    // Never bypass the provider or manufacture an approval record.
                    let evidence = ApprovalEvidence(approvalID: request.id, callID: call.id, toolName: call.name,
                        preparedOrdinal: pass.ordinal, observedAt: .now, detailSHA256: sha(Data(request.detail.utf8)), before: rows)
                    try publish(try encoder().encode(evidence), name: String(format: "approval-%02d.json", approvals.count + 1), output: output)
                    controller.respond(to: request, approved: allowed, allowAll: false)
                    try demand(allowed, "unexpected-or-out-of-order-memory-approval-refused")
                    approvals.append(evidence)
                }
                try await Task.sleep(for: .milliseconds(50))
            }
            let record = try XCTUnwrap(thread.runRecords.first)
            let state = try XCTUnwrap(record.runtimeState)
            finalState = state
            try demand(record.status == .completed && state.stopReason == .success && state.taskContract == contract
                && approvals.count == 3, "one-real-task-three-separate-approvals-required")
            let first = try XCTUnwrap(fact)
            try demand(try owner.list(access).isEmpty && owner.revision != createdOwnerRevision,
                "actual-forget-must-commit")
            try checkpoint("facts-final", rows: [], store: store, thread: thread, access: access, output: output)
            let history = state.toolHistory
            try demand(history.count == 3 && history.map(\.toolName) == ["remember", "remember", "forget"]
                && history.allSatisfy { $0.succeeded && $0.providerWasInvokedStorage == true && !$0.wasTruncated },
                "exact-three-successful-provider-calls-required")
            try demand(history.map(\.callID) == approvals.map(\.callID)
                && state.mutationReceipts.isEmpty && state.verifiedRequiredReadPaths.isEmpty,
                "real-memory-call-provenance-required")
            try demand(history[0].content.contains(first.id.uuidString) && history[1].content.contains(first.id.uuidString)
                && history[1].content.contains("no memory changed") && history[2].content.contains(first.id.uuidString),
                "actual-same-fact-tool-results-required")
            let manifest = try XCTUnwrap(state.toolCapabilityManifestStorage)
            try demand(state.toolCapabilityManifestPreparationStorage == .frozen
                && (try manifest.canonicalSHA256()) == state.toolCapabilityManifestSHA256Storage, "frozen-current-manifest-required")
            let captures = recorder.snapshot()
            try demand((4...8).contains(captures.count) && captures.count == engine._generationStreamStartCountForTesting
                && Set(captures.first?.toolNames ?? []) == Set(manifest.modelVisibleToolNames),
                "actual-input-for-every-real-stream-required")
            let projected = try StructuredMemoryPromptSnapshot.make(facts: [first], accesses: [access], storage: .local)
            try demand(projected.includedIDs == [first.id] && projected.omittedCount == 0
                && projected.block.utf8.count <= StructuredMemoryPromptSnapshot.maximumBytes, "complete-bounded-fact-projection-required")
            var afterCreate = 0, afterDedup = 0, afterDelete = 0
            for capture in captures {
                try demand(capture.backend == .mlx && capture.packageFingerprint == fingerprint && capture.modelIdentifier == model.id,
                    "actual-input-provider-binding-failed")
                let terminal = capture.toolNames.isEmpty
                if terminal { try demand(history[2].finishedAt < capture.preparedAt, "terminal-pass-before-memory-completion") }
                // Every tool is offered on every non-terminal pass.
                try demand(terminal || Set(capture.toolNames) == Set(manifest.modelVisibleToolNames),
                    "actual-tool-list-drift")
                let logical = try XCTUnwrap(JSONSerialization.jsonObject(with: capture.logicalInputJSON) as? [String: Any])
                let system = try XCTUnwrap(logical["systemPrompt"] as? String)
                if capture.preparedAt > history[0].finishedAt && capture.preparedAt < history[2].finishedAt {
                    try demand(system.components(separatedBy: "# Memories (Local)").count == 2
                        && system.contains(projected.block), "next-real-pass-lost-complete-memory-block")
                    afterCreate += 1
                    if capture.preparedAt > history[1].finishedAt { afterDedup += 1 }
                } else {
                    // Historical tool/user text may still mention the fact. Only
                    // the current app-owned system memory projection must vanish.
                    try demand(!system.contains("# Memories ("), "empty-current-memory-retained-a-system-block")
                    if capture.preparedAt > history[2].finishedAt { afterDelete += 1 }
                }
            }
            try demand(afterCreate >= 2 && afterDedup >= 1 && afterDelete >= 1,
                "sequential-create-dedup-delete-following-real-passes-required")
            try demand(try await engine.revalidateLoadedModelContinuity() == fingerprint, "loaded-model-package-changed")
            try demand((try FileManager.default.contentsOfDirectory(atPath: workspace.path)).isEmpty,
                "no-file-task-authorized-or-observed")
            try store.saveLocalChanges()
            verified = true
        } catch { failure = String(describing: error) }
        let starts = engine._generationStreamStartCountForTesting
        await controller.stopAndWait(using: runtime)
        do { try await runtime.shutdown() } catch { failure = failure ?? "runtime cleanup: \(error)" }
        let workers = engine._ggufWorkerSnapshotForTesting
        joined = !engine.isModelLoaded && !controller.isActive(thread: thread) && controller.pendingApproval == nil
            && !runtime.runSupervisor.hasActiveRun && !runtime.runtimeOperationActive
            && !workers.hasActiveGenerationOwner && workers.activeWorkerCount == 0 && workers.startedCount == workers.joinedCount
        if !joined { failure = failure ?? "actual-generation-owner-not-joined" }
        do {
            try store.shutdown()
            if verified && joined {
                try autoreleasepool {
                    let reopened = try ChatStore(localStoreURL: storeURL)
                    do {
                        let restored = try XCTUnwrap(reopened.threads.first)
                        let state = try XCTUnwrap(restored.runRecords.first?.runtimeState)
                        let restoredAccess = try reopened.memoryFactAccess(for: restored, scope: .personal)
                        try demand(reopened.threads.count == 1 && restored.id == thread.id && restoredAccess.storage == .local
                            && (try reopened.structuredMemoryFacts.list(restoredAccess)).isEmpty
                            && state.id == finalState?.id && state.stopReason == .success
                            && state.toolHistory == finalState?.toolHistory,
                            "new-owner-durable-task-or-deletion-differ")
                    } catch { try? reopened.shutdown(); throw error }
                    try reopened.shutdown()
                }
                durableReopen = true
            }
        } catch { failure = failure ?? "durable cleanup/reopen: \(error)" }
        if let bytes = thread.runRecords.first?.runtimeStateData { try publish(bytes, name: "final-runtime-state.json", output: output) }
        let captureIndex = try recorder.snapshot().map { value -> [String: Any] in
            ["ordinal": value.ordinal, "recordPath": String(format: "prepared-input-%04d.json", value.ordinal),
             "recordSHA256": sha(try encoder().encode(value)), "logicalInputSHA256": sha(value.logicalInputJSON),
             "toolSchemaSHA256": sha(Data(value.toolSchemaJSON.utf8)), "preparedTokenCount": value.preparedTokenIDs.count]
        }
        try publish(try JSONSerialization.data(withJSONObject: captureIndex, options: [.sortedKeys]), name: "actual-prepared-inputs.json", output: output)
        let result: [String: Any] = ["status": failure == nil && verified && joined && durableReopen ? "passed" : "failed",
            "failure": failure ?? "", "fixtureNonce": nonce, "model": "qwen", "packagePath": package.path,
            "packageFingerprint": fingerprint, "sourceSHA256": sourceSHA, "executableSHA256": executableSHA,
            "host": ["pid": identity.processID, "startSeconds": identity.startSeconds, "startMicroseconds": identity.startMicroseconds,
                     "executable": identity.executablePath, "bundleIdentifier": identity.bundleIdentifier],
            "actualGenerationStreamStarts": starts, "preparedInputCount": recorder.snapshot().count,
            "approvedCallIDs": approvals.map { $0.callID.uuidString }, "approvalIDs": approvals.map { $0.approvalID.uuidString },
            "factID": fact?.id.uuidString as Any? ?? NSNull(), "factRevision": fact?.revision.uuidString as Any? ?? NSNull(),
            "cleanupJoined": joined, "durableOwnerReopened": durableReopen,
            "nativeProcessRestartClaimed": false, "nativeUIAcceptanceClaimed": false,
            "staleModelRowClaimed": false, "otherModelAcceptanceClaimed": false]
        try publish(try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys]), name: "result.json", output: output)
        XCTAssertNil(failure, failure ?? "")
        XCTAssertTrue(verified && joined && durableReopen)
    }

    static func fixturePrompt(fact: String) -> String {
        """
        Complete this exact local memory lifecycle task. At most 8 tool calls.
        First call remember with scope "personal" and this exact fact: \(fact)
        Wait for that success. On a new model pass, call remember once more with precisely the same fact and scope. This requested repetition checks deduplication; it still needs its own approval.
        Wait for the second success. On a new model pass, call forget with scope "personal" and the exact memory UUID actually returned by remember. Do not invent the UUID.
        After deletion succeeds, finish briefly on the next model pass. Do not save anything again.
        Use one tool call per model pass. Only these three tool calls are requested. Do not read or change files, run commands, delegate, use applications, change settings or perform other memory operations.
        """
    }

    @MainActor
    private func checkpoint(_ name: String, rows: [MemoryFactSnapshot], store: ChatStore,
                            thread: ChatThread, access: MemoryFactAccess, output: URL) throws {
        try demand(try store.structuredMemoryFacts.list(access) == rows, "owner-fact-checkpoint-differs")
        let fresh = ModelContext(try XCTUnwrap(thread.modelContext).container)
        fresh.autosaveEnabled = false
        let chats = try fresh.fetch(FetchDescriptor<ChatThread>())
        let records = try fresh.fetch(FetchDescriptor<StoredMemoryFact>())
        try demand(chats.count == 1 && chats[0].id == thread.id
            && chats[0].memoryFactStorageRaw == MemoryFactStorage.local.rawValue
            && chats[0].memoryFactSelectionRevision == access.selectionRevision && records.count <= 1,
            "independent-local-checkpoint-owner-or-count-differs")
        let disk = try records.map { value in
            MemoryFactSnapshot(id: value.id, revision: value.revision, storage: .local,
                scope: try JSONDecoder().decode(MemoryFactScope.self, from: value.scopeData), text: value.text,
                createdAt: value.createdAt, updatedAt: value.updatedAt,
                origin: try JSONDecoder().decode(MemoryFactOrigin.self, from: value.originData))
        }
        try demand(disk == rows, "independent-full-durable-fact-checkpoint-differs")
        try publish(try encoder().encode(rows), name: name + ".json", output: output)
    }

    @MainActor
    private func loadWithin180Seconds(_ runtime: RuntimeCoordinator, model: DiscoveredModel) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(180))
        let load = Task { @MainActor in try await runtime.load(model) }
        let timeout = Task { try await Task.sleep(for: .seconds(180)); load.cancel() }
        do { try await load.value } catch { timeout.cancel(); _ = await timeout.result; throw error }
        timeout.cancel(); _ = await timeout.result
        try demand(ContinuousClock.now < deadline, "actual-load-deadline")
    }
    private struct ApprovalEvidence: Codable {
        let approvalID: UUID, callID: UUID
        let toolName: String
        let preparedOrdinal: Int
        let observedAt: Date
        let detailSHA256: String
        let before: [MemoryFactSnapshot]
    }
    private func encoder() -> JSONEncoder {
        let value = JSONEncoder(); value.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]; return value
    }
    private func publish(_ data: Data, name: String, output: URL) throws {
        try demand(data.count <= 4 * 1_024 * 1_024, "bounded-artifact-required")
        _ = try WorkspacePathPolicy(rootURL: output).createFileExclusively(at: name, data: data)
    }
    private func demand(_ condition: Bool, _ message: String) throws { if !condition { throw Failure(message: message) } }
    private struct Failure: Error { let message: String }
    private func sha(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
}

private final class MemoryPreparedRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private let policy: WorkspacePathPolicy
    private var values: [RealCompactPreparedInputObservation] = []
    private var bytes = 0
    init(output: URL) { policy = WorkspacePathPolicy(rootURL: output) }
    func observe(_ value: RealCompactPreparedInputObservation) throws {
        lock.lock(); defer { lock.unlock() }
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let data = try encoder.encode(value)
        guard value.backend == .mlx, value.formattedPromptUTF8 == nil, !value.hasMedia,
              values.count < 8, value.ordinal == values.count + 1,
              !value.preparedTokenIDs.isEmpty, value.preparedTokenIDs.count <= 32_768,
              !value.preparedTokenShape.isEmpty, value.preparedTokenShape.count <= 4,
              value.preparedTokenShape.allSatisfy({ (1...32_768).contains($0) }),
              value.preparedTokenShape.reduce(1, *) == value.preparedTokenIDs.count,
              value.logicalInputJSON.count <= 128 * 1_024, value.toolSchemaJSON.utf8.count <= 256 * 1_024,
              data.count <= 512 * 1_024, bytes + data.count <= 4 * 1_024 * 1_024 else { throw Failure() }
        _ = try policy.createFileExclusively(at: String(format: "prepared-input-%04d.json", value.ordinal), data: data)
        values.append(value); bytes += data.count
    }
    func snapshot() -> [RealCompactPreparedInputObservation] { lock.lock(); defer { lock.unlock() }; return values }
    private struct Failure: Error {}
}
#endif
