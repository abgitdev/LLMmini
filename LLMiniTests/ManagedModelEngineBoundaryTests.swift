import Foundation
import XCTest
import MLXLMCommon
@testable import LLMini

private actor ManagedLoaderCounter {
    private(set) var calls = 0
    func entered() { calls += 1 }
}

final class ManagedModelEngineBoundaryTests: XCTestCase {
    private func package(contextWindow: Int? = nil) throws -> (URL, ModelPackageInspection) {
        let root = TestFixtureDirectory.root.appendingPathComponent("ManagedEngine-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try Data("{\"model_type\":\"fixture\"}".utf8).write(to: root.appendingPathComponent("config.json"))
        try Data([0, 1, 2, 3]).write(to: root.appendingPathComponent("model.safetensors"))
        return (root, .init(canonicalURL: root, format: .mlxSafetensors,
            architecture: "fixture", kind: .llm, capabilities: .init(contextWindow: contextWindow), weightLayout: .single("model.safetensors"),
            sizeBytes: 4, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 2, isModelPackage: true))
    }
    @MainActor func testSecondaryActualLoadRefusesBeforeInjectedLoaderInLegacyMode() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let (root, inspection) = try package()
            defer { try? FileManager.default.removeItem(at: root) }
            let counter = ManagedLoaderCounter()
            let owner = try ManagedModelMemoryOwner(recommendedWorkingSetBytes: nil)
            let engine = LLMEngine(packageProbe: { _ in inspection }, modelLoader: { _ in
                await counter.entered()
                return ._simulatedForTesting()
            }, managedMemoryBridge: try owner.bridge(for: .secondary))
            XCTAssertNotNil(LLMEngine._modelContinuityFingerprintForTesting(inspection: inspection))
            let loaded = await engine.load(DiscoveredModel(inspection: inspection), from: root)
            XCTAssertFalse(loaded)
            let calls = await counter.calls
            XCTAssertEqual(calls, 0)
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
            XCTAssertEqual(owner.ledger.reservedBytes, 0)
            await engine.unload()
        }
    }
    @MainActor func testUnavailableDualBudgetDoesNotChangePrimaryLegacyLoaderOrRecovery() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let (root, inspection) = try package()
            defer { try? FileManager.default.removeItem(at: root) }
            let counter = ManagedLoaderCounter()
            let owner = try ManagedModelMemoryOwner(recommendedWorkingSetBytes: nil)
            let engine = LLMEngine(packageProbe: { _ in inspection }, modelLoader: { _ in
                await counter.entered()
                return ._simulatedForTesting()
            }, managedMemoryBridge: try owner.bridge(for: .primary))
            let model = DiscoveredModel(inspection: inspection)
            let first = await engine.load(model, from: root)
            XCTAssertTrue(first)
            await engine.unload()
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
            let restored = await engine.load(model, from: root)
            XCTAssertTrue(restored)
            let calls = await counter.calls
            XCTAssertEqual(calls, 2)
            XCTAssertFalse(engine.isManagedComparisonModel)
            await engine.unload()
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        }
    }
    @MainActor func testActualOwnersKeepDistinctEnginesControllersAndOneFactOwnerThroughShutdown() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ManagedOwners-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ChatStore(unavailableReason: "Item11 RAM-only owner test")
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        XCTAssertFalse(owners.primary.runtime.engine === owners.secondary.runtime.engine)
        XCTAssertFalse(owners.primary.runtime.runSupervisor === owners.secondary.runtime.runSupervisor)
        XCTAssertFalse(owners.primary.controller === owners.secondary.controller)
        XCTAssertTrue(owners.primary.runtime.structuredMemory === owners.structuredMemory)
        XCTAssertTrue(owners.secondary.runtime.structuredMemory === owners.structuredMemory)
        let thread = try store.createThread(mode: .temporary)
        try store.updateChatSettings(thread, operation: "enable fixture memory") { $0.userMemoryEnabled = true }
        let descriptor = thread.runtimeDescriptor
        owners.primary.runtime.engine.noteMemorySignature("old-left", for: descriptor)
        owners.secondary.runtime.engine.noteMemorySignature("old-right", for: descriptor)
        let access = try owners.structuredMemory.access(for: descriptor.identity, scope: .personal)
        _ = try owners.structuredMemory.remember("A bounded shared fixture fact", access: access)
        XCTAssertNil(owners.primary.runtime.engine._memorySignatureForTesting(for: descriptor))
        XCTAssertNil(owners.secondary.runtime.engine._memorySignatureForTesting(for: descriptor))
        try await owners.shutdown()
        XCTAssertTrue(owners.hasShutDown)
        XCTAssertTrue(owners.primary.runtime.engine.isModelLifecycleFullyReleased)
        XCTAssertTrue(owners.secondary.runtime.engine.isModelLifecycleFullyReleased)
        try store.shutdown()
    }
}

@MainActor private final class Build293ComparisonProbe {
    weak var engine: LLMEngine?
    var loads: [String] = []
    var inputs: [[TextAnswerMessage]] = []
    var systems: [String] = []
    var held: AsyncThrowingStream<Generation, Error>.Continuation?
    var holdIndex: Int?
    var loadReleaseProof: [Bool] = []
}

extension ManagedModelEngineBoundaryTests {
    @MainActor
    func testBuild293ComparisonSequentialWithoutDualBudgetFreezesInputAndChosenSettings() async throws {
        for sameModel in [false, true] {
            let (rootA, inspectionA) = try package(), (rootB, inspectionB) = try package()
            defer { try? FileManager.default.removeItem(at: rootA); try? FileManager.default.removeItem(at: rootB) }
            let owner = try ManagedModelMemoryOwner(recommendedWorkingSetBytes: nil)
            let threadSystemPrompt = "Exact frozen system"
            let probe = Build293ComparisonProbe()
            probe.holdIndex = 0
            let engine = LLMEngine(packageProbe: { url in url == rootA ? inspectionA : inspectionB }, modelLoader: { inspection in
                await MainActor.run {
                    let engine = probe.engine!
                    probe.loadReleaseProof.append(engine.loadedModel == nil && probe.held == nil)
                    probe.loads.append(inspection.canonicalURL.path)
                    engine._installMLXFullHistoryTestingRuntime { system, messages, tools in
                        XCTAssertTrue(tools.isEmpty)
                        XCTAssertTrue(system.contains(threadSystemPrompt))
                        probe.inputs.append([.init(role: "system", content: system)] + messages.map { .init(role: $0.role.rawValue, content: $0.content) })
                        let index = probe.inputs.count - 1
                        return AsyncThrowingStream { continuation in
                            continuation.yield(.chunk("<think>Chosen thought</think>" + (index == 0 ? "A-private-answer" : "B answer")))
                            if probe.holdIndex == index { probe.held = continuation }
                            else { continuation.finish() }
                        }
                    }
                }
                return ._simulatedForTesting()
            }, managedMemoryBridge: try owner.bridge(for: .primary))
            probe.engine = engine
            let store = try ChatStore(unavailableReason: "Build293 sequential comparison fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.comparisonEnabledStorage = true; thread.systemPrompt = threadSystemPrompt
            thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
            thread.thinkingEnabled = true; thread.reasoningStrength = .high
            thread.samplingStyleChoiceStorage = "custom"; thread.temperature = 0.43; thread.topK = 23; thread.maxTokens = 1900
            let a = DiscoveredModel(inspection: inspectionA), b = sameModel ? a : DiscoveredModel(inspection: inspectionB)
            let pair = ComparisonConfiguration(left: try .init(model: a, use: .single), right: try .init(model: b, use: .single))
            thread.comparisonConfigurationData = try JSONEncoder().encode(pair)
            let historyUser = StoredMessage(role: "user", content: "Historical question")
            let historyAnswer = StoredMessage(role: "assistant", content: "Historical answer", timestamp: .now.addingTimeInterval(0.001))
            for message in [historyUser, historyAnswer] { thread.modelContext!.insert(message); message.thread = thread; thread.messages.append(message) }
            try thread.modelContext!.save()
            let runtime = RuntimeCoordinator(engine: engine), controller = ChatController(persistence: store.persistence)
            XCTAssertTrue(controller.sendComparison(prompt: "One exact shared question", pair: pair, models: [a, b], in: thread, runtime: runtime))
            for _ in 0..<500 where probe.held == nil { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertNotNil(probe.held)
            XCTAssertEqual(probe.loads.count, 1, "B must not load while A is producing")
            thread.thinkingEnabled = false; thread.temperature = 1.9; thread.maxTokens = 7
            thread.comparisonConfigurationData = try JSONEncoder().encode(ComparisonConfiguration())
            let held = probe.held; probe.held = nil; held?.finish()
            let handle = try XCTUnwrap(controller.activeHandle)
            _ = try await runtime.wait(for: handle)
            let record = try XCTUnwrap(thread.runRecords.first)
            let flow = try XCTUnwrap(record.comparisonState)
            XCTAssertEqual(record.status, .completed)
            XCTAssertTrue(flow.isValid)
            XCTAssertEqual(flow.pair, pair)
            XCTAssertEqual(flow.sides.map(\.status), [.completed, .completed])
            XCTAssertTrue(flow.sides.allSatisfy(\.released))
            XCTAssertEqual(probe.loads, [rootA.path, sameModel ? rootA.path : rootB.path])
            XCTAssertEqual(probe.loadReleaseProof, [true, true])
            XCTAssertEqual(probe.inputs.count, 2)
            XCTAssertEqual(probe.inputs.first, probe.inputs.last)
            XCTAssertEqual(flow.messages?.last?.content, "One exact shared question")
            XCTAssertFalse(flow.messages?.contains { $0.content.contains("A-private-answer") } == true)
            XCTAssertTrue(flow.sides.allSatisfy { $0.settings.thinking && $0.settings.strength == .high && $0.settings.generation.maxTokens == 1900 })
            XCTAssertTrue(thread.messages.filter(\.isTool).isEmpty)
            XCTAssertNil(record.runtimeState)
            XCTAssertEqual(ChatSidebarRowPolicy.latestMode(thread: thread, runtime: runtime), .comparison)
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
            XCTAssertEqual(owner.ledger.reservedBytes, 0)
            XCTAssertFalse(controller.isGenerating)
            XCTAssertEqual(runtime.runSupervisor.state, .idle)
            try await runtime.unload(); try store.shutdown()
        }
    }

    @MainActor
    func testBuild293ComparisonStopAtEachSideJoinsAndRetainsCompletedPrefix() async throws {
        for stopIndex in [0, 1] {
            let (root, inspection) = try package()
            defer { try? FileManager.default.removeItem(at: root) }
            let probe = Build293ComparisonProbe(); probe.holdIndex = stopIndex
            let engine = LLMEngine(packageProbe: { _ in inspection }, modelLoader: { _ in
                await MainActor.run {
                    probe.loads.append(root.path)
                    probe.engine!._installMLXFullHistoryTestingRuntime { _, _, _ in
                        let index = probe.inputs.count; probe.inputs.append([])
                        return AsyncThrowingStream { continuation in
                            continuation.yield(.chunk(index == stopIndex ? "<think>Unfinished thought" : "A completed answer"))
                            if index == stopIndex { probe.held = continuation } else { continuation.finish() }
                        }
                    }
                }
                return ._simulatedForTesting()
            })
            probe.engine = engine
            let store = try ChatStore(unavailableReason: "Build293 stopped comparison fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.comparisonEnabledStorage = true; thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
            let model = DiscoveredModel(inspection: inspection)
            let pair = ComparisonConfiguration(left: try .init(model: model, use: .single), right: try .init(model: model, use: .single))
            let runtime = RuntimeCoordinator(engine: engine), controller = ChatController(persistence: store.persistence)
            XCTAssertTrue(controller.sendComparison(prompt: "Shared stopped question", pair: pair, models: [model, model], in: thread, runtime: runtime))
            for _ in 0..<500 where probe.held == nil { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertNotNil(probe.held)
            let handle = try XCTUnwrap(controller.activeHandle)
            XCTAssertTrue(controller.stop(thread: thread, expectedRunID: handle.id, using: runtime))
            _ = try await runtime.wait(for: handle)
            let flow = try XCTUnwrap(thread.runRecords.first?.comparisonState)
            XCTAssertEqual(thread.runRecords.first?.status, .cancelled)
            XCTAssertEqual(flow.sides[stopIndex].status, .interrupted)
            if stopIndex == 0 { XCTAssertEqual(flow.sides[1].status, .waiting); XCTAssertEqual(probe.loads.count, 1) }
            else { XCTAssertEqual(flow.sides[0].status, .completed); XCTAssertEqual(flow.sides[0].answer, "A completed answer") }
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
            XCTAssertFalse(controller.isGenerating)
            XCTAssertEqual(runtime.runSupervisor.state, .idle)
            probe.held = nil
            try await runtime.unload(); try store.shutdown()
        }
    }

    @MainActor
    func testBuild293ComparisonAFailureStillReleasesBeforeBAndIncompleteIsNotCompleted() async throws {
        for failsA in [true, false] {
            let (root, inspection) = try package()
            defer { try? FileManager.default.removeItem(at: root) }
            let probe = Build293ComparisonProbe()
            let engine = LLMEngine(packageProbe: { _ in inspection }, modelLoader: { _ in
                await MainActor.run {
                    probe.loads.append(root.path)
                    probe.engine!._installMLXFullHistoryTestingRuntime { _, _, _ in
                        let index = probe.inputs.count; probe.inputs.append([])
                        return AsyncThrowingStream { continuation in
                            if index == 0 && failsA { continuation.finish(throwing: CocoaError(.fileReadCorruptFile)) }
                            else {
                                continuation.yield(.chunk(index == 0 ? "<think>Only thought with no answer" : "B succeeds"))
                                continuation.finish()
                            }
                        }
                    }
                }
                return ._simulatedForTesting()
            })
            probe.engine = engine
            let store = try ChatStore(unavailableReason: "Build293 failed comparison fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.comparisonEnabledStorage = true; thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
            let model = DiscoveredModel(inspection: inspection)
            let pair = ComparisonConfiguration(left: try .init(model: model, use: .single), right: try .init(model: model, use: .single))
            let runtime = RuntimeCoordinator(engine: engine), controller = ChatController(persistence: store.persistence)
            XCTAssertTrue(controller.sendComparison(prompt: "Shared failure question", pair: pair, models: [model, model], in: thread, runtime: runtime))
            let handle = try XCTUnwrap(controller.activeHandle); _ = try await runtime.wait(for: handle)
            let record = try XCTUnwrap(thread.runRecords.first), flow = try XCTUnwrap(record.comparisonState)
            XCTAssertEqual(probe.loads.count, 2)
            XCTAssertEqual(flow.sides.map(\.status), [failsA ? .failed : .incomplete, .completed])
            XCTAssertNotNil(flow.sides[0].error); XCTAssertNil(flow.fatalError)
            XCTAssertEqual(flow.sides[1].answer, "B succeeds")
            XCTAssertNotEqual(record.status, .completed)
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
            try await runtime.unload(); try store.shutdown()
        }
    }
}

extension ManagedModelEngineBoundaryTests {
    @MainActor func testBuild293ComparisonImmediateStopAndFinalSaveFailureNeverPublishCompleted() async throws {
        for immediateStop in [true, false] {
            let (root, inspection) = try package()
            defer { try? FileManager.default.removeItem(at: root) }
            let probe = Build293ComparisonProbe()
            let engine = LLMEngine(packageProbe: { _ in inspection }, modelLoader: { _ in
                await MainActor.run {
                    probe.loads.append(root.path)
                    probe.engine!._installMLXFullHistoryTestingRuntime { _, _, _ in
                        AsyncThrowingStream { continuation in continuation.yield(.chunk("Complete answer")); continuation.finish() }
                    }
                }
                return ._simulatedForTesting()
            })
            probe.engine = engine
            let store = try ChatStore(unavailableReason: "Build293 final save fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.comparisonEnabledStorage = true; thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
            let model = DiscoveredModel(inspection: inspection)
            let pair = ComparisonConfiguration(left: try .init(model: model, use: .single), right: try .init(model: model, use: .single))
            let runtime = RuntimeCoordinator(engine: engine), controller = ChatController(persistence: store.persistence)
            if !immediateStop { store.persistence.simulateSaveFailure(operation: "finish comparison") }
            XCTAssertTrue(controller.sendComparison(prompt: "Shared persistence question", pair: pair, models: [model, model], in: thread, runtime: runtime))
            let handle = try XCTUnwrap(controller.activeHandle)
            if immediateStop { XCTAssertTrue(controller.stop(thread: thread, expectedRunID: handle.id, using: runtime)) }
            _ = try await runtime.wait(for: handle)
            let record = try XCTUnwrap(thread.runRecords.first)
            if immediateStop {
                XCTAssertEqual(record.status, .cancelled); XCTAssertTrue(probe.loads.isEmpty)
                XCTAssertEqual(record.comparisonState?.sides.map(\.status), [.waiting, .waiting])
            } else {
                XCTAssertEqual(record.status, .failed)
                XCTAssertNotNil(record.comparisonState?.fatalError); XCTAssertNotNil(controller.agentPersistenceWarning)
                XCTAssertEqual(probe.loads.count, 2)
            }
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
            XCTAssertEqual(runtime.runSupervisor.state, .idle)
            XCTAssertFalse(controller.isGenerating)
            try await runtime.unload(); try store.shutdown()
        }
    }
}

private actor Build293ComparisonLoadGate {
    private var continuation: CheckedContinuation<Void, Never>?
    private var opened = false
    func wait() async {
        if opened { return }
        await withCheckedContinuation { continuation = $0 }
    }
    func open() { opened = true; continuation?.resume(); continuation = nil }
}

extension ManagedModelEngineBoundaryTests {
    @MainActor func testBuild293ComparisonCancellationJoinsEachLoadingBoundaryBeforeIdle() async throws {
        for stopIndex in [0, 1] {
            let (root, inspection) = try package()
            defer { try? FileManager.default.removeItem(at: root) }
            let gate = Build293ComparisonLoadGate(), probe = Build293ComparisonProbe()
            let engine = LLMEngine(packageProbe: { _ in inspection }, modelLoader: { _ in
                let index = await MainActor.run { () -> Int in
                    let index = probe.loads.count; probe.loads.append(root.path)
                    return index
                }
                if index == stopIndex { await gate.wait() }
                await MainActor.run {
                    probe.engine!._installMLXFullHistoryTestingRuntime { _, _, _ in
                        AsyncThrowingStream { continuation in continuation.yield(.chunk("A finished before B loading")); continuation.finish() }
                    }
                }
                return ._simulatedForTesting()
            })
            probe.engine = engine
            let store = try ChatStore(unavailableReason: "Build293 load cancellation fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.comparisonEnabledStorage = true; thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
            let model = DiscoveredModel(inspection: inspection)
            let pair = ComparisonConfiguration(left: try .init(model: model, use: .single), right: try .init(model: model, use: .single))
            let runtime = RuntimeCoordinator(engine: engine), controller = ChatController(persistence: store.persistence)
            XCTAssertTrue(controller.sendComparison(prompt: "Stop while loading", pair: pair, models: [model, model], in: thread, runtime: runtime))
            for _ in 0..<500 where probe.loads.count <= stopIndex { try await Task.sleep(for: .milliseconds(10)) }
            XCTAssertEqual(probe.loads.count, stopIndex + 1)
            let handle = try XCTUnwrap(controller.activeHandle)
            XCTAssertTrue(controller.stop(thread: thread, expectedRunID: handle.id, using: runtime))
            for _ in 0..<20 { await Task.yield() }
            XCTAssertTrue(controller.isGenerating, "Uninterruptible load still owns the supervisor until joined")
            XCTAssertEqual(controller.activeHandle?.id, handle.id)
            await gate.open()
            _ = try await runtime.wait(for: handle)
            let flow = try XCTUnwrap(thread.runRecords.first?.comparisonState)
            XCTAssertEqual(flow.sides[stopIndex].status, .interrupted)
            XCTAssertEqual(thread.runRecords.first?.status, .cancelled)
            XCTAssertEqual(probe.loads.count, stopIndex + 1)
            if stopIndex == 0 { XCTAssertEqual(flow.sides[1].status, .waiting) }
            else { XCTAssertEqual(flow.sides[0].status, .completed) }
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
            XCTAssertFalse(controller.isGenerating); XCTAssertEqual(runtime.runSupervisor.state, .idle)
            try await runtime.unload(); try store.shutdown()
        }
    }
}


extension ManagedModelEngineBoundaryTests {
    @MainActor func testBuild293ComparisonFollowupsRestoreEachSidesOwnPersistedAssistantHistory() async throws {
        try await assertComparisonFollowupHistory(compacted: false)
    }

    @MainActor func testBuild293ComparisonFollowupsDoNotReuseCombinedSummaryAcrossPersistedCompactionBoundary() async throws {
        try await assertComparisonFollowupHistory(compacted: true)
    }

    @MainActor private func assertComparisonFollowupHistory(compacted: Bool) async throws {
        let (root, inspection) = try package()
        defer { try? FileManager.default.removeItem(at: root) }
        let storeRoot = TestFixtureDirectory.root.appendingPathComponent("ComparisonFollowups-\(UUID())")
        try FileManager.default.createDirectory(at: storeRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: storeRoot) }
        let probe = Build293ComparisonProbe()
        let engine = LLMEngine(packageProbe: { _ in inspection }, modelLoader: { _ in
            await MainActor.run {
                probe.engine!._installMLXFullHistoryTestingRuntime { system, messages, _ in
                    probe.systems.append(system)
                    let index = probe.inputs.count
                    probe.inputs.append(messages.map { .init(role: $0.role.rawValue, content: $0.content) })
                    return AsyncThrowingStream { continuation in
                        continuation.yield(.chunk(index == 0 ? "A's own first answer" : index == 1 ? "B's own first answer" : "Follow-up answer"))
                        continuation.finish()
                    }
                }
            }
            return ._simulatedForTesting()
        })
        probe.engine = engine
        let model = DiscoveredModel(inspection: inspection)
        let pair = ComparisonConfiguration(left: try .init(model: model, use: .single), right: try .init(model: model, use: .single))
        let runtime = RuntimeCoordinator(engine: engine)
        var threadID: UUID!
        do {
            let store = try ChatStore(localStoreURL: storeRoot.appendingPathComponent("chat.sqlite"))
            let thread = try store.createThread(mode: .local); threadID = thread.id
            thread.comparisonEnabledStorage = true
            thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
            thread.comparisonConfigurationData = try JSONEncoder().encode(pair)
            let controller = ChatController(persistence: store.persistence)
            XCTAssertTrue(controller.sendComparison(prompt: "First question", pair: pair, models: [model, model], in: thread, runtime: runtime))
            _ = try await runtime.wait(for: XCTUnwrap(controller.activeHandle))
            if compacted {
                thread.activeCompactionSummary = try XCTUnwrap(thread.runRecords.first?.comparisonState).transcript
                thread.compactedThroughTimestamp = .now
                try store.saveLocalChanges()
            }
            try store.shutdown()
        }
        do {
            let store = try ChatStore(localStoreURL: storeRoot.appendingPathComponent("chat.sqlite"))
            let thread = try XCTUnwrap(store.threads.first { $0.id == threadID })
            let controller = ChatController(persistence: store.persistence)
            XCTAssertTrue(controller.sendComparison(prompt: "Follow-up question", pair: pair, models: [model, model], in: thread, runtime: runtime))
            _ = try await runtime.wait(for: XCTUnwrap(controller.activeHandle))
            XCTAssertEqual(probe.inputs.count, 4)
            for side in 0..<2 {
                XCTAssertEqual(probe.inputs[2 + side], [
                    .init(role: "user", content: "First question"),
                    .init(role: "assistant", content: side == 0 ? "A's own first answer" : "B's own first answer"),
                    .init(role: "user", content: "Follow-up question")
                ])
                XCTAssertFalse(probe.inputs[2 + side].contains { $0.content.contains("### A") || $0.content.contains("[completed]") })
                XCTAssertFalse(probe.systems[2 + side].contains("A's own first answer"))
                XCTAssertFalse(probe.systems[2 + side].contains("B's own first answer"))
                XCTAssertFalse(probe.systems[2 + side].contains("### A"))
            }
            try store.shutdown()
        }
        await engine.unload()
        XCTAssertTrue(engine.isModelLifecycleFullyReleased)
    }
}


extension ManagedModelEngineBoundaryTests {
    @MainActor func testBuild293ComparisonStopThisAnswerJoinsAndContinuesNextSide() async throws {
        for stopIndex in [0, 1] {
            let (root, inspection) = try package(contextWindow: 8192)
            defer { try? FileManager.default.removeItem(at: root) }
            let probe = Build293ComparisonProbe()
            let engine = LLMEngine(packageProbe: { _ in inspection }, modelLoader: { _ in
                await MainActor.run {
                    probe.loads.append(root.path)
                    probe.engine!._installMLXFullHistoryTestingRuntime { _, messages, _ in
                        let index = probe.inputs.count
                        probe.inputs.append(messages.map { .init(role: $0.role.rawValue, content: $0.content) })
                        return AsyncThrowingStream { continuation in
                            continuation.yield(.chunk(index == stopIndex ? "<think>Stop this thought" : "Completed side answer"))
                            if index == stopIndex { probe.held = continuation }
                            else {
                                continuation.yield(.info(GenerateCompletionInfo(promptTokenCount: 81, generationTokenCount: 20,
                                    promptTime: 0.25, generationTime: 2)))
                                continuation.finish()
                            }
                        }
                    }
                }
                return ._simulatedForTesting()
            })
            probe.engine = engine
            let store = try ChatStore(unavailableReason: "Build293 individual side Stop fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.comparisonEnabledStorage = true; thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
            let model = DiscoveredModel(inspection: inspection)
            let pair = ComparisonConfiguration(left: try .init(model: model, use: .single), right: try .init(model: model, use: .single))
            let runtime = RuntimeCoordinator(engine: engine), controller = ChatController(persistence: store.persistence)
            XCTAssertTrue(controller.sendComparison(prompt: "Stop one answer only", pair: pair, models: [model, model], in: thread, runtime: runtime))
            for _ in 0..<500 where probe.held == nil { try await Task.sleep(for: .milliseconds(10)) }
            let handle = try XCTUnwrap(controller.activeHandle), record = try XCTUnwrap(thread.runRecords.first)
            let live = try XCTUnwrap(ComparisonRuntimePresentation.latest(thread: thread))
            XCTAssertEqual(live.id, stopIndex)
            XCTAssertGreaterThan(ComparisonRuntimePresentation.contextUsed(live), 0, "Preflight publishes measured context during reasoning")
            XCTAssertEqual(live.contextLimit, 8192)
            XCTAssertFalse(controller.stopComparisonSide(thread: thread, recordID: record.id, side: 1 - stopIndex, expectedRunID: handle.id, using: runtime))
            XCTAssertFalse(controller.stopComparisonSide(thread: thread, recordID: UUID(), side: stopIndex, expectedRunID: handle.id, using: runtime))
            XCTAssertTrue(controller.stopComparisonSide(thread: thread, recordID: record.id, side: stopIndex, expectedRunID: handle.id, using: runtime))
            XCTAssertFalse(controller.stopComparisonSide(thread: thread, recordID: record.id, side: stopIndex, expectedRunID: handle.id, using: runtime))
            _ = try await runtime.wait(for: handle)
            let flow = try XCTUnwrap(record.comparisonState)
            XCTAssertEqual(probe.loads.count, 2)
            XCTAssertEqual(record.status, .incomplete)
            XCTAssertEqual(flow.sides[stopIndex].status, .interrupted)
            XCTAssertEqual(flow.sides[1 - stopIndex].status, .completed)
            XCTAssertTrue(flow.sides.allSatisfy(\.released))
            XCTAssertTrue(engine.isModelLifecycleFullyReleased)
            XCTAssertNil(controller.activeComparisonSide)
            XCTAssertFalse(controller.isGenerating)
            let last = try XCTUnwrap(ComparisonRuntimePresentation.latest(thread: thread))
            XCTAssertEqual(last.id, 1, "Metrics belong to the most recently run side after unload")
            if stopIndex == 0 {
                XCTAssertEqual(ComparisonRuntimePresentation.contextUsed(last), 101)
                XCTAssertEqual(ComparisonRuntimePresentation.speed(last), 10)
            }
            probe.held = nil
            await engine.unload(); try store.shutdown()
        }
    }

    @MainActor func testBuild293ComparisonStopThisAnswerDuringLoadJoinsBeforeNextModel() async throws {
        let (root, inspection) = try package()
        defer { try? FileManager.default.removeItem(at: root) }
        let gate = Build293ComparisonLoadGate(), probe = Build293ComparisonProbe()
        let engine = LLMEngine(packageProbe: { _ in inspection }, modelLoader: { _ in
            let index = await MainActor.run { let index = probe.loads.count; probe.loads.append(root.path); return index }
            if index == 0 { await gate.wait() }
            await MainActor.run {
                probe.engine!._installMLXFullHistoryTestingRuntime { _, _, _ in
                    AsyncThrowingStream { $0.yield(.chunk("B completed after A stopped loading")); $0.finish() }
                }
            }
            return ._simulatedForTesting()
        })
        probe.engine = engine
        let store = try ChatStore(unavailableReason: "Build293 individual loading Stop fixture")
        let thread = try store.createThread(mode: .temporary)
        thread.comparisonEnabledStorage = true; thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
        let model = DiscoveredModel(inspection: inspection)
        let pair = ComparisonConfiguration(left: try .init(model: model, use: .single), right: try .init(model: model, use: .single))
        let runtime = RuntimeCoordinator(engine: engine), controller = ChatController(persistence: store.persistence)
        XCTAssertTrue(controller.sendComparison(prompt: "Stop the loading side", pair: pair, models: [model, model], in: thread, runtime: runtime))
        for _ in 0..<500 where probe.loads.isEmpty { try await Task.sleep(for: .milliseconds(10)) }
        let handle = try XCTUnwrap(controller.activeHandle), record = try XCTUnwrap(thread.runRecords.first)
        XCTAssertTrue(controller.stopComparisonSide(thread: thread, recordID: record.id, side: 0, expectedRunID: handle.id, using: runtime))
        for _ in 0..<20 { await Task.yield() }
        XCTAssertTrue(controller.isGenerating)
        XCTAssertEqual(probe.loads.count, 1, "B cannot begin before the stopped A loader joins")
        await gate.open()
        _ = try await runtime.wait(for: handle)
        XCTAssertEqual(record.comparisonState?.sides.map(\.status), [.interrupted, .completed])
        XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        await engine.unload(); try store.shutdown()
    }

    @MainActor func testBuild293ComparisonRuntimeMetricsRoundTripAndLoadingKeepsLastRunSide() throws {
        let (root, inspection) = try package(contextWindow: 8192)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ChatStore(unavailableReason: "Build293 persisted comparison metrics fixture")
        let thread = try store.createThread(mode: .temporary)
        let model = DiscoveredModel(inspection: inspection)
        let pair = ComparisonConfiguration(left: try .init(model: model, use: .single), right: try .init(model: model, use: .single))
        let record = AgentRunRecord(kind: "comparison", goal: "Metrics receipt", status: .running, thread: thread)
        thread.modelContext!.insert(record); thread.runRecords.append(record)
        var flow = ComparisonFlowState(pair: pair, question: record.goal, models: [model, model],
            settings: [TextAnswerSettings(ChatRunSettings(thread: thread, model: model)), TextAnswerSettings(ChatRunSettings(thread: thread, model: model))])
        flow.sides[0].status = .completed; flow.sides[0].released = true; flow.sides[0].raw = "A retained answer"
        flow.sides[0].contextLimit = 8192; flow.sides[0].metrics = .init(promptTokens: 100, generatedTokens: 40, decodeSeconds: 2)
        flow.sides[1].status = .loading
        record.comparisonState = try JSONDecoder().decode(ComparisonFlowState.self, from: JSONEncoder().encode(flow))
        let a = try XCTUnwrap(ComparisonRuntimePresentation.latest(thread: thread))
        XCTAssertEqual(a.id, 0); XCTAssertEqual(a.contextLimit, 8192)
        XCTAssertEqual(ComparisonRuntimePresentation.contextUsed(a), 140); XCTAssertEqual(ComparisonRuntimePresentation.speed(a), 20)
        flow.sides[1].status = .failed; flow.sides[1].error = "Synthetic loader failure before B ran"
        record.comparisonState = flow
        XCTAssertEqual(ComparisonRuntimePresentation.latest(thread: thread)?.id, 0, "A failed load is not the last model that ran")
        flow.sides[1].error = nil
        flow.sides[1].status = .running; flow.sides[1].contextLimit = 4096
        flow.sides[1].metrics = .init(promptTokens: 200, generatedTokens: 10, decodeSeconds: 1)
        record.comparisonState = flow
        let b = try XCTUnwrap(ComparisonRuntimePresentation.latest(thread: thread))
        XCTAssertEqual(b.id, 1); XCTAssertEqual(b.contextLimit, 4096)
        XCTAssertEqual(ComparisonRuntimePresentation.contextUsed(b), 210); XCTAssertEqual(ComparisonRuntimePresentation.speed(b), 10)
        let engine = LLMEngine()
        engine.beginContextInspection(runID: record.id, threadID: thread.runtimeDescriptor.identity.threadID)
        let pass = try XCTUnwrap(engine.beginInspectionPass(backend: "MLX"))
        pass.recorder.update(pass.id) { $0.promptTokens = 205; $0.generationTokens = 18; $0.decodeSeconds = 1.5 }
        let liveB = try XCTUnwrap(ComparisonRuntimePresentation.latest(thread: thread, engine: engine))
        XCTAssertEqual(ComparisonRuntimePresentation.contextUsed(liveB), 223)
        XCTAssertEqual(ComparisonRuntimePresentation.speed(liveB), 12)
        engine.beginContextInspection(runID: UUID(), threadID: thread.runtimeDescriptor.identity.threadID)
        let unrelated = try XCTUnwrap(engine.beginInspectionPass(backend: "MLX"))
        unrelated.recorder.update(unrelated.id) { $0.promptTokens = 999; $0.generationTokens = 999; $0.decodeSeconds = 1 }
        XCTAssertEqual(ComparisonRuntimePresentation.contextUsed(try XCTUnwrap(ComparisonRuntimePresentation.latest(thread: thread, engine: engine))), 210,
            "A recorder from another run cannot replace this side's persisted metrics")
        engine.cancelContextDiagnostics()
        try store.shutdown()
    }
}

@MainActor private final class ManagedReservationSamples { var values: [UInt64] = [] }

private actor ManagedFailingLoaderGate {
    private(set) var entered = 0
    private var waiter: CheckedContinuation<Void, Never>?
    private var opened = false
    func enter() { entered += 1 }
    func wait() async {
        if opened { return }
        await withCheckedContinuation { waiter = $0 }
    }
    func open() { opened = true; waiter?.resume(); waiter = nil }
}

/// Z1 follow-up: a managed (comparison) load that fails or is cancelled must
/// not keep its memory reservation. The loader is injected and throws; no
/// model is read or loaded.
extension ManagedModelEngineBoundaryTests {
    private func managedGranitePackage(_ name: String) throws -> (URL, ModelPackageInspection) {
        let root = TestFixtureDirectory.root.appendingPathComponent("ManagedFail-\(name)-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let configuration: [String: Any] = ["model_type": "granite", "architectures": ["GraniteForCausalLM"],
            "num_hidden_layers": 40, "hidden_size": 4_096, "intermediate_size": 12_800,
            "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 100_352,
            "max_position_embeddings": 131_072, "dtype": "bfloat16", "torch_dtype": "bfloat16",
            "quantization": ["bits": 4, "group_size": 64, "mode": "affine"],
            "quantization_config": ["bits": 4, "group_size": 64, "mode": "affine"]]
        try JSONSerialization.data(withJSONObject: configuration).write(to: root.appendingPathComponent("config.json"))
        try Data([0, 1, 2, 3]).write(to: root.appendingPathComponent("model.safetensors"))
        let resolved = root.standardizedFileURL.resolvingSymlinksInPath()
        return (resolved, .init(canonicalURL: resolved, format: .mlxSafetensors, architecture: "granite", kind: .llm,
            capabilities: .init(), weightLayout: .single("model.safetensors"), sizeBytes: 1_000_000_000,
            incompatibilities: [], preOpensThinking: false, directEntryCount: 2, isModelPackage: true))
    }

    @MainActor func testZ1FailedAndCancelledManagedLoadsReleaseTheirReservation() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let (leftRoot, left) = try managedGranitePackage("left")
            let (rightRoot, right) = try managedGranitePackage("right")
            defer { for url in [leftRoot, rightRoot] { try? FileManager.default.removeItem(at: url) } }
            // The shared wired-memory ticket is real: the owner must use this
            // Mac's own working-set limit, which Metal enforces.
            let owner = try ManagedModelMemoryOwner(usedPhysicalBytes: { 0 })
            let leftModel = DiscoveredModel(inspection: left), rightModel = DiscoveredModel(inspection: right)
            try owner.enterComparisonMode(models: [.primary: leftModel, .secondary: rightModel])
            let gate = ManagedFailingLoaderGate()
            let samples = ManagedReservationSamples()
            @MainActor func failingEngine(_ slot: ModelRuntimeAdmissionLedger.Slot, inspection: ModelPackageInspection,
                               waits: Bool = false) throws -> LLMEngine {
                LLMEngine(packageProbe: { _ in inspection }, modelLoader: { _ in
                    await gate.enter()
                    await MainActor.run { samples.values.append(owner.ledger.reservedBytes) }
                    if waits { await gate.wait() }
                    throw CocoaError(.fileReadCorruptFile)
                }, managedMemoryBridge: try owner.bridge(for: slot))
            }
            XCTAssertNotNil(LLMEngine._modelContinuityFingerprintForTesting(inspection: left))

            // 1. Failed load, then the same load again with no unload between.
            let primary = try failingEngine(.primary, inspection: left)
            let first = await primary.load(leftModel, from: leftRoot)
            XCTAssertFalse(first)
            var entered = await gate.entered
            XCTAssertEqual(entered, 1, "The first load reached the loader with a reservation")
            XCTAssertGreaterThan(samples.values.last ?? 0, 0, "The ledger held a reservation while loading")
            XCTAssertEqual(owner.ledger.reservedBytes, 0, "A failed load releases its reservation: \(primary.errorMessage ?? "")")
            XCTAssertTrue(primary.isModelLifecycleFullyReleased)
            let again = await primary.load(leftModel, from: leftRoot)
            XCTAssertFalse(again)
            entered = await gate.entered
            XCTAssertEqual(entered, 2, "A retry without unload reaches the loader, not staleLease: \(primary.errorMessage ?? "")")
            XCTAssertEqual(owner.ledger.reservedBytes, 0)

            // 2. The other engine loads after the failed one: nothing is reserved for the dead load.
            let secondary = try failingEngine(.secondary, inspection: right, waits: true)
            let cancelled = Task { @MainActor in await secondary.load(rightModel, from: rightRoot) }
            for _ in 0..<500 {
                if await gate.entered >= 3 { break }
                try await Task.sleep(for: .milliseconds(10))
            }
            entered = await gate.entered
            XCTAssertEqual(entered, 3, "The other engine's load reached its loader")
            XCTAssertEqual(samples.values.last, samples.values.first,
                "Only the loading engine holds a reservation; the failed one holds none")

            // 3. A cancelled managed load releases its reservation as well.
            cancelled.cancel()
            await gate.open()
            let cancelledResult = await cancelled.value
            XCTAssertFalse(cancelledResult)
            XCTAssertEqual(owner.ledger.reservedBytes, 0, "A cancelled load releases its reservation")
            XCTAssertTrue(secondary.isModelLifecycleFullyReleased)
            XCTAssertFalse(owner.hasReservations)
            print("Z1 managed lease: reserved during loads \(samples.values), after \(owner.ledger.reservedBytes)")
            await primary.unload(); await secondary.unload()
            try owner.leaveComparisonMode()
        }
    }
}
