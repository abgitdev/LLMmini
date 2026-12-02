import AppKit
import Foundation
import Observation
import SwiftData
import SwiftUI
import XCTest
@testable import LLMini

/// Local draft. These use RAM-only stores and metadata, no native model load.
final class ChatModelRoutingTests: XCTestCase {
    @MainActor
    func testModelSelectionKeepsPickerPresentationButInvalidatesOperationStamp() throws {
        let (_, thread) = try fixture()
        let lane = UUID()
        let before = ChatModelRouteStamp(chat: thread.runtimeDescriptor.identity, laneID: lane,
            choiceRevision: UUID(), modelIdentifier: "first", libraryRevision: 1)
        let selected = ChatModelRouteStamp(chat: before.chat, laneID: lane,
            choiceRevision: UUID(), modelIdentifier: "ornith", libraryRevision: 2)
        XCTAssertNotEqual(before, selected, "Existing work must still validate the exact model choice")
        XCTAssertEqual(RoutedConversationPane.PresentationIdentity(before),
                       RoutedConversationPane.PresentationIdentity(selected),
                       "Selecting a row must not destroy the open model picker")
        let otherLane = ChatModelRouteStamp(chat: before.chat, laneID: UUID(),
            choiceRevision: selected.choiceRevision, modelIdentifier: selected.modelIdentifier, libraryRevision: 2)
        XCTAssertNotEqual(RoutedConversationPane.PresentationIdentity(selected),
                          RoutedConversationPane.PresentationIdentity(otherLane))
    }

    private struct MetadataCatalog: ModelCatalogScanning {
        let models: [DiscoveredModel]
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: models) }
    }
    private func model(_ name: String, format: ModelPackageFormat = .mlxSafetensors,
                       capabilities: ModelCapabilities = .init(),
                       incompatibilities: [ModelIncompatibilityReason] = []) -> DiscoveredModel {
        DiscoveredModel(name: name, inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/fixture/\(name)"), format: format,
            architecture: "fixture", kind: .llm, capabilities: capabilities,
            weightLayout: format == .mlxSafetensors ? .single("model.safetensors") : nil, sizeBytes: 1,
            incompatibilities: incompatibilities, preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true))
    }

    @MainActor
    private func fixture() throws -> (ChatStore, ChatThread) {
        let store = try ChatStore(unavailableReason: "Explicit item11 RAM-only test")
        let thread = try store.createThread(mode: .local)
        thread.modelContext?.autosaveEnabled = false
        return (store, thread)
    }

    @MainActor
    private func reopen(_ thread: ChatThread) throws -> ChatThread {
        let context = ModelContext(try XCTUnwrap(thread.modelContext).container)
        return try XCTUnwrap(context.fetch(FetchDescriptor<ChatThread>()).first(where: { $0.id == thread.id }))
    }

    @MainActor
    func testChoiceIsSavedBeforeRouteCommitAndReopensWithNoNativeIdentity() throws {
        let (store, thread) = try fixture()
        let choice = try ChatModelChoice(model: model("one"), use: .single)
        var commits = 0
        try store.saveModelChoice(choice, for: thread) {
            commits += 1
            XCTAssertEqual(try? ChatModelChoice.decode(reopen(thread).modelChoiceData), choice)
        }
        XCTAssertEqual(commits, 1)
        let saved = try XCTUnwrap(reopen(thread).modelChoiceData)
        let keys = Set(try XCTUnwrap(JSONSerialization.jsonObject(with: saved) as? [String: Any]).keys)
        XCTAssertEqual(keys, ["schemaVersion", "modelIdentifier", "format", "revision", "use"])
    }

    func testExternalFallbackChoiceRoundTripsWithoutSavingRuntimeBindingOrConsent() throws {
        var native = model("bonsai-choice")
        native.externalFallback = .init(layout: .init(root: URL(fileURLWithPath: "/fixture/engine")),
            description: .init(executable: "python", python: "3", mlx: "test", mlxLM: "test", architectures: []),
            packageFingerprint: "fixture", customCodeFile: "adapter.py")
        let nativeChoice = try ChatModelChoice(model: native, use: .single)
        XCTAssertNil(nativeChoice.prefersExternalEngine)
        let external = try native.selectingExternalFallback()
        let externalChoice = try ChatModelChoice(model: external, use: .single)
        let data = try JSONEncoder().encode(externalChoice)
        XCTAssertEqual(try ChatModelChoice.decode(data), externalChoice)
        XCTAssertEqual(externalChoice.prefersExternalEngine, true)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        XCTAssertEqual(Set(object.keys), ["schemaVersion", "modelIdentifier", "format", "revision", "use", "prefersExternalEngine"])
        XCTAssertThrowsError(try ChatModelChoice(model: external, use: .concurrentText))
        XCTAssertThrowsError(try ChatModelChoice(model: external, use: .retrievalText))
        var legacy = object
        legacy.removeValue(forKey: "prefersExternalEngine")
        let decoded = try XCTUnwrap(ChatModelChoice.decode(JSONSerialization.data(withJSONObject: legacy)))
        XCTAssertNil(decoded.prefersExternalEngine)
    }

    @MainActor
    func testFailedSaveRetainsChoiceContextAndUncommittedSiblingChangeWithoutPublishingRoute() throws {
        let (store, thread) = try fixture()
        let old = try ChatModelChoice(model: model("old"), use: .single)
        try store.saveModelChoice(old, for: thread, commit: {})
        let sibling = try store.createThread(mode: .local)
        sibling.systemPrompt = "Sibling pending change"
        thread.contextTokens = 99
        thread.maxTokens = 0
        let expected = thread.modelChoiceData
        store.persistence.simulateSaveFailure(operation: "save chat model choice")
        var published = false
        XCTAssertThrowsError(try store.saveModelChoice(
            ChatModelChoice(model: model("new"), use: .concurrentText), for: thread,
            commit: { published = true }))
        XCTAssertFalse(published)
        XCTAssertEqual(thread.modelChoiceData, expected)
        XCTAssertEqual(thread.contextTokens, 99)
        XCTAssertEqual(thread.maxTokens, 0)
        XCTAssertEqual(try reopen(thread).modelChoiceData, expected)
        XCTAssertEqual(try reopen(sibling).systemPrompt, "Sibling pending change")
    }

    @MainActor
    func testPreparationSaveFailureNeverChangesAnyChoiceFields() throws {
        let (store, thread) = try fixture()
        store.persistence.simulateSaveFailure(operation: "prepare chat model choice")
        var published = false
        XCTAssertThrowsError(try store.saveModelChoice(
            ChatModelChoice(model: model("new"), use: .single), for: thread,
            commit: { published = true }))
        XCTAssertNil(thread.modelChoiceData)
        XCTAssertFalse(published)
    }

    @MainActor
    func testExternalAgentChoicePreservesProjectDraftAndAtomicallyResetsElevatedAccess() throws {
        let (store, thread) = try fixture()
        thread.projectPath = TestFixtureDirectory.root.path
        thread.automaticLongTaskContinuation = true
        ProjectAccessPolicy.apply(.allowCommands, to: thread)
        let before = ChatSettingsSnapshot(thread)
        let draft = ComposerDraft()
        draft.text = "keep this request"
        let original = draft.snapshot
        let choice = try ChatModelChoice(model: model("external"), use: .single)
        store.persistence.simulateSaveFailure(operation: "save chat model choice")
        XCTAssertThrowsError(try store.saveModelChoice(choice, for: thread, resetAgentAccess: true,
            commit: { XCTFail("Failed save must not publish route") }))
        XCTAssertEqual(ChatSettingsSnapshot(thread), before)
        XCTAssertNil(thread.modelChoiceData)
        try store.saveModelChoice(choice, for: thread, resetAgentAccess: true, commit: {})
        XCTAssertTrue(thread.agentMode)
        XCTAssertEqual(thread.projectPath, TestFixtureDirectory.root.path)
        XCTAssertEqual(draft.snapshot, original)
        XCTAssertEqual(ProjectAccessPolicy.intent(for: thread), .askBeforeChanges)
        XCTAssertFalse(thread.automaticLongTaskContinuation)
        XCTAssertEqual(try ChatModelChoice.decode(reopen(thread).modelChoiceData), choice)
    }

    @MainActor
    func testExplicitComparisonPreservesChosenAnswerLimitWithChoice() throws {
        let (store, thread) = try fixture()
        thread.maxTokens = 0
        thread.contextTokens = 120
        let choice = try ChatModelChoice(model: model("one"), use: .concurrentText)
        try store.saveModelChoice(choice, for: thread, commit: {})
        let saved = try reopen(thread)
        XCTAssertEqual(saved.maxTokens, 0)
        XCTAssertEqual(saved.contextTokens, 0)
        XCTAssertEqual(try ChatModelChoice.decode(saved.modelChoiceData), choice)
        // Neither entering nor leaving comparison invents a role output cap.
        try store.saveModelChoice(ChatModelChoice(model: model("one"), use: .single), for: thread, commit: {})
        XCTAssertEqual(thread.maxTokens, 0)
        thread.maxTokens = 1900
        try store.saveModelChoice(choice, for: thread, commit: {})
        XCTAssertEqual(try reopen(thread).maxTokens, 1900)
    }

    @MainActor
    func testSameModelReselectionAndABAAlwaysMakePriorQueueStale() throws {
        let (store, thread) = try fixture()
        let a1 = try ChatModelChoice(model: model("A"), use: .single)
        try store.saveModelChoice(a1, for: thread, commit: {})
        let turn = QueuedTurn(prompt: "Original queued request", thread: thread)
        turn.modelChoiceRevision = a1.revision
        turn.modelIdentifier = a1.modelIdentifier
        let laneID = UUID()
        func stamp(_ selected: ChatModelChoice) -> ChatModelRouteStamp {
            .init(chat: thread.runtimeDescriptor.identity, laneID: laneID,
                choiceRevision: selected.revision, modelIdentifier: selected.modelIdentifier, libraryRevision: nil)
        }
        XCTAssertTrue(turn.matchesModelRoute(stamp(a1)))
        XCTAssertFalse(turn.needsModelChoiceReview)
        for selected in [try ChatModelChoice(model: model("A"), use: .single),
                         try ChatModelChoice(model: model("B"), use: .single),
                         try ChatModelChoice(model: model("A"), use: .single)] {
            try store.saveModelChoice(selected, for: thread, commit: {})
            XCTAssertFalse(turn.matchesModelRoute(stamp(selected)))
            XCTAssertTrue(turn.needsModelChoiceReview)
            XCTAssertNil(turn.admittedRunID)
        }
    }

    @MainActor
    func testDuplicateConversationUUIDInAnotherOwnerCannotChangeChoiceOrConsumeQueue() throws {
        let (owner, original) = try fixture()
        let (foreignStore, foreign) = try fixture()
        defer { withExtendedLifetime(foreignStore) {} }
        foreign.id = original.id
        XCTAssertNotEqual(original.runtimeDescriptor.identity, foreign.runtimeDescriptor.identity)
        var published = false
        XCTAssertThrowsError(try owner.saveModelChoice(
            ChatModelChoice(model: model("wrong"), use: .single), for: foreign, commit: { published = true }))
        XCTAssertFalse(published)
        XCTAssertNil(foreign.modelChoiceData)
        let turn = QueuedTurn(prompt: "Original", thread: original)
        XCTAssertFalse(turn.matchesModelRoute(.init(chat: foreign.runtimeDescriptor.identity,
            laneID: UUID(), choiceRevision: nil, modelIdentifier: nil, libraryRevision: 0)))
    }

    @MainActor
    func testLegacyNilQueueStillHasExactOwnerAndNoInventedExplicitModel() throws {
        let (store, thread) = try fixture()
        XCTAssertNil(try store.modelChoice(for: thread))
        let queued = QueuedTurn(prompt: "Legacy", thread: thread)
        let legacy = ChatModelRouteStamp(chat: thread.runtimeDescriptor.identity, laneID: UUID(),
            choiceRevision: nil, modelIdentifier: "/fixture/current-global", libraryRevision: 12)
        XCTAssertTrue(queued.matchesModelRoute(legacy))
        XCTAssertFalse(queued.needsModelChoiceReview)
        queued.modelIdentifier = "/fixture/forged-explicit"
        XCTAssertFalse(queued.matchesModelRoute(legacy))
    }

    @MainActor
    func testTemporaryChoiceStaysInItsOwnRAMGraph() throws {
        let (store, localFallback) = try fixture()
        let temporary = try store.createThread(mode: .temporary)
        let selected = try ChatModelChoice(model: model("temporary"), use: .single)
        try store.saveModelChoice(selected, for: temporary, commit: {})
        XCTAssertFalse(temporary.modelContext === localFallback.modelContext)
        XCTAssertNil(try reopen(localFallback).modelChoiceData)
        XCTAssertEqual(try ChatModelChoice.decode(reopen(temporary).modelChoiceData), selected)
    }

    func testMalformedOversizedRelativeAndUnknownFormatChoicesRefuse() throws {
        XCTAssertThrowsError(try ChatModelChoice.decode(Data(repeating: 32, count: 8193)))
        XCTAssertThrowsError(try ChatModelChoice.decode(Data("{}".utf8)))
        let valid = try JSONEncoder().encode(ChatModelChoice(model: model("one"), use: .single))
        for (key, invalid) in [("modelIdentifier", "relative"), ("modelIdentifier", "/fixture/../escaped"),
                               ("format", "unknown"), ("use", "invented")] {
            var object = try XCTUnwrap(JSONSerialization.jsonObject(with: valid) as? [String: Any])
            object[key] = invalid
            XCTAssertThrowsError(try ChatModelChoice.decode(JSONSerialization.data(withJSONObject: object)))
        }
    }

    func testUserPauseAndShutdownKeepOriginalModelEvenWithoutResidencyLease() {
        XCTAssertFalse(AgentRunStatus.pausedByUser.retainsLoadedModel)
        XCTAssertFalse(AgentRunStatus.interruptedByShutdown.retainsLoadedModel)
        for status in [AgentRunStatus.pausedByUser, .interruptedByShutdown, .pausedResumable, .queued] {
            XCTAssertTrue(ChatModelRoutingPolicy.preventsReassignment(status))
        }
        for status in [AgentRunStatus.completed, .cancelled, .failed] {
            XCTAssertFalse(ChatModelRoutingPolicy.preventsReassignment(status))
        }
    }

    @MainActor
    func testControllerRouteRefusalPrecedesPersistenceQueueClaimOrAttachmentAccess() throws {
        let (store, thread) = try fixture()
        let runtime = RuntimeCoordinator(engine: LLMEngine())
        let controller = ChatController(persistence: store.persistence)
        var denied = 0
        controller.modelRouting = .init(authorize: { _, _, _, _, _ in denied += 1; return false },
            prepareResume: { _, _, _ in false }, queueChoice: { _ in
                XCTFail("A refused entry cannot prepare a queue choice")
                return nil
            })
        let queued = QueuedTurn(prompt: "Preserved queued request", thread: thread)
        let session = try store.persistence.session(for: thread.modelContext, operation: "own queue fixture")
        try session.insert(queued)
        try session.save(operation: "own queue fixture")
        let messages = thread.messages.count
        let records = thread.runRecords.count
        XCTAssertFalse(controller.send(prompt: "No read", images: [], videos: [],
            docs: [URL(fileURLWithPath: "/not-an-authorized-fixture")], thread: thread, runtime: runtime,
            consumingQueuedTurn: queued))
        XCTAssertFalse(controller.enqueue(prompt: "No queue", images: [], videos: [], docs: [],
            scheduledFor: nil, disposition: .afterCurrentRun, thread: thread, runtime: runtime))
        XCTAssertEqual(denied, 2)
        XCTAssertNil(queued.admittedRunID)
        XCTAssertEqual(thread.messages.count, messages)
        XCTAssertEqual(thread.runRecords.count, records)
        XCTAssertFalse(controller.isGenerating)
        XCTAssertFalse(runtime.engine.isModelLoaded)
    }

    @MainActor
    func testActualTwoOwnerAssemblyAndQueueFiltersIgnoreGlobalPickerForExplicitChoices() async throws {
        let (store, first) = try fixture()
        let second = try store.createThread(mode: .temporary)
        let a = model("A"), b = model("B")
        // Seed already-saved selections; this does not claim native package admission.
        try store.saveModelChoice(ChatModelChoice(model: a, use: .concurrentText), for: first, commit: {})
        try store.saveModelChoice(ChatModelChoice(model: b, use: .concurrentText), for: second, commit: {})
        let root = TestFixtureDirectory.root.appendingPathComponent("Item11Routing-\(UUID())", isDirectory: true)
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        do {
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: MetadataCatalog(models: [a, b]))
            await library.scan()
            let routing = ChatModelRouting(owners: owners, store: store)
            routing.restoreRoutes()
            let firstStamp = try routing.route(for: first, library: library)
            let secondStamp = try routing.route(for: second, library: library)
            XCTAssertNotEqual(firstStamp.laneID, secondStamp.laneID)
            XCTAssertFalse(owners.primary.runtime.engine === owners.secondary.runtime.engine)
            XCTAssertFalse(owners.primary.controller === owners.secondary.controller)
            XCTAssertTrue(owners.primary.runtime.structuredMemory === owners.secondary.runtime.structuredMemory)
            for global in [a.id, b.id] {
                library.selectedModelID = global
                XCTAssertEqual(try routing.route(for: first, library: library), firstStamp)
                XCTAssertEqual(try routing.route(for: second, library: library), secondStamp)
                let firstSlot = try routing.lane(for: firstStamp).slot
                let secondSlot = try routing.lane(for: secondStamp).slot
                XCTAssertEqual(routing.queuedThreads(for: firstSlot, library: library).map(\.runtimeDescriptor.identity),
                    [first.runtimeDescriptor.identity])
                XCTAssertEqual(routing.queuedThreads(for: secondSlot, library: library).map(\.runtimeDescriptor.identity),
                    [second.runtimeDescriptor.identity])
            }
            XCTAssertFalse(owners.primary.runtime.engine.isModelLoaded)
            XCTAssertFalse(owners.secondary.runtime.engine.isModelLoaded)
            try await owners.shutdown()
        } catch {
            do { try await owners.shutdown() }
            catch { XCTFail("Owned runtime cleanup failed: \(error)") }
            throw error
        }
        // Keep owned support directories for the root runner after host join.
    }

    @MainActor
    func testOldEnvelopeCannotApproveThroughAnotherControllerOrResolveTwice() async throws {
        let (store, thread) = try fixture()
        let runtime = RuntimeCoordinator(engine: LLMEngine())
        let wrongController = ChatController(persistence: store.persistence)
        let handle = try runtime.runSupervisor.start(operation: { _ in })
        var responses: [Bool] = []
        let request = ApprovalRequest(runID: handle.id, title: "Owned request", detail: "No provider",
            responder: { responses.append($0) })
        let envelope = RoutedApproval(stamp: .init(chat: thread.runtimeDescriptor.identity, laneID: UUID(),
            choiceRevision: UUID(), modelIdentifier: "/fixture/one", libraryRevision: nil),
            request: request, controller: wrongController, runtime: runtime, isCurrent: { true })
        envelope.respond(approved: true, allowAll: true)
        envelope.respond(approved: true)
        XCTAssertEqual(responses, [false])
        XCTAssertFalse(envelope.canPause)
        XCTAssertFalse(wrongController.stop(thread: thread, expectedRunID: handle.id, using: runtime))
        XCTAssertEqual(runtime.runSupervisor.currentRunID, handle.id)
        _ = try await runtime.runSupervisor.wait(for: handle)
    }

    @MainActor
    private struct SchedulerFixture {
        let store: ChatStore
        let thread: ChatThread
        let model: DiscoveredModel
        let otherModel: DiscoveredModel
        let owners: DualModelRuntimeOwners
        let library: ModelLibrary
        let routing: ChatModelRouting
        var runtime: RuntimeCoordinator { owners.primary.runtime }
        var controller: ChatController { owners.primary.controller }
    }

    @MainActor
    private func withSchedulerFixture(
        otherFormat: ModelPackageFormat = .mlxSafetensors,
        additionalModels: [DiscoveredModel] = [],
        _ body: @MainActor (SchedulerFixture) async throws -> Void
    ) async throws {
        let (store, thread) = try fixture()
        let a = model("scheduler-A"), b = model("scheduler-B", format: otherFormat)
        let root = TestFixtureDirectory.root.appendingPathComponent("Item11Scheduler-\(UUID())")
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        do {
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false,
                scanner: MetadataCatalog(models: [a, b] + additionalModels), externalEngineLayout: nil)
            await library.scan()
            library.selectedModelID = a.id
            let routing = ChatModelRouting(owners: owners, store: store)
            routing.installControllerAdmission(library: library)
            try await body(.init(store: store, thread: thread, model: a, otherModel: b,
                owners: owners, library: library, routing: routing))
            try await owners.shutdown()
        } catch {
            do { try await owners.shutdown() }
            catch { XCTFail("Scheduler fixture did not join: \(error)") }
            throw error
        }
        // Root may remove owned support directories only after the XCTest host joins.
    }

    @MainActor
    func testExternalFallbackIsPerChatAndRequiresConsentAndTheMatchingLoadedRuntime() async throws {
        var native = model("bonsai-runtime-choice")
        native.externalFallback = .init(layout: .init(root: URL(fileURLWithPath: "/fixture/engine")),
            description: .init(executable: "python", python: "3", mlx: "test", mlxLM: "test", architectures: []),
            packageFingerprint: "fixture", customCodeFile: "adapter.py")
        try await withSchedulerFixture(additionalModels: [native]) { f in
            try f.routing.select(native, use: .single, for: f.thread)
            let original = try f.routing.route(for: f.thread, library: f.library)
            let unconfirmed = try native.selectingExternalFallback()
            XCTAssertThrowsError(try f.routing.select(unconfirmed, use: .single, for: f.thread))
            let external = try f.library.confirmExternalCode(for: unconfirmed)
            try f.routing.select(external, use: .single, for: f.thread, switchToChat: true)
            XCTAssertThrowsError(try f.routing.validate(original, thread: f.thread, library: f.library))
            XCTAssertNotNil(try f.routing.model(for: f.thread, library: f.library)?.externalEngine)
            XCTAssertNil(f.library.models.first(where: { $0.id == native.id })?.externalEngine)

            let restoredLibrary = ModelLibrary(rootPaths: [], persistRootPaths: false,
                scanner: MetadataCatalog(models: [native]), externalEngineLayout: nil)
            await restoredLibrary.scan()
            let restored = try XCTUnwrap(f.routing.model(for: f.thread, library: restoredLibrary))
            XCTAssertNotNil(restored.externalEngine,
                "The saved fallback must be visible so its code consent can be renewed")
            XCTAssertFalse(restored.canLoadInChat, "Restoring a choice cannot restore code consent")

            let other = try f.store.createThread(mode: .temporary)
            try f.routing.select(native, use: .single, for: other)
            XCTAssertNil(try f.routing.model(for: other, library: f.library)?.externalEngine)
            f.runtime.engine._installLoadedMetadataForTesting(native,
                tokensPerSecond: 0, simulatesLoadedContainer: true)
            let externalRoute = try f.routing.route(for: f.thread, library: f.library)
            XCTAssertThrowsError(try f.routing.validateLoaded(externalRoute,
                thread: f.thread, library: f.library))
            f.runtime.engine._installLoadedMetadataForTesting(external,
                tokensPerSecond: 0, simulatesLoadedContainer: true)
            XCTAssertNoThrow(try f.routing.validateLoaded(externalRoute,
                thread: f.thread, library: f.library))
            XCTAssertNil(ChatModelReadiness.loadedModel(for: other, runtime: f.runtime,
                library: f.library, routing: f.routing))
        }
    }

    @MainActor
    func testUnavailablePickerSelectionPreservesSavedRouteLoadedStateAndQueuedBinding() async throws {
        let unavailable = model("unsupported-picker-entry",
            incompatibilities: [.unsupportedArchitecture("unsupported_fixture")])
        try await withSchedulerFixture(additionalModels: [unavailable]) { f in
            try f.routing.select(f.model, use: .single, for: f.thread)
            let originalChoice = try XCTUnwrap(f.routing.choice(for: f.thread))
            let originalRoute = try f.routing.route(for: f.thread, library: f.library)
            let originalRoutingRevision = f.routing.revision
            let originalLibraryRevision = f.library.selectionRevision
            let queued = QueuedTurn(prompt: "Keep this request on its selected model", thread: f.thread)
            queued.modelIdentifier = originalChoice.modelIdentifier
            queued.modelChoiceRevision = originalChoice.revision
            let session = try f.store.persistence.session(for: f.thread.modelContext,
                operation: "seed rejected picker selection")
            try session.insert(queued)
            try session.save(operation: "seed rejected picker selection")
            let savedChoice = f.thread.modelChoiceData

            let engine = f.runtime.engine
            engine._installLoadedMetadataForTesting(f.model,
                tokensPerSecond: 7, simulatesLoadedContainer: true)
            engine.noteFolderSignature("retained folder", for: f.thread.runtimeDescriptor)
            engine.noteMemorySignature("retained memory", for: f.thread.runtimeDescriptor)
            engine._installQwenContinuationForTesting()
            let originalSession = engine._sessionIsolationSnapshotForTesting
            let originalContinuity = engine.loadedModelContinuityFingerprint
            XCTAssertEqual(originalSession.contextSignatureCount, 2)
            XCTAssertTrue(originalSession.hasQwenContinuation)
            XCTAssertFalse(unavailable.isLoadable)
            XCTAssertTrue(f.library.models.contains(unavailable))

            XCTAssertThrowsError(try f.routing.select(unavailable, use: .single,
                for: f.thread, preparingQueuedTurn: queued)) { error in
                XCTAssertEqual(error as? ChatModelRoutingError, .unavailableModel)
            }

            XCTAssertEqual(f.thread.modelChoiceData, savedChoice)
            let reopened = try reopen(f.thread)
            XCTAssertEqual(reopened.modelChoiceData, savedChoice)
            XCTAssertEqual(try f.routing.route(for: f.thread, library: f.library), originalRoute)
            XCTAssertEqual(f.routing.revision, originalRoutingRevision)
            XCTAssertEqual(f.library.selectedModelID, f.model.id)
            XCTAssertEqual(f.library.selectionRevision, originalLibraryRevision)
            XCTAssertEqual(engine.loadedModel, f.model)
            XCTAssertTrue(engine.isModelLoaded)
            XCTAssertEqual(engine.lastTokensPerSecond, 7)
            XCTAssertEqual(engine.loadedModelContinuityFingerprint, originalContinuity)
            XCTAssertEqual(engine._sessionIsolationSnapshotForTesting, originalSession)
            XCTAssertEqual(queued.modelIdentifier, originalChoice.modelIdentifier)
            XCTAssertEqual(queued.modelChoiceRevision, originalChoice.revision)
            XCTAssertNil(queued.admittedRunID)
            XCTAssertTrue(queued.matchesModelRoute(originalRoute))
            XCTAssertFalse(queued.needsModelChoiceReview)
            let savedQueue = try XCTUnwrap(reopened.queuedTurns.first { $0.id == queued.id })
            XCTAssertEqual(savedQueue.modelIdentifier, originalChoice.modelIdentifier)
            XCTAssertEqual(savedQueue.modelChoiceRevision, originalChoice.revision)
            XCTAssertNil(savedQueue.admittedRunID)
            XCTAssertNoThrow(try f.routing.validateLoading(originalRoute,
                thread: f.thread, library: f.library))
        }
    }

    @MainActor
    func testCompatibleMLXAndGGUFSelectionRemainsAvailableAfterPickerRefusal() async throws {
        let unavailable = model("unsupported-picker-entry",
            incompatibilities: [.unsupportedArchitecture("unsupported_fixture")])
        for format in [ModelPackageFormat.mlxSafetensors, .gguf] {
            try await withSchedulerFixture(otherFormat: format, additionalModels: [unavailable]) { f in
                try f.routing.select(f.model, use: .single, for: f.thread)
                let originalRoute = try f.routing.route(for: f.thread, library: f.library)
                XCTAssertThrowsError(try f.routing.select(unavailable, use: .single, for: f.thread))

                try f.routing.select(f.otherModel, use: .single, for: f.thread)
                let selected = try XCTUnwrap(f.routing.choice(for: f.thread))
                let nextRoute = try f.routing.route(for: f.thread, library: f.library)
                XCTAssertEqual(selected.format, format)
                XCTAssertEqual(selected.modelIdentifier, f.otherModel.id)
                XCTAssertEqual(try ChatModelChoice.decode(reopen(f.thread).modelChoiceData), selected)
                XCTAssertNotEqual(nextRoute.choiceRevision, originalRoute.choiceRevision)
                XCTAssertEqual(try f.routing.model(for: f.thread, library: f.library), f.otherModel)
                XCTAssertNoThrow(try f.routing.validateLoading(nextRoute,
                    thread: f.thread, library: f.library))
                XCTAssertThrowsError(try f.routing.validateLoading(originalRoute,
                    thread: f.thread, library: f.library)) { error in
                    XCTAssertEqual(error as? ChatModelRoutingError, .staleRoute)
                }
                XCTAssertFalse(f.runtime.engine.isModelLoaded,
                    "Selection and route admission must not start a native load")
            }
        }
    }

    @MainActor
    func testReadinessUsesRoutedNativeMetadataDespiteAnotherGlobalSelection() async throws {
        try await withSchedulerFixture { f in
            try f.store.saveModelChoice(ChatModelChoice(model: f.model, use: .single),
                for: f.thread, commit: {})
            f.routing.restoreRoutes()
            f.library.selectedModelID = f.otherModel.id
            let loaded = model(f.model.name, capabilities: .init(
                thinkingControl: .declared, reasoningEffortControl: .declared,
                reasoningStrengths: [.none, .low, .medium, .xhigh]))
            f.runtime.engine._installLoadedMetadataForTesting(loaded,
                tokensPerSecond: 0, simulatesLoadedContainer: true)

            let ready = try XCTUnwrap(ChatModelReadiness.loadedModel(
                for: f.thread, runtime: f.runtime, library: f.library, routing: f.routing))
            XCTAssertEqual(ready.id, f.model.id)
            XCTAssertEqual(ready.capabilities, loaded.capabilities,
                "Reasoning controls must use the refreshed native metadata, not catalog metadata")
            XCTAssertNotEqual(ready.capabilities, f.model.capabilities)
            XCTAssertEqual(f.library.selectedModelID, f.otherModel.id)
        }
    }

    @MainActor
    func testReadinessRejectsWrongLanePackageFormatAndMetadataWithoutResidency() async throws {
        try await withSchedulerFixture { f in
            try f.store.saveModelChoice(ChatModelChoice(model: f.model, use: .single),
                for: f.thread, commit: {})
            f.routing.restoreRoutes()
            let wrongLane = f.owners.secondary.runtime
            wrongLane.engine._installLoadedMetadataForTesting(f.model,
                tokensPerSecond: 0, simulatesLoadedContainer: true)
            XCTAssertNil(ChatModelReadiness.loadedModel(for: f.thread,
                runtime: wrongLane, library: f.library, routing: f.routing))

            for loaded in [f.otherModel, model(f.model.name, format: .gguf)] {
                f.runtime.engine._installLoadedMetadataForTesting(loaded,
                    tokensPerSecond: 0, simulatesLoadedContainer: true)
                XCTAssertNil(ChatModelReadiness.loadedModel(for: f.thread,
                    runtime: f.runtime, library: f.library, routing: f.routing))
            }
            f.runtime.engine._installLoadedMetadataForTesting(f.model, tokensPerSecond: 0)
            XCTAssertNotNil(f.runtime.engine.loadedModel)
            XCTAssertFalse(f.runtime.engine.isModelLoaded)
            XCTAssertNil(ChatModelReadiness.loadedModel(for: f.thread,
                runtime: f.runtime, library: f.library, routing: f.routing))
        }
    }

    @MainActor
    func testReadinessNeverFallsBackFromUnavailableOrInvalidExplicitChoice() async throws {
        try await withSchedulerFixture { f in
            f.runtime.engine._installLoadedMetadataForTesting(f.model,
                tokensPerSecond: 0, simulatesLoadedContainer: true)
            try f.store.saveModelChoice(ChatModelChoice(model: model("missing"), use: .single),
                for: f.thread, commit: {})
            f.routing.restoreRoutes()
            XCTAssertNil(ChatModelReadiness.loadedModel(for: f.thread,
                runtime: f.runtime, library: f.library, routing: f.routing))
            try f.store.updateChatSettings(f.thread, operation: "seed invalid readiness choice") {
                $0.modelChoiceData = Data("invalid choice".utf8)
            }
            XCTAssertNil(ChatModelReadiness.loadedModel(for: f.thread,
                runtime: f.runtime, library: f.library, routing: f.routing))
            XCTAssertNil(ChatModelReadiness.loadedModel(for: f.thread,
                runtime: f.runtime, library: f.library, routing: nil))
        }
    }

    @MainActor
    func testLegacyReadinessRequiresAnExactCurrentGlobalSelection() async throws {
        try await withSchedulerFixture { f in
            f.runtime.engine._installLoadedMetadataForTesting(f.model,
                tokensPerSecond: 0, simulatesLoadedContainer: true)
            XCTAssertEqual(ChatModelReadiness.loadedModel(for: f.thread,
                runtime: f.runtime, library: f.library, routing: nil)?.id, f.model.id)
            f.library.selectedModelID = f.otherModel.id
            XCTAssertNil(ChatModelReadiness.loadedModel(for: f.thread,
                runtime: f.runtime, library: f.library, routing: nil))
            f.library.selectedModelID = nil
            XCTAssertNil(ChatModelReadiness.loadedModel(for: f.thread,
                runtime: f.runtime, library: f.library, routing: nil))
            f.library.selectedModelID = f.model.id
            try f.store.saveModelChoice(ChatModelChoice(model: f.model, use: .single),
                for: f.thread, commit: {})
            XCTAssertNil(ChatModelReadiness.loadedModel(for: f.thread,
                runtime: f.runtime, library: f.library, routing: nil),
                "An explicit saved choice cannot use legacy readiness without its router")
        }
    }

    @MainActor
    func testScheduledSameModelBindingPreservesChatRevisionContextAndOtherQueuedInput() throws {
        let (store, thread) = try fixture()
        let selected = try ChatModelChoice(model: model("scheduled"), use: .single)
        let taskChoice = try ChatModelChoice(model: model("scheduled"), use: .single)
        try store.saveModelChoice(selected, for: thread, commit: {})
        thread.contextTokens = 321
        let queued = QueuedTurn(prompt: "Scheduled request", thread: thread)
        queued.modelIdentifier = taskChoice.modelIdentifier
        queued.modelChoiceRevision = taskChoice.revision
        let ordinary = QueuedTurn(prompt: "Earlier ordinary request", thread: thread)
        ordinary.modelIdentifier = selected.modelIdentifier
        ordinary.modelChoiceRevision = selected.revision
        let session = try store.persistence.session(for: thread.modelContext, operation: "seed model-bound queue")
        try session.insert(queued)
        try session.insert(ordinary)
        try session.save(operation: "seed model-bound queue")
        let savedChoice = thread.modelChoiceData

        try store.saveQueuedModelChoice(selected, for: queued, in: thread)
        XCTAssertEqual(thread.modelChoiceData, savedChoice)
        XCTAssertEqual(thread.contextTokens, 321)
        XCTAssertEqual(ordinary.modelChoiceRevision, selected.revision)
        XCTAssertEqual(queued.modelChoiceRevision, selected.revision)
        let saved = try reopen(thread)
        XCTAssertEqual(saved.contextTokens, 321)
        XCTAssertEqual(saved.queuedTurns.first { $0.id == queued.id }?.modelChoiceRevision, selected.revision)
        XCTAssertNil(queued.admittedRunID)
    }

    @MainActor
    func testScheduledBindingFailureAndClaimedOrForeignTurnsDoNotRetargetQueue() throws {
        let (store, thread) = try fixture()
        let selected = try ChatModelChoice(model: model("scheduled"), use: .single)
        try store.saveModelChoice(selected, for: thread, commit: {})
        let oldRevision = UUID()
        let queued = QueuedTurn(prompt: "Scheduled request", thread: thread)
        queued.modelIdentifier = selected.modelIdentifier
        queued.modelChoiceRevision = oldRevision
        let session = try store.persistence.session(for: thread.modelContext, operation: "seed binding rollback")
        try session.insert(queued)
        try session.save(operation: "seed binding rollback")
        store.persistence.simulateSaveFailure(operation: "bind scheduled task model")
        XCTAssertThrowsError(try store.saveQueuedModelChoice(selected, for: queued, in: thread))
        XCTAssertEqual(queued.modelChoiceRevision, oldRevision)
        XCTAssertEqual(try reopen(thread).queuedTurns.first { $0.id == queued.id }?.modelChoiceRevision, oldRevision)

        queued.admittedRunID = UUID()
        XCTAssertThrowsError(try store.saveQueuedModelChoice(selected, for: queued, in: thread))
        XCTAssertEqual(queued.modelChoiceRevision, oldRevision)
        let other = try store.createThread(mode: .local)
        let foreign = QueuedTurn(prompt: "Other chat", thread: other)
        foreign.modelIdentifier = selected.modelIdentifier
        foreign.modelChoiceRevision = oldRevision
        XCTAssertThrowsError(try store.saveQueuedModelChoice(selected, for: foreign, in: thread))
        XCTAssertEqual(foreign.modelChoiceRevision, oldRevision)
    }

    @MainActor
    func testScheduledModelSwitchSavesOnlyItsQueuedTurnAndRollsBackAtomically() async throws {
        try await withSchedulerFixture { f in
            let original = try ChatModelChoice(model: f.model, use: .single)
            try f.store.saveModelChoice(original, for: f.thread, commit: {})
            f.routing.restoreRoutes()
            let previousRoute = try f.routing.route(for: f.thread, library: f.library)
            let scheduled = QueuedTurn(prompt: "Use the task model", thread: f.thread)
            scheduled.modelIdentifier = f.otherModel.id
            scheduled.modelChoiceRevision = UUID()
            let taskRevision = scheduled.modelChoiceRevision
            let ordinary = QueuedTurn(prompt: "Keep the original model", thread: f.thread)
            ordinary.modelIdentifier = f.model.id
            ordinary.modelChoiceRevision = original.revision
            let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "seed scheduled switch")
            try session.insert(scheduled)
            try session.insert(ordinary)
            try session.save(operation: "seed scheduled switch")
            f.store.persistence.simulateSaveFailure(operation: "save chat model choice")

            XCTAssertThrowsError(try f.routing.select(f.otherModel, use: .single,
                for: f.thread, preparingQueuedTurn: scheduled))
            XCTAssertEqual(try f.routing.route(for: f.thread, library: f.library), previousRoute)
            XCTAssertEqual(scheduled.modelChoiceRevision, taskRevision)
            XCTAssertEqual(try reopen(f.thread).queuedTurns.first { $0.id == scheduled.id }?.modelChoiceRevision, taskRevision)

            try f.routing.select(f.otherModel, use: .single, for: f.thread, preparingQueuedTurn: scheduled)
            let route = try f.routing.route(for: f.thread, library: f.library)
            XCTAssertEqual(route.modelIdentifier, f.otherModel.id)
            XCTAssertTrue(scheduled.matchesModelRoute(route))
            XCTAssertEqual(ordinary.modelChoiceRevision, original.revision)
            XCTAssertEqual(ordinary.modelIdentifier, f.model.id)
            XCTAssertTrue(ordinary.needsModelChoiceReview)
            XCTAssertFalse(f.runtime.engine.isModelLoaded)
        }
    }

    @MainActor
    private func recoveryRecord(in thread: ChatThread, store: ChatStore,
        model: DiscoveredModel, updatedAt: Date = .now) throws -> AgentRunRecord {
        let record = AgentRunRecord(kind: "agent", goal: "Resume this exact saved task",
            status: .pausedResumable, maximumAttempts: 3, modelIdentifier: model.id,
            modelSourcePath: model.sourceURL.path, modelDisplayName: model.name)
        var state = AgentRuntime.AgentState(id: record.id, task: record.goal)
        state.transition(to: .recovering, summary: "Saved model was unloaded", stopReason: .modelUnloaded)
        record.runtimeState = state
        record.updatedAt = updatedAt
        let session = try store.persistence.session(for: thread.modelContext, operation: "own scheduler recovery")
        try session.insert(record)
        try session.mutate([record, thread]) { record.thread = thread }
        try session.save(operation: "own scheduler recovery")
        return record
    }

    @MainActor
    func testIdleHistoryDoesNotResolveResumeRoutesAndReleasesOldContinuity() async throws {
        try await withSchedulerFixture { f in
            let session = try f.store.persistence.session(for: f.thread.modelContext,
                operation: "seed completed scheduler history")
            var records: [AgentRunRecord] = []
            for index in 0..<200 {
                let record = AgentRunRecord(kind: "agent", goal: "Completed fixture \(index)",
                    status: .completed, maximumAttempts: 3, modelIdentifier: f.model.id,
                    modelSourcePath: f.model.sourceURL.path, modelDisplayName: f.model.name)
                try session.insert(record)
                try session.mutate([record, f.thread]) { record.thread = f.thread }
                records.append(record)
            }
            try session.save(operation: "seed completed scheduler history")
            let admission = try XCTUnwrap(f.controller.modelRouting)
            var resumeChecks = 0
            f.controller.modelRouting = .init(authorize: admission.authorize,
                prepareResume: { thread, runtime, record in
                    resumeChecks += 1
                    return admission.prepareResume(thread, runtime, record)
                }, queueChoice: admission.queueChoice)
            let staleID = try XCTUnwrap(records.first).id
            f.runtime.updateAgentContinuity(runID: staleID, status: .running)
            var tracked: Set<UUID> = [staleID]
            for _ in 0..<3 {
                await f.controller.processQueuedTurnMonitorTick(
                    threads: f.routing.queuedThreads(for: .primary, library: f.library),
                    availableModels: [], runtime: f.runtime, previousContinuityRunIDs: &tracked)
            }
            XCTAssertEqual(resumeChecks, 0, "Completed history must not perform owner lookups each second")
            XCTAssertFalse(f.runtime.hasAgentContinuityLease)
            XCTAssertTrue(tracked.isEmpty)
            XCTAssertEqual(f.thread.runRecords.count, 200)
            XCTAssertTrue(records.allSatisfy { $0.status == .completed && $0.attemptNumber == 0 })
        }
    }

    @MainActor
    func testSchedulerProjectionDoesNotGrantAdmissionForAmbiguousConversationIdentity() async throws {
        try await withSchedulerFixture { f in
            let record = try recoveryRecord(in: f.thread, store: f.store, model: f.model)
            let duplicate = try f.store.createThread(mode: .local)
            duplicate.id = f.thread.id
            try f.store.persistence.session(for: duplicate.modelContext,
                operation: "seed ambiguous scheduler identity").save(operation: "seed ambiguous scheduler identity")
            // Candidate discovery is deliberately in-memory. The real owner
            // boundary still refuses both conversations before Resume/claim.
            let candidates = f.routing.queuedThreads(for: .primary, library: f.library)
            XCTAssertTrue(candidates.contains { $0 === f.thread })
            XCTAssertThrowsError(try f.routing.route(for: f.thread, library: f.library))
            var tracked: Set<UUID> = []
            await f.controller.processQueuedTurnMonitorTick(threads: candidates,
                availableModels: [f.model], runtime: f.runtime, previousContinuityRunIDs: &tracked)
            XCTAssertEqual(record.attemptNumber, 0)
            XCTAssertTrue(tracked.isEmpty)
            XCTAssertFalse(f.runtime.runSupervisor.hasActiveRun)
        }
    }

    @MainActor
    func testRefusedActualRoutePreservesRecoveryBudgetAndReleasesOldIdleLease() async throws {
        try await withSchedulerFixture { f in
            let record = try recoveryRecord(in: f.thread, store: f.store, model: f.model)
            let before = record.runtimeStateData
            // A restored conflicting saved selection is refused by the actual
            // router; no fake comparison mode or native memory admission.
            try f.store.saveModelChoice(ChatModelChoice(model: f.otherModel, use: .single),
                for: f.thread, commit: {})
            f.routing.restoreRoutes()
            f.runtime.updateAgentContinuity(runID: record.id, status: record.status)
            var tracked: Set<UUID> = []
            for _ in 0..<4 {
                await f.controller.processQueuedTurnMonitorTick(
                    threads: f.routing.queuedThreads(for: .primary, library: f.library),
                    availableModels: [f.model], runtime: f.runtime, previousContinuityRunIDs: &tracked)
            }
            XCTAssertEqual(record.attemptNumber, 0)
            XCTAssertNil(record.nextRetryAt)
            XCTAssertNil(record.lastError)
            XCTAssertEqual(record.runtimeStateData, before)
            XCTAssertEqual(record.status, .pausedResumable)
            XCTAssertFalse(f.runtime.hasAgentContinuityLease)
            XCTAssertTrue(tracked.isEmpty)
            XCTAssertFalse(f.runtime.engine.isModelLoaded)
            XCTAssertFalse(f.runtime.runSupervisor.hasActiveRun)
            let saved = try XCTUnwrap(reopen(f.thread).runRecords.first(where: { $0.id == record.id }))
            XCTAssertEqual(saved.attemptNumber, 0)
            XCTAssertNil(saved.nextRetryAt)
            XCTAssertEqual(saved.runtimeStateData, before)
        }
    }

    @MainActor
    func testNewerRefusedRecoveryCannotStarveOlderEligibleLegacyRecovery() async throws {
        try await withSchedulerFixture { f in
            let eligible = try recoveryRecord(in: f.thread, store: f.store, model: f.model,
                updatedAt: Date(timeIntervalSince1970: 1))
            let blockedThread = try f.store.createThread(mode: .local)
            let refused = try recoveryRecord(in: blockedThread, store: f.store, model: f.model,
                updatedAt: Date(timeIntervalSince1970: 2))
            try f.store.saveModelChoice(ChatModelChoice(model: f.otherModel, use: .single),
                for: blockedThread, commit: {})
            let admission = try XCTUnwrap(f.controller.modelRouting)
            var resumeChecks = 0
            f.controller.modelRouting = .init(authorize: admission.authorize,
                prepareResume: { thread, runtime, record in
                    if record === eligible { resumeChecks += 1 }
                    return admission.prepareResume(thread, runtime, record)
                }, queueChoice: admission.queueChoice)
            // Existing no-generation metadata seam: Resume reaches its real
            // preparation path, but the saved Agent has no Folder to admit tools.
            f.runtime.engine._installLoadedMetadataForTesting(f.model,
                tokensPerSecond: 1, simulatesLoadedContainer: true)
            var tracked: Set<UUID> = []
            await f.controller.processQueuedTurnMonitorTick(threads: [f.thread, blockedThread],
                availableModels: [f.model], runtime: f.runtime, previousContinuityRunIDs: &tracked)
            XCTAssertEqual(eligible.attemptNumber, 1)
            XCTAssertNotNil(eligible.nextRetryAt)
            XCTAssertGreaterThanOrEqual(resumeChecks, 2) // scheduler plus actual Resume preparation
            XCTAssertEqual(refused.attemptNumber, 0)
            XCTAssertNil(refused.nextRetryAt)
            XCTAssertEqual(tracked, [eligible.id])
            XCTAssertFalse(f.runtime.runSupervisor.hasActiveRun)
            XCTAssertTrue(f.thread.messages.isEmpty)
            let saved = try XCTUnwrap(reopen(f.thread).runRecords.first(where: { $0.id == eligible.id }))
            XCTAssertEqual(saved.attemptNumber, 1)
            XCTAssertEqual(saved.nextRetryAt, eligible.nextRetryAt)
        }
    }

    @MainActor
    func testMissingDiscoveryConsumesNoAttemptAndEligibleLegacyLeaseSurvivesGlobalPickerChange() async throws {
        try await withSchedulerFixture { f in
            let record = try recoveryRecord(in: f.thread, store: f.store, model: f.model)
            var tracked: Set<UUID> = []
            await f.controller.processQueuedTurnMonitorTick(threads: [f.thread], availableModels: [],
                runtime: f.runtime, previousContinuityRunIDs: &tracked)
            XCTAssertEqual(record.attemptNumber, 0)
            XCTAssertNil(record.nextRetryAt)
            XCTAssertTrue(f.runtime.hasAgentContinuityLease)
            f.library.selectedModelID = f.otherModel.id
            await f.controller.processQueuedTurnMonitorTick(threads: [f.thread], availableModels: [],
                runtime: f.runtime, previousContinuityRunIDs: &tracked)
            XCTAssertEqual(record.attemptNumber, 0)
            XCTAssertEqual(tracked, [record.id])
            XCTAssertTrue(f.runtime.hasAgentContinuityLease)
            // Leaving the routed provider releases only the monitor's prior
            // registration; the saved task remains available for manual Resume.
            await f.controller.processQueuedTurnMonitorTick(threads: [], availableModels: [],
                runtime: f.runtime, previousContinuityRunIDs: &tracked)
            XCTAssertFalse(f.runtime.hasAgentContinuityLease)
            XCTAssertTrue(tracked.isEmpty)
            XCTAssertEqual(record.status, .pausedResumable)
            XCTAssertEqual(try reopen(f.thread).runRecords.count, 1)
        }
    }

    @MainActor
    func testFailedAttemptCommitRestoresOnlyBudgetFieldsAndDoesNotInvokeResume() async throws {
        try await withSchedulerFixture { f in
            let record = try recoveryRecord(in: f.thread, store: f.store, model: f.model)
            let sibling = try f.store.createThread(mode: .local)
            let durableSibling = sibling.systemPrompt
            sibling.systemPrompt = "Unrelated pending edit"
            let admission = try XCTUnwrap(f.controller.modelRouting)
            var resumeChecks = 0
            f.controller.modelRouting = .init(authorize: admission.authorize,
                prepareResume: { thread, runtime, record in
                    resumeChecks += 1
                    return admission.prepareResume(thread, runtime, record)
                }, queueChoice: admission.queueChoice)
            f.runtime.engine._installLoadedMetadataForTesting(f.model,
                tokensPerSecond: 1, simulatesLoadedContainer: true)
            f.store.persistence.simulateSaveFailure(operation: "save automatic resume attempt")
            var tracked: Set<UUID> = []
            await f.controller.processQueuedTurnMonitorTick(threads: [f.thread], availableModels: [f.model],
                runtime: f.runtime, previousContinuityRunIDs: &tracked)
            XCTAssertEqual(resumeChecks, 1) // selection only; Resume never entered
            XCTAssertEqual(record.attemptNumber, 0)
            XCTAssertNil(record.nextRetryAt)
            XCTAssertTrue(f.controller.agentPersistenceWarning?.contains("save automatic resume attempt") == true)
            XCTAssertEqual(sibling.systemPrompt, "Unrelated pending edit")
            XCTAssertEqual(try reopen(sibling).systemPrompt, durableSibling)
            let saved = try XCTUnwrap(reopen(f.thread).runRecords.first(where: { $0.id == record.id }))
            XCTAssertEqual(saved.attemptNumber, 0)
            XCTAssertNil(saved.nextRetryAt)
            XCTAssertFalse(f.runtime.runSupervisor.hasActiveRun)
        }
    }

    @MainActor
    func testStaleDueChoiceCannotStarveFreshQueueAndFinalSendStillChecksAuthority() async throws {
        try await withSchedulerFixture { f in
            let previous = try ChatModelChoice(model: f.model, use: .single)
            try f.store.saveModelChoice(previous, for: f.thread, commit: {})
            let old = QueuedTurn(prompt: "Preserve the original queued input", thread: f.thread)
            old.createdAt = Date(timeIntervalSince1970: 1)
            old.modelChoiceRevision = previous.revision
            old.modelIdentifier = previous.modelIdentifier
            let current = try ChatModelChoice(model: f.model, use: .single)
            try f.store.saveModelChoice(current, for: f.thread, commit: {})
            f.routing.restoreRoutes()
            let fresh = QueuedTurn(prompt: "A fresh eligible queued input", thread: f.thread)
            fresh.createdAt = Date(timeIntervalSince1970: 2)
            fresh.modelChoiceRevision = current.revision
            fresh.modelIdentifier = current.modelIdentifier
            let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "own stale queue")
            try session.insert(old)
            try session.insert(fresh)
            try session.save(operation: "own stale queue")
            f.runtime.engine._installLoadedMetadataForTesting(f.model,
                tokensPerSecond: 1, simulatesLoadedContainer: true)
            let admission = try XCTUnwrap(f.controller.modelRouting)
            var checked: [UUID] = []
            f.controller.modelRouting = .init(authorize: { thread, runtime, queued, resumed, attachments in
                if let queued { checked.append(queued.id) }
                return admission.authorize(thread, runtime, queued, resumed, attachments)
            }, prepareResume: admission.prepareResume, queueChoice: admission.queueChoice)
            // A real durable admission refusal prevents any Task/native entry;
            // reaching this save proves the fresh candidate actually got to send.
            f.store.persistence.simulateSaveFailure(operation: "save chat turn")
            XCTAssertFalse(f.controller.processNextQueuedTurn(in: f.thread, runtime: f.runtime))
            XCTAssertEqual(checked, [old.id, fresh.id, fresh.id])
            XCTAssertTrue(f.controller.agentPersistenceWarning?.contains("save chat turn") == true)
            XCTAssertNil(old.admittedRunID)
            XCTAssertNil(fresh.admittedRunID)
            XCTAssertEqual(old.prompt, "Preserve the original queued input")
            XCTAssertEqual(old.modelChoiceRevision, previous.revision)
            XCTAssertFalse(f.runtime.runSupervisor.hasActiveRun)
            let reopened = try reopen(f.thread)
            let savedOld = try XCTUnwrap(reopened.queuedTurns.first(where: { $0.id == old.id }))
            XCTAssertNil(savedOld.admittedRunID)
            XCTAssertEqual(savedOld.modelChoiceRevision, previous.revision)
        }
    }

    @MainActor
    func testActualQueueMonitorUsesRouteGateWithoutSpendingAnAttempt() async throws {
        try await withSchedulerFixture { f in
            let record = try recoveryRecord(in: f.thread, store: f.store, model: f.model)
            try f.store.saveModelChoice(ChatModelChoice(model: f.otherModel, use: .single),
                for: f.thread, commit: {})
            var scanned = false
            let task = Task { @MainActor in
                await f.controller.monitorQueuedTurns(threads: { [f.thread] },
                    availableModels: { scanned = true; return [f.model] }, runtime: f.runtime)
            }
            for _ in 0..<100 where !scanned { await Task.yield() }
            task.cancel()
            await task.value
            XCTAssertTrue(scanned)
            XCTAssertEqual(record.attemptNumber, 0)
            XCTAssertNil(record.nextRetryAt)
            XCTAssertFalse(f.runtime.hasAgentContinuityLease)
            XCTAssertFalse(f.runtime.runSupervisor.hasActiveRun)
        }
    }
}

extension ChatModelRoutingTests {
    @MainActor
    func testCorrectionDeliveryIgnoresQueueModelStampAndShowsAppliedStep() throws {
        let (store, thread) = try fixture()
        let choice = try ChatModelChoice(model: model("A"), use: .single)
        try store.saveModelChoice(choice, for: thread, commit: {})
        let record = AgentRunRecord(goal: "Read the file", thread: thread)
        thread.runRecords.append(record)
        let correction = QueuedTurn(prompt: "Read the skill first", disposition: .steerCurrentRun, thread: thread)
        correction.steeringRunID = record.id
        XCTAssertNil(correction.modelIdentifier)
        XCTAssertFalse(correction.needsModelChoiceReview)
        XCTAssertEqual(correction.correctionDeliveryStatus, String(localized: "Will be delivered after the current step"))
        var state = AgentRuntime.AgentState(task: record.goal)
        state.steeringCorrectionsStorage = [.init(id: correction.id, text: correction.prompt, appliedAfterStep: 6)]
        record.runtimeState = state
        XCTAssertEqual(correction.correctionDeliveryStatus, String(localized: "Delivered after step \(6)"))
        let ordinary = QueuedTurn(prompt: "Do the next task", thread: thread)
        XCTAssertTrue(ordinary.needsModelChoiceReview)
        XCTAssertNil(ordinary.correctionDeliveryStatus)
        try store.saveModelChoice(ChatModelChoice(model: model("B"), use: .single), for: thread, commit: {})
        XCTAssertFalse(correction.needsModelChoiceReview)
        XCTAssertEqual(correction.prompt, "Read the skill first")
        XCTAssertTrue(ordinary.needsModelChoiceReview)
    }
}

extension ChatModelRoutingTests {
    @MainActor private final class ModePermissions: ComputerPermissionProviding {
        func currentState() -> ComputerPermissionState { .init(screenCapture: true, accessibility: true) }
        func requestScreenCapture() -> Bool { true }
        func requestAccessibility() -> Bool { true }
    }
    @MainActor private struct ModeFixture {
        let store: ChatStore, thread: ChatThread, sibling: ChatThread
        let owners: DualModelRuntimeOwners, routing: ChatModelRouting, library: ModelLibrary
        let a: DiscoveredModel, b: DiscoveredModel
        let app: ComputerAppChoice, otherApp: ComputerAppChoice
        func select(_ mode: ComposerWorkMode, thread target: ChatThread? = nil, runtime: RuntimeCoordinator? = nil,
                    application: ComputerAppChoice? = nil) throws {
            try ComposerWorkModeSelection.select(mode, application: application, thread: target ?? thread,
                runtime: runtime ?? owners.primary.runtime, store: store, routing: routing, library: library)
        }
    }
    @MainActor private func withModeFixture(_ body: (ModeFixture) async throws -> Void) async throws {
        let (store, thread) = try fixture(), sibling = try store.createThread(mode: .local)
        let a = model("mode-A", format: .gguf, capabilities: .init(toolCalling: .declared)),
            b = model("mode-B", format: .gguf, capabilities: .init(toolCalling: .declared))
        let root = TestFixtureDirectory.root.appendingPathComponent("ComposerModes-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        thread.projectPath = root.path
        let app = ComputerAppChoice(bundleIdentifier: "test.composer.app", applicationName: "Fixture App")
        let otherApp = ComputerAppChoice(bundleIdentifier: "test.composer.other", applicationName: "Other fixture")
        let permissions = ModePermissions()
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore(),
            computerAppCoordinators: (ComputerAppCoordinator(permissions: permissions, appCatalog: { [app, otherApp] }),
                                      ComputerAppCoordinator(permissions: permissions, appCatalog: { [app, otherApp] })))
        do {
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: MetadataCatalog(models: [a, b]))
            await library.scan(); library.selectedModelID = a.id
            let routing = ChatModelRouting(owners: owners, store: store)
            try routing.select(a, use: .single, for: thread)
            try routing.select(b, use: .single, for: sibling)
            try await body(.init(store: store, thread: thread, sibling: sibling, owners: owners,
                routing: routing, library: library, a: a, b: b, app: app, otherApp: otherApp))
            try await owners.shutdown()
        } catch { try await owners.shutdown(); throw error }
    }

    @MainActor func testComputerDiscoveryAndEntryWithoutExplicitAppNeverCreateOrRestoreAGrant() async throws {
        try await withModeFixture { f in
            let apps = f.owners.primary.runtime.computerApps
            for _ in 0..<3 {
                XCTAssertEqual(apps.availableApps(), [f.app, f.otherApp])
                _ = apps.permissionState
                _ = ComposerWorkMode.presentation(thread: f.thread, runtime: f.owners.primary.runtime, routing: f.routing)
                XCTAssertThrowsError(try f.select(.computer))
                XCTAssertNil(apps.access(for: f.thread.runtimeDescriptor))
                XCTAssertNil(apps.access(for: f.sibling.runtimeDescriptor))
            }
            try f.select(.computer, application: f.app)
            let explicit = try XCTUnwrap(apps.access(for: f.thread.runtimeDescriptor))
            _ = apps.availableApps()
            XCTAssertEqual(apps.access(for: f.thread.runtimeDescriptor), explicit, "Reopening the chooser preserves this chat's explicit Allow")
            try apps.revoke(for: f.thread.runtimeDescriptor)
            XCTAssertThrowsError(try f.select(.computer))
            XCTAssertNil(apps.access(for: f.thread.runtimeDescriptor))
            XCTAssertNil(apps.access(for: try reopen(f.thread).runtimeDescriptor), "Disk settings cannot restore app authority")
            XCTAssertFalse(f.owners.primary.runtime.engine.isModelLoaded)
        }
    }

    @MainActor func testBuild293SixModesDeriveOneConsistentRouteAndSettingsWithoutSiblingLeakage() async throws {
        try await withModeFixture { f in
            let siblingChoice = f.sibling.modelChoiceData, siblingSettings = ChatSettingsSnapshot(f.sibling)
            for mode in ComposerWorkMode.allCases {
                try f.select(mode, application: mode == .computer ? f.app : nil)
                XCTAssertEqual(ComposerWorkMode.current(thread: f.thread, runtime: f.owners.primary.runtime, routing: f.routing), mode)
                XCTAssertEqual(try f.routing.choice(for: f.thread)?.use, mode.modelUse)
                XCTAssertEqual(f.thread.agentMode, mode == .agent)
                XCTAssertEqual(f.thread.councilEnabled, mode == .council)
                XCTAssertEqual(f.thread.projectContextEnabled, mode == .agent)
                XCTAssertEqual(f.owners.primary.runtime.computerApps.access(for: f.thread.runtimeDescriptor) != nil, mode == .computer)
                XCTAssertEqual(ChatSettingsSnapshot(try reopen(f.thread)), ChatSettingsSnapshot(f.thread))
                XCTAssertEqual(try reopen(f.thread).modelChoiceData, f.thread.modelChoiceData)
                XCTAssertEqual(f.sibling.modelChoiceData, siblingChoice)
                XCTAssertEqual(ChatSettingsSnapshot(f.sibling), siblingSettings)
                XCTAssertNil(f.owners.primary.runtime.computerApps.access(for: f.sibling.runtimeDescriptor))
            }
            XCTAssertFalse(f.owners.primary.runtime.engine.isModelLoaded)
            XCTAssertFalse(f.owners.secondary.runtime.engine.isModelLoaded)
        }
    }

    @MainActor func testBuild293ModeSaveFailuresRestoreWholeSettingsAndRouteWithoutPublishing() async throws {
        try await withModeFixture { f in
            try f.select(.agent)
            for operation in ["prepare chat model choice", "save chat model choice"] {
                let old = ChatSettingsSnapshot(f.thread), data = f.thread.modelChoiceData
                let stamp = try f.routing.route(for: f.thread, library: f.library), revision = f.routing.revision
                f.sibling.systemPrompt = "Preserve sibling pending change: " + operation
                f.store.persistence.simulateSaveFailure(operation: operation)
                XCTAssertThrowsError(try f.select(.council))
                XCTAssertEqual(ChatSettingsSnapshot(f.thread), old)
                XCTAssertEqual(f.thread.modelChoiceData, data)
                XCTAssertEqual(f.routing.revision, revision)
                XCTAssertEqual(try f.routing.route(for: f.thread, library: f.library), stamp)
                try f.store.saveLocalChanges()
                XCTAssertEqual(ChatSettingsSnapshot(try reopen(f.thread)), old)
                XCTAssertEqual(try reopen(f.sibling).systemPrompt, f.sibling.systemPrompt)
            }
        }
    }

    @MainActor func testBuild293PureComputerExitRevokesForCompareAndDocumentsIncludingFailedSave() async throws {
        try await withModeFixture { f in
            try f.owners.primary.runtime.computerApps.allow(f.app, for: f.sibling.runtimeDescriptor)
            let siblingGrant = f.owners.primary.runtime.computerApps.access(for: f.sibling.runtimeDescriptor)
            for target in [ComposerWorkMode.comparison, .documents] {
                try f.select(.computer, application: f.app)
                XCTAssertFalse(f.thread.agentMode || f.thread.projectContextEnabled || f.thread.councilEnabled)
                f.thread.contextTokens = 123; try f.store.saveLocalChanges()
                let data = f.thread.modelChoiceData, revision = f.routing.revision
                f.store.persistence.simulateSaveFailure(operation: "save chat model choice")
                XCTAssertThrowsError(try f.select(target))
                XCTAssertNil(f.owners.primary.runtime.computerApps.access(for: f.thread.runtimeDescriptor), "Explicit revocation is forward-only")
                XCTAssertEqual(f.thread.modelChoiceData, data)
                XCTAssertEqual(f.routing.revision, revision)
                XCTAssertEqual(f.thread.contextTokens, 0)
                XCTAssertEqual(try reopen(f.thread).contextTokens, 0)
                try f.select(target)
                XCTAssertEqual(try f.routing.choice(for: f.thread)?.use, target.modelUse)
                XCTAssertFalse(f.thread.agentMode || f.thread.projectContextEnabled || f.thread.councilEnabled)
                XCTAssertEqual(f.owners.primary.runtime.computerApps.access(for: f.sibling.runtimeDescriptor), siblingGrant)
            }
        }
    }

    @MainActor func testBuild293ComputerFromSecondaryMovesRouteAndGrantToPrimaryOnlyAfterSave() async throws {
        try await withModeFixture { f in
            try f.routing.select(f.a, use: .concurrentText, for: f.thread)
            try f.routing.select(f.b, use: .concurrentText, for: f.sibling)
            let old = try f.routing.route(for: f.sibling, library: f.library)
            XCTAssertEqual(old.laneID, f.owners.secondary.id)
            try f.owners.primary.runtime.computerApps.allow(f.app, for: f.thread.runtimeDescriptor)
            let preserved = f.owners.primary.runtime.computerApps.access(for: f.thread.runtimeDescriptor)
            for operation in ["prepare chat model choice", "save chat model choice"] {
                f.store.persistence.simulateSaveFailure(operation: operation)
                XCTAssertThrowsError(try f.select(.computer, thread: f.sibling, runtime: f.owners.secondary.runtime, application: f.app))
                XCTAssertEqual(try f.routing.route(for: f.sibling, library: f.library), old)
                XCTAssertNil(f.owners.primary.runtime.computerApps.access(for: f.sibling.runtimeDescriptor))
                XCTAssertNil(f.owners.secondary.runtime.computerApps.access(for: f.sibling.runtimeDescriptor))
                XCTAssertEqual(f.owners.primary.runtime.computerApps.access(for: f.thread.runtimeDescriptor), preserved)
            }
            try f.select(.computer, thread: f.sibling, runtime: f.owners.secondary.runtime, application: f.app)
            XCTAssertEqual(try f.routing.route(for: f.sibling, library: f.library).laneID, f.owners.primary.id)
            XCTAssertEqual(try f.routing.choice(for: f.sibling)?.use, .single)
            XCTAssertNotNil(f.owners.primary.runtime.computerApps.access(for: f.sibling.runtimeDescriptor))
            XCTAssertNil(f.owners.secondary.runtime.computerApps.access(for: f.sibling.runtimeDescriptor))
            XCTAssertEqual(f.owners.primary.runtime.computerApps.access(for: f.thread.runtimeDescriptor), preserved)
            XCTAssertThrowsError(try f.routing.validate(old, thread: f.sibling, library: f.library))
        }
    }

    @MainActor func testBuild293CompatibleModelChangePreservesGrantAndReselectingAgentPreservesPermission() async throws {
        try await withModeFixture { f in
            try f.select(.computer, application: f.app)
            let grant = f.owners.primary.runtime.computerApps.access(for: f.thread.runtimeDescriptor)
            try f.routing.select(f.b, use: .single, for: f.thread)
            XCTAssertEqual(f.owners.primary.runtime.computerApps.access(for: f.thread.runtimeDescriptor), grant)
            try f.select(.agent)
            ProjectAccessPolicy.apply(.allowCommands, to: f.thread)
            try f.store.saveLocalChanges()
            let stamp = try f.routing.route(for: f.thread, library: f.library)
            try f.select(.agent)
            XCTAssertEqual(ProjectAccessPolicy.intent(for: f.thread), .allowCommands)
            XCTAssertEqual(try f.routing.route(for: f.thread, library: f.library), stamp)
        }
    }

    @MainActor func testBuild293ComposerTransitionRefusesMismatchedUseWithoutChangingAuthority() async throws {
        try await withModeFixture { f in
            let settings = ChatSettingsSnapshot(f.thread), choice = f.thread.modelChoiceData
            XCTAssertThrowsError(try f.routing.select(f.a, use: .concurrentText, for: f.thread, composerMode: .agent))
            XCTAssertEqual(ChatSettingsSnapshot(f.thread), settings)
            XCTAssertEqual(f.thread.modelChoiceData, choice)
            XCTAssertNil(f.owners.primary.runtime.computerApps.access(for: f.thread.runtimeDescriptor))
        }
    }
}

extension ChatModelRoutingTests {
    @MainActor private func pausedComputerRun(in f: ModeFixture, binding: AgentRuntime.ComputerAppBinding?) throws -> AgentRunRecord {
        let record = AgentRunRecord(kind: "agent", goal: "Inspect the allowed app", status: .pausedByUser,
                                    modelIdentifier: f.a.id, thread: f.thread)
        var state = AgentRuntime.AgentState(task: record.goal)
        let manifest = try AgentRuntime.ToolCapabilityManifest(registeredDefinitions: [], modelVisibleSchemaJSON: "[]",
            modelVisibleToolNames: [], permissionProfile: [],
            modelRuntime: .init(format: .gguf, packageFormat: .gguf, modelKind: .llm,
                                toolCalling: .declared, modelIdentifier: f.a.id),
            workspaceRoot: nil, computerTarget: nil, mcpServers: [], computerApp: binding)
        state.toolCapabilityManifestStorage = manifest
        state.toolCapabilityManifestSHA256Storage = try manifest.canonicalSHA256()
        record.runtimeState = state
        try XCTUnwrap(f.thread.modelContext).insert(record)
        f.thread.runRecords.append(record)
        try f.store.saveLocalChanges()
        return record
    }

    private func binding(for app: ComputerAppChoice, mode: ComputerAppObservationMode = .accessibleText) -> AgentRuntime.ComputerAppBinding {
        ComputerAppToolProvider.binding(for: .init(bundleIdentifier: app.bundleIdentifier, applicationName: app.applicationName,
                                                  revision: UUID(), observationMode: mode))
    }

    @MainActor func testPausedComputerOnlyAdmitsItsOwnComposerModeAndModel() async throws {
        try await withModeFixture { f in
            let frozen = binding(for: f.app)
            let record = try pausedComputerRun(in: f, binding: frozen)
            let apps = f.owners.primary.runtime.computerApps
            XCTAssertNil(apps.access(for: f.thread.runtimeDescriptor))
            XCTAssertNoThrow(try f.routing.validateComposerSelection(.computer, model: f.a, for: f.thread))
            @MainActor func assertBlocked(_ mode: ComposerWorkMode, model: DiscoveredModel) {
                XCTAssertThrowsError(try f.routing.validateComposerSelection(mode, model: model, for: f.thread)) {
                    XCTAssertEqual($0 as? ChatModelRoutingError, .savedTaskNeedsOriginalModel)
                }
            }
            for mode in ComposerWorkMode.allCases where mode != .computer { assertBlocked(mode, model: f.a) }
            assertBlocked(.computer, model: f.b)
            let choice = try XCTUnwrap(f.routing.choice(for: f.thread))
            try f.store.saveModelChoice(ChatModelChoice(model: f.b, use: .single), for: f.thread, commit: {})
            assertBlocked(.computer, model: f.a)
            assertBlocked(.computer, model: f.b)
            try f.store.saveModelChoice(choice, for: f.thread, commit: {})
            XCTAssertThrowsError(try f.routing.select(f.a, use: .single, for: f.thread)) {
                XCTAssertEqual($0 as? ChatModelRoutingError, .savedTaskNeedsOriginalModel)
            }
            record.scheduledTaskIDStorage = UUID()
            assertBlocked(.computer, model: f.a)
            record.scheduledTaskIDStorage = nil
            _ = try pausedComputerRun(in: f, binding: nil)
            assertBlocked(.computer, model: f.a)
            record.status = .completed
            assertBlocked(.computer, model: f.a)
            XCTAssertNil(apps.access(for: f.thread.runtimeDescriptor))
        }
    }

    @MainActor func testPausedComputerSelectionRestoresFrozenGrantWithoutSaving() async throws {
        try await withModeFixture { f in
            let apps = f.owners.primary.runtime.computerApps
            let descriptor = f.thread.runtimeDescriptor
            ProjectAccessPolicy.apply(.allowCommands, to: f.thread)
            f.thread.contextTokens = 712
            try f.store.saveLocalChanges()
            let settings = ChatSettingsSnapshot(f.thread), choice = f.thread.modelChoiceData
            let route = try f.routing.route(for: f.thread, library: f.library)
            let revision = f.routing.revision
            for mode in [ComputerAppObservationMode.accessibleText, .visual] {
                let frozen = binding(for: f.app, mode: mode)
                let record = try pausedComputerRun(in: f, binding: frozen)
                let checkpoint = try XCTUnwrap(record.runtimeStateData)
                let updatedAt = record.updatedAt
                XCTAssertThrowsError(try f.select(.computer, application: f.otherApp)) {
                    XCTAssertEqual($0.localizedDescription,
                        "Resume requires the same application access. Allow the original app in Computer, or start a new task.")
                }
                XCTAssertNil(apps.access(for: descriptor))
                try f.select(.computer, runtime: f.owners.secondary.runtime, application: f.app)
                let access = try XCTUnwrap(apps.access(for: descriptor))
                XCTAssertEqual(access.observationMode, mode)
                XCTAssertEqual(ComputerAppToolProvider.binding(for: access), frozen)
                XCTAssertNil(f.owners.secondary.runtime.computerApps.access(for: descriptor))
                XCTAssertEqual(f.routing.revision, revision)
                XCTAssertEqual(try f.routing.route(for: f.thread, library: f.library), route)
                let reopened = try reopen(f.thread)
                for thread in [f.thread, reopened] {
                    XCTAssertEqual(thread.modelChoiceData, choice)
                    XCTAssertEqual(ChatSettingsSnapshot(thread), settings)
                    let saved = try XCTUnwrap(thread.runRecords.first { $0.id == record.id })
                    XCTAssertEqual(saved.runtimeStateData, checkpoint)
                    XCTAssertEqual(saved.updatedAt, updatedAt)
                    XCTAssertEqual(saved.status, .pausedByUser)
                }
                try apps.revoke(for: descriptor)
                record.status = .completed
                try f.store.saveLocalChanges()
            }
        }
    }

    @MainActor func testPausedComputerSelectionInSingleRuntimeFallbackUsesSameGate() async throws {
        try await withModeFixture { f in
            let runtime = f.owners.primary.runtime
            f.thread.modelChoiceData = nil
            f.thread.contextTokens = 712
            let frozen = binding(for: f.app, mode: .visual)
            _ = try pausedComputerRun(in: f, binding: frozen)
            let settings = ChatSettingsSnapshot(f.thread)
            @MainActor func select(_ mode: ComposerWorkMode, application: ComputerAppChoice? = nil) throws {
                try ComposerWorkModeSelection.select(mode, application: application, thread: f.thread,
                    runtime: runtime, store: f.store, routing: nil, library: f.library)
            }
            XCTAssertThrowsError(try select(.agent)) {
                XCTAssertEqual($0 as? ChatModelRoutingError, .savedTaskNeedsOriginalModel)
            }
            XCTAssertThrowsError(try select(.computer, application: f.otherApp)) {
                XCTAssertEqual($0.localizedDescription,
                    "Resume requires the same application access. Allow the original app in Computer, or start a new task.")
            }
            XCTAssertNil(runtime.computerApps.access(for: f.thread.runtimeDescriptor))
            try select(.computer, application: f.app)
            let access = try XCTUnwrap(runtime.computerApps.access(for: f.thread.runtimeDescriptor))
            XCTAssertEqual(ComputerAppToolProvider.binding(for: access), frozen)
            XCTAssertNil(f.thread.modelChoiceData)
            XCTAssertEqual(ChatSettingsSnapshot(f.thread), settings)
        }
    }

    @MainActor func testPausedComputerComposerMenuShowsReasonsForEveryOtherMode() async throws {
        try await withModeFixture { f in
            _ = try pausedComputerRun(in: f, binding: binding(for: f.app))
            let knowledge = try KnowledgeApplicationCoordinator(store: f.store, owners: f.owners, routing: f.routing,
                library: f.library, localDirectory: nil)
            let expected = ChatModelRoutingError.savedTaskNeedsOriginalModel.localizedDescription
            for mode in ComposerWorkMode.allCases where mode != .computer {
                XCTAssertThrowsError(try knowledge.validateComposerSelection(mode, model: f.a, for: f.thread)) {
                    XCTAssertEqual($0.localizedDescription, expected)
                }
            }
            let revision = knowledge.revision
            XCTAssertNoThrow(try knowledge.validateComposerSelection(.computer, model: f.a, for: f.thread))
            XCTAssertFalse(knowledge.canPrepareForOrdinaryConversation)
            try await knowledge.prepareForOrdinaryConversation()
            XCTAssertEqual(knowledge.revision, revision)

            let host = NSHostingView(rootView: VStack {
                Spacer()
                ComposerModeControl(thread: f.thread, isGenerating: false)
            }.padding(20).frame(width: 560, height: 640)
                .environment(f.owners.primary.runtime).environment(f.store).environment(f.library)
                .environment(\.chatModelRouting, f.routing).environment(\.knowledgeApplication, knowledge)
                .environment(\.inspectsConversationGeometry, true))
            let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 560, height: 640),
                                  styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.contentView = host
            window.center()
            window.makeKeyAndOrderFront(nil)
            defer { window.close() }
            func marker(_ name: String, in view: NSView) -> NSView? {
                if view.identifier?.rawValue == "conversation.geometry." + name { return view }
                return view.subviews.lazy.compactMap { marker(name, in: $0) }.first
            }
            host.layoutSubtreeIfNeeded()
            try await Task.sleep(for: .milliseconds(100))
            let button = try XCTUnwrap(marker("composer-mode", in: host))
            let point = button.convert(NSPoint(x: button.bounds.midX, y: button.bounds.midY), to: nil)
            func clickEvent(_ type: NSEvent.EventType, number: Int) throws -> NSEvent {
                try XCTUnwrap(NSEvent.mouseEvent(with: type, location: point, modifierFlags: [],
                    timestamp: ProcessInfo.processInfo.systemUptime, windowNumber: window.windowNumber,
                    context: nil, eventNumber: number, clickCount: 1, pressure: type == .leftMouseDown ? 1 : 0))
            }
            NSApp.postEvent(try clickEvent(.leftMouseUp, number: 2), atStart: true)
            window.sendEvent(try clickEvent(.leftMouseDown, number: 1))
            try await Task.sleep(for: .milliseconds(250))
            let menu = try XCTUnwrap(NSApp.windows.lazy.filter { $0.isVisible && $0 !== window }
                .compactMap(\.contentView).first { marker("composer-mode-computer", in: $0) != nil })
            for mode in ComposerWorkMode.allCases {
                XCTAssertEqual(marker("composer-mode-reason-" + mode.rawValue, in: menu) == nil, mode == .computer, mode.rawValue)
            }
        }
    }

    @MainActor func testBuild293ExplicitModeClearsLegacyOtherLaneGrantWithoutTouchingSibling() async throws {
        try await withModeFixture { f in
            try f.owners.secondary.runtime.computerApps.allow(f.app, for: f.sibling.runtimeDescriptor)
            let sibling = f.owners.secondary.runtime.computerApps.access(for: f.sibling.runtimeDescriptor)
            for target in ComposerWorkMode.allCases {
                try f.routing.select(f.a, use: .single, for: f.thread)
                try f.owners.secondary.runtime.computerApps.allow(f.app, for: f.thread.runtimeDescriptor)
                XCTAssertEqual(ComposerWorkMode.current(thread: f.thread, runtime: f.owners.primary.runtime, routing: f.routing), .computer)
                try f.select(target, application: target == .computer ? f.app : nil)
                XCTAssertNil(f.owners.secondary.runtime.computerApps.access(for: f.thread.runtimeDescriptor))
                XCTAssertEqual(ComposerWorkMode.current(thread: f.thread, runtime: f.owners.primary.runtime, routing: f.routing), target)
                XCTAssertEqual(f.owners.secondary.runtime.computerApps.access(for: f.sibling.runtimeDescriptor), sibling)
            }
        }
    }
    @MainActor func testBuild293VisibleAdmissionAndSelectionPreserveSavedTaskAndGrant() async throws {
        try await withModeFixture { f in
            try f.select(.computer, application: f.app)
            let record = AgentRunRecord(kind: "agent", goal: "Frozen task", status: .pausedByUser, thread: f.thread)
            try XCTUnwrap(f.thread.modelContext).insert(record); f.thread.runRecords.append(record)
            try f.store.saveLocalChanges()
            let grant = f.owners.primary.runtime.computerApps.access(for: f.thread.runtimeDescriptor)
            let before = ChatSettingsSnapshot(f.thread), data = f.thread.modelChoiceData, revision = f.routing.revision
            for target in [ComposerWorkMode.chat, .agent, .council, .comparison, .documents] {
                XCTAssertThrowsError(try f.routing.validateComposerSelection(target, model: f.a, for: f.thread)) {
                    XCTAssertEqual($0 as? ChatModelRoutingError, .savedTaskNeedsOriginalModel)
                }
                XCTAssertThrowsError(try f.select(target))
                XCTAssertEqual(f.owners.primary.runtime.computerApps.access(for: f.thread.runtimeDescriptor), grant)
                XCTAssertEqual(ChatSettingsSnapshot(f.thread), before)
                XCTAssertEqual(f.thread.modelChoiceData, data)
                XCTAssertEqual(f.routing.revision, revision)
            }
        }
    }
    @MainActor func testBuild293ExplicitChatClearsLegacyFolderContextEvenWhenCaptionAlreadyChat() async throws {
        try await withModeFixture { f in
            f.thread.agentMode = false; f.thread.projectContextEnabled = true
            try f.store.saveLocalChanges()
            XCTAssertEqual(ComposerWorkMode.current(thread: f.thread, runtime: f.owners.primary.runtime, routing: f.routing), .chat)
            try f.select(.chat)
            XCTAssertFalse(f.thread.projectContextEnabled)
            XCTAssertFalse(try reopen(f.thread).projectContextEnabled)
        }
    }
}

extension ChatModelRoutingTests {
    @MainActor func testBuild293Review1AgentSelectionPrecedesProjectAndRetainsAskingIntent() async throws {
        try await withModeFixture { f in
            f.thread.projectPath = nil; try f.store.saveLocalChanges()
            try f.select(.agent)
            XCTAssertTrue(f.thread.agentMode)
            XCTAssertNil(f.thread.projectPath)
            XCTAssertFalse(f.thread.projectContextEnabled)
            XCTAssertEqual(ProjectAccessPolicy.intent(for: f.thread), .askBeforeChanges)
            XCTAssertTrue(try reopen(f.thread).agentMode)
            XCTAssertNil(try reopen(f.thread).projectPath)
            XCTAssertEqual(try f.routing.choice(for: f.thread)?.use, .single)
        }
    }
}

extension ChatModelRoutingTests {
    @MainActor func testBuild293ExplicitComparisonPairSavesAtomicallyAndIgnoresOtherChats() async throws {
        try await withModeFixture { f in
            let siblingChoice = f.sibling.modelChoiceData
            let siblingSettings = ChatSettingsSnapshot(f.sibling)
            f.thread.maxTokens = 1900
            try f.select(.comparison)
            XCTAssertEqual(try f.routing.choice(for: f.thread)?.use, .single)
            XCTAssertTrue(f.thread.comparisonEnabledStorage == true)
            XCTAssertEqual(f.thread.maxTokens, 1900)
            XCTAssertThrowsError(try f.routing.startComparison(prompt: "Unconfigured pair", in: f.thread, library: f.library))
            XCTAssertTrue(f.thread.messages.isEmpty)
            try f.routing.selectComparisonSide(f.a, side: 0, for: f.thread, library: f.library)
            let first = try ComparisonConfiguration.decode(f.thread.comparisonConfigurationData)
            XCTAssertEqual(first.left?.modelIdentifier, f.a.id); XCTAssertNil(first.right)
            let old = ChatSettingsSnapshot(f.thread), oldRoute = f.thread.modelChoiceData, oldRevision = f.routing.revision
            for failure in ["prepare chat model choice", "save chat model choice"] {
                f.store.persistence.simulateSaveFailure(operation: failure)
                XCTAssertThrowsError(try f.routing.selectComparisonSide(f.b, side: 1, for: f.thread, library: f.library))
                XCTAssertEqual(ChatSettingsSnapshot(f.thread), old)
                XCTAssertEqual(f.thread.modelChoiceData, oldRoute)
                XCTAssertEqual(f.routing.revision, oldRevision)
            }
            try f.routing.selectComparisonSide(f.b, side: 1, for: f.thread, library: f.library)
            let pair = try ComparisonConfiguration.decode(f.thread.comparisonConfigurationData)
            XCTAssertEqual(pair.left?.modelIdentifier, f.a.id); XCTAssertEqual(pair.right?.modelIdentifier, f.b.id)
            XCTAssertEqual(try pair.models(in: f.library).map(\.id), [f.a.id, f.b.id])
            XCTAssertEqual(try f.routing.model(for: f.thread, library: f.library)?.id, f.a.id, "B choice is not a route replacement")
            XCTAssertEqual(try f.routing.route(for: f.thread, library: f.library).laneID, f.owners.primary.id)
            XCTAssertNotEqual(first.revision, pair.revision)
            XCTAssertEqual(try ComparisonConfiguration.decode(reopen(f.thread).comparisonConfigurationData), pair)
            f.library.selectedModelID = f.b.id
            XCTAssertEqual(try pair.models(in: f.library).map(\.id), [f.a.id, f.b.id])
            XCTAssertEqual(f.sibling.modelChoiceData, siblingChoice)
            XCTAssertEqual(ChatSettingsSnapshot(f.sibling), siblingSettings)
            try f.select(.chat)
            XCTAssertFalse(f.thread.comparisonEnabledStorage == true)
            XCTAssertEqual(try ComparisonConfiguration.decode(f.thread.comparisonConfigurationData), pair)
            try f.routing.select(f.b, use: .single, for: f.thread)
            XCTAssertEqual(try f.routing.model(for: f.thread, library: f.library)?.id, f.b.id)
            try f.select(.comparison)
            XCTAssertEqual(try f.routing.model(for: f.thread, library: f.library)?.id, f.a.id)
            XCTAssertEqual(try ComparisonConfiguration.decode(f.thread.comparisonConfigurationData), pair)
            XCTAssertFalse(f.owners.isComparisonMode, "Sequential operation needs no dual residency budget")
        }
    }
}

extension ChatModelRoutingTests {
    @MainActor func testBuild293ComparisonSQLiteRecoveryPreservesBothSidesAndAllowsNewSelection() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("ComparisonSQLite-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let database = root.appendingPathComponent("Chats.store")
        let a = model("sqlite-A"), b = model("sqlite-B")
        let pair = ComparisonConfiguration(left: try .init(model: a, use: .single), right: try .init(model: b, use: .single))
        var expected: [String: ComparisonFlowState] = [:]
        try autoreleasepool {
            let store = try ChatStore(localStoreURL: database, commandLogDirectory: root.appendingPathComponent("logs"))
            for (name, status, side) in [("before admission", AgentRunStatus.queued, -1), ("A loading", .running, 0), ("B running", .running, 1)] {
                let thread = try store.createThread(mode: .local)
                thread.comparisonEnabledStorage = true; thread.comparisonConfigurationData = try JSONEncoder().encode(pair)
                thread.thinkingEnabled = true; thread.maxTokens = 1900; thread.samplingStyleChoiceStorage = "custom"; thread.temperature = 0.43
                var flow = ComparisonFlowState(pair: pair, question: "Exact persisted café / 日本語", models: [a, b],
                    settings: [TextAnswerSettings(ChatRunSettings(thread: thread, model: a)), TextAnswerSettings(ChatRunSettings(thread: thread, model: b))])
                flow.system = "Exact frozen system"; flow.messages = [.init(role: "user", content: flow.question)]
                if side == 1 {
                    flow.sides[0].status = .completed; flow.sides[0].released = true
                    flow.sides[0].raw = "<think>Exact A thought</think>Exact A answer"
                    flow.sides[0].metrics = .init(promptTokens: 10, generatedTokens: 17)
                }
                if side >= 0 { flow.sides[side].status = side == 0 ? .loading : .running; flow.sides[side].raw = "<think>Partial exact thought" }
                let record = AgentRunRecord(kind: "comparison", goal: name, status: status, thread: thread)
                record.comparisonState = flow; thread.modelContext!.insert(record); thread.runRecords.append(record)
                try store.saveModelChoice(ChatModelChoice(model: a, use: .single), for: thread, commit: {})
                expected[name] = flow
            }
            try store.saveLocalChanges(); try store.shutdown()
        }
        let reopened = try ChatStore(localStoreURL: database, commandLogDirectory: root.appendingPathComponent("logs"))
        let owners = try DualModelRuntimeOwners(store: reopened, appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")), sharedMemoryStore: PersistentMemoryStore())
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: MetadataCatalog(models: [a, b]))
        await library.scan()
        let routing = ChatModelRouting(owners: owners, store: reopened); routing.restoreRoutes()
        do {
            XCTAssertEqual(reopened.threads.count, 3)
            for thread in reopened.threads {
                let record = try XCTUnwrap(thread.runRecords.first), saved = try XCTUnwrap(record.comparisonState)
                let original = try XCTUnwrap(expected[record.goal])
                XCTAssertEqual(record.status, .cancelled)
                XCTAssertEqual(saved.pair, original.pair); XCTAssertEqual(saved.system, original.system); XCTAssertEqual(saved.messages, original.messages)
                XCTAssertEqual(saved.sides.map(\.raw), original.sides.map(\.raw))
                XCTAssertEqual(saved.sides.map(\.settings), original.sides.map(\.settings))
                XCTAssertFalse(saved.sides.contains { $0.status == .running || $0.status == .loading })
                XCTAssertTrue(saved.isValid)
                try routing.selectComparisonSide(b, side: 1, for: thread, library: library)
                try ComposerWorkModeSelection.select(.chat, thread: thread, runtime: owners.primary.runtime,
                    store: reopened, routing: routing, library: library)
                XCTAssertFalse(thread.comparisonEnabledStorage == true)
                XCTAssertEqual(record.comparisonState, saved)
            }
            try await owners.shutdown(); try reopened.shutdown()
        } catch { try? await owners.shutdown(); try? reopened.shutdown(); throw error }
    }
}


extension ChatModelRoutingTests {
    @MainActor func testStreamingPresentationCachesInvalidateWithoutAuthorizingActions() async throws {
        try await withModeFixture { f in
            let runtime = f.owners.primary.runtime
            _ = f.routing.presentationModel(for: f.thread, library: f.library)
            ConversationRenderProbe.enabled = true; ConversationRenderProbe.counts = [:]
            defer { ConversationRenderProbe.enabled = false }
            for _ in 0..<100 {
                XCTAssertEqual(f.routing.presentationModel(for: f.thread, library: f.library)?.id, f.a.id)
                XCTAssertEqual(ComposerWorkMode.presentation(thread: f.thread, runtime: runtime, routing: f.routing), .chat)
                XCTAssertNotNil(f.routing.presentationRoute(for: f.thread, library: f.library))
            }
            XCTAssertEqual(ConversationRenderProbe.counts["routing.decode", default: 0], 0)
            XCTAssertEqual(ConversationRenderProbe.counts["routing.model", default: 0], 0)
            XCTAssertEqual(ConversationRenderProbe.counts["persistence.thread", default: 0], 0)
            let changed = expectation(description: "Observed saved selection changes presentation")
            withObservationTracking {
                _ = f.routing.presentationModel(for: f.thread, library: f.library)
            } onChange: { changed.fulfill() }
            let previous = try f.routing.route(for: f.thread, library: f.library)
            try f.routing.select(f.b, use: .single, for: f.thread)
            await fulfillment(of: [changed], timeout: 1)
            XCTAssertEqual(f.routing.presentationModel(for: f.thread, library: f.library)?.id, f.b.id)
            XCTAssertThrowsError(try f.routing.validate(previous, thread: f.thread, library: f.library))
            await f.library.scan()
            _ = f.routing.presentationModel(for: f.thread, library: f.library)
            XCTAssertEqual(ConversationRenderProbe.counts["presentation.model", default: 0], 2)
            f.thread.agentMode = true
            XCTAssertEqual(ComposerWorkMode.presentation(thread: f.thread, runtime: runtime, routing: f.routing), .agent)
            f.thread.agentMode = false; f.thread.councilEnabled = true
            XCTAssertEqual(ComposerWorkMode.presentation(thread: f.thread, runtime: runtime, routing: f.routing), .council)
            for apps in [f.owners.primary.runtime.computerApps, f.owners.secondary.runtime.computerApps] {
                try apps.allow(f.app, for: f.thread.runtimeDescriptor)
                XCTAssertEqual(ComposerWorkMode.presentation(thread: f.thread, runtime: runtime, routing: f.routing), .computer)
                try apps.revoke(for: f.thread.runtimeDescriptor)
                XCTAssertEqual(ComposerWorkMode.presentation(thread: f.thread, runtime: runtime, routing: f.routing), .council)
            }
            f.thread.modelChoiceData = Data("invalid".utf8)
            XCTAssertNil(f.routing.presentationModel(for: f.thread, library: f.library))
            XCTAssertNil(f.routing.presentationRoute(for: f.thread, library: f.library))
            XCTAssertThrowsError(try f.routing.model(for: f.thread, library: f.library))
        }
    }

    @MainActor func testPresentationOwnerUsesExactReadableIdentityWhileStrictResolutionStillFetches() throws {
        let (store, thread) = try fixture()
        let controller = ChatController(persistence: store.persistence)
        controller.activeThreadReference = try store.persistence.reference(to: thread, operation: "test presentation owner")
        XCTAssertTrue(controller.ownsPresentation(of: thread))
        let (_, foreign) = try fixture(); foreign.id = thread.id
        XCTAssertFalse(controller.ownsPresentation(of: foreign))
        ConversationRenderProbe.enabled = true; ConversationRenderProbe.counts = [:]
        defer { ConversationRenderProbe.enabled = false }
        for _ in 0..<100 { XCTAssertTrue(controller.ownsPresentation(of: thread)) }
        XCTAssertEqual(ConversationRenderProbe.counts["persistence.thread", default: 0], 0)
        XCTAssertTrue(controller.activeThread === thread)
        XCTAssertEqual(ConversationRenderProbe.counts["persistence.thread", default: 0], 1)
        thread.modelContext?.delete(thread)
        XCTAssertFalse(controller.ownsPresentation(of: thread))
        XCTAssertNil(controller.activeThread)
        controller.activeThreadReference = nil
        XCTAssertFalse(controller.ownsPresentation(of: foreign))
    }
}

extension ChatModelRoutingTests {
    @MainActor private func withBuild293DocumentsTransition(
        _ body: (ChatStore, DualModelRuntimeOwners, ChatModelRouting, ModelLibrary,
                 KnowledgeApplicationCoordinator, DiscoveredModel, ChatThread) async throws -> Void
    ) async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("DocumentsTransition-\(UUID())")
        let source = root.appendingPathComponent("source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        try "The archive code is ARCHIVE-719.".write(to: source.appendingPathComponent("notes.txt"), atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ChatStore(unavailableReason: "Documents conversation transition fixture")
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        do {
            let answer = model("documents-transition-answer", capabilities: .init(contextWindow: 8192))
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: MetadataCatalog(models: [answer]))
            await library.scan(); library.selectedModelID = answer.id
            let routing = ChatModelRouting(owners: owners, store: store)
            routing.installControllerAdmission(library: library)
            let application = try KnowledgeApplicationCoordinator(store: store, owners: owners, routing: routing,
                library: library, localDirectory: nil)
            let documents = try store.createThread(mode: .temporary)
            documents.userMemoryEnabled = false; documents.projectMemoryEnabled = false; documents.agentInstructionsEnabled = false
            try routing.select(answer, use: .retrievalText, for: documents)
            try application.selectFolder(source, chat: documents.runtimeDescriptor.identity)
            try await application.prepareSubmission(for: documents, hasDocumentContext: false)
            owners.primary.runtime.engine._installLoadedMetadataForTesting(answer, tokensPerSecond: 1,
                simulatesLoadedContainer: true)
            try await body(store, owners, routing, library, application, answer, documents)
            try await owners.shutdown(); try store.shutdown()
        } catch {
            try? await owners.shutdown(); try? store.shutdown(); throw error
        }
    }

    @MainActor func testBuild293DocumentsNaturalFinishAllowsNewChatSubmissionWithoutManualUnload() async throws {
        let defaults = UserDefaults.standard
        let previousArguments = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(previousArguments, forName: UserDefaults.argumentDomain) }
        var arguments = previousArguments
        // Select the existing ordinary full-history route for this synthetic
        // producer. Default cached ChatSession requires a real model container.
        arguments[AppSettings.speculativeDecodingKey] = true
        defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
        XCTAssertTrue(AppSettings.speculativeDecoding)
        try await withBuild293DocumentsTransition { store, owners, routing, library, application, answer, documents in
            let runtime = owners.primary.runtime, controller = owners.primary.controller, engine = runtime.engine
            var documentCalls = 0
            engine._installMLXFullHistoryTestingRuntime { system, _, tools in
                documentCalls += 1
                XCTAssertTrue(system.contains("ARCHIVE-719")); XCTAssertTrue(tools.isEmpty)
                return AsyncThrowingStream { $0.yield(.chunk("ARCHIVE-719 [K1]")); $0.finish() }
            }
            XCTAssertTrue(controller.send(prompt: "What is the archive code?", images: [], videos: [], docs: [],
                thread: documents, runtime: runtime))
            _ = try await runtime.wait(for: XCTUnwrap(controller.activeHandle))
            XCTAssertEqual(documentCalls, 1)
            XCTAssertTrue(owners.isLexicalRetrievalMode)
            let savedDocumentsChoice = documents.modelChoiceData
            let savedKnowledge = try application.state(documents.runtimeDescriptor.identity)
            XCTAssertNotNil(savedKnowledge.generation)
            XCTAssertNotNil(documents.sortedMessages.last?.knowledgeCitationData)

            // ContentView's New Chat creates this fresh registered owner. Follow
            // ConversationView's real prepare → route validation → load → send.
            let chat = try store.createThread(mode: .temporary, intent: .chat)
            chat.userMemoryEnabled = false; chat.projectMemoryEnabled = false; chat.agentInstructionsEnabled = false
            let stamp = try routing.route(for: chat, library: library)
            try await application.prepareSubmission(for: chat, hasDocumentContext: false)
            var ordinaryCalls = 0
            engine._installMLXFullHistoryTestingRuntime { system, _, tools in
                ordinaryCalls += 1
                XCTAssertFalse(system.contains("ARCHIVE-719"), "The new owner must not inherit Documents source context")
                XCTAssertTrue(tools.isEmpty)
                return AsyncThrowingStream { $0.yield(.chunk("Ordinary chat is ready.")); $0.finish() }
            }
            let accepted = try await ComposerSubmissionCoordinator().submit(model: answer,
                loadedModelIdentifier: { engine.isModelLoaded ? engine.loadedModel?.id : nil },
                loadedRuntimeMatches: { engine.loadedModel?.hasSameRuntime(as: answer) == true },
                load: { engine._installLoadedMetadataForTesting($0, tokensPerSecond: 1, simulatesLoadedContainer: true) },
                unload: { try await runtime.unload() },
                isCurrent: { (try? routing.validate(stamp, thread: chat, library: library)) != nil },
                isRuntimeAvailable: { !runtime.runtimeOperationActive && !runtime.runSupervisor.hasActiveRun && !controller.isGenerating },
                validateSelection: { try routing.validateLoading(stamp, thread: chat, library: library) },
                validate: { try routing.validateLoaded(stamp, thread: chat, library: library) },
                send: { controller.send(prompt: "Say that ordinary chat is ready.", images: [], videos: [], docs: [], thread: chat, runtime: runtime) })
            XCTAssertTrue(accepted)
            _ = try await runtime.wait(for: XCTUnwrap(controller.activeHandle))
            XCTAssertEqual(ordinaryCalls, 1)
            XCTAssertEqual(chat.sortedMessages.last?.parsedThinking.answer, "Ordinary chat is ready.")
            XCTAssertFalse(owners.isRetrievalTextMode)
            XCTAssertEqual(owners.admission.reservedBytes, 0)
            XCTAssertFalse(owners.admission.hasAuxiliaryReservation)
            XCTAssertNil(chat.modelChoiceData)
            XCTAssertEqual(documents.modelChoiceData, savedDocumentsChoice)
            XCTAssertEqual(try application.state(documents.runtimeDescriptor.identity), savedKnowledge)

            // Returning to the preserved saved Documents route must configure
            // retrieval normally, without rewriting its source/index or choice.
            try await application.prepareSubmission(for: documents, hasDocumentContext: false)
            XCTAssertTrue(owners.isLexicalRetrievalMode)
            XCTAssertEqual(documents.modelChoiceData, savedDocumentsChoice)
            XCTAssertEqual(try application.state(documents.runtimeDescriptor.identity), savedKnowledge)
        }
    }

    @MainActor func testBuild293NewChatTransitionDoesNotCancelActiveDocumentsRun() async throws {
        try await withBuild293DocumentsTransition { store, owners, _, _, application, answer, documents in
            let runtime = owners.primary.runtime
            let chat = try store.createThread(mode: .temporary, intent: .chat)
            let savedDocumentsChoice = documents.modelChoiceData
            var cancellations = 0
            let held = try runtime.startRun(operation: { _ in
                try await Task.sleep(for: .seconds(600))
            }, onCancel: { _ in cancellations += 1 })
            do {
                try await application.prepareSubmission(for: chat, hasDocumentContext: false)
                XCTFail("An ordinary chat transition bypassed the active Documents owner")
            } catch { XCTAssertEqual(error as? KnowledgeError, .busy) }
            XCTAssertFalse(application.canPrepareForOrdinaryConversation)
            XCTAssertThrowsError(try application.validateComposerSelection(.chat, model: answer, for: documents)) {
                XCTAssertEqual($0 as? ChatModelRoutingError, .busy)
            }
            XCTAssertEqual(runtime.runSupervisor.currentRunID, held.id)
            XCTAssertEqual(cancellations, 0)
            XCTAssertTrue(owners.isLexicalRetrievalMode)
            XCTAssertEqual(documents.modelChoiceData, savedDocumentsChoice)
            XCTAssertNil(chat.modelChoiceData)
            try await runtime.cancelCurrentRunAndWait()
            XCTAssertFalse(runtime.runSupervisor.hasActiveRun)
        }
    }

    @MainActor func testBuild293DocumentsModeReadinessIsReadOnlyAndChatActionJoinsOwnerExit() async throws {
        try await withBuild293DocumentsTransition { store, owners, routing, library, application, answer, documents in
            let runtime = owners.primary.runtime
            let sibling = try store.createThread(mode: .temporary)
            let savedChoice = documents.modelChoiceData, savedKnowledge = try application.state(documents.runtimeDescriptor.identity)
            let revision = routing.revision
            XCTAssertTrue(application.canPrepareForOrdinaryConversation)
            try application.validateComposerSelection(.chat, model: answer, for: documents)
            try application.validateComposerSelection(.council, model: answer, for: sibling)
            XCTAssertEqual(routing.revision, revision)
            XCTAssertEqual(documents.modelChoiceData, savedChoice)
            XCTAssertNil(sibling.modelChoiceData)
            XCTAssertEqual(try application.state(documents.runtimeDescriptor.identity), savedKnowledge)
            XCTAssertTrue(owners.isLexicalRetrievalMode)
            XCTAssertEqual(runtime.engine.loadedModel?.id, answer.id)
            // Menu readiness does not grant a model route across the live fence.
            XCTAssertThrowsError(try owners.validateModelRouteChange(slot: .primary,
                chat: documents.runtimeDescriptor.identity, model: answer, allowsConcurrentText: false)) {
                XCTAssertEqual($0 as? ManagedModelMemoryError, .staleLease)
            }

            try await application.selectComposerMode(.chat, for: documents, runtime: runtime)
            XCTAssertFalse(owners.isRetrievalTextMode)
            XCTAssertTrue(runtime.engine.isModelLifecycleFullyReleased)
            XCTAssertFalse(runtime.runSupervisor.hasActiveRun)
            XCTAssertEqual(owners.admission.reservedBytes, 0)
            XCTAssertFalse(owners.admission.hasAuxiliaryReservation)
            XCTAssertEqual(try routing.choice(for: documents)?.use, .single)
            XCTAssertEqual(ComposerWorkMode.current(thread: documents, runtime: runtime, routing: routing), .chat)
            XCTAssertNil(sibling.modelChoiceData)
            XCTAssertEqual(try application.state(documents.runtimeDescriptor.identity), savedKnowledge)
            try routing.validateLoading(routing.route(for: documents, library: library), thread: documents, library: library)
        }
    }

    @MainActor func testBuild293SelectedOrdinaryChatReleasesIdleDocumentsWithoutRewritingEitherRoute() async throws {
        try await withBuild293DocumentsTransition { store, owners, routing, _, application, answer, documents in
            let chat = try store.createThread(mode: .temporary, intent: .chat)
            let savedChoice = documents.modelChoiceData, savedKnowledge = try application.state(documents.runtimeDescriptor.identity)
            // A mixed split still exposes its Documents pane. Automatic idle
            // preparation must not tear down that pane's just-prepared owner.
            try await application.prepareConversationSelection(for: [documents, chat])
            XCTAssertTrue(owners.isLexicalRetrievalMode)
            XCTAssertEqual(owners.primary.runtime.engine.loadedModel?.id, answer.id)
            XCTAssertEqual(documents.modelChoiceData, savedChoice)
            XCTAssertNil(chat.modelChoiceData)
            XCTAssertEqual(try application.state(documents.runtimeDescriptor.identity), savedKnowledge)
            // The shell calls this same preparation after publishing selection.
            try await application.prepareConversationSelection(for: [chat])
            XCTAssertFalse(owners.isRetrievalTextMode)
            XCTAssertTrue(owners.primary.runtime.engine.isModelLifecycleFullyReleased)
            XCTAssertEqual(documents.modelChoiceData, savedChoice)
            XCTAssertNil(chat.modelChoiceData)
            XCTAssertEqual(try application.state(documents.runtimeDescriptor.identity), savedKnowledge)
            try await application.prepareSubmission(for: documents, hasDocumentContext: false)
            try await application.prepareConversationSelection(for: [documents])
            XCTAssertTrue(owners.isLexicalRetrievalMode)
            XCTAssertEqual(try routing.choice(for: documents)?.use, .retrievalText)
            XCTAssertEqual(try application.state(documents.runtimeDescriptor.identity), savedKnowledge)
        }
    }
}
