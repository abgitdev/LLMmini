import Foundation
import XCTest
@testable import LLMini

final class KnowledgeRoutingTests: XCTestCase {
    private final class PreviewGate: @unchecked Sendable {
        private let lock = NSLock()
        private var armed = false
        let entered: XCTestExpectation
        let release = DispatchSemaphore(value: 0)
        init(entered: XCTestExpectation) { self.entered = entered }
        func arm() { lock.withLock { armed = true } }
        func observe(_ event: String) throws {
            let shouldWait = lock.withLock {
                guard event == "read", armed else { return false }
                armed = false; return true
            }
            if shouldWait {
                entered.fulfill(); _ = release.wait(timeout: .now() + 10)
                try Task.checkCancellation()
            }
        }
    }

    @MainActor func testBuild293ApplicationOwnsPreviewJoinAndBlocksNewAdmissionUntilItFinishes() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("KnowledgePreviewOwner-\(UUID())")
        let source = root.appendingPathComponent("source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        let file = source.appendingPathComponent("notes.txt")
        try "Exact preview fact.".write(to: file, atomically: true, encoding: .utf8)
        let store = try ChatStore(unavailableReason: "Owned preview lifecycle fixture")
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: []))
        let routing = ChatModelRouting(owners: owners, store: store)
        let gate = PreviewGate(entered: expectation(description: "owned preview read entered"))
        defer { gate.release.signal() }
        let app = try KnowledgeApplicationCoordinator(store: store, owners: owners, routing: routing,
            library: library, localDirectory: nil, observeSourceWork: { try gate.observe($0) })
        do {
            let thread = try store.createThread(mode: .temporary), chat = thread.runtimeIdentity
            try app.selectFolder(source, chat: chat)
            try await app.refresh(chat: chat)
            let access = try app.coordinator.access(for: chat)
            let receipt = try await app.coordinator.retrieveLexical("preview fact", runID: UUID(), access: access)
            let reference = try KnowledgeCitationReference(receipt: receipt)
            // Metadata-only fixture change exercises a cold read without
            // changing the stored source bytes or source mtime identity.
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
            gate.arm()
            let preview = Task { try await app.preview(reference: reference, citationID: "K1", for: chat) }
            await fulfillment(of: [gate.entered], timeout: 5)
            XCTAssertTrue(app.hasActiveWork)
            let joining = expectation(description: "preview cancellation join started")
            let join = Task { joining.fulfill(); await app.cancelAndJoin(ifChat: [chat]) }
            await fulfillment(of: [joining], timeout: 5)
            do { _ = try await app.preview(reference: reference, citationID: "K1", for: chat); XCTFail("New preview entered during cancellation join") }
            catch { XCTAssertEqual(error as? KnowledgeError, .busy) }
            gate.release.signal()
            await join.value
            do { _ = try await preview.value; XCTFail("Cancelled owned preview published") }
            catch { XCTAssertTrue(error is CancellationError) }
            XCTAssertFalse(app.hasActiveWork)
            app.suspendUpdateAdmission()
            do { _ = try await app.preview(reference: reference, citationID: "K1", for: chat); XCTFail("Preview bypassed update admission") }
            catch { XCTAssertEqual(error as? KnowledgeError, .busy) }
            app.resumeUpdateAdmission()
            if case .text(let text, _) = try await app.preview(reference: reference, citationID: "K1", for: chat) {
                XCTAssertEqual(text, "Exact preview fact.")
            } else { XCTFail("Wrong resumed preview") }
            XCTAssertFalse(app.hasActiveWork)
            try await owners.shutdown(); try store.shutdown()
            try FileManager.default.removeItem(at: root)
        } catch {
            gate.release.signal(); await app.cancelAndJoin()
            try? await owners.shutdown(); try? store.shutdown()
            throw error
        }
    }

    @MainActor func testBuild293CancelledSendStopsWaitingWhileIndependentPreviewRemainsBlocked() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("KnowledgeCancelledSendWait-\(UUID())")
        let source = root.appendingPathComponent("source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        let file = source.appendingPathComponent("notes.txt")
        try "Exact preview fact.".write(to: file, atomically: true, encoding: .utf8)
        let store = try ChatStore(unavailableReason: "Cancelled Send preview waiter fixture")
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        let model = DiscoveredModel(inspection: .init(canonicalURL: root.appendingPathComponent("metadata-only-model"),
            format: .mlxSafetensors, architecture: "fixture-native", kind: .llm,
            capabilities: .init(contextWindow: 8192), weightLayout: .single("model.safetensors"), sizeBytes: 1,
            incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: [model]))
        await library.scan()
        let routing = ChatModelRouting(owners: owners, store: store)
        let gate = PreviewGate(entered: expectation(description: "independent preview read blocked"))
        defer { gate.release.signal() }
        let app = try KnowledgeApplicationCoordinator(store: store, owners: owners, routing: routing,
            library: library, localDirectory: nil, observeSourceWork: { try gate.observe($0) })
        do {
            let thread = try store.createThread(mode: .temporary), chat = thread.runtimeIdentity
            try routing.select(model, use: .retrievalText, for: thread)
            try app.selectFolder(source, chat: chat)
            try await app.refresh(chat: chat)
            let access = try app.coordinator.access(for: chat)
            let receipt = try await app.coordinator.retrieveLexical("preview fact", runID: UUID(), access: access)
            let reference = try KnowledgeCitationReference(receipt: receipt)
            let permissions = (try FileManager.default.attributesOfItem(atPath: file.path)[.posixPermissions] as? NSNumber)?.intValue ?? 0o600
            try FileManager.default.setAttributes([.posixPermissions: permissions ^ 0o100], ofItemAtPath: file.path)
            gate.arm()
            let preview = Task { try await app.preview(reference: reference, citationID: "K1", for: chat) }
            await fulfillment(of: [gate.entered], timeout: 5)
            let send = Task { try await app.prepareSubmission(for: thread, hasDocumentContext: false) }
            for _ in 0..<200 where app._previewCompletionWaiterCountForTesting == 0 {
                try await Task.sleep(nanoseconds: 5_000_000)
            }
            XCTAssertEqual(app._previewCompletionWaiterCountForTesting, 1,
                "The real Send setup route must have entered the preview completion wait")
            let finished = expectation(description: "cancelled Send wait finished independently")
            send.cancel()
            let observer = Task { @MainActor in
                do { try await send.value; XCTFail("Cancelled Send configured a model") }
                catch { XCTAssertTrue(error is CancellationError) }
                finished.fulfill()
            }
            await fulfillment(of: [finished], timeout: 2)
            XCTAssertEqual(app._previewCompletionWaiterCountForTesting, 0)
            XCTAssertTrue(app.hasActiveWork, "Cancelling Send must leave the independent preview owned and running")
            XCTAssertFalse(owners.isRetrievalTextMode)
            gate.release.signal()
            _ = try await preview.value
            await observer.value
            XCTAssertFalse(app.hasActiveWork)
            try await owners.shutdown(); try store.shutdown()
            try FileManager.default.removeItem(at: root)
        } catch {
            gate.release.signal(); await app.cancelAndJoin()
            try? await owners.shutdown(); try? store.shutdown()
            throw error
        }
    }

    private struct Catalog: ModelCatalogScanning {
        let models: [DiscoveredModel]
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: models) }
    }
    @MainActor func testSavedRetrievalChoiceRefusesBeforeComposerLoadsLegacyModel() async throws {
        let store = try ChatStore(unavailableReason: "Owned RAM retrieval routing fixture")
        let thread = try store.createThread(mode: .temporary)
        let model = DiscoveredModel(name: "Metadata only", inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/fixture/knowledge-answer"), format: .mlxSafetensors,
            architecture: "qwen3_5", kind: .llm, capabilities: .init(), weightLayout: .single("model.safetensors"),
            sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        try store.saveModelChoice(.init(model: model, use: .retrievalText), for: thread, commit: {})
        let root = TestFixtureDirectory.root.appendingPathComponent("KnowledgeRouting-\(UUID())")
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        do {
            let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: [model]))
            await library.scan()
            let routing = ChatModelRouting(owners: owners, store: store); routing.restoreRoutes()
            let stamp = try routing.route(for: thread, library: library)
            XCTAssertEqual(stamp.laneID, owners.primary.id)
            var loads = 0, sends = 0
            do {
                _ = try await ComposerSubmissionCoordinator().submit(model: model, loadedModelIdentifier: { nil },
                    load: { _ in loads += 1 }, isCurrent: { true },
                    validateSelection: { try routing.validateLoading(stamp, thread: thread, library: library) },
                    send: { sends += 1; return true })
                XCTFail("Saved preference loaded outside explicit accounted mode")
            } catch { XCTAssertEqual(error as? ChatModelRoutingError, .knowledgeNeedsSetup) }
            XCTAssertEqual(loads, 0); XCTAssertEqual(sends, 0)
            XCTAssertFalse(owners.isRetrievalTextMode); XCTAssertFalse(owners.primary.runtime.engine.isModelLoaded)
            XCTAssertEqual(try store.modelChoice(for: thread)?.use, .retrievalText)
            try await owners.shutdown(); try store.shutdown()
        } catch { try await owners.shutdown(); try store.shutdown(); throw error }
    }
    @MainActor func testNilAndVersionOneChoicesDoNotSilentlyAcquireKnowledgeMode() throws {
        let store = try ChatStore(unavailableReason: "Owned RAM choice compatibility")
        let chat = try store.createThread(mode: .temporary)
        XCTAssertNil(try store.modelChoice(for: chat))
        for use in ["single", "concurrentText"] {
            let json = "{\"schemaVersion\":1,\"modelIdentifier\":\"/fixture/answer\",\"format\":\"mlxSafetensors\",\"revision\":\"\(UUID())\",\"use\":\"\(use)\"}"
            // Round-trip the format's actual raw value rather than inventing an alias.
            var object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any])
            object["format"] = ModelPackageFormat.mlxSafetensors.rawValue
            let choice = try XCTUnwrap(ChatModelChoice.decode(JSONSerialization.data(withJSONObject: object)))
            XCTAssertNotEqual(choice.use, .retrievalText)
            XCTAssertEqual(choice.schemaVersion, 1)
            XCTAssertEqual(Set(try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(choice)) as? [String: Any]).keys),
                ["schemaVersion", "modelIdentifier", "format", "revision", "use"])
        }
        try store.shutdown()
    }
}

extension KnowledgeRoutingTests {
    @MainActor func testBuild293DocumentsNaturalEndPreservesUnfinishedReasoning() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("DocumentsReasoningEnd-\(UUID())")
        let source = root.appendingPathComponent("source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        try "The archive access code is ARCHIVE-719.".write(to: source.appendingPathComponent("notes.txt"), atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ChatStore(unavailableReason: "Documents reasoning finalization fixture")
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        let model = DiscoveredModel(inspection: .init(canonicalURL: root.appendingPathComponent("metadata-only-model"),
            format: .mlxSafetensors, architecture: "fixture-native", kind: .llm,
            capabilities: .init(contextWindow: 8192), weightLayout: .single("model.safetensors"), sizeBytes: 1,
            incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: [model]))
        await library.scan()
        let routing = ChatModelRouting(owners: owners, store: store); routing.installControllerAdmission(library: library)
        let app = try KnowledgeApplicationCoordinator(store: store, owners: owners, routing: routing, library: library, localDirectory: nil)
        let unfinished = "<think>The source contains ARCHIVE-719; I still need to compose the answer."
        let complete = "<think>Checked the source.</think>The archive code is ARCHIVE-719 [K1]."
        do {
            let engine = owners.primary.runtime.engine
            for (thinking, generated, expectedAnswer) in [
                (true, unfinished, ""),
                (false, unfinished, String(unfinished.dropFirst("<think>".count))),
                (true, complete, "The archive code is ARCHIVE-719 [K1]."),
            ] {
                let thread = try store.createThread(mode: .temporary)
                thread.thinkingEnabled = thinking; thread.maxTokens = 4096
                thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
                try routing.select(model, use: .retrievalText, for: thread)
                try app.selectFolder(source, chat: thread.runtimeDescriptor.identity)
                try await app.refresh(chat: thread.runtimeDescriptor.identity)
                try owners.enterRetrievalTextMode(answerModel: model)
                engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
                var producers = 0
                engine._installMLXFullHistoryTestingRuntime { system, _, tools in
                    producers += 1
                    XCTAssertTrue(system.contains("ARCHIVE-719")); XCTAssertTrue(tools.isEmpty)
                    // End the real Documents consumer naturally, without a
                    // cancellation marker or a synthetic closing thought tag.
                    return AsyncThrowingStream { $0.yield(.chunk(generated)); $0.finish() }
                }
                XCTAssertTrue(owners.primary.controller.send(prompt: "What is the archive access code?", images: [], videos: [], docs: [],
                    thread: thread, runtime: owners.primary.runtime))
                let handle = try XCTUnwrap(owners.primary.controller.activeHandle)
                _ = try await owners.primary.runtime.wait(for: handle)
                let assistant = try XCTUnwrap(thread.sortedMessages.last(where: { $0.role == "assistant" }))
                XCTAssertEqual(producers, 1)
                XCTAssertNotNil(assistant.knowledgeCitationData)
                XCTAssertEqual(assistant.parsedThinking.answer, expectedAnswer)
                XCTAssertEqual(thread.thinkingEnabled, thinking); XCTAssertEqual(thread.maxTokens, 4096)
                if thinking && generated == unfinished {
                    XCTAssertEqual(assistant.content, unfinished, "Natural completion must preserve the model's unfinished thought channel")
                    XCTAssertEqual(AssistantReasoningText.value(assistant.content), String(unfinished.dropFirst("<think>".count)))
                    XCTAssertFalse(assistant.parsedThinking.isThinkingFinished)
                    XCTAssertFalse(AssistantTranscriptPresentationPolicy.showsFooter(answer: assistant.parsedThinking.answer, isActiveAgentRun: false))
                }
                try await app.disable()
                XCTAssertFalse(owners.isRetrievalTextMode)
                XCTAssertTrue(engine.isModelLifecycleFullyReleased)
            }
            try await owners.shutdown(); try store.shutdown()
        } catch { try? await owners.shutdown(); try? store.shutdown(); throw error }
    }

    @MainActor func testBuild293DocumentsChoicePreservesAutomaticAndExplicitOutputSettings() throws {
        let store = try ChatStore(unavailableReason: "Build293 Documents chosen settings")
        let thread = try store.createThread(mode: .temporary)
        let model = DiscoveredModel(inspection: .init(canonicalURL: URL(fileURLWithPath: "/fixture/documents-output"), format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm, capabilities: .init(), weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        for maximum in [0, 4096] {
            thread.maxTokens = maximum; thread.thinkingEnabled = true
            try store.saveModelChoice(.init(model: model, use: .retrievalText), for: thread, commit: {})
            XCTAssertEqual(thread.maxTokens, maximum); XCTAssertTrue(thread.thinkingEnabled)
        }
        try store.shutdown()
    }
}

extension KnowledgeRoutingTests {
    @MainActor func testBuild293LexicalDocumentsUseOrdinaryAdmissionAndPreserveChosenAnswerSettings() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("LexicalRoute-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let source = root.appendingPathComponent("source"), facts = try Build293DocumentsFixture.write(to: source)
        let store = try ChatStore(unavailableReason: "Lexical ordinary routing fixture")
        let owners = try DualModelRuntimeOwners(store: store, appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")), appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")), sharedMemoryStore: PersistentMemoryStore())
        let model = DiscoveredModel(inspection: .init(canonicalURL: root.appendingPathComponent("metadata-only-model"), format: .mlxSafetensors, architecture: "fixture-any-native-architecture", kind: .llm, capabilities: .init(contextWindow: 8192), weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: [model]))
        await library.scan()
        let routing = ChatModelRouting(owners: owners, store: store); routing.installControllerAdmission(library: library)
        let app = try KnowledgeApplicationCoordinator(store: store, owners: owners, routing: routing, library: library, localDirectory: nil)
        let thread = try store.createThread(mode: .temporary)
        thread.thinkingEnabled = true; thread.maxTokens = 0
        thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
        do {
            // No ManagedModelMemoryPlan profile, second-model budget or package
            // read is needed to select or run a lexical answer model.
            try routing.select(model, use: .retrievalText, for: thread)
            try app.selectFolder(source, chat: thread.runtimeDescriptor.identity)
            try await app.refresh(chat: thread.runtimeDescriptor.identity)
            try owners.enterRetrievalTextMode(answerModel: model)
            XCTAssertTrue(owners.isLexicalRetrievalMode); XCTAssertNil(owners.sharedContextTokens)
            XCTAssertEqual(owners.admission.reservedBytes, 0)
            let engine = owners.primary.runtime.engine
            engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
            XCTAssertFalse(engine.usesManagedTextGeneration)
            var producers = 0
            engine._installMLXFullHistoryTestingRuntime { system, _, tools in
                producers += 1; XCTAssertTrue(tools.isEmpty)
                for code in facts.values { XCTAssertTrue(system.contains(code)) }
                return AsyncThrowingStream { $0.yield(.chunk("Verified lexical answer [K1]")); $0.finish() }
            }
            XCTAssertTrue(owners.primary.controller.send(prompt: "archive access code", images: [], videos: [], docs: [], thread: thread, runtime: owners.primary.runtime))
            let handle = try XCTUnwrap(owners.primary.controller.activeHandle)
            _ = try await owners.primary.runtime.wait(for: handle)
            XCTAssertEqual(producers, 1); XCTAssertTrue(thread.thinkingEnabled); XCTAssertEqual(thread.maxTokens, 0)
            XCTAssertEqual(try app.state(thread.runtimeDescriptor.identity).receipts.last?.hits.count, 5)
            XCTAssertEqual(owners.admission.reservedBytes, 0); XCTAssertFalse(owners.admission.hasAuxiliaryReservation)
            var dispatches = 0
            engine._installMLXFullHistoryTestingRuntime { _, _, _ in dispatches += 1; return AsyncThrowingStream { $0.finish() } }
            do {
                _ = try await engine.fullHistoryChatPassStream(system: "fixture", messages: [.user("fixture")], parameters: ChatRunSettings(thread: thread).parameters, thinkingEnabled: true, reasoningStrength: .medium,
                    validatePreparedInput: {}, validateSourceImmediatelyBeforeDispatch: { throw KnowledgeError.stale })
                XCTFail("A changed lexical source reached dispatch")
            } catch { XCTAssertEqual(error as? KnowledgeError, .stale) }
            XCTAssertEqual(dispatches, 0)
            await engine.finishAgentPass(cancel: true)
            try await owners.primary.runtime.unload(); try await app.disable()
            XCTAssertFalse(owners.isRetrievalTextMode)
            try await owners.shutdown(); try store.shutdown()
        } catch { try? await owners.shutdown(); try? store.shutdown(); throw error }
    }
}

extension KnowledgeRoutingTests {
    @MainActor func testBuild293OwnerDocumentsFirstSendIndexesLexicallyAndReadsAttachment() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("OwnerDocumentsFirstSend-\(UUID())")
        let source = root.appendingPathComponent("source")
        try FileManager.default.createDirectory(at: source, withIntermediateDirectories: true)
        try "The document's access code is OWNER-434.".write(to: source.appendingPathComponent("notes.txt"), atomically: true, encoding: .utf8)
        let attachment = root.appendingPathComponent("attached.txt")
        try "The attached document's access code is ATTACHED-434.".write(to: attachment, atomically: true, encoding: .utf8)
        let store = try ChatStore(unavailableReason: "Owner Documents first-send fixture")
        let owners = try DualModelRuntimeOwners(store: store, appSkillLibrary: AppSkillLibrary(rootURL: root.appendingPathComponent("skills")), appPersonaLibrary: AppPersonaLibrary(storageRootURL: root.appendingPathComponent("personas")), sharedMemoryStore: PersistentMemoryStore())
        let model = DiscoveredModel(inspection: .init(canonicalURL: root.appendingPathComponent("metadata-only-model"), format: .mlxSafetensors, architecture: "fixture-native", kind: .llm, capabilities: .init(contextWindow: 8192), weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: [model]))
        await library.scan()
        let routing = ChatModelRouting(owners: owners, store: store); routing.installControllerAdmission(library: library)
        let app = try KnowledgeApplicationCoordinator(store: store, owners: owners, routing: routing, library: library, localDirectory: nil)
        do {
            let engine = owners.primary.runtime.engine
            for attached in [false, true] {
                let thread = try store.createThread(mode: .temporary)
                thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
                try ComposerWorkModeSelection.select(.documents, thread: thread, runtime: owners.primary.runtime, store: store, routing: routing, library: library)
                XCTAssertTrue(try app.needsSourceFolder(for: thread.runtimeDescriptor.identity))
                if !attached {
                    do {
                        try await app.prepareSubmission(for: thread, hasDocumentContext: false)
                        XCTFail("A source-less send must request a folder or attachment")
                    } catch { XCTAssertEqual(error as? KnowledgeError, .unavailable) }
                    XCTAssertFalse(owners.isRetrievalTextMode)
                    try app.selectFolder(source, chat: thread.runtimeDescriptor.identity)
                }
                XCTAssertNil(try app.state(thread.runtimeDescriptor.identity).generation)
                XCTAssertNil(try app.state(thread.runtimeDescriptor.identity).encoderSelection)
                try await app.prepareSubmission(for: thread, hasDocumentContext: attached)
                XCTAssertTrue(owners.isLexicalRetrievalMode)
                var calls = 0
                engine._installMLXFullHistoryTestingRuntime { [weak controller = owners.primary.controller] system, messages, _ in
                    calls += 1
                    let input = system + messages.map(\.content).joined(separator: "\n")
                    XCTAssertTrue(input.contains(attached ? "ATTACHED-434" : "OWNER-434"))
                    if !attached { XCTAssertEqual(controller?.runActivity?.state, .preparingFiles(.indexing(1))) }
                    return AsyncThrowingStream { $0.yield(.chunk(attached ? "ATTACHED-434" : "OWNER-434 [K1]")); $0.finish() }
                }
                let stamp = try routing.route(for: thread, library: library)
                let accepted = try await ComposerSubmissionCoordinator().submit(model: model,
                    loadedModelIdentifier: { engine.isModelLoaded ? engine.loadedModel?.id : nil },
                    loadedRuntimeMatches: { engine.loadedModel?.hasSameRuntime(as: model) == true },
                    load: { engine._installLoadedMetadataForTesting($0, tokensPerSecond: 1, simulatesLoadedContainer: true) },
                    isCurrent: { (try? routing.validate(stamp, thread: thread, library: library)) != nil },
                    validateSelection: { try routing.validateLoading(stamp, thread: thread, library: library) },
                    validate: { try routing.validateLoaded(stamp, thread: thread, library: library) },
                    send: {
                        owners.primary.controller.send(prompt: "Прочитай этот документ.", images: [], videos: [], docs: attached ? [attachment] : [], thread: thread, runtime: owners.primary.runtime)
                    })
                XCTAssertTrue(accepted, "Documents must accept an attachment without an encoder or source folder")
                if let handle = owners.primary.controller.activeHandle { _ = try await owners.primary.runtime.wait(for: handle) }
                XCTAssertEqual(calls, 1)
                XCTAssertTrue(thread.sortedMessages.last?.content.contains(attached ? "ATTACHED-434" : "OWNER-434") == true)
                XCTAssertEqual(try app.state(thread.runtimeDescriptor.identity).generation == nil, attached)
                XCTAssertNil(try app.state(thread.runtimeDescriptor.identity).encoderSelection)
                XCTAssertFalse(KnowledgeError.unavailable.localizedDescription.lowercased().contains("encoder"))
                XCTAssertFalse(ChatModelRoutingError.knowledgeNeedsSetup.localizedDescription.lowercased().contains("encoder"))
            }
            try await owners.shutdown(); try store.shutdown()
        } catch { try? await owners.shutdown(); try? store.shutdown(); throw error }
    }
}
