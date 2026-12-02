import Foundation
import SwiftData
import XCTest
@testable import LLMini

@MainActor
final class ChatModeSettingsPersistenceTests: XCTestCase {
    private final class Permissions: ComputerPermissionProviding {
        var state = ComputerPermissionState(screenCapture: true, accessibility: true)
        func currentState() -> ComputerPermissionState { state }
        func requestScreenCapture() -> Bool { state.screenCapture }
        func requestAccessibility() -> Bool { state.accessibility }
    }

    // SwiftData can retain SQLite handles beyond a test scope. Keep these
    // owned fixture files until the external runner has joined the test host.
    @MainActor
    private final class Fixture {
        let directory: URL
        let storeURL: URL
        let store: ChatStore
        let thread: ChatThread
        let permissions = Permissions()
        let firstApp = ComputerAppChoice(bundleIdentifier: "test.first", applicationName: "First App")
        let secondApp = ComputerAppChoice(bundleIdentifier: "test.second", applicationName: "Second App")
        let apps: ComputerAppCoordinator

        init() throws {
            directory = TestFixtureDirectory.root.appendingPathComponent(
                "ChatModeSettings-\(UUID().uuidString)", isDirectory: true
            )
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            storeURL = directory.appendingPathComponent("Chats.store")
            store = try ChatStore(localStoreURL: storeURL)
            thread = try store.createThread(mode: .local)
            thread.modelContext?.autosaveEnabled = false
            let available = [firstApp, secondApp]
            apps = ComputerAppCoordinator(permissions: permissions, appCatalog: { available })
        }

        func savedSnapshot() throws -> ChatSettingsSnapshot {
            let context = ModelContext(try LocalChatStore.makeContainer(at: storeURL))
            let saved = try XCTUnwrap(context.fetch(FetchDescriptor<ChatThread>()).first { $0.id == thread.id })
            return ChatSettingsSnapshot(saved)
        }
    }

#if DEBUG
    func testAgentSelectionWithoutAModelPreservesUnresolvedThinkingAndExplicitChoiceAtomically() throws {
        let fixture = try Fixture()
        fixture.thread.projectPath = fixture.directory.path
        fixture.thread.reasoningStrengthStorage = nil
        fixture.thread.thinkingEnabled = true
        try fixture.store.saveLocalChanges()
        let before = ChatSettingsSnapshot(fixture.thread)
        func choose() throws {
            try ChatModeSettingsPersistence.setPrimaryMode(agent: true, for: fixture.thread, store: fixture.store,
                defaultThinkingOff: true, coordinator: fixture.apps, invalidateSession: {})
        }
        fixture.store.persistence.simulateSaveFailure(operation: "save primary work mode")
        XCTAssertThrowsError(try choose())
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        XCTAssertEqual(try fixture.savedSnapshot(), before)
        try choose()
        XCTAssertNil(fixture.thread.reasoningStrengthStorage,
            "Before model selection, the legacy adapter hint must not freeze a Thinking choice")
        XCTAssertEqual(fixture.thread.reasoningStrength, .medium)
        XCTAssertTrue(fixture.thread.thinkingEnabled)
        XCTAssertEqual(try fixture.savedSnapshot(), ChatSettingsSnapshot(fixture.thread))
        for explicit in [ReasoningStrength.none, .high] {
            fixture.thread.reasoningStrength = explicit
            try fixture.store.saveLocalChanges()
            try choose()
            XCTAssertEqual(fixture.thread.reasoningStrength, explicit)
            XCTAssertEqual(fixture.thread.reasoningStrengthStorage, explicit.rawValue)
            XCTAssertEqual(try fixture.savedSnapshot(), ChatSettingsSnapshot(fixture.thread))
        }
    }

    func testExternalAgentModeClearsLongTaskOnlyAfterAtomicSaveAndKeepsProject() throws {
        let fixture = try Fixture()
        fixture.thread.projectPath = fixture.directory.path
        fixture.thread.automaticLongTaskContinuation = true
        ProjectAccessPolicy.apply(.allowCommands, to: fixture.thread)
        try fixture.store.saveLocalChanges()
        let before = ChatSettingsSnapshot(fixture.thread)
        fixture.store.persistence.simulateSaveFailure(operation: "save primary work mode")
        func choose() throws {
            try ChatModeSettingsPersistence.setPrimaryMode(agent: true, for: fixture.thread,
                store: fixture.store, allowsLongTask: false, coordinator: fixture.apps, invalidateSession: {})
        }
        XCTAssertThrowsError(try choose())
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        XCTAssertEqual(try fixture.savedSnapshot(), before)
        try choose()
        XCTAssertTrue(fixture.thread.agentMode)
        XCTAssertFalse(fixture.thread.automaticLongTaskContinuation)
        XCTAssertEqual(fixture.thread.projectPath, fixture.directory.path)
        XCTAssertEqual(ProjectAccessPolicy.intent(for: fixture.thread), .askBeforeChanges)
        XCTAssertEqual(try fixture.savedSnapshot(), ChatSettingsSnapshot(fixture.thread))
    }

    func testExplicitChatAgentChoiceSavesWholeModeAndNeverRestoresElevatedAccess() throws {
        let fixture = try Fixture()
        fixture.thread.projectPath = fixture.directory.path
        fixture.thread.councilEnabled = true
        ProjectAccessPolicy.apply(.allowCommands, to: fixture.thread)
        try fixture.store.saveLocalChanges()
        let before = ChatSettingsSnapshot(fixture.thread)
        var invalidations = 0
        fixture.store.persistence.simulateSaveFailure(operation: "save primary work mode")
        func select(_ agent: Bool) throws {
            try ChatModeSettingsPersistence.setPrimaryMode(agent: agent, for: fixture.thread,
                store: fixture.store, coordinator: fixture.apps, invalidateSession: { invalidations += 1 })
        }
        XCTAssertThrowsError(try select(false))
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        XCTAssertEqual(try fixture.savedSnapshot(), before)
        XCTAssertEqual(invalidations, 0)
        try select(false)
        XCTAssertFalse(fixture.thread.agentMode)
        XCTAssertFalse(fixture.thread.projectContextEnabled)
        XCTAssertFalse(fixture.thread.councilEnabled)
        XCTAssertEqual(ProjectAccessPolicy.intent(for: fixture.thread), .chatOnly)
        try select(true)
        XCTAssertTrue(fixture.thread.agentMode)
        XCTAssertTrue(fixture.thread.projectContextEnabled)
        XCTAssertFalse(fixture.thread.councilEnabled)
        XCTAssertEqual(ProjectAccessPolicy.intent(for: fixture.thread), .askBeforeChanges)
        XCTAssertEqual(try fixture.savedSnapshot(), ChatSettingsSnapshot(fixture.thread))
        XCTAssertEqual(invalidations, 2)
    }

    func testAgentChoiceWithoutProjectSavesPendingModeWithAskingPermissions() throws {
        let fixture = try Fixture()
        var invalidations = 0
        try ChatModeSettingsPersistence.setPrimaryMode(agent: true, for: fixture.thread,
            store: fixture.store, coordinator: fixture.apps, invalidateSession: { invalidations += 1 })
        XCTAssertTrue(fixture.thread.agentMode)
        XCTAssertNil(fixture.thread.projectPath)
        XCTAssertNil(ProjectFolderSelection.validatedPath(fixture.thread.projectPath))
        XCTAssertEqual(ProjectAccessPolicy.intent(for: fixture.thread), .askBeforeChanges)
        XCTAssertEqual(try fixture.savedSnapshot(), ChatSettingsSnapshot(fixture.thread))
        XCTAssertEqual(invalidations, 1)
        try ChatModeSettingsPersistence.setPrimaryMode(agent: false, for: fixture.thread,
            store: fixture.store, coordinator: fixture.apps, invalidateSession: { invalidations += 1 })
        XCTAssertFalse(fixture.thread.agentMode)
        XCTAssertEqual(invalidations, 2)
    }

    func testFailedThinkingEditKeepsRawSettingsAndSessionThenRetrySavesBeforeInvalidation() throws {
        let fixture = try Fixture()
        fixture.thread.reasoningStrengthStorage = nil
        fixture.thread.thinkingEnabled = false
        fixture.thread.contextTokens = 234
        try fixture.store.saveLocalChanges()
        let before = ChatSettingsSnapshot(fixture.thread)
        var invalidations = 0
        let operation = "test composer thinking setting"
        fixture.store.persistence.simulateSaveFailure(operation: operation)

        func apply() throws {
            try ChatModeSettingsPersistence.save(
                fixture.thread, store: fixture.store, operation: operation,
                invalidateSession: {
                    invalidations += 1
                    do {
                        let saved = try fixture.savedSnapshot()
                        XCTAssertEqual(saved, ChatSettingsSnapshot(fixture.thread),
                                       "Context invalidation must follow the durable settings change")
                    } catch { XCTFail("Could not read saved settings: \(error)") }
                }
            ) {
                $0.reasoningStrength = .high
                $0.thinkingEnabled = true
            }
        }

        XCTAssertThrowsError(try apply())
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        XCTAssertEqual(try fixture.savedSnapshot(), before)
        XCTAssertEqual(invalidations, 0)
        try apply()
        XCTAssertEqual(invalidations, 1)
        XCTAssertEqual(fixture.thread.reasoningStrength, .high)
        XCTAssertTrue(fixture.thread.thinkingEnabled)
        XCTAssertEqual(fixture.thread.contextTokens, 0)
    }

    /// The composer adopts the model's automatic settings again whenever its
    /// controls become available, which is after every reply. An adoption
    /// that writes the values the chat already holds changes nothing the
    /// model reads: the live cache and its count stay. One that changes a
    /// value still drops both, after the durable save.
    func testASaveThatChangesNoSettingKeepsTheSessionAndItsCount() throws {
        let fixture = try Fixture()
        let model = DiscoveredModel(name: "Automatic sampling", inspection: .init(
            canonicalURL: fixture.directory.appendingPathComponent("nonexistent-model"), format: .mlxSafetensors,
            architecture: "qwen3_5", kind: .llm, capabilities: .init(thinkingControl: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        fixture.thread.thinkingEnabled = true
        ModelProfileDefaults.applyIfNeeded(to: fixture.thread, model: model)
        fixture.thread.contextTokens = 1_213
        try fixture.store.saveLocalChanges()
        XCTAssertTrue(ModelProfileDefaults.needsAdoption(fixture.thread), "Automatic is adopted again for each loaded model")
        let before = ChatSettingsSnapshot(fixture.thread)
        var invalidations = 0
        func adopt() throws {
            try ChatModeSettingsPersistence.save(fixture.thread, store: fixture.store,
                operation: "apply composer model defaults", invalidateSession: { invalidations += 1 }) {
                ModelProfileDefaults.applyIfNeeded(to: $0, model: model)
            }
        }
        try adopt()
        XCTAssertEqual(invalidations, 0, "the same automatic values keep the live cache")
        XCTAssertEqual(fixture.thread.contextTokens, 1_213, "and its measured count")
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        XCTAssertEqual(try fixture.savedSnapshot(), before)
        // A real edit through the same save still drops both, after the save.
        let other: ReasoningStrength = fixture.thread.reasoningStrength == .low ? .medium : .low
        try ChatModeSettingsPersistence.save(fixture.thread, store: fixture.store, operation: "save model thinking",
            invalidateSession: { invalidations += 1 }) { $0.reasoningStrength = other }
        XCTAssertEqual(invalidations, 1)
        XCTAssertEqual(fixture.thread.contextTokens, 0)
        XCTAssertEqual(try fixture.savedSnapshot(), ChatSettingsSnapshot(fixture.thread))
    }

    func testFolderAgentAndWorkspaceAccessEditsRestoreOnFailureAndCanRetry() throws {
        let fixture = try Fixture()
        let edits: [(String, (ChatThread) -> Void)] = [
            ("folder mode", { $0.projectContextEnabled = true }),
            ("file agent mode", { $0.agentMode = true }),
            ("folder access mode", { $0.workspaceAccessMode = .trustReads }),
            ("recommended sampling", { $0.temperature = 0.7; $0.topP = 0.8; $0.topK = 24 }),
        ]
        for (operation, edit) in edits {
            fixture.thread.contextTokens = 321
            try fixture.store.saveLocalChanges()
            let before = ChatSettingsSnapshot(fixture.thread)
            var invalidations = 0
            fixture.store.persistence.simulateSaveFailure(operation: operation)
            XCTAssertThrowsError(try ChatModeSettingsPersistence.save(
                fixture.thread, store: fixture.store, operation: operation,
                invalidateSession: { invalidations += 1 }, change: edit
            ))
            XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before, operation)
            XCTAssertEqual(try fixture.savedSnapshot(), before, operation)
            XCTAssertEqual(invalidations, 0, operation)
            try ChatModeSettingsPersistence.save(
                fixture.thread, store: fixture.store, operation: operation,
                invalidateSession: { invalidations += 1 }, change: edit
            )
            XCTAssertEqual(invalidations, 1, operation)
            XCTAssertEqual(try fixture.savedSnapshot(), ChatSettingsSnapshot(fixture.thread), operation)
            XCTAssertEqual(fixture.thread.contextTokens, 0, operation)
        }
    }

    func testFailedApplicationGrantLeavesNoAccessAndRetryPersistsWholeModeSwitch() throws {
        let fixture = try Fixture()
        fixture.thread.councilEnabled = true
        fixture.thread.projectContextEnabled = true
        fixture.thread.agentMode = true
        fixture.thread.contextTokens = 123
        try fixture.store.saveLocalChanges()
        let before = ChatSettingsSnapshot(fixture.thread)
        var invalidations = 0
        fixture.store.persistence.simulateSaveFailure(operation: "save Computer application mode")

        func allow() throws {
            try ChatModeSettingsPersistence.allowApplication(
                fixture.firstApp, for: fixture.thread, store: fixture.store, coordinator: fixture.apps,
                invalidateSession: {
                    invalidations += 1
                    do {
                        let saved = try fixture.savedSnapshot()
                        XCTAssertEqual(saved, ChatSettingsSnapshot(fixture.thread))
                    } catch { XCTFail("Could not read saved settings: \(error)") }
                    XCTAssertNotNil(fixture.apps.access(for: fixture.thread.runtimeDescriptor))
                }
            )
        }

        XCTAssertThrowsError(try allow())
        XCTAssertNil(fixture.apps.access(for: fixture.thread.runtimeDescriptor))
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        XCTAssertEqual(try fixture.savedSnapshot(), before)
        XCTAssertEqual(invalidations, 0)
        try allow()
        XCTAssertEqual(invalidations, 1)
        XCTAssertEqual(fixture.apps.access(for: fixture.thread.runtimeDescriptor)?.bundleIdentifier,
                       fixture.firstApp.bundleIdentifier)
        XCTAssertFalse(fixture.thread.councilEnabled)
        XCTAssertFalse(fixture.thread.projectContextEnabled)
        XCTAssertFalse(fixture.thread.agentMode)
        XCTAssertEqual(fixture.thread.contextTokens, 0)
    }

    func testFailedReplacementRestoresExactPriorGrantAndPreservesSibling() throws {
        let fixture = try Fixture()
        let sibling = try fixture.store.createThread(mode: .local)
        try fixture.apps.allow(fixture.firstApp, for: fixture.thread.runtimeDescriptor)
        try fixture.apps.allow(fixture.secondApp, for: sibling.runtimeDescriptor)
        let prior = try XCTUnwrap(fixture.apps.access(for: fixture.thread.runtimeDescriptor))
        let siblingPrior = try XCTUnwrap(fixture.apps.access(for: sibling.runtimeDescriptor))
        fixture.thread.contextTokens = 987
        try fixture.store.saveLocalChanges()
        let before = ChatSettingsSnapshot(fixture.thread)
        fixture.store.persistence.simulateSaveFailure(operation: "save Computer application mode")
        var invalidations = 0

        XCTAssertThrowsError(try ChatModeSettingsPersistence.allowApplication(
            fixture.secondApp, for: fixture.thread, store: fixture.store, coordinator: fixture.apps,
            invalidateSession: { invalidations += 1 }
        ))
        XCTAssertEqual(fixture.apps.access(for: fixture.thread.runtimeDescriptor), prior)
        XCTAssertEqual(fixture.apps.access(for: sibling.runtimeDescriptor), siblingPrior)
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        XCTAssertEqual(invalidations, 0)

        try ChatModeSettingsPersistence.allowApplication(
            fixture.secondApp, for: fixture.thread, store: fixture.store, coordinator: fixture.apps,
            invalidateSession: { invalidations += 1 }
        )
        let replacement = try XCTUnwrap(fixture.apps.access(for: fixture.thread.runtimeDescriptor))
        XCTAssertEqual(replacement.bundleIdentifier, fixture.secondApp.bundleIdentifier)
        XCTAssertNotEqual(replacement.revision, prior.revision)
        XCTAssertEqual(fixture.apps.access(for: sibling.runtimeDescriptor), siblingPrior)
        XCTAssertEqual(invalidations, 1)
    }

    func testRevokedGrantAndClearedContextRemainEffectiveWhenMeterSaveFailsThenRetryPersists() throws {
        let fixture = try Fixture()
        try fixture.apps.allow(fixture.firstApp, for: fixture.thread.runtimeDescriptor)
        fixture.thread.contextTokens = 456
        try fixture.store.saveLocalChanges()
        fixture.store.persistence.simulateSaveFailure(operation: "save context after turning off app access")
        var invalidations = 0

        func revoke() throws {
            try ChatModeSettingsPersistence.revokeApplication(
                for: fixture.thread, store: fixture.store, coordinator: fixture.apps,
                invalidateSession: { invalidations += 1 }
            )
        }

        XCTAssertThrowsError(try revoke())
        XCTAssertNil(fixture.apps.access(for: fixture.thread.runtimeDescriptor))
        XCTAssertEqual(fixture.thread.contextTokens, 0)
        XCTAssertEqual(try fixture.savedSnapshot().contextTokens, 456)
        XCTAssertEqual(invalidations, 1)
        try revoke()
        XCTAssertNil(fixture.apps.access(for: fixture.thread.runtimeDescriptor))
        XCTAssertEqual(try fixture.savedSnapshot().contextTokens, 0)
        XCTAssertEqual(invalidations, 2)
    }
#endif

    func testMissingPermissionRefusesModeChangeBeforePersistenceOrInvalidation() throws {
        let fixture = try Fixture()
        fixture.thread.councilEnabled = true
        fixture.thread.contextTokens = 789
        try fixture.store.saveLocalChanges()
        let before = ChatSettingsSnapshot(fixture.thread)
        fixture.permissions.state = .init(screenCapture: false, accessibility: true)
        var invalidated = false

        XCTAssertThrowsError(try ChatModeSettingsPersistence.allowApplication(
            fixture.firstApp, for: fixture.thread, store: fixture.store, coordinator: fixture.apps,
            invalidateSession: { invalidated = true }
        ))
        XCTAssertFalse(invalidated)
        XCTAssertNil(fixture.apps.access(for: fixture.thread.runtimeDescriptor))
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        XCTAssertEqual(try fixture.savedSnapshot(), before)
    }

    func testForeignAndDetachedChatsCannotKeepNewGrantOrChangeMode() throws {
        let store = try ChatStore(unavailableReason: "Explicit mode owner RAM fixture")
        let foreignStore = try ChatStore(unavailableReason: "Explicit mode foreign RAM fixture")
        let foreign = try foreignStore.createThread(mode: .local)
        let detached = ChatThread(title: "Detached")
        let app = ComputerAppChoice(bundleIdentifier: "test.app", applicationName: "Fixture")
        let apps = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] })

        for thread in [foreign, detached] {
            let before = ChatSettingsSnapshot(thread)
            var invalidated = false
            XCTAssertThrowsError(try ChatModeSettingsPersistence.allowApplication(
                app, for: thread, store: store, coordinator: apps,
                invalidateSession: { invalidated = true }
            ))
            XCTAssertFalse(invalidated)
            XCTAssertNil(apps.access(for: thread.runtimeDescriptor))
            XCTAssertEqual(ChatSettingsSnapshot(thread), before)
        }
    }
}

extension ChatModeSettingsPersistenceTests {
    private func assertAutomaticIntent(_ thread: ChatThread, retaining values: ChatGenerationSettings,
        file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(thread.temperature, values.temperature, file: file, line: line)
        XCTAssertEqual(thread.topP, values.topP, file: file, line: line)
        XCTAssertEqual(thread.topK, values.topK, file: file, line: line)
        XCTAssertEqual(thread.minP, values.minP, file: file, line: line)
        XCTAssertEqual(thread.repetitionPenalty, values.repetitionPenalty, file: file, line: line)
        XCTAssertEqual(thread.presencePenalty, values.presencePenalty, file: file, line: line)
        XCTAssertEqual(thread.samplingStyleChoiceStorage, "automatic", file: file, line: line)
        XCTAssertTrue(ModelProfileDefaults.isUntouched(thread), file: file, line: line)
    }

    func testSidebarNewChatKeepsAutomaticIntentBeforeModelSelection() throws {
        let fixture = try Fixture()
        try fixture.store.updateChatSettings(fixture.thread, operation: "inherit global sampling") {
            $0.temperature = 1.1; $0.topP = 0.8; $0.presencePenalty = 1.1
        }
        let pendingSampling = ChatGenerationSettings(thread: fixture.thread)
        try ChatModeSettingsPersistence.setPrimaryMode(agent: true, for: fixture.thread, store: fixture.store,
            coordinator: fixture.apps, invalidateSession: {})
        assertAutomaticIntent(fixture.thread, retaining: pendingSampling)
        XCTAssertEqual(try fixture.savedSnapshot(), ChatSettingsSnapshot(fixture.thread))
    }

    func testWelcomeNewTemporaryChatRetainsProfileAdoptionAfterAgentSelection() throws {
        let fixture = try Fixture()
        let thread = try fixture.store.createThread(mode: .temporary, intent: .chat)
        XCTAssertTrue(thread.isTemporary)
        XCTAssertFalse(thread.agentMode)
        let pendingSampling = ChatGenerationSettings(thread: thread)
        try ChatModeSettingsPersistence.setPrimaryMode(agent: true, for: thread, store: fixture.store,
            coordinator: fixture.apps, invalidateSession: {})
        assertAutomaticIntent(thread, retaining: pendingSampling)
        XCTAssertNil(thread.projectPath)
    }

    func testProjectFolderPickKeepsUntouchedChatEligibleForModelDefaults() throws {
        let fixture = try Fixture()
        try fixture.store.updateChatSettings(fixture.thread, operation: "inherit global sampling") {
            $0.temperature = 1.1; $0.topP = 0.8
        }
        let pendingSampling = ChatGenerationSettings(thread: fixture.thread)
        try fixture.store.authorizeProjectRoot(WorkspaceRootValidator.validatedSelectedDirectory(fixture.directory),
            for: fixture.thread, projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads)
        XCTAssertTrue(fixture.thread.agentMode)
        assertAutomaticIntent(fixture.thread, retaining: pendingSampling)
        XCTAssertEqual(try fixture.savedSnapshot(), ChatSettingsSnapshot(fixture.thread))
    }

    func testPrimaryAgentModePreservesAnExplicitStyleAcrossFolderPick() throws {
        let fixture = try Fixture()
        try fixture.store.updateChatSettings(fixture.thread, operation: "choose creative style") {
            $0.temperature = 1.1; $0.topP = 0.95; $0.presencePenalty = 0.4
            $0.samplingStyleChoiceStorage = "creative"
        }
        try ChatModeSettingsPersistence.setPrimaryMode(agent: true, for: fixture.thread, store: fixture.store,
            coordinator: fixture.apps, invalidateSession: {})
        try fixture.store.authorizeProjectRoot(WorkspaceRootValidator.validatedSelectedDirectory(fixture.directory),
            for: fixture.thread, projectAccessMode: .askBeforeChanges, workspaceAccessMode: .trustReads)
        XCTAssertEqual(fixture.thread.temperature, 1.1)
        XCTAssertEqual(fixture.thread.presencePenalty, 0.4)
        XCTAssertEqual(fixture.thread.samplingStyleChoiceStorage, "creative")
    }
}

extension ChatModeSettingsPersistenceTests {
    func testBuild293ChoosingProjectInLegacySharedTextModeCannotEnableAgent() throws {
        let fixture = try Fixture()
        // Old Compare/Documents records may predate explicit chat-only access.
        fixture.thread.projectAccessModeStorage = nil
        fixture.thread.agentMode = false; fixture.thread.projectContextEnabled = false
        for use in [ChatModelChoice.Use.concurrentText, .retrievalText] {
            let selection = ProjectAccessPolicy.selection(for: fixture.thread, path: fixture.directory.path,
                supportsAgent: true, modelUse: use)
            XCTAssertEqual(selection.0, .chatOnly)
            try fixture.store.authorizeProjectRoot(WorkspaceRootValidator.validatedDirectory(fixture.directory), for: fixture.thread,
                projectAccessMode: selection.0, workspaceAccessMode: selection.1)
            XCTAssertFalse(fixture.thread.agentMode)
            XCTAssertFalse(fixture.thread.projectContextEnabled)
            XCTAssertEqual(try fixture.savedSnapshot(), ChatSettingsSnapshot(fixture.thread))
            fixture.thread.projectAccessModeStorage = nil
        }
    }
}

#if DEBUG
extension ChatModeSettingsPersistenceTests {
    func testBuild293LivePlanExpansionIsPerThreadAndSurvivesFreshSQLiteReads() throws {
        let fixture = try Fixture()
        let sibling = try fixture.store.createThread(mode: .local)
        sibling.modelContext?.autosaveEnabled = false
        fixture.thread.contextTokens = 234
        try fixture.store.saveLocalChanges()
        XCTAssertNil(fixture.thread.livePlanExpandedStorage)
        XCTAssertNil(sibling.livePlanExpandedStorage)
        XCTAssertFalse(fixture.thread.livePlanExpandedStorage ?? false)
        XCTAssertTrue(ChatSettingsSnapshot.supports(\ChatThread.livePlanExpandedStorage))
        func storedExpansion(_ id: UUID) throws -> Bool? {
            let context = ModelContext(try LocalChatStore.makeContainer(at: fixture.storeURL))
            context.autosaveEnabled = false
            return try XCTUnwrap(context.fetch(FetchDescriptor<ChatThread>()).first { $0.id == id })
                .livePlanExpandedStorage
        }
        for expanded in [true, false, true] {
            try fixture.store.setChatSetting(fixture.thread, keyPath: \ChatThread.livePlanExpandedStorage,
                value: Optional(expanded), operation: "save live plan expansion")
            XCTAssertEqual(fixture.thread.livePlanExpandedStorage, expanded)
            XCTAssertEqual(try storedExpansion(fixture.thread.id), expanded)
            XCTAssertNil(sibling.livePlanExpandedStorage)
            XCTAssertNil(try storedExpansion(sibling.id))
            XCTAssertEqual(fixture.thread.contextTokens, 234, "A disclosure choice does not reset model context")
        }
        try fixture.store.setChatSetting(fixture.thread, keyPath: \ChatThread.livePlanExpandedStorage,
            value: Optional(false), operation: "save live plan expansion")
        try fixture.store.setChatSetting(sibling, keyPath: \ChatThread.livePlanExpandedStorage,
            value: Optional(true), operation: "save live plan expansion")
        XCTAssertEqual(try storedExpansion(fixture.thread.id), false)
        XCTAssertEqual(try storedExpansion(sibling.id), true)
        XCTAssertEqual(try fixture.savedSnapshot(), ChatSettingsSnapshot(fixture.thread))
    }

    func testBuild293LivePlanExpansionSaveFailureRestoresOnlyTheSettingAndRetryPersists() throws {
        let fixture = try Fixture()
        fixture.thread.contextTokens = 321
        try fixture.store.saveLocalChanges()
        let before = ChatSettingsSnapshot(fixture.thread)
        let context = try XCTUnwrap(fixture.thread.modelContext)
        let pending = StoredMessage(role: "assistant", content: "Unrelated pending transcript change.")
        context.insert(pending); pending.thread = fixture.thread
        let operation = "save live plan expansion"
        fixture.store.persistence.simulateSaveFailure(operation: operation)
        func apply() throws {
            try fixture.store.setChatSetting(fixture.thread, keyPath: \ChatThread.livePlanExpandedStorage,
                value: Optional(true), operation: operation)
        }
        XCTAssertThrowsError(try apply())
        XCTAssertNil(fixture.thread.livePlanExpandedStorage)
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        XCTAssertEqual(try fixture.savedSnapshot(), before)
        XCTAssertTrue(fixture.thread.messages.contains { $0 === pending },
            "A failed disclosure save must not roll back unrelated transcript edits")
        XCTAssertEqual(pending.content, "Unrelated pending transcript change.")
        try apply()
        XCTAssertEqual(fixture.thread.livePlanExpandedStorage, true)
        XCTAssertEqual(try fixture.savedSnapshot(), ChatSettingsSnapshot(fixture.thread))
        XCTAssertEqual(fixture.thread.contextTokens, 321)
    }
}
#endif
