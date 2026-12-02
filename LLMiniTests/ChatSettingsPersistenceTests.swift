import Foundation
import SwiftData
import XCTest
@testable import LLMini

final class ChatSettingsPersistenceTests: XCTestCase {
    // SwiftData can retain SQLite handles beyond a test scope. Keep these
    // owned fixture files until the external runner has joined the test host.
    @MainActor
    private final class Fixture {
        let directory: URL
        let storeURL: URL
        let store: ChatStore
        let thread: ChatThread

        init() throws {
            directory = TestFixtureDirectory.root.appendingPathComponent(
                "ChatSettings-\(UUID().uuidString)", isDirectory: true
            )
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            storeURL = directory.appendingPathComponent("Chats.store")
            store = try ChatStore(localStoreURL: storeURL)
            thread = try store.createThread(mode: .local)
            thread.modelContext?.autosaveEnabled = false
        }

        func freshContext() throws -> ModelContext {
            ModelContext(try LocalChatStore.makeContainer(at: storeURL))
        }

        func savedThread(in context: ModelContext) throws -> ChatThread {
            try XCTUnwrap(context.fetch(FetchDescriptor<ChatThread>()).first { $0.id == thread.id })
        }
    }

    @MainActor
    func testSingleSettingPersistsBeforeReturning() throws {
        let fixture = try Fixture()
        try fixture.store.setChatSetting(
            fixture.thread, keyPath: \.systemPrompt, value: "Explain changes before applying them.",
            operation: "save system prompt"
        )
        try fixture.store.setChatSetting(
            fixture.thread, keyPath: \.isPinned, value: true, operation: "pin chat"
        )

        let verification = try fixture.freshContext()
        let saved = try fixture.savedThread(in: verification)
        XCTAssertEqual(saved.systemPrompt, "Explain changes before applying them.")
        XCTAssertEqual(saved.isPinnedStorage, true)
    }

    @MainActor
    func testBuild293ThinkingToggleRemembersItsLevelAcrossSQLiteReopenAndRecommendationAdoption() throws {
        let fixture = try Fixture()
        defer { try? fixture.store.shutdown() }
        let model = DiscoveredModel(inspection: .init(canonicalURL: fixture.directory.appendingPathComponent("metadata-only"),
            format: .mlxSafetensors, architecture: "fixture", kind: .llm,
            capabilities: .init(thinkingControl: .declared), weightLayout: nil, sizeBytes: 1,
            incompatibilities: [], preOpensThinking: false, directEntryCount: 0, isModelPackage: true))
        for raw in ["recommended:medium", "low", "medium", "high", "xhigh"] {
            let expected = try XCTUnwrap(ReasoningStrength(rawValue: String(raw.split(separator: ":").last!)))
            fixture.thread.agentMode = true
            fixture.thread.reasoningStrengthStorage = raw; fixture.thread.thinkingEnabled = true
            try fixture.store.updateChatSettings(fixture.thread, operation: "remember thinking off") {
                ConversationReasoningSettings.setEnabled(false, on: $0)
            }
            let context = try fixture.freshContext()
            let reopened = try fixture.savedThread(in: context)
            XCTAssertEqual(reopened.reasoningStrengthStorage, "off:" + expected.rawValue)
            XCTAssertFalse(reopened.thinkingEnabled); XCTAssertEqual(reopened.reasoningStrength, .none)
            ModelProfileDefaults.applyIfNeeded(to: reopened, model: model)
            XCTAssertFalse(reopened.thinkingEnabled, "A recommendation cannot undo an explicit off choice")
            XCTAssertEqual(reopened.reasoningStrengthStorage, "off:" + expected.rawValue)
            ConversationReasoningSettings.setEnabled(true, on: reopened)
            try context.save()
            let verification = try fixture.freshContext()
            let enabled = try fixture.savedThread(in: verification)
            XCTAssertTrue(enabled.thinkingEnabled); XCTAssertEqual(enabled.reasoningStrength, expected)
            XCTAssertEqual(enabled.reasoningStrengthStorage, expected.rawValue)
        }
        let legacy = ChatThread(); legacy.reasoningStrength = .none
        ConversationReasoningSettings.setEnabled(true, on: legacy)
        XCTAssertEqual(legacy.reasoningStrength, .medium, "An old off choice without a remembered level uses the existing default")
    }

    @MainActor
    func testBuild293FailedThinkingToggleRestoresRememberedLevelExactly() throws {
        let fixture = try Fixture()
        defer { try? fixture.store.shutdown() }
        fixture.thread.reasoningStrengthStorage = "off:xhigh"; fixture.thread.thinkingEnabled = false
        try fixture.store.saveLocalChanges()
        let before = ChatSettingsSnapshot(fixture.thread)
        fixture.store.persistence.simulateSaveFailure(operation: "failed thinking toggle")
        var invalidations = 0
        XCTAssertThrowsError(try ChatModeSettingsPersistence.save(fixture.thread, store: fixture.store,
            operation: "failed thinking toggle", invalidateSession: { invalidations += 1 }) {
                ConversationReasoningSettings.setEnabled(true, on: $0)
            })
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        XCTAssertEqual(invalidations, 0)
        let context = try fixture.freshContext()
        XCTAssertEqual(ChatSettingsSnapshot(try fixture.savedThread(in: context)), before)
    }

    @MainActor
    func testGroupedSettingsPersistTogetherIncludingCoupledBackingFields() throws {
        let fixture = try Fixture()
        try fixture.store.updateChatSettings(fixture.thread, operation: "apply complete settings") {
            applyDistinctSettings(to: $0)
        }

        let expected = ChatSettingsSnapshot(fixture.thread)
        let verification = try fixture.freshContext()
        let saved = try fixture.savedThread(in: verification)
        XCTAssertEqual(ChatSettingsSnapshot(saved), expected)
        XCTAssertEqual(saved.reasoningStrength, .high)
        XCTAssertTrue(saved.thinkingEnabled)
        XCTAssertEqual(saved.kvCacheMode, .quantized4Bit)
        XCTAssertTrue(saved.quantizedKV)
        XCTAssertEqual(saved.councilAgentChoiceExplicitStorage, true)
        XCTAssertEqual(saved.contextTokens, 0)
    }

    @MainActor
    func testTemporarySettingsNeverEnterLocalStore() throws {
        let fixture = try Fixture()
        let localBefore = ChatSettingsSnapshot(fixture.thread)
        let temporary = try fixture.store.createThread(mode: .temporary)
        try fixture.store.updateChatSettings(temporary, operation: "temporary settings") {
            applyDistinctSettings(to: $0)
        }
        let temporaryContext = try XCTUnwrap(temporary.modelContext)
        XCTAssertFalse(temporaryContext === fixture.thread.modelContext)
        XCTAssertEqual(temporary.systemPrompt, "New grouped settings")

        let verification = try fixture.freshContext()
        let savedThreads = try verification.fetch(FetchDescriptor<ChatThread>())
        XCTAssertEqual(savedThreads.map(\.id), [fixture.thread.id])
        XCTAssertEqual(ChatSettingsSnapshot(try XCTUnwrap(savedThreads.first)), localBefore)
    }

    @MainActor
    func testForeignAndDetachedSettingsAreRejectedBeforeClosureRuns() throws {
        let owner = try ChatStore(unavailableReason: "Explicit owner RAM fixture")
        let foreignStore = try ChatStore(unavailableReason: "Explicit foreign RAM fixture")
        let foreign = try foreignStore.createThread(mode: .local)
        let detached = ChatThread(title: "Detached")
        for thread in [foreign, detached] {
            let before = ChatSettingsSnapshot(thread)
            var ranChange = false
            XCTAssertThrowsError(try owner.updateChatSettings(thread, operation: "invalid settings") {
                ranChange = true
                $0.systemPrompt = "Wrong owner"
            })
            XCTAssertFalse(ranChange)
            XCTAssertEqual(ChatSettingsSnapshot(thread), before)
            XCTAssertThrowsError(try owner.setChatSetting(
                thread, keyPath: \.isPinned, value: true, operation: "invalid pin"
            ))
            XCTAssertEqual(ChatSettingsSnapshot(thread), before)
        }
    }

    @MainActor
    func testSettingsSetterRejectsWorkspaceAuthorityAndTranscriptMetadata() throws {
        let store = try ChatStore(unavailableReason: "Explicit settings boundary RAM fixture")
        let thread = try store.createThread(mode: .local)
        let originalID = thread.id
        let originalTitle = thread.title
        XCTAssertThrowsError(try store.setChatSetting(
            thread, keyPath: \.projectPath, value: "/not-authorized", operation: "invalid folder"
        ))
        XCTAssertThrowsError(try store.setChatSetting(
            thread, keyPath: \.projectBookmarkData, value: Data([1, 2, 3]), operation: "invalid bookmark"
        ))
        XCTAssertThrowsError(try store.setChatSetting(
            thread, keyPath: \.title, value: "Not a setting", operation: "invalid title"
        ))
        XCTAssertThrowsError(try store.setChatSetting(
            thread, keyPath: \.id, value: UUID(), operation: "invalid identity"
        ))
        XCTAssertThrowsError(try store.setChatSetting(
            thread, keyPath: \.activeCompactionSummary, value: "Not a setting", operation: "invalid evidence"
        ))
        XCTAssertNil(thread.projectPath)
        XCTAssertNil(thread.projectBookmarkData)
        XCTAssertNil(thread.activeCompactionSummary)
        XCTAssertEqual(thread.id, originalID)
        XCTAssertEqual(thread.title, originalTitle)
    }

#if DEBUG
    @MainActor
    func testFailedGroupedChangeRestoresExactLegacyNilsAndCoupledFields() throws {
        let fixture = try Fixture()
        clearOptionalChoices(on: fixture.thread)
        fixture.thread.thinkingEnabled = false
        fixture.thread.quantizedKV = false
        fixture.thread.contextTokens = 543
        try fixture.store.saveLocalChanges()
        let before = ChatSettingsSnapshot(fixture.thread)
        fixture.store.persistence.simulateSaveFailure(operation: "failed grouped settings")

        XCTAssertThrowsError(try fixture.store.updateChatSettings(
            fixture.thread, operation: "failed grouped settings"
        ) { applyDistinctSettings(to: $0) })
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        XCTAssertNil(fixture.thread.reasoningStrengthStorage)
        XCTAssertFalse(fixture.thread.thinkingEnabled)
        XCTAssertNil(fixture.thread.kvCacheModeStorage)
        XCTAssertFalse(fixture.thread.quantizedKV)
        XCTAssertNil(fixture.thread.councilAgentChoiceExplicitStorage)
        XCTAssertEqual(fixture.thread.contextTokens, 543)
        let verification = try fixture.freshContext()
        XCTAssertEqual(ChatSettingsSnapshot(try fixture.savedThread(in: verification)), before)
    }

    @MainActor
    func testFailedSingleSettingRestoresUnrecognizedBackingWithoutNormalizingIt() throws {
        let fixture = try Fixture()
        fixture.thread.reasoningStrengthStorage = "previous-runtime-value"
        fixture.thread.thinkingEnabled = false
        let before = ChatSettingsSnapshot(fixture.thread)
        fixture.store.persistence.simulateSaveFailure(operation: "failed reasoning change")

        XCTAssertThrowsError(try fixture.store.setChatSetting(
            fixture.thread, keyPath: \.reasoningStrength, value: .high,
            operation: "failed reasoning change"
        ))
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
    }

    @MainActor
    func testFailedSettingsKeepUnrelatedPendingTranscriptAndRunEvidence() throws {
        let fixture = try Fixture()
        let sibling = try fixture.store.createThread(mode: .local)
        let context = try XCTUnwrap(fixture.thread.modelContext)
        let run = AgentRunRecord(kind: "agent", goal: "Existing task", status: .pausedByUser,
                                 thread: fixture.thread)
        context.insert(run)
        try fixture.store.saveLocalChanges()
        let before = ChatSettingsSnapshot(fixture.thread)

        fixture.thread.title = "Pending automatic title"
        fixture.thread.activeCompactionSummary = "Existing verified context"
        sibling.temperature = 1.75
        let message = StoredMessage(role: "assistant", content: "Pending streamed response")
        message.thread = fixture.thread
        context.insert(message)
        var state = AgentRuntime.AgentState(id: run.id, task: run.goal, maximumSteps: 3)
        state.noteDiagnostic("Preserve pending run evidence")
        run.runtimeState = state
        let runProof = run.runtimeStateData
        let checkpoint = FileCheckpointRecord(
            runIdentifier: run.id, relativePath: "Source.swift", changeKind: .modified,
            previousSHA256: "before", resultingSHA256: "after", previousContents: Data("preimage".utf8),
            thread: fixture.thread
        )
        context.insert(checkpoint)
        fixture.store.persistence.simulateSaveFailure(operation: "failed settings with pending work")

        XCTAssertThrowsError(try fixture.store.updateChatSettings(
            fixture.thread, operation: "failed settings with pending work"
        ) { applyDistinctSettings(to: $0) })
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        XCTAssertEqual(fixture.thread.title, "Pending automatic title")
        XCTAssertEqual(fixture.thread.activeCompactionSummary, "Existing verified context")
        XCTAssertEqual(sibling.temperature, 1.75)
        XCTAssertEqual(message.content, "Pending streamed response")
        XCTAssertEqual(run.runtimeStateData, runProof)
        XCTAssertEqual(checkpoint.previousContents, Data("preimage".utf8))
        XCTAssertTrue(context.hasChanges)

        try fixture.store.saveLocalChanges()
        let verification = try fixture.freshContext()
        let saved = try fixture.savedThread(in: verification)
        XCTAssertEqual(ChatSettingsSnapshot(saved), before)
        XCTAssertEqual(saved.title, "Pending automatic title")
        XCTAssertEqual(saved.messages.first?.content, "Pending streamed response")
        XCTAssertEqual(saved.runRecords.first?.runtimeStateData, runProof)
        XCTAssertEqual(saved.fileCheckpoints.first?.previousContents, Data("preimage".utf8))
        XCTAssertEqual(try verification.fetch(FetchDescriptor<ChatThread>())
            .first { $0.id == sibling.id }?.temperature, 1.75)
    }

    @MainActor
    func testResetAfterRuntimeInvalidationRetainsZeroWhenSaveFails() throws {
        let fixture = try Fixture()
        fixture.thread.contextTokens = 654
        try fixture.store.saveLocalChanges()
        fixture.thread.title = "Pending unrelated title"
        fixture.store.persistence.simulateSaveFailure(operation: "reset discarded cache usage")

        XCTAssertThrowsError(try fixture.store.resetContextUsage(
            fixture.thread, operation: "reset discarded cache usage"
        ))
        XCTAssertEqual(fixture.thread.contextTokens, 0)
        XCTAssertEqual(fixture.thread.title, "Pending unrelated title")
        let beforeRetry = try fixture.freshContext()
        XCTAssertEqual(try fixture.savedThread(in: beforeRetry).contextTokens, 654)
        try fixture.store.saveLocalChanges()
        let afterRetry = try fixture.freshContext()
        let saved = try fixture.savedThread(in: afterRetry)
        XCTAssertEqual(saved.contextTokens, 0)
        XCTAssertEqual(saved.title, "Pending unrelated title")
    }
#endif

    @MainActor
    func testCommandHandlingChoicesPersistAcrossReopenAndResume() throws {
        for choice in CommandHandlingChoice.allCases {
            let fixture = try Fixture()
            XCTAssertFalse(CommandHandlingPolicy.wasChosen(in: fixture.thread))
            // A command-capable Agent chat already has a selected project.
            fixture.thread.projectPath = fixture.directory.path
            fixture.thread.agentMode = true; fixture.thread.projectContextEnabled = true
            let initialFileMode = fixture.thread.workspaceAccessMode
            try fixture.store.updateChatSettings(fixture.thread, operation: "save command handling") {
                CommandHandlingPolicy.apply(choice, to: $0)
            }
            let run = AgentRunRecord(kind: "agent", goal: "Synthetic paused task", status: .pausedByUser, thread: fixture.thread)
            fixture.thread.modelContext!.insert(run); fixture.thread.runRecords.append(run)
            run.runtimeState = AgentRuntime.AgentState(id: run.id, task: run.goal)
            try fixture.store.saveLocalChanges()
            let fresh = try fixture.freshContext(), saved = try fixture.savedThread(in: fresh)
            XCTAssertTrue(CommandHandlingPolicy.wasChosen(in: saved))
            XCTAssertEqual(saved.commandsDisabledStorage, choice == .none)
            XCTAssertEqual(saved.workspaceAccessMode, choice == .project ? .fullAccessInFolder : initialFileMode,
                "Ask preserves the existing read policy; No commands preserves all file permissions")
            XCTAssertEqual(saved.runRecords.first?.status, .pausedByUser)
            XCTAssertNotNil(saved.runRecords.first?.runtimeState)
            XCTAssertFalse(CommandHandlingPolicy.offersChoice(chosen: CommandHandlingPolicy.wasChosen(in: saved),
                attached: true, child: false, scheduled: false, computerOrCouncil: false))
            try fixture.store.shutdown()
        }
    }

    @MainActor
    func testCommandHandlingSettingsRollbackAndOnlyFullAccessReenablesCommands() throws {
        let fixture = try Fixture(), thread = fixture.thread
        fixture.store.persistence.simulateSaveFailure(operation: "save command handling")
        XCTAssertThrowsError(try ChatModeSettingsPersistence.setCommandsDisabled(true, for: thread, store: fixture.store))
        XCTAssertFalse(CommandHandlingPolicy.wasChosen(in: thread)); XCTAssertNotEqual(thread.commandsDisabledStorage, true)
        for duringRun in [false, true] {
          for mode in [ProjectAccessMode.askBeforeChanges, .allowFileEdits, .allowCommands] {
            try ChatModeSettingsPersistence.setCommandsDisabled(true, for: thread, store: fixture.store)
            thread.agentMode = true
            try ChatModeSettingsPersistence.setProjectAccess(mode, for: thread, store: fixture.store,
                coordinator: ComputerAppCoordinator(), duringRun: duringRun, invalidateSession: {})
            XCTAssertTrue(CommandHandlingPolicy.wasChosen(in: thread))
            XCTAssertEqual(thread.commandsDisabledStorage, mode != .allowCommands)
            XCTAssertEqual(thread.projectAccessModeStorage, mode.rawValue)
            let fresh = try fixture.freshContext(), saved = try fixture.savedThread(in: fresh)
            XCTAssertEqual(saved.commandsDisabledStorage, mode != .allowCommands)
          }
        }
        XCTAssertTrue(ChatSettingsSnapshot.supports(\ChatThread.commandHandlingChosenStorage))
        XCTAssertTrue(ChatSettingsSnapshot.supports(\ChatThread.commandsDisabledStorage))
        try fixture.store.shutdown()
    }

    @MainActor
    func testFirstCommandChoiceEligibilityPreservesExplicitAndNoninteractiveModes() {
        let new = ChatThread()
        XCTAssertFalse(CommandHandlingPolicy.wasChosen(in: new))
        XCTAssertTrue(CommandHandlingPolicy.offersChoice(chosen: false, attached: true, child: false, scheduled: false, computerOrCouncil: false))
        for flags in [(true, true, false, false, false), (false, false, false, false, false),
                      (false, true, true, false, false), (false, true, false, true, false), (false, true, false, false, true)] {
            XCTAssertFalse(CommandHandlingPolicy.offersChoice(chosen: flags.0, attached: flags.1,
                child: flags.2, scheduled: flags.3, computerOrCouncil: flags.4))
        }
        // Preserve old saved access settings conservatively; new chats have an
        // explicit false marker rather than guessing whether legacy Ask was chosen.
        new.commandHandlingChosenStorage = nil; new.projectAccessModeStorage = ProjectAccessMode.askBeforeChanges.rawValue
        XCTAssertTrue(CommandHandlingPolicy.wasChosen(in: new))
        new.projectAccessModeStorage = nil; new.workspaceAccessModeStorage = nil
        XCTAssertFalse(CommandHandlingPolicy.wasChosen(in: new))
        for choice in CommandHandlingChoice.allCases {
            CommandHandlingPolicy.apply(choice, to: new)
            XCTAssertTrue(CommandHandlingPolicy.wasChosen(in: new))
        }
    }

    func testCommandRefusalInstructionAlwaysUsesFixedEnglish() {
        let expected = "Commands are turned off for this chat. Continue with file tools."
        XCTAssertEqual(CommandHandlingPolicy.refusalInstruction, expected)
        for mode in WorkspaceAccessMode.allCases {
            XCTAssertEqual(CommandHandlingPolicy.permissionInstruction(mode, commandsDisabled: true),
                mode.agentPermissionInstruction + "\n" + expected)
            XCTAssertEqual(CommandHandlingPolicy.permissionInstruction(mode, commandsDisabled: false),
                mode.agentPermissionInstruction)
        }
    }

    @MainActor
    private func applyDistinctSettings(to thread: ChatThread) {
        thread.isPinned = true
        thread.systemPrompt = "New grouped settings"
        thread.agentMode = true
        thread.projectContextEnabled = true
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = true
        thread.agentMemoryReviewEnabled = true
        thread.temperature = 1.2
        thread.topP = 0.8
        thread.topK = 22
        thread.minP = 0.05
        thread.seed = 42
        thread.repetitionPenalty = 1.1
        thread.repetitionContextSize = 64
        thread.presencePenalty = 0.5
        thread.presenceContextSize = 128
        thread.frequencyPenalty = 0.25
        thread.frequencyContextSize = 256
        thread.maxTokens = 777
        thread.historyLimit = 9
        thread.kvCacheMode = .quantized4Bit
        thread.kvGroupSize = 128
        thread.quantizedKVStart = 128
        thread.maxKVSize = 1024
        thread.reasoningStrength = .high
        thread.contextTokens = 0
        thread.automaticCompactionEnabled = false
        thread.automaticCompactionTriggerRatio = 0.8
        thread.automaticLongTaskContinuation = true
        thread.councilEnabled = true
        thread.councilExpertPresetID = PersonaPresetLibrary.defaultExpertID
        thread.councilCriticPresetID = PersonaPresetLibrary.defaultCriticID
        thread.councilChairPresetID = PersonaPresetLibrary.defaultChairID
        thread.workspaceAccessMode = .trustReads
    }

    @MainActor
    private func clearOptionalChoices(on thread: ChatThread) {
        thread.isPinnedStorage = nil
        thread.agentInstructionsEnabledStorage = nil
        thread.userMemoryEnabledStorage = nil
        thread.projectMemoryEnabledStorage = nil
        thread.agentMemoryReviewEnabledStorage = nil
        thread.kvCacheModeStorage = nil
        thread.kvGroupSizeStorage = nil
        thread.quantizedKVStartStorage = nil
        thread.maxKVSizeStorage = nil
        thread.reasoningStrengthStorage = nil
        thread.automaticCompactionEnabledStorage = nil
        thread.automaticCompactionTriggerRatioStorage = nil
        thread.automaticLongTaskContinuationStorage = nil
        thread.councilEnabledStorage = nil
        thread.councilAgentChoiceExplicitStorage = nil
        thread.councilExpertPresetIDStorage = nil
        thread.councilCriticPresetIDStorage = nil
        thread.councilChairPresetIDStorage = nil
        thread.workspaceAccessModeStorage = nil
    }
}

extension ChatSettingsPersistenceTests {
    @MainActor
    func testBuild293SamplingControlNormalizationPersistsAllTwelveFieldsWithoutChangingEffectiveSampling() throws {
        let fixture = try Fixture()
        defer { try? fixture.store.shutdown() }
        let thread = fixture.thread
        thread.samplingStyleChoiceStorage = "custom"
        thread.temperature = .nan; thread.topP = 7; thread.topK = 5000; thread.minP = -3
        thread.repetitionPenalty = 0; thread.repetitionContextSize = -10
        thread.presencePenalty = .infinity; thread.presenceContextSize = 9000
        thread.frequencyPenalty = -9; thread.frequencyContextSize = 0
        thread.seed = -9; thread.maxTokens = -4
        thread.systemPrompt = "Keep this instruction"; thread.kvCacheMode = .quantized4Bit
        let before = ConversationSamplingPresentation(thread: thread, model: nil)
        XCTAssertNotNil(ConversationSamplingSettings.normalization(for: thread, model: nil))
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor(),
            memoryStore: PersistentMemoryStore(globalRootURL: fixture.directory.appendingPathComponent("memory")))
        XCTAssertTrue(try ConversationSamplingSettings.canonicalizeIfIdle(thread, model: nil, store: fixture.store,
            runtime: runtime, isGenerating: false))
        XCTAssertNil(ConversationSamplingSettings.normalization(for: thread, model: nil), "Normalization must be idempotent")
        let context = try fixture.freshContext()
        let saved = try fixture.savedThread(in: context)
        let actual = [saved.temperature, saved.topP, Double(saved.topK), saved.minP, Double(saved.seed),
            saved.repetitionPenalty, Double(saved.repetitionContextSize), saved.presencePenalty,
            Double(saved.presenceContextSize), saved.frequencyPenalty, Double(saved.frequencyContextSize), Double(saved.maxTokens)]
        for (value, expected) in zip(actual, [0.6, 1, 4096, 0, -1, 1, 1, 0, 4096, -2, 1, 0]) {
            XCTAssertEqual(value, expected, accuracy: 0.000001)
        }
        XCTAssertEqual(saved.systemPrompt, "Keep this instruction"); XCTAssertEqual(saved.kvCacheMode, .quantized4Bit)
        XCTAssertEqual(saved.samplingStyleChoiceStorage, "custom")
        let after = ConversationSamplingPresentation(thread: saved, model: nil)
        XCTAssertEqual(after.usedValues, before.usedValues)
        XCTAssertEqual(after.parameters.frequencyPenalty, before.parameters.frequencyPenalty)
        XCTAssertEqual(after.parameters.seed, before.parameters.seed)
        XCTAssertEqual(after.parameters.maxTokens, before.parameters.maxTokens)
        XCTAssertEqual(after.outputLimitExplanation, "Automatic uses the remaining context.")
        XCTAssertEqual(after.detail(for: \ChatThread.maxTokens).value, "Automatic")
        XCTAssertEqual(after.controlValue(for: \ChatThread.maxTokens) as? Int, 0)
        saved.maxTokens = 17
        let explicit = ConversationSamplingPresentation(thread: saved, model: nil)
        XCTAssertEqual(explicit.outputLimitExplanation, "Maximum tokens to generate.")
        XCTAssertEqual(explicit.detail(for: \ChatThread.maxTokens).value, "17")
        XCTAssertEqual(explicit.controlValue(for: \ChatThread.maxTokens) as? Int, 17)
        XCTAssertEqual(after.controlValue(for: \ChatThread.repetitionPenalty) as? Double, 1)
        XCTAssertEqual(after.detail(for: \ChatThread.repetitionPenalty).value, "1")
    }
}


extension ChatSettingsPersistenceTests {
    @MainActor
    func testBuild293TypedSamplingValuesRoundTripThroughSQLiteUsedAndTrace() throws {
        let fixture = try Fixture()
        defer { try? fixture.store.shutdown() }
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor(),
            memoryStore: PersistentMemoryStore(globalRootURL: fixture.directory.appendingPathComponent("memory")))
        let entries: [(ReferenceWritableKeyPath<ChatThread, Double>, ClosedRange<Double>, String)] = [
            (\.temperature, 0...2, "0.1234"), (\.topP, 0.05...1, "0.9876"),
            (\.minP, 0...1, "0.0012"), (\.repetitionPenalty, Double(Float(GenerationPolicy.minimumRepetitionPenalty))...2, "1.123456"),
            (\.presencePenalty, -2...2, "-0.456789"), (\.frequencyPenalty, -2...2, "0.234567")]
        for (key, range, text) in entries {
            let value = try XCTUnwrap(LLMiniNumericInput.value(text, in: range, locale: Locale(identifier: "en_US_POSIX")))
            try ConversationSamplingSettings.save(fixture.thread, store: fixture.store, runtime: runtime, operation: "type sampling input") {
                $0[keyPath: key] = value; $0.samplingStyleChoiceStorage = "custom"
                ConversationSamplingSettings.normalization(for: $0, model: nil)?($0)
            }
            XCTAssertEqual(SamplingPresentation.number(fixture.thread[keyPath: key]), text)
        }
        let before = ChatSettingsSnapshot(fixture.thread)
        for (key, range, _) in entries {
            for invalid in ["", "no number", "NaN", "Infinity", "1.2.3", "0.123456789", "1.123456789", String(range.lowerBound - 0.1), String(range.upperBound + 0.1)] {
                XCTAssertNil(LLMiniNumericInput.value(invalid, in: range, locale: Locale(identifier: "en_US_POSIX")), invalid)
            }
            XCTAssertTrue(range.contains(fixture.thread[keyPath: key]))
        }
        XCTAssertEqual(ChatSettingsSnapshot(fixture.thread), before)
        let context = try fixture.freshContext(), saved = try fixture.savedThread(in: context)
        XCTAssertEqual(ChatSettingsSnapshot(saved), before)
        let presentation = ConversationSamplingPresentation(thread: saved, model: nil)
        for (key, _, text) in entries {
            XCTAssertEqual(SamplingPresentation.number(saved[keyPath: key]), text)
            XCTAssertEqual(SamplingPresentation.number(try XCTUnwrap(presentation.controlValue(for: key) as? Double)), text)
            XCTAssertEqual(presentation.detail(for: key).value, text)
        }
        let trace = AgentPassSampling(presentation.parameters)
        XCTAssertEqual(trace.traceSummary, "Agent sampling: " + presentation.usedValues + " source=custom")
        XCTAssertTrue(presentation.usedValues.hasSuffix("frequency=0.234567"))
        XCTAssertEqual(LLMiniNumericInput.value("0,1234", in: 0...2, locale: Locale(identifier: "fr_FR")), 0.1234)
        XCTAssertNil(LLMiniNumericInput.value("0,1234", in: 0...2, locale: Locale(identifier: "en_US")))
        XCTAssertEqual(LLMiniNumericInput.value("०.१२३४", in: 0...2, locale: Locale(identifier: "hi_IN")), 0.1234)
    }
}


extension ChatSettingsPersistenceTests {
    @MainActor
    func testBuild293SliderOriginHundredthsPersistWithoutQuantizingTypedReads() throws {
        let fixture = try Fixture()
        defer { try? fixture.store.shutdown() }
        let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor(),
            memoryStore: PersistentMemoryStore(globalRootURL: fixture.directory.appendingPathComponent("memory")))
        let entries: [(ReferenceWritableKeyPath<ChatThread, Double>, ClosedRange<Double>, Double, String)] = [
            (\.temperature, 0...2, 0.60178745, "0.6"), (\.topP, 0.05...1, 0.9876543, "0.99"),
            (\.minP, 0...1, 0.1234567, "0.12"),
            (\.repetitionPenalty, Double(Float(GenerationPolicy.minimumRepetitionPenalty))...2, 1.0850186, "1.09"),
            (\.presencePenalty, -2...2, -0.456789, "-0.46"), (\.frequencyPenalty, -2...2, 0.234567, "0.23")]
        for (key, range, raw, expected) in entries {
            let snapped = LLMiniNumericInput.sliderValue(raw, in: range, step: 0.01)
            XCTAssertEqual(SamplingPresentation.number(snapped), expected)
            try ConversationSamplingSettings.save(fixture.thread, store: fixture.store, runtime: runtime, operation: "drag sampling slider") {
                $0[keyPath: key] = snapped; $0.samplingStyleChoiceStorage = "custom"
                ConversationSamplingSettings.normalization(for: $0, model: nil)?($0)
            }
        }
        let before = ChatSettingsSnapshot(fixture.thread)
        let saved = try fixture.savedThread(in: fixture.freshContext())
        XCTAssertEqual(ChatSettingsSnapshot(saved), before)
        let presentation = ConversationSamplingPresentation(thread: saved, model: nil)
        for (key, _, _, text) in entries {
            XCTAssertEqual(SamplingPresentation.number(saved[keyPath: key]), text)
            XCTAssertEqual(presentation.detail(for: key).value, text)
        }
        XCTAssertEqual(AgentPassSampling(presentation.parameters).traceSummary, "Agent sampling: " + presentation.usedValues + " source=custom")
        XCTAssertTrue(presentation.usedValues.hasSuffix("frequency=0.23"))
        XCTAssertEqual(LLMiniNumericInput.sliderValue(-3, in: -2...2, step: 0.01), -2)
        XCTAssertEqual(LLMiniNumericInput.sliderValue(3, in: -2...2, step: 0.01), 2)
        XCTAssertEqual(LLMiniNumericInput.value("0.1234", in: 0...2), 0.1234)
    }
}

extension ChatSettingsPersistenceTests {
    @MainActor
    func testPostAnswerReviewRequiresAnExplicitPersistedChoiceAndRollsBackFailedEdits() throws {
        let fixture = try Fixture()
        defer { try? fixture.store.shutdown() }
        let thread = fixture.thread
        XCTAssertNil(thread.agentMemoryReviewEnabledStorage)
        XCTAssertFalse(thread.agentMemoryReviewEnabled)
        XCTAssertFalse(thread.runtimeDescriptor.agentMemoryReviewEnabled)
        XCTAssertFalse(ChatRunSettings(thread: thread).agentMemoryReviewEnabled)
        try fixture.store.setChatSetting(thread, keyPath: \.agentMemoryReviewEnabled, value: true,
            operation: "enable post-answer review")
        let reopened = try fixture.savedThread(in: fixture.freshContext())
        XCTAssertEqual(reopened.agentMemoryReviewEnabledStorage, true)
        XCTAssertTrue(reopened.runtimeDescriptor.agentMemoryReviewEnabled)
        XCTAssertTrue(ChatRunSettings(thread: reopened).agentMemoryReviewEnabled)
        fixture.store.persistence.simulateSaveFailure(operation: "disable post-answer review")
        XCTAssertThrowsError(try fixture.store.setChatSetting(thread, keyPath: \.agentMemoryReviewEnabled,
            value: false, operation: "disable post-answer review"))
        XCTAssertEqual(thread.agentMemoryReviewEnabledStorage, true)
        XCTAssertEqual(try fixture.savedThread(in: fixture.freshContext()).agentMemoryReviewEnabledStorage, true)
        try fixture.store.setChatSetting(thread, keyPath: \.agentMemoryReviewEnabledStorage, value: nil,
            operation: "restore legacy post-answer review choice")
        XCTAssertNil(thread.agentMemoryReviewEnabledStorage)
        XCTAssertFalse(thread.agentMemoryReviewEnabled)
    }
}
