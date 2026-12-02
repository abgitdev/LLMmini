import Foundation

enum ChatSettingsMutationError: LocalizedError {
    case unsupportedSetting

    var errorDescription: String? {
        "This field is not a chat setting"
    }
}

/// Exact compensation for a synchronous settings edit. Capture raw optional
/// storage so a failed edit does not silently turn legacy defaults into choices.
/// Workspace bookmarks/identity, transcript, queue, run proof and compaction
/// evidence deliberately stay outside this bounded value snapshot.
struct ChatSettingsSnapshot: Equatable {
    let isPinnedStorage: Bool?
    let systemPrompt: String
    let agentMode: Bool
    let projectContextEnabled: Bool
    let projectAccessModeStorage: String?
    let commandHandlingChosenStorage: Bool?
    let commandsDisabledStorage: Bool?
    let agentInstructionsEnabledStorage: Bool?
    let userMemoryEnabledStorage: Bool?
    let projectMemoryEnabledStorage: Bool?
    let agentMemoryReviewEnabledStorage: Bool?
    let temperature: Double
    let topP: Double
    let samplingStyleChoiceStorage: String?
    let topK: Int
    let minP: Double
    let seed: Int64
    let repetitionPenalty: Double
    let repetitionContextSize: Int
    let presencePenalty: Double
    let presenceContextSize: Int
    let frequencyPenalty: Double
    let frequencyContextSize: Int
    let maxTokens: Int
    let historyLimit: Int
    let quantizedKV: Bool
    let kvCacheModeStorage: String?
    let kvGroupSizeStorage: Int?
    let quantizedKVStartStorage: Int?
    let maxKVSizeStorage: Int?
    let schedulingToolsEnabledStorage: Bool?
    let subagentsEnabledStorage: Bool?
    let livePlanExpandedStorage: Bool?
    let planningEnabledStorage: Bool?
    let thinkingEnabled: Bool
    let reasoningStrengthStorage: String?
    var contextTokens: Int
    let contextCapTokens: Int
    let automaticCompactionEnabledStorage: Bool?
    let automaticCompactionTriggerRatioStorage: Double?
    let automaticLongTaskContinuationStorage: Bool?
    let comparisonEnabledStorage: Bool?
    let comparisonConfigurationData: Data?
    let councilEnabledStorage: Bool?
    let councilAgentChoiceExplicitStorage: Bool?
    let councilExpertPresetIDStorage: String?
    let councilCriticPresetIDStorage: String?
    let councilChairPresetIDStorage: String?
    let workspaceAccessModeStorage: String?

    @MainActor
    init(_ thread: ChatThread) {
        isPinnedStorage = thread.isPinnedStorage
        systemPrompt = thread.systemPrompt
        agentMode = thread.agentMode
        projectContextEnabled = thread.projectContextEnabled
        projectAccessModeStorage = thread.projectAccessModeStorage
        commandHandlingChosenStorage = thread.commandHandlingChosenStorage
        commandsDisabledStorage = thread.commandsDisabledStorage
        agentInstructionsEnabledStorage = thread.agentInstructionsEnabledStorage
        userMemoryEnabledStorage = thread.userMemoryEnabledStorage
        projectMemoryEnabledStorage = thread.projectMemoryEnabledStorage
        agentMemoryReviewEnabledStorage = thread.agentMemoryReviewEnabledStorage
        temperature = thread.temperature
        topP = thread.topP
        samplingStyleChoiceStorage = thread.samplingStyleChoiceStorage
        topK = thread.topK
        minP = thread.minP
        seed = thread.seed
        repetitionPenalty = thread.repetitionPenalty
        repetitionContextSize = thread.repetitionContextSize
        presencePenalty = thread.presencePenalty
        presenceContextSize = thread.presenceContextSize
        frequencyPenalty = thread.frequencyPenalty
        frequencyContextSize = thread.frequencyContextSize
        maxTokens = thread.maxTokens
        historyLimit = thread.historyLimit
        quantizedKV = thread.quantizedKV
        kvCacheModeStorage = thread.kvCacheModeStorage
        kvGroupSizeStorage = thread.kvGroupSizeStorage
        quantizedKVStartStorage = thread.quantizedKVStartStorage
        maxKVSizeStorage = thread.maxKVSizeStorage
        schedulingToolsEnabledStorage = thread.schedulingToolsEnabledStorage
        subagentsEnabledStorage = thread.subagentsEnabledStorage
        livePlanExpandedStorage = thread.livePlanExpandedStorage
        planningEnabledStorage = thread.planningEnabledStorage
        thinkingEnabled = thread.thinkingEnabled
        reasoningStrengthStorage = thread.reasoningStrengthStorage
        contextTokens = thread.contextTokens
        contextCapTokens = thread.contextCapTokens
        automaticCompactionEnabledStorage = thread.automaticCompactionEnabledStorage
        automaticCompactionTriggerRatioStorage = thread.automaticCompactionTriggerRatioStorage
        automaticLongTaskContinuationStorage = thread.automaticLongTaskContinuationStorage
        comparisonEnabledStorage = thread.comparisonEnabledStorage
        comparisonConfigurationData = thread.comparisonConfigurationData
        councilEnabledStorage = thread.councilEnabledStorage
        councilAgentChoiceExplicitStorage = thread.councilAgentChoiceExplicitStorage
        councilExpertPresetIDStorage = thread.councilExpertPresetIDStorage
        councilCriticPresetIDStorage = thread.councilCriticPresetIDStorage
        councilChairPresetIDStorage = thread.councilChairPresetIDStorage
        workspaceAccessModeStorage = thread.workspaceAccessModeStorage
    }

    @MainActor
    func restore(on thread: ChatThread) {
        thread.isPinnedStorage = isPinnedStorage
        thread.systemPrompt = systemPrompt
        thread.agentMode = agentMode
        thread.projectContextEnabled = projectContextEnabled
        thread.projectAccessModeStorage = projectAccessModeStorage
        thread.commandHandlingChosenStorage = commandHandlingChosenStorage
        thread.commandsDisabledStorage = commandsDisabledStorage
        thread.agentInstructionsEnabledStorage = agentInstructionsEnabledStorage
        thread.userMemoryEnabledStorage = userMemoryEnabledStorage
        thread.projectMemoryEnabledStorage = projectMemoryEnabledStorage
        thread.agentMemoryReviewEnabledStorage = agentMemoryReviewEnabledStorage
        thread.temperature = temperature
        thread.topP = topP
        thread.samplingStyleChoiceStorage = samplingStyleChoiceStorage
        thread.topK = topK
        thread.minP = minP
        thread.seed = seed
        thread.repetitionPenalty = repetitionPenalty
        thread.repetitionContextSize = repetitionContextSize
        thread.presencePenalty = presencePenalty
        thread.presenceContextSize = presenceContextSize
        thread.frequencyPenalty = frequencyPenalty
        thread.frequencyContextSize = frequencyContextSize
        thread.maxTokens = maxTokens
        thread.historyLimit = historyLimit
        thread.quantizedKV = quantizedKV
        thread.kvCacheModeStorage = kvCacheModeStorage
        thread.kvGroupSizeStorage = kvGroupSizeStorage
        thread.quantizedKVStartStorage = quantizedKVStartStorage
        thread.maxKVSizeStorage = maxKVSizeStorage
        thread.schedulingToolsEnabledStorage = schedulingToolsEnabledStorage
        thread.subagentsEnabledStorage = subagentsEnabledStorage
        thread.livePlanExpandedStorage = livePlanExpandedStorage
        thread.planningEnabledStorage = planningEnabledStorage
        thread.thinkingEnabled = thinkingEnabled
        thread.reasoningStrengthStorage = reasoningStrengthStorage
        thread.contextTokens = contextTokens
        thread.contextCapTokens = contextCapTokens
        thread.automaticCompactionEnabledStorage = automaticCompactionEnabledStorage
        thread.automaticCompactionTriggerRatioStorage = automaticCompactionTriggerRatioStorage
        thread.automaticLongTaskContinuationStorage = automaticLongTaskContinuationStorage
        thread.comparisonEnabledStorage = comparisonEnabledStorage
        thread.comparisonConfigurationData = comparisonConfigurationData
        thread.councilEnabledStorage = councilEnabledStorage
        thread.councilAgentChoiceExplicitStorage = councilAgentChoiceExplicitStorage
        thread.councilExpertPresetIDStorage = councilExpertPresetIDStorage
        thread.councilCriticPresetIDStorage = councilCriticPresetIDStorage
        thread.councilChairPresetIDStorage = councilChairPresetIDStorage
        thread.workspaceAccessModeStorage = workspaceAccessModeStorage
    }

    @MainActor
    static func supports<Value>(_ keyPath: ReferenceWritableKeyPath<ChatThread, Value>) -> Bool {
        supportedKeyPaths.contains(keyPath)
    }

    @MainActor
    private static let supportedKeyPaths: Set<PartialKeyPath<ChatThread>> = [
        \ChatThread.isPinnedStorage,
        \ChatThread.systemPrompt,
        \ChatThread.agentMode,
        \ChatThread.projectContextEnabled,
        \ChatThread.projectAccessModeStorage,
        \ChatThread.commandHandlingChosenStorage,
        \ChatThread.commandsDisabledStorage,
        \ChatThread.agentInstructionsEnabledStorage,
        \ChatThread.userMemoryEnabledStorage,
        \ChatThread.projectMemoryEnabledStorage,
        \ChatThread.agentMemoryReviewEnabledStorage,
        \ChatThread.temperature,
        \ChatThread.topP,
        \ChatThread.samplingStyleChoiceStorage,
        \ChatThread.topK,
        \ChatThread.minP,
        \ChatThread.seed,
        \ChatThread.repetitionPenalty,
        \ChatThread.repetitionContextSize,
        \ChatThread.presencePenalty,
        \ChatThread.presenceContextSize,
        \ChatThread.frequencyPenalty,
        \ChatThread.frequencyContextSize,
        \ChatThread.maxTokens,
        \ChatThread.historyLimit,
        \ChatThread.quantizedKV,
        \ChatThread.kvCacheModeStorage,
        \ChatThread.kvGroupSizeStorage,
        \ChatThread.quantizedKVStartStorage,
        \ChatThread.maxKVSizeStorage,
        \ChatThread.schedulingToolsEnabled,
        \ChatThread.schedulingToolsEnabledStorage,
        \ChatThread.subagentsEnabled,
        \ChatThread.subagentsEnabledStorage,
        \ChatThread.planningEnabled,
        \ChatThread.livePlanExpandedStorage,
        \ChatThread.planningEnabledStorage,
        \ChatThread.thinkingEnabled,
        \ChatThread.reasoningStrengthStorage,
        \ChatThread.contextTokens,
        \ChatThread.contextCapTokens,
        \ChatThread.automaticCompactionEnabledStorage,
        \ChatThread.automaticCompactionTriggerRatioStorage,
        \ChatThread.automaticLongTaskContinuationStorage,
        \ChatThread.comparisonEnabledStorage,
        \ChatThread.comparisonConfigurationData,
        \ChatThread.councilEnabledStorage,
        \ChatThread.councilAgentChoiceExplicitStorage,
        \ChatThread.councilExpertPresetIDStorage,
        \ChatThread.councilCriticPresetIDStorage,
        \ChatThread.councilChairPresetIDStorage,
        \ChatThread.workspaceAccessModeStorage,
        \ChatThread.isPinned,
        \ChatThread.agentInstructionsEnabled,
        \ChatThread.userMemoryEnabled,
        \ChatThread.projectMemoryEnabled,
        \ChatThread.agentMemoryReviewEnabled,
        \ChatThread.kvCacheMode,
        \ChatThread.kvGroupSize,
        \ChatThread.quantizedKVStart,
        \ChatThread.maxKVSize,
        \ChatThread.reasoningStrength,
        \ChatThread.automaticCompactionEnabled,
        \ChatThread.automaticCompactionTriggerRatio,
        \ChatThread.automaticLongTaskContinuation,
        \ChatThread.councilEnabled,
        \ChatThread.councilExpertPresetID,
        \ChatThread.councilCriticPresetID,
        \ChatThread.councilChairPresetID,
        \ChatThread.workspaceAccessMode,
    ]
}
