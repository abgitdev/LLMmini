import Foundation
import MLXLMCommon
import CryptoKit

struct AgentHandoffContext: Codable, Hashable, Sendable {
    let system: String
    let thinkingEnabled: Bool
    let reasoningStrength: ReasoningStrength
    let maxTokens: Int
}

struct AgentModelHandoffReceipt: Codable, Hashable, Sendable {
    let from: AgentRuntime.ModelRuntimeBinding
    let to: AgentRuntime.ModelRuntimeBinding
    let afterStep: Int
    let promptTokens: Int
    let contextLimit: Int
    let stateFingerprint: String
    let createdAt: Date
}

enum AgentModelHandoffError: LocalizedError {
    case unavailable(String)
    var errorDescription: String? { if case .unavailable(let reason) = self { reason } else { nil } }
}

enum AgentModelHandoffPolicy {
    static func validateRenderedTemplate(_ rendered: String, markers: [String]) throws {
        guard markers.allSatisfy({ rendered.contains($0) }) else {
            throw AgentModelHandoffError.unavailable(String(localized: "The target template omitted task or tool-result content."))
        }
    }

    static func validate(_ state: AgentRuntime.AgentState) throws {
        if state.toolCapabilityManifestStorage?.modelRuntime.externalBindingDigest != nil {
            throw AgentModelHandoffError.unavailable(ExternalAgentProtocol.foregroundOnly)
        }
        guard let manifest = state.toolCapabilityManifestStorage,
              state.toolCapabilityManifestPreparationStorage == .frozen,
              try manifest.canonicalSHA256() == state.toolCapabilityManifestSHA256Storage,
              state.permissionProfile == manifest.permissionProfile,
              state.workspaceRootBindingStorage == manifest.workspaceRoot,
              state.handoffContextStorage != nil else {
            throw AgentModelHandoffError.unavailable(String(localized: "This task has no complete saved context for model handoff."))
        }
        guard manifest.computerApp == nil, manifest.computerTarget == nil,
              state.councilConfigurationStorage == nil else {
            throw AgentModelHandoffError.unavailable(String(localized: "Model handoff is unavailable for Computer and Council tasks."))
        }
        if let unknown = AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: state) {
            throw AgentModelHandoffError.unavailable(AgentRuntime.InterruptedToolCallPolicy.manualReviewMessage(for: unknown))
        }
        guard (state.modelHandoffsStorage?.count ?? 0) < 16 else {
            throw AgentModelHandoffError.unavailable(String(localized: "The model handoff limit was reached."))
        }
        if let goal = state.goalProgress {
            guard goal.deadline > .now, goal.reservedSteps < goal.policy.maximumSteps,
                  goal.reservedAttempts < goal.policy.maximumAttempts,
                  goal.outcome == nil || goal.outcome?.kind == .blocked else {
                throw AgentModelHandoffError.unavailable(String(localized: "The saved task has no remaining budget."))
            }
        }
        guard state.dispatchedActionCount < state.maximumSteps else {
            throw AgentModelHandoffError.unavailable(String(localized: "The saved task has no remaining budget."))
        }
    }

    static func fingerprint(_ state: AgentRuntime.AgentState) throws -> String {
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        return SHA256.hash(data: try encoder.encode(state)).map { String(format: "%02x", $0) }.joined()
    }

    static func replacingModel(in state: AgentRuntime.AgentState,
                               with model: AgentRuntime.ModelRuntimeBinding) throws -> AgentRuntime.AgentState {
        try validate(state)
        let previous = state.toolCapabilityManifestStorage!
        guard model.modelIdentifier != previous.modelRuntime.modelIdentifier,
              model.toolCalling == .declared, model.modelKind == previous.modelRuntime.modelKind,
              model.format == previous.modelRuntime.format,
              model.promptFamily == previous.modelRuntime.promptFamily else {
            throw AgentModelHandoffError.unavailable(String(localized: "Choose a different model with compatible tools, model kind and runtime dialect."))
        }
        let manifest = try AgentRuntime.ToolCapabilityManifest(
            registeredDefinitions: previous.registeredDefinitions,
            modelVisibleSchemaJSON: previous.modelVisibleSchemaJSON,
            modelVisibleToolNames: previous.modelVisibleToolNames,
            permissionProfile: previous.permissionProfile, modelRuntime: model,
            workspaceRoot: previous.workspaceRoot, computerTarget: nil, mcpServers: previous.mcpServers,
            projectMemoryEnabled: previous.projectMemoryEnabled,
            automaticLongTaskContinuationEnabled: previous.automaticLongTaskContinuationEnabled,
            toolExposureBinding: previous.toolExposureBinding)
        var result = state
        result.toolCapabilityManifestStorage = manifest
        result.toolCapabilityManifestSHA256Storage = try manifest.canonicalSHA256()
        return result
    }
}

extension AgentRuntime.AgentState {
    var handoffPromptSuffix: String {
        guard modelHandoffsStorage?.isEmpty == false else { return "" }
        return "\nOwner-authorized model handoff. Continue this same task from the saved next step; never replay completed or unknown mutations. No authority or budget was added.\n"
            + AgentContextEngine.canonicalCompactionSummary(for: self)
            + (goalClarifications.isEmpty ? "" : "\nOwner Goal clarifications (existing limits unchanged):\n"
                + goalClarifications.joined(separator: "\n"))
    }
}

struct AgentModelHandoffPreview {
    let recordID: UUID
    let originalStateData: Data
    let originalChoiceData: Data?
    let originalDescriptor: ChatRuntimeDescriptor
    let target: DiscoveredModel
    let state: AgentRuntime.AgentState
    let packageFingerprint: String
    let promptTokens: Int
    let contextLimit: Int
}
