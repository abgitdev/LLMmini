import Foundation

/// What a scheduled task sets for its runs beyond its model, folder and
/// access: how much the model thinks and the limit of that, the cap of the
/// context window, and what the mode itself needs (the Council roles, the
/// second model of a comparison, the folder Documents reads). Nil fields
/// leave the chat as it is, so a task saved before these existed runs as it
/// always did.
struct ScheduledTaskRunSettings: Codable, Equatable, Sendable {
    struct Council: Codable, Equatable, Sendable {
        var expert: String
        var critic: String
        var chair: String

        static var standard: Council {
            .init(expert: PersonaPresetLibrary.defaultExpertID, critic: PersonaPresetLibrary.defaultCriticID,
                  chair: PersonaPresetLibrary.defaultChairID)
        }
    }

    struct Comparison: Codable, Equatable, Sendable {
        /// The model on the right; the task's own model answers on the left.
        var second: ChatModelChoice
        var secondName: String?
    }

    struct Documents: Codable, Equatable, Sendable {
        var path: String
        var bookmark: Data
    }

    static let maximumEncodedBytes = 96 * 1_024

    var version = 1
    /// A raw `ReasoningStrength`; "none" is Thinking off.
    var thinking: String?
    /// A `ReasoningBudgetPolicy` limit: 0 is Automatic, -1 no limit.
    var reasoningLimit: Int?
    /// The upper bound of the context window in tokens; 0 is Auto.
    var contextCapTokens: Int?
    var council: Council?
    var comparison: Comparison?
    var documents: Documents?

    var thinkingStrength: ReasoningStrength? { thinking.flatMap(ReasoningStrength.init(rawValue:)) }

    var isEmpty: Bool {
        thinking == nil && reasoningLimit == nil && contextCapTokens == nil
            && council == nil && comparison == nil && documents == nil
    }

    static func decode(_ data: Data?) throws -> Self? {
        guard let data else { return nil }
        guard data.count <= maximumEncodedBytes,
              let value = try? JSONDecoder().decode(Self.self, from: data), value.version == 1 else {
            throw ScheduledTaskError.invalidRunSettings
        }
        return value
    }

    /// Nil when nothing is set: such a task stores no settings at all.
    func encoded() throws -> Data? {
        guard !isEmpty else { return nil }
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        let data = try encoder.encode(self)
        guard data.count <= Self.maximumEncodedBytes else { throw ScheduledTaskError.invalidRunSettings }
        return data
    }

    /// The settings as a task of this mode keeps them: valid values only, and
    /// only the configuration of its own mode. A comparison needs its second
    /// model and Documents its folder.
    func normalized(for mode: ScheduledTaskMode) throws -> Self {
        var accepted = Self()
        if let thinking {
            guard ReasoningStrength(rawValue: thinking) != nil else { throw ScheduledTaskError.invalidRunSettings }
            accepted.thinking = thinking
        }
        if let reasoningLimit {
            guard reasoningLimit == ReasoningBudgetPolicy.automaticLimit || reasoningLimit == ReasoningBudgetPolicy.unlimited
                    || ReasoningBudgetPolicy.limitRange.contains(reasoningLimit) else {
                throw ScheduledTaskError.invalidRunSettings
            }
            accepted.reasoningLimit = reasoningLimit
        }
        if let contextCapTokens {
            guard contextCapTokens >= 0 else { throw ScheduledTaskError.invalidRunSettings }
            accepted.contextCapTokens = contextCapTokens
        }
        switch mode {
        case .council:
            let roles = council ?? .standard
            guard [roles.expert, roles.critic, roles.chair].allSatisfy(PersonaPreset.isValidIdentifier) else {
                throw ScheduledTaskError.invalidRunSettings
            }
            accepted.council = roles
        case .comparison:
            guard let comparison else { throw ScheduledTaskError.comparisonNeedsSecondModel }
            try comparison.second.validate()
            guard comparison.second.use == .single else { throw ChatModelRoutingError.invalidChoice }
            accepted.comparison = comparison
        case .documents:
            guard let documents, !documents.path.isEmpty, !documents.bookmark.isEmpty else {
                throw ScheduledTaskError.documentsNeedFolder
            }
            accepted.documents = documents
        case .chat, .agent, .computer:
            break
        }
        return accepted
    }

    /// Writes the settings a run starts with to its chat, as the composer's
    /// own controls would. `first` is the model the run was frozen with: the
    /// left side of a comparison.
    @MainActor
    func apply(to thread: ChatThread, mode: ScheduledTaskMode, model: DiscoveredModel?, first: ChatModelChoice?) throws {
        if let strength = thinkingStrength {
            ScheduledThinkingPolicy.select(strength, on: thread, model: model, mode: mode)
        }
        if let contextCapTokens { thread.contextCapTokens = contextCapTokens }
        if mode == .council, let council {
            thread.councilExpertPresetID = council.expert
            thread.councilCriticPresetID = council.critic
            thread.councilChairPresetID = council.chair
        }
        if mode == .comparison {
            guard let comparison, let first else { throw ScheduledTaskError.comparisonNeedsSecondModel }
            let saved = try? ComparisonConfiguration.decode(thread.comparisonConfigurationData)
            // The same two models keep the pair the chat already has.
            if saved?.left?.modelIdentifier != first.modelIdentifier || saved?.left?.format != first.format
                || saved?.right?.modelIdentifier != comparison.second.modelIdentifier
                || saved?.right?.format != comparison.second.format {
                guard first.use == .single else { throw ChatModelRoutingError.invalidChoice }
                var pair = ComparisonConfiguration()
                pair.left = first
                pair.right = comparison.second
                thread.comparisonConfigurationData = try JSONEncoder().encode(pair)
            }
        }
    }

    /// True when the chat already runs as these settings ask.
    @MainActor
    func isApplied(to thread: ChatThread, mode: ScheduledTaskMode) -> Bool {
        switch mode {
        case .council:
            guard thread.councilEnabled, !thread.agentMode else { return false }
            guard let council else { return true }
            return thread.councilExpertPresetID == council.expert && thread.councilCriticPresetID == council.critic
                && thread.councilChairPresetID == council.chair
        case .comparison:
            guard thread.comparisonEnabledStorage == true, !thread.agentMode, !thread.councilEnabled,
                  let comparison, let pair = try? ComparisonConfiguration.decode(thread.comparisonConfigurationData) else {
                return false
            }
            return pair.right?.modelIdentifier == comparison.second.modelIdentifier
                && pair.right?.format == comparison.second.format
        case .documents:
            return !thread.agentMode && !thread.councilEnabled && thread.comparisonEnabledStorage != true
                && (try? ChatModelChoice.decode(thread.modelChoiceData))?.use == .retrievalText
        case .chat, .agent, .computer:
            return true
        }
    }
}

extension ScheduledTaskMode {
    /// Only an Agent run works in a project folder.
    var usesProjectFolder: Bool { self == .agent }

    /// The composer's mode of the same name: its title, its one line, and
    /// the thinking levels it offers.
    var composerMode: ComposerWorkMode {
        switch self {
        case .chat: .chat
        case .agent: .agent
        case .computer: .computer
        case .council: .council
        case .comparison: .comparison
        case .documents: .documents
        }
    }

    /// What the run's model choice is used for: Documents answers from a
    /// folder's files, every other mode is an ordinary single model.
    var modelUse: ChatModelChoice.Use { self == .documents ? .retrievalText : .single }
}

/// The task's own reasoning limit, in force for the whole of a run a schedule
/// started. Every other run reads the limit chosen in the composer.
enum ReasoningRunLimit {
    @TaskLocal static var current: Int?

    /// The operation with the limit in force; unchanged without one.
    @MainActor
    static func scoped(_ limit: Int?, _ operation: @escaping RunSupervisor.Operation) -> RunSupervisor.Operation {
        guard let limit else { return operation }
        return { id in try await $current.withValue(limit) { try await operation(id) } }
    }
}

extension ReasoningBudgetPolicy {
    /// The limit a pass reasons with: its run's own when a scheduled task
    /// set one, otherwise the one chosen in the composer.
    static func effectiveLimit(_ defaults: UserDefaults) -> Int {
        ReasoningRunLimit.current ?? (defaults.object(forKey: limitKey) as? Int ?? automaticLimit)
    }
}

/// What the Thinking row of a scheduled task offers for a model and a mode:
/// exactly the composer's choices for them.
enum ScheduledThinkingPolicy {
    /// The provider of a model that is not loaded, as the composer builds it.
    static func provider(for model: DiscoveredModel?) -> ModelRuntimeProvider? {
        guard let model else { return nil }
        return ModelRuntimeProvider(format: model.packageFormat == .gguf ? .gguf : .mlx,
            packageFormat: model.packageFormat, kind: model.kind, capabilities: model.runtimeCapabilities,
            externalMLX: model.externalEngine != nil)
    }

    static func presentation(model: DiscoveredModel?, mode: ScheduledTaskMode,
                             chosen: ReasoningStrength) -> ComposerThinkingPresentation {
        .make(provider: provider(for: model), thinking: chosen != .none, level: chosen, mode: mode.composerMode)
    }

    /// The levels to choose from; empty when the model has no control.
    static func options(model: DiscoveredModel?, mode: ScheduledTaskMode,
                        chosen: ReasoningStrength) -> [ReasoningStrength] {
        switch presentation(model: model, mode: mode, chosen: chosen) {
        case .effort(_, let options): options
        case .binary: [.none, .medium]
        case .alwaysOn, .unavailable: []
        }
    }

    /// The choice as the model can take it: a level it does not offer falls
    /// to the nearest one it does.
    static func resolved(_ chosen: ReasoningStrength, model: DiscoveredModel?, mode: ScheduledTaskMode) -> ReasoningStrength {
        switch presentation(model: model, mode: mode, chosen: chosen) {
        case .effort(let level, let options): level ?? (options.contains(chosen) ? chosen : (options.last ?? chosen))
        case .binary(let on): on ? .medium : .none
        case .alwaysOn, .unavailable: chosen
        }
    }

    static func isBinary(model: DiscoveredModel?, mode: ScheduledTaskMode) -> Bool {
        presentation(model: model, mode: mode, chosen: .medium).isBinary
    }

    /// A level shows its number ("Low · 4K") where the app limits the
    /// model's thought, in every mode (D3).
    static func offersLimit(model: DiscoveredModel?, mode: ScheduledTaskMode) -> Bool {
        ReasoningBudgetPolicy.limitsThought(provider(for: model))
    }

    /// Saves the level on the chat the way the composer's control does.
    @MainActor
    static func select(_ strength: ReasoningStrength, on thread: ChatThread, model: DiscoveredModel?,
                       mode: ScheduledTaskMode) {
        let provider = provider(for: model)
        let binary = ComposerThinkingPresentation.make(provider: provider, thinking: thread.thinkingEnabled,
            level: thread.reasoningStrength, mode: mode.composerMode).isBinary
        ConversationReasoningSettings.selectComposerStrength(strength, on: thread, binary: binary,
            agentBudget: provider?.usesAgentReasoningBudget == true)
    }

    /// The chat's current state as a task would store it.
    @MainActor
    static func current(of thread: ChatThread) -> ReasoningStrength {
        thread.thinkingEnabled ? thread.reasoningStrength : .none
    }
}

/// The Context row: Auto, and the model's own window sizes below the one it
/// loads with. The per-chat value only lowers the window; raising it stays
/// in the model's memory controls.
enum ScheduledContextPolicy {
    /// 0 (Auto) first, then the sizes below `selected`, ascending.
    static func choices(modelChoices: [Int], selected: Int) -> [Int] {
        [0] + modelChoices.filter { $0 > 0 && $0 < selected }.sorted()
    }

    static func choices(model: DiscoveredModel?) -> [Int] {
        guard let model else { return [0] }
        let selected = ModelLoadMemory.selectedContext(model: model)
        return choices(modelChoices: ModelLoadMemory.contextChoices(model: model, selected: selected), selected: selected)
    }

    /// The window the model loads with; nil without a model.
    static func automatic(model: DiscoveredModel?) -> Int? {
        model.map { ModelLoadMemory.selectedContext(model: $0) }
    }

    /// A stored cap the model no longer offers reads as Auto.
    static func resolved(_ cap: Int, choices: [Int]) -> Int {
        choices.contains(cap) ? cap : 0
    }
}
