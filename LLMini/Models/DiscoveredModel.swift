import Foundation

struct DiscoveredModel: Identifiable, Hashable, Sendable {
    /// Canonical package path: the stable identity, and the guard against symlink duplicates.
    let id: String
    let name: String
    let sourceURL: URL
    let kind: ModelKind
    let sizeBytes: Int64
    let capabilities: ModelCapabilities
    let modelProfile: ModelProfile?
    let modelProfileSource: String
    let profileBaseModelMatch: ModelProfile.BaseModelMatch?
    let cardSampling: ModelCardSampling
    let ggufSampling: ModelProfile.Sampling
    let profilePackageSampling: ModelProfile.Sampling
    var preparedMetadata: PreparedModelMetadata
    let packageFormat: ModelPackageFormat
    let architecture: String?
    let quantizationLabel: String?
    let ggufHeader: GGUFHeaderSummary?
    let incompatibilities: [ModelIncompatibilityReason]
    let isLoadable: Bool
    let mtpCapability: MTPPackageCapability?
    var externalEngine: ExternalMLXEngine.ChatBinding?
    /// An available adapter is separate from the runtime chosen for a conversation.
    var externalFallback: ExternalMLXEngine.ChatBinding?
    /// A bundled installer can make this package available; it grants no code consent.
    var suggestedExternalAdapter: ExternalModelAdapters.Package? = nil
    var isDownloadIncomplete: Bool { incompatibilities.contains(where: \.isIncompleteDownload) }
    var canLoadInChat: Bool { !isDownloadIncomplete && (externalEngine?.isAuthorized ?? isLoadable) }
    var prefersAgentThinkingOff: Bool { externalEngine?.agent?.defaultThinkingOff == true }
    var runtimeCapabilities: ModelCapabilities {
        guard let externalEngine else {
            guard isLoadable, capabilities.toolCalling != .declared else { return capabilities }
            return ModelCapabilities(contextWindow: capabilities.contextWindow,
                visionInput: capabilities.visionInput, videoInput: capabilities.videoInput,
                audioInput: capabilities.audioInput, toolCalling: .declared,
                thinkingControl: capabilities.thinkingControl, reasoningEffortControl: capabilities.reasoningEffortControl,
                reasoningStrengths: capabilities.reasoningStrengths, thinkingHistory: capabilities.thinkingHistory,
                recommendedSampling: capabilities.recommendedSampling)
        }
        return ModelCapabilities(contextWindow: capabilities.contextWindow,
            toolCalling: externalEngine.agent == nil ? .unknown : .declared,
            thinkingControl: capabilities.thinkingControl,
            reasoningEffortControl: capabilities.reasoningEffortControl,
            reasoningStrengths: capabilities.reasoningStrengths,
            thinkingHistory: capabilities.thinkingHistory,
            recommendedSampling: capabilities.recommendedSampling)
    }
    private let probedIncompatibilityDescription: String
    /// The chat template pre-opens <think>, so reasoning streams without an opening tag.
    let preOpensThinking: Bool

    /// A folder name is shown in the model list, pickers and the delete
    /// confirmation. Controls and invisible format characters (bidirectional
    /// overrides among them) are spelled out so the name reads as it is.
    static func shownName(_ name: String) -> String {
        func hidden(_ scalar: Unicode.Scalar) -> Bool {
            scalar != "\u{200D}" && [.control, .format, .lineSeparator, .paragraphSeparator]
                .contains(scalar.properties.generalCategory)
        }
        guard name.unicodeScalars.contains(where: hidden) else { return name }
        var shown = ""
        for scalar in name.unicodeScalars {
            if hidden(scalar) { shown += String(format: "\\u{%04X}", scalar.value) } else { shown.unicodeScalars.append(scalar) }
        }
        return shown
    }

    init(name: String? = nil, inspection: ModelPackageInspection) {
        id = inspection.canonicalURL.path
        self.name = Self.shownName(name ?? inspection.canonicalURL.lastPathComponent)
        sourceURL = inspection.canonicalURL
        kind = inspection.kind
        sizeBytes = inspection.sizeBytes
        capabilities = inspection.capabilities
        let metadata = inspection.samplingMetadata
        cardSampling = metadata.card
        ggufSampling = metadata.gguf
        modelProfile = metadata.profile
        modelProfileSource = metadata.profileSource
        profileBaseModelMatch = metadata.baseModelMatch
        profilePackageSampling = metadata.package
        preparedMetadata = inspection.preparedMetadata
        packageFormat = inspection.format
        architecture = inspection.architecture
        quantizationLabel = inspection.quantizationLabel
        ggufHeader = inspection.ggufHeader
        incompatibilities = inspection.incompatibilities
        isLoadable = inspection.isLoadable
        mtpCapability = inspection.mtpCapability
        probedIncompatibilityDescription = inspection.incompatibilityDescription
        preOpensThinking = inspection.preOpensThinking
    }

    var contextLength: Int? {
        capabilities.contextWindow
    }

    var formatLabel: String {
        switch packageFormat {
        case .mlxSafetensors:
            return "MLX Safetensors"
        case .gguf:
            if let ggufHeader { return "GGUF v\(ggufHeader.version)" }
            return "GGUF"
        case .unknown:
            return String(localized: "Unknown format")
        }
    }

    var runtimeLabel: String {
        switch packageFormat {
        case .mlxSafetensors: "MLX"
        case .gguf: "GGUF"
        case .unknown: String(localized: "Unknown")
        }
    }

    var architectureLabel: String {
        guard let architecture, !architecture.isEmpty else {
            return String(localized: "Architecture unknown")
        }
        return architecture
    }

    var formatDetailLabel: String {
        "\(formatLabel) · \(architectureLabel)"
    }

    var ggufHeaderLabel: String? {
        guard packageFormat == .gguf, let ggufHeader else { return nil }
        let tensorNoun = ggufHeader.tensorCount == 1 ? "tensor" : "tensors"
        let metadataNoun = ggufHeader.metadataCount == 1
            ? "metadata entry"
            : "metadata entries"
        return "Header declares \(ggufHeader.tensorCount) \(tensorNoun) · "
            + "\(ggufHeader.metadataCount) \(metadataNoun)"
    }

    var supportLabel: String {
        if isDownloadIncomplete { return String(localized: "Download incomplete") }
        if isLoadable {
            if packageFormat == .gguf {
                return capabilities.visionInput == .declared
                    ? (capabilities.videoInput == .declared
                        ? "Text + images + local video frames · detected mmproj"
                        : "Text + images via llama.cpp · detected mmproj")
                    : "Text via llama.cpp"
            }
            return "Eligible to load"
        }
        if packageFormat == .gguf {
            let hasHeaderFailure = incompatibilities.contains { reason in
                if case .unsupportedRuntimeFormat(.gguf) = reason { return false }
                return true
            }
            return hasHeaderFailure ? "Incompatible GGUF" : "Recognized, not loadable"
        }
        return "Incompatible"
    }

    /// The GGUF lane has no architecture list of its own, so a package the MLX
    /// runtime cannot build is often available as a GGUF that simply runs. Not
    /// offered for packages that are not language models at all.
    var suggestsGGUFAlternative: Bool {
        guard !isLoadable, packageFormat == .mlxSafetensors else { return false }
        return incompatibilities.contains { reason in
            switch reason {
            case .unsupportedArchitecture, .requiresCustomModelCode: true
            default: false
            }
        }
    }

    var incompatibilityDescription: String {
        if !probedIncompatibilityDescription.isEmpty {
            return probedIncompatibilityDescription
        }
        if isLoadable { return "" }

        switch packageFormat {
        case .mlxSafetensors:
            return "The MLX Safetensors package is not loadable."
        case .gguf:
            return "The pinned MLX Swift runtime recognizes GGUF but cannot load it."
        case .unknown:
            return "The model format is not supported by the pinned MLX Swift runtime."
        }
    }

    /// `diskBackedParameterBytes`: what a loaded MLX runtime actually reads from disk.
    func refreshed(with inspection: ModelPackageInspection, diskBackedParameterBytes: Int? = nil) -> DiscoveredModel {
        var result = DiscoveredModel(name: name, inspection: inspection)
        if inspection.format == .mlxSafetensors, let diskBackedParameterBytes {
            result.preparedMetadata = result.preparedMetadata.loaded(diskBackedParameterBytes: diskBackedParameterBytes)
        }
        result.externalEngine = externalEngine
        result.externalFallback = externalFallback
        result.suggestedExternalAdapter = suggestedExternalAdapter
        return result
    }

    func selectingExternalFallback() throws -> DiscoveredModel {
        guard isLoadable, let externalFallback else { throw ChatModelRoutingError.unavailableModel }
        var result = self
        result.externalEngine = externalFallback
        return result
    }

    func hasSameRuntime(as other: DiscoveredModel) -> Bool {
        id == other.id && packageFormat == other.packageFormat && externalEngine == other.externalEngine
    }

    var sizeLabel: String {
        isDownloadIncomplete ? String(localized: "Download incomplete")
            : ByteCountFormatter.string(fromByteCount: sizeBytes, countStyle: .file)
    }

    var speculativeDecodingNote: String? {
        guard isLoadable, externalEngine == nil else { return nil }
        return mtpCapability?.runtimeReason
    }
}

/// Model families LLMmini recognizes although the bundled MLX runtime does not
/// implement them yet. Only presentation reads this list, and only to explain
/// `.unsupportedArchitecture`; the probe's decision does not change. Once a model
/// type is registered in `LLMTypeRegistry` / `VLMTypeRegistry` next to its
/// implementation in `Packages/LocalMLXLM`, the probe stops reporting it and this
/// explanation disappears by itself, so entries never have to be removed.
struct AwaitedModelFamily: Equatable, Sendable {
    let displayName: String
    /// Lowercase. Matches this model_type exactly and every model_type `<modelType>_…`.
    let modelType: String

    static let all: [AwaitedModelFamily] = [
        AwaitedModelFamily(displayName: "Qwen4", modelType: "qwen4"),
    ]

    func matches(architecture: String) -> Bool {
        let architecture = architecture.lowercased()
        return architecture == modelType || architecture.hasPrefix(modelType + "_")
    }

    static func matching(_ incompatibilities: [ModelIncompatibilityReason]) -> (family: AwaitedModelFamily, architecture: String)? {
        for case .unsupportedArchitecture(let architecture) in incompatibilities {
            if let family = all.first(where: { $0.matches(architecture: architecture) }) {
                return (family, architecture)
            }
        }
        return nil
    }
}

/// UI availability follows the same positive capability gate as submission.
/// Package declarations remain separate when a backend cannot expose them.
struct ModelUsagePresentation: Equatable {
    enum Mode: CaseIterable {
        case chat, agent, computer
        var title: String {
            switch self {
            case .chat: String(localized: "Chat")
            case .agent: String(localized: "Agent")
            case .computer: String(localized: "Computer")
            }
        }
    }

    let modes: [Mode]
    let inputs: [String]
    let unavailableReason: String?
    /// Set when `unavailableReason` explains a family that awaits a runtime update.
    let awaitedFamily: AwaitedModelFamily?
    let isSpeechModel: Bool

    init(model: DiscoveredModel) {
        let native = model.isLoadable && model.externalEngine == nil
        let external = model.externalEngine != nil
        isSpeechModel = ["auk-base", "auk-flash"].contains(model.architecture?.lowercased() ?? "")
            && model.incompatibilities.contains(.notALanguageModel)
        var awaitedFamily: AwaitedModelFamily?
        if model.isDownloadIncomplete {
            modes = []
            inputs = []
            unavailableReason = ModelIncompatibilityReason.incompleteDownload.localizedDescription
        } else if native || external {
            modes = native && model.capabilities.toolCalling == .declared && !DefaultToolProtocol.selected(for: model)
                ? [.chat, .agent, .computer] : native || model.externalEngine?.agent != nil ? [.chat, .agent] : [.chat]
            inputs = native ? [
                model.capabilities.visionInput == .declared ? String(localized: "Images") : nil,
                model.capabilities.videoInput == .declared ? String(localized: "Video frames") : nil
            ].compactMap { $0 } : []
            unavailableReason = nil
        } else {
            modes = []
            inputs = []
            if isSpeechModel {
                unavailableReason = String(localized: "This speech model is not supported here. Choose a language model for Chat or Agent.")
            } else if model.incompatibilities.contains(.notALanguageModel) {
                unavailableReason = String(localized: "This package is not a language model.")
            } else if let reason = model.incompatibilities.first(where: {
                if case .requiresDedicatedRuntime = $0 { return true }; return false
            }) {
                unavailableReason = reason.localizedDescription
            } else if let awaited = AwaitedModelFamily.matching(model.incompatibilities) {
                let family = awaited.family.displayName, architecture = awaited.architecture
                awaitedFamily = awaited.family
                unavailableReason = String(localized: "\(family) models need a newer MLX runtime than this version of LLMmini includes. Architecture \(architecture) will work after an LLMmini update that adds it.")
            } else if let architecture = model.architecture, model.incompatibilities.contains(where: {
                switch $0 {
                case .unsupportedArchitecture, .requiresCustomModelCode: true
                default: false
                }
            }) {
                unavailableReason = String(localized: "Architecture \(architecture) is not built into LLMmini. LLMmini does not run Python code shipped inside model folders.")
            } else {
                unavailableReason = model.incompatibilities.first?.localizedDescription ?? model.incompatibilityDescription
            }
        }
        self.awaitedFamily = awaitedFamily
    }

    var modeSummary: String {
        modes.isEmpty
            ? (isSpeechModel ? String(localized: "Speech synthesis") : String(localized: "Unavailable in this app"))
            : modes.map(\.title).joined(separator: " · ")
    }
    var supportsAgent: Bool { modes.contains(.agent) }
}

/// Whether a model can be loaded, and the words shown when it cannot.
enum ModelAvailabilityStatus: Equatable {
    case loadable
    case downloadIncomplete
    /// A bundled runtime adapter can make the package available.
    case requiresAdapter
    /// A recognized model family that the bundled MLX runtime does not implement yet.
    case awaitsRuntimeUpdate(reason: String)
    case notSupported(reason: String)

    init(model: DiscoveredModel) {
        if model.isDownloadIncomplete {
            self = .downloadIncomplete
        } else if model.isLoadable || model.externalEngine != nil {
            self = .loadable
        } else if model.suggestedExternalAdapter != nil {
            self = .requiresAdapter
        } else {
            let usage = ModelUsagePresentation(model: model)
            let reason = usage.unavailableReason ?? model.incompatibilityDescription
            self = usage.awaitedFamily == nil ? .notSupported(reason: reason) : .awaitsRuntimeUpdate(reason: reason)
        }
    }

    var isLoadable: Bool { self == .loadable }

    /// The short label of the status chip; a loadable model has none.
    var chip: String? {
        switch self {
        case .loadable: nil
        case .downloadIncomplete: String(localized: "Download incomplete")
        case .requiresAdapter: String(localized: "Requires adapter")
        case .awaitsRuntimeUpdate: String(localized: "After MLX update")
        case .notSupported: String(localized: "Not supported")
        }
    }

    var explanation: String? {
        switch self {
        case .loadable: nil
        case .downloadIncomplete: ModelIncompatibilityReason.incompleteDownload.localizedDescription
        case .requiresAdapter:
            String(localized: "Install the included runtime adapter to use this model. Running its code still requires your confirmation.")
        case .awaitsRuntimeUpdate(let reason), .notSupported(let reason): reason
        }
    }
}
