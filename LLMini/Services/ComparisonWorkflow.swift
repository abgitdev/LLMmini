import Foundation

/// Pair choices persist package identities, never code consent or a resident slot.
struct ComparisonConfiguration: Codable, Equatable, Sendable {
    var version = 1
    var revision = UUID()
    var left: ChatModelChoice?
    var right: ChatModelChoice?
    func validate() throws {
        guard version == 1 else { throw ChatModelRoutingError.invalidChoice }
        for choice in [left, right].compactMap({ $0 }) {
            try choice.validate()
            guard choice.use == .single else { throw ChatModelRoutingError.invalidChoice }
        }
    }
    static func decode(_ data: Data?) throws -> Self {
        guard let data else { return .init() }
        guard data.count <= 20_480 else { throw ChatModelRoutingError.invalidChoice }
        let value = try JSONDecoder().decode(Self.self, from: data)
        try value.validate()
        return value
    }
    @MainActor func models(in library: ModelLibrary) throws -> [DiscoveredModel] {
        try validate()
        return try [left, right].map { choice in
            guard let choice, let model = library.models.first(where: {
                $0.id == choice.modelIdentifier && $0.packageFormat == choice.format
            }) else { throw ChatModelRoutingError.unavailableModel }
            let selected = choice.prefersExternalEngine == true ? try model.selectingExternalFallback() : model
            guard selected.canLoadInChat else { throw ChatModelRoutingError.unavailableModel }
            return selected
        }
    }
}

struct ComparisonFlowState: Codable, Equatable, Sendable {
    enum Status: String, Codable, Sendable { case waiting, loading, running, completed, incomplete, interrupted, failed }
    struct Side: Codable, Equatable, Identifiable, Sendable {
        var id: Int
        let choice: ChatModelChoice
        let modelName: String
        let settings: TextAnswerSettings
        var status: Status = .waiting
        var phase: TextAnswerPhase = .reading
        var raw = ""
        var error: String?
        var metrics: TextAnswerMetrics?
        var contextLimit: Int?
        var messages: [TextAnswerMessage]?
        var loadSeconds: Double = 0
        var released = false
        var reasoning: String { ThinkingParser.parse(raw).thinking ?? "" }
        var answer: String { ThinkingParser.parse(raw).answer.trimmingCharacters(in: .whitespacesAndNewlines) }
    }
    let version: Int
    let pair: ComparisonConfiguration
    let question: String
    var system: String?
    var messages: [TextAnswerMessage]?
    var sides: [Side]
    var fatalError: String?
    var isValid: Bool {
        version == 1 && (try? pair.validate()) != nil && sides.map(\.id) == [0, 1]
            && sides.map(\.choice) == [pair.left, pair.right].compactMap { $0 }
            && !question.isEmpty && question.utf8.count <= ChatContentPolicy.maxUserPromptBytes
            && sides.allSatisfy { side in side.status != .completed || (side.released && side.metrics.map {
                TextAnswerOutput(raw: side.raw, metrics: $0).complete
            } == true) }
    }
    init(pair: ComparisonConfiguration, question: String, models: [DiscoveredModel], settings: [TextAnswerSettings]) {
        version = 1; self.pair = pair; self.question = question
        sides = zip(models.indices, models).map { index, model in
            Side(id: index, choice: index == 0 ? pair.left! : pair.right!, modelName: model.name, settings: settings[index])
        }
    }
    var transcript: String {
        sides.map { side in
            "### \(side.id == 0 ? "A" : "B") · \(side.modelName) [\(side.status.rawValue)]\n\n"
                + side.answer + (side.error.map { "\n\n[" + $0 + "]" } ?? "")
        }.joined(separator: "\n\n")
    }
}

enum TextAnswerError: LocalizedError {
    case toolCall, incomplete, release
    var errorDescription: String? {
        switch self {
        case .toolCall: String(localized: "A text-only answer emitted an unsupported tool call.")
        case .incomplete: String(localized: "The model stopped before completing its answer.")
        case .release: String(localized: "The previous model has not finished unloading. Try again after it unloads.")
        }
    }
}

struct ComparisonSideControl {
    let recordID: UUID
    let side: Int
    let task: Task<TextAnswerOutput, Error>
}
