import Foundation
import SwiftData
import CoreFoundation
import llama
import CryptoKit
import Darwin

/// Card knowledge only; templates, tokenizer and generation_config stay in the package.
struct ModelProfile: Codable, Hashable, Sendable {
    struct BaseModelMatch: Codable, Hashable, Sendable {
        let baseModel: String
        let modelType: String
        let codingSampling: Sampling?
        let variant: String?
        let evidence: String?
    }
    struct Match: Codable, Hashable, Sendable {
        let file: String
        let sha256: String
        let modelType: String?
        let cardSHA256: String?
    }
    struct Source: Codable, Hashable, Sendable {
        struct Line: Codable, Hashable, Sendable {
            let number: Int
            let text: String
        }
        let cardURL: String?
        let localCard: String?
        let lines: [Line]
    }
    struct Sampling: Codable, Hashable, Sendable {
        var temperature: Double?
        var topP: Double?
        var topK: Int?
        var minP: Double?
        var presencePenalty: Double?
        var repetitionPenalty: Double?

        var isValid: Bool {
            func inRange(_ value: Double?, _ range: ClosedRange<Double>) -> Bool {
                value.map { $0.isFinite && range.contains($0) } ?? true
            }
            return inRange(temperature, 0...2) && inRange(topP, 0.05...1)
                && inRange(minP, 0...1) && inRange(presencePenalty, -2...2)
                && inRange(repetitionPenalty, 0...2) && (topK.map { (0...100_000).contains($0) } ?? true)
        }

        @MainActor
        func apply(to thread: ChatThread) {
            if let temperature { thread.temperature = temperature }
            if let topP { thread.topP = topP }
            if let topK { thread.topK = topK }
            if let minP { thread.minP = minP }
            if let presencePenalty { thread.presencePenalty = presencePenalty }
            if let repetitionPenalty { thread.repetitionPenalty = repetitionPenalty }
        }

        var summary: String {
            let values = [("T", temperature), ("P", topP), ("minP", minP),
             ("presence", presencePenalty), ("repeat", repetitionPenalty)]
                .compactMap { name, value in value.map { "\(name)=\($0.formatted())" } }
            return (values + (topK.map { ["K=\($0)"] } ?? [])).joined(separator: " · ")
        }

        func merging(_ supplement: Self?) -> Self {
            Self(temperature: supplement?.temperature ?? temperature, topP: supplement?.topP ?? topP,
                 topK: supplement?.topK ?? topK, minP: supplement?.minP ?? minP,
                 presencePenalty: supplement?.presencePenalty ?? presencePenalty,
                 repetitionPenalty: supplement?.repetitionPenalty ?? repetitionPenalty)
        }
    }

    let schemaVersion: Int
    let id: String
    let matches: [Match]
    let baseModelMatches: [BaseModelMatch]?
    let source: [Source]?
    let codingSampling: Sampling?
    let generalSampling: Sampling?
    let agentReasoningLevel: ReasoningStrength?

    var isValid: Bool {
        schemaVersion == 1 && !id.isEmpty && id.utf8.count <= 160
            && !matches.isEmpty && matches.count <= 16
            && matches.allSatisfy {
                ($0.file == "config.json" || $0.file == "ggufMetadataPrefix")
                    && $0.sha256.count == 64 && $0.sha256.allSatisfy { $0.isHexDigit }
                    && ($0.cardSHA256.map { $0.count == 64 && $0.allSatisfy { $0.isHexDigit } } ?? true)
                    && ($0.modelType?.utf8.count ?? 0) <= 160
            }
            && (baseModelMatches?.count ?? 0) <= 16 && (baseModelMatches ?? []).allSatisfy {
                !$0.baseModel.isEmpty && $0.baseModel.utf8.count <= 256 && !$0.modelType.isEmpty
                    && $0.modelType.utf8.count <= 160 && ($0.codingSampling?.isValid ?? true)
                    && ($0.variant?.utf8.count ?? 0) <= 160 && ($0.evidence?.utf8.count ?? 0) <= 2048
            }
            && (codingSampling?.isValid ?? true) && (generalSampling?.isValid ?? true)
            && agentReasoningLevel != ReasoningStrength.none
            && (source?.count ?? 0) <= 8 && (source ?? []).allSatisfy {
                ($0.cardURL?.utf8.count ?? 0) <= 1_024 && ($0.localCard?.utf8.count ?? 0) <= 256
                    && $0.lines.count <= 32 && $0.lines.allSatisfy { $0.number > 0 && $0.text.utf8.count <= 4_096 }
            }
    }

    var sourceSummary: String {
        let sources = (source ?? []).map {
            let lines = $0.lines.map { String($0.number) }.joined(separator: ",")
            return ($0.cardURL ?? $0.localCard ?? "README.md") + (lines.isEmpty ? "" : " L" + lines)
        }
        return sources.isEmpty ? String(localized: "No local model card is available.")
            : String(localized: "Source: \(sources.joined(separator: " · "))")
    }
}

/// Immutable discovery output. UI construction and model refresh only copy it.
struct ModelSamplingMetadata: Hashable, Sendable {
    var profile: ModelProfile? = nil
    var profileSource = "bundled profile"
    var baseModelMatch: ModelProfile.BaseModelMatch? = nil
    var card = ModelCardSampling()
    var package = ModelProfile.Sampling()
    var gguf = ModelProfile.Sampling()
    static let empty = Self()

    static func load(at url: URL, format: ModelPackageFormat, architecture: String?,
        gguf: ModelProfile.Sampling = .init()) async throws -> Self {
        let worker = Task.detached(priority: .userInitiated) {
            try Task.checkCancellation()
            let match = ModelProfileLibrary.matchedProfile(at: url, architecture: architecture)
            let result = Self(profile: match?.profile, profileSource: match?.source ?? "bundled profile",
                baseModelMatch: match?.baseModelMatch, card: ModelCardSampling.read(at: url),
                package: ModelProfileLibrary.packageSampling(at: url, format: format, recommendation: nil), gguf: gguf)
            try Task.checkCancellation()
            return result
        }
        return try await withTaskCancellationHandler(operation: { try await worker.value }, onCancel: { worker.cancel() })
    }
}

/// A cache hit requires the same path, size, modification date and file identity.
/// Symlinks bypass this cache and retain the caller's existing read validation.
struct ModelMetadataFileStamp: Hashable, Sendable {
    let path: String
    let size: Int
    let modified: Date
    let identity: String
    let revision: RegularFileIdentity

    static func read(_ url: URL) -> Self? {
        let fresh = URL(fileURLWithPath: url.path)
        guard let values = try? fresh.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey,
            .fileSizeKey, .contentModificationDateKey, .fileResourceIdentifierKey]),
            values.isRegularFile == true, values.isSymbolicLink != true,
            let size = values.fileSize, let date = values.contentModificationDate,
            let revision = try? BoundedFileReader.identity(at: fresh) else { return nil }
        return Self(path: fresh.path, size: size, modified: date,
            identity: String(describing: values.fileResourceIdentifier), revision: revision)
    }
}

final class ModelMetadataCache<Key: Hashable, Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [Key: Value] = [:]
    func value(for key: Key) -> Value? { lock.withLock { values[key] } }
    func insert(_ value: Value, for key: Key) {
        lock.withLock {
            if values.count >= 256 { values.removeAll(keepingCapacity: true) }
            values[key] = value
        }
    }
}

enum ModelProfileLibrary {
    private static let maximumFileBytes = 64 * 1_024
    private static let dataCache = ModelMetadataCache<ModelMetadataFileStamp, Data>()
    private static let profileCache = ModelMetadataCache<ModelMetadataFileStamp, ModelProfile>()
    private static let prefixDigestCache = ModelMetadataCache<ModelMetadataFileStamp, String>()

    private static func directFiles(at directory: URL, maximumEntries: Int, maximumMatches: Int,
                                    matches: (URL) -> Bool) -> [URL] {
        guard !Task.isCancelled, let iterator = FileManager.default.enumerator(at: directory,
            includingPropertiesForKeys: nil, options: [.skipsSubdirectoryDescendants, .skipsHiddenFiles]) else { return [] }
        var files: [URL] = [], visited = 0
        while let file = iterator.nextObject() as? URL {
            guard !Task.isCancelled, visited < maximumEntries else { return [] }
            visited += 1
            if matches(file) {
                guard files.count < maximumMatches else { return [] }
                files.append(file)
            }
        }
        return files.sorted { $0.path.utf8.lexicographicallyPrecedes($1.path.utf8) }
    }

    private static func readProfile(_ file: URL) -> ModelProfile? {
        let stamp = ModelMetadataFileStamp.read(file)
        if let stamp, let value = profileCache.value(for: stamp) { return value }
        guard let data = boundedData(at: file), let profile = try? JSONDecoder().decode(ModelProfile.self, from: data),
              profile.isValid else { return nil }
        if let stamp, stamp == ModelMetadataFileStamp.read(file) { profileCache.insert(profile, for: stamp) }
        return profile
    }

    static var localProfilesDirectory: URL? {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first?
            .appendingPathComponent(LocalChatStore.directoryName, isDirectory: true)
            .appendingPathComponent("ModelProfiles", isDirectory: true)
    }

    static func matchedProfile(at package: URL, architecture: String?) -> (profile: ModelProfile, source: String, baseModelMatch: ModelProfile.BaseModelMatch?)? {
        let support = localProfilesDirectory
        let bundled = Bundle.main.resourceURL?.appendingPathComponent("ModelProfiles", isDirectory: true)
        let config = boundedData(at: package.appendingPathComponent("config.json"))
        let cardDigest = boundedData(at: package.appendingPathComponent("README.md")).map(digest)
        let configType = config.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }?["model_type"] as? String
        let gguf = directFiles(at: package, maximumEntries: 2_048, maximumMatches: 16) {
            $0.pathExtension.lowercased() == "gguf" && !$0.lastPathComponent.lowercased().contains("mmproj")
        }.compactMap { url -> String? in
                guard !Task.isCancelled else { return nil }
                let stamp = ModelMetadataFileStamp.read(url)
                if let stamp, let cached = prefixDigestCache.value(for: stamp) { return cached }
                guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
                defer { try? handle.close() }
                guard let data = try? handle.read(upToCount: 4_096), data.count == 4_096,
                      data.prefix(4) == Data("GGUF".utf8) else { return nil }
                let value = digest(data)
                if let stamp, stamp == ModelMetadataFileStamp.read(url) { prefixDigestCache.insert(value, for: stamp) }
                return value
            }
        let fingerprints = ["config.json": config.map(digest).map { [$0] } ?? [],
                            "ggufMetadataPrefix": gguf]
        // Match exact SHA256 of config.json (or the first 4096 GGUF metadata bytes),
        // plus model_type/architecture and card SHA256 when supplied. Folder/display names never identify a model.
        // A matching valid user profile takes precedence; malformed/unknown versions are ignored.
        var catalogs: [[(ModelProfile, String)]] = []
        for (directory, source) in [(support, "local model profile"), (bundled, "bundled profile")] {
            guard let directory else { continue }
            var catalog: [(ModelProfile, String)] = []
            let files = directFiles(at: directory, maximumEntries: 2_048, maximumMatches: 128) { $0.pathExtension == "json" }
            for file in files {
                guard !Task.isCancelled else { return nil }
                guard let profile = readProfile(file) else { continue }
                catalog.append((profile, source))
                if profile.matches.contains(where: {
                    (fingerprints[$0.file] ?? []).contains($0.sha256.lowercased())
                        && ($0.modelType == nil || $0.modelType == configType || $0.modelType == architecture)
                        && ($0.cardSHA256 == nil || $0.cardSHA256 == cardDigest)
                }) { return (profile, source, nil) }
            }
            catalogs.append(catalog)
        }
        // Exact fingerprints always win, including an exact bundled match over
        // an unrelated generic local match. Base identity is card data, never a
        // package/folder/display name or a link in a profile's source notes.
        if let text = boundedData(at: package.appendingPathComponent("README.md")).flatMap({ String(data: $0, encoding: .utf8) }),
           let identity = ModelCardBaseIdentity.parse(text), let type = configType ?? architecture {
            for catalog in catalogs {
                let candidates = catalog.flatMap { profile, source in
                    (profile.baseModelMatches ?? []).filter {
                        $0.baseModel.lowercased() == identity.baseModel.lowercased() && $0.modelType == type
                    }.map { (profile: profile, source: source, baseModelMatch: $0) }
                }
                if candidates.count == 1 { return candidates[0] }
                if candidates.count > 1 { return nil }
            }
        }
        return nil
    }

    static func packageSampling(at url: URL, format: ModelPackageFormat,
                                recommendation: ModelSamplingRecommendations?) -> ModelProfile.Sampling {
        guard let data = boundedData(at: url.appendingPathComponent("generation_config.json")),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return .init() }
        return SamplingField.sampling(json.compactMapValues { value in
            guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
            return number.doubleValue
        })
    }

    static func boundedData(at url: URL) -> Data? {
        guard !Task.isCancelled else { return nil }
        let stamp = ModelMetadataFileStamp.read(url)
        if let stamp, let value = dataCache.value(for: stamp) { return value }
        guard let snapshot = try? BoundedFileReader.read(at: url, maximumBytes: maximumFileBytes),
              !snapshot.isTruncated else { return nil }
        let data = snapshot.data
        if let stamp, stamp == ModelMetadataFileStamp.read(url) { dataCache.insert(data, for: stamp) }
        return data
    }

    static func roundedGGUFFloat32(_ value: Float) -> Double {
        (Double(value) * 10_000).rounded() / 10_000
    }

    private static func digest(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

struct ModelCardBaseIdentity: Hashable, Sendable {
    let baseModel: String
    let relation: String?

    static func parse(_ text: String) -> Self? {
        let lines = text.components(separatedBy: .newlines)
        guard lines.first?.trimmingCharacters(in: .whitespacesAndNewlines) == "---",
              let end = lines.dropFirst().firstIndex(where: { $0.trimmingCharacters(in: .whitespacesAndNewlines) == "---" }) else { return nil }
        var bases: [String] = [], relation: String?
        var seenBase = false, seenRelation = false, readingList = false, identityScalar = false
        func scalar(_ raw: String) -> String {
            let value = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if let quote = value.first, quote == "\"" || quote == "'" {
                guard value.count >= 2, value.last == quote else { return "" }
                return String(value.dropFirst().dropLast())
            }
            guard value.last != "\"", value.last != "'" else { return "" }
            return value
        }
        for line in lines[1..<end] {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty || trimmed.hasPrefix("#") { continue }
            let topLevel = !line.hasPrefix(" ") && !line.hasPrefix("\t")
            if readingList, topLevel, trimmed.hasPrefix("- ") {
                bases.append(scalar(String(trimmed.dropFirst(2))))
                continue
            }
            if !topLevel {
                if readingList {
                    guard trimmed.hasPrefix("- ") else { return nil }
                    bases.append(scalar(String(trimmed.dropFirst(2))))
                } else if identityScalar { return nil }
                continue
            }
            readingList = false; identityScalar = false
            guard let colon = trimmed.firstIndex(of: ":") else { continue }
            let key = scalar(String(trimmed[..<colon]))
            let value = String(trimmed[trimmed.index(after: colon)...]).trimmingCharacters(in: .whitespaces)
            if key == "base_model" {
                guard !seenBase else { return nil }; seenBase = true
                readingList = value.isEmpty; identityScalar = !readingList
                if value.hasPrefix("["), value.hasSuffix("]") {
                    bases += value.dropFirst().dropLast().split(separator: ",").map { scalar(String($0)) }
                } else if !value.isEmpty { bases.append(scalar(value)) }
            } else if key == "base_model_relation" {
                guard !seenRelation else { return nil }; seenRelation = true
                identityScalar = true
                relation = scalar(value).lowercased()
            }
        }
        guard bases.count == 1, let base = bases.first,
              base.range(of: #"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$"#, options: .regularExpression) != nil,
              relation == nil || ["quantized", "converted"].contains(relation!) else { return nil }
        return Self(baseModel: base, relation: relation)
    }
}

/// Estimate for this base M4's memory-bandwidth class: 60 GB/s sustained
/// weight reads (half its 120 GB/s nominal bandwidth), divided by active bytes.
/// This is a default-selection heuristic, never presented as a measured rate.
/// MoE uses the configured active expert share; missing geometry is dense.
enum AgentModelSpeed {
    static func activeWeightFraction(config outer: [String: Any]) -> Double {
        let config = outer["text_config"] as? [String: Any] ?? outer
        guard let experts = (config["num_experts"] as? NSNumber)?.doubleValue,
              let active = (config["num_experts_per_tok"] as? NSNumber)?.doubleValue,
              experts.isFinite, active.isFinite, experts > 0, active > 0, active <= experts else { return 1 }
        return active / experts
    }

    static func estimatedTokensPerSecond(weightBytes: Int64, activeFraction: Double) -> Double? {
        guard weightBytes > 0, activeFraction.isFinite, activeFraction > 0, activeFraction <= 1 else { return nil }
        return 60_000_000_000 / (Double(weightBytes) * activeFraction)
    }

    @MainActor
    static func measured(model: DiscoveredModel, context: ModelContext?) -> Double? {
        guard let context else { return nil }
        let identifier = model.id, path = model.sourceURL.path
        var request = FetchDescriptor<AgentRunRecord>(predicate: #Predicate {
            $0.modelIdentifier == identifier || $0.modelSourcePath == path
        }, sortBy: [SortDescriptor(\.createdAt, order: .reverse)])
        request.fetchLimit = 1
        guard let record = try? context.fetch(request).first,
              let data = record.generationMetricsData,
              let metrics = try? JSONDecoder().decode(GenerationRunMetrics.self, from: data) else { return nil }
        return measured(metrics)
    }

    static func measured(_ metrics: GenerationRunMetrics) -> Double? {
        var tokens = 0.0, seconds = 0.0
        // Archived passes already have content-free totals. Only pair timings
        // whose token counts are known, to avoid dividing unrelated sums.
        if let totals = metrics.evidence?.totals,
           totals.known["generated"] == totals.known["seconds.decode"],
           let count = totals.counts["generated"], count > 0,
           let time = totals.seconds["decode"], time.isFinite, time > 0 {
            tokens += Double(count); seconds += time
        }
        for pass in metrics.passes {
            guard let count = pass.generationTokens, count > 0,
                  let time = pass.decodeSeconds, time.isFinite, time > 0 else { continue }
            tokens += Double(count); seconds += time
        }
        return tokens > 0 && seconds > 0 ? tokens / seconds : nil
    }

    static func recommended(_ level: ReasoningStrength, tokensPerSecond: Double?) -> ReasoningStrength {
        guard let speed = tokensPerSecond, speed.isFinite, speed > 0, speed < 10 else { return level }
        return level == .high || level == .xhigh ? .medium : level
    }
}

@MainActor
enum ModelProfileDefaults {
    nonisolated static func isUntouched(_ thread: ChatThread) -> Bool {
        if let style = thread.samplingStyleChoiceStorage {
            return ["default", "recommended", "agentDefault", "automatic"].contains(style)
        }
        // Older stores have no explicit style marker. Only recognizable factory
        // values migrate; an unmarked personal choice remains personal.
        let base = thread.temperature == ChatGenerationDefaults.temperature && thread.topP == ChatGenerationDefaults.topP
        let agent = thread.agentMode && thread.temperature == 0.6 && thread.topP == 0.95
        return (base || agent) && thread.topK == 0 && thread.minP == 0
            && thread.repetitionPenalty == 0 && thread.presencePenalty == 0
            && thread.frequencyPenalty == 0 && thread.seed == -1
    }

    static func needsAdoption(_ thread: ChatThread) -> Bool {
        isUntouched(thread) || (thread.agentMode && thread.samplingStyleChoiceStorage != nil
            && thread.messages.isEmpty && thread.runRecords.isEmpty && thread.reasoningStrengthStorage == nil)
    }

    static func recommendedLevel(model: DiscoveredModel, measuredSpeed: Double?) -> ReasoningStrength {
        let levels = model.capabilities.reasoningStrengths.filter { $0 != .none }
        // The owner's former fixed limit, carried into a level (D3), is what a
        // new chat thinks with wherever the model can take that level.
        if let carried = ThinkingLevelMigration.defaultLevel(), levels.isEmpty || levels.contains(carried) {
            return carried
        }
        let speed = measuredSpeed ?? AgentModelSpeed.estimatedTokensPerSecond(weightBytes: model.sizeBytes,
            activeFraction: model.preparedMetadata.activeWeightFraction)
        let suggested = AgentModelSpeed.recommended(model.modelProfile?.agentReasoningLevel ?? .medium,
            tokensPerSecond: speed)
        let available = speed.map { $0 < 10 } == true
            ? levels.filter { $0 == .low || $0 == .medium } : levels
        let level = available.isEmpty || available.contains(suggested) ? suggested
            : available.contains(.medium) ? .medium : available.contains(.high) ? .high : available.last ?? .medium
        return level
    }

    static func applyIfNeeded(to thread: ChatThread, model: DiscoveredModel) {
        guard needsAdoption(thread) else { return }
        if isUntouched(thread) {
            model.automaticSampling(agent: thread.agentMode, thinking: thread.thinkingEnabled).values.apply(to: thread)
            thread.samplingStyleChoiceStorage = "automatic"
        }
        if thread.agentMode, thread.messages.isEmpty, thread.runRecords.isEmpty,
           thread.reasoningStrengthStorage == nil || thread.reasoningStrengthStorage?.hasPrefix("recommended:") == true {
            let level = recommendedLevel(model: model, measuredSpeed: AgentModelSpeed.measured(model: model, context: thread.modelContext))
            thread.thinkingEnabled = true
            thread.reasoningStrengthStorage = "recommended:" + level.rawValue
        }
    }
}

/// Each field keeps its own provenance so a partial card cannot hide a fallback.
enum SamplingField: String, CaseIterable, Codable, Sendable {
    case temperature, topP = "top_p", topK = "top_k", minP = "min_p"
    case repetition = "repetition_penalty", presence = "presence_penalty"

    var keyPath: WritableKeyPath<ModelProfile.Sampling, Double?>? {
        switch self {
        case .temperature: \.temperature
        case .topP: \.topP
        case .minP: \.minP
        case .repetition: \.repetitionPenalty
        case .presence: \.presencePenalty
        case .topK: nil
        }
    }
    func value(in sampling: ModelProfile.Sampling) -> Double? {
        self == .topK ? sampling.topK.map(Double.init) : keyPath.flatMap { sampling[keyPath: $0] }
    }
    func valid(_ value: Double) -> Bool {
        guard value.isFinite else { return false }
        switch self {
        case .temperature, .repetition: return (0...2).contains(value)
        case .topP: return (0.05...1).contains(value)
        case .minP: return (0...1).contains(value)
        case .presence: return (-2...2).contains(value)
        case .topK: return (0...4096).contains(value) && value.rounded() == value
        }
    }
    func set(_ value: Double, in sampling: inout ModelProfile.Sampling) {
        if self == .topK { sampling.topK = Int(value) }
        else if let keyPath { sampling[keyPath: keyPath] = value }
    }
    static func named(_ name: String) -> Self? {
        let key = name.lowercased().replacingOccurrences(of: "-", with: "_")
            .replacingOccurrences(of: " ", with: "_")
        return Self(rawValue: key == "temp" ? "temperature" : key == "repeat_penalty" ? "repetition_penalty" : key)
    }
    static func sampling(_ values: [String: Double]) -> ModelProfile.Sampling {
        var sampling = ModelProfile.Sampling()
        for (key, value) in values {
            if let field = named(key), field.valid(value) { field.set(value, in: &sampling) }
        }
        return sampling
    }
}

enum SamplingPresentation {
    static func number(_ value: Double) -> String {
        let text = String(Float(value))
        return text.hasSuffix(".0") ? String(text.dropLast(2)) : text
    }
}

struct ResolvedModelSampling: Sendable {
    var values = ModelProfile.Sampling()
    var sources: [SamplingField: String] = [:]
    var variants: [String] = []
    var notes: [String] = []

    mutating func fill(_ sampling: ModelProfile.Sampling, source: (SamplingField) -> String) {
        for field in SamplingField.allCases where field.value(in: values) == nil {
            if let value = field.value(in: sampling), field.valid(value) {
                field.set(value, in: &values)
                sources[field] = source(field)
            }
        }
    }
    var effectiveValues: ModelProfile.Sampling {
        var effective = values
        if let repetition = effective.repetitionPenalty {
            effective.repetitionPenalty = repetition == 0 ? 1 : max(GenerationPolicy.minimumRepetitionPenalty, repetition)
        }
        return effective
    }
    var sourceSummary: String {
        SamplingField.allCases.map { "\($0.rawValue):\(sources[$0] ?? "custom")" }.joined(separator: "; ")
    }
    var mainSource: String {
        let sourceValues = Array(sources.values)
        if sourceValues.contains(where: { $0.hasPrefix("bundled profile") }) { return String(localized: "from the bundled model profile") }
        if sourceValues.contains(where: { $0.hasPrefix("local model profile") }) { return String(localized: "from the local model profile") }
        if sourceValues.contains(where: { $0.hasPrefix("model card") }) { return String(localized: "from the model card") }
        if sourceValues.contains(where: { $0.hasPrefix("generation_config") }) { return String(localized: "from generation_config") }
        if sourceValues.contains(where: { $0.hasPrefix("GGUF metadata") }) { return String(localized: "from GGUF metadata") }
        if let family = sourceValues.first(where: { $0.hasPrefix("architecture:") }) {
            return String(localized: "from architecture family profile") + " (" + family.dropFirst("architecture:".count) + ")"
        }
        if sourceValues.contains("default") { return String(localized: "standard defaults") }
        return String(localized: "Custom")
    }
    var formattedValues: [(SamplingField, String)] {
        SamplingField.allCases.compactMap { field in
            field.value(in: effectiveValues).map { (field, SamplingPresentation.number($0)) }
        }
    }
    var summary: String {
        let names: [SamplingField: String] = [.temperature: "temperature", .topP: "top-p", .topK: "top-k",
            .minP: "min-p", .repetition: "repetition", .presence: "presence"]
        let values = formattedValues.map { "\(names[$0.0]!) \($0.1)" }.joined(separator: " · ")
        return String(localized: "Automatic") + " — " + mainSource + ": " + values
    }

}

/// A conservative Markdown reader: assignments count only in recommendation
/// sections. Benchmark data, conflicting unlabeled alternatives and prose are
/// deliberately left for the next source in the resolution order.
struct ModelCardSampling: Hashable, Sendable {
    struct Entry: Hashable, Sendable {
        let field: SamplingField
        let value: Double
        let file: String
        let line: Int
        let context: String
    }
    var entries: [Entry] = []
    var notes: [String] = []

    private struct CardCacheKey: Hashable { let stamp: ModelMetadataFileStamp; let relative: String }
    private static let parsedFileCache = ModelMetadataCache<CardCacheKey, Self>()

    struct Discovery: Sendable {
        let files: [URL]
        let complete: Bool
        let visitedEntries: Int
        let directories: [DirectoryRevision]
    }

    struct DirectoryRevision: Equatable, Sendable {
        let path: String
        let root: ValidatedWorkspaceRoot
        let revision: RegularFileIdentity

        static func read(_ url: URL) -> Self? {
            try? WorkspaceRootValidator.withValidatedDirectoryDescriptor(url) { root, descriptor in
                var status = stat()
                guard fstat(descriptor, &status) == 0 else { throw POSIXError(.EIO) }
                return Self(path: url.path, root: root, revision: .init(device: Int64(status.st_dev),
                    inode: UInt64(status.st_ino), size: status.st_size,
                    modificationSeconds: Int64(status.st_mtimespec.tv_sec), modificationNanoseconds: Int64(status.st_mtimespec.tv_nsec),
                    changeSeconds: Int64(status.st_ctimespec.tv_sec), changeNanoseconds: Int64(status.st_ctimespec.tv_nsec)))
            }
        }
    }

    /// A single allowance covers the entire tree, not each directory. A
    /// partial enumeration has no authoritative ordering, so it supplies no
    /// automatic card recommendations. Complete results use relative byte
    /// ordering, independent of filesystem or locale enumeration order.
    static func discover(at package: URL, maximumEntries: Int = 2_048,
                         maximumCards: Int = 16,
                         next: (() -> URL?)? = nil) -> Discovery {
        guard !Task.isCancelled, let root = DirectoryRevision.read(package) else {
            return Discovery(files: [], complete: false, visitedEntries: 0, directories: [])
        }
        var directories = [root]
        func result(_ files: [URL], complete: Bool, visited: Int) -> Discovery {
            Discovery(files: files, complete: complete, visitedEntries: visited,
                directories: directories.sorted { $0.path.utf8.lexicographicallyPrecedes($1.path.utf8) })
        }
        var failed = false
        let enumerator = next == nil ? FileManager.default.enumerator(at: package,
            includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles], errorHandler: { _, _ in failed = true; return false }) : nil
        guard next != nil || enumerator != nil else {
            return result([], complete: false, visited: 0)
        }
        var files: [URL] = [], visited = 0
        while !Task.isCancelled, let child = next?() ?? (next == nil ? enumerator?.nextObject() as? URL : nil) {
            guard visited < maximumEntries else { return result([], complete: false, visited: visited) }
            visited += 1
            guard let info = try? child.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey]) else {
                failed = true; break
            }
            if info.isSymbolicLink == true { enumerator?.skipDescendants(); continue }
            if info.isDirectory == true {
                guard let revision = DirectoryRevision.read(child) else { failed = true; break }
                directories.append(revision)
                if (enumerator?.level ?? 1) >= 3 { enumerator?.skipDescendants(); failed = true }
                continue
            }
            let name = child.lastPathComponent.lowercased()
            if child.pathExtension.lowercased() == "md",
               name.contains("readme") || name.contains("model_card") || name.contains("model-card") {
                guard files.count < maximumCards else { return result([], complete: false, visited: visited) }
                files.append(child)
            }
        }
        let complete = !failed && !Task.isCancelled && directories.allSatisfy { DirectoryRevision.read(URL(fileURLWithPath: $0.path)) == $0 }
        return result(complete ? files.sorted { $0.path.utf8.lexicographicallyPrecedes($1.path.utf8) } : [],
            complete: complete, visited: visited)
    }

    static func read(at package: URL, afterDiscovery: (() -> Void)? = nil) -> Self {
        let discovery = discover(at: package)
        guard discovery.complete else { return Self(notes: ["Model card discovery is incomplete; automatic card recommendations were not applied."]) }
        afterDiscovery?()
        var result = Self(), identities: [(URL, ModelMetadataFileStamp)] = []
        for file in discovery.files {
            guard !Task.isCancelled, let stamp = ModelMetadataFileStamp.read(file),
                  let data = ModelProfileLibrary.boundedData(at: file),
                  let text = String(data: data, encoding: .utf8),
                  stamp == ModelMetadataFileStamp.read(file) else {
                return Self(notes: ["Model card discovery changed or could not be read; automatic card recommendations were not applied."])
            }
            identities.append((file, stamp))
            let relative = String(file.path.dropFirst(package.path.count + 1))
            let key = CardCacheKey(stamp: stamp, relative: relative)
            let parsed = parsedFileCache.value(for: key) ?? parse(text, file: relative)
            parsedFileCache.insert(parsed, for: key)
            result.entries += parsed.entries; result.notes += parsed.notes
        }
        // Re-enumerate with the same bounded policy to detect addition/removal
        // or retargeting during reads, then validate every read revision.
        let final = discover(at: package)
        guard final.complete, final.files == discovery.files, final.directories == discovery.directories, !Task.isCancelled,
              identities.allSatisfy({ ModelMetadataFileStamp.read($0.0) == $0.1 }) else {
            return Self(notes: ["Model card discovery changed; automatic card recommendations were not applied."])
        }
        return result
    }

    static func parse(_ text: String, file: String = "README.md") -> Self {
        var result = Self()
        var headings: [(Int, String)] = []
        var table: [String] = []
        var localContext = ""
        let assignment = try! NSRegularExpression(pattern:
            #"(?i)(?<![\w])(?:--)?(temperature|temp|top[_ -]p|top[_ -]k|min[_ -]p|presence[_ -]penalty|repetition[_ -]penalty|repeat[_ -]penalty)[`*\"']*\s*(?::|=|\s)\s*[`*\"']*(-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?![\w.]|\s*[-–]\s*\d)"#)
        func recommended(_ value: String) -> Bool {
            let lower = value.lowercased()
            return ["recommend", "best practices", "sampling", "usage", "generation parameters"].contains { lower.contains($0) }
        }
        for (offset, raw) in text.components(separatedBy: .newlines).enumerated() {
            if Task.isCancelled { return Self(notes: ["Model card parsing was cancelled; automatic recommendations were not applied."]) }
            let line = raw.trimmingCharacters(in: .whitespaces)
            if line.hasPrefix("#") {
                let level = line.prefix(while: { $0 == "#" }).count
                headings.removeAll { $0.0 >= level }
                headings.append((level, String(line.dropFirst(level)).lowercased()))
                table = []; localContext = ""
            }
            let heading = headings.map(\.1).joined(separator: " / ")
            let lower = line.lowercased()
            if line.hasSuffix(":"), assignment.matches(in: line, range: NSRange(line.startIndex..., in: line)).isEmpty {
                localContext = lower
            }
            let context = heading + " / " + localContext
            let prohibited = ["benchmark", "evaluation", "ablation", "experiment", "training"].contains { context.contains($0) }
            let accepted = recommended(context) || recommended(lower)
            if prohibited { if lower.contains("temperature") { result.notes.append("\(file):\(offset + 1) benchmark/evaluation settings skipped") }; continue }
            guard accepted else {
                if !assignment.matches(in: line, range: NSRange(line.startIndex..., in: line)).isEmpty {
                    result.notes.append("\(file):\(offset + 1) example outside an explicit sampling recommendation skipped")
                }
                continue
            }
            if line.contains("|") {
                let cells = line.split(separator: "|", omittingEmptySubsequences: false).map {
                    $0.trimmingCharacters(in: .whitespaces).replacingOccurrences(of: "`", with: "").replacingOccurrences(of: "*", with: "")
                }
                if cells.contains(where: { ["parameter", "setting", "sampling parameter"].contains($0.lowercased()) }) {
                    table = cells; continue
                }
                if cells.filter({ SamplingField.named($0) != nil }).count >= 2 { table = cells; continue }
                if cells.contains(where: { $0.contains("---") }) { continue }
                if !table.isEmpty, table.count == cells.count,
                   let keyColumn = table.firstIndex(where: { ["parameter", "setting", "sampling parameter"].contains($0.lowercased()) }),
                   let field = SamplingField.named(cells[keyColumn]) {
                    for column in cells.indices where column != keyColumn {
                        let label = table[column].lowercased()
                        guard !["note", "notes", "description"].contains(label),
                              let number = Double(cells[column]), field.valid(number) else { continue }
                        result.entries.append(Entry(field: field, value: number, file: file,
                            line: offset + 1, context: context + " / " + label))
                    }
                    continue
                }
                if !table.isEmpty, table.count == cells.count {
                    let variant = zip(table, cells).filter { SamplingField.named($0.0) == nil }.map(\.1).joined(separator: " ")
                    for (key, value) in zip(table, cells) {
                        if let field = SamplingField.named(key), let number = Double(value), field.valid(number) {
                            result.entries.append(Entry(field: field, value: number, file: file, line: offset + 1, context: context + " / " + variant.lowercased()))
                        }
                    }
                    continue
                }
                let nonempty = cells.filter { !$0.isEmpty }
                if nonempty.count == 2, let field = SamplingField.named(nonempty[0]), let value = Double(nonempty[1]), field.valid(value) {
                    result.entries.append(Entry(field: field, value: value, file: file, line: offset + 1, context: context))
                    continue
                }
            } else { table = [] }
            let matches = assignment.matches(in: line, range: NSRange(line.startIndex..., in: line))
            let label = matches.first.flatMap { Range(NSRange(location: 0, length: $0.range.location), in: line) }
                .map { String(line[$0]).lowercased() } ?? ""
            for match in matches {
                guard let key = Range(match.range(at: 1), in: line), let number = Range(match.range(at: 2), in: line),
                      let field = SamplingField.named(String(line[key])), let value = Double(line[number]), field.valid(value) else { continue }
                result.entries.append(Entry(field: field, value: value, file: file, line: offset + 1, context: context + " / " + label))
            }
        }
        return result
    }

    func resolve(agent: Bool, thinking: Bool) -> ResolvedModelSampling {
        var result = ResolvedModelSampling(); result.notes = notes
        func score(_ context: String) -> Int? {
            let off = ["non-thinking", "non thinking", "non_thinking", "thinking=false", "thinking off", "without thinking"].contains { context.contains($0) }
            let on = !off && ["thinking", "reasoning"].contains { context.contains($0) }
            if (off && thinking) || (on && !thinking) { return nil }
            let coding = ["coding", "agentic", "tool use", "tool-use", "agent "].contains { context.contains($0) }
            if coding && !agent { return nil }
            return (coding ? 4 : 0) + (off || on ? 2 : 0)
        }
        for field in SamplingField.allCases {
            let candidates = entries.filter { $0.field == field && score($0.context) != nil }
            guard let best = candidates.compactMap({ score($0.context) }).max() else { continue }
            let preferred = candidates.filter { score($0.context) == best }
            guard Set(preferred.map(\.value)).count == 1, let entry = preferred.first else {
                result.notes.append("\(field.rawValue): ambiguous card recommendations skipped"); continue
            }
            field.set(entry.value, in: &result.values)
            let locations = preferred.map { "\($0.file):\($0.line)" }
            result.sources[field] = "model card:" + Array(Set(locations)).sorted().joined(separator: ",")
            if !result.variants.contains(entry.context) { result.variants.append(entry.context) }
        }
        return result
    }
}

/// A model author's published sampler for each thinking mode, for families whose
/// packages carry only the thinking values in generation_config. It ranks as a card
/// in the package would: an exact profile, a card in the package and a chat's own
/// (custom) values still win, and every other family is unaffected.
enum ModelAuthorCardSampling {
    struct Recommendation: Equatable {
        let values: ModelProfile.Sampling
        let source: String
    }

    /// Qwen4 model card, "Best Practices": thinking `temperature=1.0, top_p=0.95,
    /// top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`;
    /// non-thinking `temperature=0.7, top_p=0.80, top_k=20, min_p=0.0,
    /// presence_penalty=1.5, repetition_penalty=1.0`.
    static let qwen4Architectures: Set<String> = ["qwen4_moe", "qwen4_moe_text", "qwen4exp"]
    static let qwen4Thinking = ModelProfile.Sampling(temperature: 1.0, topP: 0.95, topK: 20, minP: 0,
                                                     presencePenalty: 0, repetitionPenalty: 1.0)
    static let qwen4NonThinking = ModelProfile.Sampling(temperature: 0.7, topP: 0.8, topK: 20, minP: 0,
                                                        presencePenalty: 1.5, repetitionPenalty: 1.0)

    static func recommended(architecture: String?, thinking: Bool) -> Recommendation? {
        guard let architecture = architecture?.lowercased(), qwen4Architectures.contains(architecture) else { return nil }
        return Recommendation(values: thinking ? qwen4Thinking : qwen4NonThinking,
                              source: "model card:huggingface.co/Qwen/Qwen4-35B-A3B")
    }
}

extension DiscoveredModel {
    func automaticSampling(agent: Bool, thinking: Bool) -> ResolvedModelSampling {
        let inherited = capabilities.recommendedSampling
        let family = ModelSamplingRecommendations.familyDefault(architecture: architecture)
        let detected = ModelSamplingRecommendations(temperature: family?.temperature ?? inherited?.temperature,
            topP: family?.topP ?? inherited?.topP, topK: family?.topK ?? inherited?.topK,
            presencePenalty: family?.presencePenalty ?? inherited?.presencePenalty)
        let legacyPackage = packageFormat == .gguf
            ? ModelProfile.Sampling(temperature: inherited?.temperature, topP: inherited?.topP,
                topK: inherited?.topK, presencePenalty: inherited?.presencePenalty) : profilePackageSampling
        return Self.resolveSampling(profile: modelProfile, profileSource: modelProfileSource,
            baseModelMatch: profileBaseModelMatch,
            card: cardSampling, package: profilePackageSampling, metadata: ggufSampling,
            architecture: detected, legacyPackage: legacyPackage, legacyRecommendation: inherited,
            architectureName: architecture,
            authorCard: ModelAuthorCardSampling.recommended(architecture: architecture, thinking: thinking),
            agent: agent, thinking: thinking)
    }

    static func resolveSampling(profile modelProfile: ModelProfile?, profileSource: String = "bundled profile",
        baseModelMatch: ModelProfile.BaseModelMatch? = nil, card cardSampling: ModelCardSampling,
        package profilePackageSampling: ModelProfile.Sampling, metadata ggufSampling: ModelProfile.Sampling = .init(),
        architecture: ModelSamplingRecommendations? = nil, legacyPackage: ModelProfile.Sampling? = nil,
        legacyRecommendation: ModelSamplingRecommendations? = nil, architectureName: String? = nil,
        authorCard: ModelAuthorCardSampling.Recommendation? = nil,
        agent: Bool, thinking: Bool) -> ResolvedModelSampling {
        var result = ResolvedModelSampling()
        let profile = agent ? (modelProfile?.codingSampling ?? .init()).merging(baseModelMatch?.codingSampling)
            : modelProfile?.generalSampling
        result.fill(profile ?? .init()) { _ in "\(profileSource):\(modelProfile?.id ?? "")" }
        if let modelProfile {
            // An exact bundled match is an existing recipe, including inherited
            // package values and its old fallbacks. Freeze that complete recipe
            // so introducing Automatic never retunes an already profiled model.
            let inherited = legacyPackage ?? profilePackageSampling
            result.fill(inherited) { field in
                if field.value(in: inherited) == field.value(in: ggufSampling) { return "GGUF metadata:general.sampling" }
                if field.value(in: inherited) == field.value(in: profilePackageSampling) { return "generation_config:generation_config.json" }
                return "architecture"
            }
            if legacyPackage == nil { result.fill(ggufSampling) { _ in "GGUF metadata:general.sampling" } }
            result.fill(.init(temperature: agent ? 0.6 : 0.7, topP: agent ? 0.95 : 1,
                topK: 0, minP: 0, presencePenalty: 0, repetitionPenalty: 0)) {
                _ in "\(profileSource):\(modelProfile.id) retained fallback"
            }
            if result.values.temperature == 0.7, result.values.topP == 1, result.values.topK == 0 {
                let recommendation = legacyRecommendation ?? architecture
                let inherited = ModelProfile.Sampling(temperature: recommendation?.temperature, topP: recommendation?.topP,
                    topK: recommendation?.topK, presencePenalty: result.values.presencePenalty == 0 ? recommendation?.presencePenalty : nil)
                for field in SamplingField.allCases {
                    if let value = field.value(in: inherited), field.valid(value) {
                        if field.value(in: result.values) != value { result.sources[field] = "architecture" }
                        field.set(value, in: &result.values)
                    }
                }
            }
            result.notes = ["Exact model profile retains its prior complete sampling recipe."]
            if let baseModelMatch {
                result.notes = ["Profile selected by base_model \(baseModelMatch.baseModel) and model_type \(baseModelMatch.modelType)."]
                if agent, let variant = baseModelMatch.variant { result.variants = [variant] }
                if let evidence = baseModelMatch.evidence { result.notes.append(evidence) }
            }
            return result
        }
        let card = cardSampling.resolve(agent: agent, thinking: thinking)
        result.fill(card.values) { card.sources[$0] ?? "model card" }
        result.variants = card.variants; result.notes = card.notes
        if let authorCard { result.fill(authorCard.values) { _ in authorCard.source } }
        result.fill(profilePackageSampling) { _ in "generation_config:generation_config.json" }
        result.fill(ggufSampling) { _ in "GGUF metadata:general.sampling" }
        if !result.sources.isEmpty {
            result.fill(.init(temperature: 1, topP: 1, topK: 0, minP: 0,
                presencePenalty: 0, repetitionPenalty: 1)) { _ in "neutral (undeclared)" }
            result.notes.append("Undeclared fields use neutral values; no architecture or standard-default sampling is added to the declared recipe.")
            return result
        }
        let family = ModelProfile.Sampling(temperature: architecture?.temperature, topP: architecture?.topP,
            topK: architecture?.topK, presencePenalty: architecture?.presencePenalty)
        if SamplingField.allCases.contains(where: { $0.value(in: family) != nil }) {
            result.fill(family) { _ in "architecture:\(architectureName ?? "detected") family" }
            result.fill(.init(temperature: 1, topP: 1, topK: 0, minP: 0,
                presencePenalty: 0, repetitionPenalty: 1)) { _ in "architecture:\(architectureName ?? "detected") family" }
            return result
        }
        result.fill(.init(temperature: 0.8, topP: 0.95, topK: 40, minP: 0.05,
            presencePenalty: 0, repetitionPenalty: 1.1)) { _ in "default" }
        let fallback = SamplingField.allCases.filter { result.sources[$0] == "default" }.map(\.rawValue)
        if !fallback.isEmpty {
            result.notes.append("No usable recommendation in a card, package config, GGUF metadata or architecture for: " + fallback.joined(separator: ", "))
        }
        return result
    }
}
