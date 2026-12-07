import Foundation
import CoreFoundation
import os
import CryptoKit
import MLXLMCommon

enum ExternalModelLoaderDeclaration: Hashable, Sendable {
    case none
    case modelFile(String)
    case unsupportedKey(String, file: String)

    static func read(config: [String: Any]) -> Self {
        if let file = config["model_file"] as? String, !file.isEmpty { return .modelFile(file) }
        for key in ["requires_runtime", "runtime", "loader"] {
            if let file = config[key] as? String, !file.isEmpty { return .unsupportedKey(key, file: file) }
        }
        return .none
    }
}

/// The window a loaded model really has, beside the one its load asked for:
/// a GGUF load can end smaller than the saved choice when the GPU or the
/// memory plan does not hold it (G1).
struct LoadedModelContext: Equatable, Sendable {
    let window: Int
    /// The saved or automatic choice when the load started; nil when not recorded.
    let requested: Int?
    /// The GPU's working set, not system memory, held the window down.
    var limitedByGPU = false

    /// What the model row shows: the loaded window, else the next load's choice.
    static func rowTokens(selected: Int, loaded: Self?) -> Int { loaded?.window ?? selected }

    /// One line for the context popover when the load ended below its choice.
    var reductionCaption: String? {
        guard let requested, window < requested else { return nil }
        if limitedByGPU {
            return String(localized: "Reduced from \(requested.formatted()): a larger window does not fit this Mac's GPU memory with this model.")
        }
        return String(localized: "Loaded with \(window.formatted()) tokens: \(requested.formatted()) did not fit this Mac's memory.")
    }
}

/// Qwen4 MoE's sixteen n-gram embedding tables (about 8.3 GiB of a 3-bit
/// package) can stay on disk and be read per token. This is the one switch for
/// that MLX load mode and for the memory accounting that assumes it.
enum MLXDiskBackedTables {
    static let keepsNGramTablesOnDisk = true
#if DEBUG
    nonisolated(unsafe) static var keepsNGramTablesOnDiskForTesting: Bool?
#endif
    static var isEnabled: Bool {
#if DEBUG
        if let keepsNGramTablesOnDiskForTesting { return keepsNGramTablesOnDiskForTesting }
#endif
        return keepsNGramTablesOnDisk
    }
    static let architectures: Set<String> = ["qwen4_moe", "qwen4_moe_text"]
    /// The storage every MLX load asks the runtime for.
    static var runtimeStorage: Qwen4ExpNGramTableStorage { isEnabled ? .disk : .memory }

    /// `….ple_embedding.ngram_embedding.<head>.{weight,scales,biases}`
    static func isNGramTable(_ tensorName: String) -> Bool {
        let parts = tensorName.split(separator: ".")
        guard parts.count >= 4, ["weight", "scales", "biases"].contains(parts[parts.count - 1]) else { return false }
        return Int(parts[parts.count - 2]) != nil && parts[parts.count - 3] == "ngram_embedding"
            && parts[parts.count - 4] == "ple_embedding"
    }

    static func onDiskBytes(architecture: String?, tableBytes: UInt64,
                            enabled: Bool = isEnabled) -> UInt64 {
        guard enabled, let architecture = architecture?.lowercased(), architectures.contains(architecture) else { return 0 }
        return tableBytes
    }
}

/// Discovery owns filesystem work. Rendering and admission planning only copy
/// this value; the load route still freshly probes the package before allocation.
struct PreparedModelMetadata: Hashable, Sendable {
    var revision: String = ""
    var configurationIdentity: RegularFileIdentity?
    var configurationDigest: String?
    var sourceFilename: String?
    var managedGeometry: ManagedModelMemoryPlan.PreparedGeometry?
    var kvPerToken: UInt64?
    var kvFixed: UInt64 = 0
    /// Weight bytes that stay on disk and are read on demand: a GGUF's mapped
    /// per-layer embedding table, or Qwen4 MoE's n-gram tables under MLX.
    /// Memory accounting counts only the resident rest.
    var diskBackedWeightBytes: UInt64 = 0
    /// A trained GGUF head the runtime can draft with: nil without one, else
    /// the weights it adds (0 when appended to the main file).
    var ggufMTPHeadBytes: UInt64?
    /// Unpadded tensor bytes of a GGUF model's primary shards, without inline
    /// draft layers: what llama.cpp counts as weights.
    var ggufWeightTensorBytes: UInt64?
    var attentionHeadCount: UInt64?
    var sparseAttention: NativeMLXMemoryPlanner.SparseAttention?
    /// Discovery-time estimate; no package reads occur while drawing controls.
    var activeWeightFraction: Double = 1
    var loader: ExternalModelLoaderDeclaration = .none
    var volumeName: String = ""
    var volumeIdentifier: String = ""
    @TaskLocal static var ioObserver: (@Sendable (String) -> Void)?
    var calibrations: [ModelLoadMemory.Calibration] = []

    static func prepare(at package: URL, format: ModelPackageFormat, configuration: Data? = nil,
                        configurationIdentity: RegularFileIdentity? = nil,
                        ggufFiles: [URL]? = nil, allowCompatibilityRead: Bool = true,
                        diskBackedTableBytes: UInt64 = 0) -> Self {
        var result = Self()
        if format == .mlxSafetensors { result.diskBackedWeightBytes = diskBackedTableBytes }
        let configURL = package.appendingPathComponent("config.json")
        ioObserver?("prepare")
        let snapshot: BoundedFileSnapshot?
        if configuration == nil, allowCompatibilityRead {
            ioObserver?("compatibility-config")
            snapshot = try? BoundedFileReader.read(at: configURL, maximumBytes: 2 * 1_024 * 1_024)
        } else { snapshot = nil }
        let data = configuration ?? snapshot.flatMap { $0.isTruncated ? nil : $0.data }
        result.configurationIdentity = configurationIdentity ?? snapshot?.identity
        if let data {
            result.configurationDigest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            result.sourceFilename = "config.json"
            if let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                let layout = ModelLoadMemory.kvLayout(config: config)
                result.kvPerToken = layout?.perToken; result.kvFixed = layout?.fixed ?? 0
                result.attentionHeadCount = ModelLoadMemory.attentionHeadCount(config: config)
                result.sparseAttention = ModelLoadMemory.sparseAttention(config: config)
                result.loader = .read(config: config)
                result.activeWeightFraction = AgentModelSpeed.activeWeightFraction(config: config)
                result.managedGeometry = ManagedModelMemoryPlan.preparedGeometry(config: config)
            }
        }
        if format == .gguf {
            let files = ggufFiles ?? ((try? FileManager.default.contentsOfDirectory(at: package,
                includingPropertiesForKeys: [.fileSizeKey])) ?? [])
            let nextNHeads = GGUFValidatedFiles.nextNHeadFiles(among: files)
            let primary = files.filter {
                $0.pathExtension.lowercased() == "gguf"
                    && !GGUFValidatedFiles.isProjector($0) && !nextNHeads.contains($0)
            }
                .sorted {
                    let a = (try? $0.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                    let b = (try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0
                    return a == b ? $0.lastPathComponent < $1.lastPathComponent : a > b
                }.first
            if let primary, let validated = try? GGUFValidatedMetadata.read(at: primary) {
                result.configurationDigest = SHA256.hash(data: validated.bytes).map { String(format: "%02x", $0) }.joined()
                result.sourceFilename = primary.lastPathComponent
                result.configurationIdentity = validated.identity
                let layoutMetadata: GGUFValidatedMetadata
                let shards = (validated.splitCount ?? 1) > 1
                    ? try? GGUFValidatedFiles.open(primary: primary, candidates: files) : nil
                // Discovery passes only the weight files; a separate head sits beside them.
                let neighbours = (try? FileManager.default.contentsOfDirectory(at: primary.deletingLastPathComponent(),
                    includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])) ?? files
                result.ggufMTPHeadBytes = GGUFMTPHead.discover(
                    main: shards?.files.map(\.metadata) ?? [validated], mainURLs: shards?.files.map(\.url) ?? [primary],
                    candidates: neighbours)?.additionalWeightBytes
                let weightFiles = shards?.files.map(\.metadata) ?? ((validated.splitCount ?? 1) > 1 ? [] : [validated])
                result.ggufWeightTensorBytes = weightFiles.isEmpty ? nil
                    : weightFiles.reduce(0) { ModelLoadMemory.add($0, $1.trunkTensorBytes) }
                if (validated.splitCount ?? 1) > 1,
                   validated.architecture.map(GGUFLoadPolicy.supportsLazyEmbeddings) ?? true,
                   let shards {
                    result.diskBackedWeightBytes = shards.mappedEmbeddingBytes
                    layoutMetadata = shards.files[0].metadata
                } else {
                    if (validated.splitCount ?? 1) == 1 {
                        result.diskBackedWeightBytes = GGUFLoadPolicy.mappedEmbeddingBytes(
                            architecture: validated.architecture, tableBytes: validated.perLayerEmbeddingBytes)
                    }
                    layoutMetadata = validated
                }
                // Full-attention layers per token, reduced sliding-window
                // caches as a fixed part, as the runtime allocates them.
                let layout = (try? GGUFContextMetadataReader.shape(validated: layoutMetadata, model: nil))
                    .flatMap(GGUFContextSizingPolicy.kvLayout)
                result.kvPerToken = layout?.perToken
                result.kvFixed = layout?.fixedBytes ?? 0
            } else { result.kvPerToken = nil; result.kvFixed = 0 }
        }
        ioObserver?("volume")
        let volume = try? package.resourceValues(forKeys: [.volumeNameKey, .volumeUUIDStringKey])
        result.volumeName = volume?.volumeName ?? package.deletingLastPathComponent().lastPathComponent
        result.volumeIdentifier = volume?.volumeUUIDString ?? ""
        ioObserver?("calibrations")
        if let url = Bundle.main.url(forResource: "MemoryCalibrations", withExtension: "json"),
           let bytes = try? BoundedFileReader.completeData(at: url, maximumBytes: 64 * 1_024),
           let records = try? JSONDecoder().decode([ModelLoadMemory.Calibration].self, from: bytes), records.count <= 128 {
            result.calibrations = records
        }
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        let identity = (try? encoder.encode(result.configurationIdentity)).map { $0.base64EncodedString() } ?? ""
        let calibrations = (try? encoder.encode(result.calibrations)).map { SHA256.hash(data: $0).map { String(format: "%02x", $0) }.joined() } ?? ""
        let revisionParts = ["prepared-model-v2", package.standardizedFileURL.path,
            format.rawValue, result.sourceFilename ?? "", result.configurationDigest ?? "", identity,
            result.volumeIdentifier, result.volumeName, calibrations]
        var digestParts = result.diskBackedWeightBytes > 0
            ? revisionParts + [String(result.diskBackedWeightBytes)] : revisionParts
        if let head = result.ggufMTPHeadBytes { digestParts.append("mtp-head:\(head)") }
        if let tensors = result.ggufWeightTensorBytes { digestParts.append("gguf-tensors:\(tensors)") }
        result.revision = StableDigest.digest(digestParts)
        return result
    }

    /// A loaded MLX model keeps on disk what its runtime reports, which is
    /// nothing when the runtime fell back to loading the tables.
    func loaded(diskBackedParameterBytes: Int) -> Self {
        var result = self
        result.diskBackedWeightBytes = UInt64(max(0, diskBackedParameterBytes))
        return result
    }

    func residentWeightBytes(_ size: Int64) -> UInt64 {
        GGUFLoadPolicy.residentWeightBytes(UInt64(max(0, size)), mappedEmbeddingBytes: diskBackedWeightBytes)
    }

    func matchesConfiguration(_ data: Data, identity: RegularFileIdentity) -> Bool {
        configurationIdentity == identity && configurationDigest == SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
}

enum ModelMemoryPolicy: String, CaseIterable, Sendable {
    case strict, balanced, relaxed, off
    static let key = "modelMemoryPolicy"
    static func current(_ defaults: UserDefaults = .standard) -> Self {
        Self(rawValue: defaults.string(forKey: key) ?? "") ?? .balanced
    }
    var title: String {
        switch self {
        case .strict: String(localized: "Strict")
        // "Balanced" also names a sampling style in the same settings page.
        case .balanced: String(localized: "Standard")
        case .relaxed: String(localized: "Relaxed")
        case .off: String(localized: "Off")
        }
    }
    func reserve(physicalBytes: UInt64) -> UInt64 {
        switch self {
        case .strict: max(4 * ModelLoadMemory.gib, physicalBytes / 5)
        case .balanced: max(2 * ModelLoadMemory.gib, physicalBytes / 10)
        case .relaxed: max(ModelLoadMemory.gib, physicalBytes / 20)
        case .off: 0
        }
    }
}

/// Estimates allocation demand, not model quality or a promise of resident RAM.
/// The per-load decision is volatile and never grants model-code/tool authority.
enum ModelLoadMemory {
    static let gib: UInt64 = 1_073_741_824
    static let contextKey = "modelLoadContextTokens"
    typealias Confirmation = @MainActor @Sendable (Request) async -> Decision
    enum Decision: Equatable, Sendable { case cancel, loadAnyway, smallerContext }

    /// A shipped observation is useful only for its exact package, runtime and
    /// machine memory. It is neither a quality certificate nor a 32k projection.
    struct Calibration: Codable, Hashable, Sendable {
        let version: Int
        let packageFingerprint: String
        let environmentFingerprint: String
        var runtimeContentFingerprint: String? = nil
        let templateSHA256: String
        let physicalBytes: UInt64
        let completedContextTokens: Int
        let completedPeakBytes: UInt64
        let attemptedContextTokens: Int
        let attemptedPeakLowerBoundBytes: UInt64
        let requestedContextTokens: Int
        let reserveBytes: UInt64
        let sourceEvidenceSHA256: String
        var loadAnywayContextTokens: Int? = nil

        func matches(_ model: DiscoveredModel, physical: UInt64) -> Bool {
            guard let binding = model.externalEngine, binding.layout.adapter == nil else { return false }
            return version == 1 && physicalBytes == physical
                && binding.packageFingerprint == packageFingerprint
                && (runtimeContentFingerprint.map {
                    StableDigest.isSHA256Digest($0) && binding.description.runtimeContentFingerprint == $0
                } ?? (binding.description.environmentFingerprint == environmentFingerprint))
                && binding.agent?.templateSHA256 == templateSHA256
                && [packageFingerprint, environmentFingerprint, templateSHA256, sourceEvidenceSHA256].allSatisfy(StableDigest.isSHA256Digest)
                && completedContextTokens > 0 && completedContextTokens < attemptedContextTokens
                && attemptedContextTokens <= requestedContextTokens && requestedContextTokens <= 32768
                && (loadAnywayContextTokens.map { $0 == attemptedContextTokens } ?? true)
                && completedPeakBytes > 0 && completedPeakBytes <= attemptedPeakLowerBoundBytes
                && add(completedPeakBytes, reserveBytes) <= physicalBytes
        }
        var summary: String {
            var lines = [String(localized: "Measured context: \(completedContextTokens) tokens · peak \(size(completedPeakBytes))")]
            if let tokens = loadAnywayContextTokens {
                lines.append(String(localized: "Not recommended on this Mac. Use Load anyway at \(tokens) tokens."))
                lines.append(String(localized: "The measured \(completedContextTokens)-token workload is not a usable Agent context."))
            }
            lines += [
             String(localized: "Memory protection stopped the \(attemptedContextTokens)-token measurement. \(requestedContextTokens) tokens remain unverified."),
             String(localized: "Measured peak lower bound at \(attemptedContextTokens) tokens: \(size(attemptedPeakLowerBoundBytes)) · reserve \(size(reserveBytes))"),
             String(localized: "The estimate is calibrated only at \(completedContextTokens) tokens; other contexts use configuration data.")]
            return lines.joined(separator: "\n")
        }
    }

    static func calibration(model: DiscoveredModel, physical: UInt64 = HostMemory.physicalBytes,
                            records: [Calibration]? = nil) -> Calibration? {
        let entries = records ?? model.preparedMetadata.calibrations
        let matching = entries.filter { $0.matches(model, physical: physical) }
        return matching.count == 1 ? matching[0] : nil
    }

    struct Estimate: Equatable, Sendable {
        let weights: UInt64
        let kvPerToken: UInt64?
        /// Caches that do not grow with the context: sliding-window layers
        /// and linear-attention states.
        let kvFixed: UInt64
        private let declaredOverhead: UInt64
        let context: Int
        let calibration: Calibration?
        init(weights: UInt64, kvPerToken: UInt64?, kvFixed: UInt64 = 0, overhead: UInt64, context: Int,
             calibration: Calibration? = nil) {
            self.weights = weights; self.kvPerToken = kvPerToken; self.kvFixed = kvFixed
            self.declaredOverhead = overhead
            self.context = context; self.calibration = calibration
        }
        var overhead: UInt64 {
            guard let calibration, context == calibration.completedContextTokens else { return declaredOverhead }
            let configured = add(weights, kv ?? gib)
            let residual = calibration.completedPeakBytes > configured ? calibration.completedPeakBytes - configured : 0
            return max(declaredOverhead, residual)
        }
        var kv: UInt64? { kvPerToken.map { add(multiply($0, UInt64(context)), kvFixed) } }
        var total: UInt64 { add(add(weights, kv ?? gib), overhead) }
        func atContext(_ tokens: Int) -> Self {
            .init(weights: weights, kvPerToken: kvPerToken, kvFixed: kvFixed, overhead: declaredOverhead,
                  context: tokens, calibration: calibration)
        }
        /// Show the admitted starting context separately from the potential
        /// full-window estimate because MLX context memory grows incrementally.
        func growthSummary(isGGUF: Bool) -> String {
            if isGGUF || kvPerToken == nil || context <= ModelLoadMemory.admittedWorkingContext { return summary }
            let start = atContext(ModelLoadMemory.admittedWorkingContext).total
            return String(localized: "Starts at about \(size(start)): weights \(size(weights)), runtime \(size(overhead)) and the first 32K tokens of context. The full \(context.formatted())-token window can grow to about \(size(total)) as the conversation grows; LLMmini checks free memory before each reply.")
        }

        var summary: String {
            let cache = kv.map(size) ?? String(localized: "unknown; 1 GiB provisional allowance")
            return String(localized: "Estimated memory: \(size(total)). Weights \(size(weights)), KV cache \(cache), runtime overhead \(size(overhead)); context \(context) tokens.")
        }
    }

    /// Room for a GGUF load in Metal's working set, counted as the runtime
    /// counts it: resident weights, compute buffers and the whole cache.
    /// "Load anyway" can overcommit system memory but never this.
    struct GPUFit: Equatable, Sendable {
        /// Weights, buffers and the smallest window's cache.
        let needed: UInt64
        let limit: UInt64
        /// About the largest window that fits, in the runtime's 2,048-token
        /// steps; nil when not even the smallest one does.
        let largestWindow: Int?
        /// Even the smallest window is past the limit by more than any
        /// difference to the runtime's own count; only then is it said flatly.
        let fitsNoWindow: Bool
    }

    /// The pre-load figure sums the same unpadded tensor sizes llama.cpp
    /// counts; this margin covers what may still differ (buffer rounding).
    /// A model this close to the limit is not called too big; the runtime decides.
    static let gpuFitMarginBytes: UInt64 = 64 * 1_048_576

    /// The weights as the runtime counts them: tensor bytes of the primary
    /// shards (no projector, no separate draft head, no inline draft layers)
    /// minus the memory-mapped table. nil when discovery could not read them.
    static func gpuFit(model: DiscoveredModel,
                       workingSet: UInt64? = HostMemory.recommendedWorkingSetBytes) -> GPUFit? {
        guard model.packageFormat == .gguf, let workingSet,
              let tensors = model.preparedMetadata.ggufWeightTensorBytes,
              let rate = model.preparedMetadata.kvPerToken, rate > 0 else { return nil }
        let weights = GGUFLoadPolicy.residentWeightBytes(tensors, mappedEmbeddingBytes: model.preparedMetadata.diskBackedWeightBytes)
        let fixed = add(add(weights, GGUFContextSizingPolicy.gpuComputeReserveBytes), model.preparedMetadata.kvFixed)
        let step = GGUFContextSizingPolicy.minimumContextTokens
        let room = workingSet > fixed ? workingSet - fixed : 0
        let tokens = Int(min(UInt64(Int.max), room / rate)) / step * step
        let needed = add(fixed, multiply(rate, UInt64(step)))
        return .init(needed: needed, limit: workingSet, largestWindow: tokens >= step ? tokens : nil,
                     fitsNoWindow: needed > add(workingSet, gpuFitMarginBytes))
    }

    struct Request: Sendable {
        let modelName: String
        let estimate: Estimate
        let policy: ModelMemoryPolicy
        let physical: UInt64
        let used: UInt64?
        /// A GGUF load's room in Metal's working set; nil when not known.
        var gpu: GPUFit? = nil
        var available: UInt64? { used.map { $0 < physical ? physical - $0 : 0 } }
        var reserve: UInt64 { policy.reserve(physicalBytes: physical) }
        var required: UInt64 { add(estimate.total, reserve) }
        /// A large chosen window is not evidence that the model itself cannot fit.
        var minimumRequired: UInt64 {
            let minimum = estimate.atContext(min(estimate.context, minimumContextTokens))
            // The provisional allowance for unknown KV cannot prove a physical
            // limit. Admission still includes it in the full request above.
            let cache = minimum.kv ?? minimum.kvFixed
            return add(add(add(minimum.weights, cache), minimum.overhead), reserve)
        }
        var exceedsPhysicalMemory: Bool { minimumRequired > physical }
        var needsConfirmation: Bool {
            if let calibration = estimate.calibration, estimate.context > calibration.completedContextTokens { return true }
            return available.map { required > $0 } ?? true
        }
        var smallerContext: Int? {
            guard estimate.context > minimumContextTokens, available != nil, gpu?.fitsNoWindow != true else { return nil }
            var candidates: [Int] = []
            if let rate = estimate.kvPerToken, rate > 0 {
                candidates = Array(stride(from: (estimate.context - 1) / 1024 * 1024,
                                          through: minimumContextTokens, by: -1024))
            }
            if let measured = estimate.calibration?.completedContextTokens, measured < estimate.context {
                candidates.append(measured)
            }
            // Use the admission predicate itself: fixed caches, calibrated
            // overhead and unverified contexts must all agree with the offer.
            return candidates.sorted(by: >).first { context in
                !Request(modelName: modelName, estimate: estimate.atContext(context),
                         policy: policy, physical: physical, used: used).needsConfirmation
            }
        }
        var explanation: String {
            let availableText = available.map(size) ?? String(localized: "Unavailable")
            let budget = String(localized: "Available now: \(availableText). Reserve: \(size(reserve)). Policy: \(policy.title).")
            let reason: String
            if let gpu, gpu.fitsNoWindow {
                reason = String(localized: "By this estimate the model does not fit this Mac's GPU memory: the weights and working buffers need about \(size(gpu.needed)), and this Mac allows \(size(gpu.limit)). A smaller context cannot help, and Load anyway will most likely fail.")
            } else if exceedsPhysicalMemory {
                reason = String(localized: "The estimate plus reserve exceeds this Mac's \(size(physical)) of physical memory. Closing applications cannot make that amount fit.")
            } else if required > physical {
                reason = String(localized: "The selected context plus reserve exceeds this Mac's physical memory. Choose a smaller context window.")
            } else if let available, required > available {
                reason = String(localized: "Free approximately \(size(required - available)) and retry, reduce context if offered, or explicitly load anyway.")
            } else if available == nil {
                reason = String(localized: "Current memory usage could not be measured. Loading requires your confirmation.")
            } else { reason = "" }
            let gpuWindow = gpu?.largestWindow.flatMap { $0 < estimate.context
                ? String(localized: "Load anyway loads a window of about \($0.formatted()) tokens: a larger one does not fit this Mac's GPU memory with this model.")
                : nil } ?? ""
            return [estimate.summary, estimate.calibration?.summary ?? "", budget, reason, gpuWindow,
                String(localized: "Loading anyway may use swap, slow down this Mac or fail. This confirmation applies to one load only.")]
                .filter { !$0.isEmpty }.joined(separator: "\n\n")
        }
    }

    struct LoadPlan: Sendable {
        /// The window the loaded model offers.
        let context: Int
        let policy: ModelMemoryPolicy
        let overcommit: Bool
        /// The context whose memory was admitted now; MLX admits its first
        /// working context and checks later growth before each pass.
        var admitted: Int? = nil
        /// Production plans are bound to one published source revision. nil is
        /// retained only for compatibility callers constructing numeric plans.
        var modelIdentifier: String? = nil
        var preparedRevision: String? = nil

        func validateFreshHeadroom(model: DiscoveredModel,
                                   physical: UInt64 = HostMemory.physicalBytes,
                                   used: UInt64? = SystemMemoryMetrics.usedPhysicalBytes()) throws {
            guard modelIdentifier.map({ $0 == model.id }) ?? true,
                  preparedRevision.map({ $0 == model.preparedMetadata.revision }) ?? true else {
                throw ModelIncompatibilityReason.packageIdentityChanged
            }
            guard !overcommit else { return }
            let request = Request(modelName: model.name, estimate: estimate(model: model, context: admitted ?? context),
                policy: policy, physical: physical, used: used)
            guard !request.needsConfirmation else { throw RuntimeCoordinator.LoadError.failed(request.explanation) }
        }
    }

    @MainActor
    static func plan(model: DiscoveredModel, confirmation: Confirmation?,
                     physical: UInt64 = HostMemory.physicalBytes,
                     used: UInt64? = SystemMemoryMetrics.usedPhysicalBytes(),
                     defaults: UserDefaults = .standard) async throws -> LoadPlan {
        let policy = ModelMemoryPolicy.current(defaults)
        let fitted = fittedLoad(model: model, policy: policy, physical: physical, used: used, defaults: defaults)
        var request = fitted.request
        // For MLX the request is admitted at the working context while the
        // window stays larger; GGUF admits and loads the same context.
        var window = fitted.window
        while request.needsConfirmation {
            guard let confirmation else { throw RuntimeCoordinator.LoadError.failed(request.explanation) }
            let decision = await confirmation(request)
            try Task.checkCancellation()
            switch decision {
            case .cancel: throw CancellationError()
            case .loadAnyway:
                return .init(context: window, policy: policy, overcommit: true, admitted: request.estimate.context,
                    modelIdentifier: model.id, preparedRevision: model.preparedMetadata.revision)
            case .smallerContext:
                guard let smaller = request.smallerContext, smaller < request.estimate.context else { throw CancellationError() }
                // Accept the offer against the budget displayed in this dialog.
                // The loader validates fresh headroom at the allocation boundary;
                // a second sample here used to turn one choice into a dialog loop.
                request = Request(modelName: model.name, estimate: request.estimate.atContext(smaller),
                    policy: policy, physical: physical, used: request.used, gpu: request.gpu)
                window = min(window, smaller)
            }
        }
        return .init(context: window, policy: policy, overcommit: false, admitted: request.estimate.context,
            modelIdentifier: model.id, preparedRevision: model.preparedMetadata.revision)
    }

    static let minimumContextTokens = 2_048
    static let automaticFitFloorTokens = 16_384
    static let contextSteps = [8_192, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576]
    /// The ceiling of a model that declares no more than this, as before the
    /// larger steps existed (a GGUF lane keeps its own lower ceiling).
    static let standardContextCeilingTokens = 262_144
    /// The largest window offered to a model that declares more: only the
    /// windows that fit this Mac whole, weights and full cache together.
    static let extendedContextCeilingTokens = 1_048_576
    /// An automatic window never goes past this; larger ones are a choice.
    static let automaticContextCeilingTokens = 262_144
    /// Architectures whose author documents a window above 256K and whose
    /// runtimes here (MLX `qwen4_moe`, llama.cpp `qwen4exp`) have no lower
    /// limit: Qwen4 declares 1,048,576 tokens. Any other model keeps the
    /// standard ceiling, whatever it declares.
    static let extendedContextArchitectures = ModelAuthorCardSampling.qwen4Architectures

    /// The request a load would make now. The default context adapts to the
    /// memory free at this moment; a context the person chose is kept, and a
    /// shortfall is asked about. Rows use the same answer as the load.
    static func fittedRequest(model: DiscoveredModel, policy: ModelMemoryPolicy,
                              physical: UInt64 = HostMemory.physicalBytes,
                              used: UInt64? = SystemMemoryMetrics.usedPhysicalBytes()) -> Request {
        fittedLoad(model: model, policy: policy, physical: physical, used: used).request
    }

    /// MLX grows its cache with the conversation, so a load needs the weights
    /// and the first 32K of context now; the window stays as large as chosen
    /// and later growth is checked before each pass. llama.cpp allocates the
    /// whole context at load, so a GGUF load is admitted at its full window.
    static func fittedLoad(model: DiscoveredModel, policy: ModelMemoryPolicy,
                           physical: UInt64 = HostMemory.physicalBytes,
                           used: UInt64? = SystemMemoryMetrics.usedPhysicalBytes(),
                           defaults: UserDefaults = .standard) -> (request: Request, window: Int) {
        let full = estimate(model: model, context: selectedContext(model: model, defaults: defaults, physical: physical))
        if model.packageFormat != .gguf {
            let working = min(full.context, admittedWorkingContext)
            return (Request(modelName: model.name, estimate: full.atContext(working),
                            policy: policy, physical: physical, used: used), full.context)
        }
        let gpu = gpuFit(model: model)
        var request = Request(modelName: model.name, estimate: full, policy: policy, physical: physical, used: used, gpu: gpu)
        guard !hasChosenContext(model: model, defaults: defaults) else { return (request, request.estimate.context) }
        // GGUF allocates the full window at load. Fit down, but not below
        // 16K: an Agent pass starts near 6K tokens, so a smaller automatic
        // window loads and then overflows. Smaller windows stay a manual choice.
        let floor = min(automaticFitFloorTokens, full.context)
        while request.needsConfirmation,
              let next = contextSteps.last(where: { $0 < request.estimate.context && $0 >= floor }) {
            request = Request(modelName: model.name, estimate: request.estimate.atContext(next),
                              policy: policy, physical: physical, used: used, gpu: gpu)
        }
        return (request, request.estimate.context)
    }

    static let admittedWorkingContext = 32_768

    /// Memory admission covers the next working chunk, not an Agent's remaining window.
    static let passWorkingReserveTokens = 1_024

    static func passMemoryTokens(promptTokens: Int) -> Int {
        let (tokens, overflow) = max(0, promptTokens).addingReportingOverflow(passWorkingReserveTokens)
        return overflow ? Int.max : tokens
    }

    static func admissionOutputTokens(_ outputTokens: Int?, isAgentPass: Bool) -> Int? {
        isAgentPass ? passWorkingReserveTokens : outputTokens
    }

    /// Memory in use minus the model a load will release first.
    static func usedExcluding(replacedWeights: UInt64?,
                              used: UInt64? = SystemMemoryMetrics.usedPhysicalBytes()) -> UInt64? {
        guard let used else { return nil }
        let replaced = replacedWeights ?? 0
        return used > replaced ? used - replaced : 0
    }

    // Native passes are admitted by NativeMLXMemoryPlanner after the engine
    // chooses the actual live/restored/cold cache. A 32K load estimate is not
    // allocated storage and cannot be credited to a later inference pass.

    /// The package's window under the runtime's ceiling. A missing or invalid
    /// declaration keeps the safe 8K fallback. A model that declares more than
    /// 256K (and is a Qwen4) is offered up to 1M, but only windows whose full estimate fits this
    /// Mac's physical memory with the policy's reserve, and Metal's working
    /// set, which bounds GGUF at load and every MLX pass as its cache grows.
    static func maximumContext(model: DiscoveredModel,
                               physical: UInt64 = HostMemory.physicalBytes,
                               policy: ModelMemoryPolicy = .current(),
                               gpuWorkingSet: @autoclosure () -> UInt64? = HostMemory.recommendedWorkingSetBytes) -> Int {
        let declared = model.contextLength.flatMap { $0 > 0 ? $0 : nil } ?? 8192
        let isGGUF = model.packageFormat == .gguf
        let standard = min(declared, isGGUF ? GGUFContextSizingPolicy.maximumContextTokens : standardContextCeilingTokens)
        guard declared > standardContextCeilingTokens,
              let architecture = model.architecture?.lowercased(),
              extendedContextArchitectures.contains(architecture) else { return standard }
        let ceiling = min(declared, extendedContextCeilingTokens)
        let candidates = Set(contextSteps.filter { $0 > standard && $0 < ceiling } + [ceiling]).sorted(by: >)
        let workingSet = gpuWorkingSet()
        return candidates.first {
            fitsWholeWindow(model: model, tokens: $0, physical: physical, policy: policy, gpuWorkingSet: workingSet)
        } ?? standard
    }

    /// The whole window's estimate, not the first working context an MLX load
    /// admits: a window this Mac can never hold is not offered. GPU memory
    /// holds the resident weights, the cache and the runtime's own buffers.
    static func fitsWholeWindow(model: DiscoveredModel, tokens: Int, physical: UInt64,
                                policy: ModelMemoryPolicy, gpuWorkingSet: UInt64?) -> Bool {
        let whole = estimate(model: model, context: tokens)
        guard let cache = whole.kv, cache != .max else { return false }
        let request = Request(modelName: model.name, estimate: whole, policy: policy, physical: physical, used: nil)
        guard request.required <= physical else { return false }
        guard let gpuWorkingSet else { return true }
        let buffers = model.packageFormat == .gguf ? GGUFContextSizingPolicy.gpuComputeReserveBytes : whole.overhead
        return add(add(whole.weights, buffers), cache) <= gpuWorkingSet
    }

    static func contextChoices(model: DiscoveredModel, selected: Int) -> [Int] {
        let upper = maximumContext(model: model)
        var values = contextSteps + [minimumContextTokens, 4096, selected, upper]
        if let calibration = calibration(model: model) {
            values.append(calibration.loadAnywayContextTokens ?? calibration.completedContextTokens)
        }
        return Array(Set(values.filter { $0 > 0 && $0 <= upper })).sorted()
    }

    static func hasChosenContext(model: DiscoveredModel, defaults: UserDefaults = .standard) -> Bool {
        defaults.dictionary(forKey: contextKey)?[model.id] is Int
    }

    /// A chosen context wins. Otherwise the largest step that fits in 60% of
    /// this Mac's memory, never below 32k (or the model's own smaller window)
    /// and never above 256K: a 32 GB Mac and a 256 GB Mac get different, both
    /// usable, defaults, and a larger window is the person's choice.
    static func selectedContext(model: DiscoveredModel, defaults: UserDefaults = .standard,
                                physical: UInt64 = HostMemory.physicalBytes) -> Int {
        let upper = maximumContext(model: model, physical: physical, policy: .current(defaults))
        if let chosen = defaults.dictionary(forKey: contextKey)?[model.id] as? Int {
            return max(1, min(upper, chosen))
        }
        return defaultContext(base: estimate(model: model, context: min(32_768, upper)),
                              upper: upper, physical: physical, ceiling: model.packageFormat == .gguf
                                ? GGUFContextSizingPolicy.maximumContextTokens : automaticContextCeilingTokens)
    }

    /// `ceiling` keeps an automatic window where it was before the larger
    /// steps: a GGUF load allocates its whole window at once.
    static func defaultContext(base: Estimate, upper: Int, physical: UInt64,
                               ceiling: Int = automaticContextCeilingTokens) -> Int {
        let floor = min(32_768, upper)
        guard base.kvPerToken != nil else { return floor }
        let fitting = contextSteps.filter {
            $0 > floor && $0 <= min(upper, ceiling) && base.atContext($0).total <= physical / 10 * 6
        }
        return max(floor, fitting.max() ?? floor)
    }

    static func estimate(model: DiscoveredModel, context: Int? = nil,
                         speculativeDecoding: Bool = AppSettings.speculativeDecoding) -> Estimate {
        let tokens = context ?? selectedContext(model: model)
        let kvRate = model.preparedMetadata.kvPerToken
        let kvFixed = model.preparedMetadata.kvFixed
        // With Speculative decoding on, a GGUF load also creates the trained
        // head's weights (when separate) and its own context.
        let head = speculativeDecoding && model.packageFormat == .gguf ? model.preparedMetadata.ggufMTPHeadBytes : nil
        return .init(weights: add(model.preparedMetadata.residentWeightBytes(model.sizeBytes), head ?? 0),
                     kvPerToken: kvRate, kvFixed: kvFixed,
                     overhead: add(gib, head == nil ? 0 : GGUFMTPHead.contextAllowanceBytes), context: tokens,
                     calibration: calibration(model: model))
    }

    /// Read once when preparing a native pass, never for every prefill chunk.
    /// Used to bound the explicit score matrix of quantized attention. A model
    /// with unknown geometry must retain the caller's conservative fallback.
    static func nativeAttentionHeadCount(model: DiscoveredModel) -> UInt64? {
        model.packageFormat == .gguf ? nil : model.preparedMetadata.attentionHeadCount
    }

    /// Only for a model whose cache stays unquantized: sparse attention needs it.
    static func nativeSparseAttention(model: DiscoveredModel) -> NativeMLXMemoryPlanner.SparseAttention? {
        guard model.packageFormat != .gguf,
              MLXPromptSafetyPolicy.keepsUnquantizedKVCache(architecture: model.architecture) else { return nil }
        return model.preparedMetadata.sparseAttention
    }

    static func sparseAttention(config outer: [String: Any]) -> NativeMLXMemoryPlanner.SparseAttention? {
        let config = outer["text_config"] as? [String: Any] ?? outer
        func count(_ key: String) -> Int? {
            guard let number = config[key] as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                  number.doubleValue.isFinite, number.doubleValue > 0, number.doubleValue <= 1_048_576,
                  number.doubleValue.rounded(.down) == number.doubleValue else { return nil }
            return number.intValue
        }
        guard let budget = count("indexer_budget"), let ratio = count("indexer_compress_ratio"),
              let heads = count("indexer_n_heads") else { return nil }
        return .init(tokenBudget: budget, compressRatio: ratio, indexerHeads: heads)
    }

    static func attentionHeadCount(config outer: [String: Any]) -> UInt64? {
        let config = outer["text_config"] as? [String: Any] ?? outer
        guard let number = config["num_attention_heads"] as? NSNumber,
              CFGetTypeID(number) != CFBooleanGetTypeID(), number.doubleValue.isFinite,
              number.doubleValue > 0, number.doubleValue <= 1_048_576,
              number.doubleValue.rounded(.down) == number.doubleValue else { return nil }
        return number.uint64Value
    }

    /// External allocators are outside the native MLX counters. The next pass
    /// needs a fresh working cache: admission at 32K does not mean that cache
    /// is still resident. System usage already counts resident weights.
    static func externalPassShortfall(model: DiscoveredModel, tokens: Int,
                                      overcommit: Bool,
                                      policy: ModelMemoryPolicy = .current(),
                                      physical: UInt64 = HostMemory.physicalBytes,
                                      used: UInt64? = SystemMemoryMetrics.usedPhysicalBytes())
        -> (needed: UInt64, available: UInt64)? {
        guard !overcommit else { return nil }
        let estimate = estimate(model: model, context: max(0, tokens))
        // Keep the existing 1 GiB provisional KV allowance when geometry is
        // unknown, plus 1 GiB for prefill workspace/runtime growth. Neither is
        // inferred to be available from a previous load's admission decision.
        let needed = add(estimate.kv ?? gib, gib)
        let free = used.map { $0 < physical ? physical - $0 : 0 } ?? 0
        let reserve = policy.reserve(physicalBytes: physical)
        let available = free > reserve ? free - reserve : 0
        return needed > available ? (needed, available) : nil
    }

    /// Per-token cache for full-attention layers, plus the bounded caches of
    /// sliding-window and linear-attention layers. Counting every layer as
    /// full attention made hybrid and sliding models (Qwen3.5-style, Gemma 4)
    /// look four to six times larger than the MLX caches they allocate.
    static func kvLayout(config outer: [String: Any]) -> (perToken: UInt64, fixed: UInt64)? {
        guard let everyLayer = kvBytesPerToken(config: outer) else { return nil }
        let c = outer["text_config"] as? [String: Any] ?? outer
        func count(_ key: String) -> UInt64? {
            guard let n = c[key] as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(),
                  n.doubleValue.isFinite, n.doubleValue > 0, n.doubleValue <= 1_048_576 else { return nil }
            return n.uint64Value
        }
        guard let layers = count("num_hidden_layers"), layers > 0 else { return nil }
        let perLayer = everyLayer / layers
        var full = layers, sliding: UInt64 = 0, linear: UInt64 = 0
        if let types = c["layer_types"] as? [String], UInt64(types.count) == layers {
            full = 0
            for type in types {
                switch type.lowercased() {
                case "sliding_attention", "local_attention", "chunked_attention": sliding += 1
                case "linear_attention", "mamba", "gated_delta_net", "recurrent": linear += 1
                default: full += 1
                }
            }
        } else if let interval = count("full_attention_interval"), interval > 1 {
            full = max(1, layers / interval)
            linear = layers - full
        } else if count("sliding_window") != nil, let pattern = count("sliding_window_pattern"), pattern > 1 {
            full = max(1, layers / pattern)
            sliding = layers - full
        }
        let window = min(count("sliding_window") ?? 4096, 32_768)
        // A linear-attention state is a few MiB per layer; allow 8 MiB.
        var linearState: UInt64 = 8 * 1_048_576
        var perToken = multiply(perLayer, full)
        // Qwen4's sparse attention keeps indexer keys, and their pooled blocks,
        // beside each full-attention layer; its config states the exact
        // convolution window and recurrent state of the linear layers.
        if let indexerDimension = count("indexer_head_dim"), let indexerHeads = count("indexer_kv_heads"),
           let ratio = count("indexer_compress_ratio"),
           let keyHeads = count("linear_num_key_heads"), let valueHeads = count("linear_num_value_heads"),
           let keyDimension = count("linear_key_head_dim"), let valueDimension = count("linear_value_head_dim"),
           let kernel = count("linear_conv_kernel_dim"), kernel > 1 {
            let scalar = elementBytes(config: c)
            let indexerKey = multiply(multiply(indexerHeads, indexerDimension), scalar)
            perToken = add(perToken, multiply(full, add(indexerKey, indexerKey / ratio)))
            let stateScalar: UInt64 = (c["mamba_ssm_dtype"] as? String)?.lowercased() == "float32" ? 4 : scalar
            let recurrent = multiply(multiply(multiply(valueHeads, keyDimension), valueDimension), stateScalar)
            let convolutionChannels = add(multiply(2, multiply(keyHeads, keyDimension)), multiply(valueHeads, valueDimension))
            linearState = add(recurrent, multiply(multiply(kernel - 1, convolutionChannels), scalar))
        }
        let fixed = add(multiply(multiply(perLayer, sliding), window), multiply(linear, linearState))
        return (perToken, fixed)
    }

    private static func elementBytes(config c: [String: Any]) -> UInt64 {
        let dtype = (c["dtype"] as? String ?? c["torch_dtype"] as? String ?? "float32").lowercased()
        return ["bfloat16", "float16", "bf16", "fp16"].contains(dtype) ? 2 : 4
    }

    static func kvBytesPerToken(config outer: [String: Any]) -> UInt64? {
        let c = outer["text_config"] as? [String: Any] ?? outer
        func number(_ key: String) -> UInt64? {
            guard let n = c[key] as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID(),
                  n.doubleValue.isFinite, n.doubleValue > 0, n.doubleValue <= 1_048_576,
                  n.doubleValue.rounded(.down) == n.doubleValue else { return nil }
            return n.uint64Value
        }
        guard let layers = number("num_hidden_layers"),
              let heads = number("num_attention_heads"),
              let kvHeads = number("num_key_value_heads") ?? number("num_attention_heads") else { return nil }
        let dimension = number("head_dim") ?? number("hidden_size").flatMap { $0 % heads == 0 ? $0 / heads : nil }
        guard let dimension, kvHeads <= heads else { return nil }
        let scalar = elementBytes(config: c)
        // Count every layer conservatively: sliding/linear caches can be smaller,
        // but excluding them without the runtime's state layout underestimates.
        return multiply(multiply(multiply(layers, kvHeads), dimension), 2 * scalar)
    }
    /// Same unit word as model sizes and macOS ("GB"), counted like memory.
    static func size(_ bytes: UInt64) -> String {
        ByteCountFormatter.string(fromByteCount: Int64(clamping: bytes), countStyle: .memory)
    }
    static func add(_ a: UInt64, _ b: UInt64) -> UInt64 {
        let result = a.addingReportingOverflow(b); return result.overflow ? .max : result.partialValue
    }
    static func multiply(_ a: UInt64, _ b: UInt64) -> UInt64 {
        let result = a.multipliedReportingOverflow(by: b); return result.overflow ? .max : result.partialValue
    }
}
