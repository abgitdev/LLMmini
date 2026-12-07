// Local item11 draft. Estimates need real peak validation before release.
import Foundation
import CoreFoundation

struct ManagedModelMemoryPlan: Sendable {
    static let gib: UInt64 = 1_073_741_824
    let identifier: String
    let input: ManagedModelInputBudget
    let estimatedWeightBytes: UInt64
    let maximumKVBytes: UInt64
    let loadScratchBytes: UInt64
    let generationScratchBytes: UInt64
    let backend: ModelRuntimeAdmissionLedger.Backend
    var preparedRevision: String = ""

    var configurationFingerprint: String {
        StableDigest.digest([
            identifier, backend.rawValue, String(input.maximumSequenceTokens),
            String(input.maximumOutputTokens), String(estimatedWeightBytes),
            String(maximumKVBytes), String(loadScratchBytes), String(generationScratchBytes),
            // A managed model starts with a fresh bounded text history per run;
            // no hidden ChatSession cache or internal SDK tool restart budget.
            "fresh-text-history-v1", preparedRevision,
        ] + (input.sharesSequenceBudget ? ["remaining-context-response-v1"] : []))
    }

    func sharingSequenceBudget() throws -> Self {
        .init(identifier: identifier,
            input: try .init(maximumSequenceTokens: input.maximumSequenceTokens,
                maximumOutputTokens: input.maximumSequenceTokens - 1, sharesSequenceBudget: true),
            estimatedWeightBytes: estimatedWeightBytes, maximumKVBytes: maximumKVBytes,
            loadScratchBytes: loadScratchBytes, generationScratchBytes: generationScratchBytes, backend: backend, preparedRevision: preparedRevision)
    }
    func budget() throws -> ModelRuntimeAdmissionLedger.Budget {
        let resident = estimatedWeightBytes.addingReportingOverflow(maximumKVBytes)
        let load = resident.partialValue.addingReportingOverflow(loadScratchBytes)
        guard estimatedWeightBytes > 0, maximumKVBytes > 0,
              !resident.overflow, !load.overflow else {
            throw ManagedModelMemoryError.invalidBudget
        }
        return .init(residentBytes: resident.partialValue, loadPeakBytes: load.partialValue,
            generationWorkspaceBytes: generationScratchBytes)
    }

    /// Shared contexts a comparison or folder-question run may get. The owner
    /// picks the largest one at which both reservations fit this Mac, so an
    /// 8 GB Mac keeps 4K and a large Mac is not held to it.
    static let sequenceSteps = [32_768, 16_384, 8_192, 4_096]
    static let standardSequenceTokens = 4_096
    /// Answers stay at the 1,024 tokens a routed chat is limited to; a larger
    /// context holds more of the conversation.
    static let outputTokens = 1_024

    /// A bounded first profile, not architecture-wide memory certification.
    /// Uses validated package bytes as a weight estimate only; KV, linear state,
    /// loader scratch and decode scratch have independent conservative reserves.
    /// Actual native loader measurements must fit before marking resident.
    /// Reserves were sized for 4,096 tokens: KV grows in proportion to the
    /// context, and generation scratch by 256 MiB per further 4,096 tokens.
    static func read(for inspection: ModelPackageInspection,
                     sequenceTokens: Int = standardSequenceTokens) throws -> Self {
        let plan = try read4096(for: inspection)
        guard sequenceTokens != standardSequenceTokens else { return plan }
        guard sequenceSteps.contains(sequenceTokens) else { throw ManagedModelMemoryError.invalidBudget }
        let factor = UInt64(sequenceTokens / standardSequenceTokens)
        let input = try ManagedModelInputBudget(maximumSequenceTokens: sequenceTokens,
            maximumOutputTokens: outputTokens)
        return .init(identifier: plan.identifier.replacingOccurrences(of: "4096", with: String(sequenceTokens)),
            input: input, estimatedWeightBytes: plan.estimatedWeightBytes,
            maximumKVBytes: plan.maximumKVBytes * factor, loadScratchBytes: plan.loadScratchBytes,
            generationScratchBytes: plan.generationScratchBytes + (factor - 1) * gib / 4, backend: plan.backend, preparedRevision: plan.preparedRevision)
    }

    private static func read4096(for inspection: ModelPackageInspection) throws -> Self {
        guard inspection.isLoadable, inspection.sizeBytes > 0 else {
            throw ManagedModelMemoryError.modelBudgetUnavailable
        }
        let input = try ManagedModelInputBudget(maximumSequenceTokens: 4_096, maximumOutputTokens: 1_024)
        let estimatedWeights = inspection.preparedMetadata.residentWeightBytes(inspection.sizeBytes)
            .addingReportingOverflow(32 * 1_024 * 1_024)
        guard !estimatedWeights.overflow else { throw ManagedModelMemoryError.invalidBudget }

        if inspection.format == .gguf {
            guard estimatedWeights.partialValue <= 20 * gib else {
                throw ManagedModelMemoryError.modelBudgetUnavailable
            }
            // Native GGUF sizing still reads exact model KV dimensions and
            // refuses if 4,096 tokens do not fit its own 1 GiB share. Do not
            // guess native layer geometry from the package's filename.
            return .init(identifier: "gguf-text-4096-estimate-v1", input: input,
                estimatedWeightBytes: estimatedWeights.partialValue, maximumKVBytes: gib,
                loadScratchBytes: 3 * gib, generationScratchBytes: 2 * gib, backend: .gguf, preparedRevision: inspection.preparedMetadata.revision)
        }

        guard inspection.format == .mlxSafetensors,
              estimatedWeights.partialValue <= 10 * gib else {
            throw ManagedModelMemoryError.modelBudgetUnavailable
        }
        guard let profile = inspection.preparedMetadata.managedGeometry else { throw ManagedModelMemoryError.modelBudgetUnavailable }
        if profile == .granite8B {
            guard inspection.architecture == "granite", inspection.kind == .llm,
                  estimatedWeights.partialValue <= 6 * gib else { throw ManagedModelMemoryError.modelBudgetUnavailable }
            // Pinned Granite uses dense attention in all 40 layers, with
            // head dimension hidden_size / num_attention_heads = 128.
            // At 4,096 tokens, FP32 K+V require 1.25 GiB (BF16: 0.625 GiB).
            // The 2 GiB cache reserve includes allocator/block slack; a
            // separate 3 GiB generation reserve covers prefill intermediates
            // and old/new cache arrays during native cache growth. These are
            // estimates, contingent on the existing measured-load and fresh
            // memory checks plus the first physical overlap acceptance.
            return .init(identifier: "granite42-8b-text-4096-estimate-v1", input: input,
                estimatedWeightBytes: estimatedWeights.partialValue, maximumKVBytes: 2 * gib,
                loadScratchBytes: 3 * gib, generationScratchBytes: 3 * gib, backend: .mlx, preparedRevision: inspection.preparedMetadata.revision)
        }
        return .init(identifier: "qwen35-small-text-4096-estimate-v1", input: input,
            estimatedWeightBytes: estimatedWeights.partialValue, maximumKVBytes: gib,
            loadScratchBytes: 3 * gib, generationScratchBytes: 2 * gib, backend: .mlx, preparedRevision: inspection.preparedMetadata.revision)
    }

    /// UI precheck uses only existing prepared discovery values;
    /// the actual engine repeats the full package probe and seal before load.
    static func precheck(model: DiscoveredModel, sequenceTokens: Int = standardSequenceTokens) throws -> Self {
        guard model.isLoadable, model.sourceURL.standardizedFileURL.path == model.id else {
            throw ManagedModelMemoryError.modelBudgetUnavailable
        }
        // A model is never promised more context than its own window.
        if let window = model.contextLength, window < sequenceTokens { throw ManagedModelMemoryError.invalidBudget }
        return try read(for: ModelPackageInspection(canonicalURL: model.sourceURL,
            format: model.packageFormat, architecture: model.architecture,
            quantizationLabel: model.quantizationLabel, kind: model.kind,
            capabilities: model.capabilities, weightLayout: nil, ggufHeader: model.ggufHeader,
            sizeBytes: model.sizeBytes, incompatibilities: model.incompatibilities,
            preOpensThinking: model.preOpensThinking, directEntryCount: 0, isModelPackage: true,
            preparedMetadata: model.preparedMetadata),
            sequenceTokens: sequenceTokens)
    }

    /// Discovery validates once from the exact bytes used to prepare geometry.
    /// UI/owner prechecks copy this declaration and never reopen configuration.
    enum PreparedGeometry: Hashable, Sendable { case granite8B, qwen35 }
    static func preparedGeometry(config outer: [String: Any]) -> PreparedGeometry? {
        if outer["model_type"] as? String == "granite" {
            guard outer["text_config"] == nil, outer["vision_config"] == nil,
                  (try? validateGranite8Envelope(outer)) != nil else { return nil }
            return .granite8B
        }
        let object = (outer["text_config"] as? [String: Any]) ?? outer
        return (try? validateQwen35Envelope(object)) != nil ? .qwen35 : nil
    }

    /// Admit only the inspected Granite 4.2 8B dense geometry. A filename,
    /// a small weight file or the native registry alone is no memory profile.
    private static func validateGranite8Envelope(_ object: [String: Any]) throws {
        guard object["model_type"] as? String == "granite",
              object["architectures"] as? [String] == ["GraniteForCausalLM"],
              object["num_experts"] == nil, object["num_experts_per_tok"] == nil,
              object["num_local_experts"] == nil, object["moe_num_experts"] == nil,
              object["dtype"] as? String == "bfloat16",
              object["torch_dtype"] as? String == "bfloat16" else {
            throw ManagedModelMemoryError.modelBudgetUnavailable
        }
        func requireInteger(_ key: String, _ expected: Int, in values: [String: Any]) throws {
            guard let value = values[key] as? NSNumber,
                  CFGetTypeID(value) != CFBooleanGetTypeID(),
                  value.doubleValue.isFinite,
                  value.doubleValue == Double(expected) else {
                throw ManagedModelMemoryError.modelBudgetUnavailable
            }
        }
        for (key, value) in ["num_hidden_layers": 40, "hidden_size": 4_096,
            "intermediate_size": 12_800, "num_attention_heads": 32,
            "num_key_value_heads": 8, "vocab_size": 100_352,
            "max_position_embeddings": 131_072] {
            try requireInteger(key, value, in: object)
        }
        // The bounded weight estimate assumes an affine 4-bit package.
        // Do not admit another quantization via a misleading size alone.
        for key in ["quantization", "quantization_config"] {
            guard let quantization = object[key] as? [String: Any],
                  quantization["mode"] as? String == "affine" else {
                throw ManagedModelMemoryError.modelBudgetUnavailable
            }
            try requireInteger("bits", 4, in: quantization)
            try requireInteger("group_size", 64, in: quantization)
        }
    }

    private static func validateQwen35Envelope(_ object: [String: Any]) throws {
        func integer(_ key: String, maximum: Int) throws -> Int {
            // JSON booleans bridge to NSNumber/Int. Require a genuine integral
            // JSON number and reject nonfinite/fractional/config-overflow values.
            guard let value = object[key] as? NSNumber,
                  CFGetTypeID(value) != CFBooleanGetTypeID(),
                  value.doubleValue.isFinite,
                  value.doubleValue == Double(value.int64Value),
                  let count = Int(exactly: value.int64Value), count > 0, count <= maximum else {
                throw ManagedModelMemoryError.modelBudgetUnavailable
            }
            return count
        }
        guard object["model_type"] as? String == "qwen3_5_text",
              object["num_experts"] == nil,
              object["num_experts_per_tok"] == nil else {
            throw ManagedModelMemoryError.modelBudgetUnavailable
        }
        let layers = try integer("num_hidden_layers", maximum: 32)
        _ = try integer("hidden_size", maximum: 4_096)
        _ = try integer("intermediate_size", maximum: 16_384)
        _ = try integer("num_attention_heads", maximum: 16)
        let kvHeads = try integer("num_key_value_heads", maximum: 4)
        let headDimension = try integer("head_dim", maximum: 256)
        _ = try integer("vocab_size", maximum: 262_144)
        let interval = try integer("full_attention_interval", maximum: 4)
        let valueHeads = try integer("linear_num_value_heads", maximum: 32)
        _ = try integer("linear_num_key_heads", maximum: 16)
        let keyDimension = try integer("linear_key_head_dim", maximum: 128)
        let valueDimension = try integer("linear_value_head_dim", maximum: 128)
        _ = try integer("linear_conv_kernel_dim", maximum: 4)
        guard let kinds = object["layer_types"] as? [String], kinds.count == layers,
              kinds.enumerated().allSatisfy({ index, kind in
                  kind == ((index + 1).isMultiple(of: interval) ? "full_attention" : "linear_attention")
              }) else { throw ManagedModelMemoryError.modelBudgetUnavailable }

        // All layers are counted as full attention (more than this hybrid
        // actually uses), plus FP32 recurrent state for every layer. Envelope
        // limits above bound every multiplication before it is performed.
        let attention = UInt64(layers * 2 * kvHeads * headDimension * 2 * 4_096)
        let recurrent = UInt64(layers * valueHeads * keyDimension * valueDimension * 4)
        guard attention + recurrent + 64 * 1_024 * 1_024 <= gib else {
            throw ManagedModelMemoryError.modelBudgetUnavailable
        }
    }
}
