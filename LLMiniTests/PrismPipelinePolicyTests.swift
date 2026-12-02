import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

final class PrismPipelinePolicyTests: XCTestCase {
    private let architecture = "prism_hadamard_qwen35"

    @MainActor
    func testPackedQwenUsesTheExistingStructuredContinuationAndPrefillPolicies() {
        XCTAssertTrue(LLMEngine.requiresFullHistoryToolContinuation(
            architecture: architecture, isGGUF: false))
        XCTAssertFalse(LLMEngine.requiresFullHistoryToolContinuation(
            architecture: architecture, isGGUF: true))
        XCTAssertEqual(MLXPromptSafetyPolicy.incrementalPrefillStepTokens(
            architecture: architecture, isGGUF: false), 2_048)
        XCTAssertNil(MLXPromptSafetyPolicy.incrementalPrefillStepTokens(
            architecture: architecture, isGGUF: true))
        XCTAssertNil(MLXPromptSafetyPolicy.maximumPrefillTokens(
            architecture: architecture, modelKind: .llm, isGGUF: false))
        XCTAssertEqual(ModelSamplingRecommendations.familyDefault(architecture: architecture),
                       ModelSamplingRecommendations.qwen35Family)
    }

    func testPackedHybridMemoryUsesOnlyFullAttentionForContextGrowth() throws {
        let config: [String: Any] = [
            "model_type": architecture,
            "text_config": [
                "num_hidden_layers": 64, "num_attention_heads": 24,
                "num_key_value_heads": 4, "head_dim": 256, "dtype": "bfloat16",
                "full_attention_interval": 4,
                "layer_types": (0..<64).map { $0 % 4 == 3 ? "full_attention" : "linear_attention" },
            ],
        ]
        let layout = try XCTUnwrap(ModelLoadMemory.kvLayout(config: config))
        XCTAssertEqual(layout.perToken, 65_536)
        XCTAssertEqual(layout.fixed, 48 * 8 * 1_048_576)
        let estimate = ModelLoadMemory.Estimate(weights: 8 * ModelLoadMemory.gib,
            kvPerToken: layout.perToken, kvFixed: layout.fixed, overhead: ModelLoadMemory.gib,
            context: 32_768)
        XCTAssertEqual(estimate.kv, 2 * ModelLoadMemory.gib + layout.fixed)
        XCTAssertEqual(ModelLoadMemory.defaultContext(base: estimate, upper: 262_144,
            physical: 32 * ModelLoadMemory.gib), 131_072)
    }

    func testPackedTemplateUsesItsDeclaredThinkingVocabulary() {
        let levels: [ReasoningStrength] = [.low, .medium, .xhigh]
        let enabled = ThinkingModePolicy.runtimeAdditionalContext(thinkingEnabled: true,
            reasoningStrength: .high, supportsReasoningEffort: true,
            declaredReasoningStrengths: levels, declaresThinkingSwitch: true)
        XCTAssertEqual(enabled?["enable_thinking"] as? Bool, true)
        XCTAssertEqual(enabled?["reasoning_effort"] as? String, "medium")
        let disabled = ThinkingModePolicy.runtimeAdditionalContext(thinkingEnabled: false,
            reasoningStrength: .high, supportsReasoningEffort: true,
            declaredReasoningStrengths: levels, declaresThinkingSwitch: true)
        XCTAssertEqual(disabled?["enable_thinking"] as? Bool, false)
        XCTAssertNil(disabled?["reasoning_effort"])
        XCTAssertTrue(ReasoningBudgetPolicy.opensReasoning(renderedSuffix: "assistant\n<think>\n"))
        XCTAssertFalse(ReasoningBudgetPolicy.opensReasoning(renderedSuffix: "assistant\n<think>\n\n</think>\n"))
    }

    func testHybridCachesUseTheExistingBoundedPromptCheckpoint() {
        let cache: [KVCache] = (0..<64).map { index in
            index % 4 == 3 ? KVCacheSimple() as KVCache : MambaCache() as KVCache
        }
        XCTAssertFalse(cache.allSatisfy(\.isTrimmable))
        XCTAssertTrue(MLXPromptCheckpointPolicy.wantsCheckpoint(cache))
        XCTAssertEqual(MLXPromptCheckpointPolicy.bytes(cache), 0)
        XCTAssertTrue(MLXPromptCheckpointPolicy.restorable(
            tokenCount: 4, cachedPrompt: [1, 2, 3, 4, 5, 6], prompt: [1, 2, 3, 4, 7, 8]))
        XCTAssertFalse(MLXPromptCheckpointPolicy.restorable(
            tokenCount: 4, cachedPrompt: [1, 2, 3, 4, 5, 6], prompt: [1, 2, 9, 4, 7, 8]))
    }
}
