import Foundation
import SwiftData
import XCTest
import MLXLMCommon
import llama
@testable import LLMini

@MainActor
final class Build290SamplingTests: XCTestCase {
    func testThinkingGaugeStrengthsAndComposerPresentation() {
        let levels: [ReasoningStrength] = [.none, .low, .medium, .high, .xhigh]
        let symbols = [0, 33, 50, 67, 100].map { "gauge.with.dots.needle.\($0)percent" }
        for (level, symbol) in zip(levels, symbols) {
            XCTAssertEqual(ThinkingGauge.strength(level).preferredSymbol, symbol)
            XCTAssertEqual(ComposerThinkingPresentation.effort(level, levels).gauge(budget: 2048), .strength(level))
        }
        XCTAssertEqual(ComposerThinkingPresentation.binary(false).gauge(budget: 8192), .off)
        XCTAssertEqual(ComposerThinkingPresentation.binary(true).gauge(budget: 2048), .low)
        XCTAssertEqual(ComposerThinkingPresentation.binary(true).gauge(budget: nil), .medium)
        XCTAssertEqual(ComposerThinkingPresentation.binary(true).gauge(budget: 0), .automatic)
        XCTAssertEqual(ComposerThinkingPresentation.effort(nil, levels).gauge(budget: 8192), .automatic)
        XCTAssertEqual(ComposerThinkingPresentation.alwaysOn.gauge(budget: 8192), .automatic)
        XCTAssertEqual(ComposerThinkingPresentation.unavailable.gauge(budget: 8192), .off)
    }

    func testThinkingGaugeBudgetBucketsIncludeCustomBoundaries() {
        let cases: [(Int, ThinkingGauge)] = [
            (0, .automatic), (-1, .maximum), (-2, .off),
            (256, .low), (2048, .low), (2049, .medium), (4096, .medium),
            (4097, .high), (6000, .high), (8192, .high), (8193, .maximum),
            (131072, .maximum), (Int.max, .maximum)]
        for (tokens, expected) in cases {
            XCTAssertEqual(ThinkingGauge.budget(tokens), expected, "\(tokens)")
        }
    }

    func testThinkingGaugeSymbolsAndFallbackResolve() {
        for gauge in ThinkingGauge.allCases {
            XCTAssertEqual(gauge.resolvedSymbol(isAvailable: { _ in true }), gauge.preferredSymbol)
            XCTAssertEqual(gauge.resolvedSymbol(isAvailable: { _ in false }), "speedometer")
            XCTAssertEqual(gauge.systemImage, gauge.preferredSymbol)
        }
        XCTAssertFalse(ThinkingGauge.automatic.preferredSymbol.contains("dots"))
        XCTAssertEqual(LLMiniUI.memorySymbol, "note.text")
    }

    func testNonpositiveCustomReasoningInputIsRejectedWithoutChangingOtherRanges() {
        let locale = Locale(identifier: "en_US")
        for text in ["0", "-5"] {
            XCTAssertNil(LLMiniNumericInput.integer(text, in: ReasoningBudgetPolicy.limitRange, locale: locale))
        }
        XCTAssertEqual(LLMiniNumericInput.integer("300", in: ReasoningBudgetPolicy.limitRange, locale: locale), 300)
        XCTAssertEqual(LLMiniNumericInput.integer("99", in: ReasoningBudgetPolicy.limitRange, locale: locale), 256)
        XCTAssertEqual(LLMiniNumericInput.integer("0", in: -10...10, locale: locale), 0)
        XCTAssertEqual(LLMiniNumericInput.integer("-5", in: -10...10, locale: locale), -5)
    }

    func testCustomReasoningLimitCommitsWholeDraftAndKeepsInvalidPreviousValue() {
        let locale = Locale(identifier: "en_US")
        for (draft, expected) in [("256", 256), ("1536", 1536), ("", 1536), ("invalid", 1536),
                                  ("99", 256), ("200000", 131072), ("1,536", 1536), ("25,6", 1536),
                                  ("256oops", 1536), ("256.5", 1536), ("99999999999999999999999999", 1536)] {
            var stored = 1536
            if let committed = LLMiniNumericInput.integer(draft, in: ReasoningBudgetPolicy.limitRange, locale: locale) { stored = committed }
            XCTAssertEqual(stored, expected, draft)
        }
        for previous in [0, -1, 256, 1536] {
            XCTAssertNil(LLMiniNumericInput.integer("", in: ReasoningBudgetPolicy.limitRange, locale: locale))
            let committed = LLMiniNumericInput.integer("invalid", in: ReasoningBudgetPolicy.limitRange, locale: locale) ?? previous
            XCTAssertEqual(committed, previous)
        }
        for language in AppLanguagePolicy.languages.map(\.id) {
            let locale = Locale(identifier: language)
            let text = 131072.formatted(.number.locale(locale))
            XCTAssertEqual(LLMiniNumericInput.integer(text, in: ReasoningBudgetPolicy.limitRange, locale: locale), 131072, language + text)
        }
    }

    func testQwenCoderThinkingChoicesAreUniqueInAgentAndChatIncludingOldCapabilities() {
        // Coder390's template names none plus all four effort levels and
        // also declares enable_thinking. The switch must not insert Off twice.
        // It does not name Minimal (D3), which is then not offered.
        let scale: [ReasoningStrength] = [.none, .low, .medium, .high, .xhigh]
        let advertised = ModelPackageProbe._orderedReasoningStrengthsForTesting(Set(scale), canDisableThinking: true)
        XCTAssertEqual(advertised, scale)
        for levels in [advertised, [.none, .none, .low, .medium, .high, .xhigh]] {
            let provider = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
                capabilities: .init(thinkingControl: .declared, reasoningEffortControl: .declared, reasoningStrengths: levels))
            XCTAssertEqual(provider.declaredReasoningStrengths, scale)
            XCTAssertEqual(provider.selectableReasoningStrengths, scale)
            XCTAssertEqual(provider.selectableAgentReasoningStrengths, scale)
            // D3 (a): the app limits this model's thought, so Minimal is offered too.
            let offered: [ReasoningStrength] = [.none, .minimal, .low, .medium, .high, .xhigh]
            for mode in [ComposerWorkMode.agent, .chat, .computer] {
                XCTAssertEqual(ComposerThinkingPresentation.make(provider: provider, thinking: true, level: .medium, mode: mode),
                    .effort(.medium, offered))
                XCTAssertEqual(ComposerThinkingPresentation.make(provider: provider, thinking: false, level: .medium, mode: mode),
                    .effort(ReasoningStrength.none, offered))
            }
        }
        let unsorted = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(reasoningEffortControl: .declared, reasoningStrengths: [.medium, .none, .low, .medium, .low]))
        XCTAssertEqual(unsorted.selectableReasoningStrengths, [.medium, .none, .low], "Retain declaration order")
    }

    func testBuild293ReasoningCaptionAndTraceUseExistingBudgetPolicyWithoutChangingProviderControls() throws {
        let defaults = UserDefaults.standard
        let savedArguments = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(savedArguments, forName: UserDefaults.argumentDomain) }
        var arguments = savedArguments
        // These are Automatic-mode expectations; a saved owner limit takes precedence.
        arguments[ReasoningBudgetPolicy.limitKey] = ReasoningBudgetPolicy.automaticLimit
        defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)

        let binary = ModelCapabilities(thinkingControl: .declared)
        let native = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm, capabilities: binary)
        let gguf = ModelRuntimeProvider(format: .gguf, packageFormat: .gguf, kind: .llm, capabilities: binary)
        let external = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: binary, externalMLX: true)
        let effort = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .declared, reasoningEffortControl: .declared,
                reasoningStrengths: [.low, .medium, .high]))
        let onyx = ModelRuntimeProvider(format: .gguf, packageFormat: .gguf, kind: .llm,
            capabilities: binary, promptFamily: .onyxATEM)
        for provider in [native, gguf] {
            XCTAssertEqual(provider.selectableAgentReasoningStrengths, ReasoningStrength.allCases)
            for (level, expected, title) in [(ReasoningStrength.low, 4096, "4K"), (.medium, 8192, "8K"), (.high, 16384, "16K")] {
                let budget = ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: level, provider: provider)
                XCTAssertEqual(budget, expected)
                // The caption names the one limit every Agent step has,
                // planning or acting.
                XCTAssertEqual(ConversationReasoningSettings.caption(thinkingEnabled: true, level: level, provider: provider),
                    level.displayName + " · " + String(localized: "\(title) per step"))
                XCTAssertEqual(AgentPassReasoning(thinkingEnabled: true, level: level, budget: budget).traceSummary,
                    "Agent reasoning: level=\(level.rawValue) budget=\(expected)")
            }
            XCTAssertNil(ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: .xhigh, provider: provider))
            XCTAssertEqual(ConversationReasoningSettings.caption(thinkingEnabled: true, level: .xhigh, provider: provider),
                ReasoningStrength.xhigh.displayName + " · " + String(localized: "No limit"))
            XCTAssertEqual(ConversationReasoningSettings.caption(thinkingEnabled: false, level: .medium, provider: provider),
                ReasoningStrength.none.displayName)
        }
        XCTAssertTrue(native.selectableReasoningStrengths.isEmpty, "The template declares no effort words")
        for provider in [external, effort, onyx] {
            XCTAssertFalse(provider.usesAgentReasoningBudget)
            XCTAssertEqual(provider.selectableAgentReasoningStrengths, provider.selectableReasoningStrengths)
        }
        for provider in [external, onyx] {
            for level in ReasoningStrength.allCases {
                XCTAssertNil(ConversationReasoningSettings.caption(thinkingEnabled: true, level: level, provider: provider))
                XCTAssertNil(ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: level, provider: provider))
            }
        }
        // D3 (a): an effort-word model on a native runtime thinks as long as
        // its level's number; the effort word goes to the template as well.
        for level in ReasoningStrength.allCases {
            XCTAssertEqual(ReasoningBudgetPolicy.agentTokens(thinkingEnabled: true, level: level, provider: effort),
                level.thoughtTokens, "\(level)")
        }
        XCTAssertEqual(effort.selectableReasoningStrengths, [.low, .medium, .high])
        XCTAssertEqual(AgentPassReasoning(thinkingEnabled: false, level: .medium, budget: 8192).traceSummary,
            "Agent reasoning: level=none budget=none")
    }

    func testOwnerReasoningLimitAppliesToEveryAgentModelAndAutomaticKeepsLevels() throws {
        let suite = "reasoning-limit-\(UUID().uuidString)"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let native = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .declared))
        let effort = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .declared, reasoningEffortControl: .declared,
                reasoningStrengths: [.low, .medium, .xhigh]))
        let external = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .declared), externalMLX: true)
        func tokens(_ level: ReasoningStrength, _ provider: ModelRuntimeProvider, thinking: Bool = true) -> Int? {
            ReasoningBudgetPolicy.agentTokens(thinkingEnabled: thinking, level: level, provider: provider, defaults: defaults)
        }
        XCTAssertEqual(tokens(.medium, native), 8192)
        XCTAssertEqual(tokens(.medium, effort), 8192, "D3: the level's number for an effort-word model too")
        XCTAssertEqual(tokens(.low, effort), 4096)
        for limit in ReasoningBudgetPolicy.presetLimits + [6000] {
            defaults.set(limit, forKey: ReasoningBudgetPolicy.limitKey)
            for level in [ReasoningStrength.low, .medium, .xhigh] {
                XCTAssertEqual(tokens(level, native), limit)
                XCTAssertEqual(tokens(level, effort), limit)
            }
            XCTAssertNil(tokens(.none, effort))
            XCTAssertNil(tokens(.medium, effort, thinking: false))
            XCTAssertNil(tokens(.medium, external), "External workers keep their own route")
        }
        defaults.set(10, forKey: ReasoningBudgetPolicy.limitKey)
        XCTAssertEqual(tokens(.medium, effort), ReasoningBudgetPolicy.limitRange.lowerBound)
        defaults.set(ReasoningBudgetPolicy.unlimited, forKey: ReasoningBudgetPolicy.limitKey)
        XCTAssertNil(tokens(.low, native))
        XCTAssertNil(tokens(.medium, effort))
    }

    func testReasoningLimitChoicesNameEveryOptionAndKeepACustomValue() {
        XCTAssertEqual(ReasoningBudgetPolicy.limitChoices(including: 0), [0, 2048, 4096, 8192, -1])
        XCTAssertEqual(ReasoningBudgetPolicy.limitChoices(including: 6000), [0, 2048, 4096, 8192, 6000, -1])
        XCTAssertEqual(ReasoningBudgetPolicy.limitTitle(4096), "4K")
        XCTAssertEqual(ReasoningBudgetPolicy.limitTitle(0), String(localized: "Automatic"))
        XCTAssertEqual(ReasoningBudgetPolicy.limitTitle(-1), String(localized: "No limit"))
        // The number bounds every Agent step, planning or acting, and every
        // Chat reply; times are rounded up as in the level rows.
        XCTAssertEqual(ReasoningBudgetPolicy.limitSubtitle(4096, tokensPerSecond: 4),
            String(localized: "Up to ~\(18) min per Agent step or Chat reply"))
        XCTAssertEqual(ReasoningBudgetPolicy.limitSubtitle(2048, tokensPerSecond: nil),
            String(localized: "Up to \(2048) tokens per Agent step or Chat reply"))
        XCTAssertEqual(ReasoningBudgetPolicy.limitSubtitle(2048, tokensPerSecond: 0),
            String(localized: "Up to \(2048) tokens per Agent step or Chat reply"))
    }

    func testBuild293ReasoningCaptionOmitsOnlyTheLevelAlreadyVisibleInAPicker() {
        let defaults = UserDefaults.standard
        let savedArguments = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(savedArguments, forName: UserDefaults.argumentDomain) }
        var arguments = savedArguments
        arguments[ReasoningBudgetPolicy.limitKey] = ReasoningBudgetPolicy.automaticLimit
        defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)

        let provider = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .declared))
        for (level, title) in [(ReasoningStrength.low, "4K"), (.medium, "8K"), (.high, "16K")] {
            XCTAssertEqual(ConversationReasoningSettings.caption(thinkingEnabled: true, level: level, provider: provider, levelPickerVisible: true),
                String(localized: "\(title) per step"))
            XCTAssertEqual(ConversationReasoningSettings.caption(thinkingEnabled: true, level: level, provider: provider, levelPickerVisible: false),
                level.displayName + " · " + String(localized: "\(title) per step"))
        }
        XCTAssertEqual(ConversationReasoningSettings.caption(thinkingEnabled: true, level: .xhigh, provider: provider, levelPickerVisible: true), String(localized: "No limit"))
        XCTAssertNil(ConversationReasoningSettings.caption(thinkingEnabled: false, level: .none, provider: provider, levelPickerVisible: true))
        XCTAssertEqual(ConversationReasoningSettings.caption(thinkingEnabled: false, level: .none, provider: provider, levelPickerVisible: false), ReasoningStrength.none.displayName)
        XCTAssertEqual(ReasoningMenuContent.coldReasoningNote(capabilities: .init(thinkingControl: .declared)),
            String(localized: "Thinking control") + " · " + String(localized: "Load the selected model to adjust its reasoning."))
    }

    func testChatComposerThinkingReflectsActualControlsWithoutChangingSavedDefaults() {
        let binary = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .declared))
        let effort = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .declared, reasoningEffortControl: .declared, reasoningStrengths: [.low, .high]))
        let required = ModelRuntimeProvider(format: .gguf, packageFormat: .gguf, kind: .llm,
            capabilities: .init(thinkingControl: .unavailable, reasoningEffortControl: .declared, reasoningStrengths: [.low, .high]))
        // D3: a model the app limits offers its levels in Chat too, not a switch.
        XCTAssertEqual(ComposerThinkingPresentation.make(provider: binary, thinking: true, level: .xhigh),
                       .effort(.xhigh, binary.selectableAgentReasoningStrengths))
        XCTAssertEqual(ComposerThinkingPresentation.make(provider: binary, thinking: false, level: .none),
                       .effort(ReasoningStrength.none, binary.selectableAgentReasoningStrengths))
        // D3 (a): an effort-word model on a native runtime also offers Minimal.
        XCTAssertEqual(ComposerThinkingPresentation.make(provider: effort, thinking: true, level: .xhigh), .effort(.high, [.none, .minimal, .low, .high]))
        XCTAssertEqual(ComposerThinkingPresentation.make(provider: effort, thinking: true, level: .medium), .effort(.low, [.none, .minimal, .low, .high]))
        XCTAssertEqual(ComposerThinkingPresentation.make(provider: effort, thinking: false, level: .none), .effort(ReasoningStrength.none, [.none, .minimal, .low, .high]))
        XCTAssertEqual(ComposerThinkingPresentation.make(provider: required, thinking: true, level: .high), .alwaysOn,
            "Generic GGUF cannot advertise effort controls that its runtime cannot send")
        XCTAssertEqual(ComposerThinkingPresentation.make(provider: nil, thinking: true, level: .medium), .unavailable)
        let effortOff = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .unavailable, reasoningEffortControl: .declared, reasoningStrengths: [.none, .low, .high]))
        XCTAssertEqual(ComposerThinkingPresentation.make(provider: effortOff, thinking: false, level: .none),
            .effort(ReasoningStrength.none, [.none, .minimal, .low, .high]))
        let thread = ChatThread(); thread.reasoningStrengthStorage = "recommended:medium"
        let before = ChatSettingsSnapshot(thread)
        for provider in [binary, effort, required] {
            _ = ComposerThinkingPresentation.make(provider: provider, thinking: thread.thinkingEnabled, level: thread.reasoningStrength).label
        }
        XCTAssertEqual(ChatSettingsSnapshot(thread), before)
    }
    func testBuild293AgentAndComputerComposerUseExistingBudgetLevelsWithoutChangingChat() throws {
        let binary = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .declared))
        let gguf = ModelRuntimeProvider(format: .gguf, packageFormat: .gguf, kind: .llm,
            capabilities: .init(thinkingControl: .declared))
        let external = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .declared), externalMLX: true)
        let effort = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .declared, reasoningEffortControl: .declared, reasoningStrengths: [.low, .high]))
        let required = ModelRuntimeProvider(format: .gguf, packageFormat: .gguf, kind: .llm,
            capabilities: .init(thinkingControl: .unavailable, reasoningEffortControl: .declared))
        let thread = ChatThread(); thread.reasoningStrengthStorage = "recommended:medium"
        let before = ChatSettingsSnapshot(thread)
        for mode in [ComposerWorkMode.agent, .computer] {
            for provider in [binary, gguf] {
                for level in [ReasoningStrength.low, .medium, .high, .xhigh] {
                    XCTAssertEqual(ComposerThinkingPresentation.make(provider: provider, thinking: true, level: level, mode: mode),
                        .effort(level, provider.selectableAgentReasoningStrengths))
                }
                XCTAssertEqual(ComposerThinkingPresentation.make(provider: provider, thinking: false, level: .medium, mode: mode),
                    .effort(ReasoningStrength.none, provider.selectableAgentReasoningStrengths))
            }
            XCTAssertEqual(ComposerThinkingPresentation.make(provider: external, thinking: true, level: .medium, mode: mode), .binary(true))
            XCTAssertEqual(ComposerThinkingPresentation.make(provider: effort, thinking: true, level: .xhigh, mode: mode), .effort(.high, [.none, .minimal, .low, .high]))
            XCTAssertEqual(ComposerThinkingPresentation.make(provider: required, thinking: true, level: .medium, mode: mode), .alwaysOn)
            XCTAssertEqual(ComposerThinkingPresentation.make(provider: nil, thinking: true, level: .medium, mode: mode), .unavailable)
        }
        // D3: Chat offers the same levels as Agent.
        XCTAssertEqual(ComposerThinkingPresentation.make(provider: binary, thinking: true, level: .medium),
                       .effort(.medium, binary.selectableAgentReasoningStrengths))
        XCTAssertEqual(ChatSettingsSnapshot(thread), before)
    }

    func testComposerAlwaysOnIsLocalizedInEveryShippedLanguage() throws {
        for language in AppLanguagePolicy.languages.map(\.id) {
            let bundle = try XCTUnwrap(Bundle(path: try XCTUnwrap(Bundle.main.path(forResource: language, ofType: "lproj"))))
            XCTAssertNotEqual(bundle.localizedString(forKey: "Always on", value: "MISSING", table: nil), "MISSING", language)
        }
    }

    // Short public card excerpts; package paths and weights are not fixtures.
    private let a1 = """
    ### Recommended Sampling Parameters & System Prompt

    For the best generation quality and more stable multi-turn behavior, we recommend using the following sampling parameters:

    * `temperature`: 0.85
    * `top_p`: 0.95
    * `top_k`: 20
    * `min_p`: 0.0
    * `presence_penalty`: 1.1
    * `repetition_penalty`: 1.0
    """

    func testCardResolvesSixFieldsWithExactLineProvenance() throws {
        let card = ModelCardSampling.parse(a1)
        let resolved = DiscoveredModel.resolveSampling(profile: nil, card: card, package: .init(), agent: true, thinking: true)
        XCTAssertEqual(resolved.values, .init(temperature: 0.85, topP: 0.95, topK: 20, minP: 0,
            presencePenalty: 1.1, repetitionPenalty: 1))
        XCTAssertEqual(resolved.sources[.temperature], "model card:README.md:5")
        XCTAssertEqual(resolved.sources[.presence], "model card:README.md:9")
    }

    func testMarkdownFormsAndThinkingAgentVariants() throws {
        let text = """
        # Best Practices
        ## Thinking
        temperature=0.6, top_p=0.95
        ## Non-thinking
        ```sh
        --temp 0.7 --top-k 40
        ```
        ## Coding, thinking
        | Parameter | Value |
        | --- | --- |
        | temperature | 0.85 |
        | repeat_penalty | 1.1 |
        # Benchmark
        | temperature | 1.9 |
        """
        let card = ModelCardSampling.parse(text)
        XCTAssertEqual(card.resolve(agent: false, thinking: true).values.temperature, 0.6)
        XCTAssertEqual(card.resolve(agent: false, thinking: false).values.temperature, 0.7)
        XCTAssertEqual(card.resolve(agent: true, thinking: true).values.temperature, 0.85)
        XCTAssertEqual(card.resolve(agent: true, thinking: true).values.repetitionPenalty, 1.1)
        let columns = ModelCardSampling.parse("# Recommended sampling\n| Mode | temperature | top_p |\n| --- | --- | --- |\n| thinking | 0.6 | 0.95 |\n| non-thinking | 0.7 | 0.8 |")
        XCTAssertEqual(columns.resolve(agent: false, thinking: false).values.topP, 0.8)
        let transposed = ModelCardSampling.parse("# Recommended sampling\n| Parameter | Thinking | Non-thinking | Notes |\n| --- | --- | --- | --- |\n| temperature | 0.6 | 0.7 | explicit variants |\n| min_p | 1e-2 | 0.05 | probability |")
        XCTAssertEqual(transposed.resolve(agent: false, thinking: false).values.temperature, 0.7)
        XCTAssertEqual(transposed.resolve(agent: false, thinking: true).values.minP, 0.01)

    }

    func testInlineThinkingRecommendationsKeepTheirLabels() {
        let card = ModelCardSampling.parse("""
        ## Recommended Sampling Parameters
        > - Thinking Mode: temperature=1.0, top_p=0.95, presence_penalty=0.0
        > - Instruct (or non-thinking) mode: temperature=0.7, top_p=0.8, presence_penalty=1.5
        """)
        XCTAssertEqual(card.resolve(agent: true, thinking: true).values.temperature, 1)
        XCTAssertEqual(card.resolve(agent: true, thinking: false).values.temperature, 0.7)
        XCTAssertEqual(card.resolve(agent: false, thinking: false).values.presencePenalty, 1.5)
    }

    func testAmbiguitySkipsCardFieldsAndCompletesDeclaredRecipeNeutrally() {
        let card = ModelCardSampling.parse("# Sampling\ntemperature=0.6\ntemperature=0.9\ntop_p=0.95\nmin_p=4\n# Evaluation\ntop_k=99")
        let result = DiscoveredModel.resolveSampling(profile: nil, card: card,
            package: .init(temperature: 0.8), agent: true, thinking: true)
        XCTAssertEqual(result.values.temperature, 0.8)
        XCTAssertEqual(result.values.topP, 0.95)
        XCTAssertEqual(result.values.topK, 0)
        XCTAssertEqual(result.values.minP, 0)
        XCTAssertEqual(result.values.repetitionPenalty, 1)
        XCTAssertEqual(result.values.presencePenalty, 0)
        XCTAssertTrue(result.notes.contains { $0.contains("ambiguous") })
        XCTAssertEqual(result.sources[.temperature], "generation_config:generation_config.json")
        XCTAssertEqual(result.sources[.topK], "neutral (undeclared)")
        XCTAssertTrue(ModelCardSampling.parse("# Results\ntemperature=1.2").entries.isEmpty)
    }

    func testPerFieldMergeOrderAndGGUFMetadata() throws {
        let data = try XCTUnwrap(Bundle.main.resourceURL?.appendingPathComponent("ModelProfiles/Qwen3.8-27B-4bit.json"))
        let profile = try JSONDecoder().decode(ModelProfile.self, from: Data(contentsOf: data))
        let result = DiscoveredModel.resolveSampling(profile: profile, card: ModelCardSampling.parse(a1),
            package: .init(temperature: 0.2, topP: 0.3, topK: 2), metadata: .init(minP: 0.4),
            architecture: .init(temperature: 0.4, topP: 0.5, topK: 3), agent: true, thinking: true)
        XCTAssertEqual(result.values.temperature, 0.2)
        XCTAssertEqual(result.values.minP, 0)
        XCTAssertEqual(result.values.presencePenalty, 0)
        XCTAssertEqual(result.values.repetitionPenalty, 1)
        XCTAssertTrue(result.sources[.presence]?.hasPrefix("bundled profile:") == true)
        let fallback = DiscoveredModel.resolveSampling(profile: nil, card: .init(), package: .init(topP: 0.8),
            metadata: .init(topK: 18, minP: 0.03), architecture: .init(temperature: 0.9), agent: true, thinking: false)
        XCTAssertEqual(fallback.values.topK, 18)
        XCTAssertEqual(fallback.values.temperature, 1)
        XCTAssertEqual(fallback.sources[.minP], "GGUF metadata:general.sampling")
    }

    func testProfileFilesWithRetiredNoteFieldsStillDecode() throws {
        let json = """
            {"schemaVersion":1,"id":"older-profile",
             "matches":[{"file":"config.json","sha256":"\(String(repeating: "a", count: 64))"}],
             "codingSampling":{"temperature":0.6},
             "supportsThinking":true,"avoidGreedy":true,"reasoningAdvice":"note","contextAdvice":"note",
             "toolCallNotes":"note","knownQuirks":["one","two"]}
            """
        let profile = try JSONDecoder().decode(ModelProfile.self, from: Data(json.utf8))
        XCTAssertTrue(profile.isValid)
        XCTAssertEqual(profile.codingSampling?.temperature, 0.6)
    }

    func testAllBundledProfilesKeepTheirResolvedValues() throws {
        let expected = try JSONDecoder().decode([String: [String: ModelProfile.Sampling]].self,
            from: Data(contentsOf: URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .appendingPathComponent("Fixtures/Sampling/bundled-before.json")))
        let sparseExpected = try JSONDecoder().decode([String: [String: ModelProfile.Sampling]].self,
            from: Data(contentsOf: URL(fileURLWithPath: #filePath).deletingLastPathComponent()
                .appendingPathComponent("Fixtures/Sampling/bundled-empty-package-before.json")))
        let directory = try XCTUnwrap(Bundle.main.resourceURL?.appendingPathComponent("ModelProfiles"))
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "json" }
        XCTAssertEqual(files.count, 19)
        XCTAssertEqual(expected.count, 19)
        let package = ModelProfile.Sampling(temperature: 0.9, topP: 0.91, topK: 24, minP: 0.07,
            presencePenalty: 0.3, repetitionPenalty: 1.03)
        for file in files {
            let profile = try JSONDecoder().decode(ModelProfile.self, from: Data(contentsOf: file))
            for agent in [false, true] {
                let resolved = DiscoveredModel.resolveSampling(profile: profile, card: .init(), package: package,
                    agent: agent, thinking: true)
                XCTAssertEqual(resolved.values, expected[profile.id]?[agent ? "agent" : "chat"], profile.id)
                let sparse = DiscoveredModel.resolveSampling(profile: profile, card: .init(), package: .init(),
                    agent: agent, thinking: true)
                XCTAssertEqual(sparse.values, sparseExpected[profile.id]?[agent ? "agent" : "chat"], profile.id)

            }
        }
    }

    func testAutomaticReResolvesAndKeepsCustomAndExistingUntouchedChats() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("sampling-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try a1.write(to: root.appendingPathComponent("MODEL_CARD.md"), atomically: true, encoding: .utf8)
        try #"{"model_type":"fixture"}"#.write(to: root.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        let model = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
        let thread = ChatThread()
        thread.messages.append(StoredMessage(role: "user", content: "old chat"))
        XCTAssertTrue(ModelProfileDefaults.isUntouched(thread))
        let settings = ChatGenerationSettings(thread: thread, model: model)
        XCTAssertEqual(settings.temperature, 0.85)
        let actual = GenerationPolicy.parameters(for: settings)
        XCTAssertEqual(AgentPassSampling(actual).temperature, Float(model.automaticSampling(agent: false, thinking: true).values.temperature!))
        XCTAssertTrue(model.automaticSampling(agent: false, thinking: true).summary.contains("temperature 0.85"))
        thread.samplingStyleChoiceStorage = "custom"; thread.temperature = 0.3
        XCTAssertEqual(ChatGenerationSettings(thread: thread, model: model).temperature, 0.3)
    }

    func testAutomaticSummaryMatchesAllGGUFDispatchValues() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("sampling-dispatch-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try a1.write(to: root.appendingPathComponent("README.md"), atomically: true, encoding: .utf8)
        let inspection = ModelPackageInspection(canonicalURL: root, format: .gguf,
            architecture: "fixture", kind: .llm, capabilities: .init(contextWindow: 4096),
            weightLayout: nil, sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true,
            samplingMetadata: try await ModelSamplingMetadata.load(at: root, format: .gguf, architecture: "fixture"))
        let model = DiscoveredModel(inspection: inspection)
        let thread = ChatThread(); thread.agentMode = true
        let settings = ChatGenerationSettings(thread: thread, model: model)
        let parameters = GenerationPolicy.parameters(for: settings)
        let engine = LLMEngine()
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        engine._installGGUFTestingRuntime { _, _, _, _ in AsyncThrowingStream { $0.finish() } }
        let stream = try engine.ggufStream(messages: [.init(role: "user", content: "fixture")],
            temperature: Double(parameters.temperature), topP: Double(parameters.topP), topK: parameters.topK,
            sampling: parameters, maximumOutputTokens: 1, isAgentPass: true)
        for try await _ in stream { }
        await engine.generationFinished()
        XCTAssertEqual(engine.lastGGUFPassSampling, AgentPassSampling(parameters))
        XCTAssertEqual(parameters.temperature, 0.85)
        XCTAssertEqual(parameters.topP, 0.95)
        XCTAssertEqual(parameters.topK, 20)
        XCTAssertEqual(parameters.minP, 0)
        XCTAssertEqual(parameters.repetitionPenalty, 1)
        XCTAssertEqual(parameters.presencePenalty, 1.1)
        XCTAssertTrue(model.automaticSampling(agent: true, thinking: true).summary.contains("presence 1.1"))
        await engine.unload()
    }

    func testAutomaticSamplingDoesNotReadoptThinkingForAnExistingChat() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("sampling-thinking-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let model = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
        let thread = ChatThread(); thread.agentMode = true; thread.thinkingEnabled = false
        thread.reasoningStrengthStorage = "recommended:medium"
        thread.messages.append(StoredMessage(role: "user", content: "existing conversation"))
        ModelProfileDefaults.applyIfNeeded(to: thread, model: model)
        XCTAssertFalse(thread.thinkingEnabled)
        XCTAssertEqual(thread.reasoningStrengthStorage, "recommended:medium")
    }

    func testMinPDefaultsOnlyWhenMissingAndCustomValueReachesSampler() {
        let defaults = DiscoveredModel.resolveSampling(profile: nil, card: .init(), package: .init(),
            agent: false, thinking: true)
        XCTAssertEqual(defaults.values.minP, 0.05)
        let disabled = DiscoveredModel.resolveSampling(profile: nil,
            card: ModelCardSampling.parse("# Sampling\nmin_p=0"), package: .init(minP: 0.3),
            agent: false, thinking: true)
        XCTAssertEqual(disabled.values.minP, 0)
        let thread = ChatThread(); thread.samplingStyleChoiceStorage = "custom"; thread.minP = 0.23
        let parameters = GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread))
        XCTAssertEqual(parameters.minP, 0.23)
        XCTAssertEqual(AgentPassSampling(parameters).minP, 0.23)
    }

    func testDeclaredPackageCompletesOmissionsNeutrallyWithoutArchitectureMixing() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("sampling-partial-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try #"{"model_type":"qwen3_5"}"#.write(to: root.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try #"{"top_p":0.8,"min_p":false,"temperature":"invalid"}"#.write(to: root.appendingPathComponent("generation_config.json"), atomically: true, encoding: .utf8)
        let model = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
        let resolved = model.automaticSampling(agent: true, thinking: true)
        XCTAssertEqual(resolved.values.topP, 0.8)
        XCTAssertEqual(resolved.values.temperature, 1)
        XCTAssertEqual(resolved.values.topK, 0)
        XCTAssertEqual(resolved.values.presencePenalty, 0)
        XCTAssertEqual(resolved.values.repetitionPenalty, 1)
        XCTAssertEqual(resolved.values.minP, 0)
        XCTAssertEqual(resolved.sources[.temperature], "neutral (undeclared)")
    }

    func testMultipleCardsKeepEveryActualFileAndLine() {
        var card = ModelCardSampling.parse("# Sampling\ntemperature=0.85", file: "README.md")
        card.entries += ModelCardSampling.parse("# Sampling\n\ntemperature=0.85", file: "MODEL_CARD.md").entries
        let resolved = card.resolve(agent: true, thinking: true)
        XCTAssertEqual(resolved.sources[.temperature], "model card:MODEL_CARD.md:3,README.md:2")
    }

    func testExactGGUFRecipeKeepsHistoricMetadataPrecedence() throws {
        let file = try XCTUnwrap(Bundle.main.resourceURL?.appendingPathComponent("ModelProfiles/Qwen3.8-27B-4bit.json"))
        let profile = try JSONDecoder().decode(ModelProfile.self, from: Data(contentsOf: file))
        let config = ModelProfile.Sampling(temperature: 1, topP: 0.8, topK: 40)
        let metadata = ModelProfile.Sampling(temperature: 0.6, topP: 0.9, topK: 18)
        let legacy = DiscoveredModel.resolveSampling(profile: profile, card: .init(), package: config,
            metadata: metadata, legacyPackage: metadata, agent: true, thinking: true)
        XCTAssertEqual(legacy.values.temperature, 0.6)
        XCTAssertEqual(legacy.values.topK, 18)
        XCTAssertEqual(legacy.sources[.temperature], "GGUF metadata:general.sampling")
        let automatic = DiscoveredModel.resolveSampling(profile: nil, card: .init(), package: config,
            metadata: metadata, agent: true, thinking: true)
        XCTAssertEqual(automatic.values.temperature, 1)
        XCTAssertEqual(automatic.values.topK, 40)
    }

    func testLegacyExactRecipeKeepsUnchangedConfigProvenance() throws {
        let profile = try JSONDecoder().decode(ModelProfile.self, from: Data(#"{"schemaVersion":1,"id":"fixture","matches":[]}"#.utf8))
        let config = ModelProfile.Sampling(temperature: 0.7, topP: 1, topK: 0)
        let resolved = DiscoveredModel.resolveSampling(profile: profile, card: .init(), package: config,
            legacyRecommendation: .init(temperature: 0.7, topP: 1, topK: 0), agent: false, thinking: true)
        XCTAssertEqual(resolved.values.temperature, 0.7)
        for field in [SamplingField.temperature, .topP, .topK] {
            XCTAssertEqual(resolved.sources[field], "generation_config:generation_config.json")
        }
    }

    func testNoDeclarationsSelectsOneCompleteNamedFamilyOrStandardRecipe() {
        let family = DiscoveredModel.resolveSampling(profile: nil, card: .init(), package: .init(),
            architecture: .init(temperature: 0.85, topP: 0.95, topK: 20, presencePenalty: 1.1),
            architectureName: "fixture_family", agent: true, thinking: true)
        XCTAssertEqual(family.values, .init(temperature: 0.85, topP: 0.95, topK: 20, minP: 0,
            presencePenalty: 1.1, repetitionPenalty: 1))
        XCTAssertEqual(Set(family.sources.values), ["architecture:fixture_family family"])
        let standard = DiscoveredModel.resolveSampling(profile: nil, card: .init(), package: .init(), agent: true, thinking: true)
        XCTAssertEqual(standard.values, .init(temperature: 0.8, topP: 0.95, topK: 40, minP: 0.05,
            presencePenalty: 0, repetitionPenalty: 1.1))
        XCTAssertEqual(Set(standard.sources.values), ["default"])
    }

    /// Qwen4's card gives a thinking and a non-thinking sampler; generation_config
    /// and GGUF metadata carry only the thinking one.
    func testQwen4FollowsItsCardsThinkingAndNonThinkingSamplersInBothLanes() async throws {
        let thinking = ModelProfile.Sampling(temperature: 1.0, topP: 0.95, topK: 20, minP: 0,
                                             presencePenalty: 0, repetitionPenalty: 1.0)
        let nonThinking = ModelProfile.Sampling(temperature: 0.7, topP: 0.8, topK: 20, minP: 0,
                                                presencePenalty: 1.5, repetitionPenalty: 1.0)
        let root = TestFixtureDirectory.root.appendingPathComponent("sampling-qwen4-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try #"{"model_type":"qwen4_moe"}"#.write(to: root.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try #"{"temperature":1.0,"top_k":20,"top_p":0.95}"#.write(to: root.appendingPathComponent("generation_config.json"),
                                                                atomically: true, encoding: .utf8)
        let mlx = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
        let gguf = DiscoveredModel(inspection: ModelPackageInspection(canonicalURL: root, format: .gguf,
            architecture: "qwen4exp", kind: .llm, capabilities: .init(contextWindow: 4096),
            weightLayout: nil, sizeBytes: 1, incompatibilities: [], preOpensThinking: true,
            directEntryCount: 1, isModelPackage: true,
            samplingMetadata: .init(gguf: .init(temperature: 1.0, topP: 0.95, topK: 20))))
        for model in [mlx, gguf] {
            for agent in [false, true] {
                let on = model.automaticSampling(agent: agent, thinking: true)
                XCTAssertEqual(on.values, thinking, model.architecture ?? "")
                XCTAssertEqual(on.mainSource, String(localized: "from the model card"))
                XCTAssertEqual(model.automaticSampling(agent: agent, thinking: false).values, nonThinking,
                               model.architecture ?? "")
            }
            let thread = ChatThread()
            XCTAssertTrue(ModelProfileDefaults.isUntouched(thread))
            thread.thinkingEnabled = false
            let off = GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread, model: model), model: model)
            XCTAssertEqual(off.temperature, 0.7)
            XCTAssertEqual(off.topP, 0.8)
            XCTAssertEqual(off.topK, 20)
            XCTAssertEqual(off.minP, 0)
            XCTAssertEqual(off.presencePenalty, 1.5)
            XCTAssertEqual(off.repetitionPenalty, 1)
            thread.thinkingEnabled = true
            let on = GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread, model: model), model: model)
            XCTAssertEqual(on.temperature, 1.0)
            XCTAssertEqual(on.topP, 0.95)
            XCTAssertEqual(on.topK, 20)
            XCTAssertEqual(on.presencePenalty ?? 0, 0)
            // A sampler set by hand is kept in either mode.
            thread.samplingStyleChoiceStorage = "custom"; thread.temperature = 0.3; thread.topP = 0.5
            thread.thinkingEnabled = false
            let custom = ChatGenerationSettings(thread: thread, model: model)
            XCTAssertFalse(custom.automaticSampling)
            XCTAssertEqual(custom.temperature, 0.3)
            XCTAssertEqual(custom.topP, 0.5)
        }
    }

    func testAuthorCardSamplingLeavesOtherFamiliesUnchanged() {
        for architecture in ["qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen4_future", "llama", nil] {
            XCTAssertNil(ModelAuthorCardSampling.recommended(architecture: architecture, thinking: false), architecture ?? "nil")
        }
        let qwen35 = DiscoveredModel.resolveSampling(profile: nil, card: .init(), package: .init(temperature: 1.0, topP: 0.95, topK: 20),
            architecture: ModelSamplingRecommendations.familyDefault(architecture: "qwen3_5"), architectureName: "qwen3_5",
            authorCard: ModelAuthorCardSampling.recommended(architecture: "qwen3_5", thinking: false), agent: false, thinking: false)
        XCTAssertEqual(qwen35.values, .init(temperature: 1.0, topP: 0.95, topK: 20, minP: 0, presencePenalty: 0, repetitionPenalty: 1))
        // A card inside the package still ranks first.
        let card = ModelCardSampling.parse("## Best Practices\n- Non-thinking Mode: `temperature=0.5`\n")
        let packaged = DiscoveredModel.resolveSampling(profile: nil, card: card, package: .init(),
            authorCard: ModelAuthorCardSampling.recommended(architecture: "qwen4_moe", thinking: false), agent: false, thinking: false)
        XCTAssertEqual(packaged.values.temperature, 0.5)
        XCTAssertEqual(packaged.values.presencePenalty, 1.5)
    }

    func testBaseModelIdentityParsingRejectsAmbiguousAndUnrelatedDerivatives() {
        for base in ["Qwen/Qwen3.8-27B", "'Qwen/Qwen3.8-27B'", "[Qwen/Qwen3.8-27B]", "\n  - Qwen/Qwen3.8-27B", "\n- Qwen/Qwen3.8-27B"] {
            XCTAssertEqual(ModelCardBaseIdentity.parse("---\nbase_model: \(base)\nbase_model_relation: quantized\n---")?.baseModel, "Qwen/Qwen3.8-27B")
        }
        for front in ["base_model: [Org/One, Org/Two]", "base_model: Org/One\nbase_model_relation: finetune", "base_model: &alias"] {
            XCTAssertNil(ModelCardBaseIdentity.parse("---\n\(front)\n---"))
        }
        for front in [
            "base_model: Org/One\nbase_model: Org/One",
            "base_model: Org/One\nbase_model: Org/Two",
            "base_model: Org/One\nbase_model_relation: finetune\nbase_model_relation: quantized",
            "base_model: Org/One\nbase_model_relation: quantized\nbase_model_relation: finetune",
            "base_model: Org/One\n  base_model_relation: finetune",
            "base_model: \n  - Org/One\n    relation: quantized",
            "base_model: Org/One\nbase_model_relation : finetune",
            "base_model: Org/One\n'base_model_relation': finetune"
        ] { XCTAssertNil(ModelCardBaseIdentity.parse("---\n\(front)\n---"), front) }
        XCTAssertEqual(ModelCardBaseIdentity.parse("---\n'base_model' : Org/One\n\"base_model_relation\" : quantized\n---")?.baseModel, "Org/One")
        XCTAssertNil(ModelCardBaseIdentity.parse("# Usage\nbase_model: Org/One"))
    }

    func testRenamedQuantizedBaseModelMatchesCodingVariantAndKeepsExactRecipeUnchanged() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("base-identity-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try "---\nbase_model: Qwen/Qwen3.8-27B\nbase_model_relation: quantized\n---\n".write(
            to: root.appendingPathComponent("README.md"), atomically: true, encoding: .utf8)
        try #"{"model_type":"qwen3_5"}"#.write(to: root.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        try #"{"temperature":1,"top_p":0.95,"top_k":20}"#.write(to: root.appendingPathComponent("generation_config.json"), atomically: true, encoding: .utf8)
        let model = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
        XCTAssertEqual(model.modelProfile?.id, "Qwen3.8-27B-4bit")
        XCTAssertNotNil(model.profileBaseModelMatch)
        let expected = ModelProfile.Sampling(temperature: 0.6, topP: 0.95, topK: 20, minP: 0,
            presencePenalty: 0, repetitionPenalty: 1)
        XCTAssertEqual(model.automaticSampling(agent: true, thinking: true).values, expected)
        XCTAssertEqual(model.automaticSampling(agent: true, thinking: false).values, expected)
        XCTAssertFalse(model.automaticSampling(agent: true, thinking: true).variants.isEmpty)
        let exact = DiscoveredModel.resolveSampling(profile: model.modelProfile, card: .init(),
            package: .init(temperature: 1, topP: 0.95, topK: 20), agent: true, thinking: true)
        XCTAssertEqual(exact.values.temperature, 1, "An existing exact recipe retains its behavior")
        try #"{"model_type":"unrelated"}"#.write(to: root.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        let unrelated = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
        XCTAssertNil(unrelated.modelProfile)
    }

    func testGGUFFloat32MetadataIsRoundedBeforeResolvingAndDisplaying() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("gguf-float-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        var bytes = Data("GGUF".utf8)
        func u32(_ value: UInt32) { var v = value.littleEndian; withUnsafeBytes(of: &v) { bytes.append(contentsOf: $0) } }
        func u64(_ value: UInt64) { var v = value.littleEndian; withUnsafeBytes(of: &v) { bytes.append(contentsOf: $0) } }
        func string(_ value: String) { u64(UInt64(value.utf8.count)); bytes.append(contentsOf: value.utf8) }
        u32(3); u64(0); u64(5)
        string("general.architecture"); u32(GGUF_TYPE_STRING.rawValue); string("fixture")
        for (key, value) in [("temp", Float(0.6)), ("top_p", Float(0.95)), ("min_p", Float(0.03))] {
            string("general.sampling." + key); u32(GGUF_TYPE_FLOAT32.rawValue); u32(value.bitPattern)
        }
        string("general.sampling.repetition_penalty"); u32(GGUF_TYPE_FLOAT64.rawValue); u64(Double(1.123456).bitPattern)
        try bytes.write(to: root.appendingPathComponent("fixture.gguf"))
        let model = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: root))
        XCTAssertEqual(model.capabilities.recommendedSampling?.temperature, 0.6)
        XCTAssertEqual(model.capabilities.recommendedSampling?.topP, 0.95)
        let resolved = model.automaticSampling(agent: true, thinking: true)
        XCTAssertEqual(resolved.values.temperature, 0.6)
        XCTAssertEqual(resolved.values.topP, 0.95)
        XCTAssertEqual(resolved.values.minP, 0.03)
        XCTAssertEqual(resolved.values.repetitionPenalty, 1.123456, "Float64 metadata keeps its precision")
        XCTAssertFalse(resolved.summary.contains("0.949999"))
        XCTAssertFalse(resolved.summary.contains("0.600000"))
    }

    func testAutomaticSummaryAndPassTraceShareFinalNumbersAndMainSource() throws {
        let all = ModelProfile.Sampling(temperature: 0.1234, topP: 0.9876, topK: 37, minP: 0.0012,
            presencePenalty: 1.2345, repetitionPenalty: 1.123456)
        let card = ModelCardSampling.parse("# Recommended Sampling Parameters\ntemperature=0.1234 top_p=0.9876 top_k=37 min_p=0.0012 presence_penalty=1.2345 repetition_penalty=1.123456")
        let model = DiscoveredModel.resolveSampling(profile: nil, card: card, package: .init(), agent: true, thinking: true)
        let config = DiscoveredModel.resolveSampling(profile: nil, card: .init(), package: all, agent: true, thinking: true)
        let gguf = DiscoveredModel.resolveSampling(profile: nil, card: .init(), package: .init(), metadata: all, agent: true, thinking: true)
        let family = DiscoveredModel.resolveSampling(profile: nil, card: .init(), package: .init(),
            architecture: .init(temperature: 0.8, topP: 0.9, topK: 20), architectureName: "fixture", agent: true, thinking: true)
        let standard = DiscoveredModel.resolveSampling(profile: nil, card: .init(), package: .init(), agent: true, thinking: true)
        let partial = DiscoveredModel.resolveSampling(profile: nil, card: ModelCardSampling.parse("# Sampling\ntemperature=0.7"),
            package: .init(), agent: true, thinking: true)
        for (resolved, source) in [(model, "from the model card"), (config, "from generation_config"),
            (gguf, "from GGUF metadata"), (family, "from architecture family profile (fixture family)"),
            (standard, "standard defaults"), (partial, "from the model card")] {
            let thread = ChatThread(); thread.agentMode = true
            resolved.values.apply(to: thread); thread.samplingStyleChoiceStorage = "custom"
            let parameters = GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread))
            let trace = AgentPassSampling(parameters).withSource(resolved.mainSource, fieldSources: resolved.sourceSummary)
            XCTAssertEqual(trace.formattedValues.map { $0.0 }, resolved.formattedValues.map { $0.0 })
            XCTAssertEqual(trace.formattedValues.map { $0.1 }, resolved.formattedValues.map { $0.1 })
            XCTAssertEqual(resolved.mainSource, source)
            XCTAssertTrue(resolved.summary.contains("Automatic — " + source + ":"))
            XCTAssertTrue(trace.traceSummary.contains("source=" + source + " field_sources=" + resolved.sourceSummary))
            XCTAssertFalse(resolved.summary.contains("neutral"))
        }
        XCTAssertTrue(model.summary.contains("temperature 0.1234"))
        XCTAssertTrue(model.summary.contains("repetition 1.123456"))
        for penalty in [0.0, 0.005] {
            let resolved = DiscoveredModel.resolveSampling(profile: nil, card: .init(),
                package: .init(repetitionPenalty: penalty), agent: true, thinking: true)
            let thread = ChatThread(); resolved.values.apply(to: thread); thread.samplingStyleChoiceStorage = "custom"
            let trace = AgentPassSampling(GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread)))
            XCTAssertEqual(trace.formattedValues.map { $0.1 }, resolved.formattedValues.map { $0.1 })
        }

    }

    func testOwnerLibrarySamplingAuditWithoutLoadingWeights() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let path = environment["LLMINI_SAMPLING_AUDIT_ROOT"],
              let output = environment["LLMINI_SAMPLING_AUDIT_OUTPUT"] else { return }
        let root = URL(fileURLWithPath: path)
        let directories = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey])
            .filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        var rows: [[String: Any]] = []
        for directory in directories {
            let model = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: directory))
            let thread = ChatThread(); thread.agentMode = true
            AgentSamplingDefaults.applyIfNeeded(to: thread, model: model)
            let resolved = model.automaticSampling(agent: true, thinking: thread.thinkingEnabled)
            let settings = ChatGenerationSettings(thread: thread, model: model)
            XCTAssertEqual(settings.samplingSource, resolved.mainSource)
            let pass = AgentPassSampling(GenerationPolicy.parameters(for: settings))
                .withSource(settings.samplingSource, fieldSources: settings.samplingFieldSources)
            XCTAssertEqual(pass.formattedValues.map { $0.1 }, resolved.formattedValues.map { $0.1 })
            var fields: [String: Any] = [:]
            for field in SamplingField.allCases {
                fields[field.rawValue] = ["value": field.value(in: resolved.effectiveValues) as Any,
                    "source": resolved.sources[field] ?? "missing"]
            }
            rows.append(["model": directory.lastPathComponent, "fields": fields,
                "main_source": resolved.mainSource, "thinking_enabled": thread.thinkingEnabled,
                "summary": resolved.summary, "trace": pass.traceSummary,
                "variant": resolved.variants, "notes": resolved.notes])
        }
        XCTAssertEqual(rows.count, 34)
        let expected: [String: [Double]] = [
            "Qwen3.8-27B-MLX-5bit": [0.6, 0.95, 20, 0, 1, 0],
            "Qwen3.8-27B-MLX-6bit": [0.6, 0.95, 20, 0, 1, 0],
            "Qwen3.6-35B-A3B-4bit": [0.6, 0.95, 20, 0, 1, 0],
            "Ornith-1.5-35B-A3B-MLX-4bit": [1, 0.95, 20, 0, 1, 0],
            "Agents-A1-4B": [0.85, 0.95, 20, 0, 1, 1.1]]
        for (name, values) in expected {
            let row = try XCTUnwrap(rows.first { $0["model"] as? String == name }, name)
            let fields = try XCTUnwrap(row["fields"] as? [String: [String: Any]])
            XCTAssertEqual(SamplingField.allCases.compactMap { fields[$0.rawValue]?["value"] as? Double }, values, name)
        }
        try JSONSerialization.data(withJSONObject: rows, options: [.prettyPrinted, .sortedKeys])
            .write(to: URL(fileURLWithPath: output))
    }

}

extension Build290SamplingTests {
    func testBuild293CustomPreservesAutomaticAndResetRestoresAllSamplingFields() throws {
        let model = DiscoveredModel(inspection: .init(canonicalURL: URL(fileURLWithPath: "/synthetic-sampling"),
            format: .mlxSafetensors, architecture: "fixture", kind: .llm,
            capabilities: .init(), weightLayout: nil, sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 0, isModelPackage: true,
            samplingMetadata: .init(package: .init(temperature: 0.85, topP: 0.95, topK: 20,
                minP: 0.01, presencePenalty: 1.1, repetitionPenalty: 1.05))))
        let thread = ChatThread()
        thread.seed = Int64.max; thread.frequencyPenalty = 0.35
        thread.repetitionContextSize = 33; thread.presenceContextSize = 44; thread.frequencyContextSize = 55
        let before = ConversationSamplingPresentation(thread: thread, model: model)
        ConversationSamplingSettings.makeCustom(thread, model: model)
        XCTAssertEqual(thread.samplingStyleChoiceStorage, "custom")
        XCTAssertEqual(thread.temperature, 0.85); XCTAssertEqual(thread.presencePenalty, 1.1)
        let after = ConversationSamplingPresentation(thread: thread, model: model)
        XCTAssertEqual(after.usedValues, before.usedValues)
        XCTAssertEqual(after.parameters.seed, UInt64(Int64.max))
        XCTAssertEqual(after.parameters.frequencyPenalty, 0.35)
        XCTAssertEqual(after.parameters.repetitionContextSize, 33)
        XCTAssertEqual(after.parameters.presenceContextSize, 44)
        XCTAssertEqual(after.parameters.frequencyContextSize, 55)
        thread.presencePenalty = -0.75 // Direct Custom edit needs no style detour.
        thread.maxTokens = 1; thread.minP = 0.4
        thread.systemPrompt = "Preserve this instruction"; thread.kvCacheMode = .quantized4Bit
        ConversationSamplingSettings.reset(thread)
        XCTAssertEqual(thread.samplingStyleChoiceStorage, "automatic")
        XCTAssertTrue(ModelProfileDefaults.isUntouched(thread))
        XCTAssertEqual([thread.temperature, thread.topP, Double(thread.topK), thread.minP,
            Double(thread.seed), thread.repetitionPenalty, Double(thread.repetitionContextSize),
            thread.presencePenalty, Double(thread.presenceContextSize), thread.frequencyPenalty,
            Double(thread.frequencyContextSize), Double(thread.maxTokens)],
            [0.7, 1, 0, 0, -1, 0, 20, 0, 20, 0, 20, 0])
        XCTAssertEqual(thread.systemPrompt, "Preserve this instruction"); XCTAssertEqual(thread.kvCacheMode, .quantized4Bit)
        let reset = ConversationSamplingPresentation(thread: thread, model: model)
        XCTAssertEqual(AgentPassSampling(reset.parameters).formattedValues.map { $0.1 }, AgentPassSampling(before.parameters).formattedValues.map { $0.1 })
        XCTAssertEqual(AgentPassSampling(reset.parameters).frequency, 0)
        XCTAssertEqual(AgentPassSampling(before.parameters).frequency, 0.35)
        XCTAssertTrue(reset.usedValues.hasSuffix("frequency=0"))
        XCTAssertTrue(before.usedValues.hasSuffix("frequency=0.35"))
    }

    func testBuild293SettingsUsedLineIsExactlyTheTraceValuesAndExtraFieldsAreBounded() {
        for penalty in [0.0, 0.005, 1.123456] {
            let thread = ChatThread(); thread.samplingStyleChoiceStorage = "custom"
            thread.temperature = 0.1234; thread.topP = 0.9876; thread.minP = 0.0012
            thread.repetitionPenalty = penalty; thread.presencePenalty = -0.456789
            thread.frequencyPenalty = 7; thread.presenceContextSize = -3; thread.frequencyContextSize = 9000
            let view = ConversationSamplingPresentation(thread: thread, model: nil)
            let trace = AgentPassSampling(GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread)))
            XCTAssertEqual("Agent sampling: " + view.usedValues + " source=custom", trace.traceSummary)
            XCTAssertEqual(view.detail(for: \ChatThread.frequencyPenalty).value, "2")
            XCTAssertEqual(view.detail(for: \ChatThread.presenceContextSize).value, "1")
            XCTAssertEqual(view.detail(for: \ChatThread.frequencyContextSize).value, "4096")
            XCTAssertEqual(view.detail(for: \ChatThread.seed).value, "random")
            XCTAssertEqual(view.detail(for: \ChatThread.maxTokens).value, "Automatic")
        }
    }

    func testBuild293GGUFConfiguredSeedIsDeterministicAndNeverRandomSentinel() throws {
        XCTAssertEqual(GGUFSamplingPolicy.seed(nil), UInt32.max)
        for (seed, expected) in [(UInt64(0), UInt32(0)), (42, 42), (UInt64(UInt32.max), UInt32.max - 1),
            (0x1_0000_0002, 3), (UInt64(Int64.max), 0x8000_0000)] {
            let mapped = GGUFSamplingPolicy.seed(seed)
            XCTAssertEqual(mapped, expected); XCTAssertNotEqual(mapped, UInt32.max)
            let first = GGUFSamplingPolicy.sampleSequenceForTesting(seed: seed)
            XCTAssertEqual(first.count, 30)
            XCTAssertEqual(first, GGUFSamplingPolicy.sampleSequenceForTesting(seed: seed))
        }
    }
}


extension Build290SamplingTests {
    func testBuild293PartialRecipeUsesNeutralProvenanceAndGGUFShowsItsActualSeed() {
        func model(_ format: ModelPackageFormat) -> DiscoveredModel {
            DiscoveredModel(inspection: .init(canonicalURL: URL(fileURLWithPath: "/synthetic-partial"),
                format: format, architecture: "fixture", kind: .llm, capabilities: .init(), weightLayout: nil,
                sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 0, isModelPackage: true,
                samplingMetadata: .init(card: ModelCardSampling.parse("# Sampling\ntemperature=0.85"))))
        }
        let thread = ChatThread()
        let partial = ConversationSamplingPresentation(thread: thread, model: model(.mlxSafetensors))
        XCTAssertEqual(partial.detail(for: \ChatThread.topP).source, "Neutral (not declared)")
        XCTAssertEqual(partial.detail(for: \ChatThread.topP).value, "1")
        XCTAssertTrue(partial.detail(for: \ChatThread.temperature).source.contains("from the model card"))
        for (stored, expected) in [(Int64.max, "2147483648"), (Int64(UInt32.max), "4294967294")] {
            thread.seed = stored
            XCTAssertEqual(ConversationSamplingPresentation(thread: thread, model: model(.gguf)).detail(for: \ChatThread.seed).value, expected)
            XCTAssertEqual(ConversationSamplingPresentation(thread: thread, model: model(.mlxSafetensors)).detail(for: \ChatThread.seed).value, String(stored))
            XCTAssertEqual(thread.seed, stored)
        }
    }
}

extension Build290SamplingTests {
    func testBuild293SamplingControlsUseBoundedPrecisionAndPreserveAutomaticIncludingLegacyMarker() throws {
        for marker: String? in [nil, "automatic"] {
            for repetition in [0.0, 0.005] {
                let model = DiscoveredModel(inspection: .init(canonicalURL: URL(fileURLWithPath: "/synthetic-control-recipe"),
                    format: .mlxSafetensors, architecture: "fixture", kind: .llm, capabilities: .init(), weightLayout: nil,
                    sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 0, isModelPackage: true,
                    samplingMetadata: .init(package: .init(temperature: 0.1234, topP: 0.9876, topK: 33,
                        minP: 0.0012, presencePenalty: 1.2345, repetitionPenalty: repetition))))
                let thread = ChatThread(); thread.samplingStyleChoiceStorage = marker
                XCTAssertTrue(ModelProfileDefaults.isUntouched(thread))
                let before = ConversationSamplingPresentation(thread: thread, model: model)
                try XCTUnwrap(ConversationSamplingSettings.normalization(for: thread, model: model))(thread)
                XCTAssertEqual(thread.samplingStyleChoiceStorage, "automatic")
                XCTAssertTrue(ModelProfileDefaults.isUntouched(thread))
                XCTAssertNil(ConversationSamplingSettings.normalization(for: thread, model: model))
                let view = ConversationSamplingPresentation(thread: thread, model: model)
                XCTAssertEqual(view.usedValues, before.usedValues)
                for key in [\ChatThread.temperature, \ChatThread.topP, \ChatThread.minP,
                    \ChatThread.repetitionPenalty, \ChatThread.presencePenalty] {
                    let value = try XCTUnwrap(view.controlValue(for: key) as? Double)
                    XCTAssertEqual(SamplingPresentation.number(value), view.detail(for: key).value)
                }
                XCTAssertEqual(SamplingPresentation.number(try XCTUnwrap(view.controlValue(for: \ChatThread.temperature) as? Double)), "0.1234")
                XCTAssertEqual(thread.repetitionPenalty, repetition == 0 ? 1 : Double(Float(0.01)))
            }
        }
        for value in [-1.0, 0, 0.005, 0.123456, 3, .nan] {
            let thread = ChatThread(); thread.samplingStyleChoiceStorage = "custom"; thread.repetitionPenalty = value
            let before = ConversationSamplingPresentation(thread: thread, model: nil)
            ConversationSamplingSettings.normalization(for: thread, model: nil)?(thread)
            let view = ConversationSamplingPresentation(thread: thread, model: nil)
            XCTAssertEqual(view.usedValues, before.usedValues)
            XCTAssertGreaterThanOrEqual(thread.repetitionPenalty, Double(Float(GenerationPolicy.minimumRepetitionPenalty)))
            XCTAssertLessThanOrEqual(thread.repetitionPenalty, 2)
            XCTAssertEqual(SamplingPresentation.number(thread.repetitionPenalty), view.detail(for: \ChatThread.repetitionPenalty).value)
        }
    }
}


extension Build290SamplingTests {
    func testThinkingPickerBudgetChoicesRoundTripExistingStoredValues() {
        XCTAssertEqual(ThinkingBudgetChoice.choices.map(\.id), ["automatic", "2048", "4096", "8192", "custom", "unlimited"])
        for value in [0, -1, 2048, 4096, 8192, 256, 1536, 6000, 131072] {
            let choice = ThinkingBudgetChoice.selected(for: value)
            XCTAssertEqual(choice.storedValue(keeping: value), value)
        }
        XCTAssertEqual(ThinkingBudgetChoice.automatic.storedValue(keeping: 6000), 0)
        XCTAssertEqual(ThinkingBudgetChoice.unlimited.storedValue(keeping: 6000), -1)
        XCTAssertEqual(ThinkingBudgetChoice.preset(4096).storedValue(keeping: -1), 4096)
    }

    func testThinkingPickerCustomDoesNotWriteBeforeAValidCommit() {
        for initial in [0, -1, 2048, 6000, 131073] {
            var stored = ThinkingBudgetChoice.custom.storedValue(keeping: initial)
            XCTAssertEqual(stored, initial, "Opening Custom preserves even legacy values")
            for invalid in ["", "0", "-1", "invalid", "25,6"] {
                stored = LLMiniNumericInput.integer(invalid, in: ReasoningBudgetPolicy.limitRange,
                    locale: Locale(identifier: "en_US")) ?? stored
                XCTAssertEqual(stored, initial)
            }
            stored = LLMiniNumericInput.integer("6,000", in: ReasoningBudgetPolicy.limitRange,
                locale: Locale(identifier: "en_US")) ?? stored
            XCTAssertEqual(stored, 6000)
            XCTAssertEqual(ThinkingBudgetChoice.selected(for: stored), .custom)
        }
    }

    func testThinkingPickerRecommendationRespectsModelAndSupportedLevels() {
        XCTAssertEqual(ThinkingPickerPolicy.recommended(.high, options: ReasoningStrength.allCases), .high)
        XCTAssertEqual(ThinkingPickerPolicy.recommended(nil, options: ReasoningStrength.allCases), .medium)
        XCTAssertEqual(ThinkingPickerPolicy.recommended(.xhigh, options: [.none, .low, .high]), .high)
        XCTAssertEqual(ThinkingPickerPolicy.recommended(.medium, options: [.low]), .low)
        XCTAssertEqual(ThinkingPickerPolicy.recommended(ReasoningStrength.none, options: [.none, .xhigh]), .xhigh)
        XCTAssertNil(ThinkingPickerPolicy.recommended(nil, options: [.none]))
        XCTAssertNil(ThinkingPickerPolicy.recommended(.medium, options: []))
    }

    func testThinkingPickerEffortChoicesKeepExactRawValuesAndOffSemantics() {
        let thread = ChatThread()
        for strength in ReasoningStrength.allCases {
            ConversationReasoningSettings.selectComposerStrength(strength, on: thread, binary: false, agentBudget: false)
            XCTAssertEqual(thread.reasoningStrengthStorage, strength.rawValue)
            XCTAssertEqual(thread.thinkingEnabled, strength != .none)
        }
        thread.reasoningStrength = .high
        ConversationReasoningSettings.selectComposerStrength(.none, on: thread, binary: false, agentBudget: true)
        XCTAssertEqual(thread.reasoningStrengthStorage, "off:high")
        XCTAssertFalse(thread.thinkingEnabled)
        ConversationReasoningSettings.selectComposerStrength(.low, on: thread, binary: false, agentBudget: true)
        XCTAssertEqual(thread.reasoningStrengthStorage, "low")
        XCTAssertTrue(thread.thinkingEnabled)
    }

    func testThinkingPickerBinaryChoicesRememberLevelAndDoNotAdoptRecommendation() {
        let thread = ChatThread()
        thread.reasoningStrengthStorage = "recommended:xhigh"
        let before = ChatSettingsSnapshot(thread)
        _ = ThinkingPickerPolicy.recommended(.high, options: ReasoningStrength.allCases)
        XCTAssertEqual(ChatSettingsSnapshot(thread), before)
        ConversationReasoningSettings.selectComposerStrength(.none, on: thread, binary: true, agentBudget: false)
        XCTAssertEqual(thread.reasoningStrengthStorage, "off:xhigh")
        XCTAssertFalse(thread.thinkingEnabled)
        ConversationReasoningSettings.selectComposerStrength(.medium, on: thread, binary: true, agentBudget: false)
        XCTAssertEqual(thread.reasoningStrengthStorage, "xhigh")
        XCTAssertTrue(thread.thinkingEnabled)
    }
}


extension Build290SamplingTests {
    private func speedModel(bytes: Int64 = 16_000_000_000, fraction: Double = 1) throws -> DiscoveredModel {
        let profile = try JSONDecoder().decode(ModelProfile.self, from: Data(#"{"schemaVersion":1,"id":"speed-fixture","matches":[],"agentReasoningLevel":"xhigh"}"#.utf8))
        var metadata = PreparedModelMetadata(); metadata.activeWeightFraction = fraction
        return DiscoveredModel(inspection: .init(canonicalURL: URL(fileURLWithPath: "/speed-fixture"),
            format: .mlxSafetensors, architecture: "fixture", kind: .llm,
            capabilities: .init(thinkingControl: .declared), weightLayout: nil, sizeBytes: bytes,
            incompatibilities: [], preOpensThinking: true, directEntryCount: 0, isModelPackage: true,
            samplingMetadata: .init(profile: profile), preparedMetadata: metadata))
    }

    func testSlowModelRecommendationsUseMeasuredSpeedThenActiveWeightEstimate() throws {
        let dense = try speedModel()
        XCTAssertEqual(ModelProfileDefaults.recommendedLevel(model: dense, measuredSpeed: 3.7), .medium)
        XCTAssertEqual(ModelProfileDefaults.recommendedLevel(model: dense, measuredSpeed: 10), .xhigh)
        XCTAssertEqual(ModelProfileDefaults.recommendedLevel(model: dense, measuredSpeed: nil), .medium)
        let fraction = AgentModelSpeed.activeWeightFraction(config: ["text_config": ["num_experts": 256, "num_experts_per_tok": 8]])
        XCTAssertEqual(fraction, 1.0 / 32)
        XCTAssertEqual(ModelProfileDefaults.recommendedLevel(model: try speedModel(bytes: 20_000_000_000, fraction: fraction), measuredSpeed: nil), .xhigh)
        for config in [[String: Any](), ["num_experts": 0, "num_experts_per_tok": 8], ["num_experts": 8, "num_experts_per_tok": 9]] {
            XCTAssertEqual(AgentModelSpeed.activeWeightFraction(config: config), 1)
        }
        XCTAssertNil(AgentModelSpeed.estimatedTokensPerSecond(weightBytes: 0, activeFraction: 1))
        let empty = ChatThread(); empty.agentMode = true
        ModelProfileDefaults.applyIfNeeded(to: empty, model: dense)
        XCTAssertEqual(empty.reasoningStrengthStorage, "recommended:medium")
        for explicit in ["xhigh", "off:high"] {
            let thread = ChatThread(); thread.agentMode = true; thread.reasoningStrengthStorage = explicit
            ModelProfileDefaults.applyIfNeeded(to: thread, model: dense)
            XCTAssertEqual(thread.reasoningStrengthStorage, explicit)
        }
        let existing = ChatThread(); existing.agentMode = true; existing.reasoningStrengthStorage = "recommended:xhigh"
        existing.messages = [StoredMessage(role: "user", content: "existing")]
        ModelProfileDefaults.applyIfNeeded(to: existing, model: dense)
        XCTAssertEqual(existing.reasoningStrengthStorage, "recommended:xhigh")
    }

    func testMostRecentStoredModelRunMatchesIdentifierOrSourcePath() throws {
        let context = ModelContext(try ModelContainer(for: AgentRunRecord.self, ChatThread.self, StoredMessage.self,
            configurations: ModelConfiguration(isStoredInMemoryOnly: true)))
        let model = try speedModel()
        func insert(speed: Double, id: String?, path: String?, age: Double) throws {
            let record = AgentRunRecord(goal: "speed", modelIdentifier: id, modelSourcePath: path)
            record.createdAt = Date(timeIntervalSince1970: age)
            var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX")
            pass.generationTokens = 1_000; pass.decodeSeconds = 1_000 / speed
            record.generationMetricsData = try JSONEncoder().encode(GenerationRunMetrics(.init(runID: record.id, threadID: UUID(), passes: [pass])))
            context.insert(record)
        }
        try insert(speed: 4, id: model.id, path: nil, age: 1)
        try insert(speed: 12, id: nil, path: model.sourceURL.path, age: 2)
        try insert(speed: 2, id: "/different-model", path: "/different-path", age: 3)
        try context.save()
        XCTAssertEqual(AgentModelSpeed.measured(model: model, context: context), 12)
        let thread = ChatThread(); thread.agentMode = true; context.insert(thread)
        ModelProfileDefaults.applyIfNeeded(to: thread, model: model)
        XCTAssertEqual(thread.reasoningStrengthStorage, "recommended:xhigh", "Stored fast speed overrides the dense fallback")
    }

    /// A level row says the one limit every step has, with the time from
    /// the measured speed; without a measurement it shows no time.
    func testPickerLevelHintUsesEffectiveGlobalLimitAndMeasuredSpeed() {
        let provider = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
            capabilities: .init(thinkingControl: .declared))
        let defaults = MemoryOnlyTestDefaults()
        defaults.set(4_096, forKey: ReasoningBudgetPolicy.limitKey)
        XCTAssertEqual(ReasoningBudgetPolicy.agentLevelHint(level: .medium, provider: provider, tokensPerSecond: 4.6, defaults: defaults),
            String(localized: "\("4K") per step (~\(15) min)"))
        defaults.set(0, forKey: ReasoningBudgetPolicy.limitKey)
        XCTAssertEqual(ReasoningBudgetPolicy.agentLevelHint(level: .low, provider: provider, tokensPerSecond: 4.6, defaults: defaults),
            String(localized: "\("4K") per step (~\(15) min)"))
        XCTAssertEqual(ReasoningBudgetPolicy.agentLevelHint(level: .medium, provider: provider, tokensPerSecond: 4.6, defaults: defaults),
            String(localized: "\("8K") per step (~\(30) min)"), "Automatic keeps a budget per level")
        let unmeasured = ReasoningBudgetPolicy.agentLevelHint(level: .medium, provider: provider, tokensPerSecond: nil, defaults: defaults)
        XCTAssertEqual(unmeasured, String(localized: "\("8K") per step"))
        XCTAssertEqual(ReasoningBudgetPolicy.agentLevelHint(level: .medium, provider: provider, tokensPerSecond: 4.6,
            showsTime: false, defaults: defaults), unmeasured)
        XCTAssertNil(ReasoningBudgetPolicy.agentLevelHint(level: .none, provider: provider, tokensPerSecond: 4.6, defaults: defaults))
        defaults.set(-1, forKey: ReasoningBudgetPolicy.limitKey)
        XCTAssertNil(ReasoningBudgetPolicy.agentLevelHint(level: .medium, provider: provider, tokensPerSecond: 20, defaults: defaults))
        XCTAssertEqual(ReasoningBudgetPolicy.agentLevelHint(level: .medium, provider: provider, tokensPerSecond: 4.6, defaults: defaults),
            String(localized: "One step can take an hour or more."))
        // One estimator for the level rows and the limit menu: the same limit is the same time.
        XCTAssertEqual(ReasoningBudgetPolicy.minutes(4_096, tokensPerSecond: 13), 6)
        XCTAssertEqual(ReasoningBudgetPolicy.limitSubtitle(4_096, tokensPerSecond: 13),
            String(localized: "Up to ~\(6) min per Agent step or Chat reply"))
        defaults.set(4_096, forKey: ReasoningBudgetPolicy.limitKey)
        XCTAssertEqual(ReasoningBudgetPolicy.agentLevelHint(level: .high, provider: provider, tokensPerSecond: 13, defaults: defaults),
            String(localized: "\("4K") per step (~\(6) min)"))
        XCTAssertNil(ReasoningBudgetPolicy.minutes(4_096, tokensPerSecond: nil))
        XCTAssertNil(ReasoningBudgetPolicy.minutes(4_096, tokensPerSecond: 0))
    }
}
