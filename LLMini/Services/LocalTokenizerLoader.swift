import Foundation
import Jinja
import MLXLMCommon
import Tokenizers

/// swift-jinja keeps `raise_exception`'s text in a non-public `message` and
/// the type is not `LocalizedError`, so Foundation reported only
/// "Jinja.TemplateException error 1" and the template's own reason was lost.
extension Jinja.TemplateException: @retroactive LocalizedError {
    public var errorDescription: String? {
        let message = Mirror(reflecting: self).children
            .first { $0.label == "message" }?.value as? String
        guard let message, !message.isEmpty else {
            return "The model's chat template rejected this request."
        }
        return "The model's chat template rejected this request: \(message)"
    }
}

/// Parser evidence from the exact template selected by the local tokenizer.
/// This never edits the template or treats a registry name as tool support.
protocol LocalTokenizerToolFormatProviding: Sendable {
    var declaredToolCallFormat: ToolCallFormat? { get }
}

enum MLXToolCallFormatPolicy {
    static func usesStrictGemmaReader(architecture: String?) -> Bool {
        guard let architecture = architecture?.lowercased() else { return false }
        return ["gemma4", "gemma4_text", "gemma4_unified"].contains(architecture)
    }

    /// Results come back in `<tool_response>` or, as in Qwen4, in a `tool` turn.
    static func declaration(in template: String?) -> ToolCallFormat? {
        guard let template,
              template.contains("tools"), template.contains("tool_calls"),
              template.contains("<tool_call>"), template.contains("</tool_call>"),
              template.contains("<function="), template.contains("</function>"),
              template.contains("<parameter="), template.contains("</parameter>"),
              template.contains("<tool_response>") || template.contains("<|im_start|>tool") else { return nil }
        return .xmlFunction
    }

    static func resolved(
        architecture: String?, current: ToolCallFormat?,
        tokenizer: any MLXLMCommon.Tokenizer
    ) -> ToolCallFormat? {
        // A package's selected template is stronger evidence than the runtime's
        // architecture default (which can otherwise select JSON for XML calls).
        (tokenizer as? any LocalTokenizerToolFormatProviding)?.declaredToolCallFormat ?? current
    }
}

/// Loads tokenizer assets only from the already selected local model folder.
/// There is intentionally no repository identifier or downloader entry point.
struct LocalTokenizerLoader: MLXLMCommon.TokenizerLoader {
    func load(from directory: URL) async throws -> any MLXLMCommon.Tokenizer {
        // Drain Foundation parsing temporaries before this async API returns.
        // The synchronous pool returns a strongly retained bridge/tokenizer.
        return try autoreleasepool {
            let tokenizerData = try Self.configuration(
                at: directory.appendingPathComponent("tokenizer.json"),
                maximumBytes: ModelPackageProbe.maximumRuntimeJSONBytes,
                required: true
            )
            guard let tokenizerData else { throw Tokenizers.TokenizerError.missingConfig }

            var tokenizerConfiguration = try Self.configuration(
                at: directory.appendingPathComponent("tokenizer_config.json"),
                maximumBytes: ModelPackageProbe.maximumRuntimeConfigurationBytes,
                required: true
            )
            guard var configurationDictionary = tokenizerConfiguration?.dictionary() else {
                throw Tokenizers.TokenizerError.missingConfig
            }

            if let template = try Self.chatTemplate(in: directory) {
                configurationDictionary["chat_template"] = .init(template)
                tokenizerConfiguration = .init(configurationDictionary)
            }
            guard let tokenizerConfiguration else {
                throw Tokenizers.TokenizerError.missingConfig
            }
            let tokenizer = try Tokenizers.AutoTokenizer.from(
                tokenizerConfig: tokenizerConfiguration,
                tokenizerData: tokenizerData,
                strict: true
            )
            let harmonyTemplate = Self.selectedTemplate(tokenizerConfiguration.chatTemplate, usesTools: true)
            let harmony = HarmonyToolProtocol.supports(template: harmonyTemplate)
                && HarmonyToolProtocol.markers.allSatisfy { marker in
                    guard let id = tokenizer.convertTokenToId(marker) else { return false }
                    return tokenizer.convertIdToToken(id) == marker
                }
            return LocalTokenizerBridge(tokenizer, usesHarmonyProtocol: harmony, declaredToolCallFormat:
                MLXToolCallFormatPolicy.declaration(in: Self.selectedTemplate(
                    tokenizerConfiguration.chatTemplate, usesTools: true)),
                reasoningFields: ToolTurnReasoningCarrier.fields(in: Self.selectedTemplate(
                    tokenizerConfiguration.chatTemplate, usesTools: false)),
                toolReasoningFields: ToolTurnReasoningCarrier.fields(in: Self.selectedTemplate(
                    tokenizerConfiguration.chatTemplate, usesTools: true)),
                liftsLeadingThought: Self.selectedTemplate(tokenizerConfiguration.chatTemplate, usesTools: false)
                    .map(GGUFPromptFormatter.supportsQwen4) ?? false)
        }
    }

    private static func configuration(
        at url: URL,
        maximumBytes: Int,
        required: Bool
    ) throws -> Tokenizers.Config? {
        guard FileManager.default.fileExists(atPath: url.path) else {
            if required { throw Tokenizers.TokenizerError.missingConfig }
            return nil
        }
        let snapshot = try BoundedFileReader.read(at: url, maximumBytes: maximumBytes)
        guard !snapshot.isTruncated else {
            throw LocalTokenizerError.oversizedMetadata(url.lastPathComponent)
        }
        return try JSONDecoder().decode(Tokenizers.Config.self, from: snapshot.data)
    }

    /// Match the tokenizer's named-template selection. Retain both decisions
    /// at load time; a later metadata edit cannot change a live prompt prefix.
    private static func selectedTemplate(_ value: Tokenizers.Config, usesTools: Bool) -> String? {
        guard let variants = value.array() else { return value.string() }
        if usesTools, let tool = variants.first(where: { $0["name"].string() == "tool_use" }) {
            return tool["template"].string()
        }
        return variants.first(where: { $0["name"].string() == "default" })?["template"].string()
    }

    private static func chatTemplate(in directory: URL) throws -> String? {
        let jinjaURL = directory.appendingPathComponent("chat_template.jinja")
        if FileManager.default.fileExists(atPath: jinjaURL.path) {
            let snapshot = try BoundedFileReader.read(
                at: jinjaURL,
                maximumBytes: ModelPackageProbe.maximumOptionalTemplateBytes
            )
            guard !snapshot.isTruncated else {
                throw LocalTokenizerError.oversizedMetadata(jinjaURL.lastPathComponent)
            }
            guard let value = String(data: snapshot.data, encoding: .utf8) else {
                throw LocalTokenizerError.invalidUTF8(jinjaURL.lastPathComponent)
            }
            return value
        }

        let jsonURL = directory.appendingPathComponent("chat_template.json")
        return try configuration(
            at: jsonURL,
            maximumBytes: ModelPackageProbe.maximumRuntimeConfigurationBytes,
            required: false
        )?.chatTemplate.string()
    }
}

private enum LocalTokenizerError: LocalizedError {
    case oversizedMetadata(String)
    case invalidUTF8(String)

    var errorDescription: String? {
        switch self {
        case .oversizedMetadata(let name):
            "Local tokenizer metadata is too large: \(name)."
        case .invalidUTF8(let name):
            "Local tokenizer metadata is not valid UTF-8: \(name)."
        }
    }
}

/// Only the submitted text render may publish a prefix measurement. Matching
/// prepared IDs prevents a processor's auxiliary render from authorizing reuse.
enum MLXPromptTemplatePrefixScope {
    @TaskLocal static var capture: Capture?

    final class Capture: @unchecked Sendable {
        let minimumPromptTokens: Int
        private let lock = NSLock()
        private var observation: (tokens: [Int], stable: Int)?

        init(minimumPromptTokens: Int) { self.minimumPromptTokens = minimumPromptTokens }
        func record(tokens: [Int], stable: Int) { lock.withLock { observation = (tokens, stable) } }
        func prefix(for tokens: [Int]) -> Int? {
            lock.withLock {
                guard let observation else { return nil }
                return observation.tokens == tokens ? observation.stable : 0
            }
        }
    }
}

private final class LocalTokenizerBridge: MLXLMCommon.Tokenizer, LocalTokenizerToolFormatProviding, HarmonyTokenizerProviding {
    let usesHarmonyProtocol: Bool
    private let upstream: any Tokenizers.Tokenizer
    let declaredToolCallFormat: ToolCallFormat?

    private let reasoningFields: [String]
    private let toolReasoningFields: [String]
    /// Qwen4: a stored Chat reply's inline thought goes to the reasoning field.
    private let liftsLeadingThought: Bool

    init(_ upstream: any Tokenizers.Tokenizer, usesHarmonyProtocol: Bool, declaredToolCallFormat: ToolCallFormat?,
         reasoningFields: [String], toolReasoningFields: [String], liftsLeadingThought: Bool) {
        self.liftsLeadingThought = liftsLeadingThought
        self.usesHarmonyProtocol = usesHarmonyProtocol
        self.toolReasoningFields = toolReasoningFields
        self.reasoningFields = reasoningFields
        self.upstream = upstream
        self.declaredToolCallFormat = declaredToolCallFormat
    }

    func makeIncrementalDecoder(skipSpecialTokens: Bool) -> (any MLXLMCommon.IncrementalTokenDecoder)? {
        guard let decoder = upstream.makeIncrementalDecoder(skipSpecialTokens: skipSpecialTokens) else { return nil }
        return LocalIncrementalDecoderBridge(upstream: decoder)
    }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        upstream.encode(text: text, addSpecialTokens: addSpecialTokens)
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        upstream.decode(tokens: tokenIds, skipSpecialTokens: skipSpecialTokens)
    }

    func convertTokenToId(_ token: String) -> Int? {
        upstream.convertTokenToId(token)
    }

    func convertIdToToken(_ id: Int) -> String? {
        upstream.convertIdToToken(id)
    }

    var bosToken: String? { upstream.bosToken }
    var eosToken: String? { upstream.eosToken }
    var unknownToken: String? { upstream.unknownToken }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        do {
            let fields = tools?.isEmpty == false ? toolReasoningFields : reasoningFields
            let projected = ToolTurnReasoningCarrier.project(messages, fields: fields, liftsLeadingThought: liftsLeadingThought)
            let actual = usesHarmonyProtocol ? HarmonyToolProtocol.project(projected, fields: fields) : projected
            let tokens = try upstream.applyChatTemplate(messages: actual, tools: tools, additionalContext: additionalContext)
            if let capture = MLXPromptTemplatePrefixScope.capture, tokens.count > capture.minimumPromptTokens {
                var options = additionalContext ?? [:]
                options["add_generation_prompt"] = false
                let completed = projected + [["role": "assistant", "content": ""]]
                do {
                    // Counterfactual receipts must not replace the submitted
                    // prompt in Context Inspection. Use the same tokenizer,
                    // selected template, tools, projections and controls.
                    let stable = try ChatTemplateRenderInspection.$observer.withValue(nil) {
                        let history = try upstream.applyChatTemplate(messages: actual, tools: tools, additionalContext: options)
                        let assistant = try upstream.applyChatTemplate(
                            messages: usesHarmonyProtocol ? HarmonyToolProtocol.project(completed, fields: fields) : completed,
                            tools: tools, additionalContext: options)
                        return MLXPromptCheckpointPolicy.stablePrefix(prompt: tokens,
                            withoutGenerationPrompt: history, withCompletedAssistant: assistant)
                    }
                    capture.record(tokens: tokens, stable: stable)
                } catch {
                    // A failed stability comparison cannot authorize a save.
                    capture.record(tokens: tokens, stable: 0)
                }
            }
            return tokens
        } catch Tokenizers.TokenizerError.missingChatTemplate {
            throw MLXLMCommon.TokenizerError.missingChatTemplate
        }
    }
}

private struct LocalIncrementalDecoderBridge: MLXLMCommon.IncrementalTokenDecoder {
    var upstream: any Tokenizers.IncrementalTokenDecoder
    mutating func append(token: Int) -> String { upstream.append(token: token) }
    mutating func finish() -> String { upstream.finish() }
}
