import Foundation
import Darwin
import Metal
import XCTest
import MLX
import MLXNN
import MLXLMCommon
import MLXEmbedders
@testable import LLMini

final class KnowledgePolicyTests: XCTestCase {
    private let roberta = KnowledgeEmbeddingProfile(modelType: "xlm-roberta", paddingTokenID: 1,
        vocabularySize: 250_002, positionCount: 514, fingerprint: String(repeating: "a", count: 64))
    func testPaddingMaskComesFromLengthWhileRobertaPositionsExcludePadTokens() throws {
        let value = try KnowledgeTokenBatch(rows: [[0, 9, 2], [0, 1, 2, 2]], profile: roberta)
        XCTAssertEqual(value.ids, [0, 9, 2, 1, 0, 1, 2, 2])
        XCTAssertEqual(value.mask, [1, 1, 1, 0, 1, 1, 1, 1])
        XCTAssertEqual(value.positions, [2, 3, 4, 1, 2, 1, 3, 4])
    }
    func testBatchRefusesInvalidTokensAndOversizeWithoutTruncation() throws {
        for rows in [[], [[]], [[-1]], [[250_002]], [Array(repeating: 2, count: 513)], Array(repeating: [2], count: 9)] as [[[Int]]] {
            XCTAssertThrowsError(try KnowledgeTokenBatch(rows: rows, profile: roberta))
        }
        let exact = try KnowledgeTokenBatch(rows: [Array(repeating: 2, count: 512)], profile: roberta)
        XCTAssertEqual(exact.positions.last, 513)
    }
    func testBertAndRobertaPositionConventionsCannotSilentlyMix() throws {
        let bert = KnowledgeEmbeddingProfile(modelType: "bert", paddingTokenID: 0,
            vocabularySize: 30_522, positionCount: 512, fingerprint: String(repeating: "b", count: 64))
        XCTAssertEqual(try KnowledgeTokenBatch(rows: [[101, 4, 102], [101]], profile: bert).positions, [0, 1, 2, 0, 1, 2])
    }
    func testUnicodeChunkSpansReconstructExactOriginalWithoutTokenizerDecoding() throws {
        let text = String(repeating: "Тест 🧑🏽‍💻 café e\u{301}. ", count: 70)
        let region = KnowledgeRegion(locator: .pdfPage(2), text: text)
        let spans = try KnowledgeChunker.split(region) { 5 + $0.unicodeScalars.count }
        XCTAssertGreaterThan(spans.count, 1)
        XCTAssertEqual(spans.map(\.text).joined(), text)
        XCTAssertEqual(spans.first?.lowerScalar, 0)
        XCTAssertEqual(spans.last?.upperScalar, text.unicodeScalars.count)
        for span in spans { XCTAssertEqual(span.locator, .pdfPage(2)); XCTAssertLessThanOrEqual(5 + span.text.unicodeScalars.count, 384) }
    }
    func testUnrepresentablePrefixRefusesInsteadOfInfiniteSplit() {
        XCTAssertThrowsError(try KnowledgeChunker.split(.init(locator: .textLine(1), text: "one")) { _ in 385 })
    }
    func testVectorValidationRefusesNaNZeroWrongDimensionAndNonUnitNorm() throws {
        for vector in [[Float](repeating: 0, count: 384), [1], [Float](repeating: .nan, count: 384), [Float](repeating: 1, count: 384)] {
            XCTAssertThrowsError(try KnowledgeVectorPolicy.validate(vector))
        }
        XCTAssertNoThrow(try KnowledgeVectorPolicy.validate([1] + Array(repeating: 0, count: 383)))
    }
    func testCosineRankingUsesVectorAndStableTieInsteadOfFilename() throws {
        let span = KnowledgeSpan(locator: .textLine(1), lowerScalar: 0, upperScalar: 1, text: "x")
        let x: [Float] = [1] + Array(repeating: 0, count: 383)
        let y: [Float] = [0, 1] + Array(repeating: 0, count: 382)
        let values = [KnowledgeChunk(id: "c", documentID: "source", span: span, vector: y),
                      .init(id: "b", documentID: "source", span: span, vector: x),
                      .init(id: "a", documentID: "source", span: span, vector: x)]
        XCTAssertEqual(try KnowledgeVectorPolicy.top(values, query: x, maximum: 2).map { $0.0.id }, ["a", "b"])
    }

    private func semanticFixture(roberta: Bool = false) -> (config: [String: Any], pooling: [String: Any]) {
        (["model_type": roberta ? "xlm-roberta" : "bert", "hidden_size": 384,
          "num_hidden_layers": 12, "num_attention_heads": 12, "intermediate_size": 1536,
          "vocab_size": roberta ? 250_002 : 30_522, "max_position_embeddings": roberta ? 514 : 512,
          "pad_token_id": roberta ? 1 : 0, "type_vocab_size": roberta ? 1 : 2],
         ["word_embedding_dimension": 384, "pooling_mode_cls_token": false,
          "pooling_mode_mean_tokens": true, "pooling_mode_max_tokens": false,
          "pooling_mode_lasttoken": false])
    }
    private func parseSemanticFixture(_ config: [String: Any], _ pooling: [String: Any]) throws -> KnowledgeEmbeddingProfile {
        try KnowledgeEmbeddingProfile.parse(config: JSONSerialization.data(withJSONObject: config, options: [.sortedKeys]),
            pooling: JSONSerialization.data(withJSONObject: pooling, options: [.sortedKeys]))
    }
    func testSupportedEncoderSemanticsAcceptAbsentDefaultsAndExplicitExactDefaults() throws {
        for roberta in [false, true] {
            var fixture = semanticFixture(roberta: roberta)
            let implicit = try parseSemanticFixture(fixture.config, fixture.pooling)
            fixture.config["hidden_act"] = "gelu"
            fixture.config["position_embedding_type"] = "absolute"
            fixture.config["is_decoder"] = false; fixture.config["add_cross_attention"] = false
            fixture.pooling["pooling_mode_mean_sqrt_len_tokens"] = false
            fixture.pooling["pooling_mode_weightedmean_tokens"] = false
            let explicit = try parseSemanticFixture(fixture.config, fixture.pooling)
            XCTAssertEqual(explicit.modelType, implicit.modelType)
            XCTAssertEqual(explicit.positionCount, implicit.positionCount)
            // Fingerprints retain exact declared bytes; no semantic normalization
            // silently makes two distinct package manifests interchangeable.
            XCTAssertNotEqual(explicit.fingerprint, implicit.fingerprint)
            XCTAssertEqual(explicit, try parseSemanticFixture(fixture.config, fixture.pooling))
        }
    }
    func testSameShapeNonGELUEncoderDeclarationsRefuseBeforeNativeLoader() throws {
        for roberta in [false, true] {
            for activation in ["relu", "gelu_new", "silu", "GELU", ""] {
                var fixture = semanticFixture(roberta: roberta)
                fixture.config["hidden_act"] = activation
                XCTAssertThrowsError(try parseSemanticFixture(fixture.config, fixture.pooling), activation)
                // Other dimensions are still the accepted shape; refusal is semantic.
                fixture.config["hidden_act"] = "gelu"
                XCTAssertNoThrow(try parseSemanticFixture(fixture.config, fixture.pooling))
            }
        }
    }
    func testDecoderAndUnsupportedPositionSemanticsRefuseEvenAtAcceptedDimensions() throws {
        for roberta in [false, true] {
            for position in ["relative_key", "relative_key_query", "rotary", ""] {
                var fixture = semanticFixture(roberta: roberta)
                fixture.config["position_embedding_type"] = position
                XCTAssertThrowsError(try parseSemanticFixture(fixture.config, fixture.pooling))
            }
            for key in ["is_decoder", "add_cross_attention"] {
                var fixture = semanticFixture(roberta: roberta)
                fixture.config[key] = true
                XCTAssertThrowsError(try parseSemanticFixture(fixture.config, fixture.pooling), key)
                fixture.config[key] = false
                XCTAssertNoThrow(try parseSemanticFixture(fixture.config, fixture.pooling))
            }
        }
    }
    func testExtraPoolingModesCannotRideAlongWithSupportedMeanPooling() throws {
        for roberta in [false, true] {
            for key in ["pooling_mode_mean_sqrt_len_tokens", "pooling_mode_weightedmean_tokens"] {
                var fixture = semanticFixture(roberta: roberta)
                fixture.pooling[key] = true
                XCTAssertThrowsError(try parseSemanticFixture(fixture.config, fixture.pooling), key)
                fixture.pooling[key] = false
                XCTAssertNoThrow(try parseSemanticFixture(fixture.config, fixture.pooling))
            }
        }
    }
    func testMalformedDeclaredEncoderSemanticsAreNotTreatedAsAbsentDefaults() throws {
        for roberta in [false, true] {
            for key in ["hidden_act", "position_embedding_type"] {
                for value in [NSNull(), 1, false, ["gelu"], ["value": "gelu"]] as [Any] {
                    var fixture = semanticFixture(roberta: roberta); fixture.config[key] = value
                    XCTAssertThrowsError(try parseSemanticFixture(fixture.config, fixture.pooling), key)
                }
            }
            for key in ["is_decoder", "add_cross_attention"] {
                for value in [NSNull(), 0, 1, "false", []] as [Any] {
                    var fixture = semanticFixture(roberta: roberta); fixture.config[key] = value
                    XCTAssertThrowsError(try parseSemanticFixture(fixture.config, fixture.pooling), key)
                }
            }
            for key in ["pooling_mode_mean_sqrt_len_tokens", "pooling_mode_weightedmean_tokens"] {
                for value in [NSNull(), 0, 1, "false", []] as [Any] {
                    var fixture = semanticFixture(roberta: roberta); fixture.pooling[key] = value
                    XCTAssertThrowsError(try parseSemanticFixture(fixture.config, fixture.pooling), key)
                }
            }
        }
    }

    private func nativeBoundarySource(_ relativePath: String) throws -> String {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent(relativePath)
        let size = try XCTUnwrap(try FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)
        XCTAssertLessThanOrEqual(size.intValue, 2 * 1_048_576)
        guard size.intValue <= 2 * 1_048_576 else { throw KnowledgeError.bounds }
        return try String(contentsOf: url, encoding: .utf8)
    }
    func testActualManagedMLXWrapperForwardsBothChecksWithoutChangingAgentOrLegacyDefaults() throws {
        let engine = try nativeBoundarySource("LLMini/Services/LLMEngine.swift")
        let start = try XCTUnwrap(engine.range(of: "    func managedTextPassStream("))
        let end = try XCTUnwrap(engine.range(of: "    private func withOwnedManagedMLXPreparation(", range: start.upperBound..<engine.endIndex))
        let wrapper = String(engine[start.lowerBound..<end.lowerBound])
        XCTAssertTrue(wrapper.contains("validatePreparedInput: (@Sendable () async throws -> Void)? = nil"))
        XCTAssertTrue(wrapper.contains("validateSourceImmediatelyBeforeDispatch: (@Sendable () throws -> Void)? = nil"))
        XCTAssertNotNil(wrapper.range(of: #"validateInput\s*:\s*validateSourceImmediatelyBeforeDispatch"#, options: .regularExpression))
        XCTAssertNotNil(wrapper.range(of: #"validateManagedPreparedInput\s*:\s*validatePreparedInput"#, options: .regularExpression))
        XCTAssertTrue(wrapper.contains("withOwnedManagedMLXPreparation"))
        let controller = try nativeBoundarySource("LLMini/ViewModels/ChatController+Chat.swift")
        let callStart = try XCTUnwrap(controller.range(of: "engine.managedTextPassStream("))
        let callEnd = try XCTUnwrap(controller.range(of: "try await consume(", range: callStart.upperBound..<controller.endIndex))
        let call = String(controller[callStart.lowerBound..<callEnd.lowerBound])
        XCTAssertTrue(call.contains("validatePreparedInput: knowledgePass?.validatePreparedInput"))
        XCTAssertTrue(call.contains("validateSourceImmediatelyBeforeDispatch: knowledgePass?.validateSourceImmediatelyBeforeDispatch"))
    }
    func testFinalNativeMLXSourceFenceFollowsLastContinuityAwaitAndPrecedesTokenIterator() throws {
        let engine = try nativeBoundarySource("LLMini/Services/LLMEngine.swift")
        let entry = try XCTUnwrap(engine.range(of: "generationResult = try await container.perform(nonSendable: prepared)"))
        let token = try XCTUnwrap(engine.range(of: "let iterator = try MLX.withError { try TokenIterator(", range: entry.upperBound..<engine.endIndex))
        let scope = entry.upperBound..<token.lowerBound
        let finalAsync = try XCTUnwrap(engine.range(of: "try await validateManagedPass?()", options: .backwards, range: scope))
        let finalFence = try XCTUnwrap(engine.range(of: "try await validateInput?()", options: .backwards, range: scope))
        XCTAssertLessThan(finalAsync.lowerBound, finalFence.lowerBound)
        let noSuspension = String(engine[finalFence.upperBound..<token.lowerBound])
        XCTAssertNil(noSuspension.range(of: #"\bawait\s+"#, options: .regularExpression))
        XCTAssertNil(noSuspension.range(of: #"\bTask\s*[({.]"#, options: .regularExpression))
        let tailWait = try XCTUnwrap(engine.range(of: "admitted: try await memoryRecovery.prepareWhenAvailable(cache: &live.cache", range: token.upperBound..<engine.endIndex))
        // The tail admission is the argument of the iterator's prefill step.
        let tailAssignment = try XCTUnwrap(engine.range(of: "iteratorParameters.prefillStepSize = MLXPromptSafetyPolicy.iteratorPrefillStepTokens(",
            options: .backwards, range: token.upperBound..<tailWait.lowerBound))
        XCTAssertTrue(engine[tailAssignment.upperBound..<tailWait.lowerBound].allSatisfy(\.isWhitespace))
        let tailToken = try XCTUnwrap(engine.range(of: "let iterator = try MLX.withError { try TokenIterator(", range: tailWait.upperBound..<engine.endIndex))
        let tailFence = try XCTUnwrap(engine.range(of: "try await validateInput?()", options: .backwards, range: tailWait.upperBound..<tailToken.lowerBound))
        XCTAssertNil(engine[tailFence.upperBound..<tailToken.lowerBound].range(of: #"\bawait\s+"#, options: .regularExpression))
        let preparePiece = try XCTUnwrap(engine.range(of: "preparePiece: { cache, count, _ in", range: entry.upperBound..<tailWait.lowerBound))
        let pieceEnd = try XCTUnwrap(engine.range(of: "completedPiece:", range: preparePiece.upperBound..<tailWait.lowerBound))
        let pieceScope = preparePiece.upperBound..<pieceEnd.lowerBound
        let pieceWait = try XCTUnwrap(engine.range(of: "try await memoryRecovery?.prepareWhenAvailable", range: pieceScope))
        let pieceFence = try XCTUnwrap(engine.range(of: "try await validateInput?()", range: pieceScope))
        XCTAssertLessThan(pieceWait.lowerBound, pieceFence.lowerBound)
        // This is a source-boundary guard, not an assertion of actual model
        // execution. The owned receipt fixture separately changes real source
        // bytes after the async owner hop and checks that the final fence refuses.
    }

    // Exact publisher bytes: intfloat/e5-small-v2, revision
    // ffb93f3bd4047442299a41ebb6fa998a38507c52. No added last-token key.
    private static let originalE5Config = Data(("""
    {
      "_name_or_path": "tmp/",
      "architectures": [
        "BertModel"
      ],
      "attention_probs_dropout_prob": 0.1,
      "classifier_dropout": null,
      "hidden_act": "gelu",
      "hidden_dropout_prob": 0.1,
      "hidden_size": 384,
      "initializer_range": 0.02,
      "intermediate_size": 1536,
      "layer_norm_eps": 1e-12,
      "max_position_embeddings": 512,
      "model_type": "bert",
      "num_attention_heads": 12,
      "num_hidden_layers": 12,
      "pad_token_id": 0,
      "position_embedding_type": "absolute",
      "torch_dtype": "float32",
      "transformers_version": "4.29.0.dev0",
      "type_vocab_size": 2,
      "use_cache": true,
      "vocab_size": 30522
    }
    """ + "\n").utf8)
    private static let originalE5Pooling = Data(("""
    {
        "word_embedding_dimension": 384,
        "pooling_mode_cls_token": false,
        "pooling_mode_mean_tokens": true,
        "pooling_mode_max_tokens": false,
        "pooling_mode_mean_sqrt_len_tokens": false
    }
    """).utf8)

    func testOriginalE5PoolingMissingLastTokenParsesWithoutRewritingOrRehashingBytes() throws {
        let config = Self.originalE5Config, pooling = Self.originalE5Pooling
        XCTAssertEqual(KnowledgeHash.data(config), "5dfb0363cd0243be179c03bcaafd1542d0fbb95e8cbcf575fff3e229342adc2f")
        XCTAssertEqual(KnowledgeHash.data(pooling), "987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0")
        let value = try KnowledgeEmbeddingProfile.parse(config: config, pooling: pooling)
        XCTAssertEqual(value.modelType, "bert")
        XCTAssertEqual(value.vocabularySize, 30_522)
        XCTAssertEqual(value.paddingTokenID, 0)
        XCTAssertEqual(value.positionCount, 512)
        XCTAssertEqual(value.fingerprint, KnowledgeHash.text(KnowledgeEmbeddingProfile.identifier
            + KnowledgeHash.data(config) + KnowledgeHash.data(pooling)))
        XCTAssertEqual(config, Self.originalE5Config)
        XCTAssertEqual(pooling, Self.originalE5Pooling)
    }
    func testMissingLastTokenAndExplicitFalseHaveSameSemanticsButDifferentByteFingerprints() throws {
        for roberta in [false, true] {
            var fixture = semanticFixture(roberta: roberta)
            let explicit = try parseSemanticFixture(fixture.config, fixture.pooling)
            fixture.pooling.removeValue(forKey: "pooling_mode_lasttoken")
            let absent = try parseSemanticFixture(fixture.config, fixture.pooling)
            XCTAssertEqual(explicit.modelType, absent.modelType)
            XCTAssertEqual(explicit.vocabularySize, absent.vocabularySize)
            XCTAssertEqual(explicit.positionCount, absent.positionCount)
            XCTAssertNotEqual(explicit.fingerprint, absent.fingerprint)
            for invalid in [true, NSNull(), 0, 1, "false", [], ["value": false]] as [Any] {
                fixture.pooling["pooling_mode_lasttoken"] = invalid
                XCTAssertThrowsError(try parseSemanticFixture(fixture.config, fixture.pooling), "\(invalid)")
            }
        }
    }
    func testMissingLastTokenDoesNotRelaxMeanModeRequiredFieldsOrEncoderSemantics() throws {
        var fixture = semanticFixture()
        fixture.pooling.removeValue(forKey: "pooling_mode_lasttoken")
        for key in ["word_embedding_dimension", "pooling_mode_cls_token", "pooling_mode_mean_tokens", "pooling_mode_max_tokens"] {
            var missing = fixture.pooling; missing.removeValue(forKey: key)
            XCTAssertThrowsError(try parseSemanticFixture(fixture.config, missing), key)
        }
        for (key, invalid) in [("word_embedding_dimension", 383), ("pooling_mode_mean_tokens", false),
            ("pooling_mode_cls_token", true), ("pooling_mode_max_tokens", true),
            ("pooling_mode_mean_sqrt_len_tokens", true), ("pooling_mode_weightedmean_tokens", true)] as [(String, Any)] {
            var wrong = fixture.pooling; wrong[key] = invalid
            XCTAssertThrowsError(try parseSemanticFixture(fixture.config, wrong), key)
        }
        for (key, invalid) in [("hidden_act", "relu"), ("is_decoder", true),
            ("position_embedding_type", "relative_key"), ("hidden_size", 768),
            ("vocab_size", 250_037)] as [(String, Any)] {
            var wrong = fixture.config; wrong[key] = invalid
            XCTAssertThrowsError(try parseSemanticFixture(wrong, fixture.pooling), key)
        }
    }
    func testValidatedContextUsesExplicitMean384AndPreservesExactLoadedOwners() throws {
        let profile = try KnowledgeEmbeddingProfile.parse(config: Self.originalE5Config, pooling: Self.originalE5Pooling)
        let model = PoolingContextModel(vocabularySize: 30_522, positionCount: 512)
        let tokenizer = PoolingContextTokenizer()
        let directory = URL(fileURLWithPath: "/never-opened-pooling-context")
        let configuration = ModelConfiguration(directory: directory, defaultPrompt: "unchanged-sentinel")
        for strategy in [Pooling.Strategy.none, .cls, .mean] {
            let previous = Pooling(strategy: strategy, dimension: 17)
            let loaded = EmbedderModelContext(configuration: configuration, model: model,
                tokenizer: tokenizer, pooling: previous)
            let result = try KnowledgeEncoderService.contextWithValidatedPooling(loaded, profile: profile)
            XCTAssertTrue((result.model as AnyObject) === model)
            XCTAssertTrue((result.tokenizer as AnyObject) === tokenizer)
            guard case .directory(let actualDirectory) = result.configuration.id else {
                return XCTFail("Expected unchanged local configuration")
            }
            XCTAssertEqual(actualDirectory, directory)
            XCTAssertEqual(result.configuration.defaultPrompt, "unchanged-sentinel")
            XCTAssertFalse(result.pooling === previous)
            guard case .mean = result.pooling.strategy else { return XCTFail("Validated mean pooling was not installed") }
            XCTAssertEqual(result.pooling.dimension, 384)
            XCTAssertEqual(previous.dimension, 17)
        }
    }
    func testValidatedContextRefusesLoadedModelVocabularyAndPositionMismatch() throws {
        let profile = try KnowledgeEmbeddingProfile.parse(config: Self.originalE5Config, pooling: Self.originalE5Pooling)
        for (vocabulary, positions) in [(30_521, 512), (30_522, 514), (30_522, 0)] {
            let model = PoolingContextModel(vocabularySize: vocabulary, positionCount: positions)
            let loaded = EmbedderModelContext(configuration: .init(directory: URL(fileURLWithPath: "/never-opened-pooling-context")),
                model: model, tokenizer: PoolingContextTokenizer(), pooling: Pooling(strategy: .none))
            XCTAssertThrowsError(try KnowledgeEncoderService.contextWithValidatedPooling(loaded, profile: profile))
        }
    }

    // These objects never allocate weights, tokenize or evaluate. They test
    // exact context ownership through the production decoration seam only.
    private final class PoolingContextModel: Module, EmbeddingModel {
        let vocabularySize: Int
        let maxPositionEmbeddings: Int?
        init(vocabularySize: Int, positionCount: Int) {
            self.vocabularySize = vocabularySize; self.maxPositionEmbeddings = positionCount
            super.init()
        }
        func callAsFunction(_ inputs: MLXArray, positionIds: MLXArray?, tokenTypeIds: MLXArray?,
                            attentionMask: MLXArray?) -> EmbeddingModelOutput {
            preconditionFailure("Context ownership test must not enter native evaluation")
        }
    }
    private final class PoolingContextTokenizer: MLXLMCommon.Tokenizer {
        var bosToken: String? { nil }
        var eosToken: String? { nil }
        var unknownToken: String? { nil }
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { preconditionFailure("No tokenization") }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { preconditionFailure("No tokenization") }
        func convertTokenToId(_ token: String) -> Int? { preconditionFailure("No tokenization") }
        func convertIdToToken(_ id: Int) -> String? { preconditionFailure("No tokenization") }
        func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                               additionalContext: [String: any Sendable]?) throws -> [Int] { preconditionFailure("No chat template") }
    }
#if DEBUG
    @MainActor
    func testOwnedNativeE5EncoderBuildQueryMaskingAndLoadedCancellation() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_PHYSICAL_KNOWLEDGE_ENCODER"] == "1" else {
            throw XCTSkip("Explicit isolated native E5 encoder selection required")
        }
        let testURL = URL(fileURLWithPath: #filePath), repo = testURL.deletingLastPathComponent().deletingLastPathComponent()
        let serviceURL = repo.appendingPathComponent("LLMini/Services/KnowledgeEncoderService.swift")
        let testSHA = KnowledgeHash.data(try Data(contentsOf: testURL))
        let serviceSHA = KnowledgeHash.data(try Data(contentsOf: serviceURL))
        let nonce = try XCTUnwrap(env["LLMINI_ENCODER_NONCE"])
        try neDemand(env["LLMINI_TEST_HOST"] == "1" && env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1"
            && nonce.range(of: "^[a-f0-9]{32}$", options: .regularExpression) != nil
            && env["LLMINI_ENCODER_SOURCE_SHA256"] == testSHA
            && env["LLMINI_ENCODER_SERVICE_SHA256"] == serviceSHA, "exclusive-source-bound-host-required")
        let output = URL(fileURLWithPath: try XCTUnwrap(env["LLMINI_ENCODER_OUTPUT"])).standardizedFileURL
        let campaign = repo.appendingPathComponent(".local/verification/2026-09-08/continuation192")
        try neDemand(output == output.resolvingSymlinksInPath() && output.lastPathComponent == "harness-output"
            && output.deletingLastPathComponent().deletingLastPathComponent() == campaign
            && output.deletingLastPathComponent().lastPathComponent.range(of: "^item12-encoder-native[1-9][0-9]*$", options: .regularExpression) != nil
            && (try FileManager.default.contentsOfDirectory(atPath: output.path)).isEmpty, "fresh-owned-output-required")
        let packageURL = repo.appendingPathComponent(".local/fixtures/test-models/intfloat-e5-small-v2-ffb93f3bd4047442299a41ebb6fa998a38507c52")
        let answerURL = repo.appendingPathComponent(".local/fixtures/test-models/Qwen3.5-2B-MLX-4bit-674aaa72")
        try neDemand(env["LLMINI_ENCODER_PACKAGE_PATH"] == packageURL.path
            && env["LLMINI_ENCODER_ANSWER_PATH"] == answerURL.path
            && packageURL == packageURL.resolvingSymlinksInPath() && answerURL == answerURL.resolvingSymlinksInPath(), "exact-preserved-packages-required")
        let identity = try XCTUnwrap(ComputerAppProcessIdentity.live(
            bundleIdentifier: try XCTUnwrap(Bundle.main.bundleIdentifier), processID: ProcessInfo.processInfo.processIdentifier))
        try neDemand(Bundle.main.executableURL?.absoluteURL.resolvingSymlinksInPath().path == identity.executablePath, "exact-host-executable-required")
        executionTimeAllowance = 900
        let deadline = ContinuousClock.now.advanced(by: .seconds(840))
        let fixture = output.appendingPathComponent("fixture-" + nonce, isDirectory: true)
        try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: false)
        let passages = [
            "The Cedar library closes at nine in the evening every Friday.",
            "Bananas are yellow fruit. A banana bread recipe mixes ripe fruit with flour, eggs, butter, and sugar, then bakes the mixture in a loaf pan until the center is cooked.",
            "Saturn is a large gas giant planet surrounded by bright rings made mostly of ice. Astronomers study its many moons, long orbit around the Sun, atmosphere, and powerful storms using telescopes and spacecraft."
        ]
        let query = "What time does the Cedar library close on Friday?"
        var store: ChatStore?, owners: DualModelRuntimeOwners?, work: NEWork?
        var admission: NEAdmission?, telemetry: NETelemetry?
        let batchLog = NEBatchLog()
        var failure = "", packageFingerprint = "", profileFingerprint = ""
        var expectedRows: [NEExpectedTokens] = [], mixedVectors: [NEPassageVector] = [], singleVectors: [NEPassageVector] = []
        var queryVector: [Float] = [], outcomes: [NEOutcome] = []
        var oversizeCount = 0, oversizeRejected = false, modeExited = false, storeClosed = false
        var maxDifference: Float = 0, agreement: Float = 0, rankedLines: [Int] = [], rankScores: [Float] = []
        do {
            let actualStore = try ChatStore(localStoreURL: fixture.appendingPathComponent("Chats.store")); store = actualStore
            let actualOwners = try DualModelRuntimeOwners(store: actualStore,
                appSkillLibrary: AppSkillLibrary(rootURL: fixture.appendingPathComponent("skills")),
                appPersonaLibrary: AppPersonaLibrary(storageRootURL: fixture.appendingPathComponent("personas"), mutationAllowed: { false }),
                sharedMemoryStore: PersistentMemoryStore()); owners = actualOwners
            let meter = try NETelemetry(ledger: actualOwners.admission); telemetry = meter
            try meter.record("owners-ready")
            let package = try KnowledgeEmbeddingPackage.inspect(selectedURL: packageURL)
            try neDemand(package.weightBytes == 133_466_304 && package.profile.modelType == "bert"
                && package.profile.vocabularySize == 30_522 && package.profile.positionCount == 512, "exact-original-e5-package-required")
            packageFingerprint = package.fingerprint; profileFingerprint = package.profile.fingerprint
            let inspection = try await actualOwners.primary.runtime.engine._preflightPackageForTesting(at: answerURL)
            try neDemand(inspection.isLoadable && inspection.canonicalURL == answerURL && inspection.format == .mlxSafetensors,
                "real-answer-package-metadata-required")
            let recorder = NEAdmission(bridge: actualOwners.encoderMemoryBridge, meter: meter); admission = recorder
            let encoder = KnowledgeEncoderService(admission: recorder)
            try await encoder._installNativeBatchObserverForTesting { batchLog.append($0) }
            let actualWork = NEWork(service: encoder, admission: recorder); work = actualWork
            recorder.afterLoaded = { [weak actualWork] in
                if actualWork?.label == "cancel-after-load" { actualWork?.cancel() }
            }
            try actualOwners.bindKnowledgeLifecycle(.init(hasActiveWork: { [weak actualWork] in actualWork?.active != nil },
                requestCancellation: { [weak actualWork] in actualWork?.cancel() },
                shutdownAfterCancellation: { [weak actualWork] in await actualWork?.shutdown() }))
            try actualOwners.enterRetrievalTextMode(answerModel: DiscoveredModel(inspection: inspection), encoderPackage: package)
            try meter.record("retrieval-mode-entered")
            let chat = try actualStore.createThread(mode: .local)
            try actualStore.saveLocalChanges()
            let mixedRoot = fixture.appendingPathComponent("mixed", isDirectory: true)
            let singleRoot = fixture.appendingPathComponent("single", isDirectory: true)
            for directory in [mixedRoot, singleRoot] { try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false) }
            try Data(passages.joined(separator: "\n").utf8).write(to: mixedRoot.appendingPathComponent("passages.txt"), options: .withoutOverwriting)
            try Data(passages[0].utf8).write(to: singleRoot.appendingPathComponent("passages.txt"), options: .withoutOverwriting)
            let mixed = try neBinding(mixedRoot, thread: chat.id), single = try neBinding(singleRoot, thread: chat.id)
            // Independent native Swift tokenizer construction ends before encoder
            // load. Only immutable expected ID rows leave this scope.
            (expectedRows, oversizeCount) = try await Self.neExpectedTokens(packageURL, passages: passages, query: query)
            do {
                _ = try KnowledgeTokenBatch(rows: [expectedRows.last!.tokens], profile: package.profile)
                throw NEFailure(code: "oversize-actual-token-row-was-admitted")
            } catch KnowledgeError.bounds { oversizeRejected = true }
            try neDemand(oversizeCount > 512 && oversizeRejected, "actual-tokenizer-cap-refusal-required")
            try meter.record("expected-tokenizer-scope-returned")
            try neDemand(ContinuousClock.now < deadline, "setup-deadline")
            guard case .generation(let mixedGeneration) = try await actualWork.run("mixed-build", .build(mixed), package: package)
            else { throw NEFailure(code: "mixed-build-result-type") }
            mixedVectors = try neVectors(mixedGeneration)
            try neDemand(mixedGeneration.skipped.isEmpty && mixedVectors.map(\.text) == passages, "exact-three-line-generation-required")
            outcomes.append(.init(label: "mixed-build", outcome: "succeeded"))
            try neDemand(ContinuousClock.now < deadline, "mixed-build-deadline")
            guard case .generation(let singleGeneration) = try await actualWork.run("single-build", .build(single), package: package)
            else { throw NEFailure(code: "single-build-result-type") }
            singleVectors = try neVectors(singleGeneration)
            try neDemand(singleGeneration.skipped.isEmpty && singleVectors.count == 1 && singleVectors[0].text == passages[0], "same-single-passage-required")
            outcomes.append(.init(label: "single-build", outcome: "succeeded"))
            try neDemand(ContinuousClock.now < deadline, "single-build-deadline")
            guard case .vector(let actualQuery) = try await actualWork.run("query", .query(query), package: package)
            else { throw NEFailure(code: "query-result-type") }
            queryVector = actualQuery
            outcomes.append(.init(label: "query", outcome: "succeeded"))
            let left = mixedVectors[0].vector, right = singleVectors[0].vector
            maxDifference = zip(left, right).map { abs($0 - $1) }.max() ?? Float.greatestFiniteMagnitude
            agreement = zip(left, right).reduce(Float.zero) { $0 + $1.0 * $1.1 }
            try neDemand(maxDifference <= 0.0005 && agreement >= 0.9999, "real-masked-batch-invariance-failed")
            let ranked = try KnowledgeVectorPolicy.top(mixedGeneration.chunks, query: queryVector, maximum: 3)
            rankedLines = ranked.map { $0.0.span.locator.ordinal }; rankScores = ranked.map { $0.1 }
            try neDemand(rankedLines.count == 3 && rankedLines.first == 1 && rankScores[0] > rankScores[1], "known-relevant-library-passage-not-ranked-first")
            try neDemand(ContinuousClock.now < deadline, "query-deadline")
            do {
                _ = try await actualWork.run("cancel-after-load", .query(query), package: package)
                throw NEFailure(code: "loaded-work-cancellation-did-not-refuse")
            } catch is CancellationError {
                outcomes.append(.init(label: "cancel-after-load", outcome: "cancelled"))
            }
            await actualWork.shutdown()
            try neVerifyBatches(batchLog.snapshot(), expected: expectedRows, passages: passages, query: query,
                packageFingerprint: package.fingerprint, mixed: mixedVectors, single: singleVectors, queryVector: queryVector)
            try recorder.verifyComplete()
            try neDemand(actualOwners.admission.reservedBytes == 0 && !actualOwners.admission.hasAuxiliaryReservation
                && actualOwners.admission.mayPurgeProcessWideCache, "encoder-reservation-not-released")
            try actualOwners.leaveRetrievalTextMode(); modeExited = true
            try package.revalidate()
            try neDemand(ContinuousClock.now < deadline, "native-operation-deadline")
        } catch {
            failure = String(describing: error)
        }
        // Retain the owned store and fixtures on every exit; the external runner
        // may inspect evidence only after the exact host has naturally joined.
        if let work { await work.shutdown() }
        if let owners {
            do { try await owners.shutdown() } catch { if failure.isEmpty { failure = "owners-shutdown: \(error)" } }
        }
        if let store {
            do { try store.shutdown(); storeClosed = true } catch { if failure.isEmpty { failure = "store-shutdown: \(error)" } }
        }
        do { try telemetry?.record("after-owner-store-shutdown") }
        catch { if failure.isEmpty { failure = "final-memory-sample: \(error)" } }
        let snapshot = batchLog.snapshot()
        if !snapshot.failure.isEmpty && failure.isEmpty { failure = snapshot.failure }
        let answerStarts = owners.map { [$0.primary.runtime.engine._generationStreamStartCountForTesting,
                                          $0.secondary.runtime.engine._generationStreamStartCountForTesting] } ?? []
        let answerReleased = owners.map { $0.primary.runtime.engine.isModelLifecycleFullyReleased
            && $0.secondary.runtime.engine.isModelLifecycleFullyReleased } ?? false
        let finalReserved = owners?.admission.reservedBytes ?? UInt64.max
        if failure.isEmpty {
            do { try neDemand(owners?.hasShutDown == true && storeClosed && modeExited && answerReleased
                && answerStarts == [0, 0] && finalReserved == 0, "final-owner-native-join-required") }
            catch { failure = String(describing: error) }
        }
        let result = NEResult(schemaVersion: 1, kind: "owned-native-e5-encoder-v1", status: failure.isEmpty ? "passed" : "failed",
            failure: String(failure.prefix(8_000)), fixtureNonce: nonce, sourceSHA256: testSHA, serviceSHA256: serviceSHA,
            hostPID: identity.processID, hostProcessIdentity: .init(pid: identity.processID, startSeconds: identity.startSeconds,
                startMicroseconds: identity.startMicroseconds, executablePath: identity.executablePath),
            packagePath: packageURL.path, answerPackagePath: answerURL.path, packageFingerprint: packageFingerprint,
            profileFingerprint: profileFingerprint, fixturePath: fixture.path, passages: passages, query: query,
            expectedTokenRows: expectedRows, oversizeTokenCount: oversizeCount, oversizeRejected: oversizeRejected,
            mixedVectors: mixedVectors, singleVectors: singleVectors, queryVector: queryVector,
            maxBatchDifference: maxDifference, batchAgreement: agreement, rankedLines: rankedLines, rankScores: rankScores,
            outcomes: outcomes, batches: snapshot.rows, admissionEvents: admission?.events ?? [], memorySamples: telemetry?.samples ?? [],
            ownerShutdownComplete: owners?.hasShutDown == true, storeShutdownComplete: storeClosed, modeExited: modeExited,
            allAnswerEnginesUnloaded: answerReleased, answerStreamStarts: answerStarts, finalReservedBytes: finalReserved,
            cancellationScope: "after-real-load-before-query-not-inflight-kernel", wholeRAGAcceptanceClaimed: false)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        let data = try encoder.encode(result)
        try neDemand(data.count <= 2 * 1_048_576, "bounded-encoder-result-required")
        try data.write(to: output.appendingPathComponent("encoder-result.json"), options: .withoutOverwriting)
        if !failure.isEmpty { XCTFail(failure) }
    }

    private struct NEFailure: Error { let code: String }
    private func neDemand(_ condition: Bool, _ code: String) throws { if !condition { throw NEFailure(code: code) } }
    private func neBinding(_ directory: URL, thread: UUID) throws -> KnowledgeBinding {
        .init(id: UUID(), revision: UUID(), threadID: thread, storage: .local,
            root: KnowledgeRoot(selected: try WorkspaceRootValidator.validatedDirectory(directory)),
            bookmark: try directory.bookmarkData(options: WorkspaceBookmarkPolicy.creationOptions,
                includingResourceValuesForKeys: nil, relativeTo: nil))
    }
    private static func neExpectedTokens(_ package: URL, passages: [String], query: String) async throws -> ([NEExpectedTokens], Int) {
        let tokenizer = try await LocalTokenizerLoader().load(from: package)
        let texts = passages.map { "passage: " + $0 } + ["query: " + query, "query: " + String(repeating: "cedar ", count: 600)]
        let rows = texts.map { NEExpectedTokens(text: $0, tokens: tokenizer.encode(text: $0, addSpecialTokens: true)) }
        return (rows, rows.last!.tokens.count)
    }
    private func neVectors(_ generation: KnowledgeGeneration) throws -> [NEPassageVector] {
        try generation.chunks.map { chunk in
            guard let document = generation.documents.first(where: { $0.id == chunk.documentID }),
                  case .textLine(let line) = chunk.span.locator else { throw NEFailure(code: "exact-text-source-projection-required") }
            try KnowledgeVectorPolicy.validate(chunk.vector)
            return .init(documentPath: document.path, documentSHA256: document.sha256, line: line,
                lowerScalar: chunk.span.lowerScalar, upperScalar: chunk.span.upperScalar, text: chunk.span.text, vector: chunk.vector)
        }
    }
    private func neVerifyBatches(_ log: NEBatchLog.Snapshot, expected: [NEExpectedTokens], passages: [String], query: String,
        packageFingerprint: String, mixed: [NEPassageVector], single: [NEPassageVector], queryVector: [Float]) throws {
        try neDemand(log.failure.isEmpty && log.rows.count == 6, "exact-six-passive-native-observations-required")
        let wantedTexts = [passages.map { "passage: " + $0 }, ["passage: " + passages[0]], ["query: " + query]]
        let wantedVectors = [mixed.map(\.vector), single.map(\.vector), [queryVector]]
        var ids = Set<UUID>()
        for index in 0..<3 {
            let prepared = log.rows[index * 2], evaluated = log.rows[index * 2 + 1]
            try neDemand(prepared.phase == .prepared && evaluated.phase == .evaluated
                && prepared.operationID == evaluated.operationID && ids.insert(prepared.operationID).inserted
                && prepared.packageFingerprint == packageFingerprint && evaluated.packageFingerprint == packageFingerprint
                && prepared.query == (index == 2) && evaluated.query == prepared.query
                && prepared.prefixedTexts == wantedTexts[index] && evaluated.prefixedTexts == prepared.prefixedTexts
                && prepared.vectors == nil && evaluated.vectors == wantedVectors[index]
                && prepared.uptime <= evaluated.uptime, "actual-batch-phase-or-output-mismatch")
            let expectedIDs = try prepared.prefixedTexts.map { text in
                try XCTUnwrap(expected.first(where: { $0.text == text })?.tokens)
            }
            try neDemand(prepared.tokenRows == expectedIDs && evaluated.tokenRows == expectedIDs
                && prepared.width == expectedIDs.map(\.count).max() && prepared.width <= 512
                && prepared.paddedIDs == evaluated.paddedIDs && prepared.mask == evaluated.mask
                && prepared.positions == evaluated.positions, "actual-tokenizer-prefix-or-mask-drift")
            var padded: [Int32] = [], mask: [Float] = [], positions: [Int32] = []
            for row in expectedIDs {
                try neDemand(row.first == 101 && row.last == 102 && row.count <= 512 && row.allSatisfy { (0..<30_522).contains($0) }, "publisher-bert-special-token-or-vocab-mismatch")
                padded += row.map(Int32.init) + Array(repeating: 0, count: prepared.width - row.count)
                mask += Array(repeating: 1, count: row.count) + Array(repeating: 0, count: prepared.width - row.count)
                positions += (0..<prepared.width).map(Int32.init)
            }
            try neDemand(prepared.paddedIDs == padded && prepared.mask == mask && prepared.positions == positions,
                "actual-native-padding-mask-position-proof-failed")
        }
        try neDemand(Set(log.rows[0].tokenRows.map(\.count)).count > 1 && log.rows[0].mask.contains(0), "real-unequal-length-masked-batch-required")
    }

    private struct NEExpectedTokens: Codable { let text: String, tokens: [Int] }
    private struct NEPassageVector: Codable { let documentPath: String, documentSHA256: String; let line: Int, lowerScalar: Int, upperScalar: Int; let text: String, vector: [Float] }
    private struct NEOutcome: Codable { let label: String, outcome: String }
    private struct NEHost: Codable { let pid: Int32; let startSeconds: UInt64, startMicroseconds: UInt64; let executablePath: String }
    private struct NEResult: Codable {
        let schemaVersion: Int; let kind: String, status: String, failure: String, fixtureNonce: String, sourceSHA256: String, serviceSHA256: String
        let hostPID: Int32; let hostProcessIdentity: NEHost
        let packagePath: String, answerPackagePath: String, packageFingerprint: String, profileFingerprint: String, fixturePath: String
        let passages: [String], query: String, expectedTokenRows: [NEExpectedTokens]
        let oversizeTokenCount: Int, oversizeRejected: Bool
        let mixedVectors: [NEPassageVector], singleVectors: [NEPassageVector], queryVector: [Float]
        let maxBatchDifference: Float, batchAgreement: Float, rankedLines: [Int], rankScores: [Float]
        let outcomes: [NEOutcome], batches: [KnowledgeNativeBatchObservation], admissionEvents: [NEAdmission.Event], memorySamples: [NETelemetry.Sample]
        let ownerShutdownComplete: Bool, storeShutdownComplete: Bool, modeExited: Bool, allAnswerEnginesUnloaded: Bool
        let answerStreamStarts: [Int], finalReservedBytes: UInt64, cancellationScope: String, wholeRAGAcceptanceClaimed: Bool
    }
    private final class NEBatchLog: @unchecked Sendable {
        struct Snapshot { let rows: [KnowledgeNativeBatchObservation], failure: String }
        private let lock = NSLock()
        private var rows: [KnowledgeNativeBatchObservation] = [], failure = ""
        func append(_ row: KnowledgeNativeBatchObservation) {
            lock.lock(); defer { lock.unlock() }
            guard rows.count < 16, (1...8).contains(row.tokenRows.count), row.width <= 512,
                  row.paddedIDs.count <= 4096, row.mask.count <= 4096, row.positions.count <= 4096,
                  row.prefixedTexts.reduce(0, { $0 + $1.utf8.count }) <= 512 * 1024 else {
                failure = "passive-batch-observation-bound-exceeded"; return
            }
            rows.append(row)
        }
        func snapshot() -> Snapshot { lock.lock(); defer { lock.unlock() }; return .init(rows: rows, failure: failure) }
    }
    @MainActor private final class NEWork {
        let service: KnowledgeEncoderService, admission: NEAdmission
        private(set) var active: Task<KnowledgeEncoderService.Output, Error>?
        private(set) var label = ""
        init(service: KnowledgeEncoderService, admission: NEAdmission) { self.service = service; self.admission = admission }
        func run(_ label: String, _ request: KnowledgeEncoderService.Request, package: KnowledgeEmbeddingPackage) async throws -> KnowledgeEncoderService.Output {
            guard active == nil else { throw NEFailure(code: "overlapping-owned-encoder-work") }
            self.label = label; admission.label = label
            let task = Task { try await service.execute(request, package: package) }; active = task
            defer { active = nil }
            return try await task.value
        }
        func cancel() { active?.cancel() }
        func shutdown() async {
            if let active { active.cancel(); _ = await active.result }
            await service.cancelAndJoin()
        }
    }
    @MainActor private final class NEAdmission: KnowledgeEncoderAdmission {
        struct Event: Codable { let label: String, phase: String, leaseOwnerID: UUID, leaseID: UUID; let measuredWeightBytes: UInt64; let sampleOrdinal: Int }
        let bridge: ManagedEncoderMemoryBridge, meter: NETelemetry
        var label = "", afterLoaded: (@MainActor () -> Void)?
        private(set) var events: [Event] = []
        private(set) var failure = ""
        init(bridge: ManagedEncoderMemoryBridge, meter: NETelemetry) { self.bridge = bridge; self.meter = meter }
        // Telemetry must never obstruct release or strand a just-minted lease.
        // Its failure is retained and independently refuses acceptance later.
        private func note(_ phase: String, _ token: KnowledgeEncoderReservation, measured: UInt64 = 0) {
            do {
                guard events.count < 64, ["mixed-build", "single-build", "query", "cancel-after-load"].contains(label) else { throw NEFailure(code: "bounded-admission-events-required") }
                try meter.record(label + ":" + phase)
                events.append(.init(label: label, phase: phase, leaseOwnerID: token.ownerID, leaseID: token.leaseID,
                    measuredWeightBytes: measured, sampleOrdinal: meter.samples.count - 1))
            } catch { if failure.isEmpty { failure = String(describing: error) } }
        }
        func reserve(package: KnowledgeEmbeddingPackage, budget: KnowledgeEncoderBudget, purpose: KnowledgeEncoderPurpose) async throws -> KnowledgeEncoderReservation {
            let token = try await bridge.reserve(package: package, budget: budget, purpose: purpose)
            note("reserved", token); return token
        }
        func beginNativeLoad(_ token: KnowledgeEncoderReservation) throws { try bridge.beginNativeLoad(token); note("native-load-started", token) }
        func completeLoadAfterJoin(_ token: KnowledgeEncoderReservation, measuredWeightBytes: UInt64) throws {
            try bridge.completeLoadAfterJoin(token, measuredWeightBytes: measuredWeightBytes)
            note("native-load-joined", token, measured: measuredWeightBytes); afterLoaded?()
        }
        func beginQuery(_ token: KnowledgeEncoderReservation) throws { try bridge.beginQuery(token); note("query-admitted", token) }
        func finishQueryAfterJoin(_ token: KnowledgeEncoderReservation) throws { try bridge.finishQueryAfterJoin(token); note("query-joined", token) }
        func releaseAfterNativeJoin(_ token: KnowledgeEncoderReservation) async throws {
            note("before-release", token); try await bridge.releaseAfterNativeJoin(token); note("released", token)
        }
        func verifyComplete() throws {
            guard failure.isEmpty else { throw NEFailure(code: failure) }
            let labels = ["mixed-build", "single-build", "query", "cancel-after-load"]
            var leases = Set<UUID>(), ownerIDs = Set<UUID>()
            for label in labels {
                let rows = events.filter { $0.label == label }
                let phases = ["reserved", "native-load-started", "native-load-joined"]
                    + (label == "cancel-after-load" ? [] : ["query-admitted", "query-joined"])
                    + ["before-release", "released"]
                guard rows.map(\.phase) == phases, let first = rows.first, leases.insert(first.leaseID).inserted,
                      rows.allSatisfy({ $0.leaseID == first.leaseID && $0.leaseOwnerID == first.leaseOwnerID }),
                      rows.first(where: { $0.phase == "native-load-joined" })?.measuredWeightBytes == 133_440_000 else {
                    throw NEFailure(code: "exact-four-real-loads-three-query-joins-required")
                }
                ownerIDs.insert(first.leaseOwnerID)
                for row in rows {
                    let sample = meter.samples[row.sampleOrdinal]
                    let released = row.phase == "released", loading = ["reserved", "native-load-started"].contains(row.phase)
                    guard sample.reservedBytes == (released ? 0 : (loading ? 4_294_967_296 : 3_489_660_928)),
                          sample.auxiliaryPhase == (released ? "none" : (loading ? "loading" : "resident")),
                          sample.mayPurgeCache == released else { throw NEFailure(code: "real-ledger-phase-reservation-mismatch") }
                }
            }
            guard ownerIDs.count == 1, events.count == 26 else { throw NEFailure(code: "single-real-encoder-owner-required") }
        }
    }
    @MainActor private final class NETelemetry {
        struct Sample: Codable {
            let ordinal: Int, phase: String, uptime: Double
            let processResidentBytes: UInt64, processFootprintBytes: UInt64, systemUsedBytes: UInt64
            let mlxActiveBytes: Int, mlxCacheBytes: Int, mlxPeakBytes: Int, metalAllocatedBytes: UInt64
            let reservedBytes: UInt64, auxiliaryPhase: String, mayPurgeCache: Bool
        }
        private let device: MTLDevice, ledger: ModelRuntimeAdmissionLedger
        private(set) var samples: [Sample] = []
        init(ledger: ModelRuntimeAdmissionLedger) throws {
            guard let device = MTLCreateSystemDefaultDevice() else { throw NEFailure(code: "real-metal-device-required") }
            self.device = device; self.ledger = ledger
        }
        func record(_ phase: String) throws {
            guard samples.count < 128, phase.utf8.count <= 128, let used = SystemMemoryMetrics.usedPhysicalBytes() else { throw NEFailure(code: "bounded-real-memory-samples-required") }
            var info = task_vm_info_data_t()
            let capacity = MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size
            var count = mach_msg_type_number_t(capacity)
            let result = withUnsafeMutablePointer(to: &info) { pointer in
                pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) {
                    task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
                }
            }
            let end = MemoryLayout<task_vm_info_data_t>.offset(of: \.phys_footprint).map { $0 + MemoryLayout.size(ofValue: info.phys_footprint) }
            guard result == KERN_SUCCESS, let end, Int(count) * MemoryLayout<integer_t>.size >= end else { throw NEFailure(code: "actual-self-footprint-unavailable") }
            let memory = Memory.snapshot()
            let phaseName: String
            switch ledger.auxiliaryPhase { case .loading?: phaseName = "loading"; case .resident?: phaseName = "resident"; case .releasing?: phaseName = "releasing"; case nil: phaseName = "none" }
            samples.append(.init(ordinal: samples.count, phase: phase, uptime: ProcessInfo.processInfo.systemUptime,
                processResidentBytes: UInt64(info.resident_size), processFootprintBytes: UInt64(info.phys_footprint), systemUsedBytes: used,
                mlxActiveBytes: memory.activeMemory, mlxCacheBytes: memory.cacheMemory, mlxPeakBytes: memory.peakMemory,
                metalAllocatedBytes: UInt64(device.currentAllocatedSize), reservedBytes: ledger.reservedBytes,
                auxiliaryPhase: phaseName, mayPurgeCache: ledger.mayPurgeProcessWideCache))
        }
    }
#endif
}
