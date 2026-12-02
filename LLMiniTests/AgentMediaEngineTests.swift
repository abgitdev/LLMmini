import Foundation
import CoreImage
import MLX
import MLXLMCommon
import MLXNN
import MLXVLM
import Jinja
import XCTest
@testable import LLMini

private enum AgentMediaCaptureStop: Error {
    case beforeDecode
    case sourceChanged
}

/// Records only small fixture values. No model weights or decoding are used.
private final class AgentMediaEngineCapture: @unchecked Sendable {
    struct PreparedObservation {
        let tokens: [Int]
        let tokenShape: [Int]
        let mask: [Int]?
        let imagePixels: [Int]?
        let imagePositions: [Int]?
        let imageGrid: [Int]?
        let videoPixels: [Int]?
        let videoPositions: [Int]?
        let videoGrid: [Int]?
    }

    private let lock = NSLock()
    private var resizes: [CGSize?] = []
    private var imageRequests: [[CIImage]] = []
    private var videoCounts: [Int] = []
    private var messageContents: [[String]] = []
    private var messageRoles: [[Chat.Message.Role]] = []
    private var prepared: [PreparedObservation] = []
    private var sourceChanged = false
    private var sourceValidationCount = 0

    func changeSourceDuringPreparation() {
        lock.lock()
        defer { lock.unlock() }
        sourceChanged = true
    }

    func validateSource(refusingAt count: Int) throws {
        lock.lock()
        defer { lock.unlock() }
        sourceValidationCount += 1
        if sourceChanged && sourceValidationCount >= count {
            throw AgentMediaCaptureStop.sourceChanged
        }
    }

    func recordProcessor(_ input: UserInput) {
        lock.lock()
        defer { lock.unlock() }
        resizes.append(input.processing.resize)
        imageRequests.append(input.images.compactMap { image in
            if case .ciImage(let value) = image { return value }
            return nil
        })
        videoCounts.append(input.videos.count)
        if case .chat(let messages) = input.prompt {
            messageContents.append(messages.map(\.content))
            messageRoles.append(messages.map(\.role))
        }
    }

    func recordModel(_ input: LMInput) {
        let value = PreparedObservation(
            tokens: input.text.tokens.flattened().asArray(Int.self),
            tokenShape: input.text.tokens.shape,
            mask: input.text.mask?.flattened().asArray(Int.self),
            imagePixels: input.image?.pixels.flattened().asArray(Int.self),
            imagePositions: input.image?.positionIds?.flattened().asArray(Int.self),
            imageGrid: input.image?.frames?.flatMap { [$0.t, $0.h, $0.w] },
            videoPixels: input.video?.pixels.flattened().asArray(Int.self),
            videoPositions: input.video?.positionIds?.flattened().asArray(Int.self),
            videoGrid: input.video?.frames?.flatMap { [$0.t, $0.h, $0.w] }
        )
        lock.lock()
        defer { lock.unlock() }
        prepared.append(value)
    }

    var processorResizes: [CGSize?] {
        lock.lock()
        defer { lock.unlock() }
        return resizes
    }

    var modelInputs: [PreparedObservation] {
        lock.lock()
        defer { lock.unlock() }
        return prepared
    }

    var processorImages: [[CIImage]] {
        lock.lock()
        defer { lock.unlock() }
        return imageRequests
    }

    var processorVideoCounts: [Int] {
        lock.lock()
        defer { lock.unlock() }
        return videoCounts
    }

    var processorMessageContents: [[String]] {
        lock.lock()
        defer { lock.unlock() }
        return messageContents
    }

    var processorMessageRoles: [[Chat.Message.Role]] {
        lock.lock()
        defer { lock.unlock() }
        return messageRoles
    }
}

private struct AgentMediaEngineProcessor: UserInputProcessor {
    let capture: AgentMediaEngineCapture
    var returnsImage = true
    var returnsVideo = true
    var returnsAudio = false
    var preparationCompleted: (@Sendable () throws -> Void)?

    func prepare(input: UserInput) async throws -> LMInput {
        capture.recordProcessor(input)
        try preparationCompleted?()
        return LMInput(
            text: .init(
                tokens: MLXArray([Int32(7), 8, 9, 10]).reshaped([1, 4]),
                mask: MLXArray([Int32(1), 1, 1, 1]).reshaped([1, 4])
            ),
            image: returnsImage ? .init(
                pixels: MLXArray([Int32(11), 12]),
                positionIds: MLXArray([Int32(13), 14]),
                frames: [THW(1, 1, 2)]
            ) : nil,
            video: returnsVideo ? .init(
                pixels: MLXArray([Int32(21), 22, 23, 24]),
                positionIds: MLXArray([Int32(25), 26]),
                frames: [THW(2, 1, 2)]
            ) : nil,
            audio: returnsAudio ? .init(features: MLXArray([Float(1)])) : nil
        )
    }
}

private final class AgentMediaEngineNoDecodeModel: Module, LanguageModel {
    let capture: AgentMediaEngineCapture

    init(capture: AgentMediaEngineCapture) {
        self.capture = capture
    }

    func prepare(
        _ input: LMInput,
        cache: [KVCache],
        state: LMOutput.State?,
        windowSize: Int?
    ) throws -> PrepareResult {
        capture.recordModel(input)
        throw AgentMediaCaptureStop.beforeDecode
    }

    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray {
        XCTFail("Agent media fixtures must stop before decoding")
        return input
    }

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
}

private struct AgentMediaEngineTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// Always proposes another reasoning token: only the production budget can
/// close the thought. The real iterator still receives the prepared media.
private final class AgentMediaReasoningModel: Module, LanguageModel {
    let capture: AgentMediaEngineCapture
    init(capture: AgentMediaEngineCapture) { self.capture = capture }
    private var logits: MLXArray {
        MLXArray([Float(10)] + Array(repeating: Float(-10), count: 15)).reshaped([1, 1, 16])
    }
    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
        capture.recordModel(input)
        return .logits(.init(logits: logits))
    }
    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray { logits }
    func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
}

private struct AgentMediaReasoningTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    private let vocabulary = [0: "reason ", 1: "<think>", 2: "</think>",
        3: ReasoningBudgetPolicy.closingNote, 4: "\n\n", 10: "<think>"]
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        if text == ReasoningBudgetPolicy.closingNote { return [3] }
        if text == "\n\n" { return [4] }
        return [0]
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        tokenIds.map { vocabulary[$0] ?? "" }.joined()
    }
    func convertTokenToId(_ token: String) -> Int? {
        if token == "<think>" { return 1 }
        return vocabulary.first { $0.value == token }?.key
    }
    func convertIdToToken(_ id: Int) -> String? { vocabulary[id] }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] { [7, 8, 9, 10] }
}

final class AgentMediaEngineTests: XCTestCase {
    func testNativePipelinedBudgetExcludesForcedClosureFromThinking() async throws {
        for asynchronous in [false, true] {
            let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
            let id = recorder.begin(backend: "MLX")
            let pass = ContextInspectionPass(recorder: recorder, id: id)
            let tokenizer = AgentMediaReasoningTokenizer()
            let processor = try XCTUnwrap(ReasoningBudgetProcessor.make(budget: 2, tokenizer: tokenizer,
                renderedSuffix: "<think>", base: nil, isAgentPass: true, inspection: pass))
            let model = AgentMediaReasoningModel(capture: AgentMediaEngineCapture())
            let base = try TokenIterator(input: LMInput(tokens: MLXArray([10])), model: model,
                processor: processor, sampler: GenerateParameters(temperature: 0).sampler(),
                prefillStepSize: 16, maxTokens: 8)
            var iterator = ContextInspectionTokenIterator(base, pass: pass,
                decodeToken: { tokenizer.decode(tokenIds: [$0]) }, renderedSuffix: "<think>")
            var tokens: [Int] = []
            while let token = asynchronous ? await iterator.nextAsync() : iterator.next() { tokens.append(token) }
            iterator.finishGeneration()
            XCTAssertEqual(tokens, [0, 0, 3, 2, 4, 0, 0, 0])
            let result = try XCTUnwrap(recorder.snapshot.passes.last)
            XCTAssertEqual(result.reasoningTokens, 2)
            XCTAssertEqual(result.injectedTokens, 3)
            XCTAssertEqual(result.answerTokens, 3)
            XCTAssertEqual(result.generationTokens, 8)
            XCTAssertEqual(result.reasoningCutAtToken, 2)
        }
    }

    @MainActor
    func testVisualAgentKeepsReasoningAndMediaWithoutAnArtificialBudget() async throws {
        try await withDeterministicMemory { [self] in
            let defaults = UserDefaults.standard
            let saved = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
            defer { defaults.setVolatileDomain(saved, forName: UserDefaults.argumentDomain) }
            for budget in [2, 0] {
                var arguments = saved
                arguments[ReasoningBudgetPolicy.key] = budget
                defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
                let capture = AgentMediaEngineCapture()
                let container = ModelContainer(context: .init(configuration: .init(id: "visual-reasoning-budget"),
                    model: AgentMediaReasoningModel(capture: capture),
                    processor: AgentMediaEngineProcessor(capture: capture),
                    tokenizer: AgentMediaReasoningTokenizer()))
                let engine = LLMEngine()
                engine._installChatContainerForTesting(container)
                let stream = try await engine.fullHistoryAgentPassStream(system: "fixture",
                    messages: visualMessages(), tools: [], parameters: GenerateParameters(maxTokens: 12, temperature: 0),
                    thinkingEnabled: true)
                var answer = ""
                for try await event in stream {
                    if case .chunk(let text) = event { answer += text }
                }
                await engine.finishAgentPass(cancel: false)
                await engine.unload()
                XCTAssertFalse(answer.contains("</think>"), answer)
                XCTAssertFalse(answer.contains(ReasoningBudgetPolicy.closingNote), answer)
                XCTAssertTrue(answer.contains("reason reason reason"), answer)
                let input = try XCTUnwrap(capture.modelInputs.only)
                XCTAssertEqual(input.imagePixels, [11, 12])
                XCTAssertEqual(input.imagePositions, [13, 14])
                XCTAssertEqual(input.videoPixels, [21, 22, 23, 24])
                XCTAssertEqual(input.mask, [1, 1, 1, 1])
            }
        }
    }

    @MainActor
    func testGemmaTextComputerObservationMatchesPreflightAndGenerationToolResult() async throws {
        try await withDeterministicMemory { [self] in
            let capture = AgentMediaEngineCapture()
            let engine = makeEngine(capture: capture, image: false, video: false)
            engine._installLoadedMetadataForTesting(DiscoveredModel(name: "Fixture", inspection: .init(
                canonicalURL: URL(fileURLWithPath: "/fixture/observation-input"),
                format: .mlxSafetensors, architecture: "gemma4_unified", kind: .vlm,
                capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"),
                sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
                directEntryCount: 1, isModelPackage: true
            )), tokensPerSecond: 1)
            let call = ToolCall(function: .init(name: "get_app_state", arguments: [:]), id: "fixture-state")
            let messages: [Chat.Message] = [.user("Increment once"), .assistant("", toolCalls: [call]),
                .tool(AgentRuntime.ComputerAppJournal.succeeded, id: call.id)]
            let response = ComputerAppResponse(text: "17 text Primary counter: 8134", images: [], isError: false)
            var evidence = ComputerAppEvidenceJournal()
            evidence.record(.init(text: "1 text Primary counter: 8133", images: [], isError: false), after: "get_app_state")
            let observation = try ComputerAppObservationPrompt.mlxMessage(for: response, evidence: evidence)
            _ = try await engine.preflightTextContext(messages: [.system("fixture")] + messages,
                tools: [], thinkingEnabled: false, computerObservation: observation)
            do {
                _ = try await engine.fullHistoryAgentPassStream(system: "fixture", messages: messages,
                    tools: [], parameters: GenerateParameters(maxTokens: 1), thinkingEnabled: false,
                    computerObservation: observation)
                XCTFail("The fixture must stop before decoding")
            } catch AgentMediaCaptureStop.beforeDecode {}
            XCTAssertEqual(capture.processorMessageRoles, [
                [.system, .user, .assistant, .tool], [.system, .user, .assistant, .tool]])
            XCTAssertEqual(capture.processorMessageContents.count, 2)
            XCTAssertEqual(capture.processorMessageContents.first, capture.processorMessageContents.last)
            XCTAssertEqual(capture.processorMessageContents.first?.last, observation.content)
            XCTAssertTrue(observation.content.contains("text Primary counter: 8133"))
            XCTAssertFalse(observation.content.contains("1 text Primary counter: 8133"))
            XCTAssertTrue(observation.content.hasSuffix(response.text))
            XCTAssertEqual(messages.last?.content, AgentRuntime.ComputerAppJournal.succeeded,
                           "The source transcript must never acquire native application contents")
        }
    }

    /// A saturated rotating cache and a recurrent state cannot rewind, so the
    /// pass keeps a copy taken after its bulk prefill and restores that.
    func testRotatingAndRecurrentCachesAreCheckpointedAndRestorable() {
        let rotating: [KVCache] = [RotatingKVCache(maxSize: 1_024, keep: 4, step: 256)]
        let plain: [KVCache] = [KVCacheSimple()]
        XCTAssertTrue(MLXPromptCheckpointPolicy.wantsCheckpoint(rotating))
        XCTAssertFalse(MLXPromptCheckpointPolicy.wantsCheckpoint(plain),
                       "A trimmable attention cache still rewinds without a copy")
        XCTAssertEqual(MLXPromptCheckpointPolicy.bytes(plain), 0)
        let cached = [1, 2, 3, 4, 5]
        XCTAssertTrue(MLXPromptCheckpointPolicy.restorable(
            tokenCount: 3, cachedPrompt: cached, prompt: [1, 2, 3, 9, 9, 9]))
        XCTAssertFalse(MLXPromptCheckpointPolicy.restorable(
            tokenCount: 4, cachedPrompt: cached, prompt: [1, 2, 3, 9, 9, 9]),
            "The checkpoint must be a prefix of the new prompt")
        XCTAssertFalse(MLXPromptCheckpointPolicy.restorable(
            tokenCount: 6, cachedPrompt: cached, prompt: [1, 2, 3, 4, 5, 6]),
            "A checkpoint at the whole prompt leaves nothing to evaluate")
        XCTAssertFalse(MLXPromptCheckpointPolicy.restorable(
            tokenCount: 0, cachedPrompt: cached, prompt: [1, 2, 3]))
    }

    func testUnsupportedVisualLayoutDoesNotReuseTextPrefix() {
        let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(
            system: "same system", toolsSignature: "same tools",
            thinkingEnabled: false, reasoningStrength: .none
        )
        let tokens = [1, 2, 3, 4]
        let textPlan = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: tokens, promptTokens: tokens,
            cachedFingerprint: fingerprint, fingerprint: fingerprint
        )
        XCTAssertTrue(textPlan.reusesPrefix)
        let visualPlan = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: tokens, promptTokens: tokens,
            cachedFingerprint: fingerprint, fingerprint: fingerprint,
            visualIncompatibility: "prepared visual layout cannot be resumed safely"
        )
        XCTAssertFalse(visualPlan.reusesPrefix)
        XCTAssertEqual(visualPlan.reusedPrefixTokens, 0)
        XCTAssertEqual(visualPlan.newlyEvaluatedTokens, tokens.count)
        XCTAssertEqual(visualPlan.invalidationReason, "prepared visual layout cannot be resumed safely")
    }

    func testVisualLayoutHashesVideoFramesAndSlicesOnlyUncachedBlocks() throws {
        let geometry = MLXVisualPrompt.Geometry(start: 31, end: 32, image: 33, video: 34, merge: 1)
        let tokens = [1, 31, 33, 32, 2, 31, 34, 34, 32, 3, 31, 34, 32, 4]
        func input(_ video: Int32) -> LMInput {
            LMInput(text: .init(tokens: MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count])),
                image: .init(pixels: MLXArray([Int32(11)]).reshaped([1, 1]), frames: [THW(1, 1, 1)]),
                video: .init(pixels: MLXArray([video, 22, 23]).reshaped([3, 1]),
                             frames: [THW(2, 1, 1), THW(1, 1, 1)]))
        }
        let original = try XCTUnwrap(MLXVisualPrompt(input: input(21), tokens: tokens, geometry: geometry))
        let changed = try XCTUnwrap(MLXVisualPrompt(input: input(24), tokens: tokens, geometry: geometry))
        XCTAssertNil(changed.mismatch(with: original, through: 5))
        XCTAssertEqual(changed.mismatch(with: original, through: 9), "visual video changed at token 5")
        XCTAssertEqual(original.mismatch(with: original, through: 7), "cache boundary splits visual input at token 5")
        let last = original.slice(input(21), tokens: 9 ..< tokens.count)
        XCTAssertNil(last.image)
        XCTAssertEqual(last.video?.pixels.flattened().asArray(Int32.self), [23])
        XCTAssertEqual(last.video?.frames?.map(\.t), [1])
        XCTAssertEqual(last.text.tokens.flattened().asArray(Int32.self), tokens[9...].map(Int32.init))
    }

    @MainActor
    func testFullHistoryVisualPassPreservesPreparedTensorsAndMatchesPreflight() async throws {
        try await withDeterministicMemory { [self] in
            let capture = AgentMediaEngineCapture()
            let engine = makeEngine(capture: capture)
            engine._installQwenContinuationForTesting()
            let messages = visualMessages()
            let count = try await engine.preflightTextContext(
                messages: [.system("fixture")] + messages,
                tools: [], thinkingEnabled: false, reasoningStrength: .none
            )
            XCTAssertEqual(count, 4)
            do {
                _ = try await engine.fullHistoryAgentPassStream(
                    system: "fixture", messages: messages, tools: [],
                    parameters: GenerateParameters(maxTokens: 1),
                    thinkingEnabled: false, reasoningStrength: .none
                )
                XCTFail("The capture model must stop before decoding")
            } catch AgentMediaCaptureStop.beforeDecode {
                // The real TokenIterator reached model.prepare with the input.
            }
            XCTAssertEqual(capture.processorResizes.count, 2)
            XCTAssertTrue(capture.processorResizes.allSatisfy {
                $0 == CGSize(width: 1_024, height: 1_024)
            })
            let actual = try XCTUnwrap(capture.modelInputs.only)
            XCTAssertEqual(actual.tokens, [7, 8, 9, 10])
            XCTAssertEqual(actual.tokenShape, [1, 4])
            XCTAssertEqual(actual.mask, [1, 1, 1, 1])
            XCTAssertEqual(actual.imagePixels, [11, 12])
            XCTAssertEqual(actual.imagePositions, [13, 14])
            XCTAssertEqual(actual.imageGrid, [1, 1, 2])
            XCTAssertEqual(actual.videoPixels, [21, 22, 23, 24])
            XCTAssertEqual(actual.videoPositions, [25, 26])
            XCTAssertEqual(actual.videoGrid, [2, 1, 2])
            XCTAssertFalse(engine._sessionIsolationSnapshotForTesting.hasQwenContinuation)
        }
    }

    @MainActor
    func testComputerBudgetMatchesPreflightAndGenerationWhileKeepingExplicitMedia() async throws {
        try await withDeterministicMemory { [self] in
            let capture = AgentMediaEngineCapture()
            let engine = makeEngine(capture: capture)
            let attachment = fixtureImage(width: 1280, height: 640)
            let screenshot = fixtureImage(width: 1280, height: 960)
            let nativeText = "Screenshot coordinates: original PNG 1280 x 960."
            let observation = Chat.Message.user(nativeText, images: [.ciImage(screenshot)])
            let messages = [Chat.Message.user("Inspect my attachment and the app",
                images: [.ciImage(attachment)],
                videos: [.url(URL(fileURLWithPath: "/unread-fixture.mov"))])]

            _ = try await engine.preflightTextContext(messages: [.system("fixture")] + messages,
                tools: [], thinkingEnabled: false, computerObservation: observation)
            do {
                _ = try await engine.fullHistoryAgentPassStream(system: "fixture",
                    messages: messages, tools: [], parameters: GenerateParameters(maxTokens: 1),
                    thinkingEnabled: false, computerObservation: observation)
                XCTFail("The capture model must stop before decoding")
            } catch AgentMediaCaptureStop.beforeDecode {}

            XCTAssertEqual(capture.processorResizes.count, 2)
            XCTAssertTrue(capture.processorResizes.allSatisfy { $0 == nil })
            XCTAssertEqual(capture.processorImages.map { $0.map(\.extent.size) }, [
                [CGSize(width: 1024, height: 512), CGSize(width: 640, height: 480)],
                [CGSize(width: 1024, height: 512), CGSize(width: 640, height: 480)]
            ])
            XCTAssertEqual(capture.processorVideoCounts, [1, 1])
            XCTAssertEqual(capture.processorMessageContents.map { $0.last }, [nativeText, nativeText])
            XCTAssertTrue(capture.processorMessageContents.allSatisfy { $0.count == 3 })
            XCTAssertEqual(attachment.extent.size, CGSize(width: 1280, height: 640))
            XCTAssertEqual(screenshot.extent.size, CGSize(width: 1280, height: 960))
            XCTAssertEqual(try XCTUnwrap(capture.modelInputs.only).videoPixels, [21, 22, 23, 24])
        }
    }

    @MainActor
    func testNativeComputerBudgetAvoidsUpscalingAndQwenKeepsPreparedResolution() async throws {
        // Exercise the pinned processor's actual smart_resize / patchify with
        // fixture pixels, without a model or token generation. A nil shared
        // resize must not quietly restore the former 1024px image budget.
        let configuration = try JSONDecoder().decode(Qwen3VLProcessorConfiguration.self, from: Data("""
            {"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
             "size":{"shortest_edge":3136,"longest_edge":12845056},
             "patch_size":16,"merge_size":2,"temporal_patch_size":2,
             "image_processor_type":"Qwen3VLImageProcessor"}
            """.utf8))
        let processor = Qwen3VLProcessor(configuration, tokenizer: AgentMediaEngineTokenizer())
        for (source, expected) in [
            (CGSize(width: 1280, height: 960), CGSize(width: 640, height: 480)),
            (CGSize(width: 320, height: 160), CGSize(width: 320, height: 160))
        ] {
            let capture = AgentMediaEngineCapture()
            let engine = makeEngine(capture: capture, video: false)
            let screenshot = fixtureImage(width: source.width, height: source.height)
            _ = try await engine.preflightTextContext(messages: [.system("fixture"), .user("Inspect")],
                tools: [], thinkingEnabled: false,
                computerObservation: .user("native", images: [.ciImage(screenshot)]))
            let request = try XCTUnwrap(capture.processorImages.only)
            XCTAssertEqual(try XCTUnwrap(request.only).extent.size, expected)
            XCTAssertEqual(capture.processorResizes.count, 1)
            XCTAssertTrue(capture.processorResizes.allSatisfy { $0 == nil })
            let (_, grid) = try processor.preprocess(images: request,
                processing: .init(resize: nil))
            XCTAssertEqual(grid.w * configuration.patchSize, Int(expected.width))
            XCTAssertEqual(grid.h * configuration.patchSize, Int(expected.height))
            XCTAssertEqual(screenshot.extent.size, source)
        }
    }

    @MainActor
    func testLaunchWindowKeeps640By1004ThroughActualQwenProcessor() async throws {
        let configuration = try JSONDecoder().decode(Qwen3VLProcessorConfiguration.self, from: Data("""
            {"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
             "size":{"shortest_edge":65536,"longest_edge":16777216},
             "patch_size":16,"merge_size":2,"temporal_patch_size":2,
             "image_processor_type":"Qwen2VLImageProcessorFast"}
            """.utf8))
        let processor = Qwen3VLProcessor(configuration, tokenizer: AgentMediaEngineTokenizer())
        let capture = AgentMediaEngineCapture()
        let engine = makeEngine(capture: capture, video: false)
        let screenshot = fixtureImage(width: 640, height: 1004)
        let observation = Chat.Message.user("[Screenshot of the window launch_app opened for Calculator: 320×502.]\n" + AppWindowImageObservation.reviewInstruction,
            images: [.ciImage(screenshot)])
        _ = try await engine.preflightTextContext(messages: [.system("fixture"), .user("Inspect")],
            tools: [], thinkingEnabled: false, computerObservation: observation)
        do {
            _ = try await engine.fullHistoryAgentPassStream(system: "fixture", messages: [.user("Inspect")],
                tools: [], parameters: GenerateParameters(maxTokens: 1), thinkingEnabled: false,
                computerObservation: observation)
            XCTFail("The capture model must stop before decoding")
        } catch AgentMediaCaptureStop.beforeDecode {}
        XCTAssertEqual(capture.processorImages.count, 2)
        XCTAssertTrue(capture.processorResizes.allSatisfy { $0 == nil })
        for request in capture.processorImages {
            XCTAssertEqual(request.map(\.extent.size), [CGSize(width: 640, height: 1004)])
            let (_, grid) = try processor.preprocess(images: request, processing: .init(resize: nil))
            XCTAssertEqual(grid.w * configuration.patchSize, 640)
            XCTAssertEqual(grid.h * configuration.patchSize, 992)
            XCTAssertEqual(grid.t * grid.h * grid.w / (configuration.mergeSize * configuration.mergeSize), 620)
        }
        // Before this change the shared 640px edge became 408×640, then
        // Qwen smart_resize rounded it to 416×640 (260 merged image tokens).
        let old = MediaProcessing.apply(screenshot, processing: .init(resize: CGSize(width: 640, height: 640)))
        let (_, oldGrid) = try processor.preprocess(images: [old], processing: .init(resize: nil))
        XCTAssertEqual(oldGrid.w * configuration.patchSize, 416)
        XCTAssertEqual(oldGrid.h * configuration.patchSize, 640)
        XCTAssertEqual(oldGrid.t * oldGrid.h * oldGrid.w / 4, 260)
        let geometry = MLXQwenMediaGeometry(patchSize: 16, mergeSize: 2, temporalPatchSize: 2,
            minimumPixels: 65536, maximumPixels: 16777216, attentionHeads: 16)
        let patches = try geometry.imagePatches(for: CGSize(width: 640, height: 1004), processing: .init(resize: nil))
        XCTAssertEqual(patches, 2480)
        XCTAssertLessThan(patches, try geometry.maximumSafePatches(policy: .standard, maximumMetalBufferBytes: nil))
    }

    @MainActor
    func testMissingNativeComputerImagePreparationFailsBeforeModel() async throws {
        try await withDeterministicMemory { [self] in
            let capture = AgentMediaEngineCapture()
            let engine = makeEngine(capture: capture, image: false, video: false)
            do {
                _ = try await engine.fullHistoryAgentPassStream(system: "fixture",
                    messages: [.user("Inspect")], tools: [], parameters: GenerateParameters(maxTokens: 1),
                    thinkingEnabled: false, computerObservation: .user("native",
                        images: [.ciImage(fixtureImage(width: 320, height: 160))]))
                XCTFail("The native screenshot was silently ignored")
            } catch {
                XCTAssertEqual((error as NSError).domain, "LLMEngine.AgentMedia")
                XCTAssertEqual((error as NSError).code, 3)
            }
            XCTAssertEqual(capture.processorResizes.count, 1)
            XCTAssertTrue(capture.modelInputs.isEmpty)
        }
    }

    @MainActor
    func testMissingImageOrVideoPreparationFailsBeforeModel() async throws {
        try await withDeterministicMemory { [self] in
            for (image, video) in [(false, false), (false, true), (true, false)] {
                let capture = AgentMediaEngineCapture()
                let engine = makeEngine(capture: capture, image: image, video: video)
                do {
                    _ = try await engine.fullHistoryAgentPassStream(
                        system: "fixture", messages: visualMessages(), tools: [],
                        parameters: GenerateParameters(maxTokens: 1), thinkingEnabled: false
                    )
                    XCTFail("A missing visual input was silently accepted")
                } catch {
                    XCTAssertEqual((error as NSError).domain, "LLMEngine.AgentMedia")
                    XCTAssertEqual((error as NSError).code, 3)
                }
                XCTAssertTrue(capture.modelInputs.isEmpty)
            }
        }
    }

    @MainActor
    func testSourceChangedDuringPreparationFailsBeforeModelPrefill() async throws {
        try await withDeterministicMemory { [self] in
            // Exercise the checks after processor preparation and after crossing
            // into ModelContainer; neither may allow the capture model to run.
            for refusalCheck in [1, 2] {
                let capture = AgentMediaEngineCapture()
                let engine = makeEngine(capture: capture, preparationCompleted: {
                    capture.changeSourceDuringPreparation()
                })
                do {
                    _ = try await engine.fullHistoryAgentPassStream(
                        system: "fixture", messages: visualMessages(), tools: [],
                        parameters: GenerateParameters(maxTokens: 1),
                        thinkingEnabled: false,
                        validateInput: {
                            try capture.validateSource(refusingAt: refusalCheck)
                        }
                    )
                    XCTFail("A replaced source reached model prefill")
                } catch AgentMediaCaptureStop.sourceChanged {
                    // Expected refusal after the processor simulated a mutation.
                }
                XCTAssertEqual(capture.processorResizes.count, 1)
                XCTAssertTrue(capture.modelInputs.isEmpty)
            }
        }
    }

    @MainActor
    func testAudioAttachmentFailsBeforeProcessor() async throws {
        try await withDeterministicMemory { [self] in
            let capture = AgentMediaEngineCapture()
            let engine = makeEngine(capture: capture)
            do {
                _ = try await engine.fullHistoryAgentPassStream(
                    system: "fixture",
                    messages: [.user("audio", audios: [.url(URL(fileURLWithPath: "/unread-fixture.wav"))])],
                    tools: [], parameters: GenerateParameters(maxTokens: 1), thinkingEnabled: false
                )
                XCTFail("Audio was silently ignored")
            } catch {
                XCTAssertEqual((error as NSError).domain, "LLMEngine.AgentMedia")
                XCTAssertEqual((error as NSError).code, 1)
            }
            XCTAssertTrue(capture.processorResizes.isEmpty)
            XCTAssertTrue(capture.modelInputs.isEmpty)
        }
    }

    @MainActor
    func testUnexpectedPreparedAudioFailsBeforeModel() async throws {
        try await withDeterministicMemory { [self] in
            let capture = AgentMediaEngineCapture()
            let engine = makeEngine(capture: capture, image: false, video: false, audio: true)
            do {
                _ = try await engine.fullHistoryAgentPassStream(
                    system: "fixture", messages: [.user("text")], tools: [],
                    parameters: GenerateParameters(maxTokens: 1), thinkingEnabled: false
                )
                XCTFail("Prepared audio was silently discarded")
            } catch {
                XCTAssertEqual((error as NSError).domain, "LLMEngine.AgentMedia")
                XCTAssertEqual((error as NSError).code, 2)
            }
            XCTAssertTrue(capture.modelInputs.isEmpty)
        }
    }

    @MainActor
    private func makeEngine(
        capture: AgentMediaEngineCapture,
        image: Bool = true,
        video: Bool = true,
        audio: Bool = false,
        preparationCompleted: (@Sendable () throws -> Void)? = nil
    ) -> LLMEngine {
        let container = MLXLMCommon.ModelContainer(context: .init(
            configuration: .init(id: "agent-media-capture"),
            model: AgentMediaEngineNoDecodeModel(capture: capture),
            processor: AgentMediaEngineProcessor(
                capture: capture, returnsImage: image, returnsVideo: video,
                returnsAudio: audio, preparationCompleted: preparationCompleted
            ),
            tokenizer: AgentMediaEngineTokenizer()
        ))
        let engine = LLMEngine()
        engine._installChatContainerForTesting(container)
        return engine
    }

    private func visualMessages() -> [Chat.Message] {
        // The capture processor never opens these URLs; this test exercises
        // the prepared-input handoff, independent of the media decoder tests.
        [.user("Inspect both attachments",
               images: [.url(URL(fileURLWithPath: "/unread-fixture.png"))],
               videos: [.url(URL(fileURLWithPath: "/unread-fixture.mov"))])]
    }

    private func fixtureImage(width: CGFloat, height: CGFloat) -> CIImage {
        CIImage(color: CIColor(red: 0.25, green: 0.5, blue: 0.75))
            .cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
    }
}

final class MLXGemmaComputerObservationTests: XCTestCase {
    private func transcript(name: String = "get_app_state", resultID: String = "state-1",
                            result: String = AgentRuntime.ComputerAppJournal.succeeded) -> [Chat.Message] {
        let call = ToolCall(function: .init(name: name, arguments: [:]), id: "state-1")
        return [.system("fixture"), .user("Verify the counter"),
                .assistant("", toolCalls: [call]), .tool(result, id: resultID)]
    }

    func testOnlyMatchedSuccessfulNativeComputerResultReceivesEphemeralObservation() throws {
        let observation = Chat.Message.user("Historical value 10.\n17 text Current value 11")
        let original = transcript()
        for architecture in ["gemma4", "gemma4_unified", "gemma4_text"] {
            let projected = try XCTUnwrap(MLXGemmaComputerObservationPolicy.integrating(
                observation, into: original, architecture: architecture))
            XCTAssertEqual(projected.count, original.count)
            XCTAssertEqual(projected.map(\.role), original.map(\.role))
            XCTAssertEqual(projected.last?.content, observation.content)
            let raw = DefaultMessageGenerator().generate(message: try XCTUnwrap(projected.last))
            XCTAssertEqual(raw["tool_call_id"] as? String, "state-1")
        }
        XCTAssertEqual(original.last?.content, AgentRuntime.ComputerAppJournal.succeeded)
        XCTAssertFalse(original.contains { $0.content.contains("Current value") })
        XCTAssertNotNil(MLXGemmaComputerObservationPolicy.integrating(observation,
            into: transcript(result: ComputerAppDiagnostic.applicationTerminated.message), architecture: "gemma4"))
    }

    func testRepeatedComputerReceiptsKeepExactStatusThroughModelRenderAndBindLatestOnly() throws {
        let latestCall = ToolCall(function: .init(name: "get_app_state", arguments: [:]), id: "state-2")
        let observation = Chat.Message.user("Historical value 10. Current value 11.")
        for receipt in [AgentRuntime.ComputerAppJournal.succeeded,
                        ComputerAppDiagnostic.applicationTerminated.message] {
            let source = transcript(result: receipt) + [.assistant("", toolCalls: [latestCall]),
                .tool(receipt, id: latestCall.id)]
            let rendered = MLXFullHistoryTranscriptPolicy.modelMessages(from: source,
                aggregateToolResultBytes: 16_384, singleToolResultBytes: 4_096, preservingPrefix: true)
            XCTAssertEqual(rendered.filter { $0.role == .tool }.map(\.content), [receipt, receipt])
            let projected = try XCTUnwrap(MLXGemmaComputerObservationPolicy.integrating(
                observation, into: rendered, architecture: "gemma4_unified"))
            XCTAssertEqual(projected.filter { $0.role == .tool }.map(\.content), [receipt, observation.content])
            XCTAssertEqual(source.filter { $0.role == .tool }.map(\.content), [receipt, receipt])
            XCTAssertEqual(DefaultMessageGenerator().generate(message: try XCTUnwrap(projected.last))["tool_call_id"] as? String,
                           "state-2")
        }
        let ordinaryCall = ToolCall(function: .init(name: "read_file", arguments: [:]), id: "file-2")
        let ordinary = transcript(name: "read_file", result: "Repeated file text")
            + [.assistant("", toolCalls: [ordinaryCall]), .tool("Repeated file text", id: ordinaryCall.id)]
        let rendered = MLXFullHistoryTranscriptPolicy.modelMessages(from: ordinary,
            aggregateToolResultBytes: 16_384, singleToolResultBytes: 4_096, preservingPrefix: true)
        XCTAssertEqual(rendered.filter { $0.role == .tool }.map(\.content),
                       ["Repeated file text", "Repeated file text"])
    }

    func testUnknownMismatchedFailedAndInterveningToolHistoriesStayUnchanged() {
        let observation = Chat.Message.user("Current application contents")
        for architecture in [nil, "qwen3_5", "my-gemma4-model", "gemma4_unknown"] as [String?] {
            XCTAssertNil(MLXGemmaComputerObservationPolicy.integrating(
                observation, into: transcript(), architecture: architecture))
        }
        let laterSkill = ToolCall(function: .init(name: "read_skill", arguments: [:]), id: "skill-1")
        let invalidHistories = [
            transcript(resultID: "different-call"), transcript(name: "read_skill"),
            transcript(result: AgentRuntime.ComputerAppJournal.failed),
            transcript(result: AgentRuntime.ComputerAppJournal.unknown),
            transcript() + [.user("Correction")],
            transcript() + [.assistant("", toolCalls: [laterSkill]), .tool("Skill text", id: laterSkill.id)],
            transcript() + [.tool(AgentRuntime.ComputerAppJournal.succeeded, id: "state-1")]
        ]
        for messages in invalidHistories {
            XCTAssertNil(MLXGemmaComputerObservationPolicy.integrating(
                observation, into: messages, architecture: "gemma4_unified"))
        }
    }

    func testVisualComputerObservationKeepsItsExistingMediaPath() {
        let image = CIImage(color: CIColor(red: 0, green: 0, blue: 0))
            .cropped(to: CGRect(x: 0, y: 0, width: 1, height: 1))
        XCTAssertNil(MLXGemmaComputerObservationPolicy.integrating(
            .user("Screenshot", images: [.ciImage(image)]), into: transcript(), architecture: "gemma4"))
    }

    func testGemmaTemplateBoundaryContinuesMatchedToolInsteadOfOpeningNestedUserTurn() throws {
        // Reproduce the installed template's relevant branch: an empty
        // assistant call with a response keeps its model turn open.
        let template = """
        {%- set ns = namespace(response=false) -%}
        {%- for message in messages -%}
          {%- if message['role'] != 'tool' -%}
            {%- set ns.response = false -%}
            {{- '<|turn>' + ('model' if message['role'] == 'assistant' else message['role']) + '\n' -}}
            {%- if message.get('tool_calls') -%}
              {{- '<|tool_call>call:get_app_state{}<tool_call|>' -}}
              {%- set following = messages[loop.index0 + 1] -%}
              {%- if following['role'] == 'tool' -%}
                {{- '<|tool_response>response:get_app_state{value:' -}}
                {%- for part in following['content'] -%}{{- part['text'] -}}{%- endfor -%}
                {{- '}<tool_response|>' -}}
                {%- set ns.response = true -%}
              {%- endif -%}
            {%- else -%}
              {%- if message['content'] is string -%}{{- message['content'] -}}
              {%- else -%}{%- for part in message['content'] -%}{{- part['text'] -}}{%- endfor -%}{%- endif -%}
            {%- endif -%}
            {%- if not ns.response -%}{{- '<turn|>\n' -}}{%- endif -%}
          {%- endif -%}
        {%- endfor -%}
        {%- if not ns.response -%}{{- '<|turn>model\n<|channel>thought\n<channel|>' -}}{%- endif -%}
        """
        func render(_ messages: [Chat.Message]) throws -> String {
            let raw = Gemma4MessageGenerator().generate(messages: messages)
            return try Jinja.Template(template).render(["messages": Jinja.Value(any: raw)])
        }
        let observation = Chat.Message.user("Original value 10. Current value 11.")
        let original = transcript()
        XCTAssertTrue(try render(original + [observation]).contains("<tool_response|><|turn>user"))
        let projected = try XCTUnwrap(MLXGemmaComputerObservationPolicy.integrating(
            observation, into: original, architecture: "gemma4_unified"))
        let rendered = try render(projected)
        XCTAssertFalse(rendered.contains("<tool_response|><|turn>user"))
        XCTAssertTrue(rendered.hasSuffix("Original value 10. Current value 11.}<tool_response|>"))
        XCTAssertEqual(rendered.components(separatedBy: "<|turn>model").count - 1, 1)
    }
}

private extension Array {
    var only: Element? { count == 1 ? first : nil }
}

private final class PhysicalVisualLogits: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [[Float]] = []
    func append(_ logits: [Float]) { lock.withLock { samples.append(logits) } }
    var rows: [[Float]] { lock.withLock { samples } }
}

extension AgentMediaEngineTests {
    @MainActor
    func testPhysicalThreePassImagePrefill() async throws {
        guard let path = ProcessInfo.processInfo.environment["LLMINI_N17_MODEL"] else {
            throw XCTSkip("Set LLMINI_N17_MODEL to a read-only internal copy of TURBO oQ4e")
        }
        let package = URL(fileURLWithPath: path)
        let engine = LLMEngine()
        addTeardownBlock { @MainActor in
            await engine.finishAgentPass(cancel: true)
            await engine.unload()
        }
        let inspection = try await engine._preflightPackageForTesting(at: package)
        let loaded = await engine.load(DiscoveredModel(inspection: inspection), from: package, memoryConfirmation: { _ in .loadAnyway })
        XCTAssertTrue(loaded, engine.errorMessage ?? "Could not load TURBO")
        guard loaded else { return }

        let screenshot = CIImage(color: CIColor(red: 0.12, green: 0.15, blue: 0.2))
            .cropped(to: CGRect(x: 0, y: 0, width: 1024, height: 768))
        let window = CIImage(color: CIColor(red: 0.35, green: 0.62, blue: 0.85))
            .cropped(to: CGRect(x: 120, y: 220, width: 680, height: 420))
        let header = CIImage(color: CIColor(red: 0.88, green: 0.92, blue: 0.96))
            .cropped(to: CGRect(x: 120, y: 580, width: 680, height: 60))
        let fixture = header.composited(over: window).composited(over: screenshot)
        let system = "You are diagnosing a desktop application. " + (1...130).map {
            "Support entry \($0): read the supplied report, preserve user data, and verify observations before suggesting a cause."
        }.joined(separator: "\n")
        var messages: [Chat.Message] = [.user("Describe the supplied screenshot in one sentence.", images: [.ciImage(fixture)])]
        @MainActor func evaluate(_ input: [Chat.Message]) async throws -> (answer: String, logits: [[Float]], metrics: QwenPassMetrics) {
            let tape = PhysicalVisualLogits()
            let answer = try await MLXPromptCheckpointPolicy.$logitsObserverForTesting.withValue({ tape.append($0) }) {
                let stream = try await engine.fullHistoryAgentPassStream(system: system, messages: input, tools: [],
                    parameters: GenerateParameters(maxTokens: 8, temperature: 0, prefillStepSize: 512), thinkingEnabled: false)
                var answer = ""
                for try await event in stream {
                    if case .chunk(let text) = event { answer += text }
                }
                await engine.finishAgentPass(cancel: false)
                return answer
            }
            return (answer, tape.rows, try XCTUnwrap(engine.lastQwenPassMetrics))
        }

        var comparisons: [(messages: [Chat.Message], answer: String, logits: [[Float]])] = []
        for pass in 1...3 {
            let result = try await evaluate(messages)
            let metrics = result.metrics
            let prefill = try XCTUnwrap(engine.completedPromptCost?.prefillSeconds)
            print("N17_PHYSICAL pass=\(pass) prefill=\(prefill) prompt=\(metrics.logicalPromptTokens) reused=\(metrics.reusedPrefixTokens) evaluated=\(metrics.newlyEvaluatedTokens) reason=\(metrics.invalidationReason ?? "warm")")
            if pass > 1 {
                XCTAssertGreaterThan(metrics.reusedPrefixTokens, 0, metrics.line)
                comparisons.append((messages, result.answer, result.logits))
            } else { XCTAssertEqual(metrics.reusedPrefixTokens, 0) }
            messages.append(.assistant(result.answer))
            messages.append(.user("Follow-up \(pass): give one additional observation about the same screenshot."))
        }

        for (index, warm) in comparisons.enumerated() {
            // Fresh state with the same loaded weights keeps this control within one model's RAM.
            engine.invalidateAllSessions()
            let cold = try await evaluate(warm.messages)
            XCTAssertEqual(cold.metrics.reusedPrefixTokens, 0, "The reference must prefill from an empty cache")
            XCTAssertEqual(cold.metrics.newlyEvaluatedTokens, cold.metrics.logicalPromptTokens)
            XCTAssertEqual(warm.answer, cold.answer)
            XCTAssertFalse(warm.logits.isEmpty)
            XCTAssertEqual(warm.logits.count, cold.logits.count)
            var drift: Float = 0
            for (a, b) in zip(warm.logits, cold.logits) {
                XCTAssertEqual(a.count, b.count)
                // This greedy run uses the argmax of these rows.
                XCTAssertEqual(a.indices.max(by: { a[$0] < a[$1] }), b.indices.max(by: { b[$0] < b[$1] }))
                for (left, right) in zip(a, b) {
                    guard left.isFinite && right.isFinite else {
                        XCTAssertEqual(left, right)
                        continue
                    }
                    drift = max(drift, abs(left - right))
                }
            }
            // Allow at most one BF16 step at a logit magnitude of 16–32.
            XCTAssertLessThanOrEqual(drift, 0.125)
            print("N17_PHYSICAL_PARITY pass=\(index + 2) greedyRows=\(warm.logits.count) maxAbsDrift=\(drift)")
        }
    }
}
