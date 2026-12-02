import CoreImage
import CoreMedia
import Foundation
import MLX
import MLXLMCommon
import MLXVLM
import MLXNN
import XCTest
@testable import LLMini

final class MLXAgentCacheReuseTests: XCTestCase {
    private let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(
        system: "system", toolsSignature: "tools", thinkingEnabled: false, reasoningStrength: .medium)

    private func append(_ count: Int, to cache: KVCache) {
        let values = MLXArray.zeros([1, 1, count, 1])
        let result = cache.update(keys: values, values: values)
        eval(result.0, result.1)
    }

    func testRotatingCacheRewindCapabilityChangesAfterItsWindowFills() {
        let cache = RotatingKVCache(maxSize: 4, keep: 0)
        XCTAssertTrue(cache.isTrimmable)
        append(4, to: cache)
        append(1, to: cache)
        XCTAssertFalse(cache.isTrimmable)
        XCTAssertEqual(cache.offset, 5)
        let before = cache.metaState
        // This was accepted when canRewind was captured from the empty cache.
        // Rewinding four tokens here would subtract four from ring index one.
        let candidate = QwenStructuredContinuationPolicy.Plan(
            reusedPrefixTokens: 1, newlyEvaluatedTokens: 8, invalidationReason: nil)
        let safe = MLXAgentCacheReusePolicy.validated(candidate, cache: [cache], promptTokenCount: 9)
        XCTAssertFalse(safe.reusesPrefix)
        XCTAssertEqual(safe.newlyEvaluatedTokens, 9)
        XCTAssertEqual(safe.invalidationReason, MLXAgentCacheReusePolicy.unavailableRewindReason)
        XCTAssertEqual(cache.metaState, before, "Planning must not trim or mutate the rejected cache")
        let replacement = RotatingKVCache(maxSize: 4, keep: 0)
        append(9, to: replacement)
        XCTAssertEqual(replacement.offset, 9)
    }

    func testRotatedCacheCannotUseTheRecurrentGenerationTailException() {
        let cache = RotatingKVCache(maxSize: 4, keep: 0)
        append(4, to: cache)
        append(1, to: cache)
        let candidate = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: [1, 2, 3, 4], promptTokens: [1, 2, 3, 8, 9],
            cachedFingerprint: fingerprint, fingerprint: fingerprint, cacheCanRewind: cache.isTrimmable)
        XCTAssertTrue(candidate.reusesPrefix, "The generic policy permits a short recurrent generation tail")
        let safe = MLXAgentCacheReusePolicy.validated(candidate, cache: [cache], promptTokenCount: 5)
        XCTAssertFalse(safe.reusesPrefix, "Rotating attention must independently reject every unavailable rewind")
    }

    func testUnsaturatedRotatingCacheUsesAnExactSnapshotInsteadOfOrdinaryRewind() throws {
        let rotating = RotatingKVCache(maxSize: 16, keep: 0)
        append(4, to: rotating)
        let checkpoint = try MLXPromptCheckpoint(cache: [rotating], tokenCount: 4, state: nil)
        append(2, to: rotating)
        XCTAssertTrue(rotating.isTrimmable, "Exercise the SDK's optimistic unsaturated capability")
        XCTAssertTrue(MLXAgentCacheReusePolicy.requiresCheckpoint([rotating]))
        let candidate = QwenStructuredContinuationPolicy.Plan(
            reusedPrefixTokens: 4, newlyEvaluatedTokens: 3, invalidationReason: nil)
        XCTAssertFalse(MLXAgentCacheReusePolicy.validated(candidate, cache: [rotating], promptTokenCount: 7).reusesPrefix)
        XCTAssertThrowsError(try MLXAgentCacheReusePolicy.alignAttention([rotating], to: 4))
        XCTAssertEqual(rotating.offset, 6)
        let restored = try XCTUnwrap(checkpoint.restoredCache(from: [rotating]).first)
        append(3, to: restored)
        let cold = RotatingKVCache(maxSize: 16, keep: 0)
        append(4, to: cold); append(3, to: cold)
        XCTAssertEqual(restored.metaState, cold.metaState)
        XCTAssertEqual(restored.state.map { $0.flattened().asArray(Float.self) },
                       cold.state.map { $0.flattened().asArray(Float.self) })

        let plain = KVCacheSimple(); append(6, to: plain)
        XCTAssertEqual(MLXAgentCacheReusePolicy.validated(candidate, cache: [plain], promptTokenCount: 7), candidate)
        try MLXAgentCacheReusePolicy.alignAttention([plain], to: 4)
        XCTAssertEqual(plain.offset, 4)
    }

    func testChunkedCacheFrontTrimCannotAuthorizeOrdinaryRewindOrAnIncompleteSnapshot() throws {
        let cache = ChunkedKVCache(chunkSize: 4)
        cache.step = 4
        append(8, to: cache); cache.maybeTrimFront()
        XCTAssertTrue(cache.isTrimmable)
        XCTAssertEqual(cache.offset, 8)
        XCTAssertTrue(MLXPromptCheckpointPolicy.needsCheckpoint([cache]))
        XCTAssertTrue(MLXAgentCacheReusePolicy.requiresCheckpoint([cache]))
        let candidate = QwenStructuredContinuationPolicy.Plan(
            reusedPrefixTokens: 6, newlyEvaluatedTokens: 3, invalidationReason: nil)
        XCTAssertFalse(MLXAgentCacheReusePolicy.validated(candidate, cache: [cache], promptTokenCount: 9).reusesPrefix)
        XCTAssertThrowsError(try MLXAgentCacheReusePolicy.alignAttention([cache], to: 6))
        XCTAssertEqual(cache.offset, 8)
        // The pinned SDK already reapplies metadata, but that metadata omits
        // global offset. Its copy therefore cannot represent this boundary.
        let copy = cache.copy()
        XCTAssertEqual(copy.metaState, cache.metaState)
        XCTAssertNotEqual(copy.offset, cache.offset)
        XCTAssertThrowsError(try MLXPromptCheckpoint(cache: [cache], tokenCount: 8, state: nil))
        XCTAssertEqual(cache.offset, 8)
    }

    func testCompositeRotatingAndRecurrentCachesRejectLiveRewind() {
        let attention = KVCacheSimple()
        append(5, to: attention)
        let rotating = RotatingKVCache(maxSize: 4, keep: 0)
        append(4, to: rotating)
        append(1, to: rotating)
        let candidate = QwenStructuredContinuationPolicy.Plan(
            reusedPrefixTokens: 3, newlyEvaluatedTokens: 2, invalidationReason: nil)
        XCTAssertFalse(MLXAgentCacheReusePolicy.validated(candidate,
            cache: [attention, CacheList(rotating)], promptTokenCount: 5).reusesPrefix)
        let recurrent = MLXAgentCacheReusePolicy.validated(candidate,
            cache: [attention, MambaCache()], promptTokenCount: 5)
        XCTAssertFalse(recurrent.reusesPrefix)
        XCTAssertEqual(recurrent.invalidationReason, MLXAgentCacheReusePolicy.recurrentCheckpointReason)
        let appendOnly = QwenStructuredContinuationPolicy.Plan(
            reusedPrefixTokens: 5, newlyEvaluatedTokens: 2, invalidationReason: nil)
        XCTAssertFalse(MLXAgentCacheReusePolicy.validated(appendOnly,
            cache: [rotating], promptTokenCount: 7).reusesPrefix,
            "Rotating state always restores its exact checkpoint, even at the same logical offset")
    }

    func testCompositeOnlyLayersCannotReuseTheContainersZeroOffset() {
        let attention = KVCacheSimple()
        append(5, to: attention)
        let composite = CacheList(MambaCache(), attention)
        XCTAssertEqual(composite.offset, 0)
        XCTAssertEqual(attention.offset, 5)
        let before = composite.metaState
        // Falcon-H1/Baichuan expose arrays of CacheList, with no leading flat
        // attention layer from which the current trim path can obtain an offset.
        for retained in [3, 5] {
            let candidate = QwenStructuredContinuationPolicy.Plan(
                reusedPrefixTokens: retained, newlyEvaluatedTokens: 2, invalidationReason: nil)
            let result = MLXAgentCacheReusePolicy.validated(candidate,
                cache: [composite], promptTokenCount: retained + 2)
            XCTAssertFalse(result.reusesPrefix)
            XCTAssertEqual(result.newlyEvaluatedTokens, retained + 2)
            XCTAssertEqual(result.invalidationReason, MLXAgentCacheReusePolicy.compositeOffsetReason)
            XCTAssertEqual(composite.metaState, before, "Refusal must not mutate nested cache state")
            XCTAssertEqual(attention.offset, 5)
        }
        let cold = QwenStructuredContinuationPolicy.Plan(
            reusedPrefixTokens: 0, newlyEvaluatedTokens: 7, invalidationReason: "tools changed")
        XCTAssertEqual(MLXAgentCacheReusePolicy.validated(cold, cache: [composite], promptTokenCount: 7), cold)
    }

    func testAttentionLayersTrimTheirOwnGeneratedTails() throws {
        let first = KVCacheSimple(), second = KVCacheSimple()
        append(8, to: first)
        append(11, to: second)
        let candidate = QwenStructuredContinuationPolicy.Plan(
            reusedPrefixTokens: 5, newlyEvaluatedTokens: 3, invalidationReason: nil)
        XCTAssertEqual(MLXAgentCacheReusePolicy.validated(candidate,
            cache: [first, second], promptTokenCount: 8), candidate)
        try MLXAgentCacheReusePolicy.alignAttention([first, second], to: 5)
        XCTAssertEqual(first.offset, 5)
        XCTAssertEqual(second.offset, 5)
    }

    func testIncompleteAttentionPrefixStartsColdWithoutTrimmingAnyLayer() {
        let first = KVCacheSimple(), second = KVCacheSimple()
        append(8, to: first)
        append(3, to: second)
        let candidate = QwenStructuredContinuationPolicy.Plan(
            reusedPrefixTokens: 5, newlyEvaluatedTokens: 3, invalidationReason: nil)
        let result = MLXAgentCacheReusePolicy.validated(candidate,
            cache: [first, second], promptTokenCount: 8)
        XCTAssertFalse(result.reusesPrefix)
        XCTAssertEqual(result.invalidationReason, MLXAgentCacheReusePolicy.incompletePrefixReason)
        XCTAssertEqual(first.offset, 8)
        XCTAssertEqual(second.offset, 3)
        XCTAssertThrowsError(try MLXAgentCacheReusePolicy.alignAttention([first, second], to: 5))
        XCTAssertEqual(first.offset, 8)
    }

    func testCheckpointChecksEveryAttentionOffsetIncludingNestedLayers() {
        let first = KVCacheSimple(), second = KVCacheSimple()
        append(5, to: first)
        append(5, to: second)
        let caches: [KVCache] = [MambaCache(), first, CacheList(MambaCache(), second)]
        XCTAssertTrue(MLXAgentCacheReusePolicy.checkpointIsAligned(caches, to: 5))
        append(1, to: second)
        XCTAssertFalse(MLXAgentCacheReusePolicy.checkpointIsAligned(caches, to: 5))
        XCTAssertEqual(first.offset, 5)
        XCTAssertEqual(second.offset, 6)
    }
}

private struct HybridFixtureState: Equatable, Sendable {
    let recurrent: Int
    let consumed: Int
    let recurrentOffset: Int
    let attentionOffset: Int
    let attentionTokens: [Int]
}

private struct HybridFixtureStep: Sendable {
    let tokens: [Int]
    let before: HybridFixtureState
    let after: HybridFixtureState
    let receivedModelState: HybridFixtureModelState?
    let returnedModelState: HybridFixtureModelState?
}

private struct HybridFixtureModelState: Equatable, Sendable {
    let recurrent: Int?
    let consumed: Int?
}

private final class HybridFixtureTape: @unchecked Sendable {
    private let lock = NSLock()
    let recordsAttentionTokens: Bool
    init(recordsAttentionTokens: Bool = true) { self.recordsAttentionTokens = recordsAttentionTokens }
    private var steps: [HybridFixtureStep] = []
    private var observer: (@Sendable (HybridFixtureStep) -> Void)?

    func observe(_ observer: (@Sendable (HybridFixtureStep) -> Void)?) {
        lock.withLock { self.observer = observer }
    }

    func append(_ step: HybridFixtureStep) {
        let observer = lock.withLock { steps.append(step); return self.observer }
        observer?(step)
    }

    func snapshot() -> [HybridFixtureStep] {
        lock.lock()
        defer { lock.unlock() }
        return steps
    }
}

private final class HybridFixtureInterrupt: @unchecked Sendable {
    private let lock = NSLock()
    private var cancel: (@Sendable () -> Void)?
    private var step: HybridFixtureStep?
    func bind(_ cancel: @escaping @Sendable () -> Void) { lock.withLock { self.cancel = cancel } }
    func trigger(_ step: HybridFixtureStep, capture: AgentPassCapture) -> Bool {
        let cancel = lock.withLock { () -> (@Sendable () -> Void)? in
            guard self.step == nil else { return nil }
            self.step = step; return self.cancel
        }
        guard let cancel else { return false }
        capture.request()
        cancel(); return true
    }
    var triggered: HybridFixtureStep? { lock.withLock { step } }
}

/// A small recurrent computation whose next token depends on every earlier
/// token. The attention cache stores those same token values independently.
private final class HybridFixtureModel: Module, LanguageModel, MLXVisualPromptSupporting, @unchecked Sendable {
    let tape: HybridFixtureTape
    let carriesModelState: Bool
    let defersShortPrefill: Bool
    let usesChunkedAttention: Bool
    var visualPromptGeometry: MLXVisualPrompt.Geometry? { Self.visualGeometry }
    static let visualGeometry = MLXVisualPrompt.Geometry(start: 170, end: 171, image: 172, video: 173, merge: 2)
    static let recurrentKey = LMOutput.Key<Int>("hybrid.fixture.recurrent")
    static let consumedKey = LMOutput.Key<Int>("hybrid.fixture.consumed")

    init(tape: HybridFixtureTape, carriesModelState: Bool = false, defersShortPrefill: Bool = false,
         usesChunkedAttention: Bool = false) {
        self.tape = tape
        self.carriesModelState = carriesModelState
        self.defersShortPrefill = defersShortPrefill
        self.usesChunkedAttention = usesChunkedAttention
    }

    static func accumulated(_ tokens: [Int]) -> Int {
        tokens.reduce(0) { ($0 * 31 + $1) % 4_093 }
    }

    static func nextToken(recurrent: Int, consumed: Int) -> Int {
        64 + (recurrent + consumed * 7) % 64
    }

    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        if usesChunkedAttention {
            let attention = ChunkedKVCache(chunkSize: 4)
            attention.step = 4
            return [MambaCache(), attention]
        }
        return [MambaCache(), KVCacheSimple()]
    }

    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
        if defersShortPrefill, input.text.tokens.size <= (windowSize ?? 512) { return .tokens(input.text) }
        guard input.image != nil || input.video != nil else {
            return .logits(consume(input.text.tokens, cache: cache, state: state))
        }
        // Fold every prepared patch into the recurrent and attention inputs.
        // Each group of merge² patches corresponds to one placeholder token.
        var values = input.text.tokens.flattened().asArray(Int32.self)
        let mergeArea = Self.visualGeometry.merge * Self.visualGeometry.merge
        for (pad, pixels) in [(Self.visualGeometry.image, input.image?.pixels), (Self.visualGeometry.video, input.video?.pixels)] {
            let rows = pixels?.flattened().asArray(Int32.self) ?? []
            var row = 0
            for index in values.indices where values[index] == Int32(pad) {
                guard row + mergeArea <= rows.count else { throw CocoaError(.fileReadCorruptFile) }
                values[index] = rows[row ..< row + mergeArea].reduce(0, +) / Int32(mergeArea)
                row += mergeArea
            }
            XCTAssertEqual(row, rows.count)
        }
        return .logits(consume(MLXArray(values), cache: cache, state: state))
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        consume(input.tokens, cache: cache ?? [], state: state)
    }

    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray {
        consume(input, cache: cache ?? [], state: nil).logits
    }

    private func snapshot(_ recurrent: MambaCache, _ attention: KVCacheSimple) -> HybridFixtureState {
        HybridFixtureState(
            recurrent: recurrent[0]?.item(Int.self) ?? 0,
            consumed: recurrent[1]?.item(Int.self) ?? 0,
            recurrentOffset: recurrent.offset,
            attentionOffset: attention.offset,
            attentionTokens: tape.recordsAttentionTokens ? (attention.state.first?.flattened().asArray(Int32.self).map(Int.init) ?? []) : []
        )
    }

    private func consume(_ input: MLXArray, cache: [KVCache], state: LMOutput.State?) -> LMOutput {
        guard cache.count == 2, let recurrent = cache[0] as? MambaCache,
              let attention = cache[1] as? KVCacheSimple else {
            preconditionFailure("The hybrid fixture requires its declared two cache layers")
        }
        let tokens = input.flattened().asArray(Int32.self).map(Int.init)
        let before = snapshot(recurrent, attention)
        var value = before.recurrent
        for token in tokens { value = (value * 31 + token) % 4_093 }
        recurrent[0] = MLXArray(Int32(value))
        recurrent[1] = MLXArray(Int32(before.consumed + tokens.count))
        let entries = MLXArray(tokens.map(Int32.init)).reshaped([1, 1, tokens.count, 1])
        let updated = attention.update(keys: entries, values: entries)
        eval(updated.0, updated.1, recurrent[0]!, recurrent[1]!)
        (attention as? ChunkedKVCache)?.maybeTrimFront()
        let after = snapshot(recurrent, attention)
        let received = state.map { HybridFixtureModelState(recurrent: $0[Self.recurrentKey], consumed: $0[Self.consumedKey]) }
        var carried: LMOutput.State?
        var returned: HybridFixtureModelState?
        var next = Self.nextToken(recurrent: value, consumed: after.consumed)
        if carriesModelState {
            var stateValue = received?.recurrent ?? 0
            for token in tokens { stateValue = (stateValue * 31 + token) % 4_093 }
            let stateCount = (received?.consumed ?? 0) + tokens.count
            var outputState = LMOutput.State()
            outputState[Self.recurrentKey] = stateValue
            outputState[Self.consumedKey] = stateCount
            carried = outputState
            returned = .init(recurrent: stateValue, consumed: stateCount)
            next = Self.nextToken(recurrent: stateValue, consumed: stateCount)
        }
        tape.append(.init(tokens: tokens, before: before, after: after,
            receivedModelState: received, returnedModelState: returned))
        var logits = Array(repeating: Float(-10), count: 128)
        logits[next] = 10
        return LMOutput(logits: MLXArray(logits).reshaped([1, 1, logits.count]), state: carried)
    }
}

private struct HybridFixtureProcessor: UserInputProcessor {
    var includesReasoningContext = false
    var generationSuffix: [Int] = []
    func prepare(input: UserInput) async throws -> LMInput {
        guard case .chat(let messages) = input.prompt,
              let content = messages.last?.content else {
            throw NSError(domain: "HybridFixture", code: 1)
        }
        var tokens = content.split(separator: ",").compactMap { Int($0) }
        guard !tokens.isEmpty else { throw NSError(domain: "HybridFixture", code: 2) }
        if includesReasoningContext {
            // Deterministic template input with the complete system and every
            // runtime keyword; any budget accidentally added here changes KV.
            let system = messages.filter { $0.role == .system }.map(\.content).joined()
            let context = input.additionalContext ?? [:]
            let controls = context.keys.filter { $0 != "add_generation_prompt" }.sorted().map { "\($0)=\(context[$0]!)" }.joined(separator: "|")
            tokens = (system + controls).utf8.map { Int($0) % 64 } + tokens
        }
        if input.additionalContext?["add_generation_prompt"] as? Bool != false { tokens += generationSuffix }
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

private struct HybridVisualFixtureProcessor: UserInputProcessor {
    var honorsResize = false

    func prepare(input: UserInput) async throws -> LMInput {
        guard case .chat(let messages) = input.prompt else { throw CocoaError(.fileReadCorruptFile) }
        let geometry = HybridFixtureModel.visualGeometry
        let mergeArea = geometry.merge * geometry.merge
        let renderer = CIContext(options: [.useSoftwareRenderer: true])
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)
        var tokens = [1, 2, 3, 4]
        var imagePixels: [Int32] = [], videoPixels: [Int32] = []
        var imageGrids: [THW] = [], videoGrids: [THW] = []
        func red(_ image: CIImage) -> Int32 {
            var rgba = [UInt8](repeating: 0, count: 4)
            renderer.render(image, toBitmap: &rgba, rowBytes: 4,
                bounds: CGRect(origin: image.extent.origin, size: CGSize(width: 1, height: 1)),
                format: .RGBA8, colorSpace: colorSpace)
            return Int32(rgba[0])
        }
        func appendBlock(_ pad: Int, grid: THW) {
            tokens.append(geometry.start)
            tokens += Array(repeating: pad, count: grid.product / mergeArea)
            tokens.append(geometry.end)
        }

        for message in messages where message.role != .system {
            tokens += message.content.utf8.map { Int($0) % 64 }
            for media in message.images {
                let source = try media.asCIImage()
                let image = honorsResize ? MediaProcessing.apply(source, processing: input.processing) : source
                let width = honorsResize ? max(2, Int(image.extent.width) / 256 * 2) : 4
                let grid = THW(1, 4, width)
                imageGrids.append(grid)
                imagePixels += Array(repeating: red(image), count: grid.product)
                appendBlock(geometry.image, grid: grid)
            }
            for media in message.videos {
                guard case .frames(let frames) = media, !frames.isEmpty else { throw CocoaError(.fileReadCorruptFile) }
                let grid = THW(frames.count, 4, 4)
                videoGrids.append(grid)
                for frame in frames { videoPixels += Array(repeating: red(frame.frame), count: 16) }
                appendBlock(geometry.video, grid: grid)
            }
            tokens.append(5)
        }
        if input.additionalContext?["add_generation_prompt"] as? Bool != false { tokens += [6, 7, 8] }
        let ids = MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count])
        let image: LMInput.ProcessedImage? = imagePixels.isEmpty ? nil
            : .init(pixels: MLXArray(imagePixels).reshaped([imagePixels.count, 1]), frames: imageGrids)
        let video: LMInput.ProcessedVideo? = videoPixels.isEmpty ? nil
            : .init(pixels: MLXArray(videoPixels).reshaped([videoPixels.count, 1]), frames: videoGrids)
        return LMInput(text: .init(tokens: ids, mask: ones(like: ids)), image: image, video: video)
    }
}

private struct HybridFixtureTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.unicodeScalars.map { Int($0.value) - 0xE000 }
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(String.UnicodeScalarView(tokenIds.map { UnicodeScalar(0xE000 + $0)! }))
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { decode(tokenIds: [id], skipSpecialTokens: false) }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] { [] }
}

final class MLXHybridContinuationStateTests: XCTestCase {
    private func visualImage(_ red: CGFloat, width: CGFloat = 64, height: CGFloat = 64) -> UserInput.Image {
        .ciImage(CIImage(color: CIColor(red: red, green: 0, blue: 0))
            .cropped(to: CGRect(x: 0, y: 0, width: width, height: height)))
    }

    @MainActor
    private func visualFixture(honorsResize: Bool = false) -> (LLMEngine, HybridFixtureTape) {
        let tape = HybridFixtureTape()
        let engine = LLMEngine()
        engine._installChatContainerForTesting(ModelContainer(context: .init(
            configuration: .init(id: "hybrid-visual-fixture"),
            model: HybridFixtureModel(tape: tape, carriesModelState: true),
            processor: HybridVisualFixtureProcessor(honorsResize: honorsResize), tokenizer: HybridFixtureTokenizer())))
        return (engine, tape)
    }

    @MainActor
    private func visualPass(_ engine: LLMEngine, tape: HybridFixtureTape, messages: [Chat.Message],
                            observation: Chat.Message? = nil) async throws -> Pass {
        let start = tape.snapshot().count
        let stream = try await engine.fullHistoryAgentPassStream(system: "hybrid visual fixture",
            messages: messages, tools: [], parameters: .init(maxTokens: 3, temperature: 0, prefillStepSize: 64),
            thinkingEnabled: false, reasoningStrength: .none, computerObservation: observation)
        var text = ""
        for try await event in stream { if case .chunk(let chunk) = event { text += chunk } }
        await engine.finishAgentPass(cancel: false)
        return Pass(tokens: HybridFixtureTokenizer().encode(text: text, addSpecialTokens: false),
                    metrics: try XCTUnwrap(engine.lastQwenPassMetrics), steps: Array(tape.snapshot().dropFirst(start)))
    }

    @MainActor
    private func assertVisualParity(_ warm: Pass, messages: [Chat.Message],
        observation: Chat.Message? = nil, honorsResize: Bool = false,
        file: StaticString = #filePath, line: UInt = #line) async throws {
        let (engine, tape) = visualFixture(honorsResize: honorsResize)
        let cold = try await visualPass(engine, tape: tape, messages: messages, observation: observation)
        await engine.unload()
        XCTAssertEqual(warm.tokens, cold.tokens, file: file, line: line)
        XCTAssertEqual(warm.steps.last?.after, cold.steps.last?.after, file: file, line: line)
    }

    @MainActor
    func testVisualHybridReusesStablePrefixAndOnlyEvaluatesNewObservationPixels() async throws {
        try await withDeterministicMemory { [self] in
            let (engine, tape) = visualFixture()
            self.addTeardownBlock { @MainActor in await engine.unload() }
            var messages: [Chat.Message] = [.user("Inspect", images: [visualImage(1)])]
            let first = try await visualPass(engine, tape: tape, messages: messages)
            let checkpoint = try XCTUnwrap(engine.completedPromptCost?.checkpointTokens)
            XCTAssertLessThan(checkpoint, 64, "Even a prompt shorter than one text window retains the entire image")
            XCTAssertTrue(first.steps.flatMap(\.tokens).contains(255))
            XCTAssertEqual(first.metrics.reusedPrefixTokens, 0)

            for index in 1...3 {
                messages += [.assistant("Result \(index)"), .user("Continue \(index)")]
                let observation: Chat.Message? = index == 2
                    ? .user("[Screenshot of the window launch_app opened for Calculator: 64×64.]",
                            images: [visualImage(0)]) : nil
                let warm = try await visualPass(engine, tape: tape, messages: messages, observation: observation)
                try await assertVisualParity(warm, messages: messages, observation: observation)
                XCTAssertEqual(warm.metrics.reusedPrefixTokens, checkpoint)
                XCTAssertEqual(warm.metrics.sessionID, first.metrics.sessionID)
                XCTAssertEqual(warm.steps.first?.before.consumed, checkpoint)
                XCTAssertEqual(warm.steps.first?.receivedModelState?.consumed, checkpoint)
                XCTAssertFalse(warm.steps.flatMap(\.tokens).contains(255), "The initial vision tensor is omitted from the warm suffix")
                if observation != nil { XCTAssertTrue(warm.steps.flatMap(\.tokens).contains(0)) }
            }
            let unchanged = try XCTUnwrap(engine.lastQwenPassMetrics)
            messages[0].images = [visualImage(0)]
            let changed = try await visualPass(engine, tape: tape, messages: messages)
            XCTAssertEqual(changed.metrics.logicalPromptTokens, unchanged.logicalPromptTokens)
            XCTAssertEqual(changed.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(changed.metrics.newlyEvaluatedTokens, changed.metrics.logicalPromptTokens)
            XCTAssertTrue(changed.metrics.invalidationReason?.hasPrefix("visual image changed at token ") == true)
            XCTAssertTrue(changed.steps.flatMap(\.tokens).contains(0))
        }
    }

    @MainActor
    func testVisualCheckpointAdvancesThenRejectsChangedSecondImageAndRemovedMedia() async throws {
        try await withDeterministicMemory { [self] in
            let (engine, tape) = visualFixture()
            self.addTeardownBlock { @MainActor in await engine.unload() }
            var messages: [Chat.Message] = [.user("Inspect", images: [visualImage(1)])]
            _ = try await visualPass(engine, tape: tape, messages: messages)
            let initial = try XCTUnwrap(engine.completedPromptCost?.checkpointTokens)

            messages.append(.user(String(repeating: "Follow-up text. ", count: 10)))
            let advanced = try await visualPass(engine, tape: tape, messages: messages)
            XCTAssertEqual(advanced.metrics.reusedPrefixTokens, initial)
            let advancedCheckpoint = try XCTUnwrap(engine.completedPromptCost?.checkpointTokens)
            XCTAssertGreaterThan(advancedCheckpoint, initial)
            XCTAssertEqual(advanced.steps.first?.receivedModelState?.consumed, initial)
            try await assertVisualParity(advanced, messages: messages)

            messages.append(.user("Inspect another image", images: [visualImage(0)]))
            let secondImage = try await visualPass(engine, tape: tape, messages: messages)
            XCTAssertEqual(secondImage.metrics.reusedPrefixTokens, advancedCheckpoint)
            XCTAssertGreaterThan(try XCTUnwrap(engine.completedPromptCost?.checkpointTokens), advancedCheckpoint)
            XCTAssertTrue(secondImage.steps.flatMap(\.tokens).contains(0))
            XCTAssertFalse(secondImage.steps.flatMap(\.tokens).contains(255))
            try await assertVisualParity(secondImage, messages: messages)

            messages[2].images = [visualImage(1)]
            let replacement = try await visualPass(engine, tape: tape, messages: messages)
            XCTAssertEqual(replacement.metrics.logicalPromptTokens, secondImage.metrics.logicalPromptTokens)
            XCTAssertEqual(replacement.metrics.reusedPrefixTokens, 0)
            XCTAssertTrue(replacement.metrics.invalidationReason?.hasPrefix("visual image changed at token ") == true)
            try await assertVisualParity(replacement, messages: messages)

            messages[0].images = []
            messages[2].images = []
            let removed = try await visualPass(engine, tape: tape, messages: messages)
            XCTAssertEqual(removed.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(removed.metrics.invalidationReason, "visual input was removed")
            try await assertVisualParity(removed, messages: messages)
        }
    }

    @MainActor
    func testVisualVideoFrameChangeInvalidatesSamePlaceholderPrefix() async throws {
        try await withDeterministicMemory { [self] in
            func video(_ lastRed: CGFloat) throws -> UserInput.Video {
                let frames = try [visualImage(1), visualImage(lastRed)].enumerated().map { index, image in
                    UserInput.VideoFrame(frame: try image.asCIImage(), timeStamp: CMTime(value: Int64(index), timescale: 2))
                }
                return .frames(frames)
            }
            let (engine, tape) = visualFixture()
            self.addTeardownBlock { @MainActor in await engine.unload() }
            var messages: [Chat.Message] = [.user("Inspect the motion", videos: [try video(0)])]
            _ = try await visualPass(engine, tape: tape, messages: messages)
            let checkpoint = try XCTUnwrap(engine.completedPromptCost?.checkpointTokens)
            messages.append(.user("Continue"))
            let warm = try await visualPass(engine, tape: tape, messages: messages)
            XCTAssertEqual(warm.metrics.reusedPrefixTokens, checkpoint)
            XCTAssertFalse(warm.steps.flatMap(\.tokens).contains(255))
            try await assertVisualParity(warm, messages: messages)

            messages[0].videos = [try video(1)]
            let changed = try await visualPass(engine, tape: tape, messages: messages)
            XCTAssertEqual(changed.metrics.logicalPromptTokens, warm.metrics.logicalPromptTokens)
            XCTAssertEqual(changed.metrics.reusedPrefixTokens, 0)
            XCTAssertTrue(changed.metrics.invalidationReason?.hasPrefix("visual video changed at token ") == true)
            try await assertVisualParity(changed, messages: messages)
        }
    }

    @MainActor
    func testComputerObservationUsesSameSmallAttachmentProjectionForCheckpoint() async throws {
        try await withDeterministicMemory { [self] in
            let (engine, tape) = visualFixture(honorsResize: true)
            self.addTeardownBlock { @MainActor in await engine.unload() }
            var messages: [Chat.Message] = [.user("Inspect the attachment", images: [visualImage(1, width: 800, height: 600)])]
            let observation = Chat.Message.user("Computer screenshot", images: [visualImage(0)])
            _ = try await visualPass(engine, tape: tape, messages: messages, observation: observation)
            let checkpoint = try XCTUnwrap(engine.completedPromptCost?.checkpointTokens)
            messages.append(.user("Continue"))
            let warm = try await visualPass(engine, tape: tape, messages: messages, observation: observation)
            XCTAssertEqual(warm.metrics.reusedPrefixTokens, checkpoint)
            XCTAssertTrue(warm.steps.flatMap(\.tokens).contains(0))
            XCTAssertFalse(warm.steps.flatMap(\.tokens).contains(255))
            try await assertVisualParity(warm, messages: messages, observation: observation, honorsResize: true)
        }
    }

    @MainActor
    func testTextCheckpointSurvivesAddingAndDroppingEphemeralComputerObservation() async throws {
        try await withDeterministicMemory { [self] in
            let (engine, tape) = visualFixture()
            self.addTeardownBlock { @MainActor in await engine.unload() }
            var messages: [Chat.Message] = [.user(String(repeating: "Background text. ", count: 10))]
            let initial = try await visualPass(engine, tape: tape, messages: messages)
            let checkpoint = try XCTUnwrap(engine.completedPromptCost?.checkpointTokens)
            messages.append(.user("Continue"))
            let observation = Chat.Message.user("Computer screenshot", images: [visualImage(1)])
            let visual = try await visualPass(engine, tape: tape, messages: messages, observation: observation)
            XCTAssertEqual(visual.metrics.reusedPrefixTokens, checkpoint)
            XCTAssertTrue(visual.steps.flatMap(\.tokens).contains(255))
            try await assertVisualParity(visual, messages: messages, observation: observation)
            messages.append(.user("Continue from text"))
            let text = try await visualPass(engine, tape: tape, messages: messages)
            XCTAssertEqual(text.metrics.sessionID, initial.metrics.sessionID)
            XCTAssertGreaterThanOrEqual(text.metrics.reusedPrefixTokens, checkpoint)
            XCTAssertFalse(text.steps.flatMap(\.tokens).contains(255))
            try await assertVisualParity(text, messages: messages)
        }
    }

    @MainActor
    func testCancelledVisualPrefillKeepsEarlierCheckpointAndReplaysUncommittedImage() async throws {
        try await withDeterministicMemory { [self] in
            let (engine, tape) = visualFixture()
            self.addTeardownBlock { @MainActor in await engine.unload() }
            let first: [Chat.Message] = [.user("Inspect", images: [visualImage(1)])]
            _ = try await visualPass(engine, tape: tape, messages: first)
            let checkpoint = try XCTUnwrap(engine.completedPromptCost?.checkpointTokens)
            let messages = first + [.user("Another image", images: [visualImage(0)])]
            let capture = AgentPassCapture(), interrupt = HybridFixtureInterrupt()
            tape.observe { step in
                guard step.before.consumed == checkpoint, step.tokens.contains(0),
                      interrupt.trigger(step, capture: capture) else { return }
                withUnsafeCurrentTask { $0?.cancel() }
            }
            let task = Task { @MainActor in
                try await AgentPassScope.$current.withValue(capture) {
                    try await visualPass(engine, tape: tape, messages: messages)
                }
            }
            interrupt.bind { task.cancel() }
            do {
                _ = try await task.value
                XCTFail("Visual prefill continued after its evaluated segment was interrupted")
            } catch is CancellationError { }
            tape.observe(nil)
            XCTAssertNotNil(interrupt.triggered)
            await engine.finishAgentPass(cancel: true)
            let resumed = try await visualPass(engine, tape: tape, messages: messages)
            XCTAssertEqual(resumed.metrics.reusedPrefixTokens, checkpoint)
            XCTAssertTrue(resumed.steps.flatMap(\.tokens).contains(0))
            try await assertVisualParity(resumed, messages: messages)
        }
    }

    @MainActor
    func testVisualCheckpointCannotReplaceTextDiskSnapshotAtFinishOrSubagentStart() async throws {
        try await withDeterministicMemory { [self] in
            for startsSubagent in [false, true] {
                let directory = TestFixtureDirectory.root.appendingPathComponent("visual-disk-\(UUID())")
                let store = AgentPromptCacheStore(rootURL: directory)
                defer { try? FileManager.default.removeItem(at: directory) }
                try await AgentPromptCacheStore.$storeForTesting.withValue(store) {
                    let identity = AgentPromptCacheIdentity(chatID: UUID(), taskID: UUID(), modelPath: "/fixture",
                        modelFingerprint: "fixture-model", templateSHA256: "fixture-template", settings: ["effectiveKVBits": "off"])
                    let (engine, tape) = visualFixture()
                    self.addTeardownBlock { @MainActor in await engine.unload() }
                    let text = Chat.Message.user(String(repeating: "Text prefix. ", count: 12))
                    @MainActor func openTask() {
                        let box = QwenContinuationBox(sessionID: UUID(), cache: [], promptTokens: [],
                            fingerprint: .init(system: "fixture", toolsSignature: "", thinkingEnabled: false, reasoningStrength: .none))
                        engine._installAgentPromptCacheForTesting(box, identity: identity)
                    }

                    openTask()
                    _ = try await visualPass(engine, tape: tape, messages: [text])
                    await engine.finishAgentPromptCache(chatID: identity.chatID, taskID: identity.taskID, resumable: true)
                    let files = try FileManager.default.subpathsOfDirectory(atPath: directory.path)
                    let snapshot = directory.appendingPathComponent(try XCTUnwrap(files.first { $0.hasSuffix(".safetensors") }))
                    let original = try Data(contentsOf: snapshot)

                    openTask()
                    _ = try await visualPass(engine, tape: tape, messages: [text])
                    _ = try await visualPass(engine, tape: tape, messages: [text, .user("Image", images: [visualImage(1)])])
                    XCTAssertNotNil(engine.completedPromptCost?.checkpointTokens)
                    if startsSubagent {
                        _ = try await engine.withPreservedSubagentContinuation { () }
                    } else {
                        await engine.finishAgentPromptCache(chatID: identity.chatID, taskID: identity.taskID, resumable: true)
                    }
                    XCTAssertEqual(try Data(contentsOf: snapshot), original)
                }
            }
        }
    }

    @MainActor
    func testChangingOnlyReasoningLimitReusesNativeHybridPrefixOnNextPass() async throws {
        try await withDeterministicMemory { [self] in
            let defaults = UserDefaults.standard
            let previous = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
            defer { defaults.setVolatileDomain(previous, forName: UserDefaults.argumentDomain) }
            let tape = HybridFixtureTape()
            let engine = LLMEngine()
            engine._installChatContainerForTesting(ModelContainer(context: .init(configuration: .init(id: "reasoning-limit-cache"),
                model: HybridFixtureModel(tape: tape, carriesModelState: true),
                processor: HybridFixtureProcessor(includesReasoningContext: true), tokenizer: HybridFixtureTokenizer())))
            engine._installLoadedMetadataForTesting(DiscoveredModel(name: "Qwen reasoning fixture", inspection: .init(
                canonicalURL: URL(fileURLWithPath: "/fixture/reasoning-limit-cache"),
                format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
                capabilities: .init(thinkingControl: .declared, reasoningEffortControl: .declared,
                    reasoningStrengths: ReasoningStrength.allCases), weightLayout: .single("model.safetensors"),
                sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true
            )), tokensPerSecond: 1)
            engine.beginContextInspection(runID: UUID(), threadID: UUID())
            do {
                @MainActor func pass(_ prompt: [Int], limit: Int, level: ReasoningStrength = .medium) async throws -> [Int] {
                    var arguments = previous; arguments[ReasoningBudgetPolicy.limitKey] = limit
                    defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
                    let stream = try await engine.fullHistoryAgentPassStream(system: "Stable workspace and memory instructions.",
                        messages: [.user(prompt.map(String.init).joined(separator: ","))], tools: [],
                        parameters: .init(maxTokens: 3, temperature: 0, prefillStepSize: 4),
                        thinkingEnabled: true, reasoningStrength: level)
                    var text = ""
                    for try await event in stream { if case .chunk(let chunk) = event { text += chunk } }
                    await engine.finishAgentPass(cancel: false)
                    XCTAssertEqual(engine.lastAgentPassReasoning?.budget, limit)
                    return HybridFixtureTokenizer().encode(text: text, addSpecialTokens: false)
                }
                let prompt = Array(repeating: Array(1...24), count: 40).flatMap { $0 }
                let first = try await pass(prompt, limit: 1536)
                let session = try XCTUnwrap(engine.liveAgentContinuationSessionID)
                XCTAssertEqual(engine.lastQwenPassMetrics?.reusedPrefixTokens, 0)
                let followUp = prompt + first + [30, 31]
                _ = try await pass(followUp, limit: 256)
                let metrics = try XCTUnwrap(engine.lastQwenPassMetrics)
                XCTAssertGreaterThan(metrics.reusedPrefixTokens, 0)
                XCTAssertLessThan(metrics.newlyEvaluatedTokens, metrics.logicalPromptTokens)
                XCTAssertNil(metrics.invalidationReason)
                XCTAssertEqual(engine.liveAgentContinuationSessionID, session)
                XCTAssertGreaterThan(engine.contextInspection?.snapshot.passes.last?.reusedTokens ?? 0, 0,
                    "Read from cache must use the actual next-pass receipt")
                _ = try await pass(followUp, limit: 256, level: .high)
                XCTAssertEqual(engine.lastQwenPassMetrics?.reusedPrefixTokens, 0)
                XCTAssertEqual(engine.lastQwenPassMetrics?.invalidationReason, "reasoning strength changed")
                await engine.unload()
            } catch { await engine.finishAgentPass(cancel: true); await engine.unload(); throw error }
        }
    }

    private struct Pass {
        let tokens: [Int]
        let metrics: QwenPassMetrics
        let steps: [HybridFixtureStep]
    }

    @MainActor
    private func fixture(carriesModelState: Bool = false, usesChunkedAttention: Bool = false) -> (LLMEngine, HybridFixtureTape) {
        let tape = HybridFixtureTape()
        let container = ModelContainer(context: .init(configuration: .init(id: "hybrid-state-fixture"),
            model: HybridFixtureModel(tape: tape, carriesModelState: carriesModelState,
                usesChunkedAttention: usesChunkedAttention), processor: HybridFixtureProcessor(),
            tokenizer: HybridFixtureTokenizer()))
        let engine = LLMEngine()
        engine._installChatContainerForTesting(container)
        return (engine, tape)
    }

    @MainActor
    private func stream(_ prompt: [Int], engine: LLMEngine, maximum: Int = 3)
        async throws -> AsyncThrowingStream<Generation, Error> {
        try await engine.fullHistoryAgentPassStream(system: "hybrid state fixture",
            messages: [.user(prompt.map(String.init).joined(separator: ","))], tools: [],
            parameters: GenerateParameters(maxTokens: maximum, temperature: 0, prefillStepSize: 4),
            thinkingEnabled: false, reasoningStrength: .none)
    }

    @MainActor
    private func pass(_ prompt: [Int], engine: LLMEngine, tape: HybridFixtureTape) async throws -> Pass {
        let start = tape.snapshot().count
        var text = ""
        do {
            for try await event in try await stream(prompt, engine: engine) {
                if case .chunk(let chunk) = event { text += chunk }
            }
            await engine.finishAgentPass(cancel: false)
        } catch {
            await engine.finishAgentPass(cancel: true)
            throw error
        }
        return Pass(tokens: HybridFixtureTokenizer().encode(text: text, addSpecialTokens: false),
            metrics: try XCTUnwrap(engine.lastQwenPassMetrics),
            steps: Array(tape.snapshot().dropFirst(start)))
    }

    @MainActor
    private func cold(_ prompt: [Int], carriesModelState: Bool = false, usesChunkedAttention: Bool = false) async throws -> Pass {
        let (engine, tape) = fixture(carriesModelState: carriesModelState, usesChunkedAttention: usesChunkedAttention)
        do {
            let result = try await pass(prompt, engine: engine, tape: tape)
            await engine.unload()
            return result
        } catch {
            await engine.unload()
            throw error
        }
    }

    private func assertExact(_ result: Pass, prompt: [Int], file: StaticString = #filePath, line: UInt = #line) throws {
        var expected = [Int]()
        for _ in 0..<3 {
            let history = prompt + expected
            expected.append(HybridFixtureModel.nextToken(
                recurrent: HybridFixtureModel.accumulated(history), consumed: history.count))
        }
        XCTAssertEqual(result.tokens, expected, result.metrics.line, file: file, line: line)
        let first = try XCTUnwrap(result.steps.first, file: file, line: line)
        let prefix = Array(prompt.prefix(result.metrics.reusedPrefixTokens))
        XCTAssertEqual(first.before.recurrent, HybridFixtureModel.accumulated(prefix),
            "Recurrent state must represent precisely the retained prompt", file: file, line: line)
        XCTAssertEqual(first.before.consumed, prefix.count, file: file, line: line)
        XCTAssertEqual(first.before.recurrentOffset, 0, "Mamba remains the first offset-zero layer", file: file, line: line)
        XCTAssertEqual(first.before.attentionOffset, prefix.count, file: file, line: line)
        XCTAssertEqual(first.before.attentionTokens, prefix, file: file, line: line)
        let final = try XCTUnwrap(result.steps.last, file: file, line: line).after
        let evaluated = prompt + expected
        XCTAssertEqual(final.recurrent, HybridFixtureModel.accumulated(evaluated), file: file, line: line)
        XCTAssertEqual(final.consumed, evaluated.count, file: file, line: line)
        XCTAssertEqual(final.attentionOffset, evaluated.count, file: file, line: line)
        XCTAssertEqual(final.attentionTokens, evaluated, file: file, line: line)
    }

    @MainActor
    private func compare(_ prompts: [[Int]], expectsReuse: Bool) async throws {
        let (engine, tape) = fixture()
        do {
            for (index, prompt) in prompts.enumerated() {
                let warm = try await pass(prompt, engine: engine, tape: tape)
                let fresh = try await cold(prompt)
                try assertExact(warm, prompt: prompt)
                try assertExact(fresh, prompt: prompt)
                XCTAssertEqual(warm.tokens, fresh.tokens, "Warm and cold must generate exactly the same token IDs")
                XCTAssertEqual(warm.steps.last?.after, fresh.steps.last?.after)
                if index > 0 {
                    if expectsReuse { XCTAssertGreaterThan(warm.metrics.reusedPrefixTokens, 0, warm.metrics.line) }
                    else { XCTAssertEqual(warm.metrics.reusedPrefixTokens, 0, warm.metrics.line) }
                }
            }
            await engine.unload()
        } catch {
            await engine.unload()
            throw error
        }
    }

    /// One ordinary Chat turn through the producer the controller uses for it.
    @MainActor
    private func chatPass(_ prompt: [Int], engine: LLMEngine, tape: HybridFixtureTape) async throws -> Pass {
        let start = tape.snapshot().count
        var text = ""
        do {
            let stream = try await engine.fullHistoryChatPassStream(system: "hybrid state fixture",
                messages: [.user(prompt.map(String.init).joined(separator: ","))],
                parameters: GenerateParameters(maxTokens: 3, temperature: 0, prefillStepSize: 4),
                thinkingEnabled: false, reasoningStrength: .none)
            for try await event in stream { if case .chunk(let chunk) = event { text += chunk } }
            await engine.finishAgentPass(cancel: false)
        } catch {
            await engine.finishAgentPass(cancel: true)
            throw error
        }
        return Pass(tokens: HybridFixtureTokenizer().encode(text: text, addSpecialTokens: false),
            metrics: try XCTUnwrap(engine.lastQwenPassMetrics), steps: Array(tape.snapshot().dropFirst(start)))
    }

    /// An ordinary Chat follow-up (the conversation, the reply, a new message)
    /// continues the cache its first turn left and is exactly the cold pass:
    /// the same token IDs and the same final cache. After a session reset the
    /// same follow-up reads everything, names the reset, and is the same too.
    @MainActor
    func testOrdinaryChatFollowUpContinuesItsCacheAndEqualsTheColdPass() async throws {
        try await withDeterministicMemory { [self] in
            let (engine, tape) = fixture()
            do {
                let first = Array(1...24)
                let opening = try await chatPass(first, engine: engine, tape: tape)
                try assertExact(opening, prompt: first)
                let second = first + opening.tokens + Array(90...101)
                let warm = try await chatPass(second, engine: engine, tape: tape)
                let (coldEngine, coldTape) = fixture()
                let fresh = try await chatPass(second, engine: coldEngine, tape: coldTape)
                await coldEngine.unload()
                try assertExact(warm, prompt: second)
                try assertExact(fresh, prompt: second)
                XCTAssertEqual(warm.tokens, fresh.tokens, "Warm and cold must generate exactly the same token IDs")
                XCTAssertEqual(warm.steps.last?.after, fresh.steps.last?.after)
                XCTAssertGreaterThan(warm.metrics.reusedPrefixTokens, 0, warm.metrics.line)
                XCTAssertNil(warm.metrics.invalidationReason, warm.metrics.line)
                XCTAssertEqual(fresh.metrics.reusedPrefixTokens, 0, fresh.metrics.line)

                let third = second + warm.tokens + Array(102...113)
                engine.invalidateAllSessions()
                let reset = try await chatPass(third, engine: engine, tape: tape)
                let (otherEngine, otherTape) = fixture()
                let cold = try await chatPass(third, engine: otherEngine, tape: otherTape)
                await otherEngine.unload()
                try assertExact(reset, prompt: third)
                XCTAssertEqual(reset.metrics.reusedPrefixTokens, 0, reset.metrics.line)
                XCTAssertEqual(reset.metrics.invalidationReason, MLXContinuationLoss.sessionReset, reset.metrics.line)
                XCTAssertEqual(reset.tokens, cold.tokens)
                XCTAssertEqual(reset.steps.last?.after, cold.steps.last?.after)
                await engine.unload()
            } catch {
                await engine.finishAgentPass(cancel: true)
                await engine.unload()
                throw error
            }
        }
    }

    @MainActor
    func testIncompleteSDKSnapshotDoesNotAbortGenerationAndNextPassStartsExactlyCold() async throws {
        try await withDeterministicMemory { [self] in
            let (engine, tape) = fixture(carriesModelState: true, usesChunkedAttention: true)
            do {
                for prompt in [Array(1...24), Array(1...40)] {
                    let result = try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(1_024) {
                        try await pass(prompt, engine: engine, tape: tape)
                    }
                    let fresh = try await cold(prompt, carriesModelState: true, usesChunkedAttention: true)
                    XCTAssertEqual(engine.completedPromptCost?.checkpoint, .unaligned)
                    XCTAssertEqual(result.metrics.reusedPrefixTokens, 0)
                    XCTAssertEqual(result.tokens, fresh.tokens)
                    XCTAssertEqual(result.steps.last?.after, fresh.steps.last?.after)
                }
                await engine.unload()
            } catch {
                await engine.finishAgentPass(cancel: true)
                await engine.unload()
                throw error
            }
        }
    }

    @MainActor
    func testMambaFirstOrdinaryContinuationMatchesColdStateAndTokens() async throws {
        try await withDeterministicMemory { [self] in
            let first = Array(1...24)
            let second = Array(first.prefix(22)) + Array(90...103)
            let third = second + Array(104...115)
            try await compare([first, second, third], expectsReuse: true)
        }
    }

    @MainActor
    func testMambaFirstWithoutCheckpointStartsColdAfterGeneration() async throws {
        try await withDeterministicMemory { [self] in
            let first = Array(1...4)
            try await compare([first, Array(first.prefix(2)) + Array(90...95)], expectsReuse: false)
        }
    }

    @MainActor
    func testRepeatedHybridPromptMatchesColdStateAndTokens() async throws {
        try await withDeterministicMemory { [self] in
            let prompt = Array(1...24)
            try await compare([prompt, prompt, prompt], expectsReuse: true)
        }
    }

    @MainActor
    func testEarlyHybridDivergenceStartsColdWithExactStateAndTokens() async throws {
        try await withDeterministicMemory { [self] in
            let first = Array(1...24)
            try await compare([first, Array(first.prefix(5)) + Array(90...110)], expectsReuse: false)
        }
    }

    @MainActor
    func testJoinedCancelledHybridPassRestoresExactPromptState() async throws {
        try await withDeterministicMemory { [self] in
            let prompt = Array(1...24)
            let (engine, tape) = fixture()
            do {
                var observedChunk = false
                for try await event in try await stream(prompt, engine: engine, maximum: 64) {
                    if case .chunk(let text) = event, !text.isEmpty {
                        observedChunk = true
                        await engine.finishAgentPass(cancel: true)
                        break
                    }
                }
                await engine.finishAgentPass(cancel: true)
                XCTAssertTrue(observedChunk, "Cancellation must follow actual decoding")
                let next = prompt + Array(90...101)
                let resumed = try await pass(next, engine: engine, tape: tape)
                let fresh = try await cold(next)
                try assertExact(resumed, prompt: next)
                XCTAssertEqual(resumed.tokens, fresh.tokens)
                XCTAssertEqual(resumed.steps.last?.after, fresh.steps.last?.after)
                XCTAssertGreaterThan(resumed.metrics.reusedPrefixTokens, 0, resumed.metrics.line)
                await engine.unload()
            } catch {
                await engine.finishAgentPass(cancel: true)
                await engine.unload()
                throw error
            }
        }
    }

    @MainActor
    func testHybridCheckpointCarriesMatchingModelStateAcrossThreeWarmTurns() async throws {
        try await withDeterministicMemory { [self] in
            let first = Array(1...24)
            let second = Array(first.prefix(22)) + Array(90...95)
            let prompts = [first, second, second, second + Array(96...99)]
            let (engine, tape) = fixture(carriesModelState: true)
            do {
                for (index, prompt) in prompts.enumerated() {
                    let warm = try await pass(prompt, engine: engine, tape: tape)
                    let fresh = try await cold(prompt, carriesModelState: true)
                    try assertExact(warm, prompt: prompt)
                    try assertExact(fresh, prompt: prompt)
                    XCTAssertEqual(warm.tokens, fresh.tokens)
                    XCTAssertEqual(warm.steps.last?.after, fresh.steps.last?.after)
                    for step in warm.steps + fresh.steps {
                        if step.before.consumed == 0 {
                            XCTAssertNil(step.receivedModelState, "Only a fresh empty prefix starts without model state")
                        } else {
                            XCTAssertEqual(step.receivedModelState, HybridFixtureModelState(
                                recurrent: step.before.recurrent, consumed: step.before.consumed),
                                "Typed model state must describe the same causal prefix as the recurrent cache")
                        }
                        XCTAssertEqual(step.returnedModelState, HybridFixtureModelState(
                            recurrent: step.after.recurrent, consumed: step.after.consumed))
                    }
                    if index > 0 {
                        XCTAssertGreaterThan(warm.metrics.reusedPrefixTokens, 0, warm.metrics.line)
                        XCTAssertNotNil(warm.steps.first?.receivedModelState)
                    }
                }
                await engine.unload()
            } catch {
                await engine.unload()
                throw error
            }
        }
    }

    @MainActor
    func testHybridCheckpointAdvancesWhenOnlyReplacementGrowthFits() async throws {
        try await withDeterministicMemory { [self] in
            let (engine, tape) = fixture(carriesModelState: true)
            do {
                // Only two recurrent Int32 scalars are copied. The exact initial
                // 8-byte budget nominates the first 4-token boundary as those
                // scalars appear. Subsequent replacements need no extra headroom;
                // rewindable attention grows without consuming admission.
                let firstPrompt = Array(1...24)
                let first = try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(8) {
                    try await pass(firstPrompt, engine: engine, tape: tape)
                }
                try assertExact(first, prompt: firstPrompt)
                XCTAssertEqual(first.metrics.reusedPrefixTokens, 0)

                let secondPrompt = Array(1...40)
                let second = try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(0) {
                    try await pass(secondPrompt, engine: engine, tape: tape)
                }
                try assertExact(second, prompt: secondPrompt)
                XCTAssertEqual(second.metrics.reusedPrefixTokens, 4)
                XCTAssertEqual(second.metrics.newlyEvaluatedTokens, 36)

                let thirdPrompt = Array(1...56)
                let third = try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(0) {
                    try await pass(thirdPrompt, engine: engine, tape: tape)
                }
                let fresh = try await cold(thirdPrompt, carriesModelState: true)
                try assertExact(third, prompt: thirdPrompt)
                XCTAssertEqual(third.tokens, fresh.tokens)
                XCTAssertEqual(third.steps.last?.after, fresh.steps.last?.after)
                XCTAssertEqual(third.metrics.reusedPrefixTokens, 36,
                    "The 8-byte recurrent checkpoint advances even with zero free admission; growing attention is never copied")
                XCTAssertEqual(third.metrics.newlyEvaluatedTokens, 20)
                XCTAssertEqual(MLXPromptCheckpointPolicy.budgetForTesting, 64 * 1_024 * 1_024,
                    "Nested checkpoint budgets must restore the deterministic fixture budget")
                await engine.unload()
            } catch {
                await engine.finishAgentPass(cancel: true)
                await engine.unload()
                throw error
            }
        }
    }
}

extension ExternalMLXEngineTests {
    @MainActor
    func testAgentFollowUpKeepsFolderTreeOutOfTheStableSystemPrompt() async throws {
        try await withDeterministicMemory { @MainActor [self] in
            let root = TestFixtureDirectory.root.appendingPathComponent("AgentMapFollowUp-\(UUID())")
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: root) }
            let (model, inspection) = try agentFixture(root, mode: "buffered")
            let workspace = root.appendingPathComponent("project")
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
            let store = try ChatStore(unavailableReason: "Current follow-up map fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.projectPath = workspace.path
            ProjectAccessPolicy.apply(.askBeforeChanges, to: thread)
            thread.workspaceAccessMode = .trustReads
            thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false
            thread.agentInstructionsEnabled = false; thread.thinkingEnabled = false
            thread.maxTokens = 512; thread.kvCacheMode = .off
            let engine = LLMEngine(packageProbe: { _ in inspection })
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            runtime.chatAccess = store.persistence
            let controller = ChatController(persistence: store.persistence)
            let compactions = thread.compactionCount
            var seenRuns: Set<UUID> = []

            @MainActor func currentMap() async throws -> AgentFolderContextSnapshot {
                // Reload only the fake process so its held first response is reset.
                // The same chat/root and recent prior run remain eligible for the
                // old unsafe root/time/compaction-based map substitution.
                try await runtime.load(model)
                XCTAssertTrue(controller.send(prompt: "Describe the current project files.",
                    images: [], videos: [], docs: [], thread: thread, runtime: runtime))
                let deadline = ContinuousClock.now.advanced(by: .seconds(8))
                while controller.isGenerating, !engine.liveExternalGenerationProgress.hasStarted,
                      ContinuousClock.now < deadline {
                    try await Task.sleep(for: .milliseconds(20))
                }
                XCTAssertTrue(controller.isGenerating)
                XCTAssertTrue(engine.liveExternalGenerationProgress.hasStarted)
                let record = try XCTUnwrap(thread.runRecords.first { !seenRuns.contains($0.id) })
                seenRuns.insert(record.id)
                let map = try XCTUnwrap(record.runtimeState?.agentFolderContextStorage)
                XCTAssertEqual(map.rootPath, workspace.standardizedFileURL.resolvingSymlinksInPath().path)
                XCTAssertEqual(thread.compactionCount, compactions)
                // The short system includes the workspace path, without an
                // injected directory snapshot that changes after every write.
                let pass = try XCTUnwrap(engine.contextInspection?.snapshot.passes.last)
                XCTAssertFalse(pass.blocks.contains { $0.kind == .repository && $0.source == .project })
                XCTAssertEqual(map.promptBlock, "")
                XCTAssertFalse(thread.messages.contains { $0.isTool }, "Done is held; the fixture must not execute a tool")
                await controller.stopAndWait(using: runtime)
                try await runtime.unload()
                return map
            }

            do {
                let empty = try await currentMap()
                XCTAssertEqual(empty.promptBlock, "")

                let paths = ["README.md", "CounterApp/CounterApp.swift", "CounterApp/ContentView.swift",
                             "CounterApp/Info.plist", "CounterApp.xcodeproj/project.pbxproj"]
                let toolbox = AgentToolbox(root: workspace, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
                for path in paths {
                    let result = try await toolbox.typedDispatch(name: "write_file", arguments: [
                        "path": .string(path), "content": .string("fixture for \(path)\n")])
                    XCTAssertEqual(result.kind, .succeeded, result.payload)
                }
                let populated = try await currentMap()
                XCTAssertEqual(populated.promptBlock, empty.promptBlock)
                for path in paths { XCTAssertTrue(FileManager.default.fileExists(atPath: workspace.appendingPathComponent(path).path)) }

                // An owner can clear files without passing through an Agent tool;
                // root identity and time since the last run do not detect this.
                for child in try FileManager.default.contentsOfDirectory(at: workspace, includingPropertiesForKeys: nil) {
                    try FileManager.default.removeItem(at: child)
                }
                let cleared = try await currentMap()
                XCTAssertEqual(cleared.promptBlock, empty.promptBlock)
                for path in paths { XCTAssertFalse(cleared.promptBlock.contains(path), cleared.promptBlock) }
                XCTAssertEqual(seenRuns.count, 3)
                try store.shutdown()
            } catch {
                await controller.stopAndWait(using: runtime)
                try? await runtime.unload()
                try? store.shutdown()
                throw error
            }
        }
    }
}

/// A follow-up message in an Agent chat retains its loaded model and reuses
/// only the prefix that still matches the current prompt.
final class ConversationContinuityTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    // MARK: Model retention

    @MainActor
    func testAgentFollowUpWindowOutlastsTheOrdinaryIdleDeadline() {
        let finished = Date(timeIntervalSinceReferenceDate: 1_000)
        XCTAssertGreaterThan(RuntimeCoordinator.agentFollowUpIdleUnloadInterval, RuntimeCoordinator.modelIdleUnloadInterval)
        XCTAssertTrue(RuntimeCoordinator.agentFollowUpWindowHasEnded(lastAgentRunFinishedAt: nil, now: finished))
        // Build 200: the owner answered 10.5 and 14 minutes after the Agent.
        XCTAssertFalse(RuntimeCoordinator.agentFollowUpWindowHasEnded(
            lastAgentRunFinishedAt: finished, now: finished.addingTimeInterval(630)))
        XCTAssertFalse(RuntimeCoordinator.agentFollowUpWindowHasEnded(
            lastAgentRunFinishedAt: finished, now: finished.addingTimeInterval(14 * 60)))
        XCTAssertTrue(RuntimeCoordinator.agentFollowUpWindowHasEnded(
            lastAgentRunFinishedAt: finished,
            now: finished.addingTimeInterval(RuntimeCoordinator.agentFollowUpIdleUnloadInterval)))
    }

    @MainActor
    func testMemoryPressureEndsTheAgentFollowUpWindow() {
        let finished = Date(timeIntervalSinceReferenceDate: 1_000)
        let threeMinutesLater = finished.addingTimeInterval(3 * 60)
        XCTAssertFalse(RuntimeCoordinator.agentFollowUpWindowHasEnded(
            lastAgentRunFinishedAt: finished, now: threeMinutesLater, memoryPressure: false))
        XCTAssertTrue(RuntimeCoordinator.agentFollowUpWindowHasEnded(
            lastAgentRunFinishedAt: finished, now: threeMinutesLater, memoryPressure: true))
        XCTAssertTrue(RuntimeCoordinator.agentFollowUpWindowHasEnded(
            lastAgentRunFinishedAt: nil, now: threeMinutesLater, memoryPressure: true))
    }

    // MARK: Transcript continuation

    func testTranscriptContinuationRequiresTheSameLiveCacheModelAndPrompt() {
        let session = UUID()
        let carried = AgentTranscriptContinuation(
            sessionID: session, modelIdentifier: "/models/ornith",
            messages: [.user("Fix it"), .assistant("Built and launched.")]
        )
        func messages(model: String? = "/models/ornith", live: UUID? = nil, matches: Bool = true,
                      eligible: Bool = true, continuation: AgentTranscriptContinuation? = nil) -> Int? {
            AgentTranscriptContinuationPolicy.usableMessages(
                continuation ?? carried, loadedModelIdentifier: model, liveSessionID: live ?? session,
                fingerprintMatches: matches, isEligibleRun: eligible
            )?.count
        }
        XCTAssertEqual(messages(), 2)
        XCTAssertNil(messages(model: "/models/nex"))
        XCTAssertNil(messages(live: UUID()), "An unloaded, invalidated or replaced cache no longer holds it")
        XCTAssertNil(messages(matches: false), "A changed system prompt or tool set would re-read it anyway")
        XCTAssertNil(messages(eligible: false))
        XCTAssertNil(AgentTranscriptContinuationPolicy.usableMessages(
            nil, loadedModelIdentifier: "/models/ornith", liveSessionID: session,
            fingerprintMatches: true, isEligibleRun: true
        ))
    }

    // MARK: Prompt cache reuse

    private let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(
        system: "system", toolsSignature: "tools", thinkingEnabled: true, reasoningStrength: .medium
    )

    func testUnrewindableCacheContinuesAPromptThatContainsTheWholeCachedPrompt() {
        let cached = Array(0..<100)
        let extended = cached + [500, 501, 502]
        let plan = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: cached, promptTokens: extended,
            cachedFingerprint: fingerprint, fingerprint: fingerprint, cacheCanRewind: false
        )
        XCTAssertTrue(plan.reusesPrefix)
        XCTAssertEqual(plan.reusedPrefixTokens, 100)
        XCTAssertEqual(plan.newlyEvaluatedTokens, 3)
    }

    func testUnrewindableCacheContinuesPastTheGenerationPromptTail() {
        // The previous prompt ended with the assistant generation prompt; the
        // follow-up renders that turn with its answer a few tokens earlier.
        let cached = Array(0..<100)
        let followUp = Array(0..<97) + Array(700..<760)
        let plan = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: cached, promptTokens: followUp,
            cachedFingerprint: fingerprint, fingerprint: fingerprint, cacheCanRewind: false
        )
        XCTAssertTrue(plan.reusesPrefix)
        XCTAssertEqual(plan.reusedPrefixTokens, 97)
        XCTAssertEqual(plan.newlyEvaluatedTokens, 60)
    }

    func testUnrewindableCacheNeverContinuesFromAnEarlierDivergence() {
        // After a tool run the next message's history no longer contains the
        // tool exchanges, so it diverges long before the cached prompt ends.
        let cached = Array(0..<100)
        let diverged = Array(0..<40) + Array(900..<960)
        let hybrid = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: cached, promptTokens: diverged,
            cachedFingerprint: fingerprint, fingerprint: fingerprint, cacheCanRewind: false
        )
        XCTAssertFalse(hybrid.reusesPrefix)
        XCTAssertEqual(hybrid.newlyEvaluatedTokens, diverged.count)
        XCTAssertEqual(
            hybrid.invalidationReason,
            QwenStructuredContinuationPolicy.unrewindableDivergenceReason + " (common 40 of 100)"
        )

        let attention = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: cached, promptTokens: diverged,
            cachedFingerprint: fingerprint, fingerprint: fingerprint
        )
        XCTAssertTrue(attention.reusesPrefix, "Trimmable attention caches still rewind to the divergence")
        XCTAssertEqual(attention.reusedPrefixTokens, 40)
    }

    // MARK: Physical canary

    /// Loads a local Qwen 3.5 hybrid package (Ornith 9B by default) and checks
    /// that the next message restores an exact prompt checkpoint while an earlier
    /// divergence is refused instead of continuing the recurrent state.
    /// Off by default; set `LLMINI_REAL_FOLLOWUP_KV_CANARY=1` and
    /// `LLMINI_EXTERNAL_MODEL_PACKAGE`.
    @MainActor
    func testPhysicalFollowUpReusesTheCachedPromptOfAHybridModel() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_REAL_FOLLOWUP_KV_CANARY"] == "1" else {
            throw XCTSkip("Physical follow-up KV canary is opt-in; set LLMINI_REAL_FOLLOWUP_KV_CANARY=1")
        }
        let packageURL = try PhysicalTestPaths.required("LLMINI_EXTERNAL_MODEL_PACKAGE", environment: environment)
        guard FileManager.default.fileExists(atPath: packageURL.path) else {
            throw XCTSkip("Model package is unavailable at \(packageURL.path)")
        }
        let inspection = try await ModelPackageProbe.probe(at: packageURL)
        XCTAssertTrue(inspection.isLoadable, inspection.incompatibilityDescription)
        let engine = LLMEngine()
        addTeardownBlock {
            await engine.finishAgentPass(cancel: true)
            await engine.unload()
        }
        let loaded = await engine.load(DiscoveredModel(inspection: inspection), from: packageURL)
        XCTAssertTrue(loaded, engine.errorMessage ?? "The package failed to load")
        guard loaded else { return }

        let functionParameters: [String: any Sendable] = ["type": "object",
            "properties": ["path": ["type": "string"]], "required": ["path"]]
        let function: [String: any Sendable] = ["name": "run_project_command",
            "description": "Run a project script", "parameters": functionParameters]
        let tools: [ToolSpec] = [["type": "function", "function": function]]
        let system = "You are a local coding agent. "
            + String(repeating: "Keep every tool inside the selected workspace. ", count: 300)
        let parameters = GenerateParameters(maxTokens: 160, temperature: 0)
        var report: [String] = []

        func pass(
            _ messages: [Chat.Message], thinking: Bool
        ) async throws -> (text: String, metrics: QwenPassMetrics) {
            let started = ContinuousClock.now
            let stream = try await engine.fullHistoryAgentPassStream(
                system: system, messages: messages, tools: tools, parameters: parameters,
                thinkingEnabled: thinking, reasoningStrength: thinking ? .low : .none
            )
            var text = ""
            for try await event in stream {
                if case .chunk(let chunk) = event { text += chunk }
            }
            await engine.finishAgentPass(cancel: false)
            let elapsed = AgentGenerationWatchdogPolicy.seconds(started.duration(to: ContinuousClock.now))
            let metrics = try XCTUnwrap(engine.lastQwenPassMetrics)
            report.append((thinking ? "thinking " : "no-thinking ") + metrics.line
                + String(format: ", wall %.1fs, answer %d chars", elapsed, text.count))
            return (text, metrics)
        }

        for thinking in [true, false] {
            let firstMessages: [Chat.Message] = [.user("Скажи одним словом, готов ли ты собрать приложение.")]
            let first = try await pass(firstMessages, thinking: thinking)
            XCTAssertEqual(first.metrics.reusedPrefixTokens, 0, first.metrics.line)
            let session = try XCTUnwrap(engine.liveAgentContinuationSessionID)

            // The next message extends the exact transcript, as a carried follow-up does.
            let followUp = try await pass(firstMessages + [
                .assistant(first.text),
                .user("На рабочем столе нет приложения. Что ты сделаешь?"),
            ], thinking: thinking)
            XCTAssertNil(followUp.metrics.invalidationReason, report.joined(separator: "\n"))
            XCTAssertGreaterThan(followUp.metrics.reusedPrefixTokens, 0, report.joined(separator: "\n"))
            XCTAssertLessThan(followUp.metrics.reusedPrefixTokens, first.metrics.logicalPromptTokens,
                "Reused tokens must describe the saved pre-generation checkpoint")
            XCTAssertEqual(engine.liveAgentContinuationSessionID, session)
            XCTAssertTrue(engine.agentContinuationMatches(
                system: system, tools: tools, thinkingEnabled: thinking,
                reasoningStrength: thinking ? .low : .none
            ))

            // History that drops the previous exchange diverges early: the
            // recurrent state cannot rewind, so it must be prefilled again.
            let diverged = try await pass([.user("Другой вопрос: сколько будет два плюс два?")], thinking: thinking)
            XCTAssertTrue(
                diverged.metrics.invalidationReason?.hasPrefix(
                    QwenStructuredContinuationPolicy.unrewindableDivergenceReason
                ) == true,
                report.joined(separator: "\n")
            )
            XCTAssertEqual(diverged.metrics.reusedPrefixTokens, 0)
        }
        await engine.finishAgentPass(cancel: false)
        await engine.unload()
        if let output = environment["LLMINI_FOLLOWUP_KV_REPORT"], !output.isEmpty {
            try report.joined(separator: "\n").write(toFile: output, atomically: true, encoding: .utf8)
        }
    }

    /// Loads a local text GGUF package and asks three questions at temperature 0,
    /// each message extending the exact previous transcript as an Agent follow-up
    /// does. The report lists every pass's answer, prompt tokens and times, and the
    /// prefix trace when `LLMINI_GGUF_PREFIX_TRACE=1`. Run it once with
    /// `LLMINI_GGUF_KV_REUSE=0` (cold prefill) and once with reuse, the default
    /// since build 206: equal answers and faster later passes show the reuse is exact.
    /// Off by default; set `LLMINI_REAL_GGUF_FOLLOWUP_CANARY=1`.
    @MainActor
    func testPhysicalGGUFFollowUpReportsAnswersAndPrefillTimes() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_REAL_GGUF_FOLLOWUP_CANARY"] == "1" else {
            throw XCTSkip("Physical GGUF follow-up canary is opt-in; set LLMINI_REAL_GGUF_FOLLOWUP_CANARY=1")
        }
        let packageURL = try PhysicalTestPaths.required("LLMINI_EXTERNAL_MODEL_PACKAGE", environment: environment)
        guard FileManager.default.fileExists(atPath: packageURL.path) else {
            throw XCTSkip("Model package is unavailable at \(packageURL.path)")
        }
        let inspection = try await ModelPackageProbe.probe(at: packageURL)
        XCTAssertTrue(inspection.isLoadable, inspection.incompatibilityDescription)
        let engine = LLMEngine()
        addTeardownBlock {
            await engine.finishAgentPass(cancel: true)
            await engine.unload()
        }
        let loaded = await engine.load(DiscoveredModel(inspection: inspection), from: packageURL)
        XCTAssertTrue(loaded, engine.errorMessage ?? "The package failed to load")
        guard loaded else { return }
        guard engine.isGGUFLoaded else { return XCTFail("\(packageURL.path) is not a GGUF package") }
        GGUFPrefixTrace.reset()

        var messages = [
            GGUFChatMessage(
                role: "system",
                content: "You are a local coding agent. "
                    + String(repeating: "Keep every tool inside the selected workspace. ",
                          count: Int(environment["LLMINI_REAL_GGUF_FOLLOWUP_SYSTEM_REPEAT"] ?? "") ?? 200)
            ),
        ]
        let questions = [
            "Одним словом: ты готов собрать приложение?",
            "На рабочем столе нет приложения. Назови один следующий шаг.",
            "Сборка прошла. Что проверишь последним? Одно предложение.",
        ]
        var report = [
            "model=\(packageURL.lastPathComponent) reuse=\(GGUFTextPrefixReusePolicy.isEnabled) trace=\(GGUFPrefixTrace.isEnabled) "
                + "swaFull=\(GGUFTextPrefixReusePolicy.keepsFullSlidingWindowCache(architecture: "gemma4"))",
        ]
        for (index, question) in questions.enumerated() {
            messages.append(GGUFChatMessage(role: "user", content: question))
            let started = ContinuousClock.now
            var firstChunkSeconds: Double?
            var answer = ""
            var info: GGUFGenerationInfo?
            let stream = try engine.ggufStream(
                messages: messages, temperature: 0, topP: 1,
                maximumOutputTokens: Int(environment["LLMINI_REAL_GGUF_FOLLOWUP_MAX_TOKENS"] ?? "") ?? 48,
                reasoningStrength: .none
            )
            for try await event in stream {
                switch event {
                case .chunk(let chunk):
                    if firstChunkSeconds == nil {
                        firstChunkSeconds = AgentGenerationWatchdogPolicy.seconds(started.duration(to: .now))
                    }
                    answer += chunk
                case .info(let value):
                    info = value
                case .progress:
                    break
                }
            }
            await engine.finishAgentPass(cancel: false)
            XCTAssertFalse(answer.isEmpty, "Pass \(index) produced no text")
            let total = AgentGenerationWatchdogPolicy.seconds(started.duration(to: .now))
            report.append("pass=\(index) promptTokens=\(info?.promptTokenCount ?? -1) "
                + String(format: "firstChunk=%.2fs total=%.2fs ", firstChunkSeconds ?? -1, total)
                + "answer=" + answer.replacingOccurrences(of: "\n", with: "⏎"))
            messages.append(GGUFChatMessage(role: "assistant", content: answer))
        }
        await engine.finishAgentPass(cancel: false)
        await engine.unload()
        report += GGUFPrefixTrace.snapshot().map(\.line)
        if let output = environment["LLMINI_FOLLOWUP_KV_REPORT"], !output.isEmpty {
            try report.joined(separator: "\n").write(toFile: output, atomically: true, encoding: .utf8)
        }
    }
}

final class MLXRewindableCheckpointTests: XCTestCase {
    private func append(_ tokens: [Int], to cache: KVCache) {
        let values = MLXArray(tokens.map(Int32.init)).reshaped([1, 1, tokens.count, 1])
        let updated = cache.update(keys: values, values: values)
        eval(updated.0, updated.1)
    }

    func testExactDiskExportDuringDecodedTailPreservesLiveAndRestoredHybridContinuation() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("HybridSpill-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = AgentPromptCacheStore(rootURL: root)
        let identity = AgentPromptCacheIdentity(chatID: UUID(), taskID: UUID(), modelPath: "/fixture/hybrid",
            modelFingerprint: "hybrid-v1", templateSHA256: "template-v1", settings: ["precision": "fp32"])
        let model = HybridFixtureModel(tape: HybridFixtureTape(), carriesModelState: true)
        let live = model.newCache(parameters: nil)
        func consume(_ tokens: [Int], cache: [KVCache], state: LMOutput.State?) -> LMOutput {
            model(LMInput.Text(tokens: MLXArray(tokens.map(Int32.init))), cache: cache, state: state)
        }
        let prefix = Array(1...12), decoded = [57, 58, 59, 60], pending = [61]
        let prefilling = consume(prefix, cache: live, state: nil)
        let checkpoint = try MLXPromptCheckpoint(cache: live, tokenCount: prefix.count, state: prefilling.state)
        let decoding = consume(decoded, cache: live, state: prefilling.state)
        let offsetsBefore = live.map(\.offset)
        let valuesBefore = live.flatMap(\.state).map { $0.flattened().asArray(Int32.self) }
        let exported = try checkpoint.exportedCache(from: live)
        _ = try store.save(cache: exported, state: checkpoint.state, prefixTokens: prefix,
            identity: identity, ticket: store.beginSnapshot(chatID: identity.chatID))
        XCTAssertEqual(live.map(\.offset), offsetsBefore)
        XCTAssertEqual(live.flatMap(\.state).map { $0.flattened().asArray(Int32.self) }, valuesBefore)

        let liveNext = consume(pending, cache: live, state: decoding.state)
        let control = consume(prefix + decoded + pending, cache: model.newCache(parameters: nil), state: nil)
        XCTAssertEqual(liveNext.logits.asArray(Float.self), control.logits.asArray(Float.self))
        XCTAssertEqual(liveNext.state?[HybridFixtureModel.recurrentKey], control.state?[HybridFixtureModel.recurrentKey])
        XCTAssertEqual(liveNext.state?[HybridFixtureModel.consumedKey], control.state?[HybridFixtureModel.consumedKey])

        let candidate = try XCTUnwrap(store.inspect(identity: identity, promptTokens: prefix + decoded + pending))
        let restored = try store.load(candidate)
        let restoredNext = consume(decoded + pending, cache: restored.cache, state: restored.state)
        XCTAssertEqual(restoredNext.logits.asArray(Float.self), control.logits.asArray(Float.self))
        XCTAssertEqual(argMax(restoredNext.logits).item(Int.self), argMax(control.logits).item(Int.self))
        XCTAssertEqual(restoredNext.state?[HybridFixtureModel.recurrentKey], control.state?[HybridFixtureModel.recurrentKey])
        XCTAssertEqual(restoredNext.state?[HybridFixtureModel.consumedKey], control.state?[HybridFixtureModel.consumedKey])
    }

    func testSnapshotChargesOnlyRecurrentAndRotatingLeavesIncludingComposites() throws {
        let attention = KVCacheSimple(), nestedAttention = KVCacheSimple()
        let recurrent = MambaCache(), rotating = RotatingKVCache(maxSize: 4, keep: 0)
        recurrent[0] = MLXArray(Int32(37)); recurrent[1] = MLXArray(Int32(8))
        for cache in [attention, nestedAttention, rotating] as [KVCache] { append(Array(1...8), to: cache) }
        let caches: [KVCache] = [attention, CacheList(recurrent, CacheList(nestedAttention, rotating))]
        let expected = MLXPromptCheckpointPolicy.bytes([recurrent, rotating])
        XCTAssertEqual(MLXPromptCheckpointPolicy.snapshotBytes(caches), expected)
        let checkpoint = try MLXPromptCheckpoint(cache: caches, tokenCount: 8, state: nil)
        XCTAssertEqual(checkpoint.retainedBytes, expected)
        XCTAssertLessThan(expected, MLXPromptCheckpointPolicy.bytes(caches))
        let admission = MLXPromptCheckpointPolicy.$budgetForTesting.withValue(expected) {
            MLXPromptCheckpointPolicy.admission(caches, replacingBytes: 0)
        }
        XCTAssertTrue(admission.allowed)
        XCTAssertEqual(admission.size, expected)
        for cache in [attention, nestedAttention, rotating] as [KVCache] { append([41, 42, 43], to: cache) }
        recurrent[0] = MLXArray(Int32(900))
        let restored = try checkpoint.restoredCache(from: caches)
        XCTAssertTrue(restored[0] as AnyObject === attention)
        let list = try XCTUnwrap(restored[1] as? CacheList)
        XCTAssertEqual((list[0] as? MambaCache)?[0]?.item(Int.self), 37)
        XCTAssertEqual(attention.offset, 8)
        XCTAssertEqual(nestedAttention.offset, 8)
        XCTAssertEqual(try XCTUnwrap(list[1] as? CacheList)[1].state.map { $0.flattened().asArray(Int32.self) },
                       try checkpoint.restoredCache(from: restored)[1].state.suffix(2).map { $0.flattened().asArray(Int32.self) })
    }

    func testQuantizedPlainAttentionBorrowsAndPreservesExactPrefixAfterTrim() throws {
        let attention = QuantizedKVCache(groupSize: 32, bits: 4)
        let recurrent = MambaCache()
        recurrent[0] = MLXArray(Int32(19))
        func append(_ start: Int, count: Int, to cache: QuantizedKVCache) {
            let values = MLXArray((start..<(start + count * 32)).map(Float.init)).reshaped([1, 1, count, 32])
            _ = cache.updateQuantized(keys: values, values: values)
            eval(cache)
        }
        append(0, count: 8, to: attention)
        let checkpoint = try MLXPromptCheckpoint(cache: [recurrent, attention], tokenCount: 8, state: nil)
        XCTAssertEqual(checkpoint.retainedBytes, MemoryLayout<Int32>.size)
        XCTAssertEqual(MLXPromptCheckpointPolicy.snapshotBytes([recurrent, attention]), MemoryLayout<Int32>.size)
        append(400, count: 5, to: attention)
        let restored = try checkpoint.restoredCache(from: [recurrent, attention])
        XCTAssertTrue(restored[1] as AnyObject === attention)
        append(800, count: 2, to: attention)
        let cold = QuantizedKVCache(groupSize: 32, bits: 4)
        append(0, count: 8, to: cold); append(800, count: 2, to: cold)
        XCTAssertEqual(attention.metaState, cold.metaState)
        XCTAssertEqual(attention.state.count, cold.state.count)
        for (actual, expected) in zip(attention.state, cold.state) {
            XCTAssertTrue(all(actual .== expected).item(Bool.self), "Every packed value, scale and bias must match")
        }
    }

    func testActualQuantizationConversionInvalidatesBorrowedAttentionAndRequiresColdPrefill() throws {
        for composite in [false, true] {
            let attention = KVCacheSimple(), recurrent = MambaCache()
            recurrent[0] = MLXArray(Int32(19))
            let entries = MLXArray((0..<(8 * 32)).map(Float.init)).reshaped([1, 1, 8, 32])
            _ = attention.update(keys: entries, values: entries)
            var live: [KVCache] = composite ? [CacheList(recurrent, attention)] : [recurrent, attention]
            let checkpoint = try MLXPromptCheckpoint(cache: live, tokenCount: 8, state: nil)
            maybeQuantizeKVCache(cache: &live, kvBits: 4, kvGroupSize: 32, quantizedKVStart: 0)
            let converted: KVCache
            if composite { converted = try XCTUnwrap(live[0] as? CacheList)[1] }
            else { converted = live[1] }
            XCTAssertTrue(converted is QuantizedKVCache, "Exercise the SDK conversion, not an arbitrary replacement")
            XCTAssertFalse(checkpoint.canRestore(from: live),
                "The saved recurrent state was computed using floating-point attention; conversion must not rebind it")
            XCTAssertThrowsError(try checkpoint.restoredCache(from: live))
            let prefix = QwenStructuredContinuationPolicy.Plan(
                reusedPrefixTokens: 8, newlyEvaluatedTokens: 4, invalidationReason: nil)
            let cold = MLXAgentCacheReusePolicy.validated(prefix, cache: live, promptTokenCount: 12)
            XCTAssertEqual(cold.reusedPrefixTokens, 0)
            XCTAssertEqual(cold.newlyEvaluatedTokens, 12)
            XCTAssertEqual(attention.offset, 8, "Failed restore must leave every layer untouched")
        }
    }

    func testPrefillKernelWindowAndDirectKVConfigurationInvalidateCheckpointFingerprint() {
        let cached = QwenStructuredContinuationPolicy.Fingerprint(system: "s", toolsSignature: "t",
            thinkingEnabled: true, reasoningStrength: .medium,
            prefillWindowTokens: 512, cacheConfiguration: "off/64/0/none/none")
        let changes: [(Int, String, String)] = [
            (256, "off/64/0/none/none", "prefill window changed"),
            (512, "4/64/0/none/none", "KV settings changed")
        ]
        for (window, configuration, reason) in changes {
            let changed = QwenStructuredContinuationPolicy.Fingerprint(system: "s", toolsSignature: "t",
                thinkingEnabled: true, reasoningStrength: .medium,
                prefillWindowTokens: window, cacheConfiguration: configuration)
            let plan = QwenStructuredContinuationPolicy.plan(cachedPromptTokens: Array(1...8),
                promptTokens: Array(1...12), cachedFingerprint: cached, fingerprint: changed)
            XCTAssertEqual(plan.reusedPrefixTokens, 0)
            XCTAssertEqual(plan.newlyEvaluatedTokens, 12)
            XCTAssertEqual(plan.invalidationReason, reason)
        }
    }

    func testReplacementAndShortenedAttentionRefuseBeforeAnyLayerIsTrimmed() throws {
        let first = KVCacheSimple(), second = KVCacheSimple()
        append(Array(1...8), to: first); append(Array(1...8), to: second)
        let checkpoint = try MLXPromptCheckpoint(cache: [first, second], tokenCount: 8, state: nil)
        append([9, 10], to: first)
        XCTAssertFalse(checkpoint.canRestore(from: [first, second.copy()]))
        XCTAssertThrowsError(try checkpoint.restoredCache(from: [first, second.copy()]))
        XCTAssertEqual(first.offset, 10)
        second.trim(1)
        XCTAssertThrowsError(try checkpoint.restoredCache(from: [first, second]))
        XCTAssertEqual(first.offset, 10)
    }

    func testPlainAndRotatingRestoredThenContinuedLogitsAndTokensEqualCold() throws {
        for rotating in [false, true] {
            func cache() -> KVCache { rotating ? RotatingKVCache(maxSize: 4, keep: 0) : KVCacheSimple() }
            let prefix = Array(1...8), suffix = [31, 32, 33]
            let live = cache(); append(prefix, to: live)
            let checkpoint = try MLXPromptCheckpoint(cache: [live], tokenCount: 8, state: nil)
            append([97, 98, 99, 100, 101], to: live)
            let restored = try XCTUnwrap(checkpoint.restoredCache(from: [live]).first)
            append(suffix, to: restored)
            let cold = cache(); append(prefix, to: cold); append(suffix, to: cold)
            // A fixed projection of every actual cached value produces logits;
            // equality therefore checks window order and bytes, not offsets only.
            func logits(_ value: KVCache) -> MLXArray {
                let state = concatenated(value.state.map { $0.flattened().asType(.float32) })
                return stacked([state.sum(), (state * state).sum(), state.max()])
            }
            let warmLogits = logits(restored), coldLogits = logits(cold)
            XCTAssertEqual(warmLogits.asArray(Float.self), coldLogits.asArray(Float.self))
            XCTAssertEqual(argMax(warmLogits).item(Int.self), argMax(coldLogits).item(Int.self))
            XCTAssertEqual(restored.metaState, cold.metaState)
            XCTAssertEqual(restored.state.map { $0.flattened().asArray(Int32.self) },
                           cold.state.map { $0.flattened().asArray(Int32.self) })
        }
    }

    func testAlignedCheckpointEvaluatesSDKDeferredWindowsAndPreservesExactState() throws {
        let tape = HybridFixtureTape()
        let model = HybridFixtureModel(tape: tape, carriesModelState: true, defersShortPrefill: true)
        let short = Array(1...12)
        let untouched = model.newCache(parameters: nil)
        let original = try MLXCancellablePrefill.run(tokens: short, preparedShape: [12], model: model,
            cache: untouched, windowSize: 16)
        XCTAssertEqual(original.tokens, short, "Ordinary callers retain the SDK's existing deferred prefill")
        XCTAssertEqual(untouched[1].offset, 0)
        let tokens = Array(1...40), cache = model.newCache(parameters: nil)
        let remainder = try MLXCancellablePrefill.run(tokens: tokens, preparedShape: [40], model: model,
            cache: cache, windowSize: 16, alignCheckpointToWindow: true)
        XCTAssertEqual(remainder.tokens, Array(33...40))
        XCTAssertEqual(cache[1].offset, 32)
        XCTAssertEqual(tape.snapshot().map { $0.tokens.count }, [16, 16],
            "Cold and restored prefill must use fixed kernel shapes, including SDK-deferred windows")
        let checkpoint = try MLXPromptCheckpoint(cache: cache, tokenCount: 32, state: remainder.state)
        let warm = model(LMInput.Text(tokens: MLXArray(remainder.tokens.map(Int32.init))),
                         cache: try checkpoint.restoredCache(from: cache), state: checkpoint.state)
        let cold = model(LMInput.Text(tokens: MLXArray(tokens.map(Int32.init))),
                         cache: model.newCache(parameters: nil), state: nil)
        XCTAssertEqual(warm.logits.flattened().asArray(Float.self), cold.logits.flattened().asArray(Float.self))
    }

    func testStopAtMidPrefillRestoresCheckpointAndContinuesExactly() throws {
        let tape = HybridFixtureTape(), model = HybridFixtureModel(tape: tape, carriesModelState: true)
        let cache = model.newCache(parameters: nil)
        var boundary: MLXPromptCheckpoint?
        XCTAssertThrowsError(try MLXCancellablePrefill.run(tokens: Array(1...40), preparedShape: [40],
            model: model, cache: cache, windowSize: 4, boundary: { count, state in
                if boundary == nil { boundary = try MLXPromptCheckpoint(cache: cache, tokenCount: count, state: state) }
                else { throw CancellationError() }
            }))
        let checkpoint = try XCTUnwrap(boundary)
        let restored = try checkpoint.restoredCache(from: cache)
        let next = Array((checkpoint.tokenCount + 1)...24)
        let warm = model(LMInput.Text(tokens: MLXArray(next.map(Int32.init))), cache: restored, state: checkpoint.state)
        let cold = model(LMInput.Text(tokens: MLXArray(Array(1...24).map(Int32.init))),
                         cache: model.newCache(parameters: nil), state: nil)
        XCTAssertEqual(warm.logits.flattened().asArray(Float.self), cold.logits.flattened().asArray(Float.self))
        XCTAssertEqual(argMax(warm.logits).item(Int.self), argMax(cold.logits).item(Int.self))
    }
}

extension MLXHybridContinuationStateTests {
    @MainActor
    func testActualHybridCheckpointIsRetiredByEverySessionInvalidationAndModelSwitch() async throws {
        try await withDeterministicMemory { [self] in
            let mutations: [(String, @MainActor (ChatThread) -> Void)] = [
                ("system", { $0.systemPrompt = "Changed system instructions" }),
                ("thinking", { $0.thinkingEnabled.toggle() }),
                ("history", { $0.historyLimit = 2 }),
                ("KV mode", { $0.kvCacheMode = .quantized4Bit }),
                ("KV group", { $0.kvGroupSize = 128 }),
                ("KV start", { $0.quantizedKVStart = 128 }),
                ("KV window", { $0.maxKVSize = 8_192 }),
                ("folder", { $0.projectPath = "/private/tmp/cache275-other-project" }),
                ("tools", { _ in }),
                ("folder contents", { _ in }),
                ("model switch", { _ in }),
            ]
            for (label, mutate) in mutations {
                let (engine, tape) = fixture(carriesModelState: true)
                let thread = ChatThread()
                thread.thinkingEnabled = false
                let firstPrompt = Array(1...24), nextPrompt = Array(1...40)
                do {
                    _ = try XCTUnwrap(engine.chatSession(for: thread.runtimeDescriptor, history: [],
                        thinkingEnabled: thread.thinkingEnabled, instructions: thread.systemPrompt))
                    _ = try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(1_024) {
                        try await pass(firstPrompt, engine: engine, tape: tape)
                    }
                    XCTAssertEqual(engine.completedPromptCost?.checkpoint, .advanced, label)
                    XCTAssertEqual(engine.completedPromptCost?.checkpointRequestedBytes, 8, label)
                    let retainedSession = try XCTUnwrap(engine.liveAgentContinuationSessionID, label)
                    if label == "model switch" {
                        await engine.unload()
                        engine._installChatContainerForTesting(ModelContainer(context: .init(
                            configuration: .init(id: "replacement-hybrid-fixture"),
                            model: HybridFixtureModel(tape: tape, carriesModelState: true),
                            processor: HybridFixtureProcessor(), tokenizer: HybridFixtureTokenizer())))
                    } else if label == "folder contents" {
                        engine.noteFolderSignature("original contents", for: thread.runtimeDescriptor)
                        engine.refreshFolderSessionIfNeeded(for: thread.runtimeDescriptor, signature: "changed contents")
                    } else {
                        mutate(thread)
                        let tools: [ToolSpec]? = label == "tools" ? [[
                            "type": "function", "function": [
                                "name": "read_file", "description": "Changed schema",
                                "parameters": ["type": "object", "properties": [String: String]()] as [String: any Sendable]
                            ] as [String: any Sendable]
                        ]] : nil
                        _ = try XCTUnwrap(engine.chatSession(for: thread.runtimeDescriptor, history: [],
                            thinkingEnabled: thread.thinkingEnabled, instructions: thread.systemPrompt, tools: tools))
                    }
                    XCTAssertNil(engine.liveAgentContinuationSessionID, label)
                    let next = try await pass(nextPrompt, engine: engine, tape: tape)
                    let reference = try await cold(nextPrompt, carriesModelState: true)
                    XCTAssertEqual(next.metrics.reusedPrefixTokens, 0, label)
                    XCTAssertNotEqual(next.metrics.sessionID, retainedSession, label)
                    try assertExact(next, prompt: nextPrompt)
                    XCTAssertEqual(next.tokens, reference.tokens, label)
                    XCTAssertEqual(next.steps.last?.after, reference.steps.last?.after, label)
                    await engine.unload()
                } catch {
                    await engine.finishAgentPass(cancel: true)
                    await engine.unload()
                    throw error
                }
            }
        }
    }
}

extension MLXHybridContinuationStateTests {
    @MainActor
    func testSoftInterruptedHybridPassKeepsEarlierPrefixAndMatchesColdTail() async throws {
        try await withDeterministicMemory { [self] in
            let prompt = Array(1...24)
            let (engine, tape) = fixture()
            let capture = AgentPassCapture()
            do {
                try await AgentPassScope.$current.withValue(capture) {
                    for try await event in try await stream(prompt, engine: engine, maximum: 64) {
                        if case .chunk(let text) = event, !text.isEmpty {
                            capture.request()
                            await engine.finishAgentPass(cancel: true)
                            break
                        }
                    }
                }
                await engine.finishAgentPass(cancel: true)
                XCTAssertTrue(capture.wasRequested)
                let tail = prompt + Array(90...101)
                let warm = try await pass(tail, engine: engine, tape: tape)
                let fresh = try await cold(tail)
                XCTAssertEqual(warm.tokens, fresh.tokens)
                XCTAssertEqual(warm.steps.last?.after, fresh.steps.last?.after)
                XCTAssertEqual(warm.metrics.reusedPrefixTokens, 20,
                    "The fixture's exact evaluated prompt checkpoint must remain reusable")
                await engine.unload()
            } catch { await engine.finishAgentPass(cancel: true); await engine.unload(); throw error }
        }
    }

    @MainActor
    func testSoftInterruptedHybridPrefillAndDecodeRestoreExactCacheAndModelState() async throws {
        try await withDeterministicMemory { [self] in
            for carriesState in [false, true] {
                for duringPrefill in [true, false] {
                    let (engine, tape) = fixture(carriesModelState: carriesState)
                    let prompt = Array(1...80), capture = AgentPassCapture(), interrupt = HybridFixtureInterrupt()
                    do {
                        _ = try await pass(Array(1...24), engine: engine, tape: tape)
                        let start = tape.snapshot().count
                        tape.observe { step in
                            let isTarget = duringPrefill
                                ? step.tokens.count > 1 && step.before.attentionOffset >= 20 && step.after.attentionOffset < prompt.count
                                : step.tokens.count == 1 && step.before.attentionOffset >= prompt.count
                            guard isTarget, interrupt.trigger(step, capture: capture) else { return }
                            // Cancel the current producer at its evaluated boundary
                            // as well as the consuming pass; neither may run ahead.
                            withUnsafeCurrentTask { $0?.cancel() }
                        }
                        let task = Task { @MainActor in
                            var chunks = 0
                            do {
                                try await AgentPassScope.$current.withValue(capture) {
                                    for try await event in try await stream(prompt, engine: engine, maximum: 64) {
                                        if case .chunk(let text) = event, !text.isEmpty { chunks += 1 }
                                    }
                                }
                            } catch { if !(error is CancellationError) { throw error } }
                            return chunks
                        }
                        interrupt.bind { task.cancel() }
                        let chunks = try await task.value
                        await engine.finishAgentPass(cancel: true)
                        tape.observe(nil)
                        XCTAssertFalse(Task.isCancelled); XCTAssertTrue(capture.wasRequested)
                        let trigger = try XCTUnwrap(interrupt.triggered)
                        let stoppedSteps = Array(tape.snapshot().dropFirst(start))
                        if duringPrefill {
                            XCTAssertEqual(chunks, 0)
                            XCTAssertLessThan(trigger.after.attentionOffset, prompt.count)
                        } else {
                            XCTAssertEqual(trigger.before.attentionOffset, prompt.count)
                            XCTAssertEqual(stoppedSteps.filter { $0.tokens.count == 1 && $0.before.attentionOffset >= prompt.count }.count, 1)
                        }
                        let tail = prompt + Array(90...101)
                        let warm = try await pass(tail, engine: engine, tape: tape)
                        let fresh = try await cold(tail, carriesModelState: carriesState)
                        let retained = duringPrefill ? 20 : 76
                        XCTAssertEqual(warm.metrics.reusedPrefixTokens, retained)
                        XCTAssertEqual(capture.cacheRetention, "native_validated_prefix retainedPrefixTokens=\(retained)")
                        let measuredTextTokens = await engine.retainedAgentTextTokenCount("21 34 55")
                        XCTAssertEqual(measuredTextTokens, HybridFixtureTokenizer().encode(text: "21 34 55", addSpecialTokens: false).count)
                        XCTAssertEqual(warm.steps.first?.before.attentionOffset, retained)
                        XCTAssertEqual(warm.steps.first?.before.consumed, retained)
                        XCTAssertEqual(warm.steps.first?.before.attentionTokens, Array(prompt.prefix(retained)))
                        if carriesState {
                            XCTAssertEqual(warm.steps.first?.receivedModelState?.consumed, retained)
                            XCTAssertEqual(warm.steps.first?.receivedModelState?.recurrent, HybridFixtureModel.accumulated(Array(prompt.prefix(retained))))
                        }
                        try assertExact(warm, prompt: tail)
                        XCTAssertEqual(warm.tokens, fresh.tokens)
                        XCTAssertEqual(warm.steps.last?.after, fresh.steps.last?.after)
                        XCTAssertEqual(warm.steps.last?.returnedModelState, fresh.steps.last?.returnedModelState)
                        await engine.unload()
                    } catch {
                        tape.observe(nil); await engine.finishAgentPass(cancel: true); await engine.unload(); throw error
                    }
                }
            }
        }
    }
}

extension MLXAgentCacheReuseTests {
    func testSoftAttentionPrefixUsesOnlyEvaluatedPositionsAndRejectsUnrewindableState() throws {
        let first = KVCacheSimple(), second = KVCacheSimple()
        append(4, to: first); append(6, to: second)
        let box = QwenContinuationBox(sessionID: UUID(), cache: [first, second], promptTokens: Array(0..<10), fingerprint: fingerprint)
        XCTAssertTrue(box.retainSoftInterruptedPrefix())
        XCTAssertTrue((box.cache[0] as? KVCacheSimple) === first); XCTAssertTrue((box.cache[1] as? KVCacheSimple) === second)
        XCTAssertEqual(box.promptTokens, Array(0..<4))
        XCTAssertEqual(box.cache.map(\.offset), [4, 4])
        let cold = QwenContinuationBox(sessionID: UUID(), cache: [KVCacheSimple()], promptTokens: [1, 2], fingerprint: fingerprint)
        XCTAssertFalse(cold.retainSoftInterruptedPrefix())
        let rotating = RotatingKVCache(maxSize: 4, keep: 0); append(6, to: rotating)
        let unavailable = QwenContinuationBox(sessionID: UUID(), cache: [rotating], promptTokens: [1, 2, 3, 4], fingerprint: fingerprint)
        XCTAssertFalse(unavailable.retainSoftInterruptedPrefix()); XCTAssertEqual(rotating.offset, 6)
    }
}

@MainActor
final class AgentFinishedContextOwnershipTests: XCTestCase {
    func testFinishedContextReleasesRunOnlyCallbacksAndConsumesReviewOnce() async {
        weak var finished: ChatRunContext?
        var reviews = 0
        var review: (@MainActor () async -> Void)?
        do {
            let context = ChatRunContext(thread: ChatThread())
            finished = context
            context.takeRepetitionInstruction = { _ = context.thread; return nil }
            context.acknowledgeRepetitionInstruction = { _ = context.thread }
            context.agentMemoryReview = { reviews += 1 }
            context.releaseFinishedRunCallbacks()
            review = context.takeAgentMemoryReview()
            XCTAssertNil(context.takeAgentMemoryReview())
            XCTAssertNil(context.takeRepetitionInstruction)
            XCTAssertNil(context.acknowledgeRepetitionInstruction)
        }
        XCTAssertNil(finished)
        await review?()
        review = nil
        XCTAssertEqual(reviews, 1)
    }
}

extension MLXHybridContinuationStateTests {
    @MainActor
    func testLargeTranscriptStaysIdleAfterAnswerAndFollowUpReusesTheNativeCheckpoint() async throws {
        try await withDeterministicMemory { [self] in
            let (engine, tape) = fixture(carriesModelState: true)
            let store = try ChatStore(unavailableReason: "Isolated native post-answer work fixture")
            let thread = try store.createThread(mode: .temporary)
            thread.agentMode = true; thread.projectMemoryEnabled = false
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            runtime.bindStructuredMemory(StructuredMemoryCoordinator(store: store) {})
            let controller = ChatController(persistence: store.persistence)
            let prompt = Array(repeating: Array(1...24), count: 512).flatMap { $0 }
            XCTAssertEqual(prompt.count, 12_288)
            @MainActor func run(_ input: [Int], engine: LLMEngine, tape: HybridFixtureTape) async throws -> Pass {
                let start = tape.snapshot().count
                let stream = try await engine.fullHistoryAgentPassStream(system: "hybrid state fixture",
                    messages: [.user(input.map(String.init).joined(separator: ","))], tools: [],
                    parameters: .init(maxTokens: 3, temperature: 0, prefillStepSize: 512),
                    thinkingEnabled: false, reasoningStrength: .none)
                var text = ""
                for try await event in stream { if case .chunk(let chunk) = event { text += chunk } }
                await engine.finishAgentPass(cancel: false)
                return Pass(tokens: HybridFixtureTokenizer().encode(text: text, addSpecialTokens: false),
                    metrics: try XCTUnwrap(engine.lastQwenPassMetrics), steps: Array(tape.snapshot().dropFirst(start)))
            }
            do {
                let first = try await run(prompt, engine: engine, tape: tape)
                try assertExact(first, prompt: prompt)
                let session = try XCTUnwrap(engine.liveAgentContinuationSessionID)
                let callsAtAnswer = tape.snapshot().count
                let start = ContinuousClock.now
                await controller.reviewAgentMemory(system: "hybrid state fixture",
                    messages: [.user(prompt.map(String.init).joined(separator: ",")),
                               .assistant(HybridFixtureTokenizer().decode(tokenIds: first.tokens, skipSpecialTokens: false))],
                    tools: [], settings: ChatRunSettings(thread: thread), runtime: runtime,
                    chat: thread.runtimeDescriptor.identity)
                let finishSeconds = ContextInspectionRecorder.seconds(start.duration(to: .now))
                try await Task.sleep(for: .milliseconds(100))
                XCTAssertEqual(tape.snapshot().count, callsAtAnswer, "No post-answer prefill, decode or deferred warm-up")
                XCTAssertEqual(engine.liveAgentContinuationSessionID, session)
                XCTAssertLessThan(finishSeconds, 1)
                let followPrompt = prompt + first.tokens + [30, 31]
                let warmStart = ContinuousClock.now
                let warm = try await run(followPrompt, engine: engine, tape: tape)
                let warmSeconds = ContextInspectionRecorder.seconds(warmStart.duration(to: .now))
                try assertExact(warm, prompt: followPrompt)
                XCTAssertEqual(warm.metrics.sessionID, session)
                XCTAssertGreaterThanOrEqual(warm.metrics.reusedPrefixTokens, 12_288 - 512)
                XCTAssertLessThanOrEqual(warm.metrics.newlyEvaluatedTokens, 512 + 5)
                let (referenceEngine, referenceTape) = fixture(carriesModelState: true)
                let reference: Pass
                let coldStart = ContinuousClock.now
                do {
                    reference = try await run(followPrompt, engine: referenceEngine, tape: referenceTape)
                    await referenceEngine.unload()
                } catch { await referenceEngine.finishAgentPass(cancel: true); await referenceEngine.unload(); throw error }
                let coldSeconds = ContextInspectionRecorder.seconds(coldStart.duration(to: .now))
                XCTAssertEqual(warm.tokens, reference.tokens)
                XCTAssertEqual(warm.steps.last?.after, reference.steps.last?.after)
                print("P3A_NATIVE prompt_tokens=\(prompt.count) post_answer_model_calls=\(tape.snapshot().count - callsAtAnswer - warm.steps.count) finish_seconds=\(finishSeconds) reused=\(warm.metrics.reusedPrefixTokens) evaluated=\(warm.metrics.newlyEvaluatedTokens) warm_seconds=\(warmSeconds) cold_seconds=\(coldSeconds)")
                await engine.unload()
            } catch { await engine.finishAgentPass(cancel: true); await engine.unload(); throw error }
        }
    }
}


final class N9RecurrentCheckpointTests: XCTestCase {
    func testReportedCheckpointsCrossTheStablePrefixBeforeAlignment() {
        for (count, suffix, old, divergence, fixed) in [
            (32_932, 6, 32_928, 32_926, 32_896),
            (47_236, 6, 47_232, 47_230, 47_200),
            (24_677, 6, 24_672, 24_671, 24_640),
            (26_468, 6, 26_464, 26_462, 26_432)
        ] {
            let history = Array(repeating: 7, count: count - suffix)
            let prompt = history + Array(repeating: 8, count: suffix)
            let next = history + Array(repeating: 9, count: 1_715)
            let stable = MLXPromptCheckpointPolicy.stablePrefix(prompt: prompt, withoutGenerationPrompt: history)
            XCTAssertEqual(stable, divergence)
            XCTAssertEqual((count - 1) / 32 * 32, old)
            XCTAssertFalse(MLXPromptCheckpointPolicy.restorable(tokenCount: old, cachedPrompt: prompt, prompt: next))
            let limit = MLXPromptCheckpointPolicy.checkpointLimit(stablePrefix: stable, promptCount: count, window: 32)
            XCTAssertEqual(limit, fixed)
            XCTAssertTrue(MLXPromptCheckpointPolicy.restorable(tokenCount: limit, cachedPrompt: prompt, prompt: next))
        }
    }

    func testEveryWindowResidueAndVariableSuffixStayBeforeStableTokens() {
        for window in [1, 4, 32, 512] {
            for suffix in [0, 1, 6, 12, 35] {
                for residue in 0..<window {
                    let count = 2 * window + residue
                    let stable = max(0, count - suffix)
                    let limit = MLXPromptCheckpointPolicy.checkpointLimit(stablePrefix: stable, promptCount: count, window: window)
                    XCTAssertLessThanOrEqual(limit, stable)
                    XCTAssertLessThan(limit, count)
                    XCTAssertEqual(limit % window, 0)
                }
            }
        }
        // Independently tokenized history may end in a different BPE token.
        XCTAssertEqual(MLXPromptCheckpointPolicy.stablePrefix(prompt: [1, 2, 30, 4],
            withoutGenerationPrompt: [1, 2, 3]), 2)
        XCTAssertEqual(MLXPromptCheckpointPolicy.checkpointLimit(stablePrefix: 0, promptCount: 100, window: 32), 0)
    }

    @MainActor
    func testRun103SizedHybridPassReusesStableCheckpointAndEvaluates1745Tokens() async throws {
        try await withDeterministicMemory(timeout: 120) {
            let suffix = [81, 82, 83, 84, 85, 86]
            let tape = HybridFixtureTape(recordsAttentionTokens: false)
            let engine = LLMEngine()
            engine._installChatContainerForTesting(ModelContainer(context: .init(
                configuration: .init(id: "n9-run103-hybrid"),
                model: HybridFixtureModel(tape: tape, carriesModelState: true),
                processor: HybridFixtureProcessor(generationSuffix: suffix), tokenizer: HybridFixtureTokenizer())))
            @MainActor func pass(_ history: [Int]) async throws -> QwenPassMetrics {
                let stream = try await engine.fullHistoryAgentPassStream(system: "n9 fixture",
                    messages: [.user(history.map(String.init).joined(separator: ","))], tools: [],
                    parameters: GenerateParameters(maxTokens: 3, temperature: 0, prefillStepSize: 32),
                    thinkingEnabled: false, reasoningStrength: .none)
                for try await _ in stream {}
                await engine.finishAgentPass(cancel: false)
                return try XCTUnwrap(engine.lastQwenPassMetrics)
            }
            do {
                let history = Array(repeating: 7, count: 32_926)
                let first = try await pass(history)
                XCTAssertEqual(first.logicalPromptTokens, 32_932)
                XCTAssertEqual(engine.completedPromptCost?.checkpointTokens, 32_896)
                let start = tape.snapshot().count
                let next = history + Array(repeating: 9, count: 1_709)
                let second = try await pass(next)
                XCTAssertEqual(second.logicalPromptTokens, 34_641)
                XCTAssertEqual(second.reusedPrefixTokens, 32_896, second.line)
                XCTAssertEqual(second.newlyEvaluatedTokens, 1_745, second.line)
                let step = try XCTUnwrap(tape.snapshot().dropFirst(start).first)
                XCTAssertEqual(step.before.consumed, 32_896)
                XCTAssertEqual(step.before.attentionOffset, 32_896)
                XCTAssertEqual(step.before.recurrent, HybridFixtureModel.accumulated(Array(next.prefix(32_896))))
                XCTAssertEqual(step.receivedModelState?.consumed, 32_896)
                XCTAssertEqual(step.receivedModelState?.recurrent, step.before.recurrent)
                XCTAssertEqual(tape.snapshot().dropFirst(start).reduce(0) { $0 + $1.tokens.count }, 1_748,
                    "Only the uncached suffix plus three decode tokens may reach the model")
                await engine.unload()
            } catch {
                await engine.finishAgentPass(cancel: true)
                await engine.unload()
                throw error
            }
        }
    }
}

extension N9RecurrentCheckpointTests {
    @MainActor
    func testNativeChatExcludesTheSameProvisionalSuffix() async throws {
        try await withDeterministicMemory {
            let engine = LLMEngine(), tape = HybridFixtureTape()
            let suffix = [81, 82, 83, 84, 85, 86]
            engine._installChatContainerForTesting(ModelContainer(context: .init(
                configuration: .init(id: "n9-chat-hybrid"), model: HybridFixtureModel(tape: tape, carriesModelState: true),
                processor: HybridFixtureProcessor(generationSuffix: suffix), tokenizer: HybridFixtureTokenizer())))
            do {
                for (index, history) in [Array(repeating: 7, count: 62), Array(repeating: 7, count: 62) + [9, 10, 11]].enumerated() {
                    let stream = try await engine.fullHistoryChatPassStream(system: "n9 chat",
                        messages: [.user(history.map(String.init).joined(separator: ","))],
                        parameters: GenerateParameters(maxTokens: 3, temperature: 0, prefillStepSize: 32),
                        thinkingEnabled: false, reasoningStrength: .none)
                    for try await _ in stream {}
                    await engine.finishAgentPass(cancel: false)
                    if index == 0 { XCTAssertEqual(engine.completedPromptCost?.checkpointTokens, 32) }
                    else {
                        XCTAssertEqual(engine.lastQwenPassMetrics?.reusedPrefixTokens, 32)
                        XCTAssertEqual(engine.lastQwenPassMetrics?.newlyEvaluatedTokens, 39)
                    }
                }
                await engine.unload()
            } catch {
                await engine.finishAgentPass(cancel: true); await engine.unload(); throw error
            }
        }
    }

    func testStableHybridCheckpointSpillsAndRestoresWithExactRecurrentAndModelState() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("n9-spill-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let store = AgentPromptCacheStore(rootURL: root)
        let identity = AgentPromptCacheIdentity(chatID: UUID(), taskID: UUID(), modelPath: "/fixture/n9",
            modelFingerprint: "n9", templateSHA256: "n9", settings: [:])
        let model = HybridFixtureModel(tape: HybridFixtureTape(), carriesModelState: true)
        let history = Array(repeating: 7, count: 62), suffix = [81, 82, 83, 84, 85, 86]
        let prompt = history + suffix
        let target = MLXPromptCheckpointPolicy.checkpointLimit(stablePrefix: history.count, promptCount: prompt.count, window: 32)
        let cache = model.newCache(parameters: nil)
        var saved: MLXPromptCheckpoint?
        _ = try MLXCancellablePrefill.run(tokens: prompt, preparedShape: [prompt.count], model: model, cache: cache,
            windowSize: 32, alignCheckpointToWindow: true, boundary: { evaluated, state in
                if evaluated == target { saved = try MLXPromptCheckpoint(cache: cache, tokenCount: evaluated, state: state) }
            })
        let checkpoint = try XCTUnwrap(saved)
        XCTAssertEqual(cache[1].offset, 64, "The live prefill has already crossed into the provisional suffix")
        let exported = try checkpoint.exportedCache(from: cache)
        _ = try store.save(cache: exported, state: checkpoint.state, prefixTokens: Array(prompt.prefix(target)),
            identity: identity, ticket: store.beginSnapshot(chatID: identity.chatID))
        let next = history + [9, 10, 11] + suffix
        let candidate = try XCTUnwrap(store.inspect(identity: identity, promptTokens: next))
        XCTAssertEqual(candidate.tokenCount, 32)
        let restored = try store.load(candidate)
        let remaining = MLXArray(next.dropFirst(target).map(Int32.init))
        let warm = model(LMInput.Text(tokens: remaining), cache: restored.cache, state: restored.state)
        let coldCache = model.newCache(parameters: nil)
        let cold = model(LMInput.Text(tokens: MLXArray(next.map(Int32.init))), cache: coldCache, state: nil)
        XCTAssertEqual(warm.logits.asArray(Float.self), cold.logits.asArray(Float.self))
        XCTAssertEqual(restored.cache[0].state.map { $0.asArray(Int32.self) }, coldCache[0].state.map { $0.asArray(Int32.self) })
        XCTAssertEqual(warm.state?[HybridFixtureModel.recurrentKey], cold.state?[HybridFixtureModel.recurrentKey])
        XCTAssertEqual(warm.state?[HybridFixtureModel.consumedKey], next.count)
    }
}

final class N9CheckpointAdvancementTests: XCTestCase {
    func testRun104OldTailCallbackOmitsTheRequestedCheckpoint() throws {
        let reused = 32_256, count = 629, target = 512
        let model = HybridFixtureModel(tape: HybridFixtureTape(recordsAttentionTokens: false), carriesModelState: true)
        var cache = model.newCache(parameters: nil)
        let seed = model(LMInput.Text(tokens: MLXArray(Array(repeating: Int32(7), count: reused))), cache: cache, state: nil)
        var boundaries: [Int] = []
        let remainder = try MLXCancellablePrefill.runMutable(tokens: Array(repeating: 9, count: count), preparedShape: [count],
            model: model, cache: &cache, state: seed.state, windowSize: 512, alignCheckpointToWindow: true,
            maximumTailTokens: { 32 }, preparePiece: { _, count, _ in min(32, count) },
            boundary: { _, evaluated, _ in boundaries.append(evaluated) })
        XCTAssertFalse(boundaries.contains(target), "Negative control: the old tail condition suppresses this boundary")
        XCTAssertEqual(reused + count - remainder.tokens.count, 32_864)
        XCTAssertGreaterThan(reused + count - remainder.tokens.count, 32_768)
    }

    func testRequestedBoundarySplits1024TokenPiecesAndIteratorRemainders() async throws {
        for asynchronous in [false, true] {
            for aligned in [false, true] {
                for reused in [31_744, 32_256] { // 0 and 512 modulo 1024
                    for count in [300, 512, 513, 629, 1_024, 1_536, 2_721, 3_350, 4_637, 6_788, 7_000] {
                        for capped in [false, true] {
                            let model = HybridFixtureModel(tape: HybridFixtureTape(recordsAttentionTokens: false),
                                carriesModelState: true, defersShortPrefill: true)
                            var cache = model.newCache(parameters: nil)
                            let prefix = Array(repeating: 7, count: reused)
                            let seed = model(LMInput.Text(tokens: MLXArray(prefix.map(Int32.init))), cache: cache, state: nil)
                            let tokens = Array(repeating: 9, count: count)
                            let stable = reused + count - 6
                            let limit = MLXPromptCheckpointPolicy.checkpointLimit(stablePrefix: stable,
                                promptCount: reused + count, window: 512)
                            let relative = limit > reused ? limit - reused : nil
                            var snapshot = try MLXPromptCheckpoint(cache: cache, tokenCount: reused, state: seed.state)
                            var observed: [Int] = []
                            let boundary: ([KVCache], Int, LMOutput.State?) throws -> Void = { cache, evaluated, state in
                                observed.append(evaluated)
                                if reused + evaluated == limit, limit > reused {
                                    snapshot = try MLXPromptCheckpoint(cache: cache, tokenCount: limit, state: state)
                                }
                            }
                            let remainder: MLXCancellablePrefill.Remainder
                            if asynchronous {
                                remainder = try await MLXCancellablePrefill.runMutableAsync(tokens: tokens, preparedShape: [count],
                                    model: model, cache: &cache, state: seed.state, windowSize: 512,
                                    alignCheckpointToWindow: aligned, checkpointTokenCount: relative,
                                    maximumTailTokens: { capped ? 32 : Int.max },
                                    preparePiece: { _, count, _ in capped ? min(32, count) : count }, boundary: boundary)
                            } else {
                                remainder = try MLXCancellablePrefill.runMutable(tokens: tokens, preparedShape: [count],
                                    model: model, cache: &cache, state: seed.state, windowSize: 512,
                                    alignCheckpointToWindow: aligned, checkpointTokenCount: relative,
                                    maximumTailTokens: { capped ? 32 : Int.max },
                                    preparePiece: { _, count, _ in capped ? min(32, count) : count }, boundary: boundary)
                            }
                            let label = "async=\(asynchronous) aligned=\(aligned) reused=\(reused) count=\(count) capped=\(capped)"
                            if let relative {
                                let finalAtTarget = count - remainder.tokens.count == relative
                                XCTAssertEqual(observed.filter { $0 == relative }.count + (finalAtTarget ? 1 : 0), 1, label)
                                if finalAtTarget {
                                    snapshot = try MLXPromptCheckpoint(cache: cache, tokenCount: limit, state: remainder.state)
                                }
                                XCTAssertEqual(snapshot.tokenCount, limit, label)
                                let restored = try snapshot.restoredCache(from: cache)
                                XCTAssertEqual(restored[1].offset, limit, label)
                                XCTAssertEqual(snapshot.state?[HybridFixtureModel.consumedKey], limit, label)
                                let next = prefix + tokens.dropLast(6) + Array(repeating: 11, count: 300)
                                let evaluated = next.count - snapshot.tokenCount
                                XCTAssertEqual(evaluated, stable - limit + 300, label)
                                XCTAssertLessThan(evaluated, 812, label)
                                let beforeWarm = model.tape.snapshot().count
                                let output = model(LMInput.Text(tokens: MLXArray(next.dropFirst(limit).map(Int32.init))),
                                    cache: restored, state: snapshot.state)
                                XCTAssertEqual(model.tape.snapshot().dropFirst(beforeWarm).reduce(0) { $0 + $1.tokens.count }, evaluated, label)
                                XCTAssertEqual(output.state?[HybridFixtureModel.consumedKey], next.count, label)
                                XCTAssertEqual(output.state?[HybridFixtureModel.recurrentKey], HybridFixtureModel.accumulated(next), label)
                            } else { XCTAssertEqual(snapshot.tokenCount, reused, label) }
                            XCTAssertFalse(remainder.tokens.isEmpty, label)
                        }
                    }
                }
            }
        }
    }

    func testRequestedCheckpointBoundaryCanCancelBeforeAnyLaterToken() async throws {
        let model = HybridFixtureModel(tape: HybridFixtureTape(recordsAttentionTokens: false), carriesModelState: true)
        let cache = model.newCache(parameters: nil)
        enum Stop: Error { case atCheckpoint }
        XCTAssertThrowsError(try MLXCancellablePrefill.run(tokens: Array(repeating: 7, count: 1_629),
            preparedShape: [1_629], model: model, cache: cache, windowSize: 512,
            checkpointTokenCount: 512, boundary: { evaluated, _ in
                if evaluated == 512 { throw Stop.atCheckpoint }
            })) { XCTAssertTrue($0 is Stop) }
        XCTAssertEqual(cache[1].offset, 512)
    }
}

extension N9CheckpointAdvancementTests {
    @MainActor
    func testStablePrefixCostSurvivesCompletionArchiveAndOldRecordsRemainReadable() throws {
        let cost = ModelPassPromptCost(passID: UUID(), generation: 1, backend: .mlx,
            promptTokens: 32_885, cachedTokens: 32_256, evaluatedTokens: 629,
            checkpoint: .advanced, checkpointTokens: 32_768, stablePrefixTokens: 32_879)
        let encoded = try JSONEncoder().encode(cost)
        XCTAssertEqual(try JSONDecoder().decode(ModelPassPromptCost.self, from: encoded).stablePrefixTokens, 32_879)
        XCTAssertTrue(ChatController.agentPromptCostDiagnostic(cost).contains("stablePrefix=32879"))
        var old = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        old.removeValue(forKey: "stablePrefixTokens")
        XCTAssertNil(try JSONDecoder().decode(ModelPassPromptCost.self,
            from: JSONSerialization.data(withJSONObject: old)).stablePrefixTokens)
    }
}

private final class N9TemplatePrefixTape: @unchecked Sendable {
    struct Entry { let prompt: [Int]; let stable: Int? }
    private let lock = NSLock()
    private var entries: [Entry] = []
    func record(_ prompt: [Int]) {
        let stable = MLXPromptTemplatePrefixScope.capture?.prefix(for: prompt)
        lock.withLock { entries.append(.init(prompt: prompt, stable: stable)) }
    }
    var snapshot: [Entry] { lock.withLock { entries } }
}

private struct N9RealTemplateProcessor: UserInputProcessor {
    let tokenizer: any MLXLMCommon.Tokenizer
    let tape: N9TemplatePrefixTape
    func prepare(input: UserInput) async throws -> LMInput {
        var options = input.additionalContext ?? [:]
        options["enable_thinking"] = true; options["preserve_thinking"] = true
        let ids = try tokenizer.applyChatTemplate(messages: Qwen3VLMessageGenerator().generate(from: input),
            tools: input.tools, additionalContext: options)
        tape.record(ids)
        return LMInput(tokens: MLXArray(ids.map(Int32.init)))
    }
}

extension N9CheckpointAdvancementTests {
    func testCompletedAssistantComparisonExcludesProvisionalHistoryTokens() {
        XCTAssertEqual(MLXPromptCheckpointPolicy.stablePrefix(prompt: [1, 2, 3, 4, 5],
            withoutGenerationPrompt: [1, 2, 3], withCompletedAssistant: [1, 2, 9, 4, 5]), 2)
        let capture = MLXPromptTemplatePrefixScope.Capture(minimumPromptTokens: 0)
        capture.record(tokens: [1, 2, 3], stable: 2)
        XCTAssertEqual(capture.prefix(for: [1, 2, 4]), 0, "An auxiliary render must not authorize prepared input")
    }

    @MainActor
    func testRealTokenizerPrefixScopeCrossesNativePreparationAndRestoresTheExactNextPrefix() async throws {
        guard let path = ProcessInfo.processInfo.environment["LLMINI_N9_TOKENIZER_PATH"] else {
            throw XCTSkip("Set LLMINI_N9_TOKENIZER_PATH for tokenizer-only native fixture")
        }
        let tokenizer = try await LocalTokenizerLoader().load(from: URL(fileURLWithPath: path))
        try await withDeterministicMemory(timeout: 120) {
            let tape = N9TemplatePrefixTape(), engine = LLMEngine()
            engine._installChatContainerForTesting(ModelContainer(context: .init(configuration: .init(id: "n9-real-template-hybrid"),
                model: HybridFixtureModel(tape: HybridFixtureTape(recordsAttentionTokens: false), carriesModelState: true),
                processor: N9RealTemplateProcessor(tokenizer: tokenizer, tape: tape), tokenizer: tokenizer)))
            let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("first.swift")]), id: "call_first")
            let base: [Chat.Message] = [.user("Inspect the project. " + AgentPlanning.reminder),
                .assistant(ToolTurnReasoningCarrier.wrap("Inspect the source.", content: ""), toolCalls: [call]),
                .tool(String(repeating: "let value = 7\n", count: 400), id: call.id)]
            let nextCall = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("next.swift")]), id: "call_next")
            let next = base + [.assistant(ToolTurnReasoningCarrier.wrap("Continue inspecting.", content: ""), toolCalls: [nextCall]),
                .tool(String(repeating: "return 8\n", count: 200), id: nextCall.id), .user(AgentPlanning.missingPlanReminder)]
            var previous = 0
            do {
                for (index, chat) in [base, next].enumerated() {
                    let stream = try await engine.fullHistoryAgentPassStream(system: "Retain reasoning and inspect files.",
                        messages: chat, tools: AgentToolbox.toolSpecs,
                        parameters: GenerateParameters(maxTokens: 1, temperature: 0, prefillStepSize: 512),
                        thinkingEnabled: false, reasoningStrength: .none)
                    for try await _ in stream {}
                    await engine.finishAgentPass(cancel: false)
                    XCTAssertEqual(tape.snapshot.count, index + 1, "One processor prepare; counterfactuals stay inside the tokenizer")
                    let entry = try XCTUnwrap(tape.snapshot.last), stable = try XCTUnwrap(entry.stable)
                    let cost = try XCTUnwrap(engine.completedPromptCost)
                    XCTAssertEqual(cost.stablePrefixTokens, stable)
                    XCTAssertEqual(cost.checkpointTokens, stable / 512 * 512)
                    XCTAssertEqual(cost.cachedTokens, previous)
                    XCTAssertEqual(cost.evaluatedTokens, entry.prompt.count - previous)
                    if index > 0 { XCTAssertGreaterThan(previous, 0) }
                    previous = stable / 512 * 512
                }
                await engine.unload()
            } catch { await engine.finishAgentPass(cancel: true); await engine.unload(); throw error }
        }
    }
}
