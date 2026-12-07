import XCTest
import MLX
import MLXNN
import MLXLMCommon
@testable import LLMini

final class PromptLookupDecodingTests: XCTestCase {
    private let prompt = [0, 1, 2, 3, 9, 0, 1]

    func testSuffixUsesContextAndBacksOffAfterRejection() {
        var index = PromptLookupIndex(tokens: [0, 1, 2, 3, 9, 0, 1])
        XCTAssertEqual(index.draft(after: 2, limit: 4), [3, 9, 0, 1])
        for _ in 0..<3 { index.observe(drafted: 4, accepted: 0) }
        XCTAssertEqual(index.blockSize, 1)
        XCTAssertTrue(index.draft(after: 2, limit: 4).isEmpty)
        for _ in 0..<16 { _ = index.draft(after: 2, limit: 4) }
        XCTAssertEqual(index.draft(after: 2, limit: 4), [3])
    }

    func testGreedyAttentionTokensAndStateMatchOrdinary() throws { try parity(hybrid: false) }
    func testGreedyHybridTokensAndStateMatchOrdinary() throws { try parity(hybrid: true) }

    func testSamplingPreservesSeededTargetDraws() throws {
        try parity(hybrid: true, temperature: 0.85)
    }

    private func parity(hybrid: Bool, temperature: Float = 0) throws {
        let model = LookupFixtureModel(hybrid: hybrid)
        let parameters = GenerateParameters(maxTokens: 128, temperature: temperature, topP: 0.95, topK: 8, seed: 42)
        let referenceCache = model.newCache(parameters: parameters)
        var ordinary = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model,
            cache: referenceCache, parameters: parameters)
        var expected: [Int] = []
        while let token = ordinary.next() { expected.append(token) }
        var actualCache = model.newCache(parameters: parameters)
        var speculative = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model,
            cache: actualCache, parameters: parameters)
        speculative.enablePromptLookup(context: prompt) { caches, _ in actualCache = caches }
        var actual: [Int] = []
        while let token = speculative.next() { actual.append(token) }
        speculative.finishGeneration()
        XCTAssertEqual(actual, expected)
        XCTAssertEqual(actualCache.last?.offset, prompt.count + actual.count)
        XCTAssertEqual(actualCache.last?.state.first?.flattened().asArray(Int32.self),
                       referenceCache.last?.state.first?.flattened().asArray(Int32.self))
        XCTAssertEqual(speculative.state?[LookupFixtureModel.sum], ordinary.state?[LookupFixtureModel.sum])
        if hybrid {
            XCTAssertEqual((actualCache[0] as? MambaCache)?[0]?.item(Int.self),
                           (referenceCache[0] as? MambaCache)?[0]?.item(Int.self))
        }
        if temperature == 0 {
            let telemetry = try XCTUnwrap(speculative.speculativeDecodingTelemetry)
            XCTAssertGreaterThan(telemetry.acceptedDraftTokenCount, 0)
            XCTAssertGreaterThan(telemetry.rejectedDraftTokenCount, 0)
        }
    }

    func testStopInsideVerifiedBlockRestoresExactHybridPrefixAndIndependentSnapshot() throws {
        let model = LookupFixtureModel(hybrid: true)
        var caches = model.newCache(parameters: nil)
        var iterator = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model,
            cache: caches, parameters: .init(maxTokens: 64, temperature: 0))
        let savedPrefix = caches.map { $0.copy() }
        iterator.enablePromptLookup(context: prompt) { value, _ in caches = value }
        XCTAssertEqual(iterator.next(), 2)
        XCTAssertGreaterThan(try XCTUnwrap(iterator.speculativeDecodingTelemetry).draftTokenCount, 0)
        iterator.finishGeneration()
        XCTAssertEqual(caches.last?.offset, prompt.count + 1)
        XCTAssertEqual(caches.last?.state.first?.flattened().asArray(Int32.self).map(Int.init), prompt + [2])
        XCTAssertEqual(iterator.state?[LookupFixtureModel.sum], (prompt + [2]).reduce(0, +))
        XCTAssertEqual((caches[0] as? MambaCache)?[0]?.item(Int.self), (prompt + [2]).reduce(0, +))
        XCTAssertEqual(savedPrefix.last?.offset, prompt.count)
        XCTAssertEqual((savedPrefix[0] as? MambaCache)?[0]?.item(Int.self), prompt.reduce(0, +))
    }

    func testTaskCancellationDuringVerifiedHybridBlockRestoresUndeliveredPrefix() async throws {
        let inputTokens = prompt
        let result = try await Task.detached { () throws -> (tokens: [Int], state: Int?, recurrent: Int?, drafts: Int) in
            let model = LookupFixtureModel(hybrid: true)
            var caches = model.newCache(parameters: nil)
            var iterator = try TokenIterator(input: LMInput(tokens: MLXArray(inputTokens)), model: model,
                cache: caches, parameters: .init(maxTokens: 64, temperature: 0))
            iterator.enablePromptLookup(context: inputTokens) { value, _ in caches = value }
            // Arm after prefill; cancellation arrives inside the next block's
            // model forward, after the transaction has copied its checkpoint.
            model.cancelNextVerification = true
            let token = iterator.next()
            XCTAssertNil(token)
            XCTAssertTrue(Task.isCancelled)
            iterator.finishGeneration()
            return (caches.last?.state.first?.flattened().asArray(Int32.self).map(Int.init) ?? [],
                    iterator.state?[LookupFixtureModel.sum],
                    (caches[0] as? MambaCache)?[0]?.item(Int.self),
                    iterator.speculativeDecodingTelemetry?.draftTokenCount ?? 0)
        }.value
        XCTAssertEqual(result.tokens, prompt)
        XCTAssertEqual(result.state, prompt.reduce(0, +))
        XCTAssertEqual(result.recurrent, prompt.reduce(0, +))
        XCTAssertGreaterThan(result.drafts, 0)
    }

    func testUnknownReferenceStateRefusesSpeculationAndKeepsOrdinaryGeneration() throws {
        let model = LookupFixtureModel(hybrid: true, unsupportedState: true)
        var iterator = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model,
            parameters: .init(maxTokens: 8, temperature: 0))
        XCTAssertNil(iterator.state?.speculativeSnapshot())
        iterator.enablePromptLookup(context: prompt)
        XCTAssertNil(iterator.speculativeDecodingTelemetry)
        XCTAssertEqual(iterator.next(), 2)
        iterator.finishGeneration()
    }

    func testDiscardUndeliveredTokenRestoresOriginalPrefix() throws {
        let model = LookupFixtureModel(hybrid: true)
        var caches = model.newCache(parameters: nil)
        var iterator = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model,
            cache: caches, parameters: .init(maxTokens: 64, temperature: 0))
        iterator.enablePromptLookup(context: prompt) { value, _ in caches = value }
        _ = iterator.next()
        iterator.discardGeneratedToken()
        iterator.finishGeneration()
        XCTAssertEqual(caches.last?.offset, prompt.count)
        XCTAssertEqual(iterator.state?[LookupFixtureModel.sum], prompt.reduce(0, +))
    }

    func testQuantizedKVPolicyRefusesSpeculationBeforeThreshold() throws {
        for parameters in [
            GenerateParameters(maxTokens: 8, kvBits: 4, quantizedKVStart: 1_000_000, temperature: 0),
            GenerateParameters(maxTokens: 8, quantizedKVStart: 1_000_000, kvScheme: "affine4", temperature: 0)
        ] {
            let model = LookupFixtureModel(hybrid: false)
            var iterator = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model,
                parameters: parameters)
            iterator.enablePromptLookup(context: prompt)
            XCTAssertNil(iterator.speculativeDecodingTelemetry)
            XCTAssertEqual(iterator.next(), 2)
            iterator.finishGeneration()
        }
    }

    func testLastPositionOnlyLogitsFallBackWithoutAdvancingRejectedState() throws {
        let model = LookupFixtureModel(hybrid: true, lastPositionOnly: true)
        let parameters = GenerateParameters(maxTokens: 32, temperature: 0)
        var reference = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model, parameters: parameters)
        var expected: [Int] = []
        while let token = reference.next() { expected.append(token) }
        var actual = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model, parameters: parameters)
        actual.enablePromptLookup(context: prompt)
        var tokens: [Int] = []
        while let token = actual.next() { tokens.append(token) }
        actual.finishGeneration()
        XCTAssertEqual(tokens, expected)
        XCTAssertEqual(actual.state?[LookupFixtureModel.sum], reference.state?[LookupFixtureModel.sum])
        XCTAssertEqual(actual.speculativeDecodingTelemetry?.draftTokenCount, 0)
    }

    func testOpaqueStateAppearingDuringGenerationFallsBackWithoutErasingIt() async throws {
        let inputTokens = prompt
        let result = try await Task.detached { () throws -> Bool in
            let model = LookupFixtureModel(hybrid: true)
            var iterator = try TokenIterator(input: LMInput(tokens: MLXArray(inputTokens)), model: model,
                parameters: .init(maxTokens: 32, temperature: 0))
            iterator.enablePromptLookup(context: inputTokens)
            model.unsupportedState = true
            XCTAssertEqual(iterator.next(), 2)
            XCTAssertEqual(iterator.next(), 3)
            // The prior block's result now has opaque state. The next call
            // must use the ordinary path and never construct a nil snapshot.
            model.cancelNextForward = true
            XCTAssertNil(iterator.next())
            XCTAssertTrue(Task.isCancelled)
            iterator.finishGeneration()
            return iterator.state?[LookupFixtureModel.opaque] != nil
        }.value
        XCTAssertTrue(result)
    }
}

private final class LookupFixtureModel: Module, LanguageModel {
    let hybrid: Bool
    var unsupportedState: Bool
    let lastPositionOnly: Bool
    var cancelNextVerification = false
    var cancelNextForward = false
    static let sum = LMOutput.Key<Int>("lookup.sum")
    static let opaque = LMOutput.Key<LookupUnknownState>("lookup.opaque")
    init(hybrid: Bool, unsupportedState: Bool = false, lastPositionOnly: Bool = false) {
        self.hybrid = hybrid
        self.unsupportedState = unsupportedState
        self.lastPositionOnly = lastPositionOnly
    }
    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        hybrid ? [MambaCache(), KVCacheSimple()] : [KVCacheSimple()]
    }
    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
        .logits(consume(input.text.tokens, cache: cache, state: state))
    }
    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray {
        consume(input, cache: cache ?? [], state: nil).logits
    }
    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        consume(input.tokens, cache: cache ?? [], state: state)
    }
    private func consume(_ input: MLXArray, cache: [KVCache], state: LMOutput.State?) -> LMOutput {
        let tokens = input.flattened().asArray(Int32.self).map(Int.init)
        if cancelNextForward || (cancelNextVerification && tokens.count > 1) {
            cancelNextVerification = false
            cancelNextForward = false
            withUnsafeCurrentTask { $0?.cancel() }
        }
        let attention = cache.last as! KVCacheSimple
        let entries = MLXArray(tokens).reshaped([1, 1, tokens.count, 1])
        let updated = attention.update(keys: entries, values: entries)
        var total = state?[Self.sum] ?? 0
        var logits: [Float] = []
        for token in tokens {
            total += token
            var row = Array(repeating: Float(-2), count: 16)
            row[(token + 1) % 16] = 2
            logits += row
        }
        if let recurrent = cache.first as? MambaCache {
            recurrent[0] = MLXArray(Int32((recurrent[0]?.item(Int.self) ?? 0) + tokens.reduce(0, +)))
        }
        eval(updated.0, updated.1)
        var next = LMOutput.State()
        next[Self.sum] = total
        if unsupportedState { next[Self.opaque] = LookupUnknownState() }
        let allLogits = MLXArray(logits).reshaped([1, tokens.count, 16])
        return .init(logits: lastPositionOnly ? allLogits[0..., (-1)..., 0...] : allLogits, state: next)
    }
}

private final class LookupUnknownState { var value = 0 }

/// Tiny integer recurrent + convolution state and full-attention KV. Each mask
/// forces a different accept/reject pattern while proposals still execute a head.
final class HybridMTPDecodingTests: XCTestCase {
    override class func setUp() { super.setUp(); TestProcessRegistry.shared.install() }
    private let prompt = [2, 5, 1, 7]
    private func initialState() -> LMOutput.State {
        var state = LMOutput.State(); state[mtpEmitFlagKey] = true; return state
    }
    private func run(mask: Int, sampling: Bool = false, stop: Int = 96) throws {
        let model = HybridMTPFixture(mask: mask)
        let parameters = GenerateParameters(maxTokens: stop, temperature: sampling ? 0.8 : 0,
                                            topP: 0.95, topK: 8, repetitionPenalty: sampling ? 1.1 : nil,
                                            presencePenalty: sampling ? 0.3 : nil, frequencyPenalty: sampling ? 0.1 : nil, seed: 729)
        let expected = hybridMTPFixtureBatchedReference(prompt: prompt, mask: mask, parameters: parameters)
        var cache = model.newCache(parameters: parameters)
        let attention = cache.last as AnyObject?
        var actual = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
                                       cache: cache, state: initialState(), parameters: parameters)
        XCTAssertTrue(actual.enableMTP { cache = $0; _ = $1 })
        var tokens: [Int] = []
        while let token = actual.next() { tokens.append(token) }
        actual.finishGeneration()
        XCTAssertEqual(tokens, expected, "mask=\(mask)")
        let committed = prompt + expected
        XCTAssertEqual(cache.last?.offset, committed.count)
        XCTAssertEqual(cache.last?.state.first?.flattened().asArray(Int32.self).map(Int.init), committed)
        XCTAssertEqual((cache[0] as? MambaCache)?[0]?.item(Int.self), committed.reduce(0, +))
        XCTAssertEqual((cache[0] as? MambaCache)?[1]?.asArray(Int32.self).map(Int.init), Array(committed.suffix(3)))
        // Rejected blocks trim the same attention leaf; it is never replaced by a copy.
        XCTAssertTrue(cache.last as AnyObject? === attention, "mask=\(mask)")
        let stats = try XCTUnwrap(actual.speculativeDecodingTelemetry)
        XCTAssertGreaterThan(stats.draftModelCallCount, 0)
        if !sampling, mask == 0 { XCTAssertEqual(stats.acceptedDraftTokenCount, 0) }
        if !sampling, mask == 255 { XCTAssertEqual(stats.acceptedDraftTokenCount, stats.draftTokenCount) }
    }
    func testGreedyAndEveryEightRoundRejectionMaskRestoreRecurrentConvAndKV() throws {
        for mask in 0..<256 { try run(mask: mask) }
    }
    func testSamplingMatchesBatchedTargetReferenceWithSeededPenaltiesAndTruncation() throws {
        for mask in [0, 15, 85, 170, 255] { try run(mask: mask, sampling: true) }
    }
    func testStopAtEitherPositionAndDiscardRestoreOnlyDeliveredPrefix() throws {
        for stop in 0..<8 {
            for discard in [false, true] {
                let model = HybridMTPFixture(mask: 255)
                var cache = model.newCache(parameters: nil)
                var iterator = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
                    cache: cache, state: initialState(), parameters: .init(maxTokens: 32, temperature: 0))
                XCTAssertTrue(iterator.enableMTP { cache = $0; _ = $1 })
                var emitted: [Int] = []
                for _ in 0..<stop { emitted.append(try XCTUnwrap(iterator.next())) }
                if discard, stop > 0 { iterator.discardGeneratedToken(); emitted.removeLast() }
                iterator.finishGeneration()
                XCTAssertEqual(cache.last?.offset, prompt.count + emitted.count)
                XCTAssertEqual(cache.last?.state.first?.flattened().asArray(Int32.self).map(Int.init), prompt + emitted)
                XCTAssertEqual((cache[0] as? MambaCache)?[0]?.item(Int.self), (prompt + emitted).reduce(0, +))
                XCTAssertEqual((cache[0] as? MambaCache)?[1]?.asArray(Int32.self).map(Int.init), Array((prompt + emitted).suffix(3)))
            }
        }
    }
    func testCancellationInsideHeadAndVerificationRestoresCheckpoint() async throws {
        let prompt = prompt
        for duringHead in [true, false] {
            try await Task.detached {
                let model = HybridMTPFixture(mask: 255)
                var cache = model.newCache(parameters: nil)
                var state = LMOutput.State(); state[mtpEmitFlagKey] = true
                var iterator = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
                    cache: cache, state: state, parameters: .init(maxTokens: 32, temperature: 0))
                XCTAssertTrue(iterator.enableMTP { cache = $0; _ = $1 })
                model.cancelHead = duringHead; model.cancelVerify = !duringHead
                XCTAssertNil(iterator.next())
                XCTAssertTrue(Task.isCancelled)
                iterator.finishGeneration()
                XCTAssertEqual(cache.last?.offset, prompt.count)
                XCTAssertEqual((cache[0] as? MambaCache)?[0]?.item(Int.self), prompt.reduce(0, +))
                XCTAssertEqual((cache[0] as? MambaCache)?[1]?.asArray(Int32.self).map(Int.init), Array(prompt.suffix(3)))
            }.value
        }
    }
    func testWarmCacheAcrossTurnsMatchesColdPrefix() throws {
        let model = HybridMTPFixture(mask: 85)
        var cache = model.newCache(parameters: nil)
        var iterator = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
            cache: cache, state: initialState(), parameters: .init(maxTokens: 24, temperature: 0))
        XCTAssertTrue(iterator.enableMTP { cache = $0; _ = $1 })
        var first: [Int] = []; for _ in 0..<7 { first.append(try XCTUnwrap(iterator.next())) }
        iterator.finishGeneration()
        let suffix = [4, 2, 8]
        var warm = try TokenIterator(input: .init(tokens: MLXArray(suffix)), model: model,
            cache: cache, state: iterator.state, parameters: .init(maxTokens: 32, temperature: 0))
        XCTAssertTrue(warm.enableMTP())
        let expected = hybridMTPFixtureBatchedReference(prompt: prompt + first + suffix, mask: 85,
            parameters: .init(maxTokens: 32, temperature: 0))
        var tokens: [Int] = []
        while let t = warm.next() { tokens.append(t) }; warm.finishGeneration()
        XCTAssertEqual(tokens, expected)
    }
}

private final class HybridMTPFixture: Module, HybridMTPModel, QuantizedKVCacheSupporting {
    let mask: Int
    let shapeSensitive: Bool
    let fixedDistribution: Bool
    let quantizable: Bool
    /// A KVCacheSimple subclass cannot roll back by trimming, so its rollback
    /// keeps a copy whose whole storage admission must charge.
    let copiedAttention: Bool
    let hasMTPHead = true
    var forwardLengths: [Int] = []
    var round = 0, cancelHead = false, cancelVerify = false
    init(mask: Int, shapeSensitive: Bool = false, fixedDistribution: Bool = false, quantizable: Bool = false,
         copiedAttention: Bool = false) {
        self.quantizable = quantizable; self.copiedAttention = copiedAttention
        self.mask = mask; self.shapeSensitive = shapeSensitive; self.fixedDistribution = fixedDistribution
    }
    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        [MambaCache(), copiedAttention ? ChunkedKVCache() : KVCacheSimple()]
    }
    func newMTPCache() -> [KVCache] { [KVCacheSimple()] }
    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
        .logits(self(input.text, cache: cache, state: state))
    }
    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        self(LMInput.Text(tokens: inputs), cache: cache, state: nil).logits
    }
    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        let tokens = input.tokens.flattened().asArray(Int32.self).map(Int.init)
        forwardLengths.append(tokens.count)
        if cancelVerify { cancelVerify = false; withUnsafeCurrentTask { $0?.cancel() } }
        let recurrent = cache![0] as! MambaCache
        var total = recurrent[0]?.item(Int.self) ?? 0
        var conv = recurrent[1]?.asArray(Int32.self).map(Int.init) ?? []
        var logits: [Float] = [], hidden: [Int] = []
        for token in tokens {
            total += token; conv = Array((conv + [token]).suffix(3))
            let next = (token + total + conv.reduce(0, +)) % 16
            // Model two valid fp16 accumulation orders selected by kernel shape.
            // (2048 + 1) - 2048 == 0; (2048 - 2048) + 1 == 1.
            let a = Float16(2048), b = Float16(1), c = Float16(-2048)
            let rounding = shapeSensitive ? Int(tokens.count == 1 ? (a + b) + c : (a + c) + b) : 0
            var row = Array(repeating: Float(-3), count: 16); row[(next + rounding) % 16] = 3
            if fixedDistribution {
                row = [log(Float(0.2)), log(Float(0.3)), log(Float(0.5))] + Array(repeating: -.infinity, count: 13)
            }
            logits += row
            let padded = Array(repeating: 0, count: 3 - conv.count) + conv
            hidden += [total, padded[1], padded[2]]
        }
        recurrent[0] = MLXArray(total); recurrent[1] = MLXArray(conv); recurrent.advance(tokens.count)
        let entries = MLXArray(tokens).reshaped([1, 1, tokens.count, 1])
        let stored = quantizable ? broadcast(entries.asType(.float16), to: [1, 1, tokens.count, 64]) : entries
        if let quantized = cache!.last as? QuantizedKVCache {
            _ = quantized.updateQuantized(keys: stored, values: stored)
        } else { _ = cache!.last!.update(keys: stored, values: stored) }
        var outputState = state ?? .init()
        outputState[mtpLastHiddenStatesKey] = MLXArray(hidden).reshaped([1, tokens.count, 3])
        outputState[mtpInputTokensKey] = input.tokens
        return .init(logits: MLXArray(logits).reshaped([1, tokens.count, 16]), state: outputState)
    }
    func mtpLogits(tokens: MLXArray, hidden: MLXArray, cache: [KVCache]) -> MLXArray {
        if cancelHead { cancelHead = false; withUnsafeCurrentTask { $0?.cancel() } }
        let tokens = tokens.flattened().asArray(Int32.self).map(Int.init)
        let previous = hidden[0..., (-1)..., 0...].flattened().asArray(Int32.self).map(Int.init)
        let entry = MLXArray(tokens).reshaped([1, 1, tokens.count, 1])
        _ = cache[0].update(keys: entry, values: entry)
        var row = Array(repeating: Float(-100), count: 16)
        let predictsMatch = (mask >> (round % 8)) & 1 == 1
        round += 1
        let current = tokens.last!
        let total = previous[0] + current
        let conv = previous[1] + previous[2] + current
        let predicted = (current + total + conv) % 16
        row[fixedDistribution ? 0 : (predictsMatch ? predicted : (predicted + 1) % 16)] = 100
        return MLXArray(row).reshaped([1, 1, 16])
    }
}

final class HybridMTPExactnessTests: XCTestCase {
    override class func setUp() { super.setUp(); TestProcessRegistry.shared.install() }
    func testFP16ReductionOrderCanFlipGreedyWithIdenticalCacheAndPositions() throws {
        let model = HybridMTPFixture(mask: 255, shapeSensitive: true)
        let input = LMInput.Text(tokens: MLXArray([2, 5]))
        let blockCache = model.newCache(parameters: nil)
        let singleCache = model.newCache(parameters: nil)
        let block = model(input, cache: blockCache, state: nil).logits
        let rows = [2, 5].map { model(.init(tokens: MLXArray([$0])), cache: singleCache, state: nil).logits }
        let singles = concatenated(rows, axis: 1)
        XCTAssertNotEqual(argMax(block, axis: -1).asArray(Int32.self), argMax(singles, axis: -1).asArray(Int32.self))
        XCTAssertEqual(blockCache.map(\.metaState), singleCache.map(\.metaState))
        XCTAssertEqual(blockCache.flatMap(\.state).map { $0.flattened().asArray(Int32.self) },
                       singleCache.flatMap(\.state).map { $0.flattened().asArray(Int32.self) })
    }
    func testGreedyAndSamplingEqualBatchedReferenceWhenReductionOrderChanges() throws {
        for sampling in [false, true] {
            let model = HybridMTPFixture(mask: 85, shapeSensitive: true)
            let params = GenerateParameters(maxTokens: 64, temperature: sampling ? 0.8 : 0,
                                            topP: 0.95, repetitionPenalty: 1.1, seed: 729)
            let prompt = [2, 5, 1, 7]
            let expected = hybridMTPFixtureBatchedReference(prompt: prompt, mask: 85,
                shapeSensitive: true, parameters: params)
            var state = LMOutput.State(); state[mtpEmitFlagKey] = true
            var mtp = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
                state: state, parameters: params)
            XCTAssertTrue(mtp.enableMTP())
            model.forwardLengths.removeAll()
            var tokens: [Int] = []
            while let t = mtp.next() { tokens.append(t) }; mtp.finishGeneration()
            XCTAssertEqual(tokens, expected)
            XCTAssertTrue(model.forwardLengths.contains(2), "The shipping verifier must batch the target")
            let stats = try XCTUnwrap(mtp.speculativeDecodingTelemetry)
            XCTAssertEqual(stats.targetModelCallCount, stats.roundCount)
            XCTAssertEqual(stats.targetVerifiedTokenCount, 2 * stats.roundCount)
        }
    }
    func testNativeQuantizedFP16ProjectionShapeDiagnostic() {
        // A real MLX primitive, independent of token/cache/processor logic.
        // Some GPU families make these bitwise equal; record rather than require
        // hardware-specific rounding. The shape-sensitive fixture above is portable.
        let w = MLXRandom.normal([512, 1024], key: MLXRandom.key(729)).asType(.float16)
        let x = MLXRandom.normal([1, 2, 1024], key: MLXRandom.key(730)).asType(.float16)
        let (q, scales, biases) = quantized(w, groupSize: 64, bits: 4)
        let block = quantizedMM(x, q, scales: scales, biases: biases, transpose: true, groupSize: 64, bits: 4)
        let singles = concatenated((0..<2).map {
            quantizedMM(x[0..., $0..<($0+1), 0...], q, scales: scales, biases: biases,
                        transpose: true, groupSize: 64, bits: 4)
        }, axis: 1)
        let error = abs(block.asType(.float32) - singles.asType(.float32)).max().item(Float.self)
        print("P7B tiny affine q4/fp16 M=2 vs M=1 maxAbsLogitError=\(error)")
        XCTAssertEqual(block.shape, singles.shape)
        XCTAssertTrue(error.isFinite)
    }
}

final class HybridMTPToggleIntegrationTests: XCTestCase {
    override class func setUp() { super.setUp(); TestProcessRegistry.shared.install() }
    func testRecognizedHeadLoadingIsIndependentOfGenerationOptIn() {
        XCTAssertTrue(AppSettings.loadsNativeMTPHead(architecture: "qwen3_5"))
        XCTAssertTrue(AppSettings.loadsNativeMTPHead(architecture: "qwen3_5_text"))
        XCTAssertTrue(AppSettings.loadsNativeMTPHead(architecture: "qwen3_5_moe"))
        XCTAssertFalse(AppSettings.loadsNativeMTPHead(architecture: "gemma4"))
        XCTAssertFalse(AppSettings.loadsNativeMTPHead(architecture: nil))
    }
    @MainActor func testExistingToggleOffOnOffUsesLoadedHeadWithoutReloadAndReportsRuntime() async throws {
        let defaults = UserDefaults.standard
        let previous = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(previous, forName: UserDefaults.argumentDomain) }
        let model = HybridMTPFixture(mask: 255, shapeSensitive: true)
        let container = MLXLMCommon.ModelContainer(context: .init(configuration: .init(id: "mtp-toggle"),
            model: model, processor: MTPToggleProcessor(), tokenizer: MTPToggleTokenizer()))
        let engine = LLMEngine()
        engine._installChatContainerForTesting(container)
        engine.beginContextInspection(runID: UUID(), threadID: UUID())
        let identity = engine._loadedContainerIdentityForTesting
        var outputs: [String] = []
        var rounds: [Int] = []
        do {
            for enabled in [false, true, false] {
                var arguments = previous; arguments[AppSettings.speculativeDecodingKey] = enabled
                defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
                XCTAssertEqual(AppSettings.speculativeDecoding, enabled)
                let stream = try await engine.fullHistoryChatPassStream(system: "MTP toggle fixture",
                    messages: [.user("2,5,1,7")], parameters: .init(maxTokens: 12, temperature: 0),
                    thinkingEnabled: false, reasoningStrength: .none)
                var text = "", telemetry: SpeculativeDecodingTelemetry?
                for try await event in stream {
                    if case .chunk(let chunk) = event { text += chunk }
                    if case .info(let info) = event { telemetry = info.speculativeDecodingTelemetry }
                }
                await engine.finishAgentPass(cancel: false)
                outputs.append(text)
                rounds.append(await container.perform { ($0.model as! HybridMTPFixture).round })
                XCTAssertEqual(engine._loadedContainerIdentityForTesting, identity)
                let pass = try XCTUnwrap(engine.contextInspection?.snapshot.passes.last)
                if enabled {
                    XCTAssertGreaterThan(telemetry?.draftModelCallCount ?? 0, 0)
                    XCTAssertEqual(pass.backend, "MLX · MTP")
                    XCTAssertGreaterThan(pass.draftedTokens ?? 0, 0)
                    XCTAssertNotNil(pass.acceptedTokens)
                } else {
                    XCTAssertEqual(telemetry?.draftModelCallCount ?? 0, 0)
                    XCTAssertEqual(pass.backend, "MLX")
                }
            }
            var plain = try TokenIterator(input: .init(tokens: MLXArray([2, 5, 1, 7])), model: model,
                parameters: .init(maxTokens: 12, temperature: 0))
            var plainTokens: [Int] = []
            while let token = plain.next() { plainTokens.append(token) }
            let tokenizer = MTPToggleTokenizer()
            XCTAssertEqual(outputs[0], tokenizer.decode(tokenIds: plainTokens, skipSpecialTokens: false))
            XCTAssertEqual(outputs[0], outputs[2])
            let batched = hybridMTPFixtureBatchedReference(prompt: [2, 5, 1, 7], mask: 255,
                shapeSensitive: true, parameters: .init(maxTokens: 12, temperature: 0))
            XCTAssertEqual(outputs[1], tokenizer.decode(tokenIds: batched, skipSpecialTokens: false))
            XCTAssertNotEqual(outputs[0], outputs[1])
            XCTAssertFalse(outputs[0].isEmpty)
            XCTAssertEqual(rounds[0], 0); XCTAssertGreaterThan(rounds[1], 0); XCTAssertEqual(rounds[1], rounds[2])
            await engine.unload()
        } catch { await engine.finishAgentPass(cancel: true); await engine.unload(); throw error }
    }
}

private struct MTPToggleProcessor: UserInputProcessor {
    func prepare(input: UserInput) async throws -> LMInput { .init(tokens: MLXArray([2, 5, 1, 7])) }
}
private struct MTPToggleTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil, eosToken: String? = nil, unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.unicodeScalars.map { Int($0.value) - 0xE000 } }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(String.UnicodeScalarView(tokenIds.compactMap { UnicodeScalar(0xE000 + $0) }))
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { decode(tokenIds: [id], skipSpecialTokens: false) }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?) throws -> [Int] { [2, 5, 1, 7] }
}

/// Independent scalar reference for the fixture's batched target distribution.
/// Rejected proposals never enter committed history; only target draws advance
/// the seeded sampler and penalty history. The final target draw stays pending.
private func hybridMTPFixtureBatchedReference(prompt: [Int], mask: Int,
    shapeSensitive: Bool = false, parameters: GenerateParameters) -> [Int] {
    var processor = parameters.processor()
    let sampler = parameters.sampler()
    processor?.prompt(MLXArray(prompt))
    func draw(_ preferred: Int) -> Int {
        var row = Array(repeating: Float(-3), count: 16); row[preferred] = 3
        let logits = MLXArray(row)[.newAxis, 0...]
        let sampled = sampler.sample(logits: processor?.process(logits: logits) ?? logits)
        processor?.didSample(token: sampled)
        return sampled.item(Int.self)
    }
    func preferred(_ history: [Int], rounded: Bool) -> Int {
        (history.last! + history.reduce(0, +) + history.suffix(3).reduce(0, +) + (rounded ? 1 : 0)) % 16
    }
    var committed = prompt
    var pending = draw(preferred(prompt, rounded: shapeSensitive && prompt.count > 1))
    var output: [Int] = [], round = 0
    while output.count < parameters.maxTokens! {
        let current = pending
        let history = committed + [current]
        let batches = output.count + 1 < parameters.maxTokens!
        let predicted = preferred(history, rounded: false)
        let proposal = ((mask >> (round % 8)) & 1) == 1 ? predicted : (predicted + 1) % 16
        pending = draw(preferred(history, rounded: shapeSensitive && batches))
        output.append(current); committed = history
        if batches {
            round += 1
            if pending == proposal {
                output.append(proposal); committed.append(proposal)
                pending = draw(preferred(committed, rounded: shapeSensitive))
            }
        }
    }
    return output
}

private final class MTPRecordingSampler: LogitSampler {
    let base: LogitSampler
    var draws: [Int] = []
    init(seed: UInt64) { base = GenerateParameters(temperature: 1, seed: seed).sampler() }
    func sample(logits: MLXArray) -> MLXArray {
        let token = base.sample(logits: logits)
        draws.append(token.item(Int.self))
        return token
    }
}

extension HybridMTPDecodingTests {
    func testSeededSamplingStatisticsPreserveTargetAndRejectionResidual() throws {
        for seed: UInt64 in [729, 730] {
            let model = HybridMTPFixture(mask: 255, fixedDistribution: true)
            let sampler = MTPRecordingSampler(seed: seed)
            var state = LMOutput.State(); state[mtpEmitFlagKey] = true
            var iterator = try TokenIterator(input: .init(tokens: MLXArray([2, 5, 1, 7])), model: model,
                state: state, processor: nil, sampler: sampler, maxTokens: 1024)
            XCTAssertTrue(iterator.enableMTP())
            var tokens: [Int] = []
            while let t = iterator.next() { tokens.append(t) }; iterator.finishGeneration()
            let stats = try XCTUnwrap(iterator.speculativeDecodingTelemetry)
            XCTAssertEqual(sampler.draws.count, tokens.count + 1, "Only target draws consume RNG")
            XCTAssertEqual(tokens, Array(sampler.draws.prefix(tokens.count)))
            for (token, probability) in [0.2, 0.3, 0.5].enumerated() {
                XCTAssertEqual(Double(tokens.filter { $0 == token }.count) / Double(tokens.count),
                    probability, accuracy: 0.05, "seed=\(seed), token=\(token)")
            }
            XCTAssertEqual(stats.acceptanceRate, 0.2, accuracy: 0.05)
            XCTAssertGreaterThan(stats.rejectedDraftTokenCount, 0)
            let residual = sampler.draws.filter { $0 != 0 }
            XCTAssertEqual(Double(residual.filter { $0 == 1 }.count) / Double(residual.count),
                0.3 / 0.8, accuracy: 0.05, "Residual is p conditioned on rejecting point-mass q(0)=1")
        }
    }
}

final class AgentMTPMemoryTests: XCTestCase {
    override class func setUp() { super.setUp(); TestProcessRegistry.shared.install() }
    private let prompt = [2, 5, 1, 7]
    private let ample = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 64 << 30, usedPhysicalBytes: 0,
        allocatorActiveBytes: 0, allocatorCacheBytes: 0, reserveBytes: 0,
        recommendedWorkingSetBytes: 64 << 30, processFootprintBytes: 0, pressure: .normal)
    private var fingerprint: QwenStructuredContinuationPolicy.Fingerprint {
        .init(system: "fixture", toolsSignature: "", thinkingEnabled: false,
              reasoningStrength: .none, prefillWindowTokens: 32, cacheConfiguration: "off")
    }

    func testGatingAllowsTextAgentAndReportsEveryExcludedInput() {
        XCTAssertNil(MTPPassStatus.gatingReason(enabled: true, visualInput: false))
        XCTAssertEqual(MTPPassStatus.gatingReason(enabled: false, visualInput: false), .disabled)
        XCTAssertEqual(MTPPassStatus.gatingReason(enabled: false, visualInput: true), .disabled)
        XCTAssertEqual(MTPPassStatus.gatingReason(enabled: true, visualInput: true), .visualInput)
        XCTAssertEqual(MTPPassStatus.gatingReason(enabled: true, visualInput: false, architecture: "qwen4_moe"), .cacheOrState)
        XCTAssertNil(MTPPassStatus.gatingReason(enabled: true, visualInput: false, architecture: "qwen3_5"))
    }

    func testPassReasonSurvivesMetricsAndEvidenceRoundTrip() throws {
        var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX")
        let capability = MTPPackageCapability(evidence: .declaredWithMatchingWeights,
            configuredLayers: 1, matchedLayers: [0], tensorCount: 29, separateHead: false, runtimeLoaded: false)
        for status: MTPPassStatus in [.disabled, .visualInput, .cacheOrState, .ready, .memoryBudget, .unavailable(capability)] {
            pass.mtpStatus = status
            let metric = try JSONDecoder().decode(GenerationPassMetrics.self,
                from: JSONEncoder().encode(GenerationPassMetrics(pass)))
            XCTAssertEqual(metric.mtpStatus, status)
            XCTAssertEqual(ContextEvidenceReceipt(metric: metric, context: pass).context?.mtpStatus, status)
        }
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(GenerationPassMetrics(pass))) as? [String: Any])
        object.removeValue(forKey: "mtpStatus")
        XCTAssertNil(try JSONDecoder().decode(GenerationPassMetrics.self,
            from: JSONSerialization.data(withJSONObject: object)).mtpStatus, "Older archives remain readable")
    }

    func testMemoryReplacementOnlyAfterAllVerifiedTokensAreDeliveredSyncAndAsync() async throws {
        for asynchronous in [false, true] {
            let model = HybridMTPFixture(mask: 255, quantizable: true)
            var state = LMOutput.State(); state[mtpEmitFlagKey] = true
            var iterator = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
                state: state, parameters: .init(maxTokens: 32, temperature: 0))
            XCTAssertTrue(iterator.enableMTP())
            var output: [Int] = [try XCTUnwrap(iterator.next())]
            XCTAssertFalse(iterator.canUpdateCacheBetweenTokens)
            var entered = false
            if asynchronous {
                let prepared = try await iterator.prepareCacheForNextTokenAsync { _ in entered = true }
                XCTAssertFalse(prepared)
            } else { XCTAssertFalse(iterator.prepareCacheForNextToken { _ in entered = true }) }
            XCTAssertFalse(entered, "Memory decisions must never enter a partially delivered block")
            output.append(try XCTUnwrap(iterator.next()))
            XCTAssertTrue(iterator.canUpdateCacheBetweenTokens)
            var saved: [KVCache] = []
            let convert: (inout [KVCache]) throws -> Void = { cache in
                saved = cache.map { $0.copy() }
                XCTAssertEqual(cache.last?.offset, self.prompt.count + output.count)
                XCTAssertEqual(quantizeKVCacheForMemoryRecovery(cache: &cache, bits: 8, groupSize: 64).convertedLayerCount, 1)
            }
            if asynchronous {
                let prepared = try await iterator.prepareCacheForNextTokenAsync { try convert(&$0) }
                XCTAssertTrue(prepared)
            } else { XCTAssertTrue(try iterator.prepareCacheForNextToken(convert)) }
            output.append(try XCTUnwrap(iterator.next()))
            iterator.finishGeneration() // Stop halfway through the first quantized block.
            XCTAssertEqual(iterator.state?[mtpInputTokensKey]?.size, 1)
            XCTAssertEqual((saved.first as? MambaCache)?[0]?.item(Int.self), (prompt + output.dropLast()).reduce(0, +))
            XCTAssertEqual(saved.last?.offset, prompt.count + output.count - 1)
            var actual: [KVCache] = []
            XCTAssertTrue(iterator.prepareCacheForNextToken { actual = $0 })
            XCTAssertTrue(actual.last is QuantizedKVCache)
            XCTAssertEqual(actual.last?.offset, prompt.count + output.count)
            XCTAssertEqual((actual.first as? MambaCache)?[0]?.item(Int.self), (prompt + output).reduce(0, +))
        }
    }

    func testGuardedIteratorDefersMemorySamplingAndConversionAcrossBufferedToken() async throws {
        for asynchronous in [false, true] {
            let model = HybridMTPFixture(mask: 255, quantizable: true)
            var state = LMOutput.State(); state[mtpEmitFlagKey] = true
            var base = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
                state: state, parameters: .init(maxTokens: 16, temperature: 0))
            let live = QwenContinuationBox(sessionID: UUID(), cache: [], promptTokens: prompt, fingerprint: fingerprint)
            XCTAssertTrue(base.enableMTP { live.cache = $0; live.modelState = $1 })
            XCTAssertTrue(base.prepareCacheForNextToken { live.cache = $0 })
            // Quantization is requested at the first completed boundary.
            let recovery = MLXAgentMemoryRecovery(parameters: .init(kvBits: 8, temperature: 0),
                supportsQuantization: true, fallbackBytesPerToken: 512, fallbackFixedBytes: 0,
                attentionHeads: 1, reserveBytes: 0, diagnostics: nil)
            var iterator = MLXMemoryGuardedTokenIterator(base: base, recovery: recovery, live: live)
            let counter = MTPMemorySnapshotCounter()
            await MLXAgentMemoryRecovery.$snapshotProviderForTesting.withValue({ _ in counter.record(); return self.ample }) {
                let first = asynchronous ? await iterator.nextAsync() : iterator.next()
                XCTAssertNotNil(first)
                XCTAssertTrue(live.cache.last is QuantizedKVCache)
                XCTAssertFalse(iterator.base.canUpdateCacheBetweenTokens)
                let afterFirst = counter.count
                let second = asynchronous ? await iterator.nextAsync() : iterator.next()
                XCTAssertNotNil(second)
                XCTAssertEqual(counter.count, afterFirst, "No memory decision while rollback still owns the block")
                XCTAssertEqual(live.cache.count, 2, "The continuation must retain its cache during buffered delivery")
                let third = asynchronous ? await iterator.nextAsync() : iterator.next()
                XCTAssertNotNil(third)
                XCTAssertGreaterThan(counter.count, afterFirst)
            }
            iterator.finishGeneration()
            XCTAssertNil(recovery.failure)
            XCTAssertEqual(recovery.effectiveBits, 8)
            XCTAssertEqual(live.cache.last?.offset, prompt.count + 3)
        }
    }

    func testGreedyParityThroughMemoryDecisionsAndQuantizationForEveryRejectionPattern() throws {
        for mask in [0, 15, 85, 170, 255] {
            let parameters = GenerateParameters(maxTokens: 64, temperature: 0)
            let ordinaryModel = HybridMTPFixture(mask: mask, quantizable: true)
            var ordinary = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: ordinaryModel, parameters: parameters)
            var expected: [Int] = []
            while let token = ordinary.next() { expected.append(token) }
            let model = HybridMTPFixture(mask: mask, quantizable: true)
            var state = LMOutput.State(); state[mtpEmitFlagKey] = true
            var actual = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
                state: state, parameters: parameters)
            let live = QwenContinuationBox(sessionID: UUID(), cache: [], promptTokens: prompt, fingerprint: fingerprint)
            XCTAssertTrue(actual.enableMTP { live.commitSpeculativeCache($0, state: $1) })
            let promptState = actual.state
            XCTAssertTrue(try actual.prepareCacheForNextToken {
                live.cache = $0
                live.checkpoint = try MLXPromptCheckpoint(cache: $0, tokenCount: self.prompt.count, state: promptState)
            })
            let recovery = MLXAgentMemoryRecovery(parameters: .init(kvBits: 8, temperature: 0),
                supportsQuantization: true, fallbackBytesPerToken: 512, fallbackFixedBytes: 0,
                attentionHeads: 1, reserveBytes: 0, diagnostics: nil)
            var guarded = MLXMemoryGuardedTokenIterator(base: actual, recovery: recovery, live: live)
            var tokens: [Int] = []
            MLXAgentMemoryRecovery.$snapshotForTesting.withValue(ample) {
                while let token = guarded.next() { tokens.append(token) }
            }
            guarded.finishGeneration()
            XCTAssertNil(recovery.failure)
            XCTAssertEqual(tokens, expected, "Exact integer target; mask=\(mask)")
            XCTAssertEqual(live.cache.last?.offset, prompt.count + tokens.count)
            XCTAssertEqual((live.cache.first as? MambaCache)?[0]?.item(Int.self), (prompt + tokens).reduce(0, +))
            XCTAssertGreaterThan(guarded.speculativeDecodingTelemetry?.draftModelCallCount ?? 0, 0)
            let checkpoint = try XCTUnwrap(live.checkpoint, "Verified rollback and precision conversion must retain the RAM prefix")
            let restored = try checkpoint.restoredCache(from: live.cache)
            XCTAssertEqual(restored.last?.offset, prompt.count)
            XCTAssertEqual((restored.first as? MambaCache)?[0]?.item(Int.self), prompt.reduce(0, +))
            XCTAssertEqual(checkpoint.state?[mtpInputTokensKey]?.size, prompt.count)
        }
    }

    func testPeriodicAllocatorCleanupDoesNotRetireRollbackBeforeConsumerDiscard() async throws {
        let model = HybridMTPFixture(mask: 255)
        var state = LMOutput.State(); state[mtpEmitFlagKey] = true
        var base = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
            state: state, parameters: .init(maxTokens: 520, temperature: 0))
        let live = QwenContinuationBox(sessionID: UUID(), cache: [], promptTokens: prompt, fingerprint: fingerprint)
        XCTAssertTrue(base.enableMTP { live.commitSpeculativeCache($0, state: $1) })
        XCTAssertTrue(base.prepareCacheForNextToken { live.cache = $0 })
        let recovery = MLXAgentMemoryRecovery(parameters: .init(), supportsQuantization: false,
            fallbackBytesPerToken: 512, fallbackFixedBytes: 0, attentionHeads: 1, reserveBytes: 0, diagnostics: nil)
        var guarded = MLXMemoryGuardedTokenIterator(base: base, recovery: recovery, live: live)
        var emitted: [Int] = []
        try await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(ample) {
            for _ in 0..<512 {
                let token = await guarded.nextAsync()
                emitted.append(try XCTUnwrap(token))
            }
        }
        guarded.discardGeneratedToken(); emitted.removeLast()
        guarded.finishGeneration()
        XCTAssertNil(recovery.failure)
        XCTAssertEqual(live.cache.last?.offset, prompt.count + emitted.count)
        XCTAssertEqual((live.cache.first as? MambaCache)?[0]?.item(Int.self), (prompt + emitted).reduce(0, +))
    }

    func testStopDuringBoundaryMemoryWaitDoesNotStartATransactionOrLosePromptCheckpoint() async throws {
        let prompt = prompt, fingerprint = fingerprint
        let result = try await Task.detached { () throws -> Bool in
            let model = HybridMTPFixture(mask: 255)
            var state = LMOutput.State(); state[mtpEmitFlagKey] = true
            var base = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
                state: state, parameters: .init(maxTokens: 16, temperature: 0))
            let live = QwenContinuationBox(sessionID: UUID(), cache: [], promptTokens: prompt, fingerprint: fingerprint)
            XCTAssertTrue(base.prepareCacheForNextToken { live.cache = $0 })
            live.checkpoint = try MLXPromptCheckpoint(cache: live.cache, tokenCount: prompt.count, state: base.state)
            XCTAssertTrue(base.enableMTP { live.commitSpeculativeCache($0, state: $1) })
            let recovery = MLXAgentMemoryRecovery(parameters: .init(), supportsQuantization: false,
                fallbackBytesPerToken: 512, fallbackFixedBytes: 0, attentionHeads: 1, reserveBytes: 0, diagnostics: nil)
            var guarded = MLXMemoryGuardedTokenIterator(base: base, recovery: recovery, live: live)
            let shortage = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 1, usedPhysicalBytes: 0,
                allocatorActiveBytes: 0, allocatorCacheBytes: 0, reserveBytes: 0,
                recommendedWorkingSetBytes: 1, processFootprintBytes: 0, pressure: .normal)
            await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(shortage) {
                await MLXAgentMemoryRecovery.$sleepForTesting.withValue({ _ in
                    withUnsafeCurrentTask { $0?.cancel() }
                    try Task.checkCancellation()
                }) {
                    let token = await guarded.nextAsync()
                    XCTAssertNil(token)
                }
            }
            guarded.finishGeneration()
            return Task.isCancelled && recovery.failure is CancellationError && model.round == 0
                && guarded.tokenCount == 0 && live.cache.last?.offset == prompt.count
                && live.checkpoint?.canRestore(from: live.cache) == true
        }.value
        XCTAssertTrue(result)
    }

    func testStoppingSpeculationAtBoundaryPreservesPendingTokenPenaltyHistoryAndSeededSampler() throws {
        for temperature: Float in [0, 0.8] {
            let parameters = GenerateParameters(maxTokens: 64, temperature: temperature, topP: 0.95,
                repetitionPenalty: 1.1, presencePenalty: 0.3, frequencyPenalty: 0.1, seed: 729)
            let plainModel = HybridMTPFixture(mask: 85, fixedDistribution: temperature > 0)
            var ordinary = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: plainModel, parameters: parameters)
            var expected: [Int] = []
            while let token = ordinary.next() { expected.append(token) }
            if temperature > 0 { XCTAssertGreaterThan(Set(expected).count, 1, "Exercise stochastic target draws") }
            let model = HybridMTPFixture(mask: 85, fixedDistribution: temperature > 0)
            var state = LMOutput.State(); state[mtpEmitFlagKey] = true
            var iterator = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
                state: state, parameters: parameters)
            XCTAssertTrue(iterator.enableMTP())
            var tokens: [Int] = []
            repeat { tokens.append(try XCTUnwrap(iterator.next())) }
            while tokens.count < 8 || !iterator.canUpdateCacheBetweenTokens
            let before = try XCTUnwrap(iterator.speculativeDecodingTelemetry)
            XCTAssertTrue(iterator.stopSpeculativeTransactions())
            XCTAssertFalse(iterator.usesSpeculativeTransactions)
            XCTAssertNil(iterator.state?[mtpEmitFlagKey])
            while let token = iterator.next() { tokens.append(token) }
            iterator.finishGeneration()
            XCTAssertEqual(tokens, expected)
            XCTAssertEqual(iterator.speculativeDecodingTelemetry, before, "Completed speculative counters exclude ordinary continuation")
        }
    }

    func testSnapshotShortageFallsBackOnceAndOrdinaryDecodingContinuesSyncAndAsync() async throws {
        for asynchronous in [false, true] {
            let model = HybridMTPFixture(mask: 255, quantizable: true, copiedAttention: true)
            var state = LMOutput.State(); state[mtpEmitFlagKey] = true
            var base = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
                state: state, parameters: .init(maxTokens: 12, temperature: 0))
            let live = QwenContinuationBox(sessionID: UUID(), cache: [], promptTokens: prompt, fingerprint: fingerprint)
            XCTAssertTrue(base.prepareCacheForNextToken { live.cache = $0 })
            XCTAssertTrue(base.enableMTP { live.commitSpeculativeCache($0, state: $1) })
            let recovery = MLXAgentMemoryRecovery(parameters: .init(), supportsQuantization: false,
                fallbackBytesPerToken: 512, fallbackFixedBytes: 0, attentionHeads: 1, reserveBytes: 0, diagnostics: nil)
            var fallbacks = 0
            var guarded = MLXMemoryGuardedTokenIterator(base: base, recovery: recovery, live: live,
                onSpeculationFallback: { fallbacks += 1 })
            let available: UInt64 = (64 << 20) + (512 << 10) + (32 << 10)
            let constrained = NativeMLXMemoryPlanner.Snapshot(physicalBytes: available, usedPhysicalBytes: 0,
                allocatorActiveBytes: 0, allocatorCacheBytes: 0, reserveBytes: 0,
                recommendedWorkingSetBytes: available, processFootprintBytes: 0, pressure: .normal)
            var tokens: [Int] = []
            await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(constrained) {
                if asynchronous { while let token = await guarded.nextAsync() { tokens.append(token) } }
                else { while let token = guarded.next() { tokens.append(token) } }
            }
            guarded.finishGeneration()
            XCTAssertEqual(tokens.count, 12)
            XCTAssertNil(recovery.failure)
            XCTAssertEqual(fallbacks, 1)
            XCTAssertFalse(guarded.base.usesSpeculativeTransactions)
            XCTAssertEqual(model.round, 0, "No head or target transaction may start without snapshot admission")
            XCTAssertEqual(live.cache.last?.offset, prompt.count + tokens.count)
        }
    }

    func testAdmissionChargesCopiedRollbackStorageButNotTrimmedAttention() throws {
        let model = HybridMTPFixture(mask: 255, quantizable: true)
        var base = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model,
            parameters: .init(maxTokens: 8, temperature: 0))
        var cache: [KVCache] = []
        XCTAssertTrue(base.prepareCacheForNextToken { cache = $0 })
        XCTAssertFalse(cache.last!.requiresCapacityGrowth(for: 2))
        let live = QwenContinuationBox(sessionID: UUID(), cache: cache, promptTokens: prompt, fingerprint: fingerprint)
        let shortage = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 1, usedPhysicalBytes: 0,
            allocatorActiveBytes: 0, allocatorCacheBytes: 0, reserveBytes: 0,
            recommendedWorkingSetBytes: 1, processFootprintBytes: 0, pressure: .normal)
        var demands: [Bool: NativeMLXMemoryPlanner.Demand] = [:]
        for speculative in [false, true] {
            let recovery = MLXAgentMemoryRecovery(parameters: .init(), supportsQuantization: false,
                fallbackBytesPerToken: 512, fallbackFixedBytes: 0, attentionHeads: 1, reserveBytes: 0, diagnostics: nil)
            recovery.decisionObserver = { receipt in
                if receipt.stage == "recheck" { demands[speculative] = receipt.demand }
            }
            try MLXAgentMemoryRecovery.$snapshotForTesting.withValue(shortage) {
                XCTAssertThrowsError(try recovery.prepare(cache: &cache, live: live,
                    maximumTokens: 2, stage: .decode, speculative: speculative))
            }
        }
        let extra = try XCTUnwrap(demands[true]).additionalCacheBytes - XCTUnwrap(demands[false]).additionalCacheBytes
        // Append-only attention is trimmed back and never copied; recurrent
        // state keeps a shared copy, so its whole storage stays charged.
        let copied = cache.filter { !$0.rollsBackSpeculationByTrim }
        XCTAssertFalse(copied.isEmpty)
        XCTAssertTrue(cache.contains { $0.rollsBackSpeculationByTrim })
        let storage = copied.reduce(0) { $0 + (($1 as? BaseKVCache)?.innerState() ?? $1.state).reduce(0) { $0 + $1.nbytes } }
        XCTAssertEqual(extra, UInt64(storage))
    }

    func testPromptLookupAlsoRunsThroughGuardedMemoryBoundaries() throws {
        let prompt = [0, 1, 2, 3, 9, 0, 1]
        let model = LookupFixtureModel(hybrid: true)
        let parameters = GenerateParameters(maxTokens: 64, temperature: 0)
        var ordinary = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model, parameters: parameters)
        var expected: [Int] = []
        while let token = ordinary.next() { expected.append(token) }
        var base = try TokenIterator(input: .init(tokens: MLXArray(prompt)), model: model, parameters: parameters)
        let live = QwenContinuationBox(sessionID: UUID(), cache: [], promptTokens: prompt, fingerprint: fingerprint)
        base.enablePromptLookup(context: prompt) { live.commitSpeculativeCache($0, state: $1) }
        XCTAssertTrue(base.prepareCacheForNextToken { live.cache = $0 })
        let recovery = MLXAgentMemoryRecovery(parameters: parameters, supportsQuantization: false,
            fallbackBytesPerToken: 512, fallbackFixedBytes: 0, attentionHeads: 1, reserveBytes: 0, diagnostics: nil)
        var guarded = MLXMemoryGuardedTokenIterator(base: base, recovery: recovery, live: live)
        var tokens: [Int] = []
        MLXAgentMemoryRecovery.$snapshotForTesting.withValue(ample) {
            while let token = guarded.next() { tokens.append(token) }
        }
        guarded.finishGeneration()
        XCTAssertEqual(tokens, expected)
        XCTAssertNil(recovery.failure)
        XCTAssertGreaterThan(guarded.speculativeDecodingTelemetry?.acceptedDraftTokenCount ?? 0, 0)
        XCTAssertEqual(live.cache.last?.offset, prompt.count + tokens.count)
    }

    @MainActor func testAgentToggleOffOnOffUsesMTPWithAdaptiveMemoryAndPersistsReason() async throws {
        try await withDeterministicMemory {
            let defaults = UserDefaults.standard
            let previous = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
            defer { defaults.setVolatileDomain(previous, forName: UserDefaults.argumentDomain) }
            let model = HybridMTPFixture(mask: 255, quantizable: true)
            let container = ModelContainer(context: .init(configuration: .init(id: "agent-mtp-fixture"),
                model: model, processor: MTPToggleProcessor(), tokenizer: MTPToggleTokenizer()))
            let engine = LLMEngine()
            engine._installChatContainerForTesting(container)
            engine.beginContextInspection(runID: UUID(), threadID: UUID())
            do {
                for enabled in [false, true, false] {
                    var arguments = previous; arguments[AppSettings.speculativeDecodingKey] = enabled
                    defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
                    let stream = try await engine.fullHistoryAgentPassStream(system: "Use the write_file tool.",
                        messages: [.user("Write a small Swift function.")], tools: [],
                        parameters: .init(maxTokens: 12, kvBits: 8, temperature: 0),
                        thinkingEnabled: false, reasoningStrength: .none)
                    for try await _ in stream { }
                    await engine.finishAgentPass(cancel: false)
                    let pass = try XCTUnwrap(engine.contextInspection?.snapshot.passes.last)
                    XCTAssertEqual(pass.mtpStatus, enabled ? .ready : .disabled)
                    XCTAssertEqual(pass.backend, enabled ? "MLX \u{00b7} MTP" : "MLX")
                    if enabled { XCTAssertGreaterThan(pass.draftedTokens ?? 0, 0) }
                }
                await engine.unload()
            } catch { await engine.finishAgentPass(cancel: true); await engine.unload(); throw error }
        }
    }
}

private final class MTPMemorySnapshotCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0
    func record() { lock.withLock { value += 1 } }
    var count: Int { lock.withLock { value } }
}

private struct N16CheckpointProcessor: UserInputProcessor {
    func prepare(input: UserInput) async throws -> LMInput {
        let count = input.prompt.description.contains("child task") ? 16 : 1_024
        return .init(tokens: MLXArray(Array(repeating: 1, count: count)))
    }
}

extension PromptLookupDecodingTests {
    @MainActor
    func testN16ParentChildParentGenerationReusesDiskCheckpointWhenRAMIsRefused() async throws {
        try await withDeterministicMemory {
            let root = TestFixtureDirectory.root.appendingPathComponent("N16Pass-\(UUID().uuidString)")
            defer { try? FileManager.default.removeItem(at: root) }
            let disk = AgentPromptCacheStore(rootURL: root)
            try await AgentPromptCacheStore.$storeForTesting.withValue(disk) {
                let model = LookupFixtureModel(hybrid: true)
                let engine = LLMEngine()
                engine._installChatContainerForTesting(ModelContainer(context: .init(configuration: .init(id: "n16-hybrid"),
                    model: model, processor: N16CheckpointProcessor(), tokenizer: MTPToggleTokenizer())))
                let identity = AgentPromptCacheIdentity(chatID: UUID(), taskID: UUID(), modelPath: "/fixture",
                    modelFingerprint: "weights", templateSHA256: "template", settings: [:])
                engine._installAgentPromptCacheForTesting(QwenContinuationBox(sessionID: UUID(), cache: [], promptTokens: [],
                    fingerprint: .init(system: "parent", toolsSignature: "", thinkingEnabled: false, reasoningStrength: .none)), identity: identity)
                func pass(_ task: String) async throws {
                    let stream = try await engine.fullHistoryAgentPassStream(system: "Stable instructions", messages: [.user(task)],
                        tools: [], parameters: .init(maxTokens: 2, temperature: 0), thinkingEnabled: false, reasoningStrength: .none)
                    for try await _ in stream { }
                    await engine.finishAgentPass(cancel: false)
                }
                do {
                    try await pass("parent task")
                    let checkpoint = try XCTUnwrap(engine.completedPromptCost?.checkpointTokens)
                    XCTAssertGreaterThan(checkpoint, 0)
                    let (_, preserved) = try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(0) {
                        try await engine.withPreservedSubagentContinuation { try await pass("child task") }
                    }
                    XCTAssertTrue(preserved.restored)
                    try await pass("parent task continued")
                    let cost = try XCTUnwrap(engine.completedPromptCost)
                    print("N16 parent-child-parent checkpointTokens=\(checkpoint) reusedTokens=\(cost.cachedTokens ?? 0)")
                    XCTAssertGreaterThanOrEqual(cost.cachedTokens ?? 0, checkpoint)
                    XCTAssertEqual(cost.promptTokens, 1_024)
                    await engine.unload()
                } catch { await engine.finishAgentPass(cancel: true); await engine.unload(); throw error }
            }
        }
    }
}
