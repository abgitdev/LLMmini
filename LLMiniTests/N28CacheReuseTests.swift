import Foundation
import XCTest
import MLX
import MLXNN
@testable import MLXLMCommon
import MLXLLM
@testable import LLMini

/// The toy Qwen 3.5 text models of `QwenHybridMTPLoaderTests`: one recurrent
/// and one attention layer, or two attention layers. Never owner weights.
private enum N28ToyModel {
    static let hybrid = #"{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":8,"num_hidden_layers":2,"intermediate_size":16,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":8,"partial_rotary_factor":0.5,"linear_num_value_heads":1,"linear_num_key_heads":1,"linear_key_head_dim":8,"linear_value_head_dim":8,"linear_conv_kernel_dim":4,"vocab_size":32,"full_attention_interval":2,"tie_word_embeddings":false}}"#

    static func make(attentionOnly: Bool) throws -> MLXLLM.Qwen35Model {
        let json = attentionOnly
            ? hybrid.replacingOccurrences(of: #""full_attention_interval":2"#, with: #""full_attention_interval":1"#)
            : hybrid
        return MLXLLM.Qwen35Model(try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: Data(json.utf8)))
    }

    /// The hybrid with an MTP head, loaded the way a package's head is.
    static func makeWithMTPHead() throws -> MLXLLM.Qwen35Model {
        let json = hybrid.replacingOccurrences(of: #""vocab_size":32"#, with: #""vocab_size":32,"mtp_num_hidden_layers":1"#)
        let configuration = try JSONDecoder().decode(MLXLLM.Qwen35Configuration.self, from: Data(json.utf8))
        let root = TestFixtureDirectory.root.appendingPathComponent("n28-mtp-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let head = QwenHybridMTPHead(.init(hiddenSize: 8, intermediateSize: 16, attentionHeads: 1, kvHeads: 1, headDim: 8,
            rmsNormEps: 1e-6, attentionBias: false, partialRotaryFactor: 0.5, ropeTheta: 100000,
            maxPositionEmbeddings: 128, ropeScaling: nil))
        var weights = Dictionary(uniqueKeysWithValues: MLXLLM.Qwen35Model(configuration).parameters().flattened())
        weights.merge(Dictionary(uniqueKeysWithValues: head.parameters().flattened().map { ("language_model.mtp." + $0.0, $0.1) })) { _, new in new }
        try save(arrays: weights, metadata: ["format": "mlx"], url: root.appendingPathComponent("model.safetensors"))
        let model = MLXLLM.Qwen35Model(configuration)
        try QwenHybridMTPRuntime.$loadHeads.withValue(true) { try loadWeights(modelDirectory: root, model: model) }
        return model
    }

    /// After the prompt's last token (31) every token is followed in the
    /// prompt by one the model is unlikely to choose next, so a prompt lookup
    /// proposes a draft there and the model rejects it.
    static func lookupBait(_ offset: Int) -> [Int] { (0..<32).flatMap { [31, $0, ($0 + offset) % 30] } }
}

/// The iterator's own record of what it has put into its cache.
final class N28FedTokenLogTests: XCTestCase {
    private func counted(_ cache: [KVCache]) -> [Int] { cache.filter { !($0 is ArraysCache) }.map(\.offset) }

    func testIteratorRecordsExactlyTheTokensItsCacheHolds() throws {
        for attentionOnly in [false, true] {
            let model = try N28ToyModel.make(attentionOnly: attentionOnly)
            var sawRejection = false
            for offset in [7, 11, 13, 17] where !sawRejection {
                let prompt = N28ToyModel.lookupBait(offset) + [30, 31]
                func iterator() throws -> TokenIterator {
                    try TokenIterator(input: .init(tokens: MLXArray(prompt.map(Int32.init))), model: model,
                        parameters: .init(maxTokens: 9, temperature: 0, prefillStepSize: 4))
                }
                var plain = try iterator()
                XCTAssertEqual(plain.fedTokens, prompt, "the whole input is evaluated by the initializer")
                var delivered: [Int] = []
                while let token = plain.next() { delivered.append(token) }
                // Ordinary decoding has evaluated a token the consumer discards (an end-of-turn token).
                plain.discardGeneratedToken()
                plain.finishGeneration()
                XCTAssertEqual(delivered.count, 9)
                XCTAssertEqual(plain.fedTokens, prompt + delivered)
                XCTAssertEqual(Set(counted(plain.cache)), [prompt.count + delivered.count], "attentionOnly=\(attentionOnly)")

                var speculative = try iterator()
                speculative.enablePromptLookup(context: prompt)
                XCTAssertTrue(speculative.usesSpeculativeTransactions)
                var verified: [Int] = []
                while let token = speculative.next() { verified.append(token) }
                // A speculative block replays without the token the consumer discards.
                speculative.discardGeneratedToken()
                speculative.finishGeneration()
                let telemetry = try XCTUnwrap(speculative.speculativeDecodingTelemetry)
                sawRejection = telemetry.draftTokenCount > telemetry.acceptedDraftTokenCount
                XCTAssertEqual(speculative.fedTokens, prompt + verified.dropLast())
                XCTAssertEqual(Set(counted(speculative.cache)), [prompt.count + verified.count - 1], "attentionOnly=\(attentionOnly)")

                // Leaving speculation mid-pass keeps the same record.
                var mixed = try iterator()
                mixed.enablePromptLookup(context: prompt)
                var first: [Int] = []
                while first.count < 3 || !mixed.canUpdateCacheBetweenTokens, let token = mixed.next() { first.append(token) }
                XCTAssertTrue(mixed.stopSpeculativeTransactions())
                var rest: [Int] = []
                while let token = mixed.next() { rest.append(token) }
                mixed.finishGeneration()
                XCTAssertEqual(mixed.fedTokens, prompt + first + rest)
                XCTAssertEqual(Set(counted(mixed.cache)), [prompt.count + first.count + rest.count])
            }
            XCTAssertTrue(sawRejection, "a draft was rejected and rolled back; attentionOnly=\(attentionOnly)")
        }
    }
}

/// Lets a test act once, inside the first decode after it is armed.
private final class N28DecodeHook: @unchecked Sendable {
    private let lock = NSLock()
    private var action: (() -> Void)?
    func arm(_ action: @escaping () -> Void) { lock.withLock { self.action = action } }
    func fire() {
        let action = lock.withLock { () -> (() -> Void)? in defer { self.action = nil }; return self.action }
        action?()
    }
}

/// One private-use scalar per token, so the generated ids can be read back
/// from the stream.
private struct N28ListTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    let hook: N28DecodeHook
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.unicodeScalars.map { Int($0.value) - 0xE000 } }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        hook.fire()
        return String(String.UnicodeScalarView(tokenIds.map { UnicodeScalar(0xE000 + $0)! }))
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { decode(tokenIds: [id], skipSpecialTokens: false) }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] { [] }
}

/// The last message lists the prompt's tokens; the generation suffix is the
/// part a stored history does not have.
private struct N28ListProcessor: UserInputProcessor {
    static let generationSuffix = [30, 31]
    func prepare(input: UserInput) async throws -> LMInput {
        guard case .chat(let messages) = input.prompt, let content = messages.last?.content else {
            throw NSError(domain: "N28Fixture", code: 1)
        }
        var tokens = content.split(separator: ",").compactMap { Int($0) }
        if input.additionalContext?["add_generation_prompt"] as? Bool != false { tokens += Self.generationSuffix }
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

private final class N28LogitTape: @unchecked Sendable {
    private let lock = NSLock()
    private var values: [[Float]] = []
    func append(_ row: [Float]) { lock.withLock { values.append(row) } }
    var rows: [[Float]] { lock.withLock { values } }
}

/// The oracle of design 4C on the toy Qwen 3.5 models of `QwenHybridMTPLoaderTests`:
/// whatever the cache kept, the logits a pass starts from must be those of a
/// cold read of the same tokens.
final class N28CacheReuseTests: XCTestCase {
    private struct Pass {
        let history: [Int]
        let generated: [Int]
        let logits: [[Float]]
        let metrics: QwenPassMetrics
        let receipt: ContextPassInspection
        /// Where the prompt checkpoint stands once the pass has finished.
        let checkpoint: Int?
    }

    @MainActor private final class Harness {
        let engine = LLMEngine()
        let decodeHook = N28DecodeHook()
        var parameters = GenerateParameters(maxTokens: 5, temperature: 0, prefillStepSize: 4)
        var system = "n28 oracle"
        init(model: any LanguageModel) {
            engine._installChatContainerForTesting(ModelContainer(context: .init(
                configuration: .init(id: "n28-oracle"), model: model,
                processor: N28ListProcessor(), tokenizer: N28ListTokenizer(hook: decodeHook))))
            engine.beginContextInspection(runID: UUID(), threadID: UUID())
        }

        /// The prompt a history becomes.
        static func prompt(_ history: [Int]) -> [Int] { history + N28ListProcessor.generationSuffix }

        func start(_ history: [Int]) async throws -> AsyncThrowingStream<Generation, Error> {
            try await engine.fullHistoryAgentPassStream(system: system,
                messages: [.user(history.map(String.init).joined(separator: ","))], tools: [],
                parameters: parameters, thinkingEnabled: false, reasoningStrength: .none)
        }

        func pass(_ history: [Int]) async throws -> Pass {
            let tape = N28LogitTape()
            let text = try await MLXPromptCheckpointPolicy.$logitsObserverForTesting.withValue({ tape.append($0) }) {
                var text = ""
                for try await event in try await start(history) {
                    if case .chunk(let chunk) = event { text += chunk }
                }
                await engine.finishAgentPass(cancel: false)
                return text
            }
            let metrics = try XCTUnwrap(engine.lastQwenPassMetrics)
            let receipt = try XCTUnwrap(engine.contextInspection?.snapshot.passes.last)
            return Pass(history: history, generated: text.unicodeScalars.map { Int($0.value) - 0xE000 },
                        logits: tape.rows, metrics: metrics, receipt: receipt,
                        checkpoint: engine.completedPromptCost?.checkpointTokens)
        }

        /// The same tokens read by an empty cache.
        func cold(_ history: [Int]) async throws -> Pass {
            engine.invalidateAllSessions()
            let reference = try await pass(history)
            XCTAssertEqual(reference.metrics.reusedPrefixTokens, 0, "the reference reads from an empty cache")
            XCTAssertEqual(reference.metrics.newlyEvaluatedTokens, reference.metrics.logicalPromptTokens)
            engine.invalidateAllSessions()
            return reference
        }
    }

    /// The largest difference between two passes' logits at their first new position.
    private func firstPositionDrift(_ a: Pass, _ b: Pass) -> Float {
        zip(a.logits.first ?? [], b.logits.first ?? []).reduce(0) { max($0, abs($1.0 - $1.1)) }
    }

    /// Equal argmax and drift within the tolerance. A real model is held to
    /// the 0.125 the visual-prefix test accepts; this toy model computes the
    /// same sums in either order to about 3e-7, so it is held to 1e-4, well
    /// below what one wrong cached token changes.
    private func assertSameLogits(_ warm: Pass, _ cold: Pass, _ label: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertFalse(warm.logits.isEmpty, label, file: file, line: line)
        XCTAssertEqual(warm.generated, cold.generated, "\(label): greedy tokens", file: file, line: line)
        XCTAssertEqual(warm.logits.count, cold.logits.count, label, file: file, line: line)
        var drift: Float = 0
        for (a, b) in zip(warm.logits, cold.logits) {
            XCTAssertEqual(a.count, b.count, label, file: file, line: line)
            XCTAssertEqual(a.indices.max(by: { a[$0] < a[$1] }), b.indices.max(by: { b[$0] < b[$1] }), "\(label): argmax", file: file, line: line)
            for (left, right) in zip(a, b) where left.isFinite && right.isFinite { drift = max(drift, abs(left - right)) }
        }
        XCTAssertLessThanOrEqual(drift, 1e-4, "\(label): drift", file: file, line: line)
    }

    @MainActor private func run(attentionOnly: Bool, keepsGenerated: Bool? = true,
                                _ body: @escaping @MainActor (Harness) async throws -> Void) async throws {
        try await run(model: try N28ToyModel.make(attentionOnly: attentionOnly), keepsGenerated: keepsGenerated, body)
    }

    /// The reuse is off unless the hidden default turns it on. These tests
    /// turn it on for their own duration; `nil` leaves the default alone.
    @MainActor private func run(model: any LanguageModel, keepsGenerated: Bool? = true,
                                _ body: @escaping @MainActor (Harness) async throws -> Void) async throws {
        let defaults = UserDefaults.standard
        let before = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(before, forName: UserDefaults.argumentDomain) }
        if let keepsGenerated {
            var arguments = before
            arguments[MLXTokenLogPolicy.key] = keepsGenerated
            defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
        }
        try await withDeterministicMemory(timeout: 120) {
            let harness = Harness(model: model)
            do { try await body(harness); await harness.engine.unload() }
            catch { await harness.engine.finishAgentPass(cancel: true); await harness.engine.unload(); throw error }
        }
    }

    private static let task = Array(1...9) + Array(1...9) + [3, 5, 7]          // 21 tokens
    private static func result(_ seed: Int, _ count: Int = 6) -> [Int] { (0..<count).map { (seed + 3 * $0) % 29 + 1 } }

    @MainActor
    func testFullMatchKeepsTheGeneratedTokensAndStartsFromColdLogits() async throws {
        for attentionOnly in [false, true] {
            try await run(attentionOnly: attentionOnly) { harness in
                let first = try await harness.pass(Self.task)
                XCTAssertEqual(first.generated.count, 5)
                XCTAssertNil(first.receipt.generatedTokenReuse, "nothing to continue on the first pass")
                // The next prompt is the previous one, what the model wrote, and a tool result.
                let cached = Harness.prompt(first.history) + first.generated
                let second = try await harness.pass(cached + Self.result(4))
                XCTAssertEqual(second.metrics.reusedPrefixTokens, cached.count, "attentionOnly=\(attentionOnly) \(second.metrics.line)")
                XCTAssertEqual(second.metrics.newlyEvaluatedTokens, 8)
                XCTAssertEqual(second.receipt.generatedTokenReuse, .init(keptTokens: 5, refusal: nil))
                XCTAssertEqual(second.receipt.previousTurn, .init(generatedTokens: 5, reproducedTokens: 5, firstDifference: .none))
                // A third pass continues from the second in the same way.
                let cachedAgain = Harness.prompt(second.history) + second.generated
                let third = try await harness.pass(cachedAgain + Self.result(11, 3))
                XCTAssertEqual(third.metrics.reusedPrefixTokens, cachedAgain.count, third.metrics.line)
                XCTAssertEqual(third.receipt.generatedTokenReuse?.keptTokens, 5)
                for warm in [second, third] {
                    self.assertSameLogits(warm, try await harness.cold(warm.history), "attentionOnly=\(attentionOnly) prompt \(warm.history.count)")
                }
                // The oracle is not blind: one different token among those kept moves the logits.
                var other = second.history
                let position = Harness.prompt(first.history).count + 1
                other[position] = other[position] == 7 ? 8 : 7
                let moved = self.firstPositionDrift(second, try await harness.cold(other))
                XCTAssertGreaterThan(moved, 1e-4, "attentionOnly=\(attentionOnly)")
            }
        }
    }

    @MainActor
    func testDivergenceInsideGeneratedTokensTrimsAttentionAndSendsAHybridBackToItsCheckpoint() async throws {
        for attentionOnly in [false, true] {
            try await run(attentionOnly: attentionOnly) { harness in
                let first = try await harness.pass(Self.task)
                var rewritten = first.generated
                rewritten[2] = rewritten[2] == 7 ? 8 : 7
                let second = try await harness.pass(Harness.prompt(first.history) + rewritten + Self.result(4))
                if attentionOnly {
                    XCTAssertEqual(second.metrics.reusedPrefixTokens, 25, "the prompt and two generated tokens: \(second.metrics.line)")
                    XCTAssertEqual(second.receipt.generatedTokenReuse, .init(keptTokens: 2, refusal: nil))
                } else {
                    XCTAssertEqual(second.metrics.reusedPrefixTokens, 20, "the prompt checkpoint, as before: \(second.metrics.line)")
                    XCTAssertEqual(second.receipt.cache, .restored)
                    XCTAssertEqual(second.receipt.generatedTokenReuse, .init(keptTokens: 0, refusal: .partialMatch))
                }
                XCTAssertEqual(second.receipt.previousTurn?.reproducedTokens, 2)
                self.assertSameLogits(second, try await harness.cold(second.history), "attentionOnly=\(attentionOnly)")
            }
        }
    }

    @MainActor
    func testDivergenceBeforeTheCheckpointIsAColdReadForAHybrid() async throws {
        for attentionOnly in [false, true] {
            try await run(attentionOnly: attentionOnly) { harness in
                let first = try await harness.pass(Self.task)
                var changed = Harness.prompt(first.history) + first.generated + Self.result(4)
                changed[5] = 28
                let second = try await harness.pass(changed)
                XCTAssertEqual(second.metrics.reusedPrefixTokens, attentionOnly ? 5 : 0, second.metrics.line)
                XCTAssertEqual(second.receipt.generatedTokenReuse?.keptTokens, 0)
                XCTAssertEqual(second.receipt.previousTurn?.firstDifference, .beforeTurn)
                self.assertSameLogits(second, try await harness.cold(second.history), "attentionOnly=\(attentionOnly)")
            }
        }
    }

    @MainActor
    func testAfterCompactionTheNewHistoryStartsItsOwnLog() async throws {
        for attentionOnly in [false, true] {
            try await run(attentionOnly: attentionOnly) { harness in
                let first = try await harness.pass(Self.task)
                let second = try await harness.pass(Harness.prompt(first.history) + first.generated + Self.result(4))
                XCTAssertEqual(second.receipt.generatedTokenReuse?.keptTokens, 5)
                // Compaction rewrites history from its first message on.
                let compacted = try await harness.pass([27, 26, 25] + Self.task + Self.result(9, 12))
                XCTAssertEqual(compacted.metrics.reusedPrefixTokens, 0, compacted.metrics.line)
                let cached = Harness.prompt(compacted.history) + compacted.generated
                let next = try await harness.pass(cached + Self.result(2))
                XCTAssertEqual(next.metrics.reusedPrefixTokens, cached.count, next.metrics.line)
                XCTAssertEqual(next.receipt.generatedTokenReuse, .init(keptTokens: 5, refusal: nil))
                for warm in [compacted, next] {
                    self.assertSameLogits(warm, try await harness.cold(warm.history), "attentionOnly=\(attentionOnly) prompt \(warm.history.count)")
                }
            }
        }
    }

    /// A hybrid moves past its checkpoint when it continues in place, so it
    /// does that only when the window boundary of this pass is still ahead.
    /// After a short tool result it is not: the pass takes the checkpoint
    /// path, and its checkpoint stays on the window boundary.
    @MainActor
    func testShortResultOnAHybridTakesTheCheckpointPathAndKeepsItsCheckpointOnAWindow() async throws {
        try await run(attentionOnly: false) { harness in
            let first = try await harness.pass(Self.task)
            XCTAssertEqual(first.checkpoint, 20)
            // A two-token result: the aligned boundary (28) is not ahead of the 28 cached tokens.
            let second = try await harness.pass(Harness.prompt(first.history) + first.generated + [4, 6])
            XCTAssertEqual(second.receipt.generatedTokenReuse, .init(keptTokens: 0, refusal: .noCheckpointBoundary))
            XCTAssertEqual(second.metrics.reusedPrefixTokens, 20, second.metrics.line)
            XCTAssertEqual(second.receipt.cache, .restored)
            XCTAssertEqual(second.checkpoint, 28, "the window boundary, never the end of the tool result")
            var rewritten = second.generated
            rewritten[0] = rewritten[0] == 7 ? 8 : 7
            let third = try await harness.pass(Harness.prompt(second.history) + rewritten + Self.result(8))
            XCTAssertEqual(third.metrics.reusedPrefixTokens, 28, third.metrics.line)
            XCTAssertEqual(third.receipt.generatedTokenReuse?.refusal, .partialMatch)
            for warm in [second, third] {
                self.assertSameLogits(warm, try await harness.cold(warm.history), "prompt \(warm.history.count)")
            }
        }
    }

    private struct Step: Equatable {
        let label: String
        let evaluated: Int?
        let checkpoint: Int?
        let generated: [Int]
        let reuse: GeneratedTokenReuse?
    }

    /// One Agent run in miniature: a long tool result, a short one, a nudge
    /// appended to the tool message the model has already read (its reply was
    /// unusable), an edited last message, compaction, a long result again, a
    /// cancelled pass and its retry. Tool messages end in two closing tokens.
    @MainActor
    private func scriptedRun(_ harness: Harness) async throws -> [Step] {
        let close = [28, 29]
        var steps: [Step] = []
        func record(_ label: String, _ history: [Int]) async throws -> Pass {
            let pass = try await harness.pass(history)
            steps.append(.init(label: label, evaluated: pass.metrics.newlyEvaluatedTokens, checkpoint: pass.checkpoint,
                               generated: pass.generated, reuse: pass.receipt.generatedTokenReuse))
            return pass
        }
        func turn(_ pass: Pass) -> [Int] { Harness.prompt(pass.history) + pass.generated }
        let start = try await record("start", Self.task)
        let long = try await record("long result", turn(start) + Self.result(4, 11) + close)
        let short = try await record("short result", turn(long) + [4] + close)
        let nudged = try await record("nudge", Array(short.history.dropLast(2)) + [9, 8, 7] + close)
        let edited = try await record("edited last message", Array(nudged.history.prefix(52)) + [5, 6, 7] + close)
        XCTAssertEqual(edited.history.count, 57)
        let compacted = try await record("compaction", [27, 26, 25] + Self.task + Self.result(9, 12) + close)
        let resumed = try await record("long result after compaction", turn(compacted) + Self.result(2, 7) + close)
        let retried = turn(resumed) + Self.result(6, 6) + close
        harness.parameters.maxTokens = 64
        var stream = try await harness.start(retried).makeAsyncIterator()
        _ = try await stream.next()
        await harness.engine.finishAgentPass(cancel: true)
        harness.parameters.maxTokens = 5
        let cancelled = harness.engine.contextInspection?.snapshot.passes.last
        steps.append(.init(label: "cancelled", evaluated: cancelled?.evaluatedTokens, checkpoint: nil, generated: [],
                           reuse: cancelled?.generatedTokenReuse))
        _ = try await record("retry after cancel", retried)
        return steps
    }

    /// The property the switch must keep: with it on, no pass reads more
    /// tokens than with it off, and every pass leaves the prompt checkpoint
    /// where the run without it leaves it.
    @MainActor
    func testScriptedRunNeverReadsMoreAndKeepsEveryCheckpointWhereItIsWithoutTheLog() async throws {
        let defaults = UserDefaults.standard
        let saved = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(saved, forName: UserDefaults.argumentDomain) }
        func keepGenerated(_ enabled: Bool) {
            var arguments = saved
            arguments[MLXTokenLogPolicy.key] = enabled
            defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
        }
        for attentionOnly in [false, true] {
            try await run(attentionOnly: attentionOnly) { harness in
                keepGenerated(false)
                let off = try await self.scriptedRun(harness)
                harness.engine.invalidateAllSessions()
                keepGenerated(true)
                let on = try await self.scriptedRun(harness)
                XCTAssertEqual(on.map(\.label), off.map(\.label))
                XCTAssertEqual(on.map(\.generated), off.map(\.generated), "the same greedy run both times")
                for (kept, plain) in zip(on, off) {
                    let label = "\(kept.label) attentionOnly=\(attentionOnly)"
                    XCTAssertLessThanOrEqual(try XCTUnwrap(kept.evaluated, label), try XCTUnwrap(plain.evaluated, label), label)
                    XCTAssertEqual(kept.checkpoint, plain.checkpoint, label)
                }
                XCTAssertLessThan(on.compactMap(\.evaluated).reduce(0, +), off.compactMap(\.evaluated).reduce(0, +),
                    "the log saves something over the run; attentionOnly=\(attentionOnly)")
                guard !attentionOnly else { return }
                XCTAssertEqual(off.map(\.evaluated), [23, 23, 13, 8, 7, 40, 20, 19, 3])
                XCTAssertEqual(on.map(\.evaluated), [23, 15, 13, 8, 7, 40, 11, 10, 3])
                XCTAssertEqual(on.map(\.checkpoint), [20, 40, 48, 52, 56, 36, 52, nil, 68])
                XCTAssertEqual(on.map { $0.reuse?.keptTokens }, [nil, 5, 0, 0, 0, 0, 5, 5, 0])
                XCTAssertEqual(on.map { $0.reuse?.refusal },
                    [nil, nil, .noCheckpointBoundary, .partialMatch, .partialMatch, .partialMatch, nil, nil, .logUnknown])
            }
        }
    }

    /// Until a physical run has measured it, the reuse is off: with no
    /// default set, or with it set to NO, a pass takes the path that existed
    /// before and its receipt carries nothing about a token log.
    @MainActor
    func testReuseIsOffUntilADefaultTurnsItOnAndLeavesNoTraceWhileOff() async throws {
        XCTAssertNil(UserDefaults.standard.object(forKey: MLXTokenLogPolicy.key), "no default is set in the test host")
        for setting in [Bool?.none, false] {
            for attentionOnly in [false, true] {
                try await run(attentionOnly: attentionOnly, keepsGenerated: setting) { harness in
                    XCTAssertFalse(MLXTokenLogPolicy.isEnabled())
                    let first = try await harness.pass(Self.task)
                    let second = try await harness.pass(Harness.prompt(first.history) + first.generated + Self.result(4))
                    // The aligned prompt prefix, or the prompt checkpoint at the same place.
                    XCTAssertEqual(second.metrics.reusedPrefixTokens, 20, second.metrics.line)
                    XCTAssertNil(first.receipt.generatedTokenReuse)
                    XCTAssertNil(second.receipt.generatedTokenReuse)
                    XCTAssertEqual(second.receipt.previousTurn, .init(generatedTokens: 5, reproducedTokens: 5, firstDifference: .none),
                        "the measurement of group A does not depend on the switch")
                    self.assertSameLogits(second, try await harness.cold(second.history), "attentionOnly=\(attentionOnly)")
                }
            }
        }
    }

    @MainActor
    func testQuantizedCacheStartsFromColdLogits() async throws {
        for attentionOnly in [false, true] {
            try await run(attentionOnly: attentionOnly) { harness in
                harness.parameters = GenerateParameters(maxTokens: 5, kvBits: 8, quantizedKVStart: 0, temperature: 0, prefillStepSize: 4)
                let first = try await harness.pass(Self.task)
                let cached = Harness.prompt(first.history) + first.generated
                let second = try await harness.pass(cached + Self.result(4))
                XCTAssertNotNil(second.receipt.generatedTokenReuse)
                if second.receipt.generatedTokenReuse?.refusal == nil {
                    XCTAssertEqual(second.metrics.reusedPrefixTokens, cached.count, second.metrics.line)
                }
                self.assertSameLogits(second, try await harness.cold(second.history), "attentionOnly=\(attentionOnly)")
            }
        }
    }

    @MainActor
    func testCancelledPassLeavesNoLogAndTheNextPassStartsFromColdLogits() async throws {
        for attentionOnly in [false, true] {
            try await run(attentionOnly: attentionOnly) { harness in
                let first = try await harness.pass(Self.task)
                let history = Harness.prompt(first.history) + first.generated + Self.result(4)
                harness.parameters.maxTokens = 64
                var stream = try await harness.start(history).makeAsyncIterator()
                _ = try await stream.next()
                await harness.engine.finishAgentPass(cancel: true)
                harness.parameters.maxTokens = 5
                let resumed = try await harness.pass(history)
                // A hybrid falls back to its checkpoint; attention without one starts again.
                XCTAssertEqual(resumed.receipt.generatedTokenReuse, attentionOnly ? nil : .init(keptTokens: 0, refusal: .logUnknown))
                // The pass after it has a proven log again.
                let cached = Harness.prompt(resumed.history) + resumed.generated
                let next = try await harness.pass(cached + Self.result(13))
                XCTAssertEqual(next.metrics.reusedPrefixTokens, cached.count, next.metrics.line)
                for warm in [resumed, next] {
                    self.assertSameLogits(warm, try await harness.cold(warm.history), "attentionOnly=\(attentionOnly) prompt \(warm.history.count)")
                }
            }
        }
    }

    @MainActor
    func testParkedAndRestoredParentStartsFromColdLogits() async throws {
        for attentionOnly in [false, true] {
            try await run(attentionOnly: attentionOnly) { harness in
                let first = try await harness.pass(Self.task)
                let parent = harness.system
                let (child, preservation) = try await harness.engine.withPreservedSubagentContinuation {
                    harness.system = "n28 child"
                    defer { harness.system = parent }
                    return try await harness.pass(Self.result(17, 14))
                }
                XCTAssertEqual(child.metrics.reusedPrefixTokens, 0, "the child has its own cache")
                XCTAssertTrue(preservation.restored)
                let second = try await harness.pass(Harness.prompt(first.history) + first.generated + Self.result(4))
                XCTAssertEqual(second.receipt.generatedTokenReuse, .init(keptTokens: first.generated.count, refusal: nil))
                XCTAssertGreaterThan(second.metrics.reusedPrefixTokens, 0, second.metrics.line)
                self.assertSameLogits(second, try await harness.cold(second.history), "attentionOnly=\(attentionOnly)")
            }
        }
    }

    /// The riskiest path: a rejected draft rolls attention back by trimming
    /// and the recurrent layer by copy and replay. The log follows both.
    @MainActor
    func testRejectedSpeculativeBlockKeepsTheLogExact() async throws {
        let defaults = UserDefaults.standard
        let saved = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(saved, forName: UserDefaults.argumentDomain) }
        var arguments = saved
        arguments[AppSettings.speculativeDecodingKey] = true
        defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
        for attentionOnly in [false, true] {
            try await run(attentionOnly: attentionOnly) { harness in
                for offset in [7, 11, 13, 17] {
                    let history = N28ToyModel.lookupBait(offset) + Self.task
                    harness.engine.invalidateAllSessions()
                    let first = try await harness.pass(history)
                    guard let drafted = first.receipt.draftedTokens, drafted > (first.receipt.acceptedTokens ?? 0) else { continue }
                    let cached = Harness.prompt(history) + first.generated
                    let second = try await harness.pass(cached + Self.result(4))
                    XCTAssertEqual(second.metrics.reusedPrefixTokens, cached.count, "attentionOnly=\(attentionOnly) \(second.metrics.line)")
                    XCTAssertEqual(second.receipt.generatedTokenReuse, .init(keptTokens: first.generated.count, refusal: nil))
                    self.assertSameLogits(second, try await harness.cold(second.history), "attentionOnly=\(attentionOnly)")
                    return
                }
                XCTFail("No variant produced a rejected draft")
            }
        }
    }

    /// The same with a trained-format head: its drafts are verified in the
    /// same transactions, and its inputs travel in the model state, which a
    /// continued pass hands to prefill without them.
    @MainActor
    func testMTPHeadDraftsKeepTheLogExactAndTheHeadStartsAgain() async throws {
        let defaults = UserDefaults.standard
        let saved = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(saved, forName: UserDefaults.argumentDomain) }
        var arguments = saved
        arguments[AppSettings.speculativeDecodingKey] = true
        defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
        try await run(model: try N28ToyModel.makeWithMTPHead()) { harness in
            let first = try await harness.pass(Self.task)
            XCTAssertEqual(first.receipt.mtpStatus, .ready)
            XCTAssertGreaterThan(first.receipt.draftedTokens ?? 0, 0)
            let cached = Harness.prompt(first.history) + first.generated
            let second = try await harness.pass(cached + Self.result(4))
            XCTAssertEqual(second.metrics.reusedPrefixTokens, cached.count, second.metrics.line)
            XCTAssertEqual(second.receipt.generatedTokenReuse, .init(keptTokens: first.generated.count, refusal: nil))
            XCTAssertEqual(second.receipt.mtpStatus, .ready, "the head is primed again by this pass's last window")
            XCTAssertGreaterThan(second.receipt.draftedTokens ?? 0, 0)
            self.assertSameLogits(second, try await harness.cold(second.history), "MTP head")
        }
    }

    /// Measuring the previous turn suspends the engine. A session invalidated
    /// in that moment must give a cold pass whose receipt says cold: the cache
    /// plan may not be made from a continuation read before the suspension.
    @MainActor
    func testSessionInvalidatedDuringTheMeasurementGivesAColdPassThatSaysSo() async throws {
        for attentionOnly in [false, true] {
            try await run(attentionOnly: attentionOnly) { harness in
                let first = try await harness.pass(Self.task)
                // A difference inside the turn: only then is its text decoded.
                var rewritten = first.generated
                rewritten[2] = rewritten[2] == 7 ? 8 : 7
                let engine = harness.engine
                harness.decodeHook.arm {
                    // The engine is suspended on the measurement; the main actor is free.
                    let done = DispatchSemaphore(value: 0)
                    Task { @MainActor in engine.invalidateAllSessions(); done.signal() }
                    done.wait()
                }
                let second = try await harness.pass(Harness.prompt(first.history) + rewritten + Self.result(4))
                XCTAssertEqual(second.receipt.previousTurn?.reproducedTokens, 2, "the measurement ran")
                XCTAssertEqual(second.metrics.reusedPrefixTokens, 0, "attentionOnly=\(attentionOnly) \(second.metrics.line)")
                XCTAssertEqual(second.metrics.newlyEvaluatedTokens, second.metrics.logicalPromptTokens)
                XCTAssertEqual(second.receipt.reusedTokens, 0)
                XCTAssertEqual(second.receipt.cache, .fresh)
                self.assertSameLogits(second, try await harness.cold(second.history), "attentionOnly=\(attentionOnly)")
            }
        }
    }

    func testLogIsProvenOnlyByTheCacheItselfAndReuseIsExactOrRefused() {
        func attention(_ tokens: Int) -> KVCache {
            let cache = KVCacheSimple()
            _ = cache.update(keys: MLXArray.zeros([1, 1, tokens, 2]), values: MLXArray.zeros([1, 1, tokens, 2]))
            return cache
        }
        let prompt = [1, 2, 3, 4], fed = [3, 4, 9, 9]
        XCTAssertEqual(MLXTokenLogPolicy.verifiedLog(prefix: [1, 2], fed: fed, prompt: prompt, cache: [attention(6)]), [1, 2, 3, 4, 9, 9])
        XCTAssertNil(MLXTokenLogPolicy.verifiedLog(prefix: [1, 2], fed: fed, prompt: prompt, cache: [attention(5)]), "a layer holds fewer tokens")
        XCTAssertNil(MLXTokenLogPolicy.verifiedLog(prefix: [1, 2], fed: fed, prompt: prompt, cache: [attention(6), attention(7)]))
        XCTAssertNil(MLXTokenLogPolicy.verifiedLog(prefix: [1, 2], fed: [3, 5, 9, 9], prompt: prompt, cache: [attention(6)]), "not the prompt it was given")
        XCTAssertNil(MLXTokenLogPolicy.verifiedLog(prefix: [1, 2], fed: fed, prompt: prompt, cache: [MambaCache()]), "nothing counts the tokens")
        XCTAssertNil(MLXTokenLogPolicy.verifiedLog(prefix: [], fed: [], prompt: [], cache: [attention(1)]))
        XCTAssertEqual(MLXTokenLogPolicy.verifiedLog(prefix: [1, 2], fed: fed, prompt: prompt, cache: [MambaCache(), attention(6)])?.count, 6)

        let log = [1, 2, 3, 4, 9, 9]
        // Attention that can rewind: the longest common prefix, never the whole prompt.
        XCTAssertEqual(MLXTokenLogPolicy.reusableTokens(log: log, prompt: log + [5, 6], cache: [attention(6)], canRewind: true), 6)
        XCTAssertEqual(MLXTokenLogPolicy.reusableTokens(log: log, prompt: [1, 2, 3, 4, 9, 8, 5], cache: [attention(6)], canRewind: true), 5)
        XCTAssertEqual(MLXTokenLogPolicy.reusableTokens(log: log, prompt: [1, 2, 3], cache: [attention(6)], canRewind: true), 2)
        XCTAssertNil(MLXTokenLogPolicy.reusableTokens(log: log, prompt: [7, 2, 3], cache: [attention(6)], canRewind: true))
        XCTAssertNil(MLXTokenLogPolicy.reusableTokens(log: log, prompt: log + [5], cache: [attention(5)], canRewind: true), "the cache moved since")
        // A cache that cannot rewind: all of it, or nothing.
        let hybrid: [KVCache] = [MambaCache(), attention(6)]
        XCTAssertEqual(MLXTokenLogPolicy.reusableTokens(log: log, prompt: log + [5, 6], cache: hybrid, canRewind: false), 6)
        XCTAssertNil(MLXTokenLogPolicy.reusableTokens(log: log, prompt: [1, 2, 3, 4, 9, 8, 5], cache: hybrid, canRewind: false))
        XCTAssertNil(MLXTokenLogPolicy.reusableTokens(log: log, prompt: log, cache: hybrid, canRewind: false), "nothing left to evaluate")
        let suite = "n28-\(UUID())", defaults = UserDefaults(suiteName: suite)!
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertFalse(MLXTokenLogPolicy.isEnabled(defaults), "off until a default turns it on")
        defaults.set(true, forKey: MLXTokenLogPolicy.key)
        XCTAssertTrue(MLXTokenLogPolicy.isEnabled(defaults))
        defaults.set(false, forKey: MLXTokenLogPolicy.key)
        XCTAssertFalse(MLXTokenLogPolicy.isEnabled(defaults))
    }

    func testReceiptCarriesWhatTheCacheKeptThroughTheExportedMetrics() throws {
        var pass = ContextPassInspection(id: UUID(), number: 3, backend: "MLX")
        pass.generatedTokenReuse = .init(keptTokens: 1_380, refusal: nil)
        let metric = GenerationPassMetrics(pass)
        let receipt = ContextEvidenceReceipt(metric: metric, context: ContextPassInspection(id: pass.id, number: 3, backend: "MLX"))
        XCTAssertEqual(receipt.context?.generatedTokenReuse, pass.generatedTokenReuse)
        XCTAssertEqual(receipt.context.map(GenerationPassMetrics.init), metric)
        XCTAssertTrue(String(decoding: try JSONEncoder().encode(metric), as: UTF8.self).contains(#""generatedTokenReuse":{"keptTokens":1380}"#))
        pass.generatedTokenReuse = .init(keptTokens: 0, refusal: .partialMatch)
        let refused = try JSONEncoder().encode(GenerationPassMetrics(pass))
        XCTAssertTrue(String(decoding: refused, as: UTF8.self).contains(#""refusal":"partialMatch""#))
        XCTAssertEqual(try JSONDecoder().decode(GenerationPassMetrics.self, from: refused).generatedTokenReuse?.refusal, .partialMatch)
    }

    /// Opt-in, with a real package: LLMINI_N28_MODEL=<folder>. Three passes
    /// that each extend the last by the model's own answer and a new request,
    /// first with the switch off, then on. Prints tokens reused, prefill
    /// seconds and logit drift against a cold read; needs the lead's go-ahead.
    @MainActor
    func testPhysicalThreePassGeneratedTokenReuse() async throws {
        guard let path = ProcessInfo.processInfo.environment["LLMINI_N28_MODEL"] else {
            throw XCTSkip("Set LLMINI_N28_MODEL to a read-only internal copy of a hybrid or attention-only model")
        }
        let package = URL(fileURLWithPath: path)
        let engine = LLMEngine()
        addTeardownBlock { @MainActor in
            await engine.finishAgentPass(cancel: true)
            await engine.unload()
        }
        let inspection = try await engine._preflightPackageForTesting(at: package)
        let loaded = await engine.load(DiscoveredModel(inspection: inspection), from: package, memoryConfirmation: { _ in .loadAnyway })
        XCTAssertTrue(loaded, engine.errorMessage ?? "Could not load the model")
        guard loaded else { return }
        // Receipts say why a pass did or did not continue from the token log.
        engine.beginContextInspection(runID: UUID(), threadID: UUID())
        let defaults = UserDefaults.standard
        let saved = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(saved, forName: UserDefaults.argumentDomain) }
        let system = "You are a concise assistant. " + (1...130).map {
            "Reference note \($0): answer in one short sentence and never repeat an earlier answer."
        }.joined(separator: "\n")
        @MainActor func evaluate(_ input: [Chat.Message]) async throws -> (answer: String, logits: [[Float]], metrics: QwenPassMetrics, prefill: Double) {
            let tape = N28LogitTape()
            let answer = try await MLXPromptCheckpointPolicy.$logitsObserverForTesting.withValue({ tape.append($0) }) {
                let stream = try await engine.fullHistoryAgentPassStream(system: system, messages: input, tools: [],
                    parameters: GenerateParameters(maxTokens: 48, temperature: 0, prefillStepSize: 512), thinkingEnabled: false)
                var answer = ""
                for try await event in stream {
                    if case .chunk(let text) = event { answer += text }
                }
                await engine.finishAgentPass(cancel: false)
                return answer
            }
            return (answer, tape.rows, try XCTUnwrap(engine.lastQwenPassMetrics), engine.completedPromptCost?.prefillSeconds ?? 0)
        }
        var reusedByMode: [Bool: Int] = [:]
        for enabled in [false, true] {
            var arguments = saved
            arguments[MLXTokenLogPolicy.key] = enabled
            defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
            engine.invalidateAllSessions()
            var messages: [Chat.Message] = [.user("Name one prime number above one hundred.")]
            var warm: [(messages: [Chat.Message], answer: String, logits: [[Float]])] = []
            for pass in 1...3 {
                let result = try await evaluate(messages)
                print("N28_PHYSICAL keepGenerated=\(enabled) pass=\(pass) prefill=\(result.prefill) prompt=\(result.metrics.logicalPromptTokens) reused=\(result.metrics.reusedPrefixTokens) evaluated=\(result.metrics.newlyEvaluatedTokens) reason=\(result.metrics.invalidationReason ?? "warm")")
                if let receipt = engine.contextInspection?.snapshot.passes.last {
                    let turn = receipt.previousTurn, reuse = receipt.generatedTokenReuse
                    print("N28_PHYSICAL_RECEIPT keepGenerated=\(enabled) pass=\(pass) turnGenerated=\(turn?.generatedTokens ?? -1) turnReproduced=\(turn?.reproducedTokens ?? -1) firstDifference=\(turn?.firstDifference.rawValue ?? "nil") kept=\(reuse?.keptTokens ?? -1) refusal=\(reuse?.refusal?.rawValue ?? "nil")")
                }
                if pass > 1 {
                    reusedByMode[enabled, default: 0] += result.metrics.reusedPrefixTokens
                    warm.append((messages, result.answer, result.logits))
                }
                messages.append(.assistant(result.answer))
                // Longer than one prefill window: a cache that cannot rewind
                // continues in place only toward an aligned checkpoint ahead.
                messages.append(.user((1...70).map {
                    "Detail \($0) of follow-up \(pass): keep the answer to one short sentence and name a number not named before."
                }.joined(separator: "\n") + "\nFollow-up \(pass): name another one."))
            }
            for (index, pass) in warm.enumerated() {
                engine.invalidateAllSessions()
                let cold = try await evaluate(pass.messages)
                XCTAssertEqual(cold.metrics.reusedPrefixTokens, 0, "The reference must prefill from an empty cache")
                XCTAssertEqual(pass.answer, cold.answer)
                XCTAssertEqual(pass.logits.count, cold.logits.count)
                var drift: Float = 0
                // What the difference means for sampling: the largest divergence between the two
                // token distributions and the largest change in any single token's probability.
                var divergence = 0.0, probabilityShift = 0.0
                func probabilities(_ row: [Float]) -> [Double] {
                    let top = Double(row.filter(\.isFinite).max() ?? 0)
                    let weights = row.map { $0.isFinite ? exp(Double($0) - top) : 0 }
                    let total = weights.reduce(0, +)
                    return weights.map { $0 / total }
                }
                for (a, b) in zip(pass.logits, cold.logits) {
                    XCTAssertEqual(a.indices.max(by: { a[$0] < a[$1] }), b.indices.max(by: { b[$0] < b[$1] }))
                    for (left, right) in zip(a, b) where left.isFinite && right.isFinite { drift = max(drift, abs(left - right)) }
                    let warmP = probabilities(a), coldP = probabilities(b)
                    var kl = 0.0
                    for (w, c) in zip(warmP, coldP) {
                        probabilityShift = max(probabilityShift, abs(w - c))
                        if w > 0, c > 0 { kl += w * log(w / c) }
                    }
                    divergence = max(divergence, kl)
                }
                print("N28_PHYSICAL_DISTRIBUTION keepGenerated=\(enabled) pass=\(index + 2) maxKL=\(divergence) maxProbabilityShift=\(probabilityShift)")
                // Without reuse a warm pass reads the same aligned windows as a cold one and must
                // match it within one BF16 step at a logit magnitude of 16–32. With reuse the kept
                // tokens were evaluated one at a time, so the numbers differ from a cold read by
                // design; the run reports how much and requires the same greedy tokens.
                if !enabled { XCTAssertLessThanOrEqual(drift, 0.125) }
                print("N28_PHYSICAL_PARITY keepGenerated=\(enabled) pass=\(index + 2) greedyRows=\(pass.logits.count) maxAbsDrift=\(drift)")
            }
        }
        XCTAssertGreaterThanOrEqual(reusedByMode[true] ?? 0, reusedByMode[false] ?? 0, "keeping generated tokens never reuses less")
    }
}
