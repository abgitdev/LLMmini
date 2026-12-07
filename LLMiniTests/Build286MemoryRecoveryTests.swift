import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest
@testable import LLMini

/// Shared by synthetic model load and generation tests. Every await (including Stop,
/// unload and producer joins) is inside a real deadline, independent of the
/// simulated admission clock. A stuck child is cancelled without awaiting it
/// again: a structured task-group race would hang joining that same child.
extension XCTestCase {
    @MainActor
    func withDeterministicMemory(timeout: TimeInterval = 20, simulateBackoff: Bool = false,
        _ operation: @escaping @MainActor () async throws -> Void) async throws {
        let finished = XCTestExpectation(description: "Native memory fixture completes within \(timeout)s")
        var outcome: Result<Void, Error>?
        let memory = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 64 * 1_024 * 1_024 * 1_024,
            usedPhysicalBytes: 0, allocatorActiveBytes: 0, allocatorCacheBytes: 0, reserveBytes: 0,
            recommendedWorkingSetBytes: 64 * 1_024 * 1_024 * 1_024,
            processFootprintBytes: 0, pressure: .normal, sampledAt: Date(timeIntervalSince1970: 0))
        let worker = Task { @MainActor in
            do {
                try await NativeMLXRuntimeTelemetry.$snapshotForTesting.withValue(memory) {
                    try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(64 * 1_024 * 1_024) {
                        if simulateBackoff {
                            let clock = RecoveryTestClock()
                            try await AgentPassWallClock.$nowForTesting.withValue({ clock.now }) {
                                try await MLXAgentMemoryRecovery.$sleepForTesting.withValue({ try await clock.sleep($0) }) {
                                    try await operation()
                                }
                            }
                        } else { try await operation() }
                    }
                }
                outcome = .success(())
            } catch { outcome = .failure(error) }
            finished.fulfill()
        }
        let result = await XCTWaiter.fulfillment(of: [finished], timeout: timeout)
        guard result == .completed, let outcome else {
            worker.cancel()
            throw NativeMemoryFixtureTimeout(seconds: timeout, test: name)
        }
        try outcome.get()
    }
}

private struct NativeMemoryFixtureTimeout: LocalizedError {
    let seconds: TimeInterval
    let test: String
    var errorDescription: String? {
        "Timed out after \(seconds)s waiting for native memory fixture/producer join in \(test)"
    }
}

private final class RecoveryTestClock: @unchecked Sendable {
    private let lock = NSLock()
    private var time: Double = 1_000
    var now: Double { lock.withLock { time } }
    func sleep(_ duration: Duration) async throws {
        try Task.checkCancellation()
        lock.withLock {
            let parts = duration.components
            time += Double(parts.seconds) + Double(parts.attoseconds) / 1e18
        }
        await Task.yield()
        try Task.checkCancellation()
    }
}

private struct RecoveryFixtureBoundary: Equatable, Sendable {
    let value: Int
    let consumed: Int
    let attentionOffset: Int
    let attentionTokens: [Int]
    let modelValue: Int?
    let modelConsumed: Int?
}

private struct RecoveryFixtureStep: Sendable {
    let input: [Int]
    let before: RecoveryFixtureBoundary
    let quantized: Bool
}

private final class RecoveryFixtureTape: @unchecked Sendable {
    let recordsAttentionTokens: Bool
    init(recordsAttentionTokens: Bool = true) { self.recordsAttentionTokens = recordsAttentionTokens }
    private let lock = NSLock()
    private var entries: [RecoveryFixtureStep] = []
    func append(_ entry: RecoveryFixtureStep) { lock.withLock { entries.append(entry) } }
    func snapshot() -> [RecoveryFixtureStep] { lock.withLock { entries } }
}

/// Both independently carried recurrent states depend on every input token.
/// Attention has a quantizable head dimension and retains the same token tape.
private final class RecoveryFixtureModel: Module, LanguageModel, QuantizedKVCacheSupporting, @unchecked Sendable {
    static let valueKey = LMOutput.Key<Int>("build286.fixture.value")
    static let countKey = LMOutput.Key<Int>("build286.fixture.count")
    let tape: RecoveryFixtureTape

    init(tape: RecoveryFixtureTape) { self.tape = tape }

    static func accumulated(_ tokens: [Int], from initial: Int = 0) -> Int {
        tokens.reduce(initial) { ($0 * 31 + $1) % 4_093 }
    }

    static func nextToken(value: Int, consumed: Int) -> Int { 64 + (value + consumed * 7) % 64 }

    func newCache(parameters: GenerateParameters?) -> [KVCache] { [MambaCache(), KVCacheSimple()] }

    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
        .logits(consume(input.text.tokens, cache: cache, state: state))
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        consume(input.tokens, cache: cache ?? [], state: state)
    }

    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray {
        consume(input, cache: cache ?? [], state: nil).logits
    }

    private func storedTokens(_ attention: KVCache) -> [Int] {
        let values: MLXArray?
        if let quantized = attention as? QuantizedKVCache, let state = quantized.getQuantizedState() {
            values = dequantized(state.0.0, scales: state.0.1, biases: state.0.2,
                groupSize: quantized.groupSize, bits: quantized.bits)
        } else {
            values = attention.state.first
        }
        guard let values else { return [] }
        // One GPU read preserves the same recorded token tape without a
        // separate synchronization for every token at every decode step.
        let scalars = values.asType(.float32).flattened().asArray(Float.self)
        return stride(from: 0, to: scalars.count, by: 64).map { Int(scalars[$0].rounded()) }
    }

    private func consume(_ input: MLXArray, cache: [KVCache], state: LMOutput.State?) -> LMOutput {
        let recurrent = cache[0] as! MambaCache
        let attention = cache[1]
        let tokens = input.flattened().asArray(Int32.self).map(Int.init)
        let oldValue = recurrent[0]?.item(Int.self) ?? 0
        let oldCount = recurrent[1]?.item(Int.self) ?? 0
        tape.append(.init(input: tokens,
            before: .init(value: oldValue, consumed: oldCount, attentionOffset: attention.offset,
                attentionTokens: tape.recordsAttentionTokens ? storedTokens(attention) : [], modelValue: state?[Self.valueKey],
                modelConsumed: state?[Self.countKey]), quantized: attention is QuantizedKVCache))
        let value = Self.accumulated(tokens, from: oldValue)
        let count = oldCount + tokens.count
        recurrent[0] = MLXArray(Int32(value))
        recurrent[1] = MLXArray(Int32(count))
        let entries = MLXArray(tokens.flatMap { token in
            (0..<64).map { Float(token) + Float($0) / 64 }
        }).reshaped([1, 1, tokens.count, 64])
        if let quantized = attention as? QuantizedKVCache {
            _ = quantized.updateQuantized(keys: entries, values: entries)
        } else {
            _ = attention.update(keys: entries, values: entries)
        }
        eval(cache)
        var nextState = LMOutput.State()
        let modelValue = Self.accumulated(tokens, from: state?[Self.valueKey] ?? 0)
        let modelCount = (state?[Self.countKey] ?? 0) + tokens.count
        nextState[Self.valueKey] = modelValue
        nextState[Self.countKey] = modelCount
        var logits = Array(repeating: Float(-10), count: 128)
        logits[Self.nextToken(value: modelValue, consumed: modelCount)] = 10
        return LMOutput(logits: MLXArray(logits).reshaped([1, 1, 128]), state: nextState)
    }
}

/// Models without the new capability declaration retain their existing SDK
/// path for an explicit user request; automatic conversion may not opt them in.
private final class LegacyRecoveryFixtureModel: Module, LanguageModel, @unchecked Sendable {
    let base: RecoveryFixtureModel
    init(tape: RecoveryFixtureTape) { base = RecoveryFixtureModel(tape: tape) }
    func newCache(parameters: GenerateParameters?) -> [KVCache] { base.newCache(parameters: parameters) }
    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
        try base.prepare(input, cache: cache, state: state, windowSize: windowSize)
    }
    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        base(input, cache: cache, state: state)
    }
    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray { base(input, cache: cache) }
}

private struct RecoveryFixtureProcessor: UserInputProcessor {
    var generationSuffix: [Int] = []
    func prepare(input: UserInput) async throws -> LMInput {
        guard case .chat(let messages) = input.prompt, let content = messages.last?.content else {
            throw NSError(domain: "Build286Fixture", code: 1)
        }
        var tokens = content.split(separator: ",").compactMap { Int($0) }
        guard !tokens.isEmpty else { throw NSError(domain: "Build286Fixture", code: 2) }
        if input.additionalContext?["add_generation_prompt"] as? Bool != false { tokens += generationSuffix }
        return LMInput(tokens: MLXArray(tokens.map(Int32.init)))
    }
}

private struct RecoveryFixtureTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.unicodeScalars.map { Int($0.value) - 0xE000 } }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(String.UnicodeScalarView(tokenIds.map { UnicodeScalar(0xE000 + $0)! }))
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { decode(tokenIds: [id], skipSpecialTokens: false) }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] { [] }
}

private struct RecoveryEOSFixtureTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.unicodeScalars.map { Int($0.value) } }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(String.UnicodeScalarView(tokenIds.compactMap { UnicodeScalar($0) }))
    }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { UnicodeScalar(id).map { String($0) } }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] { [] }
}

/// Reproduces next() advancing its counter before the final evaluation fails.
/// No model, tensor allocation, or filesystem tool is involved.
private struct RecoveryAbortedAtLimitIterator: TokenIteratorProtocol {
    let tokens: [Int]
    let aborts: Bool
    var maxTokens: Int? { tokens.count + 1 }
    var tokenCount = 0
    var generationAborted = false
    let promptPrefillTime: TimeInterval = 0
    mutating func next() -> Int? {
        let index = tokenCount
        tokenCount += 1
        guard tokens.indices.contains(index) else {
            generationAborted = aborts
            return nil
        }
        return tokens[index]
    }
}

private final class RecoveryWaitScript: @unchecked Sendable {
    enum Target { case prefill, decode }
    enum Release { case afterSnapshots(Int), afterWaits(Int), never }
    private let lock = NSLock()
    private let target: Target
    private let release: Release
    private var armed: Bool
    private var reads = 0
    private var waits = 0
    private var resumes = 0
    private var streamReturned = false
    private var receivedLines: [String] = []
    private var lateLines: [String] = []
    let ample: NativeMLXMemoryPlanner.Snapshot
    let shortage: NativeMLXMemoryPlanner.Snapshot

    init(target: Target, release: Release) {
        self.target = target; self.release = release; armed = target == .prefill
        let total: UInt64 = 16 * 1_024 * 1_024 * 1_024
        ample = .init(physicalBytes: total, usedPhysicalBytes: 0,
            allocatorActiveBytes: 0, allocatorCacheBytes: 0, reserveBytes: 0,
            recommendedWorkingSetBytes: total, processFootprintBytes: 0, pressure: .normal)
        shortage = .init(physicalBytes: total, usedPhysicalBytes: total,
            allocatorActiveBytes: 0, allocatorCacheBytes: 0, reserveBytes: 0,
            recommendedWorkingSetBytes: total, processFootprintBytes: 0, pressure: .normal)
    }
    func snapshot() -> NativeMLXMemoryPlanner.Snapshot {
        lock.withLock {
            guard armed else { return ample }
            reads += 1
            switch release {
            case .afterSnapshots(let count): return reads > count ? ample : shortage
            case .afterWaits(let count): return waits >= count ? ample : shortage
            case .never: return shortage
            }
        }
    }
    func event(_ name: String, _ count: Int) {
        lock.withLock {
            if target == .decode, name == "decode", count >= 1 { armed = true }
            if name == "waiting" { waits += 1 }
            if name == "resumed" { resumes += 1 }
        }
    }
    func returnedStream() { lock.withLock { streamReturned = true } }
    func record(_ line: String) {
        lock.withLock {
            receivedLines.append(line)
            if streamReturned { lateLines.append(line) }
        }
    }
    var waitingCount: Int { lock.withLock { waits } }
    var resumeCount: Int { lock.withLock { resumes } }
    var snapshotCount: Int { lock.withLock { reads } }
    var diagnostics: [String] { lock.withLock { receivedLines } }
    var lateDiagnostics: [String] { lock.withLock { lateLines } }
}

private enum RecoveryWarningRunFailure: Error { case enteredMemoryWaiting }

/// Supplies warning continuously, including every decode and warm boundary.
/// If the unfixed controller waits, the next read throws instead of leaving
/// the regression suspended forever. A passing run never uses that fuse.
private final class RecoveryWarningRunScript: @unchecked Sendable {
    private let lock = NSLock()
    private var enteredWaiting = false
    private var reads = 0
    private var decodeBoundaries = 0
    private var waits = 0
    private var resumes = 0

    func snapshot() throws -> NativeMLXMemoryPlanner.Snapshot {
        try lock.withLock {
            guard !enteredWaiting else { throw RecoveryWarningRunFailure.enteredMemoryWaiting }
            reads += 1
            return .init(physicalBytes: 34_359_738_368, usedPhysicalBytes: 28_508_012_544,
                allocatorActiveBytes: 20_402_616_052, allocatorCacheBytes: 0,
                reserveBytes: 0, runtimeReserveBytes: 3_221_225_472,
                recommendedWorkingSetBytes: 26_800_603_136,
                processFootprintBytes: 20_640_136_696, pressure: .warning)
        }
    }

    func event(_ name: String) {
        lock.withLock {
            if name == "decode" { decodeBoundaries += 1 }
            if name == "waiting" { enteredWaiting = true; waits += 1 }
            if name == "resumed" { resumes += 1 }
        }
    }

    var counts: (reads: Int, decodeBoundaries: Int, waits: Int, resumes: Int) {
        lock.withLock { (reads, decodeBoundaries, waits, resumes) }
    }
}

final class Build286MemoryRecoveryTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    @MainActor
    func testFixtureTelemetryIsInheritedByProducerTasksAndRestoredAfterScope() async throws {
        XCTAssertNil(NativeMLXRuntimeTelemetry.snapshotForTesting)
        XCTAssertNil(MLXPromptCheckpointPolicy.budgetForTesting)
        try await withDeterministicMemory {
            let snapshot = await Task { NativeMLXRuntimeTelemetry.snapshot(reserveBytes: 0) }.value
            XCTAssertEqual(snapshot.usedPhysicalBytes, 0)
            XCTAssertEqual(SystemMemoryMetrics.usedPhysicalBytes(), 0,
                "Load and fresh-headroom checks must use the same injected host reading")
            XCTAssertEqual(snapshot.availableBytes, 64 * 1_024 * 1_024 * 1_024)
            XCTAssertEqual(snapshot.pressure, .normal)
            XCTAssertEqual(snapshot.sampledAt, Date(timeIntervalSince1970: 0))
            XCTAssertEqual(MLXPromptCheckpointPolicy.budget(), 64 * 1_024 * 1_024)
        }
        XCTAssertNil(NativeMLXRuntimeTelemetry.snapshotForTesting)
        XCTAssertNil(MLXPromptCheckpointPolicy.budgetForTesting)
    }

    @MainActor
    func testFixtureDeadlineThrowsAndCancelsSuspendedWork() async throws {
        let cancelled = expectation(description: "Timed-out fixture receives cancellation")
        do {
            try await withDeterministicMemory(timeout: 0.05) {
                do { try await Task.sleep(for: .seconds(60)) }
                catch is CancellationError { cancelled.fulfill(); throw CancellationError() }
            }
            XCTFail("A suspended fixture must fail at its deadline")
        } catch let error as NativeMemoryFixtureTimeout {
            XCTAssertTrue(error.localizedDescription.contains("producer join"))
            XCTAssertTrue(error.localizedDescription.contains(name))
        }
        await fulfillment(of: [cancelled], timeout: 1)
        XCTAssertNil(NativeMLXRuntimeTelemetry.snapshotForTesting)
    }

    private let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(
        system: "build286 fixture", toolsSignature: "fixed tools", thinkingEnabled: false, reasoningStrength: .none)

    private var ampleMemory: NativeMLXMemoryPlanner.Snapshot {
        .init(physicalBytes: 16 * 1_024 * 1_024 * 1_024, usedPhysicalBytes: 0,
            allocatorActiveBytes: 0, allocatorCacheBytes: 0, reserveBytes: 0,
            recommendedWorkingSetBytes: 16 * 1_024 * 1_024 * 1_024, processFootprintBytes: 0, pressure: .normal)
    }

    func testAbortedIteratorAtTokenLimitNeverFlushesBufferedTextOrToolCallsAsEOS() async throws {
        func generate(_ text: String, configuration: ModelConfiguration, aborts: Bool) async throws
            -> (text: String, tools: Int, reason: GenerateStopReason?) {
            let tokenizer = RecoveryEOSFixtureTokenizer()
            let trace = RealManagedTextProducerTrace()
            let streamID = try trace.begin(.init(lane: "primary", modelIdentifier: "/fixture",
                packageFingerprint: String(repeating: "a", count: 64), chatID: UUID(), chatScope: UUID(), runID: UUID()))
            let base = RecoveryAbortedAtLimitIterator(tokens: tokenizer.encode(text: text, addSpecialTokens: false),
                aborts: aborts)
            let observed = ObservedManagedTextTokenIterator(base, trace: trace, streamID: streamID)
            let inspected = ContextInspectionTokenIterator(observed, pass: nil)
            let boundary = AgentForeignRoleBoundaryTokenIterator(inspected, tokenizer: tokenizer,
                markers: ["<foreign>"], state: nil, capture: nil, stopToken: nil)
            let (stream, producer) = MLXLMCommon.generateTask(promptTokenCount: 0,
                modelConfiguration: configuration, tokenizer: tokenizer, iterator: boundary)
            var output = "", tools = 0
            var reason: GenerateStopReason?
            for await event in stream {
                switch event {
                case .chunk(let text): output += text
                case .toolCall: tools += 1
                case .info(let info): reason = info.stopReason
                }
            }
            await producer.value
            trace.joined(streamID)
            XCTAssertNil(trace.snapshot().failure)
            return (output, tools, reason)
        }
        let textConfiguration = ModelConfiguration(id: "abort-at-limit-fixture", stopStrings: ["<STOP>"])
        let healthyText = try await generate("visible<STOP", configuration: textConfiguration, aborts: false)
        XCTAssertEqual(healthyText.reason, .length)
        XCTAssertEqual(healthyText.text, "visible<STOP", "Control must prove generation-end flush is observable")
        let abortedText = try await generate("visible<STOP", configuration: textConfiguration, aborts: true)
        XCTAssertEqual(abortedText.reason, .cancelled)
        XCTAssertEqual(abortedText.text, "visible")

        let toolConfiguration = ModelConfiguration(id: "abort-at-limit-tool-fixture", toolCallFormat: .mistral)
        let pendingTool = "[TOOL_CALLS]get_weather [ARGS]{\"location\":\"Berlin\"}"
        let healthyTool = try await generate(pendingTool, configuration: toolConfiguration, aborts: false)
        XCTAssertEqual(healthyTool.reason, .length)
        XCTAssertEqual(healthyTool.tools, 1, "Control must prove this envelope requires EOS to produce its tool call")
        let abortedTool = try await generate(pendingTool, configuration: toolConfiguration, aborts: true)
        XCTAssertEqual(abortedTool.reason, .cancelled)
        XCTAssertEqual(abortedTool.tools, 0)
        XCTAssertTrue(abortedTool.text.isEmpty, "Failure must not flush the incomplete tool envelope as text")
    }

    @MainActor
    private func fixture(supportsAutomaticQuantization: Bool = true) -> (LLMEngine, RecoveryFixtureTape) {
        let tape = RecoveryFixtureTape()
        let engine = LLMEngine()
        let model: any LanguageModel = supportsAutomaticQuantization
            ? RecoveryFixtureModel(tape: tape) : LegacyRecoveryFixtureModel(tape: tape)
        engine._installChatContainerForTesting(ModelContainer(context: .init(
            configuration: .init(id: "build286-quantizable-hybrid-fixture"),
            model: model, processor: RecoveryFixtureProcessor(),
            tokenizer: RecoveryFixtureTokenizer())))
        return (engine, tape)
    }

    @MainActor
    private func pass(_ prompt: [Int], engine: LLMEngine, bits: Int? = 8) async throws -> [Int] {
        try await pass(prompt, engine: engine,
            parameters: GenerateParameters(maxTokens: 3, kvBits: bits, temperature: 0, prefillStepSize: 4))
    }

    @MainActor
    private func pass(_ prompt: [Int], engine: LLMEngine, parameters: GenerateParameters) async throws -> [Int] {
        let stream = try await engine.fullHistoryAgentPassStream(system: "build286 fixture",
            messages: [.user(prompt.map(String.init).joined(separator: ","))], tools: [],
            parameters: parameters,
            thinkingEnabled: false, reasoningStrength: .none)
        var text = ""
        do {
            for try await event in stream {
                if case .chunk(let chunk) = event { text += chunk }
            }
            await engine.finishAgentPass(cancel: false)
        } catch {
            await engine.finishAgentPass(cancel: true)
            throw error
        }
        return RecoveryFixtureTokenizer().encode(text: text, addSpecialTokens: false)
    }

    @MainActor
    func testAutomaticSamplingReachesNativeAgentFixtureUnchanged() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            let (engine, _) = fixture()
            let thread = ChatThread()
            thread.temperature = 0.85; thread.topP = 0.95; thread.topK = 20
            thread.minP = 0; thread.repetitionPenalty = 1; thread.presencePenalty = 1.1
            thread.maxTokens = 3
            let parameters = GenerationPolicy.parameters(for: ChatGenerationSettings(thread: thread))
            _ = try await pass([11, 12, 13], engine: engine, parameters: parameters)
            XCTAssertEqual(engine.lastAgentPassSampling, AgentPassSampling(parameters))
            await engine.unload()
        }
    }

    @MainActor
    func testAutomaticEightBitRecoveryThroughFullHistoryPipelinePreservesWarmStateAndRequestedOffMode() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            let thread = ChatThread()
            thread.kvCacheMode = .off
            thread.kvGroupSize = 64
            thread.quantizedKVStart = 0
            thread.maxKVSize = 0
            thread.temperature = 0
            thread.topP = 1
            thread.topK = 0
            thread.minP = 0
            thread.repetitionPenalty = 1
            thread.presencePenalty = 0
            thread.frequencyPenalty = 0
            let requested = ChatGenerationSettings(thread: thread)
            var parameters = GenerationPolicy.parameters(for: requested)
            parameters.maxTokens = 3
            parameters.prefillStepSize = 4
            XCTAssertNil(parameters.kvBits)
            let requestedParameters = parameters
            // The cold four-token piece fits, but its following boundary has less
            // than the controller's conversion margin. This forces real automatic
            // Off -> 8-bit recovery, rather than testing an explicit KV request.
            let pressure = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 104_000_000,
                usedPhysicalBytes: 0, allocatorActiveBytes: 0, allocatorCacheBytes: 0, reserveBytes: 0,
                recommendedWorkingSetBytes: 104_000_000, processFootprintBytes: 0, pressure: .normal)
            let (engine, tape) = fixture()
            do {
                try await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(pressure) {
                    try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(1_024) {
                        var session: UUID?
                        for (index, prompt) in [Array(1...24), Array(1...40), Array(1...56)].enumerated() {
                            let start = tape.snapshot().count
                            let generated = try await pass(prompt, engine: engine, parameters: requestedParameters)
                            XCTAssertEqual(generated, expectedTokens(prompt))
                            let steps = Array(tape.snapshot().dropFirst(start))
                            let first = try XCTUnwrap(steps.first)
                            let metrics = try XCTUnwrap(engine.lastQwenPassMetrics)
                            let prefix = Array(prompt.prefix(metrics.reusedPrefixTokens))
                            XCTAssertEqual(first.before.value, RecoveryFixtureModel.accumulated(prefix))
                            XCTAssertEqual(first.before.consumed, prefix.count)
                            XCTAssertEqual(first.before.attentionOffset, prefix.count)
                            XCTAssertEqual(first.before.attentionTokens, prefix)
                            XCTAssertEqual(engine.agentEffectiveKVBits, 8)
                            if index == 0 {
                                session = engine.liveAgentContinuationSessionID
                                XCTAssertEqual(metrics.reusedPrefixTokens, 0)
                                XCTAssertFalse(first.quantized, "The pass must begin with the requested uncompressed cache")
                                XCTAssertTrue(steps.contains { $0.quantized }, "Pressure must actually convert live attention")
                            } else {
                                XCTAssertEqual(engine.liveAgentContinuationSessionID, session)
                                XCTAssertGreaterThan(metrics.reusedPrefixTokens, 0, metrics.line)
                                XCTAssertLessThan(metrics.newlyEvaluatedTokens, prompt.count, metrics.line)
                                XCTAssertTrue(first.quantized)
                                XCTAssertEqual(first.before.modelValue, RecoveryFixtureModel.accumulated(prefix))
                                XCTAssertEqual(first.before.modelConsumed, prefix.count)
                            }
                            XCTAssertEqual(ChatGenerationSettings(thread: thread), requested)
                            XCTAssertNil(requestedParameters.kvBits,
                                "Effective storage must not rewrite the frozen request")
                        }
                    }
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
    func testDelegationStartsAQuantizedChildColdAndRestoresTheParentsExactHybridPrefix() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            let (engine, tape) = fixture()
            addTeardownBlock { @MainActor in await engine.unload() }
            try await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(ampleMemory) {
                let initial = try await pass(Array(1...24), engine: engine)
                XCTAssertEqual(initial, expectedTokens(Array(1...24)))
                let parentID = try XCTUnwrap(engine.liveAgentContinuationSessionID)
                XCTAssertEqual(engine.agentEffectiveKVBits, 8)
                let provider = SubagentToolProvider(coordinator: SubagentCoordinator(), worker: { [self] childID, request in
                    let (result, preservation) = try await engine.withPreservedSubagentContinuation {
                        XCTAssertNil(engine.liveAgentContinuationSessionID)
                        XCTAssertNil(engine.agentEffectiveKVBits)
                        XCTAssertFalse(AgentMemoryReviewScope.preservesCheckpoint)
                        let start = tape.snapshot().count
                        let prompt = Array(1...32)
                        let answer = try await pass(prompt, engine: engine)
                        XCTAssertEqual(answer, expectedTokens(prompt))
                        XCTAssertEqual(engine.lastQwenPassMetrics?.reusedPrefixTokens, 0)
                        XCTAssertNotEqual(engine.liveAgentContinuationSessionID, parentID)
                        let steps = tape.snapshot().dropFirst(start)
                        XCTAssertEqual(steps.first?.before.attentionOffset, 0)
                        XCTAssertTrue(steps.contains { $0.quantized })
                        var state = AgentRuntime.AgentState(id: childID, task: request.task)
                        state.transition(to: .finished)
                        return SubagentResult(childID: childID, summary: "Child checked the calculator", state: state)
                    }
                    XCTAssertTrue(preservation.restored)
                    return result
                }, onEvent: { _, _, _, _ in })
                let outcome = try await provider.execute(.init(name: SubagentToolProvider.toolName,
                    arguments: ["task": .string("Check the calculator")]), context: .init(taskID: UUID()))
                XCTAssertTrue(outcome.succeeded, outcome.payload)
                XCTAssertTrue(outcome.payload.contains("Child checked the calculator"))
                XCTAssertEqual(engine.liveAgentContinuationSessionID, parentID)
                XCTAssertEqual(engine.agentEffectiveKVBits, 8)
                let prompt = Array(1...40)
                let start = tape.snapshot().count
                let warm = try await pass(prompt, engine: engine)
                XCTAssertEqual(warm, expectedTokens(prompt))
                let metrics = try XCTUnwrap(engine.lastQwenPassMetrics)
                XCTAssertEqual(metrics.sessionID, parentID)
                XCTAssertGreaterThan(metrics.reusedPrefixTokens, 0)
                let first = try XCTUnwrap(tape.snapshot().dropFirst(start).first)
                XCTAssertTrue(first.quantized)
                XCTAssertEqual(first.before.attentionTokens, Array(prompt.prefix(metrics.reusedPrefixTokens)))
                XCTAssertEqual(first.before.modelConsumed, metrics.reusedPrefixTokens)
            }
        }
    }

    private func expectedTokens(_ prompt: [Int]) -> [Int] {
        var result: [Int] = []
        for _ in 0..<3 {
            let history = prompt + result
            result.append(RecoveryFixtureModel.nextToken(
                value: RecoveryFixtureModel.accumulated(history), consumed: history.count))
        }
        return result
    }

    @MainActor
    func testRequestedEightBitHybridKeepsOneSessionAndExactStatesAcrossThreeWarmPasses() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            let (engine, tape) = fixture()
            do {
                try await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(ampleMemory) {
                    try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(1_024) {
                        let prompts = [Array(1...24), Array(1...40), Array(1...56), Array(1...72)]
                        var session: UUID?
                        for (index, prompt) in prompts.enumerated() {
                            let start = tape.snapshot().count
                            let generated = try await pass(prompt, engine: engine)
                            XCTAssertEqual(generated, expectedTokens(prompt))
                            let metrics = try XCTUnwrap(engine.lastQwenPassMetrics)
                            let first = try XCTUnwrap(tape.snapshot().dropFirst(start).first)
                            let prefix = Array(prompt.prefix(metrics.reusedPrefixTokens))
                            XCTAssertEqual(first.before.value, RecoveryFixtureModel.accumulated(prefix))
                            XCTAssertEqual(first.before.consumed, prefix.count)
                            XCTAssertEqual(first.before.attentionOffset, prefix.count)
                            XCTAssertEqual(first.before.attentionTokens, prefix)
                            if index == 0 {
                                session = engine.liveAgentContinuationSessionID
                                XCTAssertEqual(metrics.reusedPrefixTokens, 0)
                            } else {
                                XCTAssertGreaterThan(metrics.reusedPrefixTokens, 0, metrics.line)
                                XCTAssertLessThan(metrics.newlyEvaluatedTokens, prompt.count, metrics.line)
                                XCTAssertEqual(engine.liveAgentContinuationSessionID, session)
                                XCTAssertTrue(first.quantized)
                                XCTAssertEqual(first.before.modelValue, RecoveryFixtureModel.accumulated(prefix))
                                XCTAssertEqual(first.before.modelConsumed, prefix.count)
                            }
                        }
                        XCTAssertTrue(tape.snapshot().contains { $0.quantized },
                            "The regression must exercise actual quantized leaves, not only requested parameters")
                    }
                }
                await engine.unload()
            } catch {
                await engine.finishAgentPass(cancel: true)
                await engine.unload()
                throw error
            }
        }
    }

    func testResidentRecurrentStateDoesNotRequireAllocatingItsColdFixedEstimateAgain() throws {
        let recurrent = MambaCache()
        recurrent[0] = MLXArray.ones([1, 8], dtype: .float16)
        eval(recurrent)
        var cache: [KVCache] = [recurrent]
        let live = QwenContinuationBox(sessionID: UUID(), cache: cache,
            promptTokens: [1], fingerprint: fingerprint)
        let recovery = MLXAgentMemoryRecovery(parameters: GenerateParameters(temperature: 0),
            supportsQuantization: false, fallbackBytesPerToken: 0,
            fallbackFixedBytes: 2 * 1_024 * 1_024 * 1_024,
            attentionHeads: 1, reserveBytes: 0, diagnostics: nil)
        let pressure = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 68 * 1_024 * 1_024,
            usedPhysicalBytes: 0, allocatorActiveBytes: 16, allocatorCacheBytes: 0, reserveBytes: 0,
            recommendedWorkingSetBytes: 68 * 1_024 * 1_024, processFootprintBytes: 16, pressure: .normal)
        try MLXAgentMemoryRecovery.$snapshotForTesting.withValue(pressure) {
            XCTAssertEqual(try recovery.prepare(cache: &cache, live: live, maximumTokens: 1), 1)
        }
        XCTAssertTrue((cache[0] as AnyObject) === recurrent)
        XCTAssertNil(recovery.effectiveBits)
    }

    func testPressureConvertsAnExistingLiveCacheWithoutChangingItsRecurrentOrModelState() throws {
        let model = RecoveryFixtureModel(tape: RecoveryFixtureTape())
        let prompt = Array(1...256)
        var cache = model.newCache(parameters: nil)
        let output = model(LMInput.Text(tokens: MLXArray(prompt.map(Int32.init))), cache: cache, state: nil)
        let live = QwenContinuationBox(sessionID: UUID(), cache: cache, promptTokens: prompt, fingerprint: fingerprint)
        live.modelState = output.state
        let recurrentBefore = cache[0].state.map { $0.asArray(Int32.self) }
        let recovery = MLXAgentMemoryRecovery(parameters: GenerateParameters(temperature: 0),
            supportsQuantization: true, fallbackBytesPerToken: 512, fallbackFixedBytes: 0,
            attentionHeads: 1, reserveBytes: 0, diagnostics: nil)
        let active = UInt64(Memory.activeMemory)
        let constrained = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 67_800_000 + active, usedPhysicalBytes: active,
            allocatorActiveBytes: active, allocatorCacheBytes: 0, reserveBytes: 0,
            recommendedWorkingSetBytes: 67_800_000 + active, processFootprintBytes: active, pressure: .normal)
        try MLXAgentMemoryRecovery.$snapshotForTesting.withValue(constrained) {
            XCTAssertEqual(try recovery.prepare(cache: &cache, live: live, maximumTokens: 1), 1)
        }
        XCTAssertEqual(recovery.effectiveBits, 8)
        XCTAssertTrue(cache[1] is QuantizedKVCache)
        XCTAssertEqual(cache[1].offset, prompt.count)
        XCTAssertEqual(cache[0].state.map { $0.asArray(Int32.self) }, recurrentBefore)
        XCTAssertEqual(live.modelState?[RecoveryFixtureModel.valueKey], output.state?[RecoveryFixtureModel.valueKey])
        XCTAssertEqual(live.modelState?[RecoveryFixtureModel.countKey], prompt.count)
        let next = [73, 91]
        let continued = model(LMInput.Text(tokens: MLXArray(next.map(Int32.init))), cache: cache, state: live.modelState)
        XCTAssertEqual(continued.state?[RecoveryFixtureModel.valueKey], RecoveryFixtureModel.accumulated(prompt + next))
        XCTAssertEqual(continued.state?[RecoveryFixtureModel.countKey], prompt.count + next.count)
        XCTAssertEqual(argMax(continued.logits).item(Int.self),
            RecoveryFixtureModel.nextToken(value: RecoveryFixtureModel.accumulated(prompt + next),
                consumed: prompt.count + next.count))
    }

    func testAutomaticConversionStartsWhileItsFullTemporaryPeakStillFits() throws {
        for runtimeReserve in [UInt64(0), UInt64(3 * 1_024 * 1_024 * 1_024)] {
            let model = RecoveryFixtureModel(tape: RecoveryFixtureTape())
            let prompt = Array(1...255)
            var cache = model.newCache(parameters: nil)
            let output = model(LMInput.Text(tokens: MLXArray(prompt.map(Int32.init))), cache: cache, state: nil)
            let live = QwenContinuationBox(sessionID: UUID(), cache: cache, promptTokens: prompt, fingerprint: fingerprint)
            live.modelState = output.state
            let recurrentBefore = cache[0].state.map { $0.asArray(Int32.self) }
            let plain = try XCTUnwrap(cache[1] as? KVCacheSimple)
            XCTAssertEqual(try XCTUnwrap(plain.innerState().first).dim(2), 256,
                "The next token must fit existing capacity, so a resize cannot trigger conversion")
            let floatingWorkspace = plain.state.reduce(UInt64(0)) { $0 + UInt64($1.size * max(4, $1.dtype.size)) }
            let packedPeak = try plain.state.reduce(UInt64(0)) {
                $0 + (try XCTUnwrap(NativeMLXMemoryPlanner.quantizedStorageBytes(
                    elementCount: UInt64($1.size), bits: 8, groupSize: 32,
                    metadataScalarBytes: UInt64($1.dtype.size))))
            }
            let decodeWorkspace: UInt64 = 64 * 1_024 * 1_024 + 512 * 1_024
            let oldPackedOnlyTrigger = packedPeak + 2 * decodeWorkspace
            let fullConversionPeak = packedPeak + floatingWorkspace
            let fullMetalConversionPeak = packedPeak + max(runtimeReserve, floatingWorkspace)
            let availableAtBoundary = fullMetalConversionPeak + 2 * decodeWorkspace
                - (runtimeReserve == 0 ? floatingWorkspace / 2 : 1)
            XCTAssertGreaterThan(availableAtBoundary, oldPackedOnlyTrigger)
            XCTAssertLessThan(availableAtBoundary, fullMetalConversionPeak + 2 * decodeWorkspace)
            XCTAssertGreaterThan(availableAtBoundary, fullConversionPeak)
            if runtimeReserve > 0 {
                XCTAssertGreaterThan(availableAtBoundary, fullConversionPeak + 2 * decodeWorkspace,
                    "Ignoring the execution reserve would miss this conversion boundary")
            }

            func snapshot(available: UInt64) -> NativeMLXMemoryPlanner.Snapshot {
                .init(physicalBytes: 16 * 1_024 * 1_024 * 1_024, usedPhysicalBytes: 0,
                    allocatorActiveBytes: 0, allocatorCacheBytes: 0, reserveBytes: 0,
                    runtimeReserveBytes: runtimeReserve, recommendedWorkingSetBytes: available,
                    processFootprintBytes: 0, pressure: .normal)
            }
            func recovery() -> MLXAgentMemoryRecovery {
                .init(parameters: GenerateParameters(temperature: 0), supportsQuantization: true,
                    fallbackBytesPerToken: 512, fallbackFixedBytes: 0, attentionHeads: 1,
                    reserveBytes: 0, diagnostics: nil)
            }
            let early = recovery()
            var decisions: [NativeMLXMemoryPlanner.DecisionReceipt] = []
            early.decisionObserver = { decisions.append($0) }
            try MLXAgentMemoryRecovery.$snapshotForTesting.withValue(snapshot(available: availableAtBoundary)) {
                XCTAssertEqual(try early.prepare(cache: &cache, live: live, maximumTokens: 1), 1)
            }
            let conversion = try XCTUnwrap(decisions.first { $0.stage == "conversion" })
            XCTAssertEqual(conversion.decision, .proceed)
            XCTAssertEqual(conversion.demand.peakAdditionalBytes, fullConversionPeak)
            XCTAssertEqual(conversion.demand.metalPeakAdditionalBytes(runtimeReserveBytes: runtimeReserve),
                fullMetalConversionPeak)
            XCTAssertGreaterThanOrEqual(try XCTUnwrap(conversion.snapshot.availableBytes), fullConversionPeak)
            XCTAssertGreaterThanOrEqual(try XCTUnwrap(conversion.snapshot.allocatorHeadroomBytes), fullMetalConversionPeak)
            XCTAssertEqual(early.effectiveBits, 8)
            XCTAssertTrue(cache[1] is QuantizedKVCache,
                "The old packed-only trigger would return without converting at this boundary")
            XCTAssertEqual(cache[1].offset, prompt.count)
            XCTAssertEqual(cache[0].state.map { $0.asArray(Int32.self) }, recurrentBefore)
            XCTAssertEqual(live.modelState?[RecoveryFixtureModel.valueKey], output.state?[RecoveryFixtureModel.valueKey])
            XCTAssertEqual(live.modelState?[RecoveryFixtureModel.countKey], prompt.count)

            let next = [73, 91]
            let continued = model(LMInput.Text(tokens: MLXArray(next.map(Int32.init))), cache: cache, state: live.modelState)
            live.modelState = continued.state
            try MLXAgentMemoryRecovery.$snapshotForTesting.withValue(snapshot(available: availableAtBoundary)) {
                XCTAssertEqual(try early.prepare(cache: &cache, live: live, maximumTokens: 1, stage: .decode), 1,
                    "Crossing the next cache boundary remains admissible after early conversion")
            }
            XCTAssertEqual(continued.state?[RecoveryFixtureModel.valueKey], RecoveryFixtureModel.accumulated(prompt + next))
            XCTAssertEqual(continued.state?[RecoveryFixtureModel.countKey], prompt.count + next.count)
            XCTAssertTrue(decisions.allSatisfy { $0.decision == .proceed },
                "Early conversion must avoid a saturated-budget refusal")

            // A later boundary with less than the full temporary peak cannot
            // recover by converting; it must keep the original cache untouched.
            var lateCache = model.newCache(parameters: nil)
            let lateOutput = model(LMInput.Text(tokens: MLXArray(prompt.map(Int32.init))), cache: lateCache, state: nil)
            let lateLive = QwenContinuationBox(sessionID: UUID(), cache: lateCache, promptTokens: prompt, fingerprint: fingerprint)
            lateLive.modelState = lateOutput.state
            let originalAttention = ObjectIdentifier(lateCache[1] as AnyObject)
            let late = recovery()
            try MLXAgentMemoryRecovery.$snapshotForTesting.withValue(snapshot(available: fullMetalConversionPeak - 1)) {
                XCTAssertFalse(try late.quantize(cache: &lateCache, live: lateLive, automatic: true))
            }
            XCTAssertEqual(ObjectIdentifier(lateCache[1] as AnyObject), originalAttention)
            XCTAssertNil(late.effectiveBits)
            XCTAssertEqual(lateCache[1].offset, prompt.count)
            XCTAssertEqual(lateLive.modelState?[RecoveryFixtureModel.valueKey], lateOutput.state?[RecoveryFixtureModel.valueKey])
        }
    }

    @MainActor
    func testExplicitFourAndEightBitRequestsRemainEffectiveWithoutAutomaticCapabilityDeclaration() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            for bits in [4, 8] {
                let (engine, tape) = fixture(supportsAutomaticQuantization: false)
                do {
                    let prompt = Array(1...24)
                    let tokens = try await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(ampleMemory) {
                        try await pass(prompt, engine: engine, bits: bits)
                    }
                    XCTAssertEqual(tokens, expectedTokens(prompt))
                    XCTAssertTrue(tape.snapshot().contains { $0.quantized },
                        "Explicit \(bits)-bit must retain the SDK path for an existing model")
                    await engine.unload()
                } catch {
                    await engine.finishAgentPass(cancel: true)
                    await engine.unload()
                    throw error
                }
            }
        }
    }

    @MainActor
    func testSingleTokenPromptAppliesRequestedPrecisionBeforeItsFirstDecode() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            for bits in [4, 8] {
                let (engine, tape) = fixture()
                do {
                    let prompt = [1]
                    let generated = try await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(ampleMemory) {
                        try await pass(prompt, engine: engine, bits: bits)
                    }
                    XCTAssertEqual(generated, expectedTokens(prompt))
                    let calls = tape.snapshot()
                    XCTAssertFalse(try XCTUnwrap(calls.first).quantized,
                        "The fixture must leave all prefill to TokenIterator initialization")
                    let firstDecode = try XCTUnwrap(calls.dropFirst().first)
                    XCTAssertTrue(firstDecode.quantized, "Requested \(bits)-bit must apply before the first decode")
                    XCTAssertEqual(firstDecode.before.attentionOffset, 1)
                    XCTAssertEqual(firstDecode.before.attentionTokens, prompt)
                    XCTAssertEqual(firstDecode.before.modelConsumed, 1)
                    await engine.unload()
                } catch {
                    await engine.finishAgentPass(cancel: true)
                    await engine.unload()
                    throw error
                }
            }
        }
    }

    func testConversionRebindsOnlyProvenAttentionAndKeepsCheckpointStateAtItsOriginalBoundary() throws {
        let model = RecoveryFixtureModel(tape: RecoveryFixtureTape())
        let prefix = Array(1...24)
        var cache = model.newCache(parameters: nil)
        let output = model(LMInput.Text(tokens: MLXArray(prefix.map(Int32.init))), cache: cache, state: nil)
        let checkpoint = try MLXPromptCheckpoint(cache: cache, tokenCount: prefix.count, state: output.state)
        let originalIdentity = ObjectIdentifier(cache[1] as AnyObject)
        _ = model(LMInput.Text(tokens: MLXArray([Int32(97), 98, 99])), cache: cache, state: output.state)
        XCTAssertEqual(quantizeKVCacheForMemoryRecovery(cache: &cache,
            minimumOffset: prefix.count + 4).convertedLayerCount, 0)
        XCTAssertEqual(ObjectIdentifier(cache[1] as AnyObject), originalIdentity)
        XCTAssertTrue(checkpoint.canRestore(from: cache),
            "A deferred precision request must leave the original checkpoint usable")
        XCTAssertEqual(quantizeKVCacheForMemoryRecovery(cache: &cache,
            minimumOffset: prefix.count + 3).convertedLayerCount, 1)
        XCTAssertFalse(checkpoint.canRestore(from: cache))
        XCTAssertNil(checkpoint.rebindingQuantizedAttention(to: cache, converted: []))
        let rebound = try XCTUnwrap(checkpoint.rebindingQuantizedAttention(to: cache, converted: [originalIdentity]))
        let restored = try rebound.restoredCache(from: cache)
        XCTAssertEqual(restored[1].offset, prefix.count)
        XCTAssertEqual((restored[0] as? MambaCache)?[0]?.item(Int.self), RecoveryFixtureModel.accumulated(prefix))
        XCTAssertEqual((restored[0] as? MambaCache)?[1]?.item(Int.self), prefix.count)
        XCTAssertEqual(rebound.state?[RecoveryFixtureModel.valueKey], output.state?[RecoveryFixtureModel.valueKey])
        XCTAssertEqual(rebound.state?[RecoveryFixtureModel.countKey], prefix.count)
        let next = [81, 82]
        let continued = model(LMInput.Text(tokens: MLXArray(next.map(Int32.init))), cache: restored, state: rebound.state)
        XCTAssertEqual(continued.state?[RecoveryFixtureModel.valueKey], RecoveryFixtureModel.accumulated(prefix + next))
    }

    func testIteratorCacheReplacementPreservesPendingTokenSamplingAndCarriedModelState() throws {
        func generate(replace: Bool) throws -> ([Int], Int?, Int?) {
            let model = RecoveryFixtureModel(tape: RecoveryFixtureTape())
            var iterator = try TokenIterator(input: LMInput(tokens: MLXArray(Array(1...24).map(Int32.init))),
                model: model, parameters: GenerateParameters(maxTokens: 5, temperature: 0))
            var tokens: [Int] = []
            tokens.append(try XCTUnwrap(iterator.next()))
            let before = iterator.state?[RecoveryFixtureModel.countKey]
            if replace {
                XCTAssertTrue(try iterator.prepareCacheForNextToken { cache in
                    XCTAssertEqual(quantizeKVCacheForMemoryRecovery(cache: &cache).convertedLayerCount, 1)
                    XCTAssertEqual(cache[1].offset, before)
                })
                XCTAssertEqual(iterator.state?[RecoveryFixtureModel.countKey], before)
            }
            while let token = iterator.next() { tokens.append(token) }
            iterator.finishGeneration()
            return (tokens, iterator.state?[RecoveryFixtureModel.valueKey], iterator.state?[RecoveryFixtureModel.countKey])
        }
        let reference = try generate(replace: false), changed = try generate(replace: true)
        XCTAssertEqual(changed.0, reference.0)
        XCTAssertEqual(changed.1, reference.1)
        XCTAssertEqual(changed.2, reference.2)
    }

    func testUnsupportedModelAndMissingTelemetryRefuseBeforeMutatingTheLivePrefix() throws {
        for missingTelemetry in [false, true] {
            let model = RecoveryFixtureModel(tape: RecoveryFixtureTape())
            let prompt = Array(1...256)
            var cache = model.newCache(parameters: nil)
            let output = model(LMInput.Text(tokens: MLXArray(prompt.map(Int32.init))), cache: cache, state: nil)
            let live = QwenContinuationBox(sessionID: UUID(), cache: cache, promptTokens: prompt, fingerprint: fingerprint)
            live.modelState = output.state
            let identity = ObjectIdentifier(cache[1] as AnyObject)
            let before = cache.map { $0.state.map { $0.asType(.float32).flattened().asArray(Float.self) } }
            let recovery = MLXAgentMemoryRecovery(parameters: GenerateParameters(temperature: 0),
                supportsQuantization: false, fallbackBytesPerToken: 512, fallbackFixedBytes: 0,
                attentionHeads: 1, reserveBytes: 0, diagnostics: nil)
            let constrained = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 67_800_000,
                usedPhysicalBytes: missingTelemetry ? nil : 0, allocatorActiveBytes: 0,
                allocatorCacheBytes: 0, reserveBytes: 0,
                recommendedWorkingSetBytes: 67_800_000, processFootprintBytes: 0, pressure: .normal)
            try MLXAgentMemoryRecovery.$snapshotForTesting.withValue(constrained) {
                XCTAssertThrowsError(try recovery.prepare(cache: &cache, live: live, maximumTokens: 1))
            }
            XCTAssertNil(recovery.effectiveBits)
            XCTAssertEqual(ObjectIdentifier(cache[1] as AnyObject), identity)
            XCTAssertEqual(cache[1].offset, prompt.count)
            XCTAssertEqual(cache.map { $0.state.map { $0.asType(.float32).flattened().asArray(Float.self) } }, before)
            XCTAssertEqual(live.modelState?[RecoveryFixtureModel.countKey], prompt.count)
        }
    }

    func testCompletedIteratorReturnsNormallyWithoutAnotherMemoryAdmissionOrConversion() throws {
        let model = RecoveryFixtureModel(tape: RecoveryFixtureTape())
        let prompt = Array(1...24)
        let cache = model.newCache(parameters: nil)
        var base = try TokenIterator(input: LMInput(tokens: MLXArray(prompt.map(Int32.init))),
            model: model, cache: cache, parameters: GenerateParameters(maxTokens: 3, temperature: 0))
        for _ in 0..<3 { XCTAssertNotNil(base.next()) }
        let live = QwenContinuationBox(sessionID: UUID(), cache: cache, promptTokens: prompt, fingerprint: fingerprint)
        let recovery = MLXAgentMemoryRecovery(parameters: GenerateParameters(),
            supportsQuantization: true, fallbackBytesPerToken: 512, fallbackFixedBytes: 0,
            attentionHeads: 1, reserveBytes: 0, diagnostics: nil)
        let unavailable = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 1, usedPhysicalBytes: nil,
            allocatorActiveBytes: 0, allocatorCacheBytes: 0, reserveBytes: 0,
            recommendedWorkingSetBytes: nil, processFootprintBytes: nil, pressure: .unknown)
        var iterator = MLXMemoryGuardedTokenIterator(base: base, recovery: recovery, live: live)
        MLXAgentMemoryRecovery.$snapshotForTesting.withValue(unavailable) {
            XCTAssertNil(iterator.next())
        }
        XCTAssertEqual(iterator.tokenCount, 3)
        XCTAssertNil(recovery.failure, "Natural end-of-output must not become a false memory pause")
        XCTAssertNil(recovery.effectiveBits)
        XCTAssertEqual(live.cache.count, 2)
    }

    func testCancellationAfterAnEvaluatedCompressedPieceDoesNotEvaluateTheNextPiece() async {
        let result = await Task { () -> (cancelled: Bool, tokens: [Int], stateCount: Int?, attentionOffset: Int) in
            let tape = RecoveryFixtureTape(), model = RecoveryFixtureModel(tape: tape)
            var cache = model.newCache(parameters: nil)
            var interruptedCount: Int?
            do {
                _ = try MLXCancellablePrefill.runMutable(tokens: Array(1...40), preparedShape: [40],
                    model: model, cache: &cache, windowSize: 4, alignCheckpointToWindow: true,
                    completedPiece: { cache, _ in
                        _ = quantizeKVCacheForMemoryRecovery(cache: &cache)
                        withUnsafeCurrentTask { $0?.cancel() }
                    }, interrupted: { _, _, state in interruptedCount = state?[RecoveryFixtureModel.countKey] })
                return (false, tape.snapshot().flatMap(\.input), interruptedCount, cache[1].offset)
            } catch is CancellationError {
                return (true, tape.snapshot().flatMap(\.input), interruptedCount, cache[1].offset)
            } catch {
                return (false, tape.snapshot().flatMap(\.input), interruptedCount, cache[1].offset)
            }
        }.value
        XCTAssertTrue(result.cancelled)
        XCTAssertEqual(result.tokens, [1, 2, 3, 4])
        XCTAssertEqual(result.stateCount, 4)
        XCTAssertEqual(result.attentionOffset, 4)
    }
    func testFreshSnapshotAdmitsOnePendingTokenWithoutChangingLiveState() throws {
        let tape = RecoveryFixtureTape(), model = RecoveryFixtureModel(tape: tape)
        let prompt = Array(1...24)
        var cache = model.newCache(parameters: nil)
        let output = model(LMInput.Text(tokens: MLXArray(prompt.map(Int32.init))), cache: cache, state: nil)
        _ = quantizeKVCacheForMemoryRecovery(cache: &cache, bits: 8, groupSize: 64)
        let live = QwenContinuationBox(sessionID: UUID(), cache: cache, promptTokens: prompt, fingerprint: fingerprint)
        live.modelState = output.state
        let before = cache.map { $0.state.map { $0.asType(.float32).flattened().asArray(Float.self) } }
        let identities = cache.map { ObjectIdentifier($0 as AnyObject) }
        let recovery = MLXAgentMemoryRecovery(parameters: GenerateParameters(kvBits: 8, temperature: 0),
            supportsQuantization: true, fallbackBytesPerToken: 512, fallbackFixedBytes: 0,
            attentionHeads: 1, reserveBytes: 0, diagnostics: nil, initialEffectiveBits: 8)
        let script = RecoveryWaitScript(target: .prefill, release: .afterSnapshots(1))
        try NativeMLXRuntimeTelemetry.$snapshotForTesting.withValue(ampleMemory) {
            try MLXAgentMemoryRecovery.$snapshotProviderForTesting.withValue({ _ in script.snapshot() }) {
                XCTAssertEqual(try recovery.prepare(cache: &cache, live: live, maximumTokens: 32), 1)
            }
        }
        XCTAssertEqual(script.snapshotCount, 2)
        XCTAssertEqual(cache.map { ObjectIdentifier($0 as AnyObject) }, identities)
        XCTAssertEqual(cache.map { $0.state.map { $0.asType(.float32).flattened().asArray(Float.self) } }, before)
        XCTAssertEqual(live.modelState?[RecoveryFixtureModel.countKey], prompt.count)
        XCTAssertEqual(live.modelState?[RecoveryFixtureModel.valueKey], RecoveryFixtureModel.accumulated(prompt))
        XCTAssertEqual(tape.snapshot().count, 1, "Admission must not evaluate or replay a token")
    }

    @MainActor
    private func scriptedPass(_ prompt: [Int], engine: LLMEngine, script: RecoveryWaitScript,
        parameters: GenerateParameters = GenerateParameters(maxTokens: 3, kvBits: 8, temperature: 0, prefillStepSize: 4)) async throws -> [Int] {
        try await MLXAgentMemoryRecovery.$snapshotProviderForTesting.withValue({ _ in script.snapshot() }) {
            try await MLXAgentMemoryRecovery.$eventForTesting.withValue({ script.event($0, $1) }) {
                let stream = try await engine.fullHistoryAgentPassStream(system: "build286 fixture",
                    messages: [.user(prompt.map(String.init).joined(separator: ","))], tools: [],
                    parameters: parameters,
                    thinkingEnabled: false, reasoningStrength: .none,
                    promptCacheDiagnostic: { script.record($0) })
                script.returnedStream()
                var text = ""
                do {
                    for try await event in stream {
                        if case .chunk(let chunk) = event { text += chunk }
                    }
                    await engine.finishAgentPass(cancel: false)
                } catch {
                    await engine.finishAgentPass(cancel: true)
                    throw error
                }
                return RecoveryFixtureTokenizer().encode(text: text, addSpecialTokens: false)
            }
        }
    }

    @MainActor
    func testDecodeWaitBackoffResumesSameTokensAndStatesAndFlushesLateReceipts() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            let prompt = Array(1...258)
            let (control, controlTape) = fixture()
            let expected = try await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(ampleMemory) {
                try await pass(prompt, engine: control)
            }
            let controlSteps = controlTape.snapshot()
            await control.unload()
            let (engine, tape) = fixture()
            let script = RecoveryWaitScript(target: .decode, release: .afterWaits(3))
            do {
                let timing = AgentPassTiming()
                let actual = try await AgentPassTimingScope.$current.withValue(timing) {
                    try await scriptedPass(prompt, engine: engine, script: script)
                }
                XCTAssertEqual(timing.clock.snapshot().seconds["memoryWait"] ?? 0, 1.75, accuracy: 0.0001,
                    "Backoff must charge exactly 250 + 500 + 1000 ms to memory wait")
                XCTAssertEqual(actual, expected)
                XCTAssertEqual(tape.snapshot().map(\.input), controlSteps.map(\.input))
                XCTAssertEqual(tape.snapshot().map(\.before), controlSteps.map(\.before))
                XCTAssertEqual(tape.snapshot().map(\.quantized), controlSteps.map(\.quantized))
                XCTAssertEqual(script.waitingCount, 3)
                XCTAssertEqual(script.resumeCount, 1)
                XCTAssertTrue(script.lateDiagnostics.contains { $0.hasPrefix("Memory decision ") && $0.contains("waiting") })
                XCTAssertTrue(script.lateDiagnostics.contains { $0.hasPrefix("Memory resumed:") })
                XCTAssertEqual(engine.agentEffectiveKVBits, 8)
                await engine.unload()
            } catch {
                await engine.finishAgentPass(cancel: true); await engine.unload(); throw error
            }
        }
    }

    @MainActor
    func testSeededStochasticSamplingRetainsRNGAndPendingTokenAcrossWait() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            let prompt = Array(1...258)
            let parameters = GenerateParameters(maxTokens: 12, kvBits: 8, temperature: 10,
                prefillStepSize: 4, seed: 287)
            let (control, controlTape) = fixture()
            let expected = try await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(ampleMemory) {
                try await pass(prompt, engine: control, parameters: parameters)
            }
            let controlSteps = controlTape.snapshot()
            await control.unload()
            let (engine, tape) = fixture()
            let script = RecoveryWaitScript(target: .decode, release: .afterWaits(2))
            do {
                let actual = try await scriptedPass(prompt, engine: engine, script: script, parameters: parameters)
                XCTAssertEqual(actual.count, 12)
                XCTAssertGreaterThan(Set(actual).count, 1, "Exercise actual stochastic samples")
                XCTAssertEqual(actual, expected, "Waiting may not consume or reseed the iterator sampler")
                XCTAssertEqual(tape.snapshot().map(\.input), controlSteps.map(\.input))
                XCTAssertEqual(tape.snapshot().map(\.before), controlSteps.map(\.before))
                XCTAssertEqual(tape.snapshot().map(\.quantized), controlSteps.map(\.quantized))
                XCTAssertEqual(script.waitingCount, 2)
                XCTAssertEqual(script.resumeCount, 1)
                await engine.unload()
            } catch {
                await engine.finishAgentPass(cancel: true); await engine.unload(); throw error
            }
        }
    }

    @MainActor
    func testPrefillWaitPreservesTheExactInputAndDoesNotRepeatEvaluatedPieces() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            let prompt = Array(1...24)
            let (engine, tape) = fixture()
            let script = RecoveryWaitScript(target: .prefill, release: .afterWaits(3))
            do {
                let tokens = try await scriptedPass(prompt, engine: engine, script: script)
                XCTAssertEqual(tokens, expectedTokens(prompt))
                let consumed = tape.snapshot().flatMap(\.input)
                XCTAssertEqual(Array(consumed.prefix(prompt.count)), prompt)
                XCTAssertEqual(consumed.count, prompt.count + tokens.count)
                XCTAssertEqual(script.waitingCount, 3)
                XCTAssertEqual(script.resumeCount, 1)
                XCTAssertTrue(script.diagnostics.contains { $0.hasPrefix("Memory resumed:") })
                await engine.unload()
            } catch {
                await engine.finishAgentPass(cancel: true); await engine.unload(); throw error
            }
        }
    }

    @MainActor
    func testContinuousWarningTraversesFullHistoryPrefillDecodeAndThreeWarmPassesWithExactState() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            let thread = ChatThread()
            thread.kvCacheMode = .off
            thread.kvGroupSize = 64
            thread.quantizedKVStart = 0
            thread.maxKVSize = 0
            thread.temperature = 0
            thread.topP = 1
            thread.topK = 0
            thread.minP = 0
            thread.repetitionPenalty = 1
            thread.presencePenalty = 0
            thread.frequencyPenalty = 0
            thread.thinkingEnabled = false
            let requested = ChatGenerationSettings(thread: thread)
            var parameters = GenerationPolicy.parameters(for: requested)
            parameters.maxTokens = 3
            parameters.prefillStepSize = 4
            let requestedParameters = parameters
            XCTAssertNil(requestedParameters.kvBits)
            let (engine, tape) = fixture()
            let script = RecoveryWarningRunScript()
            do {
                try await MLXAgentMemoryRecovery.$snapshotProviderForTesting.withValue({ _ in try script.snapshot() }) {
                    try await MLXAgentMemoryRecovery.$eventForTesting.withValue({ name, _ in script.event(name) }) {
                        try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(1_024) {
                            var session: UUID?
                            // One cold pass followed by three genuine warm passes.
                            for (index, prompt) in [Array(1...24), Array(1...40), Array(1...56), Array(1...72)].enumerated() {
                                let start = tape.snapshot().count
                                let generated = try await pass(prompt, engine: engine, parameters: requestedParameters)
                                XCTAssertEqual(generated, expectedTokens(prompt))
                                let metrics = try XCTUnwrap(engine.lastQwenPassMetrics)
                                let steps = Array(tape.snapshot().dropFirst(start))
                                XCTAssertFalse(steps.isEmpty)
                                var evaluated = Array(prompt.prefix(metrics.reusedPrefixTokens))
                                for step in steps {
                                    let value = RecoveryFixtureModel.accumulated(evaluated)
                                    XCTAssertEqual(step.before.value, value)
                                    XCTAssertEqual(step.before.consumed, evaluated.count)
                                    XCTAssertEqual(step.before.attentionOffset, evaluated.count)
                                    XCTAssertEqual(step.before.attentionTokens, evaluated)
                                    XCTAssertEqual(step.before.modelValue ?? 0, value)
                                    XCTAssertEqual(step.before.modelConsumed ?? 0, evaluated.count)
                                    XCTAssertFalse(step.quantized,
                                        "A fitting warning must not force a precision change or rewrite requested Off.")
                                    evaluated += step.input
                                }
                                XCTAssertEqual(evaluated, prompt + generated,
                                    "The full pipeline must evaluate every required token once without a replay or dropped tail.")
                                if index == 0 {
                                    session = engine.liveAgentContinuationSessionID
                                    XCTAssertEqual(metrics.reusedPrefixTokens, 0)
                                } else {
                                    XCTAssertEqual(engine.liveAgentContinuationSessionID, session)
                                    XCTAssertGreaterThan(metrics.reusedPrefixTokens, 0, metrics.line)
                                    XCTAssertLessThan(metrics.newlyEvaluatedTokens, prompt.count, metrics.line)
                                }
                                XCTAssertEqual(ChatGenerationSettings(thread: thread), requested)
                                XCTAssertNil(requestedParameters.kvBits)
                                XCTAssertNil(engine.agentEffectiveKVBits)
                            }
                        }
                    }
                }
                let counts = script.counts
                XCTAssertGreaterThan(counts.reads, 12, "Exercise memory admission during both prefill and decode.")
                XCTAssertEqual(counts.decodeBoundaries, 12, "All four passes must traverse the actual async decode wrapper.")
                XCTAssertEqual(counts.waits, 0)
                XCTAssertEqual(counts.resumes, 0)
                await engine.unload()
            } catch {
                await engine.finishAgentPass(cancel: true)
                await engine.unload()
                throw error
            }
        }
    }

    @MainActor
    func testStopAndUnloadDuringMemoryWaitJoinProducerWithoutLateTokens() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            for unload in [false, true] {
                let (engine, tape) = fixture()
                let script = RecoveryWaitScript(target: .decode, release: .never)
                let worker = Task { @MainActor in
                    try await self.scriptedPass(Array(1...258), engine: engine, script: script)
                }
                defer { worker.cancel() }
                for _ in 0..<500 {
                    if script.waitingCount > 0 { break }
                    try await Task.sleep(for: .milliseconds(10))
                }
                XCTAssertGreaterThan(script.waitingCount, 0, "Must exercise an actual suspended producer")
                let beforeStop = tape.snapshot().count
                let started = ContinuousClock.now
                if unload { await engine.unload() }
                else { worker.cancel(); await engine.finishAgentPass(cancel: true) }
                _ = await worker.result
                XCTAssertLessThan(started.duration(to: .now), .seconds(2))
                let joinedCalls = tape.snapshot().count
                XCTAssertEqual(joinedCalls, beforeStop)
                try await Task.sleep(for: .milliseconds(300))
                XCTAssertEqual(tape.snapshot().count, joinedCalls, "No model work may outlive the joined Stop")
                XCTAssertEqual(script.resumeCount, 0)
                XCTAssertFalse(engine._hasOwnedManagedMLXPreparationForTesting)
                if !unload {
                    let tokens = try await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(ampleMemory) {
                        try await pass(Array(1...24), engine: engine)
                    }
                    XCTAssertEqual(tokens, expectedTokens(Array(1...24)))
                    await engine.unload()
                } else { XCTAssertFalse(engine.isModelLoaded) }
            }
        }
    }

}

private final class Build289BusyProducerProbe: @unchecked Sendable {
    let startGate = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private var stop: (@Sendable () -> Void)?
    private var stoppedAt: Double?
    private var finishedAt: Double?
    private var firstAt: Double?
    private var lastAt: Double?
    private var calls = 0
    func install(_ stop: @escaping @Sendable () -> Void) { lock.withLock { self.stop = stop } }
    func decode(_ count: Int) {
        if count == 0 { _ = startGate.wait(timeout: .now() + 3) }
        let action = lock.withLock { () -> (@Sendable () -> Void)? in
            let now = ProcessInfo.processInfo.systemUptime
            if firstAt == nil { firstAt = now }
            lastAt = now; calls += 1
            if count == 10 { stoppedAt = now; return stop }
            return nil
        }
        action?()
    }
    func finish() { lock.withLock { finishedAt = ProcessInfo.processInfo.systemUptime } }
    var finished: Bool { lock.withLock { finishedAt != nil } }
    var receipt: (attempts: Int, decode: Double, stop: Double) {
        lock.withLock { (calls, (lastAt ?? 0) - (firstAt ?? 0), (finishedAt ?? 0) - (stoppedAt ?? 0)) }
    }
}

extension Build286MemoryRecoveryTests {
    @MainActor
    func testBuild289ProducerAndStopDoNotWaitForBusyMainActorWithCapturedStateSize() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            // Measured ZRUNTIMESTATEDATA size of run495 in the supplied store copy.
            // Matching size avoids shipping private history or personal paths.
            let capturedSize = 504_732
            var history = AgentRuntime.AgentState(task: "")
            history.progressSummary = ""
            let base = try JSONEncoder().encode(history).count
            history.progressSummary = String(repeating: "r", count: capturedSize - base)
            let blob = try JSONEncoder().encode(history)
            XCTAssertEqual(blob.count, capturedSize)
            let record = AgentRunRecord(goal: "Saved history fixture")
            record.runtimeStateData = blob
            let message = StoredMessage(role: "assistant", content: "<think>" + String(repeating: "long reasoning ", count: 32_000))
            _ = record.runtimeState; _ = message.parsedThinking

            for pressure in [NativeMLXMemoryPlanner.Pressure.normal, .warning] {
                var durations: [Double] = []
                for busy in [false, true] {
                    let (engine, tape) = fixture()
                    let probe = Build289BusyProducerProbe()
                    var delivered = 0
                    var snapshot = ampleMemory
                    snapshot.pressure = pressure
                    let measuredSnapshot = snapshot
                    let stream = try await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(measuredSnapshot) {
                        try await MLXAgentMemoryRecovery.$eventForTesting.withValue({ name, count in
                            if name == "decode" { probe.decode(count) }
                        }) {
                            try await engine.fullHistoryAgentPassStream(system: "Busy fixture",
                                messages: [.user(Array(1...254).map(String.init).joined(separator: ","))], tools: [],
                                parameters: .init(maxTokens: 128, kvBits: 8, kvGroupSize: 32, quantizedKVStart: 256, temperature: 0, prefillStepSize: 4),
                                thinkingEnabled: false, reasoningStrength: .none,
                                promptCacheDiagnostic: { _ in await MainActor.run { delivered += 1 } })
                        }
                    }
                    // Observe the existing producer task without app-target test
                    // hooks. Stream cancellation can finish its consumer earlier.
                    let ownerSlot = try XCTUnwrap(Mirror(reflecting: engine).children.first {
                        $0.label == "activeMLXFullHistoryGeneration"
                    }?.value)
                    let owner = try XCTUnwrap(Mirror(reflecting: ownerSlot).children.first?.value)
                    let producer = try XCTUnwrap(Mirror(reflecting: owner).children.first {
                        $0.label == "task"
                    }?.value as? Task<Void, Never>)
                    let joinedProducer = Task.detached { await producer.value; probe.finish() }
                    let consumer = Task.detached {
                        do { for try await _ in stream {} } catch {}
                    }
                    probe.install { consumer.cancel() }
                    let beforeDelivery = delivered
                    probe.startGate.signal()
                    var busyIterations = 0
                    if busy {
                        let deadline = ProcessInfo.processInfo.systemUptime + 3
                        while !probe.finished && ProcessInfo.processInfo.systemUptime < deadline {
                            // Synchronous CPU work on the real main actor; no sleep
                            // stands in for UI contention or producer progress.
                            _ = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: blob)
                            _ = ThinkingParser.parse(message.content)
                            _ = record.runtimeState; _ = message.parsedThinking
                            busyIterations += 1
                        }
                        XCTAssertGreaterThan(busyIterations, 0)
                        XCTAssertEqual(delivered, beforeDelivery, "The main-actor sink was unavailable throughout this interval")
                        XCTAssertTrue(probe.finished, "Decode/Stop must finish while the main actor remains occupied")
                    }
                    await consumer.value
                    await joinedProducer.value
                    let generatedTokens = engine.liveGenerationTokenProgress.count
                    await engine.finishAgentPass(cancel: true)
                    let joined = tape.snapshot().count
                    XCTAssertGreaterThanOrEqual(generatedTokens, 10)
                    XCTAssertLessThan(generatedTokens, 128, "Stop must truncate production before its natural token limit")
                    XCTAssertLessThan(probe.receipt.stop, 0.5)
                    XCTAssertFalse(engine._hasOwnedManagedMLXPreparationForTesting)
                    XCTAssertEqual(tape.snapshot().count, joined)
                    durations.append(probe.receipt.decode)
                    let attachment = XCTAttachment(string: "pressure=\(pressure) busy=\(busy) tokens=\(generatedTokens) decodeAttempts=\(probe.receipt.attempts) decodeWall=\(probe.receipt.decode) stopWall=\(probe.receipt.stop) uiIterations=\(busyIterations) stateBytes=\(blob.count)")
                    attachment.lifetime = .keepAlways; add(attachment)
                    await engine.unload()
                }
                XCTAssertLessThan(durations[1], durations[0] * 4 + 0.15,
                                  "Busy UI must not gate producer throughput")
            }
        }
    }

    func testBuild289CacheCapacityQueriesUseActualBlocksAndRecurrentState() {
        let simple = KVCacheSimple()
        let entries = MLXArray.ones([1, 1, 255, 64])
        _ = simple.update(keys: entries, values: entries)
        XCTAssertFalse(simple.requiresCapacityGrowth(for: 1))
        _ = simple.update(keys: entries[.ellipsis, ..<1, 0...], values: entries[.ellipsis, ..<1, 0...])
        XCTAssertTrue(simple.requiresCapacityGrowth(for: 1))
        XCTAssertFalse(MambaCache().requiresCapacityGrowth(for: 1))
        let rotating = RotatingKVCache(maxSize: 256)
        _ = rotating.update(keys: entries, values: entries)
        XCTAssertTrue(rotating.requiresCapacityGrowth(for: 1))
        let single = entries[.ellipsis, ..<1, 0...]
        _ = rotating.update(keys: single, values: single)
        XCTAssertFalse(rotating.requiresCapacityGrowth(for: 1))
        let chunked = ChunkedKVCache(chunkSize: 128)
        let long = MLXArray.ones([1, 1, 1023, 64])
        _ = chunked.update(keys: long, values: long)
        chunked.maybeTrimFront()
        XCTAssertFalse(chunked.requiresCapacityGrowth(for: 1))
        _ = chunked.update(keys: single, values: single)
        XCTAssertTrue(chunked.requiresCapacityGrowth(for: 1))
        _ = chunked.update(keys: single, values: single)
        XCTAssertFalse(chunked.requiresCapacityGrowth(for: 1), "Absolute offset must not turn a trimmed cache into per-token admission")
        XCTAssertTrue(CacheList(MambaCache(), simple).requiresCapacityGrowth(for: 1))
    }
}


extension Build286MemoryRecoveryTests {
    func testExactCycleStopsActualNativeProducerBeforeAnyConsumerRuns() async throws {
        for prefix in ["Normal prefix ", "<think>Reasoning prefix ", #"<tool_call><function=write_file><parameter=content>"#] {
            let tokenizer = RecoveryEOSFixtureTokenizer()
            let capture = AgentPassCapture()
            let text = prefix + String(repeating: "abcde", count: 2000)
            let (stream, producer) = AgentPassScope.$current.withValue(capture) {
                let boundary = AgentForeignRoleBoundaryTokenIterator(
                    RecoveryAbortedAtLimitIterator(tokens: tokenizer.encode(text: text, addSpecialTokens: false), aborts: false),
                    tokenizer: tokenizer, markers: [], state: nil, capture: nil, stopToken: nil)
                return MLXLMCommon.generateTask(promptTokenCount: 0,
                    modelConfiguration: ModelConfiguration(id: "repetition-fixture"), tokenizer: tokenizer, iterator: boundary)
            }
            // The producer completes while presentation is deliberately idle.
            await producer.value
            let receipt = try XCTUnwrap(capture.repetition?.receipt)
            XCTAssertEqual(receipt.period, 5)
            // The exact token rule also applies inside an unfinished tool argument.
            // Only the prose heuristic exempts file content. Keep this bound
            // strict so a fallback to the 3,072-token rule cannot go unnoticed.
            XCTAssertGreaterThanOrEqual(receipt.unitsCut + 5, 256)
            XCTAssertLessThan(receipt.unitsCut + 5, 300)
            XCTAssertEqual(receipt.zone, prefix.hasPrefix("<tool_call>") ? "tool_arguments" : (prefix.hasPrefix("<think>") ? "reasoning" : "answer"))
            print("N6 producer prefix=\(prefix) \(receipt.trace)")
            XCTAssertEqual(capture.repetition?.parsePrefix, prefix + "abcde")
            var stop: GenerateStopReason?
            for await event in stream { if case .info(let info) = event { stop = info.stopReason } }
            XCTAssertEqual(stop, .cancelled)
        }
    }
}

private struct Build292EmptyStopTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = "<eos>"
    let unknownToken: String? = "<unk>"
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { text.utf8.map(Int.init) }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        String(decoding: tokenIds.filter { $0 > 0 && $0 < 256 }.map(UInt8.init), as: UTF8.self)
    }
    func convertTokenToId(_ token: String) -> Int? {
        switch token { case "<eos>": 0; case "<extra-eos>": 258; case "<unk>": 259; default: nil }
    }
    func convertIdToToken(_ id: Int) -> String? { decode(tokenIds: [id], skipSpecialTokens: false) }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] { [] }
}

extension Build286MemoryRecoveryTests {
    func testEmptyEOSAndAlternateTerminalIDsReachTheConsumerWithoutRepetition() async throws {
        let tokenizer = Build292EmptyStopTokenizer()
        let config = ModelConfiguration(id: "terminal-fixture", extraEOSTokens: ["<extra-eos>"], eosTokenIds: [257])
        let terminals = AgentForeignRoleBoundaryPolicy.terminalTokenIDs(configuration: config, tokenizer: tokenizer)
        XCTAssertEqual(terminals, [0, 257, 258, 259])
        for asynchronous in [false, true] {
            for terminal in terminals {
                for prefix in ["a", "<fo"] {
                    let capture = AgentPassCapture()
                    let tokens = tokenizer.encode(text: prefix, addSpecialTokens: false) + [terminal, 98]
                    var iterator = AgentPassScope.$current.withValue(capture) {
                        AgentForeignRoleBoundaryTokenIterator(
                            RecoveryAbortedAtLimitIterator(tokens: tokens, aborts: false), tokenizer: tokenizer,
                            markers: ["<foreign>"], state: nil, capture: nil, stopToken: 0,
                            terminalTokenIDs: terminals)
                    }
                    var seen: [Int] = []
                    if asynchronous { while let token = await iterator.nextAsync() { seen.append(token) } }
                    else { while let token = iterator.next() { seen.append(token) } }
                    XCTAssertEqual(seen, Array(tokens.dropLast()))
                    XCTAssertEqual(iterator.tokenCount, tokens.count - 1, "Never decode beyond the real terminal token")
                    XCTAssertFalse(iterator.generationAborted); XCTAssertNil(capture.repetition)
                }
            }
            let capture = AgentPassCapture()
            var iterator = AgentPassScope.$current.withValue(capture) {
                AgentForeignRoleBoundaryTokenIterator(
                    RecoveryAbortedAtLimitIterator(tokens: [97, 300, 98, 0, 99], aborts: false), tokenizer: tokenizer,
                    markers: nil, state: nil, capture: nil, stopToken: 0, terminalTokenIDs: terminals)
            }
            var seen: [Int] = []
            if asynchronous { while let token = await iterator.nextAsync() { seen.append(token) } }
            else { while let token = iterator.next() { seen.append(token) } }
            XCTAssertEqual(seen, [97, 300, 98, 0], "An empty decoded nonterminal remains a real token")
            XCTAssertNil(capture.repetition)
        }
    }
}

extension Build286MemoryRecoveryTests {
    @MainActor
    func testN9Run104AgentAdvancesAtEveryStable512WindowWithAdaptive32TokenTail() async throws {
        try await withDeterministicMemory(timeout: 120) {
            let tape = RecoveryFixtureTape(recordsAttentionTokens: false), engine = LLMEngine()
            let suffix = [81, 82, 83, 84, 85, 86]
            engine._installChatContainerForTesting(ModelContainer(context: .init(
                configuration: .init(id: "n9-run104-quantized-hybrid"), model: RecoveryFixtureModel(tape: tape),
                processor: RecoveryFixtureProcessor(generationSuffix: suffix), tokenizer: RecoveryFixtureTokenizer())))
            engine.configureAgentEffectiveKVBits(8)
            var previous = 0
            do {
                for count in [32_270, 32_885, 35_606, 36_893, 39_736, 43_652] {
                    let history = Array(repeating: 7, count: count - suffix.count)
                    let start = tape.snapshot().count
                    let stream = try await engine.fullHistoryAgentPassStream(system: "n9 run104 fixture",
                        messages: [.user(history.map(String.init).joined(separator: ","))], tools: [],
                        parameters: GenerateParameters(maxTokens: 3, kvGroupSize: 64, temperature: 0, prefillStepSize: 512),
                        thinkingEnabled: false, reasoningStrength: .none)
                    for try await _ in stream {}
                    await engine.finishAgentPass(cancel: false)
                    let cost = try XCTUnwrap(engine.completedPromptCost)
                    let limit = MLXPromptCheckpointPolicy.checkpointLimit(stablePrefix: history.count,
                        promptCount: count, window: 512)
                    XCTAssertEqual(cost.checkpoint, .advanced)
                    XCTAssertEqual(cost.checkpointTokens, limit)
                    XCTAssertEqual(cost.stablePrefixTokens, history.count)
                    XCTAssertEqual(cost.cachedTokens, previous)
                    XCTAssertEqual(cost.evaluatedTokens, count - previous)
                    XCTAssertTrue(ChatController.agentPromptCostDiagnostic(cost).contains("stablePrefix=\(history.count)"))
                    let steps = Array(tape.snapshot().dropFirst(start))
                    XCTAssertEqual(steps.first?.before.consumed, previous)
                    XCTAssertEqual(steps.reduce(0) { $0 + $1.input.count }, count - previous + 3)
                    print("N9_RUN104 prompt=\(count) cached=\(previous) evaluated=\(count - previous) checkpoint=\(limit) stablePrefix=\(history.count)")
                    previous = limit
                }
                await engine.unload()
            } catch { await engine.finishAgentPass(cancel: true); await engine.unload(); throw error }
        }
    }
}

// MARK: - Qwen4 keeps an unquantized KV cache

extension Build286MemoryRecoveryTests {
    @MainActor
    private func installMetadata(_ engine: LLMEngine, architecture: String) {
        engine._installLoadedMetadataForTesting(DiscoveredModel(name: "Fixture", inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/fixture/\(architecture)"),
            format: .mlxSafetensors, architecture: architecture, kind: .llm,
            capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"),
            sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true
        )), tokensPerSecond: 1)
    }

    /// The pressure that converts another model's live cache to 8 bits leaves
    /// Qwen4's alone; neither a saved 8-bit adaptation nor an explicit 8-bit
    /// request reaches its cache.
    @MainActor
    func testQwen4AgentPassKeepsItsCacheUnquantizedUnderPressureThatConvertsOtherModels() async throws {
        try await withDeterministicMemory(simulateBackoff: true) { [self] in
            let pressure = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 104_000_000,
                usedPhysicalBytes: 0, allocatorActiveBytes: 0, allocatorCacheBytes: 0, reserveBytes: 0,
                recommendedWorkingSetBytes: 104_000_000, processFootprintBytes: 0, pressure: .normal)
            let prompt = Array(1...24)
            try await MLXAgentMemoryRecovery.$snapshotForTesting.withValue(pressure) {
                try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(1_024) {
                    for architecture in ["qwen3_5", "qwen4_moe_text", "qwen4_exp"] {
                        let keepsFloating = architecture != "qwen3_5"
                        for bits in [nil, 8] as [Int?] {
                            let (engine, tape) = fixture()
                            installMetadata(engine, architecture: architecture)
                            engine.configureAgentEffectiveKVBits(8)
                            XCTAssertEqual(engine.agentEffectiveKVBits, keepsFloating ? nil : 8, architecture)
                            do {
                                let generated = try await pass(prompt, engine: engine, parameters: GenerateParameters(
                                    maxTokens: 3, kvBits: bits, temperature: 0, prefillStepSize: 4))
                                XCTAssertEqual(generated, expectedTokens(prompt), architecture)
                                let quantized = tape.snapshot().contains { $0.quantized }
                                XCTAssertEqual(quantized, !keepsFloating, "\(architecture) bits \(String(describing: bits))")
                                if keepsFloating { XCTAssertNil(engine.agentEffectiveKVBits, architecture) }
                                await engine.unload()
                            } catch { await engine.unload(); throw error }
                        }
                    }
                }
            }
        }
    }

    /// A state measured on a 32 GB Mac when the app converted Qwen4's cache: 11K
    /// cached tokens, footprint 21.65 GB, Metal working set 26.8 GB, KV
    /// setting off. Qwen4 now keeps full 512-token pieces and its cache.
    private static let qwen4Sparse = NativeMLXMemoryPlanner.SparseAttention(
        tokenBudget: 2_048, compressRatio: 4, indexerHeads: 4)

    private func qwen4Cache(keys: Int, layers: Int = 10, headDimension: Int = 256) -> [KVCache] {
        (0..<layers).map { _ in
            let attention = KVCacheSimple()
            attention.state = [MLXArray.zeros([1, 2, keys, headDimension], dtype: .bfloat16),
                               MLXArray.zeros([1, 2, keys, headDimension], dtype: .bfloat16)]
            return CacheList(attention, MambaCache())
        }
    }

    private func measuredSnapshot(keys: Int, headroomShift: Int64 = 0) -> NativeMLXMemoryPlanner.Snapshot {
        // About 24 KB of cache per token beyond the measured 11K.
        let grown = UInt64(max(0, keys - 11_264)) * 24_000
        let physical: UInt64 = 32 * 1_024 * 1_024 * 1_024
        var snapshot = NativeMLXMemoryPlanner.Snapshot(physicalBytes: physical,
            usedPhysicalBytes: physical - 8_200_000_000 + grown,
            allocatorActiveBytes: 21_140_000_000 + grown, allocatorCacheBytes: 0, reserveBytes: 0,
            recommendedWorkingSetBytes: UInt64(Int64(26_800_000_000) + headroomShift),
            processFootprintBytes: 21_650_000_000 + grown, pressure: .normal)
        snapshot.runtimeReserveBytes = NativeMLXRuntimeTelemetry.runtimeWorkspaceReserveBytes
        snapshot.swapUsedBytes = 290_000_000
        return snapshot
    }

    private func qwen4Recovery(model: any LanguageModel, sparse: NativeMLXMemoryPlanner.SparseAttention?) -> MLXAgentMemoryRecovery {
        MLXAgentMemoryRecovery(parameters: GenerateParameters(temperature: 0, prefillStepSize: 512),
            supportsQuantization: LLMEngine.recoveryMayQuantizeKVCache(model, architecture: "qwen4_moe"),
            fallbackBytesPerToken: 24_000, fallbackFixedBytes: 0,
            attentionHeads: 16, sparseAttention: sparse, reserveBytes: 0, diagnostics: nil)
    }

    func testQwen4RecoveryAtAMeasured32GBStateKeepsFull512PiecesAndItsCache() throws {
        let model = RecoveryFixtureModel(tape: RecoveryFixtureTape())
        XCTAssertTrue(LLMEngine.recoveryMayQuantizeKVCache(model, architecture: "qwen3_5"))
        for architecture in ["qwen4_moe", "qwen4_moe_text", "qwen4_exp", "QWEN4_MOE"] {
            XCTAssertFalse(LLMEngine.recoveryMayQuantizeKVCache(model, architecture: architecture), architecture)
        }
        for keys in [11_264, 10_240, 30_720, 61_440] {
            var cache = qwen4Cache(keys: keys)
            let live = QwenContinuationBox(sessionID: UUID(), cache: cache, promptTokens: [1], fingerprint: fingerprint)
            let recovery = qwen4Recovery(model: model, sparse: Self.qwen4Sparse)
            let admitted = try MLXAgentMemoryRecovery.$snapshotForTesting.withValue(measuredSnapshot(keys: keys)) {
                try recovery.prepare(cache: &cache, live: live, maximumTokens: 512)
            }
            XCTAssertEqual(admitted, 512, "\(keys) keys")
            XCTAssertNil(recovery.effectiveBits, "\(keys) keys")
            XCTAssertTrue(cache.allSatisfy { list in
                MLXPromptCheckpointPolicy.children(of: list as! CacheList).first.map { type(of: $0) == KVCacheSimple.self } == true
            }, "\(keys) keys")
        }
    }

    /// Real shortages still shrink the piece or refuse it, and a model without
    /// sparse attention keeps the dense estimate: at 60K keys on the same Mac
    /// its 512-token piece does not fit.
    func testQwen4RecoveryStillShrinksOrRefusesWhenMemoryDoesNotAllowAndDenseModelsKeepTheirEstimate() throws {
        let model = RecoveryFixtureModel(tape: RecoveryFixtureTape())
        for keys in [10_240, 61_440] {
            var cache = qwen4Cache(keys: keys)
            let live = QwenContinuationBox(sessionID: UUID(), cache: cache, promptTokens: [1], fingerprint: fingerprint)
            let recovery = qwen4Recovery(model: model, sparse: Self.qwen4Sparse)
            // Metal's working set barely above what is already committed.
            let tight = measuredSnapshot(keys: keys, headroomShift: -4_500_000_000)
            let admitted = MLXAgentMemoryRecovery.$snapshotForTesting.withValue(tight) {
                try? recovery.prepare(cache: &cache, live: live, maximumTokens: 512)
            }
            XCTAssertTrue(admitted == nil || admitted! < 512, "\(keys) keys: \(String(describing: admitted))")
            XCTAssertNil(recovery.effectiveBits)
        }
        var cache = qwen4Cache(keys: 61_440)
        let live = QwenContinuationBox(sessionID: UUID(), cache: cache, promptTokens: [1], fingerprint: fingerprint)
        let dense = qwen4Recovery(model: model, sparse: nil)
        let admitted = try MLXAgentMemoryRecovery.$snapshotForTesting.withValue(measuredSnapshot(keys: 61_440)) {
            try dense.prepare(cache: &cache, live: live, maximumTokens: 512)
        }
        XCTAssertLessThan(admitted, 512)
    }

    /// The sparse charge follows the model's own kernel eligibility: a Qwen4-type
    /// geometry its sparse prefill kernel does not run (96-wide heads) attends every
    /// key densely with the selection as its mask, and its indexer still runs.
    func testQwen4SparseChargeOnlyWhereTheSparseKernelRuns() throws {
        let model = RecoveryFixtureModel(tape: RecoveryFixtureTape())
        let sparse = try XCTUnwrap(Self.qwen4Sparse)
        XCTAssertTrue(qwen4ExpRunsSparsePrefill(heads: 16, kvHeads: 2, dimensions: 256, dtype: .bfloat16))
        XCTAssertFalse(qwen4ExpRunsSparsePrefill(heads: 16, kvHeads: 2, dimensions: 96, dtype: .bfloat16))
        func attention(_ demand: NativeMLXMemoryPlanner.Demand) -> UInt64 {
            demand.workspaceBytes - demand.workspaceCoveredByRuntimeReserveBytes
        }
        func dense(keys: Int, tokens: Int, dimension: Int) -> UInt64 {
            NativeMLXMemoryPlanner.floatingAttentionWorkspaceBytes(heads: 16, keyTokens: keys, queryTokens: tokens,
                headDimension: dimension, valueHeadDimension: dimension, kvHeads: 2, scalarBytes: 2)
        }
        for held in [10_240, 30_720, 61_440] {
            let keys = held + 512
            let indexer = sparse.indexerWorkspaceBytes(keyTokens: keys, queryTokens: 512)
            XCTAssertGreaterThan(indexer, 0)
            // Unsupported geometry: dense over every key, plus the indexer.
            let narrow = qwen4Recovery(model: model, sparse: sparse)
                .admissionDemandForTesting(cache: qwen4Cache(keys: held, layers: 1, headDimension: 96), tokens: 512)
            XCTAssertEqual(attention(narrow), dense(keys: keys, tokens: 512, dimension: 96) + indexer, "\(held) keys")
            // The measured geometry keeps the sparse charge.
            let real = qwen4Recovery(model: model, sparse: sparse)
                .admissionDemandForTesting(cache: qwen4Cache(keys: held, layers: 1), tokens: 512)
            XCTAssertEqual(attention(real), dense(keys: 2_052, tokens: 512, dimension: 256) + indexer, "\(held) keys")
            // A model without sparse attention keeps the dense estimate over every key.
            let other = qwen4Recovery(model: model, sparse: nil)
                .admissionDemandForTesting(cache: qwen4Cache(keys: held, layers: 1), tokens: 512)
            XCTAssertEqual(attention(other), dense(keys: keys, tokens: 512, dimension: 256), "\(held) keys")
            XCTAssertLessThan(attention(real), attention(other))
        }
    }
}
