import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest
@testable import LLMini

/// What one forward of the toy model read, and against how many cached keys.
private struct N32Forward: Equatable, Sendable {
    let tokens: Int
    let keysBefore: Int
    let visual: Bool
}

/// Everything the toy model's next token depends on.
private struct N32Digest: Equatable, Sendable {
    let recurrent: Int
    let consumed: Int
    let attentionOffset: Int
    let attention: Int
    let stateValue: Int?
    let stateCount: Int?
}

private final class N32Tape: @unchecked Sendable {
    private let lock = NSLock()
    private var forwards: [N32Forward] = []
    private var last: N32Digest?
    func record(_ forward: N32Forward, _ digest: N32Digest) {
        lock.withLock { forwards.append(forward); last = digest }
    }
    var count: Int { lock.withLock { forwards.count } }
    func since(_ start: Int) -> [N32Forward] { lock.withLock { Array(forwards.dropFirst(start)) } }
    var digest: N32Digest? { lock.withLock { last } }
}

/// The run trace's lines, as the Agent loop's diagnostic sink receives them.
private final class N32Lines: @unchecked Sendable {
    private let lock = NSLock()
    private var lines: [String] = []
    func append(_ line: String) { lock.withLock { lines.append(line) } }
    var all: [String] { lock.withLock { lines } }
}

/// A model with no weights whose next token depends on every token it has
/// read: through a recurrent value, through every key its attention cache
/// holds, and (when it carries one) through its model state. A cache credited
/// with tokens it does not hold, or continued from the wrong state, changes
/// the tokens it generates. Never owner weights.
private final class N32VisualModel: Module, LanguageModel, MLXVisualPromptSupporting, @unchecked Sendable {
    enum CacheKind: Sendable { case hybrid, attention, rotating }
    static let geometry = MLXVisualPrompt.Geometry(start: 170, end: 171, image: 172, video: 173, merge: 2)
    static let stateValueKey = LMOutput.Key<Int>("n32.fixture.value")
    static let stateCountKey = LMOutput.Key<Int>("n32.fixture.count")

    let tape: N32Tape
    let cacheKind: CacheKind
    let carriesState: Bool
    let continuesVisualPrompts: Bool
    let honorsWindow: Bool

    init(tape: N32Tape, cacheKind: CacheKind, carriesState: Bool, continuesVisualPrompts: Bool = true,
         honorsWindow: Bool = true) {
        self.tape = tape
        self.cacheKind = cacheKind
        self.carriesState = carriesState
        self.continuesVisualPrompts = continuesVisualPrompts
        self.honorsWindow = honorsWindow
    }

    var visualPromptGeometry: MLXVisualPrompt.Geometry? { continuesVisualPrompts ? Self.geometry : nil }
    /// The image-bearing remainder is forwarded in pieces of the given window.
    var visualPrefillHonorsWindow: Bool { honorsWindow }

    func newCache(parameters: GenerateParameters?) -> [KVCache] {
        switch cacheKind {
        case .hybrid: [MambaCache(), KVCacheSimple()]
        case .attention: [KVCacheSimple()]
        // Large enough never to rotate here: the kind alone decides that it cannot rewind.
        case .rotating: [MambaCache(), RotatingKVCache(maxSize: 16_384, keep: 4)]
        }
    }

    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
        var values = input.text.tokens.flattened().asArray(Int32.self)
        let visual = input.image != nil || input.video != nil
        if visual {
            // Each group of merge² prepared patches stands in one placeholder token.
            let mergeArea = Self.geometry.merge * Self.geometry.merge
            for (pad, pixels) in [(Self.geometry.image, input.image?.pixels), (Self.geometry.video, input.video?.pixels)] {
                let rows = pixels?.flattened().asArray(Int32.self) ?? []
                var row = 0
                for index in values.indices where values[index] == Int32(pad) {
                    guard row + mergeArea <= rows.count else { throw CocoaError(.fileReadCorruptFile) }
                    values[index] = 200 + rows[row ..< row + mergeArea].reduce(0, +) / Int32(mergeArea)
                    row += mergeArea
                }
                guard row == rows.count else { throw CocoaError(.fileReadCorruptFile) }
            }
        }
        guard !values.isEmpty else { throw CocoaError(.fileReadCorruptFile) }
        let step = honorsWindow ? max(1, windowSize ?? 512) : values.count
        var carried = state
        var output: LMOutput?
        var start = 0
        while start < values.count {
            let end = min(start + step, values.count)
            let result = consume(values[start ..< end].map(Int.init), cache: cache, state: carried, visual: visual)
            carried = result.state
            output = result
            start = end
        }
        return .logits(output!)
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?) -> LMOutput {
        consume(input.tokens.flattened().asArray(Int32.self).map(Int.init), cache: cache ?? [], state: state, visual: false)
    }

    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray {
        consume(input.flattened().asArray(Int32.self).map(Int.init), cache: cache ?? [], state: nil, visual: false).logits
    }

    private func consume(_ tokens: [Int], cache: [KVCache], state: LMOutput.State?, visual: Bool) -> LMOutput {
        let recurrent = cache.compactMap { $0 as? MambaCache }.first
        guard let attention = cache.last as? BaseKVCache, !(attention is ArraysCache) else {
            preconditionFailure("The fixture requires its declared cache layers")
        }
        let keysBefore = attention.offset
        // Without a recurrent layer nothing but the keys (and the state) carries the history.
        var value = 0, consumed = keysBefore + tokens.count
        if let recurrent {
            value = recurrent[0]?.item(Int.self) ?? 0
            for token in tokens { value = (value * 31 + token) % 4_093 }
            consumed = (recurrent[1]?.item(Int.self) ?? 0) + tokens.count
            recurrent[0] = MLXArray(Int32(value))
            recurrent[1] = MLXArray(Int32(consumed))
        }
        let entries = MLXArray(tokens.map(Int32.init)).reshaped([1, 1, tokens.count, 1])
        let updated = attention.update(keys: entries, values: entries)
        eval(updated.0, updated.1)
        if let recurrent { eval(recurrent[0]!, recurrent[1]!) }
        // Every key the cache holds, in order: what attention would read.
        let held = updated.0.flattened().asArray(Int32.self)
        let attentionValue = held.reduce(0) { ($0 * 33 + Int($1)) % 65_521 }

        var carried: LMOutput.State?
        var stateValue: Int?, stateCount: Int?
        if carriesState {
            var running = state?[Self.stateValueKey] ?? 0
            for token in tokens { running = (running * 37 + token) % 8_191 }
            let count = (state?[Self.stateCountKey] ?? 0) + tokens.count
            var next = LMOutput.State()
            next[Self.stateValueKey] = running
            next[Self.stateCountKey] = count
            carried = next
            stateValue = running
            stateCount = count
        }
        tape.record(.init(tokens: tokens.count, keysBefore: keysBefore, visual: visual),
            .init(recurrent: value, consumed: consumed, attentionOffset: attention.offset,
                  attention: attentionValue, stateValue: stateValue, stateCount: stateCount))
        let next = 64 + (value + attentionValue + (stateValue ?? 0) + (stateCount ?? 0) * 7) % 64
        var logits = Array(repeating: Float(-10), count: 128)
        logits[next] = 10
        return LMOutput(logits: MLXArray(logits).reshaped([1, 1, logits.count]), state: carried)
    }
}

/// Text becomes one token per byte; an image becomes a block of placeholder
/// tokens with its prepared patches. The generation suffix is the part a
/// stored history does not have.
private struct N32Processor: UserInputProcessor {
    static let generationSuffix = [6, 7, 8]

    func prepare(input: UserInput) async throws -> LMInput {
        guard case .chat(let messages) = input.prompt else { throw CocoaError(.fileReadCorruptFile) }
        let geometry = N32VisualModel.geometry
        let mergeArea = geometry.merge * geometry.merge
        let renderer = CIContext(options: [.useSoftwareRenderer: true])
        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)
        var tokens = [1, 2, 3, 4]
        var pixels: [Int32] = []
        var grids: [THW] = []
        for message in messages where message.role != .system {
            switch message.role {
            case .user: tokens.append(10)
            case .assistant: tokens.append(11)
            default: tokens.append(12)
            }
            tokens += message.content.utf8.map { 20 + Int($0) % 100 }
            for media in message.images {
                let image = try media.asCIImage()
                var rgba = [UInt8](repeating: 0, count: 4)
                renderer.render(image, toBitmap: &rgba, rowBytes: 4,
                    bounds: CGRect(origin: image.extent.origin, size: CGSize(width: 1, height: 1)),
                    format: .RGBA8, colorSpace: colorSpace)
                let grid = THW(1, 4, 4)
                grids.append(grid)
                pixels += Array(repeating: Int32(rgba[0]) / 8, count: grid.product)
                tokens.append(geometry.start)
                tokens += Array(repeating: geometry.image, count: grid.product / mergeArea)
                tokens.append(geometry.end)
            }
            tokens.append(5)
        }
        if input.additionalContext?["add_generation_prompt"] as? Bool != false { tokens += Self.generationSuffix }
        let ids = MLXArray(tokens.map(Int32.init)).reshaped([1, tokens.count])
        let image: LMInput.ProcessedImage? = pixels.isEmpty ? nil
            : .init(pixels: MLXArray(pixels).reshaped([pixels.count, 1]), frames: grids)
        return LMInput(text: .init(tokens: ids, mask: ones(like: ids)), image: image)
    }
}

private struct N32Tokenizer: MLXLMCommon.Tokenizer {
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

/// The measured memory the engine's admission reads. A 64 GB host with a
/// 3 GB execution reserve, as the native runtime reports it; only Metal's
/// headroom changes.
private final class N32Memory: @unchecked Sendable {
    static let gib: UInt64 = 1_024 * 1_024 * 1_024
    private let lock = NSLock()
    private var headroom: UInt64 = 40 * N32Memory.gib
    /// Metal headroom, in units of 1/1000 GiB.
    func setMetalHeadroom(milliGiB: UInt64) { lock.withLock { headroom = milliGiB * Self.gib / 1_000 } }
    func snapshot() -> NativeMLXMemoryPlanner.Snapshot { Self.snapshot(headroom: lock.withLock { headroom }) }
    static func snapshot(headroom free: UInt64) -> NativeMLXMemoryPlanner.Snapshot {
        let recommended = 48 * Self.gib
        return .init(physicalBytes: 64 * Self.gib, usedPhysicalBytes: 16 * Self.gib,
            allocatorActiveBytes: recommended - free, allocatorCacheBytes: 0, reserveBytes: 0,
            runtimeReserveBytes: 3 * Self.gib, recommendedWorkingSetBytes: recommended,
            processFootprintBytes: 16 * Self.gib, pressure: .normal, sampledAt: Date(timeIntervalSince1970: 0))
    }
}

/// The window screenshot `launch_app` hands to the pass after it must
/// not make that pass, or the text pass after it, read the conversation again.
final class N32LaunchImageCacheTests: XCTestCase {
    private struct Pass {
        let tokens: [Int]
        let metrics: QwenPassMetrics
        let receipt: ContextPassInspection
        let forwards: [N32Forward]
        let digest: N32Digest?
        let checkpoint: Int?
        /// How many times the step was started: one, plus one for every memory retry.
        let attempts: Int
        /// Prompt tokens this pass read: every forward that began before the cache held the whole prompt.
        var prefilled: Int {
            forwards.filter { $0.keysBefore < metrics.logicalPromptTokens }.reduce(0) { $0 + $1.tokens }
        }
    }

    @MainActor private final class Harness {
        let engine = LLMEngine()
        let tape = N32Tape()
        let memory: N32Memory
        var parameters = GenerateParameters(maxTokens: 3, temperature: 0, prefillStepSize: 512)
        var system = "n32 launch image fixture"
        /// Set to receive the trace's lines, as the Agent loop does.
        var traceLines: N32Lines?
        let traceLane = AgentPromptCachePassDiagnostics.Lane()

        private let model: @MainActor (N32Tape) -> N32VisualModel

        init(_ kind: N32VisualModel.CacheKind, carriesState: Bool, continuesVisualPrompts: Bool = true,
             honorsWindow: Bool = true, memory: N32Memory) {
            self.memory = memory
            model = { N32VisualModel(tape: $0, cacheKind: kind, carriesState: carriesState,
                continuesVisualPrompts: continuesVisualPrompts, honorsWindow: honorsWindow) }
            load()
        }

        /// Installs the model, as a load does; after `unload()`, as loading it again does.
        func load() {
            engine._installChatContainerForTesting(ModelContainer(context: .init(
                configuration: .init(id: "n32-launch-image"), model: model(tape),
                processor: N32Processor(), tokenizer: N32Tokenizer())))
            engine.beginContextInspection(runID: UUID(), threadID: UUID())
        }

        /// One step of the Agent loop, with the memory retry of
        /// `ChatController.performMLXAgentTurns`: a recoverable memory
        /// failure is recovered and the same step is started again.
        func pass(_ messages: [Chat.Message], observation: Chat.Message? = nil) async throws -> Pass {
            let start = tape.count
            var attempts = 0
            while true {
                attempts += 1
                do {
                    let sink: (@Sendable (String) async -> Void)? = traceLines.map { lines in { @Sendable line in lines.append(line) } }
                    let stream = try await engine.fullHistoryAgentPassStream(system: system,
                        messages: messages, tools: [], parameters: parameters, thinkingEnabled: false,
                        reasoningStrength: .none, computerObservation: observation,
                        promptCacheDiagnostic: sink, diagnosticLane: sink == nil ? nil : traceLane)
                    var text = ""
                    for try await event in stream { if case .chunk(let chunk) = event { text += chunk } }
                    await engine.finishAgentPass(cancel: false)
                    await traceLane.flush()
                    return Pass(tokens: N32Tokenizer().encode(text: text, addSpecialTokens: false),
                        metrics: try XCTUnwrap(engine.lastQwenPassMetrics),
                        receipt: try XCTUnwrap(engine.contextInspection?.snapshot.passes.last),
                        forwards: tape.since(start), digest: tape.digest,
                        checkpoint: engine.completedPromptCost?.checkpointTokens, attempts: attempts)
                } catch {
                    guard AgentMemoryFailure.isRecoverable(error), attempts < 4 else { throw error }
                    _ = try await engine.recoverAgentMemoryFailure(error, allowAutomatic8Bit: false)
                }
            }
        }
    }

    private static func text(_ label: String, _ count: Int) -> String {
        String(String(repeating: label + " ", count: count / (label.utf8.count + 1) + 1).prefix(count))
    }

    private static func screenshot(_ red: CGFloat = 1) -> Chat.Message {
        .user("[Screenshot of the window launch_app opened for Calculator: 64×64.]",
              images: [.ciImage(CIImage(color: CIColor(red: red, green: 0, blue: 0))
                .cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64)))])
    }

    @MainActor
    private func run(_ kind: N32VisualModel.CacheKind, carriesState: Bool, continuesVisualPrompts: Bool = true,
                     honorsWindow: Bool = true,
                     _ body: @escaping @MainActor (Harness) async throws -> Void) async throws {
        let memory = N32Memory()
        try await withDeterministicMemory(timeout: 120) {
            try await MLXAgentMemoryRecovery.$snapshotProviderForTesting.withValue({ _ in memory.snapshot() }) {
                let harness = Harness(kind, carriesState: carriesState, continuesVisualPrompts: continuesVisualPrompts,
                                      honorsWindow: honorsWindow, memory: memory)
                do { try await body(harness); await harness.engine.unload() }
                catch { await harness.engine.finishAgentPass(cancel: true); await harness.engine.unload(); throw error }
            }
        }
    }

    /// The same step read by an engine that has cached nothing.
    @MainActor
    private func cold(_ kind: N32VisualModel.CacheKind, carriesState: Bool, messages: [Chat.Message],
                      observation: Chat.Message? = nil) async throws -> Pass {
        let memory = N32Memory()
        let harness = Harness(kind, carriesState: carriesState, memory: memory)
        do {
            let pass = try await MLXAgentMemoryRecovery.$snapshotProviderForTesting.withValue({ _ in memory.snapshot() }) {
                try await harness.pass(messages, observation: observation)
            }
            await harness.engine.unload()
            XCTAssertEqual(pass.metrics.reusedPrefixTokens, 0, "the reference reads from an empty cache")
            return pass
        } catch { await harness.engine.finishAgentPass(cancel: true); await harness.engine.unload(); throw error }
    }

    /// A warm pass must leave the model exactly where a cold read of the same step leaves it.
    private func assertSameAsCold(_ warm: Pass, _ cold: Pass, _ label: String, file: StaticString = #filePath, line: UInt = #line) {
        XCTAssertEqual(warm.tokens, cold.tokens, "\(label): generated tokens", file: file, line: line)
        XCTAssertEqual(warm.digest, cold.digest, "\(label): cache and state after the pass", file: file, line: line)
        XCTAssertEqual(warm.metrics.logicalPromptTokens, cold.metrics.logicalPromptTokens, label, file: file, line: line)
    }

    /// A hybrid model has a warm quantized cache when a window image arrives.
    /// With low headroom, the image pass reads only the tail after the checkpoint.
    /// The next text pass reads only what follows the image.
    @MainActor
    func testImageAfterWarmTextReadsOnlyTheTailWhenMemoryIsShort() async throws {
        try await run(.hybrid, carriesState: true) { harness in
            var messages: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
            let first = try await harness.pass(messages)
            XCTAssertEqual(first.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(first.metrics.invalidationReason, "cold start", "nothing was cached for this conversation yet")
            XCTAssertEqual(first.checkpoint, 1_024)

            messages += [.assistant("Building."), .user(Self.text("swift build: ok.", 880))]
            let second = try await harness.pass(messages)
            XCTAssertEqual(second.metrics.reusedPrefixTokens, 1_024, second.metrics.line)
            XCTAssertEqual(second.checkpoint, 2_048)

            // launch_app: its text result joins the history, its screenshot the next pass only.
            messages += [.assistant("Launching."), .user(Self.text("Window: Calculator, 320 by 480.", 600))]
            let observation = Self.screenshot()
            // 3.9 GiB of Metal headroom. A 512-token piece against the 2,048 cached keys is
            // charged 4.25 GiB, a cold read of the same prompt 3.59 GiB, 256-token pieces 3.68 GiB.
            harness.memory.setMetalHeadroom(milliGiB: 3_900)
            let image = try await harness.pass(messages, observation: observation)
            harness.memory.setMetalHeadroom(milliGiB: 40_000)
            let prompt = image.metrics.logicalPromptTokens
            XCTAssertEqual(image.attempts, 1, "the pass with the image is not started twice")
            XCTAssertNil(AppLaunchImagePolicy.fullRead(reusedPrefixTokens: image.metrics.reusedPrefixTokens,
                                                       invalidationReason: image.metrics.invalidationReason))
            XCTAssertNil(image.metrics.invalidationReason, image.metrics.line)
            XCTAssertEqual(image.metrics.reusedPrefixTokens, 2_048, "the text before the image comes from the checkpoint: \(image.metrics.line)")
            XCTAssertEqual(image.metrics.newlyEvaluatedTokens, prompt - 2_048)
            XCTAssertEqual(image.receipt.cache, .restored)
            XCTAssertEqual(image.prefilled, prompt - 2_048, "only the tail and the image are read: \(image.forwards)")
            XCTAssertFalse(image.forwards.contains { $0.keysBefore == 0 }, "nothing is read into an empty cache")
            XCTAssertTrue(image.forwards.contains { $0.visual }, "the image itself is read")
            XCTAssertEqual(image.forwards.filter { $0.keysBefore < 2_560 }.map(\.tokens), [256, 256],
                "the text up to the new checkpoint goes in the pieces memory admitted")
            XCTAssertEqual(image.checkpoint, 2_560, "the checkpoint moves to the last window before the image")
            self.assertSameAsCold(image, try await self.cold(.hybrid, carriesState: true, messages: messages, observation: observation), "image pass")

            // The screenshot is gone from the next prompt; the model's answer and a result follow.
            messages += [.assistant("The window looks right."), .user(Self.text("Tests: 28 passed.", 300))]
            let after = try await harness.pass(messages)
            XCTAssertEqual(after.attempts, 1)
            XCTAssertNil(after.metrics.invalidationReason, after.metrics.line)
            XCTAssertEqual(after.metrics.reusedPrefixTokens, 2_560, "everything up to where the image was: \(after.metrics.line)")
            XCTAssertFalse(after.forwards.contains { $0.keysBefore == 0 })
            XCTAssertFalse(after.forwards.contains { $0.visual })
            self.assertSameAsCold(after, try await self.cold(.hybrid, carriesState: true, messages: messages), "text pass after the image")
        }
    }

    /// The pieces memory admitted carry the whole remainder, not only the text
    /// up to the new checkpoint: the picture and the tail after it go in them
    /// too. Here the remainder after the checkpoint is longer than one admitted
    /// piece, so one forward in the configured window would show. The trace
    /// says what was refused, what was admitted instead and what was kept.
    @MainActor
    func testAdmittedPiecesAlsoCarryThePictureAndTheTail() async throws {
        try await run(.hybrid, carriesState: true) { harness in
            var messages: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
            _ = try await harness.pass(messages)
            messages += [.assistant("Building."), .user(Self.text("swift build: ok.", 880))]
            let second = try await harness.pass(messages)
            XCTAssertEqual(second.checkpoint, 2_048)
            // A longer launch result than above: the picture starts 372 tokens after the window boundary at 2,560.
            messages += [.assistant("Launching."), .user(Self.text("Window: Calculator, 320 by 480.", 750))]
            let observation = Self.screenshot()
            let lines = N32Lines()
            harness.traceLines = lines
            // 3.9 GiB of Metal headroom. One 512-token piece against the 2,048 cached keys is charged
            // 4.25 GiB and refused; 256-token pieces against all 2,942 keys the last one attends, 3.72 GiB.
            harness.memory.setMetalHeadroom(milliGiB: 3_900)
            let image = try await harness.pass(messages, observation: observation)
            harness.memory.setMetalHeadroom(milliGiB: 40_000)
            let prompt = image.metrics.logicalPromptTokens
            XCTAssertEqual(prompt, 2_942)
            XCTAssertEqual(image.attempts, 1)
            XCTAssertNil(image.metrics.invalidationReason, image.metrics.line)
            XCTAssertEqual(image.metrics.reusedPrefixTokens, 2_048, image.metrics.line)
            XCTAssertEqual(image.checkpoint, 2_560)
            let read = image.forwards.filter { $0.keysBefore < prompt }
            XCTAssertEqual(read.map(\.tokens), [256, 256, 256, prompt - 2_560 - 256], "\(read)")
            XCTAssertEqual(read.map(\.visual), [false, false, true, true], "the picture and the tail go in the admitted pieces too: \(read)")
            XCTAssertEqual(image.prefilled, prompt - 2_048)
            self.assertSameAsCold(image, try await self.cold(.hybrid, carriesState: true, messages: messages, observation: observation), "image pass")
            XCTAssertTrue(lines.all.contains("Memory admission: one 512-token piece against 2048 cached tokens was refused; "
                + "the 894 prompt tokens still to read go in 256-token pieces (4 forwards) and the 2048 cached tokens are kept."),
                lines.all.filter { $0.hasPrefix("Memory admission") }.joined(separator: "\n"))
            XCTAssertFalse(lines.all.contains { $0.hasPrefix("Cold prefill") }, "nothing is read in full")
        }
    }

    /// N28's switch (keep the tokens a pass generated, off by default) does
    /// not reach a pass with a picture: with it on, the same tokens come from
    /// the checkpoint and the pass still ends where a cold read ends.
    @MainActor
    func testGeneratedTokenSwitchLeavesThePassWithThePictureAsItIs() async throws {
        let defaults = UserDefaults.standard
        let saved = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(saved, forName: UserDefaults.argumentDomain) }
        var arguments = saved
        arguments[MLXTokenLogPolicy.key] = true
        defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
        try await run(.hybrid, carriesState: true) { harness in
            XCTAssertTrue(MLXTokenLogPolicy.isEnabled())
            var messages: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
            _ = try await harness.pass(messages)
            messages += [.assistant("Building."), .user(Self.text("swift build: ok.", 880))]
            let second = try await harness.pass(messages)
            XCTAssertNotNil(second.receipt.generatedTokenReuse, "the switch is on for the text passes")
            messages += [.assistant("Launching."), .user(Self.text("Window: Calculator, 320 by 480.", 600))]
            let observation = Self.screenshot()
            let image = try await harness.pass(messages, observation: observation)
            XCTAssertNil(image.receipt.generatedTokenReuse, "a pass with a picture keeps no token log")
            XCTAssertEqual(image.metrics.reusedPrefixTokens, 2_048, image.metrics.line)
            XCTAssertEqual(image.prefilled, image.metrics.logicalPromptTokens - 2_048)
            self.assertSameAsCold(image, try await self.cold(.hybrid, carriesState: true, messages: messages, observation: observation), "image pass")
            messages += [.assistant("The window looks right."), .user(Self.text("Tests: 28 passed.", 300))]
            let after = try await harness.pass(messages)
            XCTAssertNil(after.receipt.generatedTokenReuse, "the pass after a picture does not continue a log either")
            XCTAssertEqual(after.metrics.reusedPrefixTokens, 2_560, after.metrics.line)
            self.assertSameAsCold(after, try await self.cold(.hybrid, carriesState: true, messages: messages), "text pass after the image")
        }
    }

    /// The admission itself. Its first answer is the one it always gave. Only
    /// a refusal is followed by smaller pieces, only for a model whose visual
    /// prepare forwards in pieces of the window it is given, and only while
    /// the forwards they add are worth less than reading the kept tokens again.
    func testAdmissionOffersSmallerPiecesOnlyAfterTheUnchangedOneRefuses() throws {
        func cache(holding tokens: Int) -> [KVCache] {
            let attention = KVCacheSimple()
            let held = MLXArray.zeros([1, 1, tokens, 1], dtype: .int32)
            _ = attention.update(keys: held, values: held)
            return [MambaCache(), attention]
        }
        let short = cache(holding: 2_048), long = cache(holding: 16_384)
        let memory = N32Memory()
        func admitted(_ headroom: UInt64, _ cache: [KVCache], window: Int = 512, follows: Bool, bits: Int? = nil,
                      tokens: Int = 744) throws -> Int {
            memory.setMetalHeadroom(milliGiB: headroom)
            let recovery = MLXAgentMemoryRecovery(parameters: GenerateParameters(), supportsQuantization: false,
                fallbackBytesPerToken: 131_072, fallbackFixedBytes: 0, attentionHeads: 128, reserveBytes: 0,
                diagnostics: nil, initialEffectiveBits: bits)
            return try MLXAgentMemoryRecovery.$snapshotForTesting.withValue(memory.snapshot()) {
                try recovery.prepareOpaquePrompt(cache: cache, promptTokens: tokens, window: window, piecesFollowWindow: follows)
            }
        }
        func refused(_ headroom: UInt64, _ cache: [KVCache], follows: Bool, bits: Int? = nil, tokens: Int = 744) -> Bool {
            do { _ = try admitted(headroom, cache, follows: follows, bits: bits, tokens: tokens); return false }
            catch ChatContentLimitError.contextMemoryShortage { return true }
            catch { XCTFail("\(error)"); return false }
        }
        XCTAssertEqual(MLXAgentMemoryRecovery.forwardOverheadTokens, 128)
        // With room the configured window comes back, whatever the model does.
        XCTAssertEqual(try admitted(40_000, short, follows: false), 512)
        XCTAssertEqual(try admitted(40_000, short, follows: true), 512)
        XCTAssertEqual(try admitted(40_000, short, window: 64, follows: true), 64)
        // 744 tokens after 2,048 held. One 512-token piece: 3 GiB of reserve and 1.25 GiB of scores.
        XCTAssertTrue(refused(3_900, short, follows: false), "a model that forwards in one piece is not offered a window it would ignore")
        // 256-token pieces, charged against all 2,792 keys the last of them attends: 3.68 GiB.
        XCTAssertEqual(try admitted(3_900, short, follows: true), 256)
        // 128-token pieces: 3.34 GiB. 64-token pieces: 3.17 GiB, in twelve forwards where reading
        // the 2,792 tokens again takes six; the 2,048 kept tokens are worth sixteen more.
        XCTAssertEqual(try admitted(3_400, short, follows: true), 128)
        XCTAssertEqual(try admitted(3_300, short, follows: true), 64)
        // 32-token pieces would fit in 3.1 GiB, but take 24 forwards: the refusal stands.
        XCTAssertTrue(refused(3_100, short, follows: true))
        // A compressed cache starts at 32 tokens, and here that is already too many forwards.
        XCTAssertTrue(refused(3_900, short, follows: true, bits: 8))
        // After 16,384 held tokens reading again takes 34 forwards and 128 more are worth it:
        // 32-token pieces (3.52 GiB), 16-token pieces (3.26 GiB), 8-token pieces (3.13 GiB).
        XCTAssertTrue(refused(3_900, long, follows: false, bits: 8))
        XCTAssertEqual(try admitted(3_900, long, follows: true, bits: 8), 32)
        XCTAssertEqual(try admitted(3_400, long, follows: true, bits: 8), 16)
        XCTAssertEqual(try admitted(3_200, long, follows: true, bits: 8), 8)
        // 4-token pieces would fit in 3.1 GiB (3.07), in 186 forwards: 152 more than a cold read.
        XCTAssertTrue(refused(3_100, long, follows: true, bits: 8))
        // The reserve alone does not fit: no piece does.
        XCTAssertTrue(refused(2_900, short, follows: true))
        // A short tail is charged for its own length.
        XCTAssertEqual(try admitted(40_000, short, follows: true, tokens: 40), 512)
        XCTAssertTrue(refused(2_900, short, follows: true, tokens: 40))
    }

    /// On a warm quantized cache, admission refuses a large prefill window
    /// and can admit a smaller piece when the model supports it. Use unevaluated
    /// shapes and two layers to keep the fixture small.
    func testWarmCacheAdmissionRefusesLargeWindowAndAdmitsSmallerPieces() throws {
        let layers: [KVCache] = (0..<2).map { _ -> KVCache in
            let plain = KVCacheSimple()
            let held = MLXArray.zeros([1, 2, 58_880, 256], dtype: .float16)
            _ = plain.update(keys: held, values: held)
            return plain.toQuantized(groupSize: 64, bits: 8)
        }
        let cache: [KVCache] = [MambaCache()] + layers
        let gib: UInt64 = 1 << 30
        let snapshot = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 40 * gib, usedPhysicalBytes: 35 * gib,
            allocatorActiveBytes: 19 * gib, allocatorCacheBytes: 0, reserveBytes: 0,
            runtimeReserveBytes: 3 * gib, recommendedWorkingSetBytes: 24 * gib + gib / 2,
            processFootprintBytes: 21 * gib, pressure: .normal, sampledAt: Date(timeIntervalSince1970: 0))
        func recovery() -> MLXAgentMemoryRecovery {
            MLXAgentMemoryRecovery(parameters: GenerateParameters(), supportsQuantization: true,
                fallbackBytesPerToken: 20_480, fallbackFixedBytes: 0, attentionHeads: 16, reserveBytes: 0,
                diagnostics: nil, initialEffectiveBits: 8)
        }
        try MLXAgentMemoryRecovery.$snapshotForTesting.withValue(snapshot) {
            XCTAssertThrowsError(try recovery().prepareOpaquePrompt(cache: cache, promptTokens: 967)) { error in
                guard case ChatContentLimitError.contextMemoryShortage(_, let needed, let available) = error else {
                    return XCTFail("\(error)")
                }
                // 5.8 GB of scores for one 512-token piece against 59,392 keys, besides the 3 GiB reserve.
                XCTAssertGreaterThan(needed, 9_000_000_000)
                XCTAssertEqual(available, 5 * gib + gib / 2)
            }
            XCTAssertEqual(try recovery().prepareOpaquePrompt(cache: cache, promptTokens: 967, window: 512, piecesFollowWindow: true), 32)
        }
        // An empty cache permits the full read before the discarded allocation is reclaimed.
        let empty: [KVCache] = [MambaCache()] + (0..<2).map { _ in KVCacheSimple() }
        try MLXAgentMemoryRecovery.$snapshotForTesting.withValue(snapshot) {
            XCTAssertEqual(try recovery().prepareOpaquePrompt(cache: empty, promptTokens: 59_847), 512)
        }
    }

    /// A vision model without visual prompt continuation reads the whole
    /// prompt for the pass with the image; that is its own stated reason.
    /// The text pass after it reads everything once more, and must say why:
    /// something was cached for this conversation before, so it is no cold start.
    @MainActor
    func testModelWithoutVisualContinuationNamesBothFullReads() async throws {
        try await run(.hybrid, carriesState: true, continuesVisualPrompts: false) { harness in
            var messages: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
            _ = try await harness.pass(messages)
            messages += [.assistant("Launching."), .user(Self.text("Window: Calculator, 320 by 480.", 600))]
            let image = try await harness.pass(messages, observation: Self.screenshot())
            XCTAssertEqual(image.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(image.metrics.invalidationReason, "model does not support visual prompt continuation")
            messages += [.assistant("The window looks right."), .user(Self.text("Tests: 28 passed.", 300))]
            let after = try await harness.pass(messages)
            XCTAssertEqual(after.metrics.reusedPrefixTokens, 0, after.metrics.line)
            XCTAssertEqual(after.metrics.invalidationReason, "previous pass had an image this model cannot continue from")
            XCTAssertEqual(after.receipt.cacheInvalidationSegment, "cache/previous pass had an image this model cannot continue from")
        }
    }

    /// A model that forwards the remainder in one piece is not offered a
    /// smaller window. Its refused pass loses the cache as before, and the
    /// full read that follows says what happened instead of "cold start".
    @MainActor
    func testRefusedPassOfAOnePieceModelIsFollowedByAFullReadThatSaysWhy() async throws {
        try await run(.hybrid, carriesState: true, honorsWindow: false) { harness in
            var messages: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
            _ = try await harness.pass(messages)
            messages += [.assistant("Building."), .user(Self.text("swift build: ok.", 880))]
            _ = try await harness.pass(messages)
            messages += [.assistant("Launching."), .user(Self.text("Window: Calculator, 320 by 480.", 600))]
            harness.memory.setMetalHeadroom(milliGiB: 3_900)
            let image = try await harness.pass(messages, observation: Self.screenshot())
            harness.memory.setMetalHeadroom(milliGiB: 40_000)
            XCTAssertEqual(image.attempts, 2)
            XCTAssertEqual(image.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(image.metrics.invalidationReason, MLXContinuationLoss.memoryAdmissionRefusal)
            XCTAssertEqual(image.receipt.cacheInvalidationSegment, "cache/" + MLXContinuationLoss.memoryAdmissionRefusal)
            // A launch decided "attachedWithoutReread" for this model; the pass after it says that it read everything, and why.
            let fullRead = AppLaunchImagePolicy.fullRead(reusedPrefixTokens: image.metrics.reusedPrefixTokens,
                                                         invalidationReason: image.metrics.invalidationReason)
            XCTAssertEqual(fullRead, MLXContinuationLoss.memoryAdmissionRefusal)
            XCTAssertTrue(AppLaunchImagePolicy.traceLine(.attachedWithoutReread, fullRead: fullRead)
                .hasSuffix("; this pass read its whole prompt all the same: previous attempt was refused by memory admission"))
            // The refused attempt left its receipt: what was asked for and what was free.
            let refused = try XCTUnwrap(harness.engine.contextInspection?.snapshot.passes.dropLast().last)
            XCTAssertFalse(refused.completed)
            XCTAssertEqual(refused.reusedTokens, 2_048)
            XCTAssertEqual(refused.memoryDecisions?.last?.stage, "admission")
            XCTAssertEqual(refused.memoryDecisions?.last?.pendingTokens, 512)
            XCTAssertNotEqual(refused.memoryDecisions?.last?.decision, .proceed)
        }
    }

    /// No piece fits while not even the execution reserve does. The step
    /// fails as it did; nothing is credited, and once memory returns the read
    /// that follows names the refusal.
    @MainActor
    func testRefusalAtEveryPieceFailsTheStepAndTheNextReadNamesIt() async throws {
        try await run(.hybrid, carriesState: true) { harness in
            var messages: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
            _ = try await harness.pass(messages)
            messages += [.assistant("Launching."), .user(Self.text("Window: Calculator, 320 by 480.", 600))]
            harness.memory.setMetalHeadroom(milliGiB: 2_900)
            do {
                _ = try await harness.pass(messages, observation: Self.screenshot())
                XCTFail("Nothing fits in 2.9 GiB")
            } catch ChatContentLimitError.contextMemoryShortage {}
            XCTAssertFalse(harness.engine._sessionIsolationSnapshotForTesting.hasQwenContinuation)
            harness.memory.setMetalHeadroom(milliGiB: 40_000)
            let image = try await harness.pass(messages, observation: Self.screenshot())
            XCTAssertEqual(image.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(image.metrics.invalidationReason, MLXContinuationLoss.memoryAdmissionRefusal)
            self.assertSameAsCold(image, try await self.cold(.hybrid, carriesState: true, messages: messages, observation: Self.screenshot()), "after the refusal")
        }
    }

    /// "cold start" is the reason of the first read of a conversation and of
    /// nothing else: every other read without a cache says what took it.
    @MainActor
    func testEveryReadWithoutACacheSaysWhatTookIt() async throws {
        let task: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
        try await run(.hybrid, carriesState: true) { harness in
            let first = try await harness.pass(task)
            XCTAssertEqual(first.metrics.invalidationReason, MLXContinuationLoss.coldStart)
            XCTAssertEqual(first.receipt.cacheInvalidationSegment, "cache/cold start")

            harness.engine.invalidateAllSessions()
            let reset = try await harness.pass(task)
            XCTAssertEqual(reset.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(reset.metrics.invalidationReason, MLXContinuationLoss.sessionReset)

            // A Metal out-of-memory error retires the live cache: its attention arrays may hold the failed step.
            let failure = NSError(domain: "MLX", code: 1, userInfo: [NSLocalizedDescriptionKey: "Metal command buffer failed: out of memory"])
            XCTAssertTrue(AgentMemoryFailure.isMetalOutOfMemory(failure))
            let receipt = try await harness.engine.recoverAgentMemoryFailure(failure, allowAutomatic8Bit: false)
            XCTAssertTrue(receipt.hasPrefix("Memory recovery: retired failed live cache"), receipt)
            let retired = try await harness.pass(task)
            XCTAssertEqual(retired.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(retired.metrics.invalidationReason, MLXContinuationLoss.metalOutOfMemory)

            // The reason is used once: the pass after it has a cache again.
            let warm = try await harness.pass(task + [.assistant("Building."), .user(Self.text("swift build: ok.", 880))])
            XCTAssertNil(warm.metrics.invalidationReason, warm.metrics.line)
            XCTAssertEqual(warm.metrics.reusedPrefixTokens, 1_024)
        }
        // Attention with no checkpoint cannot keep a pass that was stopped while it generated.
        try await run(.attention, carriesState: false) { harness in
            _ = try await harness.pass(task)
            let next = task + [.assistant("Building."), .user(Self.text("swift build: ok.", 880))]
            harness.parameters.maxTokens = 64
            var stream = try await harness.engine.fullHistoryAgentPassStream(system: harness.system,
                messages: next, tools: [], parameters: harness.parameters, thinkingEnabled: false,
                reasoningStrength: .none).makeAsyncIterator()
            _ = try await stream.next()
            await harness.engine.finishAgentPass(cancel: true)
            harness.parameters.maxTokens = 3
            let resumed = try await harness.pass(next)
            XCTAssertEqual(resumed.metrics.reusedPrefixTokens, 0, resumed.metrics.line)
            XCTAssertEqual(resumed.metrics.invalidationReason, MLXContinuationLoss.stoppedPass)
        }
    }

    /// A conversation whose cache another conversation took says so when it
    /// returns; the one that took it starts cold, having had nothing cached.
    @MainActor
    func testConversationThatLostItsCacheToAnotherSaysSoWhenItReturns() async throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent("n32-conversations-\(UUID())")
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = AgentPromptCacheStore(rootURL: directory)
        try await AgentPromptCacheStore.$storeForTesting.withValue(store) {
            try await run(.hybrid, carriesState: true) { harness in
                harness.engine._installLoadedMetadataForTesting(DiscoveredModel(name: "N32 fixture", inspection: .init(
                    canonicalURL: directory.appendingPathComponent("model", isDirectory: true),
                    format: .mlxSafetensors, architecture: "n32_fixture", kind: .vlm,
                    capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"),
                    sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
                    directEntryCount: 1, isModelPackage: true)), tokensPerSecond: 1)
                let one = UUID(), two = UUID()
                let first: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
                let second: [Chat.Message] = [.user(Self.text("Write the release notes.", 900))]
                await harness.engine.configureAgentPromptCache(chatID: one, taskID: UUID(), allowsRestore: true, promptSettings: "n32")
                let opened = try await harness.pass(first)
                XCTAssertEqual(opened.metrics.invalidationReason, MLXContinuationLoss.coldStart)
                await harness.engine.configureAgentPromptCache(chatID: two, taskID: UUID(), allowsRestore: true, promptSettings: "n32")
                let other = try await harness.pass(second)
                XCTAssertEqual(other.metrics.invalidationReason, MLXContinuationLoss.coldStart,
                    "nothing was cached for the second conversation yet")
                await harness.engine.configureAgentPromptCache(chatID: one, taskID: UUID(), allowsRestore: true, promptSettings: "n32")
                let back = try await harness.pass(first + [.assistant("Building."), .user("swift build: ok.")])
                XCTAssertEqual(back.metrics.reusedPrefixTokens, 0, back.metrics.line)
                XCTAssertEqual(back.metrics.invalidationReason, MLXContinuationLoss.otherConversation)

                // The three conversations have one system prompt and one tool set: only the
                // chat identity tells them apart. Each keeps its own reason until it returns.
                harness.engine.invalidateAllSessions()
                await harness.engine.configureAgentPromptCache(chatID: two, taskID: UUID(), allowsRestore: true, promptSettings: "n32")
                let taken = try await harness.pass(second + [.assistant("Writing."), .user("Add the fixes.")])
                XCTAssertEqual(taken.metrics.invalidationReason, MLXContinuationLoss.otherConversation,
                    "the reset was of the first conversation's cache, not of this one's")
                await harness.engine.configureAgentPromptCache(chatID: UUID(), taskID: UUID(), allowsRestore: true, promptSettings: "n32")
                let third = try await harness.pass(first)
                XCTAssertEqual(third.metrics.invalidationReason, MLXContinuationLoss.coldStart,
                    "a third conversation with the first one's words has had nothing cached")
                await harness.engine.configureAgentPromptCache(chatID: one, taskID: UUID(), allowsRestore: true, promptSettings: "n32")
                let reset = try await harness.pass(first + [.assistant("Building."), .user("swift build: ok.")])
                XCTAssertEqual(reset.metrics.reusedPrefixTokens, 0, reset.metrics.line)
                XCTAssertEqual(reset.metrics.invalidationReason, MLXContinuationLoss.sessionReset,
                    "its own reset, kept while two other conversations held the cache")
            }
        }
    }

    /// An unrelated chat reset must preserve the active run's cache between
    /// steps and during generation. Resetting the active chat or an unbound
    /// cache still clears it.
    @MainActor
    func testResetOfAnotherChatLeavesTheAgentChatsLiveCache() async throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent("n32-other-chat-reset-\(UUID())")
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = AgentPromptCacheStore(rootURL: directory)
        try await AgentPromptCacheStore.$storeForTesting.withValue(store) {
            try await run(.hybrid, carriesState: true) { harness in
                harness.engine._installLoadedMetadataForTesting(DiscoveredModel(name: "N32 fixture", inspection: .init(
                    canonicalURL: directory.appendingPathComponent("model", isDirectory: true),
                    format: .mlxSafetensors, architecture: "n32_fixture", kind: .vlm,
                    capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"),
                    sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
                    directEntryCount: 1, isModelPackage: true)), tokensPerSecond: 1)
                let running = ChatThread(), other = ChatThread()
                var messages: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
                await harness.engine.configureAgentPromptCache(chatID: running.id, taskID: UUID(), allowsRestore: true, promptSettings: "n32")
                _ = try await harness.pass(messages)

                // Between two steps.
                harness.engine.invalidateSession(for: other.runtimeDescriptor)
                XCTAssertTrue(harness.engine._sessionIsolationSnapshotForTesting.hasQwenContinuation)
                messages += [.assistant("Building."), .user(Self.text("swift build: ok.", 880))]
                let next = try await harness.pass(messages)
                XCTAssertNil(next.metrics.invalidationReason, next.metrics.line)
                XCTAssertEqual(next.metrics.reusedPrefixTokens, 1_024)

                // While a step generates.
                messages += [.assistant("Testing."), .user(Self.text("swift test: ok.", 880))]
                harness.parameters.maxTokens = 64
                var stream = try await harness.engine.fullHistoryAgentPassStream(system: harness.system,
                    messages: messages, tools: [], parameters: harness.parameters, thinkingEnabled: false,
                    reasoningStrength: .none).makeAsyncIterator()
                _ = try await stream.next()
                harness.engine.invalidateSession(for: other.runtimeDescriptor)
                while try await stream.next() != nil {}
                await harness.engine.finishAgentPass(cancel: false)
                harness.parameters.maxTokens = 3
                XCTAssertTrue(harness.engine._sessionIsolationSnapshotForTesting.hasQwenContinuation)
                messages += [.assistant("Tested."), .user(Self.text("Run it.", 880))]
                let after = try await harness.pass(messages)
                XCTAssertNil(after.metrics.invalidationReason, after.metrics.line)
                XCTAssertGreaterThan(after.metrics.reusedPrefixTokens, next.metrics.reusedPrefixTokens, after.metrics.line)

                // Its own reset is a reset, as before.
                harness.engine.invalidateSession(for: running.runtimeDescriptor)
                XCTAssertFalse(harness.engine._sessionIsolationSnapshotForTesting.hasQwenContinuation)
                let reset = try await harness.pass(messages)
                XCTAssertEqual(reset.metrics.reusedPrefixTokens, 0, reset.metrics.line)
                XCTAssertEqual(reset.metrics.invalidationReason, MLXContinuationLoss.sessionReset)
            }
        }
        // No chat identity (ordinary Chat, a temporary chat): any chat's reset takes the cache, as before.
        try await run(.hybrid, carriesState: true) { harness in
            let task: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
            _ = try await harness.pass(task)
            harness.engine.invalidateSession(for: ChatThread().runtimeDescriptor)
            XCTAssertFalse(harness.engine._sessionIsolationSnapshotForTesting.hasQwenContinuation)
            let reset = try await harness.pass(task)
            XCTAssertEqual(reset.metrics.reusedPrefixTokens, 0, reset.metrics.line)
            XCTAssertEqual(reset.metrics.invalidationReason, MLXContinuationLoss.sessionReset)
        }
    }

    /// Passes of a conversation without a chat identity are told apart by the
    /// cache they continue. One whose cache another conversation's pass took
    /// says that when it finds nothing; one that never had a cache starts
    /// cold; and neither reports what happened to the other's cache.
    @MainActor
    func testConversationsAreToldApartByTheirCachesWhenOneTakesAnothersPlace() async throws {
        try await run(.hybrid, carriesState: true) { harness in
            let first: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
            let second: [Chat.Message] = [.user(Self.text("Write the release notes.", 900))]
            harness.system = "n32 conversation one"
            let opened = try await harness.pass(first)
            XCTAssertEqual(opened.metrics.invalidationReason, MLXContinuationLoss.coldStart)
            harness.system = "n32 conversation two"
            let took = try await harness.pass(second)
            XCTAssertEqual(took.metrics.invalidationReason, "system instructions changed", "it found the other conversation's cache")
            harness.engine.invalidateAllSessions()

            harness.system = "n32 conversation one"
            let back = try await harness.pass(first)
            XCTAssertEqual(back.metrics.reusedPrefixTokens, 0, back.metrics.line)
            XCTAssertEqual(back.metrics.invalidationReason, MLXContinuationLoss.otherConversation,
                "its cache was taken by conversation two; the reset after that was of two's cache")
            harness.engine.invalidateAllSessions()

            harness.system = "n32 conversation three"
            let fresh = try await harness.pass(second)
            XCTAssertEqual(fresh.metrics.invalidationReason, MLXContinuationLoss.coldStart, "nothing was ever cached for it")
            harness.engine.invalidateAllSessions()

            harness.system = "n32 conversation one"
            let reset = try await harness.pass(first)
            XCTAssertEqual(reset.metrics.invalidationReason, MLXContinuationLoss.sessionReset,
                "its own reset, kept through the other conversation's cold start")
        }
    }

    /// The engine remembers a bounded number of lost caches. Once one had to
    /// be forgotten, a read that finds nothing says that, never "cold start":
    /// it can no longer know that nothing was cached for its conversation.
    @MainActor
    func testMoreLostCachesThanAreRememberedAreNeverCalledAColdStart() async throws {
        try await run(.attention, carriesState: false) { harness in
            let task: [Chat.Message] = [.user("Build the calculator.")]
            // Every conversation takes the cache of the one before it.
            for index in 0 ..< 40 {
                harness.system = "n32 conversation \(index)"
                let pass = try await harness.pass(task)
                XCTAssertEqual(pass.metrics.invalidationReason, index == 0 ? MLXContinuationLoss.coldStart : "system instructions changed")
            }
            harness.engine.invalidateAllSessions()
            harness.system = "n32 conversation 38"
            let remembered = try await harness.pass(task)
            XCTAssertEqual(remembered.metrics.invalidationReason, MLXContinuationLoss.otherConversation)
            harness.engine.invalidateAllSessions()
            harness.system = "n32 conversation 0"
            let forgotten = try await harness.pass(task)
            XCTAssertEqual(forgotten.metrics.invalidationReason, MLXContinuationLoss.unrecorded,
                "its cache was taken long ago; that it had one is no longer known")
            harness.engine.invalidateAllSessions()
            harness.system = "n32 a new conversation"
            let new = try await harness.pass(task)
            XCTAssertEqual(new.metrics.invalidationReason, MLXContinuationLoss.unrecorded,
                "nor that a new one had none")
            // A model that is loaded again has cached nothing and lost nothing.
            await harness.engine.unload()
            harness.load()
            harness.system = "n32 conversation 0"
            let reloaded = try await harness.pass(task)
            XCTAssertEqual(reloaded.metrics.invalidationReason, MLXContinuationLoss.coldStart)
        }
    }

    /// A parent whose cache was too large to keep beside a child's says so on
    /// its next pass. The child is a conversation of its own: its first pass is
    /// a cold start, whatever the parent lost.
    @MainActor
    func testParentThatGaveItsCacheToASubagentSaysSoAndTheChildStartsCold() async throws {
        try await run(.hybrid, carriesState: true) { harness in
            let task: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
            _ = try await harness.pass(task)
            let parent = harness.system
            // No budget for the parent's cache beside the child's.
            let (child, preservation) = try await MLXPromptCheckpointPolicy.$budgetForTesting.withValue(0) {
                try await harness.engine.withPreservedSubagentContinuation {
                    harness.system = "n32 child"
                    defer { harness.system = parent }
                    return try await harness.pass([.user(Self.text("Look for the layout bug.", 700))])
                }
            }
            XCTAssertFalse(preservation.restored)
            XCTAssertEqual(child.metrics.reusedPrefixTokens, 0)
            XCTAssertEqual(child.metrics.invalidationReason, MLXContinuationLoss.coldStart)
            let next = try await harness.pass(task + [.assistant("Asked a subagent."), .user(Self.text("Subagent: no bug.", 300))])
            XCTAssertEqual(next.metrics.reusedPrefixTokens, 0, next.metrics.line)
            XCTAssertEqual(next.metrics.invalidationReason, MLXContinuationLoss.subagent)
            // Kept beside the child, the parent's cache is simply there again.
            let (_, kept) = try await harness.engine.withPreservedSubagentContinuation {
                harness.system = "n32 child"
                defer { harness.system = parent }
                return try await harness.pass([.user(Self.text("Look again.", 700))])
            }
            XCTAssertTrue(kept.restored)
            let warm = try await harness.pass(task + [.assistant("Asked a subagent."), .user(Self.text("Subagent: no bug.", 300)),
                .assistant("Asked again."), .user(Self.text("Subagent: still none.", 300))])
            XCTAssertNil(warm.metrics.invalidationReason, warm.metrics.line)
            XCTAssertGreaterThan(warm.metrics.reusedPrefixTokens, 0)
        }
    }

    /// A reset that arrives while a memory review holds the caller's cache is
    /// the caller's loss: the review ends, the cache is not put back, and the
    /// caller's next pass names the reset.
    @MainActor
    func testResetDuringAMemoryReviewIsNamedByTheCallersNextPass() async throws {
        try await run(.hybrid, carriesState: true) { harness in
            let task: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
            _ = try await harness.pass(task)
            await harness.engine.withPreservedAgentContinuation {
                harness.engine.invalidateAllSessions()
            }
            XCTAssertFalse(harness.engine._sessionIsolationSnapshotForTesting.hasQwenContinuation)
            let next = try await harness.pass(task + [.assistant("Building."), .user(Self.text("swift build: ok.", 880))])
            XCTAssertEqual(next.metrics.reusedPrefixTokens, 0, next.metrics.line)
            XCTAssertEqual(next.metrics.invalidationReason, MLXContinuationLoss.sessionReset)
        }
    }

    /// A cache that rewinds may already hold a picture when the history
    /// changes after it. The attention prefix is then kept up to the last
    /// window boundary before the change, the picture inside it, provided
    /// that picture lies whole before the boundary: a boundary inside it
    /// would leave tokens without their pixels. Another picture in the same
    /// place has other keys.
    @MainActor
    func testRewindingCacheKeepsACachedPictureOnlyWholeAndUnchanged() async throws {
        func picture(_ red: CGFloat) -> UserInput.Image {
            .ciImage(CIImage(color: CIColor(red: red, green: 0, blue: 0)).cropped(to: CGRect(x: 0, y: 0, width: 64, height: 64)))
        }
        func history(before: Int, _ red: CGFloat, _ question: String) -> [Chat.Message] {
            [.user(Self.text("Look at this window.", before), images: [picture(red)]),
             .user(Self.text("Is the grid even?", 300)), .assistant("Looked."), .user(Self.text(question, 700))]
        }
        // The picture's six tokens are 405...410. Attention with no model state keeps no checkpoint.
        try await run(.attention, carriesState: false) { harness in
            let first = try await harness.pass(history(before: 400, 1, "And the labels?"))
            XCTAssertTrue(first.forwards.contains { $0.visual })
            XCTAssertNil(first.checkpoint)
            // The last message changes at token 732, after the picture.
            var messages = history(before: 400, 1, "And the buttons?")
            let second = try await harness.pass(messages)
            XCTAssertNil(second.metrics.invalidationReason, second.metrics.line)
            XCTAssertEqual(second.metrics.reusedPrefixTokens, 512, "the last window boundary before the change: \(second.metrics.line)")
            XCTAssertEqual(second.receipt.cache, .reused)
            XCTAssertEqual(second.prefilled, second.metrics.logicalPromptTokens - 512, "\(second.forwards)")
            XCTAssertFalse(second.forwards.contains { $0.visual }, "the cached picture is not read again")
            self.assertSameAsCold(second, try await self.cold(.attention, carriesState: false, messages: messages), "picture kept")
            // The same tokens with another picture: none of its keys may come from the cache.
            messages = history(before: 400, 0.25, "And the buttons?")
            let third = try await harness.pass(messages)
            XCTAssertEqual(third.metrics.reusedPrefixTokens, 0, third.metrics.line)
            XCTAssertEqual(third.metrics.invalidationReason, "visual image changed at token 405", third.metrics.line)
            XCTAssertTrue(third.forwards.contains { $0.visual })
            self.assertSameAsCold(third, try await self.cold(.attention, carriesState: false, messages: messages), "picture changed")
        }
        // The picture's tokens are 510...515: the window boundary at 512 falls inside them.
        try await run(.attention, carriesState: false) { harness in
            _ = try await harness.pass(history(before: 505, 1, "And the labels?"))
            let messages = history(before: 505, 1, "And the buttons?")
            let second = try await harness.pass(messages)
            XCTAssertEqual(second.metrics.reusedPrefixTokens, 0, second.metrics.line)
            XCTAssertEqual(second.metrics.invalidationReason, "visual prompt has no matching stable checkpoint")
            self.assertSameAsCold(second, try await self.cold(.attention, carriesState: false, messages: messages), "boundary inside the picture")
        }
    }

    /// A saved snapshot that matches the prompt is restored in place of a live
    /// cache that has no checkpoint that far; the live cache is emptied first.
    /// When memory admission then refuses the restore, or the snapshot cannot
    /// be loaded, the pass reads everything and says which of the two happened,
    /// not "no cached prefix".
    @MainActor
    func testDiskSnapshotThatIsNotRestoredNamesTheFullRead() async throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent("n32-disk-restore-\(UUID())")
        defer { try? FileManager.default.removeItem(at: directory) }
        try await AgentPromptCacheStore.$storeForTesting.withValue(AgentPromptCacheStore(rootURL: directory)) {
            try await run(.hybrid, carriesState: true) { harness in
                harness.engine._installLoadedMetadataForTesting(DiscoveredModel(name: "N32 fixture", inspection: .init(
                    canonicalURL: directory.appendingPathComponent("model", isDirectory: true),
                    format: .mlxSafetensors, architecture: "n32_fixture", kind: .vlm,
                    capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"),
                    sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
                    directEntryCount: 1, isModelPackage: true)), tokensPerSecond: 1)
                let chat = UUID(), task = UUID()
                await harness.engine.configureAgentPromptCache(chatID: chat, taskID: task, allowsRestore: true, promptSettings: "n32")
                var messages: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
                _ = try await harness.pass(messages)
                messages += [.assistant("Building."), .user(Self.text("swift build: ok.", 880))]
                let second = try await harness.pass(messages)
                XCTAssertEqual(second.checkpoint, 2_048)
                // The task's snapshot is saved at the checkpoint; the same task goes on.
                await harness.engine.finishAgentPromptCache(chatID: chat, taskID: task, resumable: true)
                let files = try FileManager.default.subpathsOfDirectory(atPath: directory.path)
                XCTAssertTrue(files.contains { $0.hasSuffix(".safetensors") }, "\(files)")
                await harness.engine.configureAgentPromptCache(chatID: chat, taskID: task, allowsRestore: true, promptSettings: "n32")

                // The live cache has no checkpoint (memory refused one): the 2,048-token snapshot
                // is further, so the live cache is emptied for it, and memory admission refuses the restore.
                let live = try XCTUnwrap(harness.engine._liveContinuationForTesting)
                live.checkpoint = nil
                messages += [.assistant("Built."), .user(Self.text("Tests: 3 failed.", 300))]
                let refused = try await NativeMLXRuntimeTelemetry.$snapshotForTesting.withValue(N32Memory.snapshot(headroom: 0)) {
                    try await harness.pass(messages)
                }
                XCTAssertEqual(refused.metrics.reusedPrefixTokens, 0, refused.metrics.line)
                XCTAssertEqual(refused.metrics.invalidationReason, MLXContinuationLoss.diskRestoreRefused)
                XCTAssertEqual(refused.receipt.cacheInvalidationSegment, "cache/" + MLXContinuationLoss.diskRestoreRefused)
                self.assertSameAsCold(refused, try await self.cold(.hybrid, carriesState: true, messages: messages), "after the refused restore")

                // The snapshot was kept. Now it cannot be loaded into this model's cache layout
                // (a rotating attention cache where the snapshot holds plain attention).
                harness.engine._installChatContainerForTesting(ModelContainer(context: .init(
                    configuration: .init(id: "n32-launch-image"),
                    model: N32VisualModel(tape: harness.tape, cacheKind: .rotating, carriesState: true),
                    processor: N32Processor(), tokenizer: N32Tokenizer())))
                let refusedLive = try XCTUnwrap(harness.engine._liveContinuationForTesting)
                refusedLive.checkpoint = nil
                messages += [.assistant("Fixing."), .user(Self.text("Tests: 28 passed.", 300))]
                let failed = try await harness.pass(messages)
                XCTAssertEqual(failed.metrics.reusedPrefixTokens, 0, failed.metrics.line)
                XCTAssertEqual(failed.metrics.invalidationReason, MLXContinuationLoss.diskRestoreFailed)
                XCTAssertEqual(failed.receipt.cacheInvalidationSegment, "cache/" + MLXContinuationLoss.diskRestoreFailed)
            }
        }
    }

    /// What each cache kind keeps through an image and after it, with memory
    /// to spare: a hybrid and a rotating cache go back to their checkpoint
    /// copy, attention with a position state to its checkpoint by reference,
    /// and attention with no model state rewinds the live cache.
    @MainActor
    func testEachCacheKindKeepsTheTextBeforeTheImageAndUpToWhereItWas() async throws {
        let kinds: [(label: String, kind: N32VisualModel.CacheKind, state: Bool, cache: ContextPassInspection.Cache)] = [
            ("hybrid, one checkpoint", .hybrid, true, .restored),
            ("rotating", .rotating, true, .restored),
            ("attention with a position state", .attention, true, .restored),
            ("attention that can rewind", .attention, false, .reused),
        ]
        for entry in kinds {
            try await run(entry.kind, carriesState: entry.state) { harness in
                var messages: [Chat.Message] = [.user(Self.text("Build the calculator.", 1_200))]
                _ = try await harness.pass(messages)
                messages += [.assistant("Building."), .user(Self.text("swift build: ok.", 880))]
                let second = try await harness.pass(messages)
                XCTAssertEqual(second.metrics.reusedPrefixTokens, 1_024, "\(entry.label): \(second.metrics.line)")

                messages += [.assistant("Launching."), .user(Self.text("Window: Calculator, 320 by 480.", 600))]
                let observation = Self.screenshot()
                let image = try await harness.pass(messages, observation: observation)
                let prompt = image.metrics.logicalPromptTokens
                XCTAssertNil(image.metrics.invalidationReason, "\(entry.label): \(image.metrics.line)")
                XCTAssertEqual(image.metrics.reusedPrefixTokens, 2_048, "\(entry.label): \(image.metrics.line)")
                XCTAssertEqual(image.receipt.cache, entry.cache, entry.label)
                XCTAssertEqual(image.prefilled, prompt - 2_048, "\(entry.label): \(image.forwards)")
                XCTAssertFalse(image.forwards.contains { $0.keysBefore == 0 }, entry.label)
                XCTAssertEqual(image.forwards.filter(\.visual).map(\.tokens).max(), prompt - 2_560,
                    "\(entry.label): with memory to spare the image goes in one window, as before")
                self.assertSameAsCold(image, try await self.cold(entry.kind, carriesState: entry.state,
                    messages: messages, observation: observation), "\(entry.label): image pass")

                messages += [.assistant("The window looks right."), .user(Self.text("Tests: 28 passed.", 300))]
                let after = try await harness.pass(messages)
                XCTAssertNil(after.metrics.invalidationReason, "\(entry.label): \(after.metrics.line)")
                XCTAssertEqual(after.metrics.reusedPrefixTokens, 2_560, "\(entry.label): \(after.metrics.line)")
                XCTAssertEqual(after.receipt.cache, entry.cache, entry.label)
                XCTAssertFalse(after.forwards.contains { $0.keysBefore == 0 || $0.visual }, entry.label)
                self.assertSameAsCold(after, try await self.cold(entry.kind, carriesState: entry.state, messages: messages),
                    "\(entry.label): text pass after the image")

                // A different picture in the same place is never taken from the cache.
                let other = try await harness.pass(Array(messages.dropLast(2)), observation: Self.screenshot(0.25))
                XCTAssertTrue(other.forwards.contains { $0.visual }, entry.label)
                self.assertSameAsCold(other, try await self.cold(entry.kind, carriesState: entry.state,
                    messages: Array(messages.dropLast(2)), observation: Self.screenshot(0.25)), "\(entry.label): another picture")
            }
        }
    }

    /// The picture is attached when it makes the model read nothing again
    /// that it has cached, or little. Otherwise the launch returns its text
    /// alone, says so, and never mentions a screenshot.
    @MainActor
    func testLaunchPictureIsDecidedFromWhatItMakesTheModelReadAgain() async throws {
        XCTAssertEqual(AppLaunchImagePolicy.decision(rereadTokens: 0), .attachedWithoutReread)
        XCTAssertEqual(AppLaunchImagePolicy.decision(rereadTokens: AppLaunchImagePolicy.maximumRereadTokens), .attachedWithinRereadBound)
        XCTAssertEqual(AppLaunchImagePolicy.decision(rereadTokens: AppLaunchImagePolicy.maximumRereadTokens + 1), .textOnly)
        XCTAssertEqual(AppLaunchImagePolicy.decision(rereadTokens: nil), .textOnly, "an unknown cost is not a bounded one")
        XCTAssertEqual(AppLaunchImagePolicy.resultText("Window: Calculator.", decision: .attachedWithoutReread), "Window: Calculator.")
        XCTAssertEqual(AppLaunchImagePolicy.resultText("Window: Calculator.", decision: nil), "Window: Calculator.")
        XCTAssertEqual(AppLaunchImagePolicy.resultText("Window: Calculator.", decision: .textOnly),
            "Window: Calculator.\n" + AppLaunchImagePolicy.textOnlyNote)
        // The window is captured for a model that reads images, unless the picture was withheld.
        XCTAssertTrue(AppLaunchImagePolicy.capturesWindowImage(modelReadsImages: true, decision: nil))
        XCTAssertTrue(AppLaunchImagePolicy.capturesWindowImage(modelReadsImages: true, decision: .attachedWithinRereadBound))
        XCTAssertFalse(AppLaunchImagePolicy.capturesWindowImage(modelReadsImages: true, decision: .textOnly))
        XCTAssertFalse(AppLaunchImagePolicy.capturesWindowImage(modelReadsImages: false, decision: .attachedWithoutReread))
        // The receipt of the pass after: withheld, or attached and in this prompt; never attached and absent.
        XCTAssertEqual(AppLaunchImagePolicy.receipt(.textOnly, pictureInPrompt: false), .textOnly)
        XCTAssertEqual(AppLaunchImagePolicy.receipt(.attachedWithoutReread, pictureInPrompt: true), .attachedWithoutReread)
        XCTAssertNil(AppLaunchImagePolicy.receipt(.attachedWithoutReread, pictureInPrompt: false), "a Computer page took its place")
        XCTAssertNil(AppLaunchImagePolicy.receipt(nil, pictureInPrompt: true))
        // The trace line carries the receipt's value as what the launch decided and expected;
        // a pass that read its whole prompt all the same says why on the same line.
        XCTAssertEqual(AppLaunchImagePolicy.traceLine(.attachedWithoutReread),
            "launch_app image, decided at launch: attachedWithoutReread (the window picture is in this prompt; expected to make the model read nothing again that it had cached)")
        XCTAssertEqual(AppLaunchImagePolicy.traceLine(.attachedWithinRereadBound),
            "launch_app image, decided at launch: attachedWithinRereadBound (the window picture is in this prompt; expected to make the model read again at most 8192 tokens it had cached)")
        XCTAssertEqual(AppLaunchImagePolicy.traceLine(.textOnly),
            "launch_app image, decided at launch: textOnly (no window picture: it was expected to make the model read again more than 8192 tokens it had cached, or a number that could not be measured; the launch result is text only)")
        XCTAssertEqual(AppLaunchImagePolicy.traceLine(.attachedWithoutReread, fullRead: MLXContinuationLoss.memoryAdmissionRefusal),
            "launch_app image, decided at launch: attachedWithoutReread (the window picture is in this prompt; expected to make the model read nothing again that it had cached)"
            + "; this pass read its whole prompt all the same: previous attempt was refused by memory admission")
        XCTAssertNil(AppLaunchImagePolicy.fullRead(reusedPrefixTokens: 2_048, invalidationReason: nil))
        XCTAssertEqual(AppLaunchImagePolicy.fullRead(reusedPrefixTokens: 0, invalidationReason: "cold start"), "cold start")
        XCTAssertEqual(AppLaunchImagePolicy.fullRead(reusedPrefixTokens: 0, invalidationReason: nil), "no reason recorded")
        // The model is told in one sentence that no picture was attached, and why.
        XCTAssertTrue(AppLaunchImagePolicy.textOnlyNote.hasPrefix(
            "No screenshot was attached: a picture here would make you read much of this conversation again, which takes a long time. "))

        // A model that continues through an image, its checkpoint in memory.
        try await run(.hybrid, carriesState: true) { harness in
            _ = try await harness.pass([.user(Self.text("Build the calculator.", 6_000))])
            let live = await harness.engine.appLaunchImageDecision()
            XCTAssertEqual(live, .attachedWithoutReread)
            let measured = await harness.engine.appLaunchImageDecision(conversationTokens: 60_000)
            XCTAssertEqual(measured, .attachedWithoutReread, "however long the conversation is")
            // Inside a subagent or a memory review the live cache is not that conversation's: it may
            // come back from a disk snapshot for text, never for a picture.
            let short = await AgentMemoryReviewScope.$preservesCheckpoint.withValue(true) {
                await harness.engine.appLaunchImageDecision(conversationTokens: 3_000)
            }
            XCTAssertEqual(short, .attachedWithinRereadBound)
            let long = await AgentMemoryReviewScope.$preservesCheckpoint.withValue(true) {
                await harness.engine.appLaunchImageDecision(conversationTokens: 40_000)
            }
            XCTAssertEqual(long, .textOnly)
        }
        // What a pass with a picture goes back to (the prompt checkpoint) against what a text pass
        // goes back to (that, or a later disk snapshot): the difference is read again.
        let directory = TestFixtureDirectory.root.appendingPathComponent("n32-disk-\(UUID())")
        defer { try? FileManager.default.removeItem(at: directory) }
        try await AgentPromptCacheStore.$storeForTesting.withValue(AgentPromptCacheStore(rootURL: directory)) {
            try await run(.hybrid, carriesState: true) { harness in
                _ = try await harness.pass([.user(Self.text("Build the calculator.", 1_200))])
                let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(system: harness.system, toolsSignature: "",
                    thinkingEnabled: false, reasoningStrength: .none)
                let identity = AgentPromptCacheIdentity(chatID: UUID(), taskID: UUID(), modelPath: "/fixture",
                    modelFingerprint: "n32", templateSHA256: "n32", settings: ["effectiveKVBits": "off"])
                let cases: [(checkpoint: Int?, disk: Int, expected: AppLaunchImageDecision, why: String)] = [
                    (nil, 0, .attachedWithoutReread, "no checkpoint and no snapshot: a text pass reads it all again too"),
                    (nil, 4_096, .attachedWithinRereadBound, "4,096 tokens that text takes from disk"),
                    (nil, 12_288, .textOnly, "12,288 tokens that text takes from disk"),
                    (512, 12_288, .textOnly, "a checkpoint memory stopped advancing, far behind the disk snapshot"),
                    (4_096, 12_288, .attachedWithinRereadBound, "8,192 tokens between the two"),
                    (512, 512, .attachedWithoutReread, "the snapshot is no further than the checkpoint"),
                ]
                for entry in cases {
                    let attention = KVCacheSimple()
                    let held = MLXArray.zeros([1, 1, entry.checkpoint ?? 1, 1], dtype: .int32)
                    _ = attention.update(keys: held, values: held)
                    let cache: [KVCache] = [MambaCache(), attention]
                    let box = QwenContinuationBox(sessionID: UUID(), cache: cache,
                        promptTokens: Array(repeating: 21, count: 20_000), fingerprint: fingerprint)
                    if let checkpoint = entry.checkpoint {
                        box.checkpoint = try MLXPromptCheckpoint(cache: cache, tokenCount: checkpoint, state: nil)
                    }
                    box.diskPrefixTokens = entry.disk
                    XCTAssertFalse(box.canRewind)
                    harness.engine._installAgentPromptCacheForTesting(box, identity: identity)
                    let decision = await harness.engine.appLaunchImageDecision()
                    XCTAssertEqual(decision, entry.expected, entry.why)
                }
            }
        }
        // A model that cannot continue through an image reads the conversation twice.
        try await run(.hybrid, carriesState: true, continuesVisualPrompts: false) { harness in
            _ = try await harness.pass([.user(Self.text("Build the calculator.", 1_200))])
            let short = await harness.engine.appLaunchImageDecision()
            XCTAssertEqual(short, .attachedWithinRereadBound, "1,209 tokens read twice are within the bound")
            let joined = await harness.engine.appLaunchImageDecision(conversationTokens: 40_000)
            XCTAssertEqual(joined, .textOnly, "the conversation the picture joins counts, not the engine's last short pass")
            _ = try await harness.pass([.user(Self.text("Build the calculator.", 6_000))])
            let long = await harness.engine.appLaunchImageDecision()
            XCTAssertEqual(long, .textOnly, "6,009 tokens read twice are not")
        }
    }

    /// The approval names a screenshot only when one will be taken.
    @MainActor
    func testDeclinedLaunchAsksForAScreenshotOnlyWhenThePictureWillBeAttached() async throws {
        let workspace = TestFixtureDirectory.root.appendingPathComponent("n32-launch-\(UUID())")
        try FileManager.default.createDirectory(at: workspace.appendingPathComponent("Game"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        let program = workspace.appendingPathComponent("Game/wait")
        try Data("#!/bin/sh\ntouch started\nsleep 30\n".utf8).write(to: program)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: program.path)
        let policy = WorkspacePathPolicy(rootURL: workspace)
        @MainActor final class Asked { var details: [String] = []; var decisions: [AppLaunchImageDecision] = [] }
        for decision in [AppLaunchImageDecision?.none, .attachedWithoutReread, .attachedWithinRereadBound, .textOnly] {
            let asked = Asked()
            let provider = AppLaunchToolProvider(policy: policy,
                requestApproval: { _, detail in asked.details.append(detail); return false },
                onEvent: { _, _, _, _ in },
                onWindowImage: { _ in XCTFail("A declined launch captures nothing") },
                windowImageDecision: { decision },
                onWindowImageDecision: { asked.decisions.append($0) })
            let outcome = try await provider.execute(
                .init(name: AppLaunchObservationPolicy.toolName, arguments: ["path": .string("Game/wait")]),
                context: .init(taskID: UUID()))
            XCTAssertEqual(outcome.kind, .declined)
            XCTAssertEqual(asked.details.count, 1)
            XCTAssertEqual(asked.details.first?.contains("takes a screenshot of it for the model"), decision != .textOnly,
                "\(String(describing: decision))")
            XCTAssertTrue(asked.decisions.isEmpty, "a launch that showed no window decided nothing")
            XCTAssertFalse(FileManager.default.fileExists(atPath: workspace.appendingPathComponent("started").path))
        }
    }

    /// With a real windowed program: a launch whose picture was withheld takes
    /// no screenshot, hands none over, reports its decision and says so in its
    /// result. Off by default, like the launch probe it shares: set
    /// `LLMINI_REAL_APP_LAUNCH_PROBE` to a folder holding an executable named
    /// LaunchProbe that opens a window.
    @MainActor
    func testPhysicalTextOnlyLaunchTakesNoScreenshotAndSaysSo() async throws {
        guard let folder = ProcessInfo.processInfo.environment["LLMINI_REAL_APP_LAUNCH_PROBE"], !folder.isEmpty else {
            throw XCTSkip("Physical launch probe is opt-in; set LLMINI_REAL_APP_LAUNCH_PROBE")
        }
        @MainActor final class Seen { var images = 0; var decisions: [AppLaunchImageDecision] = [] }
        let seen = Seen()
        let provider = AppLaunchToolProvider(policy: WorkspacePathPolicy(rootURL: URL(fileURLWithPath: folder)),
            requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in },
            onWindowImage: { _ in seen.images += 1 },
            windowImageDecision: { .textOnly },
            onWindowImageDecision: { seen.decisions.append($0) })
        let outcome = try await provider.execute(
            .init(name: AppLaunchObservationPolicy.toolName, arguments: ["path": .string("LaunchProbe")]),
            context: .init(taskID: UUID()))
        XCTAssertEqual(outcome.kind, .succeeded, outcome.payload)
        XCTAssertEqual(seen.images, 0)
        XCTAssertEqual(seen.decisions, [.textOnly])
        XCTAssertTrue(outcome.payload.hasSuffix(AppLaunchImagePolicy.textOnlyNote), outcome.payload)
        XCTAssertFalse(outcome.payload.contains("Screenshot of the window"), outcome.payload)
        XCTAssertFalse(outcome.payload.contains("verify against screenshot"), outcome.payload)
    }

    /// The decision travels in the receipt of the pass after the launch.
    func testReceiptCarriesTheLaunchPictureDecision() throws {
        var pass = ContextPassInspection(id: UUID(), number: 7, backend: "MLX")
        pass.launchImage = .textOnly
        pass.launchImageFullRead = MLXContinuationLoss.memoryAdmissionRefusal
        let metric = GenerationPassMetrics(pass)
        XCTAssertEqual(metric.launchImage, .textOnly)
        XCTAssertEqual(metric.launchImageFullRead, MLXContinuationLoss.memoryAdmissionRefusal)
        let encoded = try JSONEncoder().encode(metric)
        XCTAssertTrue(String(decoding: encoded, as: UTF8.self).contains(#""launchImage":"textOnly""#))
        let decoded = try JSONDecoder().decode(GenerationPassMetrics.self, from: encoded)
        XCTAssertEqual(decoded.launchImage, .textOnly)
        XCTAssertEqual(decoded.launchImageFullRead, MLXContinuationLoss.memoryAdmissionRefusal)
        let receipt = ContextEvidenceReceipt(metric: metric, context: ContextPassInspection(id: pass.id, number: 7, backend: "MLX"))
        XCTAssertEqual(receipt.context?.launchImage, .textOnly)
        XCTAssertEqual(receipt.context?.launchImageFullRead, MLXContinuationLoss.memoryAdmissionRefusal)
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
        let id = recorder.begin(backend: "MLX")
        recorder.update(id) { $0.launchImage = .attachedWithoutReread }
        XCTAssertEqual(recorder.snapshot.passes.last?.launchImage, .attachedWithoutReread)
        let plain = try JSONDecoder().decode(GenerationPassMetrics.self,
            from: JSONEncoder().encode(GenerationPassMetrics(ContextPassInspection(id: UUID(), number: 1, backend: "MLX"))))
        XCTAssertNil(plain.launchImage)
        XCTAssertNil(plain.launchImageFullRead)
    }
}
