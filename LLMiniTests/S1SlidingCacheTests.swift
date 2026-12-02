import XCTest
import MLXLMCommon
@testable import LLMini

/// Reduced sliding-window caches (`swa_full = false`) with cache
/// reuse that stays exact. The numbers are the Step 0 probe's
/// (`~/LLMmini-work/study-24nov-eve/probe/RESULTS-swa.md`).
final class S1SlidingCacheTests: XCTestCase {
    private let window = 1_024

    func testTheAllowListAloneDecidesTheCacheMode() {
        XCTAssertEqual(GGUFTextPrefixReusePolicy.reducedSlidingWindowArchitectures, ["gemma4"])
        XCTAssertFalse(GGUFTextPrefixReusePolicy.keepsFullSlidingWindowCache(architecture: "gemma4"))
        // Inkling 2 stays on full caches: a continued reduced cache did not
        // give the cold reply in the product run.
        XCTAssertTrue(GGUFTextPrefixReusePolicy.keepsFullSlidingWindowCache(architecture: "inkling2_loop"))
        XCTAssertTrue(GGUFTextPrefixReusePolicy.keepsFullSlidingWindowCache(architecture: "gpt-oss"))
        XCTAssertTrue(GGUFTextPrefixReusePolicy.keepsFullSlidingWindowCache(architecture: nil))
    }

    func testARecurrentModelWithReducedCachesStillOnlyContinuesItsCache() {
        // Inkling 2 with reduced caches: the reuse rule is unchanged, recurrent
        // means continue exactly or prefill cold; never a trim or a checkpoint.
        let continued = plan(cached: 6_100, common: 6_100, prompt: 6_400)
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: continued, cachedTokens: 6_100, recurrent: true,
            positionMin: 6_099, slidingWindow: window, checkpointTokens: nil), .keep(6_100))
        for common in [6_000, 4_650, 3_000] {
            XCTAssertEqual(GGUFCacheReuseRule.action(plan: plan(cached: 6_100, common: common, prompt: 6_400), cachedTokens: 6_100,
                recurrent: true, positionMin: 6_099, slidingWindow: window, checkpointTokens: 4_600), .cold, "common \(common)")
        }
    }

    /// A GGUF header with the geometry keys only (the test target does not link llama.cpp).
    private func shape(architecture: String, layers: Int, kvHeads: UInt32, keyLength: UInt32, slidingKeyLength: UInt32? = nil,
                       extra: [(String, UInt32)] = []) throws -> GGUFContextModelShape {
        var entries: [(key: String, type: UInt32, value: Data)] = []
        func bytes<T: FixedWidthInteger>(_ value: T) -> Data { withUnsafeBytes(of: value.littleEndian) { Data($0) } }
        func text(_ value: String) -> Data { bytes(UInt64(value.utf8.count)) + Data(value.utf8) }
        func u32(_ key: String, _ value: UInt32) { entries.append((architecture + "." + key, 4, bytes(value))) }
        entries.append(("general.architecture", 8, text(architecture)))
        u32("block_count", UInt32(layers)); u32("context_length", 262_144)
        u32("attention.head_count_kv", kvHeads); u32("attention.key_length", keyLength); u32("attention.value_length", keyLength)
        if let slidingKeyLength { u32("attention.key_length_swa", slidingKeyLength); u32("attention.value_length_swa", slidingKeyLength) }
        u32("attention.sliding_window", 1_024)
        for (key, value) in extra { u32(key, value) }
        let pattern: [UInt8] = (0..<layers).map { ($0 + 1) % 6 == 0 ? 0 : 1 }
        entries.append((architecture + ".attention.sliding_window_pattern", 9, bytes(UInt32(7)) + bytes(UInt64(layers)) + Data(pattern)))
        var data = Data("GGUF".utf8) + bytes(UInt32(3)) + bytes(UInt64(0)) + bytes(UInt64(entries.count))
        for entry in entries { data += text(entry.key) + bytes(entry.type) + entry.value }
        while data.count % 32 != 0 { data.append(0) }
        let root = TestFixtureDirectory.root.appendingPathComponent("S1Shape-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("model.gguf")
        try data.write(to: file)
        return try GGUFContextMetadataReader.shape(modelURL: file, model: nil)
    }

    func testEstimatesCountReducedSlidingLayersAsAFixedPartMatchingTheProbe() throws {
        // Inkling-2-Mini: 24 layers, the loop 6..<18 three times = 48 cache slots,
        // 40 of them sliding; full caches: 196,608 bytes per token (probe:
        // 1,024 + 5,120 MiB at 32,768 tokens), as before S1.
        let inkling = try shape(architecture: "inkling2_loop", layers: 24, kvHeads: 8, keyLength: 128,
            extra: [("loop.start", 6), ("loop.end", 18), ("loop.count", 3), ("shortconv.l_cache", 4)])
        XCTAssertEqual(inkling.layers.count, 48)
        XCTAssertEqual(inkling.layers.filter(\.isSliding).count, 40)
        XCTAssertNil(inkling.slidingWindowTokens)
        let inklingLayout = try XCTUnwrap(GGUFContextSizingPolicy.kvLayout(inkling))
        XCTAssertEqual(inklingLayout.perToken, 196_608); XCTAssertEqual(inklingLayout.fixedBytes, 0)
        XCTAssertEqual(inklingLayout.bytes(tokens: 32_768), 6_442_450_944)
        // gemma-4-12B with reduced caches: probe at 65,536 tokens 1,024 MiB + 480 MiB (1,536 cells).
        let gemma = try shape(architecture: "gemma4", layers: 48, kvHeads: 8, keyLength: 512, slidingKeyLength: 256)
        XCTAssertEqual(gemma.slidingWindowTokens, 1_024)
        let reduced = try XCTUnwrap(GGUFContextSizingPolicy.kvLayout(gemma))
        XCTAssertEqual(GGUFContextSizingPolicy.slidingCacheCells(window: 1_024, contextTokens: 65_536), 1_536)
        XCTAssertEqual(reduced.slidingPerCell * 1_536, 40 * 8 * 512 * 2 * 1_536)
        XCTAssertEqual(GGUFContextSizingPolicy.slidingCacheCells(window: 1_024, contextTokens: 1_000), 1_000)
        // A family not on the list keeps full caches: every layer per token.
        let other = try shape(architecture: "gpt-oss", layers: 24, kvHeads: 8, keyLength: 64)
        XCTAssertNil(other.slidingWindowTokens)
        XCTAssertEqual(GGUFContextSizingPolicy.kvLayout(other)?.fixedBytes, 0)
    }

    func testTrimIsExactOnlyWhileTheWindowOfTheNextPositionIsCached() {
        // Full caches (no sliding window, or kept full) start at 0, as before.
        XCTAssertTrue(GGUFCacheReuseRule.trimIsExact(keep: 4_000, positionMin: 0, slidingWindow: nil))
        XCTAssertFalse(GGUFCacheReuseRule.trimIsExact(keep: 4_000, positionMin: 1, slidingWindow: nil))
        // A reduced cache: the window of position `keep` must still be there.
        // The probe's gemma cache after 4,600 tokens started at 3,064.
        XCTAssertTrue(GGUFCacheReuseRule.trimIsExact(keep: 600, positionMin: 0, slidingWindow: window))
        for (trim, exact) in [(4, true), (256, true), (512, true), (513, true), (600, false), (1_024, false)] {
            XCTAssertEqual(GGUFCacheReuseRule.trimIsExact(keep: 4_600 - trim, positionMin: 3_064, slidingWindow: window),
                           exact, "trim \(trim)")
        }
        // A trim below the cache empties the sequence (llama.cpp then reports -1).
        XCTAssertFalse(GGUFCacheReuseRule.trimIsExact(keep: 2_600, positionMin: -1, slidingWindow: window))
        XCTAssertFalse(GGUFCacheReuseRule.trimIsExact(keep: 0, positionMin: 0, slidingWindow: window))
        XCTAssertFalse(GGUFCacheReuseRule.trimIsExact(keep: 10, positionMin: -1, slidingWindow: window))
    }

    private func plan(cached: Int, common: Int, prompt: Int) -> GGUFTextPrefixReusePlan {
        let cachedTokens = (0..<cached).map(Int32.init)
        let promptTokens = (0..<prompt).map { Int32($0 < common ? $0 : 1_000_000 + $0) }
        return GGUFTextPrefixReusePolicy.plan(cachedEvaluatedTokens: cachedTokens, promptTokens: promptTokens,
                                              enabled: true, supported: true, sameEpoch: true)
    }

    func testAnExactContinuationKeepsEverythingForEveryModel() {
        let next = plan(cached: 5_000, common: 5_000, prompt: 5_400)
        for recurrent in [true, false] {
            XCTAssertEqual(GGUFCacheReuseRule.action(plan: next, cachedTokens: 5_000, recurrent: recurrent,
                positionMin: 3_464, slidingWindow: window, checkpointTokens: 4_600), .keep(5_000))
        }
    }

    func testADeepDivergenceRestoresThePromptCheckpointInsteadOfAColdPrefill() {
        // The previous prompt ended at 4,600 and 1,500 generated tokens
        // followed (the cache now starts at 6,100 − 1,536); the next prompt
        // keeps the prompt but re-renders the reply (its thought dropped).
        let next = plan(cached: 6_100, common: 4_650, prompt: 5_200)
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: next, cachedTokens: 6_100, recurrent: false,
            positionMin: 4_564, slidingWindow: window, checkpointTokens: 4_600), .restoreCheckpoint(4_600))
        // Inkling 2 (recurrent): no saved state restored it exactly on the probe.
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: next, cachedTokens: 6_100, recurrent: true,
            positionMin: 6_099, slidingWindow: window, checkpointTokens: 4_600), .cold)
        // A trim inside the window needs no checkpoint (non-recurrent only).
        let shallow = plan(cached: 6_100, common: 5_700, prompt: 6_000)
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: shallow, cachedTokens: 6_100, recurrent: false,
            positionMin: 4_564, slidingWindow: window, checkpointTokens: 4_600), .keep(5_700))
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: shallow, cachedTokens: 6_100, recurrent: true,
            positionMin: 6_099, slidingWindow: window, checkpointTokens: 4_600), .cold)
    }

    func testTheCheckpointIsTakenBeforeTheGenerationPrompt() {
        XCTAssertEqual(GGUFPromptCheckpoint.position(promptTokens: 4_306), 4_274)
        XCTAssertNil(GGUFPromptCheckpoint.position(promptTokens: 32))
    }

    func testMeasuredHybridCanRestoreOnlyWithinTheCommonPrefix() {
        XCTAssertTrue(GGUFCacheReuseRule.allowsRecurrentCheckpoint(architecture: "qwen35", inklingProtocol: false))
        XCTAssertFalse(GGUFCacheReuseRule.allowsRecurrentCheckpoint(architecture: "qwen35", inklingProtocol: true))
        for other in ["inkling2_loop", "qwen35moe", nil] {
            XCTAssertFalse(GGUFCacheReuseRule.allowsRecurrentCheckpoint(architecture: other, inklingProtocol: false))
        }
        let continued = plan(cached: 4_100, common: 4_100, prompt: 4_400)
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: continued, cachedTokens: 4_100, recurrent: true,
            positionMin: 4_099, slidingWindow: nil, checkpointTokens: 3_968,
            allowRecurrentCheckpoint: true), .keep(4_100))
        let rendered = plan(cached: 4_100, common: 3_990, prompt: 4_400)
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: rendered, cachedTokens: 4_100, recurrent: true,
            positionMin: 0, slidingWindow: nil, checkpointTokens: 3_968,
            allowRecurrentCheckpoint: true), .restoreCheckpoint(3_968))
        for invalid in [4_000, nil] {
            XCTAssertEqual(GGUFCacheReuseRule.action(plan: rendered, cachedTokens: 4_100, recurrent: true,
                positionMin: 0, slidingWindow: nil, checkpointTokens: invalid, allowRecurrentCheckpoint: true), .cold)
        }
    }

    func testDiscardedChatHistoryCannotReuseARecurrentCheckpoint() {
        let evaluated = Array(1...96).map(Int32.init)
        let regenerated = Array(evaluated.prefix(80))
        let edited = Array(evaluated.prefix(16)) + [200, 201]

        func action(prompt: [Int32], sameEpoch: Bool, supported: Bool = true) -> GGUFCacheReuseRule.Action {
            let plan = GGUFTextPrefixReusePolicy.plan(cachedEvaluatedTokens: evaluated, promptTokens: prompt,
                enabled: true, supported: supported, sameEpoch: sameEpoch)
            return GGUFCacheReuseRule.action(plan: plan, cachedTokens: evaluated.count, recurrent: true,
                positionMin: evaluated.count - 1, slidingWindow: nil, checkpointTokens: 48,
                allowRecurrentCheckpoint: true)
        }

        XCTAssertEqual(action(prompt: regenerated, sameEpoch: true), .restoreCheckpoint(48))
        XCTAssertEqual(action(prompt: regenerated, sameEpoch: false), .cold)
        XCTAssertEqual(action(prompt: edited, sameEpoch: true), .cold)
        XCTAssertEqual(action(prompt: regenerated, sameEpoch: true, supported: false), .cold)
    }

    func testADivergenceInsideThePreviousPromptIsCold() {
        let early = plan(cached: 5_000, common: 3_000, prompt: 5_200)
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: early, cachedTokens: 5_000, recurrent: false,
            positionMin: 3_464, slidingWindow: window, checkpointTokens: 4_600), .cold)
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: early, cachedTokens: 5_000, recurrent: false,
            positionMin: 3_464, slidingWindow: window, checkpointTokens: nil), .cold)
        // Full caches keep trimming anywhere, as before.
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: early, cachedTokens: 5_000, recurrent: false,
            positionMin: 0, slidingWindow: nil, checkpointTokens: nil), .keep(3_000))
        XCTAssertEqual(GGUFCacheReuseRule.action(plan: .cold, cachedTokens: 5_000, recurrent: false,
            positionMin: 0, slidingWindow: nil, checkpointTokens: 4_600), .cold)
    }
}

/// Opt-in, through the product path on a real package on the internal disk:
/// `TEST_RUNNER_LLMINI_S1_GGUF_PACKAGE=<package directory>`. A saved choice of
/// 65,536 tokens; three passes on one loaded engine; passes 2 and 3 against
/// the same prompts on a freshly loaded engine (cold).
final class PhysicalS1SlidingCacheTests: XCTestCase {
    private struct Pass { let text: String; let info: GGUFGenerationInfo?; let seconds: Double }

    private func package() throws -> URL {
        let url = try PhysicalTestPaths.required("LLMINI_S1_GGUF_PACKAGE", environment: ProcessInfo.processInfo.environment)
        guard !url.path.hasPrefix("/Volumes/"), !url.path.contains("/Desktop/") else {
            throw XCTSkip("LLMINI_S1_GGUF_PACKAGE must be a copy on the internal disk (no privacy prompt)")
        }
        return url
    }

    private func log(_ line: String) { print("S1 physical: " + line) }

    @MainActor
    private func loadEngine(_ url: URL) async throws -> (LLMEngine, RuntimeCoordinator, DiscoveredModel) {
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let model = DiscoveredModel(inspection: try await engine._preflightPackageForTesting(at: url))
        var choices = UserDefaults.standard.dictionary(forKey: ModelLoadMemory.contextKey) ?? [:]
        choices[model.id] = 65_536
        UserDefaults.standard.set(choices, forKey: ModelLoadMemory.contextKey)
        try await runtime.load(model, memoryConfirmation: { request in
            print("S1 physical: memory question at \(request.estimate.context) tokens: Load anyway")
            return .loadAnyway
        })
        return (engine, runtime, model)
    }

    @MainActor
    private func pass(_ engine: LLMEngine, _ messages: [GGUFChatMessage], outputTokens: Int = 64) async throws -> Pass {
        for _ in 0..<200 where engine.phase != .ready { try await Task.sleep(for: .milliseconds(50)) }
        let started = ContinuousClock.now
        let stream = try engine.ggufStream(messages: messages, temperature: 0, topP: 1, topK: 1,
                                           maximumOutputTokens: outputTokens, reasoningStrength: .none)
        var text = "", info: GGUFGenerationInfo?
        for try await event in stream {
            switch event {
            case .chunk(let chunk): text += chunk
            case .info(let value): info = value
            case .progress: break
            }
        }
        let elapsed = started.duration(to: .now).components
        return Pass(text: text, info: info, seconds: Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18)
    }

    private func describe(_ name: String, _ pass: Pass) {
        log("\(name): prompt \(pass.info?.promptTokenCount ?? -1), cached \(pass.info?.cachedPromptTokens.map(String.init) ?? "nil"), "
            + "prefilled \(pass.info?.evaluatedPromptTokens.map(String.init) ?? "nil"), generated \(pass.info?.generationTokenCount ?? -1), prefill "
            + "\(pass.info?.prefillSeconds.map { String(format: "%.2f s", $0) } ?? "nil"), pass \(String(format: "%.2f s", pass.seconds)), "
            + "reply \(pass.text.count) chars \(pass.text.prefix(80).debugDescription)")
    }

    @MainActor
    func testReducedCachesLoadLargeAndReuseExactlyThroughTheEngine() async throws {
        let url = try package()
        executionTimeAllowance = 1_800
        let saved = UserDefaults.standard.dictionary(forKey: ModelLoadMemory.contextKey)
        defer {
            if let saved { UserDefaults.standard.set(saved, forKey: ModelLoadMemory.contextKey) }
            else { UserDefaults.standard.removeObject(forKey: ModelLoadMemory.contextKey) }
        }
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let notices = try String(contentsOf: repository.appendingPathComponent("THIRD_PARTY_NOTICES.md"), encoding: .utf8)
        let document = String(notices.prefix(14_000))
        let user1 = GGUFChatMessage(role: "user", content: "Here is a document.\n\n\(document)\n\nIn one sentence, what is this document about?")
        let half = String(document.prefix(document.count / 2))
        let user3 = GGUFChatMessage(role: "user", content: "Here is a document.\n\n\(half)\n\nName two software packages it mentions.")

        let (engine, runtime, _) = try await loadEngine(url)
        let window = try XCTUnwrap(engine.loadedContextWindowTokens)
        log("window \(window) (GGUF \(engine.loadedGGUFContextTokens ?? 0)), caption \(engine.loadedModelContext?.reductionCaption ?? "nil")")
        XCTAssertGreaterThanOrEqual(window, ModelLoadMemory.automaticFitFloorTokens)
        if url.lastPathComponent.lowercased().contains("gemma") {
            // Reduced sliding-window caches: the saved 65,536 fits (G1: 51,200).
            XCTAssertEqual(window, 65_536)
        }
        let first = try await pass(engine, [user1])
        describe("pass 1", first)
        XCTAssertFalse(first.text.isEmpty)
        let user2 = [user1, GGUFChatMessage(role: "assistant", content: first.text),
                     GGUFChatMessage(role: "user", content: "Name one license it mentions.")]
        let second = try await pass(engine, user2)
        describe("pass 2", second)
        let third = try await pass(engine, [user3])
        describe("pass 3", third)
        // Pass 5 drops a long reply (as an Agent drops a thought): the cache
        // ends far past the window, so only the prompt checkpoint can rejoin.
        let user4 = GGUFChatMessage(role: "user", content: "Here is a document.\n\n\(document)\n\n"
            + "List every software package it names, one per line, each with its license and version.")
        let fourth = try await pass(engine, [user4], outputTokens: 700)
        describe("pass 4", fourth)
        let user5 = [user4, GGUFChatMessage(role: "assistant", content: "I listed the packages."),
                     GGUFChatMessage(role: "user", content: "Which license appears most often?")]
        let fifth = try await pass(engine, user5)
        describe("pass 5", fifth)
        try await runtime.unload()
        let reduced = url.lastPathComponent.lowercased().contains("gemma")
        if reduced, (fourth.info?.generationTokenCount ?? 0) >= 560 {
            // The previous prompt came back from its checkpoint, taken 32 tokens before its end.
            XCTAssertEqual(fifth.info?.cachedPromptTokens, (fourth.info?.promptTokenCount ?? 0) - GGUFPromptCheckpoint.marginTokens)
        }

        // Pass 2 reused the cache: only about the new part was prefilled. A
        // recurrent model with full caches (Inkling 2) only continues an
        // exact continuation, which a re-rendered reply is not (product run
        // 25 Nov: every Inkling chat pass prefilled cold, equal to cold).
        let prompt1 = try XCTUnwrap(first.info?.promptTokenCount), prompt2 = try XCTUnwrap(second.info?.promptTokenCount)
        if reduced {
            XCTAssertGreaterThanOrEqual(second.info?.cachedPromptTokens ?? 0, prompt1 - 8)
            XCTAssertLessThanOrEqual(second.info?.evaluatedPromptTokens ?? .max, prompt2 - prompt1 + 64)
        }

        let (coldEngine, coldRuntime, _) = try await loadEngine(url)
        XCTAssertEqual(coldEngine.loadedContextWindowTokens, window)
        let cold2 = try await pass(coldEngine, user2)
        describe("cold 2", cold2)
        try await coldRuntime.unload()
        let (coldEngine3, coldRuntime3, _) = try await loadEngine(url)
        let cold3 = try await pass(coldEngine3, [user3])
        describe("cold 3", cold3)
        try await coldRuntime3.unload()
        let (coldEngine5, coldRuntime5, _) = try await loadEngine(url)
        let cold5 = try await pass(coldEngine5, user5)
        describe("cold 5", cold5)
        try await coldRuntime5.unload()
        XCTAssertEqual(cold2.info?.cachedPromptTokens ?? 0, 0)
        XCTAssertEqual(second.text, cold2.text, "pass 2 with the reused cache must equal the cold pass")
        XCTAssertEqual(third.text, cold3.text, "pass 3 must equal the cold pass")
        XCTAssertEqual(fifth.text, cold5.text, "pass 5 after the checkpoint must equal the cold pass")
    }
}

/// Opt-in, Inkling-2-Mini through the product's `LLMEngine` / `GGUFRuntime`
/// path on the internal disk, in whatever cache mode the allow-list gives it
/// (25 Nov: reduced caches broke the chain's exactness at pass 7, full caches
/// kept all 8 passes equal to cold, so Inkling stays on full caches):
/// `TEST_RUNNER_LLMINI_S1_INKLING_PACKAGE=<package>`; the agent chain is run
/// once with reuse (writes its passes to `TEST_RUNNER_LLMINI_S1_EVIDENCE`) and
/// once with `TEST_RUNNER_LLMINI_GGUF_KV_REUSE=0`, which compares every reply.
final class PhysicalS1InklingCacheTests: XCTestCase {
    private let environment = ProcessInfo.processInfo.environment
    private func log(_ line: String) { print("S1 Inkling: " + line) }
    private func package() throws -> URL {
        let url = try PhysicalTestPaths.required("LLMINI_S1_INKLING_PACKAGE", environment: environment)
        guard !url.path.hasPrefix("/Volumes/"), !url.path.contains("/Desktop/") else {
            throw XCTSkip("LLMINI_S1_INKLING_PACKAGE must be a copy on the internal disk")
        }
        return url
    }
    private func seconds(since start: ContinuousClock.Instant) -> Double {
        let c = start.duration(to: .now).components
        return Double(c.seconds) + Double(c.attoseconds) / 1e18
    }
    private func run(_ runtime: GGUFRuntime, _ messages: [GGUFChatMessage], options: GGUFPromptOptions,
                     maximumOutputTokens: Int) async throws -> (output: String, info: GGUFGenerationInfo?) {
        let generation = await runtime.generate(messages: messages, temperature: 0, topP: 1, topK: 1,
                                                maximumOutputTokens: maximumOutputTokens, options: options)
        var output = "", info: GGUFGenerationInfo?
        for try await event in generation.stream {
            if case .chunk(let chunk) = event { output += chunk }
            if case .info(let value) = event { info = value }
        }
        _ = await generation.waitForCompletion()
        return (output, info)
    }
    private func load(_ url: URL, tokens: Int) throws -> (GGUFRuntime, Double) {
        let started = ContinuousClock.now
        let runtime = try GGUFRuntime.load(from: url, requestedContextTokens: tokens, maximumKVBytes: nil,
            managedInputBudget: nil, memoryPolicy: .current(), allowMemoryOvercommit: false, cancellation: GGUFLoadCancellation())
        return (runtime, seconds(since: started))
    }

    @MainActor
    func testReducedCachesWindowLoadAndFirstReply() async throws {
        let url = try package()
        executionTimeAllowance = 900
        let saved = UserDefaults.standard.dictionary(forKey: ModelLoadMemory.contextKey)
        defer {
            if let saved { UserDefaults.standard.set(saved, forKey: ModelLoadMemory.contextKey) }
            else { UserDefaults.standard.removeObject(forKey: ModelLoadMemory.contextKey) }
        }
        let engine = LLMEngine()
        let coordinator = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let model = DiscoveredModel(inspection: try await engine._preflightPackageForTesting(at: url))
        var choices = saved ?? [:]
        choices[model.id] = 65_536
        UserDefaults.standard.set(choices, forKey: ModelLoadMemory.contextKey)
        let started = ContinuousClock.now
        try await coordinator.load(model, memoryConfirmation: { request in
            print("S1 Inkling: memory question at \(request.estimate.context) tokens: Load anyway")
            return .loadAnyway
        })
        let window = try XCTUnwrap(engine.loadedContextWindowTokens)
        log("saved 65,536: window \(window), load \(String(format: "%.2f", seconds(since: started))) s, caption "
            + (engine.loadedModelContext?.reductionCaption ?? "nil"))
        let reduced = !GGUFTextPrefixReusePolicy.keepsFullSlidingWindowCache(architecture: "inkling2_loop")
        if reduced { XCTAssertGreaterThan(window, 29_696, "reduced caches must give more than the full-cache window") }
        try await coordinator.unload()

        let (runtime, loadSeconds) = try load(url, tokens: 32_768)
        log("requested 32,768: window \(runtime.configuredContextTokens), selected \(runtime.contextSizing.selectedTokens), "
            + "reduced \(runtime.contextSizing.wasAutomaticallyReduced), own \(runtime.gpuOwnBytes.map(String.init) ?? "nil") B, "
            + "sliding window \(runtime.slidingWindowTokens.map(String.init) ?? "nil"), load \(String(format: "%.2f", loadSeconds)) s")
        if reduced {
            XCTAssertEqual(runtime.configuredContextTokens, 32_768)
            XCTAssertFalse(runtime.contextSizing.wasAutomaticallyReduced)
            XCTAssertEqual(runtime.slidingWindowTokens, 1_024)
        } else { XCTAssertNil(runtime.slidingWindowTokens) }
        let reply = try await run(runtime, [GGUFChatMessage(role: "user", content: "Answer in one short sentence: what is 2 + 3?")],
                                  options: .standard, maximumOutputTokens: 96)
        log("first reply: \(reply.output.count) characters, generated \(reply.info?.generationTokenCount ?? -1)")
        XCTAssertFalse(reply.output.isEmpty)
    }

    func testAgentChainContinuesItsCacheAndEqualsTheColdRun() async throws {
        let url = try package()
        executionTimeAllowance = 1_200
        let evidence = URL(fileURLWithPath: try XCTUnwrap(environment["LLMINI_S1_EVIDENCE"]), isDirectory: true)
        try FileManager.default.createDirectory(at: evidence, withIntermediateDirectories: true)
        let reuse = GGUFTextPrefixReusePolicy.isEnabled
        let (runtime, _) = try load(url, tokens: 16_384)
        let readFile: [String: any Sendable] = ["type": "function", "function": [
            "name": "read_file", "description": "Read a UTF-8 text file from the project.",
            "parameters": ["type": "object", "properties": ["path": ["type": "string", "description": "Relative file path"]],
                           "required": ["path"]]
        ] as [String: any Sendable]]
        var options = GGUFPromptOptions(reasoningStrength: .low, tools: try GGUFToolProtocol.promptMetadata(for: [readFile]),
                                        declaredReasoningStrengths: InklingToolProtocol.templateLevels)
        options.isAgentPass = true
        options.reasoningBudget = 1_024
        var files: [String: String] = [:]
        for index in 1...5 { files["notes/\(index).txt"] = "Not here. Read notes/\(index + 1).txt next.\n" }
        // A long first file takes every later prompt past the reduced cache
        // (1,536 cells): the continuations run after cells were dropped.
        files["notes/1.txt"]! += (0..<180).map { "// \($0): release notes, unchanged lines kept for the record." }
            .joined(separator: "\n") + "\n"
        files["notes/6.txt"] = "END. The secret word is lantern.\n"
        let system = GGUFChatMessage(role: "system", content: "You are a coding agent. Use the tools to inspect files before answering.")
        var messages = [system, GGUFChatMessage(role: "user", content:
            "Find the secret word. Start with notes/1.txt; each file names the next one. Read exactly one file per step.")]
        var report: [[String: Any]] = []
        func record(_ pass: Int, _ result: (output: String, info: GGUFGenerationInfo?), seconds: Double) {
            report.append(["pass": pass, "output": result.output, "promptTokens": result.info?.promptTokenCount ?? -1,
                           "cachedTokens": result.info?.cachedPromptTokens ?? -1,
                           "evaluatedTokens": result.info?.evaluatedPromptTokens ?? -1,
                           "prefillSeconds": result.info?.prefillSeconds ?? -1, "passSeconds": seconds])
            log("reuse \(reuse) pass \(pass): prompt \(result.info?.promptTokenCount ?? -1), cached "
                + "\(result.info?.cachedPromptTokens ?? -1), prefilled \(result.info?.evaluatedPromptTokens ?? -1), prefill "
                + String(format: "%.2f", result.info?.prefillSeconds ?? -1) + " s, pass " + String(format: "%.2f", seconds) + " s")
        }
        var pass = 0
        while pass < 9 {
            pass += 1
            let started = ContinuousClock.now
            let result = try await run(runtime, messages, options: options, maximumOutputTokens: 1_024)
            record(pass, result, seconds: seconds(since: started))
            let calls = GGUFToolProtocol.calls(in: result.output)
            if calls.isEmpty { break }
            for (index, call) in calls.enumerated() {
                let id = "call_\(pass)_\(index)"
                var request = GGUFChatMessage(role: "assistant", content: try GGUFToolProtocol.atemEnvelope(for: call),
                                              recipient: call.function.name)
                request.toolCalls = [ToolCall(function: call.function, id: id)]
                request.nativeContent = index == 0 ? GGUFToolProtocol.proseBeforeCalls(in: result.output) : ""
                if index == 0 { request.reasoningContent = ToolTurnReasoningCarrier.bounded(ToolTurnReasoningCarrier.thought(in: result.output)) }
                var target = ""
                if case .string(let value)? = call.function.arguments["path"] { target = value }
                if target.hasPrefix("./") { target = String(target.dropFirst(2)) }
                let content = files[target] ?? "No such file: \(target)\n"
                var response = GGUFChatMessage(role: "tool", content: content, name: call.function.name)
                response.toolCallID = id; response.nativeContent = content
                messages += [request, response]
            }
        }
        // A pass that does not continue: the same system prompt, another task.
        let started = ContinuousClock.now
        let other = try await run(runtime, [system, GGUFChatMessage(role: "user", content: "Say hello in five words.")],
                                  options: options, maximumOutputTokens: 256)
        record(100, other, seconds: seconds(since: started))
        let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: evidence.appendingPathComponent("inkling-chain-reuse-\(reuse ? "on" : "off").json"))
        if reuse {
            let continued = report.dropFirst().filter { ($0["pass"] as? Int ?? 0) < 100 && ($0["cachedTokens"] as? Int ?? 0) > 0 }
            XCTAssertGreaterThanOrEqual(continued.count, 3, "passes 2-4 or more continue the cache")
            XCTAssertGreaterThan(report.last(where: { ($0["pass"] as? Int ?? 0) < 100 })?["promptTokens"] as? Int ?? 0, 1_536,
                                 "the chain runs past the reduced cache")
            XCTAssertEqual(report.last?["cachedTokens"] as? Int, 0, "the other task starts cold")
        } else if let warm = try? Data(contentsOf: evidence.appendingPathComponent("inkling-chain-reuse-on.json")),
                  let passes = try JSONSerialization.jsonObject(with: warm) as? [[String: Any]] {
            XCTAssertEqual(passes.count, report.count)
            for (a, b) in zip(passes, report) {
                XCTAssertEqual(a["output"] as? String, b["output"] as? String, "pass \(a["pass"] ?? "?") differs from the cold run")
            }
        } else { XCTFail("run with reuse first") }
    }
}

#if DEBUG
/// Opt-in native GGUF Agent chain. A separate cache epoch makes each cold replay
/// evaluate the same prompt from token zero.
final class PhysicalHybridGGUFCacheTests: XCTestCase {
    private struct Pass: Codable {
        let number: Int
        let prompt: Int
        let cached: Int
        let evaluated: Int
        let prefillSeconds: Double
        let previousPrompt: Int
        let previousEvaluated: Int
        let commonPrefix: Int
        let firstDifference: Int?
        let response: String
    }

    func testAgentChainMatchesTheSamePromptsEvaluatedCold() async throws {
        let environment = ProcessInfo.processInfo.environment
        let package = try PhysicalTestPaths.required("LLMINI_HYBRID_CACHE_PACKAGE", environment: environment)
        let output = try PhysicalTestPaths.required("LLMINI_HYBRID_CACHE_OUTPUT", environment: environment)
        for url in [package, output] where url.path.hasPrefix("/Volumes/") || url.path.contains("/Desktop/") {
            throw XCTSkip("The package and evidence directory must be on the internal disk outside Desktop")
        }
        XCTAssertTrue(GGUFPrefixTrace.isEnabled, "Set TEST_RUNNER_LLMINI_GGUF_PREFIX_TRACE=1")
        executionTimeAllowance = 900
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let native = try GGUFRuntime.load(from: package, requestedContextTokens: 8_192, maximumKVBytes: nil,
            managedInputBudget: nil, memoryPolicy: .current(), allowMemoryOvercommit: false,
            cancellation: GGUFLoadCancellation())
        let parameters: [String: any Sendable] = [
            "type": "object", "properties": ["path": ["type": "string"]], "required": ["path"]
        ]
        let read: [String: any Sendable] = ["type": "function", "function": [
            "name": "read_file", "description": "Read a text file by relative path.", "parameters": parameters
        ] as [String: any Sendable]]
        let tools = try GGUFToolProtocol.promptMetadata(for: [read])

        func run(_ messages: [GGUFChatMessage], pass: Int, epoch: UInt64) async throws -> Pass {
            var options = GGUFPromptOptions(reasoningStrength: .low, tools: tools, cacheEpoch: epoch)
            options.isAgentPass = true
            options.reasoningBudget = 512
            let generation = await native.generate(messages: GGUFAgentTranscriptPolicy.modelMessages(from: messages),
                temperature: 0, topP: 1, topK: 1, maximumOutputTokens: 768, options: options)
            var response = ""
            var completion: GGUFGenerationInfo?
            do {
                for try await event in generation.stream {
                    if case .chunk(let text) = event { response += text }
                    if case .info(let info) = event { completion = info }
                }
            } catch {
                generation.cancel()
                _ = await generation.waitForCompletion()
                throw error
            }
            _ = await generation.waitForCompletion()
            let info = try XCTUnwrap(completion)
            let prefix = try XCTUnwrap(GGUFPrefixTrace.snapshot().last)
            let common = prefix.commonPrefixWithPreviousEvaluated
            let firstDifference = common < min(prefix.previousEvaluatedTokens, prefix.newPromptTokens) ? common : nil
            return Pass(number: pass, prompt: info.promptTokenCount, cached: try XCTUnwrap(info.cachedPromptTokens),
                evaluated: try XCTUnwrap(info.evaluatedPromptTokens), prefillSeconds: try XCTUnwrap(info.prefillSeconds),
                previousPrompt: prefix.previousPromptTokens, previousEvaluated: prefix.previousEvaluatedTokens,
                commonPrefix: common,
                firstDifference: firstDifference, response: response)
        }

        GGUFPrefixTrace.reset()
        var messages: [GGUFChatMessage] = [
            .init(role: "system", content: "Use read_file to follow the notes. Use exactly one tool per step."),
            .init(role: "user", content: "Find the secret word. Read notes/1.txt, then follow the links in order.")
        ]
        var prompts: [[GGUFChatMessage]] = []
        var live: [Pass] = []
        for number in 1...4 {
            prompts.append(messages)
            let result = try await run(messages, pass: number, epoch: 0)
            live.append(result)
            print("HYBRID live pass=\(number) prompt=\(result.prompt) cached=\(result.cached) "
                + "evaluated=\(result.evaluated) prefill_s=\(result.prefillSeconds) "
                + "previous_prompt=\(result.previousPrompt) previous=\(result.previousEvaluated) common=\(result.commonPrefix) "
                + "first_difference=\(result.firstDifference.map(String.init) ?? "-")")
            guard number < 4 else { break }
            let nativeCalls = GGUFToolProtocol.calls(in: result.response)
            let calls = nativeCalls.isEmpty ? FunctionXMLToolCallPolicy.extract(from: result.response).calls : nativeCalls
            XCTAssertEqual(calls.count, 1, result.response)
            let call = try XCTUnwrap(calls.first, result.response)
            XCTAssertEqual(call.function.name, "read_file")
            XCTAssertEqual(call.function.arguments["path"], .string("notes/\(number).txt"))
            let id = "read-\(number)"
            var request = GGUFChatMessage(role: "assistant", content: try GGUFToolProtocol.atemEnvelope(for: call),
                recipient: call.function.name)
            request.toolCalls = [ToolCall(function: call.function, id: id)]
            request.nativeContent = GGUFToolProtocol.proseBeforeCalls(in: result.response)
            request.reasoningContent = ToolTurnReasoningCarrier.bounded(ToolTurnReasoningCarrier.thought(in: result.response))
            let file = number == 3 ? "The secret word is lantern." : "Read notes/\(number + 1).txt next."
            var response = GGUFChatMessage(role: "tool", content: file, name: call.function.name)
            response.toolCallID = id
            response.nativeContent = file
            messages += [request, response]
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(live).write(to: output.appendingPathComponent("live.json"), options: .atomic)
        XCTAssertTrue(live.last?.response.contains("lantern") == true, live.last?.response ?? "")

        let reused = live.contains { $0.cached > 0 }
        if environment["LLMINI_HYBRID_REQUIRE_REUSE"] == "1" {
            XCTAssertTrue(live.contains { $0.cached > 0 && $0.cached < $0.previousEvaluated },
                          "No pass restored a checkpoint")
            XCTAssertTrue(live.contains { $0.cached > 0 && $0.cached == $0.previousEvaluated },
                          "No pass continued the live cache")
        }
        guard reused else { return }
        var cold: [Pass] = []
        for (index, messages) in prompts.enumerated() {
            let result = try await run(messages, pass: index + 1, epoch: UInt64(index + 1))
            cold.append(result)
            XCTAssertEqual(result.cached, 0)
            XCTAssertEqual(result.prompt, live[index].prompt)
            XCTAssertEqual(result.response, live[index].response, "pass \(index + 1) changed its reply")
            print("HYBRID cold pass=\(result.number) evaluated=\(result.evaluated) prefill_s=\(result.prefillSeconds)")
        }
        try encoder.encode(cold).write(to: output.appendingPathComponent("cold.json"), options: .atomic)
    }
}
#endif
