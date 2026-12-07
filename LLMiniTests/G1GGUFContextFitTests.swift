import Foundation
import XCTest
@testable import LLMini

/// G1: GGUF headers with large vocabularies are read, and a GGUF load
/// ends at a context whose decode fits this Mac's GPU, or says why not.
final class G1GGUFContextFitTests: XCTestCase {
    // MARK: Header charge cap (part D)

    private func integer<T: FixedWidthInteger>(_ value: T) -> Data {
        var value = value.littleEndian
        return withUnsafeBytes(of: &value) { Data($0) }
    }
    private func string(_ text: String) -> Data { integer(UInt64(text.utf8.count)) + Data(text.utf8) }

    /// A GGUF header with Gemma-4-sized tokenizer arrays: `count` tokens and
    /// `count` merges of `length` bytes each. `declaredMerges` overrides the
    /// merges count without writing them (a hostile declaration).
    private func vocabularyHeader(count: Int, length: Int, declaredMerges: UInt64? = nil) -> Data {
        var data = Data("GGUF".utf8)
        data += integer(UInt32(3)); data += integer(UInt64(0)); data += integer(UInt64(8))
        data += string("general.architecture"); data += integer(UInt32(8)); data += string("gemma4")
        data += string("gemma4.context_length"); data += integer(UInt32(4)); data += integer(UInt32(262_144))
        for key in ["block_count", "attention.head_count_kv", "attention.key_length", "attention.value_length"] {
            data += string("gemma4." + key); data += integer(UInt32(4)); data += integer(UInt32(key == "block_count" ? 1 : 128))
        }
        let body = String(repeating: "x", count: length - 8)
        data += string("tokenizer.ggml.tokens"); data += integer(UInt32(9)); data += integer(UInt32(8))
        data += integer(UInt64(count))
        for index in 0..<count { data += string(String(format: "%08x", index) + body) }
        data += string("tokenizer.ggml.merges"); data += integer(UInt32(9)); data += integer(UInt32(8))
        if let declaredMerges {
            data += integer(declaredMerges)
        } else {
            data += integer(UInt64(count))
            for index in 0..<count { data += string(String(format: "%08x", index) + body) }
        }
        return data
    }

    func testHeaderWithGemmaSizedVocabularyPassesTheCapThatRefusedIt() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("G1Vocabulary-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("model.gguf")
        // 2 x 32,768 strings of 760 bytes charge 2 x 760 + 72 bytes each:
        // about 99.6 MiB, above the old 64 MiB cap and below the new one.
        try vocabularyHeader(count: 32_768, length: 760).write(to: file)
        let validated = try GGUFValidatedMetadata.read(at: file)
        XCTAssertGreaterThan(validated.allocationBytes, 64 * 1_024 * 1_024, "the old cap refused this header")
        XCTAssertLessThan(validated.allocationBytes, GGUFValidatedMetadata.maximumAllocationBytes)
        XCTAssertEqual(GGUFValidatedMetadata.maximumAllocationBytes, 256 * 1_024 * 1_024)
        // The native parser reads the same accepted bytes (the context path).
        let shape = try GGUFContextMetadataReader.shape(validated: validated, model: nil)
        XCTAssertEqual(shape.trainingContextTokens, 262_144)
    }

    func testHeaderAboveTheNewCapIsStillRefusedAsBudget() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("G1VocabularyOver-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("model.gguf")
        // ~50 MiB of real tokens, then 7,000,000 declared merges: their native
        // slots alone (32 bytes each) carry the charge past 256 MiB. Refused
        // before a merge is read.
        try vocabularyHeader(count: 32_768, length: 760, declaredMerges: 7_000_000).write(to: file)
        XCTAssertThrowsError(try GGUFValidatedMetadata.read(at: file)) {
            XCTAssertEqual($0 as? GGUFValidatedMetadata.Failure, .budget)
        }
    }

    /// Opt-in: a sparse stand-in of the real gemma-4-12B-it-QAT-GGUF package
    /// (its header copied, the file truncated to the real size) on the
    /// internal disk. `TEST_RUNNER_LLMINI_G1_QAT_STANDIN=<package directory>`.
    func testOptInRealGemmaQATHeaderStandInIsDiscoveredWithItsContext() async throws {
        guard let path = ProcessInfo.processInfo.environment["LLMINI_G1_QAT_STANDIN"], path.hasPrefix("/"),
              !path.hasPrefix("/Volumes/"), !path.contains("/Desktop/") else {
            throw XCTSkip("Set LLMINI_G1_QAT_STANDIN to a sparse stand-in package on the internal disk")
        }
        let package = URL(fileURLWithPath: path, isDirectory: true)
        let primary = try XCTUnwrap(FileManager.default.contentsOfDirectory(at: package, includingPropertiesForKeys: nil)
            .first { $0.pathExtension == "gguf" && !$0.lastPathComponent.lowercased().contains("mmproj") })
        let validated = try GGUFValidatedMetadata.read(at: primary, requirePayload: true)
        XCTAssertGreaterThan(validated.allocationBytes, 64 * 1_024 * 1_024)
        let inspection = try await ModelPackageProbe.probe(at: package)
        XCTAssertEqual(inspection.format, .gguf)
        XCTAssertEqual(inspection.capabilities.contextWindow, 262_144)
        let model = DiscoveredModel(inspection: inspection)
        XCTAssertEqual(ModelLoadMemory.maximumContext(model: model), GGUFContextSizingPolicy.maximumContextTokens)
        XCTAssertEqual(ModelLoadMemory.contextChoices(model: model, selected: 32_768).last, 131_072)
        print("G1 stand-in: allocation \(validated.allocationBytes) thinking \(inspection.capabilities.thinkingControl) tools \(inspection.capabilities.toolCalling)")
    }

    // MARK: Context that fits the GPU (part A), with the probe's real numbers

    /// Inkling-2-Mini Q4_K_M on the 32 GB M4 (G1 probe, 24 Nov): Metal's limit,
    /// the weights as llama.cpp counts them, the file, and llama.cpp's own
    /// Metal allocation after each context (exactly 303,104 bytes per token).
    private let limit: UInt64 = 26_800_603_136
    private let inklingWeights: UInt64 = 17_466_116_736
    private let inklingFile: UInt64 = 17_478_094_048
    private func inklingOwn(_ tokens: Int) -> UInt64 { 22_362_832_896 + UInt64(tokens - 16_384) * 303_104 }
    private let uncensoredWeights: UInt64 = 16_513_582_080
    private func uncensoredOwn(_ tokens: Int) -> UInt64 { 26_144_768_000 + UInt64(tokens - 32_768) * 303_104 }

    func testEveryWindowIsDecodedUnlessItIsAboveTheHeadroomLine() {
        // The measured points the linear cost reproduces exactly.
        XCTAssertEqual([30_720, 38_912, 65_536].map(inklingOwn), [26_708_131_840, 29_191_159_808, 37_261_000_704])
        // Far under the limit there is no shortcut any more: the probe decides.
        XCTAssertEqual(GGUFContextFitPolicy.check(ownBytes: inklingOwn(16_384), limitBytes: limit), .probeDecode)
        XCTAssertEqual(GGUFContextFitPolicy.check(ownBytes: inklingOwn(29_696), limitBytes: limit), .probeDecode)
        // 30,208 decoded 248 MB under the limit, but that is inside the 256 MiB headroom.
        XCTAssertEqual(GGUFContextFitPolicy.check(ownBytes: inklingOwn(30_208), limitBytes: limit), .doesNotFit)
        // 30,720 failed 92 MB under; above the limit every decode failed or stalled.
        for tokens in [30_720, 32_768, 65_536] {
            XCTAssertEqual(GGUFContextFitPolicy.check(ownBytes: inklingOwn(tokens), limitBytes: limit), .doesNotFit)
        }
        XCTAssertEqual(GGUFContextFitPolicy.check(ownBytes: nil, limitBytes: limit), .probeDecode)
        XCTAssertEqual(GGUFContextFitPolicy.check(ownBytes: inklingOwn(65_536), limitBytes: nil), .probeDecode)
    }

    func testAnAllocationBelowTheModelFileIsAPollutedBaselineNotRoom() {
        // The previous model was freed during the load: the delta shrank under the weights.
        XCTAssertNil(GGUFContextFitPolicy.ownBytes(allocatedNow: 12_000_000_000, allocatedBefore: 81_920,
                                                   modelFileBytes: inklingFile))
        XCTAssertNil(GGUFContextFitPolicy.ownBytes(allocatedNow: 81_920, allocatedBefore: 9_000_000_000,
                                                   modelFileBytes: inklingFile))
        XCTAssertNil(GGUFContextFitPolicy.ownBytes(allocatedNow: nil, allocatedBefore: 0, modelFileBytes: inklingFile))
        XCTAssertEqual(GGUFContextFitPolicy.ownBytes(allocatedNow: 22_362_914_816, allocatedBefore: 81_920,
                                                     modelFileBytes: inklingFile), 22_362_832_896)
        // Unknown means a probe decode, never a window taken on trust.
        XCTAssertEqual(GGUFContextFitPolicy.check(ownBytes: nil, limitBytes: limit), .probeDecode)
    }

    /// Replays the whole fit on the measured allocations; a probe passes where
    /// the 512-token decode passed (170 MB under the limit) and fails where it
    /// failed (92.5 MB under).
    private func replay(start: Int, weights: UInt64, own: (Int) -> UInt64) throws -> (tokens: Int, attempts: [Int], probes: Int) {
        var attempts: [Int] = [], probes = 0
        let tokens = try GGUFContextFitPolicy.fit(start: start, floor: 16_384, baseBytes: weights, limitBytes: limit) { tokens in
            attempts.append(tokens)
            let bytes = own(tokens)
            guard GGUFContextFitPolicy.check(ownBytes: bytes, limitBytes: limit) == .probeDecode else {
                return .doesNotFit(ownBytes: bytes)
            }
            probes += 1
            return bytes <= limit - 100_000_000 ? .fits : .doesNotFit(ownBytes: bytes)
        }
        return (tokens, attempts, probes)
    }

    func testMeasuredCasesEndWhereTheirDecodesFit() throws {
        // Inkling regular: every start above the line ends at 29,696 (403 MB under) after one probe.
        for start in [32_768, 38_912, 65_536] {
            let result = try replay(start: start, weights: inklingWeights, own: inklingOwn)
            XCTAssertEqual(result.tokens, 29_696, "start \(start)")
            XCTAssertEqual(result.attempts, [start, 29_696]); XCTAssertEqual(result.probes, 1)
        }
        XCTAssertEqual(try replay(start: 16_384, weights: inklingWeights, own: inklingOwn).attempts, [16_384])
        XCTAssertEqual(try replay(start: 30_720, weights: inklingWeights, own: inklingOwn).tokens, 28_672)
        // Uncensored 32,768 (656 MB under; run 159 worked 70 min there) is kept.
        let kept = try replay(start: 32_768, weights: uncensoredWeights, own: uncensoredOwn)
        XCTAssertEqual(kept.tokens, 32_768); XCTAssertEqual(kept.probes, 1)
        // From 38,912 it is aimed at 33,792 (345 MB under), from 65,536 at 32,768.
        XCTAssertEqual(try replay(start: 38_912, weights: uncensoredWeights, own: uncensoredOwn).tokens, 33_792)
        XCTAssertEqual(try replay(start: 65_536, weights: uncensoredWeights, own: uncensoredOwn).tokens, 32_768)
    }

    private func fit(start: Int, floor: Int = ModelLoadMemory.automaticFitFloorTokens,
                     verdicts: [GGUFContextFitPolicy.Verdict]) throws -> (tokens: Int, attempts: [Int]) {
        var attempts: [Int] = []
        let tokens = try GGUFContextFitPolicy.fit(start: start, floor: floor, baseBytes: inklingWeights, limitBytes: limit) {
            attempts.append($0)
            return verdicts[min(attempts.count - 1, verdicts.count - 1)]
        }
        return (tokens, attempts)
    }

    func testAWindowThatFitsIsKeptWithOneAttempt() throws {
        let result = try fit(start: 38_912, verdicts: [.fits])
        XCTAssertEqual(result.tokens, 38_912)
        XCTAssertEqual(result.attempts, [38_912])
    }

    func testOneStepDownAimsUnderTheLimitFromTheMeasuredAllocation() throws {
        // The installed build loaded 38,912 here and failed with code -3.
        let result = try fit(start: 38_912, verdicts: [.doesNotFit(ownBytes: inklingOwn(38_912)), .fits])
        XCTAssertEqual(result.attempts, [38_912, 29_696])
        XCTAssertEqual(result.tokens, 29_696, "29,696 decoded on the probe; 30,720 did not")
        // From 65,536 the same measured cost lands on the same window.
        XCTAssertEqual(try fit(start: 65_536, verdicts: [.doesNotFit(ownBytes: inklingOwn(65_536)), .fits]).tokens, 29_696)
    }

    func testSeveralStepDownsShrinkEveryTimeAndStopAtTheFirstFit() throws {
        let result = try fit(start: 65_536, verdicts: [.doesNotFit(ownBytes: nil), .doesNotFit(ownBytes: nil),
                                                         .doesNotFit(ownBytes: nil), .fits])
        XCTAssertEqual(result.attempts.count, 4)
        XCTAssertEqual(result.attempts, result.attempts.sorted(by: >))
        XCTAssertEqual(Set(result.attempts).count, 4)
        XCTAssertTrue(result.attempts.dropFirst().allSatisfy { $0 % GGUFContextFitPolicy.stepTokens == 0 && $0 >= 16_384 })
        XCTAssertEqual(result.tokens, result.attempts.last)
    }

    func testNoWindowDownToTheFloorFitsGivesAPlainError() {
        var attempts: [Int] = []
        let need: UInt64 = 31_000_000_000
        XCTAssertThrowsError(try GGUFContextFitPolicy.fit(start: 38_912, floor: 16_384, baseBytes: inklingWeights,
                                                          limitBytes: limit) { tokens in
            attempts.append(tokens); return .doesNotFit(ownBytes: need)
        }) { error in
            guard case GGUFRuntimeError.contextDoesNotFitGPU(let tokens, let needed, let limitBytes) = error else {
                return XCTFail("\(error)")
            }
            XCTAssertEqual(tokens, 16_384); XCTAssertEqual(needed, need); XCTAssertEqual(limitBytes, limit)
            let text = error.localizedDescription
            XCTAssertTrue(text.contains("28.87 GB") && text.contains("24.96 GB") && text.contains("16,384"), text)
            XCTAssertFalse(text.contains("code -3"), text)
        }
        XCTAssertEqual(attempts.last, 16_384)
        XCTAssertEqual(attempts.filter { $0 == 16_384 }.count, 1, "the floor is tried once")
        XCTAssertEqual(attempts, attempts.sorted(by: >))
        // A decode that failed under the limit names the limit and other apps.
        let under = GGUFRuntimeError.contextDoesNotFitGPU(tokens: 16_384, neededBytes: 26_700_000_000, limitBytes: limit)
        XCTAssertTrue(under.localizedDescription.contains("24.96 GB") && under.localizedDescription.contains("other apps"),
                      under.localizedDescription)
    }

    func testTheOwnersSmallerChoiceIsNotSteppedBelow() {
        var attempts: [Int] = []
        XCTAssertThrowsError(try GGUFContextFitPolicy.fit(start: 8_192, floor: min(8_192, ModelLoadMemory.automaticFitFloorTokens),
                                                          baseBytes: inklingWeights, limitBytes: limit) { tokens in
            attempts.append(tokens); return .doesNotFit(ownBytes: nil)
        })
        XCTAssertEqual(attempts, [8_192])
        XCTAssertEqual(GGUFContextFitPolicy.nextTokens(after: 17_408, ownBytes: nil, baseBytes: nil, limitBytes: nil,
                                                       floor: 16_384), 16_384)
        XCTAssertNil(GGUFContextFitPolicy.nextTokens(after: 16_384, ownBytes: nil, baseBytes: nil, limitBytes: nil,
                                                     floor: 16_384))
    }

    // MARK: A decode that fails while answering (part B)

    func testFatalDecodeWhileAnsweringIsASentenceWithTheWindowAndTheCodeLast() {
        // 29,696 tokens of Inkling: 403 MB under the limit, inside the probe band.
        let memory = GGUFRuntimeError.generationDecodeFailure(code: -3, contextTokens: 29_696,
                                                              ownBytes: 26_397_753_344, limitBytes: limit)
        guard case .generationDecodeFailed(code: -3, contextTokens: 29_696, gpuMemory: true) = memory else {
            return XCTFail("\(memory)")
        }
        let text = memory.localizedDescription
        XCTAssertTrue(text.hasPrefix("The GPU ran out of memory for this model"), text)
        XCTAssertTrue(text.contains("29,696-token context") && text.contains("Choose a smaller Context for the model"), text)
        XCTAssertTrue(text.hasSuffix("(llama.cpp code -3)"), text)
        XCTAssertNotEqual(text, GGUFRuntimeError.decodeFailed(-3).localizedDescription)
        // gemma 32,768 sat 7.9 GB under the limit: -3 there is a GPU error, not memory.
        let other = GGUFRuntimeError.generationDecodeFailure(code: -3, contextTokens: 32_768,
                                                             ownBytes: 18_871_009_280, limitBytes: limit)
        guard case .generationDecodeFailed(code: -3, contextTokens: 32_768, gpuMemory: false) = other else {
            return XCTFail("\(other)")
        }
        XCTAssertTrue(other.localizedDescription.hasPrefix("The GPU reported an error"), other.localizedDescription)
        XCTAssertTrue(other.localizedDescription.contains("Choose a smaller Context for the model and load it again"))
        XCTAssertTrue(other.localizedDescription.hasSuffix("(llama.cpp code -3)"), other.localizedDescription)
        // A failed allocation is memory anywhere; an unmeasured load counts as memory too.
        guard case .generationDecodeFailed(_, _, true) = GGUFRuntimeError.generationDecodeFailure(code: -2,
                contextTokens: 32_768, ownBytes: 18_871_009_280, limitBytes: limit),
              case .generationDecodeFailed(_, _, true) = GGUFRuntimeError.generationDecodeFailure(code: -3,
                contextTokens: 32_768, ownBytes: nil, limitBytes: limit) else { return XCTFail() }
    }

    // MARK: One context number for a loaded model (part C)

    func testModelRowShowsTheLoadedWindowAndSaysWhyItIsSmaller() {
        // Not loaded: the saved choice for the next load, as before.
        XCTAssertEqual(LoadedModelContext.rowTokens(selected: 65_536, loaded: nil), 65_536)
        // Loaded as chosen: one number, no caption.
        let asChosen = LoadedModelContext(window: 32_768, requested: 32_768)
        XCTAssertEqual(LoadedModelContext.rowTokens(selected: 32_768, loaded: asChosen), 32_768)
        XCTAssertNil(asChosen.reductionCaption)
        // Loaded and reduced (screenshots 1 and 2: the row said 65,536, the model had 38,912).
        let reduced = LoadedModelContext(window: 38_912, requested: 65_536)
        XCTAssertEqual(LoadedModelContext.rowTokens(selected: 65_536, loaded: reduced), 38_912)
        XCTAssertEqual(reduced.reductionCaption, "Loaded with 38,912 tokens: 65,536 did not fit this Mac's memory.")
        // A choice moved after the load sets the next load; the row keeps the real window.
        XCTAssertEqual(LoadedModelContext.rowTokens(selected: 16_384, loaded: asChosen), 32_768)
        // No recorded request (an MLX load): the window, no claim about fitting.
        XCTAssertNil(LoadedModelContext(window: 32_768, requested: nil).reductionCaption)
    }

    func testNewSentencesAreTranslatedForEverySupportedLanguage() throws {
        let keys = [
            "This model needs about %@ GB of GPU memory with a %@-token context, but this Mac allows %@ GB. Choose a smaller Context for the model and load it again, or choose a smaller model.",
            "The GPU ran out of memory with a %@-token context (this Mac allows %@ GB, and other apps use GPU memory too). Quit other apps or choose a smaller Context for the model, then load it again.",
            "The GPU ran out of memory for this model with its %@-token context. Choose a smaller Context for the model and load it again. (llama.cpp code %@)",
            "The GPU reported an error while this model was answering with its %@-token context. Choose a smaller Context for the model and load it again. (llama.cpp code %@)",
            "Loaded with %@ tokens: %@ did not fit this Mac's memory.",
        ]
        for language in ["ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr", "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"] {
            let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj").flatMap(Bundle.init(url:)))
            for key in keys {
                let translated = bundle.localizedString(forKey: key, value: "MISSING_G1_TRANSLATION", table: nil)
                XCTAssertNotEqual(translated, "MISSING_G1_TRANSLATION", language + key)
                XCTAssertNotEqual(translated, key, language + key)
            }
        }
    }
}

/// Opt-in, on a real GGUF package on the internal disk: the fit loop through
/// the product's own `GGUFRuntime.load`, `generate` and `LLMEngine` path (G1).
/// `TEST_RUNNER_LLMINI_G1_GGUF_PACKAGE=<gemma-4-12B-it-QAT-GGUF directory>`.
final class PhysicalG1GGUFContextFitTests: XCTestCase {
    private func package() throws -> URL {
        let url = try PhysicalTestPaths.required("LLMINI_G1_GGUF_PACKAGE", environment: ProcessInfo.processInfo.environment)
        guard !url.path.hasPrefix("/Volumes/"), !url.path.contains("/Desktop/") else {
            throw XCTSkip("LLMINI_G1_GGUF_PACKAGE must be a copy on the internal disk (no privacy prompt)")
        }
        return url
    }

    private func log(_ line: String) { print("G1 physical: " + line) }

    /// The product's unmanaged load arguments (`LLMEngine` GGUF block).
    private func load(_ url: URL, tokens: Int, overcommit: Bool) throws -> (GGUFRuntime, Double) {
        let started = ContinuousClock.now
        let runtime = try GGUFRuntime.load(from: url, requestedContextTokens: tokens, maximumKVBytes: nil,
                                           managedInputBudget: nil, memoryPolicy: .current(),
                                           allowMemoryOvercommit: overcommit, cancellation: GGUFLoadCancellation())
        let elapsed = started.duration(to: .now).components
        return (runtime, Double(elapsed.seconds) + Double(elapsed.attoseconds) / 1e18)
    }

    private func reply(_ runtime: GGUFRuntime) async throws -> String {
        let generation = await runtime.generate(messages: [GGUFChatMessage(role: "user",
            content: "Answer in one short sentence: what is 2 + 3?")], temperature: 0, topP: 1, topK: 1,
            maximumOutputTokens: 48, options: .standard)
        var text = ""
        for try await event in generation.stream { if case .chunk(let chunk) = event { text += chunk } }
        _ = await generation.waitForCompletion()
        return text
    }

    private func describe(_ name: String, _ runtime: GGUFRuntime, seconds: Double) {
        log("\(name): window \(runtime.configuredContextTokens), selected \(runtime.contextSizing.selectedTokens), "
            + "reduced \(runtime.contextSizing.wasAutomaticallyReduced), own \(runtime.gpuOwnBytes.map(String.init) ?? "nil") B, "
            + "limit \(runtime.gpuLimitBytes.map(String.init) ?? "nil") B, load \(String(format: "%.2f", seconds)) s")
    }

    func testFitLoopOnARealPackageThroughTheProductPath() async throws {
        let url = try package()
        executionTimeAllowance = 900
        // 1. Discovery of the real file.
        let inspection = try await ModelPackageProbe.probe(at: url)
        XCTAssertEqual(inspection.format, .gguf)
        XCTAssertEqual(inspection.capabilities.contextWindow, 262_144)
        let model = DiscoveredModel(inspection: inspection)
        XCTAssertEqual(ModelLoadMemory.maximumContext(model: model), 131_072)
        log("1 discovery: context \(inspection.capabilities.contextWindow ?? 0), maximum \(ModelLoadMemory.maximumContext(model: model))")

        // 2a. Without "Load anyway" the sizing estimate refuses 65,536 before any allocation.
        XCTAssertThrowsError(try load(url, tokens: 65_536, overcommit: false)) { error in
            guard case GGUFRuntimeError.contextMemoryBudgetExceeded = error else { return XCTFail("\(error)") }
            self.log("2a overcommit false: \(error.localizedDescription)")
        }
        // 2. "Load anyway" at 65,536: the product loads a smaller window and answers.
        do {
            let (runtime, seconds) = try load(url, tokens: 65_536, overcommit: true)
            describe("2 overcommit true", runtime, seconds: seconds)
            let window = runtime.configuredContextTokens
            XCTAssertLessThan(window, 65_536); XCTAssertGreaterThanOrEqual(window, 16_384)
            XCTAssertEqual(window % 1_024, 0)
            XCTAssertTrue(runtime.contextSizing.wasAutomaticallyReduced)
            // 3. The first reply, which used to fail with code -3.
            let text = try await reply(runtime)
            log("3 reply at \(window): \(text.count) characters: \(text.prefix(120).debugDescription)")
            XCTAssertFalse(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        // 2b. The fit loop's own step-down on the real GPU: the GPU limit the
        // app sees is raised to all of RAM, so the estimate lets 65,536 through
        // (as Inkling's did); only the probe decodes can find the real limit.
        do {
            let raised = HostMemory.Tier(physicalBytes: HostMemory.actualPhysicalBytes, workingSetPercent: 100)
            let (runtime, seconds) = try HostMemory.$tierForTesting.withValue(raised) {
                try load(url, tokens: 65_536, overcommit: false)
            }
            describe("2b raised limit", runtime, seconds: seconds)
            XCTAssertLessThan(runtime.configuredContextTokens, 65_536)
            XCTAssertEqual(runtime.contextSizing.selectedTokens, runtime.configuredContextTokens)
            XCTAssertTrue(runtime.contextSizing.wasAutomaticallyReduced)
            let text = try await reply(runtime)
            log("3b reply at \(runtime.configuredContextTokens): \(text.count) characters")
            XCTAssertFalse(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        // 4. Right after the previous runtime is released: 32,768 as asked.
        log("4 allocated before reload \(GGUFContextFitPolicy.allocatedBytes() ?? 0) B")
        do {
            let (runtime, seconds) = try load(url, tokens: 32_768, overcommit: false)
            describe("4 reload", runtime, seconds: seconds)
            XCTAssertEqual(runtime.configuredContextTokens, 32_768)
            XCTAssertEqual(runtime.contextSizing.selectedTokens, 32_768)
            XCTAssertFalse(runtime.contextSizing.wasAutomaticallyReduced)
            let text = try await reply(runtime)
            log("4 reply at 32768: \(text.count) characters")
            XCTAssertFalse(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        // 5. Through LLMEngine with a saved choice of 65,536 and "Load anyway".
        try await engineLoad(model)
    }

    @MainActor
    private func engineLoad(_ discovered: DiscoveredModel) async throws {
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let model = DiscoveredModel(inspection: try await engine._preflightPackageForTesting(at: discovered.sourceURL))
        // The test host's own defaults (dev bundle); restored afterwards.
        let defaults = UserDefaults.standard
        let saved = defaults.dictionary(forKey: ModelLoadMemory.contextKey)
        defer {
            if let saved { defaults.set(saved, forKey: ModelLoadMemory.contextKey) }
            else { defaults.removeObject(forKey: ModelLoadMemory.contextKey) }
        }
        var choices = saved ?? [:]
        choices[model.id] = 65_536
        defaults.set(choices, forKey: ModelLoadMemory.contextKey)
        try await runtime.load(model, memoryConfirmation: { request in
            print("G1 physical: 5 memory question at \(request.estimate.context) tokens: Load anyway")
            return .loadAnyway
        })
        let window = try XCTUnwrap(engine.loadedContextWindowTokens)
        let context = try XCTUnwrap(engine.loadedModelContext)
        log("5 engine: window \(window), GGUF window \(engine.loadedGGUFContextTokens ?? 0), requested \(context.requested ?? 0), "
            + "caption \(context.reductionCaption ?? "nil")")
        XCTAssertEqual(window, engine.loadedGGUFContextTokens)
        XCTAssertLessThan(window, 65_536)
        XCTAssertEqual(context.requested, 65_536)
        XCTAssertNotNil(context.reductionCaption)
        XCTAssertEqual(LoadedModelContext.rowTokens(selected: 65_536, loaded: context), window)
        try await runtime.unload()
        XCTAssertFalse(engine.isModelLoaded)
    }
}

/// When Metal's working set, not system memory, decides a GGUF load: the
/// runtime says that no context helps, the row and dialog say so before the
/// load, and a window the GPU held down says why.
final class GGUFGPUWorkingSetTruthTests: XCTestCase {
    private let limit: UInt64 = 26_800_603_136
    private let gib = ModelLoadMemory.gib
    /// 20,480 bytes per token, no fixed caches.
    private func shape(weights: UInt64) -> GGUFContextModelShape {
        GGUFContextModelShape(trainingContextTokens: 131_072, modelBytes: weights,
            layers: Array(repeating: .init(headCountKV: 4, keyLength: 128, valueLength: 128), count: 10))
    }
    /// `weights`: resident tensor bytes as llama.cpp counts them; `table`: a
    /// memory-mapped table (in its own shard or not); `projector`: a vision
    /// projector file, which the package size counts and the runtime does not;
    /// `padding`: what tensor alignment adds to the header's byte count.
    private func model(weights: Int64, table: Int64 = 0, projector: Int64 = 0, padding: Int64 = 0,
                       format: ModelPackageFormat = .gguf) throws -> DiscoveredModel {
        var metadata = PreparedModelMetadata()
        metadata.kvPerToken = try XCTUnwrap(GGUFContextSizingPolicy.kvLayout(shape(weights: UInt64(weights)))).perToken
        metadata.ggufWeightTensorBytes = UInt64(weights + table + padding)
        metadata.diskBackedWeightBytes = UInt64(table)
        return DiscoveredModel(name: "Fixture", inspection: ModelPackageInspection(
            canonicalURL: URL(fileURLWithPath: "/tmp/gpu-fit-fixture"), format: format, architecture: "llama",
            kind: .llm, capabilities: ModelCapabilities(), weightLayout: nil, sizeBytes: weights + table + projector,
            incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true,
            preparedMetadata: metadata))
    }

    func testNoWindowBesideTheWeightsFailsWithTheGPUAndBothNumbers() throws {
        let weights: UInt64 = 27_000_000_000
        for (requested, overcommit) in [(Int?.some(4_096), true), (4_096, false), (nil, false), (65_536, true)] {
            XCTAssertThrowsError(try GGUFContextSizingPolicy.select(shape: shape(weights: weights),
                physicalMemoryBytes: 32 * gib, requestedTokens: requested, memoryPolicy: .balanced,
                allowMemoryOvercommit: overcommit, gpuWorkingSetBytes: limit)) { error in
                guard case GGUFRuntimeError.modelDoesNotFitGPU(let needed, let allowed) = error else {
                    return XCTFail("\(requested ?? 0): \(error)")
                }
                XCTAssertEqual(needed, weights + GGUFContextSizingPolicy.gpuComputeReserveBytes + 2_048 * 20_480)
                XCTAssertEqual(allowed, limit)
                XCTAssertEqual(error.localizedDescription, "This model does not fit this Mac's GPU memory: the weights and working buffers need about 26.68 GB, and this Mac allows 24.96 GB. A smaller context cannot help; choose a smaller model.")
            }
        }
        // Without a working-set reading system memory decides, with the old (now localized) advice.
        XCTAssertThrowsError(try GGUFContextSizingPolicy.select(shape: shape(weights: weights),
            physicalMemoryBytes: 28 * gib, requestedTokens: 4_096, memoryPolicy: .balanced)) { error in
            guard case GGUFRuntimeError.contextMemoryBudgetExceeded = error else { return XCTFail("\(error)") }
            XCTAssertTrue(error.localizedDescription.hasSuffix("Choose Automatic or a smaller GGUF context in Settings."))
        }
    }

    func testWindowHeldDownByTheGPUIsMarkedAndMatchesThePreloadFigure() throws {
        let weights: UInt64 = 24_700_000_000
        let reduced = try GGUFContextSizingPolicy.select(shape: shape(weights: weights), physicalMemoryBytes: 32 * gib,
            requestedTokens: 65_536, memoryPolicy: .balanced, allowMemoryOvercommit: true, gpuWorkingSetBytes: limit)
        XCTAssertEqual(reduced.selectedTokens, 22_528)
        XCTAssertTrue(reduced.limitedByGPU)
        let fit = try XCTUnwrap(ModelLoadMemory.gpuFit(model: model(weights: Int64(weights)), workingSet: limit))
        XCTAssertEqual(fit.largestWindow, reduced.selectedTokens, "the dialog names the window the runtime picks")
        // A window that fits as asked, and an automatic one, are not marked.
        XCTAssertFalse(try GGUFContextSizingPolicy.select(shape: shape(weights: weights), physicalMemoryBytes: 32 * gib,
            requestedTokens: 16_384, memoryPolicy: .balanced, allowMemoryOvercommit: true, gpuWorkingSetBytes: limit).limitedByGPU)
        XCTAssertFalse(try GGUFContextSizingPolicy.select(shape: shape(weights: 4 * gib), physicalMemoryBytes: 32 * gib,
            requestedTokens: nil, memoryPolicy: .balanced, gpuWorkingSetBytes: limit).limitedByGPU)
        // An automatic window that Metal alone held down is marked too; one
        // held down by system memory is not.
        let automatic = try GGUFContextSizingPolicy.select(shape: shape(weights: weights), physicalMemoryBytes: 64 * gib,
            requestedTokens: nil, memoryPolicy: .balanced, gpuWorkingSetBytes: limit)
        XCTAssertEqual(automatic.selectedTokens, 22_528)
        XCTAssertTrue(automatic.limitedByGPU)
        let bySystem = try GGUFContextSizingPolicy.select(shape: shape(weights: 28 * gib), physicalMemoryBytes: 32 * gib,
            requestedTokens: nil, memoryPolicy: .balanced, gpuWorkingSetBytes: 64 * gib)
        XCTAssertTrue(bySystem.wasAutomaticallyReduced)
        XCTAssertFalse(bySystem.limitedByGPU)

        let byGPU = LoadedModelContext(window: 18_432, requested: 65_536, limitedByGPU: true)
        XCTAssertEqual(byGPU.reductionCaption, "Reduced from 65,536: a larger window does not fit this Mac's GPU memory with this model.")
        XCTAssertEqual(LoadedModelContext(window: 18_432, requested: 65_536).reductionCaption,
                       "Loaded with 18,432 tokens: 65,536 did not fit this Mac's memory.")
        XCTAssertNil(LoadedModelContext(window: 65_536, requested: 65_536, limitedByGPU: true).reductionCaption)
    }

    func testDialogSaysTheGPUDecidesButKeepsLoadAnywayForTheRuntimeToJudge() throws {
        let large = try model(weights: 27_000_000_000)
        let fit = try XCTUnwrap(ModelLoadMemory.gpuFit(model: large, workingSet: limit))
        XCTAssertTrue(fit.fitsNoWindow)
        let request = ModelLoadMemory.Request(modelName: large.name,
            estimate: ModelLoadMemory.estimate(model: large, context: 8_192, speculativeDecoding: false),
            policy: .balanced, physical: 32 * gib, used: 8 * gib, gpu: fit)
        XCTAssertTrue(request.needsConfirmation)
        XCTAssertNil(request.smallerContext, "a smaller context cannot help")
        XCTAssertTrue(request.explanation.contains("By this estimate the model does not fit this Mac's GPU memory"), request.explanation)
        XCTAssertTrue(request.explanation.contains("Load anyway will most likely fail"))
        // The dialog and the runtime error show this Mac's limit as one number.
        XCTAssertTrue(request.explanation.contains("this Mac allows \(ModelLoadMemory.size(limit))"), request.explanation)
        XCTAssertTrue(GGUFRuntimeError.modelDoesNotFitGPU(neededBytes: fit.needed, limitBytes: limit).localizedDescription
            .contains("this Mac allows \(ModelLoadMemory.size(limit))"))
        XCTAssertFalse(request.explanation.contains("explicitly load anyway"))

        let fitting = try model(weights: 24_700_000_000)
        let held = ModelLoadMemory.Request(modelName: fitting.name,
            estimate: ModelLoadMemory.estimate(model: fitting, context: 65_536, speculativeDecoding: false),
            policy: .balanced, physical: 32 * gib, used: 4 * gib,
            gpu: ModelLoadMemory.gpuFit(model: fitting, workingSet: limit))
        XCTAssertTrue(held.needsConfirmation)
        XCTAssertTrue(held.explanation.contains("Load anyway loads a window of about 22,528 tokens: a larger one does not fit this Mac's GPU memory with this model."), held.explanation)
        XCTAssertNotNil(held.smallerContext)
        // MLX and unknown working sets get no GPU line.
        XCTAssertNil(ModelLoadMemory.gpuFit(model: try model(weights: 27_000_000_000, format: .mlxSafetensors), workingSet: limit))
        XCTAssertNil(ModelLoadMemory.gpuFit(model: large, workingSet: nil))
    }

    /// Three package shapes: a separate table shard, a projector and a draft
    /// head beside a model that loads with a smaller window; one that cannot
    /// fit; one that fits whole. Only the second is called too big.
    func testPreloadFigureCountsWhatTheRuntimeCountsForThreePackageShapes() throws {
        func label(_ model: DiscoveredModel) -> Bool {
            ModelLoadMemory.gpuFit(model: model, workingSet: limit)?.fitsNoWindow == true
        }
        func runtime(_ weights: UInt64, _ requested: Int) throws -> GGUFContextSizingResult {
            try GGUFContextSizingPolicy.select(shape: shape(weights: weights), physicalMemoryBytes: 32 * gib,
                requestedTokens: requested, memoryPolicy: .balanced, allowMemoryOvercommit: true, gpuWorkingSetBytes: limit)
        }
        // 1. Loads reduced. The package size with its projector would have
        //    passed the limit; header padding may cost one step of the estimate.
        let reduced = try model(weights: 24_700_000_000, table: 11_500_000_000, projector: 900_000_000, padding: 8_000_000)
        XCTAssertGreaterThan(UInt64(reduced.sizeBytes) - reduced.preparedMetadata.diskBackedWeightBytes
            + GGUFContextSizingPolicy.gpuComputeReserveBytes, limit, "the old figure called this model too big")
        XCTAssertFalse(label(reduced))
        let loaded = try runtime(24_700_000_000, 65_536)
        XCTAssertTrue(loaded.limitedByGPU)
        let predicted = try XCTUnwrap(ModelLoadMemory.gpuFit(model: reduced, workingSet: limit)?.largestWindow)
        XCTAssertLessThanOrEqual(predicted, loaded.selectedTokens)
        XCTAssertLessThanOrEqual(loaded.selectedTokens - predicted, GGUFContextSizingPolicy.minimumContextTokens)
        // 2. Cannot fit: labelled, and the runtime refuses with the GPU error.
        let tooBig = try model(weights: 27_000_000_000, table: 15_000_000_000, projector: 900_000_000, padding: 8_000_000)
        XCTAssertTrue(label(tooBig))
        XCTAssertThrowsError(try runtime(27_000_000_000, 65_536)) {
            guard case GGUFRuntimeError.modelDoesNotFitGPU = $0 else { return XCTFail("\($0)") }
        }
        // 3. Fits whole: no label and no predicted window in the dialog.
        let fits = try model(weights: 23_000_000_000, table: 10_000_000_000, projector: 600_000_000)
        XCTAssertFalse(label(fits))
        XCTAssertEqual(try runtime(23_000_000_000, 65_536).selectedTokens, 65_536)
        let request = ModelLoadMemory.Request(modelName: fits.name,
            estimate: ModelLoadMemory.estimate(model: fits, context: 65_536, speculativeDecoding: false),
            policy: .balanced, physical: 32 * gib, used: 4 * gib, gpu: ModelLoadMemory.gpuFit(model: fits, workingSet: limit))
        XCTAssertFalse(request.explanation.contains("GPU memory"), request.explanation)
        // A model just past the limit by less than the margin is not called too big.
        let border = ModelLoadMemory.gpuFit(model: try model(weights: Int64(limit - GGUFContextSizingPolicy.gpuComputeReserveBytes
            - 2_048 * 20_480) + 1_000_000), workingSet: limit)
        XCTAssertEqual(border?.largestWindow, nil)
        XCTAssertEqual(border?.fitsNoWindow, false)
        // Without the tensor figure from discovery there is no GPU claim at all.
        var unread = try model(weights: 27_000_000_000)
        unread.preparedMetadata.ggufWeightTensorBytes = nil
        XCTAssertNil(ModelLoadMemory.gpuFit(model: unread, workingSet: limit))
    }

    func testNewSentencesAreTranslatedForEverySupportedLanguage() throws {
        let keys = [
            "The requested %@-token GGUF context needs about %@ GB of KV memory, but the current safe budget is %@ GB. Choose Automatic or a smaller GGUF context in Settings.",
            "This model does not fit this Mac's GPU memory: the weights and working buffers need about %@ GB, and this Mac allows %@ GB. A smaller context cannot help; choose a smaller model.",
            "Reduced from %@: a larger window does not fit this Mac's GPU memory with this model.",
            "By this estimate the model does not fit this Mac's GPU memory: the weights and working buffers need about %@, and this Mac allows %@. A smaller context cannot help, and Load anyway will most likely fail.",
            "Load anyway loads a window of about %@ tokens: a larger one does not fit this Mac's GPU memory with this model.",
            "Too big for this Mac's GPU",
        ]
        for language in ["ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr", "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"] {
            let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj").flatMap(Bundle.init(url:)))
            for key in keys {
                let translated = bundle.localizedString(forKey: key, value: "MISSING_TRANSLATION", table: nil)
                XCTAssertNotEqual(translated, "MISSING_TRANSLATION", language + key)
                XCTAssertNotEqual(translated, key, language + key)
            }
        }
    }
}
