import Foundation
import CryptoKit
import MLXLMCommon
import XCTest
@testable import LLMini

/// Opt in through xcodebuild with TEST_RUNNER_LLMINI_BONSAI_NATIVE=1 and
/// TEST_RUNNER_LLMINI_BONSAI_NATIVE_PACKAGE=/absolute/model/package.
final class PhysicalBonsaiNativeTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    /// Run separately for each native hybrid package. One resident engine is
    /// used serially; a cold replay becomes the seed for the next continuation.
    @MainActor
    func testNativeHybridWarmContinuationsMatchColdTokensAcrossDivergenceAndStop() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_NATIVE_HYBRID_CACHE"] == "1" else {
            throw XCTSkip("Set TEST_RUNNER_LLMINI_NATIVE_HYBRID_CACHE=1 and TEST_RUNNER_LLMINI_NATIVE_HYBRID_CACHE_PACKAGE")
        }
        let path = try XCTUnwrap(environment["LLMINI_NATIVE_HYBRID_CACHE_PACKAGE"])
        try requireHybridProof(path.hasPrefix("/"), "The physical package path must be absolute")
        let package = URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath()
        let root = TestFixtureDirectory.root.appendingPathComponent("HybridCacheProof-\(UUID())")
        let engine = LLMEngine()
        let defaults = UserDefaults.standard
        let savedArguments = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer {
            defaults.setVolatileDomain(savedArguments, forName: UserDefaults.argumentDomain)
            try? FileManager.default.removeItem(at: root)
        }
        executionTimeAllowance = 1_800
        let tape = HybridNativeDecodeTape()
        var report = HybridNativeCacheReport(packagePath: package.path)
        var failure: Error?
        do {
            let inspection = try await engine._preflightPackageForTesting(at: package)
            let model = DiscoveredModel(inspection: inspection)
            let architecture = try XCTUnwrap(inspection.architecture)
            try requireHybridProof(["qwen3_5", "prism_hadamard_qwen35"].contains(architecture),
                "Select a native Qwen or Bonsai hybrid package")
            try requireHybridProof(inspection.format == .mlxSafetensors && model.externalEngine == nil,
                "The proof requires the native Swift MLX route")
            var arguments = savedArguments
            var contexts = defaults.dictionary(forKey: ModelLoadMemory.contextKey) ?? [:]
            contexts[model.id] = 8_192
            arguments[ModelLoadMemory.contextKey] = contexts
            arguments[ModelMemoryPolicy.key] = ModelMemoryPolicy.balanced.rawValue
            defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
            try requireHybridProof(ModelMemoryPolicy.current() == .balanced
                && ModelLoadMemory.selectedContext(model: model) == 8_192,
                "Volatile context and memory policy were not effective")
            let loaded = await engine.load(model, from: package)
            _ = try XCTUnwrap(loaded ? engine.loadedModel : nil, engine.errorMessage ?? "Native load failed")
            try requireHybridProof(engine.effectiveContextTokens == 8_192 && ModelMemoryPolicy.current() == .balanced,
                "The loaded model must use the selected 8192-token context and balanced policy")
            try requireHybridProof(!engine.isExternalMLXLoaded && !engine.isGGUFLoaded,
                "An external route cannot certify the native cache")
            report.architecture = inspection.architecture
            report.packageFingerprint = engine.loadedModelContinuityFingerprint
            report.effectiveContextTokens = engine.effectiveContextTokens
            report.memoryPolicy = ModelMemoryPolicy.current().rawValue
            let observation = try await engine._installTokenizerObserverForTesting { tape.observe($0) }
            report.toolFormat = observation.format
            report.stopStrings = observation.stopStrings

            var prompt = "The code word is AMBER-FALCON-42. Keep this entire inventory in our conversation.\n"
            for index in 1...75 {
                prompt += "Entry \(index): crate \(index * 7 % 997) moved from dock \(index % 13) to shelf \(index % 29), checked by team \(index % 5).\n"
            }
            prompt += "Copy the code word only."
            var history: [Chat.Message] = [.user(prompt)]
            let first = try await hybridPass(engine, tape: tape, label: "initial-cold", messages: history)
            report.passes.append(first)
            try requireHybridProof(first.reusedPrefixTokens == 0, "The first pass must be cold")
            history.append(.assistant(first.text))
            for turn in 1...3 {
                history.append(.user("Follow-up \(turn): copy the code word from the first message only."))
                let warm = try await hybridPass(engine, tape: tape, label: "warm-\(turn)", messages: history)
                report.passes.append(warm)
                try requireHybridProof(warm.reusedPrefixTokens > 0 && warm.invalidationReason == nil,
                    "Every ordinary continuation must actually reuse a prefix")
                engine.invalidateAllSessions()
                let cold = try await hybridPass(engine, tape: tape, label: "cold-\(turn)", messages: history)
                report.passes.append(cold)
                let comparison = HybridNativeComparison(warm: warm, cold: cold)
                report.comparisons.append(comparison)
                try requireHybridProof(comparison.matches, "Warm/cold output token IDs or text differ at continuation \(turn)")
                history.append(.assistant(warm.text))
            }

            // Change content near the start, well before the retained hybrid
            // checkpoint. A recurrent cache cannot rewind to this common prefix.
            history[0].content = prompt.replacingOccurrences(of: "AMBER-FALCON-42", with: "COBALT-OTTER-73")
            history.append(.user("Copy the code word from the updated first message only."))
            let divergent = try await hybridPass(engine, tape: tape, label: "early-divergence", messages: history)
            report.passes.append(divergent)
            try requireHybridProof(divergent.reusedPrefixTokens == 0
                && divergent.invalidationReason?.hasPrefix(QwenStructuredContinuationPolicy.unrewindableDivergenceReason) == true,
                "Early transcript divergence must select a complete cold prefill")
            engine.invalidateAllSessions()
            let divergentCold = try await hybridPass(engine, tape: tape, label: "early-divergence-cold", messages: history)
            report.passes.append(divergentCold)
            let divergenceComparison = HybridNativeComparison(warm: divergent, cold: divergentCold)
            report.comparisons.append(divergenceComparison)
            try requireHybridProof(divergenceComparison.matches, "Early-divergence output differs from cold")

            history.append(.assistant(divergent.text))
            history.append(.user("Explain why careful inventory records help a shipping team. Write at least 100 words."))
            tape.beginPass()
            let stoppedStream = try await engine.fullHistoryAgentPassStream(
                system: Self.hybridProofSystem, messages: history, tools: [],
                parameters: GenerateParameters(maxTokens: 32, temperature: 0),
                thinkingEnabled: false, reasoningStrength: .none)
            let stoppedMetrics = try XCTUnwrap(engine.lastQwenPassMetrics)
            let stoppedSession = try XCTUnwrap(engine.liveAgentContinuationSessionID)
            var firstChunk = ""
            for try await event in stoppedStream {
                if case .chunk(let chunk) = event, !chunk.isEmpty { firstChunk = chunk; break }
            }
            await engine.finishAgentPass(cancel: true)
            let joined = engine.phase == .ready && engine.isModelLoaded
            let retainedSession = engine.liveAgentContinuationSessionID
            report.stop = .init(firstChunk: firstChunk, sessionBeforeStop: stoppedSession,
                sessionAfterJoin: retainedSession, joined: joined,
                logicalPromptTokens: stoppedMetrics.logicalPromptTokens,
                reusedPrefixTokens: stoppedMetrics.reusedPrefixTokens,
                newlyEvaluatedTokens: stoppedMetrics.newlyEvaluatedTokens,
                tokenizerObservation: tape.snapshot())
            try requireHybridProof(!firstChunk.isEmpty && joined && retainedSession == stoppedSession,
                "Stop must join the producer and retain the safe prompt checkpoint")
            // Do not invalidate here: this is the production Stop/reuse path.
            let afterStop = try await hybridPass(engine, tape: tape, label: "after-stop-reuse", messages: history)
            report.passes.append(afterStop)
            try requireHybridProof(afterStop.reusedPrefixTokens > 0 && afterStop.sessionID == stoppedSession,
                "Generation after Stop must reuse the retained prompt checkpoint")
            engine.invalidateAllSessions()
            let afterStopCold = try await hybridPass(engine, tape: tape, label: "after-stop-cold", messages: history)
            report.passes.append(afterStopCold)
            let stopComparison = HybridNativeComparison(warm: afterStop, cold: afterStopCold)
            report.comparisons.append(stopComparison)
            try requireHybridProof(stopComparison.matches, "Output after joined Stop differs from cold")
            report.completed = true
        } catch { failure = error; report.failure = String(describing: error) }
        await engine.finishAgentPass(cancel: true)
        await engine.unload()
        report.lifecycleFullyReleased = engine.isModelLifecycleFullyReleased
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let attachment = XCTAttachment(data: try encoder.encode(report), uniformTypeIdentifier: "public.json")
        attachment.name = "Native hybrid exact token cache proof"
        attachment.lifetime = .keepAlways
        add(attachment)
        XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        if let failure { throw failure }
    }

    private static let hybridProofSystem = "You are a careful assistant. Follow the user's instructions."

    @MainActor
    private func hybridPass(_ engine: LLMEngine, tape: HybridNativeDecodeTape,
                            label: String, messages: [Chat.Message]) async throws -> HybridNativePass {
        tape.beginPass()
        let started = ContinuousClock.now
        let stream = try await engine.fullHistoryAgentPassStream(
            system: Self.hybridProofSystem, messages: messages, tools: [],
            parameters: GenerateParameters(maxTokens: 32, temperature: 0),
            thinkingEnabled: false, reasoningStrength: .none)
        var answer = ""
        var completion: GenerateCompletionInfo?
        for try await event in stream {
            switch event {
            case .chunk(let chunk): answer += chunk
            case .info(let info): completion = info
            case .toolCall: throw HybridNativeProofFailure("No tools were supplied")
            }
        }
        await engine.finishAgentPass(cancel: false)
        let info = try XCTUnwrap(completion, "A complete pass needs token accounting")
        let metrics = try XCTUnwrap(engine.lastQwenPassMetrics)
        let snapshot = tape.snapshot()
        let outputIDs = try HybridNativeDecodeTape.outputTokenIDs(snapshot, expectedCount: info.generationTokenCount)
        try requireHybridProof(metrics.logicalPromptTokens > 1_024 && metrics.logicalPromptTokens < 8_192,
            "Every pass must prepare a complete transcript longer than one prefill window")
        try requireHybridProof(metrics.logicalPromptTokens == metrics.reusedPrefixTokens + metrics.newlyEvaluatedTokens,
            "Reused and evaluated token accounting must cover the complete prompt")
        try requireHybridProof(info.generationTokenCount > 0 && info.generationTokenCount <= 32
            && !answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            "The physical pass must generate bounded nonempty output")
        if case .cancelled = info.stopReason { throw HybridNativeProofFailure("A parity pass was cancelled") }
        print("NATIVE-HYBRID-CACHE \(label) \(metrics.line) outputIDs=\(outputIDs)")
        return .init(label: label, text: answer, outputTokenIDs: outputIDs,
            sessionID: metrics.sessionID, logicalPromptTokens: metrics.logicalPromptTokens,
            reusedPrefixTokens: metrics.reusedPrefixTokens, newlyEvaluatedTokens: metrics.newlyEvaluatedTokens,
            invalidationReason: metrics.invalidationReason, generatedTokens: info.generationTokenCount,
            stopReason: String(describing: info.stopReason), prefillSeconds: metrics.prefillSeconds,
            decodeSeconds: metrics.decodeSeconds,
            wallSeconds: AgentGenerationWatchdogPolicy.seconds(started.duration(to: .now)),
            tokenizerObservation: snapshot)
    }

    private func requireHybridProof(_ condition: Bool, _ message: String) throws {
        guard condition else { throw HybridNativeProofFailure(message) }
    }

    @MainActor
    func testNativeBonsaiWarmContinuationMatchesColdAndSurvivesStop() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_BONSAI_NATIVE"] == "1" else {
            throw XCTSkip("Set TEST_RUNNER_LLMINI_BONSAI_NATIVE=1 and TEST_RUNNER_LLMINI_BONSAI_NATIVE_PACKAGE")
        }
        let package = URL(fileURLWithPath: try XCTUnwrap(environment["LLMINI_BONSAI_NATIVE_PACKAGE"]))
        let root = TestFixtureDirectory.root.appendingPathComponent("BonsaiContinuity-\(UUID())")
        let engine = LLMEngine()
        defer { try? FileManager.default.removeItem(at: root) }
        executionTimeAllowance = 600
        var failure: Error?
        do {
            let inspection = try await engine._preflightPackageForTesting(at: package)
            let loaded = await engine.load(DiscoveredModel(inspection: inspection), from: package)
            XCTAssertTrue(loaded, engine.errorMessage ?? "Native load failed")
            _ = try XCTUnwrap(loaded ? engine.loadedModel : nil, engine.errorMessage ?? "Native load failed")
            var prompt = "Remember the code word AMBER-FALCON-42. Here is an inventory.\n"
            for index in 1...130 {
                prompt += "Entry \(index): crate \(index * 7 % 997) moved from dock \(index % 13) to shelf \(index % 29), checked by team \(index % 5).\n"
            }
            prompt += "What is the code word? Reply with the code word only."
            let first = try await text(engine, messages: [.user(prompt)])
            XCTAssertTrue(first.contains("AMBER-FALCON-42"), first)
            XCTAssertGreaterThan(try XCTUnwrap(engine.lastQwenPassMetrics).logicalPromptTokens, 2_048)
            let history: [Chat.Message] = [.user(prompt), .assistant(first),
                .user("Repeat the code word from my first message. Reply with that code word only.")]
            let warm = try await text(engine, messages: history)
            XCTAssertGreaterThan(try XCTUnwrap(engine.lastQwenPassMetrics).reusedPrefixTokens, 0,
                "The recurrent cache must restore the prompt checkpoint")
            engine.invalidateAllSessions()
            let cold = try await text(engine, messages: history)
            XCTAssertEqual(warm, cold, "Warm continuation must preserve the greedy answer")
            XCTAssertTrue(cold.contains("AMBER-FALCON-42"), cold)
            print("BONSAI-NATIVE-CONTINUITY warm=\(warm) cold=\(cold)")

            engine.invalidateAllSessions()
            let stream = try await engine.fullHistoryAgentPassStream(
                system: "You are a helpful assistant.", messages: [.user("Write a long essay about astronomy.")],
                tools: [], parameters: GenerateParameters(maxTokens: 512, temperature: 0),
                thinkingEnabled: false, reasoningStrength: .none)
            for try await event in stream {
                if case .chunk(let chunk) = event, !chunk.isEmpty { break }
            }
            await engine.finishAgentPass(cancel: true)
            engine.invalidateAllSessions()
            let afterStop = try await text(engine, messages: [.user("Reply with exactly: READY")])
            XCTAssertTrue(afterStop.contains("READY"), afterStop)
            XCTAssertTrue(engine.isModelLoaded)
            XCTAssertFalse(engine.isExternalMLXLoaded)
            print("BONSAI-NATIVE-AFTER-STOP \(afterStop)")
        } catch { failure = error }
        await engine.finishAgentPass(cancel: true)
        await engine.unload()
        XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        if let failure { throw failure }
    }

    @MainActor
    private func text(_ engine: LLMEngine, messages: [Chat.Message]) async throws -> String {
        let stream = try await engine.fullHistoryAgentPassStream(
            system: "You are a careful assistant. Follow the user's instructions.",
            messages: messages, tools: [], parameters: GenerateParameters(maxTokens: 48, temperature: 0),
            thinkingEnabled: false, reasoningStrength: .none)
        var answer = ""
        for try await event in stream {
            switch event {
            case .chunk(let chunk): answer += chunk
            case .info(let info):
                print("BONSAI-NATIVE-PASS prompt=\(info.promptTokenCount) generated=\(info.generationTokenCount) speed=\(info.tokensPerSecond)")
            case .toolCall: XCTFail("No tools were provided")
            }
        }
        await engine.finishAgentPass(cancel: false)
        return answer
    }

    @MainActor
    func testNativeBonsaiGeneratesGreedyText() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_BONSAI_NATIVE"] == "1" else {
            throw XCTSkip("Set TEST_RUNNER_LLMINI_BONSAI_NATIVE=1 and TEST_RUNNER_LLMINI_BONSAI_NATIVE_PACKAGE")
        }
        let path = try XCTUnwrap(environment["LLMINI_BONSAI_NATIVE_PACKAGE"])
        guard path.hasPrefix("/") else {
            XCTFail("The physical model package must have an absolute path")
            return
        }
        executionTimeAllowance = 300
        let package = URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath()
        let root = TestFixtureDirectory.root.appendingPathComponent("BonsaiNative-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()

        var failure: Error?
        do {
            let inspection = try await engine._preflightPackageForTesting(at: package)
            XCTAssertEqual(inspection.architecture, "prism_hadamard_qwen35")
            XCTAssertEqual(inspection.kind, .llm)
            XCTAssertEqual(inspection.format, .mlxSafetensors)
            XCTAssertTrue(inspection.isLoadable, inspection.incompatibilityDescription)
            let model = DiscoveredModel(inspection: inspection)
            XCTAssertNil(model.externalEngine)
            let loaded = await engine.load(model, from: package)
            _ = try XCTUnwrap(loaded ? engine.loadedModel : nil, engine.errorMessage ?? "Native model load failed")
            XCTAssertFalse(engine.isExternalMLXLoaded)
            XCTAssertFalse(engine.isGGUFLoaded)
            XCTAssertNotNil(engine.loadedModelContinuityFingerprint)

            let stream = try await engine.fullHistoryAgentPassStream(
                system: "You are a helpful assistant. Answer in English.",
                messages: [.user("Explain in at least 100 words why the sky appears blue during daylight.")],
                tools: [],
                parameters: GenerateParameters(maxTokens: 32, temperature: 0),
                thinkingEnabled: false,
                reasoningStrength: .none)
            var text = ""
            var completion: GenerateCompletionInfo?
            for try await generation in stream {
                switch generation {
                case .chunk(let chunk):
                    text += chunk
                case .info(let info):
                    completion = info
                case .toolCall:
                    XCTFail("A text-only prompt must not emit a tool call")
                }
            }
            await engine.finishAgentPass(cancel: false)
            let info = try XCTUnwrap(completion, "Generation must finish with token accounting")
            print("BONSAI-NATIVE-OUTPUT \(info.generationTokenCount) tokens, \(info.tokensPerSecond) tok/s, prompt \(info.promptTokenCount) at \(info.promptTokensPerSecond) tok/s: \(text)")
            XCTAssertGreaterThan(info.generationTokenCount, 0)
            XCTAssertLessThanOrEqual(info.generationTokenCount, 32)
            switch info.stopReason {
            case .stop, .length: break
            case .cancelled: XCTFail("The greedy sample was cancelled")
            }
            XCTAssertFalse(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            XCTAssertFalse(text.contains("\u{FFFD}"), "Decoded output contains replacement characters")
            let words = text.lowercased().split { !$0.isLetter }.map(String.init)
            XCTAssertGreaterThanOrEqual(words.count, 8, "Expected English prose, received: \(text)")
            XCTAssertGreaterThanOrEqual(Set(words).count, 6, "Output has collapsed to repeated words: \(text)")
            for width in 1...4 where words.count >= width * 3 {
                for start in 0...(words.count - width * 3) {
                    let first = words[start..<(start + width)]
                    let second = words[(start + width)..<(start + width * 2)]
                    let third = words[(start + width * 2)..<(start + width * 3)]
                    XCTAssertFalse(first.elementsEqual(second) && first.elementsEqual(third),
                        "Output repeats the same phrase three times: \(text)")
                }
            }
            print("LLMINI_BONSAI_NATIVE tokens=\(info.generationTokenCount) text=\(text)")
        } catch {
            failure = error
        }
        await engine.finishAgentPass(cancel: true)
        await engine.unload()
        XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        if let failure { throw failure }
    }
}

private struct HybridNativeProofFailure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

/// The existing passive output-tokenizer observer exposes cumulative token
/// vectors. Validate the pinned detokenizer's transitions rather than encoding
/// displayed text, which could choose a different token sequence.
private final class HybridNativeDecodeTape: @unchecked Sendable {
    private let lock = NSLock()
    private var recorder = MLXRawXMLRecorder()

    func beginPass() {
        lock.lock(); defer { lock.unlock() }
        recorder = MLXRawXMLRecorder()
    }
    func observe(_ event: MLXTokenizerObservation) {
        lock.lock(); defer { lock.unlock() }
        recorder.observe(event)
    }
    func snapshot() -> MLXRawXMLRecorder.Snapshot {
        lock.lock(); defer { lock.unlock() }
        return recorder.snapshot()
    }

    static func outputTokenIDs(_ snapshot: MLXRawXMLRecorder.Snapshot, expectedCount: Int) throws -> [Int] {
        guard snapshot.incompleteReason == nil,
              snapshot.observations.enumerated().allSatisfy({ $0.offset == $0.element.ordinal }) else {
            throw HybridNativeProofFailure("The tokenizer observation tape is incomplete")
        }
        let boundaries = snapshot.observations.indices.filter { snapshot.observations[$0].kind == .eosTokenRead }
        guard boundaries.count == 1, let boundary = boundaries.first else {
            throw HybridNativeProofFailure("Expected one pinned generation/EOS boundary")
        }
        var segmentTokens: [Int] = []
        var segment = ""
        var newlineBaseline: Int?
        var generated: [Int] = []
        for observation in snapshot.observations.dropFirst(boundary + 1) {
            guard observation.kind == .decoded, !observation.skipSpecialTokens,
                  let decoded = String(data: observation.decodedUTF8, encoding: .utf8) else {
                throw HybridNativeProofFailure("Unexpected output decode observation")
            }
            if let baseline = newlineBaseline {
                guard observation.tokenIDs == [baseline] else {
                    throw HybridNativeProofFailure("Invalid newline baseline redraw")
                }
                segmentTokens = [baseline]
                segment = decoded
                newlineBaseline = nil
                continue
            }
            guard observation.tokenIDs.count == segmentTokens.count + 1,
                  observation.tokenIDs.dropLast().elementsEqual(segmentTokens),
                  decoded.hasPrefix(segment), decoded.count >= segment.count,
                  let token = observation.tokenIDs.last else {
                throw HybridNativeProofFailure("Invalid cumulative output-token transition")
            }
            generated.append(token)
            segmentTokens = observation.tokenIDs
            let delta = String(decoded.suffix(decoded.count - segment.count))
            // Incomplete UTF-8 leaves the actual String baseline unchanged.
            if delta.last == "\u{FFFD}" { continue }
            if delta.hasSuffix("\n") { newlineBaseline = token }
            else { segment = decoded }
        }
        guard newlineBaseline == nil, generated.count == expectedCount else {
            throw HybridNativeProofFailure("Output token evidence does not cover all \(expectedCount) generated tokens")
        }
        return generated
    }
}

private struct HybridNativePass: Encodable {
    let label: String
    let text: String
    let outputTokenIDs: [Int]
    let sessionID: UUID
    let logicalPromptTokens: Int
    let reusedPrefixTokens: Int
    let newlyEvaluatedTokens: Int
    let invalidationReason: String?
    let generatedTokens: Int
    let stopReason: String
    let prefillSeconds: Double?
    let decodeSeconds: Double?
    let wallSeconds: Double
    let tokenizerObservation: MLXRawXMLRecorder.Snapshot
}

private struct HybridNativeComparison: Encodable {
    let comparedLabel: String
    let coldLabel: String
    let outputTokenIDsMatch: Bool
    let textMatches: Bool
    let stopReasonMatches: Bool
    let referenceWasCold: Bool
    var matches: Bool { outputTokenIDsMatch && textMatches && stopReasonMatches && referenceWasCold }

    init(warm: HybridNativePass, cold: HybridNativePass) {
        comparedLabel = warm.label
        coldLabel = cold.label
        outputTokenIDsMatch = warm.outputTokenIDs == cold.outputTokenIDs
        textMatches = warm.text == cold.text
        stopReasonMatches = warm.stopReason == cold.stopReason
        referenceWasCold = cold.reusedPrefixTokens == 0
    }
}

private struct HybridNativeStop: Encodable {
    let firstChunk: String
    let sessionBeforeStop: UUID
    let sessionAfterJoin: UUID?
    let joined: Bool
    let logicalPromptTokens: Int
    let reusedPrefixTokens: Int
    let newlyEvaluatedTokens: Int
    // A cancelled pass has no promised complete token tape. Retain the bounded
    // observations; the following completed replay supplies exact-ID proof.
    let tokenizerObservation: MLXRawXMLRecorder.Snapshot
}

private struct HybridNativeCacheReport: Encodable {
    let evidenceKind = "native-hybrid-cache-exact-emitted-token-parity-not-GUI-acceptance"
    let outputTokenLimit = 32
    let temperature = 0
    let requestedContextTokens = 8_192
    let packagePath: String
    var architecture: String?
    var packageFingerprint: String?
    var effectiveContextTokens: Int?
    var memoryPolicy: String?
    var toolFormat: String?
    var stopStrings: [String] = []
    var passes: [HybridNativePass] = []
    var comparisons: [HybridNativeComparison] = []
    var stop: HybridNativeStop?
    var completed = false
    var lifecycleFullyReleased = false
    var failure: String?
}


