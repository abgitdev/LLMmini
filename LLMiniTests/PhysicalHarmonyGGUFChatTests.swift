import Foundation
import SwiftData
import XCTest
@testable import LLMini

/// Opt-in, through the product's Chat path on a real Harmony GGUF (gpt-oss)
/// copied to the internal disk: two user turns, no tools, thinking on. The
/// thought and the answer are split in the stored text, each turn ends at
/// `<|return|>`, the second turn reuses the first turn's cache, and no Harmony
/// markup reaches the stored messages.
/// `TEST_RUNNER_LLMINI_HARMONY_CHAT_PACKAGE=<package directory>`,
/// `TEST_RUNNER_LLMINI_HARMONY_CHAT_OUTPUT=<directory>`, optional
/// `TEST_RUNNER_LLMINI_HARMONY_CHAT_READY=<file>` (wait for the copy).
final class PhysicalHarmonyGGUFChatTests: XCTestCase {
    @MainActor
    func testTwoChatTurnsSplitThoughtAndAnswerAndReuseTheCache() async throws {
        let environment = ProcessInfo.processInfo.environment
        let package = try PhysicalTestPaths.required("LLMINI_HARMONY_CHAT_PACKAGE", environment: environment)
        let output = try PhysicalTestPaths.required("LLMINI_HARMONY_CHAT_OUTPUT", environment: environment)
        for url in [package, output] where url.path.hasPrefix("/Volumes/") || url.path.contains("/Desktop/") {
            throw XCTSkip("\(url.path) must be on the internal disk outside Desktop (no privacy prompt)")
        }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        executionTimeAllowance = 1_200
        // The operator may copy the package only once the machine is free;
        // `LLMINI_HARMONY_CHAT_READY` names the file that says the copy is done.
        if let ready = environment["LLMINI_HARMONY_CHAT_READY"], ready.hasPrefix("/") {
            let deadline = Date().addingTimeInterval(300)
            while !FileManager.default.fileExists(atPath: ready), Date() < deadline {
                try await Task.sleep(for: .seconds(1))
            }
            guard FileManager.default.fileExists(atPath: ready) else { return XCTFail("the package copy did not finish") }
        }
        var log: [String] = []
        func note(_ line: String) {
            log.append(line); print("HARMONY CHAT " + line)
            try? Data(log.joined(separator: "\n").utf8).write(to: output.appendingPathComponent("log.txt"))
        }

        let gguf = try XCTUnwrap(FileManager.default.contentsOfDirectory(at: package, includingPropertiesForKeys: nil)
            .first { $0.pathExtension == "gguf" && !$0.lastPathComponent.hasPrefix("mmproj") })
        let vocab = try XCTUnwrap(GGUFVocabularyOnlyModelForTesting(path: gguf.path))
        let returnToken = Int(try XCTUnwrap(vocab.tokens("<|return|>").first))

        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let persistence = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(persistence)
        let owner = ChatPersistenceCoordinator(contexts: [context])
        runtime.chatAccess = owner
        let controller = ChatController(persistence: owner)
        defer { withExtendedLifetime(persistence) {} }

        let model = DiscoveredModel(inspection: try await engine._preflightPackageForTesting(at: package))
        try await runtime.load(model, memoryConfirmation: { _ in .loadAnyway })
        XCTAssertTrue(engine.isModelLoaded, engine.errorMessage ?? "load failed")
        XCTAssertTrue(engine.usesNativeHarmonyTools, "the runtime does not read this package as Harmony")
        note("loaded context=\(engine.effectiveContextTokens ?? -1) harmony=\(engine.usesNativeHarmonyTools)")

        let thread = ChatDefaults.makeThread()
        thread.title = "Harmony chat check"
        thread.agentMode = false
        thread.councilEnabled = false
        thread.reasoningStrength = .low
        context.insert(thread)
        try context.save()

        let measurements = HarmonyTurnMeasurements()
        let prompts = ["In one sentence: what is a hash map?", "And in one sentence: when is a list faster?"]
        var cacheRows: [(prompt: Int?, reused: Int?, evaluated: Int?)] = []
        for (index, prompt) in prompts.enumerated() {
            measurements.reset()
            let sent = GGUFCompletionObserverForTesting.$completed.withValue({ measurements.record($0) }) {
                GGUFTokenObserverForTesting.$sampled.withValue({ measurements.append($0) }) {
                    controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime)
                }
            }
            XCTAssertTrue(sent)
            let deadline = Date().addingTimeInterval(480)
            while controller.isActive(thread: thread), Date() < deadline { try await Task.sleep(for: .milliseconds(200)) }
            if controller.isActive(thread: thread) { await controller.stopAndWait(using: runtime); XCTFail("turn \(index + 1) timed out") }
            let (ids, completion) = measurements.snapshot()
            cacheRows.append((completion?.promptTokenCount, completion?.cachedPromptTokens, completion?.evaluatedPromptTokens))
            note("turn \(index + 1): sampled=\(ids.count) last=\(ids.last.map(String.init) ?? "-") return=\(returnToken)"
                + " prompt=\(completion?.promptTokenCount ?? -1) reused=\(completion?.cachedPromptTokens ?? -1)"
                + " evaluated=\(completion?.evaluatedPromptTokens ?? -1) prefill_s=\(completion?.prefillSeconds ?? -1)")
            XCTAssertEqual(ids.last, returnToken, "turn \(index + 1) did not end at <|return|>")
        }

        await engine.generationFinished()
        try await runtime.unload()
        let assistant = thread.messages.filter { $0.role == "assistant" }.sorted { $0.timestamp < $1.timestamp }
        var transcript = ""
        for message in thread.messages.sorted(by: { $0.timestamp < $1.timestamp }) {
            transcript += "### \(message.role)\n\(message.content)\n\n"
        }
        try Data(transcript.utf8).write(to: output.appendingPathComponent("transcript.md"))
        XCTAssertEqual(assistant.count, 2)
        for (index, message) in assistant.enumerated() {
            let parsed = ThinkingParser.parse(message.content)
            note("message \(index + 1): thought=\(parsed.thinking?.count ?? 0) answer=\(parsed.answer.prefix(120))")
            XCTAssertFalse((parsed.thinking ?? "").trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, "no thought")
            XCTAssertFalse(parsed.answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, "no answer")
            for markup in ["<|channel|>", "<|message|>", "<|start|>", "<|end|>", "<|return|>", "<|constrain|>",
                           "<|call|>", "assistant<|", "analysis<|", "final<|"] {
                XCTAssertFalse(message.content.contains(markup), "\(markup) in message \(index + 1)")
            }
        }
        if cacheRows.count == 2, let reused = cacheRows[1].reused, let first = cacheRows[0].prompt {
            XCTAssertGreaterThan(reused, 0, "the second turn did not reuse the first turn's prompt")
            XCTAssertGreaterThanOrEqual(reused, first - 64, "the second turn did not reuse the first turn's prompt")
            for row in cacheRows {
                if let prompt = row.prompt, let cached = row.reused, let evaluated = row.evaluated {
                    XCTAssertEqual(cached + evaluated, prompt)
                } else { XCTFail("incomplete GGUF prompt cost: \(row)") }
            }
        } else {
            XCTFail("no cache measurement: \(cacheRows)")
        }
    }
}

private final class HarmonyTurnMeasurements: @unchecked Sendable {
    private let lock = NSLock()
    private var ids: [Int] = []
    private var completion: GGUFGenerationInfo?

    func append(_ id: Int) { lock.withLock { ids.append(id) } }
    func record(_ info: GGUFGenerationInfo) { lock.withLock { completion = info } }
    func reset() {
        lock.withLock {
            ids = []
            completion = nil
        }
    }
    func snapshot() -> ([Int], GGUFGenerationInfo?) { lock.withLock { (ids, completion) } }
}

#if DEBUG
/// Runs ordinary Chat with the real GGUF template, including transcript replay.
final class PhysicalHybridGGUFChatTests: XCTestCase {
    private struct Turn: Codable {
        let thinking: Bool
        let kind: String
        let prompt: [Int32]
        let reply: String
        let cached: Int
        let evaluated: Int
        let prefillSeconds: Double
        let previousPromptCount: Int
        let previousEvaluated: Int
        let common: Int
        let firstDifference: Int?
        let checkpoint: Int?
    }

    @MainActor
    func testChatRepliesAndReplaysMatchColdPrompts() async throws {
        let env = ProcessInfo.processInfo.environment
        let package = try PhysicalTestPaths.required("LLMINI_HYBRID_CHAT_PACKAGE", environment: env).resolvingSymlinksInPath()
        let output = try PhysicalTestPaths.required("LLMINI_HYBRID_CHAT_OUTPUT", environment: env).resolvingSymlinksInPath()
        for url in [package, output] where url.path.hasPrefix("/Volumes/") || url.path.contains("/Desktop/") {
            throw XCTSkip("The package and evidence directory must be on the internal disk outside Desktop")
        }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        executionTimeAllowance = 1_200
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let persistence = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(persistence)
        let access = ChatPersistenceCoordinator(contexts: [context])
        runtime.chatAccess = access
        let controller = ChatController(persistence: access)
        addTeardownBlock { @MainActor in
            await controller.stopAndWait(using: runtime)
            try await runtime.unload()
        }
        defer { withExtendedLifetime(persistence) {} }
        let defaults = UserDefaults.standard
        let saved = defaults.volatileDomain(forName: UserDefaults.argumentDomain)
        defer { defaults.setVolatileDomain(saved, forName: UserDefaults.argumentDomain) }
        let model = DiscoveredModel(inspection: try await engine._preflightPackageForTesting(at: package))
        var arguments = saved
        arguments[ReasoningBudgetPolicy.limitKey] = 160
        arguments[ModelLoadMemory.contextKey] = [model.id: 8_192]
        defaults.setVolatileDomain(arguments, forName: UserDefaults.argumentDomain)
        try await runtime.load(model, memoryConfirmation: { _ in .loadAnyway })
        XCTAssertTrue(engine.isGGUFLoaded)
        let records = (1...210).map { "Entry \($0) has label PAPER and is filed in the green cabinet." }
            .joined(separator: "\n")
        let prompts = [
            "Here is a reference sheet. Reply with READY.\n" + records,
            "What label does entry 12 have? Reply with the label alone.",
            "A box contains 17 green and 11 blue cards. Three are drawn without replacement. "
                + "What is the probability of drawing exactly two green cards? Work it out privately, then give only the reduced fraction.",
            "What label does entry 210 have? Reply with the label alone."
        ]
        let artifact = output.appendingPathComponent("turns.json")
        let encoder = JSONEncoder()
        var turns: [Turn] = []
        let measurements = HybridChatTurnMeasurements()
        for thinking in [true, false] {
            let thread = ChatThread(systemPrompt: "Answer briefly using the reference sheet.")
            thread.thinkingEnabled = thinking
            thread.reasoningStrength = thinking ? .low : .none
            thread.agentMode = false
            thread.councilEnabled = false
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            thread.automaticCompactionEnabled = false
            thread.samplingStyleChoiceStorage = "custom"
            thread.temperature = 0
            thread.topP = 1
            thread.topK = 1
            thread.maxTokens = 384
            context.insert(thread)
            try context.save()

            var previousPrompt: [Int32] = []
            var previousGenerated: [Int32] = []
            func run(_ kind: String, _ submit: () -> Bool) async throws {
                measurements.reset()
                let sent = GGUFTokenObserverForTesting.$evaluated.withValue({ measurements.record($0, $1) }) {
                    GGUFCompletionObserverForTesting.$completed.withValue({ measurements.complete($0) }) {
                        submit()
                    }
                }
                guard sent else { throw XCTUnwrapFailure("Chat rejected \(kind)") }
                let deadline = ContinuousClock.now.advanced(by: .seconds(120))
                while controller.isActive(thread: thread), ContinuousClock.now < deadline {
                    try await Task.sleep(for: .milliseconds(100))
                }
                if controller.isActive(thread: thread) {
                    await controller.stopAndWait(using: runtime)
                    throw XCTUnwrapFailure("Chat timed out during \(kind)")
                }
                let receipt = measurements.snapshot()
                let info = try XCTUnwrap(receipt.info, "Missing completion for \(kind)")
                let prompt = try XCTUnwrap(receipt.prompt)
                let generated = try XCTUnwrap(receipt.generated)
                let reply = try XCTUnwrap(thread.sortedMessages.last(where: { $0.role == "assistant" })?.content)
                XCTAssertFalse(ThinkingParser.parse(reply).answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                let previous = previousPrompt + previousGenerated
                let common = GGUFPrefixTrace.commonPrefixLength(previous, prompt)
                let cached = try XCTUnwrap(info.cachedPromptTokens)
                let evaluated = try XCTUnwrap(info.evaluatedPromptTokens)
                XCTAssertEqual(info.promptTokenCount, prompt.count)
                XCTAssertEqual(cached + evaluated, prompt.count)
                let row = Turn(thinking: thinking, kind: kind, prompt: prompt, reply: reply, cached: cached,
                    evaluated: evaluated, prefillSeconds: try XCTUnwrap(info.prefillSeconds),
                    previousPromptCount: previousPrompt.count, previousEvaluated: previous.count, common: common,
                    firstDifference: common < min(previous.count, prompt.count) ? common : nil,
                    checkpoint: GGUFPromptCheckpoint.position(promptTokens: previousPrompt.count))
                turns.append(row)
                try encoder.encode(turns).write(to: artifact, options: .atomic)
                print("HYBRID CHAT thinking=\(thinking) \(kind) prompt=\(prompt.count) cached=\(cached) "
                    + "evaluated=\(evaluated) prefill_s=\(row.prefillSeconds) previous=\(previous.count) common=\(common) "
                    + "diff=\(row.firstDifference.map(String.init) ?? "-") checkpoint=\(row.checkpoint.map(String.init) ?? "-")")
                if kind == "regenerate" || kind == "edit" { XCTAssertEqual(cached, 0, kind) }
                if kind == "edit", let checkpoint = row.checkpoint { XCTAssertLessThan(common, checkpoint) }
                previousPrompt = prompt
                previousGenerated = generated
            }

            for (index, prompt) in prompts.enumerated() {
                try await run("turn-\(index + 1)") {
                    controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime)
                }
            }
            try await run("regenerate") {
                controller.regenerateLastResponse(in: thread, runtime: runtime)
            }
            let original = try XCTUnwrap(thread.sortedMessages.first(where: { $0.isUser }))
            try await run("edit") {
                // The UI offers edits only for the latest user turn. The same
                // product replay path can replace an earlier suffix here.
                controller.replay(userMessage: original, replacementPrompt: "Reply with UPDATED.",
                                  in: thread, runtime: runtime)
            }
            XCTAssertEqual(thread.sortedMessages.count, 2, "Editing must discard the later transcript")
        }

        if let coldPath = env["LLMINI_HYBRID_CHAT_COLD"] {
            let cold = try JSONDecoder().decode([Turn].self, from: Data(contentsOf: URL(fileURLWithPath: coldPath)))
            XCTAssertEqual(turns.count, cold.count)
            XCTAssertTrue(turns.contains { $0.cached > 0 }, "No Chat turn exercised reuse")
            for (live, reference) in zip(turns, cold) {
                let label = "thinking=\(live.thinking) \(live.kind)"
                XCTAssertEqual(live.thinking, reference.thinking, label)
                XCTAssertEqual(live.kind, reference.kind, label)
                XCTAssertTrue(live.prompt == reference.prompt, "Rendered prompt changed for \(label)")
                XCTAssertTrue(live.reply.utf8.elementsEqual(reference.reply.utf8), "Reply changed for \(label)")
                XCTAssertEqual(reference.cached, 0, label)
            }
        } else {
            XCTAssertTrue(turns.allSatisfy { $0.cached == 0 })
        }
    }

    private struct XCTUnwrapFailure: LocalizedError {
        let errorDescription: String?
        init(_ message: String) { errorDescription = message }
    }
}

private final class HybridChatTurnMeasurements: @unchecked Sendable {
    private let lock = NSLock()
    private var prompt: [Int32]?
    private var generated: [Int32]?
    private var info: GGUFGenerationInfo?

    func record(_ prompt: [Int32], _ generated: [Int32]) {
        lock.withLock {
            self.prompt = prompt
            self.generated = generated
        }
    }

    func complete(_ value: GGUFGenerationInfo) { lock.withLock { info = value } }
    func reset() { lock.withLock { prompt = nil; generated = nil; info = nil } }
    func snapshot() -> (prompt: [Int32]?, generated: [Int32]?, info: GGUFGenerationInfo?) {
        lock.withLock { (prompt, generated, info) }
    }
}
#endif
