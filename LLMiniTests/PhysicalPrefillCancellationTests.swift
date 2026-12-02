// Explicit opt-in: real MLX models, measuring how fast Stop ends a long prefill.
import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

final class PhysicalPrefillCancellationTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    private struct Report: Codable {
        var model = ""
        var architecture: String?
        var prefillStepSize: Int?
        var equalityPromptTokens: Int?
        var singlePrefillAnswer = ""
        var piecewisePrefillAnswer = ""
        var answersEqual = false
        var latencyPromptLines = 0
        var cancelAfterSeconds = 0.0
        var singlePrefillStopSeconds: Double?
        var singlePrefillFinishedBeforeCancel: Bool?
        var piecewiseStopSeconds: Double?
        var piecewiseFinishedBeforeCancel: Bool?
        var generationAfterStop = ""
        var throughputLines: Int?
        var throughputSecondsByWindow: [String: Double] = [:]
        var throughputAnswersByWindow: [String: String] = [:]
        var stopSecondsByWindow: [String: Double] = [:]
    }

    @MainActor
    func testStopEndsALongPrefillPromptly() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["LLMINI_PREFILL_CANCEL"] == "1" else {
            throw XCTSkip("Set LLMINI_PREFILL_CANCEL=1 with LLMINI_PREFILL_CANCEL_MODELS and _OUTPUT")
        }
        let models = try XCTUnwrap(environment["LLMINI_PREFILL_CANCEL_MODELS"])
            .split(separator: "|").map { URL(fileURLWithPath: String($0)) }
        let output = URL(fileURLWithPath: try XCTUnwrap(environment["LLMINI_PREFILL_CANCEL_OUTPUT"]))
        let latencyLines = Int(environment["LLMINI_PREFILL_CANCEL_LINES"] ?? "") ?? 1_600
        let cancelAfter = Double(environment["LLMINI_PREFILL_CANCEL_AFTER_SECONDS"] ?? "") ?? 12
        let measuresSinglePrefill = environment["LLMINI_PREFILL_CANCEL_SKIP_SINGLE"] != "1"
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        defer {
            MLXCancellablePrefill.usesSinglePrefillForTesting = false
            MLXCancellablePrefill.pieceWindowOverrideForTesting = nil
        }
        let throughputLines = Int(environment["LLMINI_PREFILL_CANCEL_THROUGHPUT_LINES"] ?? "")
        let throughputWindows = (environment["LLMINI_PREFILL_CANCEL_WINDOWS"] ?? "")
            .split(separator: ",").compactMap { Int($0) }

        for package in models {
            var report = Report(model: package.lastPathComponent)
            report.latencyPromptLines = latencyLines
            report.cancelAfterSeconds = cancelAfter
            let cacheRoot = output.appendingPathComponent("cache-\(UUID().uuidString)")
            let engine = LLMEngine()
            addTeardownBlock { @MainActor in
                await engine.finishAgentPass(cancel: true)
                await engine.unload()
                try? FileManager.default.removeItem(at: cacheRoot)
            }
            let inspection = try await engine._preflightPackageForTesting(at: package)
            let loaded = await engine.load(DiscoveredModel(inspection: inspection), from: package)
            XCTAssertTrue(loaded, "load \(package.lastPathComponent)")
            guard loaded else { continue }
            report.architecture = engine.loadedModel?.architecture
            let step = engine.parametersApplyingRuntimePrefillPolicy(GenerateParameters()).prefillStepSize
            report.prefillStepSize = step
            print("LLMINI_PREFILL_CANCEL model=\(report.model) step=\(step.map(String.init) ?? "default")")

            if let throughputLines, !throughputWindows.isEmpty {
                // Same prompt, same weights, each window size in turn: prefill
                // plus a short greedy answer, then Stop latency deep in the prompt.
                report.throughputLines = throughputLines
                for window in throughputWindows {
                    MLXCancellablePrefill.pieceWindowOverrideForTesting = window
                    engine.invalidateAllSessions()
                    let started = ContinuousClock.now
                    let result = try await answer(engine: engine, lines: throughputLines)
                    let elapsed = started.duration(to: .now)
                    report.throughputSecondsByWindow[String(window)] = Double(elapsed.components.seconds)
                        + Double(elapsed.components.attoseconds) / 1e18
                    report.throughputAnswersByWindow[String(window)] = result.text
                    write(report, to: output)
                }
                for window in throughputWindows {
                    MLXCancellablePrefill.pieceWindowOverrideForTesting = window
                    let stop = try await stopLatency(engine: engine, lines: latencyLines, cancelAfter: cancelAfter)
                    report.stopSecondsByWindow[String(window)] = stop.seconds
                    write(report, to: output)
                }
                MLXCancellablePrefill.pieceWindowOverrideForTesting = nil
                print("LLMINI_PREFILL_CANCEL_THROUGHPUT \(report.throughputSecondsByWindow) stop \(report.stopSecondsByWindow)")
                await engine.unload()
                continue
            }

            // About 6k tokens: more than one piece even for Qwen 3.5's 2,048 window.
            let equalityLines = 240
            MLXCancellablePrefill.usesSinglePrefillForTesting = true
            engine.invalidateAllSessions()
            let single = try await answer(engine: engine, lines: equalityLines)
            MLXCancellablePrefill.usesSinglePrefillForTesting = false
            engine.invalidateAllSessions()
            let piecewise = try await answer(engine: engine, lines: equalityLines)
            report.singlePrefillAnswer = single.text
            report.piecewisePrefillAnswer = piecewise.text
            report.equalityPromptTokens = piecewise.promptTokens
            report.answersEqual = single.text == piecewise.text
            XCTAssertEqual(single.text, piecewise.text, "greedy output must not change")
            write(report, to: output)

            if measuresSinglePrefill {
                MLXCancellablePrefill.usesSinglePrefillForTesting = true
                let old = try await stopLatency(engine: engine, lines: latencyLines, cancelAfter: cancelAfter)
                report.singlePrefillStopSeconds = old.seconds
                report.singlePrefillFinishedBeforeCancel = old.finishedBeforeCancel
                MLXCancellablePrefill.usesSinglePrefillForTesting = false
                write(report, to: output)
            }
            let new = try await stopLatency(engine: engine, lines: latencyLines, cancelAfter: cancelAfter)
            report.piecewiseStopSeconds = new.seconds
            report.piecewiseFinishedBeforeCancel = new.finishedBeforeCancel
            XCTAssertFalse(new.finishedBeforeCancel, "the prompt must still be prefilling when Stop arrives")
            XCTAssertLessThan(new.seconds, 90, "Stop must end the prefill within a few windows")

            // The engine stays usable after a stopped prefill.
            engine.invalidateAllSessions()
            report.generationAfterStop = try await answer(engine: engine, lines: 40).text
            XCTAssertFalse(report.generationAfterStop.isEmpty)
            write(report, to: output)
            print("LLMINI_PREFILL_CANCEL_RESULT \(String(data: try JSONEncoder().encode(report), encoding: .utf8) ?? "")")
            await engine.unload()
        }
    }

    private static let codeWord = "AMBER-FALCON-42"

    private func messages(lines: Int) -> [Chat.Message] {
        var text = "Remember this code word: \(Self.codeWord). Below is a long inventory log.\n"
        for index in 1...lines {
            text += "Entry \(index): crate \(index * 7 % 997) moved from dock \(index % 13) to shelf \(index % 29), checked by team \(index % 5).\n"
        }
        text += "What is the code word from the first line? Reply with the code word only."
        return [.user(text)]
    }

    @MainActor
    private func answer(engine: LLMEngine, lines: Int) async throws -> (text: String, promptTokens: Int?) {
        var parameters = GenerateParameters(maxTokens: 24, temperature: 0)
        parameters.topP = 1
        let stream = try await engine.fullHistoryAgentPassStream(
            system: "You are a careful assistant.",
            messages: messages(lines: lines),
            tools: [],
            parameters: parameters,
            thinkingEnabled: false,
            reasoningStrength: .none
        )
        var text = ""
        var promptTokens: Int?
        for try await generation in stream {
            switch generation {
            case .chunk(let chunk): text += chunk
            case .info(let info): promptTokens = info.promptTokenCount
            case .toolCall: break
            }
        }
        await engine.finishAgentPass(cancel: false)
        return (text, promptTokens)
    }

    @MainActor
    private func stopLatency(
        engine: LLMEngine,
        lines: Int,
        cancelAfter: Double
    ) async throws -> (seconds: Double, finishedBeforeCancel: Bool) {
        engine.invalidateAllSessions()
        let prompt = messages(lines: lines)
        let pass = Task { @MainActor in
            try await engine.fullHistoryAgentPassStream(
                system: "You are a careful assistant.",
                messages: prompt,
                tools: [],
                parameters: GenerateParameters(maxTokens: 8, temperature: 0),
                thinkingEnabled: false,
                reasoningStrength: .none
            )
        }
        do {
            try await Task.sleep(for: .seconds(cancelAfter))
        } catch {
            pass.cancel()
            _ = await pass.result
            await engine.finishAgentPass(cancel: true)
            throw error
        }
        let cancelledAt = ContinuousClock.now
        pass.cancel()
        let result = await pass.result
        let elapsed = cancelledAt.duration(to: .now)
        let seconds = Double(elapsed.components.seconds)
            + Double(elapsed.components.attoseconds) / 1e18
        var finishedBeforeCancel = false
        if case .success(let stream) = result {
            finishedBeforeCancel = true
            _ = stream
        }
        await engine.finishAgentPass(cancel: true)
        print("LLMINI_PREFILL_CANCEL_STOP single=\(MLXCancellablePrefill.usesSinglePrefillForTesting) seconds=\(seconds) finished=\(finishedBeforeCancel)")
        return (seconds, finishedBeforeCancel)
    }

    private func write(_ report: Report, to output: URL) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if let data = try? encoder.encode(report) {
            try? data.write(to: output.appendingPathComponent("\(report.model).json"))
        }
    }
}
