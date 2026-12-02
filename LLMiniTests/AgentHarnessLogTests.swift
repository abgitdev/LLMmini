import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

/// Harness step 1: the step fingerprint (spec 5.1) and the per-pass log (spec 8.3).
final class AgentHarnessLogTests: XCTestCase {
    // MARK: fingerprint

    func testActionKeyIgnoresSpellingThatDoesNotChangeTheCall() {
        let a = AgentStepFingerprint.actionKey(name: "read_file", arguments: ["path": .string("./Sources/App.swift")])
        let b = AgentStepFingerprint.actionKey(name: "read_file", arguments: ["path": .string("Sources//App.swift")])
        let c = AgentStepFingerprint.actionKey(name: "read_file", arguments: ["path": .string("/work/p/Sources/App.swift")], root: "/work/p")
        XCTAssertEqual(a, b)
        XCTAssertEqual(a, c)
        let build1 = AgentStepFingerprint.actionKey(name: "terminal", arguments: ["command": .string("swift  build\n"), "timeout_seconds": .int(60)])
        let build2 = AgentStepFingerprint.actionKey(name: "functions.terminal", arguments: ["command": .string("swift build")])
        XCTAssertEqual(build1, build2)
        XCTAssertNotEqual(build1, AgentStepFingerprint.actionKey(name: "terminal", arguments: ["command": .string("swift test")]))
        XCTAssertNotEqual(a, AgentStepFingerprint.actionKey(name: "read_file", arguments: ["path": .string("Sources/App.swift"), "offset": .int(40)]))
    }

    func testObservationKeyIgnoresTimesPathsAndProgress() {
        let first = """
            [exit status 0]
            [12 / 34] Compiling CalcCore
            Build complete! (0.94 sec)
            Test Suite 'All tests' started at 2001-01-01 00:00:01.001.
            Executed 20 tests, with 0 failures (0 unexpected) in 0.019 (0.020) seconds
            Full command output: /tmp/LLMmini-command-logs/11111111-1111-4111-8111-111111111111/22222222-2222-4222-8222-222222222222.log
            xcodebuild[4:5] note
            """
        let second = """
            [exit status 0]
            [3 / 9] Compiling CalcCore
            Build complete! (12.40 sec)
            Test Suite 'All tests' started at 2001-01-01 00:00:02.002.
            Executed 20 tests, with 0 failures (0 unexpected) in 1.5 (1.6) seconds
            Full command output: /tmp/LLMmini-command-logs/33333333-3333-4333-8333-333333333333/44444444-4444-4444-8444-444444444444.log
            xcodebuild[2:3] note
            """
        XCTAssertEqual(AgentStepFingerprint.observationKey(first), AgentStepFingerprint.observationKey(second))
        XCTAssertNotEqual(AgentStepFingerprint.observationKey(first),
                          AgentStepFingerprint.observationKey(first.replacingOccurrences(of: "0 failures", with: "1 failures")))
    }

    func testErrorSignatureNamesErrorsAndFailingTestsWithoutLineNumbers() throws {
        let build = """
            [exit status 1]
            Build failed: 2 errors in 1 file. Diagnostic groups:
            Sources/CalcApp/CalculatorView.swift:30:35: 'Calculator' initializer is inaccessible due to 'internal' protection level
            28 |
            30 |     @Published private var calc = Calculator()
            Sources/CalcApp/CalculatorView.swift:29:8: non-class type 'CalculatorViewModel' cannot conform to class protocol 'ObservableObject'
            """
        let signature = try XCTUnwrap(AgentStepFingerprint.errorSignature(kind: .build, output: build))
        XCTAssertEqual(signature.items, [
            "error: Sources/CalcApp/CalculatorView.swift: 'Calculator' initializer is inaccessible due to 'internal' protection level",
            "error: Sources/CalcApp/CalculatorView.swift: non-class type 'CalculatorViewModel' cannot conform to class protocol 'ObservableObject'",
        ])
        let moved = build.replacingOccurrences(of: ":30:35:", with: ":41:35:")
        XCTAssertEqual(AgentStepFingerprint.errorSignature(kind: .build, output: moved), signature, "an edit above the error moves its line")
        let raw = "/Users/example/Desktop/Calc/Sources/CalcApp/CalculatorView.swift:30:35: error: cannot find 'x' in scope\n"
        XCTAssertEqual(AgentStepFingerprint.errorSignature(kind: .build, output: raw)?.items,
                       ["error: Sources/CalcApp/CalculatorView.swift: cannot find 'x' in scope"])
        let test = """
            [exit status 1]
            Failed tests (2):
            - CalcCoreTests.CalculatorTests/testAddition — XCTAssertEqual failed: ("3") is not equal to ("5") (CalculatorTests.swift:12)
            /p/Tests/CalcCoreTests/CalculatorTests.swift:12: error: -[CalcCoreTests.CalculatorTests testAddition] : XCTAssertEqual failed: ("3") is not equal to ("5")
            Test Case '-[CalcCoreTests.CalculatorTests testAddition]' failed (0.016 seconds).
            Test Case '-[CalcCoreTests.CalculatorTests testDivision]' failed (0.000 seconds).
            """
        XCTAssertEqual(AgentStepFingerprint.errorSignature(kind: .test, output: test)?.items,
                       ["test: CalcCoreTests.CalculatorTests/testAddition", "test: CalcCoreTests.CalculatorTests/testDivision"])
        XCTAssertNil(AgentStepFingerprint.errorSignature(kind: .build, output: "[exit status 0]\nBuild complete! (1.2s)"))
    }

    func testTextKeyIsTheAnswerAndCallsWithoutSpacing() {
        let one = AgentStepFingerprint.textKey(answer: "Let me try   a different approach:\n", actionKeys: ["edit_file|1"])
        XCTAssertEqual(one, AgentStepFingerprint.textKey(answer: "Let me try a different approach:", actionKeys: ["edit_file|1"]))
        XCTAssertNotEqual(one, AgentStepFingerprint.textKey(answer: "Let me try a different approach:", actionKeys: ["edit_file|2"]))
    }

    // MARK: project state

    func testProjectStateIsTheContentOfSourceFiles() throws {
        let root = try temporaryProject()
        defer { try? FileManager.default.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        let hasher = AgentProjectStateHasher()
        let first = try XCTUnwrap(hasher.observe(policy: policy))
        XCTAssertEqual(first.files, 2)
        // The same bytes written again (new inode and time) are the same state.
        try "struct A {}\n".write(to: root.appendingPathComponent("Sources/A.swift"), atomically: true, encoding: .utf8)
        let rewritten = try XCTUnwrap(hasher.observe(policy: policy))
        XCTAssertEqual(rewritten.digest, first.digest)
        // Files older than the time resolution are trusted from the cache.
        for path in ["Sources/A.swift", "Package.swift"] {
            try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -60)],
                                                  ofItemAtPath: root.appendingPathComponent(path).path)
        }
        _ = hasher.observe(policy: policy)
        // Build output, the app's folders and logs are not state.
        for (path, text) in [(".build/debug/x", "bin"), (".git/HEAD", "ref"), ("test.log", "run 2"), (".llmini/progress.json", "{}")] {
            let url = root.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try text.write(to: url, atomically: true, encoding: .utf8)
        }
        let unchanged = try XCTUnwrap(hasher.observe(policy: policy))
        XCTAssertEqual(unchanged.digest, first.digest)
        XCTAssertEqual(unchanged.hashedFiles, 0, "unchanged files come from the cache")
        try "struct A { let x = 1 }\n".write(to: root.appendingPathComponent("Sources/A.swift"), atomically: true, encoding: .utf8)
        XCTAssertNotEqual(hasher.observe(policy: policy)?.digest, first.digest)
    }

    // MARK: pass log

    func testPassLogLinesCarryEverySpecFieldAndReachTheDiskAtOnce() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("passlog-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let run = UUID(), owner = UUID()
        let log = try XCTUnwrap(AgentPassLog.open(runID: run, owner: owner, configuration: .init(), directory: directory,
                                                  environment: [:], header: ["model": "m"]))
        var record = AgentPassLogRecord(step: 1, at: Date(timeIntervalSince1970: 1_800_000_000), phase: "plan",
            contextTokens: 4_000, cachedTokens: 0, prefillTokens: 4_000, prefillSeconds: 15, cacheMissReason: "cold",
            cacheMissDetail: "cache/cold start", generatedTokens: 300, reasoningTokens: 200, answerTokens: 100,
            reasoningBudget: 4_096, reasoningEnd: "model", decodeTokensPerSecond: 6.1, draftedTokens: 40,
            acceptedTokens: 30, mtpAccept: [0.75], prefixSHA1: "abc", backend: "MLX", wallSeconds: 70,
            completed: true, textKey: "t",
            tools: [.init(name: "terminal", ok: false, outcome: "failed", durationSeconds: 41.2, outputTokensRaw: 5_200,
                          outputTokensShown: 380, actionKey: "terminal|k", observationKey: "o", errorSignature: ["e"], stateHash: "s")])
        record.detector = .init(counts: ["D1": 0, "D2": 2], level: 0, fired: [])
        log.append(record)
        // Written and flushed before the run ends (the log's own queue).
        log.flush()
        let lines = try String(contentsOf: log.url, encoding: .utf8).split(separator: "\n")
        XCTAssertEqual(lines.count, 2)
        let header = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(lines[0].utf8)) as? [String: Any])
        XCTAssertEqual(header["event"] as? String, "run")
        XCTAssertEqual(header["model"] as? String, "m")
        let pass = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(lines[1].utf8)) as? [String: Any])
        for key in ["step", "phase", "ctx_tokens", "cached_tokens", "prefill_tokens", "prefill_s", "cache_miss_reason",
                    "gen_tokens", "reasoning_tokens", "decode_tps", "mtp_accept", "prefix_sha1", "tools", "detector", "rebase"] {
            XCTAssertNotNil(pass[key], key)
        }
        let detector = try XCTUnwrap(pass["detector"] as? [String: Any])
        XCTAssertEqual(detector["D2"] as? Int, 2, "flat, as the spec shows it")
        XCTAssertNotNil(detector["level"])
        let tool = try XCTUnwrap((pass["tools"] as? [[String: Any]])?.first)
        for key in ["name", "ok", "dur_s", "out_tokens_raw", "out_tokens_shown", "action_key", "obs_key", "err_sig", "state_hash"] {
            XCTAssertNotNil(tool[key], key)
        }
        log.finish(status: "completed", now: Date(timeIntervalSince1970: 1_800_000_100))
        log.flush()
        let all = try String(contentsOf: log.url, encoding: .utf8).split(separator: "\n")
        let summary = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(all[2].utf8)) as? [String: Any])
        XCTAssertEqual(summary["event"] as? String, "summary")
        XCTAssertEqual(summary["status"] as? String, "completed")
        XCTAssertEqual(summary["passes"] as? Int, 1)
        XCTAssertEqual(summary["reasoning_tokens"] as? Int, 200)
        XCTAssertEqual((summary["cache_misses"] as? [String: Int])?["cold"], 1)
        XCTAssertEqual(summary["passes"] as? Int, 1)
        // Unknown values are written as null, not left out.
        var empty = AgentPassLogRecord(step: 2, at: Date(), phase: "act", completed: true)
        empty.tools = []
        let encoded = try XCTUnwrap(String(data: JSONEncoder().encode(empty), encoding: .utf8))
        XCTAssertTrue(encoded.contains("\"cache_miss_reason\":null"), encoded)
        XCTAssertTrue(encoded.contains("\"prefix_sha1\":null"), encoded)
        // The chat's logs go with the chat.
        try AgentPassLog.erase(owners: [owner], directory: directory)
        XCTAssertFalse(FileManager.default.fileExists(atPath: log.url.path))
    }

    func testTestHostWritesNoLogUnlessToldWhere() {
        XCTAssertNil(AgentPassLog.open(runID: UUID(), owner: UUID(), configuration: .init(),
                                       environment: ["XCTestConfigurationFilePath": "/x"]))
        var off = AgentHarnessConfiguration.PassLog(); off.enabled = false
        XCTAssertNil(AgentPassLog.open(runID: UUID(), owner: UUID(), configuration: off,
                                       directory: FileManager.default.temporaryDirectory))
    }

    func testCacheMissReasonsUseTheSpecVocabulary() {
        func pass(_ segment: String?, number: Int = 5, compaction: Bool = false, media: Int = 0) -> ContextPassInspection {
            var pass = ContextPassInspection(id: UUID(), number: number, backend: "MLX")
            pass.cacheInvalidationSegment = segment
            pass.evaluatedTokens = 900; pass.reusedTokens = compaction ? 0 : 9_000
            pass.mediaCount = media
            if compaction { pass.compactionReuse = .init(headTokens: 3_000, reusedTokens: 0, readTokens: 9_000, fullRead: "head") }
            return pass
        }
        XCTAssertNil(AgentPassLogRecord.cacheMissReason(pass(nil)))
        XCTAssertNil(AgentPassLogRecord.cacheMissReason(pass(nil, number: 1)), "a pass that reused its cache missed nothing")
        // The engine's own codes (LLMEngine fullHistoryPassStream, GGUFRuntime).
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("cache/cold start", number: 1)), "cold")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("cache/reuse-unsupported")), "unsupported")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("cache/reuse-disabled")), "unsupported")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("history[2]/user")), "prefix_changed")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("cache/system instructions changed")), "prefix_changed")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("cache/tools changed")), "prefix_changed")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("cache/prefix diverged inside a cache that cannot rewind (common 3,499 of 55,296)")), "prefix_changed")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("cache/visual input was removed")), "image")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("cache/visual prompt has no matching stable checkpoint")), "image")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass(nil, compaction: false, media: 1).withRead()), "image")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("history[2]/user", compaction: true)), "rebase")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("template/rendered-history"), afterRebase: true), "rebase")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("cache/retain-failed")), "evicted")
        XCTAssertEqual(AgentPassLogRecord.cacheMissReason(pass("cache/Metal OOM")), "evicted")
    }

    func testPartialConfigurationOverridesOnlyWhatItNames() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("harness-\(UUID().uuidString).json")
        defer { try? FileManager.default.removeItem(at: file) }
        try Data(#"{"passLog":{"keptRuns":7}}"#.utf8).write(to: file)
        let loaded = AgentHarnessConfiguration.load(environment: [AgentHarnessConfiguration.environmentKey: file.path])
        XCTAssertEqual(loaded.source, "file")
        XCTAssertEqual(loaded.value.passLog.keptRuns, 7)
        XCTAssertTrue(loaded.value.passLog.enabled)
        XCTAssertEqual(loaded.value.projectState, AgentHarnessConfiguration.default.projectState)
        XCTAssertEqual(AgentHarnessConfiguration.load(environment: [AgentHarnessConfiguration.environmentKey: "/missing"]).source,
                       "default (unreadable override)")
    }

    // MARK: the real pass loop, without a model

    /// Four passes through `AgentTurnDriver`: a planning pass whose build fails, a
    /// fixing edit, a passing test, the answer. Every pass is one log line, with its
    /// calls, its phase and its fingerprint; the summary closes the log.
    @MainActor
    func testEveryPassOfARunIsOneLogLine() async throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("passlog-\(UUID().uuidString)")
        let project = try temporaryProject()
        defer { try? FileManager.default.removeItem(at: directory); try? FileManager.default.removeItem(at: project) }
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: WorkspacePathPolicy(rootURL: project),
                                             environment: [:], logDirectory: directory)
        func call(_ name: String, _ arguments: [String: JSONValue]) -> ToolCall {
            ToolCall(function: .init(name: name, arguments: arguments), id: "call_" + UUID().uuidString)
        }
        let passes = [
            AgentTurnPassResult(calls: [call("terminal", ["command": .string("swift build")])], transcriptText: "Build it.", visibleText: "Build it.", stop: .stop),
            AgentTurnPassResult(calls: [call("edit_file", ["path": .string("Sources/A.swift"), "old_string": .string("A"), "new_string": .string("B")])],
                                transcriptText: "Fix.", visibleText: "Fix.", stop: .stop),
            AgentTurnPassResult(calls: [call("terminal", ["command": .string("swift test")])], transcriptText: "", visibleText: "", stop: .stop),
            AgentTurnPassResult(transcriptText: "Done: the build and the tests pass.", visibleText: "Done: the build and the tests pass.", stop: .stop),
        ]
        var generated = 0
        let adapter = AgentTurnAdapter(generate: { _ in
            generated += 1
            return passes[generated - 1]
        }, apply: { _ in }, finishPass: { _ in })
        let outputs = [
            "swift build": ("[exit status 1]\nBuild failed: 1 error in 1 file. Diagnostic groups:\nSources/A.swift:1:8: cannot find 'B' in scope", AgentRuntime.ToolOutcomeKind.failed),
            "swift test": ("[exit status 0]\nExecuted 3 tests, with 0 failures (0 unexpected) in 0.01 (0.01) seconds", .succeeded),
        ]
        let answer = try await AgentTurnDriver.run(profile: .parent(backend: .mlx), adapter: adapter, authority: AgentTurnAuthority(
            dispatch: { toolCall in
                let runtimeCall = AgentRuntime.ToolCall(toolCall)
                let command = toolCall.function.arguments["command"]?.asString() ?? ""
                let (text, kind) = outputs[command] ?? ("OK: file Sources/A.swift updated", .succeeded)
                if toolCall.function.name == "edit_file" {
                    try "struct B {}\n".write(to: project.appendingPathComponent("Sources/A.swift"), atomically: true, encoding: .utf8)
                }
                monitor.recordCall(runtimeCall, result: .init(
                    callID: runtimeCall.id, toolName: runtimeCall.name, content: text,
                    error: kind == .failed ? .providerFailure("exit 1") : nil, startedAt: Date(), finishedAt: Date().addingTimeInterval(2),
                    attempt: 1, wasTruncated: false, outcomeKind: kind, processMayHaveStarted: true))
                return text
            },
            reviewTextCompletion: { _ in .proceed },
            reasoningBudgetKind: { firstPass, _ in firstPass ? .plan : .step },
            passFinished: { report in monitor.passFinished(report, recorder: nil) }))
        XCTAssertEqual(answer, "Done: the build and the tests pass.")
        monitor.finish(status: "completed")
        monitor.log?.flush()
        let url = try XCTUnwrap(monitor.log?.url)
        let lines = try String(contentsOf: url, encoding: .utf8).split(separator: "\n").map {
            try XCTUnwrap(JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any])
        }
        // Every call is a line the moment it has a result, then its pass.
        XCTAssertEqual(lines.map { $0["event"] as? String },
                       ["run", "tool", "pass", "tool", "pass", "tool", "pass", "pass", "summary"])
        let passLines = lines.filter { $0["event"] as? String == "pass" }
        XCTAssertEqual(passLines.map { $0["step"] as? Int }, [1, 2, 3, 4])
        XCTAssertEqual(passLines.map { $0["phase"] as? String }, ["plan", "fix", "fix", "act"])
        let tools = passLines.map { ($0["tools"] as? [[String: Any]]) ?? [] }
        XCTAssertEqual(tools.map(\.count), [1, 1, 1, 0])
        XCTAssertEqual(tools[0].first?["ok"] as? Bool, false)
        XCTAssertNotNil(tools[0].first?["err_sig"])
        XCTAssertEqual(tools[2].first?["ok"] as? Bool, true)
        XCTAssertNotEqual(tools[0].first?["state_hash"] as? String, tools[1].first?["state_hash"] as? String, "the edit changed the project")
        XCTAssertEqual(lines.last?["passes"] as? Int, 4)
        XCTAssertEqual(lines.last?["tool_calls"] as? Int, 3)
    }

    /// The pass's numbers come from the engine's own receipt of that pass: the one
    /// the result names, not a later one.
    func testPassNumbersComeFromTheEnginesReceiptOfThatPass() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("passlog-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: directory) }
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
        let head = [ContextInspectionBlock(id: 0, kind: .system, source: .application, sentBytes: 10, originalBytes: nil, shortened: false, sha256: "s"),
                    ContextInspectionBlock(id: 1, kind: .request, source: .owner, sentBytes: 10, originalBytes: nil, shortened: false, sha256: "task"),
                    ContextInspectionBlock(id: 2, kind: .history, source: .model, sentBytes: 10, originalBytes: nil, shortened: false, sha256: "h1"),
                    ContextInspectionBlock(id: 3, kind: .tools, source: .application, sentBytes: 10, originalBytes: nil, shortened: false, sha256: "tools")]
        let first = recorder.begin(backend: "MLX · MTP")
        recorder.update(first) {
            $0.blocks = head; $0.promptTokens = 18_103; $0.reusedTokens = 14_848; $0.evaluatedTokens = 3_255
            $0.prefillSeconds = 60.3; $0.generationTokens = 321; $0.reasoningTokens = 100; $0.answerTokens = 221
            $0.decodeSeconds = 53.6; $0.draftedTokens = 188; $0.acceptedTokens = 135; $0.reasoningBudget = 4_096
            $0.reasoningEnd = .model; $0.completed = true
        }
        let later = recorder.begin(backend: "MLX")
        recorder.update(later) {
            var blocks = head; blocks[2] = .init(id: 2, kind: .history, source: .model, sentBytes: 99, originalBytes: nil, shortened: false, sha256: "h2")
            $0.blocks = blocks; $0.promptTokens = 9_000; $0.cacheInvalidationSegment = "history[2]/user"
            $0.compactionReuse = .init(headTokens: 3_000, reusedTokens: 0, readTokens: 9_000, fullRead: "head")
            $0.evaluatedTokens = 9_000; $0.reusedTokens = 0
        }
        let monitor = AgentHarnessRunMonitor(runID: UUID(), owner: UUID(), policy: nil, environment: [:], logDirectory: directory)
        let digest = AgentHarnessRunMonitor.prefixDigest(system: "S", tools: nil, head: [(role: "user", content: "the task")])
        var report1 = AgentTurnPassReport(passIndex: 0, kind: .step, ending: .calls, callCount: 0, answerText: "", inspectionPassID: first)
        report1.prefixDigest = digest
        var report2 = AgentTurnPassReport(passIndex: 1, kind: .step, ending: .calls, callCount: 0, answerText: "", inspectionPassID: later)
        report2.prefixDigest = digest
        // A child's pass recorded later must not stand in for a pass without a receipt.
        _ = recorder.begin(backend: "MLX")
        _ = monitor.passFinished(report1, recorder: recorder)
        _ = monitor.passFinished(report2, recorder: recorder)
        _ = monitor.passFinished(.init(passIndex: 2, kind: .step, ending: .calls, callCount: 0, answerText: "", inspectionPassID: nil),
                             recorder: recorder)
        monitor.log?.flush()
        let lines = try String(contentsOf: XCTUnwrap(monitor.log?.url), encoding: .utf8).split(separator: "\n")
        let one = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(lines[1].utf8)) as? [String: Any])
        let three = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(lines[3].utf8)) as? [String: Any])
        XCTAssertTrue(three["ctx_tokens"] is NSNull, "no receipt, no numbers: never another pass's")
        XCTAssertEqual(one["ctx_tokens"] as? Int, 18_103)
        XCTAssertEqual(one["cached_tokens"] as? Int, 14_848)
        XCTAssertEqual(one["prefill_tokens"] as? Int, 3_255)
        XCTAssertEqual(one["gen_tokens"] as? Int, 321)
        XCTAssertEqual(one["mtp_accept"] as? [Double], [135.0 / 188.0])
        XCTAssertEqual(one["phase"] as? String, "plan", "a run's first pass plans")
        XCTAssertEqual(one["backend"] as? String, "MLX · MTP")
        XCTAssertEqual(one["rebase"] as? Bool, false)
        XCTAssertEqual((one["decode_tps"] as? Double) ?? 0, 321 / 53.6, accuracy: 0.01)
        let two = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(lines[2].utf8)) as? [String: Any])
        XCTAssertEqual(two["cache_miss_reason"] as? String, "rebase")
        XCTAssertEqual(two["rebase"] as? Bool, true)
        XCTAssertEqual(two["phase"] as? String, "plan", "the pass after a rebase plans")
        XCTAssertNotEqual(one["prefix_sha1"] as? String, digest, "digests in the log are keyed per run")
        // The fixed head is the same in both passes although the history changed.
        XCTAssertEqual(one["prefix_sha1"] as? String, two["prefix_sha1"] as? String)
        XCTAssertNotNil(one["prefix_sha1"] as? String)
    }

    /// out_tokens_raw: the size of the whole output a result points to, also for a
    /// cut output, whose path ends at the "]" of its mark (spec 6.6).
    func testRawOutputSizeIsReadFromTheLogTheResultNames() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("raw-\(UUID().uuidString).log")
        try Data(repeating: 65, count: 12_345).write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }
        XCTAssertEqual(AgentHarnessRunMonitor.rawOutputBytes(content: "head\n[… 300 lines skipped; full log: \(file.path)]\ntail", root: nil), 12_345)
        XCTAssertEqual(AgentHarnessRunMonitor.rawOutputBytes(content: "BUILD FAILED\nFull command output: \(file.path)", root: nil), 12_345)
        XCTAssertNil(AgentHarnessRunMonitor.rawOutputBytes(content: "a short output, read whole", root: nil))
    }

    private func temporaryProject() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("harness-project-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("Sources"), withIntermediateDirectories: true)
        try "struct A {}\n".write(to: root.appendingPathComponent("Sources/A.swift"), atomically: true, encoding: .utf8)
        try "// swift-tools-version: 6.0\n".write(to: root.appendingPathComponent("Package.swift"), atomically: true, encoding: .utf8)
        return root.resolvingSymlinksInPath()
    }
}

private extension ContextPassInspection {
    func withRead() -> ContextPassInspection {
        var pass = self
        pass.reusedTokens = 0
        pass.evaluatedTokens = 9_000
        return pass
    }
}

// MARK: SEC1 item 7b — Erase All reaches pass logs written to LLMINI_PASS_LOG_DIRECTORY

final class AgentPassLogEnvironmentEraseSec1Tests: XCTestCase {
    func testSec1EraseAllAndChatEraseRemoveTheFoldersWrittenToTheEnvironmentDirectory() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("PassLogs-env-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let unrelated = root.appendingPathComponent("keep-me.txt")
        try Data("not a pass log".utf8).write(to: unrelated)
        let environment = [AgentPassLog.directoryEnvironmentKey: root.path]
        let first = UUID(), second = UUID()
        for owner in [first, second] {
            let log = try XCTUnwrap(AgentPassLog.open(runID: UUID(), owner: owner, configuration: .init(), environment: environment))
            log.finish(status: "done"); log.flush()
        }
        let folder = { (owner: UUID) in root.appendingPathComponent(owner.uuidString.lowercased(), isDirectory: true) }
        XCTAssertTrue(FileManager.default.fileExists(atPath: folder(first).path))
        // Deleting one chat removes its folder in the directory this process wrote to.
        // Never the app's own folder from a test: the host marker stops at the default directory.
        let host = ["XCTestBundlePath": "sec1"]
        try AgentPassLog.erase(owners: [first], environment: host)
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder(first).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: folder(second).path))
        // Erase All removes the rest; what the user keeps in that folder stays.
        try AgentPassLog.eraseAll(environment: host)
        XCTAssertFalse(FileManager.default.fileExists(atPath: folder(second).path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: unrelated.path))
    }
}
