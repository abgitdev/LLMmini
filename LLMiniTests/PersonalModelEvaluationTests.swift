import Foundation
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

final class PersonalModelEvaluationTests: XCTestCase {
    func testBuild293ReportRowsRejectNonfiniteAndOutOfRangeOracleOutput() {
        for invalid in ["inf", "-inf", "nan", "1e100", "-1e100", String(Double(Int.max))] {
            XCTAssertTrue(CodingBenchTask.reportRows("North: " + invalid).isEmpty, invalid)
        }
        XCTAssertEqual(CodingBenchTask.reportRows("North: 210.0\nSouth: 115\nWest: 60.5"),
                       ["North: 210", "South: 115", "West: 60.5"])
        XCTAssertEqual(CodingBenchTask.reportRows("North: " + String(Int.min)), ["North: " + String(Int.min)])
    }

    private func root() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("exam-" + UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    func testMachineLanguageAndToolOraclesRejectUnsupportedClaims() {
        let russian = LanguageExamTask.current("ru")
        XCTAssertFalse(PersonalEvaluationOracle.language("I completed the task successfully and my answer is Russian.", task: russian))
        XCTAssertFalse(PersonalEvaluationOracle.language("OK", task: russian))
        XCTAssertTrue(PersonalEvaluationOracle.language("Локальная языковая модель работает на вашем компьютере. Она обрабатывает запросы без отправки данных на внешний сервер.", task: russian))
        var state = AgentRuntime.AgentState(task: "Read the marker")
        let call = AgentRuntime.ToolCall(name: "read_file", arguments: ["path": .string("exam-marker.txt")])
        func result(_ invoked: Bool) -> AgentRuntime.ToolResult {
            .init(callID: call.id, toolName: call.name, content: "marker-42", error: nil, startedAt: .now,
                finishedAt: .now, attempt: 1, wasTruncated: false, providerWasInvoked: invoked)
        }
        state.contextState.prepare(call); state.contextState.record(result(false))
        XCTAssertFalse(PersonalEvaluationOracle.toolCall(state, marker: "marker-42"))
        state.contextState.record(result(true))
        XCTAssertTrue(PersonalEvaluationOracle.toolCall(state, marker: "marker-42"))
        XCTAssertFalse(PersonalEvaluationOracle.toolCall(state, marker: "different-marker"))
    }

    func testEnvelopeRoundTripSeparatesSkillsAndDoesNotCountNoOracleAsPass() throws {
        let root = try root()
        defer { try? FileManager.default.removeItem(at: root) }
        for (id, skill, verdict) in [("one", "a", "passed"), ("two", "b", "passed"), ("three", "a", "noOracle")] {
            let record = PersonalEvaluationEnvelope(runID: id, model: "Fixture", packageFingerprint: String(repeating: "c", count: 64),
                sourceRevision: "test-revision", sourceFingerprint: String(repeating: "d", count: 64),
                skillFingerprint: String(repeating: skill, count: 64), task: "fixture", verdict: verdict,
                passed: verdict == "passed", durationSeconds: 1, toolCalls: 1, failedToolCalls: 0,
                failureReason: verdict == "passed" ? nil : "No independent oracle", evidence: [])
            _ = try record.write(in: root)
            XCTAssertThrowsError(try record.write(in: root), "Existing evidence is immutable")
        }
        let rows = try ModelEvaluations.read(directory: root)
        XCTAssertEqual(rows.count, 2)
        XCTAssertEqual(rows.reduce(0) { $0 + $1.passed }, 2)
        XCTAssertTrue(rows.flatMap(\.records).contains { $0.verdict == "noOracle" && !$0.passed })
    }

    func testEvaluationCountersSurviveBoundedHistoryEviction() async throws {
        let store = AgentRuntime.StateStore(state: .init(task: "Long exam", maximumSteps: 100))
        for index in 0..<80 {
            _ = await store.record(.init(callID: UUID(), toolName: "read_file", content: "result",
                error: index % 3 == 0 ? .policyRejected("fixture refusal") : nil,
                startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false))
        }
        let state = await store.snapshot()
        XCTAssertEqual(state.toolHistory.count, 64)
        XCTAssertEqual(state.evaluationToolResultCountStorage, 80)
        XCTAssertEqual(state.evaluationFailedToolResultCountStorage, 27)
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        XCTAssertEqual(restored.evaluationToolResultCountStorage, 80)
        XCTAssertEqual(restored.evaluationFailedToolResultCountStorage, 27)
    }

    @MainActor
    func testSharedScriptOracleRejectsWrongProductOutputWithoutTrustingModel() async throws {
        let root = try root()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("echo unused".utf8).write(to: root.appendingPathComponent("build.sh"))
        try FileManager.default.createDirectory(at: root.appendingPathComponent("dist"), withIntermediateDirectories: false)
        let product = root.appendingPathComponent("dist/hello")
        try Data("unused".utf8).write(to: product)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: product.path)
        let helper = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())
        for output in ["I succeeded", CodingBenchTask.helloOutput] {
            let oracle = await CodingBenchTask.script.verify(workspace: root, states: [], helper: helper,
                requestApproval: { _, _ in XCTFail("Script oracle does not compile"); return false },
                execute: { _, _, _, _ in (0, output) }, gitOutput: { _, _ in "" })
            XCTAssertEqual(oracle.passed, output == CodingBenchTask.helloOutput)
        }
    }

    @MainActor
    func testMemoryDisabledExamChatStillRequiresExactRuntimeOwnerAndCannotReadOwnerFacts() async throws {
        let root = try root()
        let ownerStore = try ChatStore(localStoreURL: root.appendingPathComponent("Owner.store"))
        let runtime = RuntimeCoordinator(engine: LLMEngine())
        runtime.bindStructuredMemory(to: ownerStore)
        let session = try PersonalModelEvaluation(runtime: runtime)
        let thread = ChatThread(title: "Disposable exam")
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        thread.agentInstructionsEnabled = false
        session.context.insert(thread)
        try session.context.save()
        let disabled = PersistentMemorySelection(agentMode: false, agentInstructionsEnabled: false,
            userMemoryEnabled: false, projectMemoryEnabled: false, projectRootPath: nil)
        runtime.chatAccess = ownerStore.persistence
        do {
            _ = try await runtime.memoryPromptSnapshot(for: thread.runtimeDescriptor, selection: disabled)
            XCTFail("Disabled memory must not bypass the runtime's exact chat owner")
        } catch let error as ChatPersistenceError {
            XCTAssertEqual(error, .foreignContext(operation: "resolve runtime chat"))
        }
        runtime.chatAccess = session.controller.persistence
        let snapshot = try await runtime.memoryPromptSnapshot(for: thread.runtimeDescriptor, selection: disabled)
        XCTAssertTrue(snapshot.promptBlock.isEmpty)
        XCTAssertFalse(snapshot.containsPrivateContext)
        thread.userMemoryEnabled = true
        try session.context.save()
        do {
            _ = try await runtime.memoryPromptSnapshot(for: thread.runtimeDescriptor,
                selection: .init(agentMode: false, agentInstructionsEnabled: false,
                    userMemoryEnabled: true, projectMemoryEnabled: false, projectRootPath: nil))
            XCTFail("A disposable chat cannot acquire access to the owner's fact store")
        } catch let error as ChatPersistenceError {
            XCTAssertEqual(error, .foreignContext(operation: "resolve runtime chat"))
        }
    }

    func testLanguageExamTaskCoversEveryInterfaceLanguageAndFallsBackToEnglish() {
        XCTAssertEqual(LanguageExamTask.all.count, AppLanguagePolicy.languages.count)
        for language in AppLanguagePolicy.languages {
            let task = LanguageExamTask.current(language.id)
            XCTAssertEqual(task.identifier, language.id, language.id)
            XCTAssertFalse(task.prompt.isEmpty, language.id)
            XCTAssertGreaterThanOrEqual(task.script.evidence(in: task.prompt), task.script.minimumEvidence,
                "The prompt itself must carry enough \(language.id) script evidence to be scorable")
        }
        XCTAssertEqual(LanguageExamTask.current("pt").identifier, "pt-BR")
        XCTAssertEqual(LanguageExamTask.current("kl").identifier, "en")
    }

    func testLanguageOracleScoresTheAskedLanguageAndRejectsAnother() {
        let answers = ["en": "A local language model runs entirely on your own computer. It answers your questions without sending anything to a remote server.",
                       "fr": "Un modèle de langage local fonctionne entièrement sur votre propre ordinateur. Il répond à vos questions sans envoyer vos données vers un serveur distant.",
                       "it": "Un modello linguistico locale funziona interamente sul tuo computer. Risponde alle tue domande senza inviare i tuoi dati a un server remoto.",
                       "ja": "ローカル言語モデルはあなたのコンピューター上だけで動作します。データを外部のサーバーに送信せずに質問に答えます。",
                       "th": "โมเดลภาษาท้องถิ่นทำงานบนคอมพิวเตอร์ของคุณเองทั้งหมด ตอบคำถามของคุณโดยไม่ส่งข้อมูลไปยังเซิร์ฟเวอร์ภายนอก",
                       "zh-Hans": "本地语言模型完全在你自己的电脑上运行。它回答你的问题，不会把数据发送到远程服务器。"]
        for (identifier, answer) in answers {
            XCTAssertTrue(PersonalEvaluationOracle.language(answer, task: .current(identifier)), identifier)
            XCTAssertFalse(PersonalEvaluationOracle.language(answer, task: .current("ru")),
                           "A \(identifier) answer must never pass the Russian task")
        }
        XCTAssertFalse(PersonalEvaluationOracle.language(answers["en"] ?? "", task: .current("th")))
        XCTAssertFalse(PersonalEvaluationOracle.language("好。", task: .current("zh-Hans")),
                       "A one-word answer stays below the script floor")
    }

    func testCodingPromptsFollowTheInterfaceLanguageWithEnglishFallback() {
        for task in CodingBenchTask.allCases {
            XCTAssertNotEqual(task.prompt(in: "ru"), task.prompt(in: "en"), task.rawValue)
            XCTAssertEqual(task.prompt(in: "fr"), task.prompt(in: "en"), "Untranslated locales fall back to English")
            XCTAssertGreaterThanOrEqual(LanguageExamTask.Script.cyrillic.evidence(in: task.prompt(in: "ru")), 24)
            XCTAssertEqual(LanguageExamTask.Script.cyrillic.evidence(in: task.prompt(in: "en")), 0)
        }
        XCTAssertTrue(CodingBenchTask.python.prompt(in: "en").contains("sales.csv"))
        XCTAssertTrue(CodingBenchTask.cli.prompt(in: "en").contains("wordstat"))
        XCTAssertTrue(CodingBenchTask.gitfix.prompt(in: "en").contains("main"))
    }

    @MainActor
    func testExplicitExamWritesEachRunWithSyntheticModelAndDeniedCommands() async throws {
        final class AgentSamplingProbe: @unchecked Sendable {
            private let lock = NSLock()
            private var values: [(temperature: Double, topP: Double)] = []
            func record(temperature: Double, topP: Double) {
                lock.withLock { values.append((temperature, topP)) }
            }
            var samples: [(temperature: Double, topP: Double)] { lock.withLock { values } }
        }
        let probe = AgentSamplingProbe()
        let root = try root()
        let engine = LLMEngine()
        let model = DiscoveredModel(name: "Exam fixture", inspection: .init(canonicalURL: root.appendingPathComponent("SyntheticModel"),
            format: .mlxSafetensors, architecture: "qwen3_5", kind: .llm,
            capabilities: .init(toolCalling: .declared), weightLayout: .single("model.safetensors"), sizeBytes: 1,
            incompatibilities: [], preOpensThinking: false, directEntryCount: 1, isModelPackage: true))
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 1, simulatesLoadedContainer: true)
        engine._installGGUFTestingRuntime { messages, temperature, topP, _ in
            if messages.contains(where: { $0.role == "user" && $0.content.hasPrefix("Call read_file exactly for exam-marker.txt,") }) {
                probe.record(temperature: temperature, topP: topP)
            }
            return AsyncThrowingStream { continuation in
                continuation.yield(.chunk("Локальная языковая модель работает на вашем компьютере. Она обрабатывает запросы без отправки данных на внешний сервер."))
                continuation.finish()
            }
        }
        let runtime = RuntimeCoordinator(engine: engine)
        let ownerStore = try ChatStore(localStoreURL: root.appendingPathComponent("Owner.store"))
        runtime.chatAccess = ownerStore.persistence
        runtime.bindStructuredMemory(to: ownerStore)
        let ownerThread = try ownerStore.createThread(mode: .local)
        let memory = try XCTUnwrap(runtime.structuredMemory)
        let ownerAccess = try memory.access(for: ownerThread.runtimeDescriptor.identity, scope: .personal)
        let ownerFact = try memory.remember("Owner-only fact must not enter the exam", access: ownerAccess).value.fact
        let session = try PersonalModelEvaluation(runtime: runtime, languageTask: .current("ru"))
        XCTAssertFalse(session.running)
        XCTAssertNil(session.outputDirectory, "Constructing the exam must not start GPU work")
        session.start(in: root, browser: nil)
        let deadline = Date().addingTimeInterval(25)
        while session.running, Date() < deadline {
            session.oracleApproval?.resolve(false)
            if let request = session.controller.pendingApproval { session.controller.respond(to: request, approved: false) }
            try await Task.sleep(for: .milliseconds(20))
        }
        if session.running { session.stop() }
        await session.waitUntilFinished()
        await engine.unload()
        XCTAssertTrue(runtime.chatAccess === ownerStore.persistence)
        XCTAssertEqual(try memory.list(ownerAccess), [ownerFact])
        XCTAssertTrue(ownerThread.messages.isEmpty)
        XCTAssertEqual(session.completed, 9, session.failure ?? "")
        let agentThread = try XCTUnwrap(session.context.fetch(FetchDescriptor<ChatThread>())
            .first { $0.title == "Personal exam: tool-call" })
        XCTAssertTrue(agentThread.agentMode)
        XCTAssertFalse(agentThread.messages.isEmpty, "The exam route must submit the first Agent task")
        XCTAssertNil(model.modelProfile, "The synthetic package has no model-card profile")
        XCTAssertEqual(agentThread.samplingStyleChoiceStorage, "automatic")
        XCTAssertTrue(ModelProfileDefaults.needsAdoption(agentThread),
            "An untouched session keeps following the selected model")
        XCTAssertEqual(agentThread.topK, 20)
        XCTAssertEqual(agentThread.presencePenalty, 1.1)
        let firstAgentPass = try XCTUnwrap(probe.samples.first, "The actual Agent backend must receive sampling settings")
        XCTAssertEqual(firstAgentPass.temperature, 0.85, accuracy: 0.000_001)
        XCTAssertEqual(firstAgentPass.topP, 0.95, accuracy: 0.000_001)
        XCTAssertTrue(probe.samples.allSatisfy { abs($0.temperature - 0.85) < 0.000_001 && abs($0.topP - 0.95) < 0.000_001 })
        let directory = try XCTUnwrap(session.outputDirectory)
        let records = try ModelEvaluations.read(directory: directory).flatMap(\.records)
        XCTAssertEqual(records.count, 9)
        XCTAssertTrue(records.allSatisfy { $0.identity.skillFingerprint?.count == 64 })
        XCTAssertTrue(records.first { $0.identity.task == "personal-v1/language:ru" }?.passed == true)
        XCTAssertTrue(records.first { $0.identity.task == "personal-v1/tool-call" }?.passed == false)
        XCTAssertTrue(records.filter { $0.identity.task != "personal-v1/language:ru" }.allSatisfy { !$0.passed })
        XCTAssertFalse(records.contains { $0.failureReason?.contains("does not belong to this chat store") == true })
    }
}
