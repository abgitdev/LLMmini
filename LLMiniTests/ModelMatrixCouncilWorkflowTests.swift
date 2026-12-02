import Foundation
import CryptoKit
import SwiftData
import XCTest

@testable import LLMini

/// Real weights and production ChatController; this is NOT installed-UI evidence.
/// Opt in with LLMINI_PHYSICAL_COUNCIL_WORKFLOW=1, LLMINI_MATRIX_EXCLUSIVE_HOST=1,
/// and exactly one LLMINI_MATRIX_MODELS=agents|muse|nemotron|ornith|qwen.
/// Optional LLMINI_MATRIX_WORKFLOW_GROUP selects all (the default),
/// council-no-folder, council-folder, agent-read-continuity, or the separate
/// chat-read-continuity canary. The existing two Agent continuity scenarios
/// always run together; the canary changes ordinary Chat to Agent and back.
/// Package overrides match PhysicalCapabilityMatrixTests:
/// LLMINI_MATRIX_<MODEL_ID_UPPERCASE>_PACKAGE, otherwise checkout/models/<name>.
/// Run serially, with the installed app closed, and enable Xcode test timeouts.
/// Cooperative cancellation cannot forcibly preempt a stalled native Metal call.
final class ModelMatrixCouncilWorkflowTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    func testWorkflowSelectionRequiresExplicitExclusiveSingleModel() throws {
        XCTAssertNil(try WorkflowSelection.parse([:]))
        let base = [
            "LLMINI_PHYSICAL_COUNCIL_WORKFLOW": "1",
            "LLMINI_MATRIX_EXCLUSIVE_HOST": "1",
            "LLMINI_MATRIX_MODELS": "muse",
        ]
        XCTAssertEqual(try WorkflowSelection.parse(base)?.model, .muse)
        for (key, value) in [
            ("LLMINI_PHYSICAL_COUNCIL_WORKFLOW", "yes"),
            ("LLMINI_MATRIX_EXCLUSIVE_HOST", "0"),
            ("LLMINI_MATRIX_MODELS", ""),
            ("LLMINI_MATRIX_MODELS", "qwen,muse"),
            ("LLMINI_MATRIX_MODELS", "unknown"),
            ("LLMINI_MATRIX_WORKFLOW_TIMEOUT_SECONDS", "0"),
            ("LLMINI_MATRIX_WORKFLOW_TIMEOUT_SECONDS", "unbounded"),
        ] {
            var environment = base
            environment[key] = value
            XCTAssertThrowsError(try WorkflowSelection.parse(environment), key)
        }
        var missing = base
        missing.removeValue(forKey: "LLMINI_MATRIX_MODELS")
        XCTAssertThrowsError(try WorkflowSelection.parse(missing))
    }

    @MainActor
    func testExclusiveWorkflowDrainWaitsForFinishingOwnerBeforeNextCaseOrUnload() async throws {
        for unload in [false, true] {
            let engine = LLMEngine()
            let metadata = DiscoveredModel(inspection: ModelPackageInspection(
                canonicalURL: TestFixtureDirectory.root.appendingPathComponent("unopened-workflow-join-model"),
                format: .mlxSafetensors, architecture: "qwen3", kind: .llm, capabilities: .unknown,
                weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [],
                preOpensThinking: false, directEntryCount: 1, isModelPackage: true
            ))
            // Metadata only: no package is opened and no decoder is run.
            engine._installLoadedMetadataForTesting(metadata, tokensPerSecond: 1, simulatesLoadedContainer: true)
            let supervisor = RunSupervisor()
            let runtime = RuntimeCoordinator(engine: engine, runSupervisor: supervisor)
            let controller = ChatController(persistence: ChatPersistenceCoordinator(contexts: []))
            let cleanupStarted = WorkflowCleanupGate()
            let releaseCleanup = WorkflowCleanupGate()
            let cleanupExited = WorkflowCleanupGate()
            let drainStarted = WorkflowCleanupGate()
            let drainFinished = WorkflowCleanupGate()
            let first = try runtime.startRun(operation: { _ in }, cleanup: { _, _ in
                cleanupStarted.open()
                await releaseCleanup.wait()
                cleanupExited.open()
            })
            await cleanupStarted.wait()
            defer { releaseCleanup.open() }
            XCTAssertEqual(supervisor.state, .finishing(first.id))
            XCTAssertFalse(controller.isGenerating, "Exercise a supervisor tail with no retained controller handle")
            XCTAssertTrue(engine.isModelLoaded)
            let drainer = Task { @MainActor in
                drainStarted.open()
                try await Self.drainExclusiveWorkflowRuntime(controller: controller, runtime: runtime, unload: unload)
                XCTAssertTrue(cleanupExited.isOpen, "The harness cannot return before the held cleanup exits")
                drainFinished.open()
            }
            await drainStarted.wait()
            // Yield only to schedule the drainer. The oracle is the actual
            // transition latch, not elapsed time or an assumed sleep interval.
            // A former early-return helper never acquires it and must fail.
            var observedDrainLatch = false
            for _ in 0..<1_024 {
                if drainFinished.isOpen { break }
                do {
                    _ = try supervisor.start(operation: { _ in XCTFail("A next case entered before cleanup joined") })
                    XCTFail("The held finishing owner lost its slot")
                    break
                } catch {
                    if error as? RunSupervisor.StartError == .transitionInProgress {
                        observedDrainLatch = true
                        break
                    }
                    XCTAssertEqual(error as? RunSupervisor.StartError, .alreadyRunning)
                }
                await Task.yield()
            }
            XCTAssertTrue(observedDrainLatch, "The canonical drain must own the transition before cleanup release")
            XCTAssertFalse(drainFinished.isOpen)
            XCTAssertFalse(cleanupExited.isOpen)
            XCTAssertTrue(engine.isModelLoaded, "Unload cannot pass the still-held cleanup gate")
            XCTAssertThrowsError(try supervisor.start(operation: { _ in })) {
                XCTAssertEqual($0 as? RunSupervisor.StartError, .transitionInProgress)
            }
            releaseCleanup.open()
            try await drainer.value
            let firstOutcome = try await runtime.wait(for: first)
            XCTAssertEqual(firstOutcome, .completed, "Joining finishing work must not relabel it as cancelled")
            XCTAssertTrue(drainFinished.isOpen)
            XCTAssertEqual(supervisor.state, .idle)
            XCTAssertFalse(runtime.runtimeOperationActive)
            XCTAssertEqual(engine.isModelLoaded, !unload)
            let next = try runtime.startRun(operation: { _ in
                XCTAssertTrue(cleanupExited.isOpen)
            })
            let nextOutcome = try await runtime.wait(for: next)
            XCTAssertEqual(nextOutcome, .completed)
            try await runtime.unload()
        }
    }

    func testWorkflowFinalOracleAllowsOnlyClosedReasoningAndExactVisibleAnswer() throws {
        for raw in ["MARKER", "<think>Private analysis.</think>\nMARKER", "Implicit private analysis.</think>\nMARKER"] {
            XCTAssertNoThrow(try Self.validateFinalAnswer(raw: raw, stored: raw, expected: "MARKER"))
        }
        for raw in [
            "<think>Unfinished analysis: MARKER",
            "Preface: MARKER",
            "<think>Private analysis.</think>\nHere is the answer: MARKER",
            "<think>MARKER</think>WRONG",
            "<think>Closed.</think><think>Still reasoning: MARKER",
            "<think>Closed.</think>MARKER<|end|>",
        ] {
            XCTAssertThrowsError(try Self.validateFinalAnswer(raw: raw, stored: raw, expected: "MARKER"))
        }
        XCTAssertThrowsError(try Self.validateFinalAnswer(
            raw: "MARKER", stored: "Earlier tool narration", expected: "MARKER"
        ))
    }

    func testWorkflowGroupSelectionIsClosedAndKeepsReadContinuityPaired() throws {
        let base = [
            "LLMINI_PHYSICAL_COUNCIL_WORKFLOW": "1",
            "LLMINI_MATRIX_EXCLUSIVE_HOST": "1",
            "LLMINI_MATRIX_MODELS": "muse",
        ]
        let allIDs = [
            "council.no-folder", "council.folder-agent-read-only",
            "agent.required-read", "agent.ordinary-new-run",
        ]
        let defaultSelection = try XCTUnwrap(WorkflowSelection.parse(base))
        XCTAssertEqual(defaultSelection.group, .all)
        XCTAssertEqual(defaultSelection.group.scenarioIDs, allIDs)
        XCTAssertEqual(defaultSelection.caseSeconds, 900)
        let expected: [(WorkflowGroup, [String])] = [
            (.all, allIDs),
            (.councilNoFolder, [allIDs[0]]),
            (.councilFolder, [allIDs[1]]),
            (.agentReadContinuity, Array(allIDs.suffix(2))),
            (.chatReadContinuity, ["chat.initial", "agent.required-read", "chat.after-read"]),
        ]
        XCTAssertEqual(WorkflowGroup.allCases.count, expected.count)
        for (group, ids) in expected {
            var environment = base
            environment["LLMINI_MATRIX_WORKFLOW_GROUP"] = group.rawValue
            let selection = try XCTUnwrap(WorkflowSelection.parse(environment))
            XCTAssertEqual(selection.group, group)
            XCTAssertEqual(selection.group.scenarioIDs, ids)
            XCTAssertEqual(selection.caseSeconds, defaultSelection.caseSeconds)
            if group != .chatReadContinuity {
                XCTAssertEqual(ids.contains("agent.required-read"), ids.contains("agent.ordinary-new-run"))
            }
        }
        for invalid in [
            "", "unknown", "ALL", " all", "all ", "all\n", "all,all",
            "council-no-folder,council-folder", "agent.required-read",
            "agent.ordinary-new-run", "agent-read-continuity,agent-read-continuity",
            "chat.initial", "chat.after-read", "chat-read-continuity,all",
        ] {
            var environment = base
            environment["LLMINI_MATRIX_WORKFLOW_GROUP"] = invalid
            XCTAssertThrowsError(try WorkflowSelection.parse(environment), invalid)
        }
        XCTAssertNil(try WorkflowSelection.parse([
            "LLMINI_MATRIX_WORKFLOW_GROUP": "agent-read-continuity",
        ]))
    }

    func testWorkflowGroupCompletionRequiresExactOrderedPassingRows() {
        for group in WorkflowGroup.allCases {
            let passingRows = group.scenarioIDs.map { id in
                var row = WorkflowScenario(id: id, prompt: "Oracle fixture")
                row.passed = true
                return row
            }
            XCTAssertTrue(group.hasPassingCoverage(passingRows), group.rawValue)
            XCTAssertFalse(group.hasPassingCoverage([]), group.rawValue)
            XCTAssertFalse(group.hasPassingCoverage(Array(passingRows.dropLast())), group.rawValue)
            XCTAssertFalse(group.hasPassingCoverage(passingRows + [passingRows[0]]), group.rawValue)
            var failedRows = passingRows
            failedRows[0].passed = false
            XCTAssertFalse(group.hasPassingCoverage(failedRows), group.rawValue)
            var unexpectedRows = passingRows
            unexpectedRows[0] = WorkflowScenario(id: "unselected-or-unknown", prompt: "Oracle fixture", passed: true)
            XCTAssertFalse(group.hasPassingCoverage(unexpectedRows), group.rawValue)
            if passingRows.count > 1 {
                XCTAssertFalse(group.hasPassingCoverage(Array(passingRows.reversed())), group.rawValue)
            }
        }
    }

    func testWorkflowReportSerializesScopeAndNeverPromotesSubsetToFullWorkflow() throws {
        for group in WorkflowGroup.allCases {
            var report = WorkflowReport(model: "muse", fixture: "/synthetic-fixture", group: group)
            report.scenarios = group.scenarioIDs.map { id in
                WorkflowScenario(id: id, prompt: "Oracle fixture", passed: true)
            }
            report.completed = true
            report.unloaded = true
            report.fixtureUnchanged = true
            report.finalize(hasFailure: false)
            XCTAssertTrue(report.passed, group.rawValue)
            XCTAssertEqual(report.fullWorkflowPassed, group == .all)
            XCTAssertEqual(
                Set(report.selectedScenarioIDs).union(report.notSelectedScenarioIDs),
                Set(WorkflowGroup.availableScenarioIDs)
            )
            XCTAssertTrue(Set(report.selectedScenarioIDs).isDisjoint(with: report.notSelectedScenarioIDs))
            XCTAssertEqual(report.selectedScenarioIDs.count + report.notSelectedScenarioIDs.count, WorkflowGroup.availableScenarioIDs.count)

            let data = try JSONEncoder().encode(report)
            let json = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
            XCTAssertEqual(json["selectedGroup"] as? String, group.rawValue)
            XCTAssertEqual(json["selectedScenarioIDs"] as? [String], group.scenarioIDs)
            XCTAssertEqual(json["notSelectedScenarioIDs"] as? [String], report.notSelectedScenarioIDs)
            XCTAssertEqual(json["fullWorkflowPassed"] as? Bool, group == .all)
            let decoded = try JSONDecoder().decode(WorkflowReport.self, from: data)
            XCTAssertEqual(decoded.selectedGroup, group)
            XCTAssertEqual(decoded.selectedScenarioIDs, group.scenarioIDs)
            XCTAssertEqual(decoded.notSelectedScenarioIDs, report.notSelectedScenarioIDs)
            XCTAssertEqual(decoded.fullWorkflowPassed, group == .all)

            report.scenarios.removeLast()
            report.finalize(hasFailure: false)
            XCTAssertFalse(report.passed, "Incomplete selected coverage: \(group.rawValue)")
            XCTAssertFalse(report.fullWorkflowPassed)
        }

        for failureKind in ["scenario-failure", "cleanup-failure", "external-failure", "not-unloaded", "fixture-changed", "incomplete"] {
            var report = WorkflowReport(model: "muse", fixture: "/synthetic-fixture", group: .all)
            report.scenarios = WorkflowGroup.all.scenarioIDs.map {
                WorkflowScenario(id: $0, prompt: "Oracle fixture", passed: true)
            }
            report.completed = failureKind != "incomplete"
            report.unloaded = failureKind != "not-unloaded"
            report.fixtureUnchanged = failureKind != "fixture-changed"
            if failureKind == "scenario-failure" { report.scenarios[0].passed = false }
            if failureKind == "cleanup-failure" { report.failure = failureKind }
            report.finalize(hasFailure: failureKind == "cleanup-failure" || failureKind == "external-failure")
            XCTAssertFalse(report.passed, failureKind)
            XCTAssertFalse(report.fullWorkflowPassed, failureKind)
        }
    }

    @MainActor
    func testWorkflowThreadsUseSupportedMuseLowAndOtherModelsOff() {
        for model in [WorkflowModel.agents, .muse, .nemotron, .ornith, .qwen] {
            let thread = makeThread(title: "Settings guard", folder: nil, council: false, model: model)
            XCTAssertEqual(thread.reasoningStrength, model == .muse ? .low : .none)
            XCTAssertEqual(thread.thinkingEnabled, model == .muse)
        }
    }

    @MainActor
    func testOrdinaryChatOracleRejectsAgentRecordsAndRetainedRuntimeState() throws {
        let record = AgentRunRecord(kind: "chat", goal: "Ordinary fixture", status: .completed)
        XCTAssertNoThrow(try Self.validateOrdinaryRecord(record))
        record.kind = "agent"
        XCTAssertThrowsError(try Self.validateOrdinaryRecord(record))
        record.kind = "chat"
        record.runtimeState = AgentRuntime.AgentState(id: record.id, task: "Old Agent obligation", maximumSteps: 1)
        XCTAssertThrowsError(try Self.validateOrdinaryRecord(record))
        record.runtimeState = nil
        record.status = .failed
        XCTAssertThrowsError(try Self.validateOrdinaryRecord(record))
    }

    @MainActor
    func testIndependentTaskCapturesFailedOrSemanticallyWrongPredecessorByExactID() throws {
        for status in [AgentRunStatus.failed, .completed] {
            let record = try makeContinuityPredecessor(status: status)
            let previous = AgentRunRecord(kind: "agent", goal: "Older task", status: .completed)
            let selected = try Self.independentTaskPredecessor([previous, record], excluding: [previous.id])
            XCTAssertTrue(selected === record)
            XCTAssertEqual(selected.id, record.id)
        }
        let record = try makeContinuityPredecessor(status: .failed)
        XCTAssertThrowsError(try Self.independentTaskPredecessor([], excluding: []))
        XCTAssertThrowsError(try Self.independentTaskPredecessor([record], excluding: [record.id]))
        let second = try makeContinuityPredecessor(status: .failed)
        XCTAssertThrowsError(try Self.independentTaskPredecessor([record, second], excluding: []))
        record.status = .running
        XCTAssertThrowsError(try Self.independentTaskPredecessor([record], excluding: []))
        record.status = .failed
        var state = try XCTUnwrap(record.runtimeState)
        state.taskContractStorage = nil
        record.runtimeState = state
        XCTAssertThrowsError(try Self.independentTaskPredecessor([record], excluding: []))
    }

    func testIndependentTaskAdmissionRequiresEveryJoinAndIsolationFactEvenAfterReadPass() throws {
        var safe = WorkflowContinuityAdmission(predecessorPassed: false)
        safe.predecessorRunID = UUID()
        safe.runtimeJoined = true
        safe.persistenceHealthy = true
        safe.predecessorPersisted = true
        safe.fixtureUnchanged = true
        safe.packageUnchanged = true
        XCTAssertEqual(try safe.requireSafe(), safe.predecessorRunID)
        for key in [\WorkflowContinuityAdmission.runtimeJoined, \.persistenceHealthy,
                    \.predecessorPersisted, \.fixtureUnchanged, \.packageUnchanged] {
            var unsafe = safe
            unsafe.predecessorPassed = true
            unsafe[keyPath: key] = false
            XCTAssertThrowsError(try unsafe.requireSafe())
        }
        safe.predecessorRunID = nil
        XCTAssertThrowsError(try safe.requireSafe())
    }

    func testIndependentAgentOracleStillRejectsReusedIDExtraGenerationAndInheritedWork() throws {
        let previous = UUID()
        let next = UUID()
        var state = AgentRuntime.AgentState(id: next, task: "Return a marker")
        XCTAssertNoThrow(try validateIndependentAgent(recordID: next, state: state, starts: 1, predecessorID: previous))
        XCTAssertThrowsError(try validateIndependentAgent(recordID: previous, state: state, starts: 1, predecessorID: previous))
        for count in [0, 2] {
            XCTAssertThrowsError(try validateIndependentAgent(recordID: next, state: state, starts: count, predecessorID: previous))
        }
        state.taskContractStorage = try AgentTaskContract(requiredReadPaths: ["workflow-marker.probe"])
        XCTAssertThrowsError(try validateIndependentAgent(recordID: next, state: state, starts: 1, predecessorID: previous))
        state.taskContractStorage = nil
        state.completionRequirements = [.test]
        XCTAssertThrowsError(try validateIndependentAgent(recordID: next, state: state, starts: 1, predecessorID: previous))
        state.completionRequirements = []
        state.toolHistory = [.init(callID: UUID(), toolName: "read_file", content: "old observation", error: nil,
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false)]
        XCTAssertThrowsError(try validateIndependentAgent(recordID: next, state: state, starts: 1, predecessorID: previous))
    }

    func testMixedSiblingReportRetainsFailedReadAndNeverPassesTheGroup() throws {
        var report = WorkflowReport(model: "qwen", fixture: "/synthetic-fixture", group: .agentReadContinuity)
        report.scenarios = [
            WorkflowScenario(id: "agent.required-read", prompt: "Read marker", failure: "wrong marker"),
            WorkflowScenario(id: "agent.ordinary-new-run", prompt: "Independent marker", passed: true, persistedFinalMatched: true)
        ]
        report.failure = "wrong marker"
        report.unloaded = true
        report.fixtureUnchanged = true
        report.cleanupJoined = true
        report.finalize(hasFailure: true)
        let decoded = try JSONDecoder().decode(WorkflowReport.self, from: JSONEncoder().encode(report))
        XCTAssertFalse(decoded.passed)
        XCTAssertFalse(decoded.fullWorkflowPassed)
        XCTAssertEqual(decoded.allSelectedScenariosAttempted, true)
        XCTAssertEqual(decoded.scenarios.map(\.passed), [false, true])
        XCTAssertEqual(decoded.scenarios.first?.failure, "wrong marker")
        report.scenarios.removeLast()
        report.finalize(hasFailure: true)
        XCTAssertEqual(report.allSelectedScenariosAttempted, false)
        XCTAssertEqual(report.scenarios.map(\.id), ["agent.required-read"])
    }

    @MainActor
    private func makeContinuityPredecessor(status: AgentRunStatus) throws -> AgentRunRecord {
        let record = AgentRunRecord(kind: "agent", goal: "Read the owned probe", status: status)
        var state = AgentRuntime.AgentState(id: record.id, task: record.goal)
        state.taskContractStorage = try AgentTaskContract(requiredReadPaths: ["workflow-marker.probe"])
        state.phase = status == .completed ? .finished : .failed
        state.finalAnswer = "incorrect marker remains recorded"
        record.runtimeState = state
        return record
    }

    @MainActor
    func testPhysicalSelectedModelCouncilAndReadContinuity() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let selection = try WorkflowSelection.parse(environment) else {
            throw XCTSkip("Opt in with LLMINI_PHYSICAL_COUNCIL_WORKFLOW=1 and exclusive single-model selection")
        }
        executionTimeAllowance = TimeInterval(selection.group.scenarioIDs.count * selection.caseSeconds + 600)
        let artifacts = TestFixtureDirectory.root.appendingPathComponent(
            "LLMini-CouncilWorkflow-\(selection.model.rawValue)-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: artifacts, withIntermediateDirectories: false)
        let fixture = artifacts.appendingPathComponent("fixture", isDirectory: true)
        try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: false)
        let readMarker = "READ-" + UUID().uuidString.uppercased()
        let plainMarker = "PLAIN-" + UUID().uuidString.uppercased()
        let folderMarker = "FOLDER-" + UUID().uuidString.uppercased()
        let fixtureBytes = [
            "README.md": Data("Project label: Birch Workshop\nRetention code: \(folderMarker)\n".utf8),
            // .probe is intentionally excluded from automatic Folder contents.
            "workflow-marker.probe": Data((readMarker + "\n").utf8),
        ]
        for (name, data) in fixtureBytes { try data.write(to: fixture.appendingPathComponent(name)) }
        let container = try TemporaryChatStore.makeContainer()
        let persistence = ModelContext(container)
        let owner = ChatPersistenceCoordinator(contexts: [persistence])
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        runtime.chatAccess = owner
        let controller = ChatController(persistence: owner)
        var threads: [ChatThread] = []
        var report = WorkflowReport(model: selection.model.rawValue, fixture: fixture.path, group: selection.group)
        report.fixtureHashes = fixtureBytes.mapValues(Self.sha256)
        var failure: Error?
        do {
            let package = try selection.model.packageURL(environment: environment)
            let inspection = try await ModelPackageProbe.probe(at: package)
            try require(inspection.isLoadable, "selected-package-incompatible: \(inspection.incompatibilityDescription)")
            try require(inspection.canonicalURL.lastPathComponent == selection.model.displayName, "selected-package-identity")
            try require(inspection.format == selection.model.format, "selected-package-format")
            report.package = inspection.canonicalURL.path
            report.architecture = inspection.architecture
            report.format = inspection.format.rawValue
            try await load(engine, model: DiscoveredModel(inspection: inspection), package: package)
            report.packageFingerprint = try await engine.revalidateLoadedModelContinuity()

            if selection.group == .all || selection.group == .councilNoFolder {
                let general = makeThread(title: "Physical Council without Folder", folder: nil, council: true, model: selection.model)
                persistence.insert(general)
                threads.append(general)
                try persistence.save()
                try await runScenario(
                    id: "council.no-folder", prompt: "Briefly answer this simple question: what is two plus two? The Chair must return only the numeral, without punctuation or explanation.",
                    expectedAnswer: "4",
                    thread: general, controller: controller, runtime: runtime, selection: selection,
                    report: &report, artifacts: artifacts, container: container
                ) { record, state, starts in
                    try self.validateCouncil(thread: general, record: record, state: state, starts: starts)
                }
            }

            if selection.group == .all || selection.group == .councilFolder {
                let folder = makeThread(title: "Physical Council with Folder and Agent", folder: fixture, council: true, model: selection.model)
                persistence.insert(folder)
                threads.append(folder)
                try persistence.save()
                try await runScenario(
                    id: "council.folder-agent-read-only", prompt: "Briefly report the project label and retention code from the supplied Folder context. The Chair must return only these two values separated by a vertical bar, with spaces around the bar. Do not use tools or change files.",
                    expectedAnswer: "Birch Workshop | \(folderMarker)",
                    thread: folder, controller: controller, runtime: runtime, selection: selection,
                    report: &report, artifacts: artifacts, container: container
                ) { record, state, starts in
                    try self.validateCouncil(thread: folder, record: record, state: state, starts: starts)
                }
            }

            if selection.group == .all || selection.group == .agentReadContinuity {
                let agent = makeThread(title: "Physical required read and ordinary follow-up", folder: fixture, council: false, model: selection.model)
                persistence.insert(agent)
                threads.append(agent)
                try persistence.save()
                let priorIDs = Set(agent.runRecords.map(\.id))
                var readFailure: Error?
                do {
                    try await runScenario(
                        id: "agent.required-read", prompt: "Use read_file to read workflow-marker.probe, start_line 1, line_count 1. Return only the marker value obtained from its successful result. Do not write files, run commands, or delegate.",
                        expectedAnswer: readMarker,
                        thread: agent, controller: controller, runtime: runtime, selection: selection,
                        report: &report, artifacts: artifacts, container: container
                    ) { _, state, starts in
                        try self.validateRequiredRead(state: state, starts: starts, marker: readMarker)
                    }
                } catch {
                    // runScenario already retained this row and its snapshot.
                    // A failed read never becomes a passing prerequisite.
                    readFailure = error
                }
                report.continuityAdmission = WorkflowContinuityAdmission(
                    predecessorPassed: report.scenarios.last?.passed == true
                )
                let readRunID: UUID
                do {
                    readRunID = try await admitIndependentAgentTask(
                        after: agent, excluding: priorIDs, controller: controller, runtime: runtime,
                        fixture: fixture, expectedBytes: fixtureBytes, container: container,
                        report: &report
                    )
                } catch {
                    report.continuityAdmission?.failure = String(describing: error)
                    // No ordinary row is created when admission is unsafe.
                    throw readFailure ?? error
                }
                do {
                    try await runScenario(
                        id: "agent.ordinary-new-run", prompt: "This is a new independent task. Return exactly \(plainMarker) and nothing else. No tools are needed.",
                        expectedAnswer: plainMarker,
                        thread: agent, controller: controller, runtime: runtime, selection: selection,
                        report: &report, artifacts: artifacts, container: container
                    ) { record, state, starts in
                        try self.validateIndependentAgent(recordID: record.id, state: state,
                            starts: starts, predecessorID: readRunID)
                    }
                } catch { throw readFailure ?? error }
                // The first sibling's failure remains the group's failure even
                // if the independent ordinary task completed successfully.
                if let readFailure { throw readFailure }

            }
            if selection.group == .chatReadContinuity {
                let chat = makeThread(title: "Physical Chat to Agent and back", folder: nil, council: false, model: selection.model)
                chat.kvCacheMode = .off
                persistence.insert(chat)
                threads.append(chat)
                try persistence.save()
                let initialMarker = "INITIAL-" + UUID().uuidString.uppercased()
                let initialRunID = try await runOrdinaryScenario(
                    id: "chat.initial", prompt: "Return exactly \(initialMarker) and nothing else. No tools are needed.",
                    expectedAnswer: initialMarker, thread: chat, controller: controller, runtime: runtime,
                    selection: selection, report: &report, artifacts: artifacts, container: container
                )
                let session = try owner.session(for: persistence, operation: "physical Chat to Agent")
                try session.update(chat) {
                    $0.projectPath = fixture.path
                    $0.projectContextEnabled = true
                    $0.agentMode = true
                    $0.workspaceAccessMode = .trustReads
                    $0.contextTokens = 0
                }
                try session.save(operation: "physical Chat to Agent")
                runtime.invalidateSession(for: chat.runtimeDescriptor)
                var readRunID: UUID?
                try await runScenario(
                    id: "agent.required-read", prompt: "Use read_file to read workflow-marker.probe, start_line 1, line_count 1. Return only the marker value obtained from its successful result. Do not write files, run commands, or delegate.",
                    expectedAnswer: readMarker, thread: chat, controller: controller, runtime: runtime,
                    selection: selection, report: &report, artifacts: artifacts, container: container
                ) { record, state, starts in
                    try self.validateRequiredRead(state: state, starts: starts, marker: readMarker)
                    try self.require(record.id != initialRunID, "Agent-reused-ordinary-run")
                    readRunID = record.id
                }
                let retainedMessages = Set(chat.messages.map(\.persistentModelID))
                try session.update(chat) {
                    $0.projectPath = nil
                    $0.projectContextEnabled = false
                    $0.agentMode = false
                    $0.workspaceAccessMode = .askEveryTime
                    $0.contextTokens = 0
                }
                try session.save(operation: "physical Agent to Chat")
                runtime.invalidateSession(for: chat.runtimeDescriptor)
                let finalRunID = try await runOrdinaryScenario(
                    id: "chat.after-read", prompt: "This is a new independent task. Return exactly \(plainMarker) and nothing else. No tools are needed.",
                    expectedAnswer: plainMarker, thread: chat, controller: controller, runtime: runtime,
                    selection: selection, report: &report, artifacts: artifacts, container: container
                )
                try require(finalRunID != initialRunID && finalRunID != readRunID, "Chat-reused-prior-run")
                try require(retainedMessages.isSubset(of: Set(chat.messages.map(\.persistentModelID))), "mode-change-erased-retained-history")
            }
            let continuityMatches = try await engineFingerprintMatches(engine, expected: report.packageFingerprint)
            try require(continuityMatches, "package-continuity-after-workflows")
            try require(selection.group.hasPassingCoverage(report.scenarios), "selected-scenario-coverage-incomplete")
            report.completed = true
        } catch {
            failure = error
            report.failure = String(describing: error)
        }
        // Keep every fixture/report, including failures; no diagnostic is
        // erased by a defer. A forced native timeout may require host cleanup.
        report.cleanupJoined = false
        do {
            try await Self.drainExclusiveWorkflowRuntime(controller: controller, runtime: runtime, unload: true)
            report.cleanupJoined = !controller.isGenerating && controller.pendingApproval == nil
                && !runtime.runSupervisor.hasActiveRun && !runtime.runtimeOperationActive
            try require(report.cleanupJoined == true, "workflow-cleanup-not-joined")
            let names = try FileManager.default.contentsOfDirectory(atPath: fixture.path)
            try require(Set(names) == Set(fixtureBytes.keys), "fixture-file-set-changed")
            let policy = WorkspacePathPolicy(rootURL: fixture)
            for (name, expected) in fixtureBytes {
                let actual = try policy.readFile(at: name, maximumBytes: 8 * 1_024)
                report.finalFixtureHashes[name] = Self.sha256(actual.data)
                try require(!actual.isTruncated && actual.data == expected, "fixture-bytes-changed: \(name)")
            }
            report.fixtureUnchanged = true
        } catch {
            failure = failure ?? error
            report.failure = report.failure ?? String(describing: error)
            report.cleanupFailure = String(describing: error)
        }
        report.unloaded = !engine.isModelLoaded
        report.threads = threads.map(snapshot)
        report.finalize(hasFailure: failure != nil)
        try writeAndAttach(report, artifacts: artifacts, name: "physical-controller-workflow-final")
        XCTAssertTrue(report.passed, "\(report.failure ?? "incomplete workflow"); evidence retained at \(artifacts.path)")
    }

    /// This harness owns the whole isolated runtime. A controller-level Stop
    /// or Pause is only a request for its captured handle, not a global drain.
    @MainActor
    private static func drainExclusiveWorkflowRuntime(
        controller: ChatController, runtime: RuntimeCoordinator, unload: Bool
    ) async throws {
        if unload {
            await controller.pauseAndWait(using: runtime)
            // Runtime unload holds the supervisor's transition latch until the
            // owned operation/cleanup have joined and the engine has unloaded.
            try await runtime.unload()
        } else {
            await controller.stopAndWait(using: runtime)
            // A released controller handle must not skip the supervisor's tail
            // before admission of the next independent case in this fixture.
            try await runtime.cancelCurrentRunAndWait()
            await runtime.engine.generationFinished()
        }
    }

    @MainActor
    private func load(_ engine: LLMEngine, model: DiscoveredModel, package: URL) async throws {
        var result: Bool?
        let worker = Task { @MainActor in result = await engine.load(model, from: package) }
        defer { worker.cancel() }
        let deadline = Date().addingTimeInterval(300)
        while result == nil && Date() < deadline {
            try await Task.sleep(for: .milliseconds(250))
        }
        guard result != nil else {
            worker.cancel()
            await engine.unload()
            await worker.value
            throw WorkflowFailure("model-load-deadline")
        }
        await worker.value
        try require(result == true && engine.isModelLoaded, "production-model-load: \(engine.errorMessage ?? "unknown")")
    }

    @MainActor
    private func engineFingerprintMatches(_ engine: LLMEngine, expected: String?) async throws -> Bool {
        try await engine.revalidateLoadedModelContinuity() == expected
    }

    @MainActor
    private func makeThread(title: String, folder: URL?, council: Bool, model: WorkflowModel) -> ChatThread {
        let thread = ChatThread(title: title)
        thread.agentMode = folder != nil
        thread.councilEnabled = council
        thread.projectContextEnabled = folder != nil
        thread.projectPath = folder?.path
        thread.workspaceAccessMode = .trustReads
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        // Muse has no supported Off setting. The setter also updates the
        // thinking flag, so one explicit model-supported choice is sufficient.
        thread.reasoningStrength = model == .muse ? .low : .none
        thread.temperature = 0
        thread.topP = 1
        thread.maxTokens = 768
        return thread
    }

    @MainActor
    private func runScenario(
        id: String, prompt: String, expectedAnswer: String, thread: ChatThread, controller: ChatController,
        runtime: RuntimeCoordinator, selection: WorkflowSelection,
        report: inout WorkflowReport, artifacts: URL, container: ModelContainer,
        validate: (AgentRunRecord, AgentRuntime.AgentState, Int) throws -> Void
    ) async throws {
        let startedAt = Date()
        let oldIDs = Set(thread.runRecords.map(\.id))
        let oldMessageIDs = Set(thread.messages.map(\.persistentModelID))
        let initialStarts = runtime.engine._generationStreamStartCountForTesting
        var row = WorkflowScenario(id: id, prompt: prompt)
        do {
            try require(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime), "controller-rejected-send")
            let deadline = startedAt.addingTimeInterval(TimeInterval(selection.caseSeconds))
            // The controller can publish its saved answer while the supervisor
            // still owns the returning cleanup task. Both owners must finish.
            while controller.isActive(thread: thread) || runtime.runSupervisor.state != .idle {
                try require(controller.pendingApproval == nil, "unexpected-approval-required")
                try require(Date() < deadline, "scenario-deadline")
                try await Task.sleep(for: .milliseconds(250))
            }
            try require(controller.agentPersistenceWarning == nil, "persistence-warning")
            let records = thread.runRecords.filter { $0.kind == "agent" && !oldIDs.contains($0.id) }
            try require(records.count == 1, "parent-record-count")
            guard let record = records.first, let state = record.runtimeState else {
                throw WorkflowFailure("missing-durable-state")
            }
            try require(record.status == .completed && state.phase == .finished && state.stopReason == .success, "run-not-completed: \(record.lastError ?? record.status.rawValue)")
            try require(state.mutationReceipts.isEmpty, "unexpected-mutation")
            let newMessages = thread.sortedMessages.filter { !oldMessageIDs.contains($0.persistentModelID) }
            guard let final = newMessages.last(where: { !$0.isUser && !$0.isTool }),
                  let answer = state.finalAnswer else { throw WorkflowFailure("missing-final-answer") }
            try Self.validateFinalAnswer(raw: answer, stored: final.content, expected: expectedAnswer)
            let starts = runtime.engine._generationStreamStartCountForTesting - initialStarts
            try validate(record, state, starts)
            let verification = ModelContext(container)
            guard let savedRun = try verification.fetch(FetchDescriptor<AgentRunRecord>()).first(where: { $0.id == record.id }),
                  let savedFinal = try verification.fetch(FetchDescriptor<StoredMessage>()).first(where: { $0.persistentModelID == final.persistentModelID }) else {
                throw WorkflowFailure("final-records-not-saved")
            }
            try require(savedRun.status == .completed && savedRun.runtimeState?.finalAnswer == answer && savedFinal.content == answer, "fresh-persistence-context-final-mismatch")
            row.persistedFinalMatched = true
            row.passed = true
        } catch {
            row.failure = String(describing: error)
        }
        row.durationSeconds = Date().timeIntervalSince(startedAt)
        row.actualModelStreamStarts = runtime.engine._generationStreamStartCountForTesting - initialStarts
        row.thread = snapshot(thread)
        report.scenarios.append(row)
        try writeAndAttach(report, artifacts: artifacts, name: "physical-controller-\(id)")
        if !row.passed { throw WorkflowFailure(row.failure ?? "scenario-failed") }
    }

    @MainActor
    private func runOrdinaryScenario(
        id: String, prompt: String, expectedAnswer: String, thread: ChatThread, controller: ChatController,
        runtime: RuntimeCoordinator, selection: WorkflowSelection,
        report: inout WorkflowReport, artifacts: URL, container: ModelContainer
    ) async throws -> UUID {
        let startedAt = Date()
        let oldIDs = Set(thread.runRecords.map(\.id))
        let oldMessageIDs = Set(thread.messages.map(\.persistentModelID))
        let initialStarts = runtime.engine._generationStreamStartCountForTesting
        var row = WorkflowScenario(id: id, prompt: prompt)
        var completedRunID: UUID?
        do {
            try require(!thread.agentMode && !thread.councilEnabled && !thread.projectContextEnabled
                        && thread.projectPath == nil, "ordinary-chat-modes-not-cleared")
            try require(controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime), "controller-rejected-ordinary-send")
            let deadline = startedAt.addingTimeInterval(TimeInterval(selection.caseSeconds))
            while controller.isActive(thread: thread) || runtime.runSupervisor.state != .idle {
                try require(controller.pendingApproval == nil, "ordinary-chat-requested-approval")
                try require(Date() < deadline, "ordinary-chat-deadline")
                try await Task.sleep(for: .milliseconds(250))
            }
            try require(controller.pendingApproval == nil && controller.agentPersistenceWarning == nil, "ordinary-chat-approval-or-persistence-warning")
            let records = thread.runRecords.filter { !oldIDs.contains($0.id) }
            guard records.count == 1, let record = records.first else { throw WorkflowFailure("ordinary-chat-record-count") }
            try Self.validateOrdinaryRecord(record)
            let messages = thread.sortedMessages.filter { !oldMessageIDs.contains($0.persistentModelID) }
            try require(messages.allSatisfy { !$0.isTool }, "ordinary-chat-used-tools")
            guard let final = messages.last(where: { !$0.isUser && !$0.isTool }) else { throw WorkflowFailure("ordinary-chat-missing-final") }
            try Self.validateFinalAnswer(raw: final.content, stored: final.content, expected: expectedAnswer)
            // The existing counter excludes MLX's ordinary ChatSession path.
            // GGUF ordinary Chat does use the counted generation stream.
            if runtime.engine.isGGUFLoaded {
                try require(runtime.engine._generationStreamStartCountForTesting - initialStarts == 1, "ordinary-GGUF-extra-generations")
            }
            let verification = ModelContext(container)
            guard let savedRun = try verification.fetch(FetchDescriptor<AgentRunRecord>()).first(where: { $0.id == record.id }),
                  let savedFinal = try verification.fetch(FetchDescriptor<StoredMessage>()).first(where: { $0.persistentModelID == final.persistentModelID }) else {
                throw WorkflowFailure("ordinary-final-records-not-saved")
            }
            try Self.validateOrdinaryRecord(savedRun)
            try require(savedFinal.content == final.content, "ordinary-fresh-persistence-final-mismatch")
            row.persistedFinalMatched = true
            row.passed = true
            completedRunID = record.id
        } catch {
            row.failure = String(describing: error)
        }
        row.durationSeconds = Date().timeIntervalSince(startedAt)
        row.actualModelStreamStarts = runtime.engine._generationStreamStartCountForTesting - initialStarts
        row.thread = snapshot(thread)
        report.scenarios.append(row)
        try writeAndAttach(report, artifacts: artifacts, name: "physical-controller-\(id)")
        guard row.passed, let completedRunID else { throw WorkflowFailure(row.failure ?? "ordinary-scenario-failed") }
        return completedRunID
    }

    @MainActor
    private static func validateOrdinaryRecord(_ record: AgentRunRecord) throws {
        guard record.status == .completed, record.kind == "chat", record.runtimeStateData == nil else {
            throw WorkflowFailure("ordinary-chat-reused-Agent-state-or-did-not-complete")
        }
    }

    @MainActor
    private func admitIndependentAgentTask(
        after thread: ChatThread, excluding priorIDs: Set<UUID>,
        controller: ChatController, runtime: RuntimeCoordinator,
        fixture: URL, expectedBytes: [String: Data], container: ModelContainer,
        report: inout WorkflowReport
    ) async throws -> UUID {
        try await Self.drainExclusiveWorkflowRuntime(controller: controller, runtime: runtime, unload: false)
        try Task.checkCancellation()
        report.continuityAdmission?.runtimeJoined = !controller.isGenerating
            && !controller.isActive(thread: thread) && controller.pendingApproval == nil
            && runtime.runSupervisor.state == .idle && !runtime.runtimeOperationActive
            && runtime.engine.phase != .generating && runtime.engine.phase != .loading
        report.continuityAdmission?.persistenceHealthy = controller.agentPersistenceWarning == nil
        try require(report.continuityAdmission?.runtimeJoined == true
            && report.continuityAdmission?.persistenceHealthy == true, "ordinary-runtime-not-clean")
        let predecessor = try Self.independentTaskPredecessor(thread.runRecords, excluding: priorIDs)
        report.continuityAdmission?.predecessorRunID = predecessor.id
        report.continuityAdmission?.predecessorStatus = predecessor.status.rawValue
        let verification = ModelContext(container)
        verification.autosaveEnabled = false
        let saved = try verification.fetch(FetchDescriptor<AgentRunRecord>()).first { $0.id == predecessor.id }
        report.continuityAdmission?.predecessorPersisted = saved?.status == predecessor.status
            && saved?.runtimeState == predecessor.runtimeState
        let policy = try WorkspacePathPolicy(rootURL: fixture)
        let names = try FileManager.default.contentsOfDirectory(atPath: fixture.path)
        var unchanged = Set(names) == Set(expectedBytes.keys)
        for (name, bytes) in expectedBytes {
            let actual = try policy.readFile(at: name, maximumBytes: 8 * 1_024)
            unchanged = unchanged && !actual.isTruncated && actual.data == bytes
        }
        report.continuityAdmission?.fixtureUnchanged = unchanged
        let samePackage = try await engineFingerprintMatches(runtime.engine, expected: report.packageFingerprint)
        report.continuityAdmission?.packageUnchanged = runtime.engine.isModelLoaded && samePackage
        return try XCTUnwrap(report.continuityAdmission).requireSafe()
    }

    @MainActor
    private static func independentTaskPredecessor(
        _ records: [AgentRunRecord], excluding priorIDs: Set<UUID>
    ) throws -> AgentRunRecord {
        let newRecords = records.filter { !priorIDs.contains($0.id) }
        let ended: Set<AgentRunStatus> = [.completed, .failed, .cancelled, .pausedByUser, .pausedResumable, .pausedForContext]
        guard newRecords.count == 1, let record = newRecords.first,
              record.kind == "agent", record.parentRunIdentifier == nil, ended.contains(record.status),
              let state = record.runtimeState, state.id == record.id,
              state.taskContract?.requiredReadPaths == ["workflow-marker.probe"],
              state.mutationReceipts.isEmpty,
              AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: state) == nil else {
            throw WorkflowFailure("ordinary-predecessor-missing-ambiguous-or-unsafe")
        }
        return record
    }

    private func validateIndependentAgent(
        recordID: UUID, state: AgentRuntime.AgentState, starts: Int, predecessorID: UUID
    ) throws {
        try require(recordID != predecessorID, "ordinary-follow-up-reused-prior-run")
        try require(starts == 1, "ordinary-answer-extra-generations")
        try require(state.taskContract?.requiredReadPaths == nil, "read-obligation-carried-over")
        try require(state.completionRequirements.isEmpty, "ordinary-task-has-completion-obligations")
        try require(state.toolHistory.isEmpty && state.verifiedRequiredReadPaths.isEmpty, "ordinary-task-used-or-inherited-tools")
    }

    private func validateRequiredRead(state: AgentRuntime.AgentState, starts: Int, marker: String) throws {
        try require(starts >= 2, "required-read-needs-model-and-synthesis")
        try require(state.taskContract?.requiredReadPaths == ["workflow-marker.probe"], "required-read-not-frozen")
        try require(state.verifiedRequiredReadPaths == ["workflow-marker.probe"], "required-read-not-proved")
        try require(state.requiredReadReceiptsStorage?.count == 1, "required-read-receipt-count")
        try require(state.toolHistory.count == 1 && state.toolHistory.first?.toolName == "read_file", "required-read-tool-count")
        try require(!state.contextState.originalTask.contains(marker), "marker-leaked-into-explicit-prompt")
    }

    @MainActor
    private func validateCouncil(thread: ChatThread, record: AgentRunRecord, state: AgentRuntime.AgentState, starts: Int) throws {
        try require(starts == 3, "council-must-use-exactly-three-real-model-streams")
        let children = thread.runRecords.filter { $0.kind == "subagent" }
        try require(children.count == 3 && children.allSatisfy { $0.status == .completed && $0.runtimeState?.phase == .finished }, "three-completed-council-roles-required")
        try require(Set(children.map(\.id)).count == 3, "council-role-identity")
        try require(children.allSatisfy { $0.runtimeState?.toolHistory.isEmpty == true && $0.runtimeState?.mutationReceipts.isEmpty == true }, "answer-only-council-child-used-tools")
        try require(state.toolHistory.count == 1 && state.toolHistory.first?.toolName == CouncilToolProvider.toolName && state.toolHistory.first?.succeeded == true, "single-parent-council-receipt-required")
        let cards = thread.sortedMessages.filter { $0.isTool && $0.toolName == CouncilToolProvider.toolName }
        try require(cards.count == 1, "single-compact-council-card-required")
        guard let receipt = state.councilReviewReceipt, let result = receipt.result,
              let chair = CouncilToolProvider.chairAnswer(from: result.content, chairName: state.councilConfiguration?.chair.name ?? "Synthesis Chair") else {
            throw WorkflowFailure("missing-chair-receipt")
        }
        try require(state.finalAnswer == chair, "parent-final-is-not-exact-chair-answer")
        try require(state.completionRequirements.isEmpty, "answer-only-council-has-work-obligation")
        try require(thread.sortedMessages.filter { $0.isTool }.count == 1, "unexpected-visible-child-or-parent-tools")
    }

    @MainActor
    private func snapshot(_ thread: ChatThread) -> WorkflowThread {
        WorkflowThread(
            title: thread.title,
            configuredThinking: thread.thinkingEnabled,
            configuredReasoningStrength: thread.reasoningStrength.rawValue,
            runs: thread.runRecords.prefix(16).map { .init(
                id: $0.id.uuidString, kind: $0.kind, status: $0.status.rawValue,
                parentID: $0.parentRunIdentifier, state: $0.runtimeState
            ) },
            messages: thread.sortedMessages.prefix(32).map { .init(
                role: $0.role, tool: $0.toolName,
                content: AgentToolbox.boundedUTF8($0.content, maximumBytes: 8 * 1_024)
            ) }
        )
    }

    private func require(_ condition: Bool, _ message: String) throws {
        if !condition { throw WorkflowFailure(message) }
    }

    /// Production stores the raw presentation string in BOTH durable state
    /// and StoredMessage. Visible text and Copy use the parsed final answer;
    /// completed hidden reasoning is not answer narration or protocol leakage.
    private static func validateFinalAnswer(raw: String, stored: String, expected: String) throws {
        guard raw == stored else { throw WorkflowFailure("runtime-final-is-not-last-stored-synthesis") }
        let parsed = ThinkingParser.parse(stored)
        guard parsed.isThinkingFinished, !parsed.answer.isEmpty else {
            throw WorkflowFailure("unclean-or-empty-final-answer")
        }
        guard parsed.answer == expected else { throw WorkflowFailure("visible-and-copy-answer-not-exact") }
        for marker in ["<llmini_tool_call", "<atem:", "<|", "</think>", "<think>"] {
            guard !parsed.answer.contains(marker) else { throw WorkflowFailure("protocol-or-reasoning-in-visible-answer") }
        }
    }

    private static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private func writeAndAttach(_ report: WorkflowReport, artifacts: URL, name: String) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(report)
        try data.write(to: artifacts.appendingPathComponent(name + ".json"), options: .atomic)
        let attachment = XCTAttachment(data: data, uniformTypeIdentifier: "public.json")
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
        print("Physical controller evidence retained: \(artifacts.path)/\(name).json")
    }
}

@MainActor
private final class WorkflowCleanupGate {
    private(set) var isOpen = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    func wait() async {
        guard !isOpen else { return }
        await withCheckedContinuation { waiters.append($0) }
    }

    func open() {
        guard !isOpen else { return }
        isOpen = true
        let pending = waiters
        waiters.removeAll()
        pending.forEach { $0.resume() }
    }
}

private struct WorkflowFailure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

private enum WorkflowModel: String {
    case agents, muse, nemotron, ornith, qwen
    var displayName: String {
        switch self {
        case .agents: "Agents-A1-4B"
        case .muse: "Muse-Glimmer-30B-GGUF"
        case .nemotron: "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit"
        case .ornith: "Ornith-1.5-9B-MLX-4bit"
        case .qwen: "Qwen3.8-27B-4bit"
        }
    }
    var format: ModelPackageFormat { self == .muse ? .gguf : .mlxSafetensors }
    func packageURL(environment: [String: String]) throws -> URL {
        let key = "LLMINI_MATRIX_\(rawValue.uppercased())_PACKAGE"
        let selection: URL
        if let path = environment[key] {
            guard path.hasPrefix("/"), path == path.trimmingCharacters(in: .whitespacesAndNewlines) else {
                throw WorkflowFailure("invalid-explicit-package-path")
            }
            selection = URL(fileURLWithPath: path)
        } else {
            selection = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
                .appendingPathComponent("models").appendingPathComponent(displayName)
        }
        let root = try ModelSourceSelection.catalogRoot(for: selection)
        guard root.lastPathComponent == displayName else { throw WorkflowFailure("wrong-selected-package") }
        return root
    }
}

private enum WorkflowGroup: String, CaseIterable, Codable {
    case all
    case councilNoFolder = "council-no-folder"
    case councilFolder = "council-folder"
    case agentReadContinuity = "agent-read-continuity"
    case chatReadContinuity = "chat-read-continuity"

    static var availableScenarioIDs: [String] {
        all.scenarioIDs + ["chat.initial", "chat.after-read"]
    }

    var scenarioIDs: [String] {
        switch self {
        case .all:
            ["council.no-folder", "council.folder-agent-read-only", "agent.required-read", "agent.ordinary-new-run"]
        case .councilNoFolder:
            ["council.no-folder"]
        case .councilFolder:
            ["council.folder-agent-read-only"]
        case .agentReadContinuity:
            ["agent.required-read", "agent.ordinary-new-run"]
        case .chatReadContinuity:
            ["chat.initial", "agent.required-read", "chat.after-read"]
        }
    }

    func hasPassingCoverage(_ rows: [WorkflowScenario]) -> Bool {
        rows.map(\.id) == scenarioIDs && rows.allSatisfy(\.passed)
    }
}

private struct WorkflowSelection {
    let model: WorkflowModel
    let caseSeconds: Int
    let group: WorkflowGroup
    static func parse(_ environment: [String: String]) throws -> Self? {
        guard let enabled = environment["LLMINI_PHYSICAL_COUNCIL_WORKFLOW"] else { return nil }
        guard enabled == "1", environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let raw = environment["LLMINI_MATRIX_MODELS"], let model = WorkflowModel(rawValue: raw) else {
            throw WorkflowFailure("explicit-exclusive-single-model-selection-required")
        }
        let rawTimeout = environment["LLMINI_MATRIX_WORKFLOW_TIMEOUT_SECONDS"] ?? "900"
        guard let seconds = Int(rawTimeout), (60...1_800).contains(seconds) else {
            throw WorkflowFailure("workflow-timeout-must-be-60-through-1800-seconds")
        }
        let rawGroup = environment["LLMINI_MATRIX_WORKFLOW_GROUP"] ?? WorkflowGroup.all.rawValue
        guard let group = WorkflowGroup(rawValue: rawGroup) else {
            throw WorkflowFailure("unknown-workflow-group")
        }
        return .init(model: model, caseSeconds: seconds, group: group)
    }
}

/// Only the harness's real joined/persisted observations populate these facts.
/// Predecessor PASS is reported, but is not permission to skip the other gates.
private struct WorkflowContinuityAdmission: Codable {
    var predecessorPassed: Bool
    var predecessorRunID: UUID?
    var predecessorStatus: String?
    var runtimeJoined = false
    var persistenceHealthy = false
    var predecessorPersisted = false
    var fixtureUnchanged = false
    var packageUnchanged = false
    var failure: String?

    func requireSafe() throws -> UUID {
        guard let predecessorRunID, runtimeJoined, persistenceHealthy,
              predecessorPersisted, fixtureUnchanged, packageUnchanged else {
            throw WorkflowFailure("ordinary-continuity-admission-not-proven")
        }
        return predecessorRunID
    }
}

private struct WorkflowReport: Codable {
    let evidenceKind = "real-production-ChatController-harness-not-installed-UI"
    let injectedModelStreams = false
    let streamCounterScope = "full-history MLX and GGUF streams; native ordinary MLX ChatSession is not counted"
    let model: String
    let fixture: String
    let selectedGroup: WorkflowGroup
    let selectedScenarioIDs: [String]
    let notSelectedScenarioIDs: [String]
    var package: String?
    var architecture: String?
    var format: String?
    var packageFingerprint: String?
    var fixtureHashes: [String: String] = [:]
    var finalFixtureHashes: [String: String] = [:]
    var fixtureUnchanged = false
    var scenarios: [WorkflowScenario] = []
    var threads: [WorkflowThread] = []
    var completed = false
    // These outcomes describe only the explicitly selected scope. Full coverage
    // is reported separately, so a successful retry cannot erase earlier gaps.
    var passed = false
    var fullWorkflowPassed = false
    var unloaded = false
    var failure: String?
    var rowIsolationVersion: Int? = 1
    var continuityAdmission: WorkflowContinuityAdmission?
    var cleanupJoined: Bool?
    var cleanupFailure: String?
    var allSelectedScenariosAttempted: Bool?

    init(model: String, fixture: String, group: WorkflowGroup) {
        self.model = model
        self.fixture = fixture
        self.selectedGroup = group
        self.selectedScenarioIDs = group.scenarioIDs
        self.notSelectedScenarioIDs = WorkflowGroup.availableScenarioIDs.filter { !group.scenarioIDs.contains($0) }
    }

    mutating func finalize(hasFailure: Bool) {
        allSelectedScenariosAttempted = scenarios.map(\.id) == selectedScenarioIDs
        passed = !hasFailure && failure == nil && completed && unloaded && fixtureUnchanged
            && selectedGroup.hasPassingCoverage(scenarios)
        fullWorkflowPassed = passed && selectedGroup == .all
    }
}

private struct WorkflowScenario: Codable {
    let id: String
    let prompt: String
    var passed = false
    var failure: String?
    var durationSeconds = 0.0
    var actualModelStreamStarts = 0
    var persistedFinalMatched = false
    var thread: WorkflowThread?
}

private struct WorkflowThread: Codable {
    let title: String
    let configuredThinking: Bool
    let configuredReasoningStrength: String
    let runs: [WorkflowRun]
    let messages: [WorkflowMessage]
}

private struct WorkflowRun: Codable {
    let id: String
    let kind: String
    let status: String
    let parentID: String?
    let state: AgentRuntime.AgentState?
}

private struct WorkflowMessage: Codable {
    let role: String
    let tool: String?
    let content: String
}

extension ModelMatrixCouncilWorkflowTests {
    @MainActor
    func testBuild293RealCouncilStageTimingsWithChosenThinking() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_COUNCIL_LIVE"] == "1",
              let packagePath = env["LLMINI_BUILD293_MODEL"], let outputPath = env["LLMINI_BUILD293_LIVE_OUTPUT"] else {
            throw XCTSkip("Isolated Build293 Council weights require explicit opt-in")
        }
        let measurementSeconds = Double(env["LLMINI_BUILD293_LIVE_SECONDS"] ?? "2700") ?? 2700
        try require(measurementSeconds.isFinite && measurementSeconds > 0, "invalid measurement duration")
        executionTimeAllowance = measurementSeconds + 600
        let output = URL(fileURLWithPath: outputPath, isDirectory: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let container = try TemporaryChatStore.makeContainer(), persistence = ModelContext(container)
        let access = ChatPersistenceCoordinator(contexts: [persistence])
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        runtime.chatAccess = access
        let controller = ChatController(persistence: access)
        addTeardownBlock { @MainActor in
            try await Self.drainExclusiveWorkflowRuntime(controller: controller, runtime: runtime, unload: true)
        }
        let thread = ChatThread(title: "Build293 real Council timing")
        thread.councilEnabled = true; thread.agentMode = false
        thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
        thread.thinkingEnabled = true; thread.maxTokens = 0
        persistence.insert(thread); try persistence.save()
        var failure: Error?
        let loadStart = Date()
        var loadSeconds: Double = 0
        var timedFlow: CouncilFlowState?
        do {
            let package = URL(fileURLWithPath: packagePath, isDirectory: true)
            let inspection = try await ModelPackageProbe.probe(at: package)
            try require(inspection.isLoadable, "package incompatible")
            try await load(engine, model: DiscoveredModel(inspection: inspection), package: package)
            loadSeconds = Date().timeIntervalSince(loadStart)
            try require(controller.send(prompt: "What is two plus two? Expert: briefly propose the answer. Critic: briefly check it. Chair: answer only with the numeral.", images: [], videos: [], docs: [], thread: thread, runtime: runtime), "Council rejected")
            let deadline = Date().addingTimeInterval(measurementSeconds)
            var lastProgress = Date.distantPast
            while controller.isActive(thread: thread) || runtime.runSupervisor.state != .idle {
                try require(Date() < deadline, "Council timing deadline")
                if Date().timeIntervalSince(lastProgress) >= 5,
                   let snapshot = thread.runRecords.first(where: { $0.kind == "agent" })?.runtimeState?.councilFlowStorage {
                    try JSONEncoder().encode(snapshot).write(to: output.appendingPathComponent("council-progress.json"), options: .atomic)
                    if let data = thread.runRecords.first(where: { $0.kind == "agent" })?.runtimeStateData {
                        try data.write(to: output.appendingPathComponent("council-state.json"), options: .atomic)
                    }
                    print("[Build293 Council] " + snapshot.stages.map { "\($0.id.rawValue):\($0.status.rawValue):\($0.raw.utf8.count)B" }.joined(separator: " "))
                    lastProgress = .now
                }
                try await Task.sleep(for: .milliseconds(250))
            }
            let record = try XCTUnwrap(thread.runRecords.first { $0.kind == "agent" })
            let flow = try XCTUnwrap(record.runtimeState?.councilFlowStorage)
            timedFlow = flow
            try JSONEncoder().encode(flow).write(to: output.appendingPathComponent("council-flow.json"))
            XCTAssertEqual(record.status, .completed)
            XCTAssertEqual(flow.stages.map(\.status), [.completed, .completed, .completed])
            XCTAssertTrue(flow.settings.thinking)
            XCTAssertEqual(flow.settings.generation.maxTokens, 0)
            XCTAssertEqual(flow.chairAnswer, "4")
            XCTAssertEqual(thread.sortedMessages.last(where: { !$0.isUser && !$0.isTool })?.content, flow.chairAnswer)
            XCTAssertTrue(thread.messages.filter(\.isTool).isEmpty)
            XCTAssertEqual(thread.runRecords.count, 1)
            XCTAssertTrue(flow.stages.allSatisfy { $0.activeSeconds > 0 && !$0.passes.isEmpty && $0.passes.allSatisfy { $0.generatedTokens != nil } })
            let beforeStop = engine._generationStreamStartCountForTesting
            try require(controller.send(prompt: "Consider a small greeting app and review it carefully.", images: [], videos: [], docs: [], thread: thread, runtime: runtime), "Council Stop send rejected")
            let stopDeadline = Date().addingTimeInterval(90)
            while engine._generationStreamStartCountForTesting == beforeStop && controller.isActive(thread: thread) {
                try require(Date() < stopDeadline, "Council Stop start deadline")
                try await Task.sleep(for: .milliseconds(50))
            }
            _ = controller.stop(using: runtime)
            try await Self.drainExclusiveWorkflowRuntime(controller: controller, runtime: runtime, unload: false)
            let stopped = try XCTUnwrap(thread.runRecords.max { $0.createdAt < $1.createdAt })
            XCTAssertNotEqual(stopped.status, .completed)
            XCTAssertTrue(stopped.runtimeState?.councilFlowStorage?.stages.contains { $0.status == .interrupted } == true)
            thread.councilEnabled = false
            try require(controller.send(prompt: "Reply with exactly READY and nothing else.", images: [], videos: [], docs: [], thread: thread, runtime: runtime), "post-Stop reuse rejected")
            let reuseDeadline = Date().addingTimeInterval(180)
            while controller.isActive(thread: thread) || runtime.runSupervisor.state != .idle {
                try require(Date() < reuseDeadline, "post-Stop reuse deadline")
                try await Task.sleep(for: .milliseconds(100))
            }
            let reused = thread.sortedMessages.last(where: { !$0.isUser && !$0.isTool })?.content ?? ""
            XCTAssertEqual(ThinkingParser.parse(reused).answer.trimmingCharacters(in: .whitespacesAndNewlines), "READY")
            try JSONSerialization.data(withJSONObject: ["cancelledRun": stopped.id.uuidString, "cancelledStatus": stopped.status.rawValue, "reuseAnswer": reused], options: [.prettyPrinted, .sortedKeys]).write(to: output.appendingPathComponent("stop-reuse.json"))
        } catch { failure = error }
        try await Self.drainExclusiveWorkflowRuntime(controller: controller, runtime: runtime, unload: true)
        if let flow = timedFlow ?? thread.runRecords.sorted(by: { $0.createdAt < $1.createdAt }).first?.runtimeState?.councilFlowStorage {
            try JSONEncoder().encode(flow).write(to: output.appendingPathComponent("council-flow.json"))
        }
        let report: [String: Any] = ["loadSeconds": loadSeconds, "model": packagePath,
            "thinking": thread.thinkingEnabled, "outputSetting": thread.maxTokens,
            "bundleID": Bundle.main.bundleIdentifier ?? "", "home": NSHomeDirectory(),
            "modelReleased": engine.isModelLifecycleFullyReleased,
            "supervisorIdle": runtime.runSupervisor.state == .idle,
            "error": failure?.localizedDescription ?? NSNull()]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: output.appendingPathComponent("timing-run.json"))
        if let failure { throw failure }
    }
}

private struct Build293ComparisonLiveCatalog: ModelCatalogScanning {
    let model: DiscoveredModel
    func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: [model]) }
}

extension ModelMatrixCouncilWorkflowTests {
    @MainActor func testBuild293RealComparisonSequentialA1AgainstItself() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_COMPARISON_LIVE"] == "1",
              let packagePath = env["LLMINI_BUILD293_MODEL"], let outputPath = env["LLMINI_BUILD293_LIVE_OUTPUT"] else {
            throw XCTSkip("Isolated Build293 Compare weights require explicit opt-in")
        }
        executionTimeAllowance = 1800
        let output = URL(fileURLWithPath: outputPath, isDirectory: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let package = URL(fileURLWithPath: packagePath, isDirectory: true)
        let inspection = try await ModelPackageProbe.probe(at: package)
        let model = DiscoveredModel(inspection: inspection)
        let store = try ChatStore(unavailableReason: "Build293 real comparison private host")
        let owners = try DualModelRuntimeOwners(store: store,
            appSkillLibrary: AppSkillLibrary(rootURL: output.appendingPathComponent("skills")),
            appPersonaLibrary: AppPersonaLibrary(storageRootURL: output.appendingPathComponent("personas")),
            sharedMemoryStore: PersistentMemoryStore())
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Build293ComparisonLiveCatalog(model: model))
        await library.scan(); library.selectedModelID = model.id
        let routing = ChatModelRouting(owners: owners, store: store)
        let thread = try store.createThread(mode: .temporary)
        thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
        thread.thinkingEnabled = true; thread.maxTokens = 0
        var failure: Error?
        let started = Date()
        do {
            try routing.select(model, use: .single, for: thread)
            try ComposerWorkModeSelection.select(.comparison, thread: thread, runtime: owners.primary.runtime, store: store,
                routing: routing, library: library)
            try routing.selectComparisonSide(model, side: 0, for: thread, library: library)
            try routing.selectComparisonSide(model, side: 1, for: thread, library: library)
            let selectedRoute = thread.modelChoiceData
            try require(try routing.startComparison(prompt: "Say hello in one word.", in: thread, library: library), "Compare rejected")
            let deadline = Date().addingTimeInterval(1500)
            var lastProgress = Date.distantPast
            while owners.primary.controller.isGenerating || owners.primary.runtime.runSupervisor.state != .idle {
                try require(Date() < deadline, "Compare measurement deadline")
                if Date().timeIntervalSince(lastProgress) > 5, let flow = thread.runRecords.first?.comparisonState {
                    try JSONEncoder().encode(flow).write(to: output.appendingPathComponent("comparison-progress.json"), options: .atomic)
                    print("[Build293 Compare] " + flow.sides.map { "\($0.id):\($0.status.rawValue):\($0.raw.utf8.count)B:released=\($0.released)" }.joined(separator: " "))
                    lastProgress = .now
                }
                try await Task.sleep(for: .milliseconds(250))
            }
            let record = try XCTUnwrap(thread.runRecords.first), flow = try XCTUnwrap(record.comparisonState)
            try JSONEncoder().encode(flow).write(to: output.appendingPathComponent("comparison-flow.json"))
            XCTAssertEqual(record.status, .completed)
            XCTAssertEqual(flow.sides.map(\.status), [.completed, .completed])
            XCTAssertTrue(flow.sides.allSatisfy { $0.released && $0.loadSeconds > 0 && $0.settings.thinking && $0.settings.generation.maxTokens == 0 && !$0.answer.isEmpty })
            XCTAssertEqual(flow.sides.map(\.choice.modelIdentifier), [model.id, model.id])
            XCTAssertTrue(flow.sides.allSatisfy { $0.metrics?.generatedTokens != nil })
            XCTAssertEqual(flow.messages?.map(\.content), ["Say hello in one word."])
            XCTAssertEqual(thread.modelChoiceData, selectedRoute)
            XCTAssertFalse(owners.isComparisonMode)
            XCTAssertTrue(owners.primary.runtime.engine.isModelLifecycleFullyReleased)
            XCTAssertTrue(owners.secondary.runtime.engine.isModelLifecycleFullyReleased)
        } catch { failure = error }
        await owners.primary.controller.stopAndWait(using: owners.primary.runtime)
        try await owners.shutdown()
        let report: [String: Any] = ["model": packagePath, "elapsedSeconds": Date().timeIntervalSince(started),
            "bundleID": Bundle.main.bundleIdentifier ?? "", "home": NSHomeDirectory(),
            "modelReleased": owners.primary.runtime.engine.isModelLifecycleFullyReleased,
            "supervisorIdle": owners.primary.runtime.runSupervisor.state == .shutDown,
            "error": failure?.localizedDescription ?? NSNull()]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: output.appendingPathComponent("timing-run.json"))
        try store.shutdown()
        if let failure { throw failure }
    }
}

extension ModelMatrixCouncilWorkflowTests {
    @MainActor func testBuild293RealDocumentsLexicalFiveFormats() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["LLMINI_TEST_HOST"] == "1", env["LLMINI_BUILD293_DOCUMENTS_LIVE"] == "1",
              let packagePath = env["LLMINI_BUILD293_MODEL"], let outputPath = env["LLMINI_BUILD293_LIVE_OUTPUT"] else {
            throw XCTSkip("Isolated Build293 Documents model requires explicit opt-in")
        }
        executionTimeAllowance = 1500
        let output = URL(fileURLWithPath: outputPath, isDirectory: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let source = output.appendingPathComponent("five-formats"), facts = try Build293DocumentsFixture.write(to: source)
        let model = DiscoveredModel(inspection: try await ModelPackageProbe.probe(at: URL(fileURLWithPath: packagePath)))
        let store = try ChatStore(unavailableReason: "Build293 real Documents isolated host")
        let owners = try DualModelRuntimeOwners(store: store, appSkillLibrary: AppSkillLibrary(rootURL: output.appendingPathComponent("skills")), appPersonaLibrary: AppPersonaLibrary(storageRootURL: output.appendingPathComponent("personas")), sharedMemoryStore: PersistentMemoryStore())
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Build293ComparisonLiveCatalog(model: model))
        await library.scan(); library.selectedModelID = model.id
        let routing = ChatModelRouting(owners: owners, store: store); routing.installControllerAdmission(library: library)
        let application = try KnowledgeApplicationCoordinator(store: store, owners: owners, routing: routing, library: library, localDirectory: nil)
        let thread = try store.createThread(mode: .temporary)
        thread.thinkingEnabled = true; thread.maxTokens = 0
        thread.userMemoryEnabled = false; thread.projectMemoryEnabled = false; thread.agentInstructionsEnabled = false
        var failure: Error?, answer = ""
        let started = Date()
        do {
            try routing.select(model, use: .retrievalText, for: thread)
            try application.selectFolder(source, chat: thread.runtimeDescriptor.identity)
            try await application.refresh(chat: thread.runtimeDescriptor.identity)
            let state = try application.state(thread.runtimeDescriptor.identity)
            XCTAssertNil(state.encoderSelection); XCTAssertEqual(state.backend, .lexical)
            XCTAssertEqual(Set(state.generation?.documents.map(\.path) ?? []), Set(facts.keys))
            try JSONEncoder().encode(state).write(to: output.appendingPathComponent("indexed-state.json"))
            try await application.enableAndLoad(for: thread)
            XCTAssertFalse(owners.admission.hasAuxiliaryReservation)
            XCTAssertTrue(owners.primary.controller.send(prompt: "List the archive access code from each source file. Include all five codes and cite each file name and its [K] source identifier.", images: [], videos: [], docs: [], thread: thread, runtime: owners.primary.runtime))
            let deadline = Date().addingTimeInterval(1200)
            while owners.primary.controller.isGenerating || owners.primary.runtime.runSupervisor.state != .idle {
                try require(Date() < deadline, "Documents real answer deadline")
                try await Task.sleep(for: .milliseconds(250))
            }
            answer = thread.sortedMessages.last(where: { $0.role == "assistant" })?.content ?? ""
            try Data(answer.utf8).write(to: output.appendingPathComponent("answer.md"))
            let final = try application.state(thread.runtimeDescriptor.identity)
            try JSONEncoder().encode(final).write(to: output.appendingPathComponent("answered-state.json"))
            XCTAssertEqual(final.receipts.last?.hits.count, 5)
            for (file, code) in facts {
                let visible = ThinkingParser.parse(answer).answer
                XCTAssertTrue(visible.contains(code), "Missing extracted code from \(file)")
                XCTAssertTrue(visible.contains(file), "Missing filename citation \(file)")
            }
            XCTAssertTrue(answer.contains("[K"), "Model should cite receipt-local identifiers")
            XCTAssertTrue(thread.thinkingEnabled); XCTAssertEqual(thread.maxTokens, 0)
            XCTAssertFalse(owners.admission.hasAuxiliaryReservation)
        } catch { failure = error }
        await owners.primary.controller.stopAndWait(using: owners.primary.runtime)
        await application.cancelAndJoin(); try await owners.shutdown()
        let report: [String: Any] = ["elapsedSeconds": Date().timeIntervalSince(started), "facts": facts, "answer": answer,
            "bundleID": Bundle.main.bundleIdentifier ?? "", "home": NSHomeDirectory(), "model": packagePath,
            "released": owners.primary.runtime.engine.isModelLifecycleFullyReleased,
            "auxiliaryReservation": owners.admission.hasAuxiliaryReservation, "error": failure?.localizedDescription ?? NSNull()]
        try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: output.appendingPathComponent("run.json"))
        try store.shutdown()
        if let failure { throw failure }
    }
}
