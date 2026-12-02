import Foundation
import SwiftData
import XCTest
@testable import LLMini

final class AgentIncompleteContinuationPolicyTests: XCTestCase {
    private var workspace: URL!

    override func setUpWithError() throws {
        workspace = TestFixtureDirectory.root.appendingPathComponent("IncompleteContinuation-\(UUID())")
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        // SwiftData can retain SQLite connections beyond the async test frame.
        // Keep this process-owned fixture until the test host has joined, as
        // the persistence fixtures do, rather than unlinking a live store.
        workspace = nil
    }

    private func checkpointObject(_ state: AgentRuntime.AgentState) throws -> NSDictionary {
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(state)) as? [String: Any])
        // Codable Sets have no stable array ordering. Normalize only those
        // fields; proof, trace, observations and all other ordered data stay exact.
        for key in ["permissionProfileStorage", "completionRequirementsStorage", "verifiedCompletionRequirementsStorage"] {
            if let values = object[key] as? [String] { object[key] = values.sorted() }
        }
        if var manifest = object["toolCapabilityManifestStorage"] as? [String: Any],
           let permissions = manifest["permissionProfile"] as? [String] {
            manifest["permissionProfile"] = permissions.sorted()
            object["toolCapabilityManifestStorage"] = manifest
        }
        return NSDictionary(dictionary: object)
    }

    private func unfinished() throws -> AgentRuntime.AgentState {
        var state = AgentRuntime.AgentState(task: "Create Calculator.swift and App.swift.")
        let root = try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path)
        state.workspaceRootPathStorage = root.path
        state.workspaceRootBindingStorage = root
        let definition = AgentRuntime.ToolDefinition(name: "write_file", description: "Write an approved file", permission: .workspaceMutation)
        let manifest = try AgentRuntime.ToolCapabilityManifest(
            registeredDefinitions: [definition], modelVisibleSchemaJSON: "[]", modelVisibleToolNames: [definition.name],
            permissionProfile: state.permissionProfile,
            modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm,
                toolCalling: .declared, modelIdentifier: "fixture-model"),
            workspaceRoot: root, computerTarget: nil, mcpServers: [],
            projectMemoryEnabled: false, automaticLongTaskContinuationEnabled: false)
        state.toolCapabilityManifestStorage = manifest
        state.toolCapabilityManifestSHA256Storage = try manifest.canonicalSHA256()
        state.toolCapabilityManifestPreparationStorage = .frozen
        AgentRuntime.AgentCompletionGate.finish(answer: "Only part of the work is done.", state: &state)
        return state
    }

    @MainActor
    func testExplicitResumeUsesSavedStatusWithoutLegacyReceiptOrSegmentGates() throws {
        let thread = ChatThread()
        let controller = ChatController()
        var state = try unfinished()
        state.currentStep = 256
        state.dispatchedActionCount = 256
        state.maximumSteps = 256
        state.toolCapabilityManifestPreparationStorage = .pending
        state.toolCapabilityManifestStorage = nil
        state.toolCapabilityManifestSHA256Storage = nil
        state.taskContract = try AgentTaskContract(hardLifetimeActionLimit: 256)
        let record = AgentRunRecord(kind: "agent", goal: state.task, status: .incomplete, thread: thread)
        record.runtimeState = try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(state))
        thread.runRecords = [record]
        for status in [AgentRunStatus.incomplete, .pausedResumable, .pausedForContext, .pausedByUser, .failed] {
            record.status = status
            XCTAssertEqual(controller.resumableRun(for: thread)?.id, record.id, status.rawValue)
        }
        record.status = .completed
        XCTAssertEqual(record.status, .incomplete, "Saved uncertainty still projects the honest label")
        XCTAssertEqual(controller.resumableRun(for: thread)?.id, record.id)
        state.unconfirmedAtFinishStorage = nil
        record.runtimeState = state
        XCTAssertNil(controller.resumableRun(for: thread))
    }

    @MainActor
    func testMissingModelResumePreparationPreservesIncompleteCheckpointAcrossStoreReopen() async throws {
        let storeURL = workspace.appendingPathComponent("Chats.store")
        var state = try unfinished()
        state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: state.requiredArtifactPaths, policy: WorkspacePathPolicy(rootURL: workspace), runID: state.id)
        let contents = Data("struct Calculator {}".utf8)
        try contents.write(to: workspace.appendingPathComponent("Calculator.swift"))
        state.mutationReceipts = [.init(callID: UUID(), relativePath: "Calculator.swift", previousContents: nil,
            resultingContents: contents)]
        state.advanceWorkspaceRevision(with: state.mutationReceipts)
        state.currentStep = 3
        state.dispatchedActionCount = 3
        let expectedObject = try checkpointObject(state)
        let runID = state.id
        let threadID: UUID
        do {
            let store = try ChatStore(localStoreURL: storeURL)
            defer { try? store.shutdown() }
            let thread = try store.createThread(mode: .local)
            threadID = thread.id
            thread.agentMode = true
            thread.projectContextEnabled = true
            thread.projectPath = workspace.path
            thread.userMemoryEnabled = false
            thread.projectMemoryEnabled = false
            let record = AgentRunRecord(kind: "agent", goal: state.task, status: .incomplete,
                modelIdentifier: "fixture-model", modelSourcePath: workspace.appendingPathComponent("missing-model").path,
                modelDisplayName: "Missing fixture model", thread: thread)
            record.id = runID
            record.runtimeState = state
            let session = try store.persistence.session(for: thread.modelContext, operation: "save unfinished fixture")
            try session.insert(record)
            thread.runRecords.append(record)
            try store.saveLocalChanges()
            let controller = ChatController(persistence: store.persistence)
            XCTAssertEqual(controller.resumableRun(for: thread)?.id, runID)
            let runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor())
            let resumed = await controller.resumeInterruptedRun(in: thread, runtime: runtime, availableModels: [], expectedRunID: runID)
            XCTAssertFalse(resumed, "Model discovery refusal must not admit inference or execution")
            XCTAssertEqual(record.status, .incomplete)
            let after = try XCTUnwrap(record.runtimeState)
            XCTAssertEqual(try checkpointObject(after), expectedObject,
                "Preparation must restore the exact original checkpoint, including trace/time/counters/proof")
            XCTAssertEqual(controller.resumableRun(for: thread)?.id, runID)
            XCTAssertEqual(try Data(contentsOf: workspace.appendingPathComponent("Calculator.swift")), contents)
            XCTAssertFalse(FileManager.default.fileExists(atPath: workspace.appendingPathComponent("App.swift").path))
            try store.saveLocalChanges()
        }
        let reopened = try ChatStore(localStoreURL: storeURL)
        defer { try? reopened.shutdown() }
        let thread = try XCTUnwrap(reopened.threads.first(where: { $0.id == threadID }))
        let record = try XCTUnwrap(thread.runRecords.first(where: { $0.id == runID }))
        let restored = try XCTUnwrap(record.runtimeState)
        XCTAssertEqual(record.status, .incomplete)
        XCTAssertEqual(try checkpointObject(restored), expectedObject)
        XCTAssertEqual(restored.phase, .finished)
        XCTAssertEqual(restored.currentStep, 3)
        XCTAssertEqual(restored.dispatchedActionCount, 3)
        XCTAssertEqual(restored.requiredArtifactPaths, ["Calculator.swift", "App.swift"])
        XCTAssertEqual(restored.requiredArtifactBaselinesStorage, state.requiredArtifactBaselinesStorage)
        XCTAssertEqual(ChatController(persistence: reopened.persistence).resumableRun(for: thread)?.id, runID)
    }
}
