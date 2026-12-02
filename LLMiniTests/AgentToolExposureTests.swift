// Tool groups were removed in . These tests keep what remains:
// records written by older builds still decode, a run frozen with groups is
// refused instead of resumed, and Computer reaches its first tool with every
// tool offered at once.
import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

final class AgentToolExposureTests: XCTestCase {
    private var workspaceSpecs: [ToolSpec] { AgentToolbox.toolSpecs + TerminalToolbox.toolSpecs + AgentPlanningToolProvider.toolSpecs }

    func testCoreCatalogHasExactlyNineTools() {
        XCTAssertEqual(Set(workspaceSpecs.compactMap(name)),
            ["terminal", "read_file", "read_files", "write_file", "edit_file", "search", "update_plan", "ask_user", "api_reference"])
    }

    @MainActor
    func testSchedulingToolsNeedAnExplicitChatSetting() {
        let thread = ChatThread()
        XCTAssertFalse(thread.schedulingToolsEnabled)
        let before = ChatSettingsSnapshot(thread)
        thread.schedulingToolsEnabled = true
        XCTAssertTrue(thread.schedulingToolsEnabled)
        before.restore(on: thread)
        XCTAssertFalse(thread.schedulingToolsEnabled)
    }

    func testWorkspaceOverwriteAndExactEditDoNotUseMemoryFileRules() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let toolbox = AgentToolbox(root: root, projectMemoryEnabled: false,
            requestApproval: { _, _ in true },
            requestProjectMemoryApproval: { _, _ in XCTFail("Ordinary workspace file uses the chosen file permission mode"); return false },
            onEvent: { _, _, _, _ in })
        for content in ["old", "new"] {
            let result = try await toolbox.typedDispatch(name: "write_file", arguments: [
                "path": .string("project_memory.md"), "content": .string(content)])
            XCTAssertEqual(result.kind, .succeeded, result.payload)
        }
        let edit = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("project_memory.md"), "old_string": .string("new"), "new_string": .string("final")])
        XCTAssertEqual(edit.kind, .succeeded, edit.payload)
        XCTAssertEqual(try String(contentsOf: root.appendingPathComponent("project_memory.md"), encoding: .utf8), "final")
        let bad = try await toolbox.typedDispatch(name: "edit_file", arguments: [
            "path": .string("project_memory.md"), "old_string": .string("1│final"), "new_string": .string("wrong")])
        XCTAssertEqual(bad.kind, .failed, "edit_file must match exact text, including any actual gutter")
    }

    private func name(_ spec: ToolSpec) -> String? {
        (spec["function"] as? [String: any Sendable])?["name"] as? String
    }

    private func builtinDefinitions(_ specs: [ToolSpec]) -> [AgentRuntime.ToolDefinition] {
        specs.compactMap(name).map {
            .init(name: $0, description: "Exact fixture authority", permission: .readOnly)
        }
    }

    private func manifest(
        specs: [ToolSpec], definitions: [AgentRuntime.ToolDefinition],
        app: AgentRuntime.ComputerAppBinding? = nil,
        permissions: Set<AgentRuntime.ToolPermission>
    ) throws -> AgentRuntime.ToolCapabilityManifest {
        let root = try JSONDecoder().decode(AgentRuntime.WorkspaceRootBinding.self,
            from: Data(#"{"path":"/owned/workspace","device":1,"inode":2,"birthSeconds":100,"birthNanoseconds":0}"#.utf8))
        let visible = try GGUFToolProtocol.promptMetadata(for: specs)
        return try .init(registeredDefinitions: definitions,
            modelVisibleSchemaJSON: visible.schemaJSON, modelVisibleToolNames: visible.names,
            permissionProfile: permissions,
            modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm,
                toolCalling: .declared, modelIdentifier: "/owned/unloaded-model",
                packageFingerprint: String(repeating: "d", count: 64)),
            workspaceRoot: root, computerTarget: nil, mcpServers: [], computerApp: app)
    }

    private func altered<T: Codable>(_ value: T, _ change: (inout [String: Any]) -> Void) throws -> T {
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(value)) as? [String: Any])
        change(&object)
        return try JSONDecoder().decode(T.self, from: JSONSerialization.data(withJSONObject: object))
    }

    func testRecordsFromToolGroupBuildsDecodeAndCannotBeFrozenAgain() throws {
        let current = try manifest(specs: workspaceSpecs, definitions: builtinDefinitions(workspaceSpecs),
                                   permissions: [.readOnly])
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(current)) as? [String: Any])
        XCTAssertNil(object["toolExposureBinding"], "A new manifest carries no group binding")

        let binding: [String: Any] = ["mode": "parent-workspace-v1", "coreToolNames": ["list_files", "load_tools"]]
        let legacy = try altered(current) { $0["toolExposureBinding"] = binding }
        XCTAssertNotNil(legacy.toolExposureBinding)
        XCTAssertThrowsError(try legacy.canonicalSHA256(), "A group manifest must never be frozen again")

        let state = try altered(AgentRuntime.AgentState(task: "Legacy grouped run")) {
            $0["toolExposureStateStorage"] = ["catalogSHA256": String(repeating: "c", count: 64),
                                              "activeGroupIDs": ["git"], "revision": 3]
        }
        XCTAssertNotNil(state.toolExposureStateStorage)

        var result = AgentRuntime.ToolResult(callID: UUID(), toolName: AgentToolExposurePolicy.loaderName,
            content: "Selected git", error: nil, startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false)
        result = try altered(result) {
            $0["toolExposureLoadProposalStorage"] = ["desiredGroupIDs": ["git"]]
        }
        XCTAssertNotNil(result.toolExposureLoadProposalStorage)
        XCTAssertTrue(result.isToolPresentationOnly, "An old group selection is still not work")

        XCTAssertFalse(AgentToolExposureError.legacyToolGroups.localizedDescription.isEmpty)
    }

    private actor FirstComputerObservation: ComputerAppNativeServing {
        private(set) var calls: [String] = []
        func execute(_ request: ComputerAppRequest, gate: ComputerAppCallGate) async throws -> ComputerAppResponse {
            try gate.enterNative()
            calls.append(request.name)
            return .init(text: "App=com.google.Chrome (pid 123)\nWindow: Build223 fixture", images: [], isError: false)
        }
        func shutdown() async {}
    }

    func testAccessibleTextComputerWithWorkspaceMutationReachesFirstTool() async throws {
        try await computerWithWorkspaceReachesFirstTool(mode: .accessibleText)
    }

    func testVisualComputerWithWorkspaceMutationReachesFirstTool() async throws {
        try await computerWithWorkspaceReachesFirstTool(mode: .visual)
    }

    private func computerWithWorkspaceReachesFirstTool(mode: ComputerAppObservationMode) async throws {
        let worker = FirstComputerObservation()
        let backend = try ComputerAppBackend(allowedBundleIdentifier: "com.google.Chrome", worker: worker,
            observationMode: mode, permissionState: { .init(screenCapture: true, accessibility: true) })
        let computer = try ComputerAppToolProvider(backend: backend, applicationName: "Google Chrome",
            onEvent: { _, _, _, _ in }, onObservation: { _ in })
        let app = AgentRuntime.ComputerAppBinding(bundleIdentifier: "com.google.Chrome",
            backendIdentifier: ComputerAppBackend.backendIdentifier, backendRevision: ComputerAppBackend.backendRevision,
            observationMode: mode == .visual ? nil : mode.rawValue)
        let definitions = builtinDefinitions(workspaceSpecs) + computer.definitions
        let permissions = Set(AgentRuntime.ToolPermission.allCases)
        let frozen = try manifest(specs: workspaceSpecs + computer.toolSpecs, definitions: definitions,
                                  app: app, permissions: permissions)
        XCTAssertTrue(frozen.modelVisibleToolNames.contains("get_app_state"))
        XCTAssertTrue(frozen.permissionProfile.contains(.workspaceMutation))
        var state = AgentRuntime.AgentState(task: "Observe the allowed Chrome window", maximumSteps: 4)
        state.permissionProfile = permissions
        state.toolCapabilityManifestStorage = frozen
        state.toolCapabilityManifestSHA256Storage = try frozen.canonicalSHA256()
        state.toolCapabilityManifestPreparationStorage = .frozen
        let builtins = AgentRuntime.ClosureToolProvider(definitions: builtinDefinitions(workspaceSpecs)) { _, _ in
            XCTFail("The first Computer observation must not dispatch a workspace tool")
            throw AgentRuntime.ToolError.providerFailure("Unexpected workspace dispatch")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [builtins, computer])
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
        let result = await loop.execute(.init(name: "get_app_state", arguments: [:]),
            context: .init(taskID: state.id, workspaceRoot: URL(fileURLWithPath: "/owned/workspace"),
                           permissionProfile: permissions), maximumAttempts: 1)
        XCTAssertTrue(result.succeeded, result.content)
        let calls = await worker.calls
        XCTAssertEqual(calls, ["get_app_state"])
        await backend.stopAndWait()
    }
}
