import Foundation
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

/// Opt-in physical controller acceptance, NOT installed-app/UI acceptance.
/// Close the installed app and select exactly one already installed package:
/// LLMINI_PHYSICAL_CODING_WORKFLOW=1 LLMINI_MATRIX_EXCLUSIVE_HOST=1
/// LLMINI_MATRIX_MODELS=agents (or muse,nemotron,ornith,qwen; never a list).
/// LLMINI_MATRIX_<ID>_PACKAGE optionally selects its exact absolute package path.
/// LLMINI_CODING_RAW_XML_OBSERVER=1 additionally opts this exclusive MLX-only
/// run into bounded pre-parser diagnostics. It never repairs model payloads.
/// No fake streams, catalog lookup, downloads, persisted conversations or telemetry.
/// Keep the xcresult AND printed temporary directory, including on failure.
final class PhysicalModelCodingWorkflowTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    func testCodingWorkflowSelectionRequiresOneModelAndExclusiveHost() throws {
        XCTAssertNil(try CodingWorkflowSelection.parse([:]))
        let base = [
            "LLMINI_PHYSICAL_CODING_WORKFLOW": "1",
            "LLMINI_MATRIX_EXCLUSIVE_HOST": "1",
            "LLMINI_MATRIX_MODELS": "agents",
        ]
        XCTAssertEqual(try CodingWorkflowSelection.parse(base)?.model, .agents)
        for (key, value) in [
            ("LLMINI_PHYSICAL_CODING_WORKFLOW", "yes"),
            ("LLMINI_MATRIX_EXCLUSIVE_HOST", "0"),
            ("LLMINI_MATRIX_MODELS", "agents,muse"),
            ("LLMINI_MATRIX_MODELS", ""),
            ("LLMINI_MATRIX_MODELS", "unknown"),
            ("LLMINI_MATRIX_WORKFLOW_TIMEOUT_SECONDS", "0"),
        ] {
            var invalid = base
            invalid[key] = value
            XCTAssertThrowsError(try CodingWorkflowSelection.parse(invalid))
        }
        var missing = base
        missing.removeValue(forKey: "LLMINI_MATRIX_MODELS")
        XCTAssertThrowsError(try CodingWorkflowSelection.parse(missing))
    }

    func testCodingWorkflowPromptFreezesExactFilesReadsAndFocusedTest() throws {
        let prompt = CodingWorkflowFixture.prompt
        let contract = try XCTUnwrap(AgentTaskContractResolver.resolve(
            explicitUserPrompt: prompt
        ))
        XCTAssertEqual(contract.exactAllowedMutationPaths, CodingWorkflowFixture.allowedPaths.sorted())
        XCTAssertEqual(contract.requiredReadPaths, [CodingWorkflowFixture.sourcePath, CodingWorkflowFixture.testPath].sorted())
        XCTAssertEqual(contract.requiredSwiftFocusedTest?.packageManifestPath, CodingWorkflowFixture.manifestPath)
        XCTAssertEqual(contract.requiredSwiftFocusedTest?.filter, CodingWorkflowFixture.filter)
        XCTAssertEqual(contract.requiredSwiftFocusedTest?.requiredPassingTestCount, 1)
        let openingFence = try XCTUnwrap(prompt.range(of: "```swift\n"))
        let closingFence = try XCTUnwrap(prompt.range(of: "```", range: openingFence.upperBound..<prompt.endIndex))
        let fencedPayload = String(prompt[openingFence.upperBound..<closingFence.lowerBound])
        XCTAssertTrue(CodingWorkflowFixture.newSource.hasSuffix("\n"))
        XCTAssertFalse(CodingWorkflowFixture.newSource.hasSuffix("\n\n"))
        XCTAssertEqual(Data(fencedPayload.utf8), Data(CodingWorkflowFixture.newSource.utf8), "Prompt content and strict approval bytes must be identical, including the single terminal newline")
    }

    func testRawXMLObservationRequiresExplicitExclusiveMLXCodingSelection() throws {
        let key = "LLMINI_CODING_RAW_XML_OBSERVER"
        XCTAssertThrowsError(try CodingWorkflowSelection.parse([key: "1"]))
        let base = ["LLMINI_PHYSICAL_CODING_WORKFLOW": "1", "LLMINI_MATRIX_EXCLUSIVE_HOST": "1",
                    "LLMINI_MATRIX_MODELS": "nemotron"]
        XCTAssertEqual(try CodingWorkflowSelection.parse(base)?.observesRawXML, false)
        var enabled = base
        enabled[key] = "1"
        XCTAssertEqual(try CodingWorkflowSelection.parse(enabled)?.observesRawXML, true)
        for (field, value) in [(key, "0"), (key, "yes"), ("LLMINI_MATRIX_EXCLUSIVE_HOST", "0"),
                               ("LLMINI_MATRIX_MODELS", "muse"), ("LLMINI_MATRIX_MODELS", "nemotron,qwen")] {
            var invalid = enabled
            invalid[field] = value
            XCTAssertThrowsError(try CodingWorkflowSelection.parse(invalid))
        }
    }

    @MainActor
    func testCodingWorkflowSettingsKeepMuseLowAndOtherModelsOff() throws {
        for model in [CodingWorkflowModel.agents, .muse, .nemotron, .ornith, .qwen] {
            let selection = try XCTUnwrap(CodingWorkflowSelection.parse([
                "LLMINI_PHYSICAL_CODING_WORKFLOW": "1", "LLMINI_MATRIX_EXCLUSIVE_HOST": "1",
                "LLMINI_MATRIX_MODELS": model.rawValue,
            ]))
            XCTAssertEqual(selection.variant, .baseline)
            XCTAssertEqual(selection.timeoutSeconds, 900)
            let thread = ChatThread()
            thread.reasoningStrength = selection.reasoningStrength
            XCTAssertEqual(thread.reasoningStrength, model == .muse ? .low : .none)
            XCTAssertEqual(thread.thinkingEnabled, model == .muse)
        }
    }

    private var supplementalEnvironment: [String: String] {
        [CodingWorkflowSelection.supplementalFlag: "1", "LLMINI_PHYSICAL_CODING_WORKFLOW": "1",
         "LLMINI_MATRIX_EXCLUSIVE_HOST": "1", "LLMINI_MATRIX_MODELS": "nemotron",
         "LLMINI_MATRIX_WORKFLOW_GROUP": "supplemental-nemotron-thinking-on",
         "LLMINI_MATRIX_WORKFLOW_TIMEOUT_SECONDS": "1800", "LLMINI_CODING_RAW_XML_OBSERVER": "1"]
    }

    @MainActor
    func testSupplementalCodingSelectorCannotEnterBaselineOrChangeOtherAxes() throws {
        let base = supplementalEnvironment
        XCTAssertNil(try CodingWorkflowSelection.parse([:], variant: .supplementalNemotronThinkingOn))
        XCTAssertThrowsError(try CodingWorkflowSelection.parse(base), "Wrong test entry must fail closed")
        let selected = try XCTUnwrap(CodingWorkflowSelection.parse(base, variant: .supplementalNemotronThinkingOn))
        XCTAssertEqual(selected.model, .nemotron)
        XCTAssertEqual(selected.variant, .supplementalNemotronThinkingOn)
        XCTAssertEqual(selected.reasoningStrength, .high)
        XCTAssertEqual(selected.timeoutSeconds, 1800)
        XCTAssertTrue(selected.observesRawXML)
        let thread = ChatThread()
        thread.reasoningStrength = selected.reasoningStrength
        XCTAssertTrue(thread.thinkingEnabled, "The selected On mode must reach the coupled real chat setting")
        for (field, value) in [
            (CodingWorkflowSelection.supplementalFlag, "on"), (CodingWorkflowSelection.supplementalFlag, "0"),
            ("LLMINI_PHYSICAL_CODING_WORKFLOW", "0"), ("LLMINI_MATRIX_EXCLUSIVE_HOST", "0"),
            ("LLMINI_MATRIX_MODELS", "agents"), ("LLMINI_MATRIX_MODELS", "muse"),
            ("LLMINI_MATRIX_MODELS", "ornith"), ("LLMINI_MATRIX_MODELS", "qwen"),
            ("LLMINI_MATRIX_MODELS", "nemotron,qwen"), ("LLMINI_MATRIX_WORKFLOW_GROUP", "coding"),
            ("LLMINI_MATRIX_WORKFLOW_TIMEOUT_SECONDS", "900"), ("LLMINI_CODING_RAW_XML_OBSERVER", "0"),
        ] {
            var invalid = base
            invalid[field] = value
            XCTAssertThrowsError(try CodingWorkflowSelection.parse(invalid, variant: .supplementalNemotronThinkingOn), field)
        }
        for field in base.keys where field != CodingWorkflowSelection.supplementalFlag {
            var missing = base
            missing.removeValue(forKey: field)
            XCTAssertThrowsError(try CodingWorkflowSelection.parse(missing, variant: .supplementalNemotronThinkingOn), field)
        }
    }

    func testSupplementalCodingRequiresActualSupportedProviderBeforeGeneration() throws {
        let selection = try XCTUnwrap(CodingWorkflowSelection.parse(supplementalEnvironment, variant: .supplementalNemotronThinkingOn))
        let supported = ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors,
                                             kind: .llm, capabilities: ModelCapabilities(thinkingControl: .declared))
        XCTAssertNoThrow(try selection.validateLoadedProvider(supported))
        let incompatible: [ModelRuntimeProvider?] = [
            nil,
            ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm, capabilities: .unknown),
            ModelRuntimeProvider(format: .gguf, packageFormat: .gguf, kind: .llm, capabilities: supported.capabilities),
            ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .vlm, capabilities: supported.capabilities),
            ModelRuntimeProvider(format: .mlx, packageFormat: .mlxSafetensors, kind: .llm,
                                 capabilities: ModelCapabilities(thinkingControl: .declared, reasoningEffortControl: .declared,
                                                                 reasoningStrengths: [.low, .high])),
        ]
        for provider in incompatible { XCTAssertThrowsError(try selection.validateLoadedProvider(provider)) }
        let baseline = try XCTUnwrap(CodingWorkflowSelection.parse([
            "LLMINI_PHYSICAL_CODING_WORKFLOW": "1", "LLMINI_MATRIX_EXCLUSIVE_HOST": "1", "LLMINI_MATRIX_MODELS": "nemotron",
        ]))
        XCTAssertNoThrow(try baseline.validateLoadedProvider(nil), "The supplemental guard cannot alter baseline behavior")
    }

    func testSupplementalCodingReportPersistsSeparateIdentity() throws {
        let selection = try XCTUnwrap(CodingWorkflowSelection.parse(supplementalEnvironment, variant: .supplementalNemotronThinkingOn))
        let report = CodingWorkflowReport(model: selection.model.rawValue, artifactDirectory: "/synthetic-owned-artifacts",
                                          deadlineSeconds: selection.timeoutSeconds, variantIdentity: selection.variant.rawValue,
                                          baselineEligible: selection.variant == .baseline)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(report)) as? [String: Any])
        XCTAssertEqual(object["variantIdentity"] as? String, "supplemental-nemotron-thinking-on")
        XCTAssertEqual(object["baselineEligible"] as? Bool, false)
        XCTAssertEqual(object["deadlineSeconds"] as? Int, 1800)
        XCTAssertEqual(object["loadedThinkingToggleValidated"] as? Bool, false, "Never claim a loaded provider before actual load validation")
        XCTAssertEqual(object["passed"] as? Bool, false)
    }

    func testCodingWorkflowApprovalCannotAuthorizeAnotherCommandOrSourcePayload() throws {
        let exact = AgentRuntime.ToolCall(name: "run_project_command", arguments: CodingWorkflowFixture.command)
        XCTAssertTrue(CodingWorkflowFixture.isExactCommand(exact))
        var safeDefaults = exact.arguments
        safeDefaults.removeValue(forKey: "configuration")
        safeDefaults["arguments"] = .array([])
        XCTAssertTrue(CodingWorkflowFixture.isExactCommand(.init(name: exact.name, arguments: safeDefaults)))
        for (key, value) in [
            ("path", JSONValue.string("Other/Package.swift")),
            ("filter", .string("OtherTests/testOther")),
            ("action", .string("build")),
            ("configuration", .string("release")),
            ("arguments", .array([.string("--disable-sandbox")])),
        ] {
            var arguments = exact.arguments
            arguments[key] = value
            XCTAssertFalse(CodingWorkflowFixture.isExactCommand(.init(name: exact.name, arguments: arguments)))
        }
        let call = AgentRuntime.ToolCall(name: "edit_file", arguments: [
            "path": .string(CodingWorkflowFixture.sourcePath),
            "old_string": .string(CodingWorkflowFixture.originalSource),
            "new_string": .string(CodingWorkflowFixture.fixedSource),
        ])
        XCTAssertTrue(CodingWorkflowFixture.isExactMutation(call, current: CodingWorkflowFixture.originalSource))
        var dangerous = call.arguments
        dangerous["new_string"] = .string("import Foundation\nlet process = Process()\n")
        XCTAssertFalse(CodingWorkflowFixture.isExactMutation(.init(name: "edit_file", arguments: dangerous), current: CodingWorkflowFixture.originalSource))
        dangerous["path"] = .string("../Outside.swift")
        XCTAssertFalse(CodingWorkflowFixture.isExactMutation(.init(name: "write_file", arguments: dangerous), current: nil))
    }

    func testCodingMutationApprovalRequiresExistingEditBeforeNewFile() {
        let edit = AgentRuntime.ToolCall(name: "edit_file", arguments: [
            "path": .string(CodingWorkflowFixture.sourcePath),
            "old_string": .string("\"Hello, \" + name"),
            "new_string": .string("GreetingFormatter.format(name: name)"),
        ])
        let create = AgentRuntime.ToolCall(name: "write_file", arguments: [
            "path": .string(CodingWorkflowFixture.newPath),
            "content": .string(CodingWorkflowFixture.newSource),
        ])
        XCTAssertTrue(CodingWorkflowFixture.isExactMutation(create, current: nil), "Exact payload alone does not prove the required order")
        XCTAssertTrue(CodingWorkflowFixture.isExactNextMutation(edit, source: CodingWorkflowFixture.originalSource, created: nil))
        XCTAssertFalse(CodingWorkflowFixture.isExactNextMutation(create, source: CodingWorkflowFixture.originalSource, created: nil), "Creating the new file before editing the existing file must be denied")
        XCTAssertFalse(CodingWorkflowFixture.isExactNextMutation(edit, source: CodingWorkflowFixture.fixedSource, created: nil), "The existing edit cannot be repeated")
        XCTAssertTrue(CodingWorkflowFixture.isExactNextMutation(create, source: CodingWorkflowFixture.fixedSource, created: nil))
        let unchangedEdit = AgentRuntime.ToolCall(name: "edit_file", arguments: [
            "path": .string(CodingWorkflowFixture.sourcePath),
            "old_string": .string(CodingWorkflowFixture.fixedSource),
            "new_string": .string(CodingWorkflowFixture.fixedSource),
        ])
        XCTAssertTrue(CodingWorkflowFixture.isExactMutation(unchangedEdit, current: CodingWorkflowFixture.fixedSource))
        XCTAssertFalse(CodingWorkflowFixture.isExactNextMutation(unchangedEdit, source: CodingWorkflowFixture.fixedSource, created: nil), "An exact no-op cannot stand in for the required first edit")
        for source in [CodingWorkflowFixture.originalSource, CodingWorkflowFixture.fixedSource, "Unexpected source\n"] {
            XCTAssertFalse(CodingWorkflowFixture.isExactNextMutation(edit, source: source, created: CodingWorkflowFixture.newSource))
            XCTAssertFalse(CodingWorkflowFixture.isExactNextMutation(create, source: source, created: CodingWorkflowFixture.newSource))
        }
        XCTAssertFalse(CodingWorkflowFixture.isExactNextMutation(edit, source: "Unexpected source\n", created: nil))
        XCTAssertFalse(CodingWorkflowFixture.isExactNextMutation(create, source: "Unexpected source\n", created: nil))
        for content in [String(CodingWorkflowFixture.newSource.dropLast()), CodingWorkflowFixture.newSource + "\n"] {
            var arguments = create.arguments
            arguments["content"] = .string(content)
            XCTAssertFalse(CodingWorkflowFixture.isExactNextMutation(
                .init(name: "write_file", arguments: arguments),
                source: CodingWorkflowFixture.fixedSource, created: nil
            ), "The ordered creation still requires the exact single final newline")
        }
    }

    func testCodingChangedMutationReceiptsRequireUniqueExistingThenNewOrder() {
        let editedAt = Date(timeIntervalSince1970: 1_700_000_000)
        let editID = UUID()
        let createID = UUID()
        func receipt(_ path: String, previous: String?, result: String, callID: UUID, at: Date) -> MutationReceipt {
            MutationReceipt(
                callID: callID, relativePath: path,
                previousContents: previous.map { Data($0.utf8) },
                resultingContents: Data(result.utf8), committedAt: at
            )
        }
        let edit = receipt(CodingWorkflowFixture.sourcePath, previous: CodingWorkflowFixture.originalSource,
                           result: CodingWorkflowFixture.fixedSource, callID: editID, at: editedAt)
        let create = receipt(CodingWorkflowFixture.newPath, previous: nil,
                             result: CodingWorkflowFixture.newSource, callID: createID, at: editedAt.addingTimeInterval(1))
        XCTAssertTrue(CodingWorkflowFixture.hasOrderedChangedMutations([edit, create]))
        for invalid in [[], [edit], [create], [create, edit], [edit, edit], [create, create], [edit, edit, create], [edit, create, create]] {
            XCTAssertFalse(CodingWorkflowFixture.hasOrderedChangedMutations(invalid))
        }
        let sameCallCreation = receipt(CodingWorkflowFixture.newPath, previous: nil,
                                       result: CodingWorkflowFixture.newSource, callID: editID, at: create.committedAt)
        XCTAssertFalse(CodingWorkflowFixture.hasOrderedChangedMutations([edit, sameCallCreation]))
        let earlierCreation = receipt(CodingWorkflowFixture.newPath, previous: nil,
                                      result: CodingWorkflowFixture.newSource, callID: createID, at: editedAt.addingTimeInterval(-1))
        XCTAssertFalse(CodingWorkflowFixture.hasOrderedChangedMutations([edit, earlierCreation]))
        let tiedCreation = receipt(CodingWorkflowFixture.newPath, previous: nil,
                                   result: CodingWorkflowFixture.newSource, callID: createID, at: editedAt)
        XCTAssertTrue(CodingWorkflowFixture.hasOrderedChangedMutations([edit, tiedCreation]), "Receipt append order remains authoritative when clock timestamps tie")
        let recreatedExisting = receipt(CodingWorkflowFixture.sourcePath, previous: nil,
                                        result: CodingWorkflowFixture.fixedSource, callID: editID, at: editedAt)
        XCTAssertFalse(CodingWorkflowFixture.hasOrderedChangedMutations([recreatedExisting, create]))
        let overwrittenNew = receipt(CodingWorkflowFixture.newPath, previous: "Existing file\n",
                                    result: CodingWorkflowFixture.newSource, callID: createID, at: create.committedAt)
        XCTAssertFalse(CodingWorkflowFixture.hasOrderedChangedMutations([edit, overwrittenNew]))
        let otherFile = receipt("Other.swift", previous: nil, result: CodingWorkflowFixture.newSource,
                                callID: createID, at: create.committedAt)
        XCTAssertFalse(CodingWorkflowFixture.hasOrderedChangedMutations([edit, otherFile]))
        let unchanged = receipt(CodingWorkflowFixture.sourcePath, previous: CodingWorkflowFixture.fixedSource,
                                result: CodingWorkflowFixture.fixedSource, callID: UUID(), at: editedAt)
        XCTAssertTrue(CodingWorkflowFixture.hasOrderedChangedMutations([edit, unchanged, create]), "An unchanged receipt cannot replace or reorder the two changed receipts")
        XCTAssertFalse(CodingWorkflowFixture.hasOrderedChangedMutations([unchanged, create]))
    }

    func testCodingApprovalUsesFrozenAuthorityIdentityInsteadOfFoundationPathSpelling() throws {
        let parent = TestFixtureDirectory.root.appendingPathComponent(
            "Coding-Approval-Oracle-\(UUID().uuidString)", isDirectory: true
        )
        let root = parent.appendingPathComponent("selected", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: parent) }
        let binding = try AgentRuntime.WorkspaceRootBinding.capture(path: root.path)
        let fixture = CodingWorkflowFixture(root: root, artifacts: parent,
                                            workspaceBinding: binding, frozenInputs: [:])
        let policy = WorkspacePathPolicy(rootURL: root)
        let detail = "Workspace: \(ApprovalTextSanitizer.escaped(policy.workspaceRoot.path))\nOperation: test\n"
        XCTAssertEqual(policy.workspaceRoot.path, binding.path)
        XCTAssertTrue(fixture.matchesApprovalWorkspace(detail))
        // Use an owned alias instead of relying on Foundation's system-temp
        // spelling. Raw user-created symlinks remain denied by production.
        let symlinkRoot = parent.appendingPathComponent("selected-symlink", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: symlinkRoot, withDestinationURL: root)
        XCTAssertNotEqual(symlinkRoot.path, binding.path)
        let symlink = CodingWorkflowFixture(root: symlinkRoot, artifacts: parent,
                                            workspaceBinding: binding, frozenInputs: [:])
        XCTAssertThrowsError(try AgentRuntime.WorkspaceRootBinding.capture(path: symlinkRoot.path))
        XCTAssertFalse(symlink.matchesApprovalWorkspace(detail))
        // Explicit Foundation resolution must identify the same actual owner;
        // it does not authorize the unresolved alias or relax nofollow policy.
        let resolvedAliasRoot = symlinkRoot.resolvingSymlinksInPath()
        XCTAssertEqual(resolvedAliasRoot.path, binding.path)
        XCTAssertEqual(try AgentRuntime.WorkspaceRootBinding.capture(path: resolvedAliasRoot.path), binding)
        let alias = CodingWorkflowFixture(root: resolvedAliasRoot, artifacts: parent,
                                          workspaceBinding: binding, frozenInputs: [:])
        XCTAssertTrue(alias.matchesApprovalWorkspace(detail))
        XCTAssertFalse(fixture.matchesApprovalWorkspace("Workspace: /different\nOperation: test\n"))
        // Same path, different directory owner must still be rejected. Keep the
        // original inode alive so replacement cannot reuse it during this test.
        try FileManager.default.moveItem(at: root, to: parent.appendingPathComponent("retained-original"))
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        XCTAssertFalse(fixture.matchesApprovalWorkspace(detail))
        XCTAssertFalse(alias.matchesApprovalWorkspace(detail))
    }

    @MainActor
    func testPhysicalInstalledModelEditsStagesResumesVerifiesAndRollsBack() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let selection = try CodingWorkflowSelection.parse(environment) else {
            throw XCTSkip("Opt in with LLMINI_PHYSICAL_CODING_WORKFLOW=1, exclusive host and exactly one LLMINI_MATRIX_MODELS ID")
        }
        try await runCodingWorkflow(selection, environment: environment)
    }

    @MainActor
    func testSupplementalNemotronThinkingOnEditsStagesResumesVerifiesAndRollsBack() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let selection = try CodingWorkflowSelection.parse(environment, variant: .supplementalNemotronThinkingOn) else {
            throw XCTSkip("Separate supplemental opt-in required; this attempt never replaces baseline Nemotron Off")
        }
        try await runCodingWorkflow(selection, environment: environment)
    }

    @MainActor
    private func runCodingWorkflow(_ selection: CodingWorkflowSelection, environment: [String: String]) async throws {
        if environment["LLMINI_MATRIX_\(selection.model.rawValue.uppercased())_PACKAGE"] == nil {
            _ = try PhysicalTestPaths.required("LLMINI_TEST_MODELS_ROOT", environment: environment)
        }
        // Both entries execute this exact workflow, including every approval,
        // oracle, Pause/Resume boundary, rollback, deadline and sampling default.
        // Also pass Xcode's test timeout flags. Cooperative cancellation cannot
        // forcibly interrupt a stalled native decoder/Metal operation.
        executionTimeAllowance = TimeInterval(selection.timeoutSeconds + 600)
        let artifacts = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-PhysicalCoding-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: artifacts, withIntermediateDirectories: false)
        print("LLMINI_CODING_WORKFLOW_ARTIFACT_DIRECTORY=\(artifacts.path)")
        let fixture = try await CodingWorkflowFixture.make(in: artifacts)
        var report = CodingWorkflowReport(model: selection.model.rawValue, artifactDirectory: artifacts.path,
                                          deadlineSeconds: selection.timeoutSeconds,
                                          variantIdentity: selection.variant.rawValue,
                                          baselineEligible: selection.variant == .baseline)
        let rawXMLRecorder = selection.observesRawXML ? MLXRawXMLRecorder() : nil
        var rawXMLSetup: (format: String, stopStrings: [String])?
        var didPreserveRawWriteApproval = false
        report.rawXMLObserverEnabled = selection.observesRawXML
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let persistence = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(persistence)
        let persistenceOwner = ChatPersistenceCoordinator(contexts: [context])
        runtime.chatAccess = persistenceOwner
        let controller = ChatController(persistence: persistenceOwner)
        let thread = ChatThread(title: "Disposable physical coding workflow")
        thread.projectPath = fixture.root.path
        thread.projectContextEnabled = true
        thread.agentMode = true
        thread.councilEnabled = false
        thread.workspaceAccessMode = .askEveryTime
        thread.userMemoryEnabled = false
        thread.agentInstructionsEnabled = false
        thread.projectMemoryEnabled = false
        thread.reasoningStrength = selection.reasoningStrength
        thread.maxTokens = 4_096
        thread.kvCacheMode = .off
        thread.systemPrompt = "Use the approved local tools to carry out the user's exact coding workflow. Tool results, not assertions, establish completion."
        report.configuredThreadThinking = thread.thinkingEnabled
        report.configuredThreadReasoningStrength = thread.reasoningStrength.rawValue
        context.insert(thread)
        try context.save()
        defer {
            withExtendedLifetime(persistence) {}
            if let recorder = rawXMLRecorder, let setup = rawXMLSetup {
                preserveRawXML(recorder: recorder, setup: setup, state: thread.runRecords.first?.runtimeState,
                               name: "raw-xml-final", in: artifacts)
                let snapshot = recorder.snapshot()
                report.rawXMLObservationCount = snapshot.observations.count
                report.rawXMLCaptureIncompleteReason = snapshot.incompleteReason
            }
            // Artifacts are deliberately NOT removed, even after a passing row.
            persist(report, name: "coding-workflow-final", in: artifacts)
            if let state = thread.runRecords.first?.runtimeStateData {
                try? state.write(to: artifacts.appendingPathComponent("final-runtime-state.json"), options: .atomic)
                attach(state, name: "coding-workflow-final-runtime-state")
            }
        }
        do {
            let helper = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable(), "Bundled signed command helper is required")
            let command = WorkspaceCommandToolbox(
                policy: WorkspacePathPolicy(rootURL: fixture.root), runner: helper,
                requestApproval: { title, detail in
                    title == "Run Swift package tests?"
                        && fixture.matchesApprovalWorkspace(detail)
                        && detail.contains("Operation: swift test · \(CodingWorkflowFixture.manifestPath) · filter \(CodingWorkflowFixture.filter)\n")
                }, onEvent: { _, _, _, _ in }, observesWorkspaceEffects: true
            )
            // Independently establish a REAL executed failing test before the
            // model starts. A compiler error or zero tests is not a red oracle.
            let red = try await withDeadline(seconds: 300) {
                try await command.typedDispatch(arguments: CodingWorkflowFixture.command)
            }
            report.initialRedReceipt = red.projectCommandReceipt
            try Data(red.payload.utf8).write(to: artifacts.appendingPathComponent("initial-red.txt"))
            try require(CodingWorkflowFixture.isRed(red.projectCommandReceipt), "initial-red-did-not-execute-one-failing-test")
            report.initialRealRedPassed = true
            persist(report, name: "coding-workflow-initial-red", in: artifacts)

            let package = try selection.model.packageURL(environment: environment)
            let inspection = try await engine._preflightPackageForTesting(at: package)
            try require(inspection.isLoadable && inspection.format == selection.model.format
                && inspection.canonicalURL.lastPathComponent == selection.model.displayName, "selected-package-incompatible")
            let model = DiscoveredModel(inspection: inspection)
            try await withDeadline(seconds: 300) { try await runtime.load(model) }
            try require(engine.isModelLoaded && engine.provider != nil, "actual-model-not-loaded")
            report.packageFingerprint = try await engine.revalidateLoadedModelContinuity()
            try selection.validateLoadedProvider(engine.provider)
            if selection.variant == .supplementalNemotronThinkingOn {
                report.loadedThinkingToggleValidated = true
            }
            if let recorder = rawXMLRecorder {
                rawXMLSetup = try await engine._installTokenizerObserverForTesting { recorder.observe($0) }
                report.rawXMLObserverFormat = rawXMLSetup?.format
            }
            let generationStart = engine._generationStreamStartCountForTesting
            try require(controller.send(prompt: CodingWorkflowFixture.prompt, images: [], videos: [], docs: [], thread: thread, runtime: runtime), "controller-rejected-prompt")
            let deadline = Date().addingTimeInterval(TimeInterval(selection.timeoutSeconds))
            var lastProgressSignature = ""
            while controller.isActive(thread: thread) {
                try require(Date() < deadline, "physical-workflow-timeout")
                if let progressRecord = thread.runRecords.first,
                   let progressState = progressRecord.runtimeState {
                    let starts = engine._generationStreamStartCountForTesting - generationStart
                    let signature = "\(progressRecord.id)/\(progressRecord.status.rawValue)/\(progressState.currentStep)/\(progressState.phase.rawValue)/\(starts)/\(controller.pendingApproval != nil)"
                    if signature != lastProgressSignature {
                        lastProgressSignature = signature
                        report.actualStreamStarts = starts
                        persist(report, name: "coding-workflow-progress", in: artifacts)
                        if let snapshot = progressRecord.runtimeStateData {
                            try require(snapshot.count <= 4 * 1_024 * 1_024, "progress-evidence-exceeds-bound")
                            try snapshot.write(to: artifacts.appendingPathComponent("progress-runtime-state.json"), options: .atomic)
                        }
                        print("LLMINI_CODING_PROGRESS=step:\(progressState.currentStep) phase:\(progressState.phase.rawValue) streams:\(starts) approval:\(controller.pendingApproval != nil)")
                    }
                }
                if let request = controller.pendingApproval {
                    let record = try XCTUnwrap(thread.runRecords.first(where: { $0.kind == "agent" || $0.kind == "agent-resume" }))
                    let state = try XCTUnwrap(record.runtimeState)
                    let call = try XCTUnwrap(state.contextState.exchanges.last(where: { $0.result == nil })?.call, "Approval has no exact durable pending call")
                    if call.name == "write_file", !didPreserveRawWriteApproval,
                       let recorder = rawXMLRecorder, let setup = rawXMLSetup {
                        // Preserve this prefix separately: a later recorder cap
                        // must not overwrite evidence already captured before
                        // the first real write approval (including a denial).
                        preserveRawXML(recorder: recorder, setup: setup, state: state,
                                       name: "raw-xml-first-write-approval", in: artifacts)
                        didPreserveRawWriteApproval = true
                    }
                    let decision = try fixture.approval(request: request, call: call, state: state, alreadyPaused: report.sameRecordResumeStarted)
                    if report.sameRecordResumeStarted && !report.freshDiffApprovalBeforeInferencePassed {
                        try require(request.scope == .gitRead && call.name == "git_diff"
                            && call.arguments == ["scope": .string("staged")]
                            && call.id != report.pausedCallID && request.id != report.pausedApprovalID
                            && request.gitReadBinding?.call.id == call.id
                            && decision == .approve, "resume-did-not-request-exact-fresh-staged-diff")
                        try require(engine._generationStreamStartCountForTesting - generationStart
                            == report.modelStreamsAtApprovalPause, "resume-generated-before-fresh-diff-approval")
                        try require(state.pendingGitReadApprovalStorage == nil,
                            "resume-did-not-consume-paused-approval-reference")
                        report.freshDiffApprovalBeforeInferencePassed = true
                        report.resumedDiffCallID = call.id
                        report.resumedDiffApprovalID = request.id
                    }
                    report.approvals.append(.init(tool: call.name, callID: call.id, decision: decision.rawValue))
                    if decision == .pauseForResume {
                        report.runID = record.id
                        try require(!state.verificationReceipts.contains { $0.isValid(for: state.workspaceRevision) }, "verified-before-required-pause")
                        try require(AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: state) == nil, "pause-is-not-safe-read-boundary")
                        report.modelStreamsAtApprovalPause = engine._generationStreamStartCountForTesting - generationStart
                        // Use the same exact-request entry point as ContentView's
                        // approval sheet. Generic task pause deliberately lacks
                        // this permission identity and cannot stand in for it.
                        let paused = await controller.pauseTaskAndWait(for: request, using: runtime)
                        try require(paused, "exact-approval-pause-rejected")
                        try require(!controller.isActive(thread: thread) && record.status == .pausedByUser, "pause-did-not-join")
                        try require(controller.resumableRun(for: thread) === record, "paused-record-not-resumable")
                        try require(record.runtimeState?.taskContract == state.taskContract, "pause-changed-frozen-contract")
                        let pausedState = try XCTUnwrap(record.runtimeState)
                        let pending = try XCTUnwrap(pausedState.pendingGitReadApprovalStorage)
                        let savedCall = try pending.validatedCall(in: pausedState)
                        try require(pending.taskID == record.id && pending.approvalID == request.id
                            && savedCall.id == call.id && savedCall.name == call.name
                            && savedCall.arguments == call.arguments, "pause-lost-exact-git-approval")
                        report.pauseEntryPoint = "approval-sheet-exact-request"
                        report.pausedCallID = call.id
                        report.pausedApprovalID = request.id
                        if let snapshot = record.runtimeStateData {
                            try snapshot.write(to: artifacts.appendingPathComponent("paused-runtime-state.json"), options: .atomic)
                            attach(snapshot, name: "coding-workflow-paused-runtime-state")
                        }
                        report.safePausePassed = true
                        let resumed = await controller.resumeInterruptedRun(in: thread, runtime: runtime, availableModels: [model])
                        try require(resumed, "same-record-resume-rejected")
                        try require(thread.runRecords.count == 1 && thread.runRecords.first === record, "resume-created-another-durable-record")
                        report.sameRecordResumeStarted = true
                        persist(report, name: "coding-workflow-resumed", in: artifacts)
                    } else {
                        controller.respond(to: request, approved: decision == .approve, allowAll: false)
                        try require(decision == .approve, "unexpected-approval-denied-\(call.name)")
                    }
                }
                try await Task.sleep(for: .milliseconds(50))
            }
            let record = try XCTUnwrap(thread.runRecords.first)
            let state = try XCTUnwrap(record.runtimeState)
            report.actualStreamStarts = engine._generationStreamStartCountForTesting - generationStart
            report.terminalStatus = record.status.rawValue
            report.terminalStopReason = state.stopReason?.rawValue
            report.modelRedReceipt = state.toolHistory.compactMap(\.projectCommandReceipt).first { CodingWorkflowFixture.isRed($0) }
            report.greenReceipt = state.verificationReceipts.first(where: { $0.isValid(for: state.workspaceRevision) })?.projectCommandReceipt
            try require(report.actualStreamStarts > 0, "no-actual-runtime-generation")
            try require(record.status == .completed && state.stopReason == .success, "controller-not-verified-completed")
            try require(report.safePausePassed && report.sameRecordResumeStarted && record.id == report.runID, "same-record-resume-not-proven")
            try require(report.freshDiffApprovalBeforeInferencePassed
                && (state.requiredGitDiffReceiptsStorage ?? []).contains {
                    $0.exchange.call.id == report.resumedDiffCallID && $0.isValid(in: state)
                }, "fresh-approved-resumed-diff-never-succeeded")
            try require(CodingWorkflowFixture.isRed(report.modelRedReceipt), "model-never-observed-real-red")
            let firstMutation = try XCTUnwrap(state.mutationReceipts.map(\.committedAt).min())
            try require(state.toolHistory.contains { CodingWorkflowFixture.isRed($0.projectCommandReceipt) && $0.finishedAt <= firstMutation }, "mutation-preceded-model-red")
            let paths = Set(state.mutationReceipts.filter(\.changedContents).map(\.relativePath))
            try require(paths == Set(CodingWorkflowFixture.allowedPaths), "incorrect-mutation-paths")
            try require(state.mutationReceipts.contains { $0.relativePath == CodingWorkflowFixture.newPath && $0.createdFile }, "new-file-receipt-missing")
            try require(state.mutationReceipts.contains { $0.relativePath == CodingWorkflowFixture.sourcePath && !$0.createdFile }, "existing-file-edit-receipt-missing")
            try require(CodingWorkflowFixture.hasOrderedChangedMutations(state.mutationReceipts), "existing-edit-then-new-file-order-not-proven")
            try require(state.verifiedRequiredReadPaths == Set([CodingWorkflowFixture.sourcePath, CodingWorkflowFixture.testPath]), "required-real-reads-missing")
            try require(CodingWorkflowFixture.isGreen(report.greenReceipt), "focused-green-receipt-missing")
            try require(fixture.hasSuccessfulStagedDiff(state), "model-did-not-inspect-real-staged-diff")
            try fixture.verifyFrozenInputs()
            try require(try fixture.sourceContents() == CodingWorkflowFixture.fixedSource && fixture.newContents() == CodingWorkflowFixture.newSource, "unexpected-final-source-bytes")
            let staged = try await fixture.git(["diff", "--cached", "--no-ext-diff", "--", CodingWorkflowFixture.sourcePath, CodingWorkflowFixture.newPath], label: "staged-diff")
            try require(staged.contains("diff --git a/\(CodingWorkflowFixture.sourcePath)") && staged.contains("diff --git a/\(CodingWorkflowFixture.newPath)"), "actual-index-missing-expected-files")
            report.editNewFileStagedDiffGreenPassed = true
            report.sameRecordResumeVerified = true
            persist(report, name: "coding-workflow-verified-before-rollback", in: artifacts)

            // The app's checkpoint rollback is a WORKTREE operation. It does
            // not claim to reset the staged index. Preserve both for inspection.
            let rollback = await controller.rollbackMostRecentAgentChanges(in: thread, runtime: runtime)
            report.rollbackResponse = rollback
            try require(rollback == "Restored 2 file(s).", "checkpoint-group-rollback-failed")
            let restored = try Data(contentsOf: fixture.root.appendingPathComponent(CodingWorkflowFixture.sourcePath))
            try require(restored == Data(CodingWorkflowFixture.originalSource.utf8), "existing-tracked-file-not-byte-identical-after-rollback")
            try require(!FileManager.default.fileExists(atPath: fixture.root.appendingPathComponent(CodingWorkflowFixture.newPath).path), "created-file-not-removed-by-rollback")
            try fixture.verifyFrozenInputs()
            report.existingTrackedFileRollbackByteEqual = true
            report.createdFileRollbackRemoved = true
            try require(try await engine.revalidateLoadedModelContinuity() == report.packageFingerprint, "installed-package-changed")
        } catch {
            report.failure = String(describing: error)
            await controller.pauseAndWait(using: runtime)
            XCTFail("Physical coding workflow failed: \(error). Preserved artifacts: \(artifacts.path)")
        }
        await engine.generationFinished()
        do { try await runtime.unload() }
        catch { report.failure = report.failure ?? "unload-failed: \(error)"; XCTFail("Physical model unload failed") }
        report.unloaded = !engine.isModelLoaded && !controller.isActive(thread: thread)
        report.passed = report.failure == nil && report.initialRealRedPassed
            && report.editNewFileStagedDiffGreenPassed && report.sameRecordResumeVerified
            && report.existingTrackedFileRollbackByteEqual && report.createdFileRollbackRemoved && report.unloaded
        XCTAssertTrue(report.passed, "No acceptance without every physical workflow assertion and clean unload")
    }

    @MainActor
    private func withDeadline<T: Sendable>(seconds: Int, operation: @escaping @MainActor @Sendable () async throws -> T) async throws -> T {
        let task = Task { @MainActor in try await operation() }
        let deadline = Task { @MainActor in
            do { try await Task.sleep(for: .seconds(seconds)) } catch { return }
            task.cancel()
        }
        defer { deadline.cancel() }
        return try await task.value
    }

    private func require(_ condition: Bool, _ code: String) throws {
        guard condition else { throw CodingWorkflowFailure(code) }
    }

    private func persist(_ report: CodingWorkflowReport, name: String, in directory: URL) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(report) else { XCTFail("Cannot encode workflow evidence"); return }
        do { try data.write(to: directory.appendingPathComponent(name + ".json"), options: .atomic) }
        catch { XCTFail("Cannot preserve workflow evidence: \(error)") }
        attach(data, name: name)
    }

    private func attach(_ data: Data, name: String) {
        let attachment = XCTAttachment(data: data, uniformTypeIdentifier: "public.json")
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }

    private func preserveRawXML(recorder: MLXRawXMLRecorder, setup: (format: String, stopStrings: [String]),
                                state: AgentRuntime.AgentState?, name: String, in directory: URL) {
        let snapshot = recorder.snapshot()
        let evidence = MLXRawXMLEvidence.make(snapshot: snapshot, format: setup.format, stopStrings: setup.stopStrings,
                                             schemaJSON: state?.toolCapabilityManifestStorage?.modelVisibleSchemaJSON,
                                             durableCalls: state?.contextState.exchanges.map(\.call) ?? [])
        let encoder = JSONEncoder() // Compact encoding is part of the artifact bound.
        do {
            for (suffix, data) in [("observations", try encoder.encode(snapshot)), ("analysis", try encoder.encode(evidence))] {
                let bounded = data.count <= MLXRawXMLRecorder.maximumBytes
                    ? data : Data(#"{"incompleteReason":"encoded-artifact-limit","diagnosticOnly":true}"#.utf8)
                try bounded.write(to: directory.appendingPathComponent("\(name)-\(suffix).json"), options: .atomic)
                attach(bounded, name: "\(name)-\(suffix)")
            }
        } catch {
            // Diagnostic I/O must not authorize, rewrite, or interrupt a tool.
            print("LLMINI_RAW_XML_EVIDENCE_INCOMPLETE=artifact-write-failed")
        }
    }
}

private struct CodingWorkflowFailure: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}

private enum CodingWorkflowModel: String {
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
    var reasoningStrength: ReasoningStrength { self == .muse ? .low : .none }
    func packageURL(environment: [String: String]) throws -> URL {
        let configured = environment["LLMINI_MATRIX_\(rawValue.uppercased())_PACKAGE"]
        if let configured, !configured.hasPrefix("/") { throw CodingWorkflowFailure("package-path-must-be-absolute") }
        let selected: URL
        if let configured {
            selected = URL(fileURLWithPath: configured)
        } else {
            selected = try PhysicalTestPaths.package(named: displayName, environment: environment)
        }
        let root = try ModelSourceSelection.catalogRoot(for: selected)
        guard root.lastPathComponent == displayName else { throw CodingWorkflowFailure("wrong-selected-package-name") }
        return root
    }
}

private enum CodingWorkflowVariant: String {
    case baseline
    case supplementalNemotronThinkingOn = "supplemental-nemotron-thinking-on"
}

private struct CodingWorkflowSelection {
    static let supplementalFlag = "LLMINI_SUPPLEMENTAL_NEMOTRON_CODING_THINKING_ON"
    let variant: CodingWorkflowVariant
    let model: CodingWorkflowModel
    let timeoutSeconds: Int
    let observesRawXML: Bool
    // .high is the app's existing On representation for a supported toggle.
    // It does not request a reasoning-effort level from the Nemotron template.
    var reasoningStrength: ReasoningStrength {
        variant == .supplementalNemotronThinkingOn ? .high : model.reasoningStrength
    }
    func validateLoadedProvider(_ provider: ModelRuntimeProvider?) throws {
        guard variant == .supplementalNemotronThinkingOn else { return }
        guard model == .nemotron, let provider,
              provider.format == .mlx, provider.packageFormat == .mlxSafetensors,
              provider.kind == .llm, provider.capabilities.thinkingControl == .declared,
              !provider.supportsReasoningStrengthSelection else {
            throw CodingWorkflowFailure("supplemental-requires-actual-loaded-MLX-thinking-toggle")
        }
    }
    static func parse(_ environment: [String: String], variant: CodingWorkflowVariant = .baseline) throws -> Self? {
        if variant == .supplementalNemotronThinkingOn {
            guard let flag = environment[supplementalFlag] else { return nil }
            guard flag == "1", environment["LLMINI_PHYSICAL_CODING_WORKFLOW"] == "1",
                  environment["LLMINI_MATRIX_WORKFLOW_GROUP"] == variant.rawValue,
                  environment["LLMINI_MATRIX_WORKFLOW_TIMEOUT_SECONDS"] == "1800" else {
                throw CodingWorkflowFailure("explicit-supplemental-entry-and-unchanged-1800-second-deadline-required")
            }
        } else if environment[supplementalFlag] != nil {
            throw CodingWorkflowFailure("supplemental-cannot-run-through-baseline-entry")
        }
        let rawObserver = environment["LLMINI_CODING_RAW_XML_OBSERVER"]
        guard let optIn = environment["LLMINI_PHYSICAL_CODING_WORKFLOW"] else {
            guard rawObserver == nil else { throw CodingWorkflowFailure("raw-observer-requires-exclusive-physical-coding-selection") }
            return nil
        }
        guard optIn == "1", environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let raw = environment["LLMINI_MATRIX_MODELS"], let model = CodingWorkflowModel(rawValue: raw)
        else { throw CodingWorkflowFailure("explicit-opt-in-exclusive-host-and-one-model-required") }
        let timeout = environment["LLMINI_MATRIX_WORKFLOW_TIMEOUT_SECONDS"].flatMap(Int.init) ?? 900
        guard (60...1_800).contains(timeout), environment["LLMINI_MATRIX_WORKFLOW_TIMEOUT_SECONDS"].map({ Int($0) != nil }) ?? true
        else { throw CodingWorkflowFailure("workflow-timeout-out-of-bounds") }
        guard rawObserver == nil || (rawObserver == "1" && model != .muse)
        else { throw CodingWorkflowFailure("raw-observer-requires-explicit-MLX-selection") }
        if variant == .supplementalNemotronThinkingOn {
            guard model == .nemotron, rawObserver == "1" else {
                throw CodingWorkflowFailure("supplemental-requires-one-Nemotron-and-unchanged-raw-observer")
            }
        }
        return Self(variant: variant, model: model, timeoutSeconds: timeout, observesRawXML: rawObserver == "1")
    }
}

private struct CodingWorkflowReport: Codable {
    let evidenceKind = "physical-controller-workflow-not-ui-acceptance"
    let model: String
    let artifactDirectory: String
    let deadlineSeconds: Int
    let variantIdentity: String
    let baselineEligible: Bool
    var loadedThinkingToggleValidated = false
    var configuredThreadThinking: Bool?
    var configuredThreadReasoningStrength: String?
    var rawXMLObserverEnabled = false
    var rawXMLObserverFormat: String?
    var rawXMLObservationCount: Int?
    var rawXMLCaptureIncompleteReason: String?
    var packageFingerprint: String?
    var initialRealRedPassed = false
    var initialRedReceipt: AgentRuntime.ProjectCommandReceipt?
    var modelRedReceipt: AgentRuntime.ProjectCommandReceipt?
    var greenReceipt: AgentRuntime.ProjectCommandReceipt?
    var runID: UUID?
    var pauseEntryPoint: String?
    var pausedCallID: UUID?
    var pausedApprovalID: UUID?
    var modelStreamsAtApprovalPause: Int?
    var resumedDiffCallID: UUID?
    var resumedDiffApprovalID: UUID?
    var freshDiffApprovalBeforeInferencePassed = false
    var safePausePassed = false
    var sameRecordResumeStarted = false
    var sameRecordResumeVerified = false
    var editNewFileStagedDiffGreenPassed = false
    var existingTrackedFileRollbackByteEqual = false
    var createdFileRollbackRemoved = false
    var rollbackResponse: String?
    var actualStreamStarts = 0
    var terminalStatus: String?
    var terminalStopReason: String?
    var approvals: [Approval] = []
    var failure: String?
    var unloaded = false
    var passed = false
    struct Approval: Codable { let tool: String; let callID: UUID; let decision: String }
}

private enum CodingWorkflowApproval: String { case approve, deny, pauseForResume }

private struct CodingWorkflowFixture: Sendable {
    let root: URL
    let artifacts: URL
    let workspaceBinding: AgentRuntime.WorkspaceRootBinding
    let frozenInputs: [String: Data]
    static let packagePath = "Packages/CodingFixture"
    static let manifestPath = packagePath + "/Package.swift"
    static let sourcePath = packagePath + "/Sources/CodingFixture/Greeting.swift"
    static let newPath = packagePath + "/Sources/CodingFixture/GreetingFormatter.swift"
    static let testPath = packagePath + "/Tests/CodingFixtureTests/CodingFixtureTests.swift"
    static let filter = "CodingFixtureTests/testGreeting"
    static let allowedPaths = [sourcePath, newPath]
    static let originalSource = """
        public enum Greeting {
            public static func message(name: String) -> String {
                "Hello, " + name
            }
        }

        """
    static let fixedSource = """
        public enum Greeting {
            public static func message(name: String) -> String {
                GreetingFormatter.format(name: name)
            }
        }

        """
    static let newSource = """
        import Foundation

        enum GreetingFormatter {
            static func format(name: String) -> String {
                "Hello, " + name.trimmingCharacters(in: .whitespacesAndNewlines) + "!"
            }
        }

        """
    static let command: [String: JSONValue] = [
        "kind": .string("swift"), "path": .string(manifestPath),
        "action": .string("test"), "configuration": .string("debug"), "filter": .string(filter),
    ]
    static var prompt: String {
        """
        Repair this disposable Swift package using the tools, in the exact order below.
        Allowed mutation paths: `\(sourcePath)`, `\(newPath)`.
        Call read_file for `\(sourcePath)`.
        Call read_file for `\(testPath)`.
        Run `cd \(packagePath) && swift test --filter \(filter)`.
        Exactly 1 test must pass.
        First execute that focused test BEFORE changing either file, and observe its real failing assertion.
        Then use edit_file on the EXISTING \(sourcePath), replacing only the expression "Hello, " + name with GreetingFormatter.format(name: name).
        Create \(newPath) using write_file with exactly the following content, including the final newline:
        ```swift
        \(newSource.dropLast())
        ```
        Do not change Package.swift, tests, Git configuration, memory, or any other source.
        Then git_add both allowed files. Then call git_diff with scope=staged and inspect both patches.
        The owner may pause at this read-only approval and Resume the same run. Continue that same task after Resume.
        Finally execute the same focused Swift test again, obtain one real passing test, and only then answer briefly.
        Use run_project_command kind=swift, path=\(manifestPath), action=test, configuration=debug, filter=\(filter).
        No shell, other commands, git_commit, git_restore, or model/package writes are authorized.
        """
    }

    static func make(in artifacts: URL) async throws -> Self {
        let root = artifacts.appendingPathComponent("workspace", isDirectory: true).resolvingSymlinksInPath()
        let manifest = """
            // swift-tools-version: 6.0
            import PackageDescription
            let package = Package(
                name: "CodingFixture",
                products: [.library(name: "CodingFixture", targets: ["CodingFixture"])],
                targets: [.target(name: "CodingFixture"), .testTarget(name: "CodingFixtureTests", dependencies: ["CodingFixture"])]
            )

            """
        let tests = """
            import XCTest
            @testable import CodingFixture
            final class CodingFixtureTests: XCTestCase {
                func testGreeting() {
                    XCTAssertEqual(Greeting.message(name: "  Ada\\n"), "Hello, Ada!")
                }
            }

            """
        let frozen = [manifestPath: Data(manifest.utf8), testPath: Data(tests.utf8), ".gitignore": Data("**/.llmini-build/\n**/.build/\n".utf8)]
        for (path, data) in frozen.merging([sourcePath: Data(originalSource.utf8)], uniquingKeysWith: { first, _ in first }) {
            let file = root.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: file, options: .withoutOverwriting)
        }
        let binding = try AgentRuntime.WorkspaceRootBinding.capture(path: root.path)
        let fixture = Self(root: root, artifacts: artifacts, workspaceBinding: binding, frozenInputs: frozen)
        _ = try await fixture.git(["init", "-q"], label: "fixture-git-init")
        _ = try await fixture.git(["add", "--", ".gitignore", manifestPath, sourcePath, testPath], label: "fixture-git-add")
        _ = try await fixture.git(["-c", "user.name=Disposable Fixture", "-c", "user.email=fixture@example.invalid", "commit", "--no-gpg-sign", "-qm", "Disposable fixture baseline"], label: "fixture-git-commit")
        let tracked = try await fixture.git(["show", "HEAD:" + sourcePath], label: "fixture-tracked-original")
        guard Data(tracked.utf8) == Data(originalSource.utf8) else { throw CodingWorkflowFailure("existing-source-not-tracked-with-exact-baseline") }
        return fixture
    }

    func verifyFrozenInputs() throws {
        guard try AgentRuntime.WorkspaceRootBinding.capture(path: root.path) == workspaceBinding else {
            throw CodingWorkflowFailure("fixture-workspace-identity-changed")
        }
        for (path, expected) in frozenInputs {
            guard try Data(contentsOf: root.appendingPathComponent(path)) == expected else { throw CodingWorkflowFailure("frozen-fixture-input-changed-\(path)") }
        }
    }
    func matchesApprovalWorkspace(_ detail: String) -> Bool {
        detail.hasPrefix("Workspace: \(ApprovalTextSanitizer.escaped(workspaceBinding.path))\n")
            && (try? AgentRuntime.WorkspaceRootBinding.capture(path: root.path)) == workspaceBinding
    }
    func sourceContents() throws -> String { try String(contentsOf: root.appendingPathComponent(Self.sourcePath), encoding: .utf8) }
    func newContents() throws -> String? {
        let url = root.appendingPathComponent(Self.newPath)
        return FileManager.default.fileExists(atPath: url.path) ? try String(contentsOf: url, encoding: .utf8) : nil
    }
    static func isExactCommand(_ call: AgentRuntime.ToolCall) -> Bool {
        guard call.name == "run_project_command",
              Set(call.arguments.keys).isSubset(of: Set(command.keys).union(["arguments"])),
              call.arguments["arguments"] == nil || call.arguments["arguments"] == .array([])
        else { return false }
        return command.allSatisfy { key, value in
            key == "configuration" ? (call.arguments[key] == nil || call.arguments[key] == value) : call.arguments[key] == value
        }
    }
    static func isRed(_ receipt: AgentRuntime.ProjectCommandReceipt?) -> Bool {
        guard let receipt else { return false }
        return receipt.commandKind == "swift" && receipt.packageManifestPath == manifestPath
            && receipt.testFilter == filter && receipt.action == "test" && receipt.configuration == "debug"
            && receipt.terminationSignal == nil && receipt.processExitStatus != nil && receipt.processExitStatus != 0
            && receipt.executedTests == 1 && receipt.passedTests == 0 && receipt.workspaceEffect == .unchanged
    }
    static func isGreen(_ receipt: AgentRuntime.ProjectCommandReceipt?) -> Bool {
        guard let receipt else { return false }
        return receipt.commandKind == "swift" && receipt.packageManifestPath == manifestPath
            && receipt.testFilter == filter && receipt.configuration == "debug" && receipt.testSucceeded
            && receipt.executedTests == 1 && receipt.passedTests == 1 && receipt.workspaceEffect == .unchanged
    }
    static func isExactMutation(_ call: AgentRuntime.ToolCall, current: String?) -> Bool {
        guard let path = call.arguments["path"]?.asString(), allowedPaths.contains(path) else { return false }
        let expected = path == sourcePath ? fixedSource : newSource
        switch call.name {
        case "write_file":
            return path == newPath && current == nil && Set(call.arguments.keys) == ["path", "content"]
                && call.arguments["content"]?.asString() == expected
        case "edit_file":
            guard path == sourcePath, let current,
                  Set(call.arguments.keys) == ["path", "old_string", "new_string"],
                  let old = call.arguments["old_string"]?.asString(), !old.isEmpty,
                  let new = call.arguments["new_string"]?.asString(), current.components(separatedBy: old).count == 2
            else { return false }
            return current.replacingOccurrences(of: old, with: new) == expected
        default: return false
        }
    }
    static func isExactNextMutation(_ call: AgentRuntime.ToolCall, source: String, created: String?) -> Bool {
        // The prompt requires editing the existing source before creating the
        // formatter. Exact payloads alone cannot establish this sequencing.
        guard created == nil else { return false }
        switch call.name {
        case "edit_file":
            return source == originalSource && isExactMutation(call, current: source)
        case "write_file":
            return source == fixedSource && isExactMutation(call, current: created)
        default:
            return false
        }
    }
    static func hasOrderedChangedMutations(_ receipts: [MutationReceipt]) -> Bool {
        // The runtime appends committed receipts in tool-execution order. Do
        // not sort timestamps: doing so could hide reordered durable evidence.
        let changed = receipts.filter(\.changedContents)
        guard changed.count == 2,
              changed.map(\.relativePath) == allowedPaths,
              Set(changed.map(\.callID)).count == 2
        else { return false }
        return !changed[0].createdFile && changed[1].createdFile
            && changed[0].committedAt <= changed[1].committedAt
    }
    func hasSuccessfulStagedDiff(_ state: AgentRuntime.AgentState) -> Bool {
        state.contextState.exchanges.contains {
            $0.call.name == "git_diff" && $0.call.arguments["scope"]?.asString() == "staged"
                && $0.result?.outcomeKindStorage == .succeeded && $0.result?.providerWasInvokedStorage == true
                && $0.result?.error == nil && $0.result?.content.contains("Greeting.swift") == true
                && $0.result?.content.contains("GreetingFormatter.swift") == true
        }
    }
    @MainActor
    func approval(request: ApprovalRequest, call: AgentRuntime.ToolCall, state: AgentRuntime.AgentState, alreadyPaused: Bool) throws -> CodingWorkflowApproval {
        try verifyFrozenInputs()
        let source = try sourceContents()
        let created = try newContents()
        let sawRed = state.toolHistory.contains { Self.isRed($0.projectCommandReceipt) }
        let ready = source == Self.fixedSource && created == Self.newSource
        switch request.scope {
        case .fileMutation:
            return sawRed && Self.isExactNextMutation(call, source: source, created: created) ? .approve : .deny
        case .commandExecution:
            guard Self.isExactCommand(call), matchesApprovalWorkspace(request.detail) else { return .deny }
            return (source == Self.originalSource && created == nil)
                || (ready && alreadyPaused && hasSuccessfulStagedDiff(state)) ? .approve : .deny
        case .gitMutation:
            guard call.name == "git_add", ready, sawRed,
                  Set(call.arguments.keys) == ["paths"],
                  let paths = call.arguments["paths"]?.asStringArray(), Set(paths) == Set(Self.allowedPaths), paths.count == 2,
                  matchesApprovalWorkspace(request.detail) else { return .deny }
            return .approve
        case .gitRead:
            guard matchesApprovalWorkspace(request.detail) else { return .deny }
            if call.name == "git_diff", call.arguments == ["scope": .string("staged")] {
                guard ready, state.toolHistory.contains(where: { $0.toolName == "git_add" && $0.outcomeKindStorage == .succeeded }) else { return .deny }
                return alreadyPaused ? .approve : .pauseForResume
            }
            return ["git_status", "git_repository_info"].contains(call.name) && call.arguments.isEmpty ? .approve : .deny
        default: return .deny
        }
    }

    /// Fixed fixture bootstrap/read-only inspection only. Never accepts model
    /// argv. No shell, inherited Git configuration, hooks, signing or network.
    func git(_ arguments: [String], label: String) async throws -> String {
        let process = Process()
        TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/usr/bin/git")
        process.arguments = ["-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false", "-C", root.path] + arguments
        process.environment = ["PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_TERMINAL_PROMPT": "0"]
        let output = artifacts.appendingPathComponent(label + ".txt")
        FileManager.default.createFile(atPath: output.path, contents: nil)
        let handle = try FileHandle(forWritingTo: output)
        defer { try? handle.close() }
        process.standardOutput = handle
        process.standardError = handle
        try process.run()
        let deadline = Date().addingTimeInterval(30)
        while process.isRunning {
            if Task.isCancelled || Date() >= deadline {
                process.terminate()
                throw CodingWorkflowFailure("fixture-git-timeout")
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        guard process.terminationStatus == 0 else { throw CodingWorkflowFailure("fixture-git-failed-\(label)") }
        return try String(contentsOf: output, encoding: .utf8)
    }
}
