import Foundation
import MLXLMCommon
import MLXVLM
import Jinja
import Tokenizers
import XCTest
@testable import LLMini

private actor AgentRuntimeTestCounter {
    private var value = 0

    func increment() -> Int {
        value += 1
        return value
    }

    func current() -> Int { value }
}

private actor AgentRuntimeStateRecorder {
    private var values: [AgentRuntime.AgentState] = []

    func append(_ state: AgentRuntime.AgentState) {
        values.append(state)
    }

    func phases() -> [AgentRuntime.AgentPhase] { values.map(\.phase) }
}

final class AgentRuntimeTests: XCTestCase {
    func testEmptyToolFailuresHavePlainDiagnosticsWithoutRewritingProviderOutput() {
        let error = AgentRuntime.ToolError.providerFailure("working directory unavailable")
        func result(_ content: String, error: AgentRuntime.ToolError?) -> AgentRuntime.ToolResult {
            .init(callID: UUID(), toolName: "terminal", content: content, error: error,
                  startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false)
        }
        for empty in ["", " \n\t"] {
            XCTAssertEqual(result(empty, error: error).content,
                           "Error: Tool failed: working directory unavailable")
            XCTAssertEqual(result(empty, error: nil).content, empty)
        }
        let diagnostic = "[exit status 1]\ncompiler: café failed\n"
        XCTAssertEqual(result(diagnostic, error: error).content, diagnostic)
        let output = "[exit status 0]\ncomplete\n"
        XCTAssertEqual(result(output, error: nil).content, output)
    }

    func testRepeatedMutationsAndReadsReachProvider() async throws {
        let provider = AgentRuntime.ClosureToolProvider(definitions: [
            .init(name: "patch", description: "Mutate", permission: .workspaceMutation),
            .init(name: "read_file", description: "Read", permission: .readOnly),
        ]) { _, _ in .success("OK") }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime)
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID())
        for _ in 0..<10 {
            let result = await loop.execute(.init(name: "patch"), context: context)
            XCTAssertTrue(result.succeeded, result.content)
        }
        for _ in 0..<2 {
            let result = await loop.execute(.init(name: "read_file"), context: context)
            XCTAssertTrue(result.succeeded)
        }
        let repeated = await loop.execute(.init(name: "read_file"), context: context)
        XCTAssertTrue(repeated.succeeded)
        let edit = await loop.execute(.init(name: "patch"), context: context)
        XCTAssertTrue(edit.succeeded)
        let fresh = await loop.execute(.init(name: "read_file"), context: context)
        XCTAssertTrue(fresh.succeeded)
    }


    func testNamedCreationObjectListKeepsCaseAndDoesNotCaptureExamplesOrCommands() {
        let positives: [(String, [String])] = [
            ("Create the files Calculator.swift and App.swift.", ["Calculator.swift", "App.swift"]),
            ("Создай Sources/Calculator.swift и Sources/App.swift.", ["Sources/Calculator.swift", "Sources/App.swift"]),
            ("Crée les fichiers `Calculator.swift` et `App.swift`.", ["Calculator.swift", "App.swift"]),
            ("Create the files:\n- Calculator.swift\n- App.swift", ["Calculator.swift", "App.swift"]),
            ("Create Calculator.swift using Examples/Reference.swift.", ["Calculator.swift"]),
            ("Create Calculator.swift and build Package.swift.", ["Calculator.swift"]),
            ("Calculator.swiftとApp.swiftを作成してください。", ["Calculator.swift", "App.swift"]),
            ("`Calculator.swift`と`App.swift`を作成してください。", ["Calculator.swift", "App.swift"]),
            ("`Calculator.swiftとApp.swift`を作成してください。", ["Calculator.swiftとApp.swift"]),
            ("Calculator.swift와 App.swift를 만들어 주세요.", ["Calculator.swift", "App.swift"]),
            ("Create Archive.tar.gz and .local/Sources/App.swift.", ["Archive.tar.gz", ".local/Sources/App.swift"]),
            ("Create A.swift, B.swift, and C.swift.", ["A.swift", "B.swift", "C.swift"]),
            ("Создай A.swift, B.swift и также C.swift.", ["A.swift", "B.swift", "C.swift"]),
            ("Do not create Old.swift, but create New.swift.", ["New.swift"]),
            ("Не создавай Old.swift, но создай New.swift.", ["New.swift"]),
            ("Create Dockerfile, Makefile, and .gitignore.", ["Dockerfile", "Makefile", ".gitignore"]),
            ("Создай .env и README.", [".env", "README"]),
            ("Create README.swift.", ["README.swift"]),
            ("Create the files notes and data.", ["notes", "data"]),
            ("Create an empty file named scratch with no contents.", ["scratch"]),
            ("Создай файлы заметки и данные.", ["заметки", "данные"]),
            ("Crée le fichier notes.", ["notes"]),
            ("Create `notes` and `data`.", ["notes", "data"]),
            ("Create a file with the name notes.", ["notes"]),
            ("Create a file called in.", ["in"]),
            ("Create ../Outside.swift", ["../Outside.swift"]),
        ]
        for (prompt, paths) in positives {
            XCTAssertEqual(AgentRuntime.AgentState(task: prompt).requiredArtifactPaths, paths, prompt)
        }
        for prompt in [
            "Do not create Calculator.swift or App.swift.",
            "Не создавай Calculator.swift; просто дай совет.",
            "Should I create Calculator.swift?", "Explain the instruction «Create Calculator.swift».",
            "Write a summary of Calculator.swift.", "Crée un résumé de Calculator.swift.",
            "Example:\n```text\nCreate Calculator.swift\n```\nExplain this example.",
            "Calculator.swiftを作成しないでください。", "Calculator.swift 파일을 만들지 마세요.",
            "Write `a summary` of this project.",
        ] {
            let state = AgentRuntime.AgentState(task: prompt)
            XCTAssertTrue(state.requiredArtifactPaths.isEmpty, prompt)
            XCTAssertTrue(state.completionRequirements.isEmpty, prompt)
        }
        for (prompt, bundle) in [("Create Calculator.app", "Calculator.app"),
            ("Create PocketLedger.app", "PocketLedger.app"), ("Создай PocketLedger.app", "PocketLedger.app")] {
            let state = AgentRuntime.AgentState(task: prompt)
            XCTAssertEqual(state.requiredArtifactPaths, [bundle], "A named app needs its own current bundle proof")
            XCTAssertEqual(state.completionRequirements, [.workspaceMutation], prompt)
        }
        for prompt in ["Create the directory Sources.swift", "Создай папку Sources.swift",
            "Create files in docs.", "Create a file containing an example."] {
            let state = AgentRuntime.AgentState(task: prompt)
            XCTAssertTrue(state.requiredArtifactPaths.isEmpty, "A generic directory is not a named regular-file criterion: \(prompt)")
            XCTAssertEqual(state.completionRequirements, [.workspaceMutation], prompt)
        }
    }

    func testNamedCreationListStopsAtAnExecutionDirectiveAndPreservesLiteralVerbNames() {
        for prompt in [
            "Create the file Calculator.swift and build the app.",
            "Create the files Calculator.swift and test the project.",
            "Create files Calculator.swift and run App.swift.",
            "Создай файлы Calculator.swift и собери приложение.",
        ] {
            let state = AgentRuntime.AgentState(task: prompt)
            XCTAssertEqual(state.requiredArtifactPaths, ["Calculator.swift"], prompt)
            XCTAssertNil(state.taskContract?.exactAllowedMutationPaths)
        }
        let build = AgentRuntime.AgentState(task: "Create the file Calculator.swift and build the app.")
        XCTAssertEqual(build.completionRequirements, [.workspaceMutation, .build])
        for (prompt, paths) in [
            ("Create a file called build.", ["build"]),
            ("Create files notes and build.", ["notes", "build"]),
            ("Create files notes, build, and data.", ["notes", "build", "data"]),
            ("Create files notes and `build`.", ["notes", "build"]),
        ] {
            XCTAssertEqual(AgentRuntime.AgentState(task: prompt).requiredArtifactPaths, paths, prompt)
        }
    }

    func testCoordinatedPositiveCommandsRetainNamedAppBundleObligations() {
        for prompt in [
            "Include real Swift tests, run them, and make a valid PocketLedger.app bundle inside this workspace.",
            "Create Calculator.swift and make a valid PocketLedger.app bundle.",
            "Добавь тесты, прогони их, и создай корректный PocketLedger.app внутри проекта.",
        ] {
            let state = AgentRuntime.AgentState(task: prompt)
            XCTAssertTrue(state.requiredArtifactPaths.contains("PocketLedger.app"), prompt)
            XCTAssertTrue(state.completionRequirements.contains(.workspaceMutation), prompt)
            XCTAssertNil(state.taskContract?.exactAllowedMutationPaths)
        }
        for prompt in [
            "Do not run tests and make PocketLedger.app.",
            "Explain how to run tests and make PocketLedger.app.",
            "Не запускай тесты и создай PocketLedger.app.",
            "Example:\n```text\nInclude tests and make PocketLedger.app.\n```\nExplain the example.",
        ] {
            XCTAssertTrue(AgentRuntime.AgentState(task: prompt).requiredArtifactPaths.isEmpty, prompt)
        }
    }

    func testCoordinatedCreationDoesNotSplitQuotedLiteralFileNames() {
        for quoted in ["`Docs/one, and make Two.app`", "\"Docs/one, and make Two.app\""] {
            let literal = "Docs/one, and make Two.app"
            let single = AgentRuntime.AgentState(task: "Create \(quoted).")
            XCTAssertEqual(single.requiredArtifactPaths, [literal])
            let coordinated = AgentRuntime.AgentState(task: "Create \(quoted) and make a valid Real.app bundle.")
            XCTAssertEqual(coordinated.requiredArtifactPaths, [literal, "Real.app"])
            let named = AgentRuntime.AgentState(task: "Create a file called \(quoted).")
            XCTAssertEqual(named.requiredArtifactPaths, [literal])
            XCTAssertNil(single.taskContract?.exactAllowedMutationPaths)
        }
        XCTAssertEqual(AgentRuntime.AgentState(task: "\"Calculator.swiftとApp.swift\"を作成してください").requiredArtifactPaths,
            ["Calculator.swiftとApp.swift"], "Japanese connector normalization must also preserve the exact double-quoted label")
    }







    func testUnverifiedFinishPreservesSuccessForAnswersAndConfirmedWork() async throws {
        let workspace = TestFixtureDirectory.root.appendingPathComponent("ConfirmedBuildArtifact-\(UUID())")
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: workspace) }
        try Data("struct Calculator {}".utf8).write(to: workspace.appendingPathComponent("Calculator.swift"))
        let answering = AgentRuntime.StateStore(state: .init(task: "Explain what this project does."))
        let answer = await answering.finish(answer: "The project is a local chat application.")
        XCTAssertEqual(answer.stopReason, .success)
        XCTAssertNil(answer.unconfirmedAtFinishStorage)
        var confirmed = AgentRuntime.AgentState(task: "Create the file Calculator.swift and build the app.")
        XCTAssertEqual(confirmed.completionRequirements, [.workspaceMutation, .build])
        confirmed.mutationReceipts = [MutationReceipt(callID: UUID(), relativePath: "Calculator.swift",
            previousContents: Data(), resultingContents: Data("struct Calculator {}".utf8))]
        confirmed.verificationReceipts = [.init(requirement: .build, revision: confirmed.workspaceRevision,
            toolName: "run_project_command", action: "build", succeeded: true,
            recordedAt: .now, callID: UUID(),
            workspaceObservation: .complete(fingerprint: "fixture", entryCount: 1),
            projectCommandReceipt: .init(commandKind: "swift", action: "build",
                packageManifestPath: nil, testFilter: nil, processExitStatus: 0,
                terminationSignal: nil, executedTests: nil, passedTests: nil))]
        confirmed.unconfirmedAtFinishStorage = ["files", "build"]
        let store = AgentRuntime.StateStore(state: confirmed)
        _ = await store.noteRequiredArtifactVerification(try AgentRequiredArtifactVerifier.capture(
            state: confirmed, policy: WorkspacePathPolicy(rootURL: workspace)))
        let state = await store.finish(answer: "Completed. Build succeeded.")
        XCTAssertEqual(state.stopReason, .success)
        XCTAssertEqual(state.phase, .finished)
        XCTAssertNil(state.unconfirmedAtFinishStorage, "Earlier uncertainty is reassessed from current receipts")
    }

    func testUnverifiedCompletionStatusIsTerminalAndAllowsFreshWork() throws {
        let status = try XCTUnwrap(AgentRunStatus(rawValue: "incomplete"))
        XCTAssertFalse(status.retainsLoadedModel)
        XCTAssertFalse(ChatModelRoutingPolicy.preventsReassignment(status))
        XCTAssertFalse(StructuredRunPresentationPolicy.showsStructuredPresentation(
            agentMode: false, councilEnabled: false, isGenerating: true, latestRunStatus: status))
        let scheduled = ScheduledTaskRunStatusPolicy.status(for: status)
        XCTAssertEqual(scheduled.rawValue, "incomplete")
        XCTAssertTrue(scheduled.isTerminal)
    }


    func testUnverifiedCompletionToolActivityDoesNotPresentSuccess() {
        let presentation = ToolActivityPresentation.make(toolName: "agent_completed",
            summary: "unconfirmed:files,build",
            result: "The model ended its turn; the app could not confirm: files, build.")
        XCTAssertEqual(presentation.action, "Incomplete")
        XCTAssertNotEqual(presentation.resultTone, .success)
        XCTAssertNotEqual(presentation.systemImage, "checkmark.circle.fill")
        let complete = ToolActivityPresentation.make(toolName: "agent_completed", summary: "2 files changed")
        XCTAssertEqual(complete.action, "Completed")
        XCTAssertEqual(complete.resultTone, .success)
    }

    func testUnverifiedDelegatedCompletionToolActivityDoesNotPresentSuccess() {
        let presentation = ToolActivityPresentation.make(toolName: "delegate_task",
            summary: "unconfirmed:files,build · Create the file Calculator.swift and build the app.",
            result: "Child ended incomplete: files, build.", outcomeKind: .succeeded)
        XCTAssertEqual(presentation.action, "Delegated")
        XCTAssertNotEqual(presentation.result, "completed")
        XCTAssertNotEqual(presentation.resultTone, .success)
        let complete = ToolActivityPresentation.make(toolName: "delegate_task",
            summary: "Inspect one module", result: "Child completed: inspected.", outcomeKind: .succeeded)
        XCTAssertEqual(complete.result, "completed")
        XCTAssertEqual(complete.resultTone, .success)
    }


    @MainActor
    func testUnverifiedLegacyCompletedRecordReadsIncompleteWithoutChangingStorage() {
        for missing in [nil, [], ["files", "build"]] as [[String]?] {
            let record = AgentRunRecord(goal: "Create the file Calculator.swift and build the app.", status: .completed)
            var state = AgentRuntime.AgentState(task: record.goal)
            state.unconfirmedAtFinishStorage = missing
            record.runtimeState = state
            XCTAssertEqual(record.status.rawValue, missing?.isEmpty == false ? "incomplete" : "completed")
            XCTAssertEqual(record.statusStorage, "completed", "Reading legacy uncertainty does not mutate owner data")
        }
    }

    /// gemma-4 on MLX wrote file content without string quotes and the reader
    /// split it into argument names at its commas.
    func testSplitValueNamesExplainTheMissingStringQuotes() {
        let definition = AgentRuntime.ToolDefinition(name: "write_file", description: "Write", arguments: [
            "path": .init(kind: .string, isRequired: true), "content": .init(kind: .string, isRequired: true),
        ], permission: .workspaceMutation)
        let split = AgentRuntime.ToolCall(name: "write_file", arguments: [
            "path": .string("A.swift"), "content": .string("struct Task: Codable"), " Equatable {\n    var id": .string("1"),
        ])
        XCTAssertThrowsError(try definition.validate(split)) { error in
            XCTAssertTrue(error.localizedDescription.contains("string quotes"), error.localizedDescription)
        }
        let plain = AgentRuntime.ToolCall(name: "write_file", arguments: [
            "path": .string("A.swift"), "content": .string("x"), "mode": .string("append"),
        ])
        XCTAssertThrowsError(try definition.validate(plain)) { error in
            XCTAssertFalse(error.localizedDescription.contains("string quotes"), "An ordinary unknown name is just unknown")
        }
    }

    func testCompletionDoesNotDemandMutationAgainAfterTypedPermissionDenial() async throws {
        let initial = AgentRuntime.AgentState(task: "Change denied.txt to DENIED_CHANGE.")
        let store = AgentRuntime.StateStore(state: initial)
        let call = AgentRuntime.ToolCall(name: "write_file", arguments: [
            "path": .string("denied.txt"), "content": .string("DENIED_CHANGE\n"),
        ])
        _ = await store.preparingTool(call)
        _ = await store.record(.init(callID: call.id, toolName: call.name,
            content: "The user declined the operation",
            error: .permissionDenied("The user declined the operation"),
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
            outcomeKind: .declined, providerWasInvoked: true, processMayHaveStarted: false),
            forTaskID: initial.id)
        let (review, state) = await store.reviewToolPassAnswer(
            "The write was declined. The file remains unchanged; I will not retry.")
        if case .retry = review { XCTFail("A real permission denial must not produce a corrective write prompt") }
        XCTAssertNotEqual(review, .proceed, "Declined work is not successful completion")
        XCTAssertEqual(review, .permissionDeclined)
        XCTAssertEqual(state.phase, .failed)
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.workspaceMutation))
        XCTAssertNil(state.completionCorrectionState)
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(state))
        let restoredStore = AgentRuntime.StateStore(state: restored)
        let (restoredReview, _) = await restoredStore.reviewTextCompletion("The operation was declined.")
        XCTAssertEqual(restoredReview, .permissionDeclined)
    }

    func testCompactedTypedActionDenialStillBlocksCompletionFromDurableHistory() async throws {
        let initial = AgentRuntime.AgentState(task: "Change denied.txt to DENIED_CHANGE.")
        let store = AgentRuntime.StateStore(state: initial)
        let call = AgentRuntime.ToolCall(name: "write_file", arguments: [
            "path": .string("denied.txt"), "content": .string("DENIED_CHANGE\n"),
        ])
        _ = await store.preparingTool(call)
        _ = await store.record(requiredReadResult(for: call,
            content: "The user declined the operation",
            error: .permissionDenied("The user declined the operation"),
            outcomeKind: .declined), forTaskID: initial.id)
        var compacted = await store.snapshot()
        let preservedHistory = compacted.toolHistory
        XCTAssertEqual(preservedHistory.last?.outcomeKindStorage, .declined)
        // Simulate an older saved compaction; the current projector correctly
        // protects the denial, so using it here would not test the old gap.
        compacted.contextState.exchanges.removeAll()
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(compacted))
        XCTAssertTrue(restored.contextState.exchanges.isEmpty)
        XCTAssertEqual(restored.toolHistory, preservedHistory)
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.hasBoundSideEffectDenial(in: restored))
        let restoredStore = AgentRuntime.StateStore(state: restored)
        let (review, finalState) = await restoredStore.reviewTextCompletion("The operation was declined.")
        XCTAssertEqual(review, .permissionDeclined)
        XCTAssertEqual(finalState.phase, .failed)
        XCTAssertNil(finalState.completionCorrectionState)
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: finalState)
            .contains(.workspaceMutation))
        XCTAssertEqual(finalState.toolHistory, preservedHistory)
    }

    func testHistoryOnlyActionDenialRequiresTypedKnownNonReadAction() throws {
        func denial(_ name: String) -> AgentRuntime.ToolResult {
            requiredReadResult(for: .init(name: name, arguments: [:]),
                content: "The user declined the operation",
                error: .permissionDenied("The user declined the operation"), outcomeKind: .declined)
        }
        for name in ["write_file", "git_restore", WorkspaceCommandToolbox.toolName,
                     TerminalToolbox.toolName, AppLaunchObservationPolicy.toolName,
                     "computer_set_text"] {
            var state = AgentRuntime.AgentState(task: "Change denied.txt.")
            state.toolHistory = [denial(name)]
            XCTAssertTrue(AgentRuntime.AgentCompletionGate.hasBoundSideEffectDenial(in: state), name)
        }
        for name in ["read_file", "git_diff", "get_app_state", "computer_inspect",
                     "invented_action"] {
            var state = AgentRuntime.AgentState(task: "Change denied.txt.")
            state.toolHistory = [denial(name)]
            XCTAssertFalse(AgentRuntime.AgentCompletionGate.hasBoundSideEffectDenial(in: state), name)
        }
        let call = AgentRuntime.ToolCall(name: "write_file", arguments: [:])
        let permission = AgentRuntime.ToolError.permissionDenied("The user declined the operation")
        var legacy = requiredReadResult(for: call, error: permission, outcomeKind: .declined)
        legacy.outcomeKindStorage = nil
        var presentation = requiredReadResult(for: call, error: permission, outcomeKind: .declined)
        presentation.toolPresentationKindStorage = .directory
        let invalidResults = [
            legacy, presentation,
            requiredReadResult(for: call, error: permission, outcomeKind: .succeeded),
            requiredReadResult(for: call, error: nil, outcomeKind: .declined),
            requiredReadResult(for: call, error: .providerFailure("The user declined the operation"),
                outcomeKind: .declined),
            requiredReadResult(for: call, content: "The user declined the operation"),
        ]
        for result in invalidResults {
            var state = AgentRuntime.AgentState(task: "Change denied.txt.")
            state.toolHistory = [result]
            XCTAssertFalse(AgentRuntime.AgentCompletionGate.hasBoundSideEffectDenial(in: state))
        }
        var mismatched = AgentRuntime.AgentState(task: "Change denied.txt.")
        mismatched.toolHistory = [denial("write_file")]
        let wrongCall = AgentRuntime.ToolCall(id: mismatched.toolHistory[0].callID,
            name: "read_file", arguments: [:])
        mismatched.contextState.exchanges = [.init(call: wrongCall, result: nil)]
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.hasBoundSideEffectDenial(in: mismatched))

        // Registered custom actions remain supported; custom read definitions
        // cannot be turned into a bound action denial by a typed result alone.
        let manifest = try makeToolCapabilityManifest()
        for (name, expected) in [("mutate", true), ("inspect", false)] {
            var state = AgentRuntime.AgentState(task: "Change denied.txt.")
            state.toolCapabilityManifestPreparationStorage = .frozen
            state.toolCapabilityManifestStorage = manifest
            state.toolCapabilityManifestSHA256Storage = try manifest.canonicalSHA256()
            state.toolHistory = [denial(name)]
            XCTAssertEqual(AgentRuntime.AgentCompletionGate.hasBoundSideEffectDenial(in: state), expected, name)
        }
    }

    func testDeclineInstructionSurvivesCanonicalHistoryAndOlderResultsDecodeWithoutIt() async throws {
        let instruction = "Explain the change instead.\nKeep \"café\" unchanged."
        let call = AgentRuntime.ToolCall(name: "write_file", arguments: [
            "path": .string("unchanged.txt"), "content": .string("Must not be written"),
        ])
        let result = AgentRuntime.ToolResult(callID: call.id, toolName: call.name,
            content: "The user declined the operation", error: .permissionDenied("The user declined the operation"),
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
            outcomeKind: .declined, providerWasInvoked: true, processMayHaveStarted: false,
            userInstruction: instruction)
        let store = AgentRuntime.StateStore(state: .init(task: "Change unchanged.txt."))
        _ = await store.preparingTool(call)
        _ = await store.record(result)
        let state = await store.snapshot()
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(state))
        XCTAssertEqual(restored.toolHistory.first?.userInstruction, instruction)
        let mlx = MLXFullHistoryTranscriptPolicy.canonicalMessages(from: restored)
        let gguf = try GGUFAgentTranscriptPolicy.canonicalMessages(from: restored)
        XCTAssertEqual(mlx.filter { $0.role == .user && $0.content.contains(instruction) }.count, 1)
        XCTAssertEqual(gguf.filter { $0.role == "user" && $0.content.contains(instruction) }.count, 1)
        XCTAssertEqual(mlx.reduce(0) { $0 + $1.content.components(separatedBy: instruction).count - 1 }, 1)
        XCTAssertEqual(gguf.reduce(0) { $0 + $1.content.components(separatedBy: instruction).count - 1 }, 1)
        XCTAssertTrue(mlx.contains { $0.role == .tool && $0.content.contains("The user declined") })
        XCTAssertTrue(gguf.contains { $0.role == "tool" && $0.content.contains("The user declined") })

        var legacy = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(result)) as? [String: Any])
        legacy.removeValue(forKey: "userInstruction")
        let oldResult = try JSONDecoder().decode(AgentRuntime.ToolResult.self,
            from: JSONSerialization.data(withJSONObject: legacy))
        XCTAssertNil(oldResult.userInstruction)
        XCTAssertEqual(oldResult.outcomeKind, .declined)
        XCTAssertEqual(AgentRuntime.ComputerAppJournal.result(result).userInstruction, instruction)

        let councilCall = AgentRuntime.ToolCall(name: CouncilToolProvider.toolName,
            arguments: ["question": .string("Review the explanation")])
        let councilResult = AgentRuntime.ToolResult(callID: councilCall.id, toolName: councilCall.name,
            content: "Chair reviewed the explanation", error: nil,
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false)
        let exchanges: [AgentRuntime.DurableToolExchange] = [
            .init(call: call, result: result), .init(call: councilCall, result: councilResult),
        ]
        let messages = MLXFullHistoryTranscriptPolicy.exchangeMessages(for: exchanges)
        let indices = MLXFullHistoryTranscriptPolicy.councilToolResultMessageIndices(
            for: exchanges, exchangeMessageOffset: 0)
        XCTAssertEqual(indices, [4])
        XCTAssertEqual(messages[4].role, .tool)
        XCTAssertEqual(messages[4].content, councilResult.content)
    }

    func testPermissionRefusalMustBeTypedAndBoundToTheRecordedCall() async throws {
        let call = AgentRuntime.ToolCall(name: "write_file", arguments: ["path": .string("file.txt")])
        let spoofed = AgentRuntime.ToolResult(callID: call.id, toolName: call.name,
            content: "Permission denied: the user declined this operation", error: nil,
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false)
        let mismatched = AgentRuntime.ToolResult(callID: UUID(), toolName: call.name,
            content: "", error: .permissionDenied("denied"),
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
            outcomeKind: .declined)
        for result in [spoofed, mismatched] {
            var state = AgentRuntime.AgentState(task: "Change file.txt.")
            var canonical = state.contextState
            canonical.exchanges = [.init(call: call, result: result)]
            state.contextState = canonical
            let store = AgentRuntime.StateStore(state: state)
            let (review, reviewed) = await store.reviewTextCompletion("It was denied.")
            // an unbound refusal is neither a permission stop nor
            // confirmed work; the turn ends and the finish line says so.
            XCTAssertEqual(review, .proceed)
            XCTAssertEqual(reviewed.unconfirmedAtFinishStorage, ["files"])
        }
    }

    /// a plain final answer ends the model's turn. No correction pass
    /// is injected; the unconfirmed work is recorded durably for the finish line.
    func testUnconfirmedFinalAnswerEndsTurnAndIsRecordedForTheFinishLine() async throws {
        let runtime = try AgentRuntime.ToolRuntime(providers: [])
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime,
            initialState: AgentRuntime.AgentState(task: "Fix the migration and run tests"))
        guard case .proceed = await loop.reviewTextCompletion("Implemented and tests passed.")
        else { return XCTFail("A final answer is never turned into a correction") }
        let optionalSnapshot = await loop.productionSnapshot()
        let snapshot = try XCTUnwrap(optionalSnapshot)
        XCTAssertEqual(snapshot.unconfirmedAtFinishStorage, ["files", "test"])
        XCTAssertNil(snapshot.completionCorrectionState)
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(snapshot))
        XCTAssertEqual(restored.unconfirmedAtFinishStorage, ["files", "test"])
        let finished = await AgentRuntime.StateStore(state: restored).finish(answer: "Implemented and tests passed.")
        XCTAssertEqual(finished.phase, .finished)
        XCTAssertEqual(finished.stopReason, .success)
        XCTAssertEqual(finished.unconfirmedAtFinishStorage, ["files", "test"])
        XCTAssertNil(finished.completionCorrectionState)
    }

    func testToolRuntimeValidatesArgumentsAndRejectsHallucinatedTools() async throws {
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                AgentRuntime.ToolDefinition(
                    name: "read",
                    description: "Read a path",
                    arguments: [
                        "path": .init(kind: .string, isRequired: true),
                    ],
                    permission: .readOnly
                ),
            ]
        ) { _, _ in
            XCTFail("Invalid calls must not reach the provider")
            return .success("unreachable")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID())

        let malformed = await runtime.execute(
            .init(name: "read", arguments: ["path": .int(1)]),
            context: context
        )
        guard case .invalidArguments = malformed.error else {
            return XCTFail("Expected invalid arguments, got \(String(describing: malformed.error))")
        }

        let hallucinated = await runtime.execute(
            .init(name: "delete_the_world"),
            context: context
        )
        XCTAssertEqual(hallucinated.error, .unknownTool("delete_the_world"))
        let trace = await runtime.executionTrace()
        XCTAssertEqual(trace.count, 2)
    }

    func testToolRuntimeReturnsTypedMissingArgumentGuidance() async throws {
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: "edit_file",
                    description: "Edit",
                    arguments: [
                        "path": .init(kind: .string, isRequired: true),
                        "old_string": .init(kind: .string, isRequired: true),
                        "new_string": .init(kind: .string, isRequired: true),
                    ],
                    permission: .workspaceMutation
                ),
            ]
        ) { _, _ in
            XCTFail("Missing arguments must not reach the provider")
            return .success("unreachable")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let result = await runtime.execute(
            .init(name: "edit_file", arguments: ["path": .string("A.swift")]),
            context: .init(taskID: UUID())
        )

        XCTAssertEqual(
            result.error,
            .missingArguments(["new_string", "old_string"])
        )
        XCTAssertEqual(
            result.error?.recoveryGuidance?.modelInstruction,
            "Retry the same tool with all required arguments: new_string, old_string."
        )
    }

    func testProjectCommandKindSentAsActionSaysWhereItBelongs() async throws {
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: WorkspaceCommandToolbox.toolName,
                    description: "Run a project command",
                    arguments: [
                        "kind": .init(kind: .string, isRequired: true),
                        "action": .init(kind: .string),
                        "path": .init(kind: .string),
                    ],
                    permission: .processExecution
                ),
            ]
        ) { _, _ in
            XCTFail("An incomplete command must not reach the provider")
            return .success("unreachable")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let misplaced = await runtime.execute(
            .init(name: WorkspaceCommandToolbox.toolName, arguments: [
                "action": .string("workspace_executable"), "path": .string(".build/debug/wordstat"),
            ]),
            context: .init(taskID: UUID())
        )
        guard case .invalidArguments(let message)? = misplaced.error else {
            return XCTFail("Expected invalid arguments, got \(String(describing: misplaced.error))")
        }
        XCTAssertTrue(message.contains("workspace_executable is a kind, not an action"), message)

        let missing = await runtime.execute(
            .init(name: WorkspaceCommandToolbox.toolName, arguments: ["action": .string("build")]),
            context: .init(taskID: UUID())
        )
        XCTAssertEqual(missing.error, .missingArguments(["kind"]))
    }

    func testShellVerbSentAsProjectCommandActionSaysHowToDoIt() async throws {
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: WorkspaceCommandToolbox.toolName,
                    description: "Run a project command",
                    arguments: [
                        "kind": .init(kind: .string, isRequired: true),
                        "action": .init(kind: .string, allowedStringValues: ["build", "test", "archive"]),
                    ],
                    permission: .processExecution
                ),
            ]
        ) { _, _ in
            XCTFail("A shell verb must not reach the provider")
            return .success("unreachable")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let mkdir = await runtime.execute(
            .init(name: WorkspaceCommandToolbox.toolName, arguments: ["kind": .string("script"), "action": .string("mkdir")]),
            context: .init(taskID: UUID())
        )
        guard case .invalidArguments(let message)? = mkdir.error else {
            return XCTFail("Expected invalid arguments, got \(String(describing: mkdir.error))")
        }
        XCTAssertTrue(message.contains("There is no mkdir action"), message)
        XCTAssertTrue(message.contains("write_file creates missing folders"), message)

        let deploy = await runtime.execute(
            .init(name: WorkspaceCommandToolbox.toolName, arguments: ["kind": .string("swift"), "action": .string("deploy")]),
            context: .init(taskID: UUID())
        )
        guard case .invalidArguments(let deployMessage)? = deploy.error else {
            return XCTFail("Expected invalid arguments, got \(String(describing: deploy.error))")
        }
        XCTAssertEqual(deployMessage,
            "Error: Argument action must be one of: archive, build, test. Use {\"action\":\"build\",\"kind\":\"swift\",\"path\":\"<folder>/Package.swift\"}.")
        XCTAssertFalse(deployMessage.contains("\n"), "The correction must remain one short error")
        XCTAssertLessThan(deployMessage.utf8.count, 256)
    }

    func testToolRuntimeValidatesEnumsAndArrayItems() async throws {
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: "select",
                    description: "Select paths",
                    arguments: [
                        "scope": .init(
                            kind: .string,
                            isRequired: true,
                            allowedStringValues: ["working", "staged"]
                        ),
                        "paths": .init(
                            kind: .array,
                            isRequired: true,
                            arrayElementKind: .string
                        ),
                    ],
                    permission: .readOnly
                ),
            ]
        ) { _, _ in
            XCTFail("Invalid structured calls must not reach the provider")
            return .success("unreachable")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID())

        let invalidEnum = await runtime.execute(
            .init(name: "select", arguments: [
                "scope": .string("invented"),
                "paths": .array([.string("App.swift")]),
            ]),
            context: context
        )
        guard case .invalidArguments = invalidEnum.error else {
            return XCTFail("Expected enum validation")
        }
        let invalidItem = await runtime.execute(
            .init(name: "select", arguments: [
                "scope": .string("working"),
                "paths": .array([.int(1)]),
            ]),
            context: context
        )
        guard case .invalidArguments = invalidItem.error else {
            return XCTFail("Expected array-item validation")
        }
    }

    func testToolRuntimeRetriesTransientFailureAndBoundsOutput() async throws {
        let attempts = AgentRuntimeTestCounter()
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                AgentRuntime.ToolDefinition(
                    name: "inspect",
                    description: "Inspect",
                    permission: .readOnly,
                    maximumOutputBytes: 64
                ),
            ]
        ) { _, _ in
            if await attempts.increment() == 1 {
                throw AgentRuntime.ToolError.providerFailure("temporary")
            }
            return .success(String(repeating: "x", count: 256))
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let result = await runtime.execute(
            .init(name: "inspect"),
            context: .init(taskID: UUID())
        )

        XCTAssertTrue(result.succeeded)
        XCTAssertEqual(result.attempt, 2)
        XCTAssertTrue(result.wasTruncated)
        XCTAssertLessThanOrEqual(result.content.utf8.count, 64)
        let attemptCount = await attempts.current()
        XCTAssertEqual(attemptCount, 2)
    }

    func testToolRuntimePermissionProfileFailsClosedBeforeEveryProvider() async throws {
        let effects = AgentRuntimeTestCounter()
        let definitions: [AgentRuntime.ToolDefinition] = [
            .init(name: "write_file", description: "Write", permission: .workspaceMutation),
            .init(name: "edit_file", description: "Edit", permission: .workspaceMutation),
            .init(name: "terminal", description: "Command", permission: .processExecution),
        ]
        let provider = AgentRuntime.ClosureToolProvider(definitions: definitions) { _, _ in
            _ = await effects.increment()
            return .success("must not execute")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let profiles: [Set<AgentRuntime.ToolPermission>] = [[], [.readOnly]]
        for profile in profiles {
            for definition in definitions {
                let result = await runtime.execute(.init(name: definition.name),
                    context: .init(taskID: UUID(), permissionProfile: profile))
                XCTAssertEqual(result.error, .permissionDenied(definition.permission.rawValue))
                XCTAssertFalse(result.providerWasInvoked)
                XCTAssertFalse(result.processMayHaveStarted)
            }
        }
        let count = await effects.current()
        XCTAssertEqual(count, 0)
    }

    @MainActor
    func testProductionRouterRegistersTerminalWithProcessPermission() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("RouterPermission-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let agent = AgentToolbox(root: root,
            requestApproval: { _, _ in XCTFail("A denied profile cannot reach file approval"); return true },
            onEvent: { _, _, _, _ in })
        let terminal = TerminalToolbox(policy: WorkspacePathPolicy(rootURL: root),
            runner: try XCTUnwrap(TerminalRunner.bundledIfAvailable()),
            requestApproval: { _, _ in XCTFail("A denied profile cannot reach command approval"); return true },
            onEvent: { _, _, _, _ in })
        let runtime = try AgentToolRouter(agent: agent, terminal: terminal).makeUnifiedRuntime()
        let definitions = await runtime.definitions
        XCTAssertEqual(definitions.first { $0.name == "terminal" }?.permission, .processExecution)
        for name in ["write_file", "edit_file"] {
            XCTAssertEqual(definitions.first { $0.name == name }?.permission, .workspaceMutation)
        }
        let result = await runtime.execute(.init(name: "terminal", arguments: [
            "command": .string("printf forbidden > forbidden.txt")]),
            context: .init(taskID: UUID(), workspaceRoot: root, permissionProfile: [.readOnly]))
        XCTAssertEqual(result.error, .permissionDenied("processExecution"))
        XCTAssertFalse(result.providerWasInvoked)
        XCTAssertFalse(result.processMayHaveStarted)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("forbidden.txt").path))
    }

    func testToolRuntimeRetainsPermissionWithoutProviderTimeout() async throws {
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                AgentRuntime.ToolDefinition(
                    name: "run",
                    description: "Run",
                    permission: .processExecution,
                    timeoutSeconds: 0.1
                ),
            ]
        ) { _, _ in
            try await Task.sleep(nanoseconds: 150_000_000)
            return .success("late")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])

        let denied = await runtime.execute(
            .init(name: "run"),
            context: .init(taskID: UUID(), permissionProfile: [.readOnly])
        )
        XCTAssertEqual(denied.error, .permissionDenied("processExecution"))
        XCTAssertTrue(
            denied.error?.recoveryGuidance?.modelInstruction.contains("do not look for another way")
                == true
        )

        let timedOut = await runtime.execute(
            .init(name: "run"),
            context: .init(taskID: UUID()),
            maximumAttempts: 1
        )
        XCTAssertNil(timedOut.error)
        XCTAssertEqual(timedOut.content, "late")
    }

    func testAgentLoopCompletesMultiStepTaskWithoutAnotherUserMessage() async throws {
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                AgentRuntime.ToolDefinition(
                    name: "step",
                    description: "Perform one step",
                    arguments: [
                        "number": .init(kind: .integer, isRequired: true),
                    ],
                    permission: .readOnly
                ),
            ]
        ) { call, _ in
            .success("completed \(call.arguments["number"]?.asInt() ?? -1)")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime)
        let recorder = AgentRuntimeStateRecorder()
        let taskID = UUID()

        let state = await loop.run(
            initialState: .init(id: taskID, task: "Complete two steps"),
            context: .init(taskID: taskID),
            planner: { state in
                let next = state.currentStep + 1
                return .init(
                    summary: "Step \(next)",
                    tasks: [
                        .init(title: "First", status: next > 1 ? .done : .running),
                        .init(title: "Second", status: next > 1 ? .running : .pending),
                    ],
                    actions: [
                        .tool(.init(name: "step", arguments: ["number": .int(next)])),
                    ]
                )
            },
            evaluator: { state, results in
                XCTAssertEqual(results.count, 1)
                return state.currentStep >= 2
                    ? .finish("Both steps completed")
                    : .continue("Continue to the second step")
            },
            onState: { state in await recorder.append(state) }
        )

        XCTAssertEqual(state.stopReason, .success)
        XCTAssertEqual(state.phase, .finished)
        XCTAssertEqual(state.currentStep, 2)
        XCTAssertEqual(state.toolHistory.count, 2)
        XCTAssertEqual(state.finalAnswer, "Both steps completed")
        let phases = await recorder.phases()
        XCTAssertTrue(phases.contains(.planning))
        XCTAssertTrue(phases.contains(.acting))
        XCTAssertTrue(phases.contains(.observing))
        XCTAssertTrue(phases.contains(.evaluating))
    }

    func testAgentLoopSustainsFortyValidatedToolCalls() async throws {
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: "step",
                    description: "Perform one reliable step",
                    arguments: [
                        "number": .init(kind: .integer, isRequired: true),
                    ],
                    permission: .readOnly
                ),
            ]
        ) { call, _ in
            .success("observed \(call.arguments["number"]?.asInt() ?? -1)")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime)
        let taskID = UUID()

        let state = await loop.run(
            initialState: .init(
                id: taskID,
                task: "Complete forty calls",
                maximumSteps: 40
            ),
            context: .init(taskID: taskID),
            planner: { state in
                let next = state.currentStep + 1
                return .init(
                    summary: "Step \(next)",
                    tasks: [],
                    actions: [
                        .tool(.init(
                            name: "step",
                            arguments: ["number": .int(next)]
                        )),
                    ]
                )
            },
            evaluator: { state, results in
                XCTAssertEqual(results.first?.content, "observed \(state.currentStep)")
                return state.currentStep == 40
                    ? .finish("forty calls complete")
                    : .continue("continue")
            }
        )

        XCTAssertEqual(state.stopReason, .success)
        XCTAssertEqual(state.toolHistory.count, 40)
        XCTAssertEqual(state.finalAnswer, "forty calls complete")
    }

    func testProductionLoopAllowsRepeatedCallsWithFreshResults() async throws {
        let calls = AgentRuntimeTestCounter()
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(name: "read", description: "Read", permission: .readOnly),
            ]
        ) { _, _ in
            _ = await calls.increment()
            return .success("unchanged")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let initial = AgentRuntime.AgentState(task: "detect a stuck loop")
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: initial)
        let context = AgentRuntime.ToolExecutionContext(taskID: initial.id)
        let call = AgentRuntime.ToolCall(name: "read")

        let first = await loop.execute(call, context: context)
        let second = await loop.execute(call, context: context)
        XCTAssertTrue(first.succeeded)
        XCTAssertTrue(second.succeeded)
        let blocked = await loop.execute(call, context: context)

        let providerCallCount = await calls.current()
        XCTAssertEqual(providerCallCount, 3)
        XCTAssertNil(blocked.error)
        XCTAssertTrue(blocked.providerWasInvoked)
        let snapshot = await loop.productionSnapshot()
        XCTAssertEqual(snapshot?.replanningCount, 0)
    }

    func testProviderLaunchGateStopsAfterPendingStateSaveFailure() async throws {
        let calls = AgentRuntimeTestCounter()
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: "run_project_command",
                    description: "Test",
                    permission: .processExecution
                ),
            ]
        ) { _, _ in
            _ = await calls.increment()
            return .success("must not launch")
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let initial = AgentRuntime.AgentState(task: "Run tests")
        let loop = AgentRuntime.AgentLoop(
            toolRuntime: runtime,
            initialState: initial
        )
        let saveFailure = AgentRuntime.ToolError.providerFailure(
            "durable pending state was not saved"
        )

        let result = await loop.execute(
            .init(name: "run_project_command"),
            context: .init(taskID: initial.id),
            beforeProvider: { throw saveFailure }
        )

        let providerCallCount = await calls.current()
        XCTAssertEqual(providerCallCount, 0)
        XCTAssertEqual(result.error, saveFailure)
        XCTAssertFalse(result.providerWasInvoked)
        XCTAssertFalse(result.processMayHaveStarted)
        let exchange = await loop.productionSnapshot()?.contextState.exchanges.last
        XCTAssertEqual(exchange?.result?.error, saveFailure)
    }

    func testToolPassPromiseWithoutActionEndsThroughEvidenceAssessment() async throws {
        let runtime = try AgentRuntime.ToolRuntime(providers: [])
        var state = AgentRuntime.AgentState(task: "Help me with the desktop shortcut.")
        state.toolCapabilityManifestStorage = try makeToolCapabilityManifest()
        var loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)

        guard case .retry(let first, attempt: 1) = await loop.reviewToolPassAnswer(
            "Собираю приложение и кладу bundle на рабочий стол через build-скрипт."
        ) else { return XCTFail("Expected the first reminder") }
        XCTAssertTrue(first.contains("called no tool"))
        XCTAssertFalse(first.contains("load_tools"), "This manifest offers no tool loader")

        // A reminder survives relaunch from the durable snapshot.
        let firstSnapshot = await loop.productionSnapshot()
        var snapshot = try XCTUnwrap(firstSnapshot)
        XCTAssertEqual(snapshot.actionPromiseReminderCountStorage, 1)
        snapshot = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(snapshot))
        loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: snapshot)

        guard case .retry(_, attempt: 2) = await loop.reviewToolPassAnswer(
            "Сейчас разберусь — соберу приложение."
        ) else { return XCTFail("Expected the second reminder") }
        guard case .proceed = await loop.reviewToolPassAnswer("Соберу приложение.")
        else { return XCTFail("A lexical promise must not hard-stop the runtime") }
        let stoppedSnapshot = await loop.productionSnapshot()
        snapshot = try XCTUnwrap(stoppedSnapshot)
        XCTAssertNotEqual(snapshot.phase, .failed)
        XCTAssertEqual(snapshot.currentStep, 0)
    }

    func testToolPassPromiseRuleLeavesAnswersActionsAndFinalizationAlone() async throws {
        let runtime = try AgentRuntime.ToolRuntime(providers: [])
        var state = AgentRuntime.AgentState(task: "Help me with the desktop shortcut.")
        state.toolCapabilityManifestStorage = try makeToolCapabilityManifest()
        let answering = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
        guard case .proceed = await answering.reviewToolPassAnswer(
            "Я не могу запустить программу: команды в этом чате запрещены."
        ) else { return XCTFail("An explanation is a valid answer") }
        guard case .proceed = await answering.reviewTextCompletion("Соберу приложение.")
        else { return XCTFail("Finalization review never sends a reminder") }

        var acted = state
        acted.toolHistory = [AgentRuntime.ToolResult(
            callID: UUID(), toolName: "run_project_command", content: "failed", error: nil,
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false
        )]
        // a run that already acted is reminded too (A1 ended its
        // PocketTasks run on "Let's read the top of the file"), and after the
        // reminders its turn ends instead of failing the task.
        let actedLoop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: acted)
        guard case .retry(let reminder, attempt: 1) = await actedLoop
            .reviewToolPassAnswer("Let's read the top of the file to check imports.")
        else { return XCTFail("An acted run that only promises is reminded") }
        XCTAssertTrue(reminder.contains("No new action was executed"))
        guard case .retry(_, attempt: 2) = await actedLoop.reviewToolPassAnswer("Соберу приложение ещё раз.")
        else { return XCTFail("The second promise gets the second reminder") }
        guard case .proceed = await actedLoop.reviewToolPassAnswer("Соберу приложение ещё раз.")
        else { return XCTFail("After the reminders an acted run ends its turn, not the task as failed") }

        guard case .proceed = await AgentRuntime.AgentLoop(
            toolRuntime: runtime, initialState: AgentRuntime.AgentState(task: "Help me.")
        ).reviewToolPassAnswer("Соберу приложение.")
        else { return XCTFail("A run without a frozen tool manifest has no tools to call") }
    }

    func testVerifiedCompletionProceedsAfterMutationAndTestResults() async throws {
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: "edit_file",
                    description: "Edit",
                    permission: .workspaceMutation
                ),
                .init(
                    name: "run_project_command",
                    description: "Build or test",
                    arguments: [
                        "action": .init(kind: .string, isRequired: true),
                    ],
                    permission: .processExecution
                ),
            ]
        ) { call, _ in
            guard call.name == "run_project_command" else {
                return .success("OK")
            }
            return AgentRuntime.ToolOutcome(
                kind: .succeeded,
                payload: "Executed 1 test, with 0 failures",
                error: nil,
                projectCommandReceipt: .init(
                    commandKind: "swift",
                    action: "test",
                    packageManifestPath: nil,
                    testFilter: nil,
                    processExitStatus: 0,
                    terminationSignal: nil,
                    executedTests: 1,
                    passedTests: 1
                ),
                processMayHaveStarted: true
            )
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let state = AgentRuntime.AgentState(
            task: "Fix the migration and run tests"
        )
        var loop = AgentRuntime.AgentLoop(
            toolRuntime: runtime,
            initialState: state
        )
        let context = AgentRuntime.ToolExecutionContext(taskID: state.id)

        let editCall = AgentRuntime.ToolCall(name: "edit_file")
        let editResult = await loop.execute(editCall, context: context)
        XCTAssertTrue(editResult.succeeded)
        // The write is only proven once bytes land. In production the receipt
        // comes from the file tool's commit path; here it stands in for it.
        await loop.recordMutationReceipts([
            MutationReceipt(
                callID: editCall.id,
                relativePath: "Sources/Migration.swift",
                previousContents: Data("before".utf8),
                resultingContents: Data("after".utf8)
            ),
        ])
        let testCall = AgentRuntime.ToolCall(
            name: "run_project_command",
            arguments: ["action": .string("test")]
        )
        let testResult = await loop.execute(testCall, context: context)
        XCTAssertTrue(testResult.succeeded)
        // A successful process result is provisional until the same complete
        // workspace snapshot is bound to it. Production captures this after
        // the command and validates it again immediately before completion.
        await loop.noteWorkspaceObservation(
            .complete(fingerprint: "fixture-workspace", entryCount: 1),
            binding: testCall.id
        )

        let review = await loop.reviewTextCompletion(
            "Implemented; build succeeded and tests passed."
        )
        XCTAssertEqual(review, .proceed)
        let optionalSnapshot = await loop.productionSnapshot()
        var snapshot = try XCTUnwrap(optionalSnapshot)
        XCTAssertNil(snapshot.completionCorrectionState)
        XCTAssertNil(snapshot.stopReason)
        XCTAssertEqual(
            snapshot.verifiedCompletionRequirements,
            [.workspaceMutation, .test]
        )

        // Semantic verification facts survive transcript compaction and app
        // continuation even when the durable exchanges are no longer present.
        snapshot = try JSONDecoder().decode(
            AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(snapshot)
        )
        var compactedContext = snapshot.contextState
        compactedContext.exchanges = []
        snapshot.contextState = compactedContext
        snapshot.toolHistory = []
        loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: snapshot)
        let resumedReview = await loop.reviewTextCompletion(
            "Implemented; tests passed."
        )
        XCTAssertEqual(resumedReview, .proceed)
    }

    func testRequiredReadSuccessfulProductionCallPermitsCompletion() async throws {
        let state = try makeRequiredReadState(paths: ["README.md"])
        let runtime = try makeRequiredReadRuntime()
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
        let call = AgentRuntime.ToolCall(
            name: "read_file",
            arguments: ["path": .string("README.md")]
        )

        let result = await loop.execute(call, context: .init(taskID: state.id))
        XCTAssertTrue(result.succeeded)
        XCTAssertEqual(result.providerWasInvokedStorage, true)
        let review = await loop.reviewTextCompletion("Forty-two.")
        XCTAssertEqual(review, .proceed)
        let optionalSnapshot = await loop.productionSnapshot()
        let snapshot = try XCTUnwrap(optionalSnapshot)
        XCTAssertEqual(snapshot.verifiedRequiredReadPaths, ["README.md"])
        XCTAssertEqual(snapshot.requiredReadReceiptsStorage?.count, 1)
        XCTAssertEqual(snapshot.requiredReadReceiptsStorage?.first?.runID, state.id)
        XCTAssertEqual(
            snapshot.requiredReadReceiptsStorage?.first?.exchange.call.id,
            call.id
        )
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: snapshot),
            [.requiredFileRead]
        )
    }

    func testRequiredReadRecordingRejectsUnownedOrMismatchedCallsAndResults() async throws {
        let initial = try makeRequiredReadState(paths: ["README.md"])
        let exactCall = AgentRuntime.ToolCall(
            name: "read_file",
            arguments: ["path": .string("README.md")]
        )
        let wrongPath = AgentRuntime.ToolCall(
            name: "read_file",
            arguments: ["path": .string("Docs/README.md")]
        )
        let wrongName = AgentRuntime.ToolCall(
            name: "search_files",
            arguments: ["path": .string("README.md")]
        )
        let cases: [(String, AgentRuntime.ToolCall?, AgentRuntime.ToolResult, UUID?)] = [
            ("no prepared call", nil, requiredReadResult(for: exactCall), initial.id),
            ("wrong path", wrongPath, requiredReadResult(for: wrongPath), initial.id),
            ("wrong call name", wrongName,
                requiredReadResult(for: wrongName, toolName: "read_file"), initial.id),
            ("wrong result name", exactCall,
                requiredReadResult(for: exactCall, toolName: "search_files"), initial.id),
            ("wrong result ID", exactCall,
                requiredReadResult(for: exactCall, callID: UUID()), initial.id),
            ("wrong run", exactCall, requiredReadResult(for: exactCall), UUID()),
            ("unowned legacy recording", exactCall, requiredReadResult(for: exactCall), nil),
        ]

        for (label, preparedCall, result, runID) in cases {
            let store = AgentRuntime.StateStore(state: initial)
            if let preparedCall { _ = await store.preparingTool(preparedCall) }
            let recorded = await store.record(result, forTaskID: runID)
            XCTAssertTrue(recorded.verifiedRequiredReadPaths.isEmpty, label)
            XCTAssertTrue(recorded.requiredReadReceiptsStorage?.isEmpty ?? true, label)
            XCTAssertFalse(
                AgentRuntime.AgentCompletionGate.assess(
                    text: "Forty-two.", state: recorded
                ).remainingWork.isEmpty,
                label
            )
        }

        // The real adapter bridge must propagate context.taskID, not silently
        // attribute another run's provider result to its current snapshot.
        let runtime = try makeRequiredReadRuntime()
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: initial)
        _ = await loop.execute(exactCall, context: .init(taskID: UUID()))
        let optionalSnapshot = await loop.productionSnapshot()
        let snapshot = try XCTUnwrap(optionalSnapshot)
        XCTAssertTrue(snapshot.verifiedRequiredReadPaths.isEmpty)
    }

    func testRequiredReadFailureDenialAndLegacyProviderEvidenceNeverEarnReceipt() async throws {
        let initial = try makeRequiredReadState(paths: ["README.md"])
        let call = AgentRuntime.ToolCall(
            name: "read_file", arguments: ["path": .string("README.md")]
        )
        var legacyOutcome = requiredReadResult(for: call)
        legacyOutcome.outcomeKindStorage = nil
        let cases: [(String, AgentRuntime.ToolResult)] = [
            ("failure", requiredReadResult(
                for: call, error: .pathNotFound, outcomeKind: .failed
            )),
            ("denial", requiredReadResult(
                for: call, error: .permissionDenied("readOnly"), outcomeKind: .declined
            )),
            ("success with error", requiredReadResult(
                for: call, error: .pathNotFound
            )),
            ("provider not invoked", requiredReadResult(for: call, providerWasInvoked: false)),
            ("legacy provider bit", requiredReadResult(for: call, providerWasInvoked: nil)),
            ("legacy inferred success", legacyOutcome),
        ]

        for (label, result) in cases {
            let store = AgentRuntime.StateStore(state: initial)
            _ = await store.preparingTool(call)
            let recorded = await store.record(result, forTaskID: initial.id)
            XCTAssertTrue(recorded.verifiedRequiredReadPaths.isEmpty, label)
            XCTAssertTrue(recorded.requiredReadReceiptsStorage?.isEmpty ?? true, label)

            // Persisted data must be validated again, not trusted merely
            // because it occupies the dedicated receipt field.
            var decodedState = initial
            decodedState.requiredReadReceiptsStorage = [
                .init(runID: initial.id, exchange: .init(call: call, result: result)),
            ]
            decodedState = try JSONDecoder().decode(
                AgentRuntime.AgentState.self,
                from: JSONEncoder().encode(decodedState)
            )
            XCTAssertTrue(decodedState.verifiedRequiredReadPaths.isEmpty, label)
        }
    }

    func testRequiredReadDecodedReceiptsValidateRunCallResultAndExactPath() throws {
        let initial = try makeRequiredReadState(paths: ["README.md"])
        let call = AgentRuntime.ToolCall(
            name: "read_file", arguments: ["path": .string("README.md")]
        )
        let invalidCalls = [
            AgentRuntime.ToolCall(name: "read_file", arguments: ["path": .string("readme.md")]),
            AgentRuntime.ToolCall(name: "read_file", arguments: ["path": .string("./README.md")]),
            AgentRuntime.ToolCall(name: "read_file", arguments: ["path": .string("Docs/README.md")]),
            AgentRuntime.ToolCall(name: "read_file", arguments: ["path": .int(1)]),
            AgentRuntime.ToolCall(name: "read_file"),
            AgentRuntime.ToolCall(name: "search_files", arguments: ["path": .string("README.md")]),
        ]
        var receipts: [AgentRuntime.RequiredReadReceipt] = invalidCalls.map {
            .init(runID: initial.id, exchange: .init(
                call: $0, result: requiredReadResult(for: $0, toolName: "read_file")
            ))
        }
        receipts.append(contentsOf: [
            .init(runID: UUID(), exchange: .init(call: call, result: requiredReadResult(for: call))),
            .init(runID: initial.id, exchange: .init(call: call)),
            .init(runID: initial.id, exchange: .init(
                call: call, result: requiredReadResult(for: call, callID: UUID())
            )),
            .init(runID: initial.id, exchange: .init(
                call: call, result: requiredReadResult(for: call, toolName: "search_files")
            )),
        ])
        for (index, receipt) in receipts.enumerated() {
            var state = initial
            state.requiredReadReceiptsStorage = [receipt]
            state.verifiedCompletionRequirementsStorage = [.requiredFileRead]
            state = try JSONDecoder().decode(
                AgentRuntime.AgentState.self, from: JSONEncoder().encode(state)
            )
            XCTAssertTrue(state.verifiedRequiredReadPaths.isEmpty, "case \(index)")
            XCTAssertFalse(
                AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                    .contains(.requiredFileRead),
                "case \(index)"
            )
        }
    }


    func testOrdinaryAndLegacyTasksDoNotAcquireRequiredReadsOnResume() async throws {
        let runtime = try AgentRuntime.ToolRuntime(providers: [])
        for task in ["Explain the project briefly.", "Read `README.md` with read_file, then answer briefly."] {
            // A legacy run never froze read authority. Resume must not parse
            // its old prompt into a new, stricter contract.
            let initial = AgentRuntime.AgentState(task: task)
            let restored = try JSONDecoder().decode(
                AgentRuntime.AgentState.self, from: JSONEncoder().encode(initial)
            )
            let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: restored)
            let review = await loop.reviewTextCompletion("A local macOS application.")
            XCTAssertEqual(review, .proceed, task)
            XCTAssertFalse(restored.completionRequirements.contains(.requiredFileRead), task)
        }
    }

    func testRequiredGitDiffTypedSuccessPermitsCompletionAndOptionalCancellationDoesNotReopenIt() async throws {
        let state = try makeRequiredGitDiffState()
        let loop = AgentRuntime.AgentLoop(
            toolRuntime: try makeRequiredGitDiffRuntime(), initialState: state
        )
        let call = AgentRuntime.ToolCall(name: "git_diff", arguments: ["scope": .string("staged")])
        let result = await loop.execute(call, context: .init(taskID: state.id))
        XCTAssertTrue(result.succeeded)
        let review = await loop.reviewTextCompletion("PAUSE-RECEIPT-PROBE")
        XCTAssertEqual(review, .proceed)
        let optional = await loop.productionSnapshot()
        let snapshot = try XCTUnwrap(optional)
        XCTAssertEqual(snapshot.verifiedRequiredGitDiffScopes, [.staged])
        XCTAssertEqual(snapshot.requiredGitDiffReceiptsStorage?.count, 1)
        XCTAssertEqual(snapshot.requiredGitDiffReceiptsStorage?.first?.runID, state.id)
        XCTAssertEqual(snapshot.requiredGitDiffReceiptsStorage?.first?.exchange.call.id, call.id)
        XCTAssertEqual(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: snapshot), [.requiredGitDiff])

        let store = AgentRuntime.StateStore(state: snapshot)
        let optionalCall = AgentRuntime.ToolCall(name: "git_diff", arguments: ["scope": .string("working")])
        _ = await store.preparingTool(optionalCall)
        let extraCancelled = await store.record(requiredReadResult(
            for: optionalCall, error: .cancelled, outcomeKind: .cancelled
        ), forTaskID: state.id)
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.assess(
            text: "PAUSE-RECEIPT-PROBE", state: extraCancelled
        ).remainingWork.isEmpty)
        XCTAssertEqual(extraCancelled.requiredGitDiffReceiptsStorage?.count, 1)
    }

    func testRequiredGitDiffRecordingRejectsUnownedAndMismatchedExchanges() async throws {
        let initial = try makeRequiredGitDiffState()
        let exact = AgentRuntime.ToolCall(name: "git_diff", arguments: ["scope": .string("staged")])
        let wrongScope = AgentRuntime.ToolCall(name: "git_diff", arguments: ["scope": .string("working")])
        let wrongName = AgentRuntime.ToolCall(name: "git_status", arguments: ["scope": .string("staged")])
        let cases: [(String, AgentRuntime.ToolCall?, AgentRuntime.ToolResult, UUID?)] = [
            ("no prepared call", nil, requiredReadResult(for: exact), initial.id),
            ("wrong scope", wrongScope, requiredReadResult(for: wrongScope), initial.id),
            ("wrong call name", wrongName, requiredReadResult(for: wrongName, toolName: "git_diff"), initial.id),
            ("wrong result name", exact, requiredReadResult(for: exact, toolName: "git_status"), initial.id),
            ("wrong result ID", exact, requiredReadResult(for: exact, callID: UUID()), initial.id),
            ("other scope result", exact, requiredReadResult(for: wrongScope), initial.id),
            ("wrong run", exact, requiredReadResult(for: exact), UUID()),
            ("unowned recording", exact, requiredReadResult(for: exact), nil),
        ]
        for (label, preparedCall, result, runID) in cases {
            let store = AgentRuntime.StateStore(state: initial)
            if let preparedCall { _ = await store.preparingTool(preparedCall) }
            let recorded = await store.record(result, forTaskID: runID)
            XCTAssertTrue(recorded.verifiedRequiredGitDiffScopes.isEmpty, label)
            XCTAssertTrue(recorded.requiredGitDiffReceiptsStorage?.isEmpty ?? true, label)
            XCTAssertFalse(AgentRuntime.AgentCompletionGate.assess(
                text: "PAUSE-RECEIPT-PROBE", state: recorded
            ).remainingWork.isEmpty, label)
        }
        let loop = AgentRuntime.AgentLoop(
            toolRuntime: try makeRequiredGitDiffRuntime(), initialState: initial
        )
        _ = await loop.execute(exact, context: .init(taskID: UUID()))
        let foreign = await loop.productionSnapshot()
        XCTAssertTrue(foreign?.verifiedRequiredGitDiffScopes.isEmpty == true)
    }

    func testRequiredGitDiffFailureAndDecodedForgedEvidenceCannotEarnReceipt() async throws {
        let initial = try makeRequiredGitDiffState()
        let exact = AgentRuntime.ToolCall(name: "git_diff", arguments: ["scope": .string("staged")])
        var legacy = requiredReadResult(for: exact)
        legacy.outcomeKindStorage = nil
        let invalidResults: [AgentRuntime.ToolResult] = [
            requiredReadResult(for: exact, error: .cancelled, outcomeKind: .cancelled),
            requiredReadResult(for: exact, outcomeKind: .declined),
            requiredReadResult(for: exact, outcomeKind: .failed),
            requiredReadResult(for: exact, outcomeKind: .timedOut),
            requiredReadResult(for: exact, outcomeKind: .unknown),
            requiredReadResult(for: exact, error: .pathNotFound),
            requiredReadResult(for: exact, providerWasInvoked: false),
            requiredReadResult(for: exact, providerWasInvoked: nil),
            legacy,
        ]
        for (index, result) in invalidResults.enumerated() {
            let store = AgentRuntime.StateStore(state: initial)
            _ = await store.preparingTool(exact)
            let recorded = await store.record(result, forTaskID: initial.id)
            XCTAssertTrue(recorded.verifiedRequiredGitDiffScopes.isEmpty, "result \(index)")
        }
        var invalidReceipts = invalidResults.map {
            AgentRuntime.RequiredGitDiffReceipt(runID: initial.id, exchange: .init(call: exact, result: $0))
        }
        for call in [
            AgentRuntime.ToolCall(name: "git_diff", arguments: ["scope": .string("working")]),
            AgentRuntime.ToolCall(name: "git_diff", arguments: ["scope": .string("STAGED")]),
            AgentRuntime.ToolCall(name: "git_diff", arguments: ["scope": .string(" staged")]),
            AgentRuntime.ToolCall(name: "git_diff", arguments: ["scope": .int(1)]),
            AgentRuntime.ToolCall(name: "git_diff"),
            AgentRuntime.ToolCall(name: "git_diff", arguments: ["scope": .string("staged"), "path": .string("README.md")]),
            AgentRuntime.ToolCall(name: "git_status", arguments: ["scope": .string("staged")]),
        ] {
            invalidReceipts.append(.init(runID: initial.id, exchange: .init(
                call: call, result: requiredReadResult(for: call, toolName: "git_diff")
            )))
        }
        invalidReceipts.append(contentsOf: [
            .init(runID: UUID(), exchange: .init(call: exact, result: requiredReadResult(for: exact))),
            .init(runID: initial.id, exchange: .init(call: exact)),
            .init(runID: initial.id, exchange: .init(call: exact, result: requiredReadResult(for: exact, callID: UUID()))),
            .init(runID: initial.id, exchange: .init(call: exact, result: requiredReadResult(for: exact, toolName: "git_status"))),
            .init(runID: initial.id, exchange: .init(call: exact, result: requiredReadResult(
                for: exact, content: String(repeating: "x", count: AgentRuntime.StateStore.maximumSnapshotToolResultBytes + 1)
            ))),
        ])
        for (index, receipt) in invalidReceipts.enumerated() {
            var state = initial
            state.requiredGitDiffReceiptsStorage = [receipt]
            state.verifiedCompletionRequirementsStorage = [.requiredGitDiff]
            let restored = try JSONDecoder().decode(
                AgentRuntime.AgentState.self, from: JSONEncoder().encode(state)
            )
            XCTAssertTrue(restored.verifiedRequiredGitDiffScopes.isEmpty, "receipt \(index)")
            XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: restored)
                .contains(.requiredGitDiff), "receipt \(index)")
        }
    }


    func testOrdinaryOrLegacyGitDiffMentionsDoNotBecomeRequiredInspections() async throws {
        for task in ["Explain staged changes.", "Call git_diff with scope=staged."] {
            var state = AgentRuntime.AgentState(task: task)
            // No frozen contract means no new obligations may be parsed on Resume.
            state.completionRequirementsStorage = [.requiredGitDiff]
            let call = AgentRuntime.ToolCall(name: "git_diff", arguments: ["scope": .string("staged")])
            let store = AgentRuntime.StateStore(state: state)
            _ = await store.preparingTool(call)
            let cancelled = await store.record(requiredReadResult(
                for: call, error: .cancelled, outcomeKind: .cancelled
            ), forTaskID: state.id)
            XCTAssertFalse(cancelled.completionRequirements.contains(.requiredGitDiff))
            XCTAssertTrue(cancelled.requiredGitDiffReceiptsStorage?.isEmpty == true)
            XCTAssertTrue(AgentRuntime.AgentCompletionGate.assess(text: "A brief explanation.", state: cancelled)
                .remainingWork.isEmpty)
        }
    }

    func testSuccessfulBuildDoesNotVerifyRequiredTests() {
        var state = AgentRuntime.AgentState(
            task: "Fix the migration, build the app, and run tests"
        )
        state.tasks = [
            .init(title: "Apply code changes", status: .done),
            .init(title: "Build and test", status: .done),
        ]
        let editCall = AgentRuntime.ToolCall(name: "edit_file")
        let buildCall = AgentRuntime.ToolCall(
            name: "run_project_command",
            arguments: ["action": .string("build")]
        )
        let now = Date()
        let editResult = AgentRuntime.ToolResult(
            callID: editCall.id,
            toolName: editCall.name,
            content: "OK",
            error: nil,
            startedAt: now,
            finishedAt: now,
            attempt: 1,
            wasTruncated: false
        )
        let buildResult = AgentRuntime.ToolResult(
            callID: buildCall.id,
            toolName: buildCall.name,
            content: "BUILD SUCCEEDED",
            error: nil,
            startedAt: now,
            finishedAt: now,
            attempt: 1,
            wasTruncated: false
        )
        var canonical = state.contextState
        canonical.prepare(editCall)
        canonical.record(editResult)
        canonical.prepare(buildCall)
        canonical.record(buildResult)
        state.contextState = canonical
        // A mutation is proven by a receipt now, not by the tool's name: an
        // `edit_file` that returned `Conflict:` also "succeeds".
        state.mutationReceipts = [MutationReceipt(
            callID: editCall.id,
            relativePath: "Sources/Migration.swift",
            previousContents: Data("before".utf8),
            resultingContents: Data("after".utf8)
        )]
        state.verificationReceipts = [
            AgentRuntime.VerificationReceipt(
                requirement: .build,
                revision: state.workspaceRevision,
                toolName: buildCall.name,
                action: "build",
                succeeded: true,
                recordedAt: now,
                callID: buildCall.id,
                workspaceObservation: .complete(
                    fingerprint: "fixture-workspace",
                    entryCount: 1
                ),
                projectCommandReceipt: .init(
                    commandKind: "fixture",
                    action: "build",
                    packageManifestPath: nil,
                    testFilter: nil,
                    processExitStatus: 0,
                    terminationSignal: nil,
                    executedTests: nil,
                    passedTests: nil
                )
            ),
        ]

        let assessment = AgentRuntime.AgentCompletionGate.assess(
            text: "",
            state: state,
            includeActionClaims: false
        )

        XCTAssertEqual(
            assessment.requiredRequirements,
            [.workspaceMutation, .test]
        )
        XCTAssertEqual(assessment.verifiedRequirements, [.workspaceMutation, .build])
        XCTAssertEqual(assessment.remainingWork.count, 1)
        XCTAssertTrue(assessment.remainingWork[0].contains("requested tests"))
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(
                for: "Fix the compiler error and build the app"
            ),
            [.workspaceMutation, .build]
        )
    }

    func testLegacyBuildOrTestRequirementNormalizesOnResume() async throws {
        let runtime = try AgentRuntime.ToolRuntime(providers: [])
        var legacy = AgentRuntime.AgentState(
            task: "Fix the migration, build, and run tests"
        )
        legacy.completionRequirementsStorage = [
            .workspaceMutation, .legacyBuildOrTest,
        ]
        legacy.verifiedCompletionRequirementsStorage = [
            .workspaceMutation, .legacyBuildOrTest,
        ]
        let decoded = try JSONDecoder().decode(
            AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(legacy)
        )
        let loop = AgentRuntime.AgentLoop(
            toolRuntime: runtime,
            initialState: decoded
        )

        let optionalResumed = await loop.productionSnapshot()
        let resumed = try XCTUnwrap(optionalResumed)
        XCTAssertEqual(
            resumed.completionRequirementsStorage,
            [.workspaceMutation, .test]
        )
        XCTAssertEqual(
            resumed.verifiedCompletionRequirementsStorage,
            [.workspaceMutation]
        )
    }

    func testPostVerificationFinalizationIsDurableAndToolBudgetFree() async throws {
        let runtime = try AgentRuntime.ToolRuntime(providers: [])
        var state = AgentRuntime.AgentState(
            task: "Fix the migration and run tests",
            maximumSteps: 24
        )
        state.currentStep = state.maximumSteps
        state.tasks = [
            .init(title: "Apply code changes", status: .done),
            .init(title: "Build and test", status: .done),
        ]
        state.verifiedCompletionRequirements = [
            .workspaceMutation, .build, .test,
        ]
        state.mutationReceipts = [
            MutationReceipt(
                callID: UUID(),
                relativePath: "Sources/Migration.swift",
                previousContents: Data("before".utf8),
                resultingContents: Data("after".utf8)
            ),
        ]
        state.verificationReceipts = [
            AgentRuntime.VerificationReceipt(
                requirement: .test,
                revision: state.workspaceRevision,
                toolName: "run_project_command",
                action: "test",
                succeeded: true,
                recordedAt: .now,
                callID: UUID(),
                workspaceObservation: .complete(
                    fingerprint: "fixture-workspace",
                    entryCount: 1
                ),
                projectCommandReceipt: .init(
                    commandKind: "fixture",
                    action: "test",
                    packageManifestPath: nil,
                    testFilter: nil,
                    processExitStatus: 0,
                    terminationSignal: nil,
                    executedTests: 1,
                    passedTests: 1
                )
            ),
        ]
        var loop = AgentRuntime.AgentLoop(
            toolRuntime: runtime,
            initialState: state
        )

        guard case .begin(let prompt) = await loop
            .requestPostVerificationFinalization()
        else { return XCTFail("Verified state should receive one finalization pass") }
        XCTAssertTrue(prompt.contains("Tools are now disabled"))
        let optionalSnapshot = await loop.productionSnapshot()
        var snapshot = try XCTUnwrap(optionalSnapshot)
        XCTAssertEqual(snapshot.currentStep, 24)
        XCTAssertEqual(snapshot.completionFinalizationState?.attempts, 1)

        snapshot = try JSONDecoder().decode(
            AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(snapshot)
        )
        loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: snapshot)
        let repeatedReview = await loop.requestPostVerificationFinalization()
        XCTAssertEqual(repeatedReview, .alreadyUsed)

        var incomplete = state
        incomplete.verificationReceipts = []
        incomplete.verifiedCompletionRequirements = [.workspaceMutation, .build]
        let incompleteLoop = AgentRuntime.AgentLoop(
            toolRuntime: runtime,
            initialState: incomplete
        )
        guard case .unavailable(let remaining) = await incompleteLoop
            .requestPostVerificationFinalization()
        else { return XCTFail("Missing test verification must still exhaust budget") }
        XCTAssertTrue(remaining.contains { $0.contains("requested tests") })
        let incompleteSnapshot = await incompleteLoop.productionSnapshot()
        XCTAssertNil(incompleteSnapshot?.completionFinalizationState)

        var automaticallyVerified = state
        automaticallyVerified.completionRequirements = [.workspaceMutation]
        automaticallyVerified.verifiedCompletionRequirements = [
            .workspaceMutation, .build,
        ]
        let automaticLoop = AgentRuntime.AgentLoop(
            toolRuntime: runtime,
            initialState: automaticallyVerified
        )
        guard case .begin = await automaticLoop
            .requestPostVerificationFinalization()
        else {
            return XCTFail(
                "A successful automatic verification should allow finalization"
            )
        }
    }

    func testFallbackCompletionClaimRequiresMatchingVerifiedAction() {
        let state = AgentRuntime.AgentState(task: "Summarize the repository")
        let assessment = AgentRuntime.AgentCompletionGate.assess(
            text: "I updated the implementation.",
            state: state
        )

        XCTAssertEqual(assessment.remainingWork.count, 1)
        XCTAssertTrue(assessment.remainingWork[0].contains("claims a workspace mutation"))
    }

    func testReadOnlyWritingRequestDoesNotImplyWorkspaceMutation() {
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(
                for: "Write a concise summary of the repository"
            ),
            []
        )
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(
                for: "Create an explanation of the architecture"
            ),
            []
        )
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(
                for: "Update to the latest API"
            ),
            [.workspaceMutation]
        )
    }

    func testAdviceQuestionsDoNotGrantWorkspaceMutationAuthority() async {
        let musePrompt = "Какое приложенеи мне стоит создать? просто 1000 слов? "
            + "или учебник? какие есть идеи? Мне просто нужны идеи."
        let nemotronPrompt = "Можно ли в этом проект еще реализовать три игры "
            + "дополнитель? Шашки, нарды и домино? Ваша задача не создавать "
            + "сейчас ничего. А сказать можно или нет, так чтобы это было одно "
            + "приложение. Короткий ответ."

        for prompt in [musePrompt, nemotronPrompt] {
            XCTAssertEqual(
                AgentRuntime.AgentCompletionGate.requirements(for: prompt),
                [],
                prompt
            )
        }
    }

    func testQuotedCollaborativeStagePhraseDoesNotGrantMutationAuthority() async {
        let readOnlyPrompts = [
            "Объясни, что означает фраза «давай сделаем этап 3». Ничего не меняй.",
            "Разбери пример `давай сделаем этап 3`; только дай совет.",
            "Стоит ли сказать команде «давай сделаем этап 3»? Ничего не реализуй.",
        ]

        for prompt in readOnlyPrompts {
            XCTAssertEqual(
                AgentRuntime.AgentCompletionGate.requirements(for: prompt),
                [],
                prompt
            )
        }

        for prompt in [
            "Давай сделаем этап 3 полностью.",
            "Теперь давай сделаем этап 3 полностью.",
            "Пожалуйста давай реализуем исправление.",
        ] {
            XCTAssertEqual(
                AgentRuntime.AgentCompletionGate.requirements(for: prompt),
                [.workspaceMutation],
                prompt
            )
        }
    }

    func testMutationIntentRequiresAPositiveExecutionDirective() {
        let readOnlyPrompts = [
            "Стоит ли добавить экспорт? Мне нужны только идеи.",
            "Не реализуй эту идею и ничего не изменяй — только объясни риски.",
            "Should I implement this feature? Give me advice only.",
            "I do not want you to implement this; just advise me.",
            "I don't want you to update this; explain the options instead.",
            "We never need you to fix this; provide a risk assessment.",
            "Создай краткое объяснение архитектуры.",
            "Create an explanation of the SwiftUI view.",
            "Write a concise summary of the new screen.",
        ]
        for prompt in readOnlyPrompts {
            XCTAssertEqual(
                AgentRuntime.AgentCompletionGate.requirements(for: prompt),
                [],
                prompt
            )
        }

        let mutationPrompts = [
            "Создай файл Config.swift.",
            "Реализуй поддержку экспорта.",
            "Можешь исправить эту ошибку?",
            "Please implement the migration.",
            "Создать новый экран и добавить кнопку.",
            "Create a SwiftUI view.",
            "Your task is to create a SwiftUI view.",
            "Не объясняй подход. Реализуй исправление.",
            "I do not want you to implement the draft, but update README.md.",
        ]
        for prompt in mutationPrompts {
            XCTAssertEqual(
                AgentRuntime.AgentCompletionGate.requirements(for: prompt),
                [.workspaceMutation],
                prompt
            )
        }
    }

    func testLaunchabilityQuestionDoesNotRequestTestExecution() {
        let physicalPrompt = "Изучи папку проекта. Короткой дай мне ответ "
            + "можно ли сейчас запустить игру для теста и проверки."

        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(for: physicalPrompt),
            []
        )
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(
                for: "Проверь проект и запусти тесты"
            ),
            [.test]
        )
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(
                for: "Fix the migration and run tests"
            ),
            [.workspaceMutation, .test]
        )
    }

    /// A request to write literal text containing the word “test” must
    /// not require a test command before completion.
    func testTextToWriteAndFileNamesAreNotARequestForTests() {
        let noTests = [
            "Create a file named a.txt in the project folder with exactly one line: test A ok. Then read the file back and tell me its content.",
            "Create a file named test.txt with the text: hello.",
            "Write the message: test passed, to notes.md and show it to me.",
            "Создай файл a.txt с одной строкой: test ok. Потом прочитай его.",
            "Add a file named test_data.json with an empty object.",
        ]
        for prompt in noTests {
            let requirements = AgentRuntime.AgentCompletionGate.requirements(for: prompt)
            XCTAssertFalse(requirements.contains(.test), prompt)
            XCTAssertFalse(requirements.contains(.build), prompt)
        }
        // Instructions keep their force, with a colon and with file names around them.
        let tests = [
            "Final step: test the parser.",
            "Fix Parser.swift. Then run the tests.",
            "Steps: build, test, commit.",
            "Add tests for Parser.swift and run swift test.",
            "Create a file named a.txt with one line: ok. Then run the tests.",
        ]
        for prompt in tests {
            XCTAssertTrue(AgentRuntime.AgentCompletionGate.requirements(for: prompt).contains(.test), prompt)
        }
        XCTAssertEqual(AgentRuntime.AgentCompletionGate.withoutFileNames("create test.txt and src/my-notes.md. then stop."),
                       "create file and src/file. then stop.")
        XCTAssertEqual(AgentRuntime.AgentCompletionGate.withoutFileNames("run the tests.then commit version 6.0"),
                       "run the tests.then commit version 6.0")
        // A task of half a million characters costs what its length costs:
        // the first form of this rule tried every start and did not finish.
        let long = String(repeating: "x", count: 504_732)
        let started = Date()
        XCTAssertEqual(AgentRuntime.AgentCompletionGate.withoutFileNames(long + ".swift"), "file")
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.requirements(for: long).isEmpty)
        XCTAssertLessThan(Date().timeIntervalSince(started), 5)
    }

    func testInformationalBuildAndTestLanguageDoesNotRequireExecution() {
        let informational = [
            "Изучи проект и расскажи, какие тесты нужны, ничего не запускай.",
            "Изучи проект и объясни риски сборки, ничего не запускай.",
            "Which tests would improve this project? Do not run anything.",
            "Explain the build risks without compiling the app.",
            "Should I build or test it?",
            "Should we compile or run tests?",
            "How do I build and test it safely?",
            "I do not want you to build or test it",
            "I don't need you to compile or run tests; explain the risks.",
            "Do not build or test",
            "Do not build, test, or run tests",
            "Please don't compile and test it",
            "Never compile, test the app",
            "Do not fix, refactor, update, or delete files",
        ]
        for prompt in informational {
            XCTAssertEqual(
                AgentRuntime.AgentCompletionGate.requirements(for: prompt),
                [],
                prompt
            )
        }

        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(
                for: "Запусти тесты проекта"
            ),
            [.test]
        )
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(
                for: "Собери приложение"
            ),
            [.build]
        )
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(
                for: "Should I build it? Test it now."
            ),
            [.test]
        )
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(
                for: "I do not want you to build it, but test the migration."
            ),
            [.test]
        )

        let positiveDirectives: [(String, Set<AgentRuntime.CompletionRequirement>)] = [
            ("Test app", [.test]),
            ("Build it", [.build]),
            ("Compile it", [.build]),
            ("Fix it, build it, and test it", [.workspaceMutation, .test]),
        ]
        for (prompt, expected) in positiveDirectives {
            XCTAssertEqual(
                AgentRuntime.AgentCompletionGate.requirements(for: prompt),
                expected,
                prompt
            )
        }
    }

    func testRussianLetsImplementStageRequiresMutationAndTests() {
        let savedQwenPrompt = "Давай сделаем Этап 3 полностью. Только его сейчас. "
            + "Реализовать полные правила и добавить тесты."

        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(for: savedQwenPrompt),
            [.workspaceMutation, .test]
        )
    }

    func testChangeRequestsThatNameTheirTestOutcomeRequireTests() {
        let requiringTests = [
            "В этой папке Swift-пакет PriceKit, и его тесты падают. Найди причину и исправь код библиотеки, не меняя тесты. Задача выполнена, только когда все тесты проходят.",
            "Исправь парсер, чтобы тесты проходили.",
            "Почини сборку: тесты должны быть зелёными.",
            "Fix the parser so the tests pass.",
            "Update the importer; all tests must pass.",
            "Покрой библиотеку тестами.",
            "Напиши тесты для парсера.",
        ]
        for prompt in requiringTests {
            XCTAssertEqual(
                AgentRuntime.AgentCompletionGate.requirements(for: prompt),
                [.workspaceMutation, .test],
                prompt
            )
        }

        let notRequiringTests: [(String, Set<AgentRuntime.CompletionRequirement>)] = [
            ("Почему тесты падают? Ничего не меняй.", []),
            ("Объясни, какие тесты не проходят.", []),
            ("Исправь опечатку в README, не меняя тесты.", [.workspaceMutation]),
            ("Исправь импорт, но не запускай тесты: они и так падают.", [.workspaceMutation]),
            ("Fix the typo; do not run tests, they already fail.", [.workspaceMutation]),
        ]
        for (prompt, expected) in notRequiringTests {
            XCTAssertEqual(
                AgentRuntime.AgentCompletionGate.requirements(for: prompt),
                expected,
                prompt
            )
        }

        XCTAssertEqual(AgentRuntime.AgentCompletionGate.requirements(for: "Запустите тесты"), [.test])
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.requirements(for: "Проверьте сборку и прогоните тесты"),
            [.test]
        )
    }

    func testCodingCreationRequestsRequireAWorkspaceChange() {
        let changes = [
            "Создай в этой папке Swift-пакет с консольной программой wordstat.",
            "Напиши скрипт build.sh, который собирает программу.",
            "Сделай простую игру «Сапёр».",
            "Доделай проект.",
            "Перепиши функцию parse без рекурсии.",
            "Вынеси подсчёт в отдельную библиотеку.",
            "Write a script that renames the photos.",
        ]
        for prompt in changes {
            XCTAssertEqual(
                AgentRuntime.AgentCompletionGate.requirements(for: prompt),
                [.workspaceMutation],
                prompt
            )
        }

        // A shortcut on the Desktop lives outside the workspace, and questions
        // or summaries change nothing.
        let readOnly = [
            "Напиши, какая программа лучше подходит для заметок.",
            "Сделай ярлык на рабочем столе.",
            "Какую игру мне сделать?",
            "Write a summary of the game design.",
        ]
        for prompt in readOnly {
            XCTAssertEqual(
                AgentRuntime.AgentCompletionGate.requirements(for: prompt),
                [],
                prompt
            )
        }
    }

    @MainActor
    func testAppOwnedToolFailuresUseFixedTypedRecoveryTemplates() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent(
            "TypedRecovery-\(UUID().uuidString)",
            isDirectory: true
        )
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("let value = 1\n".utf8).write(
            to: root.appendingPathComponent("Value.swift")
        )
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in }
        )
        let runtime = try AgentToolRouter(agent: toolbox).makeUnifiedRuntime()
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID())

        let missingPath = await runtime.execute(
            .init(name: "read_file", arguments: [
                "path": .string("private-user-path.swift"),
            ]),
            context: context,
            maximumAttempts: 1
        )
        XCTAssertEqual(missingPath.error, .pathNotFound)
        let pathObservation = AgentContextEngine.modelObservation(for: missingPath)
        XCTAssertTrue(pathObservation.contains("nearest valid workspace-relative parent"))
        let pathGuidanceBlock = pathObservation.components(
            separatedBy: "[app-recovery-guidance]"
        ).last ?? ""
        let pathGuidance = pathGuidanceBlock.components(
            separatedBy: "Diagnostic:"
        ).first ?? pathGuidanceBlock
        XCTAssertFalse(pathGuidance.contains("private-user-path.swift"))

        let staleEdit = await runtime.execute(
            .init(name: "edit_file", arguments: [
                "path": .string("Value.swift"),
                "old_string": .string("let secretValue = 9"),
                "new_string": .string("let value = 2"),
            ]),
            context: context,
            maximumAttempts: 1
        )
        XCTAssertEqual(staleEdit.error, .oldStringNotFound)
        let editObservation = AgentContextEngine.modelObservation(for: staleEdit)
        XCTAssertTrue(editObservation.contains("Call read_file"))
        XCTAssertFalse(editObservation.contains("secretValue"))
    }



    func testAgentStateRoundTripsAcrossCompactionBoundary() throws {
        var state = AgentRuntime.AgentState(task: "Persist me")
        state.currentStep = 7
        state.progressSummary = "Inspected and edited"
        state.errors = [
            .init(step: 6, message: "Recovered", occurredAt: .now),
        ]
        state.activeFiles = ["Sources/App.swift"]
        state.contextCompactionCount = 2
        state.tokenUsage = 4_096
        state.tokenBudget = 32_768
        state.permissionProfile = [.readOnly, .workspaceMutation]
        state.transition(to: .recovering, summary: "Re-planning after failure")

        let data = try JSONEncoder().encode(state)
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: data)

        XCTAssertEqual(restored, state)
        XCTAssertEqual(restored.executionTrace.last?.phase, .recovering)
        XCTAssertEqual(restored.tokenUsage, 4_096)
        XCTAssertEqual(restored.tokenBudget, 32_768)
        XCTAssertEqual(restored.permissionProfile, [.readOnly, .workspaceMutation])
        XCTAssertEqual(restored.currentStep, 7)
        XCTAssertEqual(restored.progressSummary, "Re-planning after failure")

        let record = AgentRunRecord(goal: state.task)
        record.runtimeState = state
        XCTAssertEqual(record.runtimeState, state)
    }

    func testSuccessfulCouncilReceiptRoundTripsThroughCodable() async throws {
        var initial = AgentRuntime.AgentState(task: "Review the architecture")
        initial.councilConfiguration = CouncilConfiguration()
        let store = AgentRuntime.StateStore(state: initial)
        let call = AgentRuntime.ToolCall(
            name: CouncilToolProvider.toolName,
            arguments: ["question": .string("Review the architecture")]
        )
        _ = await store.preparingTool(call)
        let now = Date()
        let recorded = await store.record(.init(
            callID: call.id,
            toolName: CouncilToolProvider.toolName,
            content: "Expert proposal\nCritic review\nChair decision",
            error: nil,
            startedAt: now,
            finishedAt: now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .succeeded
        ))

        let receipt = try XCTUnwrap(recorded.councilReviewReceipt)
        XCTAssertEqual(receipt.call, call)
        XCTAssertEqual(receipt.result?.callID, call.id)
        XCTAssertEqual(receipt.result?.toolName, CouncilToolProvider.toolName)
        XCTAssertEqual(receipt.result?.outcomeKind, .succeeded)

        let data = try JSONEncoder().encode(recorded)
        let restored = try JSONDecoder().decode(
            AgentRuntime.AgentState.self,
            from: data
        )

        XCTAssertEqual(restored.councilReviewReceipt, receipt)
        XCTAssertEqual(restored.councilReviewReceiptStorage, receipt)
        XCTAssertEqual(restored.canonicalToolExchanges, recorded.canonicalToolExchanges)
    }

    func testSuccessfulCouncilReceiptReplacesFailedStorageAndSurvivesTrimming() async throws {
        var initial = AgentRuntime.AgentState(
            task: "Review the architecture",
            maximumSteps: 96
        )
        initial.councilConfiguration = CouncilConfiguration()
        let failedCall = AgentRuntime.ToolCall(
            name: CouncilToolProvider.toolName,
            arguments: ["question": .string(initial.task)]
        )
        let now = Date()
        initial.councilReviewReceiptStorage = .init(
            call: failedCall,
            result: .init(
                callID: failedCall.id,
                toolName: failedCall.name,
                content: "Council failed before Chair completed",
                error: .providerFailure("Chair did not complete"),
                startedAt: now,
                finishedAt: now,
                attempt: 1,
                wasTruncated: false,
                outcomeKind: .failed
            ),
            startedAt: now
        )
        let store = AgentRuntime.StateStore(state: initial)
        let successfulCall = AgentRuntime.ToolCall(
            name: CouncilToolProvider.toolName,
            arguments: ["question": .string(initial.task)]
        )
        _ = await store.preparingTool(successfulCall)
        _ = await store.record(.init(
            callID: successfulCall.id,
            toolName: successfulCall.name,
            content: "Expert evidence\nCritic audit\nChair decision",
            error: nil,
            startedAt: now,
            finishedAt: now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .succeeded
        ))

        for index in 0..<(AgentRuntime.AgentContextState.maximumExchanges + 8) {
            let call = AgentRuntime.ToolCall(
                name: "read_file",
                arguments: ["path": .string("Sources/File\(index).swift")]
            )
            _ = await store.preparingTool(call)
            _ = await store.record(.init(
                callID: call.id,
                toolName: call.name,
                content: "observation-\(index)",
                error: nil,
                startedAt: now,
                finishedAt: now,
                attempt: 1,
                wasTruncated: false,
                outcomeKind: .succeeded
            ))
        }

        let trimmed = await store.snapshot()
        XCTAssertTrue(trimmed.contextState.exchanges.contains {
            $0.call.id == successfulCall.id
        })
        XCTAssertEqual(
            trimmed.councilReviewReceiptStorage?.call.id,
            successfulCall.id
        )
        XCTAssertEqual(trimmed.councilReviewReceipt?.call.id, successfulCall.id)
        XCTAssertTrue(trimmed.canonicalToolExchanges.contains {
            $0.call.id == successfulCall.id && $0.result?.succeeded == true
        })
    }

    func testCouncilReceiptKeepsCompleteChairHandoffBeyondGenericSummaryLimit() async throws {
        var initial = AgentRuntime.AgentState(task: "Review the architecture")
        initial.councilConfiguration = CouncilConfiguration()
        let store = AgentRuntime.StateStore(state: initial)
        let call = AgentRuntime.ToolCall(
            name: CouncilToolProvider.toolName,
            arguments: ["question": .string(initial.task)]
        )
        _ = await store.preparingTool(call)
        let chairTail = "CHAIR-TAIL-MUST-SURVIVE"
        let output = "Expert\n" + String(repeating: "E", count: 2_000)
            + "\nCritic\n" + String(repeating: "C", count: 2_000)
            + "\nChair\n" + String(repeating: "H", count: 2_000)
            + "\n" + chairTail
        XCTAssertGreaterThan(
            output.utf8.count,
            AgentContextEngine.maximumToolSummaryBytes
        )
        let now = Date()
        let recorded = await store.record(.init(
            callID: call.id,
            toolName: call.name,
            content: output,
            error: nil,
            startedAt: now,
            finishedAt: now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .succeeded
        ))

        let content = try XCTUnwrap(recorded.councilReviewReceipt?.result?.content)
        XCTAssertTrue(content.contains(chairTail))
        XCTAssertLessThanOrEqual(
            content.utf8.count,
            AgentContextEngine.maximumCouncilToolSummaryBytes
        )
    }

    func testSuccessfulCouncilReceiptSupersedesEarlierFailedAttemptInCanonicalTranscript() {
        var state = AgentRuntime.AgentState(task: "Review the architecture")
        let failedCall = AgentRuntime.ToolCall(
            name: CouncilToolProvider.toolName,
            arguments: ["question": .string(state.task)]
        )
        let successfulCall = AgentRuntime.ToolCall(
            name: CouncilToolProvider.toolName,
            arguments: ["question": .string(state.task)]
        )
        let now = Date()
        var context = state.contextState
        context.prepare(failedCall)
        context.record(.init(
            callID: failedCall.id,
            toolName: failedCall.name,
            content: "Expert was interrupted",
            error: .providerFailure("interrupted"),
            startedAt: now,
            finishedAt: now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .failed
        ))
        context.prepare(successfulCall)
        context.record(.init(
            callID: successfulCall.id,
            toolName: successfulCall.name,
            content: "Chair completed the review",
            error: nil,
            startedAt: now,
            finishedAt: now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .succeeded
        ))
        state.contextState = context
        state.councilReviewReceiptStorage = context.exchanges.last

        let councilExchanges = state.canonicalToolExchanges.filter {
            $0.call.name == CouncilToolProvider.toolName
        }
        XCTAssertEqual(councilExchanges.count, 1)
        XCTAssertEqual(councilExchanges.first?.call.id, successfulCall.id)
        XCTAssertTrue(
            councilExchanges.first?.result?.content.contains("Chair completed")
                == true
        )
    }


    func testInterruptedCouncilIsRepeatableButDelegationStillFailsClosed() {
        var councilState = AgentRuntime.AgentState(task: "Review this decision")
        var councilContext = councilState.contextState
        let councilCall = AgentRuntime.ToolCall(
            name: CouncilToolProvider.toolName,
            arguments: ["question": .string(councilState.task)]
        )
        councilContext.prepare(councilCall)
        councilState.contextState = councilContext

        XCTAssertNil(
            AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(
                in: councilState
            )
        )
        let councilObservation = AgentRuntime.InterruptedToolCallPolicy
            .recoveryObservation(for: councilContext.exchanges[0])
        XCTAssertTrue(councilObservation.contains("outcome=unknown"))
        XCTAssertTrue(councilObservation.contains("may repeat"))

        var delegationState = AgentRuntime.AgentState(task: "Delegate work")
        var delegationContext = delegationState.contextState
        let delegationCall = AgentRuntime.ToolCall(
            name: SubagentToolProvider.toolName,
            arguments: ["task": .string("Inspect the project")]
        )
        delegationContext.prepare(delegationCall)
        delegationState.contextState = delegationContext

        let unsafe = AgentRuntime.InterruptedToolCallPolicy
            .firstUnknownSideEffect(in: delegationState)
        XCTAssertEqual(unsafe?.call.id, delegationCall.id)
        XCTAssertEqual(unsafe?.call.name, SubagentToolProvider.toolName)
        XCTAssertTrue(
            unsafe.map {
                AgentRuntime.InterruptedToolCallPolicy.manualReviewMessage(for: $0)
            }?.contains("Resume is disabled") == true
        )
    }

    func testBuild293RecoveryProjectionBoundsCompletedArgumentsBeforeCompaction() async throws {
        let store = AgentRuntime.StateStore(state: .init(task: "Long edit task"))
        let pending = AgentRuntime.ToolCall(name: "terminal", arguments: ["command": .string("pending action")])
        _ = await store.preparingTool(pending)
        for index in 0..<80 {
            let call = AgentRuntime.ToolCall(name: "write_file", arguments: [
                "path": .string("file\(index).swift"), "content": .string(String(repeating: "x", count: 100_000))])
            _ = await store.preparingTool(call)
            let now = Date()
            _ = await store.record(.init(callID: call.id, toolName: call.name, content: "saved", error: nil,
                startedAt: now, finishedAt: now, attempt: 1, wasTruncated: false))
        }
        let state = await store.snapshot()
        XCTAssertLessThanOrEqual(state.contextState.exchanges.count, 49)
        let bytes = try JSONEncoder().encode(state.contextState).count
        XCTAssertLessThan(bytes, 1_200_000)
        print("Build293 recovery projection completedActions=80 inputArgumentBytes=8000000 retainedEntries=\(state.contextState.exchanges.count) encodedBytes=\(bytes)")
        XCTAssertEqual(state.contextState.exchanges.first(where: { $0.call.id == pending.id })?.call, pending)
    }

    func testBuild293LiveCompactionUpdatesRecoveryProjection() async {
        let store = AgentRuntime.StateStore(state: .init(task: "Long task"))
        for index in 0..<30 {
            let call = AgentRuntime.ToolCall(name: "read_file", arguments: ["path": .string("file\(index)")])
            _ = await store.preparingTool(call)
            let now = Date()
            _ = await store.record(.init(callID: call.id, toolName: call.name, content: "read", error: nil,
                startedAt: now, finishedAt: now, attempt: 1, wasTruncated: false))
        }
        let state = await store.noteDiagnostic("Working context compacted", contextCompacted: true, compactedPromptTokens: 512)
        XCTAssertEqual(state.contextState.exchanges.count, AgentRuntime.AgentContextState.retainedExchangesAfterCompaction)
        XCTAssertEqual(state.contextState.currentPromptTokens, 512)
    }

    func testBuild293RecoveryBoundsErrorsAndRedundantVerificationWithoutDroppingMutationProof() async {
        var initial = AgentRuntime.AgentState(task: "Build the app")
        let now = Date()
        initial.errors = (0..<100).map { .init(step: $0, message: String(repeating: "e", count: 4_096), occurredAt: now) }
        initial.mutationReceipts = (0..<100).map { index in
            .init(callID: UUID(), relativePath: "file\(index).swift", previousContents: nil, resultingContents: Data("changed".utf8))
        }
        initial.verificationReceipts = (0..<100).map { _ in
            .init(requirement: .build, revision: initial.workspaceRevision, toolName: "run_project_command",
                action: "build", succeeded: true, recordedAt: now, callID: UUID(),
                workspaceObservation: .complete(fingerprint: "fixture", entryCount: 100),
                projectCommandReceipt: .init(commandKind: "swift", action: "build", packageManifestPath: nil,
                    testFilter: nil, processExitStatus: 0, terminationSignal: nil, executedTests: nil, passedTests: nil))
        }
        let store = AgentRuntime.StateStore(state: initial)
        let state = await store.snapshot()
        XCTAssertEqual(state.errors.count, 64)
        XCTAssertTrue(state.errors.allSatisfy { $0.message.utf8.count <= 2_048 })
        XCTAssertEqual(state.verificationReceipts.count, 1)
        XCTAssertTrue(state.verificationReceipts[0].isValid(for: state.workspaceRevision))
        XCTAssertEqual(state.mutationReceipts, initial.mutationReceipts)
        XCTAssertEqual(state.committedContentMutationEpoch, initial.committedContentMutationEpoch)
    }

    func testBuild293VerificationProjectionKeepsValidEvidenceWhileLatestCallAwaitsObservation() async {
        var initial = AgentRuntime.AgentState(task: "Build the app")
        let now = Date()
        let first = UUID(), pending = UUID()
        func receipt(_ id: UUID, observation: AgentRuntime.WorkspaceVerificationObservation?) -> AgentRuntime.VerificationReceipt {
            .init(requirement: .build, revision: initial.workspaceRevision, toolName: "run_project_command",
                action: "build", succeeded: true, recordedAt: now, callID: id, workspaceObservation: observation,
                projectCommandReceipt: .init(commandKind: "swift", action: "build", packageManifestPath: nil,
                    testFilter: nil, processExitStatus: 0, terminationSignal: nil, executedTests: nil, passedTests: nil))
        }
        initial.verificationReceipts = [receipt(first, observation: .complete(fingerprint: "fixture", entryCount: 1)),
            receipt(pending, observation: nil)]
        let store = AgentRuntime.StateStore(state: initial)
        let before = await store.snapshot()
        XCTAssertTrue(before.verificationReceipts.contains { $0.callID == first && $0.isValid(for: before.workspaceRevision) })
        XCTAssertTrue(before.verificationReceipts.contains { $0.callID == pending })
        let after = await store.noteWorkspaceObservation(.complete(fingerprint: "fixture", entryCount: 1), binding: pending)
        XCTAssertEqual(after.verificationReceipts.count, 1)
        XCTAssertEqual(after.verificationReceipts.first?.callID, pending)
        XCTAssertTrue(after.verificationReceipts.first?.isValid(for: after.workspaceRevision) == true)
    }

    func testBuild293OversizedCompletedArgumentIsReleasedAfterTypedProgressAndProof() async {
        let store = AgentRuntime.StateStore(state: .init(task: "Write the requested file"))
        let call = AgentRuntime.ToolCall(name: "write_file", arguments: ["path": .string("out.swift"),
            "content": .string(String(repeating: "x", count: 1_200_000))])
        _ = await store.preparingTool(call)
        let now = Date()
        let recorded = await store.record(.init(callID: call.id, toolName: call.name, content: "saved", error: nil,
            startedAt: now, finishedAt: now, attempt: 1, wasTruncated: false,
            outcomeKind: .succeeded, providerWasInvoked: true), forTaskID: (await store.snapshot()).id)
        XCTAssertFalse(recorded.contextState.exchanges.contains { $0.call.id == call.id })
        XCTAssertEqual(recorded.successfulGenerationProgressStorage, 1)
        let proof = MutationReceipt(callID: call.id, relativePath: "out.swift", previousContents: nil,
            resultingContents: Data("verified bytes".utf8))
        let committed = await store.recordMutationReceipts([proof])
        XCTAssertEqual(committed.mutationReceipts, [proof])
        XCTAssertTrue(committed.verifiedCompletionRequirements.contains(.workspaceMutation))
    }

    func testBuild293UnknownOutcomePayloadSurvivesProjectionEviction() async {
        let store = AgentRuntime.StateStore(state: .init(task: "Inspect the uncertain action"))
        let call = AgentRuntime.ToolCall(name: "terminal", arguments: [
            "command": .string(String(repeating: "x", count: 1_200_000))])
        _ = await store.preparingTool(call)
        let now = Date()
        let state = await store.record(.init(callID: call.id, toolName: call.name, content: "outcome unknown",
            error: .unknownOutcome("Inspect external state"), startedAt: now, finishedAt: now,
            attempt: 1, wasTruncated: false, outcomeKind: .unknown, providerWasInvoked: true))
        XCTAssertEqual(state.contextState.exchanges.first?.call, call)
        XCTAssertEqual(state.contextState.exchanges.first?.result?.outcomeKind, .unknown)
    }

    func testBuild293VerificationProjectionPreservesDistinctObservedWorkspaceProof() async {
        var initial = AgentRuntime.AgentState(task: "Build the app")
        let first = UUID(), second = UUID()
        let a = AgentRuntime.WorkspaceVerificationObservation.complete(fingerprint: "tree-a", entryCount: 1)
        let b = AgentRuntime.WorkspaceVerificationObservation.complete(fingerprint: "tree-b", entryCount: 2)
        for (id, observation) in [(first, a), (second, b)] {
            initial.verificationReceipts.append(.init(requirement: .build, revision: initial.workspaceRevision,
                toolName: "run_project_command", action: "build", succeeded: true, recordedAt: .now,
                callID: id, workspaceObservation: observation, projectCommandReceipt: .init(commandKind: "swift",
                    action: "build", packageManifestPath: nil, testFilter: nil, processExitStatus: 0,
                    terminationSignal: nil, executedTests: nil, passedTests: nil)))
        }
        let store = AgentRuntime.StateStore(state: initial)
        let both = await store.snapshot()
        XCTAssertEqual(both.verificationReceipts.count, 2)
        let reverted = await store.noteWorkspaceObservation(a, binding: nil)
        XCTAssertEqual(reverted.verificationReceipts.count, 1)
        XCTAssertEqual(reverted.verificationReceipts.first?.callID, first)
        XCTAssertTrue(reverted.verificationReceipts.first?.isValid(for: reverted.workspaceRevision) == true)
    }

    func testBuild293CompactionRetainsHistoricalErrorsWithinPayloadBudget() async throws {
        let store = AgentRuntime.StateStore(state: .init(task: "Repair the failed edits"))
        for index in 0..<30 {
            let call = AgentRuntime.ToolCall(name: "write_file", arguments: ["path": .string("file\(index)"),
                "content": .string(String(repeating: "x", count: 100_000))])
            _ = await store.preparingTool(call)
            let now = Date()
            _ = await store.record(.init(callID: call.id, toolName: call.name, content: "failed",
                error: .providerFailure("error-\(index)"), startedAt: now, finishedAt: now,
                attempt: 1, wasTruncated: false, outcomeKind: .failed, providerWasInvoked: true))
        }
        let compacted = await store.noteDiagnostic("Working context compacted", contextCompacted: true, compactedPromptTokens: 512)
        XCTAssertLessThanOrEqual(compacted.contextState.exchanges.count, AgentRuntime.AgentContextState.maximumExchanges)
        XCTAssertLessThan(try JSONEncoder().encode(compacted.contextState).count, 1_200_000)
        XCTAssertEqual(compacted.errors.count, 30)
        XCTAssertEqual(compacted.errors.first?.message, "Tool failed: error-0")
    }

    func testFiftyPlusActionsSurviveRepeatedCompactionAndFinishWithoutUserInput() async {
        var initial = AgentRuntime.AgentState(
            task: "Complete a long coding task",
            maximumSteps: 80
        )
        initial.tasks = [
            .init(title: "Inspect", status: .done),
            .init(title: "Implement", status: .running),
            .init(title: "Verify", status: .pending),
        ]
        let store = AgentRuntime.StateStore(state: initial)

        for index in 1...60 {
            let call = AgentRuntime.ToolCall(
                name: index.isMultiple(of: 3) ? "edit_file" : "read_file",
                arguments: ["path": .string("Sources/File\(index % 7).swift")]
            )
            _ = await store.preparingTool(call)
            let now = Date()
            _ = await store.record(.init(
                callID: call.id,
                toolName: call.name,
                content: "observation \(index)",
                error: nil,
                startedAt: now,
                finishedAt: now,
                attempt: 1,
                wasTruncated: false
            ))
            if index.isMultiple(of: 15) {
                let beforeCompaction = await store.snapshot()
                _ = await store.recordContinuityTransition(
                    phase: .compacting,
                    summary: "Automatic compaction \(index / 15)",
                    stopReason: .budgetExceeded,
                    compactionCount: index / 15
                )
                _ = await store.applyCompaction(
                    summary: "Durable summary through action \(index)",
                    promptTokens: 768
                )
                let afterCompaction = await store.snapshot()
                XCTAssertEqual(afterCompaction.tasks, beforeCompaction.tasks)
                XCTAssertEqual(afterCompaction.currentStep, beforeCompaction.currentStep)
                XCTAssertEqual(afterCompaction.activeFiles, beforeCompaction.activeFiles)
                XCTAssertEqual(afterCompaction.toolHistory, beforeCompaction.toolHistory)
            }
        }
        let final = await store.finish(answer: "completed")

        XCTAssertEqual(final.stopReason, .success)
        XCTAssertEqual(final.phase, .finished)
        XCTAssertEqual(final.currentStep, 60)
        XCTAssertEqual(final.contextCompactionCount, 4)
        XCTAssertFalse(final.tasks.isEmpty)
        XCTAssertLessThanOrEqual(final.tasks.count, AgentTaskBoard.maximumItems)
        XCTAssertFalse(final.activeFiles.isEmpty)
        XCTAssertEqual(final.toolHistory.count, 60)
        XCTAssertEqual(
            final.contextState.exchanges.count,
            AgentRuntime.AgentContextState.retainedExchangesAfterCompaction
        )
        XCTAssertEqual(
            final.executionTrace.filter { $0.stopReason == .budgetExceeded }.count,
            4
        )
        XCTAssertFalse(final.executionTrace.contains { $0.stopReason == .compactionFailed })
    }

    func testProductionRouterUsesUnifiedRegistryAndSchemaValidation() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent(
            UUID().uuidString,
            isDirectory: true
        )
        try FileManager.default.createDirectory(
            at: root,
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(at: root) }
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )
        let router = AgentToolRouter(agent: toolbox)
        let runtime = try router.makeUnifiedRuntime()
        let definitions = await runtime.definitions

        XCTAssertEqual(
            Set(definitions.map(\.name)),
            Set(["read_file", "read_files", "api_reference", "search", "write_file", "edit_file", "ask_user"])
        )
        let invalid = await runtime.execute(
            .init(name: "read_file", arguments: ["path": .string("README"), "invented": .bool(true)]),
            context: .init(taskID: UUID(), workspaceRoot: root)
        )
        guard case .invalidArguments = invalid.error else {
            return XCTFail("Expected unified schema rejection")
        }
    }

    func testBlockedTaskGraphItemDoesNotFailARequirementFreeRun() {
        // Reproduces the real Ornith-1.5 failure: asked whether the project had
        // git, it called `run_command git`, the read-only allowlist rejected it,
        // and the rejected call left one auto-titled "Build and test" item
        // blocked. The request itself required nothing, so a correct final
        // answer must be accepted.
        var state = AgentRuntime.AgentState(task: "Посмотри что в папке проекта. Если ли git?")
        XCTAssertTrue(state.completionRequirements.isEmpty)
        state.tasks = [
            .init(title: "Inspect project", status: .done),
            .init(title: "Build and test", status: .blocked),
        ]
        let clean = AgentRuntime.AgentCompletionGate.assess(
            text: "В корне проекта есть Chess/, Packages/GameCore и ROADMAP.md.",
            state: state
        )
        XCTAssertTrue(
            clean.remainingWork.isEmpty,
            "A blocked item must not block a run that required nothing: \(clean.remainingWork)"
        )

        // The protection that matters is unchanged: an unverified claim of work
        // is still caught, requirements or no requirements.
        let lying = AgentRuntime.AgentCompletionGate.assess(
            text: "Я исправил ошибку и тесты проходят.",
            state: state
        )
        XCTAssertFalse(lying.remainingWork.isEmpty)
    }

    func testToolCapabilityManifestDigestIsCanonicalAndGolden() throws {
        let forward = try makeToolCapabilityManifest(
            reverseDefinitions: false,
            reverseArguments: false,
            reversePermissions: false,
            reverseMCPServers: false
        )
        let reordered = try makeToolCapabilityManifest(
            reverseDefinitions: true,
            reverseArguments: true,
            reversePermissions: true,
            reverseMCPServers: true
        )

        let digest = try forward.canonicalSHA256()
        XCTAssertEqual(digest, try reordered.canonicalSHA256())
        XCTAssertEqual(
            digest,
            "3655891ae04d0ba76a1fd3452a966e711313a1febbc0e506985b329e9e0c49ae"
        )
        XCTAssertEqual(
            forward.registeredDefinitions.map(\.name),
            ["inspect", "mutate"]
        )
        XCTAssertEqual(forward.mcpServers.map(\.name), ["alpha", "zeta"])
    }

    func testLegacyComputerBindingJSONAndManifestRemainUnchanged() throws {
        let original = Data(#"{"processID":501,"bundleIdentifier":"com.example.Editor","launchSeconds":1700000000,"launchNanoseconds":42,"windowID":77}"#.utf8)
        let binding = try JSONDecoder().decode(AgentRuntime.ComputerTargetBinding.self, from: original)
        XCTAssertNil(binding.kernelProcess)
        XCTAssertTrue(binding.isValid)
        let encoded = try JSONEncoder().encode(binding)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        XCTAssertEqual(Set(object.keys), ["processID", "bundleIdentifier", "launchSeconds", "launchNanoseconds", "windowID"])
        XCTAssertEqual(try JSONDecoder().decode(AgentRuntime.ComputerTargetBinding.self, from: encoded), binding)
        XCTAssertEqual(try makeToolCapabilityManifest(computerTarget: binding).canonicalSHA256(),
                       "3655891ae04d0ba76a1fd3452a966e711313a1febbc0e506985b329e9e0c49ae")
    }

    func testKernelComputerBindingFreezesNilDateAndKeepsExplicitSchemeOnResume() throws {
        let process = ComputerAppProcessIdentity(bundleIdentifier: "com.example.Editor", processID: 501,
            startSeconds: 1_700_000_000, startMicroseconds: 123_456,
            executablePath: "/Applications/Editor.app/Contents/MacOS/Editor")
        func target(date: Date?, kernel: ComputerAppProcessIdentity?) -> ComputerWindowIdentity {
            ComputerWindowIdentity(processID: 501, bundleIdentifier: "com.example.Editor", applicationName: "Editor",
                launchDate: date, windowID: 77, windowTitle: "Document", frame: CGRect(x: 0, y: 0, width: 800, height: 600),
                isOnScreen: true, processIdentity: kernel)
        }
        let kernel = try XCTUnwrap(AgentRuntime.ComputerTargetBinding(target: target(date: nil, kernel: process)))
        XCTAssertTrue(kernel.isValid)
        XCTAssertEqual(kernel.kernelProcess?.startMicroseconds, 123_456)
        XCTAssertEqual(kernel.launchNanoseconds, 123_456_000)
        let dated = target(date: Date(timeIntervalSince1970: 2_000), kernel: process)
        XCTAssertEqual(AgentRuntime.ComputerTargetBinding(target: dated, matchingFrozenIdentity: kernel), kernel)
        XCTAssertNil(AgentRuntime.ComputerTargetBinding(target: target(date: dated.launchDate, kernel: nil),
                                                       matchingFrozenIdentity: kernel))
        let legacy = try XCTUnwrap(AgentRuntime.ComputerTargetBinding(target: target(date: dated.launchDate, kernel: nil)))
        XCTAssertEqual(AgentRuntime.ComputerTargetBinding(target: dated, matchingFrozenIdentity: legacy), legacy)
        XCTAssertNil(AgentRuntime.ComputerTargetBinding(target: target(date: nil, kernel: process),
                                                       matchingFrozenIdentity: legacy))
        XCTAssertEqual(try JSONDecoder().decode(AgentRuntime.ComputerTargetBinding.self,
            from: JSONEncoder().encode(kernel)), kernel)
    }

    func testKernelComputerManifestBindsEveryInstanceFieldAndRejectsMalformedExtension() throws {
        typealias Binding = AgentRuntime.ComputerTargetBinding
        func binding(pid: Int64 = 501, bundle: String = "com.example.Editor", window: UInt64 = 77,
                     seconds: UInt64 = 1_700_000_000, micros: UInt64 = 123_456,
                     path: String = "/Applications/Editor.app/Contents/MacOS/Editor",
                     version: Int = 1, encodedSeconds: Int64? = nil, encodedNanos: Int64? = nil) -> Binding {
            Binding(processID: pid, bundleIdentifier: bundle,
                launchSeconds: encodedSeconds ?? Int64(clamping: seconds),
                launchNanoseconds: encodedNanos ?? Int64(clamping: micros) * 1_000,
                windowID: window, kernelProcess: .init(schemaVersion: version, startSeconds: seconds,
                    startMicroseconds: micros, executablePath: path))
        }
        let baseline = binding()
        let digest = try makeToolCapabilityManifest(computerTarget: baseline).canonicalSHA256()
        for changed in [binding(pid: 502), binding(bundle: "com.example.Other"), binding(window: 78),
                        binding(seconds: 1_700_000_001), binding(micros: 123_457),
                        binding(path: "/Applications/Other.app/Contents/MacOS/Other")] {
            XCTAssertNotEqual(try makeToolCapabilityManifest(computerTarget: changed).canonicalSHA256(), digest)
        }
        let sameIntegersWithoutTag = Binding(processID: baseline.processID, bundleIdentifier: baseline.bundleIdentifier,
            launchSeconds: baseline.launchSeconds, launchNanoseconds: baseline.launchNanoseconds, windowID: baseline.windowID)
        XCTAssertNotEqual(try makeToolCapabilityManifest(computerTarget: sameIntegersWithoutTag).canonicalSHA256(), digest,
                          "Kernel authority must not collide with a legacy date that happens to have the same integer values")
        let malformed = [binding(pid: Int64.max), binding(seconds: 0), binding(seconds: UInt64.max),
                         binding(micros: 1_000_000), binding(version: 2), binding(path: "relative/Editor"),
                         binding(path: "/Applications/../Editor"), binding(path: "/Applications/Editor\u{0}suffix"),
                         binding(encodedSeconds: 99), binding(encodedNanos: 1)]
        for invalid in malformed {
            XCTAssertFalse(invalid.isValid)
            XCTAssertThrowsError(try makeToolCapabilityManifest(computerTarget: invalid))
        }
    }

    func testComputerBindingRejectsUnrepresentableAppKitDatesWithoutTrapping() {
        for interval in [Double.infinity, -Double.infinity, Double.nan, Double(Int64.max)] {
            let target = ComputerWindowIdentity(processID: 501, bundleIdentifier: "com.example.Editor",
                applicationName: "Editor", launchDate: Date(timeIntervalSince1970: interval),
                windowID: 77, windowTitle: "Document", frame: CGRect(x: 0, y: 0, width: 800, height: 600), isOnScreen: true)
            XCTAssertNil(AgentRuntime.ComputerTargetBinding(target: target))
        }
    }

    func testToolCapabilityManifestDigestCoversCapabilityBoundary() throws {
        let baseline = try makeToolCapabilityManifest()
        let baselineDigest = try baseline.canonicalSHA256()

        let variants: [(String, AgentRuntime.ToolCapabilityManifest)] = [
            (
                "registered argument schema",
                try makeToolCapabilityManifest(argumentDescription: "Changed")
            ),
            (
                "tool timeout",
                try makeToolCapabilityManifest(timeoutSeconds: 31)
            ),
            (
                "tool output bound",
                try makeToolCapabilityManifest(maximumOutputBytes: 8_193)
            ),
            (
                "model-visible schema bytes",
                try makeToolCapabilityManifest(
                    visibleSchemaJSON: "[{\"name\":\"inspect\"},{\"name\":\"mutate\",\"strict\":true}]"
                )
            ),
            (
                "model-visible tool order",
                try makeToolCapabilityManifest(
                    visibleToolNames: ["mutate", "inspect"]
                )
            ),
            (
                "permission profile",
                try makeToolCapabilityManifest(
                    permissions: [.readOnly, .workspaceMutation]
                )
            ),
            (
                "project memory policy",
                try makeToolCapabilityManifest(projectMemoryEnabled: false)
            ),
            (
                "Long Task continuation policy",
                try makeToolCapabilityManifest(
                    automaticLongTaskContinuationEnabled: true
                )
            ),
            (
                "model runtime",
                try makeToolCapabilityManifest(
                    modelRuntime: .init(
                        format: .gguf,
                        packageFormat: .gguf,
                        modelKind: .llm,
                        toolCalling: .declared,
                        promptFamily: "generic"
                    )
                )
            ),
            (
                "model identifier",
                try makeToolCapabilityManifest(
                    modelRuntime: .init(
                        format: .mlx,
                        packageFormat: .mlxSafetensors,
                        modelKind: .llm,
                        toolCalling: .declared,
                        modelIdentifier: "/tmp/ReplacementModel"
                    )
                )
            ),
            (
                "model architecture",
                try makeToolCapabilityManifest(
                    modelRuntime: .init(
                        format: .mlx,
                        packageFormat: .mlxSafetensors,
                        modelKind: .llm,
                        toolCalling: .declared,
                        architecture: "qwen3_next"
                    )
                )
            ),
            (
                "model package bytes",
                try makeToolCapabilityManifest(
                    modelRuntime: .init(
                        format: .mlx,
                        packageFormat: .mlxSafetensors,
                        modelKind: .llm,
                        toolCalling: .declared,
                        packageFingerprint: String(repeating: "d", count: 64)
                    )
                )
            ),
            (
                "workspace identity",
                try makeToolCapabilityManifest(
                    workspaceRoot: makeWorkspaceBinding(inode: 9_999)
                )
            ),
            (
                "Computer Use target",
                try makeToolCapabilityManifest(
                    computerTarget: .init(
                        processID: 501,
                        bundleIdentifier: "com.example.Editor",
                        launchSeconds: 1_700_000_000,
                        launchNanoseconds: 42,
                        windowID: 88
                    )
                )
            ),
            (
                "MCP executable identity",
                try makeToolCapabilityManifest(
                    mcpServers: makeMCPBindings(firstInode: 7_777)
                )
            ),
            (
                "MCP executable bytes",
                try makeToolCapabilityManifest(
                    mcpServers: makeMCPBindings(
                        firstExecutableSHA256: String(repeating: "e", count: 64)
                    )
                )
            ),
        ]

        for (label, variant) in variants {
            XCTAssertNotEqual(
                try variant.canonicalSHA256(),
                baselineDigest,
                "Digest omitted \(label)"
            )
        }

        var object = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: JSONEncoder().encode(baseline)
            ) as? [String: Any]
        )
        object["schemaVersion"] = AgentRuntime.ToolCapabilityManifest
            .currentSchemaVersion + 1
        let futureSchema = try JSONDecoder().decode(
            AgentRuntime.ToolCapabilityManifest.self,
            from: JSONSerialization.data(withJSONObject: object)
        )
        XCTAssertThrowsError(try futureSchema.canonicalSHA256()) { error in
            XCTAssertEqual(
                error as? AgentRuntime.ToolCapabilityManifestError,
                .invalidCandidate
            )
        }

        var futureABIObject = try XCTUnwrap(
            JSONSerialization.jsonObject(
                with: JSONEncoder().encode(baseline)
            ) as? [String: Any]
        )
        futureABIObject["toolRuntimeABIVersion"] = AgentRuntime
            .ToolCapabilityManifest.currentToolRuntimeABIVersion + 1
        let futureABI = try JSONDecoder().decode(
            AgentRuntime.ToolCapabilityManifest.self,
            from: JSONSerialization.data(withJSONObject: futureABIObject)
        )
        XCTAssertThrowsError(try futureABI.canonicalSHA256()) { error in
            XCTAssertEqual(
                error as? AgentRuntime.ToolCapabilityManifestError,
                .invalidCandidate
            )
        }
    }

    func testToolCapabilityManifestResumePolicyFreezesFreshAndLegacyRuns() throws {
        let manifest = try makeToolCapabilityManifest()
        let digest = try manifest.canonicalSHA256()

        XCTAssertEqual(
            try AgentRuntime.ToolCapabilityManifestResumePolicy.resolve(
                preparation: nil,
                manifest: nil,
                digest: nil,
                candidate: manifest,
                isResuming: false
            ),
            .freeze(digest)
        )
        XCTAssertEqual(
            try AgentRuntime.ToolCapabilityManifestResumePolicy.resolve(
                preparation: .pending,
                manifest: nil,
                digest: nil,
                candidate: manifest,
                isResuming: false
            ),
            .freeze(digest)
        )
        XCTAssertEqual(
            try AgentRuntime.ToolCapabilityManifestResumePolicy.resolve(
                preparation: nil,
                manifest: nil,
                digest: nil,
                candidate: manifest,
                isResuming: true
            ),
            .freeze(digest),
            "A complete Build 164 snapshot gets exactly one TOFU freeze"
        )
        XCTAssertEqual(
            try AgentRuntime.ToolCapabilityManifestResumePolicy.resolve(
                preparation: .frozen,
                manifest: manifest,
                digest: digest,
                candidate: manifest,
                isResuming: true
            ),
            .matched
        )
    }

    func testToolCapabilityManifestResumePolicyRejectsUnsafeSnapshots() throws {
        let manifest = try makeToolCapabilityManifest()
        let digest = try manifest.canonicalSHA256()

        assertCapabilityManifestError(.incompleteFreeze) {
            try AgentRuntime.ToolCapabilityManifestResumePolicy.resolve(
                preparation: .pending,
                manifest: nil,
                digest: nil,
                candidate: manifest,
                isResuming: true
            )
        }
        assertCapabilityManifestError(.failedFreeze) {
            try AgentRuntime.ToolCapabilityManifestResumePolicy.resolve(
                preparation: .failed,
                manifest: nil,
                digest: nil,
                candidate: manifest,
                isResuming: true
            )
        }
        assertCapabilityManifestError(.corruptSnapshot) {
            try AgentRuntime.ToolCapabilityManifestResumePolicy.resolve(
                preparation: .frozen,
                manifest: manifest,
                digest: nil,
                candidate: manifest,
                isResuming: true
            )
        }
        assertCapabilityManifestError(.corruptSnapshot) {
            try AgentRuntime.ToolCapabilityManifestResumePolicy.resolve(
                preparation: .frozen,
                manifest: manifest,
                digest: String(repeating: "0", count: 63),
                candidate: manifest,
                isResuming: true
            )
        }
        assertCapabilityManifestError(.corruptSnapshot) {
            try AgentRuntime.ToolCapabilityManifestResumePolicy.resolve(
                preparation: .frozen,
                manifest: manifest,
                digest: String(repeating: "0", count: 64),
                candidate: manifest,
                isResuming: true
            )
        }
        assertCapabilityManifestMismatch {
            try AgentRuntime.ToolCapabilityManifestResumePolicy.resolve(
                preparation: .frozen,
                manifest: manifest,
                digest: digest,
                candidate: try makeToolCapabilityManifest(timeoutSeconds: 31),
                isResuming: true
            )
        }

        assertCapabilityManifestMismatch {
            try AgentRuntime.ToolCapabilityManifestResumePolicy.validatePreflight(
                preparation: .frozen,
                manifest: manifest,
                digest: digest,
                isResuming: true,
                modelRuntime: manifest.modelRuntime,
                workspaceRoot: try makeWorkspaceBinding(inode: 9_999),
                computerTarget: manifest.computerTarget,
                mcpServers: manifest.mcpServers
            )
        }
        assertCapabilityManifestMismatch {
            try AgentRuntime.ToolCapabilityManifestResumePolicy.validatePreflight(
                preparation: .frozen,
                manifest: manifest,
                digest: digest,
                isResuming: true,
                modelRuntime: manifest.modelRuntime,
                workspaceRoot: manifest.workspaceRoot,
                computerTarget: manifest.computerTarget,
                mcpServers: manifest.mcpServers,
                projectMemoryEnabled: false
            )
        }
        assertCapabilityManifestMismatch {
            try AgentRuntime.ToolCapabilityManifestResumePolicy.validatePreflight(
                preparation: .frozen,
                manifest: manifest,
                digest: digest,
                isResuming: true,
                modelRuntime: manifest.modelRuntime,
                workspaceRoot: manifest.workspaceRoot,
                computerTarget: manifest.computerTarget,
                mcpServers: manifest.mcpServers,
                automaticLongTaskContinuationEnabled: true
            )
        }
    }

    func testAgentStateRoundTripsCapabilityManifestAndDecodesLegacyJSON() throws {
        let manifest = try makeToolCapabilityManifest()
        let digest = try manifest.canonicalSHA256()
        var state = AgentRuntime.AgentState(task: "Persist the frozen manifest")
        state.toolCapabilityManifestPreparationStorage = .frozen
        state.toolCapabilityManifestStorage = manifest
        state.toolCapabilityManifestSHA256Storage = digest

        let encoded = try JSONEncoder().encode(state)
        let restored = try JSONDecoder().decode(
            AgentRuntime.AgentState.self,
            from: encoded
        )
        XCTAssertEqual(restored, state)
        XCTAssertEqual(
            restored.toolCapabilityManifestPreparationStorage,
            .frozen
        )
        XCTAssertEqual(restored.toolCapabilityManifestStorage, manifest)
        XCTAssertEqual(restored.toolCapabilityManifestSHA256Storage, digest)

        var legacyObject = try XCTUnwrap(
            JSONSerialization.jsonObject(with: encoded) as? [String: Any]
        )
        legacyObject.removeValue(
            forKey: "toolCapabilityManifestPreparationStorage"
        )
        legacyObject.removeValue(forKey: "toolCapabilityManifestStorage")
        legacyObject.removeValue(
            forKey: "toolCapabilityManifestSHA256Storage"
        )
        let legacy = try JSONDecoder().decode(
            AgentRuntime.AgentState.self,
            from: JSONSerialization.data(withJSONObject: legacyObject)
        )
        XCTAssertNil(legacy.toolCapabilityManifestPreparationStorage)
        XCTAssertNil(legacy.toolCapabilityManifestStorage)
        XCTAssertNil(legacy.toolCapabilityManifestSHA256Storage)
    }

    private func makeToolCapabilityManifest(
        reverseDefinitions: Bool = false,
        reverseArguments: Bool = false,
        reversePermissions: Bool = false,
        reverseMCPServers: Bool = false,
        argumentDescription: String = "Workspace-relative path",
        timeoutSeconds: TimeInterval = 30,
        maximumOutputBytes: Int = 8_192,
        visibleSchemaJSON: String = "[{\"name\":\"inspect\"},{\"name\":\"mutate\"}]",
        visibleToolNames: [String] = ["inspect", "mutate"],
        permissions: Set<AgentRuntime.ToolPermission>? = nil,
        modelRuntime: AgentRuntime.ModelRuntimeBinding = .init(
            format: .mlx,
            packageFormat: .mlxSafetensors,
            modelKind: .llm,
            toolCalling: .declared
        ),
        workspaceRoot: AgentRuntime.WorkspaceRootBinding? = nil,
        computerTarget: AgentRuntime.ComputerTargetBinding? = nil,
        mcpServers: [AgentRuntime.MCPServerBinding]? = nil,
        projectMemoryEnabled: Bool = true,
        automaticLongTaskContinuationEnabled: Bool = false
    ) throws -> AgentRuntime.ToolCapabilityManifest {
        let argumentPairs: [(String, AgentRuntime.ToolArgumentDefinition)] = [
            (
                "path",
                .init(
                    kind: .string,
                    description: argumentDescription,
                    isRequired: true,
                    allowedStringValues: ["Sources", "Tests"],
                    constraintIsPolicy: true
                )
            ),
            (
                "lines",
                .init(
                    kind: .array,
                    description: "Replacement lines",
                    arrayElementKind: .string
                )
            ),
        ]
        let inspect = AgentRuntime.ToolDefinition(
            name: "inspect",
            description: "Inspect a file",
            arguments: Dictionary(
                uniqueKeysWithValues: reverseArguments
                    ? argumentPairs.reversed() : argumentPairs
            ),
            permission: .readOnly,
            timeoutSeconds: timeoutSeconds,
            maximumOutputBytes: maximumOutputBytes
        )
        let mutate = AgentRuntime.ToolDefinition(
            name: "mutate",
            description: "Mutate a file",
            arguments: [
                "path": .init(
                    kind: .string,
                    description: "Workspace-relative path",
                    isRequired: true
                ),
            ],
            permission: .workspaceMutation,
            timeoutSeconds: 45,
            maximumOutputBytes: 4_096
        )
        var definitions = [inspect, mutate]
        if reverseDefinitions { definitions.reverse() }

        let orderedPermissions: [AgentRuntime.ToolPermission] = reversePermissions
            ? [.networkAccess, .workspaceMutation, .readOnly]
            : [.readOnly, .workspaceMutation, .networkAccess]
        var servers = mcpServers ?? makeMCPBindings()
        if reverseMCPServers { servers.reverse() }

        return try AgentRuntime.ToolCapabilityManifest(
            registeredDefinitions: definitions,
            modelVisibleSchemaJSON: visibleSchemaJSON,
            modelVisibleToolNames: visibleToolNames,
            permissionProfile: permissions ?? Set(orderedPermissions),
            modelRuntime: modelRuntime,
            workspaceRoot: workspaceRoot ?? makeWorkspaceBinding(),
            computerTarget: computerTarget ?? .init(
                processID: 501,
                bundleIdentifier: "com.example.Editor",
                launchSeconds: 1_700_000_000,
                launchNanoseconds: 42,
                windowID: 77
            ),
            mcpServers: servers,
            projectMemoryEnabled: projectMemoryEnabled,
            automaticLongTaskContinuationEnabled:
                automaticLongTaskContinuationEnabled
        )
    }

    private func makeRequiredGitDiffState(
        scopes: [AgentTaskContract.GitDiffScope] = [.staged],
        maximumSteps: Int = 48
    ) throws -> AgentRuntime.AgentState {
        var state = AgentRuntime.AgentState(
            task: "Inspect the required Git changes, then return the requested marker.",
            maximumSteps: maximumSteps
        )
        state.taskContract = try AgentTaskContract(requiredGitDiffScopes: scopes)
        return state
    }

    private func makeRequiredGitDiffRuntime() throws -> AgentRuntime.ToolRuntime {
        let provider = AgentRuntime.ClosureToolProvider(definitions: [
            .init(name: "git_diff", description: "Inspect scoped changes",
                  arguments: ["scope": .init(kind: .string, isRequired: true)], permission: .readOnly),
        ]) { _, _ in
            // An empty successful diff is still a real, verified observation.
            .success("")
        }
        return try AgentRuntime.ToolRuntime(providers: [provider])
    }

    private func makeRequiredReadState(
        paths: [String],
        maximumSteps: Int = 48
    ) throws -> AgentRuntime.AgentState {
        var state = AgentRuntime.AgentState(
            task: "Answer the question from the requested files.",
            maximumSteps: maximumSteps
        )
        state.taskContract = try AgentTaskContract(requiredReadPaths: paths)
        return state
    }

    private func makeRequiredReadRuntime() throws -> AgentRuntime.ToolRuntime {
        let provider = AgentRuntime.ClosureToolProvider(definitions: [
            .init(
                name: "read_file",
                description: "Read the requested file",
                arguments: ["path": .init(kind: .string, isRequired: true)],
                permission: .readOnly
            ),
        ]) { _, _ in
            .success("The answer is forty-two.")
        }
        return try AgentRuntime.ToolRuntime(providers: [provider])
    }

    private func requiredReadResult(
        for call: AgentRuntime.ToolCall,
        callID: UUID? = nil,
        toolName: String? = nil,
        content: String = "The answer is forty-two.",
        error: AgentRuntime.ToolError? = nil,
        outcomeKind: AgentRuntime.ToolOutcomeKind = .succeeded,
        providerWasInvoked: Bool? = true
    ) -> AgentRuntime.ToolResult {
        let now = Date()
        return .init(
            callID: callID ?? call.id,
            toolName: toolName ?? call.name,
            content: content,
            error: error,
            startedAt: now,
            finishedAt: now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: outcomeKind,
            providerWasInvoked: providerWasInvoked
        )
    }

    private func makeWorkspaceBinding(
        inode: UInt64 = 1_234
    ) throws -> AgentRuntime.WorkspaceRootBinding {
        let json = """
            {
              "path": "/tmp/Build165Workspace",
              "device": 42,
              "inode": \(inode),
              "birthSeconds": 1700000000,
              "birthNanoseconds": 123456789
            }
            """
        return try JSONDecoder().decode(
            AgentRuntime.WorkspaceRootBinding.self,
            from: Data(json.utf8)
        )
    }

    private func makeMCPBindings(
        firstInode: UInt64 = 2_001,
        firstExecutableSHA256: String = String(repeating: "1", count: 64)
    ) -> [AgentRuntime.MCPServerBinding] {
        [
            .init(
                name: "zeta",
                executable: "/usr/local/bin/zeta-mcp",
                argumentsSHA256: String(repeating: "b", count: 64),
                executableSHA256: String(repeating: "2", count: 64),
                device: 42,
                inode: 2_002,
                size: 4_096,
                modificationSeconds: 1_700_000_010,
                modificationNanoseconds: 20
            ),
            .init(
                name: "alpha",
                executable: "/usr/local/bin/alpha-mcp",
                argumentsSHA256: String(repeating: "a", count: 64),
                executableSHA256: firstExecutableSHA256,
                device: 42,
                inode: firstInode,
                size: 2_048,
                modificationSeconds: 1_700_000_001,
                modificationNanoseconds: 10
            ),
        ]
    }

    private func assertCapabilityManifestError<T>(
        _ expected: AgentRuntime.ToolCapabilityManifestError,
        file: StaticString = #filePath,
        line: UInt = #line,
        _ operation: () throws -> T
    ) {
        XCTAssertThrowsError(try operation(), file: file, line: line) { error in
            XCTAssertEqual(
                error as? AgentRuntime.ToolCapabilityManifestError,
                expected,
                file: file,
                line: line
            )
        }
    }

    private func assertCapabilityManifestMismatch<T>(
        file: StaticString = #filePath,
        line: UInt = #line,
        _ operation: () throws -> T
    ) {
        XCTAssertThrowsError(try operation(), file: file, line: line) { error in
            guard case .capabilityMismatch? = error as? AgentRuntime
                .ToolCapabilityManifestError
            else {
                return XCTFail(
                    "Expected capabilityMismatch, got \(error)",
                    file: file,
                    line: line
                )
            }
        }
    }
}

final class AgentPlanningTests: XCTestCase {
    @MainActor
    func testCurrentStepNudgeChecksLatestPlanAtDelivery() {
        for statuses: [AgentRuntime.TaskStatus] in [[.running, .pending], [.done, .done]] {
            var state = AgentRuntime.AgentState(task: "Build")
            state.planningEnabledStorage = true
            state.planCurrentStepNudgePendingStorage = true
            state.tasks = statuses.map { .init(title: "Step", status: $0) }
            XCTAssertNil(AgentPlanning.takeCurrentStepReminder(in: &state))
            XCTAssertEqual(state.planCurrentStepNudgePendingStorage, false)
            XCTAssertNil(AgentPlanning.takeCurrentStepReminder(in: &state))
        }
    }

    @MainActor
    func testNewAndLegacyChatSettingsAndRollback() throws {
        let fresh = ChatThread()
        XCTAssertTrue(fresh.planningEnabled)
        fresh.planningEnabledStorage = nil
        XCTAssertFalse(fresh.planningEnabled)
        let snapshot = ChatSettingsSnapshot(fresh)
        fresh.planningEnabled = true
        snapshot.restore(on: fresh)
        XCTAssertNil(fresh.planningEnabledStorage)
        XCTAssertTrue(ChatSettingsSnapshot.supports(\ChatThread.planningEnabled))
        fresh.planningEnabled = false
        XCTAssertFalse(fresh.planningEnabled)
    }

    func testPlanUpdatesPersistWithoutToolBoardOrCompletionInterference() async throws {
        var state = AgentRuntime.AgentState(task: "Create Counter.swift and build it")
        state.planningEnabledStorage = true
        XCTAssertEqual(AgentPlanning.injection(state), AgentPlanning.reminder)
        let provider = AgentPlanningToolProvider()
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime)
        let context = AgentRuntime.ToolExecutionContext(taskID: state.id)
        let call = AgentRuntime.ToolCall(name: "update_plan", arguments: ["plan": .array([
            .object(["step": .string("Inspect"), "status": .string("in_progress")]),
            .object(["step": .string("Build"), "status": .string("pending")])])])
        let result = await loop.execute(call, context: context)
        XCTAssertTrue(result.succeeded, result.content)
        AgentPlanning.record(result, in: &state)
        let rowID = try XCTUnwrap(state.tasks.first?.id)
        XCTAssertEqual(state.tasks.map(\.status), [.running, .pending])
        AgentTaskBoard.prepare(call: .init(name: "read_file"), state: &state)
        AgentTaskBoard.observe(result, state: &state)
        XCTAssertEqual(state.tasks.count, 2)
        AgentPlanning.record(result, in: &state)
        XCTAssertEqual(state.tasks.first?.id, rowID)
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        XCTAssertEqual(restored.tasks, state.tasks)
        XCTAssertEqual(AgentPlanning.injection(restored), AgentPlanning.injection(state))
        XCTAssertTrue(restored.verifiedCompletionRequirements.isEmpty)
        let finished = await AgentRuntime.StateStore(state: restored).finish(answer: "Done")
        XCTAssertEqual(finished.stopReason, .success)
        state.planningEnabledStorage = false
        XCTAssertNil(AgentPlanning.injection(state))
    }

    func testValidationRejectsMalformedStatusAndOversizeAtomically() throws {
        for value: JSONValue in [.null, .array([.object(["step": .string(""), "status": .string("pending")])]),
            .array([.object(["step": .string(String(repeating: "x", count: 513)), "status": .string("done")])])] {
            XCTAssertThrowsError(try AgentPlanning.parse(["plan": value]))
        }
        XCTAssertEqual(try AgentPlanning.parse(["plan": .array([])]), [])
    }

    func testTransientPlanPreservesHistoryPrefixAcrossBackendProjections() throws {
        let history: [Chat.Message] = [.system("Stable rules"), .user("Task"), .assistant("Checking")]
        let first = AgentPlanning.injecting("Current plan: first", into: history)
        let second = AgentPlanning.injecting("Current plan: second", into: history)
        XCTAssertEqual(history.count, 3)
        XCTAssertEqual(first.dropLast().map(\.content), history.dropLast().map(\.content))
        XCTAssertEqual(second.dropLast().map(\.content), history.dropLast().map(\.content))
        XCTAssertFalse(second.contains { $0.content.contains("first") })
        let gguf = history.map { GGUFChatMessage(role: $0.role.rawValue, content: $0.content) }
        XCTAssertEqual(AgentPlanning.injecting("Current plan: second", into: gguf).map(\.content), second.map(\.content))
        XCTAssertEqual(AgentPlanning.injecting(nil, into: history).count, history.count)
    }

    func testQwenAndNonQwenToolDialectsAcceptSamePlanSchema() throws {
        let plan = #"[{"step":"Inspect project","status":"in_progress"},{"step":"Test","status":"pending"}]"#
        let fixtures: [(String, ExternalAgentProtocol.Dialect)] = [
            ("<tool_call>\n<function=update_plan>\n<parameter=plan>\n" + plan + "\n</parameter>\n</function>\n</tool_call>", .qwenXML),
            ("<ifm|tool_calls><ifm|tool_call>{\"name\":\"update_plan\",\"arguments\":{\"plan\":" + plan + "}}</ifm|tool_call></ifm|tool_calls>", .ifmJSON)]
        for (raw, dialect) in fixtures {
            let parsed = try ExternalAgentProtocol.parse(raw, dialect: dialect, tools: AgentPlanningToolProvider.toolSpecs,
                generationID: "planning", stopped: false, finishReason: "stop")
            let call = try XCTUnwrap(parsed.calls.first)
            let items = try AgentPlanning.parse(call.function.arguments)
            XCTAssertEqual(items.map(\.status), ["in_progress", "pending"])
            let messages = AgentPlanning.injecting("Current plan: Inspect project", into: [Chat.Message.system("Stable rules"), .user("Task")])
            let prompt = try ExternalAgentProtocol.Prompt(messages: messages, tools: AgentPlanningToolProvider.toolSpecs,
                template: [:], dialect: dialect)
            XCTAssertEqual(prompt.messages.last?.content, "Task\n\nCurrent plan: Inspect project")
            XCTAssertEqual(prompt.messages.first?.content, "Stable rules")
        }
    }
}

extension AgentPlanningTests {
    func testRequestedTaskBoardUpdateCountsWithoutCreditForIncidentalPlanning() async throws {
        let provider = AgentPlanningToolProvider()
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let definitions = provider.definitions + [AgentRuntime.ToolDefinition(name: "write_file",
            description: "Write a workspace file", permission: .workspaceMutation)]
        let manifest = try AgentRuntime.ToolCapabilityManifest(
            registeredDefinitions: definitions, modelVisibleSchemaJSON: "[]", modelVisibleToolNames: definitions.map(\.name),
            permissionProfile: Set(definitions.map(\.permission)),
            modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm, toolCalling: .declared),
            workspaceRoot: nil, computerTarget: nil, mcpServers: [])
        let plan: JSONValue = .array(["Pack lunch", "Find a picnic spot"].map {
            .object(["step": .string($0), "status": .string("pending")])
        })
        for (task, input, expected) in [
            ("Call `update_plan` to put a two-step picnic checklist on the task board. Leave the items pending.", plan, nil),
            ("Add a picnic checklist to the task board.", plan, nil),
            ("Add a picnic checklist to the task board.", .null, ["actions"]),
            ("Call update_plan to save the new checklist.", .null, ["actions"]),
            ("Create Notes.swift.", plan, ["files", "actions"]),
            ("Update the task board and create Notes.swift.", plan, ["files", "actions"]),
            ("Call update_plan and fix the compiler warning.", plan, ["files", "actions"]),
        ] as [(String, JSONValue, [String]?)] {
            var state = AgentRuntime.AgentState(task: task)
            state.planningEnabledStorage = true
            state.toolCapabilityManifestStorage = manifest
            let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
            let result = await loop.execute(.init(name: AgentPlanning.toolName, arguments: ["plan": input]),
                                            context: .init(taskID: state.id))
            XCTAssertEqual(result.succeeded, input != .null, task)
            let snapshot = await loop.productionSnapshot()
            var finished = try XCTUnwrap(snapshot)
            finished.toolHistory.removeAll()
            AgentRuntime.AgentCompletionGate.finish(answer: "The checklist was saved.", state: &finished)
            XCTAssertEqual(finished.unconfirmedAtFinishStorage, expected, task)
        }
    }

    func testPlanTailRendersWithQwenAndGemmaStyleTemplateFixtures() throws {
        let templates = [
            "{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}<|im_start|>assistant\n",
            "{% for message in messages %}<start_of_turn>{{ 'model' if message.role == 'assistant' else message.role }}\n{{ message.content }}<end_of_turn>\n{% endfor %}<start_of_turn>model\n"
        ]
        let history: [Chat.Message] = [.system(AgentPlanning.instruction), .user("Inspect the project")]
        let first = AgentPlanning.injecting("Current plan: pending", into: history)
        let next = AgentPlanning.injecting("Current plan: done", into: history)
        for template in templates {
            func render(_ messages: [Chat.Message]) throws -> String {
                try Jinja.Template(template).render(["messages": Jinja.Value(any: messages.map { ["role": $0.role.rawValue, "content": $0.content] })])
            }
            let original = try render(history), before = try render(first), after = try render(next)
            XCTAssertTrue(before.contains("Inspect the project\n\nCurrent plan: pending"))
            XCTAssertTrue(after.contains("Inspect the project\n\nCurrent plan: done"))
            XCTAssertFalse(after.contains("Current plan: pending"))
            XCTAssertGreaterThan(before.utf8.count, original.utf8.count)
            let prefix = try XCTUnwrap(before.range(of: "Current plan:"))
            XCTAssertTrue(after.hasPrefix(String(before[..<prefix.lowerBound])))
        }
    }
}

extension AgentPlanningTests {
    func testStructuredToolHistoryKeepsPlanInsideQwenAndGemmaResponseBoundary() throws {
        let call = ToolCall(function: .init(name: "update_plan", arguments: ["plan": .array([])]), id: "plan-1")
        let history: [Chat.Message] = [.user("Do the task"), .assistant("", toolCalls: [call]), .tool("Plan updated", id: call.id)]
        let projection = AgentPlanning.injecting("Current plan: pending", into: history)
        let qwen = """
        {% for m in messages %}<|im_start|>{{ m.role }}
        {% if m.tool_calls %}{% for tc in m.tool_calls %}<tool_call>{{ tc.function | tojson }}</tool_call>{% endfor %}{% else %}{{ m.content }}{% endif %}<|im_end|>
        {% endfor %}<|im_start|>assistant
        """
        let gemma = """
        {% for m in messages %}{% if m.role == 'assistant' and m.tool_calls %}<|turn>model
        {% for tc in m.tool_calls %}<|tool_call>call:{{ tc.function.name }}{{ tc.function.arguments | tojson }}<tool_call|>{% endfor %}
        {% elif m.role == 'tool' %}<|tool_response>{% for part in m.content %}{{ part.text }}{% endfor %}<tool_response|>
        {% else %}<|turn>{{ m.role }}
        {% for part in m.content %}{{ part.text }}{% endfor %}<turn|>
        {% endif %}{% endfor %}
        """
        for (template, generator) in [(qwen, DefaultMessageGenerator() as any MessageGenerator),
                                      (gemma, Gemma4MessageGenerator() as any MessageGenerator)] {
            func render(_ rows: [Chat.Message]) throws -> String {
                try Jinja.Template(template).render(["messages": Jinja.Value(any: generator.generate(messages: rows))])
            }
            let before = try render(history), after = try render(projection)
            XCTAssertTrue(after.contains("update_plan"))
            XCTAssertTrue(after.contains("Plan updated\n\nCurrent plan: pending"), after)
            let stableEnd = try XCTUnwrap(before.range(of: "Plan updated")).upperBound
            XCTAssertTrue(after.hasPrefix(String(before[..<stableEnd])))
            XCTAssertEqual(history.last?.content, "Plan updated")
        }
    }
}

extension AgentPlanningTests {
    func testTwentyFourPassesKeepDeliveredPlanReasoningAndObservationsInProductionRenderers() throws {
        let templates = [
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{% if m.reasoning_content %}<think>\n{{ m.reasoning_content }}\n</think>\n{% endif %}{{ m.content }}{% if m.tool_calls %}{{ m.tool_calls | tojson }}{% endif %}<|im_end|>\n{% endfor %}<|im_start|>assistant\n<think>\n",
            "{% for m in messages %}<|turn>{{ m.role }}\n{% if m.thinking %}<|channel>thought\n{{ m.thinking }}<channel|>{% endif %}{% for p in m.content %}{{ p.text }}{% endfor %}{% if m.tool_calls %}{{ m.tool_calls | tojson }}{% endif %}<turn|>\n{% endfor %}<|turn>model\n"
        ]
        for (template, generator, field) in [
            (templates[0], DefaultMessageGenerator() as any MessageGenerator, "reasoning_content"),
            (templates[1], Gemma4MessageGenerator() as any MessageGenerator, "thinking")
        ] {
            func render(_ rows: [Chat.Message]) throws -> [Int] {
                let ordinary = MLXFullHistoryTranscriptPolicy.modelMessages(from: rows,
                    aggregateToolResultBytes: 1, singleToolResultBytes: 1, preservingPrefix: true)
                let projected = ToolTurnReasoningCarrier.project(generator.generate(messages: ordinary), fields: [field])
                // A byte tokenizer fixture makes both byte and token equality
                // strict; the physical test also exercises package tokenizers.
                return Array(try ChatTemplateRenderer.render(template: template,
                    context: ["messages": projected, "add_generation_prompt": true]).utf8).map(Int.init)
            }
            let task = "Inspect the linked files"
            var messages: [Chat.Message] = [.system(AgentPlanning.instruction), .user(task)]
            var previous = try render(messages)
            var compactions = 0
            for pass in 1...24 {
                let old = messages
                let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("\(pass % 3).txt")]), id: "call-\(pass)")
                messages += [.assistant(ToolTurnReasoningCarrier.wrap("Inspect file \(pass).", content: ""), toolCalls: [call]),
                             .tool(String(repeating: "result-\(pass) ", count: 80), id: call.id)]
                XCTAssertEqual(Array(messages.prefix(old.count)).map(\.content), old.map(\.content))
                var current = try render(messages)
                // Normal renders never age out outputs, even with byte limits1.
                XCTAssertTrue(String(decoding: current.map(UInt8.init), as: UTF8.self).contains("result-1"))
                let common = QwenStructuredContinuationPolicy.commonPrefixLength(previous, current)
                let appended = current.count - previous.count
                XCTAssertLessThanOrEqual(previous.count - common, 64, "pass \(pass): previous prompt prefix changed")
                XCTAssertLessThanOrEqual(current.count - common, appended + 64)
                if pass == 24 {
                    XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: current.count,
                        window: current.count * 2, ratio: 0.5))
                    XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: current.count,
                        window: current.count))
                    let recent = Array(messages.suffix(8)).map(\.content)
                    let beforeCompactionTokens = current.count
                    messages = AgentMeasuredTranscriptPolicy.compact(messages, task: task)
                    current = try render(messages)
                    compactions += 1
                    XCTAssertFalse(messages.contains { $0.content == AgentMeasuredTranscriptPolicy.maskedObservation })
                    XCTAssertLessThan(current.count, beforeCompactionTokens,
                                      "Only the measured boundary shortens superseded observations")
                    XCTAssertEqual(Array(messages.suffix(8)).map(\.content), recent)
                    for lastRead in 22...24 {
                        XCTAssertTrue(messages.contains { $0.content == String(repeating: "result-\(lastRead) ", count: 80) })
                    }
                }
                previous = current
            }
            XCTAssertEqual(compactions, 1)
        }
    }

    func testHarnessNoticeExtendsOnlyTheTailAndPreservesTheUserBoundary() {
        var messages: [Chat.Message] = [.user("task"), .assistant("call"), .tool("old result")]
        let sent = messages.map(\.content)
        AgentMeasuredTranscriptPolicy.appendNotice("Continue", to: &messages, frozenCount: messages.count)
        XCTAssertEqual(messages.dropLast().map(\.content), Array(sent.dropLast()))
        XCTAssertEqual(messages.last?.content, "old result\n\nContinue")
        XCTAssertEqual(messages.last?.role, .tool)
        var gguf = sent.enumerated().map { GGUFChatMessage(role: $0.offset == 0 ? "user" : $0.offset == 1 ? "assistant" : "tool", content: $0.element) }
        AgentMeasuredTranscriptPolicy.appendNotice("Continue", to: &gguf, frozenCount: gguf.count)
        XCTAssertEqual(gguf.map(\.content), messages.map(\.content))
        XCTAssertEqual(gguf.last?.role, "tool")
    }

    func testCheckpointReplacementChargesOnlyNetGrowthButKeepsMemoryCeiling() {
        XCTAssertEqual(MLXPromptCheckpointPolicy.replacementBudget(available: 100, replacingBytes: 200, physical: 4000), 300)
        XCTAssertEqual(MLXPromptCheckpointPolicy.replacementBudget(available: 0, replacingBytes: 200, physical: 4000), 200)
        XCTAssertEqual(MLXPromptCheckpointPolicy.replacementBudget(available: 900, replacingBytes: 900, physical: 4000), 1000)
        XCTAssertEqual(MLXPromptCheckpointPolicy.replacementBudget(available: 100, replacingBytes: 0, physical: 4000), 100)
    }
}

extension AgentRuntimeTests {
    private var addCubeTask: String {
        "Use the Blender tools. 1) Call get_scene_info and list the objects in the scene. "
            + "2) Add one new cube named LLMminiTest at location (3, 0, 0). "
            + "3) Call get_scene_info again and report the final object list. Do not delete, save, render or download anything."
    }

    private func mcpFinishFixture(task: String, workspace: URL? = nil) throws
        -> (AgentRuntime.AgentState, AgentRuntime.ToolRuntime) {
        let client = MCPClient(transport: MCPRuntimeTests.FakeTransport())
        let descriptors: [MCPToolDescriptor] = [
            .init(name: "get_scene_info", description: "List scene objects",
                  inputSchema: .object(["type": .string("object")]),
                  annotations: .object(["readOnlyHint": .bool(true)])),
            .init(name: "execute_blender_code", description: "Edit the scene",
                  inputSchema: .object(["type": .string("object")]),
                  annotations: .object(["readOnlyHint": .bool(false)])),
            .init(name: "scene_operation", description: "Operate on the scene",
                  inputSchema: .object(["type": .string("object")])),
        ]
        var routes: [String: MCPToolProvider.Route] = [:]
        try MCPToolProvider.registerRoutes(descriptors, serverName: "app_scene", client: client, routes: &routes)
        let mcp = MCPToolProvider(routes: routes, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        var localTools: [AgentRuntime.ToolDefinition] = [
            .init(name: "read_skill", description: "Read a skill", permission: .readOnly),
        ]
        if workspace != nil {
            localTools += [
                .init(name: "write_file", description: "Write a workspace file", permission: .workspaceMutation),
                .init(name: "terminal", description: "Run a workspace command", permission: .processExecution),
            ]
        }
        let local = AgentRuntime.ClosureToolProvider(definitions: localTools) { _, _ in
            XCTFail("This fixture only dispatches MCP tools")
            return .policyRejected("Unexpected local call")
        }
        let definitions = localTools + mcp.definitions
        let root = try workspace.map { try AgentRuntime.WorkspaceRootBinding.capture(path: $0.path) }
        let manifest = try AgentRuntime.ToolCapabilityManifest(
            registeredDefinitions: definitions, modelVisibleSchemaJSON: "[]",
            modelVisibleToolNames: definitions.map(\.name), permissionProfile: Set(AgentRuntime.ToolPermission.allCases),
            modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm, toolCalling: .declared),
            workspaceRoot: root, computerTarget: nil, mcpServers: [], projectMemoryEnabled: false)
        var state = AgentRuntime.AgentState(task: task)
        state.completionRequirements = []
        state.requiredArtifactPathsStorage = []
        state.toolCapabilityManifestStorage = manifest
        state.toolCapabilityManifestSHA256Storage = try manifest.canonicalSHA256()
        state.toolCapabilityManifestPreparationStorage = .frozen
        state.workspaceRootBindingStorage = root
        state.workspaceRootPathStorage = root?.path
        return (state, try AgentRuntime.ToolRuntime(providers: [local, mcp]))
    }

    func testMCPChatFinishAndReviewAcceptSceneChangesInEnglishAndRussian() async throws {
        var (state, runtime) = try mcpFinishFixture(task: addCubeTask)
        state.completionRequirementsStorage = nil
        let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
        let result = await loop.execute(.init(name: "mcp__app_scene__execute_blender_code"),
                                       context: .init(taskID: state.id))
        XCTAssertTrue(result.succeeded)
        let afterCall = await loop.productionSnapshot()
        let snapshot = try XCTUnwrap(afterCall)
        for answer in [
            "Added the cube LLMminiTest at (3, 0, 0). I added it to the scene.",
            "Создал куб LLMminiTest в точке (3, 0, 0). Добавил его в сцену.",
        ] {
            var finished = snapshot
            AgentRuntime.AgentCompletionGate.finish(answer: answer, state: &finished)
            XCTAssertNil(finished.unconfirmedAtFinishStorage, answer)
            let (_, reviewed) = await AgentRuntime.StateStore(state: snapshot).reviewTextCompletion(answer)
            XCTAssertNil(reviewed.unconfirmedAtFinishStorage, answer)
        }
    }

    func testMCPChatFinishWithoutCallsReportsActionsWithoutInferringWorkspaceWork() async throws {
        var (state, _) = try mcpFinishFixture(task: addCubeTask)
        AgentRuntime.AgentCompletionGate.finish(answer: "The scene is ready.", state: &state)
        XCTAssertEqual(state.unconfirmedAtFinishStorage, ["actions"])

        var (artifactTask, _) = try mcpFinishFixture(task: "Create Result.swift. Run the tests.")
        artifactTask.completionRequirementsStorage = nil
        let answer = "I created the file. The build passed and the tests passed."
        var finished = artifactTask
        AgentRuntime.AgentCompletionGate.finish(answer: answer, state: &finished)
        XCTAssertEqual(finished.unconfirmedAtFinishStorage, ["actions"])
        let (_, reviewed) = await AgentRuntime.StateStore(state: artifactTask).reviewTextCompletion(answer)
        XCTAssertEqual(reviewed.unconfirmedAtFinishStorage, ["actions"])
    }

    func testMCPReadCompletesAnObservationButNotASceneEdit() async throws {
        for (task, expected) in [
            (addCubeTask, ["actions"]),
            ("Call get_scene_info and list the objects.", nil),
            ("Call execute_blender_code to move the cube.", ["actions"]),
        ] as [(String, [String]?)] {
            let (state, runtime) = try mcpFinishFixture(task: task)
            let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
            let result = await loop.execute(.init(name: "mcp__app_scene__get_scene_info"),
                                            context: .init(taskID: state.id))
            XCTAssertTrue(result.succeeded)
            let current = await loop.productionSnapshot()
            let snapshot = try XCTUnwrap(current)
            var finished = snapshot
            AgentRuntime.AgentCompletionGate.finish(answer: "I could only inspect the scene.", state: &finished)
            XCTAssertEqual(finished.unconfirmedAtFinishStorage, expected, task)
            finished = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(snapshot))
            finished.toolHistory.removeAll()
            AgentRuntime.AgentCompletionGate.finish(answer: "I could only inspect the scene.", state: &finished)
            XCTAssertEqual(finished.unconfirmedAtFinishStorage, expected, task)
        }
    }

    func testMCPFinishAndReviewDistinguishImperativesQuestionsAndFailedCalls() async throws {
        for (task, expected) in [
            ("Please call get_scene_info.", ["actions"]),
            ("Run the scene tool.", ["actions"]),
            ("Вызови get_scene_info.", ["actions"]),
            ("What does get_scene_info return?", nil),
            ("How do I add a cube? Please don't run the scene tool.", nil),
        ] as [(String, [String]?)] {
            var (state, _) = try mcpFinishFixture(task: task)
            state.toolHistory = [.init(callID: UUID(), toolName: "mcp__app_scene__get_scene_info",
                                       content: "Failed", error: .policyRejected("Unavailable"),
                                       startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false)]
            let answer = "The scene tool is unavailable."
            let (_, reviewed) = await AgentRuntime.StateStore(state: state).reviewTextCompletion(answer)
            AgentRuntime.AgentCompletionGate.finish(answer: answer, state: &state)
            XCTAssertEqual(state.unconfirmedAtFinishStorage, expected, task)
            XCTAssertEqual(reviewed.unconfirmedAtFinishStorage, expected, task)
        }
    }

    func testDirectProseAndNamingRequestsDoNotRequireToolCalls() throws {
        let prose = [
            "Create a concise overview of this passage.",
            "Create a practical budget plan for a picnic.",
            "Create a table within your next response.",
            "Call the first option 'Oak' and the second 'Pine'.",
            "Call each choice a different name.",
            "Создай подробный обзор этих заметок.",
            "Создай краткий план урока.",
            "Создай таблицу в следующем сообщении.",
            "Назови первый вариант «Север».",
            "Создай сравнительный список прямо в чате.",
        ]
        let execution = [
            "Create a cone in the current scene.",
            "Create a file containing the meeting summary.",
            "Call the scene tool.",
            "Call `get_scene_info` with the default options.",
            "Invoke get_scene_info and summarize the result in your response.",
            "Создай новый куб в текущей сцене.",
            "Создай файл с кратким планом.",
            "Вызови get_scene_info.",
            "Вызовите инструмент для просмотра сцены.",
            "Запусти проверку в приложении.",
        ]
        for (tasks, expected) in [(prose, nil), (execution, ["actions"])] as [([String], [String]?)] {
            for task in tasks {
                var (state, _) = try mcpFinishFixture(task: task)
                AgentRuntime.AgentCompletionGate.finish(answer: "Here is the result.", state: &state)
                XCTAssertEqual(state.unconfirmedAtFinishStorage, expected, task)
            }
        }
    }

    func testPoliteAndPunctuatedToolCommandsRemainDistinctFromQuestions() throws {
        let commands = [
            "Would you execute get_scene_info?",
            "Can you please invoke get_scene_info?",
            "Could you, please, run get_scene_info?",
            "Please, call get_scene_info.",
            "Would you mind calling get_scene_info?",
            "Пожалуйста, выполните get_scene_info.",
            "Можешь вызвать get_scene_info?",
            "Не могли бы вы запустить get_scene_info?",
            "Можете, пожалуйста, вызвать get_scene_info?",
            "Пожалуйста: запустите get_scene_info!",
        ]
        let questions = [
            "Can you explain how to invoke get_scene_info?",
            "Would you recommend that I call get_scene_info?",
            "Could calling get_scene_info affect the scene?",
            "Please, don't run get_scene_info.",
            "Is it safe to execute get_scene_info?",
            "Можешь объяснить, как вызвать get_scene_info?",
            "Не запускай get_scene_info.",
            "Что произойдёт, если вызвать get_scene_info?",
            "Пожалуйста, не вызывайте get_scene_info.",
            "Можете рассказать, что умеет get_scene_info?",
        ]
        for (tasks, expected) in [(commands, ["actions"]), (questions, nil)] as [([String], [String]?)] {
            for task in tasks {
                var (state, _) = try mcpFinishFixture(task: task)
                AgentRuntime.AgentCompletionGate.finish(answer: "The scene information is unavailable.", state: &state)
                XCTAssertEqual(state.unconfirmedAtFinishStorage, expected, task)
            }
        }
    }

    func testNativeComputerImperativesRequireEvidenceOnlyWithComputerCapability() throws {
        let commands = ["Press Enter in the editor.", "Click the selected row.", "Drag the slider left.",
                        "Нажми Enter в редакторе.", "Прокрутите список вниз.", "Перетащите ползунок вправо."]
        let questions = ["How do I press Enter?", "What can I click here?", "Don't drag the slider.",
                         "Что можно нажать?", "Не прокручивайте список.", "Объясни, как перетащить ползунок."]
        let definitions = [AgentRuntime.ToolDefinition(name: "click", description: "Click a control",
                                                       permission: .computerControl, computerOperation: .mutation)]
        let app = AgentRuntime.ComputerAppBinding(bundleIdentifier: "example.fixture", backendIdentifier: "fixture",
                                                  backendRevision: String(repeating: "a", count: 40))
        let manifest = try AgentRuntime.ToolCapabilityManifest(
            registeredDefinitions: definitions, modelVisibleSchemaJSON: "[]", modelVisibleToolNames: ["click"],
            permissionProfile: [.computerControl],
            modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm, toolCalling: .declared),
            workspaceRoot: nil, computerTarget: nil, mcpServers: [], computerApp: app)
        for (tasks, expected) in [(commands, ["actions"]), (questions, nil)] as [([String], [String]?)] {
            for task in tasks {
                var state = AgentRuntime.AgentState(task: task)
                state.toolCapabilityManifestStorage = manifest
                state.toolHistory = [.init(callID: UUID(), toolName: "get_app_state", content: "Observed editor",
                    error: nil, startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
                    outcomeKind: .succeeded, providerWasInvoked: true)]
                AgentRuntime.AgentCompletionGate.finish(answer: "The editor is unavailable.", state: &state)
                XCTAssertEqual(state.unconfirmedAtFinishStorage, expected, task)
                var (chat, _) = try mcpFinishFixture(task: task)
                AgentRuntime.AgentCompletionGate.finish(answer: "The editor is unavailable.", state: &chat)
                XCTAssertNil(chat.unconfirmedAtFinishStorage, task)
            }
        }
    }

    /// A polite question to create something asks for a tool call only when
    /// what it creates is a workspace artifact or is placed in an app; any
    /// other object is delivered as text in the reply.
    func testPoliteCreateQuestionsCountOnlyForAnArtifactOrAPlaceInAnApp() throws {
        let inTheApp = [
            "Can you create a sphere in the current scene?",
            "Could you create a new layer in the open document?",
            "Would you create a torus on the canvas?",
            "Can you create a file named todo.txt?",
            "Можешь создать сферу в текущей сцене?",
            "Не могли бы вы создать новый слой в документе?",
            "Можете создать тор на холсте?",
        ]
        let textReplies = [
            "Can you create a regular expression for US phone numbers?",
            "Could you create a haiku about the sea?",
            "Would you create a comparison table of Rust and Go?",
            "Can you create a list of ten startup names?",
            "Можешь создать регулярку для проверки почты?",
            "Не могли бы вы создать короткий тост на свадьбу?",
            "Можете создать таблицу сравнения iPhone и Pixel?",
        ]
        for (tasks, expected) in [(inTheApp, ["actions"]), (textReplies, nil)] as [([String], [String]?)] {
            for task in tasks {
                var (state, _) = try mcpFinishFixture(task: task)
                AgentRuntime.AgentCompletionGate.finish(answer: "Here is the result.", state: &state)
                XCTAssertEqual(state.unconfirmedAtFinishStorage, expected, task)
            }
        }
    }

    private func nativeAppState(task: String, observed: Bool, acted: Bool = false) throws -> AgentRuntime.AgentState {
        let definitions = [
            AgentRuntime.ToolDefinition(name: "get_app_state", description: "Read the app",
                                        permission: .computerControl, computerOperation: .observation),
            AgentRuntime.ToolDefinition(name: "click", description: "Click a control",
                                        permission: .computerControl, computerOperation: .mutation),
        ]
        let app = AgentRuntime.ComputerAppBinding(bundleIdentifier: "example.fixture", backendIdentifier: "fixture",
                                                  backendRevision: String(repeating: "a", count: 40))
        let manifest = try AgentRuntime.ToolCapabilityManifest(
            registeredDefinitions: definitions, modelVisibleSchemaJSON: "[]", modelVisibleToolNames: ["get_app_state", "click"],
            permissionProfile: [.computerControl],
            modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm, toolCalling: .declared),
            workspaceRoot: nil, computerTarget: nil, mcpServers: [], computerApp: app)
        var state = AgentRuntime.AgentState(task: task)
        state.completionRequirements = []
        state.toolCapabilityManifestStorage = manifest
        for (name, used) in [("get_app_state", observed), ("click", acted)] where used {
            state.toolHistory.append(.init(callID: UUID(), toolName: name, content: "Observed the window",
                error: nil, startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
                outcomeKind: .succeeded, providerWasInvoked: true))
        }
        return state
    }

    /// In a granted app, a command that only opens, selects or chooses what
    /// to look at and asks for a reply is done by a successful observation;
    /// any other control step still needs a successful action.
    func testNativeObservationTasksFinishWithAnObservationAndChangesStillNeedAnAction() throws {
        let observations = [
            "Open Calendar and tell me what I have on Friday.",
            "Please select the Inbox folder and list the unread senders.",
            "Could you open Reminders and read me today's list?",
            "Open Notes, then summarize the newest note.",
            "Открой Напоминания и перечисли, что на сегодня.",
            "Выбери папку «Входящие» и скажи, сколько там непрочитанных.",
            "Открой Календарь, потом расскажи, какие встречи в пятницу.",
        ]
        let changes = [
            "Open Notes, type a grocery list and tell me when it is saved.",
            "Open Calendar and add a meeting at 3 pm.",
            "Select the second row, then press Delete and tell me what is left.",
            "Open Reminders and read the first item, then close it.",
            "Открой Заметки и напиши в новой заметке «привет».",
            "Выбери вторую строку и нажми «Удалить».",
            "Открой Календарь, создай встречу на завтра и скажи, что получилось.",
        ]
        for task in observations {
            var observed = try nativeAppState(task: task, observed: true)
            AgentRuntime.AgentCompletionGate.finish(answer: "You have two meetings.", state: &observed)
            XCTAssertNil(observed.unconfirmedAtFinishStorage, task)
            var unseen = try nativeAppState(task: task, observed: false)
            AgentRuntime.AgentCompletionGate.finish(answer: "You have two meetings.", state: &unseen)
            XCTAssertEqual(unseen.unconfirmedAtFinishStorage, ["actions"], "no observation was made: \(task)")
        }
        for task in changes {
            var observed = try nativeAppState(task: task, observed: true)
            AgentRuntime.AgentCompletionGate.finish(answer: "Done.", state: &observed)
            XCTAssertEqual(observed.unconfirmedAtFinishStorage, ["actions"], task)
            var acted = try nativeAppState(task: task, observed: true, acted: true)
            AgentRuntime.AgentCompletionGate.finish(answer: "Done.", state: &acted)
            XCTAssertNil(acted.unconfirmedAtFinishStorage, task)
        }
    }

    /// Every tool the command names that changes something must itself
    /// succeed, and an action clause after a named tool needs tool work of
    /// its own; a named read-only tool alone is satisfied by its own success.
    func testNamedToolsAndTheRestOfTheCommandEachNeedTheirOwnEvidence() async throws {
        let read = "get_scene_info", edit = "execute_blender_code", operate = "scene_operation"
        for (task, called, expected) in [
            ("Call get_scene_info, then create a blue sphere above the cube.", [read], ["actions"]),
            ("Run get_scene_info first and create a torus next to it.", [read], ["actions"]),
            ("Вызови get_scene_info, затем создай синюю сферу над кубом.", [read], ["actions"]),
            ("Выполни get_scene_info и потом создай конус рядом с кубом.", [read], ["actions"]),
            ("Call execute_blender_code to add a light, then call scene_operation to save.", [edit], ["actions"]),
            ("Use execute_blender_code to move the cube and then run scene_operation.", [edit], ["actions"]),
            ("Вызови execute_blender_code, затем вызови scene_operation.", [edit], ["actions"]),
            ("Сначала запусти execute_blender_code, потом вызови scene_operation.", [edit], ["actions"]),
            ("Call get_scene_info and describe each object.", [read], nil),
            ("Call get_scene_info, then tell me how many objects there are.", [read], nil),
            ("Call get_scene_info and then create a summary of the scene.", [read], nil),
            ("Вызови get_scene_info и перечисли объекты сцены.", [read], nil),
            ("Вызови get_scene_info, а потом кратко опиши сцену.", [read], nil),
            ("Call execute_blender_code to add a cube, then call get_scene_info to confirm.", [edit], nil),
            ("Call scene_operation and then call get_scene_info.", [operate, read], nil),
            ("Запусти execute_blender_code и затем вызови scene_operation.", [edit, operate], nil),
            ("Вызови get_scene_info, затем создай синюю сферу над кубом.", [read, edit], nil),
        ] as [(String, [String], [String]?)] {
            let (state, runtime) = try mcpFinishFixture(task: task)
            let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
            for tool in called {
                let result = await loop.execute(.init(name: "mcp__app_scene__\(tool)"), context: .init(taskID: state.id))
                XCTAssertTrue(result.succeeded, tool)
            }
            let current = await loop.productionSnapshot()
            var finished = try XCTUnwrap(current)
            AgentRuntime.AgentCompletionGate.finish(answer: "Here is what I found.", state: &finished)
            XCTAssertEqual(finished.unconfirmedAtFinishStorage, expected, task)
            var restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(XCTUnwrap(current)))
            restored.toolHistory.removeAll()
            AgentRuntime.AgentCompletionGate.finish(answer: "Here is what I found.", state: &restored)
            XCTAssertEqual(restored.unconfirmedAtFinishStorage, expected, "after Resume: \(task)")
        }
    }

    /// Scheduling and cancelling a task change the chat's schedule; they are
    /// the requested work even though they need no workspace permission.
    func testCancellingAScheduledTaskIsTheRequestedChange() throws {
        let definitions = ScheduledTaskToolProvider.definitions + [
            AgentRuntime.ToolDefinition(name: "read_file", description: "Read a file", permission: .readOnly),
        ]
        let manifest = try AgentRuntime.ToolCapabilityManifest(
            registeredDefinitions: definitions, modelVisibleSchemaJSON: "[]", modelVisibleToolNames: definitions.map(\.name),
            permissionProfile: [.readOnly],
            modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm, toolCalling: .declared),
            workspaceRoot: nil, computerTarget: nil, mcpServers: [])
        for (task, tool, expected) in [
            ("Remove the scheduled task Morning news.", ScheduledTaskToolProvider.cancelToolName, nil),
            ("Удали задачу «Утренние новости» из расписания.", ScheduledTaskToolProvider.cancelToolName, nil),
            ("Delete my daily backup reminder from the schedule.", ScheduledTaskToolProvider.cancelToolName, nil),
            ("Remove the scheduled task Morning news.", ScheduledTaskToolProvider.listToolName, ["actions"]),
            ("Удали задачу «Утренние новости» из расписания.", ScheduledTaskToolProvider.listToolName, ["actions"]),
            // Nothing could be changed with read access: the line says so.
            ("Fix the typo in README.md.", "read_file", ["actions"]),
        ] as [(String, String, [String]?)] {
            var state = AgentRuntime.AgentState(task: task)
            state.completionRequirements = []
            state.toolCapabilityManifestStorage = manifest
            state.toolHistory = [.init(callID: UUID(), toolName: tool, content: "Done", error: nil,
                startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
                outcomeKind: .succeeded, providerWasInvoked: true)]
            AgentRuntime.AgentCompletionGate.finish(answer: "Here is the schedule.", state: &state)
            XCTAssertEqual(state.unconfirmedAtFinishStorage, expected, "\(task) via \(tool)")
        }
    }

    /// A delegated child that cannot see the task board tool is not asked
    /// for a board update it can never make.
    func testTaskBoardUpdateIsRequiredOnlyWhenTheBoardToolIsExposed() {
        for task in ["List the TODOs in Sources and add them to the task board.",
                     "Найди TODO в Sources и добавь их на доску задач."] {
            var hidden = AgentRuntime.AgentState(task: task)
            AgentRuntime.AgentCompletionGate.finish(answer: "TODO: tidy the parser.", state: &hidden,
                                                   delegatedVisibleTools: ["read_file", "search_code"])
            XCTAssertNil(hidden.unconfirmedAtFinishStorage, task)
            var exposed = AgentRuntime.AgentState(task: task)
            AgentRuntime.AgentCompletionGate.finish(answer: "TODO: tidy the parser.", state: &exposed,
                                                   delegatedVisibleTools: ["read_file", "search_code", AgentPlanning.toolName])
            XCTAssertEqual(exposed.unconfirmedAtFinishStorage, ["actions"], task)
        }
    }

    func testProjectFinishDistinguishesMCPActionsFromReadOnlyCallsAfterRestore() async throws {
        for (tool, expectedKeys) in [
            ("execute_blender_code", nil), ("scene_operation", nil), ("get_scene_info", ["files", "actions"]),
            (nil, ["files", "actions"]),
        ] as [(String?, [String]?)] {
            let (state, runtime) = try mcpFinishFixture(task: "Add a cube to the scene.", workspace: TestFixtureDirectory.root)
            let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
            if let tool {
                let result = await loop.execute(.init(name: "mcp__app_scene__\(tool)"),
                                               context: .init(taskID: state.id))
                XCTAssertTrue(result.succeeded, tool)
            }
            let current = await loop.productionSnapshot()
            var snapshot = try XCTUnwrap(current)
            let encoded = try JSONEncoder().encode(snapshot)
            var restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: encoded)
            XCTAssertEqual(restored.toolCapabilityManifestSHA256Storage, state.toolCapabilityManifestSHA256Storage)
            restored.toolHistory.removeAll()
            var legacy = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
            legacy.removeValue(forKey: "hasSuccessfulMCPActionStorage")
            var withoutEvidence = try JSONDecoder().decode(AgentRuntime.AgentState.self,
                from: JSONSerialization.data(withJSONObject: legacy))

            let answer = "I added the cube to the scene."
            AgentRuntime.AgentCompletionGate.finish(answer: answer, state: &snapshot)
            AgentRuntime.AgentCompletionGate.finish(answer: answer, state: &restored)
            AgentRuntime.AgentCompletionGate.finish(answer: answer, state: &withoutEvidence)
            XCTAssertEqual(snapshot.unconfirmedAtFinishStorage, expectedKeys, tool ?? "No MCP call")
            XCTAssertEqual(restored.unconfirmedAtFinishStorage, expectedKeys, tool ?? "No MCP call")
            XCTAssertEqual(withoutEvidence.unconfirmedAtFinishStorage, expectedKeys ?? ["files"],
                           tool ?? "No MCP call")
        }
    }

    func testProjectFinishWithMCPActionStillRequiresWorkspaceOutputsAndVerification() async throws {
        for (task, frozen, expectedKeys) in [
            ("Create Result.swift. Add a cube to the scene.", [], ["files"]),
            ("Create Result.app. Add a cube to the scene.", [], ["files"]),
            ("Add a cube to the scene. Run the tests.", [], ["test"]),
            ("Add a cube to the scene. Build the app.", [], ["build"]),
            ("Add a cube to the scene.", [.workspaceMutation], ["files"]),
        ] as [(String, Set<AgentRuntime.CompletionRequirement>, [String])] {
            var (state, runtime) = try mcpFinishFixture(task: task, workspace: TestFixtureDirectory.root)
            state.completionRequirements = frozen
            let loop = AgentRuntime.AgentLoop(toolRuntime: runtime, initialState: state)
            let result = await loop.execute(.init(name: "mcp__app_scene__execute_blender_code"),
                                           context: .init(taskID: state.id))
            XCTAssertTrue(result.succeeded)
            let afterCall = await loop.productionSnapshot()
            var finished = try XCTUnwrap(afterCall)
            AgentRuntime.AgentCompletionGate.finish(answer: "I added the cube.", state: &finished)
            XCTAssertEqual(finished.unconfirmedAtFinishStorage, expectedKeys, task)
            XCTAssertEqual(finished.completionRequirements, frozen, task)
        }
    }

    func testBuild276FinishDoesNotRequireCertificates() {
        var state = AgentRuntime.AgentState(task: "Create a file, build and test")
        AgentRuntime.AgentCompletionGate.finish(answer: "The result is ready.", state: &state)
        XCTAssertEqual(state.stopReason, .success)
        XCTAssertEqual(state.phase, .finished)
        XCTAssertEqual(state.unconfirmedAtFinishStorage, ["files", "test"])
        XCTAssertNil(state.completionCorrectionState)
        XCTAssertEqual(state.finalAnswer, "The result is ready.")
    }

    func testFinishReportsMissingWorkWithoutRestoringExecutionRequirements() {
        for (task, answer, missing) in [
            ("Create Result.swift", "Created the requested file.", ["files"]),
            ("Build the app", "I could not run the build.", ["build"]),
            ("Run tests", "I could not run the tests.", ["test"]),
            ("Explain the phrase `tests passed`. Do not run commands.",
             "The phrase `tests passed` describes a successful test run.", []),
        ] {
            var state = AgentRuntime.AgentState(task: task)
            // These are deliberately empty in production since Build276.
            state.completionRequirements = []
            state.requiredArtifactPathsStorage = []
            AgentRuntime.AgentCompletionGate.finish(answer: answer, state: &state)
            XCTAssertEqual(state.stopReason, .success, task)
            XCTAssertEqual(state.phase, .finished, task)
            XCTAssertEqual(state.unconfirmedAtFinishStorage ?? [], missing, task)
            XCTAssertTrue(state.completionRequirements.isEmpty, task)
            XCTAssertTrue(state.requiredArtifactPaths.isEmpty, task)
            XCTAssertNil(state.completionCorrectionState, task)
            XCTAssertTrue(state.errors.isEmpty, task)
        }
    }

    func testConversationLabelDoesNotInventSoftwareTestRequirement() {
        let task = "Test · Blender scene edit. Call execute_blender_code, then get_object_info and get_viewport_screenshot."
        var state = AgentRuntime.AgentState(task: task)
        XCTAssertFalse(state.completionRequirements.contains(.test))
        AgentRuntime.AgentCompletionGate.finish(answer: "The cube is visible in the returned image.", state: &state)
        XCTAssertNil(state.unconfirmedAtFinishStorage)
        for directive in ["Test the project.", "Test · Blender. Run tests."] {
            XCTAssertTrue(AgentRuntime.AgentCompletionGate.requirements(for: directive).contains(.test), directive)
        }
    }

    func testBuild276CompactionRetainsRequirementsErrorsAndRecentExchanges() throws {
        var state = AgentRuntime.AgentContextState(originalTask: "Keep the sum function and tests")
        let failed = AgentRuntime.ToolCall(name: "terminal")
        state.prepare(failed)
        state.record(requiredReadResult(for: failed, error: .policyRejected("Build error")))
        for index in 0..<20 {
            let call = AgentRuntime.ToolCall(name: "read_file", arguments: ["path": .string("File\(index)")])
            state.prepare(call)
            state.record(requiredReadResult(for: call))
        }
        state.compact(summary: "Earlier reads", promptTokens: 512, reason: .budgetExceeded)
        XCTAssertEqual(state.originalTask, "Keep the sum function and tests")
        XCTAssertEqual(state.exchanges.count, 11)
        XCTAssertEqual(state.exchanges.first?.call.id, failed.id)
        XCTAssertFalse(state.exchanges.contains { $0.result?.content == AgentMeasuredTranscriptPolicy.maskedObservation })
        XCTAssertEqual(try JSONDecoder().decode(AgentRuntime.AgentContextState.self,
            from: JSONEncoder().encode(state)), state)
    }
}


extension AgentPlanningTests {
    @MainActor
    func testPlanFreshnessCountsActionsRemindsOnceAndResetsAfterUpdate() throws {
        var state = AgentRuntime.AgentState(task: "Build the package")
        state.planningEnabledStorage = true
        let now = Date()
        func result(_ name: String, invoked: Bool = true) -> AgentRuntime.ToolResult {
            .init(callID: UUID(), toolName: name,
                  content: name == "update_plan" ? #"[{"step":"Build","status":"in_progress"}]"# : "done",
                  error: invoked ? nil : .permissionDenied("Denied"),
                  startedAt: now, finishedAt: now, attempt: 1, wasTruncated: false,
                  providerWasInvoked: invoked)
        }
        AgentPlanning.record(result("terminal"), in: &state)
        XCTAssertEqual(AgentPlanning.stepsSinceUpdate(state), 0, "No plan exists yet")
        AgentPlanning.record(result("update_plan"), in: &state)
        for _ in 0..<2 {
            AgentPlanning.record(result("terminal"), in: &state)
            XCTAssertNil(AgentPlanning.takeFreshnessReminder(in: &state))
        }
        AgentPlanning.record(result("write_file", invoked: false), in: &state)
        XCTAssertEqual(AgentPlanning.stepsSinceUpdate(state), 2, "A denied action did not run")
        AgentPlanning.record(result("edit_file"), in: &state)
        XCTAssertEqual(AgentPlanning.takeFreshnessReminder(in: &state), AgentPlanning.freshnessReminder + "\n" + AgentPlanning.checklist(state))
        XCTAssertNil(AgentPlanning.takeFreshnessReminder(in: &state), "Only one reminder for this stale plan")
        var restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        XCTAssertEqual(AgentPlanning.stepsSinceUpdate(restored), 3)
        XCTAssertNil(AgentPlanning.takeFreshnessReminder(in: &restored))
        let controller = ChatController()
        controller.publishAgentState(restored)
        XCTAssertEqual(controller.runActivity?.planStepsSinceUpdate, 3)
        controller.setRunActivity(.preparingNextStep)
        XCTAssertEqual(controller.runActivity?.planStepsSinceUpdate, 3)
        AgentPlanning.record(result("update_plan"), in: &restored)
        controller.publishAgentState(restored)
        XCTAssertEqual(controller.runActivity?.planStepsSinceUpdate, 0)
        for _ in 0..<3 { AgentPlanning.record(result("read_file"), in: &restored) }
        XCTAssertEqual(AgentPlanning.takeFreshnessReminder(in: &restored), AgentPlanning.freshnessReminder + "\n" + AgentPlanning.checklist(restored))
    }
}

extension AgentRuntimeTests {
    func testMeasuredCompactionMarginPersistsThroughResumeAndNoOpWithoutIncreasingCount() async throws {
        let store = AgentRuntime.StateStore(state: .init(task: "Keep current files"))
        let compacted = await store.noteDiagnostic("Context compacted", contextCompacted: true,
                                                   compactedPromptTokens: 80_000)
        XCTAssertEqual(compacted.contextCompactionCount, 1)
        XCTAssertEqual(compacted.lastCompactedPromptTokensStorage, 80_000)
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(compacted))
        let resumed = AgentRuntime.StateStore(state: restored)
        let unchanged = await resumed.noteDiagnostic("Protected content retained", compactedPromptTokens: 82_000)
        XCTAssertEqual(unchanged.contextCompactionCount, 1)
        XCTAssertEqual(unchanged.lastCompactedPromptTokensStorage, 82_000)
        _ = await resumed.noteDiagnostic("A subsequent ordinary tool diagnostic")
        let latest = await resumed.snapshot()
        XCTAssertEqual(latest.lastCompactedPromptTokensStorage, 82_000)
        XCTAssertFalse(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 100_000, window: 262_144,
            lastCompactedPromptTokens: latest.lastCompactedPromptTokensStorage))
        var old = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(compacted)) as? [String: Any])
        old.removeValue(forKey: "lastCompactedPromptTokensStorage")
        let legacy = try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONSerialization.data(withJSONObject: old))
        XCTAssertNil(legacy.lastCompactedPromptTokensStorage)
        XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: 65_536, window: 262_144,
            lastCompactedPromptTokens: legacy.lastCompactedPromptTokensStorage))
        XCTAssertNil(AgentRuntime.AgentState(task: "A different run").lastCompactedPromptTokensStorage)
    }
}


extension AgentPlanningTests {
    private func planningResult(_ name: String, content: String = "observed", invoked: Bool = true,
                                error: AgentRuntime.ToolError? = nil) -> AgentRuntime.ToolResult {
        .init(callID: UUID(), toolName: name, content: content, error: error,
              startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
              providerWasInvoked: invoked)
    }

    func testCompactChecklistAndEmptyPlanNeedNoJSONTail() {
        var state = AgentRuntime.AgentState(task: "Build the package")
        state.planningEnabledStorage = true
        AgentPlanning.record(planningResult("update_plan", content:
            #"[{"step":"Inspect","status":"done"},{"step":"Build\n the package","status":"in_progress"},{"step":"Test","status":"pending"}]"#), in: &state)
        XCTAssertEqual(AgentPlanning.injection(state), AgentPlanning.planHeader
            + "1. [x] Inspect\n2. [>] Build the package\n3. [ ] Test")
        AgentPlanning.record(planningResult("update_plan", content: "[]"), in: &state)
        XCTAssertNil(AgentPlanning.injection(state))
    }

    func testNoPlanReminderRepeatsEveryThreeActualActionsAndSurvivesResume() throws {
        var state = AgentRuntime.AgentState(task: "Build the package")
        state.planningEnabledStorage = true
        for _ in 0..<2 {
            AgentPlanning.record(planningResult("read_file"), in: &state)
            XCTAssertNil(AgentPlanning.takeMissingPlanReminder(in: &state))
        }
        AgentPlanning.record(planningResult("write_file", invoked: false, error: .permissionDenied("Denied")), in: &state)
        XCTAssertNil(AgentPlanning.takeMissingPlanReminder(in: &state))
        // A provider action still counts when its result is an error.
        AgentPlanning.record(planningResult("terminal", error: .policyRejected("Build failed")), in: &state)
        XCTAssertEqual(AgentPlanning.takeMissingPlanReminder(in: &state), AgentPlanning.missingPlanReminder)
        XCTAssertEqual(state.missingPlanReminderActionStorage, 3)
        XCTAssertEqual(state.missingPlanReminderDeliveredStorage, true)
        XCTAssertNil(AgentPlanning.takeMissingPlanReminder(in: &state))
        var legacy = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(state)) as? [String: Any])
        legacy.removeValue(forKey: "missingPlanReminderActionStorage")
        // Actual old snapshots first reminded at eight actions and had no
        // action-offset field. Keep that historical offset after decoding.
        legacy["planActionsWithoutPlanStorage"] = 8
        let snapshots = [(try JSONEncoder().encode(state), 3), (try JSONSerialization.data(withJSONObject: legacy), 8)]
        for (snapshot, initialActions) in snapshots {
            var restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: snapshot)
            XCTAssertNil(AgentPlanning.takeMissingPlanReminder(in: &restored))
            for action in (initialActions + 1)...(initialActions + 9) {
                AgentPlanning.record(planningResult("search"), in: &restored)
                if (action - initialActions).isMultiple(of: 3) {
                    XCTAssertEqual(AgentPlanning.takeMissingPlanReminder(in: &restored), AgentPlanning.missingPlanReminder)
                    XCTAssertEqual(restored.missingPlanReminderActionStorage, action)
                }
                XCTAssertNil(AgentPlanning.takeMissingPlanReminder(in: &restored))
                XCTAssertNil(AgentPlanning.takeFreshnessReminder(in: &restored))
                restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(restored))
            }
            AgentPlanning.record(planningResult("update_plan", content: "[]"), in: &restored)
            for _ in 0..<8 { AgentPlanning.record(planningResult("search"), in: &restored) }
            XCTAssertNil(AgentPlanning.takeMissingPlanReminder(in: &restored))
        }
    }

    func testNoPlanReminderNeverFiresForExistingPlanOrDisabledPlanning() {
        for emptyPlan in [false, true] {
            var state = AgentRuntime.AgentState(task: "Build the package")
            state.planningEnabledStorage = true
            AgentPlanning.record(planningResult("update_plan", content: emptyPlan ? "[]"
                : #"[{"step":"Build","status":"in_progress"}]"#), in: &state)
            for _ in 0..<20 { AgentPlanning.record(planningResult("read_file"), in: &state) }
            XCTAssertNil(AgentPlanning.takeMissingPlanReminder(in: &state))
        }
        var disabled = AgentRuntime.AgentState(task: "Build the package")
        disabled.planActionsWithoutPlanStorage = 8
        XCTAssertNil(AgentPlanning.takeMissingPlanReminder(in: &disabled))
    }

    func testPermanentDeliveriesKeepEverySubmittedPrefixAcrossAllBackendProjections() throws {
        var state = AgentRuntime.AgentState(task: "Build the package")
        state.planningEnabledStorage = true
        var messages: [Chat.Message] = [.system("Frozen"), .user(state.task)]
        var gguf = messages.map { GGUFChatMessage(role: $0.role.rawValue, content: $0.content) }
        var mlxDelivery = AgentPlanning.Delivery(), ggufDelivery = AgentPlanning.Delivery()
        mlxDelivery.deliver(AgentPlanning.injection(state), into: &messages)
        ggufDelivery.deliver(AgentPlanning.injection(state), into: &gguf)
        XCTAssertEqual(messages.last?.content, state.task + "\n\n" + AgentPlanning.reminder)
        for action in 0..<12 {
            let sent = messages.map(\.content), ggufSent = gguf.map(\.content)
            let call = ToolCall(function: .init(name: action == 1 ? "update_plan" : "read_file", arguments: [:]), id: "plan-prefix-\(action)")
            let content = action == 1 ? #"[{"step":"Build","status":"in_progress"}]"# : "observation \(action)"
            messages += [.assistant("", toolCalls: [call]), .tool(content, id: call.id)]
            var response = GGUFChatMessage(role: "tool", content: content)
            response.nativeContent = content
            gguf += [.init(role: "assistant", content: "call"), response]
            AgentPlanning.record(planningResult(call.function.name, content: content), in: &state)
            mlxDelivery.deliver(AgentPlanning.injection(state), into: &messages)
            ggufDelivery.deliver(AgentPlanning.injection(state), into: &gguf)
            XCTAssertEqual(Array(messages.prefix(sent.count)).map(\.content), sent)
            XCTAssertEqual(Array(gguf.prefix(ggufSent.count)).map(\.content), ggufSent)
            XCTAssertEqual(messages.map(\.content).filter { $0.contains(AgentPlanning.reminder) }.count, 1)
            XCTAssertEqual(messages.last?.content, gguf.last?.content)
            XCTAssertEqual(gguf.last?.nativeContent, gguf.last?.content)
            let external = try ExternalAgentProtocol.Prompt(messages: messages,
                tools: AgentPlanningToolProvider.toolSpecs, template: [:], dialect: .qwenXML)
            XCTAssertEqual(external.messages.last?.content, messages.last?.content)
            let delivered = messages.map(\.content)
            mlxDelivery.deliver(AgentPlanning.injection(state), into: &messages)
            XCTAssertEqual(messages.map(\.content), delivered, "A retry never rewrites a submitted tail")
        }
    }

    func testCompactionStubsOlderDeliveriesKeepsNewestAndDeliveryContinuesAfterShrink() {
        let task = "Build the package"
        var messages: [Chat.Message] = [.system("Frozen"), .user(task)]
        let newest = AgentPlanning.planHeader + "[x] Inspect\n[>] Build\n[ ] Test"
        for index in 0..<12 {
            let call = ToolCall(function: .init(name: "terminal", arguments: ["command": .string("echo step")]), id: "compact-plan-\(index)")
            messages += [.assistant("", toolCalls: [call]), .tool(String(repeating: "result ", count: 400)
                + "\n\n" + (index == 11 ? newest : AgentPlanning.planHeader + "[>] Old \(index)"), id: call.id)]
        }
        let compacted = AgentMeasuredTranscriptPolicy.compact(messages, task: task)
        XCTAssertEqual(compacted.filter { $0.content.contains(AgentPlanning.planHeader) }.count, 1)
        XCTAssertTrue(compacted.last?.content.hasSuffix(newest) == true)
        XCTAssertTrue(compacted.contains { $0.content.contains(AgentPlanning.olderPlanStub) })
        let gguf = messages.map { GGUFChatMessage(role: $0.role.rawValue, content: $0.content) }
        let ggufCompacted = AgentMeasuredTranscriptPolicy.compact(gguf, task: task)
        XCTAssertEqual(ggufCompacted.filter { $0.content.contains(AgentPlanning.planHeader) }.count, 1)
        XCTAssertTrue(ggufCompacted.last?.content.hasSuffix(newest) == true)
        var delivery = AgentPlanning.Delivery()
        delivery.deliver(newest, into: &messages)
        messages = Array(compacted.prefix(2)) + Array(compacted.suffix(2))
        messages += [.assistant("Next"), .tool("fresh observation")]
        delivery.deliver(newest, into: &messages)
        XCTAssertEqual(messages.last?.content, "fresh observation\n\n" + newest)
    }

    @MainActor
    func testChecklistPresentationMovesToNextItemAfterModelPlanUpdate() throws {
        var state = AgentRuntime.AgentState(task: "Build the package")
        state.planningEnabledStorage = true
        let controller = ChatController()
        AgentPlanning.record(planningResult("update_plan", content:
            #"[{"step":"Inspect","status":"in_progress"},{"step":"Build","status":"pending"}]"#), in: &state)
        controller.publishAgentState(state)
        let ids = try XCTUnwrap(controller.runActivity?.tasks.map(\.id))
        XCTAssertEqual(controller.runActivity?.tasks.map(\.status), [.running, .pending])
        AgentPlanning.record(planningResult("update_plan", content:
            #"[{"step":"Inspect","status":"done"},{"step":"Build","status":"in_progress"}]"#), in: &state)
        controller.publishAgentState(state)
        XCTAssertEqual(controller.runActivity?.tasks.map(\.id), ids)
        XCTAssertEqual(controller.runActivity?.tasks.map(\.status), [.done, .running])
    }
}


extension AgentPlanningTests {
    func testDeliveryLeavesAssistantAndSystemTailsExactIncludingCutContinuations() {
        let plan = AgentPlanning.planHeader + "[>] Build the package"
        for text in [AgentPlanning.reminder, plan] {
            for tail in [Chat.Message.system("Frozen system"), .assistant("Partial answer continued across a cut")] {
                var messages: [Chat.Message] = [.user("Build the package"), tail]
                var gguf = messages.map { GGUFChatMessage(role: $0.role.rawValue, content: $0.content) }
                gguf[gguf.count - 1].nativeContent = tail.content
                var mlxDelivery = AgentPlanning.Delivery(), ggufDelivery = AgentPlanning.Delivery()
                let sent = messages.map(\.content), ggufSent = gguf.map(\.content)
                mlxDelivery.deliver(text, into: &messages)
                ggufDelivery.deliver(text, into: &gguf)
                XCTAssertEqual(messages.map(\.content), sent)
                XCTAssertEqual(gguf.map(\.content), ggufSent)
                XCTAssertEqual(gguf.last?.nativeContent, tail.content)
                // An ignored model/system tail must not consume the pending delivery.
                messages.append(.tool("Saved"))
                gguf.append(.init(role: "tool", content: "Saved"))
                mlxDelivery.deliver(text, into: &messages)
                ggufDelivery.deliver(text, into: &gguf)
                XCTAssertEqual(messages.last?.content, "Saved\n\n" + text)
                XCTAssertEqual(gguf.last?.content, messages.last?.content)
            }
        }
    }

    func testResumeKeepsPersistedInitialReminderWithoutRedeliveryOnLaterTail() {
        let task = "Build the package\n\n" + AgentPlanning.reminder
        for tail in [Chat.Message.system("Frozen system"), .assistant("Partial answer"), .tool("Earlier observation"), .user("Continue the task")] {
            var messages: [Chat.Message] = [.system("Frozen prefix"), .user(task), tail]
            var gguf = messages.map { GGUFChatMessage(role: $0.role.rawValue, content: $0.content) }
            var mlxDelivery = AgentPlanning.Delivery(resuming: true), ggufDelivery = AgentPlanning.Delivery(resuming: true)
            let persisted = messages.map(\.content)
            mlxDelivery.deliver(AgentPlanning.reminder, into: &messages)
            ggufDelivery.deliver(AgentPlanning.reminder, into: &gguf)
            XCTAssertEqual(messages.map(\.content), persisted)
            XCTAssertEqual(gguf.map(\.content), persisted)
            messages.append(.tool("Fresh observation"))
            gguf.append(.init(role: "tool", content: "Fresh observation"))
            mlxDelivery.deliver(AgentPlanning.reminder, into: &messages)
            ggufDelivery.deliver(AgentPlanning.reminder, into: &gguf)
            XCTAssertEqual(messages.last?.content, "Fresh observation")
            XCTAssertEqual(gguf.last?.content, "Fresh observation")
            XCTAssertEqual(messages.filter { $0.content.contains(AgentPlanning.reminder) }.count, 1)
            let plan = AgentPlanning.planHeader + "[>] Build"
            mlxDelivery.deliver(plan, into: &messages)
            ggufDelivery.deliver(plan, into: &gguf)
            XCTAssertEqual(messages.last?.content, "Fresh observation\n\n" + plan)
            XCTAssertEqual(gguf.last?.content, messages.last?.content)
            XCTAssertEqual(Array(messages.prefix(persisted.count)).map(\.content), persisted)
        }
    }

    func testFreshFollowUpGetsItsOwnInitialReminderWhileResumeWithoutOneReceivesIt() {
        let previousTask = "Inspect the package\n\n" + AgentPlanning.reminder
        var messages: [Chat.Message] = [.system("Frozen"), .user(previousTask), .assistant("Inspected."), .user("Now build it")]
        var gguf = messages.map { GGUFChatMessage(role: $0.role.rawValue, content: $0.content) }
        var mlxDelivery = AgentPlanning.Delivery(), ggufDelivery = AgentPlanning.Delivery()
        let submitted = Array(messages.dropLast()).map(\.content)
        mlxDelivery.deliver(AgentPlanning.reminder, into: &messages)
        ggufDelivery.deliver(AgentPlanning.reminder, into: &gguf)
        XCTAssertEqual(messages.last?.content, "Now build it\n\n" + AgentPlanning.reminder)
        XCTAssertEqual(gguf.last?.content, messages.last?.content)
        XCTAssertEqual(Array(messages.dropLast()).map(\.content), submitted)
        XCTAssertEqual(messages.filter { $0.content.contains(AgentPlanning.reminder) }.count, 2)
        var missing: [Chat.Message] = [.user("Build the package"), .tool("Earlier result")]
        var resumed = AgentPlanning.Delivery(resuming: true)
        resumed.deliver(AgentPlanning.reminder, into: &missing)
        XCTAssertEqual(missing.last?.content, "Earlier result\n\n" + AgentPlanning.reminder)
    }
}

extension AgentPlanningTests {
    func testBuild293PlanRejectsEmptyAndStatusOnlyTitlesThroughRealProvider() async throws {
        let runtime = try AgentRuntime.ToolRuntime(providers: [AgentPlanningToolProvider()])
        for title in ["", "   ", "pending", "in_progress", "completed", "done", "  IN_PROGRESS\n"] {
            for item: JSONValue in [.string(title), .object(["step": .string(title), "status": .string("in_progress")])] {
                let result = await runtime.execute(.init(name: "update_plan", arguments: ["plan": .array([item])]),
                                                   context: .init(taskID: UUID()))
                XCTAssertFalse(result.succeeded, "Status-only title was accepted: \(title)")
                XCTAssertTrue(result.content.contains(AgentPlanning.example), result.content)
            }
        }
        let valid = await runtime.execute(.init(name: "update_plan", arguments: ["plan": .array([
            .object(["step": .string("Mark completed tasks"), "status": .string("in_progress")])])]),
                                          context: .init(taskID: UUID()))
        XCTAssertTrue(valid.succeeded, valid.content)
    }

    func testTolerantPlanFormsReachTheRealProviderAndCanonicalizeStatuses() async throws {
        let runtime = try AgentRuntime.ToolRuntime(providers: [AgentPlanningToolProvider()])
        let forms: [[String: JSONValue]] = [
            ["plan": .string(#"[{status: completed, step: Inspect project}, {title: Build, status: doing}]"#)],
            ["steps": .array([.object(["content": .string("Inspect project"), "status": .string("finished")]),
                                 .object(["task": .string("Build"), "status": .string("active")])]), "explanation": .string("Progress")],
            ["plan": .object(["items": .array([.object(["description": .string("Inspect project"), "status": .string("complete")]),
                                                .object(["text": .string("Build"), "status": .string("current")])])])]
        ]
        for arguments in forms {
            let result = await runtime.execute(.init(name: "update_plan", arguments: arguments),
                                               context: .init(taskID: UUID()))
            XCTAssertTrue(result.succeeded, result.content)
            let items = try JSONDecoder().decode([AgentPlanning.Item].self, from: Data(result.content.utf8))
            XCTAssertEqual(items.map(\.step), ["Inspect project", "Build"])
            XCTAssertEqual(items.map(\.status), ["completed", "in_progress"])
        }
        XCTAssertEqual(try AgentPlanning.parse(["todos": .string("- [x] Inspect\n- [ ] Build")]).map(\.status), ["done", "pending"])
        XCTAssertEqual(try AgentPlanning.parse(["plan": .string("1. [x] Inspect\n2. [>] Build\n3. [ ] Check")]).map(\.status), ["done", "in_progress", "pending"])
        XCTAssertEqual(try AgentPlanning.parse(["plan": .array([.string("Inspect")])]).first?.status, "pending")
        for status in ["todo", "not_started", "open", "missing"] {
            XCTAssertEqual(AgentPlanning.canonicalStatus(status), "pending")
        }
        let invalid = await runtime.execute(.init(name: "update_plan", arguments: ["plan": .null]), context: .init(taskID: UUID()))
        XCTAssertFalse(invalid.succeeded)
        XCTAssertTrue(invalid.content.contains(AgentPlanning.example), invalid.content)
    }

    func testEncodedContainersAreDecodedBySchemaWithoutChangingTextArguments() async throws {
        let definitions: [AgentRuntime.ToolDefinition] = [.init(name: "fixture", description: "structured fixture",
            arguments: ["rows": .init(kind: .array), "options": .init(kind: .object), "content": .init(kind: .string)], permission: .readOnly)]
        let runtime = try AgentRuntime.ToolRuntime(providers: [AgentRuntime.ClosureToolProvider(definitions: definitions) { call, _ in
            XCTAssertEqual(call.arguments["rows"], .array([.object(["title": .string("Keep spaces and Unicode α")])]))
            XCTAssertEqual(call.arguments["options"], .object(["enabled": .bool(true)]))
            XCTAssertEqual(call.arguments["content"], .string("{literal: text}"))
            return .success("decoded")
        }])
        let result = await runtime.execute(.init(name: "fixture", arguments: [
            "rows": .string("[{title: Keep spaces and Unicode α}]"), "options": .string("{enabled:true}"),
            "content": .string("{literal: text}")]), context: .init(taskID: UUID()))
        XCTAssertTrue(result.succeeded, result.content)
        XCTAssertNil(AgentStructuredArgument.decode("[{step:A}] trailing"))
        XCTAssertNil(AgentStructuredArgument.decode("{a: 1, a: 2}"))
    }
}

extension AgentRuntimeTests {
    func testTerminalTimeoutAliasesPassUnifiedValidationWithoutANewMaximum() async throws {
        let definition = AgentRuntime.ToolDefinition(name: TerminalToolbox.toolName, description: "timeout fixture",
            arguments: ["timeout_seconds": .init(kind: .integer)], permission: .readOnly)
        for (arguments, expected) in [(["timeout": JSONValue.int(30)], 30),
            (["timeout_ms": .int(1500)], 2), (["timeout": .int(99_999)], 99_999),
            (["timeout_seconds": .int(5), "timeout": .int(90)], 5)] {
            let runtime = try AgentRuntime.ToolRuntime(providers: [AgentRuntime.ClosureToolProvider(definitions: [definition]) { call, _ in
                XCTAssertEqual(call.arguments, ["timeout_seconds": .int(expected)])
                return .success("bounded")
            }])
            let result = await runtime.execute(.init(name: TerminalToolbox.toolName, arguments: arguments), context: .init(taskID: UUID()))
            XCTAssertTrue(result.succeeded, result.content)
        }
    }

    func testArgumentAliasesReachProviderAndCanonicalArgumentsWin() async throws {
        let definition = AgentRuntime.ToolDefinition(name: "fixture", description: "alias fixture", arguments: [
            "path": .init(kind: .string, isRequired: true), "old_string": .init(kind: .string),
            "new_string": .init(kind: .string), "content": .init(kind: .string), "command": .init(kind: .string)], permission: .readOnly)
        let runtime = try AgentRuntime.ToolRuntime(providers: [AgentRuntime.ClosureToolProvider(definitions: [definition]) { call, _ in
            XCTAssertEqual(call.arguments, ["path": .string("safe.txt"), "old_string": .string("old"),
                "new_string": .string("new"), "content": .string("body"), "command": .string("pwd")])
            return .success("canonical")
        }])
        for alias in ["file_path", "filepath", "filename", "file"] {
            let result = await runtime.execute(.init(name: "fixture", arguments: [alias: .string("safe.txt"),
                "old_text": .string("old"), "new_str": .string("new"), "contents": .string("body"), "cmd": .string("pwd")]), context: .init(taskID: UUID()))
            XCTAssertTrue(result.succeeded, result.content)
        }
        let result = await runtime.execute(.init(name: "fixture", arguments: ["path": .string("safe.txt"), "file": .string("other.txt"),
            "old_string": .string("old"), "old_str": .string("ignored"), "new_string": .string("new"),
            "content": .string("body"), "text": .string("ignored"), "command": .string("pwd"), "cmd": .string("ignored")]), context: .init(taskID: UUID()))
        XCTAssertTrue(result.succeeded, result.content)
    }
}


extension AgentPlanningTests {
    func testBlankLinesPlainBulletsAndUnknownStatusesKeepTheUsablePlan() throws {
        let items = try AgentPlanning.parse(["plan": .string("  \n- Inspect\n \t \n* Build\n* [x] Test\n\n")])
        XCTAssertEqual(items.map(\.step), ["Inspect", "Build", "Test"])
        XCTAssertEqual(items.map(\.status), ["pending", "pending", "done"])
        let mixed = try AgentPlanning.parse(["plan": .array([
            .object(["step": .string("Inspect"), "status": .string("completed")]),
            .object(["step": .string("Build"), "status": .string("blocked")]),
            .object(["step": .string("Check"), "status": .string("skipped")])])])
        XCTAssertEqual(mixed.map(\.status), ["done", "pending", "pending"])
    }
}


extension AgentPlanningTests {
    func testActiveFreshnessExcludesApprovalAndStoppedTimeAndSurvivesResume() async throws {
        final class Time: @unchecked Sendable {
            let lock = NSLock()
            var seconds: TimeInterval = 0
            func read() -> TimeInterval { lock.withLock { seconds } }
            func advance(_ delta: TimeInterval) { lock.withLock { seconds += delta } }
        }
        let time = Time()
        let clock = AgentPlanning.ActiveClock(now: { time.read() })
        clock.start()
        var state = AgentRuntime.AgentState(task: "Build")
        state.planningEnabledStorage = true
        AgentPlanning.record(planningResult("update_plan", content: #"[{"step":"Build","status":"in_progress"}]"#), in: &state)
        let store = AgentRuntime.StateStore(state: state, planningClock: clock)
        time.advance(200)
        let early = await store.takePlanFreshnessReminder()
        XCTAssertNil(early)
        let token = UUID()
        clock.suspend(token); time.advance(900); clock.resume(token)
        time.advance(99)
        let waiting = await store.takePlanFreshnessReminder()
        XCTAssertNil(waiting)
        clock.stop(); time.advance(800)
        let saved = await store.snapshot()
        XCTAssertEqual(saved.planActiveSecondsSinceReminderStorage, 299)
        let decoded = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(saved))
        let resumedClock = AgentPlanning.ActiveClock(now: { time.read() })
        resumedClock.start()
        let resumed = AgentRuntime.StateStore(state: decoded, planningClock: resumedClock)
        time.advance(1)
        let reminder = await resumed.takePlanFreshnessReminder()
        XCTAssertEqual(reminder, AgentPlanning.freshnessReminder + "\n" + AgentPlanning.checklist(state))
        let repeated = await resumed.takePlanFreshnessReminder()
        XCTAssertNil(repeated)
        let reset = await resumed.snapshot()
        XCTAssertEqual(reset.planActiveSecondsSinceReminderStorage, 0)
        var old = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(saved)) as? [String: Any])
        old.removeValue(forKey: "planActiveSecondsSinceReminderStorage")
        let legacy = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONSerialization.data(withJSONObject: old))
        XCTAssertNil(legacy.planActiveSecondsSinceReminderStorage)
    }
}


extension AgentPlanningTests {
    func testFirstPlanWithoutCurrentStepGetsOneDurableNudge() throws {
        for startsRunning in [false, true] {
            var state = AgentRuntime.AgentState(task: "Build")
            state.planningEnabledStorage = true
            let content = startsRunning ? #"[{"step":"Build","status":"in_progress"}]"# : #"[{"step":"Build","status":"pending"}]"#
            AgentPlanning.record(planningResult("update_plan", content: content), in: &state)
            state = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
            XCTAssertEqual(AgentPlanning.takeCurrentStepReminder(in: &state), startsRunning ? nil
                : AgentPlanning.currentStepReminder + "\n" + AgentPlanning.checklist(state))
            AgentPlanning.record(planningResult("update_plan", content: #"[{"step":"Build","status":"pending"}]"#), in: &state)
            state = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
            XCTAssertNil(AgentPlanning.takeCurrentStepReminder(in: &state))
        }
    }
}


extension AgentPlanningTests {
    func testFreshnessNoticeKeepsRenderedSubmittedPrefixByteIdentical() throws {
        var state = AgentRuntime.AgentState(task: "Build e\u{301}")
        state.planningEnabledStorage = true
        AgentPlanning.record(planningResult("update_plan", content: #"[{"step":"Build","status":"in_progress"}]"#), in: &state)
        var messages: [Chat.Message] = [.system("Frozen e\u{301}"), .user(state.task), .assistant("Inspecting"), .tool("earlier bytes")]
        let template = "{% for m in messages %}<turn>{{ m.role }}\n{{ m.content }}<end>\n{% endfor %}"
        func render(_ rows: [Chat.Message]) throws -> Data {
            Data(try ChatTemplateRenderer.render(template: template,
                context: ["messages": DefaultMessageGenerator().generate(messages: rows), "add_generation_prompt": false]).utf8)
        }
        let submitted = try render(messages)
        messages += [.assistant("Next"), .tool("fresh result")]
        for _ in 0..<3 { AgentPlanning.record(planningResult("read_file"), in: &state) }
        let notice = try XCTUnwrap(AgentPlanning.takeFreshnessReminder(in: &state))
        AgentMeasuredTranscriptPolicy.appendNotice(notice, to: &messages)
        XCTAssertEqual(try render(messages).prefix(submitted.count), submitted)
        XCTAssertEqual(messages.filter { $0.role == .user }.count, 1)
    }
}

extension AgentPlanningTests {
    func testMissingPlanActiveTimeRepeatsAndSurvivesResumeWithoutCountingApprovalOrPause() async throws {
        final class Time: @unchecked Sendable {
            let lock = NSLock(); var seconds: TimeInterval = 0
            func read() -> TimeInterval { lock.withLock { seconds } }
            func advance(_ delta: TimeInterval) { lock.withLock { seconds += delta } }
        }
        let time = Time(), clock = AgentPlanning.ActiveClock(now: { time.read() })
        var state = AgentRuntime.AgentState(task: "Build")
        state.planningEnabledStorage = true
        let store = AgentRuntime.StateStore(state: state, planningClock: clock)
        clock.start(); time.advance(299)
        let early = await store.takePlanFreshnessReminder(); XCTAssertNil(early)
        let approval = UUID(); clock.suspend(approval); time.advance(900); clock.resume(approval)
        clock.stop(); time.advance(800)
        let saved = await store.snapshot()
        XCTAssertEqual(saved.planActiveSecondsSinceReminderStorage, 299)
        let decoded = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(saved))
        let resumedClock = AgentPlanning.ActiveClock(now: { time.read() })
        let resumed = AgentRuntime.StateStore(state: decoded, planningClock: resumedClock)
        resumedClock.start(); time.advance(1)
        let first = await resumed.takePlanFreshnessReminder(); XCTAssertEqual(first, AgentPlanning.missingPlanReminder)
        let sameBoundary = await resumed.takePlanFreshnessReminder(); XCTAssertNil(sameBoundary)
        time.advance(300)
        let next = await resumed.takePlanFreshnessReminder(); XCTAssertEqual(next, AgentPlanning.missingPlanReminder)
        let after = await resumed.snapshot(); XCTAssertEqual(after.planActiveSecondsSinceReminderStorage, 0)
        XCTAssertEqual(after.missingPlanReminderActionStorage, 0)
    }
}

/// The finish line reads terminal build and test results as well as typed receipts.
final class TerminalVerificationOutputTests: XCTestCase {
    private typealias Output = AgentRuntime.TerminalVerificationOutput

    // The three saved terminal results have identical output before the log path.
    private static let passingUnittest = """
        [exit status 0]
        test_format (test_duration.DurationTests) ... ok
        test_format_rejects_negative (test_duration.DurationTests) ... ok
        test_parse (test_duration.DurationTests) ... ok
        test_parse_rejects_bad_text (test_duration.DurationTests) ... ok
        test_round_trip (test_duration.DurationTests) ... ok

        ----------------------------------------------------------------------
        Ran 5 tests in 0.000s

        OK
        """

    func testPythonRunnerSummaries() {
        XCTAssertEqual(Output.classify(Self.passingUnittest), .init(kind: .test, passed: true))
        XCTAssertEqual(Output.classify("[exit status 1]\nRan 5 tests in 0.000s\n\nFAILED (failures=1, errors=1)"),
                       .init(kind: .test, passed: false))
        XCTAssertEqual(Output.classify("[exit status 0]\n===== 5 passed in 0.12s ====="), .init(kind: .test, passed: true))
        XCTAssertEqual(Output.classify("[exit status 0]\n===== 1 failed, 4 passed, 1 error in 0.12s ====="),
                       .init(kind: .test, passed: false))
        XCTAssertEqual(Output.classify("[exit status 2]\n===== 1 error in 0.12s ====="), .init(kind: .test, passed: false))
        XCTAssertEqual(Output.classify("[exit status 0]\nRan 0 tests in 0.001s\n\nFAILED (errors=1)"),
                       .init(kind: .test, passed: false))
        XCTAssertEqual(Output.classify("[exit status 5]\n===== no tests ran in 0.01s ====="), .init(kind: .test, passed: false))
    }

    func testOtherRunnerSummaries() {
        let runners = [
            ("cargo", "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s",
             "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s"),
            ("go", "ok  \texample.org/calc\t0.002s\nok  \texample.org/util\t(cached)",
             "ok  \texample.org/calc\t0.002s\nFAIL\texample.org/util\t0.002s\nFAIL"),
            ("Jest", "Tests:       2 passed, 2 total", "Tests:       1 failed, 1 passed, 2 total"),
            ("Vitest", "      Tests  3 passed (3)", "      Tests  1 failed | 2 passed (3)"),
            ("Mocha", "  2 passing (11ms)", "  1 passing (11ms)\n  1 failing"),
        ]
        for (runner, passed, failed) in runners {
            XCTAssertEqual(Output.classify("[exit status 0]\n" + passed), .init(kind: .test, passed: true), runner)
            XCTAssertEqual(Output.classify("[exit status 0]\n" + failed), .init(kind: .test, passed: false), runner)
            XCTAssertEqual(Output.classify("[exit status 1]\n" + passed), .init(kind: .test, passed: false), runner)
        }
        XCTAssertEqual(Output.classify("[exit status 1]\nFAIL"), .init(kind: .test, passed: false))
        XCTAssertEqual(Output.classify("[exit status 0]\n      Tests  3 passed (3)\n     Errors  1 error"),
                       .init(kind: .test, passed: false))
    }

    func testListingSnippetsAndZeroTestsDoNotPass() {
        for body in [
            "test_runner.py:Ran 5 tests in 0.000s\nOK", "Ran 5 tests in 0.000s\nOK to proceed", "OK",
            "5 passed in 0.12s of output", "results.txt:5 passed in 0.12s",
            "log: test result: ok. 2 passed; 0 failed", "ok README.md", "docs/FAIL", "output: FAIL",
            "Tests: 2 passed, 2 total (example)", "docs: Tests  3 passed (3)", "  2 passing (11ms) archived",
            "Ran 0 tests in 0.000s\n\nOK", "0 passed in 0.12s",
            "test result: ok. 0 passed; 0 failed", "?   \texample.org/calc\t[no test files]",
            "ok  \texample.org/calc\t0.002s [no tests to run]", "Tests: 0 passed, 0 total",
            "      Tests  no tests", "  0 passing (11ms)", "Executed 0 tests, with 0 failures\n** TEST SUCCEEDED **",
            "results.txt: Executed 3 tests, with 0 failures", "report.txt: ** TEST SUCCEEDED **",
            "Ran 3 tests in 0.000s\n\nOK (skipped=3)", "Errors  1 error",
        ] {
            XCTAssertNil(Output.classify("[exit status 0]\n" + body), body)
        }
    }

    func testPythonFailuresUseTheHarnessCheckVerdict() {
        func check(_ command: String, _ payload: String, failed: Bool) -> Bool? {
            let call = AgentRuntime.ToolCall(name: "terminal", arguments: ["command": .string(command)])
            let result = AgentRuntime.ToolResult(callID: call.id, toolName: call.name, content: payload,
                error: failed ? .providerFailure("exit 1") : nil, startedAt: .now, finishedAt: .now,
                attempt: 1, wasTruncated: false, outcomeKind: failed ? .failed : .succeeded, processMayHaveStarted: true)
            return AgentCheckDiscipline.verdict(call: call, result: result)?.failed
        }
        let pythonFailure = "Ran 2 tests in 0.001s\n\nFAILED (failures=1)"
        XCTAssertEqual(check("swift test", "[exit status 1]\nExecuted 2 tests, with 1 failure", failed: true), true)
        XCTAssertEqual(check("python3 -m unittest -v", "[exit status 1]\n" + pythonFailure, failed: true), true)
        XCTAssertEqual(check("python3 -m unittest -v", "[exit status 0]\n" + pythonFailure, failed: false), true)
        XCTAssertEqual(check("python3 -m unittest -v", Self.passingUnittest, failed: false), false)
        XCTAssertNil(check("python3 -m unittest -v", "[exit status 0]\nRan 0 tests in 0.000s\n\nOK", failed: false))
        XCTAssertNil(check("grep FAILED results.txt", "[exit status 0]\n" + pythonFailure, failed: false))
    }

    func testFinishingAfterUnittestAndCommitRequiresAnotherRunOnlyAfterSourceEdit() async {
        let store = AgentRuntime.StateStore(state: .init(task: "Implement the duration module, run the tests, and commit the changes."))
        let start = Date()
        let code = Data("seconds = 60".utf8)
        _ = await store.recordMutationReceipts([.init(callID: UUID(), relativePath: "duration.py", previousContents: nil,
            resultingContents: code, committedAt: start)])
        for (index, content) in [Self.passingUnittest, "[exit status 0]\n[main abcdef0] Add duration module"].enumerated() {
            let time = start.addingTimeInterval(Double(index + 1))
            _ = await store.record(.init(callID: UUID(), toolName: "terminal", content: content, error: nil,
                startedAt: time, finishedAt: time, attempt: 1, wasTruncated: false))
        }
        var finished = await store.snapshot()
        AgentRuntime.AgentCompletionGate.finish(answer: "Done.", state: &finished)
        XCTAssertFalse(finished.unconfirmedAtFinishStorage?.contains("test") ?? false)

        var edited = await store.recordMutationReceipts([.init(callID: UUID(), relativePath: "duration.py", previousContents: code,
            resultingContents: Data("seconds = 120".utf8), committedAt: start.addingTimeInterval(3))])
        AgentRuntime.AgentCompletionGate.finish(answer: "Done.", state: &edited)
        XCTAssertTrue(edited.unconfirmedAtFinishStorage?.contains("test") ?? false)
    }

    func testSwiftTestAndXCTestSummariesCountAsTestRuns() {
        XCTAssertEqual(Output.classify("[exit status 0] Building for debugging...\nTest Suite 'All tests' passed\n\t Executed 16 tests, with 0 failures (0 unexpected) in 0.01 seconds"),
                       .init(kind: .test, passed: true))
        XCTAssertEqual(Output.classify("[exit status 0] ✔ Test run with 7 tests in 2 suites passed after 0.004 seconds."),
                       .init(kind: .test, passed: true))
        XCTAssertEqual(Output.classify("[exit status 0] ** TEST SUCCEEDED **"), .init(kind: .test, passed: true))
        XCTAssertEqual(Output.classify("[exit status 1] Executed 16 tests, with 2 failures (0 unexpected)"), .init(kind: .test, passed: false))
        XCTAssertEqual(Output.classify("[exit status 1] ✘ Test run with 7 tests in 2 suites failed after 0.01 seconds with 1 issue."),
                       .init(kind: .test, passed: false))
    }

    func testBuildResultsAndCompilerErrors() {
        XCTAssertEqual(Output.classify("[exit status 0] Building for production...\n[29/29] Linking Calculator\nBuild complete! (12.3s)"),
                       .init(kind: .build, passed: true))
        XCTAssertEqual(Output.classify("[exit status 0] ** BUILD SUCCEEDED **"), .init(kind: .build, passed: true))
        XCTAssertEqual(Output.classify("[exit status 1] Compiling CalculatorApp CalculatorView.swift\nerror: cannot find 'model' in scope"),
                       .init(kind: .build, passed: false))
        XCTAssertNil(Output.classify("[exit status 0] A  README.md"), "Unrelated commands say nothing about tests or builds")
        XCTAssertNil(Output.classify("Executed 3 tests, with 0 failures"), "Output without an exit status is not a terminal result")
    }

    func testOnlySourceFilesInvalidateAPassingRun() {
        typealias Gate = AgentRuntime.AgentCompletionGate
        for path in ["Sources/App/View.swift", "Package.swift", "App.xcodeproj/project.pbxproj", "Shaders/Blur.metal"] {
            XCTAssertTrue(Gate.isSourcePath(path), path)
        }
        for path in ["README.md", ".gitignore", "run-calculator.sh", "Calculator.app/Contents/Info.plist", "Calculator.app/Contents/MacOS/Copied.swift"] {
            XCTAssertFalse(Gate.isSourcePath(path), path)
        }
    }

    func testDiskScanIgnoresBuildOutputsAndBundles() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("finish-scan-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        for path in ["Sources/App/View.swift", ".build/debug/Gen.swift", "Calc.app/Contents/Copied.swift", "README.md"] {
            let url = root.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("x".utf8).write(to: url)
        }
        let source = root.appendingPathComponent("Sources/App/View.swift")
        try FileManager.default.setAttributes([.modificationDate: Date(timeIntervalSinceNow: -3600)], ofItemAtPath: source.path)
        let checkpoint = Date(timeIntervalSinceNow: -60)
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.sourceChanged(under: root, after: checkpoint),
                       "New files in .build, an app bundle and README do not count")
        try Data("y".utf8).write(to: source)
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.sourceChanged(under: root, after: checkpoint))
    }
}

extension AgentPlanningTests {
    func testN16ReceiptsAdvanceVisiblePlanAndRejectTextFailedZeroTestAndCompoundClaims() async throws {
        var initial = AgentRuntime.AgentState(task: "Create the calculator")
        initial.planningEnabledStorage = true
        AgentPlanning.record(planningResult("update_plan", content: #"[{"step":"Create README.md","status":"pending"},{"step":"Implement keyboard support","status":"pending"},{"step":"Build","status":"pending"},{"step":"Run tests","status":"pending"},{"step":"Build and launch app","status":"pending"}]"#), in: &initial)
        let store = AgentRuntime.StateStore(state: initial)
        _ = await store.record(planningResult("terminal", content: "Build succeeded. All tests passed. App launched."))
        var state = await store.snapshot()
        XCTAssertTrue(state.tasks.allSatisfy { $0.status == .pending }, "Model-visible prose is not evidence")
        state = await store.recordMutationReceipts([.init(callID: UUID(), relativePath: "README.md", previousContents: nil,
            resultingContents: Data("commands".utf8))])
        XCTAssertEqual(state.tasks.map(\.status), [.done, .pending, .pending, .pending, .pending])
        func command(_ action: String, exit: Int32 = 0, count: Int? = nil) -> AgentRuntime.ToolResult {
            .init(callID: UUID(), toolName: "terminal", content: "command output", error: nil,
                startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
                projectCommandReceipt: .init(commandKind: "swift", action: action, packageManifestPath: "Package.swift",
                    testFilter: nil, processExitStatus: exit, terminationSignal: nil, executedTests: count, passedTests: count),
                providerWasInvoked: true, projectWorkspaceEffect: .unchanged)
        }
        state = await store.record(command("build", exit: 1))
        XCTAssertEqual(state.tasks[2].status, .pending)
        state = await store.record(command("test", count: 0))
        XCTAssertEqual(state.tasks[3].status, .pending)
        state = await store.record(command("build"))
        XCTAssertEqual(state.tasks[2].status, .done)
        XCTAssertEqual(state.tasks[4].status, .pending, "Build alone cannot finish a launch phase")
        state = await store.record(command("test", count: 3))
        XCTAssertEqual(state.tasks[3].status, .done)
        var failedLaunch = planningResult("launch_app", error: .providerFailure("No window"))
        failedLaunch.outcomeKindStorage = .failed
        state = await store.record(failedLaunch)
        XCTAssertEqual(state.tasks[4].status, .pending)
        state = await store.record(planningResult("launch_app"))
        XCTAssertEqual(state.tasks[4].status, .done)
        XCTAssertEqual(state.tasks[1].status, .pending, "A file write cannot prove keyboard support")
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        XCTAssertEqual(restored.tasks, state.tasks, "Visible receipt progress survives Resume")
    }

    func testN16ReceiptProgressReminderWaitsTenActiveMinutesAndFiresOnceAcrossResume() throws {
        var state = AgentRuntime.AgentState(task: "Build")
        state.planningEnabledStorage = true
        AgentPlanning.record(planningResult("update_plan", content: #"[{"step":"Build","status":"in_progress"}]"#), in: &state)
        state.planReceiptProgressStorage = true
        state.planActiveSecondsSinceUpdateStorage = 599
        state.planActionsSinceUpdateStorage = 64
        XCTAssertNil(AgentPlanning.takeFreshnessReminder(in: &state))
        state.planActiveSecondsSinceUpdateStorage = 600
        XCTAssertNotNil(AgentPlanning.takeFreshnessReminder(in: &state))
        var resumed = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        resumed.planActiveSecondsSinceUpdateStorage = 3_600
        XCTAssertNil(AgentPlanning.takeFreshnessReminder(in: &resumed))
        AgentPlanning.record(planningResult("update_plan", content: #"[{"step":"Build","status":"in_progress"}]"#), in: &resumed)
        XCTAssertEqual(resumed.planActiveSecondsSinceUpdateStorage, 0)
        XCTAssertFalse(resumed.planProgressReminderDeliveredStorage ?? true)
    }
}


extension AgentPlanningTests {
    func testN16ReceiptDoesNotCompleteAnotherArtifactWithASuffixMatchingName() {
        var state = AgentRuntime.AgentState(task: "Create OtherREADME.md")
        state.planningEnabledStorage = true
        AgentPlanning.record(planningResult("update_plan", content: #"[{"step":"Create OtherREADME.md","status":"pending"}]"#), in: &state)
        state.mutationReceipts = [.init(callID: UUID(), relativePath: "README.md", previousContents: nil,
            resultingContents: Data("different artifact".utf8))]
        AgentPlanning.reconcileReceipts(in: &state)
        XCTAssertEqual(state.tasks.first?.status, .pending)
    }
}
