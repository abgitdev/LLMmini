import Foundation
import XCTest
@testable import LLMini

final class ToolOutcomeTests: XCTestCase {
    private func nativeJournalState() throws -> AgentRuntime.AgentState {
        let definitions: [AgentRuntime.ToolDefinition] = [
            .init(name: "get_app_state", description: "Observe app", permission: .computerControl,
                  computerOperation: .observation),
            .init(name: "fixture_observation", description: "Metadata observation", permission: .computerControl,
                  computerOperation: .observation),
            .init(name: "set_value", description: "Set value", permission: .computerControl,
                  computerOperation: .mutation),
            .init(name: "type_text", description: "Type text", permission: .computerControl,
                  computerOperation: .mutation),
        ]
        var state = AgentRuntime.AgentState(task: "Inspect the app and update its text.")
        state.toolCapabilityManifestStorage = try .init(registeredDefinitions: definitions,
            modelVisibleSchemaJSON: "[]", modelVisibleToolNames: definitions.map(\.name),
            permissionProfile: [.computerControl], modelRuntime: .init(format: .mlx,
                packageFormat: .mlxSafetensors, modelKind: .vlm, toolCalling: .declared),
            workspaceRoot: nil, computerTarget: nil, mcpServers: [], projectMemoryEnabled: false,
            computerApp: .init(bundleIdentifier: "com.example.NativeFixture",
                backendIdentifier: ComputerAppBackend.backendIdentifier,
                backendRevision: ComputerAppBackend.backendRevision))
        return state
    }

    func testNativeJournalOmitsArgumentsAndObservationsBeforeAndAfterResultsAndCompaction() async throws {
        let input = "PRIVATE_NATIVE_ARGUMENT_68917"
        let observation = "PRIVATE_NATIVE_AX_RESULT_40761"
        let initial = try nativeJournalState()
        let store = AgentRuntime.StateStore(state: initial)
        var lastState = initial
        for (name, kind) in [("get_app_state", AgentRuntime.ToolOutcomeKind.succeeded),
                             ("set_value", .succeeded), ("type_text", .unknown)] {
            let call = AgentRuntime.ToolCall(name: name, arguments: ["value": .string(input)])
            let prepared = await store.preparingTool(call)
            let preparedJSON = String(decoding: try JSONEncoder().encode(prepared), as: UTF8.self)
            XCTAssertFalse(preparedJSON.contains(input), "Preparation must not persist native arguments")
            XCTAssertEqual(prepared.contextState.exchanges.last?.call.id, call.id)
            let error: AgentRuntime.ToolError? = kind == .unknown ? .unknownOutcome(observation + input) : nil
            let result = AgentRuntime.ToolResult(callID: call.id, toolName: name, content: observation,
                error: error, startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
                outcomeKind: kind, providerWasInvoked: true)
            lastState = await store.record(result)
            let encoded = String(decoding: try JSONEncoder().encode(lastState), as: UTF8.self)
            XCTAssertFalse(encoded.contains(input))
            XCTAssertFalse(encoded.contains(observation))
            XCTAssertEqual(lastState.contextState.exchanges.last?.result?.outcomeKind, kind)
        }
        let summary = AgentContextEngine.canonicalCompactionSummary(for: lastState)
        let compacted = await store.applyCompaction(summary: summary, promptTokens: 64)
        let bytes = try JSONEncoder().encode(compacted)
        let encoded = String(decoding: bytes, as: UTF8.self)
        XCTAssertFalse(encoded.contains(input))
        XCTAssertFalse(encoded.contains(observation))
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: bytes)
        let unknown = try XCTUnwrap(AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: restored))
        XCTAssertEqual(unknown.call.name, "type_text")
        XCTAssertTrue(unknown.call.arguments.isEmpty)
        XCTAssertEqual(unknown.result?.outcomeKind, .unknown)
        XCTAssertEqual(restored.toolCapabilityManifestStorage, initial.toolCapabilityManifestStorage)
    }

    func testInterruptedNativeObservationRendersAsRepeatableFromItsMetadata() async throws {
        for name in ["get_app_state", "fixture_observation"] {
            let store = AgentRuntime.StateStore(state: try nativeJournalState())
            let state = await store.preparingTool(.init(name: name))
            let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self,
                from: JSONEncoder().encode(state))
            XCTAssertNil(AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: restored))
            let mlx = MLXFullHistoryTranscriptPolicy.canonicalMessages(from: restored).map(\.content)
            let gguf = try GGUFAgentTranscriptPolicy.canonicalMessages(from: restored).map(\.content)
            for messages in [mlx, gguf] {
                XCTAssertTrue(messages.contains { $0.contains("You may repeat this read-only call") })
                XCTAssertFalse(messages.contains { $0.contains("side-effecting tool") })
            }
        }
        let store = AgentRuntime.StateStore(state: try nativeJournalState())
        let mutation = await store.preparingTool(.init(name: "set_value", arguments: ["value": .string("private")]))
        XCTAssertNotNil(AgentRuntime.InterruptedToolCallPolicy.firstUnknownSideEffect(in: mutation))
        XCTAssertTrue(MLXFullHistoryTranscriptPolicy.canonicalMessages(from: mutation).contains {
            $0.content.contains("side-effecting tool")
        })
    }

    private actor NativeEntryCounter {
        private(set) var count = 0
        func enter() { count += 1 }
    }

    func testNativeMutationPreservesUnknownAfterCancellationOrProviderTimeoutWithoutRetry() async throws {
        for name in ["set_value", "click"] {
            for cancels in [false, true] {
                let entries = NativeEntryCounter()
                let definition = AgentRuntime.ToolDefinition(name: name, description: "Native effect fixture",
                    permission: .computerControl, timeoutSeconds: cancels ? 30 : 0.1,
                    computerOperation: .mutation)
                let provider = AgentRuntime.ClosureToolProvider(definitions: [definition]) { _, _ in
                    AgentRuntime.ComputerMutationExecutionScope.current?.markNativeEntry()
                    await entries.enter()
                    if !cancels {
                        // A native provider may report its own real timeout;
                        // ToolRuntime does not impose an additional deadline.
                        throw AgentRuntime.ToolError.timedOut(0.1)
                    }
                    try await Task.sleep(for: .seconds(30))
                    return .success("Unexpected completion")
                }
                let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
                let task = Task {
                    await runtime.execute(.init(name: name),
                        context: .init(taskID: UUID(), workspaceRoot: nil, permissionProfile: [.computerControl]),
                        maximumAttempts: 4)
                }
                if cancels {
                    for _ in 0..<500 {
                        if await entries.count > 0 { break }
                        try await Task.sleep(for: .milliseconds(1))
                    }
                    task.cancel()
                }
                let result = await task.value
                XCTAssertEqual(result.outcomeKind, .unknown)
                XCTAssertTrue(result.providerWasInvoked)
                XCTAssertEqual(result.attempt, 1)
                let count = await entries.count
                XCTAssertEqual(count, 1)
                let restored = try roundTrip(result)
                guard case .unknownOutcome = restored.error else {
                    XCTFail("Native effect lost its durable unknown outcome")
                    continue
                }
            }
        }
    }

    func testProviderTimeoutBeforeNativeEntryDoesNotInventAnEffectOrRetry() async throws {
        let entries = NativeEntryCounter()
        let provider = AgentRuntime.ClosureToolProvider(definitions: [
            .init(name: "type_text", description: "Pre-entry fixture", permission: .computerControl,
                  timeoutSeconds: 0.1, computerOperation: .mutation),
        ]) { _, _ in
            await entries.enter()
            // The provider failed before crossing the native mutation boundary.
            throw AgentRuntime.ToolError.timedOut(0.1)
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let result = await runtime.execute(.init(name: "type_text"), context: .init(taskID: UUID()), maximumAttempts: 4)
        XCTAssertEqual(result.outcomeKind, .timedOut)
        XCTAssertEqual(result.attempt, 1)
        let count = await entries.count
        XCTAssertEqual(count, 1)
    }

    private func roundTrip(_ result: AgentRuntime.ToolResult) throws -> AgentRuntime.ToolResult {
        let data = try JSONEncoder().encode(result)
        return try JSONDecoder().decode(AgentRuntime.ToolResult.self, from: data)
    }

    private func boardStatus(
        for result: AgentRuntime.ToolResult,
        receipts: [MutationReceipt] = []
    ) -> AgentRuntime.TaskStatus {
        var state = AgentRuntime.AgentState(task: "Implement stage 3")
        state.mutationReceipts = receipts
        AgentTaskBoard.prepare(call: .init(id: result.callID, name: result.toolName), state: &state)
        AgentTaskBoard.observe(result, state: &state)
        return state.tasks.last?.status ?? .pending
    }

    func testConflictIsNeverSucceededAndProjectsEverywhere() throws {
        let callID = UUID()
        let result = AgentRuntime.ToolResult(
            callID: callID,
            toolName: "replace_file_lines",
            content: "Conflict: file changed while awaiting approval; no edit was written",
            error: .conflict("Conflict: file changed"),
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .conflict
        )
        XCTAssertFalse(result.succeeded)
        XCTAssertEqual(result.outcomeKind, .conflict)
        XCTAssertEqual(result.modelVisibleStatus, "conflict")
        XCTAssertTrue(
            AgentContextEngine.modelObservation(for: result).contains("status=conflict")
        )
        XCTAssertEqual(
            ToolActivityPresentation.make(
                toolName: result.toolName,
                summary: "Move.swift",
                result: result.content,
                outcomeKind: result.outcomeKind
            ).result,
            "conflict"
        )
        XCTAssertEqual(boardStatus(for: result), .blocked)
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(
                for: .init(id: callID, name: result.toolName),
                result: result,
                committedMutation: false
            ),
            []
        )
        let decoded = try roundTrip(result)
        XCTAssertEqual(decoded.outcomeKind, .conflict)
        XCTAssertFalse(decoded.succeeded)
    }

    func testSideEffectFlagDistinguishesPreWriteFailures() {
        XCTAssertTrue(AgentRuntime.ToolOutcomeKind.succeeded.mayHaveProducedSideEffect)
        XCTAssertTrue(AgentRuntime.ToolOutcomeKind.failed.mayHaveProducedSideEffect)
        XCTAssertTrue(AgentRuntime.ToolOutcomeKind.timedOut.mayHaveProducedSideEffect)
        XCTAssertTrue(AgentRuntime.ToolOutcomeKind.cancelled.mayHaveProducedSideEffect)
        XCTAssertTrue(AgentRuntime.ToolOutcomeKind.unknown.mayHaveProducedSideEffect)
        XCTAssertFalse(AgentRuntime.ToolOutcomeKind.conflict.mayHaveProducedSideEffect)
        XCTAssertFalse(AgentRuntime.ToolOutcomeKind.declined.mayHaveProducedSideEffect)
        XCTAssertFalse(AgentRuntime.ToolOutcomeKind.policyRejected.mayHaveProducedSideEffect)
    }

    func testWriteErrorIsFailedNotSaved() {
        let result = AgentRuntime.ToolResult(
            callID: UUID(),
            toolName: "write_file",
            content: "Write error: disk full",
            error: .providerFailure("disk full"),
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .failed
        )
        XCTAssertFalse(result.succeeded)
        XCTAssertEqual(result.modelVisibleStatus, "failed")
        XCTAssertEqual(
            ToolActivityPresentation.make(
                toolName: "write_file",
                summary: "A.swift",
                result: result.content,
                outcomeKind: .failed
            ).result,
            "failed"
        )
    }

    func testGitConflictUsesConflictKind() {
        let result = AgentRuntime.ToolResult(
            callID: UUID(),
            toolName: "git_restore",
            content: "Conflict: path changed while awaiting approval; Git was not run",
            error: .conflict("Conflict: path changed"),
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .conflict
        )
        XCTAssertEqual(result.outcomeKind, .conflict)
        XCTAssertEqual(
            ToolActivityPresentation.make(
                toolName: "git_restore",
                summary: "restore",
                result: result.content,
                outcomeKind: .conflict
            ).result,
            "conflict"
        )
        XCTAssertEqual(boardStatus(for: result), .blocked)
    }

    func testSafeShellNonZeroIsFailed() {
        let result = AgentRuntime.ToolResult(
            callID: UUID(),
            toolName: "run_command",
            content: "Error: exit status 1",
            error: .providerFailure("exit status 1"),
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .failed
        )
        XCTAssertFalse(result.succeeded)
        XCTAssertTrue(
            AgentContextEngine.modelObservation(for: result).contains("status=failed")
        )
        XCTAssertEqual(boardStatus(for: result), .blocked)
    }

    func testProjectCommandNonZeroIsFailedAndDoesNotCloseTest() {
        let callID = UUID()
        let result = AgentRuntime.ToolResult(
            callID: callID,
            toolName: "run_project_command",
            content: "Error: exit status 65",
            error: .providerFailure("exit status 65"),
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .failed
        )
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(
                for: .init(
                    id: callID,
                    name: "run_project_command",
                    arguments: ["action": .string("test")]
                ),
                result: result,
                committedMutation: false
            ),
            []
        )
    }

    func testMCPDeniedIsDeclined() {
        let result = AgentRuntime.ToolResult(
            callID: UUID(),
            toolName: "mcp_tool",
            content: "Denied: MCP tool call was not approved",
            error: .permissionDenied("Denied: MCP tool call was not approved"),
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .declined
        )
        XCTAssertEqual(result.outcomeKind, .declined)
        XCTAssertEqual(result.modelVisibleStatus, "declined")
        XCTAssertFalse(result.succeeded)
    }

    func testCancellationAndProviderReportedTimeoutAreTyped() async throws {
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(name: "slow", description: "Slow", permission: .readOnly, timeoutSeconds: 0.1),
            ]
        ) { _, _ in
            throw AgentRuntime.ToolError.timedOut(0.1)
        }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])
        let timedOut = await runtime.execute(
            .init(name: "slow"),
            context: .init(taskID: UUID())
        )
        XCTAssertEqual(timedOut.outcomeKind, .timedOut)
        XCTAssertFalse(timedOut.succeeded)

        let cancellable = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(name: "hang", description: "Hang", permission: .readOnly),
            ]
        ) { _, _ in
            try await Task.sleep(nanoseconds: 30_000_000_000)
            return .success("nope")
        }
        let cancelRuntime = try AgentRuntime.ToolRuntime(providers: [cancellable])
        let task = Task {
            await cancelRuntime.execute(
                .init(name: "hang"),
                context: .init(taskID: UUID())
            )
        }
        task.cancel()
        let cancelled = await task.value
        XCTAssertEqual(cancelled.outcomeKind, .cancelled)
        XCTAssertFalse(cancelled.succeeded)
    }

    func testRealToolboxConflictIsTyped() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("OutcomeConflict-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("Note.swift")
        try Data("line one\nline two\n".utf8).write(to: url)
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in
                try? Data("changed\n".utf8).write(to: url)
                return true
            },
            onEvent: { _, _, _, _ in }
        )
        let outcome = try await toolbox.typedDispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Note.swift"),
                "start_line": .int(1),
                "end_line": .int(1),
                "new_text": .string("edited\n"),
                "expected_first_line": .string("line one"),
            ]
        )
        XCTAssertEqual(outcome.kind, .conflict)
        XCTAssertFalse(outcome.succeeded)
        XCTAssertTrue(outcome.payload.hasPrefix("Conflict:"))
    }

    func testRealCommittedWriteAndIdenticalWrite() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("OutcomeWrite-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("A.swift")
        let original = Data("hello\n".utf8)
        try original.write(to: url)
        let ledger = RunMutationLedger()
        let callID = UUID()
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in },
            onFileCheckpoint: { path, previous, resulting in
                await ledger.record(MutationReceipt(
                    callID: callID,
                    relativePath: path,
                    previousContents: previous,
                    resultingContents: resulting
                ))
            }
        )
        let changed = try await ToolMutationPresentationContext.withCall(
            identifier: callID,
            toolName: "write_file"
        ) {
            try await toolbox.typedDispatch(
                name: "write_file",
                arguments: [
                    "path": .string("A.swift"),
                    "content": .string("hello world\n"),
                ]
            )
        }
        XCTAssertEqual(changed.kind, .succeeded)
        let didCommit = await ledger.committed(callID)
        XCTAssertTrue(didCommit)
        let receipts = await ledger.receipts(for: callID)
        XCTAssertEqual(receipts.first?.changedContents, true)

        let sameCall = UUID()
        let sameToolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in },
            onFileCheckpoint: { path, previous, resulting in
                await ledger.record(MutationReceipt(
                    callID: sameCall,
                    relativePath: path,
                    previousContents: previous,
                    resultingContents: resulting
                ))
            }
        )
        let identical = try await ToolMutationPresentationContext.withCall(
            identifier: sameCall,
            toolName: "write_file"
        ) {
            try await sameToolbox.typedDispatch(
                name: "write_file",
                arguments: [
                    "path": .string("A.swift"),
                    "content": .string("hello world\n"),
                ]
            )
        }
        XCTAssertEqual(identical.kind, .succeeded)
        let identicalReceipts = await ledger.receipts(for: sameCall)
        XCTAssertTrue(identicalReceipts.isEmpty, "No file was rewritten or checkpointed")
        var state = AgentRuntime.AgentState(task: "Implement stage 3")
        state.mutationReceipts = identicalReceipts
        XCTAssertFalse(state.committedMutation(for: sameCall))
    }

    func testCheckpointSaveFailureDoesNotChangeCommittedFileResult() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("OutcomeUnknown-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("hello\n".utf8).write(to: root.appendingPathComponent("A.swift"))
        struct SaveFailed: Error {}
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in },
            onFileCheckpoint: { _, _, _ in throw SaveFailed() }
        )
        let outcome = try await toolbox.typedDispatch(
            name: "write_file",
            arguments: [
                "path": .string("A.swift"),
                "content": .string("hello world\n"),
            ]
        )
        XCTAssertEqual(outcome.kind, .succeeded)
        XCTAssertTrue(outcome.succeeded)
        XCTAssertTrue(outcome.payload.hasPrefix("OK: wrote"), outcome.payload)
        XCTAssertEqual(
            try String(contentsOf: root.appendingPathComponent("A.swift"), encoding: .utf8),
            "hello world\n"
        )
    }

    func testLegacySnapshotWithoutKindStillDecodes() throws {
        struct Legacy: Codable {
            let callID: UUID
            let toolName: String
            let content: String
            let error: AgentRuntime.ToolError?
            let startedAt: Date
            let finishedAt: Date
            let attempt: Int
            let wasTruncated: Bool
        }
        let legacy = Legacy(
            callID: UUID(),
            toolName: "read_file",
            content: "ok",
            error: nil,
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false
        )
        let data = try JSONEncoder().encode(legacy)
        let decoded = try JSONDecoder().decode(AgentRuntime.ToolResult.self, from: data)
        XCTAssertNil(decoded.outcomeKindStorage)
        XCTAssertEqual(decoded.outcomeKind, .succeeded)
    }
}
