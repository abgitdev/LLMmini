import Foundation
import MLXLMCommon
import XCTest

@testable import LLMini

final class CorrectnessEndToEndTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = TestFixtureDirectory.root
            .appendingPathComponent("E2E-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: root,
            withIntermediateDirectories: true
        )
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private let source = """
    struct Board {
        var squares: [Piece?]
    }

    """

    /// Mirrors production: the ledger is fed from the toolbox's commit path,
    /// which never runs for a refused write.
    private func makeToolbox(
        callID: UUID,
        ledger: RunMutationLedger
    ) -> AgentToolbox {
        AgentToolbox(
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
    }

    func testReadThenEditProducesAReceiptAndClosesTheRequirement() async throws {
        try Data(source.utf8).write(to: root.appendingPathComponent("Board.swift"))
        let callID = UUID()
        let ledger = RunMutationLedger()
        let toolbox = makeToolbox(callID: callID, ledger: ledger)

        // 1. Read. The gutter is what makes the edit addressable.
        let page = try await toolbox.dispatch(
            name: "read_file",
            arguments: ["path": .string("Board.swift")]
        )
        XCTAssertTrue(page.contains("1 | struct Board {"), page)

        // 2. Edit, addressed by the numbers the read printed.
        let edit = try await toolbox.dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(2),
                "end_line": .int(2),
                "new_text": .string("    var squares: [Piece?] = []"),
                "expected_first_line": .string("    var squares: [Piece?]"),
            ]
        )
        XCTAssertTrue(edit.hasPrefix("OK:"), edit)

        // 3. No settling: the receipt is written on the commit path, so it
        // exists the instant the tool returns. A detached record would make
        // this assertion flaky and a committed mutation briefly invisible.
        let committed = await ledger.committed(callID)
        XCTAssertTrue(committed)

        var state = AgentRuntime.AgentState(task: "Implement stage 3 and test it")
        var context = state.contextState
        let call = AgentRuntime.ToolCall(
            id: callID,
            name: "replace_file_lines",
            arguments: ["path": .string("Board.swift")]
        )
        context.prepare(call)
        context.record(.init(
            callID: callID,
            toolName: call.name,
            content: edit,
            error: nil,
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false
        ))
        state.contextState = context
        state.mutationReceipts = await ledger.receipts(for: callID)

        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.workspaceMutation)
        )
        XCTAssertTrue(
            try String(
                contentsOf: root.appendingPathComponent("Board.swift"),
                encoding: .utf8
            ).contains("[Piece?] = []")
        )
    }

    func testARefusedWriteLeavesNoProofAndClosesNothing() async throws {
        try Data(source.utf8).write(to: root.appendingPathComponent("Board.swift"))
        let callID = UUID()
        let ledger = RunMutationLedger()
        let toolbox = makeToolbox(callID: callID, ledger: ledger)

        // A stale anchor is exactly what a re-read would have fixed.
        let refused = try await toolbox.dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(2),
                "end_line": .int(2),
                "new_text": .string("    var squares: [Piece?] = []"),
                "expected_first_line": .string("    let squares: [Piece?]"),
            ]
        )
        XCTAssertTrue(refused.hasPrefix("Error:"), refused)

        let committed = await ledger.committed(callID)
        XCTAssertFalse(committed, "nothing was written, so nothing is proven")

        var state = AgentRuntime.AgentState(task: "Implement stage 3 and test it")
        var context = state.contextState
        let call = AgentRuntime.ToolCall(
            id: callID,
            name: "replace_file_lines",
            arguments: ["path": .string("Board.swift")]
        )
        context.prepare(call)
        // Recorded the way the runtime records a provider that did not throw.
        context.record(.init(
            callID: callID,
            toolName: call.name,
            content: "Conflict: file changed while awaiting approval; no edit was written",
            error: nil,
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false
        ))
        state.contextState = context

        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.workspaceMutation)
        )
        AgentTaskBoard.prepare(call: call, state: &state)
        AgentTaskBoard.observe(
            .init(
                callID: callID,
                toolName: call.name,
                content: "Conflict: file changed while awaiting approval",
                error: nil,
                startedAt: .now,
                finishedAt: .now,
                attempt: 1,
                wasTruncated: false
            ),
            state: &state
        )
        XCTAssertNotEqual(
            state.tasks.last?.status,
            .done,
            "A refused code change must not be reported as completed"
        )
        XCTAssertEqual(try String(
            contentsOf: root.appendingPathComponent("Board.swift"),
            encoding: .utf8
        ), source)
    }

    /// The third invariant: evidence belongs to a version of the tree.
    func testATestBeforeAnEditDoesNotSurviveIt() async throws {
        try Data(source.utf8).write(to: root.appendingPathComponent("Board.swift"))
        let callID = UUID()
        let ledger = RunMutationLedger()
        let toolbox = makeToolbox(callID: callID, ledger: ledger)

        var state = AgentRuntime.AgentState(task: "Implement stage 3 and test it")
        var context = state.contextState
        let testCall = AgentRuntime.ToolCall(
            name: "run_project_command",
            arguments: ["action": .string("test")]
        )
        context.prepare(testCall)
        context.record(.init(
            callID: testCall.id,
            toolName: testCall.name,
            content: "Executed 12 tests, 0 failures",
            error: nil,
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false
        ))
        state.contextState = context
        state.verificationReceipts = [
            AgentRuntime.VerificationReceipt(
                requirement: .test,
                revision: state.workspaceRevision,
                toolName: testCall.name,
                action: "test",
                succeeded: true,
                recordedAt: .now,
                callID: testCall.id,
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
                    executedTests: 12,
                    passedTests: 12
                )
            ),
        ]
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.test),
            "the typed test receipt must be valid before the edit"
        )

        let edit = try await toolbox.dispatch(
            name: "replace_file_lines",
            arguments: [
                "path": .string("Board.swift"),
                "start_line": .int(2),
                "end_line": .int(2),
                "new_text": .string("    var squares: [Piece?] = []"),
                "expected_first_line": .string("    var squares: [Piece?]"),
            ]
        )
        XCTAssertTrue(edit.hasPrefix("OK:"), edit)

        let editCall = AgentRuntime.ToolCall(
            id: callID,
            name: "replace_file_lines",
            arguments: ["path": .string("Board.swift")]
        )
        context.prepare(editCall)
        context.record(.init(
            callID: callID,
            toolName: editCall.name,
            content: edit,
            error: nil,
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false
        ))
        state.contextState = context
        let mutationReceipts = await ledger.receipts(for: callID)
        state.mutationReceipts = mutationReceipts
        state.workspaceRevision = state.workspaceRevision.advancing(
            with: mutationReceipts
        )

        let verified = AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
        XCTAssertTrue(verified.contains(.workspaceMutation))
        XCTAssertFalse(
            verified.contains(.test),
            "the edit invalidated the tree those tests described"
        )
    }
}

/// The gate has to hold through the *real* recording path, not only through a
/// hand-built state. `AgentLoop.execute` fills `toolHistory` and the canonical
/// exchange list, and a refused write arrives there indistinguishable from a
/// successful one: `error = nil`, content beginning `Conflict:`.
///
/// A migration fallback used to recover `workspaceMutation` from a mutation
/// tool *name* in `toolHistory`, which re-credited exactly what the receipt
/// refuses. It now applies only to snapshots written before receipts existed.
final class CompletionGateThroughStateStoreTests: XCTestCase {
    private func loop(returning output: String) throws -> AgentRuntime.AgentLoop {
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: "replace_file_lines",
                    description: "Edit",
                    arguments: ["path": .init(kind: .string, isRequired: true)],
                    permission: .workspaceMutation
                ),
            ]
        ) { _, _ in
            if output.hasPrefix("Conflict:") {
                return .conflict(output)
            }
            if output.hasPrefix("Error:") {
                return .failed(output, error: .invalidArguments(output))
            }
            return .success(output)
        }
        return AgentRuntime.AgentLoop(
            toolRuntime: try AgentRuntime.ToolRuntime(providers: [provider]),
            initialState: AgentRuntime.AgentState(
                task: "Implement stage 3 and run the tests"
            )
        )
    }

    func testAConflictRecordedByTheRealStateStoreLeavesTheRequirementOpen() async throws {
        var loop = try loop(
            returning: "Conflict: file changed while awaiting approval; no edit was written"
        )
        let initial = await loop.productionSnapshot()
        let taskID = try XCTUnwrap(initial).id
        let result = await loop.execute(
            .init(
                name: "replace_file_lines",
                arguments: ["path": .string("Sources/Move.swift")]
            ),
            context: .init(taskID: taskID)
        )

        XCTAssertFalse(result.succeeded, "a conflict is not success")
        XCTAssertEqual(result.outcomeKind, .conflict)
        XCTAssertEqual(result.modelVisibleStatus, "conflict")
        let taken = await loop.productionSnapshot()
        let snapshot = try XCTUnwrap(taken)
        XCTAssertFalse(
            snapshot.toolHistory.isEmpty,
            "the fallback's input is present, which is the point of this test"
        )
        XCTAssertTrue(
            snapshot.toolHistory.contains {
                $0.outcomeKind == .conflict && $0.toolName == "replace_file_lines"
            }
        )
        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: snapshot)
                .contains(.workspaceMutation),
            "no receipt, no mutation — whatever toolHistory says"
        )
    }

    func testTheSameRunClosesItOnceAReceiptArrives() async throws {
        var loop = try loop(returning: "OK: file Sources/Move.swift updated")
        let initial = await loop.productionSnapshot()
        let taskID = try XCTUnwrap(initial).id
        let call = AgentRuntime.ToolCall(
            name: "replace_file_lines",
            arguments: ["path": .string("Sources/Move.swift")]
        )
        _ = await loop.execute(call, context: .init(taskID: taskID))
        await loop.recordMutationReceipts([
            MutationReceipt(
                callID: call.id,
                relativePath: "Sources/Move.swift",
                previousContents: Data("before".utf8),
                resultingContents: Data("after".utf8)
            ),
        ])

        let taken = await loop.productionSnapshot()
        let snapshot = try XCTUnwrap(taken)
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: snapshot)
                .contains(.workspaceMutation)
        )
    }

    /// A write that committed byte-identical content ran, but changed nothing.
    func testAByteIdenticalWriteIsNotProgress() async throws {
        var loop = try loop(returning: "OK: wrote 6 bytes to Sources/Move.swift")
        let initial = await loop.productionSnapshot()
        let taskID = try XCTUnwrap(initial).id
        let call = AgentRuntime.ToolCall(
            name: "replace_file_lines",
            arguments: ["path": .string("Sources/Move.swift")]
        )
        _ = await loop.execute(call, context: .init(taskID: taskID))
        await loop.recordMutationReceipts([
            MutationReceipt(
                callID: call.id,
                relativePath: "Sources/Move.swift",
                previousContents: Data("before".utf8),
                resultingContents: Data("before".utf8)
            ),
        ])

        let taken = await loop.productionSnapshot()
        let snapshot = try XCTUnwrap(taken)
        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: snapshot)
                .contains(.workspaceMutation)
        )
    }

    /// A snapshot from before receipts has no proof that bytes landed. The
    /// tool's name is not a substitute; fail closed.
    func testAPreReceiptSnapshotDoesNotRecoverAMutationFromTheToolName() {
        var state = AgentRuntime.AgentState(task: "Fix it and test it")
        var context = state.contextState
        let call = AgentRuntime.ToolCall(name: "edit_file")
        context.prepare(call)
        let result = AgentRuntime.ToolResult(
            callID: call.id,
            toolName: call.name,
            content: "OK: file updated",
            error: nil,
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false
        )
        context.record(result)
        state.contextState = context
        state.toolHistory = [result]
        state.mutationReceiptsStorage = nil

        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.workspaceMutation)
        )
    }
}
