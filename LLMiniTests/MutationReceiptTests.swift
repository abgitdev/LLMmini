import Foundation
import MLXLMCommon
import XCTest

@testable import LLMini

final class MutationReceiptTests: XCTestCase {
    private func result(
        _ toolName: String,
        callID: UUID,
        content: String,
        error: AgentRuntime.ToolError? = nil
    ) -> AgentRuntime.ToolResult {
        AgentRuntime.ToolResult(
            callID: callID,
            toolName: toolName,
            content: content,
            error: error,
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false
        )
    }

    func testAConflictIsNotAMutationEvenThoughItSucceeded() {
        let callID = UUID()
        let conflict = AgentRuntime.ToolResult(
            callID: callID,
            toolName: "replace_file_lines",
            content: "Conflict: file changed while awaiting approval; no edit was written",
            error: .conflict("Conflict: file changed while awaiting approval; no edit was written"),
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false,
            outcomeKind: .conflict
        )
        XCTAssertFalse(conflict.succeeded, "a conflict is not success")
        XCTAssertEqual(conflict.modelVisibleStatus, "conflict")
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(
                for: .init(id: callID, name: "replace_file_lines"),
                result: conflict,
                committedMutation: false
            ),
            [],
            "a refused write must not close workspaceMutation"
        )
    }

    func testACommittedWriteClosesTheRequirement() {
        let callID = UUID()
        let ok = result(
            "replace_file_lines",
            callID: callID,
            content: "OK: file Sources/Move.swift updated"
        )
        XCTAssertEqual(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(
                for: .init(id: callID, name: "replace_file_lines"),
                result: ok,
                committedMutation: true
            ),
            [.workspaceMutation]
        )
    }

    func testAReceiptRecordsWhatActuallyLanded() {
        let callID = UUID()
        let created = MutationReceipt(
            callID: callID,
            relativePath: "New.swift",
            previousContents: nil,
            resultingContents: Data("body".utf8)
        )
        XCTAssertTrue(created.createdFile)
        XCTAssertTrue(created.changedContents)
        XCTAssertEqual(created.resultingBytes, 4)

        let noop = MutationReceipt(
            callID: callID,
            relativePath: "Same.swift",
            previousContents: Data("body".utf8),
            resultingContents: Data("body".utf8)
        )
        XCTAssertFalse(noop.createdFile)
        XCTAssertFalse(
            noop.changedContents,
            "a byte-identical write committed, but it is not progress"
        )
    }

    func testTheLedgerAttributesReceiptsToTheirCall() async {
        let ledger = RunMutationLedger()
        let mine = UUID()
        let other = UUID()
        await ledger.record(MutationReceipt(
            callID: mine,
            relativePath: "A.swift",
            previousContents: nil,
            resultingContents: Data("x".utf8)
        ))
        var committed = await ledger.committed(mine)
        XCTAssertTrue(committed)
        committed = await ledger.committed(other)
        XCTAssertFalse(committed)
        let count = await ledger.receipts(for: mine).count
        XCTAssertEqual(count, 1)
    }

    func testRunNetMutationReportsAChangedPath() {
        let before = Data("A".utf8)
        let after = Data("B".utf8)
        let snapshot = RunNetMutationSnapshot(receipts: [
            MutationReceipt(
                callID: UUID(),
                relativePath: "Sources/Move.swift",
                previousContents: before,
                resultingContents: after
            ),
        ])

        XCTAssertTrue(snapshot.hasChanges)
        XCTAssertEqual(snapshot.changedPaths, ["Sources/Move.swift"])
        XCTAssertEqual(snapshot.paths.count, 1)
        XCTAssertEqual(
            snapshot.paths[0].baselineDigest,
            MutationReceipt.digest(before)
        )
        XCTAssertEqual(
            snapshot.paths[0].resultingDigest,
            MutationReceipt.digest(after)
        )
        XCTAssertTrue(snapshot.paths[0].changedContents)
    }

    func testRunNetMutationDoesNotCountARevert() {
        let original = Data("A".utf8)
        let changed = Data("B".utf8)
        let snapshot = RunNetMutationSnapshot(receipts: [
            MutationReceipt(
                callID: UUID(),
                relativePath: "Sources/Move.swift",
                previousContents: original,
                resultingContents: changed
            ),
            MutationReceipt(
                callID: UUID(),
                relativePath: "Sources/Move.swift",
                previousContents: changed,
                resultingContents: original
            ),
        ])

        XCTAssertFalse(snapshot.hasChanges)
        XCTAssertEqual(snapshot.changedPaths, [])
        XCTAssertEqual(snapshot.paths.count, 1)
        XCTAssertEqual(
            snapshot.paths[0].baselineDigest,
            MutationReceipt.digest(original)
        )
        XCTAssertEqual(
            snapshot.paths[0].resultingDigest,
            MutationReceipt.digest(original)
        )
        XCTAssertFalse(snapshot.paths[0].changedContents)
    }

    func testRunNetMutationPathsHaveStablePathOrdering() {
        let receipts = [
            MutationReceipt(
                callID: UUID(),
                relativePath: "Sources/Zeta.swift",
                previousContents: Data("z0".utf8),
                resultingContents: Data("z1".utf8)
            ),
            MutationReceipt(
                callID: UUID(),
                relativePath: "Sources/Alpha.swift",
                previousContents: Data("a0".utf8),
                resultingContents: Data("a1".utf8)
            ),
            MutationReceipt(
                callID: UUID(),
                relativePath: "Sources/Middle.swift",
                previousContents: Data("m0".utf8),
                resultingContents: Data("m1".utf8)
            ),
        ]
        let snapshot = RunNetMutationSnapshot(receipts: receipts)

        let expected = [
            "Sources/Alpha.swift",
            "Sources/Middle.swift",
            "Sources/Zeta.swift",
        ]
        XCTAssertEqual(snapshot.paths.map(\.relativePath), expected)
        XCTAssertEqual(snapshot.changedPaths, expected)
    }

    /// The whole point, end to end over durable state: a run whose only
    /// mutations were refused must not report a mutation.
    func testARunOfNothingButConflictsNeverClosesTheRequirement() {
        var state = AgentRuntime.AgentState(task: "Implement stage 3")
        var context = state.contextState
        for _ in 0..<2 {
            let call = AgentRuntime.ToolCall(
                name: "replace_file_lines",
                arguments: ["path": .string("Sources/Move.swift")]
            )
            context.prepare(call)
            context.record(.init(
                callID: call.id,
                toolName: call.name,
                content: "Conflict: file changed while awaiting approval",
                error: nil,
                startedAt: .now,
                finishedAt: .now,
                attempt: 1,
                wasTruncated: false
            ))
        }
        state.contextState = context

        XCTAssertFalse(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.workspaceMutation)
        )
    }
}

/// Verified requirements were accumulated with `formUnion` and never bound to a
/// version of the workspace. A test that passed before an edit therefore kept
/// closing the run afterwards — the completion evidence was monotonic while the
/// thing it described was not.
final class VerificationInvalidationTests: XCTestCase {
    private func verificationReceipt(
        revision: AgentRuntime.WorkspaceRevision
    ) -> AgentRuntime.VerificationReceipt {
        AgentRuntime.VerificationReceipt(
            requirement: .test,
            revision: revision,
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
                executedTests: 12,
                passedTests: 12
            )
        )
    }

    private func exchange(
        _ name: String,
        arguments: [String: JSONValue] = [:],
        content: String,
        into context: inout AgentRuntime.AgentContextState
    ) -> AgentRuntime.ToolCall {
        let call = AgentRuntime.ToolCall(name: name, arguments: arguments)
        context.prepare(call)
        context.record(.init(
            callID: call.id,
            toolName: call.name,
            content: content,
            error: nil,
            startedAt: .now,
            finishedAt: .now,
            attempt: 1,
            wasTruncated: false
        ))
        return call
    }

    func testATestFromBeforeAnEditNoLongerClosesTheRun() {
        var state = AgentRuntime.AgentState(task: "Fix the castling rook file")
        var context = state.contextState
        _ = exchange(
            "run_project_command",
            arguments: ["action": .string("test")],
            content: "Executed 12 tests, 0 failures",
            into: &context
        )
        state.contextState = context
        state.verificationReceipts = [
            verificationReceipt(revision: state.workspaceRevision),
        ]
        XCTAssertTrue(
            AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state)
                .contains(.test),
            "the typed receipt must be valid before the edit"
        )
        let edit = exchange(
            "replace_file_lines",
            arguments: ["path": .string("Sources/Move.swift")],
            content: "OK: file Sources/Move.swift updated",
            into: &context
        )
        state.contextState = context
        let mutationReceipts = [MutationReceipt(
            callID: edit.id,
            relativePath: "Sources/Move.swift",
            previousContents: Data("before".utf8),
            resultingContents: Data("after".utf8)
        )]
        state.mutationReceipts = mutationReceipts
        state.workspaceRevision = state.workspaceRevision.advancing(
            with: mutationReceipts
        )

        let verified = AgentRuntime.AgentCompletionGate
            .verifiedRequirements(in: state)
        XCTAssertTrue(verified.contains(.workspaceMutation))
        XCTAssertFalse(
            verified.contains(.test),
            "the edit invalidated the tree that test described"
        )
    }

    func testATestAfterTheEditDoesCloseIt() {
        var state = AgentRuntime.AgentState(task: "Fix the castling rook file")
        var context = state.contextState
        let edit = exchange(
            "replace_file_lines",
            arguments: ["path": .string("Sources/Move.swift")],
            content: "OK: file Sources/Move.swift updated",
            into: &context
        )
        _ = exchange(
            "run_project_command",
            arguments: ["action": .string("test")],
            content: "Executed 12 tests, 0 failures",
            into: &context
        )
        state.contextState = context
        let mutationReceipts = [MutationReceipt(
            callID: edit.id,
            relativePath: "Sources/Move.swift",
            previousContents: Data("before".utf8),
            resultingContents: Data("after".utf8)
        )]
        state.mutationReceipts = mutationReceipts
        state.workspaceRevision = state.workspaceRevision.advancing(
            with: mutationReceipts
        )
        state.verificationReceipts = [
            verificationReceipt(revision: state.workspaceRevision),
        ]

        let verified = AgentRuntime.AgentCompletionGate
            .verifiedRequirements(in: state)
        XCTAssertTrue(verified.contains(.workspaceMutation))
        XCTAssertTrue(verified.contains(.test))
    }

    /// A refused write changed nothing, so it must not reopen a valid test
    /// either. Only committed bytes invalidate evidence.
    func testARefusedWriteDoesNotInvalidateAValidTest() {
        var state = AgentRuntime.AgentState(task: "Fix the castling rook file")
        var context = state.contextState
        _ = exchange(
            "run_project_command",
            arguments: ["action": .string("test")],
            content: "Executed 12 tests, 0 failures",
            into: &context
        )
        _ = exchange(
            "replace_file_lines",
            arguments: ["path": .string("Sources/Move.swift")],
            content: "Conflict: file changed while awaiting approval",
            into: &context
        )
        state.contextState = context
        state.verificationReceipts = [
            verificationReceipt(revision: state.workspaceRevision),
        ]

        let verified = AgentRuntime.AgentCompletionGate
            .verifiedRequirements(in: state)
        XCTAssertTrue(verified.contains(.test))
        XCTAssertFalse(verified.contains(.workspaceMutation))
    }
}

final class MutationReceiptTaskBindingTests: XCTestCase {
    func testAReceiptCompletesItsOwnNodeNotTheLastBlockedTask() async throws {
        let provider = AgentRuntime.ClosureToolProvider(
            definitions: [
                .init(
                    name: "replace_file_lines",
                    description: "Edit",
                    permission: .workspaceMutation
                ),
            ]
        ) { _, _ in .success("OK: file updated") }
        let loop = AgentRuntime.AgentLoop(
            toolRuntime: try AgentRuntime.ToolRuntime(providers: [provider]),
            initialState: AgentRuntime.AgentState(task: "Fix it")
        )
        let context = AgentRuntime.ToolExecutionContext(
            taskID: (await loop.productionSnapshot())!.id
        )
        let first = AgentRuntime.ToolCall(name: "replace_file_lines")
        let second = AgentRuntime.ToolCall(name: "replace_file_lines")
        _ = await loop.execute(first, context: context)
        _ = await loop.execute(second, context: context)
        var state = await loop.productionSnapshot()
        XCTAssertEqual(state?.tasks.map(\.status), [.blocked, .blocked])
        XCTAssertEqual(state?.tasks[0].callID, first.id)
        XCTAssertEqual(state?.tasks[1].callID, second.id)

        await loop.recordMutationReceipts([
            MutationReceipt(
                callID: first.id,
                relativePath: "A.swift",
                previousContents: Data("a".utf8),
                resultingContents: Data("b".utf8)
            ),
        ])
        state = await loop.productionSnapshot()
        XCTAssertEqual(state?.tasks[0].status, .done)
        XCTAssertEqual(state?.tasks[1].status, .blocked)
    }
}


extension MutationReceiptTests {
    func testNowCountsUniqueCommittedFilesAndExcludesNoOpsAndRevertedEdits() {
        let original = Data("old".utf8), changed = Data("new".utf8)
        var receipts = [MutationReceipt(callID: UUID(), relativePath: "New.swift", previousContents: nil, resultingContents: original),
            MutationReceipt(callID: UUID(), relativePath: "New.swift", previousContents: original, resultingContents: changed),
            MutationReceipt(callID: UUID(), relativePath: "Edited.swift", previousContents: original, resultingContents: changed),
            MutationReceipt(callID: UUID(), relativePath: "Unchanged.swift", previousContents: original, resultingContents: original)]
        XCTAssertEqual(RunActivityPresentation.fileCounts(receipts).created, 1)
        XCTAssertEqual(RunActivityPresentation.fileCounts(receipts).edited, 1)
        receipts.append(.init(callID: UUID(), relativePath: "Edited.swift", previousContents: changed, resultingContents: original))
        XCTAssertEqual(RunActivityPresentation.fileCounts(receipts).edited, 0)
        XCTAssertEqual(RunActivityPresentation.fileCounts([]).created, 0)
    }
}


extension MutationReceiptTests {
    @MainActor func testNowMergesTerminalCheckpointsWithoutDoubleCountingOrOtherRuns() {
        var state = AgentRuntime.AgentState(task: "Build")
        let thread = ChatThread()
        state.mutationReceipts = [.init(callID: UUID(), relativePath: "New.swift", previousContents: nil, resultingContents: Data("new".utf8))]
        thread.fileCheckpoints = [
            .init(runIdentifier: state.id, relativePath: "New.swift", changeKind: .created, resultingSHA256: "new"),
            .init(runIdentifier: state.id, relativePath: "Terminal.swift", changeKind: .created, resultingSHA256: "new"),
            .init(runIdentifier: state.id, relativePath: "Edited.swift", changeKind: .modified, previousSHA256: "old", resultingSHA256: "new"),
            .init(runIdentifier: UUID(), relativePath: "Other.swift", changeKind: .created, resultingSHA256: "new")]
        let counts = RunActivityPresentation.fileCounts(state, thread: thread)
        XCTAssertEqual(counts.created, 2); XCTAssertEqual(counts.edited, 1)
    }
}
