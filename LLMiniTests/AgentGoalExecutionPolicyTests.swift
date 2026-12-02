import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

final class AgentGoalExecutionPolicyTests: XCTestCase {
    private let date = Date(timeIntervalSinceReferenceDate: 1_000)
    private let hashA = String(repeating: "a", count: 64)
    private let hashB = String(repeating: "b", count: 64)

    private func state(command: AgentTaskContract.ProjectCommand? = nil) throws -> AgentRuntime.AgentState {
        var state = AgentRuntime.AgentState(task: "Check the reviewed requirements")
        state.taskContract = try AgentTaskContract(requiredProjectCommand: command,
            requiredFileContents: [.init(path: "Sources/Feature.swift", expectedText: "expected change")],
            goalPolicy: .defaultPolicy)
        try state.admitGoal(at: date)
        return state
    }

    private func fileReceipt(
        _ state: AgentRuntime.AgentState,
        hash: String? = nil,
        status: AgentFileContentReceipt.Status = .matched,
        at: Date? = nil
    ) throws -> AgentFileContentReceipt {
        .init(runID: state.id, criterion: try XCTUnwrap(state.taskContract?.requiredFileContents?.first),
            revision: state.workspaceRevision, checkedAt: at ?? date,
            status: status, contentSHA256: hash ?? hashA)
    }

    private func read(
        path: String = "Sources/Feature.swift",
        content: String = "[Sources/Feature.swift · lines 1-1]\n1 | existing code\n[End of file]",
        id: UUID = UUID(),
        at: Date? = nil,
        arguments: [String: JSONValue]? = nil,
        providerWasInvoked: Bool = true,
        error: AgentRuntime.ToolError? = nil,
        resultID: UUID? = nil,
        resultName: String = "read_file"
    ) -> AgentRuntime.DurableToolExchange {
        let now = at ?? date
        let call = AgentRuntime.ToolCall(id: id, name: "read_file", arguments: arguments ?? ["path": .string(path)])
        let result = AgentRuntime.ToolResult(callID: resultID ?? id, toolName: resultName,
            content: content, error: error, startedAt: now, finishedAt: now,
            attempt: 1, wasTruncated: false, providerWasInvoked: providerWasInvoked)
        return .init(call: call, result: result, startedAt: now)
    }

    private func replacingReads(
        _ original: AgentRuntime.AgentState,
        with exchanges: [AgentRuntime.DurableToolExchange]
    ) -> AgentRuntime.AgentState {
        var state = original
        var context = state.contextState
        context.exchanges = exchanges
        state.contextState = context
        return state
    }

    private func commandReceipt(
        _ state: AgentRuntime.AgentState,
        action: String = "build",
        observation: AgentRuntime.WorkspaceVerificationObservation? = .complete(fingerprint: "tree-a", entryCount: 2),
        passing: Bool = true
    ) -> AgentRuntime.VerificationReceipt {
        let command = AgentRuntime.ProjectCommandReceipt(commandKind: "swift", action: action,
            packageManifestPath: "Package.swift", testFilter: nil, configuration: "debug",
            processExitStatus: passing ? 0 : 1, terminationSignal: nil,
            executedTests: action == "test" ? 2 : nil, passedTests: action == "test" ? (passing ? 2 : 1) : nil,
            workspaceEffect: .unchanged)
        return .init(requirement: action == "test" ? .test : .build,
            revision: state.workspaceRevision, toolName: "run_project_command", action: action,
            succeeded: true, recordedAt: date, callID: UUID(),
            workspaceObservation: observation, projectCommandReceipt: command)
    }

    func testFingerprintIgnoresIDsDatesCountersTaskboardAndModelProse() throws {
        let first = replacingReads(try state(), with: [read()])
        var second = replacingReads(first, with: [read(at: date.addingTimeInterval(20))])
        second.currentStep = 12
        second.dispatchedActionCount = 19
        second.updatedAt = date.addingTimeInterval(30)
        second.progressSummary = "I will finish now"
        second.finalAnswer = "All edits and tests are complete"
        second.tasks = [.init(title: "A fresh model-generated task", status: .done, callID: UUID())]
        second.noteDiagnostic("A timestamped controller update")
        var progress = try XCTUnwrap(second.goalProgress)
        XCTAssertTrue(progress.reserveAttempt(at: date))
        XCTAssertTrue(progress.reserveStep(at: date))
        second.goalProgress = progress
        let lhs = AgentGoalExecutionPolicy.evaluate(first)
        let rhs = AgentGoalExecutionPolicy.evaluate(second)
        XCTAssertEqual(lhs.signature, rhs.signature)
        XCTAssertEqual(lhs.satisfied, rhs.satisfied)
        XCTAssertEqual(lhs.summary, rhs.summary)
    }

    func testRepeatedCurrentFileDigestIsStableAcrossCheckTimes() throws {
        var first = try state()
        first.fileContentReceipts = [try fileReceipt(first)]
        var second = first
        second.fileContentReceipts = [try fileReceipt(second, at: date.addingTimeInterval(20))]
        XCTAssertTrue(AgentGoalExecutionPolicy.evaluate(first).satisfied)
        XCTAssertEqual(AgentGoalExecutionPolicy.evaluate(first).signature,
            AgentGoalExecutionPolicy.evaluate(second).signature)
    }

    func testChangedCurrentFileContentChangesFactsAndReopensCriterion() throws {
        var matched = try state()
        matched.fileContentReceipts = [try fileReceipt(matched)]
        var edited = matched
        edited.fileContentReceipts = [try fileReceipt(edited, hash: hashB, status: .notMatched)]
        XCTAssertTrue(AgentGoalExecutionPolicy.evaluate(matched).satisfied)
        XCTAssertFalse(AgentGoalExecutionPolicy.evaluate(edited).satisfied)
        XCTAssertNotEqual(AgentGoalExecutionPolicy.evaluate(matched).signature,
            AgentGoalExecutionPolicy.evaluate(edited).signature)
    }

    func testFileReceiptsFromWrongRunOrOldRevisionCannotSatisfyGoal() throws {
        var state = try state()
        let current = try fileReceipt(state)
        state.fileContentReceipts = [.init(runID: UUID(), criterion: current.criterion,
            revision: current.revision, checkedAt: date, status: .matched, contentSHA256: hashA)]
        XCTAssertFalse(AgentGoalExecutionPolicy.evaluate(state).satisfied)
        state.fileContentReceipts = [current]
        state.advanceWorkspaceRevision()
        XCTAssertFalse(AgentGoalExecutionPolicy.evaluate(state).satisfied)
    }

    func testSuccessfulBuildEvidenceRequiresCurrentWorkspaceObservation() throws {
        var state = try state(command: .init(packageManifestPath: "Package.swift", action: .build))
        state.fileContentReceipts = [try fileReceipt(state)]
        state.verificationReceipts = [commandReceipt(state)]
        XCTAssertTrue(AgentGoalExecutionPolicy.evaluate(state).satisfied)
        state.noteWorkspaceObservation(.complete(fingerprint: "tree-b", entryCount: 2), binding: nil)
        XCTAssertTrue(state.verificationReceipts.isEmpty)
        XCTAssertFalse(AgentGoalExecutionPolicy.evaluate(state).satisfied)
    }

    func testUnboundOrFailedCommandCannotSatisfyGoal() throws {
        var state = try state(command: .init(packageManifestPath: "Package.swift", action: .test))
        state.fileContentReceipts = [try fileReceipt(state)]
        state.verificationReceipts = [commandReceipt(state, action: "test", observation: nil)]
        XCTAssertFalse(AgentGoalExecutionPolicy.evaluate(state).satisfied)
        state.verificationReceipts = [commandReceipt(state, action: "test", passing: false)]
        XCTAssertFalse(AgentGoalExecutionPolicy.evaluate(state).satisfied)
        state.verificationReceipts = [commandReceipt(state, action: "test")]
        XCTAssertTrue(AgentGoalExecutionPolicy.evaluate(state).satisfied)
    }

    func testModelCompletionClaimsCannotSupplyMutationOrTestEvidence() throws {
        var state = try state(command: .init(packageManifestPath: "Package.swift", action: .test))
        state.fileContentReceipts = [try fileReceipt(state)]
        state.completionRequirements.insert(.workspaceMutation)
        state.verifiedCompletionRequirements = [.workspaceMutation, .test]
        state.finalAnswer = "I changed the requested file and all tests passed. Goal achieved."
        let result = AgentGoalExecutionPolicy.evaluate(state)
        XCTAssertFalse(result.satisfied)
        XCTAssertTrue(result.summary.contains("mutation"))
        XCTAssertTrue(result.summary.contains("tests"))
    }

    func testCurrentMutationMismatchBlocksEvenWhenOtherCriteriaAreVerified() throws {
        var state = try state()
        state.fileContentReceipts = [try fileReceipt(state)]
        let accepted = AgentGoalExecutionPolicy.evaluate(state)
        let rejected = AgentGoalExecutionPolicy.evaluate(state, currentMutationIsValid: false)
        XCTAssertTrue(accepted.satisfied)
        XCTAssertFalse(rejected.satisfied)
        XCTAssertNotEqual(accepted.signature, rejected.signature)
        XCTAssertTrue(rejected.summary.contains("no longer match"))
    }

    func testNewReadFactsChangeSignatureAndDuplicateFactsDoNot() throws {
        let empty = try state()
        let first = replacingReads(empty, with: [read()])
        let duplicate = replacingReads(empty, with: [read(), read(at: date.addingTimeInterval(2))])
        let changed = replacingReads(empty, with: [read(), read(content: "new observed content")])
        XCTAssertNotEqual(AgentGoalExecutionPolicy.evaluate(empty).signature,
            AgentGoalExecutionPolicy.evaluate(first).signature)
        XCTAssertEqual(AgentGoalExecutionPolicy.evaluate(first).signature,
            AgentGoalExecutionPolicy.evaluate(duplicate).signature)
        XCTAssertNotEqual(AgentGoalExecutionPolicy.evaluate(first).signature,
            AgentGoalExecutionPolicy.evaluate(changed).signature)
    }

    func testEquivalentReadArgumentsCannotInventNewFacts() throws {
        let initial = try state()
        let omittedDefaults = replacingReads(initial, with: [read()])
        let explicitDefaults = replacingReads(initial, with: [read(arguments: [
            "path": .string("Sources/Feature.swift"), "start_line": .int(1), "line_count": .int(80),
        ])])
        XCTAssertEqual(AgentGoalExecutionPolicy.evaluate(omittedDefaults).signature,
            AgentGoalExecutionPolicy.evaluate(explicitDefaults).signature)
    }

    func testRefusedFailedUninvokedAndMismatchedReadsAreNotNewFacts() throws {
        let initial = try state()
        let signature = AgentGoalExecutionPolicy.evaluate(initial).signature
        let invalid = [
            read(content: "Duplicate unchanged observation"), read(content: "[read refused: duplicated]"),
            read(providerWasInvoked: false), read(error: .pathNotFound),
            read(resultID: UUID()), read(resultName: "write_file"), read(path: "../outside.txt"),
        ]
        for exchange in invalid {
            XCTAssertEqual(AgentGoalExecutionPolicy.evaluate(replacingReads(initial, with: [exchange])).signature,
                signature, exchange.result?.content ?? "missing")
        }
    }

    func testOutcomeReportsHaveFourDistinctTitlesAndOnlyBlockedResumeGuidance() throws {
        let reason = "A concrete receipt reason"
        var titles: Set<String> = []
        for kind in AgentGoalOutcome.Kind.allCases {
            let outcome = try AgentGoalOutcome(kind: kind, reason: reason,
                limit: kind == .limitReached ? .steps : nil)
            let report = AgentGoalExecutionPolicy.report(outcome)
            titles.insert(String(try XCTUnwrap(report.split(separator: "\n").first)))
            XCTAssertTrue(report.contains(reason))
            let guidance = String(localized: "Review the unmet criteria, provide more information or change the workspace, then choose Resume. The saved limits still apply.")
            XCTAssertEqual(report.contains(guidance), kind == .blocked)
        }
        XCTAssertEqual(titles.count, 4)
    }

    func testGoalNeverExpandsThroughResumeOrLongTaskAllowance() throws {
        var state = try state()
        state.currentStep = state.maximumSteps
        state.stopReason = .maximumSteps
        XCTAssertNil(AgentActionBudgetPolicy.expandedMaximumSteps(for: state))
        XCTAssertFalse(AgentActionBudgetPolicy.isResumableExhaustion(state))
        var progress = try XCTUnwrap(state.goalProgress)
        XCTAssertTrue(progress.reserveStep(at: date))
        state.goalProgress = progress
        XCTAssertEqual(AgentActionBudgetPolicy.remainingCalls(in: state), progress.policy.maximumSteps - 1)
    }

    func testCompactionAndEvictionDoNotErasePreviouslyObservedReadFacts() throws {
        let initial = replacingReads(try state(), with: [read(), read(content: "a second actual fact")])
        let before = AgentGoalExecutionPolicy.evaluate(initial)
        XCTAssertEqual(before.observedReadFacts.count, 2)
        var saved = initial
        saved.goalObservedReadFacts = before.observedReadFacts
        saved = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(saved))
        let compacted = replacingReads(saved, with: [])
        let after = AgentGoalExecutionPolicy.evaluate(compacted)
        XCTAssertEqual(after.signature, before.signature)
        XCTAssertEqual(after.observedReadFacts, before.observedReadFacts)
        let duplicate = replacingReads(compacted, with: [read(at: date.addingTimeInterval(30))])
        XCTAssertEqual(AgentGoalExecutionPolicy.evaluate(duplicate).signature, before.signature)
        let newFact = replacingReads(compacted, with: [read(content: "a third actual fact")])
        let advanced = AgentGoalExecutionPolicy.evaluate(newFact)
        XCTAssertEqual(advanced.observedReadFacts.count, 3)
        XCTAssertNotEqual(advanced.signature, before.signature)
    }

    func testReadFactLedgerDeduplicatesValidHashesAndIgnoresInvalidEntries() throws {
        var value = try state()
        value.goalObservedReadFactsStorage = [hashB, "not-a-hash", hashA, hashA,
            String(repeating: "A", count: 64), String(repeating: "a", count: 65)]
        XCTAssertEqual(value.goalObservedReadFacts, [hashA, hashB])
        let evaluation = AgentGoalExecutionPolicy.evaluate(value)
        XCTAssertEqual(evaluation.observedReadFacts, [hashA, hashB])
        value.goalObservedReadFacts = [hashA, "invalid", hashB, hashA]
        XCTAssertEqual(value.goalObservedReadFactsStorage, [hashA, hashB])
        let hashes = (0..<300).map { String(repeating: "0", count: 60) + String(format: "%04x", $0) }
        value.goalObservedReadFacts = Array(hashes.reversed())
        XCTAssertEqual(value.goalObservedReadFacts.count, 256)
        XCTAssertEqual(value.goalObservedReadFacts, Array(hashes.prefix(256)))
    }

    func testStateStorePersistsAndMergesReadFactsWithTheVerification() async throws {
        var initial = replacingReads(try state(), with: [read()])
        initial.goalProgress = try AgentGoalProgress(startedAt: Date().addingTimeInterval(-1))
        let store = AgentRuntime.StateStore(state: initial)
        let evaluation = AgentGoalExecutionPolicy.evaluate(initial)
        let first = try await store.noteGoalVerification(satisfied: evaluation.satisfied,
            signature: evaluation.signature, summary: evaluation.summary, afterStep: false,
            observedReadFacts: evaluation.observedReadFacts + ["invalid"])
        XCTAssertEqual(first.goalObservedReadFacts, evaluation.observedReadFacts)
        let second = try await store.noteGoalVerification(satisfied: false,
            signature: evaluation.signature, summary: evaluation.summary, afterStep: false,
            observedReadFacts: [hashA, hashA, "invalid"])
        XCTAssertEqual(second.goalObservedReadFacts, Array(Set(evaluation.observedReadFacts + [hashA])).sorted())
        let snapshot = await store.snapshot()
        XCTAssertEqual(snapshot.goalObservedReadFacts, second.goalObservedReadFacts)
    }

    func testNonGoalVerificationDoesNotCreateReadFactLedger() async throws {
        let store = AgentRuntime.StateStore(state: .init(task: "Ordinary task"))
        let result = try await store.noteGoalVerification(satisfied: false,
            signature: "unused", summary: "Unused without a Goal", afterStep: false,
            observedReadFacts: [hashA])
        XCTAssertNil(result.goalObservedReadFactsStorage)
        XCTAssertNil(result.goalProgress)
    }

    func testExplicitOwnerClarificationChangesFactsButNeverSatisfiesFileCriteria() throws {
        var value = try state()
        var progress = try XCTUnwrap(value.goalProgress)
        for _ in 0..<progress.policy.maximumRepeatedState {
            XCTAssertTrue(progress.reserveStep(at: date))
            progress.verify(satisfied: false, signature: "unmet", summary: "File content is absent", afterStep: true, at: date)
        }
        value.goalProgress = progress
        let before = AgentGoalExecutionPolicy.evaluate(value)
        try value.addGoalClarification("The implementation belongs in Sources/Feature.swift.")
        let after = AgentGoalExecutionPolicy.evaluate(value)
        XCTAssertFalse(before.satisfied)
        XCTAssertFalse(after.satisfied)
        XCTAssertNotEqual(before.signature, after.signature)
        XCTAssertEqual(value.goalProgress, progress)
        try value.addGoalClarification("The implementation belongs in Sources/Feature.swift.")
        XCTAssertEqual(AgentGoalExecutionPolicy.evaluate(value).signature, after.signature)
    }
}
