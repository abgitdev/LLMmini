import Foundation
import XCTest
@testable import LLMini

final class AgentGoalModeTests: XCTestCase {
    func testRuntimeReasonsAtUTF8BoundariesFailClosedAcrossGoalEntryPoints() throws {
        let now = Date()
        let invalid = ["", " \n\t", UUID().uuidString + "\0",
                       String(repeating: "я", count: 2049), String(repeating: "🙂", count: 1025)]
        for reason in invalid {
            var failed = try AgentGoalProgress(startedAt: now)
            failed.fail(reason: reason, at: now)
            XCTAssertEqual(failed.outcome?.kind, .error)
            XCTAssertEqual(failed.outcome?.reason, "Goal execution failed without a valid diagnostic.")
            for satisfied in [true, false] {
                var verified = try AgentGoalProgress(startedAt: now)
                let outcome = verified.verify(satisfied: satisfied, signature: UUID().uuidString,
                    summary: reason, afterStep: false, at: now)
                XCTAssertEqual(outcome?.kind, .error)
                XCTAssertEqual(outcome?.reason, "Goal verification returned invalid evidence.")
                XCTAssertNil(verified.lastVerificationSummary)
            }
        }
        for reason in [String(repeating: "я", count: 2048), String(repeating: "🙂", count: 1024)] {
            var verified = try AgentGoalProgress(startedAt: now)
            let outcome = verified.verify(satisfied: true, signature: UUID().uuidString,
                summary: reason, afterStep: false, at: now)
            XCTAssertEqual(outcome?.kind, .achieved)
            XCTAssertEqual(outcome?.reason, reason)
            XCTAssertNoThrow(try JSONDecoder().decode(AgentGoalProgress.self, from: JSONEncoder().encode(verified)))
        }
    }

    private let origin = Date(timeIntervalSinceReferenceDate: 1_000)

    private func progress(
        duration: TimeInterval = 300,
        steps: Int = 8,
        attempts: Int = 4,
        repeats: Int = 3
    ) throws -> AgentGoalProgress {
        try AgentGoalProgress(policy: AgentGoalPolicy(
            maximumDurationSeconds: duration,
            maximumSteps: steps,
            maximumAttempts: attempts,
            maximumRepeatedState: repeats
        ), startedAt: origin)
    }

    private func roundTrip<T: Codable>(_ value: T) throws -> T {
        try JSONDecoder().decode(T.self, from: JSONEncoder().encode(value))
    }

    private func altered<T: Encodable>(
        _ value: T,
        _ mutate: (inout [String: Any]) -> Void
    ) throws -> Data {
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(value)) as? [String: Any])
        mutate(&object)
        return try JSONSerialization.data(withJSONObject: object)
    }

    @discardableResult
    private func step(
        _ value: inout AgentGoalProgress,
        signature: String = "same-current-facts",
        satisfied: Bool = false,
        at offset: TimeInterval = 1
    ) -> AgentGoalOutcome? {
        let now = origin.addingTimeInterval(offset)
        XCTAssertTrue(value.reserveStep(at: now))
        return value.verify(satisfied: satisfied, signature: signature,
            summary: satisfied ? "All reviewed criteria are verified." : "The expected file content is still absent.",
            afterStep: true, at: now)
    }

    func testPolicyRejectsInvalidLimitsInsteadOfClamping() throws {
        XCTAssertEqual(AgentGoalPolicy.defaultPolicy.maximumSteps, 48)
        let invalidDurations: [TimeInterval] = [0, 29, 86_401, .infinity, .nan]
        for seconds in invalidDurations {
            XCTAssertThrowsError(try AgentGoalPolicy(maximumDurationSeconds: seconds))
        }
        for count in [Int.min, -1, 0, 257, Int.max] {
            XCTAssertThrowsError(try AgentGoalPolicy(maximumSteps: count))
            XCTAssertThrowsError(try AgentGoalPolicy(maximumAttempts: count))
        }
        for count in [0, 1, 17] {
            XCTAssertThrowsError(try AgentGoalPolicy(maximumRepeatedState: count))
        }
        XCTAssertNoThrow(try AgentGoalPolicy(maximumDurationSeconds: 30, maximumSteps: 1,
            maximumAttempts: 1, maximumRepeatedState: 2))
        XCTAssertNoThrow(try AgentGoalPolicy(maximumDurationSeconds: 86_400, maximumSteps: 256,
            maximumAttempts: 256, maximumRepeatedState: 16))
    }

    func testDecodingRejectsInvalidPolicy() throws {
        let valid = AgentGoalPolicy.defaultPolicy
        for key in ["maximumDurationSeconds", "maximumSteps", "maximumAttempts", "maximumRepeatedState"] {
            let data = try altered(valid) { $0[key] = -1 }
            XCTAssertThrowsError(try JSONDecoder().decode(AgentGoalPolicy.self, from: data), key)
        }
        XCTAssertEqual(try roundTrip(valid), valid)
    }

    func testQueueDelayIsExcludedWhenClockStartsAtAdmission() throws {
        let admitted = origin.addingTimeInterval(3_600)
        let value = try AgentGoalProgress(policy: AgentGoalPolicy(maximumDurationSeconds: 60), startedAt: admitted)
        XCTAssertEqual(value.startedAt, admitted)
        XCTAssertEqual(value.deadline, admitted.addingTimeInterval(60))
        XCTAssertEqual(value.reservedAttempts, 0)
        XCTAssertEqual(value.reservedSteps, 0)
    }

    func testRestartDoesNotResetClockOrReservations() throws {
        var value = try progress(duration: 30)
        XCTAssertTrue(value.reserveAttempt(at: origin))
        step(&value)
        var restarted = try roundTrip(value)
        XCTAssertEqual(restarted, value)
        XCTAssertFalse(restarted.reserveAttempt(at: origin.addingTimeInterval(31)))
        XCTAssertEqual(restarted.outcome?.kind, .limitReached)
        XCTAssertEqual(restarted.outcome?.limit, .time)
        XCTAssertEqual(restarted.reservedAttempts, 1)
        XCTAssertEqual(restarted.reservedSteps, 1)
        XCTAssertEqual(restarted.deadline, value.deadline)
    }

    func testDeadlineIsExclusiveAndOverridesLateSuccess() throws {
        var value = try progress(duration: 30)
        XCTAssertTrue(value.reserveStep(at: origin.addingTimeInterval(29)))
        let result = value.verify(satisfied: true, signature: "satisfied", summary: "Verified",
            afterStep: true, at: origin.addingTimeInterval(30))
        XCTAssertEqual(result?.limit, .time)
        XCTAssertNotEqual(result?.kind, .achieved)
    }

    func testClockRollbackFailsClosedWithoutReplenishingTime() throws {
        var value = try progress()
        XCTAssertTrue(value.reserveAttempt(at: origin.addingTimeInterval(10)))
        XCTAssertFalse(value.reserveStep(at: origin.addingTimeInterval(9)))
        XCTAssertEqual(value.outcome?.kind, .error)
        XCTAssertEqual(value.lastObservedAt, origin.addingTimeInterval(10))
        XCTAssertEqual(value.reservedSteps, 0)
        XCTAssertEqual(try roundTrip(value), value)
    }

    func testInvalidDateFailsClosed() throws {
        XCTAssertThrowsError(try AgentGoalProgress(startedAt: Date(timeIntervalSinceReferenceDate: .infinity)))
        var value = try progress()
        XCTAssertFalse(value.checkTime(at: Date(timeIntervalSinceReferenceDate: .nan)))
        XCTAssertEqual(value.outcome?.kind, .error)
    }

    func testLastStepCanAchieveGoalBeforeStepLimit() throws {
        var value = try progress(steps: 1, attempts: 1)
        XCTAssertTrue(value.reserveAttempt(at: origin))
        XCTAssertEqual(step(&value, satisfied: true)?.kind, .achieved)
        XCTAssertEqual(value.reservedSteps, 1)
        XCTAssertFalse(value.reserveStep(at: origin.addingTimeInterval(2)))
        XCTAssertFalse(value.reserveAttempt(at: origin.addingTimeInterval(2)))
        XCTAssertEqual(value.outcome?.kind, .achieved)
    }

    func testLastUnmetStepEndsWithStepLimit() throws {
        var value = try progress(steps: 1)
        let result = step(&value)
        XCTAssertEqual(result?.kind, .limitReached)
        XCTAssertEqual(result?.limit, .steps)
        XCTAssertFalse(value.reserveStep(at: origin.addingTimeInterval(2)))
        XCTAssertEqual(value.reservedSteps, 1)
    }

    func testUnfinishedReservationSurvivesInterruptionAndCannotGrantNewPass() throws {
        var value = try progress(steps: 1)
        XCTAssertTrue(value.reserveStep(at: origin))
        var restarted = try roundTrip(value)
        XCTAssertFalse(restarted.reserveAttempt(at: origin.addingTimeInterval(1)))
        XCTAssertEqual(restarted.outcome?.limit, .steps)
        XCTAssertEqual(restarted.reservedAttempts, 0)
    }

    func testFinalAdmittedAttemptMayExecuteMultipleSiblingSteps() throws {
        var value = try progress(steps: 4, attempts: 1)
        XCTAssertTrue(value.reserveAttempt(at: origin))
        XCTAssertNil(step(&value, signature: "first-current-facts"))
        XCTAssertNil(value.outcome)
        XCTAssertEqual(step(&value, signature: "second-current-facts", satisfied: true, at: 2)?.kind, .achieved)
        XCTAssertEqual(value.reservedAttempts, 1)
        XCTAssertEqual(value.reservedSteps, 2)
    }

    func testOnlyNextGenerationAdmissionExhaustsAttempts() throws {
        var value = try progress(attempts: 1)
        XCTAssertTrue(value.reserveAttempt(at: origin))
        XCTAssertNil(step(&value))
        XCTAssertNil(value.verify(satisfied: false, signature: "same-current-facts",
            summary: "Still incomplete", afterStep: false, at: origin.addingTimeInterval(2)))
        XCTAssertFalse(value.reserveAttempt(at: origin.addingTimeInterval(3)))
        XCTAssertEqual(value.outcome?.limit, .attempts)
        XCTAssertEqual(value.reservedAttempts, 1)
    }

    func testSameFactsBlockAfterConfiguredConsecutiveSteps() throws {
        var value = try progress()
        XCTAssertNil(step(&value))
        XCTAssertNil(step(&value, at: 2))
        XCTAssertEqual(step(&value, at: 3)?.kind, .blocked)
        XCTAssertEqual(value.consecutiveUnchangedSteps, 3)
        XCTAssertEqual(value.outcome?.reason, "The expected file content is still absent.")
        XCTAssertFalse(value.reserveStep(at: origin.addingTimeInterval(4)))
    }

    func testChangedFactsResetRepeatedStateButNewSummaryDoesNot() throws {
        var value = try progress()
        step(&value)
        step(&value, at: 2)
        XCTAssertTrue(value.reserveStep(at: origin.addingTimeInterval(3)))
        XCTAssertNil(value.verify(satisfied: false, signature: "file-hash-changed",
            summary: "A new diagnostic", afterStep: true, at: origin.addingTimeInterval(3)))
        XCTAssertEqual(value.consecutiveUnchangedSteps, 1)
        XCTAssertTrue(value.reserveStep(at: origin.addingTimeInterval(4)))
        XCTAssertNil(value.verify(satisfied: false, signature: "file-hash-changed",
            summary: "Another wording or timestamp", afterStep: true, at: origin.addingTimeInterval(4)))
        XCTAssertEqual(value.consecutiveUnchangedSteps, 2)
        XCTAssertEqual(step(&value, signature: "file-hash-changed", at: 5)?.kind, .blocked)
    }

    func testDuplicateCompletionChecksCannotInventExecutedSteps() throws {
        var value = try progress()
        XCTAssertNil(value.verify(satisfied: false, signature: "same-current-facts",
            summary: "Initial check", afterStep: false, at: origin))
        step(&value)
        for _ in 0..<10 {
            XCTAssertNil(value.verify(satisfied: false, signature: "same-current-facts",
                summary: "Repeated review", afterStep: true, at: origin.addingTimeInterval(1)))
        }
        XCTAssertEqual(value.lastVerifiedStep, 1)
        XCTAssertEqual(value.consecutiveUnchangedSteps, 1)
        XCTAssertNil(value.outcome)
    }

    func testExplicitBlockedResumePreservesCountersSignatureAndDeadline() throws {
        var value = try progress()
        XCTAssertTrue(value.reserveAttempt(at: origin))
        step(&value)
        step(&value, at: 2)
        step(&value, at: 3)
        let before = try roundTrip(value)
        XCTAssertTrue(value.clearBlockedForResume(at: origin.addingTimeInterval(4)))
        XCTAssertNil(value.outcome)
        XCTAssertEqual(value.reservedSteps, before.reservedSteps)
        XCTAssertEqual(value.reservedAttempts, before.reservedAttempts)
        XCTAssertEqual(value.consecutiveUnchangedSteps, before.consecutiveUnchangedSteps)
        XCTAssertEqual(value.lastProgressSignature, before.lastProgressSignature)
        XCTAssertEqual(value.deadline, before.deadline)
        XCTAssertEqual(step(&value, at: 5)?.kind, .blocked)
    }

    func testBlockedResumeAfterExternalProgressCanContinue() throws {
        var value = try progress(repeats: 2)
        step(&value)
        step(&value, at: 2)
        XCTAssertTrue(value.clearBlockedForResume(at: origin.addingTimeInterval(3)))
        XCTAssertNil(value.verify(satisfied: false, signature: "owner-supplied-new-facts",
            summary: "The file is now readable", afterStep: false, at: origin.addingTimeInterval(3)))
        XCTAssertEqual(value.consecutiveUnchangedSteps, 0)
        XCTAssertEqual(step(&value, signature: "complete-facts", satisfied: true, at: 4)?.kind, .achieved)
    }

    func testBlockedResumeCannotResetExpiredDeadline() throws {
        var value = try progress(duration: 30, repeats: 2)
        step(&value)
        step(&value, at: 2)
        XCTAssertFalse(value.clearBlockedForResume(at: origin.addingTimeInterval(30)))
        XCTAssertEqual(value.outcome?.limit, .time)
        XCTAssertEqual(value.reservedSteps, 2)
    }

    func testAllFourOutcomesAreDistinctDurableAndTerminal() throws {
        var achieved = try progress()
        step(&achieved, satisfied: true)
        var limited = try progress(steps: 1)
        step(&limited)
        var blocked = try progress(repeats: 2)
        step(&blocked)
        step(&blocked, at: 2)
        var failed = try progress()
        failed.fail(reason: "The provider failed.", at: origin)
        let values = [achieved, limited, blocked, failed]
        XCTAssertEqual(Set(values.compactMap { $0.outcome?.kind }), Set(AgentGoalOutcome.Kind.allCases))
        for var value in values {
            let original = value.outcome
            XCTAssertEqual(try roundTrip(value), value)
            value.fail(reason: "Later cleanup failure", at: origin.addingTimeInterval(10))
            XCTAssertEqual(value.outcome, original)
            XCTAssertFalse(value.reserveAttempt(at: origin.addingTimeInterval(10)))
            if original?.kind != .blocked {
                XCTAssertFalse(value.clearBlockedForResume(at: origin.addingTimeInterval(10)))
                XCTAssertEqual(value.outcome, original)
            }
        }
    }

    func testInvalidVerificationFailsClosedWithoutRetainingOversizedEvidence() throws {
        var value = try progress()
        let result = value.verify(satisfied: true, signature: String(repeating: "x", count: 513),
            summary: "Verified", afterStep: false, at: origin)
        XCTAssertEqual(result?.kind, .error)
        XCTAssertNil(value.lastProgressSignature)
        XCTAssertNil(value.lastVerificationSummary)
    }

    func testInvalidOutcomeCombinationIsRejectedAtConstructionAndDecode() throws {
        XCTAssertThrowsError(try AgentGoalOutcome(kind: .achieved, reason: "Verified", limit: .steps))
        XCTAssertThrowsError(try AgentGoalOutcome(kind: .limitReached, reason: "Limit"))
        XCTAssertThrowsError(try AgentGoalOutcome(kind: .blocked, reason: " \n"))
        let valid = try AgentGoalOutcome(kind: .limitReached, reason: "Limit", limit: .steps)
        let invalid = try altered(valid) { $0["kind"] = "achieved" }
        XCTAssertThrowsError(try JSONDecoder().decode(AgentGoalOutcome.self, from: invalid))
    }

    func testCorruptSavedCountersAndDeadlineAreRejected() throws {
        let value = try progress()
        let changes: [(String, Any)] = [
            ("reservedSteps", -1), ("reservedSteps", 9),
            ("reservedAttempts", -1), ("reservedAttempts", 5),
            ("lastVerifiedStep", -1), ("lastVerifiedStep", 1),
            ("consecutiveUnchangedSteps", -1), ("consecutiveUnchangedSteps", 1),
            ("deadline", 99_999), ("lastObservedAt", 999),
            ("lastProgressSignature", "orphan signature"),
            ("lastVerificationSummary", "orphan summary"),
        ]
        for (key, badValue) in changes {
            let data = try altered(value) { $0[key] = badValue }
            XCTAssertThrowsError(try JSONDecoder().decode(AgentGoalProgress.self, from: data), key)
        }
    }

    func testDecodedTerminalOutcomeRequiresMatchingAccounting() throws {
        let value = try progress()
        let invalidOutcomes: [[String: Any]] = [
            ["kind": "achieved", "reason": "Made-up success"],
            ["kind": "blocked", "reason": "No repeated steps"],
            ["kind": "limitReached", "limit": "steps", "reason": "No steps spent"],
            ["kind": "limitReached", "limit": "attempts", "reason": "No attempts spent"],
            ["kind": "limitReached", "limit": "time", "reason": "Deadline not reached"],
        ]
        for badOutcome in invalidOutcomes {
            let data = try altered(value) { $0["outcome"] = badOutcome }
            XCTAssertThrowsError(try JSONDecoder().decode(AgentGoalProgress.self, from: data))
        }
    }

    func testDecodedVerifiedStepCannotLoseItsEvidenceSignature() throws {
        var value = try progress()
        step(&value)
        let data = try altered(value) {
            $0.removeValue(forKey: "lastProgressSignature")
            $0.removeValue(forKey: "lastVerificationSummary")
            $0["consecutiveUnchangedSteps"] = 0
        }
        XCTAssertThrowsError(try JSONDecoder().decode(AgentGoalProgress.self, from: data))
    }

    func testDecodedNonTimeOutcomeCannotClaimObservationAtExpiredDeadline() throws {
        var blocked = try progress(duration: 30, repeats: 2)
        step(&blocked)
        step(&blocked, at: 2)
        var stepLimited = try progress(duration: 30, steps: 1)
        step(&stepLimited)
        var attemptLimited = try progress(duration: 30, attempts: 1)
        XCTAssertTrue(attemptLimited.reserveAttempt(at: origin))
        XCTAssertFalse(attemptLimited.reserveAttempt(at: origin.addingTimeInterval(1)))
        for value in [try progress(duration: 30), blocked, stepLimited, attemptLimited] {
            let data = try altered(value) { $0["lastObservedAt"] = value.deadline.timeIntervalSinceReferenceDate }
            XCTAssertThrowsError(try JSONDecoder().decode(AgentGoalProgress.self, from: data))
        }
        // Decoding does not consult today's wall clock. A genuine earlier
        // block remains loadable; explicit Resume accounts for elapsed time.
        var restarted = try roundTrip(blocked)
        XCTAssertFalse(restarted.clearBlockedForResume(at: origin.addingTimeInterval(60)))
        XCTAssertEqual(restarted.outcome?.limit, .time)
        XCTAssertEqual(try roundTrip(restarted), restarted)
    }

    func testDecodedAchievementAndBlockReasonsMustMatchTheirVerification() throws {
        var achieved = try progress()
        step(&achieved, satisfied: true)
        var blocked = try progress(repeats: 2)
        step(&blocked)
        step(&blocked, at: 2)
        for value in [achieved, blocked] {
            let data = try altered(value) {
                var outcome = $0["outcome"] as! [String: Any]
                outcome["reason"] = "Unrelated diagnostic"
                $0["outcome"] = outcome
            }
            XCTAssertThrowsError(try JSONDecoder().decode(AgentGoalProgress.self, from: data))
        }
    }

    func testRejectedAchievementBecomesErrorWithoutChangingConsumedBudgets() throws {
        var value = try progress()
        XCTAssertTrue(value.reserveAttempt(at: origin))
        XCTAssertEqual(step(&value, satisfied: true)?.kind, .achieved)
        let verified = value
        value.invalidateAchievement(reason: "Current file evidence was rejected at completion.", at: origin.addingTimeInterval(2))
        XCTAssertEqual(value.outcome?.kind, .error)
        XCTAssertEqual(value.outcome?.reason, "Current file evidence was rejected at completion.")
        XCTAssertEqual(value.reservedAttempts, verified.reservedAttempts)
        XCTAssertEqual(value.reservedSteps, verified.reservedSteps)
        XCTAssertEqual(value.lastVerifiedStep, verified.lastVerifiedStep)
        XCTAssertEqual(value.lastProgressSignature, verified.lastProgressSignature)
        XCTAssertEqual(value.consecutiveUnchangedSteps, verified.consecutiveUnchangedSteps)
        XCTAssertEqual(value.startedAt, verified.startedAt)
        XCTAssertEqual(value.deadline, verified.deadline)
        XCTAssertEqual(value.lastObservedAt, origin.addingTimeInterval(2))
        XCTAssertEqual(try roundTrip(value), value)
        XCTAssertFalse(value.reserveAttempt(at: origin.addingTimeInterval(3)))
        XCTAssertFalse(value.reserveStep(at: origin.addingTimeInterval(3)))
    }

    func testAchievementInvalidationAfterDeadlineRecordsTimeLimit() throws {
        var value = try progress(duration: 30)
        XCTAssertTrue(value.reserveAttempt(at: origin))
        step(&value, satisfied: true, at: 29)
        value.invalidateAchievement(reason: "Completion could not be saved.", at: origin.addingTimeInterval(30))
        XCTAssertEqual(value.outcome?.kind, .limitReached)
        XCTAssertEqual(value.outcome?.limit, .time)
        XCTAssertEqual(value.lastObservedAt, value.deadline)
        XCTAssertEqual(value.reservedSteps, 1)
        XCTAssertEqual(value.reservedAttempts, 1)
        XCTAssertEqual(try roundTrip(value), value)
    }

    func testAchievementInvalidationPreservesClockIntegrityAndBoundsFailureReason() throws {
        for now in [origin, Date(timeIntervalSinceReferenceDate: .nan)] {
            var value = try progress()
            step(&value, satisfied: true, at: 1)
            value.invalidateAchievement(reason: "Rejected completion", at: now)
            XCTAssertEqual(value.outcome?.kind, .error)
            XCTAssertEqual(value.lastObservedAt, origin.addingTimeInterval(1))
            XCTAssertEqual(try roundTrip(value), value)
        }
        for reason in ["", " \n", "nul\0reason", String(repeating: "x", count: AgentGoalOutcome.maximumReasonBytes + 1)] {
            var value = try progress()
            step(&value, satisfied: true)
            value.invalidateAchievement(reason: reason, at: origin.addingTimeInterval(2))
            XCTAssertEqual(value.outcome?.kind, .error)
            XCTAssertEqual(value.outcome?.reason, "Goal execution failed without a valid diagnostic.")
            XCTAssertEqual(try roundTrip(value), value)
        }
    }

    func testAchievementInvalidationLeavesPausedBlockedLimitedAndErroredProgressUntouched() throws {
        let paused = try progress()
        var blocked = try progress(repeats: 2)
        step(&blocked)
        step(&blocked, at: 2)
        var limited = try progress(steps: 1)
        step(&limited)
        var errored = try progress()
        errored.fail(reason: "Original failure", at: origin.addingTimeInterval(1))
        for original in [paused, blocked, limited, errored] {
            var value = original
            value.invalidateAchievement(reason: "Later completion failure", at: origin.addingTimeInterval(60))
            XCTAssertEqual(value, original)
            XCTAssertEqual(try roundTrip(value), original)
        }
    }

    func testOrdinaryFailureStillCannotReplaceAnAchievement() throws {
        var value = try progress()
        step(&value, satisfied: true)
        let achieved = value
        value.fail(reason: "An unrelated late error", at: origin.addingTimeInterval(2))
        XCTAssertEqual(value, achieved)
        value.invalidateAchievement(reason: "The final save failed", at: origin.addingTimeInterval(2))
        XCTAssertEqual(value.outcome?.kind, .error)
    }
}
