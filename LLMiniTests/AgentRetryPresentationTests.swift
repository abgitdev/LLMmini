import Foundation
import XCTest

@testable import LLMini

final class AgentRetryPresentationTests: XCTestCase {
    func testRetryRequiresFailedRunAndExistingSafeRegeneration() {
        XCTAssertTrue(AgentUXPresentationPolicy.offersRetry(
            status: .failed, canRegenerate: true, hasSafeReplay: true
        ))
        for status in [AgentRunStatus.completed, .running, .cancelled, .pausedResumable, .pausedByUser] {
            XCTAssertFalse(AgentUXPresentationPolicy.offersRetry(
                status: status, canRegenerate: true, hasSafeReplay: true
            ))
        }
        XCTAssertFalse(AgentUXPresentationPolicy.offersRetry(
            status: nil, canRegenerate: true, hasSafeReplay: true
        ))
        XCTAssertFalse(AgentUXPresentationPolicy.offersRetry(
            status: .failed, canRegenerate: false, hasSafeReplay: true
        ))
        XCTAssertFalse(AgentUXPresentationPolicy.offersRetry(
            status: .failed, canRegenerate: true, hasSafeReplay: false
        ))
    }

    func testRetryDoesNotDiscardReviewedRequirementsOrUnreadableState() throws {
        let prompt = "Inspect the project."
        var state = AgentRuntime.AgentState(task: prompt)
        XCTAssertTrue(AgentRetryPresentationPolicy.canReplay(
            prompt: prompt, state: state, hasCorruptState: false
        ))
        state.taskContract = try AgentTaskContract(requiredReadPaths: ["README.md"])
        XCTAssertFalse(AgentRetryPresentationPolicy.canReplay(
            prompt: prompt, state: state, hasCorruptState: false
        ))
        XCTAssertFalse(AgentRetryPresentationPolicy.canReplay(
            prompt: prompt, state: nil, hasCorruptState: true
        ))
        XCTAssertTrue(AgentRetryPresentationPolicy.canReplay(
            prompt: prompt, state: nil, hasCorruptState: false
        ))
    }

    func testRetryPreservesRequirementsAlreadyInTheUserPrompt() throws {
        let prompt = "Call read_file for README.md."
        var state = AgentRuntime.AgentState(task: prompt)
        state.taskContract = try XCTUnwrap(AgentTaskContractResolver.resolve(explicitUserPrompt: prompt))
        XCTAssertTrue(AgentRetryPresentationPolicy.canReplay(
            prompt: prompt, state: state, hasCorruptState: false
        ))
    }

    func testRetryCannotRepeatAnUnknownFileChange() {
        let prompt = "Create the app."
        var state = AgentRuntime.AgentState(task: prompt)
        state.contextState.exchanges = [AgentRuntime.DurableToolExchange(
            call: AgentRuntime.ToolCall(name: "write_file", arguments: ["path": .string("App.swift")])
        )]
        XCTAssertFalse(AgentRetryPresentationPolicy.canReplay(
            prompt: prompt, state: state, hasCorruptState: false
        ))
    }
}
