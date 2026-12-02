import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

@MainActor
final class AgentGoalTurnDriverTests: XCTestCase {
    func testLegacyGoalBudgetsDoNotGateTheAgentLoop() async throws {
        for backend in [AgentTurnBackend.mlx, .gguf] {
            var passes = 0
            var calls = 0
            let adapter = AgentTurnAdapter(generate: { _ in
                passes += 1
                return AgentTurnPassResult(
                    calls: passes < 4 ? [ToolCall(function: .init(name: "read_file", arguments: [:]))] : [],
                    transcriptText: passes == 4 ? "Finished." : "",
                    visibleText: passes == 4 ? "Finished." : "", stop: .stop)
            }, apply: { _ in }, finishPass: { _ in })
            let authority = AgentTurnAuthority(dispatch: { _ in calls += 1; return "Observed" },
                goalControl: .init(maximumPasses: 1,
                    beforePass: { XCTFail("Removed goal gate"); return nil },
                    afterStep: { XCTFail("Removed verification gate"); return nil }))
            let answer = try await AgentTurnDriver.run(profile: .parent(backend: backend, maximumPasses: 1),
                adapter: adapter, authority: authority)
            XCTAssertEqual(answer, "Finished.")
            XCTAssertEqual(passes, 4)
            XCTAssertEqual(calls, 3)
        }
    }
}
