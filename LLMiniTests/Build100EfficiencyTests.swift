import XCTest
@testable import LLMini

/// Build 100: the defects that made the agent burn whole model passes on its
/// own failures, plus the defaults that made every pass longer than it needed
/// to be.
final class Build100SafeShellPathTests: XCTestCase {
    func testCurrentDirectoryOperandIsAcceptedAndNeedsNoDescriptor() throws {
        for operand in [".", "./"] {
            let invocation = try SafeShellCommandPolicy.validate(
                program: .ls,
                arguments: ["-la", operand]
            )
            XCTAssertEqual(invocation.arguments, ["-la", operand])
            XCTAssertTrue(
                invocation.pathArgumentIndexes.isEmpty,
                "\(operand) names the already-bound working directory"
            )
        }
    }

    func testRealRelativeOperandStaysADescriptorOperand() throws {
        let invocation = try SafeShellCommandPolicy.validate(
            program: .ls,
            arguments: ["-la", "Chess"]
        )
        XCTAssertEqual(invocation.pathArgumentIndexes, [1])
    }

    func testTraversalAndAbsoluteOperandsAreStillRejected() {
        for operand in ["..", "../escape", "/etc", "Chess/../..", "./."] {
            XCTAssertThrowsError(
                try SafeShellCommandPolicy.validate(
                    program: .ls,
                    arguments: [operand]
                ),
                "\(operand) must not be accepted"
            )
        }
    }

    func testCurrentDirectoryOperandDoesNotSatisfyARequiredPath() {
        // `wc` requires a real operand; `.` is a directory reference, not a file.
        XCTAssertNoThrow(
            try SafeShellCommandPolicy.validate(program: .wc, arguments: ["-l", "."])
        )
        let invocation = try? SafeShellCommandPolicy.validate(
            program: .wc,
            arguments: ["-l", "."]
        )
        XCTAssertEqual(invocation?.pathArgumentIndexes, [Int]())
    }
}

final class Build100ReasoningDefaultTests: XCTestCase {
    func testChatWithoutAnExplicitChoiceDefaultsToMedium() {
        let thread = ChatThread(title: "Build 100")
        thread.thinkingEnabled = true
        thread.reasoningStrengthStorage = nil
        XCTAssertEqual(thread.reasoningStrength, .medium)
    }

    func testThinkingOffStillMeansNoReasoning() {
        let thread = ChatThread(title: "Build 100")
        thread.thinkingEnabled = false
        thread.reasoningStrengthStorage = nil
        XCTAssertEqual(thread.reasoningStrength, .none)
    }

    func testEveryExplicitChoiceSurvivesUnchanged() {
        for strength in ReasoningStrength.allCases {
            let thread = ChatThread(title: "Build 100")
            thread.reasoningStrength = strength
            XCTAssertEqual(
                thread.reasoningStrength,
                strength,
                "\(strength) must reach the engine exactly as chosen"
            )
        }
    }
}

final class Build100TaskGraphTests: XCTestCase {
    private func task(
        _ title: String,
        _ status: AgentRuntime.TaskStatus = .pending
    ) -> AgentRuntime.TaskItem {
        AgentRuntime.TaskItem(title: title, status: status)
    }

    func testRepeatedPlanEntriesCollapseToOneRow() {
        let merged = AgentRuntime.mergedTasks(
            existing: [],
            incoming: Array(repeating: task("Build and test"), count: 6)
        )
        XCTAssertEqual(merged.map(\.title), ["Build and test"])
    }

    func testTitleMatchingIgnoresCaseAndSpacing() {
        let merged = AgentRuntime.mergedTasks(
            existing: [],
            incoming: [task("Build and test"), task("  build   AND test ")]
        )
        XCTAssertEqual(merged.count, 1)
    }

    func testExistingTaskKeepsItsIdentityAndProgress() {
        let started = task("Build and test", .running)
        let merged = AgentRuntime.mergedTasks(
            existing: [started],
            incoming: [task("Build and test", .pending)]
        )
        XCTAssertEqual(merged.first?.id, started.id)
        XCTAssertEqual(merged.first?.status, .running)
    }

    func testFinishedTaskIsNeverReopenedByAReplan() {
        let finished = task("Read the roadmap", .done)
        let merged = AgentRuntime.mergedTasks(
            existing: [finished],
            incoming: [task("Read the roadmap", .pending)]
        )
        XCTAssertEqual(merged.first?.status, .done)
    }

    func testDistinctStepsAreAllPreservedInOrder() {
        let merged = AgentRuntime.mergedTasks(
            existing: [],
            incoming: [task("Explore"), task("Edit"), task("Build and test")]
        )
        XCTAssertEqual(merged.map(\.title), ["Explore", "Edit", "Build and test"])
    }
}

final class Build100ApprovalModeTests: XCTestCase {
    func testAskEveryTimeSilencesNothing() {
        for request in [
            WorkspaceAccessPolicy.Request.read, .readOnlyShell, .fileWrite,
            .projectMemoryWrite, .processExecution, .gitMutation,
            .computerUse, .mcpExecution,
        ] {
            XCTAssertFalse(
                WorkspaceAccessPolicy.runsWithoutAsking(request, mode: .askEveryTime)
            )
        }
    }

    func testTrustReadsSilencesOnlyReading() {
        XCTAssertTrue(WorkspaceAccessPolicy.runsWithoutAsking(.read, mode: .trustReads))
        XCTAssertFalse(WorkspaceAccessPolicy.runsWithoutAsking(.readOnlyShell, mode: .trustReads))
        XCTAssertFalse(WorkspaceAccessPolicy.runsWithoutAsking(.fileWrite, mode: .trustReads))
        XCTAssertFalse(
            WorkspaceAccessPolicy.runsWithoutAsking(.processExecution, mode: .trustReads)
        )
    }

    func testFullAccessNeverSilencesRunningAProgram() {
        XCTAssertTrue(
            WorkspaceAccessPolicy.runsWithoutAsking(.fileWrite, mode: .fullAccessInFolder)
        )
        XCTAssertTrue(
            WorkspaceAccessPolicy.runsWithoutAsking(.readOnlyShell, mode: .fullAccessInFolder)
        )
        for request in [
            WorkspaceAccessPolicy.Request.processExecution,
            .computerUse, .mcpExecution,
        ] {
            XCTAssertFalse(
                WorkspaceAccessPolicy.runsWithoutAsking(request, mode: .fullAccessInFolder),
                "\(request) must keep its own one-shot approval in every mode"
            )
        }
    }

    func testCommandScopeSeparatesReadOnlyShellFromToolchain() {
        XCTAssertEqual(
            WorkspaceAccessPolicy.request(for: .commandExecution, isReadOnlyShell: true),
            .readOnlyShell
        )
        XCTAssertEqual(
            WorkspaceAccessPolicy.request(for: .commandExecution, isReadOnlyShell: false),
            .processExecution
        )
    }

    func testThreadDefaultsToAskingAndKeepsAnExplicitChoice() {
        let thread = ChatThread(title: "Build 100")
        XCTAssertEqual(thread.workspaceAccessMode, .askEveryTime)
        thread.workspaceAccessMode = .fullAccessInFolder
        XCTAssertEqual(thread.workspaceAccessMode, .fullAccessInFolder)
    }
}

final class Build100ToolCardTests: XCTestCase {
    func testFailedListingIsNotRenderedAsMatches() {
        let card = ToolActivityPresentation.make(
            toolName: "list_files",
            summary: "Scripts",
            result: "Error: Path does not exist: Scripts."
        )
        XCTAssertEqual(card.result, "failed")
    }

    func testDeclinedAndConflictResultsAreFailuresToo() {
        XCTAssertTrue(ToolActivityPresentation.isFailure("The user declined this operation"))
        XCTAssertTrue(ToolActivityPresentation.isFailure("Conflict: file changed on disk"))
        XCTAssertFalse(ToolActivityPresentation.isFailure("Chess/\nROADMAP.md"))
    }

    func testSuccessfulListingStillCounts() {
        let card = ToolActivityPresentation.make(
            toolName: "list_files",
            summary: "project",
            result: "Chess/\nROADMAP.md\nboard.png"
        )
        XCTAssertEqual(card.result, "3 items")
    }
}
