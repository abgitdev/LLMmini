import CryptoKit
import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

final class AgentFileContentVerificationTests: XCTestCase {
    private typealias Criterion = AgentTaskContract.FileContentCriterion
    private var fixture: URL!
    private var workspace: URL!

    override func setUpWithError() throws {
        fixture = TestFixtureDirectory.root.appendingPathComponent("GoalFileVerification-\(UUID().uuidString)", isDirectory: true)
        workspace = fixture.appendingPathComponent("Workspace", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: fixture)
    }

    private var policy: WorkspacePathPolicy { WorkspacePathPolicy(rootURL: workspace) }

    // P14's new-chat request, rather than the root-level P2-G fixture.
    private let p14Task = """
        Work only inside a new subdirectory p14-small of this scratch project. Create it, initialize a git repository there, write hello.swift containing print("P14 small build OK"), compile it with swiftc to hello_bin, and run hello_bin. Configure git user.name P14 QA and user.email p14@localhost locally in that new repository, then commit only hello.swift with message "P14 small hello". Show the actual build/run output and git commit result. Do not change existing project files and do not use MCP or subagents.
        """

    func testP14SubdirectoryArtifactUsesTheSamePathAtBaselineAndFinish() throws {
        var live = AgentRuntime.AgentState(task: p14Task)
        live.completionRequirements = []
        live.requiredArtifactPathsStorage = []
        let before = AgentRuntime.AgentCompletionGate.finishEvidenceState(live)
        XCTAssertEqual(before.requiredArtifactPaths, ["p14-small/hello.swift"])
        live.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: before.requiredArtifactPaths, policy: policy, runID: live.id)
        try write("p14-small/hello.swift", Data("print(\"P14 small build OK\")\n".utf8))
        live.terminalChangedWorkspaceStorage = true
        live.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(
            state: AgentRuntime.AgentCompletionGate.finishEvidenceState(live), policy: policy)
        let evidence = AgentRuntime.AgentCompletionGate.finishEvidenceState(live)
        XCTAssertEqual(evidence.verifiedRequiredArtifactPaths, ["p14-small/hello.swift"])
        AgentRuntime.AgentCompletionGate.finish(answer: "Built and ran hello_bin.", state: &live)
        XCTAssertEqual(live.unconfirmedAtFinishStorage, ["build"],
            "A newly confirmed source must not manufacture compiler evidence")
        XCTAssertEqual(live.stopReason, .success)
        XCTAssertTrue(live.completionRequirements.isEmpty)
        XCTAssertTrue(live.requiredArtifactPaths.isEmpty, "Scope inference remains a finish diagnostic")
    }

    func testP14SubdirectoryRejectsRootDecoyUnchangedFileAndSymlink() throws {
        var state = AgentRuntime.AgentState(task: p14Task)
        XCTAssertEqual(state.requiredArtifactPaths, ["p14-small/hello.swift"])
        try write("hello.swift", Data("unrelated root file".utf8))
        state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: state.requiredArtifactPaths, policy: policy, runID: state.id)
        state.terminalChangedWorkspaceStorage = true
        state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
        XCTAssertTrue(state.verifiedRequiredArtifactPaths.isEmpty)
        try write("p14-small/hello.swift", Data("preexisting source".utf8))
        state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: state.requiredArtifactPaths, policy: policy, runID: state.id)
        state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
        XCTAssertTrue(state.verifiedRequiredArtifactPaths.isEmpty)
        let source = workspace.appendingPathComponent("p14-small/hello.swift")
        try FileManager.default.removeItem(at: source)
        try FileManager.default.createSymbolicLink(at: source, withDestinationURL: workspace.appendingPathComponent("hello.swift"))
        state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
        XCTAssertEqual(state.requiredArtifactReceipts.first?.status, .unavailable)
        XCTAssertTrue(state.verifiedRequiredArtifactPaths.isEmpty)
    }

    func testSubdirectoryDiagnosticPreservesExplicitPathsAndIgnoresQuotedScope() {
        let gate = AgentRuntime.AgentCompletionGate.self
        XCTAssertEqual(gate.requiredArtifacts(for:
            "Work only inside a new subdirectory `project with spaces` of this scratch project. Create hello.swift.").paths,
            ["project with spaces/hello.swift"])
        XCTAssertEqual(gate.requiredArtifacts(for:
            "Work only inside a new subdirectory p14-small of this scratch project. Create p14-small/hello.swift.").paths,
            ["p14-small/hello.swift"])
        XCTAssertEqual(gate.requiredArtifacts(for:
            "Work only inside a new subdirectory p14-small of this scratch project. Create /outside/hello.swift.").paths,
            ["/outside/hello.swift"])
        XCTAssertEqual(gate.requiredArtifacts(for:
            "Explain the example: Work only inside a new subdirectory p14-small of this scratch project. Create hello.swift.").paths,
            ["hello.swift"])
    }

    func testScopedDirectorySymlinkCannotBorrowAnOutsideArtifact() throws {
        let outside = fixture.appendingPathComponent("outside", isDirectory: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        let bytes = Data("print(\"outside\")\n".utf8)
        try bytes.write(to: outside.appendingPathComponent("hello.swift"))
        try FileManager.default.createSymbolicLink(at: workspace.appendingPathComponent("p14-small"), withDestinationURL: outside)
        var state = AgentRuntime.AgentState(task: p14Task)
        state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: state.requiredArtifactPaths, policy: policy, runID: state.id)
        state.terminalChangedWorkspaceStorage = true
        state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
        XCTAssertTrue(state.verifiedRequiredArtifactPaths.isEmpty)
        XCTAssertEqual(state.requiredArtifactReceipts.first?.status, .unavailable)
        XCTAssertEqual(try Data(contentsOf: outside.appendingPathComponent("hello.swift")), bytes)
    }

    func testOutsideSubdirectoryObligationCannotFallBackToRootArtifact() throws {
        try write("hello.swift", Data("unrelated root artifact".utf8))
        for directory in ["../outside", "/outside"] {
            var state = AgentRuntime.AgentState(task:
                "Work only inside a new subdirectory \(directory) of this scratch project. Create hello.swift.")
            XCTAssertEqual(state.requiredArtifactPaths, [directory + "/hello.swift"])
            state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
                paths: state.requiredArtifactPaths, policy: policy, runID: state.id)
            state.terminalChangedWorkspaceStorage = true
            state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
            XCTAssertEqual(state.requiredArtifactReceipts.first?.status, .unavailable)
            XCTAssertTrue(state.verifiedRequiredArtifactPaths.isEmpty)
        }
    }

    func testNamedOutputVerificationTracksFilesWithoutGatingCompletion() async throws {
        var state = AgentRuntime.AgentState(task: "Create the files Calculator.swift and App.swift.")
        state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: state.requiredArtifactPaths, policy: policy, runID: state.id)
        try write("Calculator.swift", Data("struct Calculator {}".utf8))
        state.terminalChangedWorkspaceStorage = true
        let store = AgentRuntime.StateStore(state: state)
        _ = await store.noteRequiredArtifactVerification(try AgentRequiredArtifactVerifier.capture(state: state, policy: policy))
        let partial = await store.finish(answer: "Ready.")
        XCTAssertEqual(partial.stopReason, .success, "Artifact receipts no longer gate completion")
        XCTAssertEqual(partial.unconfirmedAtFinishStorage, ["files"])
        XCTAssertEqual(partial.verifiedRequiredArtifactPaths, ["Calculator.swift"])
        try write("App.swift", Data("struct App {}".utf8))
        _ = await store.noteRequiredArtifactVerification(try AgentRequiredArtifactVerifier.capture(state: partial, policy: policy))
        let complete = await store.finish(answer: "Ready.")
        XCTAssertEqual(complete.stopReason, .success)
        XCTAssertNil(complete.unconfirmedAtFinishStorage)
        try FileManager.default.removeItem(at: workspace.appendingPathComponent("App.swift"))
        _ = await store.noteRequiredArtifactVerification(try AgentRequiredArtifactVerifier.capture(state: complete, policy: policy))
        let deleted = await store.finish(answer: "Ready.")
        XCTAssertEqual(deleted.stopReason, .success)
        XCTAssertEqual(deleted.unconfirmedAtFinishStorage, ["files"])
        XCTAssertEqual(deleted.verifiedRequiredArtifactPaths, ["Calculator.swift"])
    }

    func testNamedOutputResumeKeepsBaselineAndRefreshesDiskEvidence() async throws {
        var state = AgentRuntime.AgentState(task: "Create Calculator.swift")
        state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: state.requiredArtifactPaths, policy: policy, runID: state.id)
        try write("Calculator.swift", Data("struct Calculator {}".utf8))
        state.terminalChangedWorkspaceStorage = true
        state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
        XCTAssertEqual(state.verifiedRequiredArtifactPaths, ["Calculator.swift"])
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(state))
        let store = AgentRuntime.StateStore(state: restored)
        let unchecked = await store.snapshot()
        XCTAssertEqual(unchecked.requiredArtifactPaths, ["Calculator.swift"])
        XCTAssertEqual(unchecked.requiredArtifactBaselinesStorage, state.requiredArtifactBaselinesStorage)
        XCTAssertTrue(unchecked.requiredArtifactReceipts.isEmpty)
        let beforeRefresh = await store.finish(answer: "Done.")
        XCTAssertEqual(beforeRefresh.stopReason, .success)
        _ = await store.noteRequiredArtifactVerification(try AgentRequiredArtifactVerifier.capture(state: unchecked, policy: policy))
        let afterRefresh = await store.finish(answer: "Done.")
        XCTAssertEqual(afterRefresh.stopReason, .success)
        let resumed = AgentRuntime.StateStore(state: try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(state)))
        try FileManager.default.removeItem(at: workspace.appendingPathComponent("Calculator.swift"))
        _ = await resumed.noteRequiredArtifactVerification(try AgentRequiredArtifactVerifier.capture(state: state, policy: policy))
        let missingAfterResume = await resumed.finish(answer: "Done.")
        XCTAssertEqual(missingAfterResume.stopReason, .success)
        XCTAssertTrue(missingAfterResume.verifiedRequiredArtifactPaths.isEmpty)
    }

    func testPreexistingUnchangedOutputAndWrongFileMutationDoNotConfirmCreation() async throws {
        try write("Calculator.swift", Data("old placeholder".utf8))
        var state = AgentRuntime.AgentState(task: "Create Calculator.swift")
        state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: state.requiredArtifactPaths, policy: policy, runID: state.id)
        state.mutationReceipts = [.init(callID: UUID(), relativePath: "Notes.txt",
            previousContents: nil, resultingContents: Data("unrelated".utf8))]
        state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
        XCTAssertTrue(state.verifiedRequiredArtifactPaths.isEmpty)
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.workspaceMutation))
        try write("Calculator.swift", Data("actual new implementation".utf8))
        state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
        XCTAssertEqual(state.verifiedRequiredArtifactPaths, ["Calculator.swift"])
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.workspaceMutation))
    }

    func testNamedOutputReceiptRequiresRunRevisionDigestAndDescriptorSafeRead() throws {
        var state = AgentRuntime.AgentState(task: "Create Calculator.swift")
        state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: state.requiredArtifactPaths, policy: policy, runID: state.id)
        try write("Calculator.swift", Data("struct Calculator {}".utf8))
        let receipt = try XCTUnwrap(AgentRequiredArtifactVerifier.capture(state: state, policy: policy).first)
        XCTAssertTrue(receipt.isValid(in: state))
        var other = state
        other.workspaceRevision = state.workspaceRevision.advancing(with: [])
        XCTAssertFalse(receipt.isValid(in: other))
        XCTAssertFalse(receipt.isValid(in: AgentRuntime.AgentState(task: state.task)))
        try FileManager.default.removeItem(at: workspace.appendingPathComponent("Calculator.swift"))
        let external = fixture.appendingPathComponent("outside.swift")
        try Data("struct External {}".utf8).write(to: external)
        try FileManager.default.createSymbolicLink(at: workspace.appendingPathComponent("Calculator.swift"), withDestinationURL: external)
        let linked = try XCTUnwrap(AgentRequiredArtifactVerifier.capture(state: state, policy: policy).first)
        XCTAssertEqual(linked.status, .unavailable)
        XCTAssertFalse(linked.isValid(in: state))
        XCTAssertEqual(try Data(contentsOf: external), Data("struct External {}".utf8))
    }

    func testAbsoluteNamedOutputUsesFrozenRootAndFreshRelativeMutationProof() throws {
        let destination = workspace.appendingPathComponent("Calculator.swift")
        var state = AgentRuntime.AgentState(task: "Create `\(destination.path)`")
        state.workspaceRootBindingStorage = try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path)
        state.workspaceRootPathStorage = state.workspaceRootBindingStorage?.path
        XCTAssertEqual(state.requiredArtifactPaths, [destination.path])
        XCTAssertNil(state.requiredArtifactBaselinesStorage,
            "An interrupted checkpoint may have exact mutation proof without a captured baseline")
        let bytes = Data("struct Calculator {}".utf8)
        try bytes.write(to: destination)
        state.mutationReceipts = [.init(callID: UUID(), relativePath: "Calculator.swift",
            previousContents: nil, resultingContents: bytes)]
        state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
        XCTAssertEqual(state.verifiedRequiredArtifactPaths, [destination.path])
        try Data("externally replaced".utf8).write(to: destination)
        state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
        XCTAssertTrue(state.verifiedRequiredArtifactPaths.isEmpty,
            "An absolute alias cannot revive a stale relative-path receipt")
        state.workspaceRootPathStorage = workspace.path + "-other"
        state.workspaceRootBindingStorage = nil
        try bytes.write(to: destination)
        state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
        XCTAssertTrue(state.verifiedRequiredArtifactPaths.isEmpty,
            "Only the exact frozen workspace root can map an absolute output to mutation proof")
    }

    func testProtectedAndOutsideAbsoluteNamedOutputsNeverConfirmUnrelatedMutation() throws {
        let external = fixture.appendingPathComponent("outside.swift")
        try Data("struct External {}".utf8).write(to: external)
        for path in ["PROJECT_MEMORY.md", "project_memory.MD",
            workspace.appendingPathComponent("PROJECT_MEMORY.md").path,
            workspace.appendingPathComponent("project_memory.MD").path, external.path, "../outside.swift"] {
            var state = AgentRuntime.AgentState(task: "Create `\(path)`")
            XCTAssertEqual(state.requiredArtifactPaths, [path], "Protected obligations must not disappear")
            state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
                paths: state.requiredArtifactPaths, policy: policy, runID: state.id)
            if !path.hasPrefix("/"), !path.hasPrefix("../") {
                try write(path, Data("owner private project memory".utf8))
            } else if path.hasPrefix(workspace.path + "/") {
                try Data("owner private project memory".utf8).write(to: URL(fileURLWithPath: path))
            }
            state.mutationReceipts = [.init(callID: UUID(), relativePath: "Notes.txt",
                previousContents: nil, resultingContents: Data("unrelated".utf8))]
            state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
            XCTAssertEqual(state.requiredArtifactReceipts.first?.status, .unavailable, path)
            XCTAssertNil(state.requiredArtifactReceipts.first?.contentSHA256, path)
            XCTAssertTrue(state.verifiedRequiredArtifactPaths.isEmpty, path)
            XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.workspaceMutation), path)
        }
        try write("docs/PROJECT_MEMORY.md", Data("ordinary requested document".utf8))
        var ordinary = AgentRuntime.AgentState(task: "Create docs/PROJECT_MEMORY.md")
        ordinary.mutationReceipts = [.init(callID: UUID(), relativePath: "docs/PROJECT_MEMORY.md",
            previousContents: nil, resultingContents: Data("ordinary requested document".utf8))]
        ordinary.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: ordinary, policy: policy)
        XCTAssertEqual(ordinary.verifiedRequiredArtifactPaths, ["docs/PROJECT_MEMORY.md"],
            "Only the reserved root file is protected")
        XCTAssertEqual(try Data(contentsOf: external), Data("struct External {}".utf8))
    }

    func testNamedOutputLimitDoesNotSilentlyConfirmOnlyAPrefix() {
        let names = (0...AgentRequiredArtifactVerifier.maximumPaths).map { "File\($0).swift" }
        var state = AgentRuntime.AgentState(task: "Create the files " + names.joined(separator: ", "))
        XCTAssertEqual(state.requiredArtifactPaths.count, AgentRequiredArtifactVerifier.maximumPaths)
        XCTAssertTrue(state.requiredArtifactPathsOverflowStorage == true)
        state.terminalChangedWorkspaceStorage = true
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.assess(text: "Done.", state: state).remainingWork.isEmpty)
        XCTAssertNil(state.taskContract?.exactAllowedMutationPaths)
    }

    func testNamedAppBundleCannotBeConfirmedByUnrelatedMutationDirectoryOrWindow() async throws {
        var state = AgentRuntime.AgentState(task: "Create PocketLedger.app")
        XCTAssertEqual(state.requiredArtifactPaths, ["PocketLedger.app"])
        state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: state.requiredArtifactPaths, policy: policy, runID: state.id)
        state.mutationReceipts = [.init(callID: UUID(), relativePath: "Notes.txt",
            previousContents: nil, resultingContents: Data("unrelated".utf8))]
        state.advanceWorkspaceRevision()
        state.appWindowObservationReceiptsStorage = [.init(callID: UUID(), revision: state.workspaceRevision, recordedAt: .now)]
        for invalid in ["absent", "empty-directory", "fake-executable", "non-executable", "linked-executable"] {
            if invalid == "empty-directory" {
                try FileManager.default.createDirectory(at: workspace.appendingPathComponent("PocketLedger.app"), withIntermediateDirectories: true)
            } else if invalid == "fake-executable" {
                try writeBundle(executableData: Data("not an executable".utf8))
            } else if invalid == "non-executable" {
                try writeBundle()
                try FileManager.default.setAttributes([.posixPermissions: 0o600],
                    ofItemAtPath: workspace.appendingPathComponent("PocketLedger.app/Contents/MacOS/PocketLedger").path)
            } else if invalid == "linked-executable" {
                let executable = workspace.appendingPathComponent("PocketLedger.app/Contents/MacOS/PocketLedger")
                try FileManager.default.removeItem(at: executable)
                try FileManager.default.createSymbolicLink(at: executable, withDestinationURL: URL(fileURLWithPath: "/usr/bin/true"))
            }
            state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
            XCTAssertTrue(state.verifiedRequiredArtifactPaths.isEmpty, invalid)
            let finished = await AgentRuntime.StateStore(state: state).finish(answer: "Completed.")
            XCTAssertEqual(finished.stopReason, .success, invalid)
            XCTAssertEqual(finished.unconfirmedAtFinishStorage, ["files"], invalid)
        }
    }

    func testCurrentNamedAppBundleNeedsFreshProofAcrossPersistenceAndExecutableChanges() async throws {
        var state = AgentRuntime.AgentState(task: "Create PocketLedger.app and Calculator.swift")
        XCTAssertEqual(state.requiredArtifactPaths, ["PocketLedger.app", "Calculator.swift"])
        state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: state.requiredArtifactPaths, policy: policy, runID: state.id)
        try writeBundle()
        try write("Calculator.swift", Data("struct Calculator {}".utf8))
        state.terminalChangedWorkspaceStorage = true
        state.advanceWorkspaceRevision()
        state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
        XCTAssertEqual(state.verifiedRequiredArtifactPaths, ["PocketLedger.app", "Calculator.swift"])
        let firstBundleReceipt = try XCTUnwrap(state.requiredArtifactReceipts.first)
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        let store = AgentRuntime.StateStore(state: restored)
        let unchecked = await store.snapshot()
        XCTAssertEqual(unchecked.requiredArtifactPaths, state.requiredArtifactPaths)
        XCTAssertEqual(unchecked.requiredArtifactBaselinesStorage, state.requiredArtifactBaselinesStorage)
        XCTAssertTrue(unchecked.requiredArtifactReceipts.isEmpty)
        let unrefreshed = await store.finish(answer: "Ready.")
        XCTAssertEqual(unrefreshed.stopReason, .success)
        _ = await store.noteRequiredArtifactVerification(try AgentRequiredArtifactVerifier.capture(state: unchecked, policy: policy))
        let refreshed = await store.finish(answer: "Ready.")
        XCTAssertEqual(refreshed.stopReason, .success)
        try writeBundle(executableData: Data("#!/bin/sh\nexit 7\n".utf8))
        let modified = try AgentRequiredArtifactVerifier.capture(state: state, policy: policy)
        XCTAssertNotEqual(modified.first?.contentSHA256, firstBundleReceipt.contentSHA256,
            "Current bundle proof includes the real executable bytes")
        var nextRevision = state
        nextRevision.advanceWorkspaceRevision()
        XCTAssertFalse(firstBundleReceipt.isValid(in: nextRevision))
        try writeBundle(executableData: Data("changed into invalid executable".utf8))
        let damagedResume = AgentRuntime.StateStore(state: restored)
        _ = await damagedResume.noteRequiredArtifactVerification(try AgentRequiredArtifactVerifier.capture(state: state, policy: policy))
        let damaged = await damagedResume.finish(answer: "Ready.")
        XCTAssertEqual(damaged.stopReason, .success)
        XCTAssertFalse(damaged.verifiedRequiredArtifactPaths.contains("PocketLedger.app"),
            "A serialized prior bundle digest cannot prove an externally damaged executable")
        try FileManager.default.removeItem(at: workspace.appendingPathComponent("PocketLedger.app/Contents/MacOS/PocketLedger"))
        _ = await store.noteRequiredArtifactVerification(try AgentRequiredArtifactVerifier.capture(state: state, policy: policy))
        let missingExecutable = await store.finish(answer: "Ready.")
        XCTAssertEqual(missingExecutable.stopReason, .success)
        XCTAssertFalse(missingExecutable.verifiedRequiredArtifactPaths.contains("PocketLedger.app"))
        try writeBundle()
        try FileManager.default.removeItem(at: workspace.appendingPathComponent("PocketLedger.app"))
        _ = await store.noteRequiredArtifactVerification(try AgentRequiredArtifactVerifier.capture(state: state, policy: policy))
        let missingBundle = await store.finish(answer: "Ready.")
        XCTAssertEqual(missingBundle.stopReason, .success)
        XCTAssertFalse(missingBundle.verifiedRequiredArtifactPaths.contains("PocketLedger.app"))
    }

    func testPreexistingNamedBundleDoesNotCreditUnrelatedChangeButOrdinaryRepairDoesNotRequireRecreation() throws {
        try writeBundle()
        var creation = AgentRuntime.AgentState(task: "Create PocketLedger.app")
        creation.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: creation.requiredArtifactPaths, policy: policy, runID: creation.id)
        creation.mutationReceipts = [.init(callID: UUID(), relativePath: "Notes.txt",
            previousContents: nil, resultingContents: Data("unrelated".utf8))]
        creation.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: creation, policy: policy)
        XCTAssertTrue(creation.verifiedRequiredArtifactPaths.isEmpty)
        try writeBundle(executableData: Data("#!/bin/sh\nexit 7\n".utf8))
        creation.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(state: creation, policy: policy)
        XCTAssertEqual(creation.verifiedRequiredArtifactPaths, ["PocketLedger.app"])
        var repair = AgentRuntime.AgentState(task: "Fix the existing PocketLedger.app.")
        XCTAssertTrue(repair.requiredArtifactPaths.isEmpty,
            "A repair does not request replacing unchanged named outputs")
        repair.mutationReceipts = creation.mutationReceipts
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: repair).contains(.workspaceMutation))
    }

    func testNamedBundleRejectsInvalidPlistExecutableEscapeAndOversizedExecutable() throws {
        var state = AgentRuntime.AgentState(task: "Create PocketLedger.app")
        state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: state.requiredArtifactPaths, policy: policy, runID: state.id)
        for contents in [Data("not a plist".utf8), try PropertyListSerialization.data(fromPropertyList:
            ["CFBundleExecutable": "../../outside"], format: .xml, options: 0)] {
            try write("PocketLedger.app/Contents/Info.plist", contents)
            XCTAssertTrue(try AgentRequiredArtifactVerifier.capture(state: state, policy: policy).allSatisfy { $0.status != .present })
        }
        try writeBundle()
        let executable = workspace.appendingPathComponent("PocketLedger.app/Contents/MacOS/PocketLedger")
        let handle = try FileHandle(forWritingTo: executable)
        try handle.truncate(atOffset: UInt64(WorkspaceExecutableHashing.maximumBytes + 1))
        try handle.close()
        XCTAssertEqual(try AgentRequiredArtifactVerifier.capture(state: state, policy: policy).first?.status, .tooLarge)
    }

    private func writeBundle(executableData: Data? = nil) throws {
        let plist = try PropertyListSerialization.data(fromPropertyList:
            ["CFBundleExecutable": "PocketLedger", "CFBundlePackageType": "APPL"], format: .xml, options: 0)
        try write("PocketLedger.app/Contents/Info.plist", plist)
        try write("PocketLedger.app/Contents/MacOS/PocketLedger",
                  executableData ?? Data(contentsOf: URL(fileURLWithPath: "/usr/bin/true")))
        try FileManager.default.setAttributes([.posixPermissions: 0o700],
            ofItemAtPath: workspace.appendingPathComponent("PocketLedger.app/Contents/MacOS/PocketLedger").path)
    }

    private func write(_ path: String, _ data: Data) throws {
        let url = workspace.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try data.write(to: url)
    }

    private func capture(
        path: String = "file.txt", expectedText: String = "required", runID: UUID = UUID(),
        revision: AgentRuntime.WorkspaceRevision = .zero
    ) throws -> AgentFileContentReceipt {
        try XCTUnwrap(AgentFileContentVerifier.capture(
            criteria: [.init(path: path, expectedText: expectedText)],
            policy: policy, runID: runID, revision: revision
        ).first)
    }

    func testExactLiteralMatchesBytesIncludingUnicodeWhitespaceAndNewlines() throws {
        let bytes = Data("prefix\n  Привет 👋\n\treturn true\nend".utf8)
        try write("file.txt", bytes)
        let criterion = try Criterion(path: "file.txt", expectedText: "  Привет 👋\n\treturn true\n")
        let now = Date(timeIntervalSince1970: 1_789_888_888)
        var state = AgentRuntime.AgentState(task: "Reviewed file criterion")
        state.applyReviewedTaskContract(try AgentTaskContract(requiredFileContents: [criterion]))
        let receipt = try XCTUnwrap(AgentFileContentVerifier.capture(
            criteria: [criterion], policy: policy, runID: state.id,
            revision: state.workspaceRevision, now: now
        ).first)
        XCTAssertEqual(receipt.status, .matched)
        XCTAssertEqual(receipt.checkedAt, now)
        XCTAssertEqual(receipt.contentSHA256, SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined())
        XCTAssertTrue(receipt.isValid(in: state))
    }

    func testLiteralDoesNotFoldCaseNewlinesOrCanonicallyEquivalentUnicode() throws {
        try write("file.txt", Data("Required\r\n\u{E9}".utf8))
        XCTAssertEqual(try capture(expectedText: "required").status, .notMatched)
        XCTAssertEqual(try capture(expectedText: "Required\n").status, .notMatched)
        XCTAssertEqual(try capture(expectedText: "e\u{301}").status, .notMatched)
        XCTAssertEqual(try capture(expectedText: "\u{E9}").status, .matched)
    }

    func testReceiptCannotCrossRunRevisionOrEditedCriterion() throws {
        try write("file.txt", Data("required".utf8))
        let criterion = try Criterion(path: "file.txt", expectedText: "required")
        var state = AgentRuntime.AgentState(task: "Reviewed file criterion")
        let contract = try AgentTaskContract(requiredFileContents: [criterion])
        state.applyReviewedTaskContract(contract)
        let receipt = try capture(runID: state.id)
        XCTAssertTrue(receipt.isValid(in: state))
        var otherRun = AgentRuntime.AgentState(task: state.task)
        otherRun.applyReviewedTaskContract(contract)
        XCTAssertFalse(receipt.isValid(in: otherRun))
        state.workspaceRevision = .init(sequence: 1, fingerprint: String(repeating: "a", count: 64))
        XCTAssertFalse(receipt.isValid(in: state))
        state.workspaceRevision = .init(sequence: 0, fingerprint: String(repeating: "b", count: 64))
        XCTAssertFalse(receipt.isValid(in: state))
        state.workspaceRevision = .zero
        state.applyReviewedTaskContract(try AgentTaskContract(requiredFileContents: [
            .init(path: "file.txt", expectedText: "different"),
        ]))
        XCTAssertFalse(receipt.isValid(in: state))
        state.applyReviewedTaskContract(try AgentTaskContract())
        XCTAssertFalse(receipt.isValid(in: state))
    }

    func testMatchedReceiptNeedsAWellFormedDigestAndFiniteTimestamp() throws {
        var state = AgentRuntime.AgentState(task: "Reviewed file criterion")
        let criterion = try Criterion(path: "file.txt", expectedText: "required")
        state.applyReviewedTaskContract(try AgentTaskContract(requiredFileContents: [criterion]))
        for digest in [nil, "", String(repeating: "a", count: 63), String(repeating: "A", count: 64), String(repeating: "z", count: 64)] as [String?] {
            let receipt = AgentFileContentReceipt(runID: state.id, criterion: criterion, revision: .zero,
                checkedAt: .now, status: .matched, contentSHA256: digest)
            XCTAssertFalse(receipt.isValid(in: state))
        }
        let digest = String(repeating: "a", count: 64)
        for status in [AgentFileContentReceipt.Status.notMatched, .unavailable, .tooLarge] {
            let receipt = AgentFileContentReceipt(runID: state.id, criterion: criterion, revision: .zero,
                checkedAt: .now, status: status, contentSHA256: digest)
            XCTAssertFalse(receipt.isValid(in: state))
        }
        let invalidDate = AgentFileContentReceipt(runID: state.id, criterion: criterion, revision: .zero,
            checkedAt: Date(timeIntervalSinceReferenceDate: .infinity), status: .matched, contentSHA256: digest)
        XCTAssertFalse(invalidDate.isValid(in: state))
    }

    func testMissingDirectoryAndNonUTF8FilesAreUnavailableWithoutPartialHash() throws {
        XCTAssertEqual(try capture().status, .unavailable)
        try FileManager.default.createDirectory(at: workspace.appendingPathComponent("folder"), withIntermediateDirectories: true)
        XCTAssertEqual(try capture(path: "folder").status, .unavailable)
        try write("file.txt", Data("required".utf8) + Data([0xFF]))
        let invalidText = try capture()
        XCTAssertEqual(invalidText.status, .unavailable)
        XCTAssertNil(invalidText.contentSHA256)
        try write("file.txt", Data())
        let empty = try capture()
        XCTAssertEqual(empty.status, .notMatched)
        XCTAssertNotNil(empty.contentSHA256)
    }

    func testOneMiBFileAllowedButMatchingPrefixOfLargerFileIsNotEvidence() throws {
        let prefix = Data("required".utf8)
        let data = prefix + Data(repeating: 0x61, count: AgentFileContentVerifier.maximumFileBytes - prefix.count)
        try write("file.txt", data)
        XCTAssertEqual(try capture().status, .matched)
        try write("file.txt", data + Data([0x61]))
        let oversized = try capture()
        XCTAssertEqual(oversized.status, .tooLarge)
        XCTAssertNil(oversized.contentSHA256)
    }

    func testReservedRootMemoryPathRemainsUnavailableCaseInsensitively() throws {
        for path in ["project_memory.md", "PROJECT_MEMORY.MD"] {
            try write(path, Data("required".utf8))
            let receipt = try capture(path: path)
            XCTAssertEqual(receipt.status, .unavailable)
            XCTAssertNil(receipt.contentSHA256)
        }
        try write("docs/project_memory.md", Data("required".utf8))
        XCTAssertEqual(try capture(path: "docs/project_memory.md").status, .matched)
    }

    func testSymlinkFileAndParentCannotEscapeWorkspace() throws {
        let external = fixture.appendingPathComponent("External", isDirectory: true)
        try FileManager.default.createDirectory(at: external, withIntermediateDirectories: true)
        let externalFile = external.appendingPathComponent("secret.txt")
        let bytes = Data("required external evidence".utf8)
        try bytes.write(to: externalFile)
        try FileManager.default.createSymbolicLink(at: workspace.appendingPathComponent("file.txt"), withDestinationURL: externalFile)
        try FileManager.default.createSymbolicLink(at: workspace.appendingPathComponent("linked"), withDestinationURL: external)
        for path in ["file.txt", "linked/secret.txt"] {
            let receipt = try capture(path: path)
            XCTAssertEqual(receipt.status, .unavailable)
            XCTAssertNil(receipt.contentSHA256)
        }
        XCTAssertEqual(try Data(contentsOf: externalFile), bytes)
    }

    func testFreshCaptureDetectsExternalChangeEvenWithoutAgentRevisionChange() throws {
        try write("file.txt", Data("required".utf8))
        let runID = UUID()
        let before = try capture(runID: runID)
        try write("file.txt", Data("now absent".utf8))
        let after = try capture(runID: runID)
        XCTAssertEqual(before.status, .matched)
        XCTAssertEqual(after.status, .notMatched)
        XCTAssertEqual(before.revision, after.revision)
        XCTAssertNotEqual(before.contentSHA256, after.contentSHA256)
    }

    func testCaptureReturnsOnlyReviewedCriteriaAndEnforcesCountBoundBeforeReads() throws {
        try write("file.txt", Data("required".utf8))
        try write("unreviewed.txt", Data("other".utf8))
        let criterion = try Criterion(path: "file.txt", expectedText: "required")
        let receipts = try AgentFileContentVerifier.capture(criteria: [criterion], policy: policy, runID: UUID(), revision: .zero)
        XCTAssertEqual(receipts.map(\.criterion), [criterion])
        XCTAssertEqual(try AgentFileContentVerifier.capture(criteria: [], policy: policy, runID: UUID(), revision: .zero), [])
        XCTAssertThrowsError(try AgentFileContentVerifier.capture(
            criteria: Array(repeating: criterion, count: AgentTaskContract.maximumRequiredFileContents + 1),
            policy: policy, runID: UUID(), revision: .zero
        )) {
            XCTAssertEqual($0 as? AgentTaskContractError, .tooManyRequiredFileContents)
        }
    }

    func testCodableKeepsCriterionAndDigestWithoutObservedFileText() throws {
        let privateText = "private-unreviewed-observation-\(UUID().uuidString)"
        try write("file.txt", Data("required\n\(privateText)".utf8))
        let receipt = try capture()
        let encoded = try JSONEncoder().encode(receipt)
        XCTAssertEqual(try JSONDecoder().decode(AgentFileContentReceipt.self, from: encoded), receipt)
        XCTAssertFalse(String(decoding: encoded, as: UTF8.self).contains(privateText))
        XCTAssertTrue(String(decoding: encoded, as: UTF8.self).contains("required"))
        XCTAssertEqual(receipt.contentSHA256?.count, 64)
    }

    func testCanonicalCompletionNeedsFreshReceiptsForEveryReviewedCriterion() throws {
        try write("file.txt", Data("required".utf8))
        try write("second.txt", Data("other".utf8))
        let first = try Criterion(path: "file.txt", expectedText: "required")
        let second = try Criterion(path: "second.txt", expectedText: "second required")
        var state = AgentRuntime.AgentState(task: "Complete the reviewed criteria.")
        state.applyReviewedTaskContract(try AgentTaskContract(requiredFileContents: [first, second]))
        state.verifiedCompletionRequirements.insert(.expectedFileContent)
        XCTAssertTrue(state.completionRequirements.contains(.expectedFileContent))
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.expectedFileContent))
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.assess(text: "Goal achieved. Both files contain the required text.", state: state, includeActionClaims: false).remainingWork.isEmpty)
        state.fileContentReceipts = try AgentFileContentVerifier.capture(
            criteria: [first, second], policy: policy, runID: state.id, revision: state.workspaceRevision
        )
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.expectedFileContent))
        try write("second.txt", Data("second required".utf8))
        state.fileContentReceipts = try AgentFileContentVerifier.capture(
            criteria: [first, second], policy: policy, runID: state.id, revision: state.workspaceRevision
        )
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.expectedFileContent))
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.assess(text: "Done.", state: state, includeActionClaims: false).remainingWork.isEmpty)
        XCTAssertTrue(state.requiredReadReceiptsStorage?.isEmpty ?? true)
        XCTAssertTrue(state.verifiedRequiredReadPaths.isEmpty)
        try write("file.txt", Data("external change".utf8))
        state.fileContentReceipts = try AgentFileContentVerifier.capture(
            criteria: [first, second], policy: policy, runID: state.id, revision: state.workspaceRevision
        )
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.expectedFileContent))
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.assess(text: "Done.", state: state, includeActionClaims: false).remainingWork.isEmpty)
    }

    func testCanonicalCompletionReopensAfterRevisionAndReviewedCriterionChange() throws {
        try write("file.txt", Data("required".utf8))
        let criterion = try Criterion(path: "file.txt", expectedText: "required")
        var state = AgentRuntime.AgentState(task: "Complete the reviewed criterion.")
        state.applyReviewedTaskContract(try AgentTaskContract(requiredFileContents: [criterion]))
        state.fileContentReceipts = [try capture(runID: state.id)]
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.expectedFileContent))
        state.advanceWorkspaceRevision()
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.expectedFileContent))
        state.fileContentReceipts = [try capture(runID: state.id, revision: state.workspaceRevision)]
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.expectedFileContent))
        state.applyReviewedTaskContract(try AgentTaskContract(requiredFileContents: [
            .init(path: "file.txt", expectedText: "other"),
        ]))
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.expectedFileContent))
    }

    func testAgentLoopPersistsFreshVerificationAndReplacesEarlierMatch() async throws {
        try write("file.txt", Data("required".utf8))
        var state = AgentRuntime.AgentState(task: "Complete the reviewed criterion.")
        let criterion = try Criterion(path: "file.txt", expectedText: "required")
        state.applyReviewedTaskContract(try AgentTaskContract(requiredReadPaths: ["file.txt"], requiredFileContents: [criterion]))
        let loop = AgentRuntime.AgentLoop(toolRuntime: try AgentRuntime.ToolRuntime(providers: []), initialState: state)
        await loop.noteFileContentVerification([try capture(runID: state.id)])
        var snapshotValue = await loop.productionSnapshot()
        var snapshot = try XCTUnwrap(snapshotValue)
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: snapshot).contains(.expectedFileContent))
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: snapshot).contains(.requiredFileRead))
        XCTAssertTrue(snapshot.requiredReadReceiptsStorage?.isEmpty ?? true)
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(snapshot))
        XCTAssertEqual(restored.fileContentReceipts, snapshot.fileContentReceipts)
        try write("file.txt", Data("changed".utf8))
        await loop.noteFileContentVerification([try capture(runID: state.id)])
        snapshotValue = await loop.productionSnapshot()
        snapshot = try XCTUnwrap(snapshotValue)
        XCTAssertEqual(snapshot.fileContentReceipts.count, 1)
        XCTAssertEqual(snapshot.fileContentReceipts.first?.status, .notMatched)
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: snapshot).contains(.expectedFileContent))
        await loop.noteFileContentVerification([try capture(runID: UUID())])
        snapshotValue = await loop.productionSnapshot()
        XCTAssertTrue(try XCTUnwrap(snapshotValue).fileContentReceipts.isEmpty)
    }

    func testCancellationRethrowsInsteadOfReturningUnavailableReceipt() async throws {
        try write("file.txt", Data("required".utf8))
        let policy = policy
        let criterion = try Criterion(path: "file.txt", expectedText: "required")
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try AgentFileContentVerifier.capture(criteria: [criterion], policy: policy, runID: UUID(), revision: .zero)
        }
        do {
            _ = try await task.value
            XCTFail("A cancelled verification must not return receipts.")
        } catch is CancellationError {
            // Cancellation belongs to the run owner, not to file availability.
        }
    }
}
