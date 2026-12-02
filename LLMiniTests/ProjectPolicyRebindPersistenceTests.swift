import Foundation
import SwiftData
import XCTest
@testable import LLMini

@MainActor
final class ProjectPolicyRebindPersistenceTests: XCTestCase {
    private struct WorkspaceFixture {
        let directory: URL
        let workspace: URL

        init() throws {
            directory = TestFixtureDirectory.root.appendingPathComponent(
                "ProjectPolicyRebind-\(UUID().uuidString)", isDirectory: true
            )
            workspace = directory.appendingPathComponent("Workspace", isDirectory: true)
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
        }

        func replaceWorkspace(retainingAs name: String) throws -> ValidatedWorkspaceRoot {
            try FileManager.default.moveItem(at: workspace, to: directory.appendingPathComponent(name))
            try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
            return try WorkspaceRootValidator.validatedSelectedDirectory(workspace)
        }
    }

#if DEBUG
    func testFailedProjectSaveRestoresOriginalPinnedInodeAndRetryCanRebind() async throws {
        let fixture = try WorkspaceFixture()
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let store = try ChatStore(localStoreURL: fixture.directory.appendingPathComponent("Chats.store"))
        let thread = try store.createThread(mode: .local)
        thread.modelContext?.autosaveEnabled = false
        let original = try WorkspaceRootValidator.validatedSelectedDirectory(fixture.workspace)
        try store.authorizeProjectRoot(original, for: thread, enableFolderAfterRebind: true)
        let memory = PersistentMemoryStore()
        _ = try await memory.projectPolicy(for: fixture.workspace.path)
        let replacement = try fixture.replaceWorkspace(retainingAs: "Original")
        XCTAssertNotEqual(original, replacement)
        await assertPolicyUnavailable(memory, path: fixture.workspace.path)

        let pending = try await memory.beginProjectPolicyRebind(to: replacement)
        store.persistence.simulateSaveFailure(operation: "authorize project folder")
        XCTAssertThrowsError(try store.authorizeProjectRoot(replacement, for: thread))
        await memory.rollbackProjectPolicyRebind(pending)
        await assertPolicyUnavailable(memory, path: fixture.workspace.path)
        XCTAssertEqual(thread.projectPath, original.url.path)
        XCTAssertTrue(thread.projectContextEnabled)

        let retry = try await memory.beginProjectPolicyRebind(to: replacement)
        try store.authorizeProjectRoot(replacement, for: thread, enableAgentAfterRebind: true)
        await memory.commitProjectPolicyRebind(retry)
        let rebound = try await memory.projectPolicy(for: fixture.workspace.path)
        XCTAssertTrue(rebound.matchesValidatedRoot(replacement))
        XCTAssertTrue(thread.agentMode)
    }
#endif

    func testCancelledPickerRestoresPinnedPolicyEvenWhenCompensationTaskIsCancelled() async throws {
        let fixture = try WorkspaceFixture()
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let memory = PersistentMemoryStore()
        _ = try await memory.projectPolicy(for: fixture.workspace.path)
        let replacement = try fixture.replaceWorkspace(retainingAs: "Original")
        let pending = try await memory.beginProjectPolicyRebind(to: replacement)
        let cleanup = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            XCTAssertTrue(Task.isCancelled)
            await memory.rollbackProjectPolicyRebind(pending)
        }
        await cleanup.value
        await assertPolicyUnavailable(memory, path: fixture.workspace.path)
    }

    func testLateRollbackDoesNotReplaceNewerExplicitRebind() async throws {
        let fixture = try WorkspaceFixture()
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let memory = PersistentMemoryStore()
        _ = try await memory.projectPolicy(for: fixture.workspace.path)
        let replacement = try fixture.replaceWorkspace(retainingAs: "Original")
        let pending = try await memory.beginProjectPolicyRebind(to: replacement)
        let newest = try fixture.replaceWorkspace(retainingAs: "Replacement")
        _ = try await memory.rebindProjectPolicy(to: newest)

        await memory.rollbackProjectPolicyRebind(pending)
        let retained = try await memory.projectPolicy(for: fixture.workspace.path)
        XCTAssertTrue(retained.matchesValidatedRoot(newest))
    }

    func testFailedFirstBindingReleasesItsBoundedCacheSlot() async throws {
        let fixture = try WorkspaceFixture()
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let other = fixture.directory.appendingPathComponent("Other", isDirectory: true)
        try FileManager.default.createDirectory(at: other, withIntermediateDirectories: false)
        let memory = PersistentMemoryStore(_maximumCachedProjectPoliciesForTesting: 1)
        let root = try WorkspaceRootValidator.validatedSelectedDirectory(fixture.workspace)
        let pending = try await memory.beginProjectPolicyRebind(to: root)
        await memory.rollbackProjectPolicyRebind(pending)
        let otherPolicy = try await memory.projectPolicy(for: other.path)
        XCTAssertTrue(otherPolicy.matchesValidatedRoot(try WorkspaceRootValidator.validatedDirectory(other)))
    }

    func testOverlappingFailedPickersDoNotResurrectAnAbandonedPolicy() async throws {
        let fixture = try WorkspaceFixture()
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let memory = PersistentMemoryStore()
        let original = try WorkspaceRootValidator.validatedSelectedDirectory(fixture.workspace)
        _ = try await memory.projectPolicy(for: fixture.workspace.path)
        let first = try fixture.replaceWorkspace(retainingAs: "Original")
        let firstPending = try await memory.beginProjectPolicyRebind(to: first)
        let second = try fixture.replaceWorkspace(retainingAs: "FirstReplacement")
        let secondPending = try await memory.beginProjectPolicyRebind(to: second)

        await memory.rollbackProjectPolicyRebind(firstPending)
        await memory.rollbackProjectPolicyRebind(secondPending)
        // Put the abandoned first inode back at the path: a naive previous-value
        // rollback would incorrectly accept it after the second picker fails.
        try FileManager.default.moveItem(at: fixture.workspace,
                                        to: fixture.directory.appendingPathComponent("SecondReplacement"))
        try FileManager.default.moveItem(at: fixture.directory.appendingPathComponent("FirstReplacement"),
                                        to: fixture.workspace)
        await assertPolicyUnavailable(memory, path: fixture.workspace.path)

        try FileManager.default.moveItem(at: fixture.workspace,
                                        to: fixture.directory.appendingPathComponent("Abandoned"))
        try FileManager.default.moveItem(at: fixture.directory.appendingPathComponent("Original"),
                                        to: fixture.workspace)
        let restored = try await memory.projectPolicy(for: fixture.workspace.path)
        XCTAssertTrue(restored.matchesValidatedRoot(original))
    }

    func testEarlierCommittedSelectionSurvivesLaterFailureAndCannotBeRolledBack() async throws {
        let fixture = try WorkspaceFixture()
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let memory = PersistentMemoryStore()
        _ = try await memory.projectPolicy(for: fixture.workspace.path)
        let replacement = try fixture.replaceWorkspace(retainingAs: "Original")
        let saved = try await memory.beginProjectPolicyRebind(to: replacement)
        let newerPending = try await memory.beginProjectPolicyRebind(to: replacement)
        await memory.commitProjectPolicyRebind(saved)
        await memory.rollbackProjectPolicyRebind(newerPending)
        await memory.rollbackProjectPolicyRebind(saved)

        let retained = try await memory.projectPolicy(for: fixture.workspace.path)
        XCTAssertTrue(retained.matchesValidatedRoot(replacement))
    }

    func testProvisionalHistoryIsBoundedAndSuccessfulCommitReleasesIt() async throws {
        let fixture = try WorkspaceFixture()
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let memory = PersistentMemoryStore()
        let root = try WorkspaceRootValidator.validatedSelectedDirectory(fixture.workspace)
        var latest: ProjectPolicyRebind?
        for _ in 0..<PersistentMemoryPolicy.maxPendingProjectRebindsPerPath {
            latest = try await memory.beginProjectPolicyRebind(to: root)
        }
        do {
            _ = try await memory.beginProjectPolicyRebind(to: root)
            XCTFail("Pending rebind histories must remain bounded")
        } catch let error as PersistentMemoryStoreError {
            XCTAssertEqual(error, .projectRebindCapacityReached)
        }
        await memory.commitProjectPolicyRebind(try XCTUnwrap(latest))
        let next = try await memory.beginProjectPolicyRebind(to: root)
        await memory.rollbackProjectPolicyRebind(next)
        let retained = try await memory.projectPolicy(for: fixture.workspace.path)
        XCTAssertTrue(retained.matchesValidatedRoot(root))
    }

    func testOrdinaryReadsKeepCommittedAuthorityUntilReplacementSaveCommits() async throws {
        let fixture = try WorkspaceFixture()
        defer { try? FileManager.default.removeItem(at: fixture.directory) }
        let memory = PersistentMemoryStore()
        let original = try WorkspaceRootValidator.validatedSelectedDirectory(fixture.workspace)
        _ = try await memory.projectPolicy(for: fixture.workspace.path)
        let unchangedSelection = try await memory.beginProjectPolicyRebind(to: original)
        let stillCommitted = try await memory.projectPolicy(for: fixture.workspace.path)
        XCTAssertTrue(stillCommitted.matchesValidatedRoot(original))
        await memory.rollbackProjectPolicyRebind(unchangedSelection)

        let replacement = try fixture.replaceWorkspace(retainingAs: "Original")
        let pendingSave = try await memory.beginProjectPolicyRebind(to: replacement)
        await assertPolicyUnavailable(memory, path: fixture.workspace.path)
        await memory.commitProjectPolicyRebind(pendingSave)
        let savedReplacement = try await memory.projectPolicy(for: fixture.workspace.path)
        XCTAssertTrue(savedReplacement.matchesValidatedRoot(replacement))
    }

    private func assertPolicyUnavailable(_ memory: PersistentMemoryStore, path: String) async {
        do {
            _ = try await memory.projectPolicy(for: path)
            XCTFail("A failed or cancelled explicit rebind must retain the stale inode restriction")
        } catch let error as PersistentMemoryStoreError {
            XCTAssertEqual(error, .invalidProjectRoot)
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }
}
