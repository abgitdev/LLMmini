// LOCAL IMPLEMENTATION TEST DRAFT. Matches the accompanying candidate files.
// Not copied into LLMiniTests, compiled or executed; see implementation/README.md.
import Foundation
import SwiftData
import XCTest
@testable import LLMini

#if DEBUG
final class StructuredMemoryFactRepositoryTests: XCTestCase {
    @MainActor
    private final class Fixture {
        let root: URL
        let url: URL
        let store: ChatStore
        let local: ChatThread
        let temporary: ChatThread

        init() throws {
            root = TestFixtureDirectory.root.appendingPathComponent("FactDraft-\(UUID())")
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            url = root.appendingPathComponent("Chats.store")
            store = try ChatStore(localStoreURL: url)
            local = try store.createThread(mode: .local)
            temporary = try store.createThread(mode: .temporary)
            local.modelContext?.autosaveEnabled = false
            temporary.modelContext?.autosaveEnabled = false
        }

        func access(_ storage: MemoryFactStorage = .local,
                    scope: MemoryFactScope = .personal) throws -> MemoryFactAccess {
            try store.setMemoryFactStorage(storage, for: local)
            return try store.memoryFactAccess(for: local, scope: scope)
        }

        func freshLocalFacts() throws -> [MemoryFactSnapshot] {
            // Independent disk reader, deliberately without reusing owner context.
            let fresh = try ChatStore(localStoreURL: url)
            let chat = try XCTUnwrap(fresh.threads.first { $0.id == local.id })
            let access = try fresh.memoryFactAccess(for: chat, scope: .personal)
            return try fresh.structuredMemoryFacts.list(access)
        }
    }

    @MainActor
    private func fixture() throws -> Fixture {
        let value = try Fixture()
        // Release fixture/container ownership before deleting its files in the
        // final integrated helper. Do not remove an open SQLite store in teardown.
        // This draft intentionally retains outputs rather than pretending that
        // a safe disposal helper already exists.
        return value
    }

    @MainActor
    func testDurableCreateEditAndDeleteAreVisibleToAnIndependentDiskOwner() throws {
        let f = try fixture()
        let access = try f.access()
        let first = try f.store.structuredMemoryFacts.remember(
            "Prefer concise answers", access: access, origin: .manual)
        XCTAssertTrue(first.didChange)
        XCTAssertEqual(try f.freshLocalFacts(), [first.fact])

        let changed = try f.store.structuredMemoryFacts.update(id: first.fact.id,
            expectedRevision: first.fact.revision, text: "Prefer detailed answers", access: access)
        XCTAssertEqual(changed.fact.id, first.fact.id)
        XCTAssertEqual(changed.fact.createdAt, first.fact.createdAt)
        XCTAssertNotEqual(changed.fact.revision, first.fact.revision)
        XCTAssertEqual(try f.freshLocalFacts(), [changed.fact])

        try f.store.structuredMemoryFacts.delete(id: changed.fact.id,
            expectedRevision: changed.fact.revision, access: access)
        XCTAssertTrue(try f.freshLocalFacts().isEmpty)
    }

    @MainActor
    func testNewOwnerAfterReleaseRestoresLocalFactButNotSessionFact() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("FactOwnerReopen-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let url = root.appendingPathComponent("Chats.store")
        let saved: (UUID, MemoryFactSnapshot) = try autoreleasepool {
            let store = try ChatStore(localStoreURL: url)
            let chat = try store.createThread(mode: .local)
            let session = try store.memoryFactAccess(for: chat, scope: .personal)
            _ = try store.structuredMemoryFacts.remember("Session fact", access: session, origin: .manual)
            try store.setMemoryFactStorage(.local, for: chat)
            let local = try store.memoryFactAccess(for: chat, scope: .personal)
            let fact = try store.structuredMemoryFacts.remember("Durable fact", access: local, origin: .manual).fact
            return (chat.id, fact)
        }
        let reopened = try ChatStore(localStoreURL: url)
        let chat = try XCTUnwrap(reopened.threads.first { $0.id == saved.0 })
        let local = try reopened.memoryFactAccess(for: chat, scope: .personal)
        XCTAssertEqual(try reopened.structuredMemoryFacts.list(local), [saved.1])
        try reopened.setMemoryFactStorage(.session, for: chat)
        let session = try reopened.memoryFactAccess(for: chat, scope: .personal)
        XCTAssertTrue(try reopened.structuredMemoryFacts.list(session).isEmpty)
        // This proves owner release/reopen, not physical process restart.
    }

    @MainActor
    func testStorageSelectionABAInvalidatesTheOldAccessValue() throws {
        let f = try fixture()
        let old = try f.store.memoryFactAccess(for: f.local, scope: .personal)
        try f.store.setMemoryFactStorage(.local, for: f.local)
        try f.store.setMemoryFactStorage(.session, for: f.local)
        XCTAssertThrowsError(try f.store.structuredMemoryFacts.remember(
            "Old approval must not commit", access: old, origin: .manual)) {
            XCTAssertEqual($0 as? MemoryFactError, .accessChanged)
        }
        let current = try f.store.memoryFactAccess(for: f.local, scope: .personal)
        XCTAssertTrue(try f.store.structuredMemoryFacts.list(current).isEmpty)
    }

    @MainActor
    func testUnavailableStoreCannotReportADurableMemoryCommit() throws {
        let store = try ChatStore(unavailableReason: "Explicit unavailable Local fixture")
        let chat = try store.createThread(mode: .local)
        XCTAssertThrowsError(try store.setMemoryFactStorage(.local, for: chat)) {
            XCTAssertEqual($0 as? MemoryFactError, .localUnavailable)
        }
        let access = try store.memoryFactAccess(for: chat, scope: .personal)
        let fact = try store.structuredMemoryFacts.remember("Session remains available",
            access: access, origin: .manual).fact
        XCTAssertEqual(fact.storage, .session)
    }

    @MainActor
    func testSessionIsTheDefaultAndClearSessionDoesNotDeleteExplicitLocalFacts() throws {
        let f = try fixture()
        let session = try f.store.memoryFactAccess(for: f.local, scope: .personal)
        let ram = try f.store.structuredMemoryFacts.remember(
            "Only this app session", access: session, origin: .manual)
        XCTAssertEqual(ram.fact.storage, .session)
        let local = try f.access(.local)
        let disk = try f.store.structuredMemoryFacts.remember(
            "Explicit saved fact", access: local, origin: .manual)
        f.store.structuredMemoryFacts.clearSession()
        XCTAssertEqual(try f.freshLocalFacts(), [disk.fact])
        let sessionAgain = try f.access(.session)
        XCTAssertTrue(try f.store.structuredMemoryFacts.list(sessionAgain).isEmpty)
        // The old token cannot revive authority after storage choice changes.
        XCTAssertThrowsError(try f.store.structuredMemoryFacts.list(local)) {
            XCTAssertEqual($0 as? MemoryFactError, .accessChanged)
        }
    }

    @MainActor
    func testTemporaryStorageFlagCannotAuthorizeDurableFacts() throws {
        let f = try fixture()
        f.temporary.isTemporaryStorage = false
        XCTAssertThrowsError(try f.store.setMemoryFactStorage(.local, for: f.temporary)) {
            XCTAssertEqual($0 as? MemoryFactError, .localUnavailable)
        }
        let access = try f.store.memoryFactAccess(for: f.temporary, scope: .personal)
        let fact = try f.store.structuredMemoryFacts.remember(
            "Temporary stays in RAM", access: access, origin: .manual)
        XCTAssertEqual(fact.fact.storage, .session)
        let durable = try f.access(.local)
        XCTAssertTrue(try f.store.structuredMemoryFacts.list(durable).isEmpty)
    }

    @MainActor
    func testDedupKeepsIdentityDateRevisionAndDoesNotMergeDifferentFacts() throws {
        let f = try fixture()
        let access = try f.access()
        let first = try f.store.structuredMemoryFacts.remember(
            "Café preference", access: access, origin: .manual)
        let duplicate = try f.store.structuredMemoryFacts.remember(
            "  Cafe\u{301} preference\n", access: access, origin: .manual)
        XCTAssertFalse(duplicate.didChange)
        XCTAssertEqual(duplicate.fact, first.fact)
        let distinct = try f.store.structuredMemoryFacts.remember(
            "Do not use café preference", access: access, origin: .manual)
        XCTAssertNotEqual(distinct.fact.id, first.fact.id)
        XCTAssertEqual(try f.store.structuredMemoryFacts.list(access).count, 2)
    }

    @MainActor
    func testStaleEditDeleteAndABARevisionAreRefused() throws {
        let f = try fixture()
        let access = try f.access()
        let a = try f.store.structuredMemoryFacts.remember("A", access: access, origin: .manual).fact
        let b = try f.store.structuredMemoryFacts.update(id: a.id, expectedRevision: a.revision,
            text: "B", access: access).fact
        let again = try f.store.structuredMemoryFacts.update(id: b.id, expectedRevision: b.revision,
            text: "A", access: access).fact
        XCTAssertNotEqual(again.revision, a.revision)
        XCTAssertThrowsError(try f.store.structuredMemoryFacts.update(id: a.id,
            expectedRevision: a.revision, text: "Stale", access: access)) {
            XCTAssertEqual($0 as? MemoryFactError, .staleRevision)
        }
        XCTAssertThrowsError(try f.store.structuredMemoryFacts.delete(id: a.id,
            expectedRevision: a.revision, access: access)) {
            XCTAssertEqual($0 as? MemoryFactError, .staleRevision)
        }
        XCTAssertEqual(try f.freshLocalFacts(), [again])
    }

    @MainActor
    func testEditCollisionRefusesInsteadOfSilentlyDeletingAnotherFact() throws {
        let f = try fixture()
        let access = try f.access()
        let a = try f.store.structuredMemoryFacts.remember("A", access: access, origin: .manual).fact
        let b = try f.store.structuredMemoryFacts.remember("B", access: access, origin: .manual).fact
        XCTAssertThrowsError(try f.store.structuredMemoryFacts.update(id: b.id,
            expectedRevision: b.revision, text: " A ", access: access)) {
            XCTAssertEqual($0 as? MemoryFactError, .duplicateOf(a.id))
        }
        XCTAssertEqual(Set(try f.freshLocalFacts().map(\.id)), Set([a.id, b.id]))
    }

    @MainActor
    func testFailedCreateCannotAppearDuringLaterUnrelatedChatSave() throws {
        let f = try fixture()
        let access = try f.access()
        let pending = "Preserve pending sibling response"
        f.local.title = pending
        f.store.persistence.simulateSaveFailure(operation: "save structured memory create")
        XCTAssertThrowsError(try f.store.structuredMemoryFacts.remember(
            "Rejected fact", access: access, origin: .manual))
        XCTAssertEqual(f.local.title, pending)
        XCTAssertTrue(try f.store.structuredMemoryFacts.list(access).isEmpty)
        try f.store.saveLocalChanges()
        XCTAssertTrue(try f.freshLocalFacts().isEmpty)
        XCTAssertEqual(f.local.title, pending)
    }

    @MainActor
    func testFailedEditAndDeleteRestoreOnlyTheFactDelta() throws {
        let f = try fixture()
        let access = try f.access()
        let a = try f.store.structuredMemoryFacts.remember("Keep", access: access, origin: .manual).fact
        let pending = "Unsaved other chat setting"
        f.local.systemPrompt = pending
        f.store.persistence.simulateSaveFailure(operation: "save structured memory update")
        XCTAssertThrowsError(try f.store.structuredMemoryFacts.update(id: a.id,
            expectedRevision: a.revision, text: "Rejected edit", access: access))
        XCTAssertEqual(try f.store.structuredMemoryFacts.list(access), [a])
        XCTAssertEqual(f.local.systemPrompt, pending)
        f.store.persistence.simulateSaveFailure(operation: "save structured memory delete")
        XCTAssertThrowsError(try f.store.structuredMemoryFacts.delete(id: a.id,
            expectedRevision: a.revision, access: access))
        XCTAssertEqual(try f.store.structuredMemoryFacts.list(access), [a])
        XCTAssertEqual(f.local.systemPrompt, pending)
        try f.store.saveLocalChanges()
        XCTAssertEqual(try f.freshLocalFacts(), [a])
        // Failure does not consume a valid expected revision; an explicit retry works.
        try f.store.structuredMemoryFacts.delete(id: a.id, expectedRevision: a.revision, access: access)
        XCTAssertTrue(try f.freshLocalFacts().isEmpty)
    }

    @MainActor
    func testForeignRepositoryAndDeletedChatCannotReuseAccess() throws {
        let a = try fixture()
        let b = try fixture()
        let access = try a.access()
        XCTAssertThrowsError(try b.store.structuredMemoryFacts.list(access)) {
            XCTAssertEqual($0 as? MemoryFactError, .foreignAccess)
        }
        try a.store.delete([a.local])
        XCTAssertThrowsError(try a.store.structuredMemoryFacts.remember(
            "No resurrection", access: access, origin: .manual))
    }

    @MainActor
    func testWorkspaceDedupIsScopedAndReplacedRootCannotReuseAccess() throws {
        let f = try fixture()
        let workspace = f.root.appendingPathComponent("workspace")
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
        try f.store.updateProjectPath(workspace.path, for: f.local)
        let binding = try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path)
        let project = try f.access(.local, scope: .workspace(binding))
        let personal = try f.store.memoryFactAccess(for: f.local, scope: .personal)
        let first = try f.store.structuredMemoryFacts.remember("Shared text", access: personal, origin: .manual).fact
        let second = try f.store.structuredMemoryFacts.remember("Shared text", access: project, origin: .manual).fact
        XCTAssertNotEqual(first.id, second.id)
        XCTAssertEqual(try f.store.structuredMemoryFacts.list(personal), [first])
        let old = f.root.appendingPathComponent("old-owned-workspace")
        try FileManager.default.moveItem(at: workspace, to: old)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
        XCTAssertThrowsError(try f.store.structuredMemoryFacts.list(project)) {
            XCTAssertEqual($0 as? MemoryFactError, .workspaceChanged)
        }
        XCTAssertEqual(try f.store.structuredMemoryFacts.list(personal), [first])
    }

    @MainActor
    func testInvalidTextIsRejectedBeforeAnyRecordIsSaved() throws {
        let f = try fixture()
        let access = try f.access()
        for text in [" \n\t", "NUL\0content", String(repeating: "x", count: 2_049)] {
            XCTAssertThrowsError(try f.store.structuredMemoryFacts.remember(
                text, access: access, origin: .manual)) {
                XCTAssertEqual($0 as? MemoryFactError, .invalidText)
            }
        }
        XCTAssertTrue(try f.store.structuredMemoryFacts.list(access).isEmpty)
        XCTAssertTrue(try f.freshLocalFacts().isEmpty)
    }

    @MainActor
    func testCommittedProjectSelectionABAKeepsFactsButRefusesOldAccess() throws {
        let f = try fixture()
        let a = f.root.appendingPathComponent("ProjectA", isDirectory: true)
        let b = f.root.appendingPathComponent("ProjectB", isDirectory: true)
        for url in [a, b] { try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false) }
        try f.store.updateProjectPath(a.path, for: f.local)
        let binding = try AgentRuntime.WorkspaceRootBinding.capture(path: a.path)
        let old = try f.access(.local, scope: .workspace(binding))
        let fact = try f.store.structuredMemoryFacts.remember("A scoped fact", access: old, origin: .manual).fact

        try f.store.updateProjectPath(b.path, for: f.local)
        try f.store.updateProjectPath(a.path, for: f.local)
        XCTAssertEqual(try AgentRuntime.WorkspaceRootBinding.capture(path: a.path), binding)
        XCTAssertThrowsError(try f.store.structuredMemoryFacts.delete(id: fact.id,
            expectedRevision: fact.revision, access: old)) {
            XCTAssertEqual($0 as? MemoryFactError, .accessChanged)
        }
        let current = try f.store.memoryFactAccess(for: f.local, scope: .workspace(binding))
        XCTAssertNotEqual(current.selectionRevision, old.selectionRevision)
        XCTAssertEqual(try f.store.structuredMemoryFacts.list(current), [fact])
        let fresh = try ChatStore(localStoreURL: f.url)
        let saved = try XCTUnwrap(fresh.threads.first { $0.id == f.local.id })
        XCTAssertEqual(saved.projectPath, a.path)
        XCTAssertEqual(saved.memoryFactSelectionRevision, current.selectionRevision)
    }

    @MainActor
    func testFailedProjectSelectionRestoresAccessAndCannotResurfaceOnLaterSave() throws {
        let f = try fixture()
        let a = f.root.appendingPathComponent("ProjectA", isDirectory: true)
        let b = f.root.appendingPathComponent("ProjectB", isDirectory: true)
        for url in [a, b] { try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false) }
        try f.store.updateProjectPath(a.path, for: f.local)
        let binding = try AgentRuntime.WorkspaceRootBinding.capture(path: a.path)
        let old = try f.access(.local, scope: .workspace(binding))
        let fact = try f.store.structuredMemoryFacts.remember("Retain A", access: old, origin: .manual).fact
        f.local.title = "Pending sibling title"
        f.store.persistence.simulateSaveFailure(operation: "save project path")
        XCTAssertThrowsError(try f.store.updateProjectPath(b.path, for: f.local))
        XCTAssertEqual(f.local.projectPath, a.path)
        XCTAssertEqual(f.local.memoryFactSelectionRevision, old.selectionRevision)
        XCTAssertEqual(f.local.title, "Pending sibling title")
        XCTAssertEqual(try f.store.memoryFactAccess(for: f.local, scope: .workspace(binding)), old)
        XCTAssertEqual(try f.store.structuredMemoryFacts.list(old), [fact])
        try f.store.saveLocalChanges()
        let fresh = try ChatStore(localStoreURL: f.url)
        let saved = try XCTUnwrap(fresh.threads.first { $0.id == f.local.id })
        XCTAssertEqual(saved.projectPath, a.path)
        XCTAssertEqual(saved.memoryFactSelectionRevision, old.selectionRevision)
        XCTAssertEqual(saved.title, "Pending sibling title")
    }

    @MainActor
    func testExplicitProjectReauthorizationInvalidatesAccessOnlyAfterSuccessfulSave() throws {
        let f = try fixture()
        let url = f.root.appendingPathComponent("SelectedProject", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: false)
        let root = try WorkspaceRootValidator.validatedSelectedDirectory(url)
        try f.store.authorizeProjectRoot(root, for: f.local)
        let binding = try AgentRuntime.WorkspaceRootBinding.capture(path: url.path)
        let old = try f.access(.local, scope: .workspace(binding))
        f.store.persistence.simulateSaveFailure(operation: "authorize project folder")
        XCTAssertThrowsError(try f.store.authorizeProjectRoot(root, for: f.local))
        XCTAssertEqual(try f.store.memoryFactAccess(for: f.local, scope: .workspace(binding)), old)
        XCTAssertTrue(try f.store.structuredMemoryFacts.list(old).isEmpty)

        try f.store.authorizeProjectRoot(root, for: f.local)
        XCTAssertThrowsError(try f.store.structuredMemoryFacts.list(old)) {
            XCTAssertEqual($0 as? MemoryFactError, .accessChanged)
        }
        try f.store.shutdown()
    }

    @MainActor
    func testFailedStorageSelectionRestoresModeAndRevisionWithoutDiscardingPendingChat() throws {
        let f = try fixture()
        let old = try f.store.memoryFactAccess(for: f.local, scope: .personal)
        XCTAssertEqual(old.storage, .session)
        f.local.systemPrompt = "Pending prompt"
        f.store.persistence.simulateSaveFailure(operation: "save structured memory storage")
        XCTAssertThrowsError(try f.store.setMemoryFactStorage(.local, for: f.local))
        XCTAssertNil(f.local.memoryFactStorageRaw)
        XCTAssertEqual(f.local.memoryFactSelectionRevision, old.selectionRevision)
        XCTAssertEqual(try f.store.memoryFactAccess(for: f.local, scope: .personal), old)
        XCTAssertEqual(f.local.systemPrompt, "Pending prompt")
        try f.store.saveLocalChanges()
        let fresh = try ChatStore(localStoreURL: f.url)
        let saved = try XCTUnwrap(fresh.threads.first { $0.id == f.local.id })
        XCTAssertNil(saved.memoryFactStorageRaw)
        XCTAssertEqual(saved.memoryFactSelectionRevision, old.selectionRevision)
        XCTAssertEqual(saved.systemPrompt, "Pending prompt")
        XCTAssertEqual(try fresh.memoryFactAccess(for: saved, scope: .personal).storage, .session)
    }

    @MainActor
    func testDurableFactCommitDoesNotSaveAnUnrelatedPendingChatChange() throws {
        let f = try fixture()
        let access = try f.access()
        let savedTitle = f.local.title
        f.local.title = "Pending chat title must remain pending"
        let fact = try f.store.structuredMemoryFacts.remember("Committed fact", access: access, origin: .manual).fact
        let fresh = try ChatStore(localStoreURL: f.url)
        let saved = try XCTUnwrap(fresh.threads.first { $0.id == f.local.id })
        XCTAssertEqual(saved.title, savedTitle)
        XCTAssertEqual(try fresh.structuredMemoryFacts.list(
            fresh.memoryFactAccess(for: saved, scope: .personal)), [fact])
        XCTAssertEqual(f.local.title, "Pending chat title must remain pending")
    }

    @MainActor
    func testUnknownStorageAndForeignToolOriginFailBeforeAnyMutation() throws {
        let f = try fixture()
        let access = try f.access()
        XCTAssertThrowsError(try f.store.structuredMemoryFacts.remember("Foreign call",
            access: access, origin: .agentTool(threadID: UUID(), callID: UUID()))) {
            XCTAssertEqual($0 as? MemoryFactError, .foreignAccess)
        }
        f.local.memoryFactStorageRaw = "future-storage"
        XCTAssertThrowsError(try f.store.memoryFactAccess(for: f.local, scope: .personal)) {
            XCTAssertEqual($0 as? MemoryFactError, .invalidStorageSelection)
        }
        f.local.memoryFactStorageRaw = MemoryFactStorage.local.rawValue
        XCTAssertTrue(try f.store.structuredMemoryFacts.list(access).isEmpty)
        XCTAssertTrue(try f.freshLocalFacts().isEmpty)
    }

    @MainActor
    func testSuccessfulStoreShutdownDropsSessionFactsAndPreservesLocalFacts() throws {
        let f = try fixture()
        let session = try f.access(.session)
        _ = try f.store.structuredMemoryFacts.remember("RAM", access: session, origin: .manual)
        let local = try f.access(.local)
        let fact = try f.store.structuredMemoryFacts.remember("Local", access: local, origin: .manual).fact
        try f.store.shutdown()
        XCTAssertEqual(try f.freshLocalFacts(), [fact])
        let after = try f.access(.session)
        XCTAssertTrue(try f.store.structuredMemoryFacts.list(after).isEmpty)
    }
}
#endif
