import Foundation
import SwiftData
import XCTest
@testable import LLMini

final class ProjectPersistenceTests: XCTestCase {
    // SwiftData can retain SQLite handles beyond a test scope. Keep these
    // owned fixture files until the external runner has joined the test host.
    @MainActor
    private final class Fixture {
        let directory: URL
        let storeURL: URL
        let store: ChatStore
        let thread: ChatThread
        let first: ValidatedWorkspaceRoot
        let second: ValidatedWorkspaceRoot

        init() throws {
            directory = TestFixtureDirectory.root.appendingPathComponent("ProjectPersistence-\(UUID())")
            let firstURL = directory.appendingPathComponent("First", isDirectory: true)
            let secondURL = directory.appendingPathComponent("Second", isDirectory: true)
            try FileManager.default.createDirectory(at: firstURL, withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: secondURL, withIntermediateDirectories: true)
            first = try WorkspaceRootValidator.validatedDirectory(firstURL)
            second = try WorkspaceRootValidator.validatedDirectory(secondURL)
            storeURL = directory.appendingPathComponent("Chats.store")
            store = try ChatStore(localStoreURL: storeURL)
            thread = try store.createThread(mode: .local)
            thread.modelContext?.autosaveEnabled = false
        }

        func fresh() throws -> ModelContext {
            ModelContext(try LocalChatStore.makeContainer(at: storeURL))
        }

        func savedThread(_ context: ModelContext) throws -> ChatThread {
            try XCTUnwrap(context.fetch(FetchDescriptor<ChatThread>()).first { $0.id == thread.id })
        }
    }

    @MainActor
    func testProjectAndRequestedModesSaveTogetherBeforeReturning() throws {
        let f = try Fixture()
        try f.store.authorizeProjectRoot(f.first, for: f.thread,
                                        enableFolderAfterRebind: true, enableAgentAfterRebind: true)
        let fresh = try f.fresh()
        let thread = try f.savedThread(fresh)
        let project = try XCTUnwrap(fresh.fetch(FetchDescriptor<ProjectRecord>()).first)
        XCTAssertEqual(thread.projectPath, f.first.url.path)
        XCTAssertEqual(thread.projectBookmarkData, project.bookmarkData)
        XCTAssertEqual(thread.projectIdentifierStorage, project.id.uuidString.lowercased())
        XCTAssertTrue(thread.projectContextEnabled)
        XCTAssertTrue(thread.agentMode)
        XCTAssertEqual(thread.contextTokens, 0)
    }

    @MainActor
    func testFailedNewProjectRestoresExactSettingsAndPreservesUnrelatedPendingAnswer() throws {
        let f = try Fixture()
        try f.store.authorizeProjectRoot(f.first, for: f.thread, enableFolderAfterRebind: true)
        try f.store.updateChatSettings(f.thread, operation: "seed project settings") {
            $0.contextTokens = 57
            $0.workspaceAccessMode = .fullAccessInFolder
        }
        let before = ChatSettingsSnapshot(f.thread)
        let bookmark = f.thread.projectBookmarkData
        let identifier = f.thread.projectIdentifierStorage
        let sibling = try f.store.createThread(mode: .local)
        let answer = StoredMessage(role: "assistant", content: "Original")
        let session = try f.store.persistence.session(for: sibling.modelContext, operation: "seed sibling")
        try session.insert(answer)
        try session.update(answer) { $0.thread = sibling }
        try session.save(operation: "seed sibling")
        answer.content = "Pending answer must survive"

        f.store.persistence.simulateSaveFailure(operation: "authorize project folder")
        XCTAssertThrowsError(try f.store.authorizeProjectRoot(f.second, for: f.thread,
                                                            enableAgentAfterRebind: true))
        XCTAssertEqual(ChatSettingsSnapshot(f.thread), before)
        XCTAssertEqual(f.thread.projectPath, f.first.url.path)
        XCTAssertEqual(f.thread.projectBookmarkData, bookmark)
        XCTAssertEqual(f.thread.projectIdentifierStorage, identifier)
        XCTAssertEqual(answer.content, "Pending answer must survive")
        try session.save(operation: "save unrelated answer")
        let fresh = try f.fresh()
        XCTAssertEqual(try fresh.fetch(FetchDescriptor<ProjectRecord>()).map(\.rootPath), [f.first.url.path])
        XCTAssertEqual(ChatSettingsSnapshot(try f.savedThread(fresh)), before)
        XCTAssertTrue(try fresh.fetch(FetchDescriptor<StoredMessage>()).contains { $0.content == answer.content })
        try f.store.authorizeProjectRoot(f.second, for: f.thread, enableAgentAfterRebind: true)
        XCTAssertEqual(f.thread.projectPath, f.second.url.path)
        XCTAssertEqual(f.thread.workspaceAccessMode, .askEveryTime)
    }

    @MainActor
    func testFailedExistingProjectRestoresProjectMetadata() throws {
        let f = try Fixture()
        try f.store.authorizeProjectRoot(f.first, for: f.thread)
        let context = try XCTUnwrap(f.thread.modelContext)
        let project = try XCTUnwrap(context.fetch(FetchDescriptor<ProjectRecord>()).first)
        let session = try f.store.persistence.session(for: context, operation: "seed project name")
        try session.update(project) {
            $0.name = "Owner project label"
            $0.updatedAt = Date(timeIntervalSince1970: 1234)
        }
        try session.save(operation: "seed project name")
        let bookmark = project.bookmarkData
        f.store.persistence.simulateSaveFailure(operation: "authorize project folder")
        XCTAssertThrowsError(try f.store.authorizeProjectRoot(f.first, for: f.thread))
        XCTAssertEqual(project.name, "Owner project label")
        XCTAssertEqual(project.updatedAt, Date(timeIntervalSince1970: 1234))
        XCTAssertEqual(project.bookmarkData, bookmark)
        try session.save(operation: "unrelated later save")
        let fresh = try f.fresh()
        let saved = try XCTUnwrap(fresh.fetch(FetchDescriptor<ProjectRecord>()).first)
        XCTAssertEqual(saved.name, "Owner project label")
        XCTAssertEqual(saved.updatedAt, project.updatedAt)
    }

    @MainActor
    func testTypedPathFailureRetainsAuthorityThenSuccessfulEditClearsIt() throws {
        let f = try Fixture()
        try f.store.authorizeProjectRoot(f.first, for: f.thread,
                                        enableFolderAfterRebind: true, enableAgentAfterRebind: true)
        let bookmark = f.thread.projectBookmarkData
        f.store.persistence.simulateSaveFailure(operation: "save project path")
        XCTAssertThrowsError(try f.store.updateProjectPath(f.second.url.path, for: f.thread))
        XCTAssertEqual(f.thread.projectPath, f.first.url.path)
        XCTAssertEqual(f.thread.projectBookmarkData, bookmark)
        XCTAssertTrue(f.thread.agentMode)
        try f.store.updateProjectPath(f.second.url.path, for: f.thread)
        let fresh = try f.fresh()
        let saved = try f.savedThread(fresh)
        XCTAssertEqual(saved.projectPath, f.second.url.path)
        XCTAssertNil(saved.projectBookmarkData)
        XCTAssertNil(saved.projectIdentifierStorage)
        XCTAssertNil(saved.workspaceAccessModeStorage)
        XCTAssertFalse(saved.agentMode)
        XCTAssertFalse(saved.projectContextEnabled)
    }

    @MainActor
    func testForeignAndDeletedThreadsCannotGainProjectAuthority() throws {
        let f = try Fixture()
        let foreign = try ChatStore(unavailableReason: "Explicit foreign project fixture")
        let foreignThread = try foreign.createThread(mode: .temporary)
        XCTAssertThrowsError(try f.store.authorizeProjectRoot(f.first, for: foreignThread))
        XCTAssertThrowsError(try f.store.updateProjectPath(f.first.url.path, for: foreignThread))
        XCTAssertNil(foreignThread.projectPath)
        let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "delete project thread")
        try session.delete(f.thread)
        XCTAssertThrowsError(try f.store.authorizeProjectRoot(f.first, for: f.thread))
    }

    @MainActor
    func testTrailingSpaceProjectBookmarkRestoresExactFolder() throws {
        let f = try Fixture()
        let plainURL = f.directory.appendingPathComponent("Project", isDirectory: true)
        let selectedURL = f.directory.appendingPathComponent("Project ", isDirectory: true)
        try FileManager.default.createDirectory(at: plainURL, withIntermediateDirectories: false)
        try FileManager.default.createDirectory(at: selectedURL, withIntermediateDirectories: false)
        let root = try WorkspaceRootValidator.validatedSelectedDirectory(selectedURL)
        try f.store.authorizeProjectRoot(root, for: f.thread,
            projectAccessMode: .askBeforeChanges, accessURL: selectedURL)
        let identifier = f.thread.id
        let bookmark = try XCTUnwrap(f.thread.projectBookmarkData)
        XCTAssertEqual(f.thread.projectPath, root.url.path)
        XCTAssertTrue(root.url.path.hasSuffix("Project "))
        try f.store.shutdown()

        let reopened = try ChatStore(localStoreURL: f.storeURL)
        defer { try? reopened.shutdown() }
        let restored = try XCTUnwrap(reopened.threads.first { $0.id == identifier })
        XCTAssertEqual(restored.projectPath, root.url.path)
        XCTAssertEqual(ProjectFolderSelection.validatedPath(restored.projectPath), root.url.path)
        XCTAssertNotEqual(restored.projectPath, WorkspaceRootValidator.normalizedURL(plainURL).path)
        XCTAssertNotNil(restored.projectBookmarkData)
        XCTAssertFalse(bookmark.isEmpty)
        XCTAssertNil(reopened.projectAccessRestorationErrors[identifier])
        XCTAssertTrue(restored.agentMode)
        XCTAssertTrue(restored.projectContextEnabled)
    }

    @MainActor
    func testMismatchedOriginalAccessURLCannotAuthorizeAnotherRoot() throws {
        let f = try Fixture()
        try f.store.authorizeProjectRoot(f.first, for: f.thread, enableAgentAfterRebind: true)
        let settings = ChatSettingsSnapshot(f.thread)
        let bookmark = f.thread.projectBookmarkData
        let identifier = f.thread.projectIdentifierStorage
        XCTAssertThrowsError(try f.store.authorizeProjectRoot(f.first, for: f.thread,
            projectAccessMode: .chatOnly, accessURL: f.second.url)) { error in
            guard let validationError = error as? WorkspaceRootValidationError,
                  case .invalidDirectory = validationError else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
        XCTAssertEqual(ChatSettingsSnapshot(f.thread), settings)
        XCTAssertEqual(f.thread.projectPath, f.first.url.path)
        XCTAssertEqual(f.thread.projectBookmarkData, bookmark)
        XCTAssertEqual(f.thread.projectIdentifierStorage, identifier)
        let fresh = try f.fresh()
        XCTAssertEqual(try fresh.fetch(FetchDescriptor<ProjectRecord>()).map(\.rootPath), [f.first.url.path])
    }

    @MainActor
    func testCorruptBookmarkRestorationIsVisibleAndReauthorizationClearsError() throws {
        let f = try Fixture()
        try f.store.authorizeProjectRoot(f.first, for: f.thread, enableAgentAfterRebind: true)
        let corrupt = Data([0, 1, 2, 3])
        let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "seed corrupt bookmark")
        try session.update(f.thread) { $0.projectBookmarkData = corrupt }
        try session.save(operation: "seed corrupt bookmark")
        let identifier = f.thread.id
        try f.store.shutdown()

        let reopened = try ChatStore(localStoreURL: f.storeURL)
        defer { try? reopened.shutdown() }
        let restored = try XCTUnwrap(reopened.threads.first { $0.id == identifier })
        XCTAssertFalse(try XCTUnwrap(reopened.projectAccessRestorationErrors[identifier]).isEmpty)
        XCTAssertEqual(restored.projectBookmarkData, corrupt)
        XCTAssertEqual(restored.projectPath, f.first.url.path)
        try reopened.authorizeProjectRoot(f.first, for: restored, accessURL: f.first.url)
        XCTAssertNil(reopened.projectAccessRestorationErrors[identifier])
        XCTAssertNotEqual(restored.projectBookmarkData, corrupt)
    }

    @MainActor
    func testBookmarkForRegularFileCannotRestoreDirectoryAccess() throws {
        let f = try Fixture()
        let file = f.directory.appendingPathComponent("not-a-project.txt")
        try Data("fixture".utf8).write(to: file)
        let bookmark = try file.bookmarkData(options: WorkspaceBookmarkPolicy.creationOptions,
                                             includingResourceValuesForKeys: nil, relativeTo: nil)
        let session = try f.store.persistence.session(for: f.thread.modelContext, operation: "seed file bookmark")
        try session.update(f.thread) {
            $0.projectPath = file.path
            $0.projectBookmarkData = bookmark
        }
        try session.save(operation: "seed file bookmark")
        let identifier = f.thread.id
        try f.store.shutdown()

        let reopened = try ChatStore(localStoreURL: f.storeURL)
        defer { try? reopened.shutdown() }
        let restored = try XCTUnwrap(reopened.threads.first { $0.id == identifier })
        XCTAssertNotNil(reopened.projectAccessRestorationErrors[identifier])
        XCTAssertEqual(restored.projectBookmarkData, bookmark)
        XCTAssertNil(ProjectFolderSelection.validatedPath(restored.projectPath))
        try reopened.updateProjectPath(nil, for: restored)
        XCTAssertNil(reopened.projectAccessRestorationErrors[identifier])
        XCTAssertNil(restored.projectBookmarkData)
        XCTAssertNil(restored.projectPath)
    }
}
