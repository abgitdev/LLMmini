import Foundation
import XCTest
@testable import LLMini

final class PersistentMemoryStoreTests: XCTestCase {
    private func temporaryDirectory(_ label: String = "SessionMemory") throws -> URL {
        let url = TestFixtureDirectory.root.appendingPathComponent(
            "LLMiniTests-\(label)-\(UUID().uuidString)",
            isDirectory: true
        )
        try FileManager.default.createDirectory(
            at: url,
            withIntermediateDirectories: false
        )
        return url
    }

    func testPersonalMemoryLivesOnlyInStoreInstance() async throws {
        let ignoredDiskRoot = try temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: ignoredDiskRoot) }
        let secret = "PRIVATE_SESSION_FACT_\(UUID().uuidString)"

        let firstStore = PersistentMemoryStore(globalRootURL: ignoredDiskRoot)
        let saved = try await firstStore.saveDocument(
            .userMemory,
            content: secret,
            expectedIdentity: nil
        )
        XCTAssertEqual(saved.content, secret)
        let firstContent = try await firstStore.loadDocument(.userMemory).content
        XCTAssertEqual(firstContent, secret)

        let diskEntries = try FileManager.default.contentsOfDirectory(
            at: ignoredDiskRoot,
            includingPropertiesForKeys: nil
        )
        XCTAssertTrue(diskEntries.isEmpty)

        let relaunchedStore = PersistentMemoryStore(globalRootURL: ignoredDiskRoot)
        let relaunchedContent = try await relaunchedStore.loadDocument(.userMemory).content
        XCTAssertEqual(relaunchedContent, "")
    }

    func testProjectMemoryDoesNotCreateWorkspaceFile() async throws {
        let workspace = try temporaryDirectory("Workspace")
        defer { try? FileManager.default.removeItem(at: workspace) }
        let store = PersistentMemoryStore()

        _ = try await store.saveDocument(
            .projectMemory,
            content: "private project context",
            expectedIdentity: nil,
            projectRootPath: workspace.path
        )

        XCTAssertFalse(FileManager.default.fileExists(
            atPath: workspace.appendingPathComponent("project_memory.md").path
        ))
    }

    func testOptimisticSessionEditRejectsStaleIdentity() async throws {
        let store = PersistentMemoryStore()
        let first = try await store.saveDocument(
            .userMemory,
            content: "first",
            expectedIdentity: nil
        )
        _ = try await store.saveDocument(
            .userMemory,
            content: "second",
            expectedIdentity: first.identity
        )

        do {
            _ = try await store.saveDocument(
                .userMemory,
                content: "stale",
                expectedIdentity: first.identity
            )
            XCTFail("Expected stale session identity rejection")
        } catch let error as PersistentMemoryStoreError {
            XCTAssertEqual(error, .documentChanged)
        }
    }

    func testMemorySaveDoesNotTreatCtimeOnlyAsAConflict() async throws {
        let store = PersistentMemoryStore()
        let first = try await store.saveDocument(
            .userMemory,
            content: "first",
            expectedIdentity: nil
        )
        let original = try XCTUnwrap(first.identity)
        let ctimeShifted = RegularFileIdentity(
            device: original.device,
            inode: original.inode,
            size: original.size,
            modificationSeconds: original.modificationSeconds,
            modificationNanoseconds: original.modificationNanoseconds,
            changeSeconds: original.changeSeconds &+ 1,
            changeNanoseconds: original.changeNanoseconds
        )
        XCTAssertNotEqual(original, ctimeShifted)
        XCTAssertTrue(ctimeShifted.matchesContents(of: original))
        let second = try await store.saveDocument(
            .userMemory,
            content: "second",
            expectedIdentity: ctimeShifted
        )
        XCTAssertEqual(second.content, "second")
    }

    func testStructuredFactsAreSessionBoundAndForgettable() async throws {
        let store = PersistentMemoryStore()
        let identifier = try await store.rememberStructuredFact(
            "Prefer concise answers",
            scope: .personal,
            projectRootPath: nil
        )
        let rememberedFact = try await store.structuredFact(
            identifier,
            scope: .personal,
            projectRootPath: nil
        )
        XCTAssertEqual(rememberedFact, "Prefer concise answers")

        try await store.forgetStructuredFact(
            identifier,
            scope: .personal,
            projectRootPath: nil,
            expectedFact: "Prefer concise answers"
        )
        let forgottenFact = try await store.structuredFact(
            identifier,
            scope: .personal,
            projectRootPath: nil
        )
        XCTAssertNil(forgottenFact)
    }

    func testClearAllDropsDocumentsAndWorkspaceBindings() async throws {
        let store = PersistentMemoryStore()
        _ = try await store.saveDocument(
            .agentInstructions,
            content: "session only",
            expectedIdentity: nil
        )
        await store.clearAll()
        let content = try await store.loadDocument(.agentInstructions).content
        XCTAssertEqual(content, "")
    }

    func testDocumentLimitsStillFailClosed() async throws {
        let store = PersistentMemoryStore()
        do {
            _ = try await store.saveDocument(
                .userMemory,
                content: String(
                    repeating: "x",
                    count: PersistentMemoryPolicy.maxDocumentBytes + 1
                ),
                expectedIdentity: nil
            )
            XCTFail("Expected size rejection")
        } catch let error as PersistentMemoryStoreError {
            XCTAssertEqual(
                error,
                .documentTooLarge(
                    fileName: PersistentMemoryKind.userMemory.fileName,
                    maximumBytes: PersistentMemoryPolicy.maxDocumentBytes
                )
            )
        }
    }
}
