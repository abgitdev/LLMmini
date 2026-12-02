import Foundation
import XCTest
@testable import LLMini

final class Build99GitStatusPresentationTests: XCTestCase {
    func testParsesBranchOrdinaryRenameUnmergedAndUntrackedRecords() throws {
        let raw = [
            "# branch.oid abcdef0123456789",
            "# branch.head feature/files",
            "# branch.upstream origin/feature/files",
            "# branch.ab +3 -2",
            "1 M. N... 100644 100644 100644 a b Sources/App.swift",
            "2 RM N... 100644 100644 100644 a b R100 Sources/New Name.swift",
            "Sources/Old Name.swift",
            "u UU N... 100644 100644 100644 100644 a b c Conflict.txt",
            "? Notes/new.txt",
            "? Assets/",
            "! ignored.log",
            "1 MM N... 100644 100644 100644 a b Both.swift",
            "1 D. N... 100644 000000 000000 a b StagedDelete.swift",
            "1 .D N... 100644 100644 000000 a b WorkingDelete.swift",
            "",
        ].joined(separator: "\0")

        let status = GitStatusPresentation.parse(raw)
        XCTAssertEqual(status.branch.head, "feature/files")
        XCTAssertEqual(status.branch.upstream, "origin/feature/files")
        XCTAssertEqual(status.branch.ahead, 3)
        XCTAssertEqual(status.branch.behind, 2)
        XCTAssertEqual(status.changes.count, 9)
        XCTAssertEqual(status.changes[0].path, "Sources/App.swift")
        XCTAssertTrue(status.changes[0].hasStagedChanges)
        XCTAssertFalse(status.changes[0].hasWorkingChanges)
        XCTAssertEqual(status.changes[1].kind, .renamed)
        XCTAssertEqual(status.changes[1].path, "Sources/New Name.swift")
        XCTAssertEqual(status.changes[1].originalPath, "Sources/Old Name.swift")
        XCTAssertTrue(status.changes[1].hasStagedChanges)
        XCTAssertTrue(status.changes[1].hasWorkingChanges)
        XCTAssertEqual(status.changes[2].kind, .unmerged)
        XCTAssertEqual(status.changes[3].kind, .untrackedFile)
        XCTAssertEqual(status.changes[4].kind, .untrackedDirectory)
        XCTAssertEqual(status.changes[5].kind, .ignored)
        XCTAssertTrue(status.changes[6].hasStagedChanges)
        XCTAssertTrue(status.changes[6].hasWorkingChanges)
        XCTAssertTrue(status.changes[7].isDeleted)
        XCTAssertTrue(status.changes[8].isDeleted)
        XCTAssertFalse(status.hasUnparsedRecords)
        XCTAssertFalse(status.isClean)
    }

    func testMalformedRecordsAreExplicitAndUnknownHeadersAreIgnored() {
        let status = GitStatusPresentation.parse(
            "# future.extension value\0broken record\0# branch.head (detached)\0"
        )
        XCTAssertEqual(status.unparsedRecordCount, 1)
        XCTAssertTrue(status.hasUnparsedRecords)
        XCTAssertFalse(status.isClean)
        XCTAssertEqual(status.branch.displayName, "Detached HEAD")
    }

    func testDetachedHeadUsesBoundedObjectID() {
        let status = GitStatusPresentation.parse(
            "# branch.oid 1234567890abcdef\0# branch.head (detached)\0"
        )
        XCTAssertEqual(status.branch.displayName, "Detached at 12345678")
        XCTAssertTrue(status.isClean)
    }
}

final class Build99GitPatchSectionsTests: XCTestCase {
    func testSelectsExactSectionFromSingleAndMultiFilePatches() {
        let first = patch(path: "Sources/App.swift", body: "-old\n+new")
        let second = patch(path: "Sources/Other.swift", body: "-before\n+after")
        let combined = first + second

        XCTAssertEqual(
            GitPatchSections.section(for: "Sources/App.swift", in: first).section,
            first
        )
        let selected = GitPatchSections.section(for: "Sources/Other.swift", in: combined)
        XCTAssertTrue(selected.section?.contains("+after") == true)
        XCTAssertFalse(selected.section?.contains("+new") == true)
    }

    func testRenameMatchesOldAndNewPaths() {
        let patch = """
        diff --git a/Old Name.swift b/New Name.swift
        similarity index 90%
        rename from Old Name.swift
        rename to New Name.swift
        """
        let selected = GitPatchSections.section(
            for: "New Name.swift",
            originalPath: "Old Name.swift",
            in: patch
        )
        XCTAssertNotNil(selected.section)
        XCTAssertNil(selected.diagnostic)
    }

    func testBinaryNoNewlineAndDeletedSectionsRemainWhole() throws {
        let binary = "diff --git a/image.png b/image.png\nBinary files a/image.png and b/image.png differ\n"
        XCTAssertTrue(GitPatchSections.section(for: "image.png", in: binary).section?.contains("Binary files") == true)

        let noNewline = "diff --git a/a.txt b/a.txt\n@@ -1 +1 @@\n-old\n\\ No newline at end of file\n+new\n"
        XCTAssertTrue(GitPatchSections.section(for: "a.txt", in: noNewline).section?.contains("No newline") == true)

        let deleted = "diff --git a/gone.txt b/gone.txt\ndeleted file mode 100644\n--- a/gone.txt\n+++ /dev/null\n"
        XCTAssertTrue(GitPatchSections.section(for: "gone.txt", in: deleted).section?.contains("deleted file mode") == true)
    }

    func testDoesNotUseSubstringPathMatching() {
        let patch = patch(path: "Sources/AppDelegate.swift", body: "+value")
        XCTAssertNil(GitPatchSections.section(for: "Sources/App.swift", in: patch).section)
    }

    func testUnquotedSpacesAndQuotedEscapesCyrillicQuoteAndBackslash() {
        let spaced = patch(path: "Folder/My File.swift", body: "+space")
        XCTAssertNotNil(GitPatchSections.section(for: "Folder/My File.swift", in: spaced).section)

        let quoted = #"diff --git "a/\320\226\"\\.txt" "b/\320\226\"\\.txt""#
            + "\n+quoted\n"
        XCTAssertNotNil(GitPatchSections.section(for: "Ж\"\\.txt", in: quoted).section)

        let cyrillic = #"diff --git "a/\320\230\321\201\321\202\320\276\321\207\320\275\320\270\320\272\320\270/App.swift" "b/\320\230\321\201\321\202\320\276\321\207\320\275\320\270\320\272\320\270/App.swift""#
            + "\n+cyrillic\n"
        XCTAssertNotNil(GitPatchSections.section(
            for: "Источники/App.swift",
            in: cyrillic
        ).section)
    }

    func testOverlongDecodedPathSurfacesDiagnostic() {
        let longPath = String(repeating: "a", count: WorkspacePathPolicy.maximumPathLabelBytes + 1)
        let selected = GitPatchSections.section(
            for: longPath,
            in: patch(path: longPath, body: "+too long")
        )
        XCTAssertNil(selected.section)
        XCTAssertEqual(selected.diagnostic, GitPatchSections.unsafePathDiagnostic)
    }

    private func patch(path: String, body: String) -> String {
        "diff --git a/\(path) b/\(path)\n--- a/\(path)\n+++ b/\(path)\n@@ -1 +1 @@\n\(body)\n"
    }
}

final class Build99WorkspaceInspectorPolicyTests: XCTestCase {
    func testAvailabilityRequiresSingleThreadAndValidFolder() {
        XCTAssertTrue(WorkspaceInspectorAvailability.isAvailable(
            hasCurrentThread: true,
            hasValidProjectPath: true,
            isSplitView: false
        ))
        XCTAssertFalse(WorkspaceInspectorAvailability.isAvailable(
            hasCurrentThread: true,
            hasValidProjectPath: true,
            isSplitView: true
        ))
        XCTAssertFalse(WorkspaceInspectorAvailability.isAvailable(
            hasCurrentThread: true,
            hasValidProjectPath: false,
            isSplitView: false
        ))
    }

    func testExactly500EntriesDoNotTruncateAnd501Do() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-Build99-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        for index in 0..<501 {
            let name = String(format: "file-%03d.txt", index)
            try Data().write(to: root.appendingPathComponent(name))
        }

        let policy = WorkspacePathPolicy(rootURL: root)
        let first500 = try policy.enumerateRecursively(
            maximumEntries: 500,
            maximumDepth: 0,
            skipHidden: true
        )
        XCTAssertEqual(first500.entries.count, 500)
        XCTAssertFalse(WorkspaceTreePage.make(from: first500).isTruncated)

        let first501 = try policy.enumerateRecursively(
            maximumEntries: 501,
            maximumDepth: 0,
            skipHidden: true
        )
        let page = WorkspaceTreePage.make(from: first501)
        XCTAssertEqual(page.entries.count, 500)
        XCTAssertTrue(page.isTruncated)
    }

    func testDepthZeroPolicyTruncationFlagIsNotAVisibleCountSentinel() {
        let snapshot = WorkspaceEnumerationSnapshot(
            entries: [WorkspaceEnumerationEntry(
                relativePath: "Folder",
                kind: .directory,
                byteCount: nil
            )],
            isTruncated: true
        )
        XCTAssertFalse(WorkspaceTreePage.make(from: snapshot).isTruncated)
    }
}

final class WorkspaceGitRepositoriesTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    private func root() throws -> URL {
        let root = TestFixtureDirectory.root.appendingPathComponent("GitDiscovery-\(UUID())")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    func testNoRepositoryAndInitializationRequiresApproval() async throws {
        let root = try root()
        defer { try? FileManager.default.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        XCTAssertTrue(try WorkspaceGitRepositories.discover(policy: policy).isEmpty)
        let denied = try await WorkspaceGitRepositories.initialize(policy: policy, approved: false)
        XCTAssertFalse(denied)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent(".git").path))
        let initialized = try await WorkspaceGitRepositories.initialize(policy: policy, approved: true)
        XCTAssertTrue(initialized)
        XCTAssertEqual(try WorkspaceGitRepositories.discover(policy: policy).map(\.path), [root.path])
        let raw = try await XCTUnwrap(GitSandboxRunner.bundledIfAvailable()).run(rootURL: root, operation: .status)
        XCTAssertEqual(GitStatusPresentation.parse(raw).branch.head, "main")
    }

    @MainActor
    func testImmediateChildRepositoryIsFoundAndDisplayed() async throws {
        let root = try root()
        defer { try? FileManager.default.removeItem(at: root) }
        let child = root.appendingPathComponent("App")
        try FileManager.default.createDirectory(at: child, withIntermediateDirectories: true)
        _ = try await WorkspaceGitRepositories.initialize(policy: WorkspacePathPolicy(rootURL: child), approved: true)
        try Data("import SwiftUI\n".utf8).write(to: child.appendingPathComponent("App.swift"))
        XCTAssertEqual(try WorkspaceGitRepositories.discover(policy: WorkspacePathPolicy(rootURL: root)).map(\.path), [child.path])
        let model = WorkspaceInspectorModel(rootURL: root, threadKey: "fixture")
        model.refreshGit()
        let deadline = Date().addingTimeInterval(10)
        while model.gitIsLoading && Date() < deadline { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertNil(model.gitError)
        XCTAssertEqual(model.selectedRepository?.path, child.path)
        XCTAssertEqual(model.gitStatus?.branch.head, "main")
        XCTAssertTrue(model.gitStatus?.changes.contains { $0.path == "App.swift" } == true)
        if let change = model.gitStatus?.changes.first { model.selectGitChange(change) }
        while model.detailIsLoading && Date() < deadline { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(model.detailDocument?.text, "import SwiftUI\n")
        model.close()
    }

    func testDiscoveryDoesNotFollowLinksOrSearchGrandchildren() throws {
        let root = try root(), outside = try self.root()
        defer { for url in [root, outside] { try? FileManager.default.removeItem(at: url) } }
        try FileManager.default.createDirectory(at: outside.appendingPathComponent(".git"), withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("linked"), withDestinationURL: outside)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("a/b/.git"), withIntermediateDirectories: true)
        XCTAssertTrue(try WorkspaceGitRepositories.discover(policy: WorkspacePathPolicy(rootURL: root)).isEmpty)
    }
}
