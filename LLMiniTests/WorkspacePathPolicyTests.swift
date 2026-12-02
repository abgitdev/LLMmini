import XCTest
import Darwin
@testable import LLMini

final class WorkspacePathPolicyTests: XCTestCase {
    private let fm = FileManager.default

    private func temporaryDirectory() throws -> URL {
        let url = TestFixtureDirectory.root.appendingPathComponent("WorkspacePathPolicyTests-\(UUID().uuidString)")
        try fm.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    private func overwriteInPlace(
        _ url: URL,
        data: Data,
        restoringTimesFrom originalStatus: stat
    ) throws {
        let descriptor = url.path.withCString { path in
            Darwin.open(path, O_WRONLY | O_TRUNC | O_CLOEXEC | O_NOFOLLOW)
        }
        guard descriptor >= 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        defer { Darwin.close(descriptor) }
        try data.withUnsafeBytes { rawBuffer in
            var written = 0
            while written < rawBuffer.count {
                let count = Darwin.write(
                    descriptor,
                    rawBuffer.baseAddress?.advanced(by: written),
                    rawBuffer.count - written
                )
                guard count >= 0 else {
                    if errno == EINTR { continue }
                    throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
                }
                written += count
            }
        }
        guard Darwin.fsync(descriptor) == 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
        var timestamps = [
            originalStatus.st_atimespec,
            originalStatus.st_mtimespec,
        ]
        let timeResult = url.path.withCString { path in
            timestamps.withUnsafeBufferPointer { buffer in
                Darwin.utimensat(AT_FDCWD, path, buffer.baseAddress, 0)
            }
        }
        guard timeResult == 0 else {
            throw NSError(domain: NSPOSIXErrorDomain, code: Int(errno))
        }
    }

    func testNormalizesMacCompatibilityAliasBeforeNoFollowWalk() throws {
        #if os(macOS)
        let alias = URL(fileURLWithPath: "/var", isDirectory: true)
        let normalized = WorkspaceRootValidator.normalizedURL(alias)
        let validated = try WorkspaceRootValidator.validatedDirectory(alias)
        let policy = WorkspacePathPolicy(rootURL: alias)

        XCTAssertEqual(normalized.path, "/private/var")
        XCTAssertEqual(validated.url.path, "/private/var")
        XCTAssertEqual(policy.workspaceRoot.path, "/private/var")
        XCTAssertTrue(policy.matchesValidatedRoot(validated))
        #endif
    }

    func testValidatesDirectorySelectedByOpenPanel() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }

        let validated = try WorkspaceRootValidator.validatedSelectedDirectory(root)

        XCTAssertEqual(validated.url.path, WorkspaceRootValidator.normalizedURL(root).path)
    }

    func testSelectedFolderWithTrailingSpaceRemainsDistinctFromTrimmedNeighbor() throws {
        let parent = try temporaryDirectory()
        defer { try? fm.removeItem(at: parent) }
        let selected = parent.appendingPathComponent("Workspace ", isDirectory: true)
        let neighbor = parent.appendingPathComponent("Workspace", isDirectory: true)
        try fm.createDirectory(at: selected, withIntermediateDirectories: false)
        try fm.createDirectory(at: neighbor, withIntermediateDirectories: false)
        try Data("selected".utf8).write(to: selected.appendingPathComponent("marker.txt"))
        try Data("neighbor".utf8).write(to: neighbor.appendingPathComponent("marker.txt"))

        let root = try WorkspaceRootValidator.validatedSelectedDirectory(selected)
        let other = try WorkspaceRootValidator.validatedDirectory(neighbor)
        XCTAssertNotEqual(root, other)
        XCTAssertEqual(ProjectFolderSelection.validatedPath(selected.path), root.url.path)
        XCTAssertTrue(root.url.path.hasSuffix("Workspace "))
        let policy = WorkspacePathPolicy(rootURL: root.url)
        let file = try policy.existingFileURL(for: "marker.txt")
        XCTAssertEqual(try String(contentsOf: file, encoding: .utf8), "selected")
        XCTAssertThrowsError(try policy.existingFileURL(for: "../Workspace/marker.txt"))
    }

    func testProjectFolderStatusRetainsExactMissingPathAndRejectsSymlinkedAncestor() throws {
        let parent = try temporaryDirectory()
        defer { try? fm.removeItem(at: parent) }
        let real = parent.appendingPathComponent("Real", isDirectory: true)
        let child = real.appendingPathComponent("Project ", isDirectory: true)
        let alias = parent.appendingPathComponent("Alias", isDirectory: true)
        try fm.createDirectory(at: child, withIntermediateDirectories: true)
        try fm.createSymbolicLink(at: alias, withDestinationURL: real)
        let aliasedChild = alias.appendingPathComponent("Project ", isDirectory: true)
        XCTAssertThrowsError(try WorkspaceRootValidator.validatedSelectedDirectory(aliasedChild))
        XCTAssertNil(ProjectFolderSelection.validatedPath(aliasedChild.path))
        XCTAssertNotNil(ProjectFolderSelection.status(aliasedChild.path).errorMessage)

        let missing = parent.appendingPathComponent("Missing ", isDirectory: true).path
        guard case .unavailable(let originalPath, let reason) = ProjectFolderSelection.status(missing) else {
            return XCTFail("Missing folder was not reported")
        }
        XCTAssertEqual(originalPath, missing)
        XCTAssertFalse(reason.isEmpty)
        XCTAssertNil(ProjectFolderSelection.validatedPath(" " + child.path))
    }

    func testSelectedDirectoryValidationRejectsSymlinkedAncestor() throws {
        let parent = try temporaryDirectory()
        defer { try? fm.removeItem(at: parent) }
        let realRoot = parent.appendingPathComponent("real", isDirectory: true)
        let alias = parent.appendingPathComponent("alias", isDirectory: true)
        try fm.createDirectory(at: realRoot, withIntermediateDirectories: false)
        try fm.createSymbolicLink(at: alias, withDestinationURL: realRoot)

        XCTAssertThrowsError(
            try WorkspaceRootValidator.validatedSelectedDirectory(alias)
        )
    }

    func testAllowsNestedRelativePathUnderRoot() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        let fileURL = root.appendingPathComponent("Sources/Feature/File.swift")
        try fm.createDirectory(at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try "import Foundation\n".write(to: fileURL, atomically: true, encoding: .utf8)

        let resolved = try policy.existingFileURL(for: "Sources/Feature/File.swift")
        XCTAssertEqual(resolved.standardizedFileURL.path, fileURL.standardizedFileURL.path)
    }

    func testCheckpointDeleteRequiresExactInspectedIdentity() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        _ = try policy.createFileExclusively(
            at: "created.txt",
            data: Data("agent output".utf8)
        )
        let expected = try policy.fileIdentity(at: "created.txt")

        try policy.deleteFile(at: "created.txt", expectedIdentity: expected)

        XCTAssertFalse(fm.fileExists(atPath: root.appendingPathComponent("created.txt").path))
        _ = try policy.createFileExclusively(
            at: "created.txt",
            data: Data("user replacement".utf8)
        )
        XCTAssertThrowsError(
            try policy.deleteFile(at: "created.txt", expectedIdentity: expected)
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .fileIdentityChanged("created.txt")
            )
        }
        XCTAssertEqual(
            try String(contentsOf: root.appendingPathComponent("created.txt"), encoding: .utf8),
            "user replacement"
        )
    }

    func testRejectsAbsolutePathOutsideRoot() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        let absoluteInside = root.appendingPathComponent("allowed.txt").path
        let absoluteOutside = TestFixtureDirectory.root.appendingPathComponent("outside.txt").path

        // Absolute paths inside the project resolve to the same relative labels as ordinary workspace paths.
        XCTAssertEqual(try policy.writableURL(forNewFile: absoluteInside).lastPathComponent, "allowed.txt")
        XCTAssertThrowsError(try policy.writableURL(forNewFile: absoluteOutside))
        XCTAssertThrowsError(try policy.writableURL(forNewFile: policy.workspaceRoot.path + "/../outside.txt"))
        XCTAssertThrowsError(try policy.existingFileURL(for: root.appendingPathComponent("missing.txt").path))
    }

    func testRejectsDotDotTraversal() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        XCTAssertThrowsError(try policy.writableURL(forNewFile: "sub/../safe.txt"))
        XCTAssertThrowsError(try policy.writableURL(forNewFile: "sub/../../outside.txt"))
    }

    func testRejectsNormalizedTraversalLikeSubDotDotOutside() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        XCTAssertThrowsError(try policy.existingFileURL(for: "nested/../outside.txt"))
        XCTAssertThrowsError(try policy.existingFileURL(for: "nested/./safe.txt"))
    }

    func testRejectsSymlinkEscapeExistingParent() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let external = try temporaryDirectory()
        defer { try? fm.removeItem(at: external) }
        let policy = WorkspacePathPolicy(rootURL: root)

        let link = root.appendingPathComponent("escape")
        let externalFile = external.appendingPathComponent("outside.txt")
        try fm.createSymbolicLink(atPath: link.path, withDestinationPath: external.path)
        try "trusted".write(to: externalFile, atomically: true, encoding: .utf8)

        XCTAssertThrowsError(try policy.existingFileURL(for: "escape/outside.txt"))
        XCTAssertThrowsError(try policy.writableURL(forNewFile: "escape/new.txt"))

        XCTAssertEqual(try String(contentsOf: externalFile, encoding: .utf8), "trusted")
        XCTAssertFalse(fm.fileExists(atPath: external.appendingPathComponent("new.txt").path))
    }

    func testRejectsEmptyOrInvalidPathLabels() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        let invalidLabels = [
            "",
            ".",
            "folder//file.txt",
            "folder/./file.txt",
            "folder/\u{0000}file.txt",
        ]
        for label in invalidLabels {
            XCTAssertThrowsError(try policy.writableURL(forNewFile: label))
        }
    }

    func testRejectsLabelsComponentsAndDepthBeyondPolicyLimits() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        let oversizedLabel = String(
            repeating: "a",
            count: WorkspacePathPolicy.maximumPathLabelBytes + 1
        )
        let oversizedASCIIComponent = String(
            repeating: "a",
            count: WorkspacePathPolicy.maximumPathComponentBytes + 1
        )
        let oversizedUTF8Component = String(
            repeating: "é",
            count: (WorkspacePathPolicy.maximumPathComponentBytes / 2) + 1
        )
        let tooManyComponents = Array(
            repeating: "a",
            count: WorkspacePathPolicy.maximumPathComponents + 1
        ).joined(separator: "/")

        for label in [
            oversizedLabel,
            oversizedASCIIComponent,
            oversizedUTF8Component,
            tooManyComponents,
        ] {
            XCTAssertThrowsError(
                try policy.prospectiveWritableURL(forNewFile: label)
            )
        }
        XCTAssertFalse(fm.fileExists(atPath: root.appendingPathComponent("a").path))
    }

    func testRejectsNonCanonicalPathForNewFileParent() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let external = try temporaryDirectory()
        defer { try? fm.removeItem(at: external) }
        let policy = WorkspacePathPolicy(rootURL: root)

        let link = root.appendingPathComponent("bad-parent")
        try fm.createSymbolicLink(atPath: link.path, withDestinationPath: external.path)

        XCTAssertThrowsError(try policy.writableURL(forNewFile: "bad-parent/nested/new.txt"))
        XCTAssertFalse(fm.fileExists(atPath: external.appendingPathComponent("nested/new.txt").path))
    }

    func testPreservesSafeNestedWrites() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        let path = "nested/feature/smoke.txt"
        let target = try policy.writableURL(forNewFile: path)
        let source = "ok"
        try source.write(to: target, atomically: true, encoding: .utf8)

        let loaded = try String(contentsOf: target, encoding: .utf8)
        XCTAssertEqual(loaded, source)
        XCTAssertTrue(
            WorkspaceRootValidator.normalizedURL(target).pathComponents
                .starts(with: policy.workspaceRoot.pathComponents)
        )
        XCTAssertEqual(target.lastPathComponent, "smoke.txt")
    }

    func testProspectiveWriteValidationHasNoFilesystemSideEffects() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        let target = try policy.prospectiveWritableURL(
            forNewFile: "nested/pending/file.txt"
        )

        XCTAssertEqual(
            WorkspaceRootValidator.normalizedURL(target).path,
            WorkspaceRootValidator.normalizedURL(
                root.appendingPathComponent("nested/pending/file.txt")
            ).path
        )
        XCTAssertFalse(
            fm.fileExists(atPath: root.appendingPathComponent("nested").path)
        )
    }

    func testRejectsWorkspaceRootReplacementBeforeDirectWrite() throws {
        let root = try temporaryDirectory()
        let movedRoot = root.deletingLastPathComponent()
            .appendingPathComponent("WorkspacePathPolicyMoved-\(UUID().uuidString)")
        let external = try temporaryDirectory()
        defer {
            try? fm.removeItem(at: root)
            try? fm.removeItem(at: movedRoot)
            try? fm.removeItem(at: external)
        }
        let policy = WorkspacePathPolicy(rootURL: root)

        try fm.moveItem(at: root, to: movedRoot)
        try fm.createSymbolicLink(
            at: root,
            withDestinationURL: external
        )

        XCTAssertThrowsError(
            try policy.prospectiveWritableURL(forNewFile: "outside.txt")
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .workspaceIdentityChanged
            )
        }
        XCTAssertThrowsError(try policy.listTarget(for: nil))
        XCTAssertFalse(
            fm.fileExists(atPath: external.appendingPathComponent("outside.txt").path)
        )
    }

    func testDescriptorBackedReadIsBoundedAndReturnsIdentity() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        try Data("abcdef".utf8).write(to: root.appendingPathComponent("input.txt"))

        let snapshot = try policy.readFile(at: "input.txt", maximumBytes: 3)

        XCTAssertEqual(snapshot.data, Data("abc".utf8))
        XCTAssertTrue(snapshot.isTruncated)
        XCTAssertEqual(snapshot.identity, try policy.fileIdentity(at: "input.txt"))
    }

    func testDescriptorBackedReadRejectsSymlinkAtEveryComponent() throws {
        let root = try temporaryDirectory()
        let external = try temporaryDirectory()
        defer {
            try? fm.removeItem(at: root)
            try? fm.removeItem(at: external)
        }
        let policy = WorkspacePathPolicy(rootURL: root)
        try Data("outside".utf8).write(to: external.appendingPathComponent("secret.txt"))
        try fm.createSymbolicLink(
            at: root.appendingPathComponent("linked-parent"),
            withDestinationURL: external
        )
        try fm.createSymbolicLink(
            at: root.appendingPathComponent("linked-file"),
            withDestinationURL: external.appendingPathComponent("secret.txt")
        )

        XCTAssertThrowsError(
            try policy.readFile(at: "linked-parent/secret.txt", maximumBytes: 32)
        )
        XCTAssertThrowsError(
            try policy.readFile(at: "linked-file", maximumBytes: 32)
        )
        XCTAssertThrowsError(try policy.fileIdentity(at: "linked-file"))
    }

    func testExclusiveCreateMakesAnchoredParentsAndDoesNotOverwrite() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        let identity = try policy.createFileExclusively(
            at: "nested/generated/result.txt",
            data: Data("first".utf8)
        )

        XCTAssertEqual(
            try String(
                contentsOf: root.appendingPathComponent("nested/generated/result.txt"),
                encoding: .utf8
            ),
            "first"
        )
        XCTAssertEqual(
            identity,
            try policy.fileIdentity(at: "nested/generated/result.txt")
        )
        let permissions = try XCTUnwrap(
            fm.attributesOfItem(
                atPath: root.appendingPathComponent("nested/generated/result.txt").path
            )[.posixPermissions] as? NSNumber
        )
        XCTAssertEqual(permissions.intValue & 0o777, 0o600)
        XCTAssertThrowsError(
            try policy.createFileExclusively(
                at: "nested/generated/result.txt",
                data: Data("second".utf8)
            )
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .fileAlreadyExists("nested/generated/result.txt")
            )
        }
        XCTAssertEqual(
            try String(
                contentsOf: root.appendingPathComponent("nested/generated/result.txt"),
                encoding: .utf8
            ),
            "first"
        )
    }

    func testExclusiveCreateRejectsParentReplacedWithSymlink() throws {
        let root = try temporaryDirectory()
        let external = try temporaryDirectory()
        defer {
            try? fm.removeItem(at: root)
            try? fm.removeItem(at: external)
        }
        let policy = WorkspacePathPolicy(rootURL: root)
        let parent = root.appendingPathComponent("approved-parent")
        let movedParent = root.appendingPathComponent("moved-parent")
        try fm.createDirectory(at: parent, withIntermediateDirectories: false)

        // Deterministically model the change between validation/approval and use.
        _ = try policy.prospectiveWritableURL(
            forNewFile: "approved-parent/new.txt"
        )
        try fm.moveItem(at: parent, to: movedParent)
        try fm.createSymbolicLink(at: parent, withDestinationURL: external)

        XCTAssertThrowsError(
            try policy.createFileExclusively(
                at: "approved-parent/new.txt",
                data: Data("blocked".utf8)
            )
        )
        XCTAssertFalse(
            fm.fileExists(atPath: external.appendingPathComponent("new.txt").path)
        )
    }

    func testExclusiveCreatePublishesAtomicallyAndRejectsCommitRace() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        let target = root.appendingPathComponent("memory.md")
        var hookRan = false

        XCTAssertThrowsError(
            try policy.createFileExclusively(
                at: "memory.md",
                data: Data(String(repeating: "private", count: 1_000).utf8),
                _beforeCommitForTesting: {
                    hookRan = true
                    XCTAssertFalse(self.fm.fileExists(atPath: target.path))
                    try Data("competitor".utf8).write(to: target)
                }
            )
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .fileAlreadyExists("memory.md")
            )
        }

        XCTAssertTrue(hookRan)
        XCTAssertEqual(try String(contentsOf: target, encoding: .utf8), "competitor")
        XCTAssertFalse(
            try fm.contentsOfDirectory(atPath: root.path).contains {
                $0.hasPrefix(".llmini-write-")
            }
        )
    }

    func testExclusiveCreateCancellationBeforeCommitLeavesNoFileOrTemporary() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        XCTAssertThrowsError(
            try policy.createFileExclusively(
                at: "memory.md",
                data: Data("draft".utf8),
                _beforeCommitForTesting: { throw CancellationError() }
            )
        ) {
            XCTAssertTrue($0 is CancellationError)
        }

        XCTAssertFalse(fm.fileExists(atPath: root.appendingPathComponent("memory.md").path))
        XCTAssertFalse(
            try fm.contentsOfDirectory(atPath: root.path).contains {
                $0.hasPrefix(".llmini-write-")
            }
        )
    }

    func testExclusiveCreateRejectsTemporarySourceSubstitution() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        let movedSource = root.appendingPathComponent("moved-source")

        XCTAssertThrowsError(
            try policy.createFileExclusively(
                at: "memory.md",
                data: Data("approved".utf8),
                _beforeCommitForTesting: {
                    let temporaryName = try XCTUnwrap(
                        self.fm.contentsOfDirectory(atPath: root.path).first {
                            $0.hasPrefix(".llmini-write-")
                        }
                    )
                    let temporaryURL = root.appendingPathComponent(temporaryName)
                    try self.fm.moveItem(at: temporaryURL, to: movedSource)
                    try Data("substituted".utf8).write(to: temporaryURL)
                }
            )
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .fileIdentityChanged("memory.md")
            )
        }

        XCTAssertFalse(
            fm.fileExists(atPath: root.appendingPathComponent("memory.md").path)
        )
        XCTAssertEqual(try String(contentsOf: movedSource, encoding: .utf8), "approved")
    }

    func testExclusiveCreateRejectsInPlaceTemporaryContentMutation() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        XCTAssertThrowsError(
            try policy.createFileExclusively(
                at: "memory.md",
                data: Data("approved".utf8),
                _beforeCommitForTesting: {
                    let temporaryName = try XCTUnwrap(
                        self.fm.contentsOfDirectory(atPath: root.path).first {
                            $0.hasPrefix(".llmini-write-")
                        }
                    )
                    let temporaryURL = root.appendingPathComponent(temporaryName)
                    var status = stat()
                    XCTAssertEqual(
                        temporaryURL.path.withCString { Darwin.lstat($0, &status) },
                        0
                    )
                    try self.overwriteInPlace(
                        temporaryURL,
                        data: Data("attacker".utf8),
                        restoringTimesFrom: status
                    )
                }
            )
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .fileIdentityChanged("memory.md")
            )
        }
        XCTAssertFalse(fm.fileExists(atPath: root.appendingPathComponent("memory.md").path))
    }

    func testExclusiveCreateRemovesPublicationWhenWorkspaceMovesAtCommit() throws {
        let root = try temporaryDirectory()
        let movedRoot = root.deletingLastPathComponent().appendingPathComponent(
            "WorkspacePathPolicyCommitMoved-\(UUID().uuidString)",
            isDirectory: true
        )
        defer {
            try? fm.removeItem(at: root)
            try? fm.removeItem(at: movedRoot)
        }
        let policy = WorkspacePathPolicy(rootURL: root)

        XCTAssertThrowsError(
            try policy.createFileExclusively(
                at: "memory.md",
                data: Data("must-not-escape".utf8),
                _beforeCommitForTesting: {
                    try self.fm.moveItem(at: root, to: movedRoot)
                    try self.fm.createDirectory(
                        at: root,
                        withIntermediateDirectories: false
                    )
                }
            )
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .workspaceIdentityChanged
            )
        }

        XCTAssertFalse(fm.fileExists(atPath: root.appendingPathComponent("memory.md").path))
        XCTAssertFalse(fm.fileExists(atPath: movedRoot.appendingPathComponent("memory.md").path))
    }

    func testConditionalOverwriteUsesExpectedIdentityAndVerifiedDescriptor() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        try policy.createFileExclusively(
            at: "editable.txt",
            data: Data("before".utf8)
        )
        let expectedIdentity = try policy.fileIdentity(at: "editable.txt")

        let newIdentity = try policy.overwriteFile(
            at: "editable.txt",
            data: Data("after".utf8),
            expectedIdentity: expectedIdentity
        )

        XCTAssertNotEqual(newIdentity.size, expectedIdentity.size)
        XCTAssertEqual(
            try String(
                contentsOf: root.appendingPathComponent("editable.txt"),
                encoding: .utf8
            ),
            "after"
        )
    }

    func testConditionalOverwriteRejectsFileReplacementAfterInspection() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        let target = root.appendingPathComponent("editable.txt")
        let moved = root.appendingPathComponent("original.txt")
        try Data("original".utf8).write(to: target)
        let expectedIdentity = try policy.fileIdentity(at: "editable.txt")

        try fm.moveItem(at: target, to: moved)
        try Data("replacement".utf8).write(to: target)

        XCTAssertThrowsError(
            try policy.overwriteFile(
                at: "editable.txt",
                data: Data("must-not-write".utf8),
                expectedIdentity: expectedIdentity
            )
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .fileIdentityChanged("editable.txt")
            )
        }
        XCTAssertEqual(try String(contentsOf: target, encoding: .utf8), "replacement")
        XCTAssertEqual(try String(contentsOf: moved, encoding: .utf8), "original")
    }

    func testConditionalOverwriteRollsBackReplacementAtCommitBoundary() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        let target = root.appendingPathComponent("editable.txt")
        let approvedOriginal = root.appendingPathComponent("approved-original.txt")
        let competitor = root.appendingPathComponent("competitor.txt")
        try Data("original".utf8).write(to: target)
        try Data("competitor".utf8).write(to: competitor)
        let expectedIdentity = try policy.fileIdentity(at: "editable.txt")
        var hookRan = false

        XCTAssertThrowsError(
            try policy.overwriteFile(
                at: "editable.txt",
                data: Data("replacement".utf8),
                expectedIdentity: expectedIdentity,
                _beforeCommitForTesting: {
                    hookRan = true
                    try self.fm.moveItem(at: target, to: approvedOriginal)
                    try self.fm.moveItem(at: competitor, to: target)
                }
            )
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .fileIdentityChanged("editable.txt")
            )
        }

        XCTAssertTrue(hookRan)
        XCTAssertEqual(try String(contentsOf: target, encoding: .utf8), "competitor")
        XCTAssertEqual(
            try String(contentsOf: approvedOriginal, encoding: .utf8),
            "original"
        )
        XCTAssertFalse(
            try fm.contentsOfDirectory(atPath: root.path).contains {
                $0.hasPrefix(".llmini-write-")
            }
        )
    }

    func testConditionalOverwriteRestoresOriginalAfterSourceSubstitution() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let target = root.appendingPathComponent("memory.md")
        let movedSource = root.appendingPathComponent("moved-replacement")
        try Data("original".utf8).write(to: target)
        let policy = WorkspacePathPolicy(rootURL: root)
        let identity = try policy.fileIdentity(at: "memory.md")

        XCTAssertThrowsError(
            try policy.overwriteFile(
                at: "memory.md",
                data: Data("approved replacement".utf8),
                expectedIdentity: identity,
                _beforeCommitForTesting: {
                    let temporaryName = try XCTUnwrap(
                        self.fm.contentsOfDirectory(atPath: root.path).first {
                            $0.hasPrefix(".llmini-write-")
                        }
                    )
                    let temporaryURL = root.appendingPathComponent(temporaryName)
                    try self.fm.moveItem(at: temporaryURL, to: movedSource)
                    try Data("substituted".utf8).write(to: temporaryURL)
                }
            )
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .fileIdentityChanged("memory.md")
            )
        }

        XCTAssertEqual(try String(contentsOf: target, encoding: .utf8), "original")
        XCTAssertEqual(
            try String(contentsOf: movedSource, encoding: .utf8),
            "approved replacement"
        )
        XCTAssertFalse(
            try fm.contentsOfDirectory(atPath: root.path).contains {
                $0.hasPrefix(".llmini-write-") || $0.hasPrefix(".llmini-rejected-")
            }
        )
    }

    func testConditionalOverwriteRejectsInPlaceTemporaryMutation() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let target = root.appendingPathComponent("memory.md")
        try Data("original".utf8).write(to: target)
        let policy = WorkspacePathPolicy(rootURL: root)
        let identity = try policy.fileIdentity(at: "memory.md")

        XCTAssertThrowsError(
            try policy.overwriteFile(
                at: "memory.md",
                data: Data("approved".utf8),
                expectedIdentity: identity,
                _beforeCommitForTesting: {
                    let temporaryName = try XCTUnwrap(
                        self.fm.contentsOfDirectory(atPath: root.path).first {
                            $0.hasPrefix(".llmini-write-")
                        }
                    )
                    let temporaryURL = root.appendingPathComponent(temporaryName)
                    var status = stat()
                    XCTAssertEqual(
                        temporaryURL.path.withCString { Darwin.lstat($0, &status) },
                        0
                    )
                    try self.overwriteInPlace(
                        temporaryURL,
                        data: Data("attacker".utf8),
                        restoringTimesFrom: status
                    )
                }
            )
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .fileIdentityChanged("memory.md")
            )
        }
        XCTAssertEqual(try String(contentsOf: target, encoding: .utf8), "original")
    }

    func testConditionalOverwritePreservesSameInodeMutationAfterApproval() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let target = root.appendingPathComponent("memory.md")
        try Data("original".utf8).write(to: target)
        let policy = WorkspacePathPolicy(rootURL: root)
        let identity = try policy.fileIdentity(at: "memory.md")
        var approvedStatus = stat()
        XCTAssertEqual(
            target.path.withCString { Darwin.lstat($0, &approvedStatus) },
            0
        )

        XCTAssertThrowsError(
            try policy.overwriteFile(
                at: "memory.md",
                data: Data("new-data".utf8),
                expectedIdentity: identity,
                _beforeCommitForTesting: {
                    try self.overwriteInPlace(
                        target,
                        data: Data("external".utf8),
                        restoringTimesFrom: approvedStatus
                    )
                }
            )
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .fileIdentityChanged("memory.md")
            )
        }
        XCTAssertEqual(try String(contentsOf: target, encoding: .utf8), "external")
    }

    func testConditionalOverwriteRejectsFinalSymlinkWithoutTouchingExternalFile() throws {
        let root = try temporaryDirectory()
        let external = try temporaryDirectory()
        defer {
            try? fm.removeItem(at: root)
            try? fm.removeItem(at: external)
        }
        let policy = WorkspacePathPolicy(rootURL: root)
        let target = root.appendingPathComponent("editable.txt")
        let moved = root.appendingPathComponent("original.txt")
        let externalFile = external.appendingPathComponent("external.txt")
        try Data("original".utf8).write(to: target)
        try Data("external".utf8).write(to: externalFile)
        let expectedIdentity = try policy.fileIdentity(at: "editable.txt")

        try fm.moveItem(at: target, to: moved)
        try fm.createSymbolicLink(at: target, withDestinationURL: externalFile)

        XCTAssertThrowsError(
            try policy.overwriteFile(
                at: "editable.txt",
                data: Data("must-not-write".utf8),
                expectedIdentity: expectedIdentity
            )
        )
        XCTAssertEqual(
            try String(contentsOf: externalFile, encoding: .utf8),
            "external"
        )
    }

    func testConditionalOverwriteRollsBackWhenWorkspaceMovesAtCommit() throws {
        let root = try temporaryDirectory()
        let movedRoot = root.deletingLastPathComponent().appendingPathComponent(
            "WorkspacePathPolicyOverwriteMoved-\(UUID().uuidString)",
            isDirectory: true
        )
        defer {
            try? fm.removeItem(at: root)
            try? fm.removeItem(at: movedRoot)
        }
        let target = root.appendingPathComponent("memory.md")
        try Data("original".utf8).write(to: target)
        let policy = WorkspacePathPolicy(rootURL: root)
        let identity = try policy.fileIdentity(at: "memory.md")

        XCTAssertThrowsError(
            try policy.overwriteFile(
                at: "memory.md",
                data: Data("replacement".utf8),
                expectedIdentity: identity,
                _beforeCommitForTesting: {
                    try self.fm.moveItem(at: root, to: movedRoot)
                    try self.fm.createDirectory(
                        at: root,
                        withIntermediateDirectories: false
                    )
                }
            )
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .workspaceIdentityChanged
            )
        }

        XCTAssertEqual(
            try String(
                contentsOf: movedRoot.appendingPathComponent("memory.md"),
                encoding: .utf8
            ),
            "original"
        )
        XCTAssertFalse(fm.fileExists(atPath: root.appendingPathComponent("memory.md").path))
    }

    func testSecureEnumerationReadsVariableSizedDirectoryRecords() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        var expected = Set<String>()
        for index in 0..<400 {
            let name = "\(index)-" + String(repeating: "a", count: index % 240)
            try Data().write(to: root.appendingPathComponent(name))
            expected.insert(name)
        }
        for name in ["é-資料.txt", ".hidden"] {
            try Data().write(to: root.appendingPathComponent(name))
            expected.insert(name)
        }
        let snapshot = try WorkspacePathPolicy(rootURL: root).enumerateRecursively(
            maximumEntries: 500, maximumDepth: 2, skipHidden: false
        )
        XCTAssertFalse(snapshot.isTruncated)
        XCTAssertEqual(Set(snapshot.entries.map(\.relativePath)), expected)
    }

    private func withDirectoryRecord(_ name: [UInt8], body: (UnsafeMutableRawBufferPointer) -> Void) {
        let nameOffset = MemoryLayout<dirent>.offset(of: \.d_name)!
        let length = (nameOffset + name.count + 1 + 3) & ~3
        let pointer = UnsafeMutableRawPointer.allocate(byteCount: length, alignment: MemoryLayout<dirent>.alignment)
        defer { pointer.deallocate() }
        pointer.initializeMemory(as: UInt8.self, repeating: 0, count: length)
        pointer.storeBytes(of: UInt16(length), toByteOffset: MemoryLayout<dirent>.offset(of: \.d_reclen)!, as: UInt16.self)
        pointer.storeBytes(of: UInt16(name.count), toByteOffset: MemoryLayout<dirent>.offset(of: \.d_namlen)!, as: UInt16.self)
        for (index, byte) in name.enumerated() { pointer.storeBytes(of: byte, toByteOffset: nameOffset + index, as: UInt8.self) }
        body(UnsafeMutableRawBufferPointer(start: pointer, count: length))
    }

    func testDirectoryNameDecoderReadsOnlyShortRecordAndUTF8Bytes() {
        for name in ["a", ".", "..", "é-資料.txt"] {
            withDirectoryRecord(Array(name.utf8)) { record in
                XCTAssertLessThan(record.count, MemoryLayout<dirent>.size)
                let pointer = UnsafePointer(record.baseAddress!.assumingMemoryBound(to: dirent.self))
                XCTAssertEqual(DarwinDirectoryEntry.name(pointer), name)
                XCTAssertEqual(DarwinDirectoryEntry.name(in: UnsafeRawBufferPointer(record), validatingUTF8: true), name)
            }
        }
    }

    func testDirectoryNameDecoderUsesFullDarwinNameCapacityAndRecordPadding() {
        let name = String(repeating: "a", count: MemoryLayout.size(ofValue: dirent().d_name) - 1)
        withDirectoryRecord(Array(name.utf8)) { record in
            XCTAssertEqual(DarwinDirectoryEntry.name(in: UnsafeRawBufferPointer(record)), name)
        }
    }

    func testDirectoryNameDecoderRejectsOutOfRecordLengthsAndInvalidTerminators() {
        let nameOffset = MemoryLayout<dirent>.offset(of: \.d_name)!
        let recordLengthOffset = MemoryLayout<dirent>.offset(of: \.d_reclen)!
        let nameLengthOffset = MemoryLayout<dirent>.offset(of: \.d_namlen)!
        withDirectoryRecord(Array("abc".utf8)) { record in
            for length in 0...nameOffset {
                XCTAssertNil(DarwinDirectoryEntry.name(in: UnsafeRawBufferPointer(rebasing: UnsafeRawBufferPointer(record).prefix(length))))
            }
            for length in [0, nameOffset, record.count + 1] {
                record.baseAddress!.storeBytes(of: UInt16(length), toByteOffset: recordLengthOffset, as: UInt16.self)
                XCTAssertNil(DarwinDirectoryEntry.name(in: UnsafeRawBufferPointer(record)))
            }
            record.baseAddress!.storeBytes(of: UInt16(record.count), toByteOffset: recordLengthOffset, as: UInt16.self)
            for length in [0, record.count - nameOffset, 1_024, Int(UInt16.max)] {
                record.baseAddress!.storeBytes(of: UInt16(length), toByteOffset: nameLengthOffset, as: UInt16.self)
                XCTAssertNil(DarwinDirectoryEntry.name(in: UnsafeRawBufferPointer(record)))
            }
            record.baseAddress!.storeBytes(of: UInt16(3), toByteOffset: nameLengthOffset, as: UInt16.self)
            record[nameOffset + 3] = 1
            XCTAssertNil(DarwinDirectoryEntry.name(in: UnsafeRawBufferPointer(record)))
            record[nameOffset + 3] = 0
            record[nameOffset + 1] = 0
            XCTAssertNil(DarwinDirectoryEntry.name(in: UnsafeRawBufferPointer(record)))
        }
    }

    func testDirectoryNameDecoderPreservesRepairingAndStrictUTF8Policies() {
        withDirectoryRecord([0xff, 0x61]) { record in
            XCTAssertEqual(DarwinDirectoryEntry.name(in: UnsafeRawBufferPointer(record)), "�a")
            XCTAssertNil(DarwinDirectoryEntry.name(in: UnsafeRawBufferPointer(record), validatingUTF8: true))
        }
    }

    func testSecureEnumerationIsRelativeBoundedAndNeverFollowsSymlinks() throws {
        let root = try temporaryDirectory()
        let external = try temporaryDirectory()
        defer {
            try? fm.removeItem(at: root)
            try? fm.removeItem(at: external)
        }
        let policy = WorkspacePathPolicy(rootURL: root)
        try fm.createDirectory(
            at: root.appendingPathComponent("Sources/Nested"),
            withIntermediateDirectories: true
        )
        try Data("a".utf8).write(to: root.appendingPathComponent("Sources/a.txt"))
        try Data("b".utf8).write(to: root.appendingPathComponent("Sources/Nested/b.txt"))
        try Data("secret".utf8).write(to: external.appendingPathComponent("secret.txt"))
        try fm.createSymbolicLink(
            at: root.appendingPathComponent("Sources/escape"),
            withDestinationURL: external
        )

        let complete = try policy.enumerateRecursively(
            maximumEntries: 20,
            maximumDepth: 8
        )
        XCTAssertFalse(complete.isTruncated)
        XCTAssertEqual(
            complete.entries.map(\.relativePath),
            ["Sources", "Sources/Nested", "Sources/Nested/b.txt", "Sources/a.txt"]
        )
        XCTAssertFalse(
            complete.entries.contains { $0.relativePath.contains("secret") }
        )

        let bounded = try policy.enumerateRecursively(
            maximumEntries: 2,
            maximumDepth: 8
        )
        XCTAssertLessThanOrEqual(bounded.entries.count, 2)
        XCTAssertTrue(bounded.isTruncated)
    }

    func testSecureEnumerationSkipsHiddenAndExcludedDirectoriesBeforeBudget() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        try fm.createDirectory(
            at: root.appendingPathComponent(".git/objects"),
            withIntermediateDirectories: true
        )
        try fm.createDirectory(
            at: root.appendingPathComponent("node_modules/package"),
            withIntermediateDirectories: true
        )
        try fm.createDirectory(
            at: root.appendingPathComponent("Sources"),
            withIntermediateDirectories: true
        )
        try Data("hidden".utf8).write(to: root.appendingPathComponent(".env"))
        try Data("git".utf8).write(to: root.appendingPathComponent(".git/objects/blob"))
        try Data("dependency".utf8).write(
            to: root.appendingPathComponent("node_modules/package/index.js")
        )
        try Data("visible".utf8).write(
            to: root.appendingPathComponent("Sources/Visible.swift")
        )

        let snapshot = try policy.enumerateRecursively(
            maximumEntries: 2,
            maximumDepth: 8,
            skipHidden: true,
            excludedDirectoryNames: [".git", "node_modules"]
        )

        XCTAssertFalse(snapshot.isTruncated)
        XCTAssertEqual(
            snapshot.entries.map(\.relativePath),
            ["Sources", "Sources/Visible.swift"]
        )
    }

    func testSecureEnumerationBoundsObservedHiddenAndSymlinkRecords() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)

        // maximumEntries == 0 still permits a small, fixed observation allowance
        // so a handful of ignored records do not hide visible files. It must not
        // permit an unbounded directory scan made entirely of ignored records.
        for index in 0..<300 {
            let hidden = root.appendingPathComponent(".ignored-\(index)")
            if index.isMultiple(of: 2) {
                try Data().write(to: hidden)
            } else {
                try fm.createSymbolicLink(
                    at: hidden,
                    withDestinationURL: root.appendingPathComponent("missing-\(index)")
                )
            }
        }

        let snapshot = try policy.enumerateRecursively(
            maximumEntries: 0,
            maximumDepth: 1,
            skipHidden: true,
            excludedDirectoryNames: []
        )

        XCTAssertTrue(snapshot.entries.isEmpty)
        XCTAssertTrue(snapshot.isTruncated)
    }

    func testCachedPolicyRejectsIntermediateAncestorSymlinkToOriginalRoot() throws {
        let container = try temporaryDirectory()
        defer { try? fm.removeItem(at: container) }
        let originalAncestor = container.appendingPathComponent(
            "original-ancestor",
            isDirectory: true
        )
        let movedAncestor = container.appendingPathComponent(
            "moved-ancestor",
            isDirectory: true
        )
        let root = originalAncestor.appendingPathComponent(
            "workspace",
            isDirectory: true
        )
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        try Data("before".utf8).write(
            to: root.appendingPathComponent("file.txt")
        )
        let policy = WorkspacePathPolicy(rootURL: root)

        // Keep the exact same workspace inode reachable at the configured path,
        // but replace an intermediate component with a symlink. A final-node
        // identity check alone would accept this reopened root.
        try fm.moveItem(at: originalAncestor, to: movedAncestor)
        try fm.createSymbolicLink(
            at: originalAncestor,
            withDestinationURL: movedAncestor
        )
        XCTAssertEqual(
            try String(
                contentsOf: root.appendingPathComponent("file.txt"),
                encoding: .utf8
            ),
            "before"
        )

        XCTAssertThrowsError(
            try policy.readFile(at: "file.txt", maximumBytes: 32)
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .workspaceIdentityChanged
            )
        }
        XCTAssertThrowsError(
            try policy.createFileExclusively(
                at: "created.txt",
                data: Data("blocked".utf8)
            )
        ) {
            XCTAssertEqual(
                $0 as? WorkspacePathPolicyError,
                .workspaceIdentityChanged
            )
        }
        XCTAssertFalse(
            fm.fileExists(
                atPath: movedAncestor
                    .appendingPathComponent("workspace/created.txt")
                    .path
            )
        )
    }

    func testSecureOperationsRejectWorkspaceRootReplacement() throws {
        let root = try temporaryDirectory()
        let movedRoot = root.deletingLastPathComponent()
            .appendingPathComponent("WorkspacePathPolicySecureMoved-\(UUID().uuidString)")
        let external = try temporaryDirectory()
        defer {
            try? fm.removeItem(at: root)
            try? fm.removeItem(at: movedRoot)
            try? fm.removeItem(at: external)
        }
        try Data("before".utf8).write(to: root.appendingPathComponent("file.txt"))
        let policy = WorkspacePathPolicy(rootURL: root)
        let expectedIdentity = try policy.fileIdentity(at: "file.txt")

        try fm.moveItem(at: root, to: movedRoot)
        try fm.createSymbolicLink(at: root, withDestinationURL: external)

        let operations: [() throws -> Void] = [
            { _ = try policy.readFile(at: "file.txt", maximumBytes: 32) },
            { _ = try policy.fileIdentity(at: "file.txt") },
            {
                _ = try policy.createFileExclusively(
                    at: "created.txt",
                    data: Data("blocked".utf8)
                )
            },
            {
                _ = try policy.overwriteFile(
                    at: "file.txt",
                    data: Data("blocked".utf8),
                    expectedIdentity: expectedIdentity
                )
            },
            { _ = try policy.enumerateRecursively(maximumEntries: 10) },
        ]
        for operation in operations {
            XCTAssertThrowsError(try operation()) {
                XCTAssertEqual(
                    $0 as? WorkspacePathPolicyError,
                    .workspaceIdentityChanged
                )
            }
        }
        XCTAssertFalse(
            fm.fileExists(atPath: external.appendingPathComponent("created.txt").path)
        )
    }
}

extension WorkspacePathPolicyTests {
    func testBuild268SelectedCaseAndFirmlinkPathsUseKernelIdentity() throws {
        let root = try temporaryDirectory().appendingPathComponent("MixedCase", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root.deletingLastPathComponent()) }
        try Data("268".utf8).write(to: root.appendingPathComponent("File.txt"))
        let canonical = try WorkspaceRootValidator.validatedSelectedDirectory(root)
        let caseAlias = root.deletingLastPathComponent().appendingPathComponent("mixedcase")
        if fm.fileExists(atPath: caseAlias.path) {
            XCTAssertEqual(try WorkspaceRootValidator.validatedSelectedDirectory(caseAlias), canonical)
            let policy = WorkspacePathPolicy(rootURL: caseAlias)
            XCTAssertEqual(policy.workspaceRoot.path, canonical.url.path)
            XCTAssertEqual(try policy.relativeLabel(caseAlias.appendingPathComponent("File.txt").path), "File.txt")
            XCTAssertEqual(try policy.relativeLabel(caseAlias.appendingPathComponent("New.txt").path), "New.txt")
            XCTAssertTrue(policy.isWorkspaceRootLabel(caseAlias.path))
        }
        if root.path.hasPrefix("/Users/") {
            let firmlink = URL(fileURLWithPath: "/System/Volumes/Data" + root.path, isDirectory: true)
            XCTAssertEqual(try WorkspaceRootValidator.validatedSelectedDirectory(firmlink), canonical)
            let policy = WorkspacePathPolicy(rootURL: root)
            XCTAssertEqual(try policy.relativeLabel(firmlink.appendingPathComponent("File.txt").path), "File.txt")
            XCTAssertEqual(try policy.relativeLabel(firmlink.appendingPathComponent("New.txt").path), "New.txt")
        }
        let alias = root.deletingLastPathComponent().appendingPathComponent("link")
        try fm.createSymbolicLink(at: alias, withDestinationURL: root)
        XCTAssertThrowsError(try WorkspaceRootValidator.validatedSelectedDirectory(alias))
        XCTAssertThrowsError(try WorkspacePathPolicy(rootURL: root).relativeLabel(alias.appendingPathComponent("File.txt").path))
        XCTAssertThrowsError(try WorkspacePathPolicy(rootURL: root).readFile(at: root.path + "/../outside.txt", maximumBytes: 100))
    }

    func testBuild268AccessDenialKeepsActionableReason() throws {
        let root = try temporaryDirectory()
        let child = root.appendingPathComponent("Private")
        try fm.createDirectory(at: child, withIntermediateDirectories: false)
        defer { _ = chmod(child.path, 0o700); try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: child)
        XCTAssertEqual(chmod(child.path, 0), 0)
        XCTAssertThrowsError(try policy.listTarget(for: nil)) { error in
            XCTAssertTrue(error.localizedDescription.contains("Files and Folders"), error.localizedDescription)
            XCTAssertTrue(error.localizedDescription.contains(child.path), error.localizedDescription)
            XCTAssertFalse(error.localizedDescription.contains("changed while"))
        }
        let initiallyDenied = WorkspacePathPolicy(rootURL: child)
        XCTAssertThrowsError(try initiallyDenied.listTarget(for: nil)) { error in
            XCTAssertTrue(error.localizedDescription.contains("Files and Folders"), error.localizedDescription)
            XCTAssertTrue(error.localizedDescription.contains(child.path), error.localizedDescription)
        }
        XCTAssertTrue(WorkspacePrivacyAccess.explaining("Operation not permitted").contains("Grant access"))
        XCTAssertEqual(WorkspacePrivacyAccess.explaining("file missing"), "file missing")
    }

    func testBuild268FolderGrantDoesNotRequireAncestorReadAccess() throws {
        let parent = try temporaryDirectory()
        let child = parent.appendingPathComponent("Chosen")
        try fm.createDirectory(at: child, withIntermediateDirectories: false)
        defer { _ = chmod(parent.path, 0o700); try? fm.removeItem(at: parent) }
        // Search access to the parent is enough; it need not be listable.
        XCTAssertEqual(chmod(parent.path, 0o100), 0)
        let selected = try WorkspaceRootValidator.validatedSelectedDirectory(child)
        XCTAssertEqual(try WorkspaceRootValidator.validatedDirectory(child), selected)
    }
}


extension WorkspacePathPolicyTests {
    func testProtectedFolderDenialsRetainPathAndPrivacyFixWithoutAccessingProtectedFolders() {
        let fixture = TestFixtureDirectory.root.appendingPathComponent("Protected fixture").path
        for code in [EPERM, EACCES] {
            let error = NSError(domain: NSPOSIXErrorDomain, code: Int(code))
            XCTAssertEqual(WorkspacePrivacyAccess.denialCode(error), code)
            let nested = NSError(domain: "Fixture", code: 1, userInfo: [NSUnderlyingErrorKey: error])
            XCTAssertEqual(WorkspacePrivacyAccess.denialCode(nested), code)
            let message = WorkspaceRootValidationError.accessFailed(fixture, code).localizedDescription
            XCTAssertTrue(message.contains(fixture)); XCTAssertTrue(message.contains("Files and Folders › LLMmini"))
        }
        XCTAssertNil(WorkspacePrivacyAccess.denialCode(NSError(domain: NSPOSIXErrorDomain, code: Int(ENOENT))))
        XCTAssertEqual(WorkspacePrivacyAccess.denialCode(NSError(domain: NSCocoaErrorDomain, code: NSFileReadNoPermissionError)), EACCES)
        for key in ["NSDesktopFolderUsageDescription", "NSDocumentsFolderUsageDescription", "NSDownloadsFolderUsageDescription"] {
            XCTAssertNotNil(Bundle.main.object(forInfoDictionaryKey: key) as? String, key)
        }
    }
}
