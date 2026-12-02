import XCTest
import AppKit
import SwiftUI
@testable import LLMini

final class WorkspaceFileDocumentTests: XCTestCase {
    @MainActor
    func testSplitKeepsNativeFileViewerBelowTreeAtEveryPanelHeight() throws {
        let document = WorkspaceFileDocument.diff(path: "Long.swift", text: String(repeating: "let value = 1\n", count: 1000))
        for height in [30, 100, 240, 400, 900] as [CGFloat] {
            for preferred in [80, 140, 800] as [CGFloat] {
                let host = NSHostingView(rootView: WorkspaceFileSplit(treeHeight: .constant(preferred)) {
                    Color.clear.overlay(alignment: .top) { Text("First file") }
                } detail: {
                    WorkspaceFileViewer(document: document, revision: UUID(), line: nil)
                })
                host.frame = NSRect(x: 0, y: 0, width: 320, height: height)
                host.layoutSubtreeIfNeeded()
                func findViewer(_ view: NSView) -> WorkspaceFileScrollView? {
                    if let viewer = view as? WorkspaceFileScrollView { return viewer }
                    return view.subviews.lazy.compactMap { findViewer($0) }.first
                }
                let viewer = try XCTUnwrap(findViewer(host))
                let frame = host.convert(viewer.bounds, from: viewer)
                // NSHostingView is flipped: the tree starts at y=0.
                XCTAssertGreaterThan(frame.minY, 0, "The viewer must leave the tree's viewport above it")
                XCTAssertLessThanOrEqual(frame.maxY, height + 0.5, "The viewer must fit inside the panel")
                XCTAssertLessThanOrEqual(frame.width, 320.5)
            }
        }
    }

    @MainActor
    func testNativeLargeFileAndDiffRemainReadableAndBounded() async throws {
        let text = String(repeating: "+import SwiftUI // a representative source line\n", count: 6000)
        let document = await Task.detached { WorkspaceFileDocument.diff(path: "Large.diff", text: text) }.value
        XCTAssertTrue(document.isTruncated)
        XCTAssertLessThanOrEqual(document.text?.utf8.count ?? 0, WorkspaceFileDocument.maximumPreviewBytes)
        let view = WorkspaceFileScrollView()
        view.frame = NSRect(x: 0, y: 0, width: 700, height: 500)
        view.apply(document, revision: UUID(), line: nil, colorScheme: .light)
        view.layoutSubtreeIfNeeded()
        let frames = try XCTUnwrap(view.firstGlyphAndGutterFrames)
        XCTAssertGreaterThanOrEqual(frames.0.minX, frames.1.maxX + 2, "The first character must clear the number gutter")
        for _ in 0..<20 { view.layoutSubtreeIfNeeded() }
        print("BUILD267 main-thread text installation/layout seconds: \(view.mainThreadWorkSeconds)")
        XCTAssertLessThan(view.mainThreadWorkSeconds, 0.5)
    }

    @MainActor
    func testWrappingResizeAndHorizontalScrollingPreserveEveryGlyph() throws {
        let text = "    .executable(name: \"Calc\", targets: [\"CalcApp\"]),\n" + String(repeating: "長😀", count: 150) + "\nlast line\n"
        let document = WorkspaceFileDocument.diff(path: "Package.swift", text: text)
        let revision = UUID()
        let view = WorkspaceFileScrollView()
        view.frame = NSRect(x: 0, y: 0, width: 300, height: 700)
        view.apply(document, revision: revision, line: nil, colorScheme: .light)
        view.layoutSubtreeIfNeeded()
        let editor = try XCTUnwrap(view.documentView as? NSTextView)
        let manager = try XCTUnwrap(editor.layoutManager)
        let container = try XCTUnwrap(editor.textContainer)
        XCTAssertEqual(editor.string, text)
        XCTAssertFalse(view.hasHorizontalScroller)
        XCTAssertEqual(editor.frame.width, view.contentView.bounds.width, accuracy: 1)
        let narrowHeight = manager.usedRect(for: container).height
        var fragments = 0
        manager.enumerateLineFragments(forGlyphRange: NSRange(location: 0, length: manager.numberOfGlyphs)) { _, used, _, range, _ in
            XCTAssertLessThanOrEqual(used.maxX, container.containerSize.width + 1)
            if manager.characterIndexForGlyph(at: range.location) > 0 && fragments == 1 {
                XCTAssertGreaterThan(used.minX, 0, "Continuation is indented")
            }
            fragments += 1
        }
        XCTAssertGreaterThan(fragments, 4)
        editor.setSelectedRange(NSRange(location: 4, length: 10))
        view.frame.size.width = 900
        view.needsLayout = true
        view.layoutSubtreeIfNeeded()
        XCTAssertLessThan(manager.usedRect(for: container).height, narrowHeight)
        view.apply(document, revision: revision, line: nil, colorScheme: .dark, wrapsLines: false)
        view.layoutSubtreeIfNeeded()
        XCTAssertTrue(view.hasHorizontalScroller)
        XCTAssertGreaterThan(editor.frame.width, view.contentView.bounds.width)
        XCTAssertEqual(editor.selectedRange(), NSRange(location: 4, length: 10))
        view.contentView.scroll(to: NSPoint(x: editor.frame.width - view.contentView.bounds.width, y: 0))
        view.reflectScrolledClipView(view.contentView)
        view.needsLayout = true
        view.layoutSubtreeIfNeeded()
        print("HORIZONTAL", editor.frame, view.contentView.bounds, container.containerSize, manager.usedRect(for: container), editor.textContainerInset, view.contentView.contentInsets)
        XCTAssertGreaterThan(view.contentView.bounds.minX, 0)
        XCTAssertLessThanOrEqual(manager.usedRect(for: container).maxX + editor.textContainerInset.width,
                                 view.contentView.bounds.maxX + 1)
        view.apply(document, revision: revision, line: nil, colorScheme: .dark)
        view.layoutSubtreeIfNeeded()
        XCTAssertEqual(view.contentView.bounds.minX, 0)
        XCTAssertEqual(editor.string, text)
    }

    func testDiffPreviewPreservesPrefixesAndColorsWithoutOneViewPerLine() {
        let document = WorkspaceFileDocument.diff(path: "App.swift", text: "@@ -1 +1 @@\n-import Old\n+import SwiftUI\n")
        XCTAssertEqual(document.tokens.map(\.kind), [.diffHeader, .diffRemoved, .diffAdded])
        XCTAssertTrue(document.text?.contains("+import SwiftUI") == true)
    }

    private let fm = FileManager.default

    private func temporaryDirectory() throws -> URL {
        let url = TestFixtureDirectory.root.appendingPathComponent(
            "WorkspaceFileDocumentTests-\(UUID().uuidString)",
            isDirectory: true
        )
        try fm.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    func testRelativeAndAbsoluteInsidePathsReadTheSameFile() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let directory = root.appendingPathComponent("Sources", isDirectory: true)
        try fm.createDirectory(at: directory, withIntermediateDirectories: false)
        let file = directory.appendingPathComponent("Example.swift")
        let source = "let greeting = \"Hello\"\n"
        try Data(source.utf8).write(to: file)
        let policy = WorkspacePathPolicy(rootURL: root)

        for path in ["Sources/Example.swift", file.path] {
            let document = try WorkspaceFileDocument.read(path: path, policy: policy)
            XCTAssertEqual(document.path, "Sources/Example.swift")
            XCTAssertEqual(document.text, source)
            XCTAssertFalse(document.isTruncated)
            XCTAssertNotNil(document.lines)
            XCTAssertTrue(document.tokens.contains { $0.kind == .keyword })
        }
    }

    func testRejectsOutsideAndMalformedLabels() throws {
        let parent = try temporaryDirectory()
        defer { try? fm.removeItem(at: parent) }
        let root = parent.appendingPathComponent("Project", isDirectory: true)
        let outside = parent.appendingPathComponent("Project-other", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: false)
        try fm.createDirectory(at: outside, withIntermediateDirectories: false)
        let outsideFile = outside.appendingPathComponent("secret.txt")
        try Data("outside".utf8).write(to: outsideFile)
        try Data("inside".utf8).write(to: root.appendingPathComponent("file.txt"))
        let policy = WorkspacePathPolicy(rootURL: root)
        let rejected = [
            outsideFile.path,
            "../Project-other/secret.txt",
            "folder/../file.txt",
            root.path + "/../Project-other/secret.txt",
            "./file.txt",
            "folder//file.txt",
            "file.txt/",
            "file\u{0000}.txt",
            "file\n.txt",
            "file\u{202E}.txt",
            "",
        ]

        for path in rejected {
            XCTAssertThrowsError(try WorkspaceFileDocument.read(path: path, policy: policy))
        }
    }

    func testRejectsFileAndDirectorySymlinkEscapes() throws {
        let parent = try temporaryDirectory()
        defer { try? fm.removeItem(at: parent) }
        let root = parent.appendingPathComponent("Project", isDirectory: true)
        let outside = parent.appendingPathComponent("Outside", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: false)
        try fm.createDirectory(at: outside, withIntermediateDirectories: false)
        let outsideFile = outside.appendingPathComponent("secret.txt")
        try Data("outside".utf8).write(to: outsideFile)
        try fm.createSymbolicLink(
            at: root.appendingPathComponent("linked.txt"),
            withDestinationURL: outsideFile
        )
        try fm.createSymbolicLink(
            at: root.appendingPathComponent("linked-directory"),
            withDestinationURL: outside
        )
        let policy = WorkspacePathPolicy(rootURL: root)

        for path in ["linked.txt", "linked-directory/secret.txt"] {
            XCTAssertThrowsError(try WorkspaceFileDocument.read(path: path, policy: policy))
        }
    }

    func testBinaryAndInvalidUTF8HaveNoTextOrTokens() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        let samples = [Data([0x61, 0x00, 0x62]), Data([0xFF]), Data([0x61, 0xE2, 0x82])]

        for (index, data) in samples.enumerated() {
            let path = "binary-\(index).swift"
            try data.write(to: root.appendingPathComponent(path))
            let document = try WorkspaceFileDocument.read(path: path, policy: policy)
            XCTAssertNil(document.text)
            XCTAssertNil(document.lines)
            XCTAssertTrue(document.tokens.isEmpty)
            XCTAssertFalse(document.isTruncated)
        }
    }

    func testEmptyFileIsText() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        try Data().write(to: root.appendingPathComponent("empty.txt"))

        let document = try WorkspaceFileDocument.read(
            path: "empty.txt", policy: WorkspacePathPolicy(rootURL: root)
        )

        XCTAssertEqual(document.text, "")
        XCTAssertNotNil(document.lines)
        XCTAssertFalse(document.isTruncated)
    }

    func testReadRemainsBounded() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let limit = WorkspaceFileDocument.maximumPreviewBytes
        try Data(repeating: 0x61, count: limit + 1).write(to: root.appendingPathComponent("large.txt"))

        let document = try WorkspaceFileDocument.read(
            path: "large.txt", policy: WorkspacePathPolicy(rootURL: root)
        )

        XCTAssertEqual(document.text?.utf8.count, limit)
        XCTAssertTrue(document.isTruncated)
    }

    func testTruncationDropsOnlyAnIncompleteTrailingScalar() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        let limit = WorkspaceFileDocument.maximumPreviewBytes
        let path = "unicode.txt"

        for scalar in ["é", "界", "😀"] {
            for partialCount in 1..<scalar.utf8.count {
                let prefix = String(repeating: "a", count: limit - partialCount)
                try Data((prefix + scalar + "tail").utf8).write(to: root.appendingPathComponent(path))

                let document = try WorkspaceFileDocument.read(path: path, policy: policy)

                XCTAssertEqual(document.text, prefix)
                XCTAssertTrue(document.isTruncated)
            }
        }
    }

    func testTruncationDoesNotRepairMalformedUTF8() throws {
        let root = try temporaryDirectory()
        defer { try? fm.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        let limit = WorkspaceFileDocument.maximumPreviewBytes
        let invalidTails: [[UInt8]] = [
            [0xE0, 0x80],
            [0xED, 0xA0],
            [0xF0, 0x80],
            [0xF4, 0x90],
            [0xC0],
            [0xF5],
            [0x80],
        ]
        var samples = invalidTails.map { tail in
            Data(repeating: 0x61, count: limit - tail.count) + Data(tail) + Data([0x61])
        }
        samples.append(
            Data([0xFF]) + Data(repeating: 0x61, count: limit - 2) + Data([0xF0, 0x9F, 0x98, 0x80])
        )

        for (index, data) in samples.enumerated() {
            let path = "invalid-\(index).txt"
            try data.write(to: root.appendingPathComponent(path))
            let document = try WorkspaceFileDocument.read(path: path, policy: policy)
            XCTAssertNil(document.text)
            XCTAssertNil(document.lines)
            XCTAssertTrue(document.tokens.isEmpty)
            XCTAssertTrue(document.isTruncated)
        }
    }
}

extension WorkspaceFileDocumentTests {
    @MainActor
    func testBuild293NativeViewportAndRulerStayClippedAtTinyAndNormalHeights() throws {
        let document = WorkspaceFileDocument.diff(path: "AGENTS.md", text: "# Project instructions\n" + String(repeating: "Read the project files.\n", count: 80))
        for dark in [false, true] {
            for height in [0, 1, 10, 40, 200, 700] as [CGFloat] {
                let view = WorkspaceFileScrollView()
                view.frame = NSRect(x: 0, y: 0, width: 330, height: height)
                view.apply(document, revision: UUID(), line: nil, colorScheme: dark ? .dark : .light)
                view.tile(); view.layoutSubtreeIfNeeded()
                let ruler = try XCTUnwrap(view.verticalRulerView)
                XCTAssertTrue(view.clipsToBounds); XCTAssertTrue(view.contentView.clipsToBounds); XCTAssertTrue(ruler.clipsToBounds)
                for frame in [view.contentView.frame, ruler.frame] {
                    XCTAssertTrue([frame.minX, frame.minY, frame.width, frame.height].allSatisfy(\.isFinite))
                    XCTAssertGreaterThanOrEqual(frame.width, 0); XCTAssertGreaterThanOrEqual(frame.height, 0)
                    XCTAssertGreaterThanOrEqual(frame.minX, view.bounds.minX - 0.01)
                    XCTAssertGreaterThanOrEqual(frame.minY, view.bounds.minY - 0.01)
                    XCTAssertLessThanOrEqual(frame.maxX, view.bounds.maxX + 0.01)
                    XCTAssertLessThanOrEqual(frame.maxY, view.bounds.maxY + 0.01)
                }
            }
        }
    }
}
