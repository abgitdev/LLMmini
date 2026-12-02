import AppKit
import SwiftUI
import XCTest
@testable import LLMini

/// Which mark the sidebar shows for a run, on a chat's row and on the row of
/// a collapsed folder that holds the chat.
final class SidebarRunMarkPolicyTests: XCTestCase {
    func testTheMarkOfEveryRunState() {
        // No run: nothing.
        XCTAssertNil(SidebarRunMark.resolve(nil))
        // Running: the model works, or the run waits for a tool.
        XCTAssertEqual(SidebarRunMark.resolve(.working), .running)
        XCTAssertEqual(SidebarRunMark.resolve(.waitingForTool), .running)
        // A run that is pausing, stopping or waiting for memory is still going on.
        XCTAssertEqual(SidebarRunMark.resolve(.waiting), .running)
        // Waiting for the user: the ring, as in the run line.
        XCTAssertEqual(SidebarRunMark.resolve(.waitingForUser), .waitingForUser)
        // Paused, finished, stopped, failed: the icon's blue is only for a run that is going on.
        XCTAssertNil(SidebarRunMark.resolve(.paused))
        XCTAssertNil(SidebarRunMark.resolve(.done))
        XCTAssertNil(SidebarRunMark.resolve(.stopped))
        XCTAssertNil(SidebarRunMark.resolve(.failed))
        // Every state has an answer here.
        XCTAssertEqual(Set(RunMark.allCases), [.working, .waitingForTool, .waitingForUser, .waiting, .paused, .done, .stopped, .failed])

        XCTAssertEqual(SidebarRunMark.running.glyph, .dot)
        XCTAssertEqual(SidebarRunMark.waitingForUser.glyph, .ring)
        XCTAssertEqual(SidebarRunMark.running.label, RunMark.working.accessibilityLabel)
        XCTAssertEqual(SidebarRunMark.waitingForUser.label, RunMark.waitingForUser.accessibilityLabel)
    }

    func testTheMarkFollowsTheLiveStateOfARun() {
        func mark(_ state: RunActivityState) -> SidebarRunMark? { SidebarRunMark.resolve(RunMarkPolicy.mark(for: state)) }
        for state: RunActivityState in [.reasoning, .composing, .preparingToolCall, .editingFiles(2),
                                        .readingContext(tokens: 9_000, etaSeconds: 7),
                                        .runningTool("run_project_command", target: nil, action: .build), .runningTerminal,
                                        .pausing, .stopping, .waitingForHandoff, .waitingForMemory] {
            XCTAssertEqual(mark(state), .running, "\(state)")
        }
        XCTAssertEqual(mark(.waitingForApproval), .waitingForUser)
        XCTAssertEqual(mark(.waitingForAnswer), .waitingForUser)
        // A saved run is not going on: paused by the user, failed, finished.
        for status: AgentRunStatus in [.pausedByUser, .failed, .completed, .cancelled] {
            XCTAssertNil(SidebarRunMark.resolve(RunMarkPolicy.mark(forSaved: status, isCritical: false)), "\(status)")
        }
    }

    func testACollapsedFolderShowsOneMarkForItsChats() {
        XCTAssertNil(SidebarRunMark.folder([]))
        XCTAssertNil(SidebarRunMark.folder([nil, nil]), "No run in the folder: no mark")
        XCTAssertEqual(SidebarRunMark.folder([nil, .running]), .running)
        XCTAssertEqual(SidebarRunMark.folder([.running, .running]), .running)
        XCTAssertEqual(SidebarRunMark.folder([nil, .waitingForUser]), .waitingForUser)
        XCTAssertEqual(SidebarRunMark.folder([.running, .waitingForUser, nil]), .waitingForUser,
            "A chat that waits for the user comes first: it will not go on by itself")
        // Paused and failed chats leave the folder without a mark.
        XCTAssertNil(SidebarRunMark.folder([RunMark.paused, .failed, .done, .stopped].map { SidebarRunMark.resolve($0) }))
    }
}

/// The real sidebar: the mark is on the folder's own row while the folder is
/// collapsed and on the chat's row while it is open.
@MainActor
final class SidebarCollapsedFolderTests: XCTestCase {
    private struct Fixture {
        let store: ChatStore
        let threads: [ChatThread]
        /// Project folders in the sidebar's own order (by name).
        let paths: [String]
        let marks: [ObjectIdentifier: RunMark]
    }

    /// Five folders show working, waiting, paused, failed and unused chats.
    private func makeFixture() throws -> Fixture {
        let store = try ChatStore(unavailableReason: "Sidebar run mark fixture")
        let root = TestFixtureDirectory.root.appendingPathComponent("sidebar-marks-\(UUID().uuidString.prefix(8))")
        var threads: [ChatThread] = [], paths: [String] = [], marks: [ObjectIdentifier: RunMark] = [:]
        let folders: [(String, RunMark?)] = [("A1-4B", nil), ("Bonsai calc", .paused), ("Qwen 3.6 Calc test", .working),
                                              ("Qwen 3.8 27B 4 bit calc", .waitingForUser), ("Qwen Coder calc", .failed)]
        for (name, mark) in folders {
            let folder = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let thread = try store.createThread(mode: .temporary)
            thread.isTemporaryStorage = false
            thread.title = "You are an autonomous Swift software engineer"
            thread.projectPath = folder.path
            thread.agentMode = true
            threads.append(thread)
            paths.append(folder.path)
            marks[ObjectIdentifier(thread)] = mark
        }
        let recent = try store.createThread(mode: .temporary)
        recent.isTemporaryStorage = false
        recent.title = "New conversation"
        threads.append(recent)
        return Fixture(store: store, threads: threads, paths: paths, marks: marks)
    }

    private func sidebar(_ fixture: Fixture, collapsed: Set<String>, selected: ChatThread? = nil) -> some View {
        SidebarView(threads: fixture.threads, selectedThreads: .constant(selected.map { [$0] } ?? []),
            newChatStorageMode: .constant(.local), onOpenSettings: {}, onToggleSidebar: {}, onNewChat: {},
            onNewCouncil: {}, onArchive: { _ in }, showsTitleBar: false,
            runMark: { fixture.marks[ObjectIdentifier($0)] },
            initiallyCollapsedProjectPaths: collapsed)
            .environment(fixture.store).environment(RuntimeCoordinator())
            .frame(width: LLMiniUI.sidebarWidth)
    }

    private struct Mark {
        let glyph: RunMarkGlyphView.Glyph
        let frame: CGRect
    }

    /// The sidebar's marks, from the top of the list down.
    private func sidebarMarks(_ host: DesignHost) -> [Mark] {
        host.views.compactMap { $0 as? RunMarkGlyphView }
            .filter { $0.identifier == RunMarkGlyphView.identifier(for: .sidebar) && !$0.isHiddenOrHasHiddenAncestor }
            .map { Mark(glyph: $0.glyphForTesting, frame: host.view.convert($0.bounds, from: $0)) }
            .sorted { host.isAbove($0.frame, $1.frame) }
    }

    private func rows(_ host: DesignHost, _ id: String) -> [CGRect] {
        host.frames(id).sorted { host.isAbove($0, $1) }
    }

    func testTheMarkIsOnTheFolderWhileCollapsedAndOnTheChatWhileOpen() throws {
        let fixture = try makeFixture()
        let output = try DesignHost.output("sidebar")
        for dark in [true, false] {
            // Render all folders collapsed.
            var host = DesignHost(sidebar(fixture, collapsed: Set(fixture.paths)),
                width: LLMiniUI.sidebarWidth, height: 900, dark: dark)
            host.turn()
            var headers = rows(host, "sidebar-project")
            XCTAssertEqual(headers.count, 5)
            XCTAssertEqual(host.frames("sidebar-chat").count, 1, "Only the chat without a project has a row")
            var marks = sidebarMarks(host)
            XCTAssertEqual(marks.map(\.glyph), [.dot, .ring], "The working chat's folder and the waiting chat's folder")
            guard headers.count == 5, marks.count == 2 else { host.close(); return }
            XCTAssertTrue(headers[2].contains(marks[0].frame), "The dot is on the row of the folder whose chat is working")
            XCTAssertTrue(headers[3].contains(marks[1].frame), "The ring is on the row of the folder whose chat waits for the user")
            for mark in marks {
                // Before the chevron, at the row's trailing edge, centred on the row.
                XCTAssertGreaterThan(mark.frame.minX, headers[2].midX)
                XCTAssertEqual(mark.frame.midY, headers.first { $0.contains(mark.frame) }?.midY ?? -1, accuracy: 1)
            }
            try host.png().write(to: output.appendingPathComponent("collapsed-\(dark ? "dark" : "light").png"))
            host.close()

            // Every folder open: the marks are on the chats' own rows, as before.
            host = DesignHost(sidebar(fixture, collapsed: [], selected: fixture.threads[2]),
                width: LLMiniUI.sidebarWidth, height: 900, dark: dark)
            host.turn()
            headers = rows(host, "sidebar-project")
            let chats = rows(host, "sidebar-chat")
            XCTAssertEqual(headers.count, 5); XCTAssertEqual(chats.count, 6)
            marks = sidebarMarks(host)
            XCTAssertEqual(marks.map(\.glyph), [.dot, .ring])
            guard headers.count == 5, chats.count == 6, marks.count == 2 else { host.close(); return }
            XCTAssertTrue(chats[2].contains(marks[0].frame), "The dot is on the working chat's row")
            XCTAssertTrue(chats[3].contains(marks[1].frame), "The ring is on the waiting chat's row")
            for header in headers {
                XCTAssertFalse(marks.contains { header.intersects($0.frame) }, "An open folder has no mark of its own")
            }
            try host.png().write(to: output.appendingPathComponent("open-\(dark ? "dark" : "light").png"))
            host.close()

            // One folder collapsed, the others open.
            host = DesignHost(sidebar(fixture, collapsed: [fixture.paths[2]]),
                width: LLMiniUI.sidebarWidth, height: 900, dark: dark)
            host.turn()
            headers = rows(host, "sidebar-project")
            marks = sidebarMarks(host)
            XCTAssertEqual(marks.map(\.glyph), [.dot, .ring])
            guard headers.count == 5, marks.count == 2 else { host.close(); return }
            XCTAssertTrue(headers[2].contains(marks[0].frame))
            XCTAssertFalse(headers.contains { $0.contains(marks[1].frame) }, "The open folder's ring is on its chat")
            try host.png().write(to: output.appendingPathComponent("one-collapsed-\(dark ? "dark" : "light").png"))
            host.close()
        }
    }

    /// Without the run's mark the sidebar marks a working chat as it always did.
    func testAWorkingChatWithoutALiveStateStillShowsTheDot() throws {
        let fixture = try makeFixture()
        let working = fixture.threads[2]
        let view = SidebarView(threads: fixture.threads, selectedThreads: .constant([]),
            newChatStorageMode: .constant(.local), onOpenSettings: {}, onToggleSidebar: {}, onNewChat: {},
            onNewCouncil: {}, onArchive: { _ in }, showsTitleBar: false, isWorking: { $0 === working },
            initiallyCollapsedProjectPaths: [fixture.paths[2]])
            .environment(fixture.store).environment(RuntimeCoordinator())
            .frame(width: LLMiniUI.sidebarWidth)
        let host = DesignHost(view, width: LLMiniUI.sidebarWidth, height: 900)
        defer { host.close() }
        host.turn()
        let headers = rows(host, "sidebar-project")
        let marks = sidebarMarks(host)
        XCTAssertEqual(marks.map(\.glyph), [.dot])
        XCTAssertEqual(headers.count, 5)
        guard headers.count == 5, let mark = marks.first else { return }
        XCTAssertTrue(headers[2].contains(mark.frame))
    }
}
