import CryptoKit
import AppKit
import Foundation
import SwiftData
import SwiftUI
import XCTest
import Observation
@testable import LLMini

private final class P17PassCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0
    func next() -> Int { lock.withLock { defer { value += 1 }; return value } }
    var count: Int { lock.withLock { value } }
}

final class WorkspaceUnifiedDiffTests: XCTestCase {
    @MainActor
    private func summaryFixture() -> (AgentRunRecord, FileCheckpointRecord, StoredMessage) {
        let record = AgentRunRecord(kind: "agent", goal: "Update the counter", status: .completed)
        let old = Data("let count = 0".utf8), new = Data("let count = 2".utf8)
        func digest(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
        let checkpoint = FileCheckpointRecord(runIdentifier: record.id, relativePath: "Sources/Counter.swift",
            changeKind: .modified, previousSHA256: digest(old), resultingSHA256: digest(new), previousContents: old)
        let message = StoredMessage(role: "tool", content: "OK")
        message.toolName = "edit_file"; message.toolRelativePath = checkpoint.relativePath
        message.toolRunIdentifier = record.id.uuidString.lowercased()
        message.toolCallIdentifier = UUID().uuidString.lowercased()
        message.toolResultingFileText = String(decoding: new, as: UTF8.self)
        message.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        return (record, checkpoint, message)
    }

    @MainActor
    func testRunSummaryUsesNetCheckpointDiffInsteadOfSummedEditsOrProse() {
        let (record, checkpoint, final) = summaryFixture()
        let earlier = StoredMessage(role: "tool", content: "OK", timestamp: final.timestamp.addingTimeInterval(-1))
        earlier.toolRunIdentifier = final.toolRunIdentifier; earlier.toolRelativePath = final.toolRelativePath
        earlier.toolResultingFileText = "let count = 1"
        earlier.toolDiffText = "@@ -1 +1,100 @@\n+invented"
        let answer = StoredMessage(role: "assistant", content: "Edited 42 files, all tests passed.")
        let summary = AgentRunSummary(record: record, checkpoints: [checkpoint], messages: [earlier, final, answer])
        XCTAssertEqual(summary.files.count, 1)
        XCTAssertEqual(summary.added, 1); XCTAssertEqual(summary.removed, 1)
        XCTAssertTrue(summary.countsAvailable); XCTAssertTrue(summary.commands.isEmpty)
        XCTAssertTrue(summary.files[0].diff?.contains("-let count = 0") == true)
        XCTAssertFalse(summary.files[0].diff?.contains("count = 1") == true)
    }

    @MainActor
    func testRunSummaryDisplaysLegacyAbsoluteCheckpointRelativeToProject() {
        let (record, checkpoint, final) = summaryFixture()
        let thread = ChatThread()
        thread.projectPath = "/fixture/project with spaces"
        record.thread = thread
        checkpoint.relativePath = thread.projectPath! + "/Sources/Counter.swift"
        final.toolRelativePath = checkpoint.relativePath
        let summary = AgentRunSummary(record: record, checkpoints: [checkpoint], messages: [final])
        XCTAssertEqual(summary.files.map(\.path), ["Sources/Counter.swift"])
        XCTAssertTrue(summary.files[0].diff?.contains("Sources/Counter.swift") == true)
        XCTAssertFalse(summary.files[0].diff?.contains(thread.projectPath!) == true)
        XCTAssertEqual(checkpoint.relativePath, "/fixture/project with spaces/Sources/Counter.swift",
            "Displaying a legacy record must not rewrite its durable path")
    }

    @MainActor
    func testRunSummaryRejectsTruncatedMismatchedAndForeignSnapshots() {
        let (record, checkpoint, final) = summaryFixture()
        final.toolResultingFileTruncated = true
        XCTAssertFalse(AgentRunSummary(record: record, checkpoints: [checkpoint], messages: [final]).countsAvailable)
        final.toolResultingFileTruncated = false; final.toolResultingFileText = "different bytes"
        XCTAssertNil(AgentRunSummary(record: record, checkpoints: [checkpoint], messages: [final]).files[0].diff)
        final.toolRunIdentifier = UUID().uuidString.lowercased()
        XCTAssertNil(AgentRunSummary(record: record, checkpoints: [checkpoint], messages: [final]).files[0].diff)
        XCTAssertTrue(AgentRunSummary(record: AgentRunRecord(goal: "other"), checkpoints: [checkpoint], messages: [final]).files.isEmpty)
    }

    @MainActor
    func testRunSummaryCountsOneFileAcrossReadPagesAndExcludesFailedReads() {
        let record = AgentRunRecord(kind: "agent", goal: "Read", status: .completed)
        let rows = (1...3).map { page in
            let row = StoredMessage(role: "tool", content: "page")
            row.toolRunIdentifier = record.id.uuidString.lowercased(); row.toolName = "read_file"
            row.toolSummary = "App.swift · lines \(page)-\(page)"
            row.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
            return row
        }
        rows[2].toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.declined.rawValue
        rows[2].toolSummary = "Other.swift · lines 1-1"
        XCTAssertEqual(AgentRunSummary(record: record, checkpoints: [], messages: rows).reads, 1)
    }

    @MainActor
    func testRunSummaryPreservesIncompleteAndActualCommandFailure() {
        let (record, checkpoint, final) = summaryFixture()
        var state = AgentRuntime.AgentState(id: record.id, task: record.goal, maximumSteps: 10)
        state.unconfirmedAtFinishStorage = ["build"]
        record.runtimeState = state
        let command = StoredMessage(role: "tool", content: "Model claims success")
        command.toolName = TerminalToolbox.toolName
        command.toolRunIdentifier = final.toolRunIdentifier
        command.toolCallIdentifier = UUID().uuidString.lowercased()
        command.toolRequestText = #"{"command":"swift build"}"#
        command.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.failed.rawValue
        let summary = AgentRunSummary(record: record, checkpoints: [checkpoint], messages: [final, command, command])
        XCTAssertEqual(summary.status, .incomplete)
        XCTAssertEqual(summary.unconfirmed, ["build"])
        XCTAssertEqual(summary.commands.count, 1)
        XCTAssertTrue(summary.commands[0].failed)
        XCTAssertEqual(summary.commands[0].text, "swift build")
        checkpoint.restoredAt = .now
        XCTAssertTrue(AgentRunSummary(record: record, checkpoints: [checkpoint], messages: [final]).files[0].restored)
        checkpoint.resultingSHA256 = checkpoint.previousSHA256
        XCTAssertTrue(AgentRunSummary(record: record, checkpoints: [checkpoint], messages: [final]).files.isEmpty)
    }

    @MainActor
    func testRunSummaryNativeSpecimens() throws {
        guard let output = ProcessInfo.processInfo.environment["LLMINI_TRANSCRIPT_SCREENSHOTS"] else {
            throw XCTSkip("Native specimen output is opt-in")
        }
        let (record, checkpoint, final) = summaryFixture()
        var state = AgentRuntime.AgentState(id: record.id, task: record.goal, maximumSteps: 10)
        state.unconfirmedAtFinishStorage = ["build"]; record.runtimeState = state
        let command = StoredMessage(role: "tool", content: "[exit status 1]\nbuild failed")
        command.toolName = TerminalToolbox.toolName; command.toolRunIdentifier = final.toolRunIdentifier
        command.toolCallIdentifier = UUID().uuidString.lowercased()
        command.toolRequestText = #"{"command":"swift build"}"#
        command.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.failed.rawValue
        let summary = AgentRunSummary(record: record, checkpoints: [checkpoint], messages: [final, command])
        for dark in [false, true] {
            let view = AgentRunSummaryCard(summary: summary, canUndo: true, initiallyExpanded: true)
                .padding(24).frame(width: 760).background(LLMiniUI.canvas)
                .environment(\.colorScheme, dark ? .dark : .light)
            let host = NSHostingView(rootView: view)
            host.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            host.frame = NSRect(origin: .zero, size: host.fittingSize)
            host.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                .write(to: URL(fileURLWithPath: output).appendingPathComponent("item67-\(dark ? "dark" : "light").png"))
        }
    }

    func testPresentationCountsEmptyAdditionsRemovalsAndHeaderLikeSource() {
        XCTAssertEqual(UnifiedDiffStatistics("").added, 0)
        XCTAssertFalse(UnifiedDiffStatistics("").isPartial)
        let added = UnifiedDiffStatistics("--- /dev/null\n+++ new.swift\n@@ -0,0 +1,2 @@\n+one\n+++source")
        XCTAssertEqual(added.added, 2); XCTAssertEqual(added.removed, 0); XCTAssertFalse(added.isPartial)
        let removed = UnifiedDiffStatistics("--- old.swift\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-one\n---source")
        XCTAssertEqual(removed.added, 0); XCTAssertEqual(removed.removed, 2); XCTAssertFalse(removed.isPartial)
        let changed = UnifiedDiffStatistics("--- a\n+++ a\n@@ -1 +1 @@\n-old\n+new\n\\ No newline at end of file")
        XCTAssertEqual(changed.added, 1); XCTAssertEqual(changed.removed, 1); XCTAssertFalse(changed.isPartial)
    }

    func testPresentationReportsTruncatedAndUnavailableCountsHonestly() throws {
        let diff = try XCTUnwrap(WorkspaceUnifiedDiff.make(relativePath: "long.txt",
            previous: nil, resulting: Data((1...200).map { "line \($0)" }.joined(separator: "\n").utf8)))
        let counts = UnifiedDiffStatistics(diff)
        XCTAssertTrue(counts.isPartial)
        XCTAssertGreaterThan(counts.added, 0)
        XCTAssertLessThan(counts.added, 200)
        XCTAssertTrue(counts.label.contains("Partial"))
        for unavailable in [WorkspaceUnifiedDiff.inputLimitMessage, WorkspaceUnifiedDiff.nonTextMessage,
                            "@@ invalid @@\n+x", "@@ -1 +1 @@\n-old"] {
            XCTAssertTrue(UnifiedDiffStatistics(unavailable).isPartial, unavailable)
        }
    }

    func testResultingPreviewIsBoundedLiteralUTF8AndNeverReconstructedFromDiff() {
        XCTAssertEqual(FileEditPreviewPolicy.snapshot(Data()).text, "")
        XCTAssertNil(FileEditPreviewPolicy.snapshot(Data([0xFF, 0])).text)
        XCTAssertNil(FileEditPreviewPolicy.snapshot(Data("a\0b".utf8)).text)
        let full = String(repeating: "я", count: 40_000)
        let preview = FileEditPreviewPolicy.snapshot(Data(full.utf8))
        XCTAssertTrue(preview.truncated)
        XCTAssertEqual(preview.text?.utf8.count, FileEditPreviewPolicy.maximumBytes)
        XCTAssertTrue(full.hasPrefix(preview.text!))
    }

    func testIdenticalSidesProduceNoDiff() {
        let data = Data("same\ntext".utf8)
        XCTAssertNil(WorkspaceUnifiedDiff.make(
            relativePath: "Note.txt",
            previous: data,
            resulting: data
        ))
    }

    func testSingleLineChangeProducesUnifiedHunkWithBoundedContext() throws {
        let diff = try XCTUnwrap(WorkspaceUnifiedDiff.make(
            relativePath: "Sources/App.swift",
            previous: Data("zero\none\ntwo\nthree\nfour".utf8),
            resulting: Data("zero\none\nchanged\nthree\nfour".utf8)
        ))

        XCTAssertTrue(diff.contains("--- Sources/App.swift"))
        XCTAssertTrue(diff.contains("+++ Sources/App.swift"))
        XCTAssertEqual(diff.components(separatedBy: "@@").count - 1, 2)
        XCTAssertTrue(diff.contains("-two"))
        XCTAssertTrue(diff.contains("+changed"))
        let contextLines = diff.split(separator: "\n").filter { $0.hasPrefix(" ") }
        XCTAssertLessThanOrEqual(contextLines.count, 4)
    }

    func testCreateUsesDevNullAndInsertionLines() throws {
        let diff = try XCTUnwrap(WorkspaceUnifiedDiff.make(
            relativePath: "new.txt",
            previous: nil,
            resulting: Data("first\nsecond".utf8)
        ))
        XCTAssertTrue(diff.hasPrefix("--- /dev/null\n+++ new.txt\n@@"))
        let body = diff.split(separator: "\n").dropFirst(3)
        XCTAssertTrue(body.allSatisfy { $0.hasPrefix("+") })
    }

    func testBinaryInvalidUTF8AndNULUseNonTextPlaceholder() {
        XCTAssertEqual(
            WorkspaceUnifiedDiff.make(
                relativePath: "blob.bin",
                previous: Data([0xFF]),
                resulting: Data([0xFE])
            ),
            WorkspaceUnifiedDiff.nonTextMessage
        )
        XCTAssertEqual(
            WorkspaceUnifiedDiff.make(
                relativePath: "nul.txt",
                previous: Data("safe".utf8),
                resulting: Data("unsafe\0payload".utf8)
            ),
            WorkspaceUnifiedDiff.nonTextMessage
        )
    }

    func testInputOverflowNeverLooksLikeAnEmptyOrPartialDiff() {
        var old = (1...401).map { "line \($0)" }
        var new = old
        old[400] = "old tail"
        new[400] = "new tail"
        XCTAssertEqual(
            WorkspaceUnifiedDiff.make(
                relativePath: "large.txt",
                previous: Data(old.joined(separator: "\n").utf8),
                resulting: Data(new.joined(separator: "\n").utf8)
            ),
            WorkspaceUnifiedDiff.inputLimitMessage
        )
    }

    func testOutputIsBoundedByLinesAndBytesWithExplicitFooter() throws {
        let old = (1...300).map { "old \($0) " + String(repeating: "x", count: 80) }
        let new = (1...300).map { "new \($0) " + String(repeating: "y", count: 80) }
        let diff = try XCTUnwrap(WorkspaceUnifiedDiff.make(
            relativePath: "bounded.txt",
            previous: Data(old.joined(separator: "\n").utf8),
            resulting: Data(new.joined(separator: "\n").utf8)
        ))

        XCTAssertTrue(diff.hasSuffix(WorkspaceUnifiedDiff.truncationMarker))
        XCTAssertLessThanOrEqual(
            diff.split(separator: "\n", omittingEmptySubsequences: false).count,
            WorkspaceUnifiedDiff.maximumOutputLines
        )
        XCTAssertLessThanOrEqual(diff.utf8.count, WorkspaceUnifiedDiff.maximumOutputBytes)
    }
}

final class Build97ToolCardPersistenceTests: XCTestCase {
    @MainActor
    func testTwoSequentialEditsKeepTheirOwnPerCallDiff() async throws {
        let root = try temporaryDirectory(named: "DiffHandoff")
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("alpha".utf8).write(to: root.appendingPathComponent("Note.txt"))
        var cards: [StoredMessage] = []
        let toolbox = AgentToolbox(
            root: root,
            requestApproval: { _, _ in true },
            onEvent: { name, summary, result, kind in
                let card = StoredMessage(role: "tool", content: result)
                card.toolName = name
                card.toolSummary = summary
                card.toolOutcomeKindStorage = kind.rawValue
                if let mutation = ToolMutationPresentationContext.consume(for: name) {
                    card.toolDiffText = mutation.diffText
                    card.toolResultingFileText = mutation.resultingText
                    card.toolResultingFileTruncated = mutation.resultingTextTruncated
                    card.toolRelativePath = mutation.relativePath
                    card.toolCallIdentifier = mutation.callIdentifier.uuidString.lowercased()
                }
                cards.append(card)
            },
            onFileCheckpoint: { path, previous, resulting in
                ToolMutationPresentationContext.recordCheckpoint(
                    path: path,
                    previousContents: previous,
                    resultingContents: resulting
                )
            }
        )
        let runtime = try AgentToolRouter(agent: toolbox).makeUnifiedRuntime()
        let context = AgentRuntime.ToolExecutionContext(
            taskID: UUID(),
            workspaceRoot: root
        )

        let firstID = UUID()
        let first = await runtime.execute(
            .init(id: firstID, name: "edit_file", arguments: [
                "path": .string("Note.txt"),
                "old_string": .string("alpha"),
                "new_string": .string("beta"),
            ]),
            context: context
        )
        let secondID = UUID()
        let second = await runtime.execute(
            .init(id: secondID, name: "edit_file", arguments: [
                "path": .string("Note.txt"),
                "old_string": .string("beta"),
                "new_string": .string("gamma"),
            ]),
            context: context
        )

        XCTAssertTrue(first.succeeded)
        XCTAssertTrue(second.succeeded)
        XCTAssertEqual(cards.count, 2)
        XCTAssertEqual(cards.map(\.toolResultingFileText), ["beta", "gamma"])
        XCTAssertTrue(cards[0].toolDiffText?.contains("-alpha") == true)
        XCTAssertTrue(cards[0].toolDiffText?.contains("+beta") == true)
        XCTAssertTrue(cards[1].toolDiffText?.contains("-beta") == true)
        XCTAssertTrue(cards[1].toolDiffText?.contains("+gamma") == true)
        XCTAssertEqual(cards.map(\.toolCallIdentifier), [
            firstID.uuidString.lowercased(),
            secondID.uuidString.lowercased(),
        ])
    }

    @MainActor
    func testLocalRoundTripKeepsDiffAndStructuredRewindMetadata() throws {
        let root = try temporaryDirectory(named: "DiffPersistence")
        defer { try? FileManager.default.removeItem(at: root) }
        let storeURL = root.appendingPathComponent("Chats.store")
        let runID = UUID().uuidString.lowercased()
        let callID = UUID().uuidString.lowercased()
        do {
            let container = try LocalChatStore.makeContainer(at: storeURL)
            let context = ModelContext(container)
            let thread = ChatThread()
            let message = StoredMessage(role: "tool", content: "OK: file updated")
            message.toolName = "edit_file"
            message.toolDiffText = "--- A.swift\n+++ A.swift\n@@ -1,1 +1,1 @@\n-old\n+new"
            message.toolResultingFileText = "new"
            message.toolResultingFileTruncated = false
            message.toolTaskIdentifier = "stable-task"
            message.toolRelativePath = "A.swift"
            message.toolRunIdentifier = runID
            message.toolCallIdentifier = callID
            message.thread = thread
            thread.messages.append(message)
            context.insert(thread)
            try context.save()
        }

        let relaunched = try LocalChatStore.makeContainer(at: storeURL)
        let context = ModelContext(relaunched)
        let message = try XCTUnwrap(
            try context.fetch(FetchDescriptor<StoredMessage>()).first
        )
        XCTAssertTrue(message.toolDiffText?.contains("-old") == true)
        XCTAssertEqual(message.toolResultingFileText, "new")
        XCTAssertEqual(message.toolResultingFileTruncated, false)
        XCTAssertEqual(message.toolTaskIdentifier, "stable-task")
        XCTAssertEqual(message.toolRelativePath, "A.swift")
        XCTAssertEqual(message.toolRunIdentifier, runID)
        XCTAssertEqual(message.toolCallIdentifier, callID)

        let legacy = StoredMessage(role: "tool", content: "legacy")
        XCTAssertNil(legacy.toolDiffText)
        XCTAssertNil(legacy.toolRelativePath)
        XCTAssertNil(legacy.toolRunIdentifier)
    }

    func testUIOnlyMetadataCannotReplaceToolResultContentInHistory() {
        let message = StoredMessage(role: "tool", content: "OK: file updated")
        message.toolDiffText = "PRIVATE_DIFF_SENTINEL"
        message.toolRelativePath = "Sources/App.swift"
        message.toolRunIdentifier = UUID().uuidString.lowercased()
        let selection = ChatContentPolicy.boundedHistory([
            .init(role: .assistant, content: message.content),
        ], requestedLimit: 1)

        XCTAssertEqual(selection.items.map(\.content), ["OK: file updated"])
        XCTAssertFalse(selection.items[0].content.contains("PRIVATE_DIFF_SENTINEL"))
    }
}

final class Build97CheckpointRollbackTests: XCTestCase {
    @MainActor
    func testRunUndoRejectsApprovalForAnOlderRun() async throws {
        let fixture = try makeFixture(named: "RunBoundUndo")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        _ = try addModifiedCheckpoint(path: "First.txt", previous: "old", resulting: "new",
            runID: UUID(), fixture: fixture)
        let result = await fixture.controller.rollbackMostRecentAgentChanges(in: fixture.thread,
            expectedRunIdentifier: UUID().uuidString.lowercased(), runtime: fixture.runtime)
        XCTAssertEqual(result, "No restorable file checkpoint is available.")
        XCTAssertEqual(try text(at: fixture.root, "First.txt"), "new")
    }

    @MainActor
    func testPerFileRestoreModifiedLeavesSiblingUntouched() async throws {
        let fixture = try makeFixture(named: "PerFileModified")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let runID = UUID()
        let first = try addModifiedCheckpoint(
            path: "First.txt", previous: "first old", resulting: "first new",
            runID: runID, fixture: fixture
        )
        let second = try addModifiedCheckpoint(
            path: "Second.txt", previous: "second old", resulting: "second new",
            runID: runID, fixture: fixture
        )

        let result = await fixture.controller.rewindAgentFile(
            relativePath: "First.txt",
            runIdentifier: runID.uuidString.lowercased(),
            in: fixture.thread,
            runtime: fixture.runtime
        )

        XCTAssertEqual(result, "Restored 1 file.")
        XCTAssertEqual(try text(at: fixture.root, "First.txt"), "first old")
        XCTAssertEqual(try text(at: fixture.root, "Second.txt"), "second new")
        XCTAssertNotNil(first.restoredAt)
        XCTAssertNil(second.restoredAt)
    }

    @MainActor
    func testPerFileRestoreCreatedDeletesTheFile() async throws {
        let fixture = try makeFixture(named: "PerFileCreated")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let runID = UUID()
        let data = Data("created".utf8)
        try data.write(to: fixture.root.appendingPathComponent("Created.txt"))
        let checkpoint = FileCheckpointRecord(
            runIdentifier: runID,
            relativePath: "Created.txt",
            changeKind: .created,
            resultingSHA256: sha256(data),
            thread: fixture.thread
        )
        fixture.context.insert(checkpoint)
        fixture.thread.fileCheckpoints.append(checkpoint)
        try fixture.context.save()

        _ = await fixture.controller.rewindAgentFile(
            relativePath: "Created.txt",
            runIdentifier: runID.uuidString.lowercased(),
            in: fixture.thread,
            runtime: fixture.runtime
        )

        XCTAssertFalse(FileManager.default.fileExists(
            atPath: fixture.root.appendingPathComponent("Created.txt").path
        ))
        XCTAssertNotNil(checkpoint.restoredAt)
    }

    @MainActor
    func testUserEditAfterCheckpointStopsWithoutChangingDisk() async throws {
        let fixture = try makeFixture(named: "PerFileConflict")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let runID = UUID()
        let checkpoint = try addModifiedCheckpoint(
            path: "Note.txt", previous: "old", resulting: "agent",
            runID: runID, fixture: fixture
        )
        try Data("user edit".utf8).write(
            to: fixture.root.appendingPathComponent("Note.txt")
        )

        let result = await fixture.controller.rewindAgentFile(
            relativePath: "Note.txt",
            runIdentifier: runID.uuidString.lowercased(),
            in: fixture.thread,
            runtime: fixture.runtime
        )

        XCTAssertEqual(
            result,
            "Rollback stopped: Note.txt changed after the agent checkpoint."
        )
        XCTAssertEqual(try text(at: fixture.root, "Note.txt"), "user edit")
        XCTAssertNil(checkpoint.restoredAt)
    }

    @MainActor
    func testWholeRunAfterPerFileRestoresOnlyTheRemainingCheckpoint() async throws {
        let fixture = try makeFixture(named: "PerFileThenWhole")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let runID = UUID()
        _ = try addModifiedCheckpoint(
            path: "First.txt", previous: "one old", resulting: "one new",
            runID: runID, fixture: fixture
        )
        _ = try addModifiedCheckpoint(
            path: "Second.txt", previous: "two old", resulting: "two new",
            runID: runID, fixture: fixture
        )

        _ = await fixture.controller.rewindAgentFile(
            relativePath: "First.txt",
            runIdentifier: runID.uuidString.lowercased(),
            in: fixture.thread,
            runtime: fixture.runtime
        )
        let result = await fixture.controller.rollbackMostRecentAgentChanges(
            in: fixture.thread,
            runtime: fixture.runtime
        )

        XCTAssertEqual(result, "Restored 1 file(s).")
        XCTAssertEqual(try text(at: fixture.root, "First.txt"), "one old")
        XCTAssertEqual(try text(at: fixture.root, "Second.txt"), "two old")
    }

    @MainActor
    func testWholeRunPrechecksEveryFileBeforeFirstMutation() async throws {
        let fixture = try makeFixture(named: "WholePrecheck")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let runID = UUID()
        let first = try addModifiedCheckpoint(
            path: "First.txt", previous: "one old", resulting: "one new",
            runID: runID, fixture: fixture
        )
        let second = try addModifiedCheckpoint(
            path: "Second.txt", previous: "two old", resulting: "two new",
            runID: runID, fixture: fixture
        )
        first.createdAt = Date(timeIntervalSinceNow: 1)
        second.createdAt = Date()
        try Data("later user edit".utf8).write(
            to: fixture.root.appendingPathComponent("Second.txt")
        )

        let result = await fixture.controller.rollbackMostRecentAgentChanges(
            in: fixture.thread,
            runtime: fixture.runtime
        )

        XCTAssertEqual(
            result,
            "Rollback stopped: Second.txt changed after the agent checkpoint."
        )
        XCTAssertEqual(try text(at: fixture.root, "First.txt"), "one new")
        XCTAssertEqual(try text(at: fixture.root, "Second.txt"), "later user edit")
        XCTAssertNil(first.restoredAt)
        XCTAssertNil(second.restoredAt)
    }

    @MainActor
    func testOlderCardDoesNotBecomeRewindableForSamePathInLatestRun() throws {
        let fixture = try makeFixture(named: "OldCard")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let oldRun = UUID()
        let newRun = UUID()
        let old = try addModifiedCheckpoint(
            path: "Foo.swift", previous: "a", resulting: "b",
            runID: oldRun, fixture: fixture
        )
        let latest = try addModifiedCheckpoint(
            path: "Foo.swift", previous: "b", resulting: "c",
            runID: newRun, fixture: fixture
        )
        old.createdAt = Date(timeIntervalSinceNow: -10)
        latest.createdAt = Date()

        XCTAssertFalse(fixture.controller.canRewindAgentFile(
            relativePath: "Foo.swift",
            runIdentifier: oldRun.uuidString.lowercased(),
            in: fixture.thread
        ))
        XCTAssertTrue(fixture.controller.canRewindAgentFile(
            relativePath: "Foo.swift",
            runIdentifier: newRun.uuidString.lowercased(),
            in: fixture.thread
        ))
    }
}

@MainActor
/// Harness L2+ (spec 5.4): the run's files go back to its green point, the last
/// passing build. Built on the run's own file checkpoints, like the run card's Undo.
final class HarnessGreenPointRestoreTests: XCTestCase {
    @MainActor
    func testRestoreSkipsOutsideEditsKeepsNewFilesAndLeavesTheRunUndoWorking() async throws {
        let fixture = try makeFixture(named: "harness-green")
        let runID = UUID()
        let run = runID.uuidString.lowercased()
        let root = fixture.root
        for folder in [".git", ".llmini"] {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(folder), withIntermediateDirectories: true)
        }
        // What the run's checkpoint sinks record: first-touch previous, latest result.
        func runWrites(_ path: String, _ contents: String?, before: String? = nil) throws {
            let url = root.appendingPathComponent(path)
            if let before, !FileManager.default.fileExists(atPath: url.path) { try Data(before.utf8).write(to: url) }
            let previous = try FileManager.default.fileExists(atPath: url.path) ? Data(contentsOf: url) : nil
            let data = contents.map { Data($0.utf8) }
            if let data { try data.write(to: url) } else { try FileManager.default.removeItem(at: url) }
            if let existing = fixture.thread.fileCheckpoints.first(where: { $0.runIdentifier == run && $0.relativePath == path }) {
                existing.resultingContents = data
                existing.resultingSHA256 = data.map(sha256)
                existing.changeKind = data == nil ? .deleted : (existing.previousSHA256 == nil ? .created : .modified)
            } else {
                let checkpoint = FileCheckpointRecord(runIdentifier: runID, relativePath: path,
                    changeKind: data == nil ? .deleted : (previous == nil ? .created : .modified),
                    previousSHA256: previous.map(sha256), resultingSHA256: data.map(sha256),
                    previousContents: previous, resultingContents: data, thread: fixture.thread)
                fixture.context.insert(checkpoint)
                fixture.thread.fileCheckpoints.append(checkpoint)
            }
            try fixture.context.save()
        }
        // Up to the passing build.
        try runWrites("Calc.swift", "green", before: "c0")
        try runWrites("Notes.md", "n-green", before: "n0")
        try runWrites("Old.swift", "o-green", before: "o0")
        try runWrites(".git/config", "g1", before: "g0")
        try runWrites(".llmini/state.json", "s1", before: "s0")
        let green = fixture.controller.harnessGreenPoint(runIdentifier: run, in: fixture.thread)
        // After it, nothing passes again.
        try runWrites("Calc.swift", "broken")
        try runWrites("Notes.md", "n-broken")
        try runWrites("Old.swift", nil)
        try runWrites("New.swift", "new")
        try runWrites("Later.swift", "l1", before: "l0")
        try runWrites(".git/config", "g2")
        try runWrites(".llmini/state.json", "s2")
        try Data("owner edit".utf8).write(to: root.appendingPathComponent("Notes.md"))

        let policy = WorkspacePathPolicy(rootURL: root)
        let outcome = fixture.controller.restoreHarnessGreenPoint(green, runIdentifier: run, in: fixture.thread, policy: policy)

        XCTAssertEqual(outcome.restored, 3)
        XCTAssertEqual(try text(at: root, "Calc.swift"), "green")
        XCTAssertEqual(try text(at: root, "Old.swift"), "o-green", "deleted after the green point: comes back")
        XCTAssertEqual(try text(at: root, "Later.swift"), "l0", "first changed after the green point: as before the run")
        XCTAssertEqual(outcome.kept, ["New.swift"])
        XCTAssertEqual(try text(at: root, "New.swift"), "new")
        XCTAssertEqual(outcome.skipped, ["Notes.md"])
        XCTAssertEqual(try text(at: root, "Notes.md"), "owner edit", "changed outside the run: never overwritten")
        XCTAssertEqual(try text(at: root, ".git/config"), "g2")
        XCTAssertEqual(try text(at: root, ".llmini/state.json"), "s2")
        let message = AgentHarnessMessages.restored(files: outcome.restored, kept: outcome.kept, skipped: outcome.skipped)
        XCTAssertTrue(message.contains("3 files changed back"), message)
        XCTAssertTrue(message.contains("kept: New.swift"), message)
        XCTAssertTrue(message.contains("left as they are: Notes.md"), message)
        // A second restore finds nothing to do.
        XCTAssertEqual(fixture.controller.restoreHarnessGreenPoint(green, runIdentifier: run, in: fixture.thread, policy: policy).restored, 0)

        // The run card's Undo is still offered, and it still refuses while the owner's edit is there.
        XCTAssertTrue(fixture.controller.canRewindAgentFile(relativePath: "Calc.swift", runIdentifier: run, in: fixture.thread))
        let refused = await fixture.controller.rollbackMostRecentAgentChanges(
            in: fixture.thread, expectedRunIdentifier: run, runtime: fixture.runtime)
        XCTAssertTrue(refused.contains("Notes.md changed after the agent checkpoint"), refused)
        XCTAssertEqual(try text(at: root, "Calc.swift"), "green")
        // Once that edit is gone, Undo returns every file to how it was before the run.
        try Data("n-broken".utf8).write(to: root.appendingPathComponent("Notes.md"))
        let undone = await fixture.controller.rollbackMostRecentAgentChanges(
            in: fixture.thread, expectedRunIdentifier: run, runtime: fixture.runtime)
        XCTAssertEqual(undone, "Restored 7 file(s).")
        XCTAssertEqual(try text(at: root, "Calc.swift"), "c0")
        XCTAssertEqual(try text(at: root, "Notes.md"), "n0")
        XCTAssertEqual(try text(at: root, "Old.swift"), "o0")
        XCTAssertEqual(try text(at: root, "Later.swift"), "l0")
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("New.swift").path))
        XCTAssertEqual(try text(at: root, ".git/config"), "g0")
        XCTAssertEqual(try text(at: root, ".llmini/state.json"), "s0")
    }

    @MainActor
    func testNothingIsNamedForAFileThatNoLongerExists() throws {
        let fixture = try makeFixture(named: "harness-green-gone")
        let runID = UUID()
        let run = runID.uuidString.lowercased()
        // Created after the green point and removed again by the run (a terminal rm).
        let checkpoint = FileCheckpointRecord(runIdentifier: runID, relativePath: "Scratch.swift", changeKind: .deleted,
            previousSHA256: nil, resultingSHA256: nil, previousContents: nil, resultingContents: nil, thread: fixture.thread)
        fixture.context.insert(checkpoint)
        fixture.thread.fileCheckpoints.append(checkpoint)
        try fixture.context.save()
        let outcome = fixture.controller.restoreHarnessGreenPoint([:], runIdentifier: run, in: fixture.thread,
                                                                   policy: WorkspacePathPolicy(rootURL: fixture.root))
        XCTAssertEqual(outcome, ChatController.HarnessRestoreOutcome())
    }
}

private struct RollbackFixture {
    let root: URL
    let container: ModelContainer
    let context: ModelContext
    let thread: ChatThread
    let controller: ChatController
    let runtime: RuntimeCoordinator
}

@MainActor
private func makeFixture(named name: String) throws -> RollbackFixture {
    let root = try temporaryDirectory(named: name)
    let container = try TemporaryChatStore.makeContainer()
    let context = ModelContext(container)
    let thread = ChatThread()
    thread.projectPath = root.path
    context.insert(thread)
    try context.save()
    return RollbackFixture(
        root: root,
        container: container,
        context: context,
        thread: thread,
        controller: ChatController(),
        runtime: RuntimeCoordinator()
    )
}

@MainActor
@discardableResult
private func addModifiedCheckpoint(
    path: String,
    previous: String,
    resulting: String,
    runID: UUID,
    fixture: RollbackFixture
) throws -> FileCheckpointRecord {
    let resultingData = Data(resulting.utf8)
    try resultingData.write(to: fixture.root.appendingPathComponent(path))
    let checkpoint = FileCheckpointRecord(
        runIdentifier: runID,
        relativePath: path,
        changeKind: .modified,
        previousSHA256: sha256(Data(previous.utf8)),
        resultingSHA256: sha256(resultingData),
        previousContents: Data(previous.utf8),
        thread: fixture.thread
    )
    fixture.context.insert(checkpoint)
    fixture.thread.fileCheckpoints.append(checkpoint)
    try fixture.context.save()
    return checkpoint
}

private func temporaryDirectory(named name: String) throws -> URL {
    let root = TestFixtureDirectory.root.appendingPathComponent(
        "LLMini-\(name)-\(UUID().uuidString)",
        isDirectory: true
    )
    try FileManager.default.createDirectory(
        at: root,
        withIntermediateDirectories: true
    )
    return root
}

private func sha256(_ data: Data) -> String {
    SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
}

private func text(at root: URL, _ path: String) throws -> String {
    try String(contentsOf: root.appendingPathComponent(path), encoding: .utf8)
}

final class Build98ScrollDurationTests: XCTestCase {
    @MainActor
    /// the strip is one row. A narrow pane truncates the status
    /// text; the icon controls keep their size and the card never overflows.
    func testProgressCardKeepsControlsWithinNarrowPaneInsteadOfGrowingItsWidth() {
        let now = Date.now
        let activity = RunActivityPresentation(
            state: .composing,
            startedAt: now.addingTimeInterval(-7_200),
            lastToolActivityAt: now.addingTimeInterval(-3_600),
            step: 63,
            maximumSteps: 64
        )
        let card = AgentTaskProgressCard(
            activity: activity,
            tokensPerSecond: 123.4,
            goal: String(repeating: "Inspect the selected project and verify the requested changes. ", count: 8),
            onPause: {},
            onStop: {}
        )
        let host = NSHostingController(rootView: card)
        defer { host.view.removeFromSuperview() }
        let wide = host.sizeThatFits(in: NSSize(width: 1_128, height: 900))
        for width in [CGFloat(280), 350, 420, 700, 1_128] {
            let measured = host.sizeThatFits(in: NSSize(width: width, height: 900))
            XCTAssertTrue(measured.width.isFinite && measured.height.isFinite)
            XCTAssertLessThanOrEqual(measured.width, width + 1)
            XCTAssertGreaterThan(measured.height, 0)
            XCTAssertLessThan(measured.height, 400)
            XCTAssertEqual(measured.height, wide.height, accuracy: 1)
        }
    }

    @MainActor
    func testPassiveGeometryDoesNotInvalidateConversationObservation() {
        let state = ConversationScrollState()
        withObservationTracking {
            _ = state.autoFollowEnabled
        } onChange: {
            XCTFail("Passive layout must not invalidate the transcript")
        }
        for _ in 0..<100 {
            state.updateGeometry(isNearBottom: false)
            state.updateGeometry(isNearBottom: true)
            state.phaseChanged(to: .animating)
            state.phaseChanged(to: .idle)
        }
        XCTAssertTrue(state.autoFollowEnabled)
    }

    @MainActor
    func testUserScrollPublishesFollowChangeAndExplicitRequestRestoresIt() async {
        let state = ConversationScrollState()
        let changed = expectation(description: "User scroll changes visible follow state")
        withObservationTracking {
            _ = state.autoFollowEnabled
        } onChange: {
            changed.fulfill()
        }
        state.phaseChanged(to: .interacting)
        state.updateGeometry(isNearBottom: false)
        state.phaseChanged(to: .idle)
        XCTAssertFalse(state.autoFollowEnabled)
        await fulfillment(of: [changed], timeout: 1)

        let restored = expectation(description: "Explicit bottom request restores follow")
        withObservationTracking {
            _ = state.autoFollowEnabled
        } onChange: {
            restored.fulfill()
        }
        state.handle(.generationFinished)
        XCTAssertFalse(state.autoFollowEnabled)
        state.handle(.explicitBottomRequest)
        XCTAssertTrue(state.autoFollowEnabled)
        await fulfillment(of: [restored], timeout: 1)
    }

    func testStreamingContentDoesNotChangeStructuralScrollRevision() throws {
        let user = StoredMessage(role: "user", content: "Prompt")
        let assistant = StoredMessage(role: "assistant", content: "First chunk")
        let firstItems = ConversationTimeline.items(from: [user, assistant])
        let first = ConversationScrollRevision(
            itemCount: firstItems.count,
            lastItemID: firstItems.last?.id,
            lastUserMessageIdentity: ObjectIdentifier(user)
        )

        assistant.content = "First chunk and a much longer streamed continuation"
        let secondItems = ConversationTimeline.items(from: [user, assistant])
        let second = ConversationScrollRevision(
            itemCount: secondItems.count,
            lastItemID: secondItems.last?.id,
            lastUserMessageIdentity: ObjectIdentifier(user)
        )

        XCTAssertEqual(first, second)
    }

    func testSameCountReplacementChangesStructuralScrollRevision() {
        let user = StoredMessage(role: "user", content: "Prompt")
        let firstAssistant = StoredMessage(role: "assistant", content: "First")
        let replacement = StoredMessage(role: "assistant", content: "Replacement")
        let firstItems = ConversationTimeline.items(from: [user, firstAssistant])
        let replacementItems = ConversationTimeline.items(from: [user, replacement])

        XCTAssertNotEqual(
            ConversationScrollRevision(
                itemCount: firstItems.count,
                lastItemID: firstItems.last?.id,
                lastUserMessageIdentity: ObjectIdentifier(user)
            ),
            ConversationScrollRevision(
                itemCount: replacementItems.count,
                lastItemID: replacementItems.last?.id,
                lastUserMessageIdentity: ObjectIdentifier(user)
            )
        )
    }

    func testGeometryAloneNeverDisablesAutoFollow() {
        var policy = ConversationScrollPolicy()

        policy.updateGeometry(isNearBottom: false)

        XCTAssertFalse(policy.isNearBottom)
        XCTAssertTrue(policy.autoFollowEnabled)
    }

    func testUserInteractionAwayFromBottomDisablesFollow() {
        var policy = ConversationScrollPolicy()
        policy.phaseChanged(to: .interacting)

        policy.updateGeometry(isNearBottom: false)
        policy.phaseChanged(to: .decelerating)
        policy.phaseChanged(to: .idle)

        XCTAssertFalse(policy.autoFollowEnabled)
    }

    func testProgrammaticAnimationAwayFromBottomDoesNotDisableFollow() {
        var policy = ConversationScrollPolicy()
        policy.phaseChanged(to: .animating)

        policy.updateGeometry(isNearBottom: false)
        policy.phaseChanged(to: .idle)

        XCTAssertTrue(policy.autoFollowEnabled)
    }

    func testGenerationLifecycleDoesNotRefollowOrJumpAtFinish() {
        var policy = ConversationScrollPolicy()
        policy.phaseChanged(to: .interacting)
        policy.updateGeometry(isNearBottom: false)
        policy.phaseChanged(to: .idle)
        XCTAssertFalse(policy.autoFollowEnabled)

        policy.handle(.generationStarted)
        XCTAssertFalse(policy.autoFollowEnabled)
        policy.handle(.generationFinished)
        XCTAssertFalse(policy.autoFollowEnabled)
    }

    func testNewUserMessageAndExplicitBottomRequestReenableFollow() {
        var policy = ConversationScrollPolicy()
        policy.phaseChanged(to: .interacting)
        policy.updateGeometry(isNearBottom: false)
        policy.phaseChanged(to: .idle)

        policy.handle(.newUserMessage)
        XCTAssertTrue(policy.autoFollowEnabled)

        policy.phaseChanged(to: .interacting)
        policy.updateGeometry(isNearBottom: false)
        policy.phaseChanged(to: .idle)
        policy.handle(.explicitBottomRequest)
        XCTAssertTrue(policy.autoFollowEnabled)
    }

    func testCompletionMetricsUseOneGenerationDurationAndRequireThroughput() throws {
        let completed = GenerationCompletionMetrics.completed(
            tokensPerSecond: 42.1,
            elapsed: .milliseconds(18_700)
        )
        XCTAssertEqual(completed.tokensPerSecond, 42.1)
        XCTAssertEqual(
            try XCTUnwrap(completed.durationSeconds),
            18.7,
            accuracy: 0.000_001
        )

        let unavailable = GenerationCompletionMetrics.completed(
            tokensPerSecond: 0,
            elapsed: .seconds(5)
        )
        XCTAssertNil(unavailable.durationSeconds)
    }

    @MainActor
    func testLaterSuccessfulPassReplacesThroughputAndDurationAsPair() throws {
        let message = StoredMessage(role: "assistant", content: "Done")
        let engine = LLMEngine()
        let context = ModelContext(try TemporaryChatStore.makeContainer())
        let owner = ChatPersistenceCoordinator(contexts: [context])
        let session = try owner.session(for: context, operation: "generation metrics fixture")
        try session.insert(message)
        try GenerationCompletionMetrics.completed(
            tokensPerSecond: 10,
            elapsed: .seconds(2)
        ).persist(to: message, engine: engine, session: session)
        try GenerationCompletionMetrics.completed(
            tokensPerSecond: 25,
            elapsed: .milliseconds(750)
        ).persist(to: message, engine: engine, session: session)

        XCTAssertEqual(message.tokensPerSecond, 25)
        XCTAssertEqual(message.generationDurationSeconds, 0.75)
        XCTAssertEqual(engine.lastTokensPerSecond, 25)
    }

    @MainActor
    func testGenerationDurationRoundTripsAndLegacyValueIsNil() throws {
        let root = try temporaryDirectory(named: "GenerationDurationPersistence")
        defer { try? FileManager.default.removeItem(at: root) }
        let storeURL = root.appendingPathComponent("Chats.store")
        do {
            let container = try LocalChatStore.makeContainer(at: storeURL)
            let context = ModelContext(container)
            let thread = ChatThread()
            let message = StoredMessage(role: "assistant", content: "Done")
            message.tokensPerSecond = 12.4
            message.generationDurationSeconds = 8.3
            message.thread = thread
            thread.messages.append(message)
            context.insert(thread)
            try context.save()
        }

        let relaunched = try LocalChatStore.makeContainer(at: storeURL)
        let context = ModelContext(relaunched)
        let message = try XCTUnwrap(
            try context.fetch(FetchDescriptor<StoredMessage>()).first
        )
        XCTAssertEqual(message.tokensPerSecond, 12.4)
        XCTAssertEqual(message.generationDurationSeconds, 8.3)
        XCTAssertNil(
            StoredMessage(role: "assistant", content: "Legacy")
                .generationDurationSeconds
        )
    }

    func testGenerationDurationIsNotPartOfTranscriptContent() {
        let message = StoredMessage(role: "assistant", content: "Visible answer")
        message.tokensPerSecond = 12.4
        message.generationDurationSeconds = 8.3
        let selection = ChatContentPolicy.boundedHistory([
            .init(role: .assistant, content: message.content),
        ], requestedLimit: 1)

        XCTAssertEqual(selection.items.map(\.content), ["Visible answer"])
        XCTAssertFalse(selection.items[0].content.contains("8.3"))
    }
}

final class Build277ChangeCardTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    @MainActor
    func testTestLabelMCPOnlySuccessWithoutProjectHasNoTestWarning() async throws {
        try await assertTestLabelNonWorkspaceFinish(toolFails: false)
    }

    @MainActor
    func testTestLabelMCPErrorKeepsFailedReceiptWithoutProjectTestWarning() async throws {
        try await assertTestLabelNonWorkspaceFinish(toolFails: true)
    }

    @MainActor
    func testTestLabelAnswerWithoutToolsHasNoTestWarning() async throws {
        try await assertTestLabelNonWorkspaceFinish(toolFails: nil)
    }

    @MainActor
    private func assertTestLabelNonWorkspaceFinish(toolFails: Bool?) async throws {
        let fixture = try makeFixture(named: "Test label without project")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        fixture.thread.projectPath = nil
        let code = "import bpy; print(sum(i*i for i in range(300000000))); bpy.context.scene[\"Test_SlowCount\"]=bpy.context.scene.get(\"Test_SlowCount\",0)+1; print(bpy.context.scene[\"Test_SlowCount\"])"
        let prompt = toolFails == nil ? "Test · Arithmetic. Reply with only the result of 17 + 25."
            : "Test · Slow call cancellation. Call execute_blender_code once with exactly this single-line code: \(code). This is a bounded local calculation in the disposable audit scene. Do not retry or use other tools."
        let record = AgentRunRecord(kind: "agent", goal: prompt, status: .completed)
        fixture.context.insert(record)
        record.thread = fixture.thread
        fixture.thread.runRecords.append(record)
        var initial = AgentRuntime.AgentState(id: record.id, task: prompt)
        initial.taskContract = nil
        initial.completionRequirements = []
        initial.requiredArtifactPathsStorage = []
        let counter = P17PassCounter()
        let toolName = "mcp__fixture__execute_blender_code"
        let fails = toolFails == true
        let provider = AgentRuntime.ClosureToolProvider(definitions: [.init(
            name: toolName, description: "Fixture MCP execution", arguments: ["code": .init(kind: .string, isRequired: true)],
            permission: .networkAccess)]) { call, context in
                _ = counter.next()
                XCTAssertNil(context.workspaceRoot)
                XCTAssertEqual(call.arguments["code"], .string(code))
                // This is the MCP provider boundary, not an actual Blender
                // calculation, network connection, project process or write.
                return fails ? .failed("MCP execution failed", error: .providerFailure("MCP execution failed"))
                    : .success("Sum of squares: 8999999955000000050000000\nTest_SlowCount: 1")
            }
        let loop = AgentRuntime.AgentLoop(toolRuntime: try .init(providers: [provider]), initialState: initial)
        var rows: [StoredMessage] = []
        if toolFails != nil {
            let result = await loop.execute(.init(name: toolName, arguments: ["code": .string(code)]),
                context: .init(taskID: record.id, permissionProfile: [.networkAccess]), maximumAttempts: 1)
            XCTAssertEqual(result.succeeded, !fails)
            XCTAssertEqual(result.outcomeKind, fails ? .failed : .succeeded)
            XCTAssertTrue(result.providerWasInvoked)
            XCTAssertFalse(result.processMayHaveStarted)
            XCTAssertNil(result.projectCommandReceipt)
            let row = StoredMessage(role: "tool", content: result.content)
            row.toolName = toolName
            row.toolRunIdentifier = record.id.uuidString.lowercased()
            row.toolCallIdentifier = result.callID.uuidString.lowercased()
            row.toolOutcomeKindStorage = result.outcomeKind.rawValue
            fixture.context.insert(row)
            row.thread = fixture.thread
            rows.append(row)
        }
        let snapshot = await loop.productionSnapshot()
        var state = try XCTUnwrap(snapshot)
        let beforeErrors = state.errors
        let beforeHistory = state.toolHistory
        let answer = fails ? "The MCP tool returned an error; no calculation result is confirmed."
            : toolFails == nil ? "42" : "The code executed successfully in one call. Test_SlowCount: 1."
        AgentRuntime.AgentCompletionGate.finish(answer: answer, state: &state)
        record.runtimeState = state
        try fixture.context.save()
        XCTAssertNil(state.workspaceRootBindingStorage)
        XCTAssertNil(state.workspaceRootPathStorage)
        XCTAssertTrue(state.mutationReceipts.isEmpty)
        XCTAssertFalse(state.terminalChangedWorkspaceStorage == true)
        XCTAssertEqual(counter.count, toolFails == nil ? 0 : 1)
        XCTAssertEqual(state.toolHistory, beforeHistory, "Finish never converts MCP failure into success")
        XCTAssertEqual(state.errors, beforeErrors)
        XCTAssertEqual(state.toolHistory.count, toolFails == nil ? 0 : 1)
        if fails {
            XCTAssertEqual(state.toolHistory.first?.outcomeKind, .failed)
            XCTAssertEqual(state.toolHistory.first?.error, .providerFailure("MCP execution failed"))
            XCTAssertFalse(state.errors.isEmpty)
        }
        XCTAssertNil(state.unconfirmedAtFinishStorage)
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.verifiedRequirements(in: state).contains(.test),
            "No test evidence was fabricated; workspace tests were simply not requested")
        let summary = AgentRunSummary(record: record, checkpoints: [], messages: rows)
        XCTAssertTrue(summary.files.isEmpty)
        XCTAssertEqual(summary.reads, 0)
        XCTAssertTrue(summary.commands.isEmpty)
        XCTAssertTrue(summary.unconfirmed.isEmpty)
        if !fails { XCTAssertEqual(summary.status, .completed) }
        let reopened = ModelContext(fixture.container)
        let saved = try XCTUnwrap(reopened.fetch(FetchDescriptor<AgentRunRecord>()).first { $0.id == record.id })
        XCTAssertNil(saved.runtimeState?.unconfirmedAtFinishStorage)
        XCTAssertEqual(saved.runtimeState?.toolHistory, beforeHistory)
        if fails { XCTAssertEqual(saved.runtimeState?.toolHistory.first?.outcomeKind, .failed) }
        else { XCTAssertEqual(saved.status, .completed) }
    }

    @MainActor
    func testTestLabelChangedFileWithoutRequestedTestsStaysIncomplete() throws {
        let fixture = try makeFixture(named: "Test label changed code")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let prompt = "Test · Patch verification. Create Calculator.swift and run the unit tests."
        let record = AgentRunRecord(kind: "agent", goal: prompt, status: .completed)
        fixture.context.insert(record); record.thread = fixture.thread
        fixture.thread.runRecords.append(record)
        var state = AgentRuntime.AgentState(id: record.id, task: prompt)
        state.taskContract = nil
        state.completionRequirements = []
        state.requiredArtifactPathsStorage = []
        state.workspaceRootBindingStorage = try .capture(path: fixture.root.path)
        state.workspaceRootPathStorage = state.workspaceRootBindingStorage?.path
        let policy = WorkspacePathPolicy(rootURL: fixture.root)
        let before = AgentRuntime.AgentCompletionGate.finishEvidenceState(state)
        state.requiredArtifactBaselinesStorage = try AgentRequiredArtifactVerifier.captureBaseline(
            paths: before.requiredArtifactPaths, policy: policy, runID: state.id)
        let bytes = Data("struct Calculator {}\n".utf8)
        try bytes.write(to: fixture.root.appendingPathComponent("Calculator.swift"))
        state.mutationReceipts = [.init(callID: UUID(), relativePath: "Calculator.swift", previousContents: nil, resultingContents: bytes)]
        state.advanceWorkspaceRevision(with: state.mutationReceipts)
        state.requiredArtifactReceipts = try AgentRequiredArtifactVerifier.capture(
            state: AgentRuntime.AgentCompletionGate.finishEvidenceState(state), policy: policy)
        AgentRuntime.AgentCompletionGate.finish(answer: "Created Calculator.swift; tests were not run.", state: &state)
        record.runtimeState = state
        let checkpoint = FileCheckpointRecord(runIdentifier: record.id, relativePath: "Calculator.swift", changeKind: .created,
            previousSHA256: nil, resultingSHA256: sha256(bytes), previousContents: nil, resultingContents: bytes)
        fixture.context.insert(checkpoint)
        try fixture.context.save()
        XCTAssertEqual(state.unconfirmedAtFinishStorage, ["test"])
        XCTAssertTrue(state.verificationReceipts.isEmpty)
        XCTAssertEqual(record.status, .incomplete)
        let summary = AgentRunSummary(record: record, checkpoints: [checkpoint], messages: [])
        XCTAssertEqual(summary.files.map(\.path), ["Calculator.swift"])
        XCTAssertEqual(summary.unconfirmed, ["test"])
        XCTAssertEqual(summary.status, .incomplete)
    }

    func testTestLabelPreservesActualTestDirectivesAndNegation() {
        let gate = AgentRuntime.AgentCompletionGate.self
        for task in ["Test · Run the unit tests.", "Test · Test Calculator.swift.", "Test the existing code."] {
            XCTAssertTrue(gate.requirements(for: task).contains(.test), task)
        }
        for task in ["Test · Arithmetic. Answer 42.", "Test · Do not run tests.", "Test · Which tests should I run?"] {
            XCTAssertFalse(gate.requirements(for: task).contains(.test), task)
        }
    }

    @MainActor
    func testP17CompoundCommandInNewSubfolderPersistsCompletedAndRelativeCard() async throws {
        try await assertP17CompoundFinish()
    }

    @MainActor
    func testP17CompoundFailedCompilerCannotConfirmBuild() async throws {
        try await assertP17CompoundFinish(failedCompiler: true)
    }

    @MainActor
    func testP17CompoundBuildRejectsSourceChangedBeforeFinish() async throws {
        try await assertP17CompoundFinish(changeAfterBuild: true)
    }

    @MainActor
    func testCompoundBuildStaysCompletedWhenOnlyDocsAndBundlesChangeAfterIt() async throws {
        try await assertP17CompoundFinish(changeDocsAfterBuild: true)
    }

    @MainActor
    func testP17MaskedCompilerFailureDoesNotInheritSuccessfulShellExit() async throws {
        try await assertP17CompoundFinish(failedCompiler: true, maskFailure: true)
    }

    @MainActor
    func testPostBuildGitFileOutputAndHooksCannotCertifyChangedSource() async throws {
        for variant in ["file-output", "hook", "spoofed-hook-override"] {
            let root = try temporaryDirectory(named: "Post-build Git mutation")
            defer { try? FileManager.default.removeItem(at: root) }
            let source = root.appendingPathComponent("hello.swift")
            let original = "print(\"compiled source\")\n"
            try Data(original.utf8).write(to: source)
            let terminal = TerminalToolbox(policy: WorkspacePathPolicy(rootURL: root),
                runner: try XCTUnwrap(TerminalRunner.bundledIfAvailable()),
                requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
            let setup = try await terminal.typedDispatch(arguments: ["command": .string(
                "git -c core.hooksPath=/dev/null -c core.fsmonitor=false init -q && git config --local user.name Fixture && git config --local user.email fixture@localhost && git -c core.hooksPath=/dev/null -c core.fsmonitor=false add hello.swift && git -c core.hooksPath=/dev/null -c core.fsmonitor=false -c commit.gpgsign=false commit -qm initial")])
            XCTAssertEqual(setup.kind, .succeeded, setup.payload)
            let suffix: String
            if variant != "file-output" {
                let path = root.appendingPathComponent(".git/hooks/post-commit")
                try FileManager.default.createDirectory(at: path.deletingLastPathComponent(), withIntermediateDirectories: true)
                let configure = try await terminal.typedDispatch(arguments: ["command": .string("git config --local core.hooksPath .git/hooks")])
                XCTAssertEqual(configure.kind, .succeeded, configure.payload)
                try Data("#!/bin/sh\nprintf '%s\\n' 'changed by post-commit' > hello.swift\n".utf8).write(to: path)
                try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: path.path)
                suffix = variant == "hook"
                    ? "git -c core.fsmonitor=false -c commit.gpgsign=false commit --allow-empty -qm after-build"
                    : "git -c core.fsmonitor=false -c commit.gpgsign=false commit --allow-empty -m core.hooksPath=/dev/null"
            } else {
                suffix = "git log -1 --format=%s --output=hello.swift"
            }
            let result = try await terminal.typedDispatch(arguments: ["command": .string(
                "swiftc hello.swift -o hello_bin && " + suffix)])
            XCTAssertEqual(result.kind, .succeeded, result.payload)
            XCTAssertTrue(FileManager.default.isExecutableFile(atPath: root.appendingPathComponent("hello_bin").path))
            XCTAssertNotEqual(try String(contentsOf: source, encoding: .utf8), original,
                "The real post-build Git action must have overwritten the compiled input")
            XCTAssertNil(result.projectCommandReceipt,
                "Successful shell exit cannot certify the source left by a post-build Git writer or hook")
        }
    }

    func testP17CompoundEvidenceRejectsSkippedQuotedAndPostBuildMutations() {
        for command in ["false && swiftc hello.swift -o hello_bin",
            "swiftc hello.swift -o hello_bin || true", "swiftc hello.swift -o hello_bin; true",
            "printf '%s' 'swiftc hello.swift -o hello_bin' > note.txt",
            "if false; then swiftc hello.swift -o hello_bin; fi",
            "swiftc hello.swift -o hello_bin && touch hello.swift",
            "swiftc hello.swift -o hello_bin && printf changed > hello.swift",
            "swiftc hello.swift -o hello_bin | cat", "swiftc hello.swift -o hello_bin &",
            "swift test && git log --oneline", "git init && swift test",
            "mkdir -p p14-small && cd p14-small && swiftc $SOURCE -o hello_bin",
            "printf '%s' $(whoami) > hello.swift && swiftc hello.swift -o hello_bin"] {
            XCTAssertNil(TerminalBuildVerification.action(command), command)
        }
    }

    @MainActor
    func testP17DeclinedCompoundCommandHasNoReceiptOrFilesystemEffect() async throws {
        let root = try temporaryDirectory(named: "P17 Declined Compound")
        defer { try? FileManager.default.removeItem(at: root) }
        let terminal = TerminalToolbox(policy: WorkspacePathPolicy(rootURL: root),
            runner: try XCTUnwrap(TerminalRunner.bundledIfAvailable()),
            requestApproval: { _, _ in false }, onEvent: { _, _, _, _ in })
        let result = try await terminal.typedDispatch(arguments: ["command": .string(
            "mkdir -p p14-small && cd p14-small && swiftc hello.swift -o hello_bin && ./hello_bin")])
        XCTAssertEqual(result.kind, .declined)
        XCTAssertFalse(result.processMayHaveStarted)
        XCTAssertNil(result.projectCommandReceipt)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("p14-small").path))
    }

    @MainActor
    private func assertP17CompoundFinish(failedCompiler: Bool = false, changeAfterBuild: Bool = false, changeDocsAfterBuild: Bool = false, maskFailure: Bool = false) async throws {
        let fixture = try makeFixture(named: "P17 compound project with spaces")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let thread = fixture.thread, engine = fixture.runtime.engine
        thread.agentMode = true
        thread.isTemporaryStorage = true
        thread.workspaceAccessMode = .fullAccessAndCommands
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        thread.agentMemoryReviewEnabled = false
        thread.thinkingEnabled = false
        engine._installLoadedMetadataForTesting(DiscoveredModel(name: "P17 scripted model", inspection: .init(
            canonicalURL: URL(fileURLWithPath: "/tmp/p17-scripted"), format: .mlxSafetensors,
            architecture: "qwen3", kind: .llm,
            capabilities: .init(contextWindow: nil, visionInput: .declared, toolCalling: .declared),
            weightLayout: .single("model.safetensors"), sizeBytes: 1, incompatibilities: [], preOpensThinking: false,
            directEntryCount: 1, isModelPackage: true)), tokensPerSecond: 10, simulatesLoadedContainer: true)
        let sourceText = failedCompiler ? "this is not Swift" : "print(\"P14 small build OK\")"
        let command = "mkdir -p p14-small && cd p14-small && git init -q && printf '%s\\n' '\(sourceText)' > hello.swift && swiftc hello.swift -o hello_bin && ./hello_bin && git config --local user.name 'P14 QA' && git config --local user.email p14@localhost && git -c core.hooksPath=/dev/null -c commit.gpgsign=false add hello.swift && git -c core.hooksPath=/dev/null -c commit.gpgsign=false commit -qm 'P14 small hello' && git log -1 --format=%s" + (maskFailure ? "; true" : "")
        let data = try JSONSerialization.data(withJSONObject: ["name": "terminal", "arguments": ["command": command]])
        let call = "<llmini_tool_call>" + String(decoding: data, as: UTF8.self) + "</llmini_tool_call>"
        // After a passing build, the agent adds documentation, an ignore rule and an app bundle.
        let docsCommand = "cd p14-small && printf '# Hello\\n' > README.md && printf 'hello_bin\\n' > .gitignore && mkdir -p Hello.app/Contents/MacOS && cp hello_bin Hello.app/Contents/MacOS/Hello && printf '<plist/>' > Hello.app/Contents/Info.plist"
        let docsData = try JSONSerialization.data(withJSONObject: ["name": "terminal", "arguments": ["command": docsCommand]])
        let docsCall = "<llmini_tool_call>" + String(decoding: docsData, as: UTF8.self) + "</llmini_tool_call>"
        let passes = P17PassCounter()
        let source = fixture.root.appendingPathComponent("p14-small/hello.swift")
        engine._installGGUFTestingRuntime { _, _, _, _ in
            let pass = passes.next()
            if pass == 1, changeAfterBuild {
                try Data("print(\"changed after build\")\n".utf8).write(to: source)
            }
            return AsyncThrowingStream { continuation in
                continuation.yield(.chunk(pass == 0 ? call : changeDocsAfterBuild && pass == 1 ? docsCall : "Created, compiled and ran hello_bin; committed hello.swift."))
                continuation.yield(.info(.init(promptTokenCount: 64, generationTokenCount: 8, tokensPerSecond: 10)))
                continuation.finish()
            }
        }
        let prompt = "Work only inside a new subdirectory p14-small of this scratch project. Create it, initialize a git repository there, write hello.swift containing print(\"P14 small build OK\"), compile it with swiftc to hello_bin, and run hello_bin. Configure git user.name P14 QA and user.email p14@localhost locally in that new repository, then commit only hello.swift with message \"P14 small hello\". Show the actual build/run output and git commit result. Do not change existing project files and do not use MCP or subagents."
        XCTAssertTrue(fixture.controller.send(prompt: prompt, images: [], videos: [], docs: [], thread: thread, runtime: fixture.runtime))
        for _ in 0..<6_000 where fixture.controller.isActive(thread: thread) { try await Task.sleep(for: .milliseconds(10)) }
        let stillActive = fixture.controller.isActive(thread: thread)
        await fixture.controller.stopAndWait(using: fixture.runtime)
        XCTAssertFalse(stillActive)
        XCTAssertEqual(passes.count, changeDocsAfterBuild ? 3 : 2, "Finish diagnostics never request another model pass")
        XCTAssertNil(fixture.controller.pendingApproval)
        let record = try XCTUnwrap(thread.runRecords.first { $0.kind == "agent" })
        let state = try XCTUnwrap(record.runtimeState)
        XCTAssertEqual(state.stopReason, .success)
        XCTAssertEqual(state.unconfirmedAtFinishStorage ?? [], failedCompiler || changeAfterBuild ? ["build"] : [])
        XCTAssertEqual(record.status, failedCompiler || changeAfterBuild ? .incomplete : .completed)
        XCTAssertTrue(state.completionRequirements.isEmpty)
        XCTAssertTrue(state.requiredArtifactPaths.isEmpty)
        let evidence = AgentRuntime.AgentCompletionGate.finishEvidenceState(state)
        XCTAssertEqual(evidence.verifiedRequiredArtifactPaths, ["p14-small/hello.swift"])
        let summary = AgentRunSummary(record: record, checkpoints: thread.fileCheckpoints, messages: thread.messages)
        XCTAssertEqual(summary.files.map(\.path), changeDocsAfterBuild
            ? ["p14-small/.gitignore", "p14-small/Hello.app/Contents/Info.plist", "p14-small/README.md", "p14-small/hello.swift"]
            : ["p14-small/hello.swift"])
        XCTAssertEqual(summary.commands.count, changeDocsAfterBuild ? 2 : 1)
        XCTAssertEqual(summary.commands.first?.failed, failedCompiler && !maskFailure)
        if !failedCompiler {
            XCTAssertTrue(thread.messages.contains { $0.isTool && $0.content.contains("P14 small build OK") })
            XCTAssertTrue(thread.messages.contains { $0.isTool && $0.content.contains("P14 small hello") })
            XCTAssertTrue(FileManager.default.fileExists(atPath: fixture.root.appendingPathComponent("p14-small/.git").path))
        }
        let reopened = ModelContext(fixture.container)
        let saved = try XCTUnwrap(reopened.fetch(FetchDescriptor<AgentRunRecord>()).first { $0.id == record.id })
        XCTAssertEqual(saved.status, record.status)
        XCTAssertEqual(saved.runtimeState?.unconfirmedAtFinishStorage, state.unconfirmedAtFinishStorage)
        await engine.unload()
    }

    @MainActor
    func testAbsoluteFileWritePersistsRelativeCheckpointAndCardPath() async throws {
        let fixture = try makeFixture(named: "Absolute Change Card")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let record = AgentRunRecord(kind: "agent", goal: "Create hello.swift", status: .completed)
        fixture.context.insert(record)
        record.thread = fixture.thread
        fixture.thread.runRecords.append(record)
        try fixture.context.save()
        let handle = try fixture.runtime.startRun(operation: { supervisorID in
            let toolbox = AgentToolbox(root: fixture.root, requestApproval: { _, _ in true },
                onEvent: fixture.controller.makeToolEventSink(runID: supervisorID,
                    thread: fixture.thread, runtime: fixture.runtime, taskIdentifier: record.id),
                onFileCheckpoint: fixture.controller.makeFileCheckpointSink(runID: supervisorID,
                    thread: fixture.thread, taskIdentifier: record.id))
            let router = try AgentToolRouter(agent: toolbox).makeUnifiedRuntime()
            let outcome = await router.execute(.init(name: "write_file", arguments: [
                "path": .string(fixture.root.appendingPathComponent("hello.swift").path),
                "content": .string("print(\"hello\")\n")]),
                context: .init(taskID: record.id, workspaceRoot: fixture.root))
            XCTAssertTrue(outcome.succeeded)
        })
        let outcome = try await fixture.runtime.wait(for: handle)
        XCTAssertEqual(outcome, .completed)
        XCTAssertEqual(fixture.thread.fileCheckpoints.map(\.relativePath), ["hello.swift"])
        XCTAssertEqual(fixture.thread.messages.filter { $0.toolName == "write_file" }.compactMap(\.toolRelativePath), ["hello.swift"])
    }

    @MainActor
    func testProductionSinksBindReadsWritesAndTerminalChangesToDurableRun() async throws {
        let fixture = try makeFixture(named: "ChangeCard")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        try Data("one\n".utf8).write(to: fixture.root.appendingPathComponent("A.swift"))
        try Data("gone\n".utf8).write(to: fixture.root.appendingPathComponent("Old.txt"))
        let record = AgentRunRecord(kind: "agent", goal: "Change files", status: .completed)
        fixture.context.insert(record)
        record.thread = fixture.thread
        fixture.thread.runRecords.append(record)
        try fixture.context.save()
        let runner = try XCTUnwrap(TerminalRunner.bundledIfAvailable())
        let handle = try fixture.runtime.startRun(operation: { supervisorID in
            XCTAssertNotEqual(supervisorID.uuid, record.id)
            let sink = fixture.controller.makeToolEventSink(runID: supervisorID,
                thread: fixture.thread, runtime: fixture.runtime, taskIdentifier: record.id)
            let agent = AgentToolbox(root: fixture.root, requestApproval: { _, _ in true },
                onEvent: sink,
                onFileCheckpoint: fixture.controller.makeFileCheckpointSink(runID: supervisorID,
                    thread: fixture.thread, taskIdentifier: record.id))
            let terminal = TerminalToolbox(policy: WorkspacePathPolicy(rootURL: fixture.root), runner: runner,
                requestApproval: { _, _ in true }, onEvent: sink,
                onWorkspaceChanges: fixture.controller.makeWorkspaceChangesSink(thread: fixture.thread, taskIdentifier: record.id))
            let router = try AgentToolRouter(agent: agent, terminal: terminal).makeUnifiedRuntime()
            let context = AgentRuntime.ToolExecutionContext(taskID: record.id, workspaceRoot: fixture.root)
            let write = await router.execute(.init(name: "write_file", arguments: [
                "path": .string("A.swift"), "content": .string("two\n")]), context: context)
            XCTAssertTrue(write.succeeded)
            let read = await router.execute(.init(name: "read_file", arguments: ["path": .string("A.swift")]), context: context)
            XCTAssertTrue(read.succeeded)
            let command = await router.execute(.init(name: "terminal", arguments: [
                "command": .string("printf 'three\\n' > A.swift; rm Old.txt; printf 'new\\n' > New.txt; exit 1")]), context: context)
            XCTAssertFalse(command.succeeded)
            let unchanged = await router.execute(.init(name: "terminal", arguments: ["command": .string("cat A.swift")]), context: context)
            XCTAssertTrue(unchanged.succeeded)
        })
        let outcome = try await fixture.runtime.wait(for: handle)
        XCTAssertEqual(outcome, .completed)
        let summary = AgentRunSummary(record: record, checkpoints: fixture.thread.fileCheckpoints,
            messages: fixture.thread.messages)
        XCTAssertEqual(summary.files.map(\.path), ["A.swift", "New.txt", "Old.txt"])
        XCTAssertEqual(summary.added, 2)
        XCTAssertEqual(summary.removed, 2)
        XCTAssertEqual(summary.reads, 1)
        XCTAssertEqual(summary.commands.count, 2)
        XCTAssertTrue(summary.commands[0].failed)
        XCTAssertFalse(summary.terminalChangesUntracked)
        XCTAssertTrue(fixture.thread.messages.filter(\.isTool).allSatisfy {
            $0.toolRunIdentifier == record.id.uuidString.lowercased() && $0.toolCallIdentifier != nil
        })
    }

    @MainActor
    func testLegacySupervisorRowsRecoverThroughSavedTaskIdentity() {
        let record = AgentRunRecord(kind: "agent", goal: "Legacy run", status: .completed)
        let supervisor = UUID()
        let mutation = StoredMessage(role: "tool", content: "OK")
        mutation.toolName = "write_file"
        mutation.toolRunIdentifier = supervisor.uuidString.lowercased()
        mutation.toolTaskIdentifier = record.id.uuidString.lowercased()
        let command = StoredMessage(role: "tool", content: "[exit status 0]\nDone")
        command.toolName = "terminal"
        command.toolRunIdentifier = mutation.toolRunIdentifier
        command.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        let checkpoint = FileCheckpointRecord(runIdentifier: supervisor, relativePath: "A.txt", changeKind: .created,
            resultingSHA256: sha256(Data("new".utf8)), resultingContents: Data("new".utf8))
        let summary = AgentRunSummary(record: record, checkpoints: [checkpoint], messages: [mutation, command, command])
        XCTAssertEqual(summary.files.map(\.path), ["A.txt"])
        XCTAssertEqual(summary.commands.count, 1)
    }

    @MainActor
    func testTerminalRevertAndCreateThenDeleteLeaveNoNetChanges() async throws {
        let fixture = try makeFixture(named: "ChangeCardNet")
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let record = AgentRunRecord(kind: "agent", goal: "Change and restore", status: .completed)
        fixture.context.insert(record)
        record.thread = fixture.thread
        try fixture.context.save()
        let sink = fixture.controller.makeWorkspaceChangesSink(thread: fixture.thread, taskIdentifier: record.id)
        let old = Data("old\n".utf8), new = Data("new\n".utf8)
        try await sink([.init(path: "A.txt", previous: old, resulting: new), .init(path: "B.txt", previous: nil, resulting: new)])
        try await sink([.init(path: "A.txt", previous: new, resulting: old), .init(path: "B.txt", previous: new, resulting: nil)])
        XCTAssertTrue(AgentRunSummary(record: record, checkpoints: fixture.thread.fileCheckpoints, messages: []).files.isEmpty)
    }

    func testSnapshotsSkipBinaryBuildDirectoriesAndNeverFollowLinks() throws {
        let root = try temporaryDirectory(named: "BoundedChanges")
        let outside = try temporaryDirectory(named: "OutsideChanges")
        defer { for url in [root, outside] { try? FileManager.default.removeItem(at: url) } }
        let policy = WorkspacePathPolicy(rootURL: root)
        let package = root.appendingPathComponent("calculator")
        try FileManager.default.createDirectory(at: package, withIntermediateDirectories: false)
        let ignore = package.appendingPathComponent(".gitignore")
        try Data("/dist/\n/custom-output/\nkeep/\n!keep/\n".utf8).write(to: ignore)
        let before = WorkspaceChangeSnapshot.capture(policy: policy)
        for directory in ["dist", "custom-output", "keep"] {
            let folder = package.appendingPathComponent(directory)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
            try Data("text\n".utf8).write(to: folder.appendingPathComponent("file.txt"))
        }
        try Data("source\n".utf8).write(to: root.appendingPathComponent("Source.swift"))
        try Data([0, 1, 2]).write(to: root.appendingPathComponent("image.bin"))
        try FileManager.default.createDirectory(at: root.appendingPathComponent(".build"), withIntermediateDirectories: false)
        try Data("artifact".utf8).write(to: root.appendingPathComponent(".build/product"))
        try Data("private".utf8).write(to: outside.appendingPathComponent("Secret.txt"))
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("escape"), withDestinationURL: outside)
        let after = WorkspaceChangeSnapshot.capture(policy: policy)
        XCTAssertEqual(after.changes(since: before).map(\.path), ["Source.swift", "calculator/keep/file.txt"])
        XCTAssertFalse(after.files.keys.contains { $0.contains("Secret") || $0.contains("product") || $0.contains("image")
            || $0.contains("/dist/") || $0.contains("/custom-output/") })
        try Data("/dist/\n/custom-output/\nkeep/\n".utf8).write(to: ignore)
        let newlyIgnored = WorkspaceChangeSnapshot.capture(policy: policy)
        XCTAssertEqual(newlyIgnored.changes(since: after).map(\.path), ["calculator/.gitignore"],
            "Ignoring an existing directory must not invent file deletions")
    }

    func testSnapshotLimitsCannotInventDeletedOrCreatedFiles() throws {
        let root = try temporaryDirectory(named: "ChangeLimits")
        defer { try? FileManager.default.removeItem(at: root) }
        let policy = WorkspacePathPolicy(rootURL: root)
        try Data("old".utf8).write(to: root.appendingPathComponent("A.txt"))
        let before = WorkspaceChangeSnapshot.capture(policy: policy)
        try Data(repeating: 65, count: 40).write(to: root.appendingPathComponent("A.txt"))
        try Data("new".utf8).write(to: root.appendingPathComponent("B.txt"))
        let limited = WorkspaceChangeSnapshot.capture(policy: policy, maximumFileBytes: 10, maximumContentBytes: 10)
        XCTAssertFalse(limited.isComplete)
        XCTAssertEqual(limited.changes(since: before).map(\.path), ["B.txt"])
        let truncated = WorkspaceChangeSnapshot.capture(policy: policy, maximumEntries: 0)
        XCTAssertFalse(truncated.enumerationComplete)
        XCTAssertTrue(truncated.changes(since: before).isEmpty)
        XCTAssertTrue(before.changes(since: truncated).isEmpty)
    }

    @MainActor
    func testSummaryCountsCompleteSavedContentsBeyondPreviewLimits() {
        let record = AgentRunRecord(kind: "agent", goal: "Large file", status: .completed)
        let old = Data((0..<1_000).map { "let value\($0) = \($0)" }.joined(separator: "\n").utf8)
        let new = old + Data("\nlet extra = 1\n".utf8)
        let checkpoint = FileCheckpointRecord(runIdentifier: record.id, relativePath: "Large.swift", changeKind: .modified,
            previousSHA256: sha256(old), resultingSHA256: sha256(new), previousContents: old, resultingContents: new)
        let summary = AgentRunSummary(record: record, checkpoints: [checkpoint], messages: [])
        XCTAssertTrue(summary.countsAvailable)
        XCTAssertEqual(summary.added, 1)
        XCTAssertEqual(summary.removed, 0)
        XCTAssertEqual(summary.files.first?.diff, WorkspaceUnifiedDiff.inputLimitMessage)
    }

    @MainActor
    func testSummaryExcludesDeclinedAndUnstartedCommandsAndReportsIncompleteSnapshot() async throws {
        let record = AgentRunRecord(kind: "agent", goal: "Commands", status: .completed)
        let rows = (0..<3).map { _ in
            let row = StoredMessage(role: "tool", content: "result")
            row.toolName = "terminal"
            row.toolRunIdentifier = record.id.uuidString.lowercased()
            row.toolCallIdentifier = UUID().uuidString.lowercased()
            row.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.failed.rawValue
            return row
        }
        rows[0].toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.declined.rawValue
        rows[1].toolProcessMayHaveStarted = false
        rows[2].toolProcessMayHaveStarted = true
        rows[2].toolWorkspaceChangesIncomplete = true
        let summary = AgentRunSummary(record: record, checkpoints: [], messages: rows)
        XCTAssertEqual(summary.commands.count, 1)
        XCTAssertTrue(summary.terminalChangesUntracked)
        var started: Bool?
        let root = try temporaryDirectory(named: "UnstartedCommand")
        defer { try? FileManager.default.removeItem(at: root) }
        let toolbox = TerminalToolbox(policy: WorkspacePathPolicy(rootURL: root),
            runner: TerminalRunner(helperURL: root.appendingPathComponent("unused-helper")),
            requestApproval: { _, _ in XCTFail("Invalid command must not request approval"); return false },
            onEvent: { _, _, _, _ in started = ToolMutationPresentationContext.commandObservation?.started })
        let outcome = try await ToolMutationPresentationContext.withCall(identifier: UUID(), toolName: "terminal") {
            try await toolbox.typedDispatch(arguments: ["command": .string(" ")])
        }
        XCTAssertEqual(outcome.kind, .failed)
        XCTAssertEqual(started, false)
    }
}
