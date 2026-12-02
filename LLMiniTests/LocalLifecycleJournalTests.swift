import AppKit
import SwiftUI
import XCTest
@testable import LLMini

final class LocalLifecycleJournalTests: XCTestCase {
    private func fixture() -> URL { TestFixtureDirectory.root.appendingPathComponent("Journal-\(UUID())") }

    private func entries(_ journal: LocalLifecycleJournal) throws -> [LocalLifecycleJournal.Entry] {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try Data(contentsOf: journal.fileURL).split(separator: 10).map {
            try decoder.decode(LocalLifecycleJournal.Entry.self, from: Data($0))
        }
    }

    func testDefaultOffCreatesNothingAndDisabledTestHostCannotOptIn() async {
        let root = fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let journal = LocalLifecycleJournal(directory: root)
        journal.record(.appLaunched)
        await journal.flush()
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.path))
        let unavailable = LocalLifecycleJournal(directory: root, available: false)
        unavailable.setEnabled(true)
        unavailable.record(.modelLoadStarted)
        await unavailable.flush()
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.path))
    }

    func testEnabledJournalHasOnlyTypedContentFreeFieldsAndPrivatePermissions() async throws {
        let root = fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let journal = LocalLifecycleJournal(directory: root)
        journal.setEnabled(true)
        for event: LocalLifecycleJournal.Event in [.appLaunched, .modelLoadStarted, .modelLoadSucceeded,
            .modelLoadFailed, .permissionDenied, .shutdownRequested, .shutdownDeferred, .shutdownCompleted] {
            journal.record(event)
        }
        await journal.flush()
        XCTAssertFalse(journal.hasWriteFailure)
        XCTAssertEqual(try entries(journal).count, 9)
        for line in try Data(contentsOf: journal.fileURL).split(separator: 10) {
            let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line)) as? [String: Any])
            XCTAssertEqual(Set(object.keys), ["event", "timestamp", "version"])
        }
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: journal.fileURL.path)[.posixPermissions] as? Int, 0o600)
        XCTAssertEqual(try FileManager.default.attributesOfItem(atPath: root.path)[.posixPermissions] as? Int, 0o700)
    }

    func testErasureDiagnosticRequiresOptInAndContainsOnlyStepsAndNumbers() async throws {
        let root = fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let detail = ChatStoreErasure.Detail(step: .vacuum, open: 0, trustedSchema: 0,
            secureDelete: 0, tempStore: 0,
            before: .init(prepare: 0, step: 100, busy: 0, log: 0, checkpointed: 0),
            vacuum: 5, vacuumExtended: 5, vacuumMessage: 3, code: 5)
        let journal = LocalLifecycleJournal(directory: root)
        journal.recordErasure(detail)
        await journal.flush()
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.path))
        journal.setEnabled(true)
        journal.recordErasure(detail)
        await journal.flush()

        let entry = try XCTUnwrap(try entries(journal).last)
        XCTAssertEqual(entry.event, .chatStoreErasure)
        XCTAssertEqual(entry.erasure, detail)
        let line = try XCTUnwrap(try Data(contentsOf: journal.fileURL).split(separator: 10).last)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(line)) as? [String: Any])
        XCTAssertEqual(Set(object.keys), ["event", "timestamp", "version", "erasure"])
        let fields = try XCTUnwrap(object["erasure"] as? [String: Any])
        XCTAssertEqual(Set(fields.keys), ["step", "open", "trustedSchema", "secureDelete", "tempStore", "before",
                                          "vacuum", "vacuumExtended", "vacuumMessage", "code"])
        XCTAssertEqual(fields["step"] as? String, "vacuum")
        for (name, value) in fields where name != "step" && name != "before" {
            XCTAssertTrue(value is NSNumber, "Diagnostic field \(name) must be numeric")
        }
        let checkpoint = try XCTUnwrap(fields["before"] as? [String: Any])
        XCTAssertEqual(Set(checkpoint.keys), ["prepare", "step", "busy", "log", "checkpointed"])
        XCTAssertTrue(checkpoint.values.allSatisfy { $0 is NSNumber })
    }

    func testRetentionAndSizeBoundAreEnforcedOnEveryWrite() async throws {
        let root = fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let oldDate = Date(timeIntervalSince1970: 1_700_000_000)
        let old = LocalLifecycleJournal(directory: root, now: { oldDate })
        old.setEnabled(true)
        old.record(.modelLoadFailed)
        await old.flush()
        let current = LocalLifecycleJournal(directory: root, byteLimit: 1024,
            now: { oldDate.addingTimeInterval(8 * 24 * 60 * 60) })
        current.setEnabled(true)
        for _ in 0..<100 { current.record(.permissionDenied) }
        await current.flush()
        XCTAssertFalse(current.hasWriteFailure)
        XCTAssertLessThanOrEqual(try Data(contentsOf: current.fileURL).count, 1024)
        XCTAssertFalse(try entries(current).contains { $0.event == .modelLoadFailed })
        XCTAssertFalse(try entries(current).isEmpty)
    }

    func testDisablingFencesQueuedEventsAndDeletesOnlyOwnedJournal() async throws {
        let root = fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let journal = LocalLifecycleJournal(directory: root)
        journal.setEnabled(true)
        journal.record(.appLaunched)
        await journal.flush()
        let other = root.appendingPathComponent("owner-note.txt")
        try Data("keep".utf8).write(to: other)
        for _ in 0..<100 { journal.record(.permissionDenied) }
        journal.setEnabled(false)
        journal.record(.shutdownRequested)
        await journal.flush()
        XCTAssertFalse(FileManager.default.fileExists(atPath: journal.fileURL.path))
        XCTAssertEqual(try String(contentsOf: other, encoding: .utf8), "keep")
    }

    func testRapidReenableCannotCancelThePendingErase() async throws {
        let root = fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let queue = DispatchQueue(label: "LLMini.test.journal-toggle")
        let journal = LocalLifecycleJournal(directory: root, queue: queue)
        journal.setEnabled(true)
        journal.record(.modelLoadFailed)
        await journal.flush()
        queue.suspend()
        journal.setEnabled(false)
        journal.setEnabled(true)
        journal.record(.modelLoadSucceeded)
        queue.resume()
        await journal.flush()
        XCTAssertFalse(journal.hasWriteFailure)
        XCTAssertEqual(try entries(journal).map(\.event), [.enabled, .modelLoadSucceeded])
    }

    func testSymlinkCannotRedirectJournalWrites() async throws {
        let root = fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let target = root.appendingPathComponent("owner-file")
        try Data("untouched".utf8).write(to: target)
        let journal = LocalLifecycleJournal(directory: root)
        try FileManager.default.createSymbolicLink(at: journal.fileURL, withDestinationURL: target)
        journal.setEnabled(true)
        await journal.flush()
        XCTAssertTrue(journal.hasWriteFailure)
        XCTAssertEqual(try String(contentsOf: target, encoding: .utf8), "untouched")
    }

    func testSlowJournalCannotHoldApplicationQuit() async {
        let root = fixture()
        defer { try? FileManager.default.removeItem(at: root) }
        let queue = DispatchQueue(label: "LLMini.test.suspended-journal")
        queue.suspend()
        let journal = LocalLifecycleJournal(directory: root, queue: queue)
        journal.setEnabled(true)
        let started = ContinuousClock.now
        await journal.flush(timeout: 0.02)
        XCTAssertLessThan(ContextInspectionRecorder.seconds(started.duration(to: .now)), 0.5)
        queue.resume()
        await journal.flush()
    }

    @MainActor
    func testNativeJournalSettingsAreClearInBothAppearances() async throws {
        guard ProcessInfo.processInfo.environment["LLMINI_BUILD221_NATIVE_UI"] == "1" else {
            throw XCTSkip("Opt in to the isolated Build221 native UI fixture")
        }
        let output = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/2026-09-20/build221/native-journal")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        for (name, appearance) in [("light", NSAppearance.Name.aqua), ("dark", .darkAqua)] {
            let view = NSHostingView(rootView: LocalLifecycleJournalSettings(enabled: .constant(false), onChange: { _ in }, showJournal: {})
                .frame(width: 600, height: 180).background(LLMiniUI.surfaceBase))
            let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 600, height: 180),
                                  styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.appearance = NSAppearance(named: appearance)
            window.contentView = view
            window.orderFront(nil)
            defer { window.close() }
            try await Task.sleep(for: .milliseconds(100))
            view.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(view.bitmapImageRepForCachingDisplay(in: view.bounds))
            view.cacheDisplay(in: view.bounds, to: bitmap)
            try XCTUnwrap(bitmap.representation(using: .png, properties: [:])).write(to: output.appendingPathComponent("journal-\(name).png"))
        }
    }
}
