import XCTest
import SwiftUI
import AppKit
@testable import LLMini

final class ModelEvaluationsTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    private var root: URL!
    override func setUpWithError() throws {
        root = Self.project.appendingPathComponent(".local/fixtures/evaluations219-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }
    override func tearDownWithError() throws { try FileManager.default.removeItem(at: root) }
    static var project: URL { URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent() }

    static func envelope(_ id: String = "one") -> [String: Any] {
        ["schemaVersion": 1, "runID": id, "model": "Fixture model", "packageFingerprint": String(repeating: "a", count: 64),
         "sourceRevision": String(repeating: "c", count: 40), "sourceFingerprint": String(repeating: "b", count: 64),
         "task": "counter", "passed": true, "durationSeconds": 4, "toolCalls": 3, "failedToolCalls": 0,
         "failureReason": NSNull(), "evidence": ["report.json"]]
    }
    @discardableResult private func write(_ record: [String: Any], name: String = "one") throws -> URL {
        let url = root.appendingPathComponent(name + "-evaluation.json")
        try JSONSerialization.data(withJSONObject: record, options: [.sortedKeys]).write(to: url)
        return url
    }
    private func rejects(_ record: [String: Any]) throws {
        try write(record)
        XCTAssertThrowsError(try ModelEvaluations.read(directory: root))
    }

    func testEmptyFolderHasNoRowsAndIgnoresUnrelatedJSON() throws {
        try Data("not an evaluation".utf8).write(to: root.appendingPathComponent("report.json"))
        XCTAssertTrue(try ModelEvaluations.read(directory: root).isEmpty)
    }
    func testAggregatesMatchExistingPythonOracleAndNeverMixIdentities() throws {
        for index in 0..<7 {
            var record = Self.envelope("run-\(index)")
            switch index {
            case 1: record["passed"] = false; record["failureReason"] = "wrong measured value"; record["durationSeconds"] = 8; record["failedToolCalls"] = 2
            case 2: record["packageFingerprint"] = String(repeating: "d", count: 64)
            case 3: record["sourceFingerprint"] = String(repeating: "d", count: 64)
            case 4: record["sourceRevision"] = "another-revision"
            case 5: record["task"] = "cli"
            case 6: record["model"] = "Other model"
            default: break
            }
            try write(record, name: String(index))
        }
        let rows = try ModelEvaluations.read(directory: root)
        XCTAssertEqual(rows.count, 6)
        let pair = try XCTUnwrap(rows.first { $0.records.count == 2 })
        XCTAssertEqual(pair.passed, 1); XCTAssertEqual(pair.meanSeconds, 6)
        XCTAssertEqual(pair.toolCalls, 6); XCTAssertEqual(pair.failedToolCalls, 2)
        XCTAssertEqual(pair.records.last?.failureReason, "wrong measured value")
        let process = Process(), pipe = Pipe()
        TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.arguments = [Self.project.appendingPathComponent("scripts/evaluation-table.py").path, root.path, "--json"]
        process.standardOutput = pipe
        try process.run(); let output = pipe.fileHandleForReading.readDataToEndOfFile(); process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 0)
        let oracle = try XCTUnwrap(JSONSerialization.jsonObject(with: output) as? [[String: Any]])
        XCTAssertEqual(oracle.count, rows.count)
        for (expected, actual) in zip(oracle, rows) {
            XCTAssertEqual(expected["model"] as? String, actual.id.model)
            XCTAssertEqual(expected["task"] as? String, actual.id.task)
            XCTAssertEqual(expected["packageFingerprint"] as? String, actual.id.packageFingerprint)
            XCTAssertEqual(expected["sourceRevision"] as? String, actual.id.sourceRevision)
            XCTAssertEqual(expected["sourceFingerprint"] as? String, actual.id.sourceFingerprint)
            XCTAssertEqual(expected["runs"] as? Int, actual.records.count)
            XCTAssertEqual(expected["passed"] as? Int, actual.passed)
            XCTAssertEqual(expected["meanSeconds"] as? Double, actual.meanSeconds)
            XCTAssertEqual(expected["toolCalls"] as? Int, actual.toolCalls)
            XCTAssertEqual(expected["failedToolCalls"] as? Int, actual.failedToolCalls)
        }
    }
    func testDuplicateRunRejectsWholeFolderEvenAcrossGroups() throws {
        try write(Self.envelope())
        var duplicate = Self.envelope(); duplicate["model"] = "different"
        try write(duplicate, name: "two")
        XCTAssertThrowsError(try ModelEvaluations.read(directory: root)) {
            XCTAssertEqual(($0 as? ModelEvaluations.ReadError)?.kind, .duplicateRun)
        }
    }
    func testPreparationFailureCanHaveNoPackageButSuccessCannot() throws {
        var record = Self.envelope(); record["packageFingerprint"] = NSNull()
        try rejects(record)
        record["passed"] = false; record["failureReason"] = "Package could not be loaded"
        try write(record)
        let row = try XCTUnwrap(ModelEvaluations.read(directory: root).first)
        XCTAssertNil(row.id.packageFingerprint); XCTAssertEqual(row.passed, 0)
    }
    func testRejectsInvalidFingerprintsAndMissingFailureReason() throws {
        for key in ["packageFingerprint", "sourceFingerprint"] {
            for value in ["", String(repeating: "A", count: 64), String(repeating: "a", count: 63)] {
                var record = Self.envelope(); record[key] = value; try rejects(record)
            }
        }
        var record = Self.envelope(); record["passed"] = false; try rejects(record)
    }
    func testRejectsWrongTypesNegativeAndInconsistentMetrics() throws {
        for (key, values) in ["schemaVersion": [true, 2], "passed": [1, "true"],
                              "durationSeconds": [true, -1, "NaN"], "toolCalls": [true, -1, 1.5],
                              "failedToolCalls": [-1, 4], "runID": ["", 12], "evidence": [[12]]] as [String: [Any]] {
            for value in values { var record = Self.envelope(); record[key] = value; try rejects(record) }
        }
    }
    func testRejectsFloatingPointToolCountsEvenWhenIntegral() throws {
        let data = try JSONSerialization.data(withJSONObject: Self.envelope(), options: [.sortedKeys])
        let json = String(decoding: data, as: UTF8.self)
        for number in ["3.0", "3e0"] {
            let changed = json.replacingOccurrences(of: "\"toolCalls\":3", with: "\"toolCalls\":" + number)
            XCTAssertNotEqual(changed, json)
            XCTAssertThrowsError(try ModelEvaluations.decode(Data(changed.utf8), file: root.appendingPathComponent("one-evaluation.json")))
        }
    }
    func testMalformedRecordDoesNotReturnValidSubset() throws {
        try write(Self.envelope())
        try Data("{broken".utf8).write(to: root.appendingPathComponent("two-evaluation.json"))
        XCTAssertThrowsError(try ModelEvaluations.read(directory: root))
    }
    func testReadsNestedRecordsWithoutAlteringFiles() throws {
        let nested = root.appendingPathComponent("nested")
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: true)
        let data = try JSONSerialization.data(withJSONObject: Self.envelope())
        let file = nested.appendingPathComponent("one-evaluation.json"); try data.write(to: file)
        XCTAssertEqual(try ModelEvaluations.read(directory: root).count, 1)
        XCTAssertEqual(try Data(contentsOf: file), data)
    }
    func testBoundedReadRejectsOversizedFoldersAndRecords() throws {
        try write(Self.envelope())
        for limits in [ModelEvaluations.Limits(entries: 0), .init(records: 0), .init(recordBytes: 10), .init(totalBytes: 10)] {
            XCTAssertThrowsError(try ModelEvaluations.read(directory: root, limits: limits)) {
                XCTAssertEqual(($0 as? ModelEvaluations.ReadError)?.kind, .limit)
            }
        }
    }
    func testToolSumOverflowIsRejected() throws {
        var record = Self.envelope(); record["toolCalls"] = Int.max
        try write(record); try write(Self.envelope("two"), name: "two")
        XCTAssertThrowsError(try ModelEvaluations.read(directory: root))
    }
    func testEvidenceNavigationIsRelativeExistingAndContained() throws {
        let file = try write(Self.envelope())
        let record = try ModelEvaluations.decode(Data(contentsOf: file), file: file)
        let evidence = root.appendingPathComponent("report.json"); try Data("{}".utf8).write(to: evidence)
        XCTAssertEqual(ModelEvaluations.evidenceURL("report.json", record: record, directory: root), evidence)
        for path in ["missing.json", "../report.json", evidence.path, "https://example.com", "./report.json"] {
            XCTAssertNil(ModelEvaluations.evidenceURL(path, record: record, directory: root))
        }
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("escape.json"), withDestinationURL: Self.project.appendingPathComponent("project.yml"))
        XCTAssertNil(ModelEvaluations.evidenceURL("escape.json", record: record, directory: root))
    }
    func testSymlinkEvaluationIsRejected() throws {
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent("escape-evaluation.json"), withDestinationURL: Self.project.appendingPathComponent("project.yml"))
        XCTAssertThrowsError(try ModelEvaluations.read(directory: root))
    }
}

@MainActor
final class Build219EvaluationsNativeTests: XCTestCase {
    func testSavedEvaluationsAndEmptyAndInvalidRendering() async throws {
        guard ProcessInfo.processInfo.environment["LLMINI_BUILD219_NATIVE_UI"] == "1" else { throw XCTSkip("Opt in to isolated evaluations rendering") }
        let root = ModelEvaluationsTests.project.appendingPathComponent(".local/fixtures/evaluations219-ui-\(UUID().uuidString)")
        let output = ModelEvaluationsTests.project.appendingPathComponent(".local/verification/2026-09-20/build219/native-evaluations")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        for (name, dark, state) in [("data-dark", true, 1), ("data-light", false, 1), ("empty-light", false, 0), ("invalid-dark", true, 2)] {
            let folder = root.appendingPathComponent(name)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            if state > 0 {
                var record = ModelEvaluationsTests.envelope()
                record["passed"] = false; record["failureReason"] = "Expected counter 42; observed 41."
                try JSONSerialization.data(withJSONObject: record).write(to: folder.appendingPathComponent("one-evaluation.json"))
                try Data("{}".utf8).write(to: folder.appendingPathComponent("report.json"))
                if state == 2 { try Data("invalid".utf8).write(to: folder.appendingPathComponent("bad-evaluation.json")) }
            }
            let host = NSHostingView(rootView: ModelEvaluationsView(directory: folder)
                .environment(\.locale, Locale(identifier: "ru"))
                .environment(\.colorScheme, dark ? .dark : .light)
                .frame(width: name == "data-light" ? 700 : 900, height: 700))
            let window = NSWindow(contentRect: .init(x: 0, y: 0, width: name == "data-light" ? 700 : 900, height: 700),
                styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false; window.contentView = host
            window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua); window.orderFront(nil)
            defer { window.orderOut(nil); window.close() }
            try await Task.sleep(for: .milliseconds(600))
            host.layoutSubtreeIfNeeded()
            let rendered = host.superview ?? host
            let bitmap = try XCTUnwrap(rendered.bitmapImageRepForCachingDisplay(in: rendered.bounds))
            rendered.cacheDisplay(in: rendered.bounds, to: bitmap)
            let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            XCTAssertGreaterThan(data.count, 1024)
            try data.write(to: output.appendingPathComponent(name + ".png"))
        }
    }
}
