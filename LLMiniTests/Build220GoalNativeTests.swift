import AppKit
import SwiftUI
import XCTest
@testable import LLMini

@MainActor
final class Build220GoalNativeTests: XCTestCase {
    func testGoalFileRequirementsRenderingPreservesLiteralText() async throws {
        guard ProcessInfo.processInfo.environment["LLMINI_BUILD220_NATIVE_UI"] == "1" else {
            throw XCTSkip("Opt in to isolated Goal requirements rendering")
        }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let output = root.appendingPathComponent(".local/verification/2026-09-20/build220/native-goal-contract")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let expected = "  func greeting() -> String {\n      \"Привет, мир!\"\n  }\n"
        for (name, dark, empty) in [
            ("criteria-dark", true, false),
            ("criteria-light", false, false),
            ("empty-dark", true, true),
            ("empty-light", false, true),
        ] {
            var draft = AgentTaskContractDraft(prompt: "")
            if !empty {
                draft.fileContents = [.init(path: "Sources/Greeting.swift", expectedText: expected)]
            }
            let view = TaskContractReviewView(draft: draft) { _ in }
                .environment(\.locale, Locale(identifier: "ru"))
                .environment(\.colorScheme, dark ? .dark : .light)
            let host = NSHostingView(rootView: view)
            let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 560, height: 610),
                styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.contentView = host
            window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            window.orderFront(nil)
            defer { window.orderOut(nil); window.close() }
            try await Task.sleep(for: .milliseconds(300))
            host.layoutSubtreeIfNeeded()
            if !empty {
                let textViews = descendants(of: host).compactMap { $0 as? NSTextView }
                XCTAssertTrue(textViews.contains { $0.string == expected },
                    "The native multiline editor must keep the expected literal, including indentation and its final newline")
            }
            let rendered = host.superview ?? host
            let bitmap = try XCTUnwrap(rendered.bitmapImageRepForCachingDisplay(in: rendered.bounds))
            rendered.cacheDisplay(in: rendered.bounds, to: bitmap)
            let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            XCTAssertGreaterThan(data.count, 1024)
            try data.write(to: output.appendingPathComponent(name + ".png"))
        }
    }

    func testGoalControlsAndDistinctOutcomesRendering() async throws {
        guard ProcessInfo.processInfo.environment["LLMINI_BUILD220_NATIVE_UI"] == "1" else {
            throw XCTSkip("Opt in to isolated Goal controls and outcomes rendering")
        }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let output = root.appendingPathComponent(".local/verification/2026-09-20/build220/native-goal-progress")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        var draft = AgentTaskContractDraft(prompt: "")
        draft.goalEnabled = true
        draft.fileContents = [.init(path: "Sources/Greeting.swift", expectedText: "return \"Привет\"\n")]
        let frozen = try draft.validated()
        XCTAssertEqual(frozen.requiredFileContents?.first?.expectedText, draft.fileContents.first?.expectedText)

        let now = Date()
        let policy = try AgentGoalPolicy(maximumDurationSeconds: 1_800,
            maximumSteps: 4, maximumAttempts: 8, maximumRepeatedState: 2)
        var running = try AgentGoalProgress(policy: policy, startedAt: now.addingTimeInterval(-60))
        XCTAssertTrue(running.reserveAttempt(at: now))
        var outcomes: [AgentGoalProgress] = []
        for kind in AgentGoalOutcome.Kind.allCases {
            var progress = running
            switch kind {
            case .achieved:
                XCTAssertTrue(progress.reserveStep(at: now))
                progress.verify(satisfied: true, signature: "matching-file", summary: "Sources/Greeting.swift: expected content found.",
                    afterStep: true, at: now)
            case .limitReached:
                for step in 1...policy.maximumSteps {
                    XCTAssertTrue(progress.reserveStep(at: now))
                    progress.verify(satisfied: false, signature: "missing-content-\(step)", summary: "Sources/Greeting.swift: expected content missing.",
                        afterStep: true, at: now)
                }
            case .blocked:
                for _ in 1...policy.maximumRepeatedState {
                    XCTAssertTrue(progress.reserveStep(at: now))
                    progress.verify(satisfied: false, signature: "unchanged-file", summary: "Sources/Greeting.swift: expected content missing after repeated checks.",
                        afterStep: true, at: now)
                }
            case .error:
                progress.fail(reason: "The workspace is no longer available.", at: now)
            }
            XCTAssertEqual(progress.outcome?.kind, kind)
            outcomes.append(progress)
        }
        for dark in [true, false] {
            let scheme = dark ? "dark" : "light"
            try await capture(TaskContractReviewView(draft: draft) { _ in },
                width: 560, height: 610, dark: dark,
                to: output.appendingPathComponent("goal-controls-\(scheme).png"))
            try await capture(AgentGoalProgressView(progress: running).padding(20),
                width: 520, height: 260, dark: dark,
                to: output.appendingPathComponent("goal-running-\(scheme).png"))
            for progress in outcomes {
                let name = try XCTUnwrap(progress.outcome?.kind.rawValue)
                try await capture(AgentGoalProgressView(progress: progress).padding(20),
                    width: 520, height: 280, dark: dark,
                    to: output.appendingPathComponent("goal-\(name)-\(scheme).png"))
            }
        }
    }

    private func capture<Content: View>(
        _ content: Content, width: CGFloat, height: CGFloat, dark: Bool, to url: URL
    ) async throws {
        let view = content
            .frame(width: width, height: height)
            .background(Color(nsColor: .windowBackgroundColor))
            .environment(\.locale, Locale(identifier: "ru"))
            .environment(\.colorScheme, dark ? .dark : .light)
        let host = NSHostingView(rootView: view)
        let window = NSWindow(contentRect: .init(x: 0, y: 0, width: width, height: height),
            styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        window.orderFront(nil)
        defer { window.orderOut(nil); window.close() }
        try await Task.sleep(for: .milliseconds(300))
        host.layoutSubtreeIfNeeded()
        let rendered = host.superview ?? host
        let bitmap = try XCTUnwrap(rendered.bitmapImageRepForCachingDisplay(in: rendered.bounds))
        rendered.cacheDisplay(in: rendered.bounds, to: bitmap)
        let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        XCTAssertGreaterThan(data.count, 1024)
        try data.write(to: url)
    }

    private func descendants(of view: NSView) -> [NSView] {
        view.subviews.flatMap { [$0] + descendants(of: $0) }
    }
}
