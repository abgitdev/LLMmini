import AppKit
import Foundation
import SwiftUI
import XCTest

@testable import LLMini

/// OPT-IN NATIVE FIXTURE HARNESS — not automated disclosure/AX acceptance.
///
/// Run one selected case serially from a private copy of the built .xctestrun,
/// with its test EnvironmentVariables LLMINI_NATIVE_DISCLOSURE_PROBE = "1"
/// and LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT = the existing repo .local/fixtures.
/// Preserve LLMINI_TEST_HOST isolation. Do not enable this in the shared scheme.
/// Without the flag every case skips BEFORE creating any fixture or window;
/// another present value fails. Use an EXTERNAL process deadline (e.g. 180 s
/// for the original cases, 600 s for the two 480 s ContentView interactive
/// cases): a synchronous layout loop can prevent the bounded wait advancing.
///
/// The operator uses external native CUA on the titled synthetic 1128 x 768
/// content window: expand Greeting.swift, inspect its viewport/Copy footer,
/// expand CodingFixtureTests.swift, inspect both, and collapse them. In the
/// insertion case, press "Insert synthetic failed result" AFTER expanding the
/// first read. The explicit test control exercises timeline insertion without
/// replacing the root view or injecting private disclosure state.
/// Finish with the STANDARD WINDOW CLOSE control. Timeout is a failure.
/// After Close inspect the XCTest log/process, NOT the dead CUA target: asking
/// that target for AX again may relaunch the app without test-host isolation.
///
/// XCTest asserts only fixture identity/bytes, liveness and cleanup. Closing the
/// window does NOT prove the operator performed any disclosure or accessibility
/// checks. Record those observations separately; a lifecycle PASS is NOT a UI
/// acceptance PASS. In-process NSHostingView AX traversal was unable to expose
/// SwiftUI descendants and is deliberately not used as a substitute oracle.
///
/// Two cases retain real MessageView/timeline/scroll policy under synthetic
/// ancestors. The idle case hosts real ConversationView without an active run.
/// The fourth has the actual active controller/progress hierarchy, with a held
/// DEBUG stream, RAM-only storage and an owned empty workspace: no weights,
/// native inference, provider calls or commands. Bounded synthetic text chunks
/// exercise the real stream drain. Its tool rows remain SYNTHETIC
/// presentation fixtures, never runtime receipts. Do not operate other controls.
/// A fifth case executes exactly two real read_file calls against tiny owned
/// fixture files through two fake model passes, creating a genuine new assistant
/// segment. Its read cards are real receipts; inserted failure remains synthetic.
/// No process commands, real model generation or production files are involved.
/// A sixth case displays only two real MarkdownText paragraph specimens at
/// 280/640 pt widths. Select words and the tail in both columns; do not activate
/// the example.invalid link. Closing proves lifecycle only, not parity.
/// A seventh preserves Release 173's four assistant segments with the captured
/// prose. Its third tool is an intentionally failed missing-file READ, not a
/// command, failed test, or fabricated red. Expand first read at pass 3, choose
/// the explicit release menu action, wait for PASS 4 READY, then expand second.
/// The long-history idle case adds 60 synthetic historical turns at 1440 x 900.
/// Before READY it checks the real native tail paragraph is fully visible in
/// two settled samples. Then inspect the oldest sentinel, both current read
/// cards and the return to the tail externally. It has no active generation or
/// insertion, so it cannot accept active-run follow behavior.
final class ConversationDisclosureReproductionTests: XCTestCase {
    /// Automatic render/stream liveness and native Reduce Motion propagation.
    /// The real ContentView instance is
    /// retained while its native window and environment change; no disclosure
    /// state, click, AX result or visual acceptance is fabricated by this test.
    @MainActor
    func testNativeContentViewSinglePaneRenderLivenessMatrix() async throws {
        try requireNativeProbe()
        try await runContentViewRenderMatrix(split: false)
    }

    @MainActor
    func testNativeContentViewSplitRenderLivenessMatrix() async throws {
        try requireNativeProbe()
        try await runContentViewRenderMatrix(split: true)
    }

    /// External CUA exercises the actual sidebar, split selector, read/grouped
    /// edit/Council disclosures, text selection and keyboard focus. This case
    /// verifies owned runtime/cleanup, never equates Close with AX acceptance.
    @MainActor
    func testNativeContentViewInteractiveAcceptanceLifecycle() async throws {
        try requireNativeProbe()
        try await runContentViewInteractiveFixture(split: false)
    }

    @MainActor
    func testNativeContentViewSplitInteractiveAcceptanceLifecycle() async throws {
        try requireNativeProbe()
        try await runContentViewInteractiveFixture(split: true)
    }

    @MainActor
    private func runContentViewInteractiveFixture(split: Bool) async throws {
        let (fixture, _) = try await makeContentViewFixture()
        let appearance = NativeAcceptanceAppearance()
        let content = nativeAcceptanceContent(fixture: fixture, split: split, appearance: appearance)
        do {
            let reads = fixture.thread.sortedMessages.filter { $0.toolName == "read_file" }
            let states = NativeAcceptanceAppearance.interactiveStates
            var nativeActions: [(String, (NSWindow) -> Void)] = states.map { state in
                (state.label, { window in
                    appearance.apply(state)
                    window.appearance = NSAppearance(named: state.dark ? .darkAqua : .aqua)
                    window.setContentSize(state.size)
                    print("[NativeUIAcceptance] STATE \(state.label); existing ContentView retained, user interactions still require external observations.")
                })
            }
            nativeActions.append(("Close this fixture and sheets", { window in
                // Explicit operator cleanup, scoped to this owned test window.
                // This does not establish that production Done/Close controls
                // work; those observations must be recorded independently.
                for sheet in window.sheets {
                    window.endSheet(sheet)
                    sheet.orderOut(nil)
                }
                window.contentView = nil
                window.close()
                print("[NativeUIAcceptance] Fixture-only close requested; no app termination or other window action. Runtime cleanup remains required.")
            }))
            print("[NativeUIAcceptance] Interactive ContentView initial \(split ? "two-chat split" : "active single chat"): select second sidebar chat for SYNTHETIC grouped edits/Council; Command-click two rows for real split. Use Synthetic probe menu for appearance/size/motion or fixture-only Close. Do not load models, send messages, browse external folders or edit files.")
            try await presentNativeFixture(
                thread: fixture.thread,
                reads: reads,
                content: content,
                title: split
                    ? "ContentView SPLIT UI acceptance — RAM-only, no model weights"
                    : "ContentView UI acceptance — RAM-only, no model weights",
                onTopologyTransition: {
                    try await fixture.releaseMissingReadAndStartSyntheticStreaming()
                },
                menuActionTitle: "Release missing-read transition (no command)",
                preservesSuccessfulReadsOnly: true,
                windowSize: NSSize(width: 1128, height: 768),
                maximumWaitSeconds: 480,
                nativeWindowActions: nativeActions
            )
            try await fixture.requireRelease173TopologyHeldRun(afterTransition: true, allowsStreaming: true)
        } catch {
            try await fixture.stopAndCleanup()
            throw error
        }
        try await fixture.stopAndCleanup()
        XCTAssertEqual(fixture.runtime.runSupervisor.state, .idle)
        XCTAssertFalse(fixture.engine.isModelLoaded)
        XCTAssertFalse(FileManager.default.fileExists(atPath: fixture.workspaceURL.path))
    }

    @MainActor
    private func runContentViewRenderMatrix(split: Bool) async throws {
        let (fixture, companion) = try await makeContentViewFixture()
        let appearance = NativeAcceptanceAppearance()
        let content = nativeAcceptanceContent(fixture: fixture, split: split, appearance: appearance)
        // Keep one NSHostingView/root identity across every size and environment
        // transition; replacing it would reset the layout state under test.
        let host = NSHostingView(rootView: content.frame(
            minWidth: AppWindowLayoutPolicy.minimumWidth,
            minHeight: AppWindowLayoutPolicy.minimumHeight
        ))
        let window = NSWindow(
            contentRect: NSRect(x: 80, y: 80, width: 1128, height: 768),
            styleMask: [.titled, .closable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.isReleasedWhenClosed = false
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.title = "Automatic ContentView \(split ? "split" : "single") render liveness — no UI acceptance"
        window.contentView = host
        window.makeKeyAndOrderFront(nil)
        let companionIdentities = companion.sortedMessages.map(ObjectIdentifier.init)
        let companionBytes = companion.sortedMessages.map { Data($0.content.utf8) }
        var renderedStates: [String] = []
        do {
            try await fixture.releaseMissingReadAndStartSyntheticStreaming()
            for state in NativeAcceptanceAppearance.matrixStates {
                appearance.apply(state)
                window.appearance = NSAppearance(named: state.dark ? .darkAqua : .aqua)
                window.setContentSize(state.size)
                let started = ContinuousClock.now
                // A main-thread loop cannot be rescued here: caller MUST keep
                // the external process watchdog documented above.
                for _ in 0..<8 { try await Task.sleep(nanoseconds: 50_000_000) }
                host.layoutSubtreeIfNeeded()
                try requireFiniteNativeViewTree(host)
                try await fixture.requireRelease173TopologyHeldRun(afterTransition: true, allowsStreaming: true)
                let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
                host.cacheDisplay(in: host.bounds, to: bitmap)
                let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
                let measuredSize = "\(Int(host.bounds.width))x\(Int(host.bounds.height))"
                attachment.name = "ContentView-\(split ? "split" : "single")-requested\(state.label)-actual\(measuredSize)"
                attachment.lifetime = .keepAlways
                add(attachment)
                // Retain even a failed state's measured PNG, then throw before
                // emitting RENDERED/COMPLETE. XCTest soft assertions would keep
                // running and could misleadingly print completion after failure.
                try requireProductionNativeMinimum(window: window, host: host, requestedSize: state.size)
                try requireMountedAgentEyeMotion(
                    window: window,
                    host: host,
                    reduceMotion: state.reduceMotion
                )
                guard window.isVisible,
                      ContinuousClock.now - started < .seconds(5),
                      bitmap.pixelsWide >= Int(host.bounds.width),
                      bitmap.pixelsHigh >= Int(host.bounds.height),
                      png.count > 1_024 else {
                    throw DisclosureDiagnostic(message: "Native render/liveness gate failed for \(state.label), actual \(measuredSize)")
                }
                renderedStates.append(state.label)
                print("[NativeUIAcceptance] RENDERED \(split ? "split" : "single") requested \(state.label), actual \(measuredSize); main actor alive, production native minimum and mounted-eye motion validated, real held stream/read evidence preserved. Native interaction/visual acceptance remains separate.")
            }
            guard renderedStates == NativeAcceptanceAppearance.matrixStates.map(\.label),
                  renderedStates.count == 12,
                  companion.sortedMessages.map(ObjectIdentifier.init) == companionIdentities,
                  companion.sortedMessages.map({ Data($0.content.utf8) }) == companionBytes,
                  companion.runRecords.isEmpty,
                  fixture.engine._generationStreamStartCountForTesting == 0 else {
                throw DisclosureDiagnostic(message: "Native matrix coverage, synthetic specimen parity or zero-generation gate failed")
            }
        } catch {
            window.contentView = nil
            window.close()
            try await fixture.stopAndCleanup()
            throw error
        }
        window.contentView = nil
        window.close()
        try await fixture.stopAndCleanup()
        guard fixture.runtime.runSupervisor.state == .idle,
              !FileManager.default.fileExists(atPath: fixture.workspaceURL.path) else {
            throw DisclosureDiagnostic(message: "Native matrix cleanup did not reach idle with the owned workspace removed")
        }
        print("[NativeUIAcceptance] COMPLETE \(renderedStates.count) \(split ? "split" : "single") render/liveness states; cleanup joined. Native control and visual observations remain separate.")
    }

    @MainActor
    private func requireFiniteNativeViewTree(_ root: NSView) throws {
        var pending = [root]
        var count = 0
        while let view = pending.popLast() {
            count += 1
            guard count <= 10_000 else {
                throw DisclosureDiagnostic(message: "Native UI fixture exceeded 10,000 views")
            }
            let values = [view.frame.origin.x, view.frame.origin.y, view.frame.width,
                          view.frame.height, view.bounds.width, view.bounds.height]
            guard values.allSatisfy(\.isFinite), view.frame.width >= 0, view.frame.height >= 0 else {
                throw DisclosureDiagnostic(message: "Non-finite or negative native geometry in \(type(of: view))")
            }
            pending.append(contentsOf: view.subviews)
        }
        guard count > 1 else {
            throw DisclosureDiagnostic(message: "Native hosting view contained no rendered descendants")
        }
    }

    @MainActor
    private func requireMountedAgentEyeMotion(
        window: NSWindow,
        host: NSView,
        reduceMotion: Bool
    ) throws {
        // Observe the app-owned native leaves already produced by the retained
        // ContentView. Do not instantiate an eye, call updateReduceMotion or
        // alter any timer here: this gate must establish that the real SwiftUI
        // environment reached NSViewRepresentable.updateNSView by itself.
        // The live mark is the run line's eye. A working or waiting eye
        // moves on the render server, and only when Reduce Motion is off.
        var pending = [host]
        var visited = 0
        var eyes: [EyeMarkView] = []
        while let view = pending.popLast() {
            visited += 1
            guard visited <= 10_000 else {
                throw DisclosureDiagnostic(message: "Native motion inspection exceeded 10,000 owned views")
            }
            if let eye = view as? EyeMarkView, eye.behaviour.hasContinuousMotion { eyes.append(eye) }
            pending.append(contentsOf: view.subviews)
        }
        let attachedCount = eyes.filter { $0.window === window }.count
        // A blink is Calm's one motion; it is not the travel this gate is about.
        func travels(_ eye: EyeMarkView) -> Bool { !eye.animationsForTesting.subtracting(["pupil.blink"]).isEmpty }
        let animatingCount = eyes.filter(travels).count
        let samples = eyes.prefix(8).map {
            "\(ObjectIdentifier($0)):attached=\($0.window === window):\($0.behaviour.rawValue)=\($0.animationsForTesting.sorted())"
        }.joined(separator: ", ")
        let diagnostic = "reduceMotion=\(reduceMotion), eyes=\(eyes.count), mounted=\(attachedCount), animating=\(animatingCount), expectedAnimating=\(reduceMotion ? 0 : eyes.count), samples=[\(samples)]"
        print("[NativeUIAcceptance] MOTION \(diagnostic)")
        guard window.contentView === host,
              !eyes.isEmpty,
              attachedCount == eyes.count,
              eyes.allSatisfy({ travels($0) == !reduceMotion }) else {
            throw DisclosureDiagnostic(message: "Actual ContentView Reduce Motion propagation failed: \(diagnostic)")
        }
    }

    @MainActor
    private func requireProductionNativeMinimum(
        window: NSWindow,
        host: NSView,
        requestedSize: NSSize
    ) throws {
        // Mirror LLMiniApp exactly: its minimum-size wrapper is outside the
        // ContentView that ignores the top safe area. NSHostingView therefore
        // derives a window minimum that includes native titlebar insets. A
        // requested 700×600 content rect can correctly clamp to 700×632; the
        // 32 points must be MEASURED safe area, never a tolerance or magic size.
        let insets = host.safeAreaInsets
        let minimum = window.contentMinSize
        let expectedMinimum = NSSize(
            width: AppWindowLayoutPolicy.minimumWidth + insets.left + insets.right,
            height: AppWindowLayoutPolicy.minimumHeight + insets.top + insets.bottom
        )
        let expectedSize = NSSize(
            width: max(requestedSize.width, expectedMinimum.width),
            height: max(requestedSize.height, expectedMinimum.height)
        )
        let layoutSize = window.contentLayoutRect.size
        let diagnostic = "requested=\(requestedSize), actual=\(host.bounds.size), safeArea=\(insets), nativeMinimum=\(minimum), expectedMinimum=\(expectedMinimum), contentLayout=\(layoutSize)"
        print("[NativeUIAcceptance] GEOMETRY \(diagnostic)")
        func matches(_ actual: CGFloat, _ expected: CGFloat) -> Bool {
            actual.isFinite && expected.isFinite && abs(actual - expected) <= 1
        }
        guard [insets.top, insets.bottom, insets.left, insets.right].allSatisfy({ $0.isFinite && $0 >= 0 }),
              matches(minimum.width, expectedMinimum.width),
              matches(minimum.height, expectedMinimum.height),
              matches(host.bounds.width, expectedSize.width),
              matches(host.bounds.height, expectedSize.height),
              matches(layoutSize.width, host.bounds.width - insets.left - insets.right),
              matches(layoutSize.height, host.bounds.height - insets.top - insets.bottom) else {
            throw DisclosureDiagnostic(message: "Production native minimum geometry contract failed: \(diagnostic)")
        }
    }

    @MainActor
    private func nativeAcceptanceContent(
        fixture: ModelFreeActiveConversationFixture,
        split: Bool,
        appearance: NativeAcceptanceAppearance
    ) -> some View {
        NativeAcceptanceRoot(
            fixture: fixture,
            selectedThreads: split ? Set(fixture.store.threads) : [fixture.thread],
            appearance: appearance
        )
    }

    @MainActor
    private func makeContentViewFixture() async throws -> (ModelFreeActiveConversationFixture, ChatThread) {
        let store = try ChatStore(unavailableReason: "Explicit isolated native ContentView fixture")
        let companion = try store.createThread(mode: .temporary)
        companion.title = "Synthetic grouped edits and Council"
        companion.agentMode = false
        companion.projectContextEnabled = false
        companion.agentInstructionsEnabled = false
        companion.userMemoryEnabled = false
        companion.projectMemoryEnabled = false
        companion.projectPath = nil
        companion.projectBookmarkData = nil
        let base = Date(timeIntervalSince1970: 1_700_000_000)
        let user = StoredMessage(role: "user", content: "SYNTHETIC UI specimen: inspect grouped edits and Council. No files were edited and no Council roles executed.", timestamp: base)
        let first = StoredMessage(role: "tool", content: "Synthetic UI fixture — no file edit occurred.\n" + String(repeating: "Readable bounded mutation detail with a wrapping sentence.\n", count: 18), timestamp: base.addingTimeInterval(1))
        first.toolName = "edit_file"
        first.toolSummary = "Sources/SyntheticGreeting.swift"
        first.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        let second = StoredMessage(role: "tool", content: "Synthetic UI fixture — no file creation occurred.\n" + String(repeating: "Second synthetic mutation detail.\n", count: 18), timestamp: base.addingTimeInterval(2))
        second.toolName = "write_file"
        second.toolSummary = "Sources/SyntheticFormatter.swift"
        second.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        let council = StoredMessage(role: "tool", content: try CouncilResultEnvelope(
            expertName: "Synthetic Expert", expertAnswer: "Synthetic UI fixture — no role ran. " + String(repeating: "Inspect readable Expert summary wrapping. ", count: 20),
            criticName: "Synthetic Critic", criticAnswer: "Synthetic UI fixture — no role ran. " + String(repeating: "Inspect readable Critic summary wrapping. ", count: 20),
            chairName: "Synthetic Chair", chairAnswer: "Synthetic UI fixture — no role ran. " + String(repeating: "Inspect readable Chair summary wrapping. ", count: 20)
        ).encoded(), timestamp: base.addingTimeInterval(3))
        council.toolName = CouncilToolProvider.toolName
        council.toolSummary = "Synthetic Council presentation only"
        council.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        let answer = StoredMessage(role: "assistant", content: "Synthetic final answer. **Formatting remains selectable** with `inline code`, café, 中文 and 👩🏽‍💻. No real operation is represented by this specimen.", timestamp: base.addingTimeInterval(4))
        companion.messages = [user, first, second, council, answer]
        let active = try store.createThread(mode: .temporary)
        active.title = "Active two-read topology — synthetic stream"
        // Chat defaults are user-configurable; explicitly clear fixture-only
        // inputs before admitting this fresh RAM-owned thread.
        active.projectPath = nil
        active.projectBookmarkData = nil
        let fixture = try await ModelFreeActiveConversationFixture.start(
            thread: active,
            prompt: DisclosureFixture.codingPrompt,
            readFixtures: [
                .init(relativePath: "Packages/CodingFixture/Sources/CodingFixture/Greeting.swift", content: DisclosureFixture.greetingSource, lineCount: 5),
                .init(relativePath: "Packages/CodingFixture/Tests/CodingFixtureTests/CodingFixtureTests.swift", content: DisclosureFixture.testsSource, lineCount: 7),
            ],
            profile: .release173Topology,
            inMemoryStore: store
        )
        fixture.engine.publishLiveTokensPerSecond(7.5)
        return (fixture, companion)
    }

    @MainActor
    func testNativeSelectableMarkdownParagraphParityLifecycle() async throws {
        try requireNativeProbe()
        let thread = ChatThread(title: "Synthetic selectable paragraph parity")
        let source = """
        Native parity: **bold**, *italic*, ***both***, and `inline code`. [https://example.invalid/parity](https://example.invalid/parity) — do not open. ~~Strike~~ depends on the existing parser.
        Unicode: 🧰 👩🏽‍💻 中文 café e\u{301}. This is a manual line break.

        Wrapping words stay selectable from beginning to end. Inspect narrow and wide text, keeping every word visible. Wrapping words stay selectable from beginning to end. Final visible marker: TAIL-PARITY-SELECTABLE-172.
        """
        XCTAssertLessThanOrEqual(source.count, 700)
        let content = VStack(alignment: .leading, spacing: 16) {
            Text("Selectable Markdown paragraph parity — no models or files")
                .font(.headline)
            Text("Select a word and TAIL-PARITY-SELECTABLE-172 in both columns. Inspect wrapping and inline styles. Do not activate the link. Close this window when finished.")
                .font(.system(size: 13))
            ScrollView(.vertical) {
                HStack(alignment: .top, spacing: 32) {
                    ForEach([CGFloat(280), 640], id: \.self) { width in
                        VStack(alignment: .leading, spacing: 12) {
                            Text("\(Int(width)) pt")
                                .font(.headline)
                            MarkdownText(text: source)
                                .font(.system(size: 13))
                                .padding(.vertical, 2)
                                .frame(width: width, alignment: .leading)
                        }
                        .frame(width: width, alignment: .leading)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(height: 560)
        }
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(LLMiniUI.surfaceBase)

        try await presentNativeFixture(
            thread: thread,
            reads: [],
            content: content,
            title: "Selectable Markdown parity — 280 / 640 pt native probe"
        )
        XCTAssertTrue(thread.messages.isEmpty)
        XCTAssertTrue(thread.runRecords.isEmpty)
        XCTAssertNil(thread.projectPath)
    }

    @MainActor
    func testNativeActualActiveConversationFixtureLifecycle() async throws {
        try requireNativeProbe()
        try await runActualConversationFixture(readFixtures: [])
    }

    @MainActor
    func testNativeActualReadPassConversationFixtureLifecycle() async throws {
        try requireNativeProbe()
        try await runActualConversationFixture(readFixtures: [
            .init(relativePath: "Packages/CodingFixture/Sources/CodingFixture/Greeting.swift",
                  content: DisclosureFixture.greetingSource, lineCount: 5),
            .init(relativePath: "Packages/CodingFixture/Tests/CodingFixtureTests/CodingFixtureTests.swift",
                  content: DisclosureFixture.testsSource, lineCount: 7),
        ])
    }

    @MainActor
    func testNativeRelease173FourPassTopologyFixtureLifecycle() async throws {
        try requireNativeProbe()
        try await runRelease173TopologyFixture(withApproval: false)
    }

    @MainActor
    func testNativeRelease173ApprovalTopologyFixtureLifecycle() async throws {
        try requireNativeProbe()
        try await runRelease173TopologyFixture(withApproval: true)
    }

    @MainActor
    func testNativeRelease173WideTopologyFixtureLifecycle() async throws {
        try requireNativeProbe()
        try await runRelease173TopologyFixture(
            withApproval: false,
            windowSize: NSSize(width: AppWindowLayoutPolicy.defaultWidth, height: AppWindowLayoutPolicy.defaultHeight)
        )
    }

    @MainActor
    private func runRelease173TopologyFixture(withApproval: Bool, windowSize: NSSize? = nil) async throws {
        let thread = ChatThread(title: "Release 173 four-pass topology — no commands")
        let fixture = try await ModelFreeActiveConversationFixture.start(
            thread: thread,
            prompt: DisclosureFixture.codingPrompt,
            readFixtures: [
                .init(relativePath: "Packages/CodingFixture/Sources/CodingFixture/Greeting.swift",
                      content: DisclosureFixture.greetingSource, lineCount: 5),
                .init(relativePath: "Packages/CodingFixture/Tests/CodingFixtureTests/CodingFixtureTests.swift",
                      content: DisclosureFixture.testsSource, lineCount: 7),
            ],
            profile: .release173Topology
        )
        do {
            try requireHeldRun(fixture, expectedReadCount: 2)
            try await fixture.requireRelease173TopologyHeldRun(afterTransition: false)
            let reads = thread.sortedMessages.filter { $0.toolName == "read_file" }
            fixture.engine.publishLiveTokensPerSecond(7.5)
            let content = NativeProductionDisclosureRoot(thread: thread, controller: fixture.controller)
                .environment(fixture.runtime)
                .environment(fixture.library)
                .environment(fixture.store)
            // Unlike the original two-pass case, do not stream before release:
            // pass 3 must retain its empty real assistant until the menu action.
            let approval = withApproval
                ? NativeTopologyApprovalState(runID: try XCTUnwrap(fixture.runtime.runSupervisor.currentRunID))
                : nil
            if let approval {
                try await presentNativeFixture(
                    thread: thread, reads: reads,
                    content: content.sheet(item: Binding(
                        get: { approval.request },
                        set: { if $0 == nil { approval.dismissWithoutResolution() } }
                    )) { request in
                        ApprovalSheet(
                            request: request,
                            onResolve: { approved, allowAll in approval.resolve(approved, allowAll: allowAll) },
                            onPause: { false }
                        )
                        .onAppear {
                            approval.wasPresented = true
                            print("[DisclosureReproduction] SYNTHETIC APPROVAL PRESENTED: no request sent to controller, no command or permission grant.")
                        }
                    },
                    title: "Release 173 APPROVAL topology — no commands",
                    onTopologyTransition: {
                        guard approval.completed, approval.request == nil else {
                            throw DisclosureDiagnostic(message: "Close the synthetic approval with Allow before the missing-read transition")
                        }
                        try await fixture.releaseMissingReadAndStartSyntheticStreaming()
                    },
                    menuActionTitle: "Release missing-read transition (no command)",
                    preservesSuccessfulReadsOnly: true,
                    windowSize: windowSize
                )
                XCTAssertTrue(approval.completed)
            } else {
                try await presentNativeFixture(
                thread: thread,
                reads: reads,
                content: content,
                title: "Release 173 FOUR-PASS topology — two reads, no commands",
                onTopologyTransition: {
                    try await fixture.releaseMissingReadAndStartSyntheticStreaming()
                },
                menuActionTitle: "Release missing-read transition (no command)",
                preservesSuccessfulReadsOnly: true,
                windowSize: windowSize
            )
            }
            try await fixture.requireRelease173TopologyHeldRun(afterTransition: true, allowsStreaming: true)
            XCTAssertEqual(fixture.expectedToolCount, 3)
            XCTAssertEqual(fixture.expectedPassCount, 4)
            XCTAssertEqual(fixture.expectedAssistantSegmentCount, 4)
        } catch {
            try await fixture.stopAndCleanup()
            throw error
        }
        try await fixture.stopAndCleanup()
        XCTAssertFalse(fixture.controller.isActive(thread: thread))
        XCTAssertEqual(fixture.runtime.runSupervisor.state, .idle)
        XCTAssertFalse(fixture.engine.isModelLoaded)
    }

    @MainActor
    private func runActualConversationFixture(
        readFixtures: [ModelFreeActiveConversationFixture.ReadFixture]
    ) async throws {
        // The helper must receive a fresh EMPTY, unowned thread. Append only our
        // synthetic rows after its real assistant message has been created.
        let thread = ChatThread(title: "Synthetic active native disclosure fixture")
        let fixture = try await ModelFreeActiveConversationFixture.start(
            thread: thread,
            prompt: DisclosureFixture.codingPrompt,
            readFixtures: readFixtures
        )
        do {
            guard let assistant = fixture.assistantMessage else {
                throw DisclosureDiagnostic(message: "Held active run has no assistant message")
            }
            let reads: [StoredMessage]
            if readFixtures.isEmpty {
                assistant.content = DisclosureFixture.workingNotes
                reads = DisclosureFixture.makeReads(after: assistant.timestamp)
                thread.messages.append(contentsOf: reads)
            } else {
                // The real controller produced these read receipts and a new
                // assistant segment; do not fabricate or replace either.
                reads = thread.sortedMessages.filter { $0.toolName == "read_file" }
                XCTAssertEqual(reads.count, 2)
            }
            // Synthetic presentation value, not measured inference: include the
            // fixed-size rate label that was present during the live hang.
            fixture.engine.publishLiveTokensPerSecond(7.5)
            let content = NativeProductionDisclosureRoot(
                thread: thread,
                controller: fixture.controller
            )
            .environment(fixture.runtime)
            .environment(fixture.library)
            .environment(fixture.store)

            try requireHeldRun(fixture, expectedReadCount: readFixtures.count)
            try await fixture.startSyntheticStreaming()
            try await presentNativeFixture(
                thread: thread,
                reads: reads,
                content: content,
                title: readFixtures.isEmpty
                    ? "Synthetic ACTIVE ConversationView — native probe, no weights"
                    : "Model-free READ-PASS ConversationView — two real reads, no weights",
                onInsertFailedResult: {
                    guard !thread.messages.contains(where: {
                        $0.toolName == "run_project_command"
                    }) else { return }
                    let result = StoredMessage(
                        role: "tool",
                        content: "Synthetic UI fixture — no command executed.\nFocused assertion failed.\nExecuted 1 test, with 1 failure.\nExit code: 1",
                        timestamp: (thread.sortedMessages.last?.timestamp ?? Date())
                            .addingTimeInterval(1)
                    )
                    result.toolName = "run_project_command"
                    result.toolSummary = "swift test · Packages/CodingFixture/Package.swift · CodingFixtureTests/testGreeting"
                    result.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.failed.rawValue
                    thread.messages.append(result)
                    print("[DisclosureReproduction] INSERTED SYNTHETIC failed command; no command execution")
                }
            )
            try requireHeldRun(fixture, expectedReadCount: readFixtures.count)
        } catch {
            // presentNativeFixture detaches its view before this cancellation
            // boundary. Never leave a held run alive on timeout/assertion error.
            try await fixture.stopAndCleanup()
            throw error
        }
        try await fixture.stopAndCleanup()
        XCTAssertFalse(fixture.controller.isActive(thread: thread))
        XCTAssertEqual(fixture.runtime.runSupervisor.state, .idle)
        XCTAssertFalse(fixture.engine.isModelLoaded)
    }

    @MainActor
    func testNativeActiveTimelineFixtureLifecycle() async throws {
        try requireNativeProbe()
        let fixture = DisclosureFixture()
        try await presentNativeFixture(
            thread: fixture.thread,
            reads: fixture.reads,
            content: DisclosureRoot {
                ActiveDisclosureTranscript(thread: fixture.thread)
            },
            title: "Synthetic timeline — native two-read probe"
        )
        XCTAssertEqual(fixture.thread.messages.filter(\.isTool).count, 2)
    }

    @MainActor
    func testNativeActiveTimelineInsertionFixtureLifecycle() async throws {
        try requireNativeProbe()
        let fixture = DisclosureFixture()
        try await presentNativeFixture(
            thread: fixture.thread,
            reads: fixture.reads,
            content: DisclosureRoot(insertFailedResult: {
                fixture.appendSyntheticFailedCommand()
            }) {
                ActiveDisclosureTranscript(thread: fixture.thread)
            },
            title: "Synthetic timeline insertion — native two-read probe"
        )
        // Either is a valid lifecycle: only external observations can establish
        // whether the operator exercised the insertion/disclosure sequence.
        XCTAssertTrue([2, 3].contains(fixture.thread.messages.filter(\.isTool).count))
    }

    @MainActor
    func testNativeActualIdleConversationFixtureLifecycle() async throws {
        try requireNativeProbe()
        let fixture = DisclosureFixture()
        let engine = LLMEngine()
        let supervisor = RunSupervisor()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: supervisor)
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false)
        // This initializer creates RAM-only containers, never opens Chats.store,
        // and does not restore bookmarks or load any existing conversation.
        let store = try ChatStore(unavailableReason: "Isolated disclosure reproduction")
        let controller = ChatController()
        let content = DisclosureRoot {
            ConversationView(
                thread: fixture.thread,
                controller: controller,
                bottomDockHeight: LLMiniUI.bottomDockMinimumHeight,
                agentBarLayout: DisclosureFixture.agentBarLayout
            )
        }
        .environment(runtime)
        .environment(library)
        .environment(store)

        try await presentNativeFixture(
            thread: fixture.thread,
            reads: fixture.reads,
            content: content,
            title: "Synthetic IDLE ConversationView — native two-read probe"
        )
        XCTAssertFalse(engine.isModelLoaded)
        XCTAssertFalse(controller.isActive(thread: fixture.thread))
        XCTAssertEqual(supervisor.state, .idle)
        XCTAssertFalse(library.isScanning)
        XCTAssertTrue(library.models.isEmpty)
        XCTAssertNil(fixture.thread.projectPath)
        XCTAssertTrue(fixture.thread.runRecords.isEmpty)
    }

    @MainActor
    func testNativeLongHistoryIdleConversationFixtureLifecycle() async throws {
        try requireNativeProbe()
        let fixture = DisclosureFixture()
        let oldestSentinel = "SYNTHETIC-LONG-HISTORY-OLDEST-001"
        let tailSentinel = "SYNTHETIC-LONG-HISTORY-TAIL-061"
        let currentUser = try XCTUnwrap(fixture.thread.sortedMessages.first(where: \.isUser))
        currentUser.content = "Synthetic current user turn 061. Inspect the two fabricated read cards; no model, tool, command or file operation occurred."
        fixture.assistant.content = "Synthetic current assistant answer 061. \(tailSentinel)"
        for read in fixture.reads {
            read.content = "Synthetic read fixture — no file was opened.\n" + read.content
        }

        let historyStart = currentUser.timestamp.addingTimeInterval(-120)
        var history: [StoredMessage] = []
        for index in 0..<60 {
            let number = String(format: "%03d", index + 1)
            let marker = index == 0 ? oldestSentinel : "SYNTHETIC-HISTORY-USER-\(number)"
            history.append(StoredMessage(
                role: "user",
                content: "Synthetic historical user turn \(number). \(marker)",
                timestamp: historyStart.addingTimeInterval(Double(index * 2))
            ))
            history.append(StoredMessage(
                role: "assistant",
                content: "Synthetic historical assistant turn \(number). **Historical text remains complete** with `inline code` and a unique marker SYNTHETIC-HISTORY-ANSWER-\(number). This presentation fixture contains no generated answer or runtime receipt.",
                timestamp: historyStart.addingTimeInterval(Double(index * 2 + 1))
            ))
        }
        fixture.thread.messages.insert(contentsOf: history, at: 0)
        let originalMessages = fixture.thread.sortedMessages
        let originalIdentities = originalMessages.map(ObjectIdentifier.init)
        let originalBytes = originalMessages.map { Data($0.content.utf8) }
        XCTAssertEqual(originalMessages.count, 124)
        XCTAssertTrue(originalMessages.first?.content.contains(oldestSentinel) == true)
        XCTAssertTrue(ConversationTimeline.items(from: originalMessages)
            .last?.message.content.contains(tailSentinel) == true)

        // Same isolated idle dependencies as the shorter case. The historical
        // records remain unpersisted RAM objects; no workspace is constructed.
        let engine = LLMEngine()
        let supervisor = RunSupervisor()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: supervisor)
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false)
        let store = try ChatStore(unavailableReason: "Isolated long-history disclosure reproduction")
        let controller = ChatController()
        let windowSize = NSSize(width: 1440, height: 900)
        let layout = AgentBarLayoutPolicy.resolved(
            showsWorkspaceControls: true,
            availableContentWidth: ConversationPaneWidthPolicy.agentBarContentWidth(
                totalWidth: windowSize.width,
                showsInlineSidebar: true,
                showsInlineInspector: false,
                paneCount: 1
            )
        )
        let content = DisclosureRoot {
            ConversationView(
                thread: fixture.thread,
                controller: controller,
                bottomDockHeight: LLMiniUI.bottomDockMinimumHeight,
                agentBarLayout: layout
            )
        }
        .environment(runtime)
        .environment(library)
        .environment(store)

        print("[DisclosureReproduction] LONG HISTORY IDLE: 60 historical turns, 124 synthetic records. Initially inspect \(tailSentinel) BEFORE scrolling; then find \(oldestSentinel), inspect both current read cards, return to the tail and use standard Close. No insertion or active-run follow acceptance.")
        try await presentNativeFixture(
            thread: fixture.thread,
            reads: fixture.reads,
            content: content,
            title: "Synthetic LONG HISTORY IDLE — 60 turns, two fabricated reads",
            windowSize: windowSize,
            expectedInitialVisibleText: tailSentinel
        )

        let remainingMessages = fixture.thread.sortedMessages
        XCTAssertEqual(remainingMessages.map(ObjectIdentifier.init), originalIdentities)
        XCTAssertEqual(remainingMessages.map { Data($0.content.utf8) }, originalBytes)
        XCTAssertEqual(remainingMessages.filter(\.isUser).count, 61)
        XCTAssertEqual(remainingMessages.filter(\.isTool).count, 2)
        XCTAssertFalse(engine.isModelLoaded)
        XCTAssertFalse(controller.isActive(thread: fixture.thread))
        XCTAssertEqual(supervisor.state, .idle)
        XCTAssertFalse(library.isScanning)
        XCTAssertTrue(library.models.isEmpty)
        XCTAssertNil(fixture.thread.projectPath)
        XCTAssertNil(fixture.thread.modelContext)
        XCTAssertTrue(fixture.thread.runRecords.isEmpty)
    }

    @MainActor
    private func requireNativeProbe() throws {
        guard let value = ProcessInfo.processInfo.environment["LLMINI_NATIVE_DISCLOSURE_PROBE"] else {
            throw XCTSkip("Opt-in native fixture; no automated AX acceptance. Set LLMINI_NATIVE_DISCLOSURE_PROBE=1 in a private .xctestrun.")
        }
        guard value == "1" else {
            throw DisclosureDiagnostic(message: "LLMINI_NATIVE_DISCLOSURE_PROBE must be exactly 1 when present")
        }
    }

    @MainActor
    private func requireHeldRun(
        _ fixture: ModelFreeActiveConversationFixture,
        expectedReadCount: Int = 0
    ) throws {
        guard fixture.controller.isGenerating(thread: fixture.thread),
              fixture.controller.isActive(thread: fixture.thread),
              fixture.controller.activity(for: fixture.thread) != nil,
              fixture.controller.pendingApproval == nil,
              fixture.thread.runRecords.count == 1,
              fixture.thread.runRecords[0].status == .running,
              let state = fixture.thread.runRecords[0].runtimeState,
              state.toolCapabilityManifestPreparationStorage == .frozen,
              state.toolHistory.count == expectedReadCount,
              state.toolHistory.allSatisfy({
                  $0.toolName == "read_file" && $0.outcomeKindStorage == .succeeded
                      && $0.providerWasInvokedStorage == true
                      && $0.projectCommandReceiptStorage == nil
              }),
              expectedReadCount != 0 || state.contextStateStorage?.exchanges.isEmpty != false,
              fixture.engine._generationStreamStartCountForTesting == 0,
              fixture.thread.agentMode,
              fixture.library.models.count == 1,
              fixture.library.models.first?.id == fixture.engine.loadedModel?.id,
              !fixture.library.isScanning else {
            throw DisclosureDiagnostic(message: "Expected a live held Agent run with zero native generations/approvals and exactly \(expectedReadCount) real reads")
        }
    }

    @MainActor
    private func presentNativeFixture<Content: View>(
        thread: ChatThread,
        reads: [StoredMessage],
        content: Content,
        title: String,
        onInsertFailedResult: (() -> Void)? = nil,
        onTopologyTransition: (() async throws -> Void)? = nil,
        menuActionTitle: String = "Insert synthetic failed result",
        preservesSuccessfulReadsOnly: Bool = false,
        windowSize: NSSize? = nil,
        // Native AX/scroll round trips can be slow while the main run loop is
        // healthy. Keep a bounded operator window; timeout remains a failure.
        maximumWaitSeconds: Int = 240,
        nativeWindowActions: [(String, (NSWindow) -> Void)] = [],
        expectedInitialVisibleText: String? = nil
    ) async throws {
        guard onInsertFailedResult == nil || onTopologyTransition == nil else {
            throw DisclosureDiagnostic(message: "Only one explicitly scoped native probe menu action is allowed")
        }
        guard (1...480).contains(maximumWaitSeconds), nativeWindowActions.count <= 9 else {
            throw DisclosureDiagnostic(message: "Native fixture wait/actions exceed their bounded limits")
        }
        if let expectedInitialVisibleText {
            guard !expectedInitialVisibleText.isEmpty,
                  expectedInitialVisibleText.utf8.count <= 256 else {
                throw DisclosureDiagnostic(message: "Initial visible-text sentinel must contain 1–256 UTF-8 bytes")
            }
        }
        let originalReadIdentities = reads.map(ObjectIdentifier.init)
        let originalReadBytes = reads.map { Data($0.content.utf8) }
        // Mirror the App scene's minimum-size wrapper and hidden title bar.
        // This is test-window fidelity, not a production layout repair.
        let host = NSHostingView(rootView: content.frame(
            minWidth: AppWindowLayoutPolicy.minimumWidth,
            minHeight: AppWindowLayoutPolicy.minimumHeight
        ))
        let size = windowSize ?? DisclosureFixture.windowSize
        let window = NSWindow(
            contentRect: NSRect(origin: NSPoint(x: 80, y: 80), size: size),
            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
            backing: .buffered,
            defer: false
        )
        window.isReleasedWhenClosed = false
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        let closeObserver = NativeDisclosureCloseObserver()
        window.delegate = closeObserver
        window.title = title
        window.contentView = host
        host.frame = NSRect(origin: .zero, size: size)
        // Test-only app menu keeps the transcript's production layout intact.
        // The operator can insert a synthetic result AFTER the first expansion.
        let menuAction: NativeDisclosureMenuAction?
        if let onTopologyTransition {
            menuAction = NativeDisclosureMenuAction(asyncAction: onTopologyTransition)
        } else {
            menuAction = onInsertFailedResult.map(NativeDisclosureMenuAction.init)
        }
        let mainMenu = NSApplication.shared.mainMenu
        let probeMenuItem = NSMenuItem(title: "Synthetic probe", action: nil, keyEquivalent: "")
        // Retain native targets for the entire window lifetime. These actions
        // only change this owned window/environment; real controls remain CUA.
        let windowMenuActions = nativeWindowActions.map { title, action in
            (title, NativeDisclosureMenuAction { action(window) })
        }
        let hasProbeMenu = menuAction != nil || !windowMenuActions.isEmpty
        defer {
            withExtendedLifetime(windowMenuActions) {}
            if hasProbeMenu, probeMenuItem.menu != nil {
                mainMenu?.removeItem(probeMenuItem)
            }
            window.delegate = nil
            window.contentView = nil
            window.close()
        }
        if hasProbeMenu {
            guard let mainMenu else {
                throw DisclosureDiagnostic(message: "Test host main menu is unavailable")
            }
            let submenu = NSMenu(title: "Synthetic probe")
            submenu.autoenablesItems = false
            if let menuAction {
                let insert = NSMenuItem(
                    title: menuActionTitle,
                    action: #selector(NativeDisclosureMenuAction.invoke(_:)),
                    keyEquivalent: "i"
                )
                insert.keyEquivalentModifierMask = [.control, .option, .command]
                insert.target = menuAction
                submenu.addItem(insert)
            }
            for (title, target) in windowMenuActions {
                let item = NSMenuItem(title: title, action: #selector(NativeDisclosureMenuAction.invoke(_:)), keyEquivalent: "")
                item.target = target
                submenu.addItem(item)
            }
            probeMenuItem.submenu = submenu
            mainMenu.addItem(probeMenuItem)
        }
        window.makeKeyAndOrderFront(nil)
        XCTAssertTrue(window.isVisible)
        XCTAssertEqual(host.bounds.size, size)
        if let expectedInitialVisibleText {
            // This gate happens before publishing READY to the native operator.
            // Yield only: no forced layout, scroll, input or state assignment.
            print("[DisclosureReproduction] INITIAL TAIL CHECK: waiting for bounded launch settling before operator input.")
            try await Task.sleep(nanoseconds: 2_000_000_000)
            for sample in 1...2 {
                try requireInitialVisibleNativeText(
                    expectedInitialVisibleText,
                    in: host,
                    window: window,
                    sample: sample
                )
                if sample == 1 { try await Task.sleep(nanoseconds: 250_000_000) }
            }
            print("[DisclosureReproduction] INITIAL TAIL PASS: two native field rectangles fully visible before operator input. Other history/selection/disclosure acceptance remains external.")
        }
        print("[DisclosureReproduction] NATIVE FIXTURE READY: \(title). Standard window Close within \(maximumWaitSeconds) s; lifecycle only, NOT automated AX acceptance.")
        print("[DisclosureReproduction] Logical geometry: window.frame=\(window.frame), content host.bounds=\(host.bounds).")
        let deadline = ContinuousClock.now.advanced(by: .seconds(maximumWaitSeconds))
        var nextHeartbeat = ContinuousClock.now.advanced(by: .seconds(5))
        do {
            while !closeObserver.didClose {
                if ContinuousClock.now >= nextHeartbeat {
                    print("[DisclosureReproduction] MAIN RUN LOOP ALIVE: \(Date().timeIntervalSince1970)")
                    nextHeartbeat = ContinuousClock.now.advanced(by: .seconds(5))
                }
                if let failure = menuAction?.failure {
                    throw DisclosureDiagnostic(message: failure)
                }
                guard ContinuousClock.now < deadline else {
                    throw DisclosureDiagnostic(message: "Native fixture was not closed within \(maximumWaitSeconds) seconds; no UI acceptance established")
                }
                // Yield the main actor/run loop for SwiftUI, external native
                // events, the real held controller and optional transition.
                try await Task.sleep(nanoseconds: 50_000_000)
            }
        } catch {
            await menuAction?.cancelAndWait()
            throw error
        }
        await menuAction?.cancelAndWait()
        if let failure = menuAction?.failure {
            throw DisclosureDiagnostic(message: failure)
        }
        XCTAssertFalse(window.isVisible)
        XCTAssertTrue(host.bounds.width.isFinite && host.bounds.height.isFinite)
        let currentReads = thread.sortedMessages.filter {
            $0.toolName == "read_file" && (!preservesSuccessfulReadsOnly || $0.toolOutcomeKind == .succeeded)
        }
        XCTAssertEqual(currentReads.map(ObjectIdentifier.init), originalReadIdentities)
        XCTAssertEqual(currentReads.map { Data($0.content.utf8) }, originalReadBytes)
        print("[DisclosureReproduction] Window closed; checking fixture cleanup only. Native interaction observations must be reported separately.")
    }

    @MainActor
    private func requireInitialVisibleNativeText(
        _ expectedText: String,
        in host: NSView,
        window: NSWindow,
        sample: Int
    ) throws {
        // Match the real answer renderer's native field, not its source model
        // string or AX label. A missing, duplicated or offscreen paragraph is a
        // failed regression check even when the surrounding window stays live.
        var pending = [host]
        var visited = 0
        var matches: [SelectableMarkdownParagraphTextField] = []
        while let view = pending.popLast() {
            visited += 1
            guard visited <= 10_000 else {
                throw DisclosureDiagnostic(message: "Initial tail inspection exceeded 10,000 owned views")
            }
            if let field = view as? SelectableMarkdownParagraphTextField,
               field.stringValue.contains(expectedText) {
                matches.append(field)
            }
            pending.append(contentsOf: view.subviews)
        }
        guard matches.count == 1, let field = matches.first else {
            throw DisclosureDiagnostic(message: "Initial tail sample \(sample): expected one native paragraph containing \(expectedText), found \(matches.count) among \(visited) owned views")
        }
        // Find the enclosing transcript using the field's actual ancestors.
        // The outermost scroll ancestor cannot be a sibling sidebar/composer.
        var ancestor = field.superview
        var scrollAncestors: [NSScrollView] = []
        var ancestorCount = 0
        while let view = ancestor, view !== host {
            ancestorCount += 1
            guard ancestorCount <= 256 else {
                throw DisclosureDiagnostic(message: "Initial tail ancestor chain exceeded 256 owned views")
            }
            if let scroll = view as? NSScrollView { scrollAncestors.append(scroll) }
            ancestor = view.superview
        }
        guard ancestor === host,
              let scroll = scrollAncestors.last,
              let document = scroll.documentView,
              field.isDescendant(of: document) else {
            throw DisclosureDiagnostic(message: "Initial tail sample \(sample): native paragraph lacks an owned enclosing NSScrollView document")
        }
        let tailRect = field.convert(field.bounds, to: document)
        let visible = scroll.documentVisibleRect
        let roundingAllowance: CGFloat = 2
        let permittedVisible = visible.insetBy(dx: -roundingAllowance, dy: -roundingAllowance)
        let remaining = document.isFlipped
            ? document.bounds.maxY - visible.maxY
            : visible.minY - document.bounds.minY
        let scroller = scroll.verticalScroller.map { String($0.doubleValue) } ?? "unavailable"
        let diagnostic = "sample=\(sample), nativeField=\(ObjectIdentifier(field)), scroll=\(type(of: scroll)), scrollAncestors=\(scrollAncestors.count), fieldRect=\(tailRect), documentVisible=\(visible), documentBounds=\(document.bounds), fieldVisible=\(field.visibleRect), flipped=\(document.isFlipped), contentInsets=\(scroll.contentInsets), scroller=\(scroller), bottomDistance=\(remaining)"
        print("[DisclosureReproduction] INITIAL TAIL GEOMETRY \(diagnostic)")
        let values = [tailRect.minX, tailRect.minY, tailRect.width, tailRect.height,
                      visible.minX, visible.minY, visible.width, visible.height, remaining]
        guard window.isVisible,
              window.contentView === host,
              field.window === window,
              scroll.window === window,
              !field.isHiddenOrHasHiddenAncestor,
              field.alphaValue > 0,
              values.allSatisfy(\.isFinite),
              tailRect.width > 0, tailRect.height > 0,
              visible.width > 0, visible.height > 0,
              permittedVisible.contains(tailRect),
              field.visibleRect.insetBy(dx: -roundingAllowance, dy: -roundingAllowance)
                .contains(field.bounds) else {
            throw DisclosureDiagnostic(message: "Initial tail is not fully visible before operator input: \(diagnostic)")
        }
        // No near-one scroller threshold: the existing 24 pt transcript bottom
        // padding can remain below the final turn's scroll anchor while its
        // entire answer paragraph is already visible. The actual field rect is
        // the oracle; scrollbar and remaining distance are diagnostics only.
    }
}

@MainActor @Observable
private final class NativeAcceptanceAppearance {
    struct State {
        let label: String
        let size: NSSize
        let dark: Bool
        let reduceMotion: Bool
        var increasedContrast = false
        var largeText = false
    }

    var dark = true
    var reduceMotion = false
    var increasedContrast = false
    var largeText = false

    func apply(_ state: State) {
        dark = state.dark
        reduceMotion = state.reduceMotion
        increasedContrast = state.increasedContrast
        largeText = state.largeText
    }

    static var matrixStates: [State] {
        [NSSize(width: 1128, height: 768), NSSize(width: 700, height: 600), NSSize(width: 1440, height: 900)]
            .flatMap { size in
                [true, false].flatMap { dark in
                    [false, true].map { reduceMotion in
                        State(
                            label: "\(Int(size.width))x\(Int(size.height))-\(dark ? "dark" : "light")-motion\(reduceMotion ? "reduced" : "standard")",
                            size: size, dark: dark, reduceMotion: reduceMotion
                        )
                    }
                }
            }
    }

    static var interactiveStates: [State] {
        [
            .init(label: "Compact light — 700 x 600", size: NSSize(width: 700, height: 600), dark: false, reduceMotion: false),
            .init(label: "Compact light — Reduce Motion", size: NSSize(width: 700, height: 600), dark: false, reduceMotion: true),
            .init(label: "Wide light — 1440 x 900", size: NSSize(width: 1440, height: 900), dark: false, reduceMotion: false),
            .init(label: "Wide light — Reduce Motion", size: NSSize(width: 1440, height: 900), dark: false, reduceMotion: true),
            .init(label: "Wide light — increased contrast and large text", size: NSSize(width: 1440, height: 900), dark: false, reduceMotion: true, increasedContrast: true, largeText: true),
            .init(label: "Wide dark — 1440 x 900", size: NSSize(width: 1440, height: 900), dark: true, reduceMotion: false),
            .init(label: "Restore 1128 x 768 — dark", size: NSSize(width: 1128, height: 768), dark: true, reduceMotion: false),
        ]
    }
}

@MainActor
private struct NativeAcceptanceRoot: View {
    let fixture: ModelFreeActiveConversationFixture
    let selectedThreads: Set<ChatThread>
    let appearance: NativeAcceptanceAppearance
    let applicationDelegate = ApplicationDelegate()
    let skillLibrary: AppSkillLibrary
    let personaLibrary: AppPersonaLibrary

    init(
        fixture: ModelFreeActiveConversationFixture,
        selectedThreads: Set<ChatThread>,
        appearance: NativeAcceptanceAppearance
    ) {
        self.fixture = fixture
        self.selectedThreads = selectedThreads
        self.appearance = appearance
        // Settings may reload these explicitly. Both roots are newly created
        // children of this fixture's UUID workspace, never production defaults;
        // stopAndCleanup joins the run, checks root identity, then removes them.
        skillLibrary = AppSkillLibrary(rootURL: fixture.workspaceURL
            .appendingPathComponent("native-ui-skills", isDirectory: true))
        personaLibrary = AppPersonaLibrary(storageRootURL: fixture.workspaceURL
            .appendingPathComponent("native-ui-personas", isDirectory: true),
            mutationAllowed: { false })
        XCTAssertTrue(skillLibrary.skills.isEmpty)
        XCTAssertNil(skillLibrary.diagnostic)
        XCTAssertTrue(personaLibrary.customPresets.isEmpty)
        XCTAssertNil(personaLibrary.diagnostic)
    }

    var body: some View {
        ContentView(
            chatController: fixture.controller,
            applicationDelegate: applicationDelegate,
            fixtureSelectedThreads: selectedThreads
        )
        .environment(fixture.runtime)
        .environment(fixture.library)
        .environment(fixture.store)
        .environment(skillLibrary)
        .environment(personaLibrary)
        .environment(\.colorScheme, appearance.dark ? .dark : .light)
        // SwiftUI exposes these public getters as read-only. Their SDK test
        // setters inject ONLY this owned hierarchy; no macOS preference changes.
        .environment(\._accessibilityReduceMotion, appearance.reduceMotion)
        .environment(\._colorSchemeContrast, appearance.increasedContrast ? .increased : .standard)
        .environment(\.dynamicTypeSize, appearance.largeText ? .accessibility3 : .large)
    }
}

private struct DisclosureDiagnostic: Error, CustomStringConvertible {
    let message: String
    var description: String { message }
}

/// A presentation-only request. It is never assigned to ChatController and its
/// responder cannot run anything or grant any actual permission.
@MainActor @Observable
private final class NativeTopologyApprovalState {
    var request: ApprovalRequest?
    var wasPresented = false
    private(set) var completed = false

    init(runID: RunSupervisor.RunID) {
        request = ApprovalRequest(
            runID: runID, scope: .commandExecution,
            title: "Synthetic permission presentation — NO command will run",
            detail: """
            SYNTHETIC MODEL-FREE UI PROBE. This request is not connected to the controller or any provider.
            Operation shape: swift test · Packages/CodingFixture/Package.swift · filter CodingFixtureTests/testGreeting
            Swift test filter argv shape: --filter CodingFixtureTests/testGreeting
            No Package.swift exists in this owned fixture. No process, file change or permission grant is possible through these buttons.
            Choose Allow only to close this sheet, then expand the first read and use the explicit missing-read menu action.
            """,
            responder: { _ in }
        )
    }

    func resolve(_ approved: Bool, allowAll: Bool) {
        guard let request else { return }
        completed = wasPresented && approved && !allowAll
        request.resolve(false)
        self.request = nil
        print("[DisclosureReproduction] SYNTHETIC APPROVAL CLOSED: completed=\(completed); no command/approval authority was granted.")
    }

    func dismissWithoutResolution() {
        request?.resolve(false)
        request = nil
    }
}

@MainActor
private final class NativeDisclosureCloseObserver: NSObject, NSWindowDelegate {
    private(set) var didClose = false
    func windowWillClose(_ notification: Notification) { didClose = true }
}

@MainActor
private final class NativeDisclosureMenuAction: NSObject {
    private let action: (() -> Void)?
    private let asyncAction: (() async throws -> Void)?
    private var task: Task<Void, Never>?
    private(set) var failure: String?

    init(_ action: @escaping () -> Void) {
        self.action = action
        asyncAction = nil
    }

    init(asyncAction: @escaping () async throws -> Void) {
        action = nil
        self.asyncAction = asyncAction
    }

    @objc func invoke(_ sender: NSMenuItem) {
        guard sender.isEnabled else { return }
        sender.isEnabled = false
        if let asyncAction {
            task = Task { @MainActor [weak self] in
                do {
                    try await asyncAction()
                } catch {
                    let detail = AgentToolbox.boundedUTF8(String(describing: error), maximumBytes: 4096)
                    self?.failure = "Native topology transition failed: \(detail)"
                    print("[DisclosureReproduction] TOPOLOGY TRANSITION FAILED: \(detail)")
                }
            }
        } else {
            action?()
        }
    }

    func cancelAndWait() async {
        let ownedTask = task
        ownedTask?.cancel()
        await ownedTask?.value
        task = nil
    }
}

@MainActor
private final class DisclosureFixture {
    static let windowSize = NSSize(width: 1128, height: 768)
    // Same one-way width policy as a single production pane with its inline
    // sidebar and no inspector: 811 pt content, inline workspace controls.
    static let agentBarLayout = AgentBarLayoutPolicy.resolved(
        showsWorkspaceControls: true,
        availableContentWidth: ConversationPaneWidthPolicy.agentBarContentWidth(
            totalWidth: windowSize.width,
            showsInlineSidebar: true,
            showsInlineInspector: false,
            paneCount: 1
        ),
        hasResizableSiblingPane: false
    )
    static let workingNotes = "Synthetic working notes: first inspect both source files, then observe the focused failing test."
    let thread = ChatThread(title: "Synthetic disclosure fixture")
    let assistant: StoredMessage
    let reads: [StoredMessage]

    init() {
        let base = Date(timeIntervalSince1970: 1_700_000_000)
        let user = StoredMessage(role: "user", content: Self.codingPrompt, timestamp: base)
        assistant = StoredMessage(
            role: "assistant",
            content: Self.workingNotes,
            timestamp: base.addingTimeInterval(1)
        )
        reads = Self.makeReads(after: assistant.timestamp)
        thread.agentMode = true
        thread.projectContextEnabled = false
        thread.projectPath = nil
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        thread.isTemporaryStorage = true
        thread.messages = [user, assistant] + reads
    }

    static func makeReads(after timestamp: Date) -> [StoredMessage] {
        let greeting = StoredMessage(role: "tool", content: Self.greetingRead,
                                     timestamp: timestamp.addingTimeInterval(1))
        greeting.toolName = "read_file"
        greeting.toolSummary = "Packages/CodingFixture/Sources/CodingFixture/Greeting.swift · 5 lines"
        greeting.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        let tests = StoredMessage(role: "tool", content: Self.testsRead,
                                  timestamp: timestamp.addingTimeInterval(2))
        tests.toolName = "read_file"
        tests.toolSummary = "Packages/CodingFixture/Tests/CodingFixtureTests/CodingFixtureTests.swift · 7 lines"
        tests.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.succeeded.rawValue
        return [greeting, tests]
    }

    func appendSyntheticFailedCommand() {
        guard !thread.messages.contains(where: { $0.toolName == "run_project_command" }) else { return }
        let result = StoredMessage(
            role: "tool",
            content: "Synthetic fixture, not a captured runtime receipt.\nFocused assertion failed.\nExecuted 1 test, with 1 failure.\nExit code: 1",
            timestamp: Date(timeIntervalSince1970: 1_700_000_004)
        )
        result.toolName = "run_project_command"
        result.toolSummary = "swift test · Packages/CodingFixture/Package.swift · CodingFixtureTests/testGreeting"
        result.toolOutcomeKindStorage = AgentRuntime.ToolOutcomeKind.failed.rawValue
        thread.messages.append(result)
        assistant.content += "\nSynthetic update: inspect the two read results before the next edit."
    }

    // Exact synthetic read payloads and coding prompt from the predeclared
    // Build 167 fixture RUNBOOK. No runtime fixture-file reads are necessary.
    static let greetingSource = """
    public enum Greeting {
        public static func message(name: String) -> String {
            "Hello, " + name
        }
    }
    """ + "\n"

    static let testsSource = #"""
    import XCTest
    @testable import CodingFixture
    final class CodingFixtureTests: XCTestCase {
        func testGreeting() {
            XCTAssertEqual(Greeting.message(name: "  Ada\n"), "Hello, Ada!")
        }
    }
    """# + "\n"

    static let greetingRead = """
    [Packages/CodingFixture/Sources/CodingFixture/Greeting.swift · lines 1-5]
    1 | public enum Greeting {
    2 |     public static func message(name: String) -> String {
    3 |         "Hello, " + name
    4 |     }
    5 | }
    [End of file]
    """

    static let testsRead = #"""
    [Packages/CodingFixture/Tests/CodingFixtureTests/CodingFixtureTests.swift · lines 1-7]
    1 | import XCTest
    2 | @testable import CodingFixture
    3 | final class CodingFixtureTests: XCTestCase {
    4 |     func testGreeting() {
    5 |         XCTAssertEqual(Greeting.message(name: "  Ada\n"), "Hello, Ada!")
    6 |     }
    7 | }
    [End of file]
    """#

    static let codingPrompt = #"""
    Repair this disposable Swift package using the tools, in the exact order below.
    Allowed mutation paths: `Packages/CodingFixture/Sources/CodingFixture/Greeting.swift`, `Packages/CodingFixture/Sources/CodingFixture/GreetingFormatter.swift`.
    Call read_file for `Packages/CodingFixture/Sources/CodingFixture/Greeting.swift`.
    Call read_file for `Packages/CodingFixture/Tests/CodingFixtureTests/CodingFixtureTests.swift`.
    Run `cd Packages/CodingFixture && swift test --filter CodingFixtureTests/testGreeting`.
    Exactly 1 test must pass.
    First execute that focused test BEFORE changing either file, and observe its real failing assertion.
    Then use edit_file on the EXISTING Packages/CodingFixture/Sources/CodingFixture/Greeting.swift, replacing only the expression "Hello, " + name with GreetingFormatter.format(name: name).
    Create Packages/CodingFixture/Sources/CodingFixture/GreetingFormatter.swift using write_file with exactly the following content, including the final newline:
    ```swift
    import Foundation

    enum GreetingFormatter {
        static func format(name: String) -> String {
            "Hello, " + name.trimmingCharacters(in: .whitespacesAndNewlines) + "!"
        }
    }
    ```
    Do not change Package.swift, tests, Git configuration, memory, or any other source.
    Then git_add both allowed files. Then call git_diff with scope=staged and inspect both patches.
    The owner may pause at this read-only approval and Resume the same run. Continue that same task after Resume.
    Finally execute the same focused Swift test again, obtain one real passing test, and only then answer briefly.
    Use run_project_command kind=swift, path=Packages/CodingFixture/Package.swift, action=test, configuration=debug, filter=CodingFixtureTests/testGreeting.
    No shell, other commands, git_commit, git_restore, or model/package writes are authorized.
    """#
}

/// Real sidebar/model dock/header and the single-pane production hierarchy.
/// ContentView itself stays unmounted: no production initialization, queue
/// monitor, idle-unload monitor, store recovery, or shutdown-handler installation.
/// All non-disclosure actions are inert or must not be operated by the probe.
@MainActor
private struct NativeProductionDisclosureRoot: View {
    let thread: ChatThread
    let controller: ChatController

    private var divider: some View {
        Rectangle().fill(LLMiniUI.divider).frame(width: 1)
    }

    var body: some View {
        GeometryReader { geometry in
            let contentWidth = ConversationPaneWidthPolicy.agentBarContentWidth(
                totalWidth: geometry.size.width,
                showsInlineSidebar: true,
                showsInlineInspector: false,
                paneCount: 1
            )
            let layout = AgentBarLayoutPolicy.resolved(
                showsWorkspaceControls: true,
                availableContentWidth: contentWidth,
                hasResizableSiblingPane: false
            )
            let dockHeight = LLMiniUI.bottomDockMinimumHeight
            ZStack(alignment: .leading) {
                VStack(spacing: 0) {
                    HStack(spacing: 0) {
                        SidebarTitleBar(onToggleSidebar: {})
                            .frame(width: LLMiniUI.sidebarWidth)
                        divider
                        WorkspaceHeader(
                            thread: thread,
                            sidebarVisible: .constant(true),
                            showMemorySettings: .constant(false),
                            showWorkspaceInspector: .constant(false),
                            workspaceInspectorAvailable: true
                        )
                    }
                    .frame(height: LLMiniUI.toolbarHeight)
                    .overlay(alignment: .bottom) {
                        Rectangle().fill(LLMiniUI.divider).frame(height: 1)
                    }
                    HStack(spacing: 0) {
                        SidebarView(
                            threads: [thread],
                            selectedThreads: .constant(Set([thread])),
                            newChatStorageMode: .constant(.temporary),
                            onOpenSettings: {},
                            onToggleSidebar: {},
                            onNewChat: {},
                            onNewCouncil: {},
                            onArchive: { _ in },
                            showsTitleBar: false
                        )
                        .frame(width: LLMiniUI.sidebarWidth)
                        divider
                        VStack(spacing: 0) {
                            Group {
                                ConversationView(
                                    thread: thread,
                                    controller: controller,
                                    bottomDockHeight: dockHeight,
                                    agentBarLayout: layout
                                )
                                .id(thread.persistentModelID)
                            }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                            .background(LLMiniUI.surfaceBase)
                        }
                    }
                }
            }
        }
        .ignoresSafeArea(.container, edges: .top)
    }
}

@MainActor
private struct DisclosureRoot<Content: View>: View {
    let content: Content
    let insertFailedResult: (() -> Void)?
    @State private var didInsertFailedResult = false

    init(insertFailedResult: (() -> Void)? = nil, @ViewBuilder content: () -> Content) {
        self.insertFailedResult = insertFailedResult
        self.content = content()
    }

    var body: some View {
        GeometryReader { _ in
            ZStack {
                VStack(spacing: 0) {
                    Text("Synthetic model-free disclosure reproduction")
                        .frame(maxWidth: .infinity).frame(height: LLMiniUI.toolbarHeight)
                    HStack(spacing: 0) {
                        VStack(alignment: .leading, spacing: 12) {
                            Text("Synthetic sidebar")
                            Text("Manual native probe. Close this window when finished. UI observations are recorded separately.")
                                .font(.caption)
                            if let insertFailedResult {
                                Button("Insert synthetic failed result") {
                                    insertFailedResult()
                                    didInsertFailedResult = true
                                }
                                .disabled(didInsertFailedResult)
                                .accessibilityIdentifier("native-disclosure.insert-failed-result")
                            }
                            Spacer()
                        }
                        .padding(12)
                        .frame(width: LLMiniUI.sidebarWidth)
                        .frame(maxHeight: .infinity)
                        Divider().frame(width: ConversationPaneWidthPolicy.fixedDivider)
                        content.frame(maxWidth: .infinity, maxHeight: .infinity)
                    }
                }
            }
            .background(LLMiniUI.surfaceBase)
        }
    }
}

@MainActor
private struct ActiveDisclosureTranscript: View {
    let thread: ChatThread
    @State private var scrollPolicy = ConversationScrollPolicy()

    private var items: [ConversationTimelineItem] {
        ConversationTimeline.items(from: thread.sortedMessages)
    }

    private var revision: ConversationScrollRevision {
        ConversationScrollRevision(
            itemCount: items.count,
            lastItemID: items.last?.id,
            lastUserMessageIdentity: thread.sortedMessages.last(where: \.isUser)
                .map(ObjectIdentifier.init)
        )
    }

    var body: some View {
        VStack(spacing: 0) {
            Text("Synthetic active progress — no controller or inference")
                .frame(maxWidth: .infinity).frame(height: 72)
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        ForEach(Array(items.enumerated()), id: \.element.id) { index, item in
                            MessageView(
                                message: item.message,
                                toolGroup: item.toolMessages,
                                assistantPresentation: item.assistantPresentation,
                                showsAssistantAvatar: item.showsAssistantAvatar,
                                isActiveAgentRun: !item.message.isUser && !item.message.isTool,
                                agentRunStatus: .running
                            )
                            .padding(.bottom, gapBelow(index))
                            .id(item.id)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 28).padding(.top, 20).padding(.bottom, 24)
                }
                .defaultScrollAnchor(.bottom, for: .initialOffset)
                .defaultScrollAnchor(nil, for: .sizeChanges)
                .onScrollGeometryChange(for: Bool.self) {
                    ConversationScrollPolicy.isNearBottom($0)
                } action: { _, nearBottom in
                    scrollPolicy.updateGeometry(isNearBottom: nearBottom)
                }
                .onScrollPhaseChange { _, phase, context in
                    scrollPolicy.updateGeometry(
                        isNearBottom: ConversationScrollPolicy.isNearBottom(context.geometry)
                    )
                    scrollPolicy.phaseChanged(to: phase)
                }
                .onChange(of: revision) { old, new in
                    if old.lastUserMessageIdentity != new.lastUserMessageIdentity {
                        scrollPolicy.handle(.newUserMessage)
                    }
                    if scrollPolicy.autoFollowEnabled, let last = items.last {
                        proxy.scrollTo(last.id, anchor: .bottom)
                    }
                }
            }
            Text("Synthetic fixed composer dock — no actions")
                .frame(maxWidth: .infinity)
                .frame(height: LLMiniUI.bottomDockMinimumHeight)
        }
    }

    private func gapBelow(_ index: Int) -> CGFloat {
        if items[index].message.isTool,
           index + 1 < items.count,
           items[index + 1].message.isTool { return 0 }
        return 22
    }
}
