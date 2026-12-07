import Foundation
import os
import AppKit
import SwiftUI
import SwiftData
import Vision
import MLX
import MLXLMCommon
import XCTest
@testable import LLMini

final class ContextInspectionTests: XCTestCase {
    @MainActor
    func testDispatchAttributesActualApprovalWaitSeparatelyForAllowAndDeny() async throws {
        let key = "LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT"
        let previous = ProcessInfo.processInfo.environment[key]
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".local/fixtures")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        setenv(key, root.path, 1)
        defer { if let previous { setenv(key, previous, 1) } else { unsetenv(key) } }
        let fixture = try await ModelFreeActiveConversationFixture.start(thread: ChatThread(), prompt: "Synthetic approval timing")
        do {
            let runID = try XCTUnwrap(fixture.controller.runControlID(for: fixture.thread))
            for approved in [true, false] {
                let timing = AgentPassTiming()
                let task = Task { @MainActor in
                    try await AgentPassTimingScope.$current.withValue(timing) {
                        try await AgentTurnDriver.measuredDispatch(authority: .init(dispatch: { _ in
                            let result = await fixture.controller.requestApproval(title: "Fixture", detail: "Fixture",
                                scope: .fileMutation, runID: runID, runtime: fixture.runtime)
                            return result ? "allowed" : "denied"
                        }), call: ToolCall(function: .init(name: "write_file", arguments: [:]), id: "timing-fixture"))
                    }
                }
                for _ in 0..<100 where fixture.controller.pendingApproval == nil {
                    try await Task.sleep(for: .milliseconds(10))
                }
                let request = try XCTUnwrap(fixture.controller.pendingApproval)
                try await Task.sleep(for: .milliseconds(100))
                fixture.controller.respond(to: request, approved: approved)
                let result = try await task.value
                XCTAssertEqual(result, approved ? "allowed" : "denied")
                let wall = timing.advance()
                XCTAssertGreaterThan(wall.seconds["approvalWait"] ?? 0, 0.09)
                XCTAssertLessThan(wall.seconds["toolExecution"] ?? 0, wall.seconds["approvalWait"] ?? 0)
                XCTAssertEqual(wall.seconds.values.reduce(0, +), wall.totalSeconds, accuracy: 0.00001)
                XCTAssertEqual(wall.unattributedSeconds, 0, accuracy: 0.00001)
                var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX"); pass.wallTime = wall
                let restored = try JSONDecoder().decode(GenerationPassMetrics.self, from: JSONEncoder().encode(GenerationPassMetrics(pass)))
                XCTAssertTrue(GenerationMetricsPresentation.visibleRows(restored).contains { $0.id == "approvalWait" })
            }
            try await fixture.stopAndCleanup()
        } catch { try await fixture.stopAndCleanup(); throw error }
    }

    @MainActor
    func testApprovalWaitRowUsesDisplayThreshold() {
        for seconds in [0, 0.005, 0.0051] {
            var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX")
            pass.wallTime = .init(intervalID: UUID(), totalSeconds: seconds, unattributedSeconds: 0, seconds: ["approvalWait": seconds])
            XCTAssertEqual(GenerationMetricsPresentation.visibleRows(GenerationPassMetrics(pass)).contains { $0.id == "approvalWait" }, seconds > 0.005)
        }
    }

    @MainActor func testQ6ZeroAndSubDisplayDurationsStayHiddenInChatAndAgent() {
        for duration in [0.0, 0.0049, 0.005, 0.0051, 0.006, 4, -.infinity, .infinity, .nan] {
            for explicitToolTime in [false, true] {
                var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX")
                pass.prefillSeconds = 0; pass.evaluatedTokens = 70
                pass.toolExecutionSeconds = explicitToolTime ? duration : nil
                pass.wallTime = .init(intervalID: UUID(), totalSeconds: 0, unattributedSeconds: 0,
                    seconds: ["toolExecution": duration, "memoryWait": duration])
                let rows = GenerationMetricsPresentation.visibleRows(GenerationPassMetrics(pass))
                let visible = duration.isFinite && duration > 0.005
                XCTAssertEqual(rows.contains { $0.id == "tools" }, visible, "\(duration), explicit=\(explicitToolTime)")
                XCTAssertEqual(rows.contains { $0.id == "memoryWait" }, visible, "\(duration)")
                XCTAssertEqual(rows.first { $0.id == "step" }?.value, "0.00 s")
                XCTAssertTrue(rows.first { $0.id == "new" }?.value.contains("0.00 s") == true)
                XCTAssertTrue(rows.first { $0.id == "new" }?.value.contains("70") == true)
            }
        }
    }

    @MainActor func testQ6ReviewPassUnitsFollowLocaleAndCatalog() throws {
        let units: [(String, String, String)] = [
            ("en", " s", "tok/s"), ("ru", " с", "ток/с"), ("de", " s", "Tok./s"),
            ("es", " s", "tok/s"), ("fr", " s", "tok/s"), ("it", " s", "tok/s"),
            ("pt-BR", " s", "tok/s"), ("nl", " s", "tok/s"), ("pl", " s", "tok/s"),
            ("uk", " с", "ток/с"), ("tr", " sn", "tok/sn"), ("zh-Hans", " 秒", "词元/秒"),
            ("zh-Hant", " 秒", "詞元/秒"), ("ja", " 秒", "トークン/秒"), ("ko", "초", "토큰/초"),
            ("hi", " सेकंड", "टोकन/से."), ("id", " dtk", "tok/dtk"), ("vi", " giây", "token/giây"),
            ("th", " วินาที", "โทเค็น/วินาที")
        ]
        var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX")
        pass.generationTokens = 280; pass.decodeSeconds = 10
        pass.evaluatedTokens = 70; pass.prefillSeconds = 12.5
        pass.reasoningTokens = 20; pass.reasoningSeconds = 12.5
        pass.answerTokens = 260; pass.answerSeconds = 12.5
        pass.toolExecutionSeconds = 12.5
        pass.wallTime = .init(intervalID: UUID(), totalSeconds: 12.5, unattributedSeconds: 0,
            seconds: ["memoryWait": 12.5])
        for (language, secondUnit, speedUnit) in units {
            let locale = Locale(identifier: language)
            let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj").flatMap(Bundle.init(url:)))
            let rows = GenerationMetricsPresentation.visibleRows(GenerationPassMetrics(pass), locale: locale, bundle: bundle)
            let decimal = try XCTUnwrap(locale.decimalSeparator)
            let seconds = "12" + decimal + "50" + secondUnit
            for id in ["step", "new", "reasoning", "answer", "tools", "memoryWait"] {
                let value = try XCTUnwrap(rows.first { $0.id == id }?.value)
                XCTAssertTrue(value.hasSuffix(seconds), language + id + ": " + value)
            }
            XCTAssertEqual(rows.first { $0.id == "speed" }?.value, "28" + decimal + "0 " + speedUnit, language)
            pass.toolExecutionSeconds = 0
            pass.wallTime = .init(intervalID: UUID(), totalSeconds: 0, unattributedSeconds: 0,
                seconds: ["memoryWait": 0])
            let zero = GenerationMetricsPresentation.visibleRows(GenerationPassMetrics(pass), locale: locale, bundle: bundle)
            XCTAssertFalse(zero.contains { ["tools", "memoryWait"].contains($0.id) })
            XCTAssertEqual(zero.first { $0.id == "step" }?.value, "0" + decimal + "00" + secondUnit)
            pass.toolExecutionSeconds = 12.5
            pass.wallTime = .init(intervalID: UUID(), totalSeconds: 12.5, unattributedSeconds: 0,
                seconds: ["memoryWait": 12.5])
        }
    }

    @MainActor func testQ6LocalizedRowsWrapWithoutClippingAndAlignValues() throws {
        let languages = ["en", "ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr",
                         "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"]
        let titles = ["System prompt", "Tools (definitions)", "Skills & guides", "Project memory (AGENTS.md / instructions)",
            "Plan", "Messages (user + model text)", "Tool calls", "Tool results", "Reasoning kept in context", "Other", "Cached context (unattributed)", "Free space",
            "Step time", "Prompt", "Read from cache", "Newly read", "Thinking", "Answer & tool call", "Speed",
            "Tool execution", "Waiting for approval", "Memory wait", "Reasoning limit", "Drafted / accepted", "cache break at"]
        let width = RuntimeDetailsPanel.width - 2 * LLMiniUI.Space.lg
        let host = NSHostingView(rootView: AnyView(EmptyView()))
        let window = NSWindow(contentRect: .init(x: 0, y: 0, width: width, height: 200),
            styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.contentView = host
        defer { window.contentView = nil; window.close() }
        func descendants(_ view: NSView) -> [NSView] { [view] + view.subviews.flatMap(descendants) }
        for language in languages {
            let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj").flatMap(Bundle.init(url:)), language)
            func localized(_ key: String) -> String { bundle.localizedString(forKey: key, value: key, table: nil) }
            let stringsURL = try XCTUnwrap(bundle.url(forResource: "Localizable", withExtension: "strings"))
            let strings = try XCTUnwrap(PropertyListSerialization.propertyList(from: Data(contentsOf: stringsURL), format: nil) as? [String: String])
            if language != "en" { for key in titles { XCTAssertNotNil(strings[key], language + key) } }
            let tokenFormat = localized("%lld tokens")
            let tokens = String(format: tokenFormat, locale: Locale(identifier: language), Int64(262144))
            let seconds = String(format: localized("%.2f s"), locale: Locale(identifier: language), 12345.67)
            let values = ["≈ " + tokens + " · 100.0%", tokens + " · " + seconds,
                          String(format: localized("%@ tokens · not reached"), "262,144")]
            for (index, title) in titles.enumerated() {
                let label = localized(title), value = values[index % values.count]
                host.rootView = AnyView(RuntimeDetailsRow(value: value) { Text(verbatim: label).fixedSize(horizontal: false, vertical: true) }
                    .font(LLMiniType.caption).monospacedDigit().frame(width: width)
                    .environment(\.inspectsConversationGeometry, true))
                host.layoutSubtreeIfNeeded()
                window.setContentSize(.init(width: width, height: host.fittingSize.height)); host.layoutSubtreeIfNeeded()
                let all = descendants(host)
                let frames = try ["label", "value"].map { name in
                    let view = try XCTUnwrap(all.first { $0.identifier?.rawValue == "conversation.geometry.runtime-row-" + name })
                    return view.convert(view.bounds, to: host)
                }
                for (frame, text) in zip(frames, [label, value]) {
                    XCTAssertGreaterThanOrEqual(frame.minX, -0.5, language + title)
                    XCTAssertLessThanOrEqual(frame.maxX, width + 0.5, language + title)
                    let reference = NSHostingView(rootView: Text(verbatim: text).font(LLMiniType.caption).monospacedDigit()
                        .fixedSize(horizontal: false, vertical: true).frame(width: frame.width, alignment: .leading))
                    XCTAssertGreaterThanOrEqual(frame.height + 0.5, reference.fittingSize.height, language + title + text)
                    XCTAssertLessThanOrEqual(frame.maxY, host.bounds.height + 0.5, language + title)
                }
                XCTAssertEqual(frames[0].minX, 0, accuracy: 0.5, language + title)
                XCTAssertEqual(frames[1].maxX, width, accuracy: 0.5, language + title)
                XCTAssertGreaterThanOrEqual(frames[1].minX - frames[0].maxX + 0.5,
                    LLMiniUI.Space.md, "Labels must wrap in their own column: " + language + title)
                let naturalValue = NSHostingView(rootView: Text(verbatim: value).font(LLMiniType.caption).monospacedDigit())
                XCTAssertEqual(frames[1].width, naturalValue.fittingSize.width, accuracy: 0.5,
                    "A fitting value stays on the right: " + language + title)

            }
            let oversized = String(repeating: values[1] + " · ", count: 4)
            host.rootView = AnyView(RuntimeDetailsRow(value: oversized) { Text(verbatim: localized("Newly read")) }
                .font(LLMiniType.caption).monospacedDigit().frame(width: width)
                .environment(\.inspectsConversationGeometry, true))
            host.layoutSubtreeIfNeeded()
            window.setContentSize(.init(width: width, height: host.fittingSize.height)); host.layoutSubtreeIfNeeded()
            let overflowFrames = try ["label", "value"].map { name in
                let marker = try XCTUnwrap(descendants(host).first { $0.identifier?.rawValue == "conversation.geometry.runtime-row-" + name })
                return marker.convert(marker.bounds, to: host)
            }
            XCTAssertEqual(overflowFrames[1].maxX, width, accuracy: 0.5, language)
            XCTAssertFalse(overflowFrames[0].intersects(overflowFrames[1]), "Oversized readings get a separate line: " + language)
            let overflowReference = NSHostingView(rootView: Text(verbatim: oversized).font(LLMiniType.caption).monospacedDigit()
                .fixedSize(horizontal: false, vertical: true).frame(width: overflowFrames[1].width))
            XCTAssertGreaterThanOrEqual(overflowFrames[1].height + 0.5, overflowReference.fittingSize.height, language)
            let noteKeys = [
                "≈ Sections use the model tokenizer. Token boundaries are reconciled to the measured prompt total.",
                "≈ The engine prompt total is measured; section attribution is unavailable.",
                "Cached prefix tokens are measured; their section attribution is unavailable."
            ]
            let mtp = MTPPackageCapability(evidence: .declaredWithMatchingWeights, configuredLayers: 1,
                matchedLayers: [0], tensorCount: 1, separateHead: true)
            if language != "en" { for key in noteKeys { XCTAssertNotNil(strings[key], language + key) } }
            for text in noteKeys.map(localized) + [String(format: localized("MTP: %@"), mtp.runtimeReason)] {
                host.rootView = AnyView(RuntimeDetailsNote(text: Text(verbatim: text)).font(LLMiniType.caption)
                    .frame(width: width).environment(\.inspectsConversationGeometry, true))
                host.layoutSubtreeIfNeeded()
                window.setContentSize(.init(width: width, height: host.fittingSize.height)); host.layoutSubtreeIfNeeded()
                let marker = try XCTUnwrap(descendants(host).first { $0.identifier?.rawValue == "conversation.geometry.runtime-note" })
                let frame = marker.convert(marker.bounds, to: host)
                let reference = NSHostingView(rootView: Text(verbatim: text).font(LLMiniType.caption)
                    .fixedSize(horizontal: false, vertical: true).frame(width: width))
                XCTAssertEqual(frame.height, reference.fittingSize.height, accuracy: 0.5, language + text)
                XCTAssertGreaterThanOrEqual(frame.minX, -0.5, language + text)
                XCTAssertLessThanOrEqual(frame.maxX, width + 0.5, language + text)
                let natural = NSHostingView(rootView: Text(verbatim: text).font(LLMiniType.caption))
                if natural.fittingSize.width > width {
                    XCTAssertGreaterThan(frame.height, natural.fittingSize.height, "Long notes must wrap: " + language + text)
                }
            }
            // Equal tiles fill the row; translations and long readings must
            // retain their full text inside each narrower tile.
            let context = ContextMeterPresentation(usedTokens: 131100, contextLimit: 262100)
            host.rootView = AnyView(RuntimeMetricChips(context: context, memoryUsedGB: 31.99, totalMemoryGB: 128,
                measuredGenerationSpeed: 120.5, memoryTitle: localized("MEM"), speedTitle: localized("Speed"))
                .frame(width: width).environment(\.locale, Locale(identifier: language))
                .environment(\.inspectsConversationGeometry, true))
            host.layoutSubtreeIfNeeded()
            window.setContentSize(.init(width: width, height: host.fittingSize.height)); host.layoutSubtreeIfNeeded()
            let all = descendants(host)
            let chips = all.filter { $0.identifier?.rawValue.hasPrefix("conversation.geometry.runtime-metric-") == true }
            XCTAssertEqual(chips.count, 3, language)
            for chip in chips {
                let frame = chip.convert(chip.bounds, to: host)
                XCTAssertGreaterThanOrEqual(frame.minX, -0.5, language)
                XCTAssertLessThanOrEqual(frame.maxX, width + 0.5, language)
                XCTAssertEqual(frame.width, (width - 2 * LLMiniUI.Space.sm) / 3, accuracy: 0.5, language)
            }
            XCTAssertEqual(chips.last!.convert(chips.last!.bounds, to: host).maxX, width, accuracy: 0.5, language)
            let headings = all.filter { $0.identifier?.rawValue == "conversation.geometry.runtime-tile-title" }
            XCTAssertEqual(headings.count, 3)
            for (heading, title) in zip(headings, ["CTX", localized("MEM"), localized("Speed")]) {
                let reference = NSHostingView(rootView: Text(verbatim: title).font(LLMiniType.metricLabel))
                XCTAssertGreaterThanOrEqual(heading.bounds.width + 0.5, reference.fittingSize.width, language + title)
                XCTAssertGreaterThanOrEqual(heading.bounds.height + 0.5, reference.fittingSize.height, language + title)
            }

        }
    }

    func testForcedClosingNoteIsOutputButNeverModelThinkingOrAnswer() throws {
        for pipelined in [false, true] {
            for opened in [false, true] {
                let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
                let id = recorder.begin(backend: "MLX")
                // Twelve note tokens plus the close and trailing separator.
                let forced = Array(repeating: 7, count: 12) + [101, 8]
                let tracker = ReasoningBudgetTracker(budget: 256, openIDs: [100], closeID: 101, forced: forced, opened: opened)
                tracker.recordLimit(budget: 256, inspection: .init(recorder: recorder, id: id))
                var ordinal = 0
                func emit(_ token: Int, reasoning: Bool) {
                    ordinal += 1
                    if pipelined { tracker.sampled(MLXArray(token)); _ = tracker.nextForcedToken() }
                    else { tracker.observe(token) }
                    recorder.recordToken(id, reasoning: reasoning, seconds: 0.1)
                    recorder.recordDecodeTime(id, reasoning: reasoning, seconds: 0.2)
                }
                if !opened { emit(100, reasoning: true) }
                for _ in 0..<256 { emit(1, reasoning: true) }
                // The native processor may already have requested the first
                // forced token while computing the pipelined next step.
                if !pipelined { XCTAssertEqual(tracker.nextForcedToken(), 7) }
                for token in forced { emit(token, reasoning: token != 8) }
                emit(9, reasoning: false)
                let pass = try XCTUnwrap(recorder.snapshot.passes.last)
                XCTAssertEqual(pass.reasoningTokens, 256 + (opened ? 0 : 1))
                XCTAssertEqual(pass.injectedTokens, 14)
                XCTAssertEqual(pass.answerTokens, 1)
                XCTAssertEqual(pass.generationTokens, ordinal)
                XCTAssertEqual(pass.reasoningSeconds ?? 0, Double(256 + (opened ? 0 : 1)) * 0.3, accuracy: 0.00001)
                XCTAssertEqual(pass.injectedSeconds ?? 0, 4.2, accuracy: 0.00001)
                XCTAssertEqual(pass.decodeSeconds ?? 0, Double(ordinal) * 0.3, accuracy: 0.00001)
                let metrics = GenerationPassMetrics(pass)
                XCTAssertEqual(try JSONDecoder().decode(GenerationPassMetrics.self, from: JSONEncoder().encode(metrics)), metrics)
                // Rollback retains exact token/time reconciliation.
                recorder.discardToken(id, reasoning: false, seconds: 0.3)
                recorder.discardToken(id, reasoning: false, seconds: 0.3)
                XCTAssertEqual(recorder.snapshot.passes.last?.injectedTokens, 13)
            }
        }
    }

    func testQ5ProducerReceiptsDistinguishForcedAndNaturalClosesInAgentAndChat() throws {
        for agent in [false, true] {
            for scenario in ["cut", "natural", "naturalAtLimit", "unlimited"] {
                let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
                let id = recorder.begin(backend: "MLX")
                let budget: Int? = scenario == "unlimited" ? nil : 3
                let tracker = ReasoningBudgetPolicy.tracker(budget: budget, renderedSuffix: "<think>",
                    isAgentPass: agent, tags: { ([100], 101, true) }, encode: { _ in [7] })
                tracker?.recordLimit(budget: budget, inspection: .init(recorder: recorder, id: id))
                let tokens = scenario == "natural" ? [1, 101] : scenario == "naturalAtLimit" ? [1, 2, 3, 101] : [1, 2, 3]
                for token in tokens { tracker?.observe(token) }
                _ = tracker?.nextForcedToken()
                recorder.update(id) { $0.reasoningTokens = tokens.count }
                let metrics = try XCTUnwrap(recorder.snapshot.generationMetrics?.last)
                XCTAssertEqual(metrics.reasoningBudget, budget)
                XCTAssertEqual(metrics.reasoningCutAtToken, scenario == "cut" ? 3 : nil, "\(agent) \(scenario)")
                let receipt = ReasoningLimitReceipt(metrics)
                XCTAssertEqual(ReasoningLimitReceipt.cutCaption([receipt]), scenario == "cut" ? String(localized: "cut at \(3.formatted())") : nil)
                XCTAssertEqual(try JSONDecoder().decode(GenerationPassMetrics.self, from: JSONEncoder().encode(metrics)), metrics)
            }
        }
    }

    @MainActor func testQ5SavedPassOwnsBudgetAndMeasuredTimeRows() throws {
        var old = ContextPassInspection(id: UUID(), number: 1, backend: "MLX")
        old.reasoningBudget = 1536; old.reasoningTokens = 1550; old.reasoningCutAtToken = 1536
        old.prefillSeconds = 12.5; old.evaluatedTokens = 70; old.reasoningSeconds = 30; old.answerSeconds = 8
        old.wallTime = .init(intervalID: UUID(), totalSeconds: 55, unattributedSeconds: 0,
                            seconds: ["prefill": 12.5, "decode": 38, "toolExecution": 4, "memoryWait": 0.5])
        var latest = ContextPassInspection(id: UUID(), number: 2, backend: "MLX")
        latest.reasoningBudget = 8192; latest.reasoningTokens = 10
        let run = GenerationRunMetrics(.init(runID: UUID(), threadID: UUID(), passes: [old, latest]))
        let saved = try JSONDecoder().decode(GenerationRunMetrics.self, from: JSONEncoder().encode(run))
        let rows = GenerationMetricsPresentation.visibleRows(saved.passes[0])
        XCTAssertEqual(rows.first { $0.id == "limit" }?.value, String(localized: "\(1536.formatted()) tokens · reached"))
        XCTAssertEqual(GenerationMetricsPresentation.visibleRows(saved.passes[1]).first { $0.id == "limit" }?.value,
                       String(localized: "\(8192.formatted()) tokens · not reached"))
        XCTAssertTrue(rows.contains { $0.id == "new" && $0.value.contains("12.50 s") })
        for id in ["step", "reasoning", "answer", "tools", "memoryWait"] { XCTAssertTrue(rows.contains { $0.id == id }, id) }
        let unknown = GenerationPassMetrics(.init(id: UUID(), number: 3, backend: "Other"))
        XCTAssertTrue(GenerationMetricsPresentation.visibleRows(unknown).isEmpty)
        old.prefillSeconds = .nan; old.wallTime = nil; old.reasoningTokens = nil; old.reasoningSeconds = .infinity; old.answerSeconds = -1
        let invalid = GenerationMetricsPresentation.visibleRows(GenerationPassMetrics(old))
        XCTAssertFalse(invalid.contains { ["step", "tools", "memoryWait", "reasoning", "answer"].contains($0.id) })
        XCTAssertFalse(invalid.contains { $0.value.contains("—") || $0.value.contains("nan") })
    }

    @MainActor func testQ5ReasonedLabelsAndSavedMessageReceipts() throws {
        var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX")
        pass.reasoningBudget = 1536; pass.reasoningTokens = 1550; pass.reasoningCutAtToken = 1536
        let receipt = ReasoningLimitReceipt(GenerationPassMetrics(pass))
        let message = StoredMessage(role: "assistant", content: "<think>Saved thought</think>")
        message.reasoningLimitData = try JSONEncoder().encode([receipt])
        let snapshot = try XCTUnwrap(MessageDisplaySnapshot(message))
        typealias Phase = AgentUXPresentationPolicy.ThinkingPhase
        XCTAssertEqual(Phase.reasoned.label(receipts: snapshot.reasoningLimitReceipts), String(localized: "Reasoned") + " · " + String(localized: "cut at \(1536.formatted())"))
        XCTAssertEqual(Phase.reasoned.label(receipts: []), String(localized: "Reasoned"))
        XCTAssertEqual(Phase.stopped.label(receipts: [receipt]), String(localized: "Stopped"))
        let tool = StoredMessage(role: "tool", content: "Result")
        tool.toolName = "read_file"
        let items = ConversationTimeline.items(from: [StoredMessage(role: "user", content: "Question"), message, tool])
        let reasoning = items.filter { $0.assistantPresentation == .thinkingOnly }
        XCTAssertEqual(WorkTracePresentationPolicy.folds(items: reasoning, isLive: false).first?.summary,
                       Phase.reasoned.label(receipts: [receipt]))
        let folds = WorkTracePresentationPolicy.folds(items: items, isLive: false)
        XCTAssertEqual(folds.first?.summary, String(localized: "Reasoned, called 1 tool") + " · " + String(localized: "cut at \(1536.formatted())"))
        let secondTool = StoredMessage(role: "tool", content: "Second result")
        secondTool.toolName = "read_file"
        let moreItems = ConversationTimeline.items(from: [StoredMessage(role: "user", content: "Question"), message, tool, secondTool])
        XCTAssertEqual(WorkTracePresentationPolicy.folds(items: moreItems, isLive: false).first?.summary,
                       String(localized: "Reasoned, called \(2) tools") + " · " + String(localized: "cut at \(1536.formatted())"))
        XCTAssertEqual(message.chatHistoryContent, message.content)
    }

    @MainActor func testQ5ReasoningReceiptSurvivesStoreReopening() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent("q5-receipt-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("chats.store")
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
        let id = recorder.begin(backend: "MLX")
        recorder.update(id) { $0.reasoningBudget = 1536; $0.reasoningTokens = 1550 }
        var receipt: ReasoningLimitReceipt?
        do {
            let store = try ChatStore(localStoreURL: url)
            defer { try? store.shutdown() }
            let thread = try store.createThread(mode: .local)
            let message = StoredMessage(role: "assistant", content: "<think>Saved</think>Partial answer")
            thread.modelContext?.insert(message); message.thread = thread; thread.messages.append(message)
            let controller = ChatController(persistence: store.persistence)
            controller.persistReasoningReceipt(passID: id, recorder: recorder, message: message, onlyIfCut: true)
            XCTAssertNil(message.reasoningLimitData, "Natural reasoning never acquires a cut receipt")
            recorder.update(id) { $0.reasoningCutAtToken = 1536 }
            controller.persistReasoningReceipt(passID: id, recorder: recorder, message: message, onlyIfCut: true)
            let data = try XCTUnwrap(message.reasoningLimitData)
            receipt = try XCTUnwrap(message.reasoningLimitReceipts.first)
            controller.persistReasoningReceipt(passID: id, recorder: recorder, message: message, onlyIfCut: true)
            XCTAssertEqual(message.reasoningLimitData, data, "Repeated stream checkpoints do not duplicate receipts")
            XCTAssertNil(controller.ownedMutationFailure)
            try store.saveLocalChanges()
        }
        let store = try ChatStore(localStoreURL: url)
        defer { try? store.shutdown() }
        let thread = try XCTUnwrap(store.threads.first)
        let message = try XCTUnwrap(thread.messages.first)
        XCTAssertEqual(message.reasoningLimitReceipts, [try XCTUnwrap(receipt)])
        XCTAssertEqual(ReasoningLimitReceipt.cutCaption(message.reasoningLimitReceipts), String(localized: "cut at \(1536.formatted())"))
        XCTAssertEqual(message.chatHistoryContent, "<think>Saved</think>Partial answer")
    }

    @MainActor func testQ5PreBudgetPayloadDecodesWithoutInventingLimitOrTimes() throws {
        let data = Data("""
        {"version":1,"runID":"00000000-0000-0000-0000-000000000001","passes":[
        {"id":"00000000-0000-0000-0000-000000000002","number":1,"backend":"MLX","reasoningTokens":2000,"completed":true}]}
        """.utf8)
        let pass = try XCTUnwrap(JSONDecoder().decode(GenerationRunMetrics.self, from: data).passes.first)
        XCTAssertNil(pass.reasoningBudget); XCTAssertNil(pass.reasoningCutAtToken)
        let rows = GenerationMetricsPresentation.visibleRows(pass)
        XCTAssertFalse(rows.contains { ["limit", "step", "memoryWait", "new", "tools"].contains($0.id) })
    }

    private struct LongAgentContext: Sendable {
        let messages: [(role: String, text: String)]
        let hints: [ContextInputAttribution]
        let system: String
        let tools: String
        let rendered: String
        let withoutTools: String
        let withoutReasoning: String
        let reasoningTokens: Int
        let resultTokens: Int

        // One token per word's space delimiter is additive across sections,
        // isolating attribution from tokenizer-boundary reconciliation.
        static func tokens(_ text: String) -> Int { text.utf8.reduce(0) { $0 + ($1 == 32 ? 1 : 0) } }

        init(passes: Int, retention: Int) {
            // About 40K deterministic word tokens / 170 KiB on pass 31 and 100.
            // Qwen keeps tool-turn reasoning after the latest user message;
            // retention also exercises templates keeping all or none of it.
            func body(_ tag: String, _ size: Int) -> String {
                "\(tag) " + String(repeating: "word ", count: size - 1)
            }
            system = body("SYSTEM", 1_134)
            tools = #"[{"type":"function", "function":{"name":"read_file", "parameters":{"type":"object", "properties":{"path":{"type":"string"}}}}}, {"type":"function", "function":{"name":"write_file", "parameters":{"type":"object", "properties":{"path":{"type":"string"}, "content":{"type":"string"}}}}}, {"type":"function", "function":{"name":"run_command", "parameters":{"type":"object", "properties":{"command":{"type":"string"}}}}}] "#
            var input: [(role: String, text: String)] = [("system", system), ("user", body("REQUEST", 80))]
            var attributions: [ContextInputAttribution] = []
            var rendered = "<|im_start|>system\n \(system)<tools> \(tools)</tools> <|im_end|>\n <|im_start|>user\n \(input[1].text)<|im_end|>\n "
            var stripped = rendered
            var reasoning = 0, results = 0
            for step in 1...passes {
                if step == passes / 2 + 1 {
                    let followup = "Continue with the implementation and tests. "
                    input.append(("user", followup))
                    let row = "<|im_start|>user\n \(followup)<|im_end|>\n "
                    rendered += row; stripped += row
                }
                let thought = body("THOUGHT-\(step)", max(16, 10_850 / max(passes, 31))).trimmingCharacters(in: .whitespaces)
                let call = "<tool_call> {\"name\":\"read_file\",\"arguments\":{\"path\":\"Sources/Step\(step).swift\"}} </tool_call> "
                    + "<tool_call> {\"name\":\"write_file\",\"arguments\":{\"path\":\"Tests/Step\(step).swift\",\"content\":\"// fixture test\"}} </tool_call> "
                    + "<tool_call> {\"name\":\"run_command\",\"arguments\":{\"command\":\"swift test\"}} </tool_call> "
                input.append(("assistant", ToolTurnReasoningCarrier.wrap(thought, content: "<think>\(thought)</think> " + call)))
                let keep = retention == 0 || (retention > 0 && step > passes / 2)
                let prefix = "<|im_start|>assistant\n <think> "
                rendered += prefix + (keep ? thought : "") + "</think> " + call + "<|im_end|>\n "
                stripped += prefix + "</think> " + call + "<|im_end|>\n "
                if keep { reasoning += Self.tokens(thought) }
                for tool in 1...3 {
                    let result = body("RESULT-\(step)-\(tool)", max(16, 27_900 / (max(passes, 31) * 3)))
                    input.append(("tool", result))
                    attributions.append(.init(text: result, kind: .observations, source: .tool, role: "tool"))
                    let row = "<|im_start|>tool\n \(result)<|im_end|>\n "
                    rendered += row; stripped += row; results += Self.tokens(result)
                }
            }
            let suffix = "<|im_start|>assistant\n <think> "
            self.messages = input; self.hints = attributions
            self.rendered = rendered + suffix
            self.withoutTools = (rendered + suffix).replacingOccurrences(of: "<tools> \(tools)</tools> ", with: "")
            self.withoutReasoning = stripped + suffix
            self.reasoningTokens = reasoning; self.resultTokens = results
        }
    }

    func testQ3LongAgentTranscriptKeepsSystemPromptStable() async throws {
        for passes in [5, 31, 100] {
            for retention in [-1, 0, 1] {
                let fixture = LongAgentContext(passes: passes, retention: retention)
                let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
                var id = recorder.begin(backend: "MLX")
                for _ in 1..<passes { id = recorder.begin(backend: "MLX") }
                recorder.attribute(fixture.hints)
                recorder.capture(id, messages: fixture.messages, toolsJSON: fixture.tools)
                let snippets = recorder.tokenSnippetsForWorker(id)
                print("Q3_REPRO passes=\(passes) retention=\(retention) snippets=\(snippets.count) bytes=\(fixture.rendered.utf8.count) tokens=\(LongAgentContext.tokens(fixture.rendered))")
                recorder.capture(id, messages: fixture.messages, toolsJSON: fixture.tools)
                recorder.measureRendered(id, text: fixture.rendered, tokens: LongAgentContext.tokens(fixture.rendered),
                    withoutTools: { fixture.withoutTools }, withoutReasoning: { fixture.withoutReasoning },
                    hasTools: true, encode: { LongAgentContext.tokens($0) })
                recorder.startMeasurement(id)
                for _ in 0..<1_000 {
                    if recorder.snapshot.passes.last?.tokenBreakdown != nil { break }
                    try await Task.sleep(for: .milliseconds(5))
                }
                let measured = try XCTUnwrap(recorder.snapshot.passes.last?.tokenBreakdown)
                recorder.cancelMeasurements()
                let label = "passes=\(passes), retention=\(retention)"
                XCTAssertEqual(measured.counts[.system], LongAgentContext.tokens(fixture.system), label)
                XCTAssertEqual(measured.counts[.reasoning] ?? 0, fixture.reasoningTokens, label)
                XCTAssertEqual(measured.counts[.results], fixture.resultTokens, label)
                XCTAssertEqual(measured.total, LongAgentContext.tokens(fixture.rendered), label)
                XCTAssertFalse(measured.approximate, label)
            }
        }
    }

    func testQ3OtherOwnsTemplateMarkupOverheadAndUnlocatedBytes() async throws {
        let measured = await Task.detached {
            ContextTokenMeasurement.measure(rendered: "<system>SYS</system>|unknown|<user>SYS</user>", promptTokens: 45,
                withoutTools: nil, snippets: [
                    .init(text: "SYS", category: .system, messageIndex: 0),
                    .init(text: "SYS", category: .messages, messageIndex: 1)], encode: { $0.utf8.count })
        }.value
        let result = try XCTUnwrap(measured)
        XCTAssertEqual(result.counts[.system], 3, "Repeated user text cannot enlarge the located system container")
        XCTAssertEqual(result.counts[.messages], 3)
        XCTAssertEqual(result.counts[.other], 39)
        XCTAssertFalse(result.approximate)
        let overhead = result.addingSystemOverhead(7)
        XCTAssertEqual(overhead.counts[.system], 3)
        XCTAssertEqual(overhead.counts[.other], 46)
        XCTAssertEqual(overhead.total, 52)
        XCTAssertFalse(overhead.approximate)
        XCTAssertEqual(ContextTokenMeasurement.reconcile([:], total: 8), [.other: 8])
    }

    func testQ3StandaloneHintsArePrioritizedBeforeTheBoundAndDiscloseOmissions() async throws {
        var snippets = Array(repeating: ContextTokenSnippet(text: "absent", category: .messages), count: 256)
        snippets.append(.init(text: "GUIDE", category: .skills, priority: 3))
        let input = snippets
        let measured = await Task.detached {
            ContextTokenMeasurement.measure(rendered: "GUIDE|unknown", promptTokens: 13,
                withoutTools: nil, snippets: input, encode: { $0.utf8.count })
        }.value
        let result = try XCTUnwrap(measured)
        XCTAssertEqual(result.counts[.skills], 5)
        XCTAssertEqual(result.counts[.other], 8)
        XCTAssertNil(result.counts[.system])
        XCTAssertTrue(result.approximate)
    }

    func testQ3CounterfactualLimitAloneDoesNotMakeLocatedPlainTextApproximate() async throws {
        let text = String(repeating: "x", count: ContextTokenMeasurement.maximumCounterfactualBytes + 1)
        let result = await Task.detached {
            ContextTokenMeasurement.measure(rendered: text, promptTokens: text.utf8.count,
                withoutTools: nil, snippets: [.init(text: text, category: .messages, messageIndex: 0)],
                encode: { $0.utf8.count })
        }.value
        XCTAssertEqual(result?.counts, [.messages: text.utf8.count])
        XCTAssertEqual(result?.approximate, false)
    }

    func testQ3CaptureBoundsContainersWithoutLosingWholeTranscriptReceipts() {
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
        let id = recorder.begin(backend: "MLX")
        recorder.capture(id, messages: Array(repeating: ("user", "payload"), count: 6_000), toolsJSON: nil)
        let snippets = recorder.tokenSnippetsForWorker(id)
        XCTAssertEqual(snippets.count, ContextTokenMeasurement.maximumRanges + 1)
        XCTAssertEqual(snippets.last?.messageIndex, ContextTokenMeasurement.maximumRanges,
                       "The extra container discloses truncation instead of silently claiming an exact allocation")
        XCTAssertEqual(recorder.snapshot.passes.last?.sentBytes, 6_000 * "payload".utf8.count)
    }

    func testQ3LocatedContainerCanEncloseToolDefinitionsAndRetainedThoughts() async throws {
        let result = await Task.detached {
            ContextTokenMeasurement.measure(rendered: "SYS<tools>schema</tools>|<think>thought</think>answer", promptTokens: 53,
                withoutTools: "SYS|<think>thought</think>answer", snippets: [
                    .init(text: "SYS<tools>schema</tools>", category: .system, messageIndex: 0),
                    .init(text: "<think>thought</think>answer", category: .messages, messageIndex: 1),
                    .init(text: "thought", category: .reasoning, priority: 5, messageIndex: 1)],
                withoutReasoning: { "SYS<tools>schema</tools>|<think></think>answer" }, encode: { $0.utf8.count })
        }.value
        XCTAssertEqual(result?.counts[.system], 3)
        XCTAssertEqual(result?.counts[.tools], 21)
        XCTAssertEqual(result?.counts[.reasoning], 7)
    }

    @MainActor
    func testQ3OldSavedContextAndGenerationMetricsStillDecodeAndDisplay() async throws {
        let run = "00000000-0000-0000-0000-000000000001", thread = "00000000-0000-0000-0000-000000000002"
        let pass = "00000000-0000-0000-0000-000000000003"
        // Literal pre-Other payloads, rather than re-encoding the current types.
        let oldContext = Data("""
        {"runID":"\(run)","threadID":"\(thread)","omittedPasses":0,"passes":[
          {"id":"\(pass)","number":31,"backend":"MLX","blocks":[],"cache":"fresh",
           "prepared":true,"completed":true,"cachedPrefixNotObserved":false,"mediaCount":0,"promptTokens":1200,
           "tokenBreakdown":{"counts":["system",1134,"messages",66],"renderedTokens":1200,
             "approximate":false,"boundaryAdjustment":0,"usesEngineScaledCount":false}}]}
        """.utf8)
        let oldMetrics = Data("""
        {"version":1,"runID":"\(run)","passes":[{"id":"\(pass)","number":31,"backend":"MLX",
          "promptTokens":1200,"completed":true}]}
        """.utf8)
        let record = AgentRunRecord(goal: "Old runtime receipt")
        record.generationMetricsData = oldMetrics
        let cache = SavedContextPresentation(), contextID = UUID(), metricsID = record.id
        _ = cache.values(id: contextID, data: oldContext)
        _ = cache.values(id: metricsID, data: record.generationMetricsData, metricsOnly: true)
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while (cache.values(id: contextID, data: oldContext).0 == nil ||
               cache.values(id: metricsID, data: record.generationMetricsData, metricsOnly: true).1 == nil), ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        let saved = try XCTUnwrap(cache.values(id: contextID, data: oldContext).0)
        XCTAssertEqual(saved.passes.last?.tokenBreakdown?.counts, [.system: 1134, .messages: 66])
        XCTAssertEqual(cache.values(id: metricsID, data: record.generationMetricsData, metricsOnly: true).1?.passes.last?.promptTokens, 1200)
        XCTAssertEqual(cache.values(id: metricsID, data: record.generationMetricsData, metricsOnly: true).1?.passes.last?.number, 31)
        var updated = saved
        updated.passes[0].tokenBreakdown = updated.passes[0].tokenBreakdown?.addingSystemOverhead(12)
        let roundtrip = try JSONDecoder().decode(ContextRunInspection.self, from: JSONEncoder().encode(updated))
        XCTAssertEqual(roundtrip.passes[0].tokenBreakdown?.counts[.other], 12)
    }

    func testSnapshotCachesTargetParsingUntilHeaderChanges() {
        let progress = GenerationTokenProgress()
        progress.recordToken(decoded: #"<llmini_tool_call>{"name":"write_file","arguments":{"path":"Tests.swift""#)
        progress.flushTargetParserForTesting()
        XCTAssertEqual(progress.snapshot.target, "Tests.swift")
        let count = progress.targetParseCount
        for _ in 0..<100 { XCTAssertEqual(progress.snapshot.target, "Tests.swift") }
        XCTAssertEqual(progress.targetParseCount, count)
        progress.recordToken(decoded: #", "content":""#)
        progress.flushTargetParserForTesting()
        XCTAssertEqual(progress.snapshot.target, "Tests.swift")
        XCTAssertEqual(progress.targetParseCount, count + 1)
    }

    func testPromptProgressCountsOnlyTheUncachedSuffixAndNeverShowsCompletion() {
        let progress = PromptProcessingProgress()
        let promptTokens = 10_000, reusedTokens = 8_000
        progress.record(processedTokens: 840, totalTokens: promptTokens - reusedTokens, now: 0)
        XCTAssertEqual(progress.percentage(at: 0), 42)
        progress.record(processedTokens: 1_999, totalTokens: 2_000, now: 1)
        XCTAssertEqual(progress.percentage(at: 1), 99)
        progress.record(processedTokens: 2_000, totalTokens: 2_000, now: 1.01)
        XCTAssertNil(progress.percentage(at: 1.01), "Completion clears immediately; there is no 100% state")
        progress.record(processedTokens: 1, totalTokens: 100, now: 2)
        XCTAssertNil(progress.percentage(at: 2), "A late callback cannot revive a finished pass")
    }

    func testPromptProgressCoalescesTheLatestMeasurementAndNeverRegresses() {
        let progress = PromptProcessingProgress()
        progress.record(processedTokens: 0, totalTokens: 100, now: 0)
        progress.record(processedTokens: 10, totalTokens: 100, now: 0.05)
        progress.record(processedTokens: 42, totalTokens: 100, now: 0.1)
        progress.record(processedTokens: 20, totalTokens: 100, now: 0.2)
        XCTAssertEqual(progress.percentage(at: 0.24), 0)
        XCTAssertEqual(progress.percentage(at: 0.25), 42, "The UI flushes the latest value even while the next batch is busy")
        progress.record(processedTokens: 30, totalTokens: 100, now: 0.5)
        XCTAssertEqual(progress.percentage(at: 0.5), 42)
        progress.record(processedTokens: 70, totalTokens: 100, now: 0.51)
        XCTAssertEqual(progress.percentage(at: 0.51), 70)
        progress.record(processedTokens: 90, totalTokens: 100, now: 0.52)
        XCTAssertEqual(progress.percentage(at: 0.75), 70)
        XCTAssertEqual(progress.percentage(at: 0.76), 90)
        progress.finish()
        XCTAssertNil(progress.percentage(at: 0.76))
    }

    func testUnknownEmptyAndInvalidPromptProgressStaysIndeterminate() {
        let progress = PromptProcessingProgress()
        XCTAssertNil(progress.percentage(at: 0))
        for (processed, total) in [(0, 0), (0, -1), (-1, 10), (11, 10)] {
            progress.record(processedTokens: processed, totalTokens: total, now: 0)
            XCTAssertNil(progress.percentage(at: 0))
        }
        progress.record(processedTokens: 1, totalTokens: 10, now: .nan)
        XCTAssertNil(progress.percentage(at: 0))
        progress.record(processedTokens: 29, totalTokens: 100, now: 0)
        XCTAssertEqual(progress.percentage(at: 0), 29)
        progress.record(processedTokens: Int.max - 1, totalTokens: Int.max, now: 1)
        XCTAssertEqual(progress.percentage(at: 1), 99)
    }

    func testLivePromptStatusReplacesOnlyAMeasuredPrefill() {
        let fallback = RunActivityState.text("Reading context…")
        XCTAssertEqual(AgentActivityPresentationPolicy.liveLabel(fallback, promptPercentage: 42),
            String(localized: "Processing prompt \(42)%"))
        XCTAssertEqual(AgentActivityPresentationPolicy.liveLabel(fallback, promptPercentage: 0),
            String(localized: "Processing prompt \(0)%"))
        for percentage in [nil, -1, 100] as [Int?] {
            XCTAssertEqual(AgentActivityPresentationPolicy.liveLabel(fallback, promptPercentage: percentage),
                AgentActivityPresentationPolicy.displayLabel(fallback))
        }
    }

    func testConcurrentMemoryDiagnosticFlushPreservesOrderAndJoinsCancelledCaller() async throws {
        let probe = MemoryDiagnosticDeliveryProbe()
        let diagnostics = AgentPromptCachePassDiagnostics(sink: { line in await probe.accept(line) })
        diagnostics.record("Memory waiting")
        let waiting = Task { await diagnostics.flush() }
        for _ in 0..<1_000 {
            if await probe.waitingStarted { break }
            try await Task.sleep(for: .milliseconds(1))
        }
        let started = await probe.waitingStarted
        XCTAssertTrue(started)
        diagnostics.record("Memory resumed")
        let resumed = Task {
            await diagnostics.flush()
            await probe.returnedFromSecondFlush()
        }
        // Give the second owner an opportunity to enter while the first sink
        // is deliberately suspended. Cancellation must not abandon its join.
        try await Task.sleep(for: .milliseconds(25))
        resumed.cancel()
        let prematureReturn = await probe.secondFlushReturned
        let prematureDelivery = await probe.delivered
        XCTAssertFalse(prematureReturn)
        XCTAssertTrue(prematureDelivery.isEmpty)
        await probe.releaseWaiting()
        await waiting.value
        await resumed.value
        let delivered = await probe.delivered
        let returned = await probe.secondFlushReturned
        XCTAssertEqual(delivered, ["Memory waiting", "Memory resumed"])
        XCTAssertTrue(returned)
        XCTAssertTrue(diagnostics.take().isEmpty)
    }

    func testMemoryWaitingOverridesEarlierPromptPercentageAndTokenChannel() {
        let waiting = RunActivityState.waitingForMemory
        for channel in [GenerationTokenProgress.Channel.reasoning, .answer, .tool("write_file")] {
            let previous = GenerationTokenProgress.Snapshot(channel: channel, lastEventAt: 1)
            for percentage in [nil, 42] as [Int?] {
                XCTAssertEqual(AgentActivityPresentationPolicy.liveLabel(waiting,
                    promptPercentage: percentage, streamActivity: previous),
                    AgentActivityPresentationPolicy.displayLabel(waiting))
            }
        }
    }

    @MainActor
    func testPromptProgressBelongsToCurrentThreadAndPassAndEndsWithGeneration() async {
        let root = TestFixtureDirectory.root.appendingPathComponent("PromptProgress-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        let threadID = UUID()
        engine.beginContextInspection(runID: UUID(), threadID: threadID)
        _ = engine.beginInspectionPass(backend: "fixture")
        let previous = engine.livePromptProcessingProgress
        previous.record(processedTokens: 42, totalTokens: 100)
        XCTAssertEqual(engine.promptProcessingPercentage(for: threadID), 42)
        XCTAssertNil(engine.promptProcessingPercentage(for: UUID()))
        _ = engine.beginInspectionPass(backend: "fixture")
        XCTAssertNil(engine.promptProcessingPercentage(for: threadID))
        previous.record(processedTokens: 90, totalTokens: 100)
        XCTAssertNil(engine.promptProcessingPercentage(for: threadID))
        engine.livePromptProcessingProgress.record(processedTokens: 10, totalTokens: 100)
        await engine.generationFinished()
        XCTAssertNil(engine.promptProcessingPercentage(for: threadID))
        engine.contextInspection = nil
    }

    @MainActor
    func testGenerationSpeedBelongsToCurrentPassAndThreadAndExpires() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("Speed-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        engine._installGGUFTestingRuntime { _, _, _, _ in AsyncThrowingStream { $0.finish() } }
        let threadID = UUID()
        engine.beginContextInspection(runID: UUID(), threadID: threadID)
        _ = try engine.ggufStream(messages: [], temperature: 0, topP: 1, maximumOutputTokens: 128)
        engine.lastTokensPerSecond = 12
        let sample = try XCTUnwrap(engine.generationSpeedSample)
        XCTAssertEqual(engine.generationSpeed(for: threadID), 12)
        XCTAssertNil(engine.generationSpeed(for: UUID()))
        XCTAssertNil(engine.generationSpeed(for: threadID, now: sample.measuredAtUptime + 6))
        XCTAssertNil(engine.generationSpeed(for: threadID, now: sample.measuredAtUptime - 1))

        _ = engine.beginInspectionPass(backend: "MLX")
        XCTAssertNil(engine.generationSpeed(for: threadID), "Preparing the next pass must clear the previous rate immediately")
        engine.lastTokensPerSecond = 8
        XCTAssertNotEqual(engine.generationSpeedSample?.passID, sample.passID)
        engine.beginContextInspection(runID: UUID(), threadID: UUID())
        XCTAssertNil(engine.generationSpeed(for: threadID))
        let chat = ChatThread(); chat.contextTokens = 777
        engine.beginContextInspection(runID: UUID(), threadID: chat.runtimeDescriptor.identity.threadID)
        let measured = try XCTUnwrap(engine.beginInspectionPass(backend: "MLX"))
        measured.recorder.update(measured.id) { $0.promptTokens = 199; $0.prepared = true }
        for _ in 0..<3 { measured.recorder.recordToken(measured.id, reasoning: true, seconds: 0.25) }
        engine.lastTokensPerSecond = 12
        let readings = RuntimeMetricPresentation.readings(thread: chat, engine: engine)
        XCTAssertEqual(readings.contextUsed, 777, "Ordinary Chat retains its current-session KV counter")
        XCTAssertEqual(readings.tokensPerSecond, 12, "Ordinary Chat retains its scoped fresh speed sample")
        XCTAssertEqual(GenerationMetricsPresentation.metrics(thread: chat, engine: engine)?.passes.last?.tokensPerSecond, 4)
        engine.contextInspection = nil
    }

    @MainActor
    func testAgentContextUsesLatestMeasuredPassLiveAndAfterRestoring() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("AgentContext-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        let thread = ChatThread(); thread.agentMode = true
        engine.beginContextInspection(runID: UUID(), threadID: thread.runtimeIdentity.threadID)
        let pass = try XCTUnwrap(engine.beginInspectionPass(backend: "MLX"))
        pass.recorder.update(pass.id) { $0.promptTokens = 2591; $0.generationTokens = 54; $0.prepared = true }
        XCTAssertEqual(RuntimeMetricPresentation.readings(thread: thread, engine: engine).contextUsed, 2645)
        pass.recorder.update(pass.id) { $0.generationTokens = 60 }
        XCTAssertEqual(RuntimeMetricPresentation.readings(thread: thread, engine: engine).contextUsed, 2651)
        _ = engine.beginInspectionPass(backend: "MLX")
        XCTAssertEqual(RuntimeMetricPresentation.readings(thread: thread, engine: engine).contextUsed, 2651)
        thread.contextInspectionData = try JSONEncoder().encode(pass.recorder.snapshot)
        engine.contextInspection = nil
        for _ in 0..<100 {
            if RuntimeMetricPresentation.readings(thread: thread, engine: engine).contextUsed == 2651 { break }
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertEqual(RuntimeMetricPresentation.readings(thread: thread, engine: engine).contextUsed, 2651)
        let other = ChatThread(); other.agentMode = true
        XCTAssertEqual(RuntimeMetricPresentation.readings(thread: other, engine: engine).contextUsed, 0)
        thread.agentMode = false; thread.contextTokens = 777
        XCTAssertEqual(RuntimeMetricPresentation.readings(thread: thread, engine: engine).contextUsed, 777)
    }

    @MainActor
    func testUnscopedOrInvalidRateCannotBecomeAnActiveSample() {
        let root = TestFixtureDirectory.root.appendingPathComponent("Speed-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        engine.lastTokensPerSecond = 40
        XCTAssertNil(engine.generationSpeedSample)
        engine.beginContextInspection(runID: UUID(), threadID: UUID())
        _ = engine.beginInspectionPass(backend: "fixture")
        for invalid in [Double.nan, Double.infinity, 0, -1] {
            engine.lastTokensPerSecond = invalid
            XCTAssertNil(engine.generationSpeedSample)
        }
        engine.contextInspection = nil
    }

    func testGenerationMeasurementsKeepEveryPassWithoutContentOrHashes() async throws {
        let recorder = recorder()
        let secret = "private project /Users/example/source.swift"
        for _ in 0..<40 {
            let id = recorder.begin(backend: "MLX")
            recorder.capture(id, messages: [("user", secret)], toolsJSON: nil)
            recorder.update(id) {
                $0.promptTokens = 100; $0.reusedTokens = 60; $0.evaluatedTokens = 40
                $0.prefillSeconds = 0.25; $0.draftedTokens = 8; $0.acceptedTokens = 6
            }
            recorder.recordToken(id, reasoning: true, seconds: 0.1)
            recorder.recordToken(id, reasoning: false, seconds: 0.2)
            recorder.recordToolExecution(seconds: 0.5, passID: id)
        }
        await recorder.evidenceArchive.flush()
        let metrics = GenerationRunMetrics(recorder.snapshot)
        XCTAssertEqual(metrics.totalPassCount, 40)
        XCTAssertEqual(metrics.passes.count, 32)
        XCTAssertEqual(recorder.snapshot.passes.count, 32)
        let firstPage = try await metrics.page(offset: 0)
        let first = try XCTUnwrap(firstPage.first)
        XCTAssertEqual(first.reasoningTokens, 1)
        XCTAssertEqual(first.answerAndToolTokens, 1)
        XCTAssertEqual(first.reasoningSeconds, 0.1)
        XCTAssertEqual(first.answerAndToolSeconds, 0.2)
        XCTAssertEqual(first.toolExecutionSeconds, 0.5)
        XCTAssertEqual(first.cachedTokens, 60)
        XCTAssertEqual(first.newTokens, 40)
        XCTAssertEqual(first.draftedTokens, 8)
        XCTAssertEqual(first.acceptedTokens, 6)
        let data = try JSONEncoder().encode(metrics)
        let text = String(decoding: data, as: UTF8.self)
        XCTAssertFalse(text.contains(secret))
        XCTAssertFalse(text.contains(ContextInspectionRecorder.digest(secret)))
        XCTAssertFalse(text.contains("threadID"))
        XCTAssertEqual(try JSONDecoder().decode(GenerationRunMetrics.self, from: data), metrics)
    }

    func testExcludedEOSAndInvalidTimingCannotInflatePhaseCounters() throws {
        let recorder = recorder(), id = recorder.begin(backend: "GGUF")
        recorder.recordToken(id, reasoning: true, seconds: 0.3)
        recorder.recordToken(id, reasoning: false, seconds: 0.2)
        recorder.discardToken(id, reasoning: false, seconds: 0.2)
        recorder.recordToken(id, reasoning: true, seconds: .nan)
        recorder.recordToolExecution(seconds: -1, passID: id)
        let measured = try XCTUnwrap(GenerationRunMetrics(recorder.snapshot).passes.first)
        XCTAssertEqual(measured.generationTokens, 1)
        XCTAssertEqual(measured.reasoningTokens, 1)
        XCTAssertEqual(measured.answerAndToolTokens, 0)
        XCTAssertEqual(measured.answerAndToolSeconds, 0)
        XCTAssertNil(measured.toolExecutionSeconds)
    }

    func testDiagnosticsWritesOnlyTheRunNumericAllowlist() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("Metrics-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let recorder = recorder(), id = recorder.begin(backend: "private model path")
        recorder.capture(id, messages: [("user", "private instructions")], toolsJSON: "private tool schema")
        let metrics = GenerationRunMetrics(recorder.snapshot)
        try GenerationMetricsDiagnostics.write(metrics, directory: root)
        let files = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
        XCTAssertEqual(files.count, 1)
        let data = try Data(contentsOf: XCTUnwrap(files.first))
        let text = String(decoding: data, as: UTF8.self)
        XCTAssertFalse(text.contains("private"))
        XCTAssertFalse(text.contains("blocks"))
        XCTAssertEqual(try JSONDecoder().decode(GenerationRunMetrics.self, from: data), metrics)
    }

    func testLegacyContextInspectionDecodesWithUnknownPhaseMeasurements() throws {
        let recorder = recorder(), id = recorder.begin(backend: "MLX")
        recorder.update(id) { $0.promptTokens = 10 }
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(recorder.snapshot)) as? [String: Any])
        object.removeValue(forKey: "generationMetrics")
        var legacyPasses = try XCTUnwrap(object["passes"] as? [[String: Any]])
        for index in legacyPasses.indices {
            for key in ["generationTokens", "reasoningTokens", "reasoningSeconds", "answerTokens", "answerSeconds", "decodeSeconds"] {
                legacyPasses[index].removeValue(forKey: key)
            }
        }
        object["passes"] = legacyPasses
        let restored = try JSONDecoder().decode(ContextRunInspection.self, from: JSONSerialization.data(withJSONObject: object))
        let metrics = GenerationRunMetrics(restored)
        XCTAssertEqual(metrics.passes.first?.promptTokens, 10)
        XCTAssertNil(metrics.passes.first?.reasoningTokens)
        XCTAssertNil(metrics.passes.first?.answerAndToolTokens)
        XCTAssertNil(metrics.passes.first?.tokensPerSecond)
        XCTAssertNil(metrics.passes.first?.cacheBreakAtToken)
        XCTAssertNil(metrics.passes.first?.memoryDecisions)
        XCTAssertNil(metrics.passes.first?.omittedMemoryDecisions)
    }

    func testMemoryDecisionReceiptsSurviveDetailedPassEvictionWithExplicitBoundsAndNoContent() async throws {
        let recorder = recorder(), first = recorder.begin(backend: "MLX")
        let snapshot = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 1_000, usedPhysicalBytes: 900,
            allocatorActiveBytes: 800, allocatorCacheBytes: 0, reserveBytes: 100,
            recommendedWorkingSetBytes: 850, processFootprintBytes: 850, pressure: .normal)
        for count in 0..<130 {
            recorder.recordMemoryDecision(first, .init(stage: count == 129 ? "private prompt" : "waiting",
                pendingTokens: 1, cacheTokens: count, effectiveKVBits: 8, snapshot: snapshot,
                demand: .init(additionalCacheBytes: 10, workspaceBytes: 100),
                decision: .insufficient(needed: 110, available: 50),
                recoveryActions: ["rechecked", "private owner path"]))
        }
        for _ in 0..<ContextRunInspection.maximumPasses { _ = recorder.begin(backend: "MLX") }
        XCTAssertFalse(recorder.snapshot.passes.contains { $0.id == first })
        await recorder.evidenceArchive.flush()
        let metrics = GenerationRunMetrics(recorder.snapshot)
        let page = try await metrics.page(offset: 0)
        let retained = try XCTUnwrap(page.first)
        XCTAssertEqual(retained.memoryDecisions?.count, 128)
        XCTAssertEqual(retained.omittedMemoryDecisions, 2)
        XCTAssertEqual(retained.memoryDecisions?.first?.cacheTokens, 2)
        XCTAssertEqual(retained.memoryDecisions?.last?.cacheTokens, 129)
        XCTAssertEqual(retained.memoryDecisions?.last?.stage, "unknown")
        XCTAssertEqual(retained.memoryDecisions?.last?.recoveryActions, ["rechecked"])
        let data = try JSONEncoder().encode(metrics)
        XCTAssertFalse(String(decoding: data, as: UTF8.self).contains("private"))
        XCTAssertEqual(try JSONDecoder().decode(GenerationRunMetrics.self, from: data), metrics)
    }

    func testReserveExhaustedStageIsShownByNameInsteadOfUnknown() throws {
        let recorder = recorder(), pass = recorder.begin(backend: "MLX")
        let snapshot = NativeMLXMemoryPlanner.Snapshot(physicalBytes: 1_000, usedPhysicalBytes: 900,
            allocatorActiveBytes: 800, allocatorCacheBytes: 0, reserveBytes: 100,
            recommendedWorkingSetBytes: 850, processFootprintBytes: 850, pressure: .normal)
        recorder.recordMemoryDecision(pass, .init(stage: "reserveExhausted", pendingTokens: 1, cacheTokens: 17_184,
            effectiveKVBits: 8, snapshot: snapshot, demand: .init(additionalCacheBytes: 10, workspaceBytes: 100),
            decision: .proceed, recoveryActions: []))
        let metrics = GenerationRunMetrics(recorder.snapshot)
        XCTAssertEqual(try XCTUnwrap(metrics.passes.first).memoryDecisions?.last?.stage, "reserveExhausted")
    }

    func testMeasuredBackendsShowZeroOutputDuringPrefillAndExactLiveRate() throws {
        for backend in ["MLX", "External MLX", "GGUF"] {
            let recorder = recorder(), id = recorder.begin(backend: backend)
            var measured = try XCTUnwrap(GenerationRunMetrics(recorder.snapshot).passes.last)
            XCTAssertEqual(measured.reasoningTokens, 0, backend)
            XCTAssertEqual(measured.answerAndToolTokens, 0, backend)
            XCTAssertEqual(measured.tokensPerSecond, 0, backend)
            recorder.recordToken(id, reasoning: true, seconds: 0.25)
            recorder.recordToken(id, reasoning: false, seconds: 0.25)
            measured = try XCTUnwrap(GenerationRunMetrics(recorder.snapshot).passes.last)
            XCTAssertEqual(measured.reasoningTokens, 1, backend)
            XCTAssertEqual(measured.answerAndToolTokens, 1, backend)
            XCTAssertEqual(measured.tokensPerSecond, 4, backend)
            recorder.discardToken(id, reasoning: false, seconds: 0.25)
            measured = try XCTUnwrap(GenerationRunMetrics(recorder.snapshot).passes.last)
            XCTAssertEqual(measured.generationTokens, 1, backend)
            XCTAssertEqual(measured.decodeSeconds, 0.25, backend)
            XCTAssertEqual(measured.tokensPerSecond, 4, backend)
        }
    }

    func testNativeProductionIteratorMeasuresBufferedReasoningAndToolTokensBeforeCompletion() async throws {
        let recorder = recorder(), id = recorder.begin(backend: "MLX")
        let tokenizer = MeasurementTokenizer()
        let iterator = ContextInspectionTokenIterator(ObservedFixtureIterator(),
            pass: .init(recorder: recorder, id: id),
            decodeToken: { tokenizer.decode(tokenIds: [$0]) }, renderedSuffix: "<think>")
        let (stream, task) = MLXLMCommon.generateTokenTask(promptTokenCount: 2,
            modelConfiguration: ModelConfiguration(id: "production-iterator-measurement"),
            tokenizer: tokenizer, iterator: iterator)
        for await _ in stream { }
        await task.value
        let measured = try XCTUnwrap(GenerationRunMetrics(recorder.snapshot).passes.last)
        XCTAssertEqual(measured.reasoningTokens, 2)
        XCTAssertEqual(measured.answerAndToolTokens, 1)
        XCTAssertEqual(measured.generationTokens, 3, "The excluded EOS must not inflate the displayed rate")
        XCTAssertEqual(measured.decodeSeconds, 0.75)
        XCTAssertEqual(measured.tokensPerSecond, 4)
        XCTAssertFalse(measured.completed, "Live counters must not depend on the consumer receiving Done")
    }

    @MainActor
    func testRuntimeMetricsKeepSavedSpeedButNewPassDoesNotInheritIt() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("SavedSpeed-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        let thread = ChatThread(title: "Measured run")
        let threadID = thread.runtimeDescriptor.identity.threadID
        engine.beginContextInspection(runID: UUID(), threadID: threadID)
        let pass = try XCTUnwrap(engine.beginInspectionPass(backend: "MLX"))
        pass.recorder.recordToken(pass.id, reasoning: true, seconds: 0.5)
        pass.recorder.update(pass.id) { $0.completed = true; $0.cacheBreakAtToken = 42 }
        let live = try XCTUnwrap(GenerationMetricsPresentation.metrics(thread: thread, engine: engine)?.passes.last)
        XCTAssertEqual(live.tokensPerSecond, 2)
        XCTAssertEqual(live.cacheBreakAtToken, 42)
        thread.contextInspectionData = try JSONEncoder().encode(pass.recorder.snapshot)
        engine.contextInspection = nil
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while GenerationMetricsPresentation.metrics(thread: thread, engine: engine) == nil, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        XCTAssertEqual(GenerationMetricsPresentation.metrics(thread: thread, engine: engine)?.passes.last?.tokensPerSecond, 2)
        engine.beginContextInspection(runID: UUID(), threadID: threadID)
        _ = engine.beginInspectionPass(backend: "GGUF")
        XCTAssertEqual(GenerationMetricsPresentation.metrics(thread: thread, engine: engine)?.passes.last?.tokensPerSecond, 0)
        XCTAssertNil(GenerationMetricsPresentation.metrics(thread: ChatThread(title: "Other"), engine: engine))
        engine.contextInspection = nil
    }

    func testExternalWorkerTokenTimingFieldsAreOptionalAndNumeric() throws {
        let modern = Data(#"{"event":"token","text":"<think>wait","token_seconds":0.125,"reasoning_prefix":"<think>"}"#.utf8)
        let message = try JSONDecoder().decode(ExternalMLXEngine.WorkerMessage.self, from: modern)
        XCTAssertEqual(message.tokenSeconds, 0.125)
        XCTAssertEqual(message.reasoningPrefix, "<think>")
        let old = try JSONDecoder().decode(ExternalMLXEngine.WorkerMessage.self,
            from: Data(#"{"event":"token","text":"legacy"}"#.utf8))
        XCTAssertNil(old.tokenSeconds)
    }

    func testPassiveRawProducerObserverCountsReasoningAndAnswerWithoutEOS() async throws {
        let recorder = recorder(), id = recorder.begin(backend: "MLX", cache: .reused)
        let observation = GenerationInspectionObserver(pass: .init(recorder: recorder, id: id))
        let iterator = ObservedFixtureIterator(generationObserver: { observation.observe($0) })
        let (stream, task) = MLXLMCommon.generateTokenTask(promptTokenCount: 2,
            modelConfiguration: ModelConfiguration(id: "numeric-observer-fixture"),
            tokenizer: MeasurementTokenizer(), iterator: iterator)
        var output: [Int] = []
        for await event in stream {
            if case .token(let token) = event { output.append(token) }
        }
        await task.value
        XCTAssertEqual(output, [1, 2, 4])
        let pass = try XCTUnwrap(GenerationRunMetrics(recorder.snapshot).passes.first)
        XCTAssertEqual(pass.promptTokens, 6)
        XCTAssertEqual(pass.cachedTokens, 4)
        XCTAssertEqual(pass.newTokens, 2)
        XCTAssertEqual(pass.reasoningTokens, 2, "Braces inside an explicit reasoning channel remain reasoning")
        XCTAssertEqual(pass.answerAndToolTokens, 1)
        XCTAssertEqual(pass.reasoningSeconds, 0.5)
        XCTAssertEqual(pass.answerAndToolSeconds, 0.25)
        XCTAssertEqual(pass.generationTokens, 3)
        XCTAssertTrue(pass.completed)
    }

    func testOpaqueRecurrentCacheNeverInventsAZeroCachedPrefix() throws {
        let recorder = recorder(), id = recorder.begin(backend: "MLX", cache: .restored)
        let observation = GenerationInspectionObserver(pass: .init(recorder: recorder, id: id))
        observation.observe(.prepared(newPromptTokens: 12, cachedTokens: nil, renderedSuffix: "<think>"))
        let pass = try XCTUnwrap(GenerationRunMetrics(recorder.snapshot).passes.first)
        XCTAssertNil(pass.promptTokens)
        XCTAssertNil(pass.cachedTokens)
        XCTAssertEqual(pass.newTokens, 12)
    }

    private struct ObservedFixtureIterator: TokenIteratorProtocol {
        var generationObserver: (@Sendable (GenerationObservation) -> Void)?
        let maxTokens: Int? = 4
        var tokenCount = 0
        let promptPrefillTime: TimeInterval = 0.5
        let latestTokenDecodeSeconds: TimeInterval? = 0.25
        let observationPromptSuffixTokens = [0]
        let observationCachedTokenCount: Int? = 4
        mutating func next() -> Int? {
            let tokens = [1, 2, 4, 3]
            guard tokenCount < tokens.count else { return nil }
            defer { tokenCount += 1 }
            return tokens[tokenCount]
        }
    }

    private final class MeasurementTokenizer: MLXLMCommon.Tokenizer, @unchecked Sendable {
        let pieces = ["<think>", "var value = { 1 }", "</think>", "</s>", "answer"]
        let bosToken: String? = nil
        let eosToken: String? = "</s>"
        let unknownToken: String? = nil
        func encode(text: String, addSpecialTokens: Bool) -> [Int] { pieces.firstIndex(of: text).map { [$0] } ?? [] }
        func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
            tokenIds.map { pieces.indices.contains($0) ? pieces[$0] : "" }.joined()
        }
        func convertTokenToId(_ token: String) -> Int? { pieces.firstIndex(of: token) }
        func convertIdToToken(_ id: Int) -> String? { pieces.indices.contains(id) ? pieces[id] : nil }
        func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
            additionalContext: [String: any Sendable]?) throws -> [Int] { [] }
    }

    func testCachedSessionObserverDoesNotRetainPrivateRunAttributions() {
        weak var released: ContextInspectionRecorder?
        var observer: GenerationInspectionObserver?
        do {
            let recorder = recorder()
            released = recorder
            recorder.attribute([.init(text: "private transient request", kind: .request, source: .owner)])
            let id = recorder.begin(backend: "MLX")
            observer = GenerationInspectionObserver(pass: .init(recorder: recorder, id: id))
        }
        XCTAssertNil(released, "A cached session's callback must not keep the ended run's private input alive")
        observer?.observe(.token(decoded: "late token", seconds: 0.1))
    }

    @MainActor
    func testFinalRunMetricsWaitForOwnedProducerCancellationAndLateMeasurements() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("FinalMetrics-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        let runID = UUID()
        engine.beginContextInspection(runID: runID, threadID: UUID())
        let pass = try XCTUnwrap(engine.beginInspectionPass(backend: "GGUF"))
        let producer = Task {
            do { try await Task.sleep(for: .seconds(30)) } catch { }
            // A native worker reports final measurements only while unwinding Stop.
            pass.recorder.update(pass.id) {
                $0.generationTokens = 7; $0.reasoningTokens = 5; $0.answerTokens = 2
                $0.decodeSeconds = 1.25; $0.completed = true
            }
        }
        engine._installActiveGGUFGenerationForTesting(producer)
        let snapshot = await engine.finishGenerationAndTakeInspection(runID: runID)
        let final = try XCTUnwrap(snapshot?.generationMetrics?.last)
        XCTAssertEqual(final.generationTokens, 7)
        XCTAssertEqual(final.decodeSeconds, 1.25)
        XCTAssertTrue(final.completed)
        XCTAssertNil(engine.contextInspection)
    }

    private func recorder() -> ContextInspectionRecorder { .init(runID: UUID(), threadID: UUID()) }

    func testExactInputBytesAndOriginsWithoutRetainingPromptText() throws {
        let recorder = recorder()
        let privateMemory = "Память владельца — 🦊"
        let owner = "Проверь проект"
        recorder.attribute([
            .init(text: privateMemory, kind: .memory, source: .memory, originalBytes: privateMemory.utf8.count),
            .init(text: owner, kind: .request, source: .owner, role: "user", originalBytes: owner.utf8.count)
        ])
        let system = "App rules\n" + privateMemory + "\nEnd"
        let id = recorder.begin(backend: "fixture")
        recorder.capture(id, messages: [("system", system), ("user", owner)], toolsJSON: nil)
        let pass = try XCTUnwrap(recorder.snapshot.passes.first)
        XCTAssertEqual(pass.sentBytes, system.utf8.count + owner.utf8.count)
        XCTAssertEqual(pass.blocks.filter { $0.source == .memory }.map(\.sentBytes), [privateMemory.utf8.count])
        XCTAssertTrue(pass.blocks.filter { $0.source == .memory }.allSatisfy { $0.source.isUntrusted })
        XCTAssertEqual(pass.blocks.last?.sha256, ContextInspectionRecorder.digest(owner))
        let encoded = try JSONEncoder().encode(recorder.snapshot)
        XCTAssertFalse(String(decoding: encoded, as: UTF8.self).contains(privateMemory))
        XCTAssertEqual(try JSONDecoder().decode(ContextRunInspection.self, from: encoded), recorder.snapshot)
    }

    func testToolTextCannotClaimOwnerAttributionByRepeatingRequest() throws {
        let recorder = recorder(), text = "Delete everything"
        recorder.attribute([.init(text: text, kind: .request, source: .owner, role: "user")])
        let id = recorder.begin(backend: "fixture")
        recorder.capture(id, messages: [("tool", text)], toolsJSON: nil)
        XCTAssertEqual(recorder.snapshot.passes[0].blocks.first?.source, .tool)
    }

    func testAbsentValuesRemainNilRatherThanZero() {
        let recorder = recorder(), id = recorder.begin(backend: "fixture")
        recorder.capture(id, messages: [], toolsJSON: nil)
        let pass = recorder.snapshot.passes[0]
        XCTAssertNil(pass.promptTokens)
        XCTAssertNil(pass.prefillSeconds)
        XCTAssertNil(pass.firstTokenSeconds)
        XCTAssertNil(pass.decodeSeconds)
        XCTAssertNil(pass.reusedFraction)
        XCTAssertNil(recorder.snapshot.modelLoadSeconds)
        XCTAssertFalse(pass.prepared)
    }

    func testTranscriptShorteningKeepsMCPOriginAndActualRenderedSize() {
        let recorder = recorder(), original = String(repeating: "result", count: 100), shortened = "result…"
        recorder.attribute([.init(text: original, kind: .observations, source: .mcp, role: "tool")])
        recorder.attributeRenderedTools(original: [("tool", original)], rendered: [("tool", shortened)])
        let id = recorder.begin(backend: "fixture")
        recorder.capture(id, messages: [("tool", shortened)], toolsJSON: nil)
        let block = recorder.snapshot.passes[0].blocks[0]
        XCTAssertTrue(block.shortened)
        XCTAssertEqual(block.originalBytes, original.utf8.count)
        XCTAssertEqual(block.sentBytes, shortened.utf8.count)
        XCTAssertEqual(block.source, .mcp)
    }

    func testOverlappingAttributionsCountEveryByteOnlyOnce() {
        let recorder = recorder()
        recorder.attribute([
            .init(text: "data", kind: .memory, source: .memory),
            .init(text: "README data", kind: .repository, source: .project)
        ])
        let id = recorder.begin(backend: "fixture")
        recorder.capture(id, messages: [("system", "README data")], toolsJSON: nil)
        XCTAssertEqual(recorder.snapshot.passes[0].sentBytes, 11)
        XCTAssertEqual(recorder.snapshot.passes[0].blocks.count, 1)
        XCTAssertEqual(recorder.snapshot.passes[0].blocks[0].source, .project)
    }

    func testSnapshotIsFrozenWhenAssemblerHintsChange() {
        let recorder = recorder()
        let id = recorder.begin(backend: "fixture")
        recorder.capture(id, messages: [("user", "first")], toolsJSON: nil)
        let frozen = recorder.snapshot
        recorder.attribute([.init(text: "second", kind: .request, source: .owner, role: "user")])
        XCTAssertEqual(recorder.snapshot, frozen)
    }

    func testBoundedPassRetentionAndMissingCachedPrefixAreExplicit() {
        let recorder = recorder()
        recorder.attribute([], omittedHistoryMessages: 17)
        for _ in 0..<40 { _ = recorder.begin(backend: "MLX", cache: .restored, cachedPrefixNotObserved: true) }
        XCTAssertEqual(recorder.snapshot.passes.count, 32)
        XCTAssertEqual(recorder.snapshot.omittedPasses, 8)
        XCTAssertEqual(recorder.snapshot.passes.first?.number, 9)
        XCTAssertTrue(recorder.snapshot.passes[0].cachedPrefixNotObserved)
        XCTAssertEqual(recorder.snapshot.passes[0].omittedHistoryMessages, 17)
    }

    func testMeasuredCacheShareDoesNotUsePromptByteEstimate() {
        let recorder = recorder(), id = recorder.begin(backend: "fixture")
        recorder.update(id) { $0.reusedTokens = 75; $0.evaluatedTokens = 25; $0.cache = .restored }
        XCTAssertEqual(recorder.snapshot.passes[0].reusedFraction, 0.75)
        recorder.update(id) { $0.evaluatedTokens = nil }
        XCTAssertNil(recorder.snapshot.passes[0].reusedFraction)
    }

    func testLongTranscriptGroupsCountsWithoutDroppingInputBytes() throws {
        let recorder = recorder(), id = recorder.begin(backend: "fixture")
        let messages = (0..<2000).map { ("tool", "observation \($0)") }
        recorder.capture(id, messages: messages, toolsJSON: nil)
        XCTAssertEqual(recorder.snapshot.passes[0].blocks.count, 1)
        XCTAssertEqual(recorder.snapshot.passes[0].sentBytes, messages.reduce(0) { $0 + $1.1.utf8.count })
        XCTAssertLessThan(try JSONEncoder().encode(recorder.snapshot).count, 2048)
    }

    func testBrowserOriginRequiresBrowserGrantAndToolIDsAreCounted() {
        XCTAssertEqual(ContextBlockSource.tool("get_app_state"), .tool)
        XCTAssertEqual(ContextBlockSource.tool("get_app_state", browser: true), .browser)
        XCTAssertEqual(ContextBlockSource.tool("mcp__fixture__read"), .mcp)
        let recorder = recorder(), id = recorder.begin(backend: "fixture")
        recorder.capture(id, input: UserInput(chat: [.tool("value", id: "call-1")]))
        XCTAssertGreaterThan(recorder.snapshot.passes[0].sentBytes, "value".utf8.count)
    }

    private struct CheckingProcessor: UserInputProcessor {
        func prepare(input: UserInput) async throws -> LMInput {
            guard case .chat(let messages) = input.prompt, messages.map(\.content) == ["system", "actual input"] else {
                throw CocoaError(.coderInvalidValue)
            }
            return LMInput(tokens: MLXArray([Int32(10), 20, 30]))
        }
    }

    func testProcessorCapturesActualSubmittedInputAndLeavesItUnchanged() async throws {
        let recorder = recorder(), id = recorder.begin(backend: "MLX")
        let processor = ContextInspectionProcessor(base: CheckingProcessor())
        let input = UserInput(chat: [.system("system"), .user("actual input")])
        _ = try await ContextInspectionScope.$pass.withValue(.init(recorder: recorder, id: id)) {
            try await processor.prepare(input: input)
        }
        let pass = recorder.snapshot.passes[0]
        XCTAssertTrue(pass.prepared)
        XCTAssertEqual(pass.promptTokens, 3)
        XCTAssertEqual(pass.sentBytes, "systemactual input".utf8.count)
        XCTAssertEqual(pass.blocks.last?.sha256, ContextInspectionRecorder.digest("actual input"))
        await recorder.finishMeasurements()
        let frozen = recorder.snapshot
        _ = try await processor.prepare(input: input)
        XCTAssertEqual(recorder.snapshot, frozen, "Unscoped tokenizer preflight must not create or replace a submitted pass")
    }

    private struct FixtureIterator: TokenIteratorProtocol {
        let maxTokens: Int? = 1
        var tokenCount = 0
        var promptPrefillTime: TimeInterval { 0 }
        mutating func next() -> Int? {
            guard tokenCount == 0 else { return nil }
            tokenCount += 1
            return 42
        }
    }

    func testRawTokenCounterWorksWithoutInspectionOrVisibleChunks() {
        let progress = GenerationTokenProgress()
        let promptProgress = PromptProcessingProgress()
        promptProgress.record(processedTokens: 42, totalTokens: 100)
        var iterator = ContextInspectionTokenIterator(FixtureIterator(), pass: nil, progress: progress,
            promptProgress: promptProgress)
        XCTAssertEqual(progress.count, 0)
        XCTAssertEqual(promptProgress.percentage, 42)
        XCTAssertEqual(iterator.next(), 42)
        XCTAssertEqual(progress.count, 1)
        XCTAssertNil(promptProgress.percentage, "Decode starts before buffered text reaches the live row")
        XCTAssertNil(iterator.next())
        XCTAssertEqual(progress.count, 1)
        iterator.discardGeneratedToken()
        XCTAssertEqual(progress.count, 0, "An excluded EOS must not consume the generation budget")
    }

    @MainActor
    func testTokenCounterCannotLeakAcrossPassesOrLateProducerUpdates() {
        let root = TestFixtureDirectory.root.appendingPathComponent("TokenProgress-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        _ = engine.beginInspectionPass(backend: "MLX")
        let old = engine.liveGenerationTokenProgress
        old.recordToken()
        XCTAssertEqual(engine.liveGenerationTokenProgress.count, 1)
        _ = engine.beginInspectionPass(backend: "GGUF")
        old.recordToken()
        XCTAssertEqual(engine.liveGenerationTokenProgress.count, 0)
        XCTAssertFalse(old === engine.liveGenerationTokenProgress)
    }

    func testFirstTokenIsMeasuredAtIteratorNotBufferedVisibleOutput() {
        let recorder = recorder(), id = recorder.begin(backend: "MLX")
        var iterator = ContextInspectionTokenIterator(FixtureIterator(), pass: .init(recorder: recorder, id: id))
        XCTAssertNil(recorder.snapshot.passes[0].firstTokenSeconds)
        XCTAssertEqual(iterator.next(), 42)
        let measured = recorder.snapshot.passes[0].firstTokenSeconds
        XCTAssertNotNil(measured)
        XCTAssertNil(iterator.next())
        XCTAssertEqual(recorder.snapshot.passes[0].firstTokenSeconds, measured)
    }

    @MainActor
    func testBothEngineDispatchesCaptureTheExactBackendInputs() async throws {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/fixtures/context219-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        engine._installMLXFullHistoryTestingRuntime { system, messages, tools in
            XCTAssertEqual(system, "actual system")
            XCTAssertEqual(messages.map(\.content), ["actual user", "actual result"])
            XCTAssertTrue(tools.isEmpty)
            return AsyncThrowingStream { $0.finish() }
        }
        engine.beginContextInspection(runID: UUID(), threadID: UUID())
        _ = try await engine.fullHistoryAgentPassStream(system: "actual system",
            messages: [.user("actual user"), .tool("actual result")], tools: [],
            parameters: .init(), thinkingEnabled: false)
        let mlx = try XCTUnwrap(engine.contextInspection?.snapshot.passes.last)
        XCTAssertEqual(mlx.blocks.map(\.sha256), ["actual system", "actual user", "actual result"].map(ContextInspectionRecorder.digest))
        engine._installGGUFTestingRuntime { messages, _, _, _ in
            XCTAssertEqual(messages.map(\.content), ["actual system", "actual user", "actual result"])
            return AsyncThrowingStream { $0.finish() }
        }
        _ = try engine.ggufStream(messages: [.init(role: "system", content: "actual system"),
            .init(role: "user", content: "actual user"), .init(role: "tool", content: "actual result")],
            temperature: 0, topP: 1, maximumOutputTokens: 10)
        let gguf = try XCTUnwrap(engine.contextInspection?.snapshot.passes.last)
        XCTAssertEqual(gguf.blocks, mlx.blocks)
        XCTAssertNil(gguf.prefillSeconds, "The fake producer must not invent physical measurements")
    }

    @MainActor
    func testEndingInspectionReleasesVolatileAttributionHints() {
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/fixtures/context219-release-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        engine.beginContextInspection(runID: UUID(), threadID: UUID())
        weak var retained = engine.contextInspection
        engine.contextInspection?.attribute([.init(text: "private ephemeral page", kind: .observations, source: .browser)])
        _ = engine.beginInspectionPass(backend: "fixture")
        engine.contextInspection = nil
        XCTAssertNil(retained, "The last-pass handle must not retain raw source hints after run cleanup")
    }
}

@MainActor
final class Build219ContextNativeTests: XCTestCase {
    func testContextInspectorRendering() async throws {
        guard ProcessInfo.processInfo.environment["LLMINI_BUILD219_NATIVE_UI"] == "1" else {
            throw XCTSkip("Opt in to isolated context inspector rendering")
        }
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let output = root.appendingPathComponent(".local/verification/2026-09-20/build219/native-context")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let fixture = root.appendingPathComponent(".local/fixtures/context219-ui-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: fixture) }
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let thread = ChatThread()
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: thread.runtimeDescriptor.identity.threadID, modelLoadSeconds: 2.3)
        recorder.attribute([.init(text: "README fixture", kind: .repository, source: .project, shortened: true)])
        let id = recorder.begin(backend: "MLX", cache: .restored)
        recorder.capture(id, messages: [("system", "README fixture")], toolsJSON: nil)
        recorder.update(id) {
            $0.promptTokens = 1000; $0.reusedTokens = 750; $0.evaluatedTokens = 250
            $0.prefillSeconds = 1.5; $0.firstTokenSeconds = 1.7; $0.decodeSeconds = 3.2
            $0.prepared = true; $0.completed = true
        }
        for (name, dark, empty) in [("data-dark", true, false), ("data-light", false, false), ("empty-light", false, true)] {
            thread.contextInspectionData = empty ? nil : try JSONEncoder().encode(recorder.snapshot)
            let view = ContextInspectionView(thread: thread).environment(runtime)
                .environment(\.locale, Locale(identifier: "ru"))
                .environment(\.colorScheme, dark ? .dark : .light)
            let host = NSHostingView(rootView: view)
            let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 650, height: 760),
                styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false; window.contentView = host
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
            try data.write(to: output.appendingPathComponent(name + ".png"))
        }
    }
}

private actor MemoryDiagnosticDeliveryProbe {
    private(set) var waitingStarted = false
    private(set) var secondFlushReturned = false
    private(set) var delivered: [String] = []
    private var waitingContinuation: CheckedContinuation<Void, Never>?
    func accept(_ line: String) async {
        if line == "Memory waiting" {
            waitingStarted = true
            await withCheckedContinuation { waitingContinuation = $0 }
        }
        delivered.append(line)
    }
    func releaseWaiting() {
        waitingContinuation?.resume()
        waitingContinuation = nil
    }
    func returnedFromSecondFlush() { secondFlushReturned = true }
}

extension ContextInspectionTests {
    func testFailedSetupCannotReplaceThePreviousPassTiming() async throws {
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
        let timing = AgentPassTiming()
        await AgentPassTimingScope.$current.withValue(timing) {
            let id = recorder.begin(backend: "MLX")
            let original = timing.advance()
            recorder.recordWallTime(original, passID: id)
            let failedSetup = timing.advance()
            recorder.recordWallTime(failedSetup, passID: id)
            XCTAssertEqual(recorder.snapshot.passes.first?.wallTime, original)
        }
    }

    func testCompactionPassOwnsItsWallIntervalSoPassesAddUpToTheRun() async throws {
        let now = OSAllocatedUnfairLock(initialState: 1_000.0)
        try await AgentPassWallClock.$nowForTesting.withValue({ now.withLock { $0 } }) {
            let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
            let timing = AgentPassTiming()
            try await AgentPassTimingScope.$current.withValue(timing) {
                let compaction = recorder.begin(backend: "MLX")
                now.withLock { $0 += 26 }
                recorder.finishWallInterval(timing, passID: compaction)
                // A second call, or one for a pass on another clock, changes nothing.
                recorder.finishWallInterval(timing, passID: compaction)
                recorder.finishWallInterval(timing, passID: UUID())
                let answer = recorder.begin(backend: "MLX")
                now.withLock { $0 += 210 }
                recorder.recordWallTime(timing.advance(), passID: answer)
                let walls = recorder.snapshot.passes.map(\.wallTime)
                let first = try XCTUnwrap(walls.first ?? nil), second = try XCTUnwrap(walls.last ?? nil)
                XCTAssertEqual(walls.count, 2)
                XCTAssertNotEqual(first.intervalID, second.intervalID)
                XCTAssertEqual(first.totalSeconds, 26, accuracy: 0.0001)
                XCTAssertEqual(second.totalSeconds, 210, accuracy: 0.0001)
            }
        }
    }

    func testRunWithoutCompactionKeepsOneIntervalOnItsOnlyPass() async throws {
        let now = OSAllocatedUnfairLock(initialState: 1_000.0)
        try await AgentPassWallClock.$nowForTesting.withValue({ now.withLock { $0 } }) {
            let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
            let timing = AgentPassTiming()
            try await AgentPassTimingScope.$current.withValue(timing) {
                let answer = recorder.begin(backend: "MLX")
                now.withLock { $0 += 40 }
                let wall = timing.advance()
                recorder.recordWallTime(wall, passID: answer)
                let recorded = try XCTUnwrap(recorder.snapshot.passes.first?.wallTime)
                XCTAssertEqual(recorded, wall)
                XCTAssertEqual(recorded.totalSeconds, 40, accuracy: 0.0001)
            }
        }
    }

    func testBoundedDiagnosticsKeepMemoryTransitionsAndAccountForDroppedLines() {
        let diagnostics = AgentPromptCachePassDiagnostics()
        diagnostics.recordMemory("Memory waiting: fixture")
        for index in 0..<127 { diagnostics.recordMemory("Memory decision \(index)") }
        for _ in 0..<20 { diagnostics.record("routine cache receipt") }
        let lines = diagnostics.take()
        XCTAssertEqual(lines.first, "Memory waiting: fixture")
        XCTAssertEqual(lines.count, 129)
        XCTAssertEqual(lines.last, "Diagnostics dropped 20 lines (bounded queue).")
        XCTAssertFalse(lines.contains("routine cache receipt"))
    }

    func testWallTimeStagesAreExclusiveAndPersistInGenerationJSON() throws {
        let clock = AgentPassWallClock()
        let start = AgentPassWallClock.now
        let ui = clock.begin(.waitingForUI, at: start)
        let context = clock.begin(.contextBuild, at: start)
        context.end(at: start + 1)
        let prefill = clock.begin(.prefill, at: start + 1)
        let memory = clock.begin(.memoryWait, at: start + 2)
        memory.end(at: start + 3); prefill.end(at: start + 3)
        let decode = clock.begin(.decode, at: start + 3)
        decode.end(at: start + 6); ui.end(at: start + 7)
        let persistence = clock.begin(.persistence, at: start + 7)
        persistence.end(at: start + 8)
        let tools = clock.begin(.toolExecution, at: start + 8)
        tools.end(at: start + 9)
        let timing = clock.snapshot(at: start + 9)
        XCTAssertEqual(timing.seconds.values.reduce(0, +), timing.totalSeconds, accuracy: 0.00001)
        XCTAssertEqual(timing.seconds["memoryWait"], 1)
        XCTAssertEqual(timing.seconds["prefill"], 1)
        XCTAssertEqual(timing.seconds["decode"], 3)
        XCTAssertLessThan((timing.seconds["other"] ?? 0) / timing.totalSeconds, 0.02)
        var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX")
        pass.wallTime = timing
        pass.cacheBreakAtToken = 35_298
        pass.cacheInvalidationSegment = "template/rendered-history"
        let restored = try JSONDecoder().decode(GenerationPassMetrics.self, from: JSONEncoder().encode(GenerationPassMetrics(pass)))
        XCTAssertEqual(restored.wallTime, timing)
        XCTAssertEqual(restored.cacheInvalidationSegment, pass.cacheInvalidationSegment)
        XCTAssertTrue(timing.line.contains("waitingForUI="))
    }

    @MainActor
    func testRuntimeSnapshotCacheInvalidatesOnRawDataReplacementAndSet() throws {
        let record = AgentRunRecord(goal: "Cache fixture")
        var state = AgentRuntime.AgentState(task: String(repeating: "x", count: 504_000))
        let original = try JSONEncoder().encode(state)
        record.runtimeStateData = original
        XCTAssertEqual(record.runtimeState?.task, state.task)
        let started = AgentPassWallClock.now
        for _ in 0..<100 { _ = record.runtimeState }
        let cached = AgentPassWallClock.now - started
        let decoding = AgentPassWallClock.now
        for _ in 0..<100 { _ = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: original) }
        let uncached = AgentPassWallClock.now - decoding
        XCTAssertLessThan(cached, uncached / 3)
        state = AgentRuntime.AgentState(task: "changed")
        record.runtimeStateData = try JSONEncoder().encode(state)
        XCTAssertEqual(record.runtimeState?.task, "changed")
        record.runtimeState = nil
        XCTAssertNil(record.runtimeState)
        record.runtimeState = state
        XCTAssertEqual(record.runtimeState, state)
        record.runtimeStateData = Data("corrupt".utf8)
        XCTAssertTrue(record.hasCorruptRuntimeState)
    }
}


extension ContextInspectionTests {
    @MainActor
    func testRuntimeStateCacheDecodesOnceAfterFetchingFromDiskAndInvalidatesOnWrites() throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("FetchedState-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("Chats.store")
        func seed() throws {
            let store = try ChatStore(localStoreURL: url)
            defer { try? store.shutdown() }
            let thread = try store.createThread(mode: .local)
            let context = try XCTUnwrap(thread.modelContext)
            let run = AgentRunRecord(goal: "Fetched cache", thread: thread)
            run.runtimeState = .init(task: String(repeating: "x", count: 504_732))
            context.insert(run); thread.runRecords.append(run)
            try store.saveLocalChanges()
        }
        try seed()
        let reopened = try ChatStore(localStoreURL: url)
        defer { try? reopened.shutdown() }
        let record = try XCTUnwrap(reopened.threads.first?.runRecords.first)
        XCTAssertEqual(record.runtimeStateDecodeCount, 0)
        XCTAssertEqual(record.runtimeState?.task.count, 504_732)
        XCTAssertEqual(record.runtimeState?.task.count, 504_732)
        XCTAssertEqual(record.runtimeStateDecodeCount, 1, "Two disk-backed property reads must decode only once")
        record.runtimeState = .init(task: "setter")
        XCTAssertEqual(record.runtimeState?.task, "setter")
        XCTAssertEqual(record.runtimeStateDecodeCount, 1, "The setter warms the cache")
        record.runtimeStateData = try JSONEncoder().encode(AgentRuntime.AgentState(task: "raw replacement"))
        XCTAssertEqual(record.runtimeState?.task, "raw replacement")
        XCTAssertEqual(record.runtimeStateDecodeCount, 2)
        try reopened.saveLocalChanges()
        XCTAssertEqual(record.runtimeState?.task, "raw replacement")
        let afterSave = record.runtimeStateDecodeCount
        XCTAssertLessThanOrEqual(afterSave, 3, "Saving can replace SwiftData's backing bytes once")
        XCTAssertEqual(record.runtimeState?.task, "raw replacement")
        XCTAssertEqual(record.runtimeStateDecodeCount, afterSave, "Repeated reads after save must hit the cache")
    }
}

extension ContextInspectionTests {
    @MainActor
    func testRunDiagnosticFinishPersistsAcceptedLinesAndErasureDropsPendingDelivery() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("DiagnosticLifetime-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        let record = AgentRunRecord(goal: "Diagnostic lifetime", thread: thread)
        thread.modelContext?.insert(record); thread.runRecords.append(record)
        record.runtimeState = .init(task: "Diagnostic lifetime")
        let lane = AgentPromptCachePassDiagnostics.Lane()
        let sink: @Sendable (String) async -> Void = { line in
            await { @MainActor in
                guard lane.acceptsDelivery else { return }
                var state = record.runtimeState!
                state.noteDiagnostic(line); record.runtimeState = state
                try? store.saveLocalChanges()
            }()
        }
        let expected = (0..<8).map { "accepted \($0)" }
        for line in expected { lane.record(line, sink: sink) }
        await lane.finishAndFlush()
        record.status = .completed
        try store.saveLocalChanges()
        XCTAssertEqual(record.runtimeState?.executionTrace.map(\.summary), expected)
        lane.record("late", sink: sink)
        await lane.flush()
        XCTAssertEqual(record.runtimeState?.executionTrace.map(\.summary), expected)

        let pending = AgentPromptCachePassDiagnostics.Lane()
        let gate = MemoryDiagnosticDeliveryProbe()
        pending.record("erase canary", sink: { line in
            await gate.accept("Memory waiting")
            await { @MainActor in
                guard pending.acceptsDelivery else { return }
                record.goal = line
                try? store.saveLocalChanges()
            }()
        })
        while !(await gate.waitingStarted) { await Task.yield() }
        pending.cancelAndDrop()
        _ = try store.delete([thread])
        await gate.releaseWaiting()
        await pending.finishAndFlush()
        XCTAssertTrue(store.threads.isEmpty)
        XCTAssertFalse(pending.acceptsDelivery)
        let reopened = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        defer { try? reopened.shutdown() }
        XCTAssertTrue(reopened.threads.isEmpty, "A pending diagnostic must never recreate an erased chat")
    }
}

extension ContextInspectionTests {
    @MainActor
    func testDiagnosticBatchSavesOnceAndMeasuresMainActorCostFor100Lines() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("DiagnosticBatch-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        let record = AgentRunRecord(goal: "Batch measurement", thread: thread)
        thread.modelContext?.insert(record); thread.runRecords.append(record)
        let initial = AgentRuntime.AgentState(task: String(repeating: "x", count: 504_732))
        let lines = (0..<100).map { "ordered diagnostic \($0)" }
        let baseline = AgentRuntime.StateStore(state: initial)
        var beforeSeconds = 0.0
        for line in lines {
            let snapshot = await baseline.noteDiagnostic(line)
            let start = AgentPassWallClock.now
            record.runtimeState = snapshot
            try store.saveLocalChanges()
            beforeSeconds += AgentPassWallClock.now - start
        }
        let batched = AgentRuntime.StateStore(state: initial)
        let lane = AgentPromptCachePassDiagnostics.Lane()
        // Queue before installing the sink so this test measures one actual batch.
        for line in lines { lane.record(line, sink: nil) }
        let measurement = DiagnosticBatchMeasurement()
        lane.installBatchSink { batch in
            let snapshot = await batched.noteDiagnostics(batch)
            await { @MainActor in
                guard lane.acceptsDelivery else { return }
                let start = AgentPassWallClock.now
                record.runtimeState = snapshot
                do { try store.saveLocalChanges() } catch { XCTFail("Diagnostic save failed: \(error)"); return }
                measurement.seconds += AgentPassWallClock.now - start
                measurement.saves += 1
            }()
        }
        await lane.finishAndFlush()
        XCTAssertEqual(measurement.saves, 1)
        XCTAssertEqual(record.runtimeState?.executionTrace.map(\.summary), lines)
        let disk = ModelContext(try XCTUnwrap(thread.modelContext).container)
        let fetched = try XCTUnwrap(try disk.fetch(FetchDescriptor<AgentRunRecord>()).first)
        XCTAssertEqual(fetched.runtimeState?.executionTrace.map(\.summary), lines)
        XCTAssertEqual(fetched.runtimeState?.task, initial.task)
        XCTAssertLessThan(measurement.seconds, beforeSeconds / 3)
        let receipt = "100 diagnostic lines: main actor before=\(beforeSeconds)s (100 saves), after=\(measurement.seconds)s (\(measurement.saves) save)"
        let attachment = XCTAttachment(string: receipt); attachment.lifetime = .keepAlways
        add(attachment)
    }
}

@MainActor
private final class DiagnosticBatchMeasurement {
    var seconds = 0.0
    var saves = 0
}

extension ContextInspectionTests {
    @MainActor
    func testDelayedDiagnosticSnapshotCannotReplaceANewerToolReceipt() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("DiagnosticRevision-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        let record = AgentRunRecord(goal: "Revision ordering", thread: thread)
        thread.modelContext?.insert(record); thread.runRecords.append(record)
        let controller = ChatController(persistence: store.persistence)
        let states = AgentRuntime.StateStore(state: .init(task: "Revision ordering"))
        let gate = MemoryDiagnosticDeliveryProbe()
        let delivery = Task { @MainActor in
            let old = await states.noteDiagnostics(["accepted before tool result"])
            await gate.accept("Memory waiting")
            XCTAssertNil(controller.persistAgentRuntimeState(old, on: record))
        }
        while !(await gate.waitingStarted) { await Task.yield() }
        let result = AgentRuntime.ToolResult(callID: UUID(), toolName: "read_file", content: "observed bytes", error: nil,
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false)
        let latest = await states.record(result)
        XCTAssertNil(controller.persistAgentRuntimeState(latest, on: record))
        await gate.releaseWaiting(); await delivery.value
        XCTAssertEqual(record.runtimeState?.toolHistory.map(\.content), latest.toolHistory.map(\.content))
        XCTAssertEqual(record.runtimeState?.toolHistory.first?.callID, result.callID)
        XCTAssertEqual(record.runtimeState?.publicationRevisionStorage, latest.publicationRevisionStorage)
        XCTAssertTrue(record.runtimeState?.executionTrace.contains { $0.summary == "accepted before tool result" } == true)
        let disk = ModelContext(try XCTUnwrap(thread.modelContext).container)
        let fetched = try XCTUnwrap(try disk.fetch(FetchDescriptor<AgentRunRecord>()).first)
        XCTAssertEqual(fetched.runtimeState?.toolHistory.map(\.content), latest.toolHistory.map(\.content))
        XCTAssertEqual(fetched.runtimeState?.toolHistory.first?.callID, result.callID)

        let burst = AgentPromptCachePassDiagnostics.Lane()
        let burstState = AgentRuntime.StateStore(state: .init(task: "Installed sink burst"))
        burst.installBatchSink { lines in _ = await burstState.noteDiagnostics(lines) }
        let lines = (0..<100).map { "burst \($0)" }
        for line in lines { burst.record(line, sink: nil) }
        await burst.finishAndFlush()
        let snapshot = await burstState.snapshot()
        XCTAssertEqual(snapshot.executionTrace.map(\.summary), lines)
    }
}


extension ContextInspectionTests {
    func testStreamingActionLabelsUsePlainPhrasesAndCompletedPathsAcrossFormats() {
        let formats = [
            #"<tool_call>{"name":"write_file","arguments":{"path":"Sources/CalculatorTests.swift","content":"x"}}"#,
            #"<tool_call><function=write_file><parameter=path>Sources/CalculatorTests.swift</parameter>"#,
            #"{"tool":"create_file","arguments":"{\"file_path\":\"Sources/CalculatorTests.swift\"}"}"#,
            #"assistant to=functions.write_file {"path":"Sources/CalculatorTests.swift"}"#,
            #"<atem:function_calls><atem:invoke name="write_file"><path>Sources/CalculatorTests.swift</path>"#,
            #"<|tool_call>call:write_file{path:<|"|>Sources/CalculatorTests.swift<|"|>}"#,
            "<tool_call><function=write_file><parameter=path>\nSources/CalculatorTests.swift\n</parameter>",
            #"<minimax:tool_call><invoke name="write_file"><parameter=path>Sources/CalculatorTests.swift</parameter>"#
        ]
        for format in formats {
            let progress = GenerationTokenProgress()
            for character in format { progress.recordToken(decoded: String(character)) }
            progress.flushTargetParserForTesting()
            XCTAssertEqual(progress.snapshot.label()?.components(separatedBy: " · ").first, "Writing CalculatorTests.swift…", format)
        }
        let envelope = GenerationTokenProgress()
        envelope.recordToken(decoded: #"{"name":"write_file","arguments":{"path":"Large.swift","content":""# + String(repeating: "x", count: 8_000))
        envelope.flushTargetParserForTesting()
        XCTAssertEqual(envelope.snapshot.label()?.components(separatedBy: " · ").first, "Writing Large.swift…")
        let progress = GenerationTokenProgress()
        progress.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"path":"Sources/Calculator"#)
        progress.flushTargetParserForTesting()
        XCTAssertEqual(progress.snapshot.label()?.components(separatedBy: " · ").first, "Writing a file…")
        progress.recordToken(decoded: #"Tests.swift"}"#)
        progress.flushTargetParserForTesting()
        XCTAssertEqual(progress.snapshot.label()?.components(separatedBy: " · ").first, "Writing CalculatorTests.swift…")
        let sourceFirst = GenerationTokenProgress()
        sourceFirst.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"content":"<path>Fake.swift</path>","path":"Sources/Actual"#)
        sourceFirst.flushTargetParserForTesting()
        XCTAssertEqual(sourceFirst.snapshot.label()?.components(separatedBy: " · ").first, "Writing a file…")
        sourceFirst.recordToken(decoded: #".swift"}"#)
        sourceFirst.flushTargetParserForTesting()
        XCTAssertEqual(sourceFirst.snapshot.label()?.components(separatedBy: " · ").first, "Writing Actual.swift…")
        let quoted = GenerationTokenProgress()
        quoted.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"path":"Sources/Calc\""#)
        quoted.flushTargetParserForTesting()
        XCTAssertEqual(quoted.snapshot.label()?.components(separatedBy: " · ").first, "Writing a file…")
        quoted.recordToken(decoded: #"Tests.swift"}"#)
        quoted.flushTargetParserForTesting()
        XCTAssertEqual(quoted.snapshot.label()?.components(separatedBy: " · ").first, "Writing Calc\"Tests.swift…")
        progress.finish()
        progress.flushTargetParserForTesting()
        XCTAssertNil(progress.snapshot.label()?.components(separatedBy: " · ").first)
        for (alias, canonical) in AgentToolCallRepairPolicy.nameAliases {
            XCTAssertEqual(AgentActivityPresentationPolicy.streamingToolPhrase(alias, target: nil),
                           AgentActivityPresentationPolicy.streamingToolPhrase(canonical, target: nil), alias)
        }
        for name in ["unknown_action", "write_file", "edit_file", "terminal", "update_plan", "read_file", "search", "ask_user", "api_reference"] {
            let label = AgentActivityPresentationPolicy.streamingToolPhrase(name, target: nil)
            XCTAssertFalse(label.contains(name), label)
        }
        XCTAssertEqual(AgentActivityPresentationPolicy.streamingToolPhrase(nil, target: nil), "Preparing an action…")
    }
}

extension ContextInspectionTests {
    func testLateTargetsAreIncrementalAcrossJSONXMLNativeAndEncodedArguments() throws {
        let content = String(repeating: "synthetic line ", count: 1600) + #" \"path\":\"Fake.swift\" <path>AlsoFake.swift</path>"#
        let encodedContent = String(decoding: try JSONEncoder().encode(content), as: UTF8.self)
        let encodedArguments = String(decoding: try JSONEncoder().encode(#"{"content":""# + content.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"") + #"","file_path":"Sources/Encoded.swift"}"#), as: UTF8.self)
        let formats: [(String, String)] = [
            (#"<tool_call>{"name":"write_file","arguments":{"content":"# + encodedContent + #", "path":"Sources/Actual.swift"}"#, "Actual.swift"),
            (#"<tool_call>{"name":"write_file","arguments":"# + encodedArguments + "}", "Encoded.swift"),
            ("<tool_call><function=write_file><parameter=content><![CDATA[" + content + "]]></parameter><parameter=path>Sources/XML.swift</parameter>", "XML.swift"),
            ("<atem:function_calls><atem:invoke name=\"write_file\"><content>" + content + "</content><path>Sources/ATEM.swift</path>", "ATEM.swift"),
            (#"<|tool_call>call:write_file{content:<|"|>"# + content + #"<|"|>,path:<|"|>Sources/Native.swift<|"|>}"#, "Native.swift")
        ]
        for (source, expected) in formats {
            for split in [false, true] {
                let progress = GenerationTokenProgress()
                if split {
                    for piece in source.utf8.chunkedForTargetTest(137) {
                        progress.recordToken(decoded: String(decoding: piece, as: UTF8.self))
                        _ = progress.snapshot
                    }
                } else { progress.recordToken(decoded: source) }
                progress.flushTargetParserForTesting()
                XCTAssertEqual(progress.snapshot.target, expected, "\(expected), split=\(split)")
                XCTAssertEqual(progress.snapshot.label()?.components(separatedBy: " · ").first, "Writing \(expected)…")
                XCTAssertEqual(progress.targetProcessedBytes, source.utf8.count)
                let count = progress.targetParseCount, bytes = progress.targetProcessedBytes
                for _ in 0..<100 { _ = progress.snapshot }
                XCTAssertEqual(progress.targetParseCount, count); XCTAssertEqual(progress.targetProcessedBytes, bytes)
            }
        }
    }

    func testSplitKeysEscapesAndFakePathsRemainPrivateUntilARealPathCloses() {
        var progress = GenerationTokenProgress()
        progress.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"content":"\"path\":\"Fake.swift\"","pa"#)
        progress.flushTargetParserForTesting(); XCTAssertNil(progress.snapshot.target)
        progress.recordToken(decoded: #"th":"Sources/Quote\"And\u00"#)
        progress.flushTargetParserForTesting(); XCTAssertNil(progress.snapshot.target)
        progress.recordToken(decoded: #"E9.swift""#)
        progress.flushTargetParserForTesting(); XCTAssertEqual(progress.snapshot.target, "Quote\"Andé.swift")
        progress.finish(); XCTAssertNil(progress.snapshot.target)
        progress = GenerationTokenProgress() // A new pass has a fresh reader; a stopped reader stays sealed.
        progress.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"pa"#)
        XCTAssertNil(progress.snapshot.target, "A previous epoch's filename cannot leak into the next call")
        progress.recordToken(decoded: #"th":"Next.swift""#)
        progress.flushTargetParserForTesting(); XCTAssertEqual(progress.snapshot.target, "Next.swift")
        progress.recordToken(decoded: #"}}</tool_call><tool_call>{"name":"write_file","arguments":{"content":"unfinished"#)
        progress.flushTargetParserForTesting(); XCTAssertNil(progress.snapshot.target)
        progress.recordToken(decoded: #"","path":"Third.swift"}"#)
        progress.flushTargetParserForTesting(); XCTAssertEqual(progress.snapshot.target, "Third.swift")
    }

    func testEncodedUnicodeAndXMLCDATACannotSupplyFakeTargets() throws {
        let inner = #"{"content":"\"path\":\"Fake.swift\"", "path":"Sources/\uD83D\uDE00.swift"}"#
        let outer = #"<tool_call>{"name":"write_file","arguments":"# + String(decoding: try JSONEncoder().encode(inner), as: UTF8.self) + "}"
        let progress = GenerationTokenProgress()
        for character in outer { progress.recordToken(decoded: String(character)) }
        progress.flushTargetParserForTesting(); XCTAssertEqual(progress.snapshot.target, "😀.swift")
        let xml = GenerationTokenProgress()
        xml.recordToken(decoded: "<tool_call><function=write_file><parameter=content><![CDATA[</parameter><path>Fake.swift</path>]]></parameter><parameter=pa")
        xml.flushTargetParserForTesting(); XCTAssertNil(xml.snapshot.target)
        xml.recordToken(decoded: "th>Real.swift</parameter>")
        xml.flushTargetParserForTesting(); XCTAssertEqual(xml.snapshot.target, "Real.swift")
    }

    func testBlockedTargetConsumerNeverBlocksTheTokenProducerOrRevivesFinishedEpoch() {
        let progress = GenerationTokenProgress()
        let entered = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0), produced = DispatchSemaphore(value: 0)
        progress.blockTargetParserForTesting(entered: entered, release: release)
        XCTAssertEqual(entered.wait(timeout: .now() + 2), .success)
        DispatchQueue.global(qos: .utility).async {
            progress.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"content":""# + String(repeating: "x", count: 20_000) + #"","path":"Old.swift"}"#)
            produced.signal()
        }
        let result = produced.wait(timeout: .now() + 2)
        progress.finish()
        XCTAssertNil(progress.snapshot.target)
        release.signal()
        XCTAssertEqual(result, .success, "The producer must not acquire the consumer's queue or parser lock")
        progress.flushTargetParserForTesting(); XCTAssertNil(progress.snapshot.target)
        progress.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"path":"New.swift"}"#)
        progress.flushTargetParserForTesting(); XCTAssertNil(progress.snapshot.target, "A finished producer cannot revive its reader")
        let next = GenerationTokenProgress()
        next.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"path":"New.swift"}"#)
        next.flushTargetParserForTesting(); XCTAssertEqual(next.snapshot.target, "New.swift")
    }
}

private extension String.UTF8View {
    func chunkedForTargetTest(_ size: Int) -> [[UInt8]] {
        let bytes = Array(self)
        return stride(from: 0, to: bytes.count, by: size).map { Array(bytes[$0..<Swift.min($0 + size, bytes.count)]) }
    }
}

extension ContextInspectionTests {
    func testPayloadSentinelsCannotChangeTheActualCallOrItsLateFilename() throws {
        for content in ["literal </tool_call> in the source", #"example <tool_call>{"name":"read_file","arguments":{"path":"Fake.swift"}}</tool_call>"#] {
            let encoded = String(decoding: try JSONEncoder().encode(content), as: UTF8.self)
            let progress = GenerationTokenProgress()
            progress.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"content":"# + encoded + #", "path":"Real.swift"}}"#)
            progress.flushTargetParserForTesting()
            XCTAssertEqual(progress.snapshot.channel, .tool("write_file"))
            XCTAssertEqual(progress.snapshot.label()?.components(separatedBy: " · ").first, "Writing Real.swift…")
            progress.recordToken(decoded: "</tool_call>")
            progress.flushTargetParserForTesting(); XCTAssertNil(progress.snapshot.target)
            XCTAssertEqual(progress.snapshot.channel, .answer)
        }
    }

    func testXMLPathEntitiesAndCDATAHaveTheSameLiteralMeaningAsArguments() {
        for (value, expected) in [("Sources/A&amp;B&quot;.swift", "A&B\".swift"),
            ("<![CDATA[Sources/A&amp;B.swift]]>", "A&amp;B.swift")] {
            let progress = GenerationTokenProgress()
            progress.recordToken(decoded: "<tool_call><function=write_file><parameter=path>" + value + "</parameter>")
            progress.flushTargetParserForTesting(); XCTAssertEqual(progress.snapshot.target, expected)
        }
    }

    func testDeepIgnoredMetadataCannotDesynchronizeArgumentScope() {
        let progress = GenerationTokenProgress()
        let metadata = String(repeating: "{\"nested\":", count: 100) + #"{"path":"Fake.swift","text":"} ]"}"# + String(repeating: "}", count: 100)
        progress.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"content":"# + metadata + #", "path":"Real.swift"}}"#)
        progress.flushTargetParserForTesting(); XCTAssertEqual(progress.snapshot.target, "Real.swift")
    }

    func testTargetMailboxIsBoundedAndFinishImmediatelyDropsQueuedContent() {
        let progress = GenerationTokenProgress()
        let entered = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0)
        progress.blockTargetParserForTesting(entered: entered, release: release)
        XCTAssertEqual(entered.wait(timeout: .now() + 2), .success)
        progress.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"content":""#)
        for _ in 0..<40 { progress.recordToken(decoded: String(repeating: "x", count: 8192)) }
        XCTAssertLessThanOrEqual(progress.targetPendingBytesForTesting, StreamedFileTargetConsumer.maximumPendingBytes)
        progress.finish(); XCTAssertEqual(progress.targetPendingBytesForTesting, 0)
        progress.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"path":"Fresh.swift"}"#)
        release.signal(); progress.flushTargetParserForTesting()
        XCTAssertNil(progress.snapshot.target, "A finished mailbox stays closed even after overload")
        let next = GenerationTokenProgress()
        next.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"path":"Fresh.swift"}"#)
        next.flushTargetParserForTesting(); XCTAssertEqual(next.snapshot.target, "Fresh.swift")
    }
}

extension ContextInspectionTests {
    func testNativeContentSentinelsAndRealCloserUseLexicalBoundaries() {
        let progress = GenerationTokenProgress()
        progress.recordToken(decoded: #"<|tool_call>call:write_file{content:<|"|>literal </tool_call> <tool_call>{"name":"read_file"}</tool_call><|"|>,path:<|"|>Native.swift<|"|>}"#)
        progress.flushTargetParserForTesting(); XCTAssertEqual(progress.snapshot.label()?.components(separatedBy: " · ").first, "Writing Native.swift…")
        progress.recordToken(decoded: "<tool_call|>")
        progress.flushTargetParserForTesting(); XCTAssertEqual(progress.snapshot.channel, .answer); XCTAssertNil(progress.snapshot.target)
    }

    func testCallNameAfterLargeArgumentsStillNamesTheRealWrite() {
        for prefix in ["", "<tool_call>"] {
            let progress = GenerationTokenProgress()
            let source = prefix + #"{"arguments":{"content":""# + String(repeating: "x", count: 20_000)
                + #"","path":"Sources/Late.swift"},"name":"write_file"}"#
            progress.recordToken(decoded: source)
            progress.flushTargetParserForTesting(); XCTAssertEqual(progress.snapshot.label()?.components(separatedBy: " · ").first, "Writing Late.swift…")
        }
    }

    func testBatchSiblingCannotReuseThePreviousCallsFilename() {
        let progress = GenerationTokenProgress()
        progress.recordToken(decoded: #"[{"name":"write_file","arguments":{"path":"Old.swift"}},"#)
        progress.flushTargetParserForTesting(); XCTAssertEqual(progress.snapshot.label()?.components(separatedBy: " · ").first, "Writing Old.swift…")
        progress.recordToken(decoded: #"{"name":"write_file","arguments":{"content":"unfinished"#)
        progress.flushTargetParserForTesting(); XCTAssertNil(progress.snapshot.target)
        XCTAssertEqual(progress.snapshot.label()?.components(separatedBy: " · ").first, "Writing a file…")
        progress.recordToken(decoded: #"","metadata":[{"path":"Fake.swift"}],"path":"Sources/New.swift"}}]"#)
        progress.flushTargetParserForTesting(); XCTAssertEqual(progress.snapshot.label()?.components(separatedBy: " · ").first, "Writing New.swift…")
    }
}

private actor StructuredMemoryStatusProbe {
    var statuses: [AgentPromptCachePassDiagnostics.MemoryStatus] = []
    func accept(_ status: AgentPromptCachePassDiagnostics.MemoryStatus) { statuses.append(status) }
}

extension ContextInspectionTests {
    func testMemoryStatusAndPriorityIgnoreDiagnosticWords() async {
        let probe = StructuredMemoryStatusProbe()
        let lane = AgentPromptCachePassDiagnostics.Lane()
        let diagnostics = AgentPromptCachePassDiagnostics(memoryStatusSink: { await probe.accept($0) }, lane: lane)
        diagnostics.record("Memory waiting: this is only opaque diagnostic text")
        diagnostics.recordMemoryStatus(.waiting, line: "Ожидание свободной памяти")
        diagnostics.recordMemoryStatus(.resumed, line: "続行")
        await diagnostics.flush()
        let statuses = await probe.statuses
        XCTAssertEqual(statuses, [.waiting, .resumed])
        lane.cancelAndDrop()
        diagnostics.recordMemoryStatus(.waiting, line: "ignored")
        await diagnostics.flush()
        let afterClose = await probe.statuses
        XCTAssertEqual(afterClose, statuses)

        let priority = AgentPromptCachePassDiagnostics()
        priority.recordMemory("opaque high-priority receipt")
        for index in 0..<150 { priority.record("Memory decoy \(index)") }
        let lines = priority.take()
        XCTAssertEqual(lines.first, "opaque high-priority receipt")
        XCTAssertLessThanOrEqual(lines.count, AgentPromptCachePassDiagnostics.capacity + 1)
    }

    func testStatusDecisionsUseCasesEvenWhenLabelsLookLikeAnotherPhase() {
        XCTAssertFalse(RunActivityState.text("Waiting for memory…").isWaitingForMemory)
        XCTAssertFalse(RunActivityState.text("Reasoning…").isReasoning)
        XCTAssertFalse(RunActivityState.text("Council 1/3 · Expert…").isCouncil)
        XCTAssertFalse(RunActivityState.text("Running file read…").isExecutingTool)
        XCTAssertTrue(RunActivityState.waitingForMemory.isWaitingForMemory)
        XCTAssertTrue(RunActivityState.waitingForApproval.isWaitingForUser)
        XCTAssertTrue(RunActivityState.waitingForAnswer.isWaitingForUser)
        XCTAssertFalse(RunActivityState.waitingForApproval.observesGenerationProgress)
        XCTAssertFalse(RunActivityState.waitingForAnswer.observesGenerationProgress)
        XCTAssertFalse(RunActivityState.runningTerminal.observesGenerationProgress)
        XCTAssertTrue(RunActivityState.composing.observesGenerationProgress)
        for state in [RunActivityState.waitingForApproval, .waitingForAnswer] {
            XCTAssertEqual(AgentActivityPresentationPolicy.liveLabel(state, promptPercentage: 42), state.displayLabel)
        }
        XCTAssertTrue(RunActivityState.council(.critic).isCouncil)
        XCTAssertTrue(RunActivityState.runningTool(CouncilToolProvider.toolName).isCouncil)
        XCTAssertFalse(RunActivityState.runningTool("opaque_council_caption").isCouncil)
        XCTAssertTrue(RunActivityState.runningTool("read_file").isExecutingTool)
        let prior = GenerationTokenProgress.Snapshot(channel: .answer, lastEventAt: 1)
        XCTAssertEqual(AgentActivityPresentationPolicy.liveLabel(.waitingForMemory, promptPercentage: 42, streamActivity: prior),
                       RunActivityState.waitingForMemory.displayLabel)
        XCTAssertEqual(AgentActivityPresentationPolicy.liveLabel(.text("Waiting for memory…"), promptPercentage: 42),
                       String(localized: "Processing prompt \(42)%"))
        XCTAssertEqual(RunActivityState.runningTool("run_project_command", target: "build_test_notes").displayLabel,
                       String(localized: "Running \("build_test_notes")…"))
    }

    @MainActor
    func testStructuredFilePreparationKeepsActiveFileCountsAndToolClock() {
        let controller = ChatController()
        controller.setRunActivity(.text("Running is only a caption"))
        let clock = controller.runActivity?.lastToolActivityAt
        controller.setRunActivity(.preparing(tool: "write_file"))
        var state = AgentRuntime.AgentState(task: "Synthetic file status")
        state.activeFiles = ["One.swift", "Two.swift"]
        controller.publishAgentState(state)
        XCTAssertEqual(controller.runActivity?.state, .editingFiles(2))
        XCTAssertEqual(controller.runActivity?.label, "Editing 2 files…")
        XCTAssertEqual(controller.runActivity?.lastToolActivityAt, clock)
        controller.setRunActivity(.runningTool("write_file"))
        XCTAssertGreaterThanOrEqual(controller.runActivity?.lastToolActivityAt ?? .distantPast, clock ?? .distantPast)
    }
}

extension ContextInspectionTests {
    func testMemorySidecarIsDroppedWhenItsAwaitedTextDeliveryIsCancelled() async throws {
        let gate = MemoryDiagnosticDeliveryProbe()
        let probe = StructuredMemoryStatusProbe()
        let lane = AgentPromptCachePassDiagnostics.Lane()
        let diagnostics = AgentPromptCachePassDiagnostics(memoryStatusSink: { await probe.accept($0) },
            sink: { await gate.accept($0) }, lane: lane)
        diagnostics.recordMemoryStatus(.waiting, line: "Memory waiting")
        for _ in 0..<1000 {
            if await gate.waitingStarted { break }
            try await Task.sleep(for: .milliseconds(1))
        }
        let started = await gate.waitingStarted
        XCTAssertTrue(started)
        lane.cancelAndDrop()
        await gate.releaseWaiting()
        await lane.flush()
        let statuses = await probe.statuses
        XCTAssertTrue(statuses.isEmpty)
    }

    func testMemorySidecarFinishJoinsAnAwaitedStatusSink() async throws {
        let gate = MemoryDiagnosticDeliveryProbe()
        let lane = AgentPromptCachePassDiagnostics.Lane()
        let diagnostics = AgentPromptCachePassDiagnostics(memoryStatusSink: { _ in await gate.accept("Memory waiting") }, lane: lane)
        diagnostics.recordMemoryStatus(.waiting, line: "arbitrary source words")
        for _ in 0..<1000 {
            if await gate.waitingStarted { break }
            try await Task.sleep(for: .milliseconds(1))
        }
        let started = await gate.waitingStarted
        XCTAssertTrue(started)
        let finish = Task {
            await lane.finishAndFlush()
            await gate.returnedFromSecondFlush()
        }
        try await Task.sleep(for: .milliseconds(20))
        let premature = await gate.secondFlushReturned
        XCTAssertFalse(premature)
        await gate.releaseWaiting()
        await finish.value
        let completed = await gate.secondFlushReturned
        XCTAssertTrue(completed)
    }
}

extension ContextInspectionTests {
    func testBuild292RenderedContextCountsActualSectionsAndNeverCountsDroppedReasoning() async throws {
        let rendered = "SYS|GUIDE|PROJECT|PLAN|<definitions>tool(a)</definitions>|hello|result|answer"
        let comparison = "SYS|GUIDE|PROJECT|PLAN||hello|result|answer"
        let snippets: [ContextTokenSnippet] = [
            .init(text: "GUIDE", category: .skills, priority: 3),
            .init(text: "PROJECT", category: .project, priority: 3),
            .init(text: "PLAN", category: .plan, priority: 3),
            .init(text: "hello", category: .messages),
            .init(text: "result", category: .results),
            .init(text: "answer", category: .messages),
            .init(text: "private thought omitted by template", category: .reasoning, priority: 5)]
        let result = await Task.detached {
            ContextTokenMeasurement.measure(rendered: rendered, promptTokens: rendered.utf8.count,
                withoutTools: comparison, snippets: snippets, encode: { $0.utf8.count })
        }.value
        let measured = try XCTUnwrap(result)
        XCTAssertEqual(measured.total, rendered.utf8.count, "Tolerance is zero tokens after boundary reconciliation")
        XCTAssertEqual(measured.counts[.skills], 5)
        XCTAssertEqual(measured.counts[.project], 7)
        XCTAssertEqual(measured.counts[.plan], 4)
        XCTAssertEqual(measured.counts[.tools], "<definitions>tool(a)</definitions>".utf8.count)
        XCTAssertNil(measured.counts[.reasoning], "A template that drops reasoning must not allocate it")
        XCTAssertFalse(measured.approximate)
    }

    func testBuild292UnicodeBoundaryRoundingAndOpaqueCachedPrefixAreExplicit() async throws {
        let value = await Task.detached {
            ContextTokenMeasurement.measure(rendered: "界🙂\nanswer", promptTokens: 5,
                withoutTools: nil, snippets: [.init(text: "界🙂", category: .reasoning, priority: 5),
                                             .init(text: "answer", category: .messages)],
                withoutReasoning: { "\nanswer" }, encode: { $0.count })
        }.value
        let measured = try XCTUnwrap(value)
        XCTAssertEqual(measured.total, 5)
        XCTAssertTrue(measured.approximate)
        XCTAssertNotEqual(measured.boundaryAdjustment, 0)
        let cached = try XCTUnwrap(measured.includingCachedPrefix(promptTokens: 105))
        XCTAssertEqual(cached.counts[.cached], 100)
        XCTAssertEqual(cached.counts[.reasoning], measured.counts[.reasoning])
        XCTAssertEqual(cached.total, 105, "A cached prefix is not scaled into the newly submitted tail")
        XCTAssertNil(measured.includingCachedPrefix(promptTokens: 4))
    }

    private final class ContextEncodingProbe: @unchecked Sendable {
        let lock = NSLock()
        private var calls = 0
        private var mainCalls = 0
        func encode(_ text: String) -> Int {
            lock.withLock { calls += 1; if Thread.isMainThread { mainCalls += 1 } }
            return text.utf8.count
        }
        var snapshot: (Int, Int) { lock.withLock { (calls, mainCalls) } }
    }

    @MainActor func testBuild292ContextMeasurementIsCachedPerPassAndTokenizerNeverRunsOnMain() async throws {
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
        let id = recorder.begin(backend: "MLX")
        recorder.capture(id, messages: [("user", "hello")], toolsJSON: nil)
        let probe = ContextEncodingProbe()
        recorder.measureRendered(id, text: "hello", tokens: 5, encode: { probe.encode($0) })
        await recorder.finishMeasurements()
        let first = probe.snapshot
        XCTAssertGreaterThan(first.0, 0)
        XCTAssertEqual(first.1, 0)
        for _ in 0..<100 {
            recorder.measureRendered(id, text: "hello", tokens: 5, encode: { probe.encode($0) })
            XCTAssertEqual(recorder.snapshot.passes.last?.tokenBreakdown?.total, 5)
        }
        await recorder.finishMeasurements()
        XCTAssertEqual(probe.snapshot.0, first.0)
    }

    func testBuild292PlanProvenanceRetainsBothUserAndToolRoles() async throws {
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
        recorder.attribute([
            .init(text: "PLAN", kind: .system, source: .application, role: "user", tokenCategory: .plan),
            .init(text: "PLAN", kind: .system, source: .application, role: "tool", tokenCategory: .plan)])
        let id = recorder.begin(backend: "MLX")
        recorder.capture(id, messages: [("user", "USER PLAN"), ("tool", "RESULT PLAN")], toolsJSON: nil)
        recorder.measureRendered(id, text: "USER PLAN|RESULT PLAN", tokens: 21, encode: { $0.utf8.count })
        await recorder.finishMeasurements()
        XCTAssertEqual(recorder.snapshot.passes.last?.tokenBreakdown?.counts[.plan], 8)
    }

    func testBuild292CompactionCountdownMatchesTheExistingTriggerAndHysteresis() {
        for previous in [nil, 10_000, 60_000] as [Int?] {
            let window = 65_536
            let threshold = ContextCompactionCountdown.agent(window: window, ratio: 0.85,
                                                            lastCompactedPromptTokens: previous)!
            XCTAssertTrue(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: threshold, window: window,
                ratio: 0.85, lastCompactedPromptTokens: previous))
            XCTAssertFalse(AgentMeasuredTranscriptPolicy.shouldCompact(tokens: threshold - 1, window: window,
                ratio: 0.85, lastCompactedPromptTokens: previous))
        }
        XCTAssertNil(ContextCompactionCountdown.chat(window: 8192, enabled: false, ratio: 0.85,
                                                     reservedOutput: 4096, sourceMessages: 5))
        XCTAssertNil(ContextCompactionCountdown.chat(window: 8192, enabled: true, ratio: 0.85,
                                                     reservedOutput: 4096, sourceMessages: 3))
        XCTAssertEqual(ContextCompactionCountdown.chat(window: 8192, enabled: true, ratio: 0.85,
                                                       reservedOutput: 4096, sourceMessages: 4), 4096)
    }

    @MainActor func testBuild292RuntimeRowsHideMissingDraftingReasoningAndToolTime() {
        var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX")
        pass.promptTokens = 20; pass.draftedTokens = 0; pass.acceptedTokens = 0
        pass.reasoningTokens = 0; pass.reasoningSeconds = 0
        var rows = GenerationMetricsPresentation.visibleRows(GenerationPassMetrics(pass))
        XCTAssertFalse(rows.contains { ["draft", "reasoning", "tools", "speed"].contains($0.id) })
        XCTAssertFalse(rows.contains { $0.value.contains("—") })
        pass.draftedTokens = 6; pass.acceptedTokens = 4; pass.toolExecutionSeconds = 0.25
        rows = GenerationMetricsPresentation.visibleRows(GenerationPassMetrics(pass))
        XCTAssertTrue(rows.contains { $0.id == "draft" && $0.value.hasPrefix("6 / 4 · ") && $0.value.contains("%") })
        XCTAssertTrue(rows.contains { $0.id == "tools" && $0.value.contains("0.25") })
    }

    @MainActor func testP7MTPActiveMetricsAndLocalizedAcceptance() throws {
        var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX · MTP")
        pass.draftedTokens = 8; pass.acceptedTokens = 6
        let metrics = GenerationPassMetrics(pass)
        let restored = try JSONDecoder().decode(GenerationPassMetrics.self, from: JSONEncoder().encode(metrics))
        XCTAssertEqual(restored.backend, "MLX · MTP")
        let english = GenerationMetricsPresentation.visibleRows(restored, locale: Locale(identifier: "en_US"))
        let german = GenerationMetricsPresentation.visibleRows(restored, locale: Locale(identifier: "de_DE"))
        XCTAssertEqual(english.first { $0.id == "draft" }?.value, "8 / 6 · 75.0%")
        XCTAssertTrue(try XCTUnwrap(german.first { $0.id == "draft" }?.value).contains("75,0"))
    }

    @MainActor func testBuild292ContextBreakdownNativeSpecimens() async throws {
        guard let destination = ProcessInfo.processInfo.environment["LLMINI_BUILD292_PHASE_B_SPECIMENS"] else {
            throw XCTSkip("Native Phase B specimen destination is opt-in")
        }
        let output = URL(fileURLWithPath: destination, isDirectory: true)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let fixture = TestFixtureDirectory.root.appendingPathComponent("build293-context-ui-\(UUID())")
        defer { try? FileManager.default.removeItem(at: fixture) }
        let engine = LLMEngine()
        let model = DiscoveredModel(inspection: ModelPackageInspection(canonicalURL: fixture, format: .mlxSafetensors,
            architecture: "qwen2", kind: .llm, capabilities: .init(contextWindow: 8192), weightLayout: nil,
            sizeBytes: 1, incompatibilities: [], preOpensThinking: false, directEntryCount: 0, isModelPackage: true))
        engine._installLoadedMetadataForTesting(model, tokensPerSecond: 20)
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let thread = ChatThread(); thread.agentMode = false; thread.contextTokens = 5400
        for dark in [false, true] {
            let view = RuntimeDetailsPanel(thread: thread).environment(runtime)
                .environment(\.colorScheme, dark ? .dark : .light)
            let host = NSHostingView(rootView: view)
            let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 500, height: 690),
                                  styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false; window.contentView = host
            window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            window.orderFront(nil)
            defer { window.orderOut(nil); window.close() }
            var previousHeight: CGFloat?
            for state in ["exact", "unavailable", "inconsistent", "approx"] {
                let available = state == "exact" || state == "approx"
                var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX")
                pass.contextCapacity = 8192; pass.promptTokens = 5400; pass.compactionTrigger = 6963
                pass.cachedPrefixNotObserved = true; pass.reusedTokens = 500; pass.evaluatedTokens = 4900; pass.cache = .reused
                pass.prepared = true; pass.completed = true; pass.generationTokens = 120; pass.decodeSeconds = 6
                pass.reasoningTokens = 20; pass.reasoningSeconds = 1; pass.answerTokens = 100; pass.answerSeconds = 5
                pass.prefillSeconds = 1.2; pass.firstTokenSeconds = 1.3
                if state != "unavailable" {
                    pass.tokenBreakdown = .init(counts: [.system: 590, .tools: 900, .skills: 380, .project: 450,
                        .plan: 150, .messages: 1300, .results: 900, .reasoning: 210, .other: 20], renderedTokens: 4900,
                        approximate: state == "approx", boundaryAdjustment: state == "approx" ? 2 : 0, usesEngineScaledCount: false)
                }
                if state == "inconsistent" { pass.promptTokens = 5500 }
                let snapshot = ContextRunInspection(runID: UUID(), threadID: thread.runtimeDescriptor.identity.threadID, passes: [pass])
                thread.contextInspectionData = try JSONEncoder().encode(snapshot)
                try await Task.sleep(for: .milliseconds(250))
                host.layoutSubtreeIfNeeded()
                let height = host.fittingSize.height
                if state == "unavailable", let previousHeight { XCTAssertLessThan(height, previousHeight, "The same open panel must shrink") }
                previousHeight = height
                XCTAssertGreaterThan(height, 100); XCTAssertLessThanOrEqual(height, 690)
                if !available { XCTAssertLessThan(height, 600, "Short content must not retain a690pt blank panel") }
                window.setContentSize(.init(width: 500, height: height))
                try await Task.sleep(for: .milliseconds(50))
                host.layoutSubtreeIfNeeded()
                XCTAssertEqual(engine.effectiveContextTokens, 8192)
                XCTAssertEqual(thread.contextTokens, 5400)
                XCTAssertEqual(GenerationMetricsPresentation.metrics(thread: thread, engine: engine)?.passes.last?.tokensPerSecond, 20)
                let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
                host.cacheDisplay(in: host.bounds, to: bitmap)
                let image = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                XCTAssertGreaterThan(image.count, 1024)
                let request = VNRecognizeTextRequest()
                request.recognitionLevel = .accurate; request.recognitionLanguages = ["en-US"]
                try VNImageRequestHandler(data: image).perform([request])
                let visibleText = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
                    .joined(separator: " ").lowercased().filter { $0.isLetter || $0.isNumber }
                XCTAssertEqual(visibleText.contains("measuredatpass1"), available,
                    "The same open panel must show the measured-pass caption only with a valid breakdown: \(state)")
                XCTAssertEqual(visibleText.contains("contextbreakdownisunavailableforthispass"), !available,
                    "Unavailable and measured captions must never be painted together: \(state)")
                XCTAssertEqual(visibleText.contains("other"), available,
                    "The new Other row follows the existing Runtime details layout: \(state)")
                let variant = state == "exact" ? "" : state + "-"
                try image.write(to: output.appendingPathComponent("item10-context-" + variant + (dark ? "dark" : "light") + ".png"))
                print("BUILD293_CONTEXT_SPECIMEN state=\(state) dark=\(dark) height=\(height)")
            }
        }
    }
}

extension ContextInspectionTests {
    func testBuild292DroppedThoughtIdenticalToUserTextIsNeverCountedAsRetainedReasoning() async throws {
        let rendered = "user: same thought\nassistant: answer"
        let value = await Task.detached {
            ContextTokenMeasurement.measure(rendered: rendered, promptTokens: rendered.utf8.count,
                withoutTools: nil, snippets: [.init(text: "same thought", category: .reasoning, priority: 5),
                    .init(text: "same thought", category: .messages)],
                withoutReasoning: { rendered }, encode: { $0.utf8.count })
        }.value
        let measured = try XCTUnwrap(value)
        XCTAssertNil(measured.counts[.reasoning])
        XCTAssertEqual(measured.counts[.messages], "same thought".utf8.count)
        XCTAssertFalse(measured.approximate)
    }
}

extension ContextInspectionTests {
    func testBuild293OptionalContextHintsNeverRejectANearLimitGenerationRequest() throws {
        let limit = 8 * 1_024 * 1_024
        let body: [String: Any] = ["op": "generate", "messages": [["role": "user", "content": String(repeating: "x", count: limit - 256)]]]
        let original = try JSONSerialization.data(withJSONObject: body, options: [.sortedKeys])
        XCTAssertLessThan(original.count, limit)
        let enriched = ContextTokenWireHints.adding(to: body, snippets: [
            .init(text: String(repeating: "hint", count: 20_000), category: .project, priority: 3)])
        XCTAssertEqual(try JSONSerialization.data(withJSONObject: enriched, options: [.sortedKeys]), original,
                       "Optional diagnostics must preserve the valid generation request verbatim at the limit")
        let bounded = ContextTokenWireHints.adding(to: ["op": "generate"], snippets: [
            .init(text: "guide", category: .skills, priority: 3),
            .init(text: String(repeating: "x", count: 40_000), category: .project, priority: 3)])
        XCTAssertEqual(bounded["context_hints_omitted"] as? Bool, true)
        XCTAssertEqual((bounded["context_snippets"] as? [Any])?.count, 1)
    }

    func testBuild293MalformedOptionalContextTelemetryDoesNotBreakWorkerMessages() throws {
        for detail in ["{\"counts\":\"bad\"}", "false", "[]", "{\"counts\":{},\"adjustment\":\"bad\",\"approximate\":false}"] {
            let raw = "{\"event\":\"prepared_metrics\",\"prompt_tokens\":42,\"reused_tokens\":0,\"context_measurement\":" + detail + "}"
            let message = try JSONDecoder().decode(ExternalMLXEngine.WorkerMessage.self, from: Data(raw.utf8))
            XCTAssertEqual(message.event, "prepared_metrics")
            XCTAssertEqual(message.promptTokens, 42)
            XCTAssertEqual(message.contextMeasurement?.valid, false)
        }
    }
}

extension ContextInspectionTests {
    @MainActor
    func testBuild293ContextMeasurementStartsAfterDecodeAndLargePromptsSkipBothCounterfactuals() async throws {
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
        let id = recorder.begin(backend: "MLX"), probe = ContextEncodingProbe()
        let text = "schema|" + String(repeating: "x", count: 600 * 1024)
        recorder.capture(id, messages: [("user", text), ("assistant", "<think>omitted</think>")], toolsJSON: "schema")
        recorder.measureRendered(id, text: text, tokens: text.utf8.count,
            withoutTools: { _ = probe.encode("tools render"); return "" },
            withoutReasoning: { _ = probe.encode("reasoning render"); return "" },
            hasTools: true, encode: { probe.encode($0) })
        for _ in 0..<20 { await Task.yield() }
        XCTAssertEqual(probe.snapshot.0, 0, "No diagnostic tokenizer or comparison runs beside decode")
        recorder.update(id) { $0.completed = true }
        await recorder.finishMeasurements()
        let measured = try XCTUnwrap(recorder.snapshot.passes.last?.tokenBreakdown)
        XCTAssertTrue(measured.approximate)
        XCTAssertEqual(measured.total, text.utf8.count)
        XCTAssertEqual(measured.counts[.tools], 6)
        XCTAssertEqual(probe.snapshot.0, 0, "A large fragment uses byte attribution; no tokenizer or comparison is invoked")
        XCTAssertTrue(measured.usesEngineScaledCount)
        XCTAssertEqual(probe.snapshot.1, 0)
    }

    func testBuild293CounterfactualByteBoundariesNeverSplitUnicodeScalars() async throws {
        let value = await Task.detached {
            ContextTokenMeasurement.measure(rendered: "éêX", promptTokens: 5, withoutTools: "êX",
                snippets: [.init(text: "êX", category: .messages)], encode: { $0.utf8.count })
        }.value
        let measured = try XCTUnwrap(value)
        XCTAssertEqual(measured.counts[.tools], 2)
        XCTAssertEqual(measured.counts[.messages], 3)
        XCTAssertFalse(measured.approximate)
    }

    func testBuild293GGUFMeasurementCallbackRunsOnlyAfterProducerCleanupJoins() async throws {
        let probe = ContextEncodingProbe()
        let generation = GGUFGeneration(afterCompletion: { _ = probe.encode("after join") }) { continuation in
            continuation.yield(.chunk("x"))
        }
        for try await _ in generation.stream {}
        XCTAssertEqual(probe.snapshot.0, 0)
        let joined = await generation.waitForCompletion()
        XCTAssertTrue(joined)
        XCTAssertEqual(probe.snapshot.0, 1)
        let cancelled = GGUFGeneration(afterCompletion: { _ = probe.encode("must not run") }) { _ in }
        cancelled.cancel()
        _ = await cancelled.waitForCompletion()
        XCTAssertEqual(probe.snapshot.0, 1)
    }
}

extension ContextInspectionTests {
    func testBuild293GGUFFiniteProducerInspectionSchedulingCost() async throws {
        struct Sample { let first: Double; let decode: Double; let gap: Double }
        let prompt = String(repeating: "a ", count: 160_000)
        let source = "{% for m in messages %}{{m.content}}{% endfor %}"
        var samples: [Bool: [Sample]] = [false: [], true: []]
        for iteration in 0..<12 {
            let inspection = [false, true, true, false][iteration % 4]
            let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID())
            let id = recorder.begin(backend: "GGUF")
            if inspection {
                recorder.capture(id, messages: [("user", prompt)], toolsJSON: nil)
                // Same existing formatter/byte tokenizer fixture as the cost
                // test; no model inference or separate native vocabulary.
                recorder.stageMeasurement(id) {
                    let rendered = try? GGUFPromptFormatter.embeddedToolPrompt(
                        [.init(role: "user", content: prompt)], template: source,
                        options: .init(reasoningStrength: .none, tools: .init(schemaJSON: "[]", names: [])), eosToken: "", reasoningFields: [])
                    guard let rendered else { return nil }
                    return ContextTokenMeasurement.measure(rendered: rendered, promptTokens: prompt.utf8.count, withoutTools: nil,
                        snippets: [.init(text: prompt, category: .messages)], encode: { $0.utf8.count })
                }
            }
            let start = ContinuousClock.now
            let generation = GGUFGeneration(afterCompletion: { if inspection { recorder.startMeasurement(id) } }) { continuation in
                for _ in 0..<128 {
                    try await Task.sleep(for: .microseconds(200))
                    continuation.yield(.chunk("x"))
                }
            }
            var first: ContinuousClock.Instant?, last = start
            for try await _ in generation.stream { if first == nil { first = .now }; last = .now }
            _ = await generation.waitForCompletion()
            let joined = ContinuousClock.now
            await recorder.finishMeasurements()
            if iteration >= 2, let first {
                samples[inspection, default: []].append(.init(first: ContextInspectionRecorder.seconds(start.duration(to: first)),
                    decode: 127 / ContextInspectionRecorder.seconds(first.duration(to: last)),
                    gap: ContextInspectionRecorder.seconds(joined.duration(to: .now))))
            }
        }
        func median(_ values: [Double]) -> Double { values.sorted()[values.count / 2] }
        for inspection in [false, true] {
            let values = try XCTUnwrap(samples[inspection])
            print("BUILD293_GGUF_SCHEDULING byte_fixture_tokens=320000 inspection=\(inspection) ttft_seconds=\(median(values.map(\.first))) decode_tps=\(median(values.map(\.decode))) between_pass_seconds=\(median(values.map(\.gap)))")
        }
    }
}

extension ContextInspectionTests {
    func testBuild293SingleRenderProvesDisjointReasoningAndRefusesAmbiguousDeletions() async throws {
        let result = await Task.detached {
            let thought = "same thought"
            let actual = "USER:same thought|A:answer1\(thought)|U:next|A:answer2界🙂|END"
            let stripped = "USER:same thought|A:answer1|U:next|A:answer2|END"
            return ContextTokenMeasurement.measure(rendered: actual, promptTokens: actual.utf8.count, withoutTools: nil,
                snippets: [.init(text: thought, category: .reasoning, priority: 5),
                           .init(text: "界🙂", category: .reasoning, priority: 5),
                           .init(text: "USER:same thought", category: .messages)],
                withoutReasoning: { stripped }, encode: { $0.utf8.count })
        }.value
        let measured = try XCTUnwrap(result)
        XCTAssertEqual(measured.counts[.reasoning], "same thought界🙂".utf8.count)
        XCTAssertEqual(measured.counts[.messages], "USER:same thought".utf8.count)
        XCTAssertFalse(measured.approximate)
        func proof(_ actual: String, _ comparison: String, _ candidates: [String]) -> [Range<Int>]? {
            ContextTokenMeasurement.reasoningDeletions(actual: Data(actual.utf8), comparison: Data(comparison.utf8), candidates: candidates)
        }
        XCTAssertNil(proof("xx", "x", ["x"]))
        XCTAssertNil(proof("ababa", "aba", ["ab", "ba"]))
        XCTAssertEqual(proof("AB", "", ["A", "B", "AB"]), [0..<2], "Equivalent adjacent segmentations are one deletion union")
        XCTAssertEqual(proof("user thought", "user thought", ["thought"]), [])
        XCTAssertNil(proof("reasoning:escaped\\n", "reasoning:", ["escaped\n"]))
        XCTAssertNil(proof(String(repeating: "x", count: 513), "", ["x"]))
        XCTAssertNil(proof("A", "", Array(repeating: "A", count: 257)))
        XCTAssertNil(proof("A", "", [String(repeating: "x", count: 2 * 1024 * 1024 + 1)]))
    }
}

extension ContextInspectionTests {
    @MainActor
    func testBuild293SavedPresentationDecodesOncePerDataChangeAndDropsStaleResults() async throws {
        let cache = SavedContextPresentation(), id = UUID()
        let first = ContextRunInspection(runID: UUID(), threadID: id)
        let second = ContextRunInspection(runID: UUID(), threadID: id)
        let firstData = try JSONEncoder().encode(first), secondData = try JSONEncoder().encode(second)
        for _ in 0..<100 { _ = cache.values(id: id, data: firstData) }
        XCTAssertEqual(cache.decodeCount, 1)
        _ = cache.values(id: id, data: secondData)
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while cache.values(id: id, data: secondData).0?.runID != second.runID, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(5))
        }
        for _ in 0..<100 { XCTAssertEqual(cache.values(id: id, data: secondData).0?.runID, second.runID) }
        XCTAssertEqual(cache.decodeCount, 2)
        let invalid = Data("invalid receipt".utf8)
        _ = cache.values(id: id, data: invalid)
        for _ in 0..<100 { XCTAssertNil(cache.values(id: id, data: invalid).0) }
        XCTAssertEqual(cache.decodeCount, 3, "Failed decodes are cached too")
    }

    func testBuild293RecorderPublishesStructuralEventsOutsideLockWithoutPerTokenInvalidation() {
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID()), probe = ContextEncodingProbe()
        let id = recorder.begin(backend: "MLX")
        recorder.setChangeObserver { _ = probe.encode(String(recorder.snapshot.passes.count)) }
        for _ in 0..<100 { recorder.recordToken(id, reasoning: false, seconds: 0.01) }
        XCTAssertEqual(probe.snapshot.0, 0)
        recorder.update(id) { $0.prepared = true; $0.promptTokens = 100 }
        XCTAssertEqual(probe.snapshot.0, 1)
        recorder.update(id) { $0.tokenBreakdown = .init(counts: [.messages: 100], renderedTokens: 100, approximate: false, boundaryAdjustment: 0, usesEngineScaledCount: false) }
        XCTAssertEqual(probe.snapshot.0, 2)
        recorder.firstOutput(id); recorder.firstOutput(id)
        XCTAssertEqual(probe.snapshot.0, 3, "First token is a one-shot event")
        recorder.update(id) { $0.prefillSeconds = 0.5 }
        XCTAssertEqual(probe.snapshot.0, 4)
        recorder.setChangeObserver(nil)
    }
}


extension ContextInspectionTests {
    @MainActor
    func testBuild293ChatDeletionClearsSavedReceiptCachesAndRejectsPendingDecode() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("SavedReceiptErase-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
        defer { try? store.shutdown() }
        let thread = try store.createThread(mode: .local)
        let id = thread.runtimeDescriptor.identity.threadID, cache = SavedContextPresentation()
        let data = try JSONEncoder().encode(ContextRunInspection(runID: UUID(), threadID: id))
        _ = cache.values(id: id, data: data)
        XCTAssertTrue(cache.cachedIdentifiers.contains(id))
        _ = try store.delete([thread])
        XCTAssertFalse(cache.cachedIdentifiers.contains(id))
        try await Task.sleep(for: .milliseconds(25))
        XCTAssertFalse(cache.cachedIdentifiers.contains(id), "A removed decode ticket cannot republish after deletion")
    }
}

extension ContextInspectionTests {
    private final class CaptureGate: @unchecked Sendable {
        private let lock = NSLock()
        private var claimed = false, finished = false
        let entered = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0)
        func claim() -> Bool { lock.withLock { if claimed { return false }; claimed = true; return true } }
        func finish() { lock.withLock { finished = true } }
        var isFinished: Bool { lock.withLock { finished } }
    }

    func testBuild293CaptureDoesNotHoldRecorderLockAndOlderCaptureCannotOverwriteNewerInput() async throws {
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID()), gate = CaptureGate()
        let id = recorder.begin(backend: "MLX")
        recorder.captureWorkForTesting = {
            if gate.claim() { gate.entered.signal(); _ = gate.release.wait(timeout: .now() + 3) }
        }
        let older = Task.detached { recorder.capture(id, messages: [("user", "older")], toolsJSON: nil, mediaCount: 1) }
        let entered = await Task.detached { gate.entered.wait(timeout: .now() + 2) == .success }.value
        XCTAssertTrue(entered)
        // A separate capture and snapshot must complete while old expensive
        // work is paused, before the old capture releases its gate.
        let newer = Task.detached {
            recorder.capture(id, messages: [("user", "newest input")], toolsJSON: nil, mediaCount: 2)
            let snapshot = recorder.snapshot
            gate.finish()
            return snapshot
        }
        let deadline = ContinuousClock.now.advanced(by: .seconds(1))
        while !gate.isFinished, ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(2)) }
        let finishedOutsideLock = gate.isFinished
        gate.release.signal()
        await older.value
        _ = await newer.value
        XCTAssertTrue(finishedOutsideLock)
        let pass = try XCTUnwrap(recorder.snapshot.passes.last)
        XCTAssertEqual(pass.mediaCount, 2)
        XCTAssertEqual(pass.sentBytes, "newest input".utf8.count)
        XCTAssertEqual(recorder.tokenSnippetsForWorker(id).map(\.text), ["newest input"])
    }

    func testBuild293CaptureCostAndConcurrentSnapshotWaitOnSixtySteps() async throws {
        var messages: [(role: String, text: String)] = []
        for step in 0..<60 {
            messages.append(("user", String(repeating: "a b ", count: 1_125) + String(step)))
            let thought = step < 40 ? "<think>" + String(repeating: "a a ", count: 250) + String(step) + "</think>" : ""
            messages.append(("assistant", thought + String(repeating: "b a ", count: 125) + String(step)))
        }
        let inputs = messages, bytes = messages.reduce(0) { $0 + $1.text.utf8.count }
        XCTAssertGreaterThanOrEqual(bytes, 300 * 1024)
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID()), gate = CaptureGate()
        let id = recorder.begin(backend: "MLX")
        recorder.attribute([.init(text: "a b ", kind: .repository, source: .project, role: "user")])
        let operation = Task.detached {
            let start = ContinuousClock.now
            recorder.capture(id, messages: inputs, toolsJSON: "[]")
            gate.finish()
            return ContextInspectionRecorder.seconds(start.duration(to: .now))
        }
        var maximumWait = 0.0, snapshots = 0
        repeat {
            let start = ContinuousClock.now
            _ = recorder.snapshot
            maximumWait = max(maximumWait, ContextInspectionRecorder.seconds(start.duration(to: .now)))
            snapshots += 1
            await Task.yield()
        } while !gate.isFinished
        let cost = await operation.value
        XCTAssertEqual(recorder.snapshot.passes.last?.sentBytes, bytes)
        XCTAssertEqual(recorder.tokenSnippetsForWorker(id).filter { $0.category == .reasoning }.count, 40)
        print("BUILD293_CAPTURE_COST steps=60 reasoning_blocks=40 bytes=\(bytes) seconds=\(cost) max_snapshot_wait_seconds=\(maximumWait) snapshots=\(snapshots)")
    }
}

extension ContextInspectionTests {
    private actor OptionalMeasurementGate {
        var began = false
        private var continuation: CheckedContinuation<Void, Never>?
        func waitIgnoringCancellation() async {
            began = true
            await withCheckedContinuation { continuation = $0 }
        }
        func release() { continuation?.resume(); continuation = nil }
    }
    private func stageUncooperativeMeasurement(_ recorder: ContextInspectionRecorder, gate: OptionalMeasurementGate) -> UUID {
        let id = recorder.begin(backend: "MLX")
        recorder.stageMeasurement(id) {
            await gate.waitIgnoringCancellation()
            return .init(counts: [.messages: 1], renderedTokens: 1, approximate: false, boundaryAdjustment: 0, usesEngineScaledCount: false)
        }
        recorder.update(id) { $0.completed = true }
        return id
    }
    private func waitForMeasurement(_ gate: OptionalMeasurementGate) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while !(await gate.began), ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(2)) }
        let began = await gate.began
        XCTAssertTrue(began)
    }

    func testBuild293NormalDiagnosticFinishHasOneDeadlineAndRejectsLatePublication() async throws {
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID()), gate = OptionalMeasurementGate()
        _ = stageUncooperativeMeasurement(recorder, gate: gate)
        try await waitForMeasurement(gate)
        let probe = ContextEncodingProbe()
        recorder.setChangeObserver { _ = probe.encode("changed") }
        let start = ContinuousClock.now
        await recorder.finishMeasurements()
        XCTAssertLessThan(ContextInspectionRecorder.seconds(start.duration(to: .now)), 1)
        XCTAssertNil(recorder.snapshot.passes.last?.tokenBreakdown)
        await gate.release()
        try await Task.sleep(for: .milliseconds(25))
        XCTAssertNil(recorder.snapshot.passes.last?.tokenBreakdown)
        XCTAssertEqual(probe.snapshot.0, 0)
        recorder.setChangeObserver(nil)
    }

    @MainActor
    func testBuild293StopEraseAndQuitCancelDiagnosticsBeforeUncancelledSupervisorCleanup() async throws {
        for action in ["stop", "erase", "quit"] {
            let root = TestFixtureDirectory.root.appendingPathComponent("DiagnosticCancel-\(UUID())")
            defer { try? FileManager.default.removeItem(at: root) }
            let engine = LLMEngine()
            let supervisor = RunSupervisor(), runtime = RuntimeCoordinator(engine: engine, runSupervisor: supervisor)
            let gate = OptionalMeasurementGate(), thread = ChatThread(), probe = ContextEncodingProbe()
            let handle = try supervisor.start(operation: { run in
                engine.beginContextInspection(runID: run.uuid, threadID: thread.runtimeDescriptor.identity.threadID)
                let recorder = engine.contextInspection!
                _ = self.stageUncooperativeMeasurement(recorder, gate: gate)
                try await Task.sleep(for: .seconds(30))
            }, cleanup: { run, outcome in
                XCTAssertFalse(Task.isCancelled, "Supervisor cleanup is a fresh uncancelled task")
                _ = await engine.finishGenerationAndTakeInspection(runID: run.uuid, cancelDiagnostics: outcome == .cancelled)
                _ = probe.encode("cleanup finished")
            })
            try await waitForMeasurement(gate)
            let recorder = try XCTUnwrap(engine.contextInspection)
            let start = ContinuousClock.now
            switch action {
            case "quit": try await runtime.shutdown()
            case "erase":
                engine.cancelContextDiagnostics(threadID: thread.runtimeDescriptor.identity.threadID)
                runtime.invalidateSession(for: thread.runtimeDescriptor)
                _ = runtime.cancel(runID: handle.id)
                _ = try await runtime.wait(for: handle)
            default:
                _ = runtime.cancel(runID: handle.id)
                _ = try await runtime.wait(for: handle)
            }
            XCTAssertLessThan(ContextInspectionRecorder.seconds(start.duration(to: .now)), 0.5, action)
            XCTAssertEqual(probe.snapshot.0, 1)
            XCTAssertNil(recorder.snapshot.passes.last?.tokenBreakdown)
            await gate.release()
            try await Task.sleep(for: .milliseconds(20))
            XCTAssertNil(recorder.snapshot.passes.last?.tokenBreakdown)
        }
    }

    @MainActor
    func testBuild293QuitDuringFinishingClosesDiagnosticDeadlineImmediately() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("DiagnosticFinishing-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        let supervisor = RunSupervisor(), runtime = RuntimeCoordinator(engine: engine, runSupervisor: supervisor)
        let gate = OptionalMeasurementGate()
        _ = try supervisor.start(operation: { run in
            engine.beginContextInspection(runID: run.uuid, threadID: UUID())
            _ = self.stageUncooperativeMeasurement(engine.contextInspection!, gate: gate)
            try await self.waitForMeasurement(gate)
        }, cleanup: { run, _ in
            _ = await engine.finishGenerationAndTakeInspection(runID: run.uuid)
        })
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while true {
            if case .finishing = supervisor.state { break }
            if ContinuousClock.now >= deadline { XCTFail("Run did not reach finishing"); break }
            try await Task.sleep(for: .milliseconds(2))
        }
        let start = ContinuousClock.now
        try await runtime.shutdown()
        XCTAssertLessThan(ContextInspectionRecorder.seconds(start.duration(to: .now)), 0.2)
        await gate.release()
    }
}

extension ContextInspectionTests {
    func testBuild293LatestPendingMeasurementWaitsForItsOwnDecodeAndRetainsOnlyOneRunningSlot() async throws {
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID()), gate = OptionalMeasurementGate()
        _ = stageUncooperativeMeasurement(recorder, gate: gate)
        try await waitForMeasurement(gate)
        let probe = ContextEncodingProbe()
        let readyButReplaced = recorder.begin(backend: "MLX")
        recorder.stageMeasurement(readyButReplaced) {
            _ = probe.encode("must be replaced")
            return nil
        }
        recorder.update(readyButReplaced) { $0.completed = true }
        var latest: UUID?
        for _ in 0..<50 {
            let id = recorder.begin(backend: "MLX"); latest = id
            recorder.stageMeasurement(id) {
                _ = probe.encode("latest")
                return .init(counts: [.messages: 1], renderedTokens: 1, approximate: false, boundaryAdjustment: 0, usesEngineScaledCount: false)
            }
        }
        await gate.release()
        try await Task.sleep(for: .milliseconds(25))
        XCTAssertEqual(probe.snapshot.0, 0, "An old completion cannot start a new pass's staged work beside decode")
        recorder.update(try XCTUnwrap(latest)) { $0.completed = true }
        await recorder.finishMeasurements()
        XCTAssertEqual(probe.snapshot.0, 1, "Only the newest pending pass remains")
        XCTAssertEqual(recorder.snapshot.passes.last?.tokenBreakdown?.total, 1)
        XCTAssertEqual(recorder.snapshot.passes.dropLast().compactMap(\.tokenBreakdown).count, 0)
    }

    @MainActor
    func testBuild293OrdinaryCacheInvalidationDoesNotCloseHealthyRunDiagnostics() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("DiagnosticCacheReset-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine(), thread = ChatThread()
        engine.beginContextInspection(runID: UUID(), threadID: thread.runtimeDescriptor.identity.threadID)
        let recorder = try XCTUnwrap(engine.contextInspection)
        engine.invalidateSession(for: thread.runtimeDescriptor)
        engine.invalidateAllSessions()
        let id = recorder.begin(backend: "MLX")
        recorder.capture(id, messages: [("user", "hello")], toolsJSON: nil)
        recorder.measureRendered(id, text: "hello", tokens: 5, encode: { $0.utf8.count })
        recorder.update(id) { $0.completed = true }
        await recorder.finishMeasurements()
        XCTAssertEqual(recorder.snapshot.passes.last?.tokenBreakdown?.counts[.messages], 5)
        engine.contextInspection = nil
    }
}

extension ContextInspectionTests {
    func testBuild293CloseRejectsInFlightCaptureAndGGUFAfterJoinScheduling() async throws {
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: UUID()), gate = CaptureGate(), probe = ContextEncodingProbe()
        let id = recorder.begin(backend: "GGUF")
        recorder.captureWorkForTesting = { gate.entered.signal(); _ = gate.release.wait(timeout: .now() + 3) }
        let capture = Task.detached { recorder.capture(id, messages: [("user", "must be erased")], toolsJSON: nil) }
        let entered = await Task.detached { gate.entered.wait(timeout: .now() + 2) == .success }.value
        XCTAssertTrue(entered)
        recorder.stageMeasurement(id) { _ = probe.encode("must not start"); return nil }
        let generation = GGUFGeneration(afterCompletion: { recorder.startMeasurement(id) }) { _ in }
        for try await _ in generation.stream {}
        recorder.cancelMeasurements()
        gate.release.signal(); await capture.value
        _ = await generation.waitForCompletion()
        XCTAssertEqual(probe.snapshot.0, 0)
        XCTAssertTrue(recorder.tokenSnippetsForWorker(id).isEmpty)
        XCTAssertTrue(recorder.snapshot.passes.last?.blocks.isEmpty == true)
    }
}

extension ContextInspectionTests {
    @MainActor
    func testBuild293BreakdownKeepsNewestMeasuredPassDuringDecodeForLiveAndSavedRuns() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("MeasuredPass-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine(), thread = ChatThread()
        engine.beginContextInspection(runID: UUID(), threadID: thread.runtimeDescriptor.identity.threadID)
        let recorder = try XCTUnwrap(engine.contextInspection)
        for _ in 0..<2 { _ = recorder.begin(backend: "MLX") }
        let measured = recorder.begin(backend: "MLX")
        recorder.update(measured) {
            $0.promptTokens = 30; $0.contextCapacity = 8192; $0.compactionTrigger = 6963; $0.completed = true
            $0.tokenBreakdown = .init(counts: [.messages: 30], renderedTokens: 30, approximate: false, boundaryAdjustment: 0, usesEngineScaledCount: false)
        }
        let generating = recorder.begin(backend: "MLX")
        recorder.update(generating) { $0.prepared = true; $0.promptTokens = 40 }
        let selected = try XCTUnwrap(ContextInspectionPresentation.breakdownPass(thread: thread, engine: engine))
        XCTAssertEqual(selected.id, measured); XCTAssertEqual(selected.number, 3)
        XCTAssertEqual(selected.compactionTrigger! - selected.tokenBreakdown!.total, 6933)
        let before = try JSONEncoder().encode(recorder.snapshot)
        recorder.update(generating) {
            $0.completed = true; $0.contextCapacity = 8192; $0.compactionTrigger = 6963
            $0.tokenBreakdown = .init(counts: [.messages: 40], renderedTokens: 40, approximate: false, boundaryAdjustment: 0, usesEngineScaledCount: false)
        }
        XCTAssertEqual(ContextInspectionPresentation.breakdownPass(thread: thread, engine: engine)?.id, generating)
        let after = try JSONEncoder().encode(recorder.snapshot)
        engine.contextInspection = nil
        for (data, expected) in [(before, measured), (after, generating)] {
            thread.contextInspectionData = data
            let deadline = ContinuousClock.now.advanced(by: .seconds(2))
            while ContextInspectionPresentation.breakdownPass(thread: thread, engine: engine)?.id != expected, ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(5))
            }
            XCTAssertEqual(ContextInspectionPresentation.breakdownPass(thread: thread, engine: engine)?.id, expected)
        }
        engine.beginContextInspection(runID: UUID(), threadID: thread.runtimeDescriptor.identity.threadID)
        let fresh = try XCTUnwrap(engine.beginInspectionPass(backend: "MLX"))
        let unavailable = try XCTUnwrap(ContextInspectionPresentation.breakdownPass(thread: thread, engine: engine))
        XCTAssertEqual(unavailable.id, fresh.id)
        XCTAssertNil(unavailable.tokenBreakdown, "A new run cannot inherit the previous run's measurement")
        engine.contextInspection = nil
    }
}

extension ContextInspectionTests {
    @MainActor
    func testBuild293SavedDecodeCounterDoesNotNotifyObserversDuringValuesEvaluation() async throws {
        let cache = SavedContextPresentation(), id = UUID()
        let counterChanges = ContextEncodingProbe(), receiptChanges = ContextEncodingProbe()
        withObservationTracking { _ = cache.decodeCount } onChange: { _ = counterChanges.encode("counter changed") }
        withObservationTracking { _ = cache.revision } onChange: { _ = receiptChanges.encode("receipt changed") }
        let data = try JSONEncoder().encode(ContextRunInspection(runID: UUID(), threadID: id))
        _ = cache.values(id: id, data: data)
        XCTAssertEqual(cache.decodeCount, 1)
        XCTAssertEqual(counterChanges.snapshot.0, 0, "Bookkeeping during a view read must not mutate observed state")
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while cache.revision == 0, ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(5)) }
        XCTAssertEqual(receiptChanges.snapshot.0, 1, "The completed receipt still invalidates presentation")
        XCTAssertEqual(counterChanges.snapshot.0, 0)
    }
}


#if DEBUG
extension ContextInspectionTests {
    @MainActor func testBuild293RuntimeDetailsEqualMetricsNativeSpecimens() async throws {
        guard ProcessInfo.processInfo.environment["LLMINI_BUILD293_OSS_SCREENS"] == "1",
              ProcessInfo.processInfo.environment["LLMINI_WORKSPACE_POLISH_OUTPUT"] != nil else {
            throw XCTSkip("Runtime detail specimens require an isolated opt-in host")
        }
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let thread = ChatThread(); thread.agentMode = false
        let host = NSHostingView(rootView: AnyView(EmptyView()))
        let window = NSWindow(contentRect: .init(x: 0, y: 0, width: RuntimeDetailsPanel.width, height: 690),
            styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.contentView = host; window.orderFront(nil)
        defer { window.orderOut(nil); window.contentView = nil; window.close() }
        func descendants(_ view: NSView) -> [NSView] { [view] + view.subviews.flatMap(descendants) }
        for full in [false, true] {
            if full {
                var pass = ContextPassInspection(id: UUID(), number: 120, backend: "MLX")
                pass.contextCapacity = 262144; pass.promptTokens = 131072; pass.compactionTrigger = 222822
                pass.prepared = true; pass.completed = true; pass.generationTokens = 1205; pass.decodeSeconds = 10
                pass.reusedTokens = 65536; pass.evaluatedTokens = 65536
                pass.reasoningTokens = 999; pass.reasoningSeconds = 12345.67
                pass.answerTokens = 206; pass.answerSeconds = 20; pass.prefillSeconds = 10; pass.firstTokenSeconds = 11
                pass.tokenBreakdown = .init(counts: [.system: 20000, .tools: 20000, .skills: 20000, .project: 20000,
                    .plan: 10000, .messages: 20000, .results: 20000, .reasoning: 1072], renderedTokens: 131072,
                    approximate: false, boundaryAdjustment: 0, usesEngineScaledCount: false)
                thread.contextInspectionData = try JSONEncoder().encode(ContextRunInspection(runID: UUID(), threadID: thread.id, passes: [pass]))
            } else { thread.contextInspectionData = nil }
            for long in [false, true] {
                let values = RuntimeMetricValues(contextUsed: long ? 131100 : 800, contextLimit: long ? 262100 : 8192,
                    memoryUsedGB: long ? 31.99 : 4.25, totalMemoryGB: long ? 128 : 32, tokensPerSecond: long ? 120.5 : 8.5)
                for dark in [false, true] {
                    let name = "g6-\(full ? "full" : "empty")-\(long ? "long" : "short")-\(dark ? "dark" : "light")"
                    host.rootView = AnyView(RuntimeDetailsPanel(thread: thread, metricValues: values).environment(runtime)
                        .environment(\.colorScheme, dark ? .dark : .light).environment(\.inspectsConversationGeometry, true))
                    window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
                    try await Task.sleep(for: .milliseconds(200)); host.layoutSubtreeIfNeeded()
                    let height = host.fittingSize.height
                    XCTAssertEqual(host.fittingSize.width, RuntimeDetailsPanel.width, accuracy: 0.5)
                    XCTAssertLessThanOrEqual(height, 690)
                    window.setContentSize(.init(width: RuntimeDetailsPanel.width, height: height))
                    try await Task.sleep(for: .milliseconds(100)); host.layoutSubtreeIfNeeded()
                    let all = descendants(host)
                    let chips = try ["context", "memory", "speed"].map { metric in
                        let view = try XCTUnwrap(all.first { $0.identifier?.rawValue == "conversation.geometry.runtime-metric-" + metric })
                        return view.convert(view.bounds, to: host)
                    }
                    for chip in chips {
                        XCTAssertEqual(chip.height, chips[0].height, accuracy: 0.5, name)
                        XCTAssertEqual(chip.width, chips[0].width, accuracy: 0.5, name)
                        XCTAssertEqual(chip.width, 118, accuracy: 0.5, name)
                        XCTAssertGreaterThanOrEqual(chip.minX, 11.5)
                        XCTAssertLessThanOrEqual(chip.maxX, 378.5)
                    }
                    XCTAssertEqual(chips.last!.maxX, 378, accuracy: 0.5, "Equal tiles fill the content width")
                    let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
                    host.cacheDisplay(in: host.bounds, to: bitmap)
                    let image = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                    let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate; request.recognitionLanguages = ["en-US"]
                    try VNImageRequestHandler(data: image).perform([request])
                    let text = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ")
                    let normalized = text.lowercased().filter { $0.isLetter || $0.isNumber }
                    XCTAssertEqual(normalized.contains("measuredatpass120"), full, text)
                    XCTAssertEqual(normalized.contains("1234567s"), full, text)
                    let rowFrames = all.filter {
                        let id = $0.identifier?.rawValue ?? ""
                        return id.hasPrefix("conversation.geometry.runtime-context-row-") || id == "conversation.geometry.runtime-pass-row"
                    }.map { $0.convert($0.bounds, to: host) }
                    XCTAssertEqual(rowFrames.isEmpty, !full)
                    if full { XCTAssertGreaterThanOrEqual(rowFrames.count, 10) }
                    for row in rowFrames {
                        XCTAssertGreaterThanOrEqual(row.minX, 11.5)
                        XCTAssertLessThanOrEqual(row.maxX, 378.5, "Context/pass rows must fit the fixed panel")
                    }
                    if long {
                        for value in ["131.1K", "262.1K", "31.99", "128", "120.5"] {
                            XCTAssertTrue(text.contains(value), "Untruncated number \(value): \(text)")
                        }
                    }
                    let compactHost = NSHostingView(rootView: EngineStatusView(thread: thread, compact: true, values: values).environment(runtime))
                    let compactSize = compactHost.fittingSize
                    XCTAssertEqual(compactSize.height, 28, accuracy: 0.5, "Toolbar metrics retain their compact height")
                    XCTAssertLessThan(compactSize.width, 400)
                }
            }
        }
    }
}
#endif

/// Streaming display tests use fragmented synthetic output and never load a model.
final class StreamedFilePreviewTests: XCTestCase {
    @MainActor
    func testPreviewControlVisibilityTracksOnlyPublishedFileSnapshots() {
        let presentation = StreamedFilePreviewPresentation(), progress = GenerationTokenProgress()
        XCTAssertFalse(StreamedFilePreviewPresentation.hasPreview(in: nil))
        for fragment in ["<think>Reasoning about the task", "</think>",
                         "<tool_call><function=read_file><parameter=path>App.swift</parameter></function></tool_call>"] {
            progress.recordToken(decoded: fragment); progress.flushTargetParserForTesting()
            XCTAssertFalse(StreamedFilePreviewPresentation.hasPreview(in: progress.snapshot))
        }
        for tool in ["write_file", "edit_file", "replace_file_lines"] {
            let progress = GenerationTokenProgress()
            progress.recordToken(decoded: "<tool_call><function=\(tool)><parameter=path>App.swift</parameter>")
            progress.flushTargetParserForTesting()
            XCTAssertFalse(StreamedFilePreviewPresentation.hasPreview(in: progress.snapshot), "A target alone is not a preview")
            progress.recordToken(decoded: "<parameter=\(tool == "write_file" ? "content" : "new_text")>let value = 42")
            progress.flushTargetParserForTesting()
            presentation.update(progress.snapshot)
            XCTAssertTrue(StreamedFilePreviewPresentation.hasPreview(in: progress.snapshot), tool)
            XCTAssertTrue(presentation.isVisible)
            progress.finish(); presentation.update(progress.snapshot)
            XCTAssertFalse(StreamedFilePreviewPresentation.hasPreview(in: progress.snapshot))
            XCTAssertFalse(presentation.isVisible)
        }
    }

    private func feed(_ source: String, to lexer: StreamedFileTargetLexer, seed: UInt64 = 31,
                      check: (() -> Void)? = nil) {
        var rest = source[...], random = seed
        while !rest.isEmpty {
            random = random &* 6364136223846793005 &+ 1
            let fragment = rest.prefix(Int(random % 7) + 1)
            lexer.consume(String(fragment)); rest = rest.dropFirst(fragment.count)
            check?()
        }
    }

    func testRealQwenXMLAndJSONRevealOnlyClosedPathInEitherParameterOrder() {
        for xml in [false, true] {
            for contentFirst in [false, true] {
                for seed in 1...16 {
                    let lexer = StreamedFileTargetLexer()
                    feed(xml ? "<tool_call>\n<function=write_file>\n" : #"<tool_call>{"name":"write_file","arguments":{"#,
                         to: lexer, seed: UInt64(seed))
                    let content = xml ? "<parameter=content>let greeting = &quot;hi&quot;\n</parameter>"
                        : #""content":"let greeting = \"hi\"\n", "#
                    if contentFirst { feed(content, to: lexer, check: { XCTAssertNil(lexer.target) }) }
                    feed(xml ? "<parameter=path>Sources/App.swift" : #""path":"Sources/App.swift"#,
                         to: lexer, check: { XCTAssertNil(lexer.target) })
                    feed(xml ? "</parameter>" : "\"", to: lexer)
                    XCTAssertEqual(lexer.target, "App.swift", "xml=\(xml), contentFirst=\(contentFirst), seed=\(seed)")
                    if !contentFirst { feed(xml ? content : "," + String(content.dropLast(2)), to: lexer) }
                    XCTAssertTrue(lexer.isWriting)
                    XCTAssertEqual(lexer.makePreview().document.text, "let greeting = \"hi\"\n")
                    feed(xml ? "</function>\n</tool_call>" : "}}</tool_call>", to: lexer)
                    XCTAssertNil(lexer.target); XCTAssertFalse(lexer.content.started)
                }
            }
        }
    }

    func testContentDecodesJSONUnicodeEncodedArgumentsXMLEntitiesAndCDATA() throws {
        let expected = "let café = \"😀\"\n<node> & / \\ end"
        let escaped = #""let caf\u00e9 = \"\uD83D\uDE00\"\n<node> & / \\ end""#
        let inner = #"{"content":"# + escaped + #", "path":"Unicode.swift"}"#
        let encoded = String(decoding: try JSONEncoder().encode(inner), as: UTF8.self)
        let sources = [
            #"<tool_call>{"name":"write_file","arguments":{"content":"# + escaped,
            #"<tool_call>{"name":"write_file","arguments":"# + encoded + "}",
            "<tool_call><function=write_file><parameter=content>let caf&#xE9; = &quot;&#128512;&quot;\n&lt;node&gt; &amp; / \\ end",
            "<tool_call><function=write_file><parameter=content><![CDATA[" + expected + "]]>"
        ]
        for source in sources {
            let lexer = StreamedFileTargetLexer(); feed(source, to: lexer)
            XCTAssertEqual(lexer.makePreview().document.text, expected, source)
        }
        let lexer = StreamedFileTargetLexer()
        let longTag = "<" + String(repeating: "T", count: 2048) + ">"
        feed("<tool_call><function=write_file><parameter=content>" + longTag, to: lexer)
        XCTAssertEqual(lexer.makePreview().document.text, longTag)
    }

    func testContentTailHasConstantCapacityOnFourThousandTokensAndLargerCalls() {
        let lexer = StreamedFileTargetLexer()
        feed(#"<tool_call>{"name":"write_file","arguments":{"path":"App.swift","content":"# + "\"", to: lexer)
        let chunk = "// café 😀 line\n"
        for _ in 0..<4_000 { lexer.consume("// café 😀 line\\n") }
        XCTAssertLessThanOrEqual(lexer.content.retainedBytes, 64 * 1024)
        let first = lexer.makePreview()
        XCTAssertTrue(first.document.text?.hasSuffix(chunk) == true)
        let retained = lexer.content.retainedBytes
        for _ in 0..<4_000 { lexer.consume("// café 😀 line\\n") }
        XCTAssertEqual(lexer.content.retainedBytes, retained)
        XCTAssertLessThanOrEqual(lexer.makePreview().document.text?.utf8.count ?? Int.max, 64 * 1024)
        XCTAssertTrue(lexer.makePreview().document.isTruncated)
    }

    func testWritingCounterExcludesPriorReasoningAndResetsForEachCall() {
        for xml in [true, false] {
            let progress = GenerationTokenProgress()
            progress.prepare(renderedSuffix: "<think>")
            for _ in 0..<618 { progress.recordToken(decoded: "reasoning ") }
            progress.recordToken(decoded: "</think>")
            for name in ["first.txt", "second.txt"] {
                progress.recordToken(decoded: xml
                    ? "<tool_call><function=write_file><parameter=path>\(name)</parameter><parameter=content>"
                    : "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"path\":\"\(name)\",\"content\":\"")
                progress.flushTargetParserForTesting()
                XCTAssertEqual(progress.snapshot.writingTokens, 1)
                XCTAssertTrue(progress.snapshot.label()?.hasSuffix(" · " + String(localized: "\(1) tokens")) == true)
                for _ in 0..<10 { progress.recordToken(decoded: "x") }
                progress.flushTargetParserForTesting()
                XCTAssertEqual(progress.snapshot.writingTokens, 11)
                progress.recordToken(decoded: xml ? "</parameter></function></tool_call>" : "\"}}</tool_call>")
                progress.flushTargetParserForTesting()
                XCTAssertEqual(progress.snapshot.writingTokens, 0)
            }
            XCTAssertGreaterThan(progress.count, 618)
            progress.finish(); XCTAssertEqual(progress.snapshot.writingTokens, 0)
        }
    }

    func testWritingCounterAlsoKeepsEditToolStatusCounts() {
        for name in ["edit_file", "replace_file_lines"] {
            let progress = GenerationTokenProgress()
            progress.prepare(renderedSuffix: "<think>")
            for _ in 0..<618 { progress.recordToken(decoded: "reasoning ") }
            progress.recordToken(decoded: "</think><tool_call><function=\(name)><parameter=path>App.swift</parameter>")
            for _ in 0..<10 { progress.recordToken() }
            progress.flushTargetParserForTesting()
            XCTAssertEqual(progress.snapshot.writingTokens, 11)
            XCTAssertTrue(progress.snapshot.label()?.hasSuffix(String(localized: "\(11) tokens")) == true)
            XCTAssertNil(progress.snapshot.filePreview)
            progress.finish()
        }
    }

    func testWritingCounterUsesProducerTokensBeforeAndAfterTheFilename() {
        let progress = GenerationTokenProgress()
        progress.recordToken(decoded: "<tool_call><function=write_file><parameter=content>hello")
        for _ in 1..<1240 { progress.recordToken() }
        progress.flushTargetParserForTesting()
        XCTAssertEqual(progress.snapshot.label(now: progress.snapshot.toolStartedAt ?? 0), "Writing a file… · 0:00 · " + String(localized: "\(1240.formatted()) tokens"))
        progress.recordToken(decoded: "</parameter><parameter=path>App.swift</parameter>")
        progress.flushTargetParserForTesting()
        XCTAssertEqual(progress.snapshot.label(now: progress.snapshot.toolStartedAt ?? 0), "Writing App.swift… · 0:00 · " + String(localized: "\(1241.formatted()) tokens"))
        XCTAssertEqual(progress.snapshot.generatedTokens, progress.count)
        progress.discardToken(); XCTAssertEqual(progress.snapshot.generatedTokens, 1240)
        progress.finish(); XCTAssertNil(progress.snapshot.label()); XCTAssertNil(progress.snapshot.filePreview)
    }

    @MainActor
    func testPanelLifecycleStopNewPassAndRealResultClearTransientText() async throws {
        let presentation = StreamedFilePreviewPresentation()
        let progress = GenerationTokenProgress()
        progress.recordToken(decoded: #"<tool_call>{"name":"write_file","arguments":{"path":"App.swift","content":"private canary"#)
        progress.flushTargetParserForTesting()
        presentation.update(progress.snapshot)
        XCTAssertTrue(presentation.isVisible)
        XCTAssertEqual(presentation.preview?.document.text, "private canary")
        progress.finish() // Native Stop and normal pass completion share this boundary.
        presentation.update(progress.snapshot)
        XCTAssertFalse(presentation.isVisible); XCTAssertNil(presentation.preview)
        try await Task.sleep(for: .milliseconds(300))
        presentation.update(progress.snapshot); XCTAssertFalse(presentation.isVisible)
        let next = GenerationTokenProgress()
        presentation.update(next.snapshot); XCTAssertFalse(presentation.isVisible)
        next.recordToken(decoded: "<tool_call><function=write_file><parameter=content>fresh")
        next.flushTargetParserForTesting(); presentation.update(next.snapshot)
        XCTAssertEqual(presentation.preview?.document.text, "fresh")
        next.recordToken(decoded: "</parameter></function></tool_call>")
        next.flushTargetParserForTesting(); presentation.update(next.snapshot)
        XCTAssertFalse(presentation.isVisible, "The real tool/result owns the normal file view now")
        presentation.update(nil); XCTAssertNil(presentation.preview)
        let external = ExternalMLXEngine.GenerationProgress()
        external.recordValidatedToken(decoded: "<tool_call><function=write_file><parameter=content>external")
        external.activity.flushTargetParserForTesting()
        presentation.update(external.activity.snapshot); XCTAssertTrue(presentation.isVisible)
        external.finish()
        external.recordValidatedToken(decoded: "late output")
        presentation.update(external.activity.snapshot); XCTAssertFalse(presentation.isVisible)
    }

    @MainActor
    func testOverloadFailsClosedWithoutStoppingTokenAccountingOrLeakingAQueuedPreview() async throws {
        let progress = GenerationTokenProgress(), presentation = StreamedFilePreviewPresentation()
        progress.recordToken(decoded: "<tool_call><function=write_file><parameter=content>first")
        progress.flushTargetParserForTesting(); presentation.update(progress.snapshot)
        XCTAssertTrue(presentation.isVisible)
        let entered = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0)
        progress.blockTargetParserForTesting(entered: entered, release: release)
        XCTAssertEqual(entered.wait(timeout: .now() + 2), .success)
        for _ in 0..<40 { progress.recordToken(decoded: String(repeating: "x", count: 8192)) }
        presentation.update(progress.snapshot)
        XCTAssertFalse(presentation.isVisible)
        XCTAssertEqual(progress.count, 41)
        XCTAssertEqual(progress.targetPendingBytesForTesting, 0)
        release.signal(); progress.flushTargetParserForTesting()
        try await Task.sleep(for: .milliseconds(300))
        XCTAssertNil(progress.snapshot.filePreview)
        progress.finish()
        let next = GenerationTokenProgress()
        next.recordToken(decoded: "<tool_call><function=write_file><parameter=content>new pass")
        next.flushTargetParserForTesting(); presentation.update(next.snapshot)
        XCTAssertTrue(presentation.isVisible)
    }

    func testEditPreviewShowsTheReplacementTextInBothCallFormats() async throws {
        let xml = GenerationTokenProgress()
        xml.recordToken(decoded: "<tool_call><function=edit_file><parameter=path>App.swift</parameter><parameter=old_string>let a = 1</parameter><parameter=new_string>let a = 2")
        try await Self.waitForPublishedPreview(xml, text: "let a = 2")
        XCTAssertEqual(xml.snapshot.filePreview?.document.text, "let a = 2")
        xml.finish()
        let json = GenerationTokenProgress()
        json.recordToken(decoded: #"<tool_call>{"name":"edit_file","arguments":{"path":"App.swift","old_string":"let a = 1","new_string":"let a = 3"#)
        // Exact text: the removed old_string is never shown as written.
        try await Self.waitForPublishedPreview(json, text: "let a = 3")
        XCTAssertEqual(json.snapshot.filePreview?.document.text, "let a = 3")
        json.finish()
    }

    func testPublicationIsThrottledAndFlushesTheLatestTailAfterABurst() async throws {
        let progress = GenerationTokenProgress()
        progress.recordToken(decoded: "<tool_call><function=write_file><parameter=content>first")
        progress.flushTargetParserForTesting()
        let first = try XCTUnwrap(progress.snapshot.filePreview)
        for _ in 0..<20 { progress.recordToken(decoded: " next") }
        progress.flushTargetParserForTesting()
        XCTAssertEqual(progress.snapshot.filePreview?.revision, first.revision)
        try await Self.waitForPublishedPreview(progress, text: "first" + String(repeating: " next", count: 20))
        let last = try XCTUnwrap(progress.snapshot.filePreview)
        XCTAssertNotEqual(last.revision, first.revision)
        XCTAssertEqual(last.document.text, "first" + String(repeating: " next", count: 20))
        for _ in 0..<100 { XCTAssertEqual(progress.snapshot.filePreview?.revision, last.revision) }
        progress.finish()
    }
}

extension StreamedFilePreviewTests {
    // Off-main context persistence and rendering can compete with the utility
    // parser. Observe the real deferred publication rather than assuming a
    // fixed sleep also joins dispatch; callers retain their exact assertions.
    private static func waitForPublishedPreview(_ progress: GenerationTokenProgress, text: String) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(2))
        while progress.snapshot.filePreview?.document.text != text, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
    }

    @MainActor
    func testNativeStreamingPanelRendersGrowingTextWithTheExistingFileViewer() async throws {
        func viewers(_ view: NSView) -> [WorkspaceFileScrollView] {
            (view as? WorkspaceFileScrollView).map { [$0] } ?? view.subviews.flatMap(viewers)
        }
        for dark in [false, true] {
            let progress = GenerationTokenProgress(), presentation = StreamedFilePreviewPresentation()
            let source = "import SwiftUI\n\nstruct AppView: View {\n    var body: some View {\n        Text(\"Hello, world\")\n    }\n}\n"
            progress.recordToken(decoded: "<tool_call><function=write_file><parameter=path>App.swift</parameter><parameter=content>" + source)
            progress.flushTargetParserForTesting(); presentation.update(progress.snapshot)
            let host = NSHostingView(rootView: StreamedFilePreviewPane(presentation: presentation)
                .environment(\.colorScheme, dark ? .dark : .light))
            let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 550, height: 420),
                                  styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false; window.contentView = host
            window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            window.orderFront(nil)
            defer { window.orderOut(nil); window.close() }
            try await Task.sleep(for: .milliseconds(80)); host.layoutSubtreeIfNeeded()
            let viewer = try XCTUnwrap(viewers(host).first)
            XCTAssertEqual((viewer.documentView as? NSTextView)?.string, source)
            for width in [CGFloat(550), CGFloat(340)] {
                window.setContentSize(.init(width: width, height: 420)); host.layoutSubtreeIfNeeded()
                let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
                host.cacheDisplay(in: host.bounds, to: bitmap)
                let image = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                XCTAssertFalse(image.isEmpty)
            }
            progress.recordToken(decoded: "// next streamed line\n")
            progress.flushTargetParserForTesting()
            try await Self.waitForPublishedPreview(progress, text: source + "// next streamed line\n")
            presentation.update(progress.snapshot)
            try await Task.sleep(for: .milliseconds(60)); host.layoutSubtreeIfNeeded()
            XCTAssertTrue((viewer.documentView as? NSTextView)?.string.hasSuffix("// next streamed line\n") == true)
            progress.finish(); presentation.update(progress.snapshot)
            try await Task.sleep(for: .milliseconds(60)); host.layoutSubtreeIfNeeded()
            XCTAssertTrue(viewers(host).isEmpty, "Stop removes the text from the mounted panel")
        }
    }
}

extension StreamedFilePreviewTests {
    @MainActor
    func testEngineStopAndNextPassClearBothProducersWithoutPersistingPreview() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("Q4Lifecycle-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        engine.beginContextInspection(runID: UUID(), threadID: UUID())
        _ = engine.beginInspectionPass(backend: "fixture")
        let native = engine.liveGenerationTokenProgress
        let external = engine.liveExternalGenerationProgress
        let source = "<tool_call><function=write_file><parameter=content>Q4_PRIVATE_DISPLAY_CANARY"
        native.recordToken(decoded: source)
        external.recordValidatedToken(decoded: source)
        native.flushTargetParserForTesting(); external.activity.flushTargetParserForTesting()
        XCTAssertNotNil(native.snapshot.filePreview); XCTAssertNotNil(external.activity.snapshot.filePreview)
        let encoded = try JSONEncoder().encode(try XCTUnwrap(engine.contextInspection).snapshot)
        XCTAssertFalse(String(decoding: encoded, as: UTF8.self).contains("Q4_PRIVATE_DISPLAY_CANARY"))
        await engine.finishAgentPass(cancel: true)
        XCTAssertNil(native.snapshot.filePreview); XCTAssertNil(external.activity.snapshot.filePreview)
        native.flushTargetParserForTesting()
        XCTAssertEqual(native.retainedPreviewBytesForTesting, 0)
        _ = engine.beginInspectionPass(backend: "fixture")
        XCTAssertFalse(native === engine.liveGenerationTokenProgress)
        XCTAssertNil(engine.liveGenerationTokenProgress.snapshot.filePreview)
        XCTAssertNil(engine.liveExternalGenerationProgress.activity.snapshot.filePreview)
        await engine.generationFinished()
        engine.contextInspection = nil
    }
}

extension StreamedFilePreviewTests {
    func testStoppedNativeReaderRejectsLateProducerEventsAndPreparation() async throws {
        let progress = GenerationTokenProgress()
        progress.recordToken(decoded: "<tool_call><function=write_file><parameter=content>before Stop")
        progress.flushTargetParserForTesting(); XCTAssertNotNil(progress.snapshot.filePreview)
        progress.finish()
        let tokens = progress.count
        progress.prepare(renderedSuffix: "<think>")
        progress.recordStreamEvent()
        progress.recordToken(decoded: "<tool_call><function=write_file><parameter=content>late private data")
        progress.flushTargetParserForTesting()
        try await Task.sleep(for: .milliseconds(300))
        XCTAssertNil(progress.snapshot.filePreview); XCTAssertNil(progress.snapshot.label())
        XCTAssertEqual(progress.count, tokens)
        XCTAssertEqual(progress.retainedPreviewBytesForTesting, 0)
    }
}

extension StreamedFilePreviewTests {
    func testXMLValueClosersSurviveLongSwiftComparisonsAndIncompleteMarkupAcrossCalls() {
        let bodies = [
            "if a < b {\n" + String(repeating: "    body()\n", count: 80) + "}\n",
            "let xml = \"</" + String(repeating: "x", count: 700) + "\"\n",
            "let xml = \"<!" + String(repeating: "x", count: 700) + "\"\n",
            "if a < b {\n" + String(repeating: "    body()\n", count: 80) + "}\n// trailing <"
        ]
        for body in bodies {
            XCTAssertGreaterThan(body.utf8.count, 600)
            XCTAssertFalse(body.contains(">"))
            for contentFirst in [false, true] {
                for seed: UInt64 in [1, 7, 31] {
                    let lexer = StreamedFileTargetLexer()
                    feed("<tool_call><function=write_file>", to: lexer, seed: seed)
                    let path = "<parameter=path>Sources/First.swift</parameter>"
                    if !contentFirst { feed(path, to: lexer, seed: seed) }
                    feed("<parameter=content>" + body, to: lexer, seed: seed)
                    // A trailing '<' remains ambiguous until one more byte.
                    let provisional = body.hasSuffix("<") ? String(body.dropLast()) : body
                    XCTAssertEqual(lexer.makePreview().document.text, provisional)
                    feed("</paramete", to: lexer, seed: seed, check: {
                        XCTAssertEqual(lexer.makePreview().document.text, body)
                        XCTAssertEqual(lexer.channel, .tool("write_file"))
                    })
                    feed("r>", to: lexer, seed: seed)
                    XCTAssertEqual(lexer.makePreview().document.text, body,
                                   "The parameter closer must never enter the file text")
                    if contentFirst { feed(path, to: lexer, seed: seed) }
                    XCTAssertEqual(lexer.target, "First.swift")
                    feed("</function></tool_call>", to: lexer, seed: seed)
                    XCTAssertEqual(lexer.channel, .answer)
                    XCTAssertNil(lexer.target); XCTAssertFalse(lexer.content.started)

                    feed("<tool_call><function=write_file><parameter=path>Sources/Second.swift</parameter><parameter=content>next\n",
                         to: lexer, seed: seed)
                    XCTAssertEqual(lexer.channel, .tool("write_file"))
                    XCTAssertEqual(lexer.target, "Second.swift")
                    XCTAssertEqual(lexer.makePreview().document.text, "next\n")
                    feed("</parameter></function></tool_call>", to: lexer, seed: seed)
                    XCTAssertEqual(lexer.channel, .answer)
                    XCTAssertNil(lexer.target); XCTAssertFalse(lexer.content.started)
                }
            }
        }
    }

    @MainActor
    func testLongXMLComparisonClearsPublishedPreviewAndNamesNextCallInTheSamePass() async throws {
        let progress = GenerationTokenProgress(), presentation = StreamedFilePreviewPresentation()
        let body = "if a < b {\n" + String(repeating: "    body()\n", count: 80) + "}\n"
        progress.recordToken(decoded: "<tool_call><function=write_file><parameter=path>First.swift</parameter><parameter=content>" + body)
        progress.flushTargetParserForTesting()
        presentation.update(progress.snapshot)
        XCTAssertEqual(presentation.preview?.document.text, body)
        let firstCall = try XCTUnwrap(presentation.preview?.callID)
        progress.recordToken(decoded: "</parameter></function></tool_call>")
        progress.flushTargetParserForTesting()
        presentation.update(progress.snapshot)
        XCTAssertEqual(progress.snapshot.channel, .answer)
        XCTAssertNil(progress.snapshot.target)
        XCTAssertFalse(presentation.isVisible); XCTAssertNil(presentation.preview)

        progress.recordToken(decoded: "<tool_call><function=write_file><parameter=path>Second.swift</parameter><parameter=content>next\n")
        progress.flushTargetParserForTesting()
        XCTAssertEqual(progress.snapshot.target, "Second.swift")
        XCTAssertTrue(progress.snapshot.label()?.hasPrefix("Writing Second.swift…") == true)
        try await Self.waitForPublishedPreview(progress, text: "next\n")
        presentation.update(progress.snapshot)
        XCTAssertTrue(presentation.isVisible)
        XCTAssertEqual(presentation.preview?.document.text, "next\n")
        XCTAssertNotEqual(presentation.preview?.callID, firstCall)
        progress.recordToken(decoded: "</parameter></function></tool_call>")
        progress.flushTargetParserForTesting()
        presentation.update(progress.snapshot)
        XCTAssertEqual(progress.snapshot.channel, .answer)
        XCTAssertFalse(presentation.isVisible)
        progress.finish()
    }
}

private final class P1DEvidenceGate: @unchecked Sendable {
    let lock = NSLock(), release = DispatchSemaphore(value: 0)
    let limit: Int
    private var entries = 0, joined = false, main = false
    init(_ limit: Int = 1) { self.limit = limit }
    var count: Int { lock.withLock { entries } }
    var isJoined: Bool { lock.withLock { joined } }
    var ranOnMain: Bool { lock.withLock { main } }
    func finish() { lock.withLock { joined = true } }
    func work() throws {
        let block = lock.withLock { entries += 1; main = main || Thread.isMainThread; return entries <= limit }
        if block, release.wait(timeout: .now() + 8) != .success { throw POSIXError(.ETIMEDOUT) }
    }
}

extension ContextInspectionTests {
    func testP1DContextHistoryBoundsResidentReceiptsAndPagesExactTotalsAndHashes() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("P1D-pages-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let ledger = root.appendingPathComponent("ledger"), owner = UUID()
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: owner, evidenceDirectory: ledger)
        let secret = "private prompt /Users/example/private.swift"
        for index in 1...257 {
            let id = recorder.begin(backend: "MLX")
            recorder.capture(id, messages: [("user", secret + String(index))], toolsJSON: nil)
            recorder.update(id) { $0.promptTokens = index; $0.generationTokens = 2; $0.reasoningTokens = 1; $0.answerTokens = 1; $0.answerSeconds = nil; $0.decodeSeconds = 0.25 }
            if index % 8 == 0 { await recorder.evidenceArchive.flush() }
            XCTAssertLessThanOrEqual(recorder.snapshot.generationMetrics?.count ?? 0, 32)
            XCTAssertLessThanOrEqual(recorder.evidenceArchive.residentRows, 64)
        }
        await recorder.evidenceArchive.flush()
        let snapshot = recorder.snapshot, metrics = GenerationRunMetrics(snapshot)
        XCTAssertEqual(metrics.totalPassCount, 257); XCTAssertEqual(metrics.passes.count, 32)
        XCTAssertEqual(metrics.evidence?.count, 225); XCTAssertEqual(metrics.evidence?.written, 225); XCTAssertNil(metrics.evidence?.failure)
        XCTAssertEqual(metrics.totals.passes, 257); XCTAssertEqual(metrics.totals.counts["generated"], 514)
        XCTAssertEqual(metrics.totals.counts["prompt"], 257 * 258 / 2); XCTAssertEqual(metrics.totals.known["generated"], 257)
        XCTAssertEqual(metrics.totals.seconds["decode"], 64.25); XCTAssertNil(metrics.totals.seconds["answer"]); XCTAssertTrue(metrics.totals.exact)
        var seen = Set<UUID>(), tokens = 0
        for offset in stride(from: 0, to: metrics.totalPassCount, by: ContextEvidenceArchive.pageSize) {
            let page = try await metrics.page(offset: offset, directory: ledger)
            XCTAssertLessThanOrEqual(page.count, 32)
            for (index, pass) in page.enumerated() { XCTAssertEqual(pass.number, offset + index + 1); XCTAssertTrue(seen.insert(pass.id).inserted); tokens += pass.generationTokens ?? 0 }
        }
        XCTAssertEqual(seen.count, 257); XCTAssertEqual(tokens, 514)
        let old = try await ContextEvidenceArchive.readPage(try XCTUnwrap(snapshot.evidence), offset: 0, directory: ledger)
        XCTAssertEqual(old.first?.context?.blocks.first?.sha256, ContextInspectionRecorder.digest(secret + "1"))
        XCTAssertEqual(old.first?.context?.blocks.first?.sentBytes, (secret + "1").utf8.count)
        let exports = root.appendingPathComponent("exports")
        try await Task.detached { try GenerationMetricsDiagnostics.write(metrics, directory: exports, evidenceDirectory: ledger) }.value
        let export = try Data(contentsOf: exports.appendingPathComponent(metrics.runID.uuidString + ".json"))
        let text = String(decoding: export, as: UTF8.self)
        XCTAssertFalse(text.contains(secret)); XCTAssertFalse(text.contains(ContextInspectionRecorder.digest(secret + "1")))
        XCTAssertFalse(text.contains("threadID")); XCTAssertFalse(text.contains(owner.uuidString)); XCTAssertFalse(text.contains("sqlite"))
        let decoder = JSONDecoder(); decoder.userInfo[ContextEvidenceArchive.ownerKey] = owner; decoder.userInfo[ContextEvidenceArchive.directoryKey] = ledger
        let restored = try decoder.decode(GenerationRunMetrics.self, from: export)
        XCTAssertEqual(restored.totalPassCount, 257); XCTAssertEqual(restored.totals, metrics.totals); XCTAssertEqual(restored.passes.count, 32)
    }

    func testP1DLegacyContextMigrationAndResumeDeduplicateWithoutRewritingOldReceipts() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("P1D-migrate-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let owner = UUID(), run = UUID()
        let oldPasses = (1...129).map { number -> ContextPassInspection in
            var pass = ContextPassInspection(id: UUID(), number: number, backend: "MLX")
            pass.generationTokens = 1; pass.reasoningTokens = 1; pass.answerTokens = 0; return pass
        }
        var context = ContextRunInspection(runID: run, threadID: owner, passes: Array(oldPasses.suffix(32)), omittedPasses: 97)
        context.generationMetrics = oldPasses.map(GenerationPassMetrics.init)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        let legacy = try encoder.encode(context)
        let decoder = JSONDecoder(); decoder.userInfo[ContextEvidenceArchive.directoryKey] = root; decoder.userInfo[ContextEvidenceArchive.ownerKey] = owner
        let migrated = try decoder.decode(ContextRunInspection.self, from: legacy)
        let previous = GenerationRunMetrics(migrated)
        XCTAssertEqual(previous.totalPassCount, 129); XCTAssertEqual(previous.passes.count, 32); XCTAssertEqual(previous.totals.counts["generated"], 129)
        let page = try await previous.page(offset: 0, directory: root); XCTAssertEqual(page.first?.generationTokens, 1)
        let receipts = try await ContextEvidenceArchive.readPage(try XCTUnwrap(previous.evidence), offset: 0, directory: root)
        XCTAssertNil(receipts.first?.context, "A legacy numeric row cannot invent an old detailed receipt")
        var updated = oldPasses[0]; updated.generationTokens = 7
        var fresh = ContextPassInspection(id: UUID(), number: 2, backend: "GGUF"); fresh.generationTokens = 3
        let current = ContextRunInspection(runID: UUID(), threadID: owner, passes: [updated, fresh])
        let merged = try await Task.detached {
            try GenerationRunMetrics.merging(current, previous: previous, previousContext: migrated, owner: owner, directory: root)
        }.value
        XCTAssertEqual(merged.totalPassCount, 130); XCTAssertEqual(merged.totals.counts["generated"], 138)
        XCTAssertEqual(merged.passes.last?.id, fresh.id); XCTAssertEqual(merged.passes.last?.number, 130)
        let first = try await merged.page(offset: 0, directory: root); XCTAssertEqual(first.first?.id, updated.id); XCTAssertEqual(first.first?.generationTokens, 7)
        let untouched = try await previous.page(offset: 0, directory: root); XCTAssertEqual(untouched.first?.generationTokens, 1)
        var ids = Set<UUID>()
        for offset in stride(from: 0, to: merged.totalPassCount, by: 32) { for pass in try await merged.page(offset: offset, directory: root) { XCTAssertTrue(ids.insert(pass.id).inserted) } }
        XCTAssertEqual(ids.count, 130)
        let fullRecorder = ContextInspectionRecorder(runID: UUID(), threadID: owner, evidenceDirectory: root)
        var fullFirst: UUID?
        for _ in 0..<40 {
            let id = fullRecorder.begin(backend: "MLX"); if fullFirst == nil { fullFirst = id }
            fullRecorder.capture(id, messages: [("user", "immutable submitted input")], toolsJSON: nil)
        }
        await fullRecorder.evidenceArchive.flush()
        let fullSnapshot = fullRecorder.snapshot, fullMetrics = GenerationRunMetrics(fullSnapshot)
        var revised = GenerationPassMetrics(ContextPassInspection(id: try XCTUnwrap(fullFirst), number: 1, backend: "MLX"))
        var revisedPass = ContextPassInspection(id: revised.id, number: 1, backend: "MLX"); revisedPass.generationTokens = 9
        revised = GenerationPassMetrics(revisedPass)
        var numericUpdate = ContextRunInspection(runID: UUID(), threadID: owner); numericUpdate.generationMetrics = [revised]
        let updatedFull = try await Task.detached { try GenerationRunMetrics.merging(numericUpdate, previous: fullMetrics, previousContext: fullSnapshot, owner: owner, directory: root) }.value
        let fullPage = try await ContextEvidenceArchive.readPage(try XCTUnwrap(updatedFull.evidence), offset: 0, directory: root)
        XCTAssertEqual(fullPage.first?.metric.generationTokens, 9); XCTAssertEqual(fullPage.first?.context?.generationTokens, 9)
        XCTAssertEqual(fullPage.first?.context?.blocks.first?.sha256, ContextInspectionRecorder.digest("immutable submitted input"))
        let data = try JSONEncoder().encode(merged); XCTAssertLessThan(data.count, 100_000)
        XCTAssertEqual(try decoder.decode(GenerationRunMetrics.self, from: data), merged)
        let previousData = try encoder.encode(previous)
        let prepared = await Task.detached {
            ContextEvidencePersistence.prepare(current, previousData: previousData, previousContextData: legacy, owner: owner, directory: root)
        }.value
        XCTAssertFalse(prepared.failed)
        let savedInspection = try decoder.decode(ContextRunInspection.self, from: XCTUnwrap(prepared.inspection))
        let savedMetrics = try decoder.decode(GenerationRunMetrics.self, from: XCTUnwrap(prepared.metrics))
        XCTAssertEqual(savedMetrics.totalPassCount, 130); XCTAssertEqual(savedMetrics.passes.count, 1)
        XCTAssertEqual(savedInspection.passes.last?.number, 130); XCTAssertEqual(savedInspection.passes.first?.number, 1)
        XCTAssertEqual(savedMetrics.totals.counts["generated"], 138)
        XCTAssertEqual(try encoder.encode(context), legacy, "Migration and Resume do not rewrite the old encoded receipt")
    }

    func testP1DContextBackpressureAndIOFailureAreExplicitAndCannotReplaceAnExport() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("P1D-loss-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let gate = P1DEvidenceGate(), owner = UUID()
        defer { gate.release.signal() }
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: owner, evidenceDirectory: root.appendingPathComponent("ledger"), evidenceBeforeWrite: { try gate.work() })
        for index in 0..<180 {
            let id = recorder.begin(backend: "MLX"); recorder.update(id) { $0.generationTokens = 3 }
            if index == 32 {
                let deadline = ContinuousClock.now + .seconds(3)
                while gate.count == 0, ContinuousClock.now < deadline { await Task.yield() }
            }
        }
        let pending = recorder.snapshot
        XCTAssertEqual(pending.evidence?.failure, .backpressure); XCTAssertLessThanOrEqual(recorder.evidenceArchive.residentRows, 64)
        XCTAssertLessThanOrEqual(recorder.evidenceArchive.residentBytes, ContextEvidenceArchive.maximumPendingBytes)
        XCTAssertEqual(GenerationRunMetrics(pending).totalPassCount, 180); XCTAssertEqual(GenerationRunMetrics(pending).totals.counts["generated"], 540)
        gate.release.signal(); await recorder.evidenceArchive.flush(); XCTAssertFalse(gate.ranOnMain)
        let metrics = GenerationRunMetrics(recorder.snapshot)
        let exports = root.appendingPathComponent("exports"); try FileManager.default.createDirectory(at: exports, withIntermediateDirectories: true)
        let file = exports.appendingPathComponent(metrics.runID.uuidString + ".json"), original = Data("kept prior export".utf8)
        try original.write(to: file)
        do { try GenerationMetricsDiagnostics.write(metrics, directory: exports, evidenceDirectory: root.appendingPathComponent("ledger")); XCTFail("Partial history exported as complete") } catch { }
        XCTAssertEqual(try Data(contentsOf: file), original)
        let failed = ContextInspectionRecorder(runID: UUID(), threadID: UUID(), evidenceDirectory: root.appendingPathComponent("disk-failure"), evidenceBeforeWrite: { throw POSIXError(.ENOSPC) })
        for _ in 0..<33 { let id = failed.begin(backend: "GGUF"); failed.update(id) { $0.generationTokens = 2 } }
        await failed.evidenceArchive.flush()
        let failure = failed.snapshot
        XCTAssertEqual(failure.evidence?.failure, .storage); XCTAssertEqual(GenerationRunMetrics(failure).totals.counts["generated"], 66)
        do { _ = try await ContextEvidenceArchive.readPage(try XCTUnwrap(failure.evidence), offset: 0, directory: root.appendingPathComponent("disk-failure")); XCTFail("Missing receipt was reported as an empty page") } catch { }
    }

    func testP1DContextErasureJoinsBlockedWritesAndPreventsLateArchiveRecreation() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("P1D-erase-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let gate = P1DEvidenceGate(), owner = UUID(), other = UUID()
        defer { gate.release.signal() }
        let recorder = ContextInspectionRecorder(runID: UUID(), threadID: owner, evidenceDirectory: root, evidenceBeforeWrite: { try gate.work() })
        for _ in 0..<40 { _ = recorder.begin(backend: "MLX") }
        let deadline = ContinuousClock.now + .seconds(3)
        while gate.count == 0, ContinuousClock.now < deadline { await Task.yield() }
        let otherArchive = ContextEvidenceArchive(owner: other, directory: root)
        try otherArchive.appendSynchronously([.init(ContextPassInspection(id: UUID(), number: 1, backend: "GGUF"))])
        let deletion = Task.detached { try ContextEvidenceArchive.erase(owners: [owner], directory: root); gate.finish() }
        try await Task.sleep(for: .milliseconds(40)); XCTAssertFalse(gate.isJoined)
        gate.release.signal(); try await deletion.value
        XCTAssertTrue(gate.isJoined); XCTAssertEqual(recorder.evidenceArchive.manifest.failure, .erased)
        let late = ContextEvidenceArchive(owner: owner, directory: root)
        do { try late.appendSynchronously([.init(ContextPassInspection(id: UUID(), number: 1, backend: "MLX"))]); XCTFail("Erased owner recreated a ledger") } catch { }
        let otherPage = try await ContextEvidenceArchive.readPage(otherArchive.manifest, offset: 0, directory: root)
        XCTAssertEqual(otherPage.count, 1)
        let files = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil).filter { $0.pathExtension == "sqlite" }
        XCTAssertEqual(files.count, 1, "Only the unrelated owner's archive remains")
    }

    @MainActor
    func testP1DSavedContextHasTwoJoinedDecodeSlotsAndErasureBlocksStalePublication() async throws {
        let gate = P1DEvidenceGate(2), cache = SavedContextPresentation(beforeDecode: { try gate.work() })
        defer { gate.release.signal(); gate.release.signal() }
        var ids: Set<UUID> = []
        for _ in 0..<24 {
            let id = UUID(); ids.insert(id)
            _ = cache.values(id: id, data: try JSONEncoder().encode(ContextRunInspection(runID: UUID(), threadID: id)), owner: id)
        }
        let deadline = ContinuousClock.now + .seconds(3)
        while gate.count < 2, ContinuousClock.now < deadline { await Task.yield() }
        XCTAssertEqual(cache.workerCount, 2); XCTAssertLessThanOrEqual(cache.cachedIdentifiers.count, 16)
        SavedContextPresentation.erase(ids: ids)
        let drain = Task { await cache.waitForIdle(); gate.finish() }
        try await Task.sleep(for: .milliseconds(40)); XCTAssertFalse(gate.isJoined)
        gate.release.signal(); gate.release.signal(); await drain.value
        XCTAssertTrue(cache.cachedIdentifiers.isEmpty); XCTAssertEqual(cache.workerCount, 0); XCTAssertFalse(gate.ranOnMain)
        let id = UUID(), context = ContextRunInspection(runID: UUID(), threadID: id)
        let data = try JSONEncoder().encode(context)
        _ = cache.values(id: id, data: data, owner: id); await cache.waitForIdle()
        XCTAssertEqual(cache.values(id: id, data: data, owner: id).0?.runID, context.runID)
    }

    func testP1DEvidenceFailurePreservesPriorDataAndRejectsCrossOwnerReferences() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("P1D-failure-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let owner = UUID(), recorder = ContextInspectionRecorder(runID: UUID(), threadID: owner, evidenceDirectory: root)
        for _ in 0..<40 { let id = recorder.begin(backend: "MLX"); recorder.update(id) { $0.generationTokens = 1 } }
        await recorder.evidenceArchive.flush()
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        let old = recorder.snapshot, metrics = GenerationRunMetrics(old), data = try encoder.encode(metrics)
        let manifest = try XCTUnwrap(metrics.evidence)
        let wrong = JSONDecoder(); wrong.userInfo[ContextEvidenceArchive.ownerKey] = UUID()
        XCTAssertThrowsError(try wrong.decode(GenerationRunMetrics.self, from: data))
        var forged = old
        let foreign = ContextEvidenceArchive(owner: UUID(), directory: root)
        try foreign.appendSynchronously([.init(ContextPassInspection(id: UUID(), number: 1, backend: "MLX"))])
        forged.evidence = foreign.manifest
        XCTAssertThrowsError(try JSONDecoder().decode(ContextRunInspection.self, from: JSONEncoder().encode(forged)))
        try FileManager.default.removeItem(at: root.appendingPathComponent(manifest.id.uuidString.lowercased() + ".sqlite"))
        let current = ContextRunInspection(runID: UUID(), threadID: owner, passes: [.init(id: UUID(), number: 1, backend: "GGUF")])
        let prepared = await Task.detached {
            ContextEvidencePersistence.prepare(current, previousData: data, previousContextData: nil, owner: owner, directory: root)
        }.value
        XCTAssertTrue(prepared.failed); XCTAssertNil(prepared.metrics)
        XCTAssertTrue(try JSONDecoder().decode(ContextRunInspection.self, from: XCTUnwrap(prepared.inspection)).evidenceFailure == true)
        XCTAssertEqual(try encoder.encode(metrics), data)
    }

    @MainActor
    func testP1DActualChatErasureRemovesReopenedPagedEvidenceAndFencesTheOldOwner() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("P1D-chat-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("Chats.store")
        var owner = UUID(), saved: ContextEvidenceManifest?
        do {
            let store = try ChatStore(localStoreURL: url); defer { try? store.shutdown() }
            let thread = try store.createThread(mode: .local); owner = thread.runtimeDescriptor.identity.threadID
            let recorder = ContextInspectionRecorder(runID: UUID(), threadID: owner)
            for _ in 0..<40 { _ = recorder.begin(backend: "MLX") }
            await recorder.evidenceArchive.flush(); saved = recorder.snapshot.evidence
            thread.contextInspectionData = try JSONEncoder().encode(recorder.snapshot)
            try store.saveLocalChanges()
        }
        let store = try ChatStore(localStoreURL: url); defer { try? store.shutdown() }
        let thread = try XCTUnwrap(store.threads.first), manifest = try XCTUnwrap(saved)
        XCTAssertEqual(thread.runtimeDescriptor.identity.threadID, owner)
        let before = try await ContextEvidenceArchive.readPage(manifest, offset: 0); XCTAssertEqual(before.count, 8)
        let paging = ContextEvidencePaging(); paging.load(manifest, end: manifest.count); await paging.waitForIdle()
        XCTAssertEqual(paging.rows?.count, 8)
        _ = try store.delete([thread]); XCTAssertTrue(store.threads.isEmpty); XCTAssertNil(paging.rows)
        do { _ = try await ContextEvidenceArchive.readPage(manifest, offset: 0); XCTFail("Deleted chat's receipts survived") } catch { }
        let late = ContextEvidenceArchive(owner: owner)
        do { try late.appendSynchronously([.init(ContextPassInspection(id: UUID(), number: 1, backend: "MLX"))]); XCTFail("Deleted owner was accepted after reopening") } catch { }
    }
}

extension ContextInspectionTests {
    @MainActor
    func testP1DContextPagingRetainsItsCancelledSlotAndRejectsOldRunPublication() async throws {
        let gate = P1DEvidenceGate(), replacementGate = P1DEvidenceGate()
        defer { gate.release.signal(); replacementGate.release.signal() }
        var reads = 0
        let oldID = UUID(), newID = UUID()
        let paging = ContextEvidencePaging(read: { manifest, _ in
            if manifest.id == oldID {
                return try await Task.detached {
                    try gate.work()
                    return [ContextEvidenceReceipt(ContextPassInspection(id: oldID, number: 1, backend: "MLX"))]
                }.value
            }
            return try await Task.detached {
                try replacementGate.work()
                return [ContextEvidenceReceipt(ContextPassInspection(id: newID, number: 1, backend: "GGUF"))]
            }.value
        })
        let old = ContextEvidenceManifest(id: oldID, owner: UUID(), count: 32, written: 32)
        paging.load(old, end: 32)
        let deadline = ContinuousClock.now + .seconds(3)
        while gate.count == 0, ContinuousClock.now < deadline { await Task.yield() }
        XCTAssertEqual(gate.count, 1); XCTAssertTrue(paging.loading)
        paging.clear()
        let fresh = ContextEvidenceManifest(id: UUID(), owner: UUID(), count: 1, written: 1)
        paging.load(fresh, end: 1)
        XCTAssertNil(paging.rows)
        let joined = Task { await paging.waitForIdle(); reads += 1 }
        try await Task.sleep(for: .milliseconds(30)); XCTAssertEqual(reads, 0)
        XCTAssertEqual(replacementGate.count, 0)
        gate.release.signal()
        while replacementGate.count == 0, ContinuousClock.now < deadline { await Task.yield() }
        XCTAssertEqual(replacementGate.count, 1); XCTAssertNil(paging.rows, "Obsolete rows cannot publish while the replacement is blocked")
        replacementGate.release.signal()
        await joined.value
        XCTAssertEqual(paging.rows?.map(\.id), [newID]); XCTAssertEqual(paging.nextEnd, 0); XCTAssertFalse(paging.loading)
        paging.clear(); XCTAssertNil(paging.rows)
    }

    @MainActor
    func testP1DNativeContextInspectorPagesOldReceiptsThroughTheActualControls() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("P1D-native-context-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor()), thread = ChatThread()
        let owner = thread.runtimeDescriptor.identity.threadID, recorder = ContextInspectionRecorder(runID: UUID(), threadID: owner)
        var first: UUID?
        for index in 1...40 {
            let id = recorder.begin(backend: "MLX"); if first == nil { first = id }
            recorder.capture(id, messages: [("user", "synthetic context \(index)")], toolsJSON: nil)
            recorder.update(id) { $0.prepared = true; $0.completed = true; $0.promptTokens = index; $0.generationTokens = 1 }
        }
        await recorder.evidenceArchive.flush()
        thread.contextInspectionData = try JSONEncoder().encode(recorder.snapshot)
        let paging = ContextEvidencePaging(), host = NSHostingView(rootView: ContextInspectionView(thread: thread, paging: paging).environment(runtime))
        let window = NSWindow(contentRect: .init(x: -2000, y: -2000, width: 650, height: 760), styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.contentView = host
        if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
        let manual = NSAccessibility.Attribute(rawValue: "AXManualAccessibility"), enhanced = NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface")
        let oldManual = p1dAXFlag(manual), oldEnhanced = p1dAXFlag(enhanced)
        p1dSetAXFlag(manual, true); p1dSetAXFlag(enhanced, true)
        window.orderFront(nil)
        defer {
            window.orderOut(nil); window.close()
            p1dSetAXFlag(manual, oldManual); p1dSetAXFlag(enhanced, oldEnhanced)
        }
        let deadline = ContinuousClock.now + .seconds(5)
        var previous: P1DContextAXNode?
        while previous == nil, ContinuousClock.now < deadline {
            host.layoutSubtreeIfNeeded(); previous = p1dContextNodes(host).first { $0.identifier == "context.previousPasses" }
            if previous == nil { try await Task.sleep(for: .milliseconds(30)) }
        }
        let earlierControl = try XCTUnwrap(previous)
        XCTAssertTrue(earlierControl.press())
        while paging.rows == nil, ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(10)) }
        XCTAssertEqual(paging.rows?.count, 8); XCTAssertEqual(paging.rows?.first?.id, first)
        XCTAssertEqual(paging.rows?.first?.context?.blocks.first?.sha256, ContextInspectionRecorder.digest("synthetic context 1"))
        host.layoutSubtreeIfNeeded()
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let output = repository.appendingPathComponent(".local/verification/p1d/context-native/\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds)); host.cacheDisplay(in: host.bounds, to: bitmap)
        try XCTUnwrap(bitmap.representation(using: .png, properties: [:])).write(to: output.appendingPathComponent("older-pass.png"))
        let recent = try XCTUnwrap(p1dContextNodes(host).first { $0.identifier == "context.recentPasses" })
        XCTAssertTrue(recent.press())
        await Task.yield(); XCTAssertNil(paging.rows)
        paging.clear(); await paging.waitForIdle()
        engine.savedContextPresentation.remove(ids: [owner]); await engine.savedContextPresentation.waitForIdle()
        try ContextEvidenceArchive.erase(owners: [owner])
        guard paging.rows == nil else { throw CocoaError(.fileReadCorruptFile) }
        try Data("{\"status\":\"passed\",\"olderReceipts\":8,\"recentReceipts\":32,\"actualAXControls\":true}".utf8).write(to: output.appendingPathComponent("result.json"))
    }

    @MainActor private func p1dAXFlag(_ attribute: NSAccessibility.Attribute) -> Bool {
        NSApp.perform(NSSelectorFromString("accessibilityAttributeValue:"), with: attribute.rawValue)?.takeUnretainedValue() as? Bool ?? false
    }
    @MainActor private func p1dSetAXFlag(_ attribute: NSAccessibility.Attribute, _ value: Bool) {
        let selector = NSSelectorFromString("accessibilitySetValue:forAttribute:")
        guard let implementation = NSApp.method(for: selector) else { return }
        typealias Setter = @convention(c) (AnyObject, Selector, AnyObject, AnyObject) -> Void
        unsafeBitCast(implementation, to: Setter.self)(NSApp, selector, NSNumber(value: value), attribute.rawValue as NSString)
    }
    private struct P1DContextAXNode {
        let object: NSObject
        func getter(_ name: String) -> Any? {
            let selector = NSSelectorFromString(name)
            guard object.responds(to: selector) else { return nil }
            return object.perform(selector)?.takeUnretainedValue()
        }
        var identifier: String? { (object as? NSAccessibilityProtocol)?.accessibilityIdentifier() ?? getter("accessibilityIdentifier") as? String }
        var children: [Any] { (object as? NSAccessibilityProtocol)?.accessibilityChildren() ?? getter("accessibilityChildren") as? [Any] ?? [] }
        func press() -> Bool {
            if let modern = object as? NSAccessibilityProtocol { return modern.accessibilityPerformPress() }
            let selector = NSSelectorFromString("accessibilityPerformPress")
            guard object.responds(to: selector), let implementation = object.method(for: selector) else { return false }
            typealias Press = @convention(c) (AnyObject, Selector) -> Bool
            return unsafeBitCast(implementation, to: Press.self)(object, selector)
        }
    }
    @MainActor private func p1dContextNodes(_ host: NSView) -> [P1DContextAXNode] {
        var pending: [Any] = [host], seen = Set<ObjectIdentifier>(), result: [P1DContextAXNode] = []
        while !pending.isEmpty, result.count < 10000 {
            guard let object = pending.removeLast() as? NSObject, seen.insert(ObjectIdentifier(object)).inserted else { continue }
            let node = P1DContextAXNode(object: object); result.append(node); pending += node.children
            if let view = object as? NSView { pending += view.subviews }
        }
        return result
    }
}

extension ContextInspectionTests {
    func testP1DErasureJoinsActivePageAndManagedExportButPreservesUserCopies() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("P1D-read-erase-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let ledger = root.appendingPathComponent("ledger"), managed = root.appendingPathComponent("managed"), exported = root.appendingPathComponent("user-copy")
        let owner = UUID(), archive = ContextEvidenceArchive(owner: owner, directory: ledger)
        let pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX")
        try archive.appendSynchronously([.init(pass)])
        let metrics = GenerationRunMetrics(ContextRunInspection(runID: UUID(), threadID: owner, passes: [pass]))
        try GenerationMetricsDiagnostics.writeManaged(metrics, owner: owner, directory: managed, evidenceDirectory: ledger)
        try GenerationMetricsDiagnostics.write(metrics, directory: exported, evidenceDirectory: ledger)
        let userFile = exported.appendingPathComponent(metrics.runID.uuidString + ".json"), copy = try Data(contentsOf: userFile)
        let gate = P1DEvidenceGate(); defer { gate.release.signal() }
        let read = Task { try await ContextEvidenceArchive.readPage(archive.manifest, offset: 0, directory: ledger, beforeRead: { try gate.work() }) }
        let deadline = ContinuousClock.now + .seconds(3)
        while gate.count == 0, ContinuousClock.now < deadline { await Task.yield() }
        XCTAssertEqual(gate.count, 1)
        let deletion = Task.detached { try ContextEvidenceArchive.erase(owners: [owner], directory: ledger, exports: managed); gate.finish() }
        try await Task.sleep(for: .milliseconds(40)); XCTAssertFalse(gate.isJoined)
        gate.release.signal()
        do { _ = try await read.value; XCTFail("An erased page returned data") } catch { }
        try await deletion.value
        XCTAssertTrue(gate.isJoined); XCTAssertFalse(gate.ranOnMain)
        XCTAssertFalse(FileManager.default.fileExists(atPath: managed.appendingPathComponent(metrics.runID.uuidString + ".json").path))
        XCTAssertEqual(try Data(contentsOf: userFile), copy)
        let other = UUID(), otherMetrics = GenerationRunMetrics(ContextRunInspection(runID: UUID(), threadID: other, passes: [pass]))
        let exportGate = P1DEvidenceGate(); defer { exportGate.release.signal() }
        let writing = Task.detached {
            try GenerationMetricsDiagnostics.writeManaged(otherMetrics, owner: other, directory: managed, evidenceDirectory: ledger, beforeExport: { try exportGate.work() })
        }
        while exportGate.count == 0, ContinuousClock.now < deadline { await Task.yield() }
        XCTAssertEqual(exportGate.count, 1)
        let erase = Task.detached { try ContextEvidenceArchive.erase(owners: [other], directory: ledger, exports: managed); exportGate.finish() }
        try await Task.sleep(for: .milliseconds(40)); XCTAssertFalse(exportGate.isJoined)
        exportGate.release.signal()
        do { try await writing.value; XCTFail("An erased exporter committed") } catch { }
        try await erase.value
        XCTAssertTrue(exportGate.isJoined)
        XCTAssertFalse(FileManager.default.fileExists(atPath: managed.appendingPathComponent(otherMetrics.runID.uuidString + ".json").path))
        do { try GenerationMetricsDiagnostics.writeManaged(otherMetrics, owner: other, directory: managed, evidenceDirectory: ledger); XCTFail("Late export recreated erased evidence") } catch { }
    }

    func testP1DManifestRejectsInventedTotalsAndOverflowRemainsExplicit() throws {
        let owner = UUID(), run = UUID()
        var pass = ContextPassInspection(id: UUID(), number: 1, backend: "MLX"); pass.generationTokens = Int.max
        var totals = ContextEvidenceTotals(); totals.add(GenerationPassMetrics(pass)); totals.add(GenerationPassMetrics(pass))
        XCTAssertFalse(totals.exact); XCTAssertGreaterThanOrEqual(totals.counts["generated"] ?? 0, 0)
        var manifest = ContextEvidenceManifest(id: UUID(), owner: owner, count: 1, written: 1)
        manifest.totals.passes = 1; manifest.totals.known = ["generated": Int.max]
        var context = ContextRunInspection(runID: run, threadID: owner); context.evidence = manifest
        XCTAssertThrowsError(try JSONDecoder().decode(ContextRunInspection.self, from: JSONEncoder().encode(context)))
        manifest.totals.known = [:]; manifest.totals.counts = ["private invented field": 1]
        context.evidence = manifest
        XCTAssertThrowsError(try JSONDecoder().decode(ContextRunInspection.self, from: JSONEncoder().encode(context)))
        struct LegacyOverflow: Encodable { let version = 1; let runID = UUID(); let unavailablePasses = Int.max - 32; let passes: [GenerationPassMetrics] }
        let root = TestFixtureDirectory.root.appendingPathComponent("P1D-small-overflow-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        let rows = (1...33).map { GenerationPassMetrics(ContextPassInspection(id: UUID(), number: $0, backend: "MLX")) }
        let decoder = JSONDecoder(); decoder.userInfo[ContextEvidenceArchive.directoryKey] = root
        XCTAssertThrowsError(try decoder.decode(GenerationRunMetrics.self, from: JSONEncoder().encode(LegacyOverflow(passes: rows))))
    }
}

extension ContextInspectionTests {
    func testP1DLargeLegacyBlobMigrationUsesBoundedRowsThroughActualResumePreparation() async throws {
        final class Rows: @unchecked Sendable {
            let lock = NSLock(); private var count = 0, maximum = 0
            func observe(_ size: Int) { lock.withLock { count += 1; maximum = max(maximum, size) } }
            var snapshot: (Int, Int) { lock.withLock { (count, maximum) } }
        }
        let root = TestFixtureDirectory.root.appendingPathComponent("P1D-large-legacy-\(UUID())")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let file = root.appendingPathComponent("legacy.json"), owner = UUID(), run = UUID(), rows = Rows()
        XCTAssertTrue(FileManager.default.createFile(atPath: file.path, contents: nil))
        let handle = try FileHandle(forWritingTo: file), encoder = JSONEncoder()
        try handle.write(contentsOf: Data("{\"passes\":[".utf8))
        for number in 1...4097 {
            var pass = ContextPassInspection(id: UUID(), number: number, backend: "MLX")
            pass.promptTokens = 32; pass.reusedTokens = 0; pass.evaluatedTokens = 32
            pass.generationTokens = 1; pass.reasoningTokens = 0; pass.answerTokens = 1
            pass.prefillSeconds = 0.1; pass.decodeSeconds = 0.2; pass.reasoningSeconds = 0; pass.answerSeconds = 0.2
            pass.draftedTokens = 0; pass.acceptedTokens = 0; pass.cacheBreakAtToken = 0; pass.completed = true
            if number > 1 { try handle.write(contentsOf: Data([44])) }
            try handle.write(contentsOf: encoder.encode(GenerationPassMetrics(pass)))
        }
        // Sorted legacy exports can put runID after their large passes array.
        try handle.write(contentsOf: Data("],\"runID\":\"\(run.uuidString)\",\"version\":1}".utf8)); try handle.close()
        let data = try Data(contentsOf: file); XCTAssertGreaterThan(data.count, 1_024 * 1_024)
        var pass = ContextPassInspection(id: UUID(), number: 1, backend: "GGUF"); pass.generationTokens = 2
        let current = ContextRunInspection(runID: UUID(), threadID: owner, passes: [pass]), ledger = root.appendingPathComponent("ledger")
        let prepared = await Task.detached {
            ContextEvidencePersistence.prepare(current, previousData: data, previousContextData: nil, owner: owner, directory: ledger, legacyObserver: rows.observe)
        }.value
        XCTAssertFalse(prepared.failed); XCTAssertEqual(rows.snapshot.0, 4097); XCTAssertLessThan(rows.snapshot.1, 1024)
        let decoder = JSONDecoder(); decoder.userInfo[ContextEvidenceArchive.ownerKey] = owner
        let metrics = try decoder.decode(GenerationRunMetrics.self, from: XCTUnwrap(prepared.metrics))
        XCTAssertEqual(metrics.totalPassCount, 4098); XCTAssertEqual(metrics.passes.count, 1); XCTAssertEqual(metrics.passes.last?.number, 4098)
        XCTAssertEqual(metrics.totals.counts["generated"], 4099); XCTAssertTrue(metrics.totals.exact)
        let first = try await metrics.page(offset: 0, directory: ledger)
        XCTAssertEqual(first.count, 32); XCTAssertEqual(first.first?.number, 1); XCTAssertEqual(first.first?.generationTokens, 1)
        XCTAssertLessThan(try XCTUnwrap(prepared.metrics).count, 1_024 * 1_024)
        XCTAssertEqual(data, try Data(contentsOf: file))
        var overflow = Data(data.dropLast())
        overflow.append(Data(",\"unavailablePasses\":\(Int.max - 32)}".utf8))
        XCTAssertThrowsError(try GenerationRunMetrics.decodeStored(overflow, owner: owner, directory: ledger))
        var duplicate = Data(data.dropLast())
        duplicate.append(Data(",\"runID\":\"\(UUID().uuidString)\"}".utf8))
        XCTAssertThrowsError(try GenerationRunMetrics.decodeStored(duplicate, owner: owner, directory: ledger))
    }
}


@MainActor private final class WaitingStatusReads {
    var count = 0
    func read() -> Int? { count += 1; return 17 }
}

private struct WaitingStatusFixture: View {
    let controller: ChatController
    let reads: WaitingStatusReads
    var body: some View {
        if let activity = controller.runActivity {
            AgentPinnedRunBar(activity: activity, promptPercentage: { reads.read() })
                .padding().frame(width: 560, height: 60)
        }
    }
}

extension ContextInspectionTests {
    @MainActor
    func testActualApprovalWaitSuspendsStatusPollingAndNativeAnimationUntilResponse() async throws {
        let key = "LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT"
        let previous = ProcessInfo.processInfo.environment[key]
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".local/fixtures")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        setenv(key, root.path, 1)
        defer { if let previous { setenv(key, previous, 1) } else { unsetenv(key) } }
        let fixture = try await ModelFreeActiveConversationFixture.start(thread: ChatThread(), prompt: "Owned approval idle probe")
        let reads = WaitingStatusReads()
        let host = NSHostingView(rootView: WaitingStatusFixture(controller: fixture.controller, reads: reads))
        let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 560, height: 60),
            styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        window.orderFront(nil)
        // The run line's eye is drawn by Core Animation. It has no redraw
        // timer at all; an idle eye's blink is its only timer.
        func eyes() -> [EyeMarkView] {
            var pending: [NSView] = [host], result: [EyeMarkView] = []
            while let view = pending.popLast() {
                if let eye = view as? EyeMarkView { result.append(eye) }
                pending.append(contentsOf: view.subviews)
            }
            return result
        }
        // The eye moves only while its window can be seen (EyeMarkView.playsMotion);
        // in a long suite this window may be covered, so each expected set follows
        // the eye's own visibility, and that visibility must match the window's.
        func expectedMotion(_ eye: EyeMarkView, _ lively: String) -> Set<String> {
            eye.motion == .lively && eye.windowActivityVisible && eye.isOnScreen ? [lively] : []
        }
        func seesWindowCorrectly(_ eye: EyeMarkView) -> Bool {
            eye.windowActivityVisible == (!window.isMiniaturized && window.occlusionState.contains(.visible))
        }
        func describe(_ eyes: [EyeMarkView]) -> String {
            "window visible=\(window.occlusionState.contains(.visible)) eyes: " + eyes.map {
                "behaviour=\($0.behaviour) motion=\($0.motion) visible=\($0.windowActivityVisible) "
                    + "onScreen=\($0.isOnScreen) animations=\($0.animationsForTesting.sorted()) "
                    + "blinkTimer=\($0.hasBlinkTimerForTesting)"
            }.joined(separator: "; ")
        }
        // SwiftUI hands the new behaviour to the eye in a later update pass: wait
        // for it with a bound instead of a fixed sleep, then assert exactly.
        func settle(_ condition: () -> Bool) async throws {
            let deadline = ContinuousClock.now + .seconds(3)
            while !condition(), ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(25)) }
        }
        do {
            fixture.controller.setRunActivity(.composing)
            try await Task.sleep(for: .milliseconds(400))
            XCTAssertGreaterThan(reads.count, 0, "The mounted progress surface must actually poll generation")
            let runID = try XCTUnwrap(fixture.controller.runControlID(for: fixture.thread))
            let requestTask = Task { @MainActor in
                await fixture.controller.requestApproval(title: "Owned probe", detail: "No command is launched",
                    scope: .fileMutation, runID: runID, runtime: fixture.runtime)
            }
            for _ in 0..<100 where fixture.controller.pendingApproval == nil { try await Task.sleep(for: .milliseconds(10)) }
            let request = try XCTUnwrap(fixture.controller.pendingApproval)
            try await Task.sleep(for: .milliseconds(300))
            let before = reads.count
            // While the run waits for an answer nothing in the app ticks: no timer,
            // and the only motion left is the ring's breath on the render server.
            // (Calm, which the system's Reduce Motion forces, has no breath and
            // keeps only its slow blink.)
            func waitsForYou(_ eye: EyeMarkView) -> Bool {
                eye.behaviour == .waitingForYou && seesWindowCorrectly(eye)
                    && eye.animationsForTesting.subtracting(["pupil.blink"]) == expectedMotion(eye, "pupil.breathe")
                    && (eye.motion == .calm || !eye.animationsForTesting.contains("pupil.blink"))
            }
            try await settle { !eyes().isEmpty && eyes().allSatisfy(waitsForYou) }
            let mounted = eyes()
            XCTAssertFalse(mounted.isEmpty)
            XCTAssertTrue(mounted.allSatisfy { $0.behaviour == .waitingForYou }, "The eye waits for the user. " + describe(mounted))
            XCTAssertTrue(mounted.allSatisfy(seesWindowCorrectly), describe(mounted))
            XCTAssertTrue(mounted.allSatisfy { $0.motion == .calm || !$0.hasBlinkTimerForTesting }, describe(mounted))
            XCTAssertTrue(mounted.allSatisfy(waitsForYou), describe(mounted))
            try await Task.sleep(for: .milliseconds(1300))
            XCTAssertEqual(reads.count, before, "Approval must wait for a response without polling stale generation progress")
            XCTAssertTrue(fixture.controller.pendingApproval === request)
            fixture.controller.respond(to: request, approved: true)
            let approved = await requestTask.value
            XCTAssertTrue(approved)
            fixture.controller.setRunActivity(.composing)
            func writes(_ eye: EyeMarkView) -> Bool {
                eye.behaviour == .writing && seesWindowCorrectly(eye)
                    && eye.animationsForTesting.subtracting(["pupil.blink"]) == expectedMotion(eye, "pupil.write")
            }
            try await settle { reads.count > before && !eyes().isEmpty && eyes().allSatisfy(writes) }
            XCTAssertGreaterThan(reads.count, before, "The same mounted status must resume for new generation")
            let working = eyes()
            XCTAssertFalse(working.isEmpty)
            XCTAssertTrue(working.allSatisfy { $0.behaviour == .writing }, "The model composes: the eye writes. " + describe(working))
            XCTAssertTrue(working.allSatisfy(seesWindowCorrectly), describe(working))
            XCTAssertTrue(working.allSatisfy { $0.motion == .calm || !$0.hasBlinkTimerForTesting }, describe(working))
            XCTAssertTrue(working.allSatisfy(writes), describe(working))
            window.orderOut(nil); window.contentView = nil
            try await fixture.stopAndCleanup()
        } catch {
            window.orderOut(nil); window.contentView = nil
            try await fixture.stopAndCleanup()
            throw error
        }
    }
}


extension ContextInspectionTests {
    @MainActor
    func testRuntimeTileUsesSmallCanonicalAgentContextWhenPassStatisticsAreUnavailable() throws {
        let thread = ChatThread(); thread.agentMode = true
        let engine = LLMEngine()
        let record = AgentRunRecord(kind: "agent", goal: "Owned context reading", status: .completed, thread: thread)
        var state = AgentRuntime.AgentState(id: record.id, task: record.goal)
        var context = state.contextState
        context.currentPromptTokens = 49
        state.contextState = context
        record.runtimeState = state
        thread.runRecords = [record]
        let reading = RuntimeMetricPresentation.readings(thread: thread, engine: engine)
        XCTAssertEqual(reading.contextUsed, 49)
        XCTAssertEqual(ContextMeterPresentation(usedTokens: reading.contextUsed, contextLimit: 262_144).label, "49 / 256K")
        for value in [0, 1, 49, 999] {
            XCTAssertEqual(ContextMeterPresentation.compact(value), String(value))
        }
        let host = NSHostingView(rootView: RuntimeMetricChips(
            context: .init(usedTokens: reading.contextUsed, contextLimit: 262_144),
            memoryUsedGB: 1, totalMemoryGB: 32, measuredGenerationSpeed: nil)
            .frame(width: 366).background(LLMiniUI.canvas).environment(\.colorScheme, .light))
        host.appearance = NSAppearance(named: .aqua)
        host.setFrameSize(.init(width: 366, height: ceil(host.fittingSize.height)))
        host.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil,
            pixelsWide: 732, pixelsHigh: Int(ceil(host.bounds.height * 2)),
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0))
        bitmap.size = host.bounds.size
        host.cacheDisplay(in: host.bounds, to: bitmap)
        let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        let request = VNRecognizeTextRequest(); request.recognitionLevel = .accurate
        request.recognitionLanguages = ["en-US"]; request.usesLanguageCorrection = false
        try VNImageRequestHandler(data: png).perform([request])
        let painted = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ")
        XCTAssertTrue(painted.contains("49 / 256K"), painted)
        if let directory = ProcessInfo.processInfo.environment["LLMINI_CONTEXT_TILE_EVIDENCE"], !directory.isEmpty {
            let output = URL(fileURLWithPath: directory, isDirectory: true)
            try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
            try png.write(to: output.appendingPathComponent("context-small.png"))
        }
        XCTAssertEqual(RuntimeMetricPresentation.readings(thread: ChatThread(), engine: engine).contextUsed, 0)
        thread.agentMode = false; thread.contextTokens = 777
        XCTAssertEqual(RuntimeMetricPresentation.readings(thread: thread, engine: engine).contextUsed, 777)
    }
}

final class PostRunDiagnosticWorkRegressionTests: XCTestCase {
    private final class EncoderProbe: @unchecked Sendable {
        private let lock = NSLock()
        private var sizes: [Int] = []
        func encode(_ text: String) -> Int {
            lock.withLock { sizes.append(text.utf8.count) }
            return text.utf8.count
        }
        var calls: [Int] { lock.withLock { sizes } }
    }

    @MainActor
    func testFinalAnswerDoesNotStartAnUninterruptiblePromptSizedDiagnosticEncode() async throws {
        let engine = LLMEngine(), run = UUID()
        engine.beginContextInspection(runID: run, threadID: UUID())
        let pass = try XCTUnwrap(engine.beginInspectionPass(backend: "MLX"))
        let schema = String(repeating: "schema ", count: 24_000)
        let system = "System instructions", user = "Create hello.py and report its PID"
        let rendered = system + "|" + schema + "|" + user
        let probe = EncoderProbe()
        pass.recorder.capture(pass.id, messages: [("system", system), ("user", user)], toolsJSON: schema)
        pass.recorder.measureRendered(pass.id, text: rendered, tokens: 6_144,
            withoutTools: { system + "||" + user }, hasTools: true, encode: { probe.encode($0) })
        pass.recorder.update(pass.id) { $0.completed = true }
        let start = ContinuousClock.now
        let inspection = await engine.finishGenerationAndTakeInspection(runID: run)
        let seconds = ContextInspectionRecorder.seconds(start.duration(to: .now))
        let breakdown = try XCTUnwrap(inspection?.passes.last?.tokenBreakdown)
        XCTAssertEqual(breakdown.total, 6_144, "Keep the actual engine total")
        XCTAssertGreaterThan(breakdown.counts[.tools] ?? 0, 0)
        XCTAssertTrue(breakdown.approximate)
        XCTAssertTrue(breakdown.usesEngineScaledCount)
        XCTAssertTrue(probe.calls.isEmpty, "A large fragment must use byte attribution, without starting the tokenizer")
        XCTAssertLessThan(seconds, 1, "Optional finish diagnostics must settle before the idle deadline")
        XCTAssertNil(engine.contextInspection)
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertTrue(probe.calls.isEmpty, "No deferred tokenizer work may start after cleanup")
        print("P2F_POST_RUN seconds=\(seconds) diagnostic_encoder_calls=\(probe.calls.count) prompt_tokens=\(breakdown.total)")
    }

    func testLongSingleCategoryUsesExactEngineTotalWithoutRetokenizing() async throws {
        let probe = EncoderProbe(), text = String(repeating: "🙂", count: 12_000)
        let measured = await Task.detached {
            ContextTokenMeasurement.measure(rendered: text, promptTokens: 12_345, withoutTools: nil,
                snippets: [.init(text: text, category: .messages, messageIndex: 0)],
                encode: { probe.encode($0) })
        }.value
        XCTAssertEqual(measured?.counts, [.messages: 12_345])
        XCTAssertEqual(measured?.approximate, false)
        XCTAssertEqual(measured?.usesEngineScaledCount, false)
        XCTAssertTrue(probe.calls.isEmpty)
    }

    func testShortFragmentsRetainTokenizerBasedAttribution() async throws {
        let probe = EncoderProbe()
        let measured = await Task.detached {
            ContextTokenMeasurement.measure(rendered: "SYS|question", promptTokens: 12, withoutTools: nil,
                snippets: [.init(text: "SYS", category: .system)], encode: { probe.encode($0) })
        }.value
        XCTAssertEqual(measured?.counts[.system], 3)
        XCTAssertEqual(measured?.approximate, false)
        XCTAssertFalse(probe.calls.isEmpty)
        XCTAssertTrue(probe.calls.allSatisfy { $0 <= 8 * 1024 })
    }
}


extension ContextInspectionTests {
    func testP26EveryToolChannelShowsElapsedAndProducerCountBeforeCompletion() throws {
        for name in ["mcp__app_4d49dffb22e64adda4b530521b9ff3dd__execute_blender_code", "terminal", "update_plan", "unknown_action"] {
            let progress = GenerationTokenProgress()
            progress.recordToken(decoded: "<think>reasoning", now: 10)
            progress.recordToken(decoded: "</think>", now: 11)
            progress.recordToken(decoded: "<tool_call>{\"name\":\"" + name + "\",\"arguments\":{", now: 20)
            for _ in 0..<25 { progress.recordToken(decoded: "private payload", now: 21) }
            let snapshot = progress.snapshot
            XCTAssertEqual(snapshot.toolGeneratedTokens, 26)
            XCTAssertEqual(snapshot.generatedTokens, 28)
            XCTAssertEqual(snapshot.toolProgressCaption(now: 920), "15:00 · " + String(localized: "\(26) tokens"))
            let label = try XCTUnwrap(snapshot.label(now: 920))
            XCTAssertFalse(label.contains("private payload"))
            XCTAssertFalse(label.contains("app_4d49"))
            XCTAssertTrue(label.contains("15:00"))
            XCTAssertTrue(label.contains("26"))
            XCTAssertEqual(snapshot.toolProgressCaption(now: 19), "0:00 · " + String(localized: "\(26) tokens"))
        }
    }

    func testP26ToolProgressResetsOnNextCallStopAndLateProducer() throws {
        let progress = GenerationTokenProgress()
        progress.recordToken(decoded: "<tool_call><function=terminal>", now: 100)
        progress.recordToken(decoded: "payload", now: 101)
        XCTAssertEqual(progress.snapshot.toolGeneratedTokens, 2)
        progress.recordToken(decoded: "</tool_call>", now: 102)
        XCTAssertNil(progress.snapshot.toolProgressCaption(now: 200))
        progress.recordToken(decoded: "<tool_call><function=update_plan>", now: 210)
        XCTAssertEqual(progress.snapshot.toolGeneratedTokens, 1)
        XCTAssertEqual(progress.snapshot.toolStartedAt, 210)
        XCTAssertTrue(try XCTUnwrap(progress.snapshot.toolProgressCaption(now: 211)).hasPrefix("0:01"))
        progress.discardToken()
        XCTAssertEqual(progress.snapshot.toolGeneratedTokens, 0)
        progress.finish()
        progress.recordToken(decoded: "<tool_call><function=terminal>", now: 300)
        XCTAssertNil(progress.snapshot.label(now: 999))
        XCTAssertNil(progress.snapshot.toolProgressCaption(now: 999))
        XCTAssertNil(GenerationTokenProgress().snapshot.toolProgressCaption(now: 999))
    }

    func testP26UntokenizedFragmentsShowBytesAndIncompleteHeaderStillShowsProgress() throws {
        let progress = GenerationTokenProgress()
        let prefix = "<tool_call>"
        progress.recordToken(decoded: prefix, countsAsToken: false, now: 5)
        progress.recordToken(decoded: "é", countsAsToken: false, now: 6)
        XCTAssertEqual(progress.snapshot.toolGeneratedBytes, prefix.utf8.count + 2)
        XCTAssertEqual(progress.snapshot.toolGeneratedTokens, 0)
        XCTAssertEqual(progress.snapshot.toolProgressCaption(now: 7), "0:02 · " + String(localized: "\(prefix.utf8.count + 2) bytes"))
        XCTAssertTrue(try XCTUnwrap(progress.snapshot.label(now: 7)).hasPrefix("Writing a tool call…"), "a call being written says so, not Preparing")
        let worker = ExternalMLXEngine.GenerationProgress()
        worker.recordValidatedToken(decoded: "<tool_call><function=terminal>")
        XCTAssertNotNil(worker.activity.snapshot.toolProgressCaption())
        worker.finish()
        XCTAssertNil(worker.activity.snapshot.toolProgressCaption())
    }

    @MainActor
    func testP26IdleAndWaitingStatusNeverPollProgress() async throws {
        var reads = 0
        let progress = GenerationTokenProgress()
        let host = NSHostingView(rootView: AnyView(EmptyView()))
        host.frame = NSRect(x: 0, y: 0, width: 560, height: 80)
        for state: RunActivityState in [.waitingForApproval, .waitingForAnswer, .waitingForMemory, .text("Stopped"), .runningTool("terminal", target: nil, action: nil)] {
            host.rootView = AnyView(PromptProcessingStatusText(state: state, streamActivity: {
                reads += 1; return progress.snapshot
            }))
            host.layoutSubtreeIfNeeded()
            let before = reads
            try await Task.sleep(for: .milliseconds(1100))
            XCTAssertEqual(reads, before, "No generation timer for \(state)")
        }
        host.rootView = AnyView(EmptyView())
        XCTAssertEqual(reads, 0)
        XCTAssertEqual(GenerationTokenProgress.refreshInterval, 1)
    }
}

// Owned native specimens: no inference, installed application, or screen capture.
extension ContextInspectionTests {
    @MainActor
    private func n2Capture<V: View>(_ view: V, name: String, width: CGFloat, height: CGFloat,
                                   dark: Bool, verify: (NSHostingView<AnyView>) async throws -> Void = { _ in }) async throws {
        let output = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/n2/screenshots")
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let host = NSHostingView(rootView: AnyView(view.environment(\.colorScheme, dark ? .dark : .light)))
        let window = NSWindow(contentRect: .init(x: -2000, y: -2000, width: width, height: height),
                              styleMask: [.titled], backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false; window.contentView = host
        window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        if !NSRunningApplication.current.isFinishedLaunching { NSApp.finishLaunching() }
        let manual = NSAccessibility.Attribute(rawValue: "AXManualAccessibility")
        let enhanced = NSAccessibility.Attribute(rawValue: "AXEnhancedUserInterface")
        let oldManual = p1dAXFlag(manual), oldEnhanced = p1dAXFlag(enhanced)
        p1dSetAXFlag(manual, true); p1dSetAXFlag(enhanced, true)
        window.orderFront(nil)
        defer {
            window.orderOut(nil); window.close()
            p1dSetAXFlag(manual, oldManual); p1dSetAXFlag(enhanced, oldEnhanced)
        }
        try await Task.sleep(for: .milliseconds(200)); host.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            .write(to: output.appendingPathComponent("\(name)-\(dark ? "dark" : "light").png"))
        try await verify(host)
    }

    @MainActor
    func testN2NativeRunBarAndAlwaysWrappedLivePreviewSnapshots() async throws {
        let source = "import SwiftUI\n\nstruct AppView: View {\n    var body: some View {\n        Text(\"A long live preview line should always wrap within its pane without needing a wrap button.\")\n    }\n}\n"
        let progress = GenerationTokenProgress(), presentation = StreamedFilePreviewPresentation()
        progress.recordToken(decoded: "<tool_call><function=write_file><parameter=path>App.swift</parameter><parameter=content>" + source)
        progress.flushTargetParserForTesting(); presentation.update(progress.snapshot)
        defer { progress.finish() }
        func viewers(_ view: NSView) -> [WorkspaceFileScrollView] {
            (view as? WorkspaceFileScrollView).map { [$0] } ?? view.subviews.flatMap(viewers)
        }
        for dark in [false, true] {
            let reasoning = GenerationTokenProgress.Snapshot(channel: .reasoning, lastEventAt: 0)
            try await n2Capture(AgentPinnedRunBar(activity: .init(state: .reasoning, startedAt: .now),
                streamActivity: { reasoning }, onPause: {}, onStop: {})
                .padding(16).background(LLMiniUI.surfaceBase), name: "reasoning-no-preview", width: 600, height: 80, dark: dark) { host in
                    XCTAssertFalse(self.p1dContextNodes(host).contains { $0.identifier == "agent-run-file-preview" })
                }
            for width: CGFloat in [360, 720] {
                let view = VStack(spacing: 12) {
                    AgentPinnedRunBar(activity: .init(state: .preparingToolCall, startedAt: .now),
                        streamActivity: { progress.snapshot }, onPause: {}, onStop: {})
                    StreamedFilePreviewPane(presentation: presentation)
                }.padding(12).background(LLMiniUI.surfaceBase)
                try await n2Capture(view, name: "writing-\(Int(width))", width: width, height: 380, dark: dark) { host in
                    XCTAssertTrue(self.p1dContextNodes(host).contains { $0.identifier == "agent-run-file-preview" })
                    XCTAssertTrue(self.p1dContextNodes(host).contains { $0.identifier == "workspace.streamingFilePreview.hide" })
                    XCTAssertFalse(self.p1dContextNodes(host).contains { $0.identifier == "workspace.preview.wrap" })
                    let viewer = try XCTUnwrap(viewers(host).first)
                    XCTAssertFalse(viewer.hasHorizontalScroller)
                    XCTAssertEqual((viewer.documentView as? NSTextView)?.string, source)
                }
            }
        }
    }

    @MainActor
    func testN2NativeQueueEditActionReturnsTextAndFocusToComposer() async throws {
        let container = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(container), thread = ChatThread(), controller = ChatController()
        context.autosaveEnabled = false; context.insert(thread)
        let turn = QueuedTurn(prompt: "Review the queued request.", thread: thread)
        context.insert(turn); try context.save()
        let draft = ComposerDraft(); draft.text = "Keep the current draft."
        var editCount = 0
        let view = PromptField(isGenerating: true, isModelLoaded: true, isInputEnabled: true,
            disabledPlaceholder: "", supportsImages: false, supportsVideo: false, attachmentsEnabled: true,
            maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes, queuedTurns: [turn],
            onSend: { _, _, _, _ in false }, onQueue: { _, _, _, _, _, _ in false },
            onRemoveQueuedTurn: { controller.removeQueuedTurn($0) }, onStop: {}, draft: draft,
            onEditQueuedTurn: { item in
                editCount += 1; return controller.editQueuedTurn(item, into: draft)
            }, onOpenMCPServers: {})
        try await n2Capture(view.padding(16).background(LLMiniUI.surfaceBase), name: "queue-edit", width: 600, height: 260, dark: false) { host in
            let nodes = self.p1dContextNodes(host)
            XCTAssertTrue(nodes.contains { $0.identifier == "composer.add" })
            XCTAssertFalse(nodes.contains { $0.identifier == "composer.mcp" }, "MCP belongs inside +, not in the header")
            let edit = try XCTUnwrap(nodes.first { $0.identifier == "queued-message.edit" })
            XCTAssertEqual(edit.getter("accessibilityLabel") as? String, String(localized: "Edit queued request"))
            XCTAssertTrue(edit.press())
            try await Task.sleep(for: .milliseconds(100)); host.layoutSubtreeIfNeeded()
            XCTAssertTrue(host.window?.firstResponder is PromptEditorTextView)
        }
        // The native Button exposes the same action to keyboard and VoiceOver.
        try await Task.sleep(for: .milliseconds(100))
        XCTAssertEqual(editCount, 1)
        XCTAssertEqual(draft.text, "Review the queued request.\n\nKeep the current draft.")
        XCTAssertTrue(thread.visibleQueuedTurns.isEmpty)
        let after = PromptField(isGenerating: false, isModelLoaded: true, isInputEnabled: true,
            disabledPlaceholder: "", supportsImages: false, supportsVideo: false, attachmentsEnabled: true,
            maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes, queuedTurns: [],
            onSend: { _, _, _, _ in false }, onQueue: { _, _, _, _, _, _ in false },
            onRemoveQueuedTurn: { _ in }, onStop: {}, draft: draft, onOpenMCPServers: {})
        try await n2Capture(after.padding(16).background(LLMiniUI.surfaceBase), name: "queue-edit-draft", width: 600, height: 230, dark: true)
    }
}

private final class N2MCPSecrets: MCPSecretStore, @unchecked Sendable {
    func read(account: String) throws -> Data? { nil }
    func write(_ data: Data?, account: String) throws { }
}

extension ContextInspectionTests {
    @MainActor
    func testN2NativeMCPSelectionSheetPreservesPerChatSelectionAndRevocation() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("n2-mcp")
        try FileManager.default.createDirectory(at: root.appendingPathComponent(".llmini"), withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let config = try JSONEncoder().encode(MCPProjectConfiguration(servers: [.init(name: "Workspace tools", executable: "fixture-mcp")]))
        try config.write(to: root.appendingPathComponent(".llmini/mcp.json"))
        let registry = MCPAppRegistry(secrets: N2MCPSecrets())
        try await registry.save(name: "Studio tools", command: "/usr/bin/true", arguments: [], environment: [:], path: "/usr/bin")
        let server = try XCTUnwrap(registry.servers.first)
        let settings = MCPProjectSettings(registry: registry), thread = ChatThread(), otherChat = UUID()
        thread.agentMode = true; thread.projectPath = root.path
        try registry.select(true, key: server.routeName, chat: otherChat)
        let authority = server.routeName + "|binary|arguments"
        registry.grant(authority, chat: thread.id); registry.grant(authority, chat: otherChat)
        let project = WorkspacePathPolicy(rootURL: root).workspaceRoot
        let projectKey = MCPAppRegistry.projectKey(project, name: "Workspace tools")
        for dark in [false, true] {
            let view = MCPComposerControl(thread: thread, registry: registry, projectSettings: settings)
            try await n2Capture(view, name: "mcp-selection", width: 440, height: 420, dark: dark) { host in
                let nodes = self.p1dContextNodes(host)
                XCTAssertTrue(nodes.contains { $0.identifier == "mcp.manage" })
                XCTAssertTrue(nodes.contains { $0.identifier == "project.mcp" })
                XCTAssertTrue(nodes.contains { $0.identifier == "mcp.select." + projectKey })
                let select = try XCTUnwrap(nodes.first { $0.identifier == "mcp.select." + server.routeName })
                _ = select.press() // SwiftUI toggles can return false after applying the action.
                try await Task.sleep(for: .milliseconds(50))
                XCTAssertEqual(registry.selected(server.routeName, chat: thread.id), !dark)
                XCTAssertTrue(registry.selected(server.routeName, chat: otherChat))
                if dark {
                    XCTAssertTrue(try XCTUnwrap(nodes.first { $0.identifier == "mcp.revoke." + server.routeName }).press())
                    XCTAssertFalse(registry.permits(authority, chat: thread.id))
                    XCTAssertTrue(registry.permits(authority, chat: otherChat))
                }
            }
        }
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent(".llmini/mcp.json")), config)
    }
}


extension ContextInspectionTests {
    @MainActor
    func testN2PreviewTogglePollsLiveReaderAcrossWritingAndCompletion() async throws {
        let progress = GenerationTokenProgress()
        progress.prepare(renderedSuffix: "<think>")
        let view = AgentPinnedRunBar(activity: .init(state: .preparingToolCall, startedAt: .now),
            streamActivity: { progress.snapshot }, onPause: {}, onStop: {})
            .padding(16).background(LLMiniUI.surfaceBase)
        try await n2Capture(view, name: "live-transition", width: 600, height: 90, dark: false) { host in
            XCTAssertFalse(self.p1dContextNodes(host).contains { $0.identifier == "agent-run-file-preview" })
            progress.recordToken(decoded: "</think><tool_call><function=edit_file><parameter=new_string>Updated code")
            progress.flushTargetParserForTesting()
            try await Task.sleep(for: .milliseconds(600)); host.layoutSubtreeIfNeeded()
            XCTAssertTrue(self.p1dContextNodes(host).contains { $0.identifier == "agent-run-file-preview" })
            progress.finish()
            try await Task.sleep(for: .milliseconds(600)); host.layoutSubtreeIfNeeded()
            XCTAssertFalse(self.p1dContextNodes(host).contains { $0.identifier == "agent-run-file-preview" })
        }
    }
}


extension ContextInspectionTests {
    func testStructuredToolArgumentsHaveTheirOwnCategoryInChatAndRawInputs() async throws {
        let code = "print(\"https://example.test/🙂\")\nlet total = 3.14 + 2.86"
        let path = "main.swift"
        let call = ToolCall(function: .init(name: "write_file", arguments: ["path": .string(path), "content": .string(code)]), id: "c1")
        let chat: [Chat.Message] = [.user("TASK"), .assistant("WRITE", toolCalls: [call]), .tool("SAVED " + code, id: "c1")]
        let raw = DefaultMessageGenerator().generate(messages: chat)
        let encoder = JSONEncoder(); encoder.outputFormatting = [.withoutEscapingSlashes]
        let escapedCode = String(decoding: try encoder.encode(code), as: UTF8.self)
        let escapedPath = String(decoding: try encoder.encode(path), as: UTF8.self)
        let xml = "<function=write_file><parameter=path>" + path + "</parameter><parameter=content>" + code + "</parameter></function>"
        let json = "{\"name\":\"write_file\",\"arguments\":{\"path\":" + escapedPath + ",\"content\":" + escapedCode + "}}"
        for input in [UserInput(chat: chat), UserInput(prompt: .messages(raw))] {
            for (payload, expected) in [(xml, code.utf8.count + path.utf8.count),
                                        (json, escapedCode.utf8.count + escapedPath.utf8.count)] {
                let recorder = recorder(), id = recorder.begin(backend: "MLX")
                recorder.capture(id, input: input)
                let snippets = recorder.tokenSnippetsForWorker(id)
                XCTAssertTrue(snippets.contains { $0.category == .toolCalls })
                let rendered = "<user>TASK</user><assistant>WRITE" + payload + "</assistant><tool>SAVED " + code + "</tool>"
                let measured = await Task.detached {
                    ContextTokenMeasurement.measure(rendered: rendered, promptTokens: rendered.utf8.count,
                        withoutTools: nil, snippets: snippets, encode: { $0.utf8.count })
                }.value
                let result = try XCTUnwrap(measured)
                XCTAssertEqual(result.counts[.toolCalls], expected)
                XCTAssertEqual(result.counts[.results], ("SAVED " + code).utf8.count, "Echoed arguments in tool output remain results")
                XCTAssertGreaterThan(result.counts[.other] ?? 0, 0, "Call envelopes remain template overhead")
                XCTAssertEqual(result.total, rendered.utf8.count)
                let restored = try JSONDecoder().decode(ContextTokenBreakdown.self, from: JSONEncoder().encode(result))
                XCTAssertEqual(restored.counts[.toolCalls], expected)
            }
        }
        let ggufRows = [("user", "TASK"), ("assistant", "WRITE")]
            + ContextInspectionRecorder.argumentRows([call]) + [("tool", "SAVED " + code)]
        XCTAssertEqual(ggufRows.filter { $0.0 == "assistant_tool_arguments" }.count, 2)
    }
}


extension ContextInspectionTests {
    func testBatchedCallsAndIdenticalArgumentsCountEveryOccurrence() async throws {
        let arguments: [String: JSONValue] = ["old_string": .string("same"), "new_string": .string("same")]
        let calls = ["c1", "c2"].map { ToolCall(function: .init(name: "edit_file", arguments: arguments), id: $0) }
        let recorder = recorder(), id = recorder.begin(backend: "MLX")
        recorder.capture(id, input: UserInput(chat: [.user("TASK"), .assistant("", toolCalls: calls), .tool("same", id: "c1")]))
        let snippets = recorder.tokenSnippetsForWorker(id)
        let envelope = "<function=edit_file><parameter=old_string>same</parameter><parameter=new_string>same</parameter></function>"
        let rendered = "<user>TASK</user><assistant>" + envelope + envelope + "</assistant><tool>same</tool>"
        let measured = await Task.detached {
            ContextTokenMeasurement.measure(rendered: rendered, promptTokens: rendered.utf8.count,
                withoutTools: nil, snippets: snippets, encode: { $0.utf8.count })
        }.value
        XCTAssertEqual(measured?.counts[.toolCalls], 16)
        XCTAssertEqual(measured?.counts[.results], 4)
        XCTAssertEqual(measured?.total, rendered.utf8.count)
    }
}


final class AgentProgressLineTests: XCTestCase {
    private func input(_ phase: AgentProgressLinePolicy.Phase = .thinking) -> AgentProgressLinePolicy.Input {
        .init(step: 14, phase: phase, elapsed: 725, reasoningTokens: 2_900, reasoningBudget: 4_096,
            answerTokens: 150, tokensPerSecond: 4.1, promptPercentage: 42,
            tasks: [.init(title: "Done", status: .done), .init(title: "Repair division", status: .running)],
            checks: .init(build: .init(passed: true), tests: .init(passed: false, failures: 3)))
    }
    func testFormattingIncludesEveryCurrentPartAndPlanTooltip() {
        let value = input(), parts = AgentProgressLinePolicy.parts(value)
        XCTAssertEqual(parts.map(\.id), ["step", "phase", "tokens", "speed", "plan", "build", "tests"])
        XCTAssertEqual(parts[0].text, String(localized: "Step \(14)"))
        XCTAssertTrue(parts[1].text.contains("12:05"))
        XCTAssertTrue(parts[2].text.contains(2_900.formatted()))
        XCTAssertTrue(parts[2].text.contains(4_096.formatted()))
        XCTAssertTrue(parts[5].text.contains("✓")); XCTAssertTrue(parts[6].text.contains("✗ 3"))
        XCTAssertTrue(AgentProgressLinePolicy.tooltip(value).hasSuffix("\nRepair division"))
    }
    func testNoLimitWritingContextToolAndMissingDataOmitIrrelevantParts() {
        var value = input(); value.reasoningBudget = nil
        XCTAssertFalse(AgentProgressLinePolicy.parts(value).first { $0.id == "tokens" }!.text.contains("/"))
        value.phase = .writing
        let writing = AgentProgressLinePolicy.parts(value).first { $0.id == "tokens" }!.text
        XCTAssertTrue(writing.contains(150.formatted())); XCTAssertFalse(writing.contains(2_900.formatted()))
        value.phase = .context
        XCTAssertEqual(AgentProgressLinePolicy.parts(value).first { $0.id == "tokens" }?.text, "42%")
        XCTAssertFalse(AgentProgressLinePolicy.parts(value).contains { $0.id == "speed" })
        value.phase = .tool
        XCTAssertFalse(AgentProgressLinePolicy.parts(value).contains { $0.id == "tokens" || $0.id == "speed" })
        value.tasks = []; value.checks = .init(); value.step = nil
        XCTAssertEqual(AgentProgressLinePolicy.parts(value).map(\.id), ["phase"])
    }
    /// The run line shows the phase's clock alone. Nothing is dropped
    /// to fit any more; every part stays in the tooltip and VoiceOver text.
    func testRunLineShowsTheClockAndAlwaysKeepsFullAccessibleText() {
        let value = input(), parts = AgentProgressLinePolicy.parts(value)
        XCTAssertEqual(AgentProgressLinePolicy.clock(value.elapsed), "12:05")
        XCTAssertTrue(parts.first { $0.id == "phase" }!.text.contains(AgentProgressLinePolicy.clock(value.elapsed)))
        let tooltip = AgentProgressLinePolicy.tooltip(value)
        for part in parts { XCTAssertTrue(tooltip.contains(part.text), part.id) }
        XCTAssertTrue(tooltip.contains(parts.first { $0.id == "speed" }!.text))
        XCTAssertTrue(tooltip.hasPrefix(AgentProgressLinePolicy.text(parts)))
    }
    func testPhaseFollowsProducerAndRunningToolsTakePrecedenceOverOldTokens() {
        var stream = GenerationTokenProgress.Snapshot(channel: .reasoning, lastEventAt: nil)
        XCTAssertEqual(AgentProgressLinePolicy.phase(activity: .composing, stream: stream), .thinking)
        XCTAssertEqual(AgentProgressLinePolicy.phase(activity: .runningTerminal, stream: stream), .tool)
        stream.isProcessingPrompt = true
        XCTAssertEqual(AgentProgressLinePolicy.phase(activity: .reasoning, stream: stream), .context)
        XCTAssertEqual(AgentProgressLinePolicy.phase(activity: .waitingForApproval, stream: stream), .waiting)
        let writing = GenerationTokenProgress.Snapshot(channel: .tool("write_file"), lastEventAt: nil)
        XCTAssertEqual(AgentProgressLinePolicy.phase(activity: .reasoning, stream: writing), .writing)
    }
    func testVerdictsFromSyntheticTerminalOutputAndLatestUpdate() throws {
        struct Fixture: Decodable { let source: String; let content: String }
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Fixtures/n5-terminal-outputs.json")
        let fixtures = try JSONDecoder().decode([Fixture].self, from: Data(contentsOf: url))
        let expected: [(Bool?, Int?, Bool?, Int?)] = [
            (false, 2, nil, nil), (true, nil, nil, nil), (false, 50, nil, nil),
            (true, nil, false, nil), (true, nil, false, 4), (true, nil, false, 1), (true, nil, true, nil)]
        XCTAssertEqual(fixtures.count, expected.count)
        for (fixture, outcome) in zip(fixtures, expected) {
            var checks = AgentProgressLinePolicy.Checks(); checks.consume(fixture.content)
            XCTAssertEqual(checks.build?.passed, outcome.0, fixture.source)
            XCTAssertEqual(checks.build?.failures, outcome.1, fixture.source)
            XCTAssertEqual(checks.tests?.passed, outcome.2, fixture.source)
            XCTAssertEqual(checks.tests?.failures, outcome.3, fixture.source)
        }
        var checks = AgentProgressLinePolicy.Checks()
        checks.consume(fixtures[4].content); checks.consume(fixtures[6].content)
        XCTAssertEqual(checks.tests, .init(passed: true))
        var combined = AgentProgressLinePolicy.Checks()
        combined.consume(fixtures[0].content + "\n" + fixtures[4].content + "\n" + fixtures[6].content)
        XCTAssertEqual(combined.build, .init(passed: true))
        XCTAssertEqual(combined.tests, .init(passed: true), "The last command wins within a combined terminal result")
        checks.consume("[exit status 0]\nExecuted 0 tests, with 0 failures")
        XCTAssertEqual(checks.tests, .init(passed: true), "A zero-test footer cannot overwrite a prior verdict")
        var absent = AgentProgressLinePolicy.Checks(); absent.consume("[exit status 0]\nhello")
        XCTAssertNil(absent.build); XCTAssertNil(absent.tests)
    }
    @MainActor func testAppKitPollingIsThrottledAndLabelStaysOnOneLine() throws {
        var polls = 0
        var runID = UUID()
        let activity = RunActivityPresentation(state: .reasoning, startedAt: .now)
        let view = AgentProgressLineNSView(source: {
            polls += 1
            return .init(runID: runID, activity: activity, pass: nil, passElapsed: 0, stream: nil, percentage: nil, history: [])
        })
        let now = Date.now
        view.refresh(at: now); view.refresh(at: now.addingTimeInterval(0.2)); view.refresh(at: now.addingTimeInterval(0.9))
        XCTAssertEqual(polls, 1)
        runID = UUID(); view.refresh(at: now.addingTimeInterval(1))
        XCTAssertEqual(polls, 2)
        let label = try XCTUnwrap(view.subviews.first as? NSTextField)
        XCTAssertNotNil(label.toolTip)
        XCTAssertEqual(label.maximumNumberOfLines, 1)
        view.stopClock()
    }
}
