import AppKit
import Foundation
import os
import CoreGraphics
import ImageIO
import OpenComputerUseKit
import MLXLMCommon
import XCTest
@testable import LLMini

final class ComputerAppEvidenceJournalTests: XCTestCase {
    func testShortLiveResultKeepsActionStatusBeforeLongFreshStateAndMarksTruncation() {
        for notice in [OpenComputerAppNativeSession.missingTargetNotice,
                       "[No visible application change was observed; the intended effect is not confirmed.]"] {
            let response = state("App=com.example.Fixture (pid 101)\n1 text Display 84\n"
                + String(repeating: "2 AXButton Long control title 界\n", count: 300) + notice)
            let short = ComputerAppLiveResultScope.shortObservation(response)
            XCTAssertTrue(short.hasPrefix(notice))
            XCTAssertTrue(short.contains("Display 84"))
            XCTAssertTrue(short.hasSuffix("[Live application excerpt truncated.]"))
            XCTAssertLessThanOrEqual(short.utf8.count, 2_048)
        }
    }

    func testHistoricalActionEvidenceKeepsIdentityWithoutOldTargetIndexes() {
        let receipt = "[LLMmini action: performed AXPress; element_index=1000000002; role=AXButton; title=\"2\"; requested_index=1000000012, recovered by unique identity. This index describes the acted target; use the fresh indexes below for the next action.]"
        let history = ComputerAppEvidenceJournal.historicalText(receipt + "\n1000000013 text Display 12")
        XCTAssertTrue(history.contains("performed AXPress; role=AXButton; title=\"2\""))
        XCTAssertTrue(history.contains("Display 12"))
        XCTAssertFalse(history.contains("10000000"))
        XCTAssertFalse(history.contains("use the fresh indexes below"))
    }

    private func state(_ text: String) -> ComputerAppResponse {
        .init(text: text, images: [], isError: false)
    }

    func testInitialAndFinalFactsSurviveChangedAndRepeatedObservations() {
        var journal = ComputerAppEvidenceJournal()
        journal.record(state("App=com.example.Fixture (pid 123)\n0 window Fixture\n\t1 text Primary counter: 8133"), after: "get_app_state")
        let final = state("App=com.example.Fixture (pid 123)\n0 window Fixture\n\t8 text Primary counter: 8134")
        journal.record(final, after: "click")
        let beforeRepeat = journal.renderedText
        journal.record(state("App=com.example.Fixture (pid 123)\n0 window Fixture\n\t9 text Primary counter: 8134"), after: "get_app_state")
        XCTAssertEqual(journal.renderedText, beforeRepeat, "Renumbering AX targets must not duplicate facts")
        XCTAssertTrue(journal.renderedText.contains("8133"))
        XCTAssertTrue(journal.renderedText.contains("8134"))
        XCTAssertTrue(journal.renderedText.contains("observation 1, after get_app_state"))
        XCTAssertTrue(journal.renderedText.contains("observation 2, after click"))
        XCTAssertTrue(journal.history(excludingCurrent: final).contains("8133"))
        XCTAssertFalse(journal.history(excludingCurrent: final).contains("8134"))
    }

    func testNativeTargetsAreRemovedWithoutChangingCitationsDatesOrURLs() {
        let source = """
        App=com.apple.Safari (pid 100)
        Window: "Sources", App: Safari.
        0 window Sources
        \t7 link [1] Model release 2026-09-12 https://example.test/page?element_index=42
        \t8 button Read source (focused) ID: source.button Secondary Actions: press Frame: x=12, y=34, w=80, h=30
        \t9 Safari
        2026 publication dates stay verbatim.
            2026 releases listed below.
        \t2026-09-12 source date.
            [1] Indented source reference remains.
        [1] Source reference remains.
        The focused UI element is 8 button.
        """
        let text = ComputerAppEvidenceJournal.historicalText(source)
        XCTAssertFalse(text.contains("7 link"))
        XCTAssertFalse(text.contains("8 button"))
        XCTAssertTrue(text.contains("9 Safari"), "An unknown prefix cannot be distinguished from source text")
        for metadata in ["pid 100", "source.button", "Secondary Actions", "Frame:", "x=12", "focused UI element"] {
            XCTAssertFalse(text.contains(metadata), metadata)
        }
        for fact in ["[1] Model release 2026-09-12", "https://example.test/page?element_index=42",
                     "2026 publication dates stay verbatim.", "2026 releases listed below.",
                     "2026-09-12 source date.", "[1] Indented source reference remains.", "[1] Source reference remains."] {
            XCTAssertTrue(text.contains(fact), fact)
        }
    }

    func testKnownNativeRolePrefixesAreRecognizedWithoutUsingIndentation() {
        for role in ["standard window", "HTML content", "HTML 内容", "toggle button", "disclosure triangle",
                     "AXButton", "text area", "progress indicator", "color well", "outline row"] {
            XCTAssertEqual(ComputerAppEvidenceJournal.historicalText("27 \(role) Source value 2026"),
                           "\(role) Source value 2026")
            XCTAssertEqual(ComputerAppEvidenceJournal.historicalText("    27 \(role) Source value 2026"),
                           "\(role) Source value 2026")
        }
    }

    func testSelectionAndOtherObservedTraitsRemainDistinctHistoricalFacts() {
        for traits in ["selected", "focused, selected", "settable", "settable, selected",
                       "expanded", "disabled", "focused, settable, selected"] {
            XCTAssertEqual(ComputerAppEvidenceJournal.historicalText("8 tab (\(traits)) Release notes"),
                           "tab (\(traits)) Release notes")
        }
        var journal = ComputerAppEvidenceJournal()
        journal.record(state("8 tab Release notes"), after: "get_app_state")
        journal.record(state("8 tab (selected) Release notes"), after: "click")
        XCTAssertTrue(journal.renderedText.contains("observation 1"))
        XCTAssertTrue(journal.renderedText.contains("observation 2"))
        XCTAssertTrue(journal.renderedText.contains("tab (selected) Release notes"))
        XCTAssertFalse(journal.renderedText.contains("8 tab"))
    }

    func testBoundedHistoryKeepsInitialAndRecentEvidenceAndDisclosesOmissions() {
        var journal = ComputerAppEvidenceJournal()
        for index in 0..<30 {
            journal.record(state("Fact-\(index) " + String(repeating: "данные ", count: 1_000)), after: "get_app_state")
            XCTAssertLessThanOrEqual(journal.renderedText.utf8.count, ComputerAppEvidenceJournal.maximumBytes)
        }
        XCTAssertTrue(journal.renderedText.contains("Fact-0 "))
        XCTAssertTrue(journal.renderedText.contains("Fact-29 "))
        XCTAssertFalse(journal.renderedText.contains("Fact-1 "))
        XCTAssertTrue(journal.renderedText.contains("observation was truncated"))
        XCTAssertTrue(journal.renderedText.contains("intermediate observations were omitted"))
    }

    func testFailuresAndTerminationDoNotBecomeNewObservedPageFacts() {
        var journal = ComputerAppEvidenceJournal()
        journal.record(state("Verified source 2026-09-12"), after: "get_app_state")
        let before = journal.renderedText
        journal.record(.init(text: "Unknown effect 9999", images: [], isError: true), after: "click")
        journal.record(.init(text: "App terminated", images: [], isError: false, applicationTerminated: true), after: "press_key")
        XCTAssertEqual(journal.renderedText, before)
    }

    func testBothBackendsAndPartialReportReceiveSameBoundedNonactionableHistory() throws {
        var journal = ComputerAppEvidenceJournal()
        journal.record(state("1 text Initial counter: 8133"), after: "get_app_state")
        let current = state("2 text Final counter: 8134")
        journal.record(current, after: "click")
        let mlx = try ComputerAppObservationPrompt.mlxMessage(for: current, evidence: journal)
        let gguf = ComputerAppObservationPrompt.ggufMessage(for: current, evidence: journal)
        XCTAssertEqual(mlx.content, gguf.content)
        XCTAssertTrue(mlx.images.isEmpty)
        XCTAssertTrue(gguf.mediaData.isEmpty)
        XCTAssertTrue(mlx.content.contains("Initial counter: 8133"))
        XCTAssertTrue(mlx.content.contains("2 text Final counter: 8134"), "Current targets stay intact")
        XCTAssertFalse(mlx.content.contains("1 text Initial"), "Historical targets are not actionable")
        XCTAssertTrue(mlx.content.contains("not a new task"))
        let report = try XCTUnwrap(ComputerAppObservationPrompt.reportText(evidence: journal, lastObservation: current))
        XCTAssertTrue(report.contains("8133"))
        XCTAssertTrue(report.contains("8134"))
        XCTAssertFalse(report.contains("2 text Final"))
        XCTAssertTrue(report.contains("no actions allowed"))
    }

    func testBudgetedProjectionKeepsInitialAndRecentSourceExcerptsWithoutMutatingJournal() throws {
        var journal = ComputerAppEvidenceJournal()
        for index in 0..<3 {
            journal.record(state("Source-\(index) release 2026-09-12\n" + String(repeating: "Сведения. ", count: 200)
                + "\nhttps://example.test/source-\(index) marker-END-\(index)"), after: "get_app_state")
        }
        let full = journal.renderedText
        for bytes in ComputerAppPromptBudgetPolicy.historyByteTiers {
            let projection = journal.renderedText(maximumBytes: bytes)
            XCTAssertLessThanOrEqual(projection.utf8.count, bytes)
            XCTAssertTrue(projection.contains("Source-0 release 2026-09-12"))
            XCTAssertTrue(projection.contains("https://example.test/source-2 marker-END-2"))
            XCTAssertEqual(journal.renderedText, full, "Prompt fitting must not destroy RAM evidence")
            let current = state("94 text Current verification marker\n95 link Continue https://example.test/next")
            let mlx = try ComputerAppObservationPrompt.mlxMessage(for: current, evidence: journal, maximumHistoryBytes: bytes)
            let gguf = ComputerAppObservationPrompt.ggufMessage(for: current, evidence: journal, maximumHistoryBytes: bytes)
            XCTAssertEqual(mlx.content, gguf.content)
            XCTAssertTrue(mlx.content.hasSuffix(current.text), "The full current indexes and values must remain intact")
        }
        XCTAssertTrue(journal.renderedText(maximumBytes: 2_048).contains("Evidence shortened to fit"))
    }

    func testRecordingLongBrowserStateRetainsSourceHeaderAndArticleTail() {
        var journal = ComputerAppEvidenceJournal()
        journal.record(state("Window: Research source https://example.test/release\n"
            + String(repeating: "Navigation control and browser chrome.\n", count: 300)
            + "Release date: 2026-09-17; publication date: 2026-09-18; verification marker: exact-tail-fact"),
            after: "get_app_state")
        XCTAssertTrue(journal.renderedText.contains("https://example.test/release"))
        XCTAssertTrue(journal.renderedText.contains("Release date: 2026-09-17; publication date: 2026-09-18"))
        XCTAssertTrue(journal.renderedText.contains("verification marker: exact-tail-fact"))
        XCTAssertTrue(journal.renderedText.contains("Middle text omitted; unavailable"))
        XCTAssertTrue(journal.renderedText.contains("observation was truncated"))
        XCTAssertLessThanOrEqual(journal.renderedText.utf8.count, ComputerAppEvidenceJournal.maximumBytes)
    }
}

final class ComputerAppPromptBudgetTests: XCTestCase {
    func testNativeGGUFOverflowCountsIncludeTheClampedOutputReserve() {
        XCTAssertEqual(ComputerAppPromptBudgetPolicy.promptTokens(
            from: GGUFRuntimeError.promptTooLong(tokens: 8_285, context: 8_192), maximumOutputTokens: 1_536), 6_749)
        XCTAssertEqual(ComputerAppPromptBudgetPolicy.promptTokens(
            from: GGUFRuntimeError.promptTooLong(tokens: 12_000, context: 8_192), maximumOutputTokens: 0), 7_904)
        XCTAssertEqual(ComputerAppPromptBudgetPolicy.promptTokens(
            from: GGUFRuntimeError.promptTooLong(tokens: 40_000, context: 8_192), maximumOutputTokens: 90_000), 7_232)
        XCTAssertEqual(ComputerAppPromptBudgetPolicy.promptTokens(
            from: GGUFRuntimeError.promptTooLong(tokens: Int.max, context: 8_192), maximumOutputTokens: 1_536), Int.max)
        XCTAssertNil(ComputerAppPromptBudgetPolicy.promptTokens(
            from: GGUFRuntimeError.decodeFailed(-1), maximumOutputTokens: 1_536))
    }

    @MainActor
    func testExactPreflightShrinksOnlyHistoricalEvidenceUntilItFits() async throws {
        var journal = ComputerAppEvidenceJournal()
        for index in 0..<3 {
            journal.record(.init(text: "Initial-source-\(index)\n" + String(repeating: "Evidence ", count: 430)
                + "\nhttps://example.test/\(index)", images: [], isError: false), after: "get_app_state")
        }
        let before = journal.renderedText
        let current = ComputerAppResponse(text: "17 button Continue\n18 text Current release 2026-09-19",
            images: [.init(pngData: Data([1, 2, 3]), width: 1, height: 1)], isError: false)
        var measures = 0
        let result = try await ComputerAppPromptBudgetPolicy.fit(
            startingHistoryBytes: 16_384, initialTokens: 6_749, promptLimit: 5_632,
            render: { ComputerAppObservationPrompt.ggufMessage(for: current, evidence: journal, maximumHistoryBytes: $0) },
            measure: { message in
                measures += 1
                XCTAssertTrue(message.content.hasSuffix(current.text))
                XCTAssertEqual(message.mediaData, [Data([1, 2, 3])])
                return 4_400 + message.content.utf8.count / 4
            })
        XCTAssertLessThan(try XCTUnwrap(result.tokens), 5_632)
        XCTAssertGreaterThan(measures, 0)
        XCTAssertLessThanOrEqual(measures, 3)
        XCTAssertLessThan(result.historyBytes, 16_384)
        XCTAssertTrue(result.projection.content.contains("Initial-source-0"))
        XCTAssertEqual(journal.renderedText, before)
    }

    @MainActor
    func testExactCountThatAlreadyFitsDoesNotShrinkEvidenceBasedOnBytes() async throws {
        let result = try await ComputerAppPromptBudgetPolicy.fit(
            startingHistoryBytes: 16_384, initialTokens: 300, promptLimit: 5_632,
            render: { String(repeating: "a", count: $0) },
            measure: { _ in XCTFail("The exact initial count already fits"); return 300 })
        XCTAssertEqual(result.historyBytes, 16_384)
        XCTAssertEqual(result.projection.utf8.count, 16_384)
    }

    @MainActor
    func testCurrentObservationTooLargeStopsAtFiniteMinimumWithoutTruncatingIt() async throws {
        let current = "88 text " + String(repeating: "Current source evidence ", count: 1_000)
        var measures = 0
        let result = try await ComputerAppPromptBudgetPolicy.fit(
            startingHistoryBytes: 16_384, initialTokens: 9_000, promptLimit: 5_632,
            render: { _ in current }, measure: { text in
                measures += 1
                XCTAssertEqual(text, current)
                return 9_000
            })
        XCTAssertEqual(measures, 3)
        XCTAssertEqual(result.historyBytes, 2_048)
        XCTAssertEqual(result.tokens, 9_000, "Caller must retain the context failure for bounded partial reporting")
        XCTAssertEqual(result.projection, current)
    }
}

final class ComputerAppProgressTests: XCTestCase {
    private func state(_ text: String, image: UInt8? = nil) -> ComputerAppResponse {
        .init(text: text, images: image.map { [.init(pngData: Data([$0]), width: 1, height: 1)] } ?? [], isError: false)
    }

    private func record(_ monitor: ComputerAppProgressMonitor, _ text: String,
                        name: String = "get_app_state", arguments: [String: JSONValue] = [:]) async -> ComputerAppProgressMonitor.Observation {
        let call = AgentRuntime.ToolCall(name: name, arguments: arguments)
        let refused = await monitor.shouldRefuse(call)
        XCTAssertFalse(refused)
        return await monitor.record(state(text), for: call)
    }

    func testRepeatedObservationsWarnThenRefuseWithoutCreditingProgress() async {
        let monitor = ComputerAppProgressMonitor()
        let initial = await record(monitor, "Page A")
        let second = await record(monitor, "Page A")
        let third = await record(monitor, "Page A")
        XCTAssertTrue(initial.madeProgress)
        XCTAssertFalse(second.madeProgress)
        XCTAssertFalse(third.madeProgress)
        XCTAssertEqual(third.guidance, ComputerAppProgressMonitor.warningMessage)
        let call = AgentRuntime.ToolCall(name: "get_app_state")
        let refused = await monitor.shouldRefuse(call)
        let reason = await monitor.refusedToolName(for: call.id)
        let credited = await monitor.madeProgress(for: call.id)
        XCTAssertTrue(refused)
        XCTAssertEqual(reason, "get_app_state")
        XCTAssertFalse(credited)
    }

    func testSameCallOnNewStatesIsAllowedAndAlternatingCyclesAreBounded() async {
        let changing = ComputerAppProgressMonitor()
        for page in 0..<12 {
            let observation = await record(changing, "Page \(page)", name: "scroll")
            XCTAssertTrue(observation.madeProgress)
        }
        let cycle = ComputerAppProgressMonitor()
        _ = await record(cycle, "A")
        _ = await record(cycle, "B", name: "click")
        _ = await record(cycle, "A", name: "press_key")
        let revisit = await record(cycle, "B", name: "click")
        XCTAssertFalse(revisit.madeProgress)
        _ = await record(cycle, "A", name: "press_key")
        let refused = await cycle.shouldRefuse(.init(name: "click"))
        let alternative = await cycle.shouldRefuse(.init(name: "scroll"))
        XCTAssertTrue(refused)
        XCTAssertFalse(alternative)
    }

    func testArgumentsAreCanonicalAndCallIdentifiersDoNotBypassTheGuard() async {
        let monitor = ComputerAppProgressMonitor()
        _ = await record(monitor, "A")
        _ = await record(monitor, "A", name: "click", arguments: ["element_index": .int(7), "click_count": .int(1)])
        _ = await record(monitor, "A", name: "click", arguments: ["click_count": .int(1), "element_index": .int(7)])
        let refused = await monitor.shouldRefuse(.init(name: "click", arguments: ["element_index": .int(7), "click_count": .int(1)]))
        let differentTarget = await monitor.shouldRefuse(.init(name: "click", arguments: ["element_index": .int(8), "click_count": .int(1)]))
        XCTAssertTrue(refused)
        XCTAssertFalse(differentTarget)
    }

    func testReturningToSearchPageForNewQueriesDoesNotAccumulateAnOldFocusLoop() async {
        let monitor = ComputerAppProgressMonitor()
        let searchPage = "App=com.apple.Safari (pid 123)\nWindow: Search, App: Safari.\n0 web area Search results"
        let focusedAddress = searchPage + "\n1 text field (focused) Address\nSelected text: [https://search.example/]"
        _ = await record(monitor, searchPage)
        for query in 1...4 {
            _ = await record(monitor, focusedAddress, name: "press_key", arguments: ["key": .string("Cmd+L")])
            _ = await record(monitor, focusedAddress + "\nQuery: model release \(query)",
                name: "set_value", arguments: ["element_index": .int(1), "value": .string("model release \(query)")])
            let source = await record(monitor, "App=com.apple.Safari (pid 123)\nWindow: Source \(query), App: Safari.\n0 web area Verified release \(query)",
                name: "press_key", arguments: ["key": .string("Return")])
            XCTAssertTrue(source.madeProgress)
            _ = await record(monitor, searchPage, name: "press_key", arguments: ["key": .string("Cmd+[")])
        }
        let finalVerification = await monitor.shouldRefuse(.init(name: "get_app_state"))
        XCTAssertFalse(finalVerification, "Productive navigation must retain its final verification read")
    }

    func testChangingTargetsCannotKeepAnUnchangedPageLoopAlive() async {
        let monitor = ComputerAppProgressMonitor()
        _ = await record(monitor, "Unchanged page")
        for index in 0..<ComputerAppProgressMonitor.maximumCallsWithoutNewState {
            let observation = await record(monitor, "Unchanged page", name: "click",
                arguments: ["element_index": .int(index)])
            XCTAssertFalse(observation.madeProgress)
        }
        let refused = await monitor.shouldRefuse(.init(name: "scroll", arguments: ["amount": .int(300)]))
        XCTAssertTrue(refused)
    }

    func testVisualCanvasChangesAndFailedResultsAreNotMisclassified() async {
        let monitor = ComputerAppProgressMonitor()
        for pixel: UInt8 in [1, 2, 3] {
            let call = AgentRuntime.ToolCall(name: "get_app_state")
            let refused = await monitor.shouldRefuse(call)
            XCTAssertFalse(refused)
            let observed = await monitor.record(state("Canvas", image: pixel), for: call)
            XCTAssertTrue(observed.madeProgress)
        }
        let failedCall = AgentRuntime.ToolCall(name: "get_app_state")
        _ = await monitor.shouldRefuse(failedCall)
        let failed = await monitor.record(.init(text: "Error", images: [], isError: true), for: failedCall)
        let credited = await monitor.madeProgress(for: failedCall.id)
        XCTAssertFalse(failed.madeProgress)
        XCTAssertFalse(credited)
    }

    @MainActor
    func testProviderAllowsRepeatedObservationsWithoutProgressInstructions() async throws {
        let worker = ComputerAppTestWorker()
        let backend = try ComputerAppBackend(allowedBundleIdentifier: "com.example.ProgressFixture",
            worker: worker, permissionState: { .init(screenCapture: true, accessibility: true) })
        let provider = try ComputerAppToolProvider(backend: backend, applicationName: "Fixture",
            onEvent: { _, _, _, _ in }, onObservation: { _ in })
        let context = AgentRuntime.ToolExecutionContext(taskID: UUID())
        for _ in 0..<3 {
            let result = try await provider.execute(.init(name: "get_app_state"), context: context)
            XCTAssertNil(result.error)
        }
        let call = AgentRuntime.ToolCall(name: "get_app_state")
        let result = try await provider.execute(call, context: context)
        let entries = await worker.nativeEntries
        XCTAssertNil(result.error)
        XCTAssertEqual(entries, 4)
        await backend.stopAndWait()
    }
}

private actor ComputerAppBarrier {
    private var open = false
    private var waiters: [CheckedContinuation<Void, Never>] = []
    func wait() async {
        if open { return }
        await withCheckedContinuation { waiters.append($0) }
    }
    func release() {
        open = true
        let waiting = waiters
        waiters = []
        waiting.forEach { $0.resume() }
    }
}

private final class ComputerAppTestPermissions: @unchecked Sendable {
    private let lock = NSLock()
    private var granted = true
    func setGranted(_ value: Bool) { lock.withLock { granted = value } }
    func state() -> ComputerPermissionState {
        lock.withLock { ComputerPermissionState(screenCapture: granted, accessibility: granted) }
    }
}

private actor ComputerAppTestWorker: ComputerAppNativeServing {
    enum Failure: Error { case failed, native(OpenComputerUseKit.ComputerUseError) }
    enum Pause: Equatable { case beforeEntry, afterEntry }
    private var responses: [Result<ComputerAppResponse, Failure>]
    private let blockedTool: String?
    private let pause: Pause
    let entered = ComputerAppBarrier()
    let release = ComputerAppBarrier()
    private(set) var requests: [ComputerAppRequest] = []
    private(set) var nativeEntries = 0
    private(set) var shutdowns = 0

    init(responses: [Result<ComputerAppResponse, Failure>] = [], blockedTool: String? = nil,
         pause: Pause = .afterEntry) {
        self.responses = responses
        self.blockedTool = blockedTool
        self.pause = pause
    }
    func execute(_ request: ComputerAppRequest, gate: ComputerAppCallGate) async throws -> ComputerAppResponse {
        requests.append(request)
        if request.name == blockedTool, pause == .beforeEntry {
            await entered.release()
            await release.wait()
        }
        try gate.enterNative()
        nativeEntries += 1
        if request.name == blockedTool, pause == .afterEntry {
            await entered.release()
            await release.wait()
        }
        if !responses.isEmpty {
            switch responses.removeFirst() {
            case .success(let response): return response
            case .failure(.failed): throw Failure.failed
            case .failure(.native(let error)): throw error
            }
        }
        return ComputerAppResponse(text: "Application state", images: [], isError: false)
    }
    func shutdown() { shutdowns += 1 }
}

final class ComputerAppBackendTests: XCTestCase {
    @MainActor
    func testOwnerCanDistinguishBindingAndArgumentRefusalsWithoutLeakingArguments() async throws {
        let worker = ComputerAppTestWorker()
        let backend = try ComputerAppBackend(allowedBundleIdentifier: "com.example.Fixture", worker: worker,
            permissionState: { .init(screenCapture: true, accessibility: true) })
        var diagnostics: [String?] = []
        var cards: [String] = []
        let provider = try ComputerAppToolProvider(backend: backend, applicationName: "Fixture",
            onEvent: { _, _, result, _ in
                diagnostics.append(ComputerAppOwnerDiagnosticScope.current?.storageToken)
                cards.append(result)
            }, onObservation: { _ in })
        let requests: [[String: JSONValue]] = [
            ["app": .string("PRIVATE_UNAPPROVED_APP")],
            ["PRIVATE_ARGUMENT": .string("PRIVATE_VALUE")],
        ]
        let argumentRefusal = try XCTUnwrap(ComputerAppArgumentRefusal.message(tool: "get_app_state", reason: .unexpected))
        let expected = [ComputerAppDiagnostic.invalidRequest.message, argumentRefusal]
        for (arguments, message) in zip(requests, expected) {
            let outcome = try await provider.execute(.init(name: "get_app_state", arguments: arguments),
                context: .init(taskID: UUID()))
            XCTAssertEqual(outcome.payload, message)
        }
        XCTAssertEqual(argumentRefusal, "get_app_state was refused; nothing was done. It has an argument this tool does not accept. Accepted: no arguments.")
        XCTAssertEqual(diagnostics, ["applicationBinding.invalidRequest", "argumentValidation.invalidRequest other=1"])
        XCTAssertEqual(cards, expected)
        XCTAssertFalse((diagnostics.compactMap { $0 } + cards).joined().contains("PRIVATE"))
        await backend.stopAndWait()
    }

    @MainActor
    func testScrollArgumentRefusalNamesToolReasonAndAcceptedArgumentsAndRecordsTheirShape() async throws {
        let worker = ComputerAppTestWorker()
        let backend = try ComputerAppBackend(allowedBundleIdentifier: "com.example.Fixture", worker: worker,
            permissionState: { .init(screenCapture: true, accessibility: true) })
        var diagnostics: [String?] = []
        let provider = try ComputerAppToolProvider(backend: backend, applicationName: "Fixture",
            onEvent: { _, _, _, _ in diagnostics.append(ComputerAppOwnerDiagnosticScope.current?.storageToken) },
            onObservation: { _ in })
        let refused: [([String: JSONValue], ComputerAppArgumentRefusal.Reason, String)] = [
            (["element_index": .int(1_000_000_123), "direction": .string("down"), "pages": .double(0.5)], .pages,
             "direction=down element_index=1000000123 pages=0.5"),
            (["element_index": .int(1_000_000_123), "direction": .string("down"), "pages": .int(-1)], .pages,
             "direction=down element_index=1000000123 pages=-1"),
            (["element_index": .int(1_000_000_123), "direction": .string("sideways")], .direction,
             "direction=sideways element_index=1000000123"),
            (["element_index": .int(1_000_000_123), "direction": .string("down"), "amount": .int(300)], .unexpected,
             "direction=down element_index=1000000123 other=1"),
        ]
        for (arguments, reason, shape) in refused {
            let outcome = try await provider.execute(.init(name: "scroll", arguments: arguments), context: .init(taskID: UUID()))
            XCTAssertEqual(outcome.payload, ComputerAppArgumentRefusal.message(tool: "scroll", reason: reason))
            XCTAssertEqual(diagnostics.last, "argumentValidation.invalidRequest " + shape)
            let token = try XCTUnwrap(diagnostics.last ?? nil)
            XCTAssertEqual(ComputerAppOwnerDiagnostic(storageToken: token)?.arguments, shape)
        }
        XCTAssertEqual(ComputerAppArgumentRefusal.message(tool: "scroll", reason: .pages),
            "scroll was refused; nothing was done. pages must be 1: one page is scrolled per call. Accepted: element_index (integer from the latest application state), direction (up, down, left or right), pages (1, the default).")
        // Typed text and long words are measured, never kept.
        let secret = "PRIVATE_TYPED_TEXT"
        _ = try await provider.execute(.init(name: "type_text", arguments: [
            "text": .string(secret), "mode": .string("PRIVATEMODEWORDTOOLONG")]), context: .init(taskID: UUID()))
        XCTAssertEqual(diagnostics.last, "argumentValidation.invalidRequest mode=string(22) text=string(18)")
        let requests = await worker.requests
        XCTAssertTrue(requests.isEmpty, "Argument refusals never reach the native worker")
        await backend.stopAndWait()
    }

    func testArgumentRefusalTextsAreAFiniteSetTheJournalKeeps() throws {
        for tool in ComputerAppArgumentRefusal.accepted.keys {
            let names = ComputerAppArgumentRefusal.accepted[tool]?.map(\.name) ?? []
            for reason in ComputerAppArgumentRefusal.Reason.fixed + names.flatMap({ [ComputerAppArgumentRefusal.Reason.missing($0), .value($0)] }) {
                let message = try XCTUnwrap(ComputerAppArgumentRefusal.message(tool: tool, reason: reason))
                XCTAssertTrue(ComputerAppArgumentRefusal.recognizes(message, tool: tool))
                XCTAssertFalse(ComputerAppArgumentRefusal.recognizes(message + " PRIVATE", tool: tool))
                XCTAssertLessThan(message.utf8.count, 1_024)
                let result = AgentRuntime.ToolResult(callID: UUID(), toolName: tool, content: message,
                    error: .providerFailure(message), startedAt: .now, finishedAt: .now, attempt: 1,
                    wasTruncated: false, outcomeKind: .failed, providerWasInvoked: true)
                XCTAssertEqual(AgentRuntime.ComputerAppJournal.result(result).content, message)
            }
        }
        XCTAssertFalse(ComputerAppArgumentRefusal.recognizes(
            try XCTUnwrap(ComputerAppArgumentRefusal.message(tool: "click", reason: .pages)), tool: "scroll"))
        // A forged refusal carrying other text is replaced by the fixed failure.
        let forged = "scroll was refused; nothing was done. PRIVATE_PAGE_TEXT Accepted: no arguments."
        let journaled = AgentRuntime.ComputerAppJournal.result(.init(callID: UUID(), toolName: "scroll", content: forged,
            error: .providerFailure(forged), startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
            outcomeKind: .failed, providerWasInvoked: true))
        XCTAssertEqual(journaled.content, AgentRuntime.ComputerAppJournal.failed)
        // The runtime's own schema refusals name the tool and keep only accepted names.
        let runtime: [(AgentRuntime.ToolError, ComputerAppArgumentRefusal.Reason)] = [
            (.missingArguments(["direction"]), .missing("direction")),
            (.missingArguments(["PRIVATE"]), .schema),
            (.invalidArguments("Unknown argument(s): PRIVATE_NAME"), .unexpected),
            (.invalidArguments("Argument pages must be number, received string \"PRIVATE\""), .value("pages")),
            (.invalidArguments("PRIVATE"), .schema),
        ]
        for (error, reason) in runtime {
            let expected = ComputerAppArgumentRefusal.message(tool: "scroll", reason: reason)
            XCTAssertEqual(AgentRuntime.ComputerAppJournal.argumentRefusal(error, tool: "scroll"), expected)
            let result = AgentRuntime.ComputerAppJournal.result(.init(callID: UUID(), toolName: "scroll",
                content: "PRIVATE", error: error, startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
                outcomeKind: .failed, providerWasInvoked: false))
            XCTAssertEqual(result.content, expected)
            XCTAssertFalse(result.content.contains("PRIVATE"))
        }
    }

    func testArgumentRefusalReasonsMatchTheAppsRefusalsAndSchemas() throws {
        XCTAssertEqual(ComputerAppArgumentRefusal.reason(for: "The scroll target is outside the allowed window.", tool: "scroll"), .scrollOutside)
        XCTAssertEqual(ComputerAppArgumentRefusal.reason(for: "Missing direction.", tool: "scroll"), .missing("direction"))
        XCTAssertEqual(ComputerAppArgumentRefusal.reason(for: "Unsupported mode.", tool: "type_text"), .value("mode"))
        XCTAssertEqual(ComputerAppArgumentRefusal.reason(for: "pages must be a bounded finite number.", tool: "scroll"), .value("pages"))
        XCTAssertEqual(ComputerAppArgumentRefusal.reason(for: "Unexpected argument PRIVATE.", tool: "scroll"), .unexpected)
        XCTAssertEqual(ComputerAppArgumentRefusal.reason(for: "Missing PRIVATE.", tool: "scroll"), .schema)
        XCTAssertEqual(ComputerAppArgumentRefusal.reason(for: "Coordinates must be inside the latest screenshot: 0 <= x < 4, 0 <= y < 3.", tool: "click"), .coordinatesOutside)
        // A refusal found while preparing the target ends the observation: say what to call next.
        let outside = try XCTUnwrap(ComputerAppArgumentRefusal.message(tool: "scroll", reason: .scrollOutside))
        XCTAssertTrue(outside.contains("not visible in the window") && outside.contains("Call get_app_state before the next action."), outside)
        XCTAssertFalse(try XCTUnwrap(ComputerAppArgumentRefusal.message(tool: "scroll", reason: .pages)).contains("get_app_state"))
        // Binding refusals keep the fixed diagnostic.
        XCTAssertNil(ComputerAppArgumentRefusal.message(for: .invalidRequest("This task has no permission for another application."), tool: "scroll"))
        XCTAssertNil(ComputerAppArgumentRefusal.message(for: .observationRequired, tool: "scroll"))
        for mode in [ComputerAppObservationMode.visual, .accessibleText] {
            for definition in try ComputerAppBackend.toolDefinitions(observationMode: mode, bundleIdentifier: "com.apple.Safari") {
                let schema = try XCTUnwrap(JSONSerialization.jsonObject(with: definition.inputSchemaJSON) as? [String: Any])
                let properties = Set((schema["properties"] as? [String: Any] ?? [:]).keys)
                let accepted = Set(try XCTUnwrap(ComputerAppArgumentRefusal.accepted[definition.name]).map(\.name))
                if mode == .visual { XCTAssertEqual(properties, accepted, definition.name) }
                else { XCTAssertTrue(properties.isSubset(of: accepted), definition.name) }
            }
        }
    }

    func testOwnerDiagnosticArgumentShapeRoundTripsAndRejectsOtherText() {
        let value = ComputerAppOwnerDiagnostic(stage: .argumentValidation, diagnostic: .invalidRequest,
                                               arguments: "direction=down element_index=1000000123 pages=3")
        XCTAssertEqual(ComputerAppOwnerDiagnostic(storageToken: value.storageToken), value)
        XCTAssertEqual(value.storageToken, "argumentValidation.invalidRequest direction=down element_index=1000000123 pages=3")
        for invalid in ["argumentValidation.invalidRequest ", "argumentValidation.invalidRequest a\"b",
                        "argumentValidation.invalidRequest a\nb", "argumentValidation.invalidRequest " + String(repeating: "a", count: 257)] {
            XCTAssertNil(ComputerAppOwnerDiagnostic(storageToken: invalid), invalid)
        }
        XCTAssertNil(ComputerAppOwnerDiagnostic(stage: .argumentValidation, diagnostic: .invalidRequest, arguments: "a\"b").arguments)
        XCTAssertNil(ComputerAppOwnerDiagnostic(stage: .nativeExecution, diagnostic: .nativeFailure)
            .recordingArguments(["pages": 3]).arguments, "Only argument refusals record arguments")
    }

    private let app = "com.example.ComputerFixture"

    func testProductionConstructorAcceptsDynamicASCIIAppIdentifiersWithoutNativeExecution() async throws {
        let chromeBytes: [UInt8] = [99, 111, 109, 46, 103, 111, 111, 103, 108, 101, 46, 67, 104, 114, 111, 109, 101]
        let bridgedChrome = try XCTUnwrap(NSString(data: Data(chromeBytes), encoding: String.Encoding.utf8.rawValue)) as String
        let decodedChrome = String(decoding: chromeBytes, as: UTF8.self)
        let hyphenated = ["org", "example", "my-app-2"].joined(separator: ".")
        let maximumLength = "a." + String(repeating: "b", count: 253)
        XCTAssertEqual(bridgedChrome, "com.google.Chrome")
        XCTAssertEqual(decodedChrome, bridgedChrome)
        XCTAssertEqual(maximumLength.utf8.count, 255)

        for identifier in [bridgedChrome, decodedChrome, hyphenated, maximumLength] {
            for mode in [ComputerAppObservationMode.accessibleText, .visual] {
                // Exercise the production initializer, not the fake-worker
                // overload. Construction and shutdown perform no app action.
                let candidate = try ComputerAppBackend(allowedBundleIdentifier: identifier, observationMode: mode)
                let boundIdentifier = await candidate.allowedBundleIdentifier
                XCTAssertEqual(boundIdentifier, identifier)
                XCTAssertEqual(candidate.observationMode, mode)
                await candidate.stopAndWait()
                let stopped = await candidate.isStopped
                XCTAssertTrue(stopped)
            }
        }
    }

    func testProductionConstructorRejectsMalformedAppIdentifiersBeforeNativeExecution() async {
        let malformed = [
            "", "Chrome", ".", ".com.google.Chrome", "com.google.Chrome.", "com..Chrome",
            "com.google Chrome", "com.google/Chrome", "com.google_Chrome",
            "com.google.\0Chrome", "com.google.\nChrome", "com.google.\tChrome",
            "com.googlé.Chrome", "com.google.Chrоme", "com．google.Chrome",
            "a." + String(repeating: "b", count: 254),
        ]
        for identifier in malformed {
            do {
                let candidate = try ComputerAppBackend(allowedBundleIdentifier: identifier)
                await candidate.stopAndWait()
                XCTFail("Malformed application identifier was admitted: \(String(reflecting: identifier))")
            } catch {
                XCTAssertEqual(error as? ComputerAppBackendError,
                               .invalidRequest("Choose an application with a valid bundle identifier."),
                               String(reflecting: identifier))
            }
        }
    }

    private func request(_ name: String = "get_app_state", _ fields: [String: Any] = [:]) throws -> ComputerAppRequest {
        ComputerAppRequest(name: name, argumentsJSON: try JSONSerialization.data(withJSONObject: fields))
    }

    private func backend(_ worker: ComputerAppTestWorker,
                         permissions: ComputerAppTestPermissions = .init()) throws -> ComputerAppBackend {
        try ComputerAppBackend(allowedBundleIdentifier: app, worker: worker,
            permissionState: { permissions.state() })
    }

    private func screenshot(width: Int = 4, height: Int = 3) throws -> ComputerAppResponse {
        let context = try XCTUnwrap(CGContext(data: nil, width: width, height: height,
            bitsPerComponent: 8, bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue))
        let image = try XCTUnwrap(context.makeImage())
        let bytes = NSMutableData()
        let destination = try XCTUnwrap(CGImageDestinationCreateWithData(bytes, "public.png" as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return ComputerAppResponse(text: "Current application", images: [
            ComputerAppImage(pngData: bytes as Data, width: width, height: height)
        ], isError: false)
    }

    private func expect(_ error: ComputerAppBackendError, operation: () async throws -> Void,
                        file: StaticString = #filePath, line: UInt = #line) async {
        do {
            try await operation()
            XCTFail("Expected \(error)", file: file, line: line)
        } catch let actual as ComputerAppBackendError {
            XCTAssertEqual(actual, error, file: file, line: line)
        } catch {
            XCTFail("Unexpected error: \(error)", file: file, line: line)
        }
    }

    func testPinnedDefinitionsRemoveModelApplicationArgument() throws {
        let definitions = try ComputerAppBackend.toolDefinitions()
        XCTAssertEqual(Set(definitions.map(\.name)), ComputerAppBackend.toolNames)
        XCTAssertEqual(definitions.count, 8)
        XCTAssertEqual(ComputerAppBackend.backendRevision, "f238d1bc85b53bd785d2618d4fbb5d2402207c7a")
        for definition in definitions {
            let schema = try XCTUnwrap(JSONSerialization.jsonObject(with: definition.inputSchemaJSON) as? [String: Any])
            XCTAssertNil((schema["properties"] as? [String: Any])?["app"])
            XCTAssertFalse((schema["required"] as? [String] ?? []).contains("app"))
            XCTAssertEqual(definition.isMutation, definition.name != "get_app_state")
        }
    }

    func testFrozenApplicationIsInjectedAndSpoofNeverReachesWorker() async throws {
        let worker = ComputerAppTestWorker()
        let backend = try backend(worker)
        _ = try await backend.execute(request())
        let calls = await worker.requests
        let fields = try XCTUnwrap(JSONSerialization.jsonObject(with: XCTUnwrap(calls.first).argumentsJSON) as? [String: Any])
        XCTAssertEqual(fields["app"] as? String, app)
        await expect(.invalidRequest("This task has no permission for another application.")) {
            _ = try await backend.execute(self.request("get_app_state", ["app": "com.apple.finder"]))
        }
        let count = await worker.requests.count
        XCTAssertEqual(count, 1)
        await backend.stopAndWait()
    }

    func testFirstActionNeedsLivePermissionsWithoutForcedObservation() async throws {
        let worker = ComputerAppTestWorker()
        let permissions = ComputerAppTestPermissions()
        let backend = try backend(worker, permissions: permissions)
        _ = try await backend.execute(request("set_value", ["element_index": "2", "value": "hello"]))
        permissions.setGranted(false)
        await expect(.permissionRequired) { _ = try await backend.execute(self.request()) }
        let count = await worker.requests.count
        XCTAssertEqual(count, 1)
        permissions.setGranted(true)
        _ = try await backend.execute(request())
        _ = try await backend.execute(request("set_value", ["element_index": "2", "value": "hello"]))
        await backend.stopAndWait()
    }

    func testAccessibleTextModeOmitsImagesAndRejectsCoordinateActionsBeforeNativeEntry() async throws {
        let worker = ComputerAppTestWorker(responses: [.success(try screenshot())])
        let backend = try ComputerAppBackend(allowedBundleIdentifier: app, worker: worker,
            observationMode: .accessibleText,
            permissionState: { .init(screenCapture: true, accessibility: true) })
        let observed = try await backend.execute(request())
        XCTAssertTrue(observed.images.isEmpty)
        do {
            _ = try await backend.execute(request("click", ["x": 1, "y": 1]))
            XCTFail("Coordinates require a visual observation")
        } catch let failure as ComputerAppBackendError {
            XCTAssertFalse(failure.mutationOutcomeUnknown)
            XCTAssertEqual(failure.safeDiagnostic, .visualObservationRequired)
        }
        _ = try await backend.execute(request())
        do {
            _ = try await backend.execute(request("drag", ["from_x": 0, "from_y": 0, "to_x": 1, "to_y": 1]))
            XCTFail("Dragging requires visual access")
        } catch let failure as ComputerAppBackendError {
            XCTAssertFalse(failure.mutationOutcomeUnknown)
            XCTAssertEqual(failure.safeDiagnostic, .visualObservationRequired)
        }
        _ = try await backend.execute(request())
        _ = try await backend.execute(request("click", ["element_index": "1"]))
        let calls = await worker.requests
        XCTAssertEqual(calls.map(\.name), ["get_app_state", "get_app_state", "get_app_state", "click"])
        XCTAssertTrue(calls.allSatisfy { $0.observationMode == .accessibleText })
        let definitions = try ComputerAppBackend.toolDefinitions(observationMode: .accessibleText)
        XCTAssertFalse(definitions.contains { $0.name == "drag" })
        let click = try XCTUnwrap(definitions.first { $0.name == "click" })
        let schema = try XCTUnwrap(JSONSerialization.jsonObject(with: click.inputSchemaJSON) as? [String: Any])
        XCTAssertTrue((schema["required"] as? [String] ?? []).contains("element_index"))
        XCTAssertNil((schema["properties"] as? [String: Any])?["x"])
        XCTAssertNil((schema["properties"] as? [String: Any])?["y"])
        await backend.stopAndWait()
    }

    func testSafeDiagnosticsNeverExposeNativePayloadOrModelArguments() throws {
        let secret = "PRIVATE_SAFARI_TITLE_AND_TYPED_INPUT"
        let failures: [ComputerAppBackendError] = [
            .invalidRequest("Unexpected argument \(secret)."),
            .invalidOutput(secret), .nativeFailure(secret), .unknownMutationOutcome(secret),
        ]
        for failure in failures {
            XCTAssertFalse(failure.safeDiagnosticMessage.contains(secret))
            XCTAssertFalse(failure.localizedDescription.contains(secret))
            XCTAssertFalse(failure.ownerDiagnostic.storageToken.contains(secret))
            XCTAssertTrue(ComputerAppDiagnostic.recognizesSafeMessage(failure.safeDiagnosticMessage))
        }
        XCTAssertEqual(ComputerAppBackendError.nativeFailure(secret).safeDiagnostic, .nativeFailure)
        XCTAssertTrue(ComputerAppBackendError.unknownMutationOutcome(secret).mutationOutcomeUnknown)
        XCTAssertFalse(ComputerAppDiagnostic.recognizesSafeMessage(secret))
        for diagnostic in ComputerAppDiagnostic.allCases {
            XCTAssertTrue(ComputerAppDiagnostic.recognizesSafeMessage(diagnostic.message))
            XCTAssertTrue(ComputerAppDiagnostic.recognizesSafeMessage(diagnostic.unknownMessage))
            XCTAssertFalse(ComputerAppDiagnostic.recognizesSafeMessage(diagnostic.message + secret))
            XCTAssertFalse(ComputerAppDiagnostic.recognizesSafeMessage(secret + diagnostic.unknownMessage))
            XCTAssertLessThan(diagnostic.unknownMessage.utf8.count, 1_024)
            let data = try JSONEncoder().encode(diagnostic)
            XCTAssertEqual(try JSONDecoder().decode(ComputerAppDiagnostic.self, from: data), diagnostic)
        }
    }

    func testOwnerDiagnosticStorageAcceptsOnlyKnownBoundedCodes() {
        for stage in ComputerAppOwnerDiagnostic.Stage.allCases {
            for reason in ComputerAppDiagnostic.allCases {
                let value = ComputerAppOwnerDiagnostic(stage: stage, diagnostic: reason)
                XCTAssertEqual(ComputerAppOwnerDiagnostic(storageToken: value.storageToken), value)
            }
        }
        for invalid in [nil, "", "PRIVATE", "argumentValidation.PRIVATE", "PRIVATE.invalidRequest",
                        "argumentValidation.invalidRequest.EXTRA", String(repeating: "x", count: 129)] {
            XCTAssertNil(ComputerAppOwnerDiagnostic(storageToken: invalid))
        }
        let manifest = ComputerAppOwnerDiagnostic.preparation(
            AgentRuntime.ToolCapabilityManifestError.capabilityMismatch(["PRIVATE_SCHEMA"]), stage: .capabilityPreparation)
        XCTAssertEqual(manifest.storageToken, "capabilityPreparation.invalidRequest")
    }

    func testNativeDiagnosticsUseTypedCategoriesAndExactFixedSentencesOnly() {
        let secret = "PRIVATE_SAFARI_ERROR_PAYLOAD"
        let focus = "type_text requires a focused editable text element. Click a text entry area first, or use set_value on a settable text element."
        let cases: [(OpenComputerUseKit.ComputerUseError, ComputerAppDiagnostic)] = [
            (.stateUnavailable(focus), .textFocusUnavailable),
            (.stateUnavailable(focus + secret), .nativeStateUnavailable),
            (.stateUnavailable(secret), .nativeStateUnavailable),
            (.appNotFound(secret), .appUnavailable),
            (.permissionDenied(secret), .nativePermissionDenied),
            (.invalidArguments(secret), .nativeInvalidArguments),
            (.unsupportedTool(secret), .nativeUnsupportedTool),
            (.message("Failed to create keyboard event."), .nativeEventCreationFailed),
            (.message("Failed to create keyboard event." + secret), .nativeFailure),
            (.message(secret), .nativeFailure),
        ]
        for (native, expected) in cases {
            let diagnostic = ComputerAppDiagnostic.nativeError(native)
            XCTAssertEqual(diagnostic, expected)
            XCTAssertFalse(diagnostic.message.contains(secret))
            XCTAssertFalse(diagnostic.unknownMessage.contains(secret))
        }
    }

    func testReadSideAccessDiagnosticsHaveTypedRecoveryButUnknownMutationsDoNot() {
        let unavailable = ComputerAppDiagnostic.nativeError(
            OpenComputerUseKit.ComputerUseError.appNotFound("private native detail")
        )
        let permissionDenied = ComputerAppDiagnostic.nativeError(
            OpenComputerUseKit.ComputerUseError.permissionDenied("private native detail")
        )
        XCTAssertEqual(
            ComputerAppBackendError.nativeFailure(
                unavailable.rawValue
            ).recoveryReason,
            .applicationAccessChanged
        )
        XCTAssertEqual(
            ComputerAppBackendError.nativeFailure(
                permissionDenied.rawValue
            ).recoveryReason,
            .applicationPermissionRequired
        )
        XCTAssertEqual(
            ComputerAppBackendError.permissionRequired.recoveryReason,
            .applicationPermissionRequired
        )
        XCTAssertNil(
            ComputerAppBackendError.unknownMutationOutcome(
                ComputerAppDiagnostic.appUnavailable.rawValue
            ).recoveryReason,
            "A mutation that entered native code must retain unknown-outcome handling"
        )
    }

    func testFocusFailureAfterNativeEntryRemainsUnknownAndCannotRetry() async throws {
        let focus = "type_text requires a focused editable text element. Click a text entry area first, or use set_value on a settable text element."
        let worker = ComputerAppTestWorker(responses: [
            .success(ComputerAppResponse(text: "observed", images: [], isError: false)),
            .failure(.native(.stateUnavailable(focus))),
        ])
        let backend = try backend(worker)
        _ = try await backend.execute(request())
        do {
            _ = try await backend.execute(request("type_text", ["text": "PRIVATE_TYPED_INPUT"]))
            XCTFail("Expected an unknown outcome after native entry")
        } catch let error as ComputerAppBackendError {
            XCTAssertTrue(error.mutationOutcomeUnknown)
            XCTAssertEqual(error.safeDiagnostic, .textFocusUnavailable)
            XCTAssertEqual(error.safeDiagnosticMessage, ComputerAppDiagnostic.textFocusUnavailable.unknownMessage)
            XCTAssertFalse(error.safeDiagnosticMessage.contains("PRIVATE_TYPED_INPUT"))
        }
        await expect(.stopped) { _ = try await backend.execute(self.request()) }
        let count = await worker.requests.count
        let shutdowns = await worker.shutdowns
        XCTAssertEqual(count, 2)
        XCTAssertEqual(shutdowns, 1)
    }

    func testNativeReadErrorReturnsSafeDiagnosisWithoutForcedReadRetry() async throws {
        let secret = "PRIVATE_SAFARI_WINDOW_TITLE"
        let worker = ComputerAppTestWorker(responses: [.failure(.native(.appNotFound(secret)))])
        let backend = try backend(worker)
        do { _ = try await backend.execute(request()); XCTFail("Expected native read failure") }
        catch let error as ComputerAppBackendError {
            XCTAssertFalse(error.mutationOutcomeUnknown)
            XCTAssertEqual(error.safeDiagnostic, .appUnavailable)
            XCTAssertFalse(error.safeDiagnosticMessage.contains(secret))
        }
        _ = try await backend.execute(request("click", ["element_index": "1"]))
        let afterRetry = await worker.requests.count
        XCTAssertEqual(afterRetry, 2)
        _ = try await backend.execute(request())
        _ = try await backend.execute(request("click", ["element_index": "1"]))
        await backend.stopAndWait()
    }

    func testAllDoubleClicksAreRejectedBeforeWorkerDispatch() async throws {
        let worker = ComputerAppTestWorker()
        let backend = try backend(worker)
        let clicks: [[String: Any]] = [
            ["element_index": "2", "click_count": 2],
            ["x": 0, "y": 0, "click_count": 2],
            ["element_index": "2", "x": 0, "y": 0, "click_count": 3],
        ]
        for fields in clicks {
            _ = try await backend.execute(request())
            await expect(.invalidRequest("click_count must be 1; repeated AX activation is not a mouse double-click.")) {
                _ = try await backend.execute(self.request("click", fields))
            }
        }
        let calls = await worker.requests
        XCTAssertEqual(calls.map(\.name), Array(repeating: "get_app_state", count: clicks.count))
        let clickDefinition = try XCTUnwrap(ComputerAppBackend.toolDefinitions().first { $0.name == "click" })
        let schema = try XCTUnwrap(JSONSerialization.jsonObject(with: clickDefinition.inputSchemaJSON) as? [String: Any])
        let count = try XCTUnwrap((schema["properties"] as? [String: Any])?["click_count"] as? [String: Any])
        XCTAssertEqual(count["enum"] as? [Int], [1])
        await backend.stopAndWait()
    }

    func testCoordinateClickAndDragNeedScreenshotEvenAfterTextObservation() async throws {
        let worker = ComputerAppTestWorker()
        let backend = try backend(worker)
        for (name, fields) in [
            ("click", ["x": 0, "y": 0]),
            ("drag", ["from_x": 0, "from_y": 0, "to_x": 1, "to_y": 1]),
        ] {
            _ = try await backend.execute(request())
            await expect(.invalidRequest("Coordinate actions require a screenshot from the latest application observation.")) {
                _ = try await backend.execute(self.request(name, fields))
            }
        }
        let calls = await worker.requests
        XCTAssertEqual(calls.map(\.name), ["get_app_state", "get_app_state"])
        await backend.stopAndWait()
    }

    func testCoordinatesRejectNegativeAndOutsideEdgesForEveryEndpoint() async throws {
        let invalid: [(String, [String: Any])] = [
            ("click", ["x": -0.01, "y": 1]),
            ("click", ["x": 4, "y": 1]),
            ("click", ["x": 1, "y": -0.01]),
            ("click", ["x": 1, "y": 3]),
            ("click", ["element_index": "1", "x": -1, "y": 1]),
            ("drag", ["from_x": -1, "from_y": 1, "to_x": 1, "to_y": 1]),
            ("drag", ["from_x": 4, "from_y": 1, "to_x": 1, "to_y": 1]),
            ("drag", ["from_x": 1, "from_y": -1, "to_x": 1, "to_y": 1]),
            ("drag", ["from_x": 1, "from_y": 3, "to_x": 1, "to_y": 1]),
            ("drag", ["from_x": 1, "from_y": 1, "to_x": -1, "to_y": 1]),
            ("drag", ["from_x": 1, "from_y": 1, "to_x": 4, "to_y": 1]),
            ("drag", ["from_x": 1, "from_y": 1, "to_x": 1, "to_y": -1]),
            ("drag", ["from_x": 1, "from_y": 1, "to_x": 1, "to_y": 3]),
        ]
        let image = try screenshot()
        let worker = ComputerAppTestWorker(responses: Array(repeating: .success(image), count: invalid.count))
        let backend = try backend(worker)
        for (index, entry) in invalid.enumerated() {
            _ = try await backend.execute(request())
            await expect(.invalidRequest("Coordinates must be inside the latest screenshot: 0 <= x < 4, 0 <= y < 3.")) {
                _ = try await backend.execute(self.request(entry.0, entry.1))
            }
            let count = await worker.requests.count
            XCTAssertEqual(count, index + 1, "Rejected coordinates must not reach the native worker.")
        }
        await backend.stopAndWait()
    }

    func testOriginAndFractionalInteriorCoordinatesReachWorkerOnce() async throws {
        let image = try screenshot()
        let worker = ComputerAppTestWorker(responses: [.success(image), .success(image)])
        let backend = try backend(worker)
        _ = try await backend.execute(request())
        _ = try await backend.execute(request("click", ["x": 0, "y": 0, "click_count": 1]))
        _ = try await backend.execute(request("drag", ["from_x": 0, "from_y": 0, "to_x": 3.99, "to_y": 2.99]))
        let calls = await worker.requests
        XCTAssertEqual(calls.map(\.name), ["get_app_state", "click", "drag"])
        await backend.stopAndWait()
    }

    func testLatestPostActionScreenshotReplacesPreviousCoordinateBounds() async throws {
        let worker = ComputerAppTestWorker(responses: [
            .success(try screenshot()), .success(try screenshot(width: 2, height: 2)),
            .success(try screenshot(width: 2, height: 2)),
        ])
        let backend = try backend(worker)
        _ = try await backend.execute(request())
        _ = try await backend.execute(request("click", ["x": 3.5, "y": 2.5]))
        await expect(.invalidRequest("Coordinates must be inside the latest screenshot: 0 <= x < 2, 0 <= y < 2.")) {
            _ = try await backend.execute(self.request("drag", ["from_x": 0, "from_y": 0, "to_x": 3.5, "to_y": 1]))
        }
        await expect(.invalidRequest("Coordinate actions require a screenshot from the latest application observation.")) {
            _ = try await backend.execute(self.request("click", ["x": 1, "y": 1]))
        }
        _ = try await backend.execute(request())
        _ = try await backend.execute(request("click", ["x": 1.99, "y": 1.99]))
        let calls = await worker.requests
        XCTAssertEqual(calls.map(\.name), ["get_app_state", "click", "get_app_state", "click"])
        await backend.stopAndWait()
    }

    func testTextOnlyAndFailedResponsesCannotReuseOldScreenshotBounds() async throws {
        let text = ComputerAppResponse(text: "AX without screenshot", images: [], isError: false)
        let worker = ComputerAppTestWorker(responses: [
            .success(try screenshot()), .success(text), .success(try screenshot()),
            .failure(.failed), .success(text),
        ])
        let backend = try backend(worker)
        _ = try await backend.execute(request())
        _ = try await backend.execute(request("click", ["x": 1, "y": 1]))
        await expect(.invalidRequest("Coordinate actions require a screenshot from the latest application observation.")) {
            _ = try await backend.execute(self.request("click", ["x": 1, "y": 1]))
        }
        _ = try await backend.execute(request())
        do { _ = try await backend.execute(request()); XCTFail("Expected native read failure") }
        catch let error as ComputerAppBackendError { XCTAssertFalse(error.mutationOutcomeUnknown) }
        await expect(.invalidRequest("Coordinate actions require a screenshot from the latest application observation.")) {
            _ = try await backend.execute(self.request("drag", ["from_x": 0, "from_y": 0, "to_x": 1, "to_y": 1]))
        }
        _ = try await backend.execute(request())
        await expect(.invalidRequest("Coordinate actions require a screenshot from the latest application observation.")) {
            _ = try await backend.execute(self.request("click", ["x": 1, "y": 1]))
        }
        let calls = await worker.requests
        XCTAssertEqual(calls.map(\.name), ["get_app_state", "click", "get_app_state", "get_app_state", "get_app_state"])
        await backend.stopAndWait()
    }

    func testPermissionRevocationAtWorkerBoundaryPreventsNativeMutation() async throws {
        let worker = ComputerAppTestWorker(blockedTool: "set_value", pause: .beforeEntry)
        let permissions = ComputerAppTestPermissions()
        let backend = try backend(worker, permissions: permissions)
        _ = try await backend.execute(request())
        let proof = AgentRuntime.ComputerMutationExecutionProof()
        let nativeRequest = try request("set_value", ["element_index": "2", "value": "hello"])
        let action = Task {
            try await AgentRuntime.ComputerMutationExecutionScope.$current.withValue(proof) {
                try await backend.execute(nativeRequest)
            }
        }
        await worker.entered.wait()
        permissions.setGranted(false)
        await worker.release.release()
        await expect(.permissionRequired) { _ = try await action.value }
        XCTAssertFalse(proof.mayHaveChangedWindow)
        await backend.stopAndWait()
    }

    func testStopJoinsNativeCallAndRejectsFollowingWork() async throws {
        let worker = ComputerAppTestWorker(blockedTool: "get_app_state")
        let backend = try backend(worker)
        let nativeRequest = try request()
        let read = Task { try await backend.execute(nativeRequest) }
        await worker.entered.wait()
        await expect(.busy) { _ = try await backend.execute(self.request()) }
        let stop = Task { await backend.stopAndWait() }
        for _ in 0..<1_000 {
            if await backend.isStopped { break }
            await Task.yield()
        }
        let stopped = await backend.isStopped
        XCTAssertTrue(stopped)
        let shutdownsBeforeRelease = await worker.shutdowns
        XCTAssertEqual(shutdownsBeforeRelease, 0, "Shutdown must wait for the native call.")
        await expect(.stopped) { _ = try await backend.execute(self.request()) }
        await worker.release.release()
        await stop.value
        await expect(.stopped) { _ = try await read.value }
        let count = await worker.requests.count
        XCTAssertEqual(count, 1)
    }

    func testStopBeforeNativeEntryDoesNotMarkMutationUnknown() async throws {
        let worker = ComputerAppTestWorker(blockedTool: "set_value", pause: .beforeEntry)
        let backend = try backend(worker)
        _ = try await backend.execute(request())
        let proof = AgentRuntime.ComputerMutationExecutionProof()
        let nativeRequest = try request("set_value", ["element_index": "2", "value": "hello"])
        let action = Task {
            try await AgentRuntime.ComputerMutationExecutionScope.$current.withValue(proof) {
                try await backend.execute(nativeRequest)
            }
        }
        await worker.entered.wait()
        action.cancel()
        await worker.release.release()
        await expect(.stopped) { _ = try await action.value }
        XCTAssertFalse(proof.mayHaveChangedWindow)
        await backend.stopAndWait()
    }

    func testCancellationAfterNativeEntryIsUnknownAndCannotReinspectOrRetry() async throws {
        let worker = ComputerAppTestWorker(blockedTool: "set_value")
        let backend = try backend(worker)
        _ = try await backend.execute(request())
        let proof = AgentRuntime.ComputerMutationExecutionProof()
        let nativeRequest = try request("set_value", ["element_index": "2", "value": "hello"])
        let action = Task {
            try await AgentRuntime.ComputerMutationExecutionScope.$current.withValue(proof) {
                try await backend.execute(nativeRequest)
            }
        }
        await worker.entered.wait()
        XCTAssertTrue(proof.mayHaveChangedWindow)
        action.cancel()
        await worker.release.release()
        do { _ = try await action.value; XCTFail("Expected unknown mutation outcome") }
        catch let error as ComputerAppBackendError { XCTAssertTrue(error.mutationOutcomeUnknown) }
        await expect(.stopped) { _ = try await backend.execute(self.request()) }
        let count = await worker.requests.count
        XCTAssertEqual(count, 2)
    }

    func testMutationResultErrorClosesBackendWithoutRetry() async throws {
        let worker = ComputerAppTestWorker(responses: [
            .success(ComputerAppResponse(text: "observed", images: [], isError: false)),
            .success(ComputerAppResponse(text: "post-action capture failed", images: [], isError: true)),
        ])
        let backend = try backend(worker)
        _ = try await backend.execute(request())
        do {
            _ = try await backend.execute(request("click", ["element_index": "1"]))
            XCTFail("Expected unknown mutation outcome")
        } catch let error as ComputerAppBackendError { XCTAssertTrue(error.mutationOutcomeUnknown) }
        await expect(.stopped) { _ = try await backend.execute(self.request()) }
        let count = await worker.requests.count
        XCTAssertEqual(count, 2)
    }

    func testReadFailureAllowsTheModelToChooseNextAction() async throws {
        let worker = ComputerAppTestWorker(responses: [.failure(.failed)])
        let backend = try backend(worker)
        do { _ = try await backend.execute(request()); XCTFail("Expected native read failure") }
        catch let error as ComputerAppBackendError { XCTAssertFalse(error.mutationOutcomeUnknown) }
        _ = try await backend.execute(request("click", ["element_index": "1"]))
        _ = try await backend.execute(request())
        _ = try await backend.execute(request("click", ["element_index": "1"]))
        await backend.stopAndWait()
    }

    func testBoundsRejectDangerousNumericAndLargeTextInputsBeforeNativeEntry() async throws {
        let worker = ComputerAppTestWorker()
        let backend = try backend(worker)
        _ = try await backend.execute(request())
        let invalid: [(String, [String: Any])] = [
            ("click", ["element_index": "1", "click_count": true]),
            ("click", ["element_index": "1", "click_count": 100]),
            ("scroll", ["element_index": "1", "direction": "down", "pages": 100]),
            ("set_value", ["element_index": "1", "value": String(repeating: "x", count: 4_097)]),
        ]
        for (name, fields) in invalid {
            _ = try await backend.execute(request())
            do { _ = try await backend.execute(request(name, fields)); XCTFail("Expected invalid request") }
            catch let error as ComputerAppBackendError {
                guard case .invalidRequest = error else { XCTFail("Unexpected \(error)"); continue }
            }
        }
        let count = await worker.requests.count
        XCTAssertEqual(count, 1 + invalid.count)
        await backend.stopAndWait()
    }

    func testOutputBoundsKeepUTF8ValidAndRejectInvalidScreenshot() throws {
        let text = String(repeating: "界", count: ComputerAppBackend.maxTextBytes)
        let bounded = try ComputerAppBackend.bounded(ComputerAppResponse(text: text, images: [], isError: false))
        XCTAssertLessThanOrEqual(bounded.text.utf8.count, ComputerAppBackend.maxTextBytes)
        XCTAssertTrue(bounded.text.hasSuffix("[Application state truncated by LLMmini.]"))
        XCTAssertThrowsError(try ComputerAppBackend.bounded(ComputerAppResponse(
            text: "state", images: [ComputerAppImage(pngData: Data([0, 1]), width: 1, height: 1)], isError: false
        )))
    }

    func testBoundedPNGIsPreservedAndMetadataMismatchIsRejected() throws {
        let data = try XCTUnwrap(Data(base64Encoded:
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+kWioAAAAASUVORK5CYII="))
        let image = ComputerAppImage(pngData: data, width: 1, height: 1)
        let result = try ComputerAppBackend.bounded(ComputerAppResponse(text: "state", images: [image], isError: false))
        XCTAssertEqual(result.images, [image])
        XCTAssertThrowsError(try ComputerAppBackend.bounded(ComputerAppResponse(
            text: "state", images: [ComputerAppImage(pngData: data, width: 2, height: 1)], isError: false
        )))
    }
}

// The real worker is exercised with a synchronous, actor-owned session that
// deliberately retains the last observed process, like the pinned native cache.
// No TCC, real applications, global input, sleeps, or process IDs are used.
private final class ComputerAppInstanceProbe: @unchecked Sendable {
    private let lock = NSLock()
    private var identity: ComputerAppProcessIdentity?
    private var calls: [String] = []
    private var targets: [ComputerAppProcessIdentity] = []
    private var factories = 0
    private var nextTransition: ComputerAppProcessIdentity?
    private var nextHeader: String?

    init(_ identity: ComputerAppProcessIdentity) { self.identity = identity }

    func currentIdentity(for bundle: String) -> ComputerAppProcessIdentity? {
        lock.withLock { identity?.bundleIdentifier == bundle ? identity : nil }
    }
    func replaceIdentity(_ value: ComputerAppProcessIdentity?) {
        lock.withLock { identity = value }
    }
    func transitionDuringNextNativeCall(to value: ComputerAppProcessIdentity) {
        lock.withLock { nextTransition = value }
    }
    func replaceNextNativeHeader(_ value: String) { lock.withLock { nextHeader = value } }
    var nativeCalls: [String] { lock.withLock { calls } }
    var mutationTargets: [ComputerAppProcessIdentity] { lock.withLock { targets } }
    var sessionCount: Int { lock.withLock { factories } }

    func makeSession() -> any ComputerAppNativeSession {
        lock.withLock { factories += 1 }
        return ComputerAppCachedTestSession(probe: self)
    }

    func invoke(_ request: ComputerAppRequest, cached: ComputerAppProcessIdentity?) throws
        -> (response: ComputerAppResponse, refreshed: ComputerAppProcessIdentity) {
        try lock.withLock {
            calls.append(request.name)
            if request.name != "get_app_state" {
                // This observable effect deliberately targets the cached
                // process. A wrapper that merely refreshes afterward is unsafe.
                guard let cached else { throw ComputerAppBackendError.observationRequired }
                targets.append(cached)
            }
            if let nextTransition {
                identity = nextTransition
                self.nextTransition = nil
            }
            guard let identity else {
                throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.appUnavailable.rawValue)
            }
            let header = nextHeader ?? "App=\(identity.bundleIdentifier) (pid \(identity.processID))"
            nextHeader = nil
            return (ComputerAppResponse(text: header + "\n[1] button Fixture Action",
                                        images: [], isError: false), identity)
        }
    }
}

private final class ComputerAppCachedTestSession: ComputerAppNativeSession {
    private let probe: ComputerAppInstanceProbe
    // All access is synchronous on the real worker actor; never shared between
    // sessions. Recreating a session actually discards the stale native cache.
    private var cached: ComputerAppProcessIdentity?
    init(probe: ComputerAppInstanceProbe) { self.probe = probe }
    func execute(_ request: ComputerAppRequest, gate: ComputerAppCallGate) throws -> ComputerAppResponse {
        let result = try probe.invoke(request, cached: cached)
        cached = result.refreshed
        return result.response
    }
}

final class ComputerAppProcessIdentityTests: XCTestCase {
    private let bundle = "com.example.ComputerFixture"

    private func identity(pid: pid_t = 201, seconds: UInt64 = 1_000,
                          microseconds: UInt64 = 100,
                          executable: String = "/synthetic/Fixture.app/Contents/MacOS/Fixture",
                          bundleIdentifier: String? = nil) -> ComputerAppProcessIdentity {
        ComputerAppProcessIdentity(bundleIdentifier: bundleIdentifier ?? bundle, processID: pid,
                                   startSeconds: seconds, startMicroseconds: microseconds,
                                   executablePath: executable)
    }

    func testKernelProcessIdentityValidityRejectsMalformedOrNoncanonicalEvidence() {
        XCTAssertTrue(identity().isValid)
        XCTAssertTrue(identity(microseconds: 0).isValid)
        XCTAssertTrue(identity(microseconds: 999_999).isValid)
        XCTAssertTrue(identity(seconds: UInt64(Int64.max)).isValid)
        for malformed in [
            identity(pid: 0), identity(pid: 1), identity(bundleIdentifier: ""),
            identity(bundleIdentifier: "com.example.Fixture\0suffix"),
            identity(bundleIdentifier: String(repeating: "a", count: ComputerUsePolicy.maxAttributeBytes + 1)),
            identity(seconds: 0), identity(seconds: UInt64(Int64.max) + 1),
            identity(microseconds: 1_000_000),
            identity(executable: ""), identity(executable: "relative/Fixture"),
            identity(executable: "/"), identity(executable: "/synthetic//Fixture"),
            identity(executable: "/synthetic/Fixture.app/./Contents/MacOS/Fixture"),
            identity(executable: "/synthetic/Fixture.app/../Other/Fixture"),
            identity(executable: "/synthetic/Fixture\0suffix"),
            identity(executable: "/" + String(repeating: "a", count: AgentToolbox.maxPathBytes)),
        ] {
            XCTAssertFalse(malformed.isValid,
                "Populated process evidence must be usable as exact kernel authority, not a date fallback")
        }
    }

    func testHashableKernelIdentityRetainsEveryAuthorityField() {
        let original = identity()
        let duplicate = identity()
        XCTAssertEqual(Set([original, duplicate]).count, 1)
        let changed = [
            identity(bundleIdentifier: "com.example.OtherFixture"), identity(pid: 202),
            identity(seconds: 1_001), identity(microseconds: 101),
            identity(executable: "/synthetic/Other.app/Contents/MacOS/Other"),
        ]
        for replacement in changed {
            XCTAssertNotEqual(original, replacement)
            XCTAssertFalse(Set([original]).contains(replacement),
                "Window sets and dictionaries must not collapse distinct kernel authority")
        }
        XCTAssertEqual(Set([original] + changed).count, changed.count + 1)
    }
    private func request(_ tool: String = "get_app_state") throws -> ComputerAppRequest {
        let arguments: [String: Any] = tool == "get_app_state" ? [:] : ["element_index": "1"]
        return ComputerAppRequest(name: tool, argumentsJSON: try JSONSerialization.data(withJSONObject: arguments))
    }
    private func backend(_ probe: ComputerAppInstanceProbe) throws -> ComputerAppBackend {
        let worker = OpenComputerAppWorker(
            processIdentity: { probe.currentIdentity(for: $0) }, makeSession: { probe.makeSession() })
        return try ComputerAppBackend(allowedBundleIdentifier: bundle, worker: worker,
            permissionState: { ComputerPermissionState(screenCapture: true, accessibility: true) })
    }
    private func expectObservationRequired(_ backend: ComputerAppBackend, tool: String = "click",
                                           expected: ComputerAppBackendError = .observationRequired,
                                           file: StaticString = #filePath, line: UInt = #line) async {
        let proof = AgentRuntime.ComputerMutationExecutionProof()
        do {
            _ = try await AgentRuntime.ComputerMutationExecutionScope.$current.withValue(proof) {
                try await backend.execute(self.request(tool))
            }
            XCTFail("Expected stale observation refusal", file: file, line: line)
        } catch let error as ComputerAppBackendError {
            XCTAssertEqual(error, expected, file: file, line: line)
        } catch {
            XCTFail("Unexpected error: \(error)", file: file, line: line)
        }
        XCTAssertFalse(proof.mayHaveChangedWindow, file: file, line: line)
        let stopped = await backend.isStopped
        XCTAssertFalse(stopped, "A pre-entry refusal must leave explicit observation available", file: file, line: line)
    }
    private func click(_ backend: ComputerAppBackend) async throws {
        let proof = AgentRuntime.ComputerMutationExecutionProof()
        _ = try await AgentRuntime.ComputerMutationExecutionScope.$current.withValue(proof) {
            try await backend.execute(self.request("click"))
        }
        XCTAssertTrue(proof.mayHaveChangedWindow)
    }
    private func requireRefusalAndFreshRecovery(replacement: ComputerAppProcessIdentity?,
                                               fresh: ComputerAppProcessIdentity,
                                               file: StaticString = #filePath, line: UInt = #line) async throws {
        let original = identity()
        let probe = ComputerAppInstanceProbe(original)
        let backend = try backend(probe)
        _ = try await backend.execute(request())
        probe.replaceIdentity(replacement)
        await expectObservationRequired(backend, file: file, line: line)
        XCTAssertEqual(probe.nativeCalls, ["get_app_state"], file: file, line: line)
        XCTAssertEqual(probe.mutationTargets, [], file: file, line: line)
        XCTAssertEqual(probe.sessionCount, 2, "Stale AX state must be discarded", file: file, line: line)

        // Even when the replacement is now stable, no action can implicitly
        // acquire new observation authority; the caller must inspect it first.
        probe.replaceIdentity(fresh)
        await expectObservationRequired(backend, file: file, line: line)
        XCTAssertEqual(probe.nativeCalls, ["get_app_state"], file: file, line: line)
        XCTAssertEqual(probe.sessionCount, 3, file: file, line: line)
        _ = try await backend.execute(request())
        try await click(backend)
        XCTAssertEqual(probe.nativeCalls, ["get_app_state", "get_app_state", "click"], file: file, line: line)
        XCTAssertEqual(probe.mutationTargets, [fresh], file: file, line: line)
        XCTAssertEqual(probe.sessionCount, 3, file: file, line: line)
        await backend.stopAndWait()
    }

    func testStableProcessKeepsObservationAndOneNativeSession() async throws {
        let original = identity()
        let probe = ComputerAppInstanceProbe(original)
        let backend = try backend(probe)
        _ = try await backend.execute(request())
        try await click(backend)
        try await click(backend)
        XCTAssertEqual(probe.nativeCalls, ["get_app_state", "click", "click"])
        XCTAssertEqual(probe.mutationTargets, [original, original])
        XCTAssertEqual(probe.sessionCount, 1)
        await backend.stopAndWait()
    }

    func testTargetRelaunchRefusesStaleActionBeforeNativeEntryAndRecovers() async throws {
        let relaunched = identity(pid: 202, seconds: 1_001)
        try await requireRefusalAndFreshRecovery(replacement: relaunched, fresh: relaunched)
    }

    func testRecycledPIDWithDifferentKernelBirthCannotReuseObservation() async throws {
        let recycled = identity(pid: 201, seconds: 1_001)
        try await requireRefusalAndFreshRecovery(replacement: recycled, fresh: recycled)
    }

    func testRecycledPIDWithinSameSecondCannotReuseObservation() async throws {
        let recycled = identity(pid: 201, seconds: 1_000, microseconds: 101)
        try await requireRefusalAndFreshRecovery(replacement: recycled, fresh: recycled)
    }

    func testSameProcessWithChangedExecutableCannotReuseObservation() async throws {
        let replaced = identity(executable: "/synthetic/Replacement.app/Contents/MacOS/Replacement")
        try await requireRefusalAndFreshRecovery(replacement: replaced, fresh: replaced)
    }

    func testMissingOrAmbiguousLiveIdentityRefusesAndAllowsFreshObservation() async throws {
        // The reader's nil covers absent, terminated, ambiguous, or unavailable
        // birth identity. This deterministic test does not enumerate live apps.
        try await requireRefusalAndFreshRecovery(replacement: nil, fresh: identity(pid: 202, seconds: 1_001))
    }

    func testIdentityChangedDuringReadDoesNotPublishObservation() async throws {
        let original = identity()
        let replacement = identity(pid: 202, seconds: 1_001)
        let probe = ComputerAppInstanceProbe(original)
        let backend = try backend(probe)
        probe.transitionDuringNextNativeCall(to: replacement)
        await expectObservationRequired(backend, tool: "get_app_state",
            expected: .nativeFailure(ComputerAppDiagnostic.nativeProcessChanged.rawValue))
        await expectObservationRequired(backend)
        XCTAssertEqual(probe.nativeCalls, ["get_app_state"])
        XCTAssertEqual(probe.mutationTargets, [])
        _ = try await backend.execute(request())
        try await click(backend)
        XCTAssertEqual(probe.mutationTargets, [replacement])
        await backend.stopAndWait()
    }

    func testIdentityChangedAfterMutationEntryRemainsUnknownAndStopped() async throws {
        let original = identity()
        let probe = ComputerAppInstanceProbe(original)
        let backend = try backend(probe)
        _ = try await backend.execute(request())
        probe.transitionDuringNextNativeCall(to: identity(pid: 202, seconds: 1_001))
        let proof = AgentRuntime.ComputerMutationExecutionProof()
        do {
            _ = try await AgentRuntime.ComputerMutationExecutionScope.$current.withValue(proof) {
                try await backend.execute(self.request("click"))
            }
            XCTFail("Expected unknown mutation outcome")
        } catch let error as ComputerAppBackendError {
            XCTAssertTrue(error.mutationOutcomeUnknown)
        }
        XCTAssertTrue(proof.mayHaveChangedWindow)
        XCTAssertEqual(probe.mutationTargets, [original])
        let stopped = await backend.isStopped
        XCTAssertTrue(stopped)
        do {
            _ = try await backend.execute(request())
            XCTFail("Unknown mutation may not be silently reobserved or replayed")
        } catch let error as ComputerAppBackendError {
            XCTAssertEqual(error, .stopped)
        }
        XCTAssertEqual(probe.nativeCalls, ["get_app_state", "click"])
        await backend.stopAndWait()
    }

    func testNativeHeaderFromAnotherProcessCannotPublishObservation() async throws {
        let original = identity()
        let probe = ComputerAppInstanceProbe(original)
        let backend = try backend(probe)
        probe.replaceNextNativeHeader("App=\(bundle) (pid 999)")
        await expectObservationRequired(backend, tool: "get_app_state",
            expected: .nativeFailure(ComputerAppDiagnostic.nativeProcessChanged.rawValue))
        await expectObservationRequired(backend)
        XCTAssertEqual(probe.nativeCalls, ["get_app_state"])
        _ = try await backend.execute(request())
        try await click(backend)
        XCTAssertEqual(probe.mutationTargets, [original])
        await backend.stopAndWait()
    }

    func testOnlyPinnedFirstLineMetadataMatchesNativeProcess() {
        let expected = identity()
        XCTAssertTrue(expected.matchesNativeHeader("App=\(bundle) (pid 201)\nWindow: Fixture"))
        XCTAssertFalse(expected.matchesNativeHeader("Window: App=\(bundle) (pid 201)"))
        XCTAssertFalse(expected.matchesNativeHeader("App=\(bundle) (pid 202)\nApp=\(bundle) (pid 201)"))
        XCTAssertFalse(expected.matchesNativeHeader("App=other.bundle (pid 201)"))
        XCTAssertFalse(expected.matchesNativeHeader("App=\(bundle) (pid 201) suffix"))
    }
}

private final class ComputerAppQuitProbe: @unchecked Sendable {
    private let lock = NSLock()
    let original = ComputerAppProcessIdentity(bundleIdentifier: "com.example.QuitFixture", processID: 201,
        startSeconds: 1_000, startMicroseconds: 1, executablePath: "/Applications/QuitFixture.app/Contents/MacOS/QuitFixture")
    let process: ComputerAppInstanceProbe
    let outcome: ComputerAppTerminationState
    let preparationFails: Bool
    private var postedTargets: [ComputerAppProcessIdentity] = []
    private var posted = false

    init(outcome: ComputerAppTerminationState = .terminated, preparationFails: Bool = false) {
        self.outcome = outcome
        self.preparationFails = preparationFails
        process = ComputerAppInstanceProbe(original)
    }

    var targets: [ComputerAppProcessIdentity] { lock.withLock { postedTargets } }

    func prepare(_ target: ComputerAppProcessIdentity) throws -> @Sendable () throws -> Void {
        if preparationFails {
            throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeEventCreationFailed.rawValue)
        }
        return { [self] in
            lock.withLock {
                postedTargets.append(target)
                posted = true
                if outcome == .terminated { process.replaceIdentity(nil) }
                if outcome == .changed {
                    process.replaceIdentity(.init(bundleIdentifier: original.bundleIdentifier, processID: 202,
                        startSeconds: 1_001, startMicroseconds: 1, executablePath: original.executablePath))
                }
            }
        }
    }

    func termination() -> ComputerAppTerminationState {
        lock.withLock { posted ? outcome : .running }
    }

    func backend(wait: @escaping @Sendable () async throws -> Void = {}) throws -> ComputerAppBackend {
        let worker = OpenComputerAppWorker(processIdentity: { [self] in process.currentIdentity(for: $0) },
            makeSession: { [self] in process.makeSession() },
            prepareQuit: { [self] _, target in try prepare(target) },
            terminationState: { [self] _ in termination() }, waitForTermination: wait)
        return try ComputerAppBackend(allowedBundleIdentifier: original.bundleIdentifier, worker: worker,
            permissionState: { .init(screenCapture: true, accessibility: true) })
    }
}

final class ComputerAppQuitTests: XCTestCase {
    private func request(_ name: String = "get_app_state", key: String? = nil) throws -> ComputerAppRequest {
        let arguments = key.map { ["key": $0] } ?? [:]
        return .init(name: name, argumentsJSON: try JSONSerialization.data(withJSONObject: arguments))
    }

    func testOnlyExactCommandQuitUsesLifecycleDispatch() throws {
        for key in ["Cmd+Q", "Command+q", "Super+Q", "meta + q", "Cmd+Cmd+Q"] {
            XCTAssertTrue(OpenComputerAppWorker.isQuitShortcut(try KeyPressParser.parse(key)), key)
        }
        for key in ["q", "Ctrl+Q", "Cmd+Shift+Q", "Cmd+W", "Return"] {
            XCTAssertFalse(OpenComputerAppWorker.isQuitShortcut(try KeyPressParser.parse(key)), key)
        }
    }

    func testConfirmedQuitNeverCallsUpstreamPostActionCaptureOrRelaunch() async throws {
        let probe = ComputerAppQuitProbe()
        let backend = try probe.backend()
        _ = try await backend.execute(request())
        let proof = AgentRuntime.ComputerMutationExecutionProof()
        let response = try await AgentRuntime.ComputerMutationExecutionScope.$current.withValue(proof) {
            try await backend.execute(self.request("press_key", key: "Cmd+Q"))
        }
        XCTAssertTrue(response.applicationTerminated)
        XCTAssertEqual(response.text, ComputerAppDiagnostic.applicationTerminated.message)
        XCTAssertTrue(response.images.isEmpty)
        XCTAssertTrue(proof.mayHaveChangedWindow)
        XCTAssertEqual(probe.targets, [probe.original])
        XCTAssertEqual(probe.process.nativeCalls, ["get_app_state"])
        let confirmedAgain = try await backend.execute(request())
        XCTAssertTrue(confirmedAgain.applicationTerminated)
        XCTAssertEqual(probe.process.nativeCalls, ["get_app_state"])
        await backend.stopAndWait()
    }

    func testOrdinaryKeyRemainsInPinnedNativeSession() async throws {
        let probe = ComputerAppQuitProbe()
        let backend = try probe.backend()
        _ = try await backend.execute(request())
        let response = try await backend.execute(request("press_key", key: "Cmd+L"))
        XCTAssertFalse(response.applicationTerminated)
        XCTAssertEqual(probe.process.nativeCalls, ["get_app_state", "press_key"])
        XCTAssertTrue(probe.targets.isEmpty)
        await backend.stopAndWait()
    }

    func testAbsentApplicationObservationNeverEntersLaunchCapableSession() async throws {
        let probe = ComputerAppQuitProbe()
        probe.process.replaceIdentity(nil)
        let backend = try probe.backend()
        do {
            _ = try await backend.execute(request())
            XCTFail("Do not launch a missing application to observe it")
        } catch let failure as ComputerAppBackendError {
            XCTAssertFalse(failure.mutationOutcomeUnknown)
            XCTAssertEqual(failure.safeDiagnostic, .appUnavailable)
        }
        XCTAssertTrue(probe.process.nativeCalls.isEmpty)
        XCTAssertTrue(probe.targets.isEmpty)
        await backend.stopAndWait()
    }

    func testQuitEventPreparationFailureHasNoEffectProofAndNoDispatch() async throws {
        let probe = ComputerAppQuitProbe(preparationFails: true)
        let backend = try probe.backend()
        _ = try await backend.execute(request())
        let proof = AgentRuntime.ComputerMutationExecutionProof()
        do {
            _ = try await AgentRuntime.ComputerMutationExecutionScope.$current.withValue(proof) {
                try await backend.execute(self.request("press_key", key: "Cmd+Q"))
            }
            XCTFail("Expected event allocation failure")
        } catch let failure as ComputerAppBackendError {
            XCTAssertFalse(failure.mutationOutcomeUnknown)
            XCTAssertEqual(failure.safeDiagnostic, .nativeEventCreationFailed)
        }
        XCTAssertFalse(proof.mayHaveChangedWindow)
        XCTAssertTrue(probe.targets.isEmpty)
        XCTAssertEqual(probe.process.nativeCalls, ["get_app_state"])
        await backend.stopAndWait()
    }

    func testQuitCannotTargetItsOwnHostEvenIfCatalogIsIncorrect() async throws {
        let probe = ComputerAppQuitProbe()
        probe.process.replaceIdentity(.init(bundleIdentifier: probe.original.bundleIdentifier,
            processID: ProcessInfo.processInfo.processIdentifier, startSeconds: 1_000, startMicroseconds: 1,
            executablePath: probe.original.executablePath))
        let backend = try probe.backend()
        _ = try await backend.execute(request())
        let proof = AgentRuntime.ComputerMutationExecutionProof()
        do {
            _ = try await AgentRuntime.ComputerMutationExecutionScope.$current.withValue(proof) {
                try await backend.execute(self.request("press_key", key: "Cmd+Q"))
            }
            XCTFail("The quit dispatcher must never target the host")
        } catch let failure as ComputerAppBackendError {
            XCTAssertFalse(failure.mutationOutcomeUnknown)
            XCTAssertEqual(failure.safeDiagnostic, .invalidRequest)
        }
        XCTAssertFalse(proof.mayHaveChangedWindow)
        XCTAssertTrue(probe.targets.isEmpty)
        XCTAssertEqual(probe.process.nativeCalls, ["get_app_state"])
        await backend.stopAndWait()
    }

    func testBlockedQuitAndReplacementRemainUnknownWithoutReplay() async throws {
        for outcome in [ComputerAppTerminationState.running, .changed] {
            let probe = ComputerAppQuitProbe(outcome: outcome)
            let backend = try probe.backend()
            _ = try await backend.execute(request())
            do {
                _ = try await backend.execute(request("press_key", key: "Cmd+Q"))
                XCTFail("Exit must be independently confirmed")
            } catch let failure as ComputerAppBackendError {
                XCTAssertTrue(failure.mutationOutcomeUnknown)
                XCTAssertEqual(failure.safeDiagnostic, outcome == .running ? .terminationUnconfirmed : .nativeProcessChanged)
            }
            do {
                _ = try await backend.execute(request())
                XCTFail("Unknown action does not permit implicit reobservation")
            } catch let failure as ComputerAppBackendError { XCTAssertEqual(failure, .stopped) }
            XCTAssertEqual(probe.targets, [probe.original])
            XCTAssertEqual(probe.process.nativeCalls, ["get_app_state"])
            await backend.stopAndWait()
        }
    }

    func testCancellationAfterQuitDispatchRemainsUnknown() async throws {
        let probe = ComputerAppQuitProbe(outcome: .running)
        let backend = try probe.backend(wait: { throw CancellationError() })
        _ = try await backend.execute(request())
        do {
            _ = try await backend.execute(request("press_key", key: "Cmd+Q"))
            XCTFail("An interrupted confirmation cannot establish success")
        } catch let failure as ComputerAppBackendError {
            XCTAssertTrue(failure.mutationOutcomeUnknown)
            XCTAssertEqual(failure.safeDiagnostic, .cancelled)
        }
        XCTAssertEqual(probe.targets, [probe.original])
        let stopped = await backend.isStopped
        XCTAssertTrue(stopped)
    }
}

private final class CancellingBrowserSession: ComputerAppNativeSession {
    func execute(_ request: ComputerAppRequest, gate: ComputerAppCallGate) throws -> ComputerAppResponse {
        let response = ComputerAppResponse(text: "App=com.google.Chrome (pid 201)\n1 HTML content Fixture, URL: https://previous.test",
                                           images: [], isError: false)
        guard request.name == "open_url" else { return response }
        return try ComputerAppURLNavigation.open(url: URL(string: "https://example.com")!, gate: gate,
            state: { response }, launch: { complete in
                complete(nil)
                gate.cancel()
            })
    }
}

final class ComputerAppBrowserTests: XCTestCase {
    func testBuild293StopDoesNotWaitForObservationValidationAndPreventsNativeEntry() async throws {
        let gate = ComputerAppCallGate(permissionState: {
            .init(screenCapture: true, accessibility: true)
        }, proof: nil)
        let validating = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0)
        let cancelled = DispatchSemaphore(value: 0)
        let result = Task.detached { () -> Bool in
            do {
                try gate.enterNative {
                    validating.signal()
                    _ = release.wait(timeout: .now() + 5)
                }
                return false
            } catch is CancellationError { return true }
            catch { return false }
        }
        XCTAssertEqual(validating.wait(timeout: .now() + 2), .success)
        DispatchQueue.global().async { gate.cancel(); cancelled.signal() }
        let cancellationFinished = cancelled.wait(timeout: .now() + 0.5)
        release.signal()
        XCTAssertEqual(cancellationFinished, .success, "Stop must not acquire a lock held across external validation")
        let rejected = await result.value
        XCTAssertTrue(rejected, "Cancellation during validation must refuse native entry")
        XCTAssertFalse(gate.hasEnteredNative)
    }

    func testCancelledNavigationThroughProductionWorkerRemainsUnknownAndCannotReplay() async throws {
        let identity = ComputerAppProcessIdentity(bundleIdentifier: "com.google.Chrome", processID: 201,
            startSeconds: 1000, startMicroseconds: 10, executablePath: "/synthetic/Chrome")
        let worker = OpenComputerAppWorker(processIdentity: { _ in identity }, makeSession: { CancellingBrowserSession() })
        let backend = try ComputerAppBackend(allowedBundleIdentifier: "com.google.Chrome", worker: worker,
            observationMode: .accessibleText, permissionState: { .init(screenCapture: true, accessibility: true) })
        _ = try await backend.execute(.init(name: "get_app_state", argumentsJSON: Data("{}".utf8)))
        do {
            _ = try await backend.execute(.init(name: "open_url", argumentsJSON: Data(#"{"url":"https://example.com"}"#.utf8)))
            XCTFail("A dispatched navigation cannot be marked as a known failure")
        } catch let error as ComputerAppBackendError {
            XCTAssertTrue(error.mutationOutcomeUnknown)
            XCTAssertEqual(error.safeDiagnostic, .cancelled)
        }
        do {
            _ = try await backend.execute(.init(name: "get_app_state", argumentsJSON: Data("{}".utf8)))
            XCTFail("Unknown navigation must stop this task")
        } catch let error as ComputerAppBackendError { XCTAssertEqual(error, .stopped) }
        await backend.stopAndWait()
    }

    func testCancelledNavigationBeforeLaunchDoesNotDispatch() throws {
        let gate = ComputerAppCallGate(permissionState: { .init(screenCapture: true, accessibility: true) }, proof: nil)
        gate.cancel()
        XCTAssertThrowsError(try ComputerAppURLNavigation.open(url: URL(string: "https://example.com")!, gate: gate,
            state: { XCTFail("No observation after cancellation"); throw CancellationError() },
            launch: { _ in XCTFail("No navigation after cancellation") })) { XCTAssertTrue($0 is CancellationError) }
    }

    func testNavigationStillReturnsSettledPage() async throws {
        let response = try await Task.detached {
            let gate = ComputerAppCallGate(permissionState: { .init(screenCapture: true, accessibility: true) }, proof: nil)
            var reads = 0
            return try ComputerAppURLNavigation.open(url: URL(string: "https://example.com")!, gate: gate,
                state: {
                    reads += 1
                    return .init(text: "1 HTML content Fixture, URL: https://example.com\nbody-\(reads)", images: [], isError: false)
                }, launch: { $0(nil) })
        }.value
        XCTAssertTrue(response.text.contains("body-3"), "Return the post-settle observation")
    }

    func testStopInterruptsEveryNavigationWait() async throws {
        for phase in ["launch", "page", "settle"] {
            let result = await Task.detached { () -> (TimeInterval, Bool) in
                let gate = ComputerAppCallGate(permissionState: {
                    .init(screenCapture: true, accessibility: true)
                }, proof: nil)
                let start = Date()
                var reads = 0
                var cancelled = false
                do {
                    _ = try ComputerAppURLNavigation.open(
                        url: URL(string: "https://example.com")!, gate: gate,
                        state: {
                            reads += 1
                            if phase != "launch", reads == 2 {
                                DispatchQueue.global().asyncAfter(deadline: .now() + 0.05) { gate.cancel() }
                            }
                            return .init(text: phase == "settle" && reads > 1
                                ? "1 HTML content Fixture, URL: https://example.com" : "1 HTML content Fixture, URL: https://previous.test",
                                images: [], isError: false)
                        }, launch: { completion in
                            if phase == "launch" {
                                gate.cancel()
                                DispatchQueue.global().asyncAfter(deadline: .now() + 1) { completion(nil) }
                            } else { completion(nil) }
                        })
                } catch is CancellationError { cancelled = true }
                catch { }
                return (Date().timeIntervalSince(start), cancelled)
            }.value
            XCTAssertTrue(result.1, "Stop must cancel the production \(phase) wait")
            XCTAssertLessThan(result.0, phase == "launch" ? 0.5 : 1.0,
                              "Stop must not wait for the navigation timeout (\(phase))")
        }
    }

    /// Lines copied from a real Chrome 2026 Google News snapshot of the pinned kit.
    private let chromeSnapshot = """
    App=com.google.Chrome (pid 37016)
    Window: "Google News - Search - Google Chrome", App: Google Chrome.
    0 standard window Google News - Search - Google Chrome, Secondary Actions: Raise
    \t1 container (settable, string) Google News - Search - Google Chrome
    \t\t2 container (settable, string)
    \t\t\t3 toolbar (settable, string)
    \t\t\t\t4 button (settable, string) Back
    \t\t\t\t9 text field (settable, string) Address and search bar Value: news.google.com/search?q=AI
    \t\t\t15 container (settable, string)
    \t\t\t\t18 HTML content Google News - Search, URL: https://news.google.com/search?q=AI
    \t\t\t\t\t19 container
    \t\t\t\t\t\t36 container
    \t\t\t\t\t\t\t37 text OpenAI
    \t\t\t\t\t\t\t38 pop up button More - Previewing GPT-5.6 Sol: a next-generation model
    \t\t\t\t\t\t39 link [Previewing GPT-5.6 Sol: a next-generation model - OpenAI - 4 days ago](https://news.google.com/read/CBMiXEFVX3lx?hl...)
    \t\t\t\t\t\t40 text 4 days ago
    \t\t\t\t\t\t42 splitter (settable, string)
    \t\t\t\t\t\t48 link [Jev \\[2026\\] - TechCrunch - Yesterday](https://techcrunch.com/2026/09/18/jev/)
    \t\t\t\t\t\t49 pop up button More - Jev [2026]
    \t\t\t\t\t\t50 button (disabled, settable, string) Save
    \t\t\t531 container (settable, string)
    \t\t\t\t535 tab (selected, settable, boolean) Google News - Search - Memory usage - 167 MB Value: on
    29 menu bar
    \t30 Chrome

    The focused UI element is 18 HTML content Google News - Search, URL: https://news.google.com/search?q=AI.
    """

    func testPageViewKeepsContentAndIndexesAndHidesBrowserChrome() throws {
        let page = try XCTUnwrap(ComputerAppBrowserPage.compact(chromeSnapshot))
        let lines = page.components(separatedBy: "\n")
        XCTAssertEqual(lines.first, "App=com.google.Chrome (pid 37016)", "The native header must stay first")
        XCTAssertTrue(lines.contains("Page: Google News - Search"))
        XCTAssertTrue(lines.contains("URL: https://news.google.com/search?q=AI"))
        XCTAssertTrue(lines.contains("39 link [Previewing GPT-5.6 Sol: a next-generation model - OpenAI - 4 days ago]"),
                      "A truncated redirect target is unusable and is dropped; the text and index stay")
        XCTAssertTrue(lines.contains("48 link [Jev \\[2026\\] - TechCrunch - Yesterday](https://techcrunch.com/2026/09/18/jev/)"))
        XCTAssertTrue(lines.contains("50 button (disabled) Save"))
        for hidden in ["Address and search bar", "Memory usage", "37 text OpenAI", "40 text 4 days ago",
                       "More - Previewing", "More - Jev", "splitter", "menu bar", "The focused UI element"] {
            XCTAssertFalse(page.contains(hidden), hidden)
        }
        XCTAssertEqual(ComputerAppBrowserPage.pageURL(in: chromeSnapshot), "https://news.google.com/search?q=AI")
        // SEC1 item 5: the stored card drops the query; the live page keeps it (above).
        XCTAssertEqual(ComputerAppBrowserPage.cardResult(for: page),
                       "Google News - Search\nhttps://news.google.com/search?…")
        XCTAssertNil(ComputerAppBrowserPage.compact("App=com.apple.TextEdit (pid 5)\n0 window Untitled\n\t1 text area Hello"))
    }

    func testBuild293RetainedPageURLAndScrollTargetSurviveDynamicAXDecorations() throws {
        let raw = "App=com.apple.Safari (pid 101)\n1000000000 AXWindow Qwen\n\t1000000003 AXScrollArea Secondary Actions: AXScrollToVisible\n\t\t1000000004 HTML content Qwen , URL: https://huggingface.co/Qwen Secondary Actions: AXShowMenu\n\t\t\t1000000005 link View 37 collections , URL: https://huggingface.co/Qwen/collections"
        XCTAssertEqual(ComputerAppBrowserPage.pageURL(in: raw), "https://huggingface.co/Qwen")
        let page = try XCTUnwrap(ComputerAppBrowserPage.compact(raw))
        XCTAssertTrue(page.contains("1000000003 scroll area (page scroll target)"))
        XCTAssertTrue(page.contains("1000000005 link View 37 collections"))
        XCTAssertFalse(page.contains("Secondary Actions:"))
        let missing = try XCTUnwrap(ComputerAppBrowserPage.compact(raw + "\n" + OpenComputerAppNativeSession.missingTargetNotice))
        XCTAssertTrue(missing.contains("No action was performed"))
    }

    func testCommandKeyHintReachesTheModelThroughTheBrowserPageView() throws {
        let hint = try XCTUnwrap(OpenComputerAppNativeSession.commandKeyHint(
            .init(name: "press_key", argumentsJSON: Data(#"{"key":"ctrl+w"}"#.utf8))))
        let page = (0..<600).map { "\t\t\t\(1_000_000_010 + $0) link Result number \($0) with a long enough title , URL: https://example.test/r\($0)" }
        let raw = (["App=com.google.Chrome (pid 101)",
                    "[LLMmini action: dispatched press_key; key=\"ctrl+w\"; keyboard input, no AX element target. Verify the fresh application state below.]",
                    "1000000000 AXWindow Results",
                    "\t1000000003 AXScrollArea",
                    "\t\t1000000004 HTML content Results , URL: https://example.test/results"] + page
                   + ["\t\t1000000900 AXGroup sibling after the page",
                      "The focused UI element is 1000000004.",
                      "[No visible application change was observed; the intended effect is not confirmed.]",
                      hint]).joined(separator: "\n")
        XCTAssertGreaterThan(raw.utf8.count, ComputerAppBrowserPage.maximumBytes)
        let compact = try XCTUnwrap(ComputerAppBrowserPage.compact(raw))
        XCTAssertTrue(compact.contains(hint), "the hint precedes the bounded page content")
        XCTAssertTrue(compact.contains(ComputerAppBrowserPage.continuedNotice))
        XCTAssertFalse(compact.contains("sibling after the page"))
        XCTAssertLessThanOrEqual(compact.utf8.count, ComputerAppBrowserPage.maximumBytes + 1_024)
        let short = ComputerAppLiveResultScope.shortObservation(.init(text: compact, images: [], isError: false))
        XCTAssertTrue(short.contains(hint), short)
        // Without the hint the page view is unchanged.
        let without = raw.replacingOccurrences(of: "\n" + hint, with: "")
        let plain = try XCTUnwrap(ComputerAppBrowserPage.compact(without))
        func head(_ text: String) -> [String] { Array(text.components(separatedBy: "\n").prefix { !$0.hasPrefix("1000000010 ") }) }
        XCTAssertEqual(head(plain), head(compact).filter { $0 != hint })
    }

    func testOpenURLIsOfferedOnlyToBrowsersAndAcceptsOnlyWebAddresses() throws {
        XCTAssertFalse(try ComputerAppBackend.toolDefinitions(bundleIdentifier: "com.apple.TextEdit")
            .contains { $0.name == ComputerAppBrowserPolicy.openURLToolName })
        let chrome = try ComputerAppBackend.toolDefinitions(observationMode: .accessibleText,
                                                            bundleIdentifier: "com.google.Chrome")
        let open = try XCTUnwrap(chrome.first { $0.name == ComputerAppBrowserPolicy.openURLToolName })
        XCTAssertTrue(open.isMutation)
        XCTAssertTrue(open.description.contains("No prior observation is required"))
        let read = try XCTUnwrap(chrome.first { $0.name == "get_app_state" })
        XCTAssertTrue(read.description.contains("open_url"))
        XCTAssertFalse(read.description.contains("before the first action"))
        XCTAssertTrue(ComputerAppBackend.isComputerTool(open.name))
        XCTAssertFalse(ComputerAppBackend.toolNames.contains(open.name))

        XCTAssertEqual(try ComputerAppBrowserPolicy.validatedURL("news.google.com/search?q=AI").absoluteString,
                       "https://news.google.com/search?q=AI")
        for rejected in ["javascript:alert(1)", "file:///etc/hosts", "https://user:pw@example.com",
                         "https://example.com/a b", "ftp://example.com", "", "localhostx"] {
            XCTAssertThrowsError(try ComputerAppBrowserPolicy.validatedURL(rejected), rejected)
        }
    }

    func testOpenURLIsRefusedForANonBrowserGrant() async throws {
        let worker = ComputerAppTestWorker()
        let backend = try ComputerAppBackend(allowedBundleIdentifier: "com.apple.TextEdit", worker: worker,
                                             permissionState: { .init(screenCapture: true, accessibility: true) })
        _ = try await backend.execute(.init(name: "get_app_state", argumentsJSON: Data("{}".utf8)))
        do {
            _ = try await backend.execute(.init(name: ComputerAppBrowserPolicy.openURLToolName,
                                                argumentsJSON: Data(#"{"url":"https://example.com"}"#.utf8)))
            XCTFail("A non-browser grant must not navigate")
        } catch let error as ComputerAppBackendError {
            XCTAssertEqual(error.safeDiagnostic, .invalidRequest)
        }
        let requests = await worker.requests
        XCTAssertEqual(requests.map(\.name), ["get_app_state"])
    }

    func testClickCardNamesTheLinkTheModelSaw() throws {
        let page = try XCTUnwrap(ComputerAppBrowserPage.compact(chromeSnapshot))
        let click = AgentRuntime.ToolCall(name: "click", arguments: ["element_index": .string("48")])
        XCTAssertEqual(ComputerAppBrowserPage.actionDetail(for: click, previousPage: page),
                       "Jev \\[2026\\] - TechCrunch - Yesterday")
        let open = AgentRuntime.ToolCall(name: ComputerAppBrowserPolicy.openURLToolName,
                                         arguments: ["url": .string("https://www.example.com/news")])
        XCTAssertEqual(ComputerAppBrowserPage.actionDetail(for: open, previousPage: nil), "example.com/news")
    }
    func testBuild293RetainedTargetNamespaceKeepsBrowserURLProjectionAndClickLabel() throws {
        let source = """
        App=com.apple.Safari (pid 101)
        1000000000 AXWindow Example Domain
        \t1000000001 AXToolbar Browser controls
        \t1000000002 HTML content Example Domain, URL: https://example.com
        \t\t1000000003 heading Example Domain
        \t\t1000000004 link [More information](https://www.iana.org/domains/example)
        \t1000000005 AXToolbar Bookmarks
        """
        XCTAssertEqual(ComputerAppBrowserPage.pageURL(in: source), "https://example.com")
        let projected = try XCTUnwrap(ComputerAppBrowserPage.compact(source))
        XCTAssertTrue(projected.contains("Page: Example Domain"))
        XCTAssertTrue(projected.contains("URL: https://example.com"))
        XCTAssertTrue(projected.contains("1000000003 heading Example Domain"))
        XCTAssertTrue(projected.contains("1000000004 link [More information](https://www.iana.org/domains/example)"))
        XCTAssertFalse(projected.contains("Browser controls")); XCTAssertFalse(projected.contains("Bookmarks"))
        let click = AgentRuntime.ToolCall(name: "click", arguments: ["element_index": .string("1000000004")])
        XCTAssertEqual(ComputerAppBrowserPage.actionDetail(for: click, previousPage: projected), "More information")
        XCTAssertEqual(ComputerAppBrowserPage.cardResult(for: projected), "Example Domain\nhttps://example.com")
        let largest = source.replacingOccurrences(of: "1000000002 HTML", with: "9007199254740991 HTML")
        XCTAssertEqual(ComputerAppBrowserPage.pageURL(in: largest), "https://example.com")
        let unsafe = source.replacingOccurrences(of: "1000000002 HTML", with: "9007199254740992 HTML")
        XCTAssertNil(ComputerAppBrowserPage.pageURL(in: unsafe), "Indexes must remain JSON safe integers")
    }

    func testInlinePagesAreAppendedAndNeverRewritten() {
        var ledger = ComputerInlineObservationLedger()
        var messages: [Chat.Message] = [.user("task"), .assistant("", toolCalls: []), .tool("receipt", id: "a")]
        ledger.prepare(.user("Page: one\nURL: https://one.test"), sequence: 1, integratesIntoTool: false)
        ledger.materialize(into: &messages)
        XCTAssertTrue(ledger.isPlaced(1))
        XCTAssertEqual(messages.last?.content, "Page: one\nURL: https://one.test")
        messages.append(.assistant("next", toolCalls: []))
        messages.append(.tool("receipt", id: "b"))
        let earlier = messages
        ledger.prepare(.user("Page: two"), sequence: 2, integratesIntoTool: true)
        ledger.materialize(into: &messages)
        XCTAssertEqual(Array(messages.prefix(earlier.count - 1)).map(\.content),
                       Array(earlier.prefix(earlier.count - 1)).map(\.content), "Earlier messages stay byte-identical")
        XCTAssertEqual(messages.last?.content, "Page: two", "Gemma pages replace their own receipt")
        XCTAssertEqual(ledger.toolIndices, [messages.count - 1])
        ledger.materialize(into: &messages)
        XCTAssertEqual(messages.count, earlier.count, "A page is placed once")

        ledger.collapse(&messages)
        XCTAssertTrue(messages[3].content.contains("URL: https://one.test"))
        XCTAssertFalse(ledger.hasInlinedPages)
    }

    func testBuild293L6IntegratedCurrentProjectionRestoresReceiptAndKeepsOwnerLookalike() throws {
        let historical = Chat.Message.user("Page: Earlier\nURL: https://old.test\nWindow: Earlier\n1001 button OLD_NATIVE_BODY")
        let current = Chat.Message.user("Page: Current\nURL: https://current.test\nWindow: Current\n2002 button CURRENT_NATIVE_BODY")
        let oldCall = ToolCall(function: .init(name: "get_app_state", arguments: [:]), id: "l6-old")
        let currentCall = ToolCall(function: .init(name: "open_url", arguments: [
            "url": .string("https://current.test")]), id: "l6-current")
        let originalReceipt = Chat.Message.tool(AgentRuntime.ComputerAppJournal.succeeded, id: currentCall.id)
        // Exact matching text authored by the owner has no ledger provenance.
        var messages: [Chat.Message] = [historical, .assistant("", toolCalls: [oldCall]),
            .tool(AgentRuntime.ComputerAppJournal.succeeded, id: oldCall.id)]
        var ledger = ComputerInlineObservationLedger()
        ledger.prepare(historical, sequence: 1, integratesIntoTool: true)
        ledger.materialize(into: &messages)
        messages += [.assistant("", toolCalls: [currentCall]), originalReceipt]
        ledger.prepare(current, sequence: 2, integratesIntoTool: true)
        ledger.materialize(into: &messages)
        let originalContents = messages.map(\.content)

        let candidate = ledger.compactionProjection(messages, currentSequence: 2, currentObservation: nil)
        XCTAssertEqual(candidate.messages.count, messages.count)
        XCTAssertEqual(candidate.messages[0].content, historical.content,
            "Owner-authored text is never classified by an observation-looking prefix or body")
        XCTAssertFalse(candidate.messages[2].content.contains("OLD_NATIVE_BODY"))
        for metadata in ["Page: Earlier", "URL: https://old.test", "Window: Earlier"] {
            XCTAssertTrue(candidate.messages[2].content.contains(metadata))
        }
        XCTAssertEqual(candidate.messages[2].role, .tool)
        let projectedRows = DefaultMessageGenerator().generate(messages: candidate.messages)
        XCTAssertEqual(projectedRows[2]["tool_call_id"] as? String, oldCall.id)
        XCTAssertEqual(candidate.messages[4].content, originalReceipt.content)
        XCTAssertEqual(candidate.messages[4].role, originalReceipt.role)
        let originalRows = DefaultMessageGenerator().generate(messages: [originalReceipt])
        XCTAssertEqual(projectedRows[4]["tool_call_id"] as? String,
                       originalRows[0]["tool_call_id"] as? String)
        let rawCalls = try XCTUnwrap(projectedRows[3]["tool_calls"])
        let restoredCalls = try JSONDecoder().decode([ToolCall].self,
            from: JSONSerialization.data(withJSONObject: rawCalls))
        XCTAssertEqual(restoredCalls, [currentCall], "Call identity, function name and exact URL arguments remain paired")
        XCTAssertEqual(candidate.currentObservation?.role, current.role)
        XCTAssertEqual(candidate.currentObservation?.content, current.content,
            "The live page and its current element index must remain byte-identical")
        XCTAssertFalse(candidate.messages.contains { $0.content.contains("CURRENT_NATIVE_BODY") })
        XCTAssertEqual(messages.map(\.content), originalContents, "Measuring a candidate cannot mutate live history")
        XCTAssertEqual(ledger.toolIndices, [2, 4])
        XCTAssertTrue(ledger.isPlaced(2))

        var admitted = candidate.messages
        var replacementLedger = ComputerInlineObservationLedger()
        replacementLedger.prepare(candidate.currentObservation, sequence: 2, integratesIntoTool: true)
        replacementLedger.materialize(into: &admitted)
        replacementLedger.materialize(into: &admitted)
        XCTAssertEqual(admitted.count, messages.count)
        XCTAssertEqual(admitted.filter { $0.content.contains("CURRENT_NATIVE_BODY") }.count, 1)
        let admittedRows = DefaultMessageGenerator().generate(messages: admitted)
        XCTAssertEqual(admittedRows.last?["tool_call_id"] as? String, currentCall.id)
        XCTAssertEqual(replacementLedger.toolIndices, [4], "Only new transcript indexes belong to the replacement ledger")
    }

    func testBuild293L6ProjectionDoesNotResurrectPageWhenFailedNativeClearedCurrent() {
        for integratesIntoTool in [false, true] {
            let page = Chat.Message.user("Page: Expired\nURL: https://expired.test\nWindow: Expired\n4111 button EXPIRED_NATIVE_BODY")
            var messages: [Chat.Message] = [.user("Keep this owner's instruction."),
                .assistant("", toolCalls: []), .tool(AgentRuntime.ComputerAppJournal.succeeded, id: "l6-expired")]
            var ledger = ComputerInlineObservationLedger()
            ledger.prepare(page, sequence: 4, integratesIntoTool: integratesIntoTool)
            ledger.materialize(into: &messages)
            let original = messages.map(\.content)
            XCTAssertTrue(ledger.isPlaced(4))

            // A failed provider call clears context.computerObservation but
            // does not increment the last successful observation sequence.
            let candidate = ledger.compactionProjection(messages, currentSequence: nil, currentObservation: nil)
            XCTAssertNil(candidate.currentObservation, "Placed sequence alone grants no current observation authority")
            XCTAssertEqual(candidate.messages[0].content, messages[0].content)
            XCTAssertFalse(candidate.messages.contains { $0.content.contains("EXPIRED_NATIVE_BODY") })
            XCTAssertTrue(candidate.messages.contains { $0.content.contains("URL: https://expired.test") })
            XCTAssertFalse(candidate.messages.contains { $0.content.contains("4111 button") })
            XCTAssertEqual(messages.map(\.content), original)
            XCTAssertTrue(ledger.isPlaced(4), "An unselected projection does not reset the live ledger")
        }
    }

    func testBuild293L6RejectedProjectionLeavesPendingPageAndLedgerUntouched() {
        let historical = Chat.Message.user("Page: Historical\nURL: https://old.test\n51 button OLD_PENDING_BODY")
        let current = Chat.Message.user("Page: Current\nURL: https://new.test\n52 button NEW_PENDING_BODY")
        var messages: [Chat.Message] = [.user("Literal owner requirement.")]
        var ledger = ComputerInlineObservationLedger()
        ledger.prepare(historical, sequence: 1, integratesIntoTool: false)
        ledger.materialize(into: &messages)
        ledger.prepare(current, sequence: 2, integratesIntoTool: false)
        let original = messages.map(\.content)

        let rejected = ledger.compactionProjection(messages, currentSequence: 2, currentObservation: current)
        XCTAssertFalse(rejected.messages.contains { $0.content.contains("OLD_PENDING_BODY") })
        XCTAssertEqual(rejected.currentObservation?.content, current.content)
        XCTAssertEqual(messages.map(\.content), original, "A rejected measured projection never commits history")
        XCTAssertTrue(ledger.hasInlinedPages)
        XCTAssertTrue(ledger.isPlaced(1))
        XCTAssertFalse(ledger.isPlaced(2))
        XCTAssertTrue(ledger.toolIndices.isEmpty)

        ledger.materialize(into: &messages)
        XCTAssertEqual(Array(messages.prefix(original.count)).map(\.content), original)
        XCTAssertEqual(messages.last?.content, current.content, "Projection must not clear the live pending observation")
        XCTAssertTrue(ledger.isPlaced(2))
        ledger.materialize(into: &messages)
        XCTAssertEqual(messages.filter { $0.content.contains("NEW_PENDING_BODY") }.count, 1)
    }

    func testDateInstructionStatesTheRealYear() {
        let date = ISO8601DateFormatter().date(from: "2026-09-20T03:00:00Z")!
        let text = ComputerAppObservationPrompt.dateInstruction(now: date, timeZone: TimeZone(identifier: "Asia/Manila")!)
        XCTAssertTrue(text.contains("Sunday, 20 September 2026"), text)
        XCTAssertTrue(text.contains("2026-09-20"))
    }
}


private final class AppOwnedAXFixture: ComputerAppAXAccess, @unchecked Sendable {
    struct Node: Sendable {
        var parent: Int?
        var children: [Int]
        var pid: pid_t = 101
        var facts: ComputerAppAXFacts
    }
    struct State: Sendable {
        var nodes: [Int: Node]
        var window = 1
        var windowReady = true
        var focus = 2
        var actions = 0
        var sets = 0
        var keyboards: [pid_t] = []
        var transformWrites = false
        var factFailures: Set<Int> = []
        var changingWindowFrame = false
        var changingWindowTitle = false
        var windowFactReads = 0
        var calculatorKeys: [String]?
    }
    let storage: OSAllocatedUnfairLock<State>
    private let onFactRead: @Sendable () -> Void
    init(value: String = "abcdef", onFactRead: @escaping @Sendable () -> Void = {}) {
        self.onFactRead = onFactRead
        var window = ComputerAppAXFacts(); window.role = "AXWindow"; window.title = "Fixture"
        var field = ComputerAppAXFacts(); field.role = "AXTextField"; field.identifier = "field.input"; field.value = value
        field.focused = true; field.settable = true; field.enabled = true; field.frame = CGRect(x: 10, y: 20, width: 200, height: 30)
        field.selection = .init(location: 1, length: min(3, max(0, value.utf16.count - 1)))
        var button = ComputerAppAXFacts(); button.role = "AXButton"; button.identifier = "button.noop"; button.title = "No-op"; button.actions = ["AXPress"]
        storage = .init(initialState: .init(nodes: [
            1: .init(parent: nil, children: [2,3], facts: window),
            2: .init(parent: 1, children: [], facts: field),
            3: .init(parent: 1, children: [], facts: button)
        ]))
    }
    func reset() { }
    func currentWindow(_ process: ComputerAppProcessIdentity) throws -> Int {
        try storage.withLock {
            guard $0.windowReady else { throw ComputerAppBackendError.observationRequired }
            return $0.window
        }
    }
    func facts(_ handle: Int) throws -> ComputerAppAXFacts {
        onFactRead()
        return try storage.withLock { state in
            guard !state.factFailures.contains(handle), let node = state.nodes[handle] else { throw ComputerAppBackendError.observationRequired }
            var facts = node.facts
            if handle == state.window, state.changingWindowTitle {
                state.windowFactReads += 1
                facts.title = "Page loading \(state.windowFactReads)"
            }
            if handle == state.window, state.changingWindowFrame {
                state.windowFactReads += 1
                facts.frame = CGRect(x: state.windowFactReads, y: 0, width: 600, height: 400)
            }
            return facts
        }
    }
    func children(_ handle: Int) throws -> [Int] {
        try storage.withLock { guard let node = $0.nodes[handle] else { throw ComputerAppBackendError.observationRequired }; return node.children }
    }
    func parent(_ handle: Int) throws -> Int? {
        try storage.withLock { guard let node = $0.nodes[handle] else { throw ComputerAppBackendError.observationRequired }; return node.parent }
    }
    func processID(_ handle: Int) throws -> pid_t {
        try storage.withLock { guard let node = $0.nodes[handle] else { throw ComputerAppBackendError.observationRequired }; return node.pid }
    }
    func focusedElement(_ process: ComputerAppProcessIdentity) throws -> Int? { storage.withLock { $0.focus } }
    func perform(_ action: String, on handle: Int) throws {
        storage.withLock { state in
            state.actions += 1
            if var keys = state.calculatorKeys, let title = state.nodes[handle]?.facts.title {
                keys.append(title); state.calculatorKeys = keys
                let display: String
                switch keys {
                case ["1"]: display = "1"
                case ["1", "2"]: display = "12"
                case ["1", "2", "Multiply"]: display = "12×"
                case ["1", "2", "Multiply", "7"]: display = "12×7"
                case ["1", "2", "Multiply", "7", "Equals"]: display = "84"
                default: display = keys.joined(separator: ",")
                }
                state.nodes[2]?.facts.value = display
                Self.recreateCalculatorButtons(&state)
            }
        }
    }
    func useCalculator() {
        storage.withLock { state in
            state.calculatorKeys = []
            state.nodes[2]?.facts.role = "AXStaticText"; state.nodes[2]?.facts.value = "0"
            state.nodes[2]?.facts.title = "Display"; state.nodes[2]?.facts.settable = false
            Self.recreateCalculatorButtons(&state)
        }
    }
    static func recreateCalculatorButtons(_ state: inout State) {
        let next = (state.nodes.keys.max() ?? 3) + 10
        state.nodes = state.nodes.filter { $0.key <= 2 }
        var handles: [Int] = []
        for (offset, title) in ["1", "2", "Multiply", "7", "Equals"].enumerated() {
            let handle = next + offset
            var facts = ComputerAppAXFacts(); facts.role = "AXButton"; facts.title = title
            facts.identifier = "calculator." + title; facts.actions = ["AXPress"]
            state.nodes[handle] = .init(parent: 1, children: [], facts: facts)
            handles.append(handle)
        }
        state.nodes[1]?.children = [2] + (state.actions.isMultiple(of: 2) ? handles : Array(handles.reversed()))
    }
    func scroll(_ direction: String, pages: Double, in handle: Int, process: ComputerAppProcessIdentity,
                gate: ComputerAppCallGate, validate: () throws -> Void) throws {
        try gate.enterNative(validateObservation: validate)
        storage.withLock { $0.actions += 1 }
    }
    func setValue(_ value: String, on handle: Int) throws {
        storage.withLock { state in state.sets += 1; state.nodes[handle]?.facts.value = state.transformWrites ? "TRANSFORMED" : value }
    }
    func typeKeyboard(_ text: String, in handle: Int, process: ComputerAppProcessIdentity, gate: ComputerAppCallGate, validate: () throws -> Void) throws {
        try gate.enterNative(validateObservation: validate)
        try gate.checkAdmission()
        try storage.withLock { state in
            guard state.focus == handle, let old = state.nodes[handle]?.facts.value,
                  let selection = state.nodes[handle]?.facts.selection else { throw ComputerAppBackendError.observationRequired }
            state.keyboards.append(process.processID)
            if !text.isEmpty { state.nodes[handle]?.facts.value = (old as NSString).replacingCharacters(in: NSRange(location: selection.location, length: selection.length), with: text) }
        }
    }
}

final class ComputerAppOwnedTargetTests: XCTestCase {
    func testKeyboardReceiptNamesDispatchedKeyAndKeepsFreshObservation() async throws {
        let access = AppOwnedAXFixture(), backend = try backend(access)
        _ = try await backend.execute(request("get_app_state"))
        let result = try await backend.execute(request("press_key", ["key": "Return"]))
        XCTAssertTrue(result.text.contains("dispatched press_key; key=\"Return\"; keyboard input, no AX element target"), result.text)
        XCTAssertTrue(result.text.contains("ID: field.input"))
        XCTAssertTrue(process.matchesNativeHeader(result.text))
        await backend.stopAndWait()
    }

    func testUnchangedControlLetterNamesTheCommandShortcutWithoutRemapping() async throws {
        let hint = "[On macOS, Command shortcuts use Cmd, not Ctrl: for the Command shortcut press key=\"cmd+w\".]"
        let access = AppOwnedAXFixture(), backend = try backend(access)
        _ = try await backend.execute(request("get_app_state"))
        let result = try await backend.execute(request("press_key", ["key": "ctrl+w"]))
        XCTAssertTrue(result.text.contains("dispatched press_key; key=\"ctrl+w\""), result.text)
        XCTAssertTrue(result.text.contains("No visible application change was observed"), result.text)
        XCTAssertTrue(result.text.contains(hint), result.text)
        XCTAssertTrue(ComputerAppLiveResultScope.shortObservation(result).contains(hint))
        for key in ["Return", "cmd+w", "ctrl+alt+w", "ctrl+1", "ctrl+Tab"] {
            let other = try await backend.execute(request("press_key", ["key": key]))
            XCTAssertFalse(other.text.contains("Command shortcuts use Cmd"), key)
        }
        await backend.stopAndWait()

        func commandHint(_ key: String) -> String? {
            OpenComputerAppNativeSession.commandKeyHint(.init(name: "press_key", argumentsJSON: Data(#"{"key":"\#(key)"}"#.utf8)))
        }
        XCTAssertEqual(commandHint("Control+Shift+Q"), "[On macOS, Command shortcuts use Cmd, not Ctrl: for the Command shortcut press key=\"cmd+shift+q\".]")
        XCTAssertNotNil(commandHint("ctrl+q"))
        XCTAssertNil(commandHint("cmd+ctrl+q")); XCTAssertNil(commandHint("shift+q")); XCTAssertNil(commandHint("q"))
        XCTAssertNil(OpenComputerAppNativeSession.commandKeyHint(.init(name: "type_text", argumentsJSON: Data(#"{"key":"ctrl+w"}"#.utf8))))
    }

    func testChangedApplicationAfterControlLetterGetsNoCommandHint() async throws {
        let access = AppOwnedAXFixture(), indexes = ComputerAppTargetIndexes(), process = process
        let worker = OpenComputerAppWorker(processIdentity: { _ in process }, makeSession: {
            OpenComputerAppNativeSession(access: access, indexes: indexes, environment: [:], nativeOverride: { request, _ in
                // Control-A in a text field moves the caret; the field reports the change.
                if request.name == "press_key" { access.storage.withLock { $0.nodes[2]?.facts.value = "edited" } }
                return .init(text: "App=\(process.bundleIdentifier) (pid \(process.processID))", images: [], isError: false)
            })
        })
        let backend = try ComputerAppBackend(allowedBundleIdentifier: process.bundleIdentifier, worker: worker,
            observationMode: .accessibleText, permissionState: { .init(screenCapture: true, accessibility: true) })
        _ = try await backend.execute(request("get_app_state"))
        let result = try await backend.execute(request("press_key", ["key": "ctrl+a"]))
        XCTAssertTrue(result.text.contains("The application observation changed"), result.text)
        XCTAssertFalse(result.text.contains("Command shortcuts use Cmd"), result.text)
        await backend.stopAndWait()
    }

    func testPressKeyUsageNamesCloseAndQuitShortcuts() throws {
        let definitions = try ComputerAppBackend.toolDefinitions(observationMode: .accessibleText)
        let pressKey = try XCTUnwrap(definitions.first { $0.name == "press_key" })
        XCTAssertTrue(pressKey.description.contains("Cmd+W closes the window or tab; Cmd+Q quits the application."))
    }

    func testCalculatorSequenceUsesFreshIndexesAndReportsExactRecreatedTargets() async throws {
        let access = AppOwnedAXFixture(); access.useCalculator()
        let backend = try backend(access)
        var state = try await backend.execute(request("get_app_state"))
        for (title, display) in zip(["1", "2", "Multiply", "7", "Equals"], ["1", "12", "12×", "12×7", "84"]) {
            let target = try index("calculator." + title, in: state)
            // Calculator-like controls disappear between inspection and action.
            access.storage.withLock { AppOwnedAXFixture.recreateCalculatorButtons(&$0) }
            state = try await backend.execute(request("click", ["element_index": target]))
            XCTAssertTrue(state.text.contains("performed AXPress"), state.text)
            XCTAssertTrue(state.text.contains("role=AXButton; title=\"\(title)\""), state.text)
            XCTAssertTrue(state.text.contains("requested_index=\(target), recovered by unique identity"), state.text)
            XCTAssertTrue(state.text.contains("Display \(display)"), state.text)
            XCTAssertTrue(state.text.contains("use the fresh indexes below"))
        }
        XCTAssertEqual(access.storage.withLock { $0.calculatorKeys }, ["1", "2", "Multiply", "7", "Equals"])
        XCTAssertEqual(access.storage.withLock { $0.actions }, 5)
        await backend.stopAndWait()
    }

    func testCalculatorStaleIndexCannotPressAnotherRecreatedButton() async throws {
        let access = AppOwnedAXFixture(); access.useCalculator()
        let backend = try backend(access)
        let state = try await backend.execute(request("get_app_state"))
        let oldOne = try index("calculator.1", in: state)
        _ = try await backend.execute(request("click", ["element_index": oldOne]))
        let refused = try await backend.execute(request("click", ["element_index": oldOne]))
        XCTAssertTrue(refused.text.contains("No action was performed"))
        XCTAssertFalse(refused.text.contains("[LLMmini action: performed"))
        XCTAssertEqual(access.storage.withLock { $0.calculatorKeys }, ["1"])
        await backend.stopAndWait()
    }
    func testBuild293StopDuringNativeObservationEndsTheWalkAndClearsPartialTargets() async throws {
        let gateSlot = OSAllocatedUnfairLock<ComputerAppCallGate?>(initialState: nil)
        let factReads = OSAllocatedUnfairLock<Int>(initialState: 0)
        let access = AppOwnedAXFixture(onFactRead: {
            let count = factReads.withLock { $0 += 1; return $0 }
            if count == 4 { gateSlot.withLock { $0 }?.cancel() }
        })
        let process = process
        let indexes = ComputerAppTargetIndexes()
        let worker = OpenComputerAppWorker(processIdentity: { _ in process }, makeSession: {
            OpenComputerAppNativeSession(access: access, indexes: indexes, nativeOverride: { _, gate in
                gateSlot.withLock { $0 = gate }
                return .init(text: "App=\(process.bundleIdentifier) (pid \(process.processID))", images: [], isError: false)
            })
        })
        let backend = try ComputerAppBackend(allowedBundleIdentifier: process.bundleIdentifier, worker: worker,
            observationMode: .accessibleText, permissionState: { .init(screenCapture: true, accessibility: true) })
        do {
            _ = try await backend.execute(request("get_app_state"))
            XCTFail("A cancelled partial observation must not publish targets")
        } catch let error as ComputerAppBackendError {
            XCTAssertEqual(error, .stopped)
            XCTAssertFalse(error.mutationOutcomeUnknown)
        }
        await backend.stopAndWait()
        XCTAssertEqual(factReads.withLock { $0 }, 4, "No additional AX facts are read after the current call returns")
        XCTAssertEqual(access.storage.withLock { $0.actions }, 0)
    }

    func testBuild293CancelledObservationDoesNotReadAXOrPublishTargets() async throws {
        let access = AppOwnedAXFixture()
        let process = process
        let cancelled = await Task.detached { () -> Bool in
            withUnsafeCurrentTask { $0?.cancel() }
            do {
                _ = try ComputerAppAXTargets(access: access).observe(process)
                return false
            } catch is CancellationError { return true }
            catch { return false }
        }.value
        XCTAssertTrue(cancelled, "An app-owned observation must stop before AX calls after cancellation")
    }

    private let process = ComputerAppProcessIdentity(bundleIdentifier: "com.example.AXFixture", processID: 101,
        startSeconds: 1, startMicroseconds: 0, executablePath: "/Fixture.app/Contents/MacOS/Fixture")
    private func backend(_ access: AppOwnedAXFixture, environment: [String: String] = [:], nativeCalls: OSAllocatedUnfairLock<Int> = .init(initialState: 0)) throws -> ComputerAppBackend {
        let process = process, indexes = ComputerAppTargetIndexes()
        let worker = OpenComputerAppWorker(processIdentity: { _ in process }, makeSession: {
            OpenComputerAppNativeSession(access: access, indexes: indexes, environment: environment, nativeOverride: { _, _ in
                nativeCalls.withLock { $0 += 1 }
                return .init(text: "App=\(process.bundleIdentifier) (pid \(process.processID))", images: [], isError: false)
            })
        })
        return try ComputerAppBackend(allowedBundleIdentifier: process.bundleIdentifier, worker: worker,
            observationMode: .accessibleText, permissionState: { .init(screenCapture: true, accessibility: true) })
    }
    private func request(_ name: String, _ fields: [String: Any] = [:]) throws -> ComputerAppRequest {
        .init(name: name, argumentsJSON: try JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys]))
    }
    private func index(_ id: String, in response: ComputerAppResponse) throws -> Int {
        let line = try XCTUnwrap(response.text.split(separator: "\n").first { $0.contains("ID: " + id) })
        return try XCTUnwrap(Int(try XCTUnwrap(line.split(whereSeparator: \.isWhitespace).first)))
    }
    func testBuild293IndexedActionsAcceptDynamicFactsOnTheSameIdentity() async throws {
        for tool in ["scroll", "click"] {
            let access = AppOwnedAXFixture(), backend = try backend(access)
            access.storage.withLock { $0.nodes[3]?.facts.actions += ["AXScrollDownByPage"] }
            let state = try await backend.execute(request("get_app_state")), target = try index("button.noop", in: state)
            access.storage.withLock {
                $0.nodes[3]?.facts.frame = CGRect(x: 20, y: 40, width: 500, height: 2400)
                $0.nodes[3]?.facts.value = "lazy content / scroll position changed"
                $0.nodes[3]?.facts.focused = true
                $0.nodes[1]?.facts.frame = CGRect(x: 30, y: 50, width: 900, height: 700)
            }
            var fields: [String: Any] = ["element_index": target]
            if tool == "scroll" { fields["direction"] = "down"; fields["pages"] = 1 }
            _ = try await backend.execute(request(tool, fields))
            XCTAssertEqual(access.storage.withLock { $0.actions }, 1)
            await backend.stopAndWait()
        }
    }

    func testBuild293ScrollbarPositionUsesOneViewportAndHandlesEndsAndInvalidGeometry() throws {
        XCTAssertEqual(try XCTUnwrap(ComputerAppScrollPosition.destination(current: 0, viewport: 960,
            content: 3961, pages: 1, forward: true)), 960.0 / 3001, accuracy: 0.000001)
        XCTAssertEqual(ComputerAppScrollPosition.destination(current: 0.95, viewport: 960, content: 3961, pages: 1, forward: true), 1)
        XCTAssertEqual(ComputerAppScrollPosition.destination(current: 0.1, viewport: 960, content: 3961, pages: 1, forward: false), 0)
        XCTAssertEqual(ComputerAppScrollPosition.destination(current: 0, viewport: 960, content: 960, pages: 1, forward: true), 0)
        for invalid in [Double.nan, .infinity, -1, 2] {
            XCTAssertNil(ComputerAppScrollPosition.destination(current: invalid, viewport: 960, content: 3961, pages: 1, forward: true))
        }
        XCTAssertNil(ComputerAppScrollPosition.destination(current: 0, viewport: 0, content: 3961, pages: 1, forward: true))
    }

    func testBuild293UnadvertisedScrollUsesTheCurrentRetainedTarget() async throws {
        let access = AppOwnedAXFixture(), backend = try backend(access)
        access.storage.withLock { $0.nodes[3]?.facts.actions = [] }
        let state = try await backend.execute(request("get_app_state")), target = try index("button.noop", in: state)
        _ = try await backend.execute(request("scroll", ["element_index": target, "direction": "down", "pages": 1]))
        XCTAssertEqual(access.storage.withLock { $0.actions }, 1)
        await backend.stopAndWait()
    }

    func testScrollOfSeveralPagesScrollsOnePageSaysSoAndArgumentRefusalsKeepTheObservation() async throws {
        let access = AppOwnedAXFixture(), backend = try backend(access)
        access.storage.withLock { $0.nodes[3]?.facts.actions = [] }
        let state = try await backend.execute(request("get_app_state")), target = try index("button.noop", in: state)
        // One whole page per call; "Down" is down. The result says what happened.
        let several = try await backend.execute(request("scroll", ["element_index": target, "direction": " Down", "pages": 3]))
        XCTAssertEqual(access.storage.withLock { $0.actions }, 1)
        let lines = several.text.components(separatedBy: "\n")
        XCTAssertTrue(process.matchesNativeHeader(several.text))
        XCTAssertEqual(lines.dropFirst().first, "[LLMmini: scroll does one page per call. pages=3 was requested and one page was scrolled; call scroll again for the next page.]")
        XCTAssertTrue(several.text.contains("performed scroll down"), several.text)
        // pages = 1 is unchanged and carries no note.
        var current = try index("button.noop", in: several)
        let one = try await backend.execute(request("scroll", ["element_index": current, "direction": "down", "pages": 1]))
        XCTAssertEqual(access.storage.withLock { $0.actions }, 2)
        XCTAssertFalse(one.text.contains("one page per call"), one.text)
        current = try index("button.noop", in: one)
        // A request that cannot be mapped is refused before the worker, so the
        // observation stays current and the corrected call needs no new read.
        for (fields, reason) in [
            (["element_index": current, "direction": "down", "pages": 0.5] as [String: Any], ComputerAppArgumentRefusal.Reason.pages),
            (["element_index": current, "direction": "down", "pages": -1], .pages),
            (["element_index": current, "direction": "down", "pages": 11], .pages),
            (["element_index": current, "direction": "downward"], .direction),
        ] {
            do { _ = try await backend.execute(request("scroll", fields)); XCTFail("Expected refusal for \(fields)") }
            catch let error as ComputerAppBackendError {
                XCTAssertEqual(error, .invalidRequest(reason.text))
                XCTAssertEqual(error.ownerDiagnostic.stage, .argumentValidation)
            }
        }
        XCTAssertEqual(access.storage.withLock { $0.actions }, 2)
        let corrected = try await backend.execute(request("scroll", ["element_index": current, "direction": "up"]))
        XCTAssertTrue(corrected.text.contains("performed scroll up"), corrected.text)
        XCTAssertEqual(access.storage.withLock { $0.actions }, 3)
        await backend.stopAndWait()
    }

    func testBuild293ReplacedHandleWithUniqueSameIdentityIsRecoveredOnce() async throws {
        let access = AppOwnedAXFixture(), backend = try backend(access)
        let initial = try await backend.execute(request("get_app_state")), target = try index("button.noop", in: initial)
        access.storage.withLock {
            $0.nodes[9] = $0.nodes.removeValue(forKey: 3)
            $0.nodes[1]?.children = [2,9]
        }
        let result = try await backend.execute(request("click", ["element_index": target]))
        XCTAssertFalse(result.isError); XCTAssertFalse(result.text.contains("Element no longer exists"))
        XCTAssertEqual(access.storage.withLock { $0.actions }, 1)
        await backend.stopAndWait()
    }

    func testBuild293MissingOrAmbiguousIdentityReturnsCurrentStateWithoutAnAction() async throws {
        for ambiguous in [false, true] {
            let access = AppOwnedAXFixture(), backend = try backend(access)
            let initial = try await backend.execute(request("get_app_state")), target = try index("button.noop", in: initial)
            access.storage.withLock {
                let old = $0.nodes.removeValue(forKey: 3)!
                $0.nodes[1]?.children = [2]
                if ambiguous {
                    $0.nodes[9] = old; $0.nodes[10] = old
                    $0.nodes[1]?.children += [9,10]
                }
            }
            let result = try await backend.execute(request("click", ["element_index": target]))
            XCTAssertFalse(result.isError)
            XCTAssertTrue(result.text.contains("Element no longer exists"))
            XCTAssertTrue(result.text.contains("No action was performed"))
            XCTAssertTrue(result.text.contains("field.input"), "Return the fresh current state to the model")
            XCTAssertEqual(access.storage.withLock { $0.actions }, 0)
            await backend.stopAndWait()
        }
    }

    func testBuild293RepeatedOldClicksAfterNavigationReturnCurrentStateWithoutActing() async throws {
        let access = AppOwnedAXFixture(), backend = try backend(access)
        let initial = try await backend.execute(request("get_app_state")), old = try index("button.noop", in: initial)
        _ = try await backend.execute(request("click", ["element_index": old]))
        var current: ComputerAppResponse?
        for _ in 0..<2 {
            let result = try await backend.execute(request("click", ["element_index": old]))
            current = result
            XCTAssertFalse(result.isError)
            XCTAssertTrue(result.text.contains("Element no longer exists"))
            XCTAssertTrue(result.text.contains("No action was performed"))
            XCTAssertTrue(result.text.contains("field.input"))
            XCTAssertEqual(access.storage.withLock { $0.actions }, 1)
        }
        _ = try await backend.execute(request("click", ["element_index": try index("button.noop", in: XCTUnwrap(current))]))
        XCTAssertEqual(access.storage.withLock { $0.actions }, 2)
        await backend.stopAndWait()
    }

    func testReplaceAppendKeyboardSelectionAndEmptyReplaceUseTheExactField() async throws {
        let access = AppOwnedAXFixture(), native = OSAllocatedUnfairLock(initialState: 0), backend = try backend(access, nativeCalls: native)
        var state = try await backend.execute(request("get_app_state"))
        XCTAssertTrue(state.images.isEmpty); XCTAssertEqual(native.withLock { $0 }, 1, "Text observations still prepare native accessibility; images stay omitted")
        var field = try index("field.input", in: state)
        state = try await backend.execute(request("set_value", ["element_index": field, "value": "ABC"]))
        XCTAssertTrue(state.text.contains("Exact resulting field value confirmed"))
        XCTAssertEqual(access.storage.withLock { $0.nodes[2]?.facts.value }, "ABC")
        field = try index("field.input", in: state)
        state = try await backend.execute(request("type_text", ["element_index": field, "text": "\u{0411}\u{1F642}", "mode": "append"]))
        XCTAssertEqual(access.storage.withLock { $0.nodes[2]?.facts.value }, "ABC\u{0411}\u{1F642}")
        access.storage.withLock { $0.nodes[2]?.facts.selection = .init(location: 1, length: 2) }
        state = try await backend.execute(request("get_app_state"))
        field = try index("field.input", in: state)
        state = try await backend.execute(request("type_text", ["element_index": field, "text": "\u{1F642}", "mode": "keyboard"]))
        XCTAssertEqual(access.storage.withLock { $0.nodes[2]?.facts.value }, "A\u{1F642}\u{0411}\u{1F642}")
        XCTAssertEqual(access.storage.withLock { $0.keyboards }, [101])
        XCTAssertEqual(access.storage.withLock { $0.sets }, 2, "Keyboard mode never substitutes an AX whole-value write")
        field = try index("field.input", in: state)
        state = try await backend.execute(request("set_value", ["element_index": field, "value": ""]))
        XCTAssertEqual(access.storage.withLock { $0.nodes[2]?.facts.value }, "")
        XCTAssertTrue(state.text.contains("Exact resulting field value confirmed")); XCTAssertEqual(native.withLock { $0 }, 2, "Both explicit text observations prepare native accessibility")
        await backend.stopAndWait()
    }
    func testAppendUsesTheFullValueRatherThanItsVisibleExcerpt() async throws {
        let original = String(repeating: "x", count: 4_000), access = AppOwnedAXFixture(value: String(repeating: "x", count: 4_000))
        let backend = try backend(access), state = try await backend.execute(request("get_app_state"))
        let field = try index("field.input", in: state)
        _ = try await backend.execute(request("type_text", ["element_index": field, "text": "END", "mode": "append"]))
        XCTAssertEqual(access.storage.withLock { $0.nodes[2]?.facts.value }, original + "END")
        await backend.stopAndWait()
    }
    func testRemovedReplacedReparentedAndChangedTargetsRefuseBeforeNativeEntry() async throws {
        for change in 0..<7 {
            let access = AppOwnedAXFixture(), backend = try backend(access)
            let initial = try await backend.execute(request("get_app_state")), field = try index("field.input", in: initial)
            access.storage.withLock { state in
                switch change {
                case 0: state.nodes[2] = nil; state.nodes[1]?.children = [3]
                case 1:
                    state.nodes[9] = state.nodes[2]; state.nodes[1]?.children = [9,3] // identical facts, different handle; old handle still answers reads
                case 2:
                    state.nodes[3]?.children = [2]; state.nodes[2]?.parent = 3; state.nodes[1]?.children = [3]
                case 3: state.nodes[2]?.facts.frame?.origin.x += 1
                case 4: state.nodes[2]?.pid = 202
                case 5: state.window = 9
                default: state.nodes[2]?.facts.value = "Changed by another actor"
                }
            }
            do {
                _ = try await backend.execute(request("set_value", ["element_index": field, "value": "NO"]))
                XCTFail("A stale target cannot be reinterpreted as another control")
            } catch let error as ComputerAppBackendError {
                XCTAssertEqual(error, .observationRequired); XCTAssertFalse(error.mutationOutcomeUnknown)
            }
            XCTAssertEqual(access.storage.withLock { $0.sets }, 0)
            let stopped = await backend.isStopped; XCTAssertFalse(stopped, "Pre-entry stale refusal keeps observation recovery available")
            await backend.stopAndWait()
        }
    }
    func testOldIndexesNeverAliasNewTargetsAfterRefreshOrCacheReset() async throws {
        let access = AppOwnedAXFixture(), backend = try backend(access)
        let first = try await backend.execute(request("get_app_state")), old = try index("field.input", in: first)
        let second = try await backend.execute(request("get_app_state")), new = try index("field.input", in: second)
        XCTAssertNotEqual(old, new)
        do { _ = try await backend.execute(request("set_value", ["element_index": old, "value": "NO"])); XCTFail("Old index") }
        catch let error as ComputerAppBackendError { XCTAssertEqual(error, .observationRequired) }
        let third = try await backend.execute(request("get_app_state")), renewed = try index("field.input", in: third)
        XCTAssertNotEqual(renewed, old); XCTAssertNotEqual(renewed, new)
        XCTAssertEqual(access.storage.withLock { $0.sets }, 0)
        await backend.stopAndWait()
    }
    func testTransformedWriteAndNoOpActivationReportOnlyObservedEffects() async throws {
        let access = AppOwnedAXFixture(), backend = try backend(access)
        access.storage.withLock { $0.transformWrites = true }
        var state = try await backend.execute(request("get_app_state")), field = try index("field.input", in: state)
        state = try await backend.execute(request("set_value", ["element_index": field, "value": "WANTED"]))
        XCTAssertTrue(state.text.contains("expected field value was not confirmed"))
        field = try index("button.noop", in: state)
        state = try await backend.execute(request("click", ["element_index": field]))
        XCTAssertTrue(state.text.contains("No visible application change was observed"))
        XCTAssertEqual(access.storage.withLock { $0.actions }, 1)
        await backend.stopAndWait()
    }
    func testGlobalPointerFallbackSettingRefusesBeforeEffectsAndDoesNotBroadenAuthority() async throws {
        let access = AppOwnedAXFixture(), backend = try backend(access, environment: ["OPEN_COMPUTER_USE_ALLOW_GLOBAL_POINTER_FALLBACKS": "1"])
        let state = try await backend.execute(request("get_app_state")), button = try index("button.noop", in: state)
        do { _ = try await backend.execute(request("click", ["element_index": button])); XCTFail("Global fallback cannot be inherited") }
        catch let error as ComputerAppBackendError { XCTAssertEqual(error.safeDiagnostic, .unsafePointerConfiguration); XCTAssertFalse(error.mutationOutcomeUnknown) }
        XCTAssertEqual(access.storage.withLock { $0.actions }, 0)
        for name in ["click", "drag", "scroll"] { XCTAssertThrowsError(try ComputerAppPointerPolicy.validate(tool: name, globalFallbackEnabled: true)) }
        XCTAssertNoThrow(try ComputerAppPointerPolicy.validate(tool: "type_text", globalFallbackEnabled: true))
        await backend.stopAndWait()
    }
    func testLegacyStringIndexesAreNormalizedAndUnsupportedButtonsNeverActivate() async throws {
        let access = AppOwnedAXFixture(), backend = try backend(access)
        var state = try await backend.execute(request("get_app_state"))
        let field = try index("field.input", in: state)
        state = try await backend.execute(request("set_value", ["element_index": String(field), "value": "legacy"]))
        XCTAssertEqual(access.storage.withLock { $0.nodes[2]?.facts.value }, "legacy")
        let button = try index("button.noop", in: state)
        for buttonName in ["right", "middle"] {
            do { _ = try await backend.execute(request("click", ["element_index": button, "mouse_button": buttonName])); XCTFail("Unsupported button") }
            catch let error as ComputerAppBackendError { XCTAssertFalse(error.mutationOutcomeUnknown) }
        }
        XCTAssertEqual(access.storage.withLock { $0.actions }, 0)
        for raw in ["true", "YES", " On ", "1", "\nTrUe\t"] { XCTAssertTrue(ComputerAppPointerPolicy.enabled(raw)) }
        for raw in ["false", "0", "", "no"] { XCTAssertFalse(ComputerAppPointerPolicy.enabled(raw)) }
        await backend.stopAndWait()
    }
    func testSameWindowMoveOrResizeRefusesCoordinateActionBeforeEntry() throws {
        let access = AppOwnedAXFixture(), targets = ComputerAppAXTargets(access: access)
        access.storage.withLock { $0.nodes[1]?.facts.frame = CGRect(x: 1, y: 2, width: 600, height: 400) }
        _ = try targets.observe(process)
        access.storage.withLock { $0.nodes[1]?.facts.frame?.origin.x += 20 }
        XCTAssertThrowsError(try targets.prepare(request("click", ["x": 10, "y": 20]), process: process))
        _ = try targets.observe(process)
        access.storage.withLock { $0.nodes[1]?.facts.frame?.size.width += 20 }
        XCTAssertThrowsError(try targets.prepare(request("drag", ["from_x": 10, "from_y": 10, "to_x": 50, "to_y": 50]), process: process))
        XCTAssertEqual(access.storage.withLock { $0.actions }, 0)
    }
    func testFinalStaleCheckRemainsPreEntryAndIndexedScrollNeverChangesRequestedAmount() throws {
        let access = AppOwnedAXFixture(), targets = ComputerAppAXTargets(access: access)
        access.storage.withLock { $0.nodes[3]?.facts.actions.append("AXScrollDownByPage") }
        let observation = try targets.observe(process)
        let state = ComputerAppResponse(text: observation.text, images: [], isError: false)
        let button = try index("button.noop", in: state)
        for pages in [0.5, 2.0, 10.0] {
            XCTAssertThrowsError(try targets.prepare(request("scroll", ["element_index": button, "direction": "down", "pages": pages]), process: process))
        }
        let prepared = try XCTUnwrap(targets.prepare(request("click", ["element_index": button]), process: process))
        try targets.validate(prepared)
        access.storage.withLock { $0.nodes[3]?.facts.title = "Changed after worker check" }
        let gate = ComputerAppCallGate(permissionState: { .init(screenCapture: true, accessibility: true) }, proof: nil)
        XCTAssertThrowsError(try targets.perform(prepared, gate: gate))
        XCTAssertFalse(gate.hasEnteredNative); XCTAssertEqual(access.storage.withLock { $0.actions }, 0)
    }
    func testDeepWebContentAndBroadTreesProduceBoundedCurrentTargets() throws {
        let access = AppOwnedAXFixture(), targets = ComputerAppAXTargets(access: access)
        access.storage.withLock { state in
            state.nodes[1]?.children = [10]
            for i in 10...45 {
                var facts = ComputerAppAXFacts(); facts.role = i == 45 ? "AXWebArea" : "AXGroup"
                if i == 45 { facts.title = "Deep web content" }
                state.nodes[i] = .init(parent: i == 10 ? 1 : i - 1, children: i == 45 ? [] : [i+1], facts: facts)
            }
        }
        XCTAssertTrue(try targets.observe(process).text.contains("Deep web content"))
        access.storage.withLock { state in
            state.nodes[1]?.children = Array(100...2_000)
            for i in 100...2_000 { state.nodes[i] = .init(parent: 1, children: [], facts: ComputerAppAXFacts()) }
        }
        let broad = try targets.observe(process)
        XCTAssertLessThanOrEqual(broad.text.utf8.count, ComputerAppBackend.maxTextBytes)
        XCTAssertTrue(broad.text.contains("omitted"))
    }
    func testBuild293BrowserNodesWithoutReadableRolesOrMembershipAreOmittedIndividually() throws {
        let access = AppOwnedAXFixture(), targets = ComputerAppAXTargets(access: access)
        access.storage.withLock { state in
            state.nodes[1]?.children = [2, 4, 5, 3]
            var missingRole = ComputerAppAXFacts(); missingRole.role = ""; missingRole.title = "Unreadable web node"
            state.nodes[4] = .init(parent: 1, children: [], facts: missingRole)
            state.factFailures.insert(4) // System AX facts throws when AXRole cannot be read.
            state.nodes[5] = .init(parent: 1, children: [], pid: 999, facts: ComputerAppAXFacts())
        }
        let observed = try targets.observe(process)
        XCTAssertTrue(observed.text.contains("ID: field.input"))
        XCTAssertTrue(observed.text.contains("ID: button.noop"))
        XCTAssertFalse(observed.text.contains("Unreadable web node"))
        XCTAssertTrue(observed.text.contains("omitted"))
        let state = ComputerAppResponse(text: observed.text, images: [], isError: false)
        let field = try index("field.input", in: state)
        XCTAssertNoThrow(try targets.prepare(request("set_value", ["element_index": field, "value": "Current"]), process: process))
    }
    func testBuild293WindowGeometryCannotChangeBetweenNativeCaptureAndRetainedTraversal() throws {
        let access = AppOwnedAXFixture(), targets = ComputerAppAXTargets(access: access)
        access.storage.withLock { $0.changingWindowFrame = true }
        XCTAssertThrowsError(try targets.observe(process)) {
            XCTAssertEqual($0 as? ComputerAppBackendError, .observationRequired)
        }
        XCTAssertThrowsError(try targets.prepare(request("click", ["x": 10, "y": 10]), process: process))
        XCTAssertEqual(access.storage.withLock { $0.actions }, 0)
    }
    func testBuild293ChangingBrowserWindowTitleDoesNotInvalidateTheSameCurrentTarget() throws {
        let access = AppOwnedAXFixture(), targets = ComputerAppAXTargets(access: access)
        access.storage.withLock { $0.changingWindowTitle = true }
        let observed = try targets.observe(process)
        let state = ComputerAppResponse(text: observed.text, images: [], isError: false)
        let button = try index("button.noop", in: state)
        let prepared = try XCTUnwrap(targets.prepare(request("click", ["element_index": button]), process: process))
        XCTAssertNoThrow(try targets.validate(prepared))
        let gate = ComputerAppCallGate(permissionState: { .init(screenCapture: true, accessibility: true) }, proof: nil)
        XCTAssertTrue(try targets.perform(prepared, gate: gate))
        XCTAssertEqual(access.storage.withLock { $0.actions }, 1)
    }
    func testBuild293RecordedSafariNonreciprocalWebGroupDoesNotDiscardTheWindow() throws {
        let access = AppOwnedAXFixture(), targets = ComputerAppAXTargets(access: access)
        access.storage.withLock { state in
            // Sanitized live shape from session-g-probe/live-red-safari-exact.log:
            // a nested web group reports the window as AXParent, while that
            // window's AXChildren contains only its six immediate containers.
            state.nodes[1]?.facts.title = "Start Page"
            state.nodes[1]?.facts.subrole = "AXStandardWindow"
            state.nodes[1]?.facts.frame = CGRect(x: 17, y: 49, width: 1_488, height: 1_296)
            state.nodes[1]?.children = [4, 5, 6, 7, 8, 9]
            for handle in 4...9 {
                var facts = ComputerAppAXFacts(); facts.role = "AXGroup"
                state.nodes[handle] = .init(parent: 1, children: [], facts: facts)
            }
            state.nodes[4]?.children = [104]
            var webGroup = ComputerAppAXFacts(); webGroup.role = "AXGroup"
            webGroup.frame = CGRect(x: 82, y: 68, width: 14, height: 14)
            state.nodes[104] = .init(parent: 1, children: [], facts: webGroup)
            state.nodes[5]?.children = [2]; state.nodes[2]?.parent = 5
            state.nodes[6]?.children = [3]; state.nodes[3]?.parent = 6
        }
        let observation = try targets.observe(process)
        XCTAssertTrue(observation.text.contains("Start Page"))
        XCTAssertTrue(observation.text.contains("ID: field.input"))
        XCTAssertTrue(observation.text.contains("ID: button.noop"))
        XCTAssertTrue(observation.text.contains("omitted"))
        XCTAssertFalse(observation.facts.contains { $0.role == "AXGroup" && $0.frame == CGRect(x: 82, y: 68, width: 14, height: 14) })
        let current = ComputerAppResponse(text: observation.text, images: [], isError: false)
        let prepared = try XCTUnwrap(targets.prepare(request("click", ["element_index": index("button.noop", in: current)]), process: process))
        let gate = ComputerAppCallGate(permissionState: { .init(screenCapture: true, accessibility: true) }, proof: nil)
        XCTAssertTrue(try targets.perform(prepared, gate: gate))
        XCTAssertEqual(access.storage.withLock { $0.actions }, 1)
    }
    func testClockCannotBypassFinalInstructionLimit() throws {
        let fitting = String(repeating: "x", count: ChatContentPolicy.maxInstructionsBytes)
        XCTAssertNoThrow(try ComputerAppRunClock.validateAssembledSystem(fitting))
        var state = AgentRuntime.AgentState(task: "Tomorrow")
        let clock = ComputerAppRunClock.freeze(&state, now: Date(timeIntervalSince1970: 1_792_400_000))
        XCTAssertThrowsError(try ComputerAppRunClock.validateAssembledSystem(fitting + "\n\n" + clock))
    }
    func testComputerClockSurvivesCodableResumeAndTimeZoneChangesWithoutChangingHistory() throws {
        var state = AgentRuntime.AgentState(task: "Tomorrow: exact original task")
        let first = ComputerAppRunClock.freeze(&state, now: Date(timeIntervalSince1970: 1_792_400_000), timeZone: TimeZone(identifier: "Asia/Manila")!)
        var reopened = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(state))
        let before = reopened
        let after = ComputerAppRunClock.freeze(&reopened, now: Date(timeIntervalSince1970: 1_792_600_000), timeZone: TimeZone(secondsFromGMT: 0)!)
        XCTAssertEqual(after, first); XCTAssertEqual(reopened, before); XCTAssertEqual(reopened.task, "Tomorrow: exact original task")
        var new = AgentRuntime.AgentState(task: "New task")
        XCTAssertNotEqual(ComputerAppRunClock.freeze(&new, now: Date(timeIntervalSince1970: 1_792_600_000), timeZone: TimeZone(secondsFromGMT: 0)!), first)
    }
}


final class ComputerAppNativeFallbackTests: XCTestCase {
    private let process = ComputerAppProcessIdentity(bundleIdentifier: "com.apple.Safari", processID: 101,
        startSeconds: 1, startMicroseconds: 0, executablePath: "/Fixture.app/Contents/MacOS/Fixture")
    private final class Script: @unchecked Sendable {
        struct State: Sendable {
            var calls: [ComputerAppRequest] = []
            var current: String
            var afterAction: String?
            var readError = false
        }
        let storage: OSAllocatedUnfairLock<State>
        init(_ text: String) { storage = .init(initialState: .init(current: text)) }
        func respond(_ request: ComputerAppRequest, gate: ComputerAppCallGate) -> ComputerAppResponse {
            XCTAssertTrue(gate.hasEnteredNative)
            return storage.withLock { state in
                state.calls.append(request)
                if request.name == "get_app_state", state.readError {
                    return .init(text: "Native Safari snapshot is temporarily unavailable.", images: [], isError: true)
                }
                if request.name != "get_app_state", let next = state.afterAction { state.current = next }
                return .init(text: state.current, images: [], isError: false)
            }
        }
    }
    private var snapshot: String { "App=\(process.bundleIdentifier) (pid \(process.processID))\n0 window Start Page\n\t4 link More information https://example.com\n\t7 text field (focused, settable) ID: native.field Value: before" }
    private func backend(_ access: AppOwnedAXFixture, _ script: Script) throws -> ComputerAppBackend {
        let process = process, indexes = ComputerAppTargetIndexes()
        let worker = OpenComputerAppWorker(processIdentity: { _ in process }, makeSession: {
            OpenComputerAppNativeSession(access: access, indexes: indexes,
                nativeOverride: { request, gate in script.respond(request, gate: gate) })
        })
        return try ComputerAppBackend(allowedBundleIdentifier: process.bundleIdentifier, worker: worker,
            observationMode: .accessibleText, permissionState: { .init(screenCapture: true, accessibility: true) })
    }
    private func request(_ name: String, _ fields: [String: Any] = [:]) throws -> ComputerAppRequest {
        .init(name: name, argumentsJSON: try JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys]))
    }
    private func fields(_ request: ComputerAppRequest) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: request.argumentsJSON) as? [String: Any])
    }
    @MainActor
    func testBuild293PublishedNativeIndexesSurviveProviderProjectionAndEveryActionResult() async throws {
        for firstURL in [false, true] {
            let access = AppOwnedAXFixture()
            access.storage.withLock { $0.windowReady = false }
            let initial = "App=com.apple.Safari (pid 101)\n0 standard window Qwen\n\t4 HTML content Qwen, URL: https://huggingface.co/Qwen\n\t\t7 heading Qwen\n\t\t12 link [Qwen/Example](https://huggingface.co/Qwen/Example)"
            let afterScroll = initial.replacingOccurrences(of: "12 link", with: "22 link")
            let afterClick = "App=com.apple.Safari (pid 101)\n0 standard window Model\n\t4 HTML content Model, URL: https://huggingface.co/Qwen/Example\n\t\t35 link [Model card](https://huggingface.co/Qwen/Example)"
            let script = Script(initial), backend = try backend(access, script)
            var current: ComputerAppResponse?
            let provider = try ComputerAppToolProvider(backend: backend, applicationName: "Safari fixture",
                onEvent: { _, _, _, _ in }, onObservation: { current = $0 })
            let context = AgentRuntime.ToolExecutionContext(taskID: UUID())
            let start = try await provider.execute(.init(name: firstURL ? "open_url" : "get_app_state",
                arguments: firstURL ? ["url": .string("https://huggingface.co/Qwen")] : [:]), context: context)
            XCTAssertNil(start.error)
            XCTAssertTrue(try XCTUnwrap(current).text.contains("7 heading Qwen"))
            XCTAssertTrue(try XCTUnwrap(current).text.contains("[Native application snapshot:"))
            script.storage.withLock { $0.afterAction = afterScroll }
            let scroll = try await provider.execute(.init(name: "scroll", arguments: ["element_index": .int(7), "direction": .string("down"), "pages": .int(1)]), context: context)
            XCTAssertNil(scroll.error)
            XCTAssertTrue(try XCTUnwrap(current).text.contains("22 link"))
            script.storage.withLock { $0.afterAction = afterClick }
            let click = try await provider.execute(.init(name: "click", arguments: ["element_index": .int(22)]), context: context)
            XCTAssertNil(click.error)
            XCTAssertTrue(try XCTUnwrap(current).text.contains("35 link"))
            // A successful action itself establishes the next current observation.
            let next = try await provider.execute(.init(name: "click", arguments: ["element_index": .string("35")]), context: context)
            XCTAssertNil(next.error)
            XCTAssertEqual(script.storage.withLock { $0.calls.map(\.name) }, [firstURL ? "open_url" : "get_app_state", "scroll", "click", "click"])
            await backend.stopAndWait()
        }
    }

    func testBuild293FirstBrowserURLNeedsNoObservationAndPublishesCurrentTargets() async throws {
        let access = AppOwnedAXFixture(), script = Script(snapshot)
        access.storage.withLock { $0.windowReady = false }
        script.storage.withLock { $0.afterAction = "App=com.apple.Safari (pid 101)\n0 window Example Domain\n\t12 link Learn more https://www.iana.org/help/example-domains" }
        let backend = try backend(access, script)
        let result = try await backend.execute(request("open_url", ["url": "https://example.com"]))
        XCTAssertFalse(result.isError)
        XCTAssertTrue(result.text.contains("Example Domain"))
        XCTAssertEqual(script.storage.withLock { $0.calls.map(\.name) }, ["open_url"],
                       "URL navigation is the first native action, without a preparatory read")
        _ = try await backend.execute(request("click", ["element_index": 12]))
        XCTAssertEqual(script.storage.withLock { $0.calls.map(\.name) }, ["open_url", "click"],
                       "The navigation result supplies the current native target indexes")
        await backend.stopAndWait()
    }

    func testBuild293FirstElementAndKeyboardActionsStillRequireObservation() async throws {
        for (name, fields): (String, [String: Any]) in [
            ("click", ["element_index": 12]), ("set_value", ["element_index": 12, "value": "text"]),
            ("press_key", ["key": "Tab"]), ("scroll", ["element_index": 12, "direction": "down"])
        ] {
            let script = Script(snapshot), backend = try backend(AppOwnedAXFixture(), script)
            do { _ = try await backend.execute(request(name, fields)); XCTFail("First action must require an observation: \(name)") }
            catch let error as ComputerAppBackendError { XCTAssertEqual(error, .observationRequired); XCTAssertFalse(error.mutationOutcomeUnknown) }
            XCTAssertTrue(script.storage.withLock { $0.calls.isEmpty })
            await backend.stopAndWait()
        }
    }

    func testBuild293NativeFallbackKeepsExactCurrentIndexesIncludingZeroAndActionSnapshot() async throws {
        let access = AppOwnedAXFixture(), script = Script(snapshot)
        access.storage.withLock { $0.windowReady = false }
        let backend = try backend(access, script)
        let initial = try await backend.execute(request("get_app_state"))
        XCTAssertTrue(initial.text.hasPrefix(snapshot))
        XCTAssertFalse(initial.isError)
        XCTAssertTrue(initial.text.localizedCaseInsensitiveContains("retained"), "Fallback must disclose the unavailable retained checks")
        let next = "App=\(process.bundleIdentifier) (pid \(process.processID))\n0 window Example Domain\n\t2 link Learn more https://www.iana.org/domains/example"
        script.storage.withLock { $0.afterAction = next }
        let clicked = try await backend.execute(request("click", ["element_index": "0"]))
        var returnedLines = clicked.text.components(separatedBy: "\n")
        let receipt = returnedLines.remove(at: 1)
        XCTAssertTrue(receipt.contains("dispatched click; element_index=0; target=\"window Start Page\""), receipt)
        XCTAssertTrue(returnedLines.joined(separator: "\n").hasPrefix(next), "The receipt must preserve the exact native snapshot and indexes")
        let calls = script.storage.withLock { $0.calls }
        XCTAssertEqual(calls.map(\.name), ["get_app_state", "click"], "A new native read before the action would remap the current indexes")
        XCTAssertEqual((try fields(calls[1])["element_index"] as? NSNumber)?.intValue, 0)
        _ = try await backend.execute(request("click", ["element_index": 2]))
        for _ in 0..<2 {
            let stale = try await backend.execute(request("click", ["element_index": 4]))
            XCTAssertTrue(stale.text.hasPrefix(next))
            XCTAssertTrue(stale.text.contains("No action was performed"))
        }
        XCTAssertEqual(script.storage.withLock { $0.calls.map(\.name) }, ["get_app_state", "click", "click", "get_app_state", "get_app_state"])
        await backend.stopAndWait()
    }
    func testBuild293RetainedStalenessNeverDowngradesToNativeAndNamespacesDoNotAlias() async throws {
        let access = AppOwnedAXFixture(), script = Script(snapshot), backend = try backend(access, script)
        let initial = try await backend.execute(request("get_app_state"))
        let line = try XCTUnwrap(initial.text.split(separator: "\n").first { $0.contains("ID: button.noop") })
        let retainedIndex = try XCTUnwrap(Int(try XCTUnwrap(line.split(whereSeparator: \.isWhitespace).first)))
        XCTAssertGreaterThanOrEqual(retainedIndex, 1_000_000_000)
        access.storage.withLock { $0.nodes[3]?.facts.title = "Changed control" }
        let missing = try await backend.execute(request("click", ["element_index": retainedIndex]))
        XCTAssertTrue(missing.text.contains("Element no longer exists"))
        XCTAssertTrue(missing.text.contains("No action was performed"))
        XCTAssertEqual(access.storage.withLock { $0.actions }, 0)
        XCTAssertEqual(script.storage.withLock { $0.calls.map(\.name) }, ["get_app_state"])
        access.storage.withLock { $0.windowReady = false }
        let fallback = try await backend.execute(request("get_app_state"))
        XCTAssertTrue(fallback.text.hasPrefix(snapshot))
        let stale = try await backend.execute(request("click", ["element_index": retainedIndex]))
        XCTAssertTrue(stale.text.hasPrefix(snapshot))
        XCTAssertTrue(stale.text.contains("No action was performed"))
        XCTAssertEqual(access.storage.withLock { $0.actions }, 0)
        XCTAssertEqual(script.storage.withLock { $0.calls.map(\.name) }, ["get_app_state", "get_app_state", "get_app_state"])
        await backend.stopAndWait()
    }
    func testBuild293NativeFallbackReadErrorIsPreservedAndRevokesCurrentIndexes() async throws {
        let access = AppOwnedAXFixture(), script = Script(snapshot)
        access.storage.withLock { $0.windowReady = false }
        let backend = try backend(access, script)
        _ = try await backend.execute(request("get_app_state"))
        script.storage.withLock { $0.readError = true }
        let failed = try await backend.execute(request("get_app_state"))
        XCTAssertTrue(failed.isError)
        XCTAssertEqual(failed.text, "Native Safari snapshot is temporarily unavailable.")
        do { _ = try await backend.execute(request("click", ["element_index": 4])); XCTFail("A native error clears observation authority") }
        catch let error as ComputerAppBackendError { XCTAssertEqual(error, .observationRequired) }
        XCTAssertEqual(script.storage.withLock { $0.calls.map(\.name) }, ["get_app_state", "get_app_state"])
        await backend.stopAndWait()
    }
    func testBuild293BrowserChromeWithoutTheNativeWebAreaUsesNativePageIndexes() async throws {
        let page = "App=\(process.bundleIdentifier) (pid \(process.processID))\n0 window Example Domain\n\t1 HTML content Example Domain, URL: https://example.com\n\t\t2 link Learn more"
        let access = AppOwnedAXFixture(), script = Script(page), backend = try backend(access, script)
        let observed = try await backend.execute(request("get_app_state"))
        XCTAssertTrue(observed.text.hasPrefix(page))
        XCTAssertTrue(observed.text.contains("retained AX checks are unavailable"))
        let compact = try XCTUnwrap(ComputerAppBrowserPage.compact(observed.text))
        XCTAssertTrue(compact.contains("2 link Learn more"))
        XCTAssertTrue(compact.contains("retained AX checks are unavailable"))
        _ = try await backend.execute(request("click", ["element_index": 2]))
        XCTAssertEqual(script.storage.withLock { $0.calls.map(\.name) }, ["get_app_state", "click"])
        XCTAssertEqual((try fields(script.storage.withLock { $0.calls[1] })["element_index"] as? NSNumber)?.intValue, 2)
        XCTAssertEqual(access.storage.withLock { $0.actions }, 0)
        await backend.stopAndWait()
    }
    func testBuild293NativeFallbackDisclosureSurvivesBoundsAndHiddenTailIndexIsUnavailable() async throws {
        let prefix = "App=\(process.bundleIdentifier) (pid \(process.processID))\n0 window Start Page\n\t1 text "
        let tail = "\n\t7 link Hidden target"
        let native = prefix + String(repeating: "x", count: ComputerAppBackend.maxTextBytes - prefix.utf8.count - tail.utf8.count) + tail
        XCTAssertEqual(native.utf8.count, ComputerAppBackend.maxTextBytes)
        let access = AppOwnedAXFixture(), script = Script(native)
        access.storage.withLock { $0.windowReady = false }
        let backend = try backend(access, script)
        let observed = try await backend.execute(request("get_app_state"))
        XCTAssertLessThanOrEqual(observed.text.utf8.count, ComputerAppBackend.maxTextBytes)
        XCTAssertTrue(observed.text.contains("retained AX checks are unavailable"))
        XCTAssertFalse(observed.text.contains("7 link Hidden target"))
        let stale = try await backend.execute(request("click", ["element_index": 7]))
        XCTAssertTrue(stale.text.contains("No action was performed"))
        XCTAssertFalse(stale.text.contains("7 link Hidden target"))
        XCTAssertLessThanOrEqual(stale.text.utf8.count, ComputerAppBackend.maxTextBytes)
        XCTAssertEqual(script.storage.withLock { $0.calls.map(\.name) }, ["get_app_state", "get_app_state"])
        await backend.stopAndWait()
    }
    func testBuild293NativeFallbackTextModesNeverSilentlyChangeTypingSemantics() async throws {
        for mode in ["append", "keyboard"] {
            let access = AppOwnedAXFixture(), script = Script(snapshot)
            access.storage.withLock { $0.windowReady = false }
            let backend = try backend(access, script)
            _ = try await backend.execute(request("get_app_state"))
            do { _ = try await backend.execute(request("type_text", ["element_index": 7, "text": "new", "mode": mode])); XCTFail("Native type_text ignores the exact target/mode") }
            catch let error as ComputerAppBackendError {
                guard case .invalidRequest(let message) = error else { return XCTFail("Expected pre-entry mode guidance, got \(error)") }
                XCTAssertTrue(message.contains("set_value")); XCTAssertFalse(error.mutationOutcomeUnknown)
            }
            XCTAssertEqual(script.storage.withLock { $0.calls.map(\.name) }, ["get_app_state"])
            await backend.stopAndWait()
        }
        let access = AppOwnedAXFixture(), script = Script(snapshot)
        access.storage.withLock { $0.windowReady = false }
        let backend = try backend(access, script)
        _ = try await backend.execute(request("get_app_state"))
        _ = try await backend.execute(request("type_text", ["element_index": 7, "text": "", "mode": "replace"]))
        _ = try await backend.execute(request("set_value", ["element_index": 7, "value": "literal replacement"]))
        let calls = script.storage.withLock { $0.calls }
        XCTAssertEqual(calls.map(\.name), ["get_app_state", "set_value", "set_value"])
        XCTAssertEqual((try fields(calls[1])["element_index"] as? NSNumber)?.intValue, 7)
        XCTAssertEqual(try fields(calls[1])["value"] as? String, "")
        XCTAssertNil(try fields(calls[1])["mode"]); XCTAssertNil(try fields(calls[1])["text"])
        XCTAssertEqual(try fields(calls[2])["value"] as? String, "literal replacement")
        await backend.stopAndWait()
    }
}

@MainActor
final class ComputerAppObservationBoundaryTests: XCTestCase {
    private final class Permissions: ComputerPermissionProviding {
        func currentState() -> ComputerPermissionState { .init(screenCapture: true, accessibility: true) }
        func requestScreenCapture() -> Bool { true }
        func requestAccessibility() -> Bool { true }
    }
    func testBuild293OrdinaryGrantObservesNativeServiceBeforeCurrentTargets() async throws {
        try await exercise(scheduled: false)
    }
    func testBuild293ScheduledGrantObservesNativeServiceBeforeCurrentTargets() async throws {
        try await exercise(scheduled: true)
    }
    private func exercise(scheduled: Bool) async throws {
        for mode in [ComputerAppObservationMode.accessibleText, .visual] {
            let app = ComputerAppChoice(bundleIdentifier: "com.apple.Safari", applicationName: "Safari")
            let process = ComputerAppProcessIdentity(bundleIdentifier: app.bundleIdentifier, processID: 101,
                startSeconds: 1, startMicroseconds: 0, executablePath: "/Fixture.app/Contents/MacOS/Fixture")
            let ax = AppOwnedAXFixture()
            ax.storage.withLock { $0.windowReady = false }
            let nativeCalls = OSAllocatedUnfairLock(initialState: [String]())
            let worker = OpenComputerAppWorker(processIdentity: { _ in process }, makeSession: {
                OpenComputerAppNativeSession(access: ax, nativeOverride: { request, gate in
                    // Script the real native observation's accessibility/window
                    // preparation. Reading current AX targets before this fails.
                    XCTAssertTrue(gate.hasEnteredNative)
                    nativeCalls.withLock { $0.append(request.name) }
                    ax.storage.withLock { $0.windowReady = true }
                    return .init(text: "App=\(process.bundleIdentifier) (pid \(process.processID))", images: [], isError: false)
                })
            })
            let backend = try ComputerAppBackend(allowedBundleIdentifier: app.bundleIdentifier, worker: worker,
                observationMode: mode, permissionState: { .init(screenCapture: true, accessibility: true) })
            let coordinator = ComputerAppCoordinator(permissions: Permissions(), appCatalog: { [app] },
                modeAwareBackendFactory: { _, _ in backend })
            let thread = ChatThread(title: "Scripted browser")
            let supervisor = RunSupervisor()
            let handle = try supervisor.start(operation: { _ in })
            _ = try await supervisor.wait(for: handle)
            let authorization: ScheduledComputerRunAuthorization?
            let access: ComputerAppAccess
            if scheduled {
                let identity = ScheduledAppCodeIdentity(applicationPath: "/Fixture.app", bundleIdentifier: app.bundleIdentifier,
                    signingIdentifier: "fixture", teamIdentifier: nil, codeHash: Data([1]))
                let grant = ScheduledComputerGrant(selection: .init(app: app, identity: identity, observationMode: mode),
                    taskID: UUID(), ownerChatID: thread.id)
                let validator = ScheduledComputerLiveValidator(identity: identity, process: { process }, strict: {}, live: {})
                authorization = ScheduledComputerRunAuthorization(grant: grant, liveValidator: validator, validate: { _ in })
                access = try grant.access
            } else {
                try coordinator.allow(app, for: thread.runtimeDescriptor)
                try coordinator.setObservationMode(mode, for: thread.runtimeDescriptor)
                access = try XCTUnwrap(coordinator.access(for: thread.runtimeDescriptor))
                authorization = nil
            }
            let active = try await coordinator.begin(runID: handle.id, access: access, thread: thread.runtimeDescriptor,
                scheduledAuthorization: authorization)
            let validate: @Sendable () throws -> Void
            if let authorization { validate = authorization.nativeValidation } else { validate = {} }
            func perform(_ name: String, _ fields: [String: Any] = [:]) async throws -> ComputerAppResponse {
                let request = ComputerAppRequest(name: name, argumentsJSON: try JSONSerialization.data(withJSONObject: fields))
                return try await active.execute(request, validateAccess: validate, scheduledRevocation: authorization?.token)
            }
            do {
                let first = try await perform("get_app_state")
                XCTAssertFalse(first.isError)
                XCTAssertEqual(nativeCalls.withLock { $0.first }, "get_app_state")
                _ = try await perform("open_url", ["url": "https://huggingface.co/blog"])
                let current = try await perform("get_app_state")
                func index(_ id: String, _ state: ComputerAppResponse) throws -> Int {
                    let line = try XCTUnwrap(state.text.split(separator: "\n").first { $0.contains("ID: " + id) })
                    return try XCTUnwrap(Int(try XCTUnwrap(line.split(whereSeparator: \.isWhitespace).first)))
                }
                let clicked = try await perform("click", ["element_index": index("button.noop", current)])
                let typed = try await perform("type_text", ["element_index": index("field.input", clicked), "text": "Qwen news", "mode": "replace"])
                XCTAssertTrue(typed.text.contains("Qwen news"))
                XCTAssertEqual(ax.storage.withLock { $0.actions }, 1)
                XCTAssertEqual(ax.storage.withLock { $0.sets }, 1)
                XCTAssertTrue(nativeCalls.withLock { $0.contains("open_url") })
                if let authorization {
                    authorization.token.revoke()
                    do { _ = try await perform("get_app_state"); XCTFail("Revoked schedule must not reach native service") }
                    catch ScheduledTaskError.computerAccessMissing { }
                }
                await coordinator.finish(runID: handle.id)
            } catch {
                await coordinator.finish(runID: handle.id)
                throw error
            }
            XCTAssertFalse(coordinator.isRunning)
        }
    }
}

final class ComputerAppAXWindowSelectionTests: XCTestCase {
    func testBuild293MissingFocusedWindowUsesAllowedApplicationsWindowList() throws {
        let selected = try ComputerAppAXWindowSelection.select(processID: 101,
            focused: { nil }, main: { nil }, windows: { [7] },
            processIDOf: { _ in 101 }, roleOf: { _ in "AXWindow" })
        XCTAssertEqual(selected, 7)
    }
    func testBuild293FocusedAndMainWindowsPrecedeTheWindowList() throws {
        var listReads = 0
        let focused = try ComputerAppAXWindowSelection.select(processID: 101,
            focused: { 3 }, main: { 5 }, windows: { listReads += 1; return [7] },
            processIDOf: { _ in 101 }, roleOf: { _ in "AXWindow" })
        XCTAssertEqual(focused, 3); XCTAssertEqual(listReads, 0)
        let main = try ComputerAppAXWindowSelection.select(processID: 101,
            focused: { nil }, main: { 5 }, windows: { listReads += 1; return [7] },
            processIDOf: { _ in 101 }, roleOf: { _ in "AXWindow" })
        XCTAssertEqual(main, 5); XCTAssertEqual(listReads, 0)
    }
    func testBuild293WindowFallbackRejectsForeignProcessesAndNonwindowRoles() throws {
        let selected = try ComputerAppAXWindowSelection.select(processID: 101,
            focused: { 1 }, main: { 2 }, windows: { [3, 4, 5] },
            processIDOf: { [1, 3].contains($0) ? 999 : 101 },
            roleOf: { [2, 4].contains($0) ? "AXButton" : "AXWindow" })
        XCTAssertEqual(selected, 5)
        XCTAssertThrowsError(try ComputerAppAXWindowSelection.select(processID: 101,
            focused: { 1 }, main: { 2 }, windows: { [] },
            processIDOf: { $0 == 1 ? 999 : 101 }, roleOf: { _ in "AXButton" })) {
            XCTAssertEqual($0 as? ComputerAppBackendError, .observationRequired)
        }
    }
    func testBuild293WindowFallbackPropagatesCancellationAndPermissionRefusal() {
        XCTAssertThrowsError(try ComputerAppAXWindowSelection.select(processID: 101,
            focused: { throw CancellationError() }, main: { 5 }, windows: { [7] },
            processIDOf: { _ in 101 }, roleOf: { _ in "AXWindow" })) {
            XCTAssertTrue($0 is CancellationError)
        }
        var listReads = 0
        XCTAssertThrowsError(try ComputerAppAXWindowSelection.select(processID: 101,
            focused: { nil }, main: { throw ComputerAppBackendError.permissionRequired },
            windows: { listReads += 1; return [7] },
            processIDOf: { _ in 101 }, roleOf: { _ in "AXWindow" })) {
            XCTAssertEqual($0 as? ComputerAppBackendError, .permissionRequired)
        }
        XCTAssertEqual(listReads, 0)
    }
}

/// What a launcher was asked, from the worker thread that asked it.
private final class ComputerAppLaunchProbe: @unchecked Sendable {
    private let lock = NSLock()
    private var running = false
    private var opened: [URL] = []
    private var readyAfterPolls = 0
    private var polls = 0
    var failure: Error?
    var startsOnOpen = true

    init(running: Bool = false, readyAfterPolls: Int = 0) {
        self.running = running
        self.readyAfterPolls = readyAfterPolls
    }
    var openedURLs: [URL] { lock.withLock { opened } }
    var isRunning: Bool { lock.withLock { running } }
    func quit() { lock.withLock { running = false } }
    func open(_ url: URL, _ completion: @escaping @Sendable (Error?) -> Void) {
        let failure = lock.withLock { () -> Error? in
            opened.append(url)
            if self.failure == nil, startsOnOpen { running = true }
            return self.failure
        }
        DispatchQueue.global().async { completion(failure) }
    }
    func isReady() -> Bool {
        lock.withLock {
            polls += 1
            return running && polls > readyAfterPolls
        }
    }
    func launcher(location: @escaping @Sendable () throws -> URL = { URL(fileURLWithPath: "/Applications/Safari.app") },
                  readyTimeout: TimeInterval = 5) -> ComputerAppLauncher {
        .init(isRunning: { self.isRunning }, location: location, open: { self.open($0, $1) }, isReady: { self.isReady() },
              openTimeout: 5, readyTimeout: readyTimeout, settle: 0)
    }
}

final class ComputerAppLaunchTests: XCTestCase {
    private func makeGate() -> ComputerAppCallGate {
        ComputerAppCallGate(permissionState: { .init(screenCapture: true, accessibility: true) }, proof: nil)
    }

    /// Refuses as the native worker does while the application is closed, and
    /// quits it on Command-Q.
    private actor ClosedAppWorker: ComputerAppNativeServing {
        let probe: ComputerAppLaunchProbe
        private(set) var requests: [String] = []
        init(probe: ComputerAppLaunchProbe) { self.probe = probe }
        func execute(_ request: ComputerAppRequest, gate: ComputerAppCallGate) async throws -> ComputerAppResponse {
            guard probe.isRunning else {
                throw request.name == "get_app_state"
                    ? ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.appUnavailable.rawValue)
                    : ComputerAppBackendError.observationRequired
            }
            try gate.enterNative()
            requests.append(request.name)
            if request.name == "press_key" {
                probe.quit()
                return .init(text: ComputerAppDiagnostic.applicationTerminated.message, images: [], isError: false,
                             applicationTerminated: true)
            }
            return .init(text: "Page: Example\nURL: https://example.com/\n1 link More", images: [], isError: false)
        }
        func shutdown() {}
    }

    /// A chat's grant remembers where its application was. That copy is opened
    /// while it still holds the application; otherwise the one LaunchServices
    /// has now; otherwise nothing is opened and the run pauses.
    func testAChatLauncherOpensWhereTheAppWasAllowedThenWhereLaunchServicesHasItOtherwiseNothing() throws {
        let bundle = "com.apple.Safari"
        let allowed = URL(fileURLWithPath: "/Applications/Safari.app")
        let registered = URL(fileURLWithPath: "/System/Cryptexes/App/System/Applications/Safari.app")
        func location(allowed: URL?, holds: [URL: String], launchServices: URL?) throws -> URL {
            try ComputerAppLauncher.chatLocation(bundleIdentifier: bundle, allowed: allowed,
                bundleIdentifierAt: { holds[$0] }, registered: { $0 == bundle ? launchServices : nil })
        }
        let both = [allowed: bundle, registered: bundle]
        XCTAssertEqual(try location(allowed: allowed, holds: both, launchServices: registered), allowed)
        XCTAssertEqual(try location(allowed: allowed, holds: [allowed: "com.example.Other", registered: bundle],
                                    launchServices: registered), registered, "The allowed place holds another app now")
        XCTAssertEqual(try location(allowed: allowed, holds: [registered: bundle], launchServices: registered), registered,
                       "The allowed copy is gone")
        XCTAssertEqual(try location(allowed: nil, holds: both, launchServices: registered), registered)
        for (holds, launchServices) in [([URL: String](), nil as URL?), ([registered: "com.example.Other"], registered)] {
            XCTAssertThrowsError(try location(allowed: allowed, holds: holds, launchServices: launchServices)) {
                XCTAssertEqual($0 as? ComputerAppBackendError, ComputerAppLauncher.failed)
            }
        }
    }

    /// A chat run with a launcher: a read or a navigation starts the closed
    /// application once and goes on; an action does not; an application the
    /// run itself quit is not started again.
    @MainActor
    func testAChatProviderStartsItsClosedAppForAReadOrANavigationOnly() async throws {
        let probe = ComputerAppLaunchProbe()
        let worker = ClosedAppWorker(probe: probe)
        let backend = try ComputerAppBackend(allowedBundleIdentifier: "com.apple.Safari", worker: worker,
            observationMode: .accessibleText, permissionState: { .init(screenCapture: true, accessibility: true) })
        let provider = try ComputerAppToolProvider(backend: backend, applicationName: "Safari",
            launcher: probe.launcher(), onEvent: { _, _, _, _ in }, onObservation: { _ in })
        func call(_ name: String, _ arguments: [String: JSONValue] = [:]) async throws -> AgentRuntime.ToolOutcome {
            try await provider.execute(.init(name: name, arguments: arguments), context: .init(taskID: UUID()))
        }
        let click = try await call("click", ["element_index": .int(1)])
        XCTAssertNotNil(click.error)
        XCTAssertEqual(probe.openedURLs, [], "An action names what an observation showed; it starts nothing")

        let open = try await call("open_url", ["url": .string("https://example.com/")])
        XCTAssertNil(open.error, "open_url needs no earlier observation")
        XCTAssertEqual(probe.openedURLs, [URL(fileURLWithPath: "/Applications/Safari.app")])
        let state = try await call("get_app_state")
        XCTAssertNil(state.error)
        XCTAssertEqual(probe.openedURLs.count, 1, "A running application is not started again")

        let quit = try await call("press_key", ["key": .string("cmd+q")])
        XCTAssertNil(quit.error)
        XCTAssertFalse(probe.isRunning)
        _ = try await call("get_app_state")
        _ = try await call("open_url", ["url": .string("https://example.com/")])
        XCTAssertEqual(probe.openedURLs.count, 1, "An application the run quit stays closed")
        let requests = await worker.requests
        XCTAssertEqual(requests, ["open_url", "get_app_state", "press_key"])
    }

    func testAReadOrANavigationStartsTheClosedApplicationAndNothingElseDoes() {
        XCTAssertTrue(ComputerAppLaunchPolicy.startsApplication(for: "get_app_state", quitByRun: false))
        XCTAssertTrue(ComputerAppLaunchPolicy.startsApplication(for: "open_url", quitByRun: false))
        for tool in ["click", "set_value", "type_text", "press_key", "scroll", "drag", "perform_secondary_action"] {
            XCTAssertFalse(ComputerAppLaunchPolicy.startsApplication(for: tool, quitByRun: false), tool)
        }
        XCTAssertFalse(ComputerAppLaunchPolicy.startsApplication(for: "get_app_state", quitByRun: true),
                       "An application the run itself quit stays closed")
        XCTAssertFalse(ComputerAppLaunchPolicy.startsApplication(for: "open_url", quitByRun: true))
    }

    func testAClosedApplicationIsOpenedOnceAtItsCheckedLocationAndAwaited() async throws {
        let probe = ComputerAppLaunchProbe(readyAfterPolls: 3)
        let gate = makeGate()
        let started = try await Task.detached { try probe.launcher().launchIfNeeded(gate: gate) }.value
        XCTAssertTrue(started)
        XCTAssertEqual(probe.openedURLs, [URL(fileURLWithPath: "/Applications/Safari.app")])
        let again = try await Task.detached { try probe.launcher().launchIfNeeded(gate: gate) }.value
        XCTAssertFalse(again, "A running application is left alone")
        XCTAssertEqual(probe.openedURLs.count, 1)
    }

    func testARunningApplicationIsNeverOpenedOrLocated() async throws {
        let probe = ComputerAppLaunchProbe(running: true)
        let gate = makeGate()
        let started = try await Task.detached {
            try probe.launcher(location: { XCTFail("Nothing to locate"); throw CancellationError() }).launchIfNeeded(gate: gate)
        }.value
        XCTAssertFalse(started)
        XCTAssertEqual(probe.openedURLs, [])
    }

    func testOnlyAFailedLaunchPausesTheRun() async throws {
        struct Refused: Error {}
        let refused = ComputerAppLaunchProbe()
        refused.failure = Refused()
        let silent = ComputerAppLaunchProbe()
        silent.startsOnOpen = false
        for (probe, timeout) in [(refused, 5.0), (silent, 0.2)] {
            let gate = makeGate()
            let result = await Task.detached { Result { try probe.launcher(readyTimeout: timeout).launchIfNeeded(gate: gate) } }.value
            XCTAssertThrowsError(try result.get()) {
                XCTAssertEqual($0 as? ComputerAppBackendError, ComputerAppLauncher.failed)
            }
            XCTAssertEqual(probe.openedURLs.count, 1)
        }
        XCTAssertEqual(ComputerAppLauncher.failed.recoveryReason, .applicationLaunchFailed)
        XCTAssertEqual(ComputerAppLauncher.failed.safeDiagnostic, .appLaunchFailed)
        XCTAssertFalse(ComputerAppLauncher.failed.mutationOutcomeUnknown)
        XCTAssertTrue(ComputerAppDiagnostic.recognizesSafeMessage(ComputerAppDiagnostic.appLaunchFailed.message))
    }

    func testAChangedApplicationOrAStoppedRunIsNeverOpened() async throws {
        let changed = ComputerAppLaunchProbe()
        let changedGate = makeGate()
        let refusal = await Task.detached {
            Result { try changed.launcher(location: { throw ScheduledTaskError.computerAppChanged("Safari") }).launchIfNeeded(gate: changedGate) }
        }.value
        XCTAssertThrowsError(try refusal.get()) { XCTAssertEqual($0 as? ScheduledTaskError, .computerAppChanged("Safari")) }
        XCTAssertEqual(changed.openedURLs, [])

        let stopped = ComputerAppLaunchProbe()
        let stoppedGate = makeGate()
        stoppedGate.cancel()
        let cancellation = await Task.detached { Result { try stopped.launcher().launchIfNeeded(gate: stoppedGate) } }.value
        XCTAssertThrowsError(try cancellation.get()) { XCTAssertTrue($0 is CancellationError) }
        XCTAssertEqual(stopped.openedURLs, [])

        let revoked = ComputerAppLaunchProbe()
        let token = ScheduledComputerRevocation()
        token.revoke()
        let revokedGate = ComputerAppCallGate(permissionState: { .init(screenCapture: true, accessibility: true) },
                                              scheduledRevocation: token, proof: nil)
        let revocation = await Task.detached { Result { try revoked.launcher().launchIfNeeded(gate: revokedGate) } }.value
        XCTAssertThrowsError(try revocation.get()) { XCTAssertEqual($0 as? ScheduledTaskError, .computerAccessMissing) }
        XCTAssertEqual(revoked.openedURLs, [])
    }

    /// The access check of a scheduled run reads the application's process
    /// twice. It must not run while the application is appearing.
    func testTheAccessCheckWaitsUntilTheApplicationIsThere() async throws {
        let probe = ComputerAppLaunchProbe(readyAfterPolls: 4)
        let checks = OSAllocatedUnfairLock(initialState: [Bool]())
        let gate = ComputerAppCallGate(permissionState: { .init(screenCapture: true, accessibility: true) },
            validateAccess: { checks.withLock { $0.append(probe.isRunning) } }, proof: nil)
        _ = try await Task.detached { try probe.launcher().launchIfNeeded(gate: gate) }.value
        XCTAssertEqual(checks.withLock { $0 }, [], "No access check during the launch")
        try gate.checkAdmission()
        XCTAssertEqual(checks.withLock { $0 }, [true])
    }

    func testAScheduledBackendStartsItsApplicationBeforeTheFirstReadAndNotForAnAction() async throws {
        let probe = ComputerAppLaunchProbe()
        let worker = ComputerAppTestWorker()
        let backend = try ComputerAppBackend(allowedBundleIdentifier: "com.apple.Safari", worker: worker,
            permissionState: { .init(screenCapture: true, accessibility: true) })
        _ = try await backend.execute(.init(name: "press_key", argumentsJSON: Data(#"{"key":"Return"}"#.utf8)),
                                      launcher: probe.launcher())
        XCTAssertEqual(probe.openedURLs, [], "An action names what an observation showed; it starts nothing")
        let state = try await backend.execute(.init(name: "get_app_state", argumentsJSON: Data("{}".utf8)), launcher: probe.launcher())
        XCTAssertFalse(state.isError)
        XCTAssertEqual(probe.openedURLs.count, 1)
        let requests = await worker.requests
        XCTAssertEqual(requests.last?.name, "get_app_state", "The read follows the launch in the same call")
        _ = try await backend.execute(.init(name: "open_url", argumentsJSON: Data(#"{"url":"https://example.com"}"#.utf8)),
                                      launcher: probe.launcher())
        XCTAssertEqual(probe.openedURLs.count, 1)
    }

    func testWithoutALauncherNothingStartsAndAFailedLaunchReachesNoNativeCode() async throws {
        let worker = ComputerAppTestWorker()
        let backend = try ComputerAppBackend(allowedBundleIdentifier: "com.apple.Safari", worker: worker,
            permissionState: { .init(screenCapture: true, accessibility: true) })
        _ = try await backend.execute(.init(name: "get_app_state", argumentsJSON: Data("{}".utf8)))
        let first = await worker.nativeEntries
        XCTAssertEqual(first, 1, "Without a launcher the call goes to the worker as before")

        struct Refused: Error {}
        let probe = ComputerAppLaunchProbe()
        probe.failure = Refused()
        do {
            _ = try await backend.execute(.init(name: "get_app_state", argumentsJSON: Data("{}".utf8)), launcher: probe.launcher())
            XCTFail("A failed launch is an error")
        } catch {
            XCTAssertEqual(error as? ComputerAppBackendError, ComputerAppLauncher.failed)
            XCTAssertEqual((error as? ComputerAppBackendError)?.recoveryReason, .applicationLaunchFailed)
        }
        let entries = await worker.nativeEntries
        XCTAssertEqual(entries, 1, "Nothing was read from an application that did not start")
        let stopped = await backend.isStopped
        XCTAssertFalse(stopped, "Resume can try again")
    }

    func testAnApplicationTheRunQuitIsNotStartedAgain() async throws {
        let probe = ComputerAppLaunchProbe(running: true)
        let worker = ComputerAppTestWorker(responses: [
            .success(.init(text: "Application state", images: [], isError: false)),
            .success(.init(text: ComputerAppDiagnostic.applicationTerminated.message, images: [], isError: false,
                           applicationTerminated: true)),
        ])
        let backend = try ComputerAppBackend(allowedBundleIdentifier: "com.apple.Safari", worker: worker,
            permissionState: { .init(screenCapture: true, accessibility: true) })
        _ = try await backend.execute(.init(name: "get_app_state", argumentsJSON: Data("{}".utf8)), launcher: probe.launcher())
        let quit = try await backend.execute(.init(name: "press_key", argumentsJSON: Data(#"{"key":"cmd+q"}"#.utf8)),
                                             launcher: probe.launcher())
        XCTAssertTrue(quit.applicationTerminated)
        let closed = ComputerAppLaunchProbe()
        _ = try await backend.execute(.init(name: "get_app_state", argumentsJSON: Data("{}".utf8)), launcher: closed.launcher())
        XCTAssertEqual(closed.openedURLs, [])
    }

    func testTheSystemLauncherOpensBehindTheUsersWork() {
        let configuration = ComputerAppLauncher.backgroundConfiguration()
        XCTAssertFalse(configuration.activates)
        XCTAssertFalse(configuration.addsToRecentItems)
    }

    // MARK: The run pauses instead of repeating a refused call

    private func result(_ error: AgentRuntime.ToolError?, tool: String = "get_app_state") -> AgentRuntime.ToolResult {
        .init(callID: UUID(), toolName: tool, content: "", error: error, startedAt: .now, finishedAt: .now,
              attempt: 1, wasTruncated: false)
    }

    func testLostOrChangedAccessPausesTheRunAndAnOrdinaryFailureDoesNot() {
        for reason in [AgentRuntime.ComputerRecoveryReason.applicationAccessChanged, .applicationPermissionRequired,
                       .applicationLaunchFailed, .scheduledApplicationChanged, .scheduledAccessEnded,
                       .permissionRequired, .targetUnavailable, .targetChanged] {
            XCTAssertEqual(AgentRuntime.ComputerRunPausePolicy.pause(after: result(.computerRecoveryRequired(reason))), reason)
            XCTAssertTrue(reason.message.hasPrefix("Computer Use paused because"), reason.rawValue)
        }
        XCTAssertNil(AgentRuntime.ComputerRunPausePolicy.pause(after: result(nil)))
        XCTAssertNil(AgentRuntime.ComputerRunPausePolicy.pause(after: result(.providerFailure("The page is still loading"))))
        XCTAssertNil(AgentRuntime.ComputerRunPausePolicy.pause(after: result(.unknownOutcome("unknown"))),
                     "An action of unknown outcome keeps its own review")
        XCTAssertNil(AgentRuntime.ComputerRunPausePolicy.pause(after: result(.invalidArguments("element_index"))))
    }

    /// Access refusals carry a pause reason so the model does not keep retrying.
    func testEveryRefusalOfAccessCarriesAPauseReason() {
        XCTAssertEqual(ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.appUnavailable.rawValue).recoveryReason,
                       .applicationAccessChanged)
        XCTAssertEqual(ComputerAppToolProvider.recoveryReason(forAccessError: ScheduledTaskError.computerAppChanged("Safari")),
                       .scheduledApplicationChanged)
        XCTAssertEqual(ComputerAppToolProvider.recoveryReason(forAccessError: ScheduledTaskError.computerAccessMissing),
                       .scheduledAccessEnded)
        XCTAssertEqual(ComputerAppToolProvider.recoveryReason(forAccessError: ScheduledTaskError.scheduledTaskMissing),
                       .scheduledAccessEnded)
        XCTAssertEqual(ComputerAppToolProvider.recoveryReason(forAccessError: ComputerAppAccessError.permissionRequired),
                       .applicationPermissionRequired)
        XCTAssertEqual(ComputerAppToolProvider.recoveryReason(forAccessError: ComputerAppAccessError.changed),
                       .applicationAccessChanged)
        XCTAssertNil(ComputerAppToolProvider.recoveryReason(forAccessError: ComputerAppAccessError.busy))
        XCTAssertNil(ComputerAppToolProvider.recoveryReason(forAccessError: ScheduledTaskError.alreadyRunning))
        XCTAssertNil(ComputerAppToolProvider.recoveryReason(forAccessError: CancellationError()))
    }

    @MainActor
    func testAScheduledRefusalIsReturnedAsAPauseNotAsAFailureToRetry() async throws {
        let worker = ComputerAppTestWorker()
        let backend = try ComputerAppBackend(allowedBundleIdentifier: "com.apple.Safari", worker: worker,
            permissionState: { .init(screenCapture: true, accessibility: true) })
        var cards: [String] = []
        let provider = try ComputerAppToolProvider(backend: backend, applicationName: "Safari",
            validateAccess: { throw ScheduledTaskError.computerAppChanged("Safari") },
            onEvent: { _, _, result, _ in cards.append(result) }, onObservation: { _ in })
        let outcome = try await provider.execute(.init(name: "get_app_state"), context: .init(taskID: UUID()))
        let reason = AgentRuntime.ComputerRecoveryReason.scheduledApplicationChanged
        XCTAssertEqual(outcome.error, .computerRecoveryRequired(reason))
        XCTAssertEqual(cards, [reason.message])
        let entries = await worker.nativeEntries
        XCTAssertEqual(entries, 0)
    }
}

// MARK: SEC1 item 5 — a browser card keeps no secret from the address

extension ComputerAppBrowserTests {
    func testSec1BrowserCardsKeepSchemeHostPortAndPathOnly() throws {
        let page = """
        App=com.google.Chrome (pid 1)
        Page: Sign in
        URL: https://user:pass@192.0.2.10:8443/callback/step?token=abc123&x=1#access_token=xyz789
        1 button OK
        """
        let card = try XCTUnwrap(ComputerAppBrowserPage.cardResult(for: page))
        XCTAssertEqual(card, "Sign in\nhttps://…@192.0.2.10:8443/callback/step?…#…")
        for secret in ["user:", "pass@", "abc123", "xyz789", "token=", "access_token"] {
            XCTAssertFalse(card.contains(secret), secret)
        }
        XCTAssertEqual(ComputerAppBrowserPage.cardResult(for: "Page: Example\nURL: https://example.com/a/b"),
                       "Example\nhttps://example.com/a/b", "An address with nothing to drop is kept whole")
        XCTAssertEqual(ComputerAppBrowserPage.cardResult(for: "Page: Odd\nURL: not a url?token=abc123"), "Odd\n…")
        let open = AgentRuntime.ToolCall(name: ComputerAppBrowserPolicy.openURLToolName,
            arguments: ["url": .string("https://www.example.com/reset?token=abc123#access_token=xyz789")])
        XCTAssertEqual(ComputerAppBrowserPage.actionDetail(for: open, previousPage: nil), "example.com/reset?…#…")
        // What the model works with is the page itself, unchanged.
        XCTAssertTrue(page.contains("token=abc123"))
    }
}
