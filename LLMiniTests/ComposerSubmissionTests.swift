import AppKit
import AVFoundation
import Foundation
import XCTest
import SwiftUI
@testable import LLMini

final class ComposerSubmissionTests: XCTestCase {
    private enum Failure: Error { case loading }

    @MainActor
    func testMemoryPauseLabelsStoredZeroAsHistoricalRatherThanCurrentAvailability() throws {
        var state = AgentRuntime.AgentState(task: "Continue the saved task")
        state.contextMemoryShortageStorage = .init(neededBytes: 72_110_976, availableBytes: 0)
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(state))
        let presentation = ConversationRecoveryPresentation.make(status: .pausedResumable,
            state: restored, lastError: "Old failure", canResume: true, canCompact: false)
        XCTAssertEqual(presentation.action, .resume)
        XCTAssertEqual(presentation.detail, restored.contextMemoryShortageStorage?.detail)
        XCTAssertTrue(presentation.detail?.contains("historical reading") == true)
        XCTAssertTrue(presentation.detail?.contains("Resume checks memory again") == true)
        XCTAssertFalse(presentation.detail?.contains("is available after the reserve") == true)
        XCTAssertEqual(ChatContentLimitError.contextMemoryShortage(tokens: 23_321,
            neededBytes: 72_110_976, availableBytes: 0).errorDescription, presentation.detail)
    }

    @MainActor
    func testSegmentPauseExplainsProgressAndLongTaskWithoutExpandingFrozenAuthority() {
        var state = AgentRuntime.AgentState(task: "Research", maximumSteps: 64)
        state.currentStep = 64
        state.stopReason = .maximumSteps
        let presentation = ConversationRecoveryPresentation.make(status: .pausedResumable,
            state: state, lastError: "Tool call limit reached", canResume: true, canCompact: false)
        XCTAssertEqual(presentation.action, .resume)
        for text in ["64", "segment"] {
            XCTAssertTrue(presentation.detail?.contains(text) == true, text)
        }
        XCTAssertEqual(state.maximumSteps, 64)
        XCTAssertTrue(ChatThread().automaticLongTaskContinuation, "Long Task is on unless the owner turns it off")
        state.currentStep = 256; state.maximumSteps = 256
        let manualPresentation = ConversationRecoveryPresentation.make(status: .pausedResumable,
            state: state, lastError: "Tool call limit reached", canResume: true, canCompact: false)
        XCTAssertEqual(manualPresentation.action, .resume)
        for text in ["256", "64", "Continuing grants"] {
            XCTAssertTrue(manualPresentation.detail?.contains(text) == true, text)
        }
        XCTAssertEqual(AgentActionBudgetPolicy.resumeActionTitle(for: state), String(localized: "Resume +\(AgentActionBudgetPolicy.resumeIncrement) steps"))
        XCTAssertEqual(state.maximumSteps, 256, "Rendering is read-only")
        state.stopReason = nil
        state.transition(to: .recovering, summary: "Context filled after the final action", stopReason: .budgetExceeded)
        let combined = ConversationRecoveryPresentation.make(status: .pausedForContext,
            state: state, lastError: "Context limit reached", canResume: false, canCompact: true)
        XCTAssertEqual(combined.action, .compactAndContinue)
        for text in ["256", "64", "Continuing grants", "Context limit reached"] {
            XCTAssertTrue(combined.detail?.contains(text) == true, text)
        }
        XCTAssertTrue(AgentActionBudgetPolicy.requiresCompaction(status: .pausedForContext, state: state))
        XCTAssertEqual(state.maximumSteps, 256)
        state.stopReason = .maximumSteps
        state.taskContract = try! AgentTaskContract(hardLifetimeActionLimit: 256)
        XCTAssertNil(AgentActionBudgetPolicy.segmentStopExplanation(state))
        XCTAssertEqual(AgentActionBudgetPolicy.resumeActionTitle(for: state), String(localized: "Resume"))
        let strictError = ChatController.friendlyError(ToolExecutionError.callLimitReached(256), usedTools: true, state: state)
        XCTAssertTrue(strictError.contains("cannot receive another action segment"))
        XCTAssertFalse(strictError.contains("Use **Resume**"))
    }

    @MainActor
    func testInsufficientContextRefusesAdmissionAndPreservesDraftWithMeasuredAdvice() async throws {
        let selected = model("small-context")
        let draft = ComposerDraft()
        draft.text = "Keep this draft"
        let pending = draft.snapshot
        var sends = 0
        let budget = AgentContextBudget.calibrated(modelMaximumTokens: 8192,
            backendSafePrefillTokens: nil, generationReserveTokens: 4096)
        do {
            _ = try await ComposerSubmissionCoordinator().submit(model: selected,
                loadedModelIdentifier: { selected.id }, load: { _ in XCTFail("Already loaded") },
                isCurrent: { true }, validate: {
                    try AgentSubmissionBudgetPolicy.validate(promptTokens: 8192, budget: budget)
                }, send: { sends += 1; return true })
            XCTFail("The run must not start")
        } catch let error as AgentSubmissionBudgetError {
            XCTAssertEqual(error.promptTokens, 8192)
            XCTAssertEqual(error.budget, budget)
            XCTAssertEqual(error.localizedDescription.filter(\.isNumber), "81928191819210")
            for text in ["reload", "draft"] {
                XCTAssertTrue(error.localizedDescription.contains(text), text)
            }
            XCTAssertFalse(error.localizedDescription.contains("incompatible"))
        }
        XCTAssertEqual(sends, 0)
        XCTAssertEqual(draft.snapshot, pending)
        XCTAssertNoThrow(try AgentSubmissionBudgetPolicy.validate(promptTokens: 3072, budget: budget))
        XCTAssertNoThrow(try AgentSubmissionBudgetPolicy.validate(promptTokens: 8191, budget: budget))
        XCTAssertThrowsError(try AgentSubmissionBudgetPolicy.validate(promptTokens: 8192, budget: budget))
    }

    @MainActor
    func testSelectionChangeDuringContextPreflightCannotSend() async throws {
        let selected = model("selected")
        var current = true
        do {
            _ = try await ComposerSubmissionCoordinator().submit(model: selected,
                loadedModelIdentifier: { selected.id }, load: { _ in }, isCurrent: { current },
                validate: { await Task.yield(); current = false },
                send: { XCTFail("Changed selection must not be admitted"); return true })
            XCTFail("Expected stale selection")
        } catch ComposerSubmissionError.changed {}
    }

    @MainActor
    func testChangingRuntimeForTheSamePackageUnloadsBeforeLoadingAndSending() async throws {
        let selected = model("same-package")
        var loaded: String? = selected.id
        var runtimeMatches = false
        var actions: [String] = []
        let accepted = try await ComposerSubmissionCoordinator().submit(model: selected,
            loadedModelIdentifier: { loaded }, loadedRuntimeMatches: { runtimeMatches },
            load: { candidate in
                XCTAssertNil(loaded)
                loaded = candidate.id
                runtimeMatches = true
                actions.append("load")
            }, unload: {
                actions.append("unload")
                loaded = nil
            }, isCurrent: { true }, send: {
                actions.append("send")
                return true
            })
        XCTAssertTrue(accepted)
        XCTAssertEqual(actions, ["unload", "load", "send"])
    }

    @MainActor
    func testThinkingOffOverridesRetainedStrengthWithoutRewritingChatPreference() {
        let thread = ChatDefaults.makeThread()
        thread.reasoningStrength = .high
        thread.thinkingEnabled = false
        let settings = ChatRunSettings(thread: thread)
        XCTAssertFalse(settings.thinkingEnabled)
        XCTAssertEqual(settings.reasoningStrength, .none)
        XCTAssertEqual(thread.reasoningStrengthStorage, ReasoningStrength.high.rawValue)
        thread.thinkingEnabled = true
        XCTAssertEqual(ChatRunSettings(thread: thread).reasoningStrength, .high)
    }

    func testComputerUnknownOutcomeKeepsDiagnosticWithoutBlockingResume() throws {
        var state = AgentRuntime.AgentState(task: "Inspect tomorrow's weather")
        let call = AgentRuntime.ToolCall(name: "type_text")
        let result = AgentRuntime.ToolResult(callID: call.id, toolName: call.name,
            content: "Native outcome unknown", error: .unknownOutcome("Native outcome unknown"),
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
            outcomeKind: .unknown, providerWasInvoked: true)
        state.computerUnknownOutcomeStorage = .init(call: call, result: result)
        state.transition(to: .recovering, summary: "Earlier context recovery", stopReason: .budgetExceeded)
        state.transition(to: .recovering, summary: "Action effect unknown", stopReason: .toolFailure)
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self,
            from: JSONEncoder().encode(state))
        for status in [AgentRunStatus.pausedResumable, .pausedForContext, .pausedByUser] {
            let presentation = ConversationRecoveryPresentation.make(status: status, state: restored,
                lastError: "A native action may have changed the app.", canResume: true, canCompact: true)
            XCTAssertEqual(presentation.title, "Computer action needs review")
            XCTAssertEqual(presentation.action, .resume)
            XCTAssertTrue(presentation.isCritical)
            XCTAssertEqual(presentation.detail, "Native outcome unknown")
            XCTAssertFalse(presentation.title.contains("context"))
        }
    }

    func testIncompletePresentationKeepsMissingEvidenceAndOnlyExplicitResume() {
        var state = AgentRuntime.AgentState(task: "Create Calculator.swift")
        state.unconfirmedAtFinishStorage = ["files"]
        for allowed in [false, true] {
            let presentation = ConversationRecoveryPresentation.make(status: .incomplete, state: state,
                lastError: nil, canResume: allowed, canCompact: true)
            XCTAssertEqual(presentation.title, "Incomplete")
            XCTAssertEqual(presentation.detail, AgentRuntime.AgentCompletionGate.unconfirmedMessage(["files"])
                + "\nCalculator.swift")
            XCTAssertEqual(presentation.action, allowed ? .resume : nil)
            XCTAssertTrue(presentation.isCritical)
        }
    }

    func testIncompleteCardShowsOnlyCurrentMissingPathsAndKeepsError() {
        var state = AgentRuntime.AgentState(task: "Create A.swift and B.swift")
        XCTAssertEqual(state.requiredArtifactPaths, ["A.swift", "B.swift"])
        state.unconfirmedAtFinishStorage = ["files"]
        state.requiredArtifactBaselinesStorage = [.init(runID: state.id, path: "A.swift",
            status: .missing, contentSHA256: nil)]
        state.requiredArtifactReceipts = [.init(runID: state.id, path: "A.swift", revision: state.workspaceRevision,
            checkedAt: Date(), status: .present, contentSHA256: String(repeating: "a", count: 64))]
        let current = ConversationRecoveryPresentation.make(status: .incomplete, state: state,
            lastError: "Current build failed", canResume: true, canCompact: false)
        let missing = AgentRuntime.AgentCompletionGate.unconfirmedMessage(["files"])
        XCTAssertEqual(current.detail, "Current build failed\n" + missing + "\nB.swift")
        XCTAssertEqual(current.action, .resume)
        state.advanceWorkspaceRevision()
        let stale = ConversationRecoveryPresentation.make(status: .incomplete, state: state,
            lastError: "Current build failed", canResume: false, canCompact: true)
        XCTAssertEqual(stale.detail, "Current build failed\n" + missing + "\nA.swift\nB.swift")
        XCTAssertNil(stale.action)
        let duplicate = ConversationRecoveryPresentation.make(status: .incomplete, state: state,
            lastError: missing, canResume: false, canCompact: false)
        XCTAssertEqual(duplicate.detail, missing + "\nA.swift\nB.swift")
    }

    func testToolFailureAndAccessLossNeverBecomeContextLimitFromOldTraceOrErrorProse() {
        var state = AgentRuntime.AgentState(task: "Continue a native task")
        state.transition(to: .recovering, summary: "Earlier compaction", stopReason: .budgetExceeded)
        state.transition(to: .recovering, summary: "Latest tool refused", stopReason: .toolFailure)
        let toolFailure = ConversationRecoveryPresentation.make(status: .pausedResumable, state: state,
            lastError: "A tool mentioned context limit in its diagnostic", canResume: true, canCompact: true)
        XCTAssertEqual(toolFailure.title, "Task paused — operation failed")
        XCTAssertEqual(toolFailure.action, .resume)
        XCTAssertNotEqual(toolFailure.action, .compactAndContinue)
        let blocked = ConversationRecoveryPresentation.make(status: .pausedResumable, state: state,
            lastError: nil, canResume: false, canCompact: true)
        XCTAssertNil(blocked.action)

        state.computerRecoveryStorage = .applicationPermissionRequired
        let access = ConversationRecoveryPresentation.make(status: .pausedResumable, state: state,
            lastError: nil, canResume: true, canCompact: true)
        XCTAssertEqual(access.title, "Computer task paused")
        XCTAssertEqual(access.action, .resume)
        XCTAssertEqual(access.detail, AgentRuntime.ComputerRecoveryReason.applicationPermissionRequired.message)
    }

    func testOnlyExplicitContextStopsOfferCompactionAndOtherPausesKeepTheirCause() {
        for reason in [AgentRuntime.TraceStopReason.budgetExceeded, .compactionFailed] {
            var state = AgentRuntime.AgentState(task: "Recover the context")
            state.transition(to: .recovering, summary: "Context stopped", stopReason: reason)
            let presentation = ConversationRecoveryPresentation.make(status: .pausedResumable, state: state,
                lastError: nil, canResume: false, canCompact: true)
            XCTAssertEqual(presentation.action, .compactAndContinue)
            XCTAssertEqual(presentation.title, reason == .compactionFailed
                ? "Task paused — context recovery failed" : "Task paused — context limit reached")
        }
        let legacy = ConversationRecoveryPresentation.make(status: .pausedForContext,
            state: .init(task: "Legacy context pause"), lastError: nil, canResume: false, canCompact: true)
        XCTAssertEqual(legacy.action, .compactAndContinue)
        var budget = AgentRuntime.AgentState(task: "More bounded actions")
        budget.currentStep = budget.maximumSteps
        budget.stopReason = .maximumSteps
        budget.transition(to: .recovering, summary: "Old context checkpoint", stopReason: .budgetExceeded)
        let actions = ConversationRecoveryPresentation.make(status: .pausedResumable, state: budget,
            lastError: nil, canResume: true, canCompact: false)
        XCTAssertEqual(actions.title, "Task paused — action limit reached")
        XCTAssertEqual(actions.action, .resume)
        let paused = ConversationRecoveryPresentation.make(status: .pausedByUser, state: budget,
            lastError: nil, canResume: true, canCompact: false)
        XCTAssertEqual(paused.title, "Task paused")
        XCTAssertEqual(paused.action, .resume)
    }

    func testCurrentModeDistinguishesComputerAgentFilesAndCouncilWithoutChangingAccess() {
        let cases: [(Bool, Bool, String?, String)] = [
            (false, false, nil, "Chat"),
            (false, false, "Safari", "Computer · Safari"),
            (false, true, nil, "Agent · Files"),
            (false, true, "Safari", "Computer · Safari · Files"),
            (true, false, nil, "Council"),
            (true, true, nil, "Council · File Agent"),
            (true, false, "Safari", "Council"),
        ]
        for (council, files, computer, expected) in cases {
            XCTAssertEqual(ConversationModePresentation.label(councilEnabled: council,
                fileAgentEnabled: files, computerApplicationName: computer), expected)
        }
        // Read-only Folder is independent of the file-Agent flag and does not
        // turn Chat into Agent; Computer is explicit even with Files off.
        XCTAssertEqual(ConversationModePresentation.label(councilEnabled: false,
            fileAgentEnabled: false, computerApplicationName: nil), "Chat")
    }

    func testSelectedModelCompatibilityOffersDefaultToolsAndKeepsVisualComputerRequirements() throws {
        let textOnly = model("text-only", capabilities: .init(
            visionInput: .unavailable,
            videoInput: .unavailable,
            toolCalling: .unavailable
        ))
        XCTAssertNoThrow(try ComposerModelCompatibilityPolicy.validate(
            model: textOnly, requiresTools: false, hasImages: false, hasVideos: false
        ))
        XCTAssertNoThrow(try ComposerModelCompatibilityPolicy.validate(
            model: textOnly, requiresTools: true, hasImages: false, hasVideos: false
        ))
        XCTAssertThrowsError(try ComposerModelCompatibilityPolicy.validate(
            model: textOnly, requiresTools: false, requiresComputer: true, hasImages: false, hasVideos: false
        )) { error in
            guard case ComposerSubmissionError.unsupportedComputerModel = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
        XCTAssertThrowsError(try ComposerModelCompatibilityPolicy.validate(
            model: textOnly, requiresTools: false, hasImages: true, hasVideos: false
        )) { error in
            guard case ComposerSubmissionError.unsupportedAttachments = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }

        let capable = model("capable", capabilities: .init(
            visionInput: .declared,
            videoInput: .declared,
            toolCalling: .declared
        ))
        XCTAssertNoThrow(try ComposerModelCompatibilityPolicy.validate(
            model: capable,
            requiresTools: true,
            requiresComputer: true,
            hasImages: true,
            hasVideos: true
        ))

        let toolsWithoutVision = model("tools-without-vision", capabilities: .init(
            visionInput: .unavailable,
            toolCalling: .declared
        ))
        XCTAssertNoThrow(try ComposerModelCompatibilityPolicy.validate(
            model: toolsWithoutVision,
            requiresTools: false,
            requiresComputer: true,
            hasImages: false,
            hasVideos: false
        ))
        XCTAssertThrowsError(try ComposerModelCompatibilityPolicy.validate(
            model: toolsWithoutVision,
            requiresTools: false,
            requiresComputer: true,
            computerRequiresVision: true,
            hasImages: false,
            hasVideos: false
        )) { error in
            guard case ComposerSubmissionError.unsupportedVisualComputerModel = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertTrue(error.localizedDescription.contains("tools and image input"))
            XCTAssertTrue(error.localizedDescription.contains("draft is saved"))
        }
    }

    func testComputerAdmissionRequiresToolsAndNeverConvertsImagesToTextSupport() {
        for tools in [ModelCapabilityState.unavailable, .unknown] {
            XCTAssertEqual(ModelCapabilityAdmissionPolicy.failure(
                capabilities: .init(visionInput: .declared, toolCalling: tools),
                requiresTools: false, requiresComputer: true, hasImages: false, hasVideos: false),
                .computerRequiresTools)
        }
        XCTAssertNil(ModelCapabilityAdmissionPolicy.failure(
            capabilities: .init(visionInput: .unknown, toolCalling: .declared),
            requiresTools: false, requiresComputer: true, hasImages: false, hasVideos: false))
        XCTAssertEqual(ModelCapabilityAdmissionPolicy.failure(
            capabilities: .init(visionInput: .unavailable, toolCalling: .declared),
            requiresTools: false, requiresComputer: true, hasImages: true, hasVideos: false),
            .imageInputRequired)
        XCTAssertEqual(ModelCapabilityAdmissionPolicy.failure(
            capabilities: .init(visionInput: .declared, videoInput: .unavailable, toolCalling: .declared),
            requiresTools: false, requiresComputer: true, hasImages: false, hasVideos: true),
            .videoInputRequired)
    }

    @MainActor
    func testSelectedModelComputerCompatibilityFailsBeforeReplacingLoadedWeights() async throws {
        let selected = model("no-tools", capabilities: .init(toolCalling: .unavailable))
        var operations: [String] = []
        do {
            _ = try await ComposerSubmissionCoordinator().submit(
                model: selected,
                loadedModelIdentifier: { "/fixture/previous" },
                load: { _ in operations.append("load") },
                unload: { operations.append("unload") },
                isCurrent: { true },
                validateSelection: {
                    try ComposerModelCompatibilityPolicy.validate(
                        model: selected,
                        requiresTools: true,
                        requiresComputer: true,
                        hasImages: false,
                        hasVideos: false
                    )
                },
                send: { operations.append("send"); return true }
            )
            XCTFail("A selected model without native Computer support reached model replacement")
        } catch ComposerSubmissionError.unsupportedComputerModel {} catch {
            XCTFail("Unexpected error: \(error)")
        }
        XCTAssertTrue(operations.isEmpty)
    }

    func testDefaultFileProtocolPreservesChatImagesWithoutGrantingAgentMediaOrComputer() throws {
        let selected = model("image-chat-with-default-tools", capabilities: .init(visionInput: .declared, toolCalling: .unknown))
        XCTAssertEqual(selected.runtimeCapabilities.visionInput, .declared)
        XCTAssertNoThrow(try ComposerModelCompatibilityPolicy.validate(model: selected, requiresTools: false, hasImages: true, hasVideos: false))
        XCTAssertThrowsError(try ComposerModelCompatibilityPolicy.validate(model: selected, requiresTools: true, hasImages: true, hasVideos: false))
        XCTAssertThrowsError(try ComposerModelCompatibilityPolicy.validate(model: selected, requiresTools: false, requiresComputer: true,
            hasImages: false, hasVideos: false))
        XCTAssertFalse(ModelUsagePresentation(model: selected).modes.contains(.computer))
    }

    func testGGUFWithoutDeclaredToolsOffersDefaultAgentWithoutComputer() throws {
        let selected = model("ordinary-gguf", capabilities: .unknown, format: .gguf)
        XCTAssertTrue(DefaultToolProtocol.selected(for: selected))
        XCTAssertEqual(selected.runtimeCapabilities.toolCalling, .declared)
        XCTAssertEqual(ModelUsagePresentation(model: selected).modes, [.chat, .agent])
        XCTAssertNoThrow(try ComposerModelCompatibilityPolicy.validate(model: selected, requiresTools: true, hasImages: false, hasVideos: false))
        XCTAssertThrowsError(try ComposerModelCompatibilityPolicy.validate(model: selected, requiresTools: true,
            requiresComputer: true, hasImages: false, hasVideos: false))
    }

    @MainActor
    func testRejectedFinalControllerBoundaryKeepsComposerDraft() async throws {
        let selected = model("loaded-capable", capabilities: .init(
            visionInput: .declared,
            toolCalling: .declared
        ))
        let draft = ComposerDraft()
        draft.text = "Keep this task after controller rejection"
        draft.documents = [URL(fileURLWithPath: "/fixture/notes.txt")]
        let pending = draft.snapshot

        do {
            _ = try await ComposerSubmissionCoordinator().submit(
                model: selected,
                loadedModelIdentifier: { selected.id },
                load: { _ in XCTFail("An already loaded model must not reload") },
                isCurrent: { draft.snapshot == pending },
                validateSelection: {
                    try ComposerModelCompatibilityPolicy.validate(
                        model: selected,
                        requiresTools: true,
                        hasImages: false,
                        hasVideos: false
                    )
                },
                send: { false }
            )
            XCTFail("A rejected final controller send must surface as rejected")
        } catch ComposerSubmissionError.rejected {
            // PromptField clears only after a true result. The rejection keeps
            // the exact draft snapshot available for correction and retry.
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
        XCTAssertEqual(draft.snapshot, pending)
    }

    @MainActor
    private final class LoadGate {
        private var continuation: CheckedContinuation<Void, Never>?
        private var entered: CheckedContinuation<Void, Never>?
        private var hasEntered = false

        func suspend() async {
            await withCheckedContinuation { continuation in
                self.continuation = continuation
                hasEntered = true
                entered?.resume()
                entered = nil
            }
        }
        func waitUntilEntered() async {
            if hasEntered { return }
            await withCheckedContinuation { entered = $0 }
        }
        func release() {
            continuation?.resume()
            continuation = nil
        }
    }

    @MainActor
    func testUnloadedSendLoadsExactSharedSelectionOnceAndKeepsAttachments() async throws {
        let first = model("first")
        let selected = model("selected")
        let library = await library(models: [first, selected])
        library.selectedModelID = selected.id
        let draft = library.composerDraft(for: UUID())
        draft.text = "Read this attached document"
        draft.documents = [URL(fileURLWithPath: "/fixture/notes.txt")]
        draft.images = [URL(fileURLWithPath: "/fixture/image.png")]
        let pending = draft.snapshot
        var loadedID: String?
        var loads: [String] = []
        var sends: [ComposerDraftSnapshot] = []
        let accepted = try await ComposerSubmissionCoordinator().submit(
            model: try XCTUnwrap(library.selectedModel),
            loadedModelIdentifier: { loadedID },
            load: { requested in
                loads.append(requested.id)
                loadedID = requested.id
            },
            isCurrent: { draft.snapshot == pending },
            send: { sends.append(draft.snapshot); return true }
        )
        XCTAssertTrue(accepted)
        XCTAssertEqual(loads, [selected.id])
        XCTAssertEqual(sends, [pending])
        draft.clear(ifMatching: pending)
        XCTAssertEqual(draft.text, "")
        XCTAssertTrue(draft.images.isEmpty && draft.documents.isEmpty)
    }

    @MainActor
    func testAlreadyLoadedExactSelectionSendsWithoutReloadAndDifferentModelRequiresUnload() async throws {
        let selected = model("selected")
        let coordinator = ComposerSubmissionCoordinator()
        var loads = 0
        var sends = 0
        let accepted = try await coordinator.submit(
            model: selected, loadedModelIdentifier: { selected.id },
            load: { _ in loads += 1 }, isCurrent: { true },
            send: { sends += 1; return true }
        )
        XCTAssertTrue(accepted)
        do {
            _ = try await coordinator.submit(
                model: selected, loadedModelIdentifier: { self.model("different").id },
                load: { _ in loads += 1 }, isCurrent: { true },
                send: { sends += 1; return true }
            )
            XCTFail("A different loaded model must not receive the selected-model prompt")
        } catch ComposerSubmissionError.replacementRequired {} catch { XCTFail("\(error)") }
        XCTAssertEqual(loads, 0)
        XCTAssertEqual(sends, 1)
    }

    @MainActor
    func testExplicitSwitchAndSendUnloadsOldModelThenLoadsExactSelectionOnce() async throws {
        let previous = model("previous")
        let selected = model("selected")
        var loadedID: String? = previous.id
        var operations: [String] = []
        let draft = ComposerDraft()
        draft.text = "Send with the selected model"
        draft.documents = [URL(fileURLWithPath: "/fixture/notes.txt")]
        let pending = draft.snapshot
        let accepted = try await ComposerSubmissionCoordinator().submit(
            model: selected, loadedModelIdentifier: { loadedID },
            load: { requested in
                operations.append("load:\(requested.id)")
                loadedID = requested.id
            },
            unload: { operations.append("unload:\(loadedID ?? "missing")"); loadedID = nil },
            isCurrent: { draft.snapshot == pending },
            send: { operations.append("send:\(loadedID ?? "missing")"); return true }
        )
        XCTAssertTrue(accepted)
        XCTAssertEqual(operations, ["unload:\(previous.id)", "load:\(selected.id)", "send:\(selected.id)"])
        XCTAssertEqual(draft.snapshot, pending)
        draft.clear(ifMatching: pending)
        XCTAssertTrue(draft.text.isEmpty && draft.documents.isEmpty)
    }

    @MainActor
    func testCancelWhileSwitchUnloadsNeverLoadsReplacementOrConsumesDraft() async throws {
        let selected = model("selected")
        let gate = LoadGate()
        let draft = ComposerDraft()
        draft.text = "Retain this cancelled switch"
        draft.images = [URL(fileURLWithPath: "/fixture/image.png")]
        let pending = draft.snapshot
        var loadedID: String? = model("previous").id
        var loads = 0
        var sends = 0
        let task = Task { @MainActor in
            try await ComposerSubmissionCoordinator().submit(
                model: selected, loadedModelIdentifier: { loadedID },
                load: { _ in loads += 1; loadedID = selected.id },
                unload: { await gate.suspend(); loadedID = nil },
                isCurrent: { true }, send: { sends += 1; return true }
            )
        }
        await gate.waitUntilEntered()
        task.cancel()
        gate.release()
        do { _ = try await task.value; XCTFail("Cancelled switch continued to replacement load") }
        catch is CancellationError {} catch { XCTFail("\(error)") }
        XCTAssertNil(loadedID)
        XCTAssertEqual(loads, 0)
        XCTAssertEqual(sends, 0)
        XCTAssertEqual(draft.snapshot, pending)
    }

    @MainActor
    func testSwitchRefusesBusyRuntimeAndChangedAuthorityAfterUnloading() async throws {
        let selected = model("selected")
        for boundary in ["initial-busy", "after-unload-busy", "after-unload-changed"] {
            var loadedID: String? = model("previous").id
            var available = boundary != "initial-busy"
            var current = true
            var unloads = 0
            var loads = 0
            var sends = 0
            do {
                _ = try await ComposerSubmissionCoordinator().submit(
                    model: selected, loadedModelIdentifier: { loadedID },
                    load: { _ in loads += 1 },
                    unload: {
                        unloads += 1
                        loadedID = nil
                        if boundary == "after-unload-busy" { available = false }
                        if boundary == "after-unload-changed" { current = false }
                    },
                    isCurrent: { current }, isRuntimeAvailable: { available },
                    send: { sends += 1; return true }
                )
                XCTFail("Invalid switch boundary was ignored: \(boundary)")
            } catch ComposerSubmissionError.busy {
                XCTAssertNotEqual(boundary, "after-unload-changed")
            } catch ComposerSubmissionError.changed {
                XCTAssertEqual(boundary, "after-unload-changed")
            } catch { XCTFail("\(error)") }
            XCTAssertEqual(unloads, boundary == "initial-busy" ? 0 : 1)
            XCTAssertEqual(loads, 0)
            XCTAssertEqual(sends, 0)
        }
    }

    @MainActor
    func testDuplicateSendWhileLoadSuspendedDoesNotLoadOrSendTwice() async throws {
        let gate = LoadGate()
        let selected = model("selected")
        let coordinator = ComposerSubmissionCoordinator()
        var loadedID: String?
        var loads = 0
        var sends = 0
        let first = Task { @MainActor in
            try await coordinator.submit(
                model: selected, loadedModelIdentifier: { loadedID },
                load: { _ in loads += 1; await gate.suspend(); loadedID = selected.id },
                isCurrent: { true }, send: { sends += 1; return true }
            )
        }
        await gate.waitUntilEntered()
        let duplicate = try await coordinator.submit(
            model: selected, loadedModelIdentifier: { loadedID },
            load: { _ in loads += 1 }, isCurrent: { true },
            send: { sends += 1; return true }
        )
        XCTAssertFalse(duplicate)
        gate.release()
        let accepted = try await first.value
        XCTAssertTrue(accepted)
        XCTAssertEqual(loads, 1)
        XCTAssertEqual(sends, 1)
    }

    @MainActor
    func testCancelledLoadCannotSendEvenIfLoaderReturnsSuccessfully() async throws {
        let selected = model("selected")
        let gate = LoadGate()
        let draft = ComposerDraft()
        draft.text = "Keep my draft"
        draft.videos = [URL(fileURLWithPath: "/fixture/drone.mov")]
        let pending = draft.snapshot
        var loadedID: String?
        var sends = 0
        let task = Task { @MainActor in
            try await ComposerSubmissionCoordinator().submit(
                model: selected, loadedModelIdentifier: { loadedID },
                load: { _ in await gate.suspend(); loadedID = selected.id },
                isCurrent: { true }, send: { sends += 1; return true }
            )
        }
        await gate.waitUntilEntered()
        task.cancel()
        gate.release()
        do { _ = try await task.value; XCTFail("Cancelled preparation sent a prompt") }
        catch is CancellationError {} catch { XCTFail("\(error)") }
        XCTAssertEqual(sends, 0)
        XCTAssertEqual(draft.snapshot, pending)
    }

    @MainActor
    func testLoadFailureAndChangedDraftKeepOriginalAttachmentsAndNeverSend() async throws {
        let selected = model("selected")
        let draft = ComposerDraft()
        draft.text = "Initial draft"
        draft.documents = [URL(fileURLWithPath: "/fixture/notes.txt")]
        let pending = draft.snapshot
        var loadedID: String?
        var sends = 0
        let coordinator = ComposerSubmissionCoordinator()
        do {
            _ = try await coordinator.submit(
                model: selected, loadedModelIdentifier: { nil },
                load: { _ in throw Failure.loading }, isCurrent: { true },
                send: { sends += 1; return true }
            )
            XCTFail("Load failure was ignored")
        } catch Failure.loading {} catch { XCTFail("\(error)") }
        XCTAssertEqual(draft.snapshot, pending)
        do {
            _ = try await coordinator.submit(
                model: selected, loadedModelIdentifier: { loadedID },
                load: { _ in loadedID = selected.id; draft.text = "Edited during loading" },
                isCurrent: { draft.snapshot == pending },
                send: { sends += 1; return true }
            )
            XCTFail("A stale draft was submitted")
        } catch ComposerSubmissionError.changed {} catch { XCTFail("\(error)") }
        draft.clear(ifMatching: pending)
        XCTAssertEqual(draft.text, "Edited during loading")
        XCTAssertEqual(draft.documents, pending.documents)
        XCTAssertEqual(sends, 0)
    }

    @MainActor
    func testAuthorityAndModelChangesDuringLoadingInvalidatePreparedSend() async throws {
        let selected = model("selected")
        let alternate = model("alternate")
        let library = await library(models: [selected, alternate])
        let runtime = RuntimeCoordinator()
        let thread = ChatThread()
        let mutations: [() -> Void] = [
            { thread.agentMode.toggle() },
            { thread.projectPath = "/fixture/changed" },
            { thread.workspaceAccessMode = .fullAccessInFolder },
            { thread.systemPrompt += " changed" },
            { thread.reasoningStrength = .high },
            { thread.councilEnabled.toggle() },
            {
                library.selectedModelID = alternate.id
                library.selectedModelID = selected.id
            },
        ]
        for mutate in mutations {
            let expected = ComposerSubmissionContext(thread: thread, library: library, runtime: runtime)
            var loadedID: String?
            var sends = 0
            do {
                _ = try await ComposerSubmissionCoordinator().submit(
                    model: selected, loadedModelIdentifier: { loadedID },
                    load: { _ in mutate(); loadedID = selected.id },
                    isCurrent: {
                        ComposerSubmissionContext(thread: thread, library: library, runtime: runtime) == expected
                    }, send: { sends += 1; return true }
                )
                XCTFail("Changed task authority or model choice was ignored")
            } catch ComposerSubmissionError.changed {} catch { XCTFail("\(error)") }
            XCTAssertEqual(sends, 0)
        }
        let otherThread = ChatThread()
        XCTAssertNotEqual(
            ComposerSubmissionContext(thread: thread, library: library, runtime: runtime),
            ComposerSubmissionContext(thread: otherThread, library: library, runtime: runtime)
        )
    }

    @MainActor
    func testSharedSelectionDoesNotRevertAfterOldModelLoadAndDraftSurvivesTaskSwitch() async {
        let first = model("first")
        let second = model("second")
        let library = await library(models: [first, second])
        library.selectedModelID = second.id
        library.reconcileSelection(preferredModelID: first.id)
        XCTAssertEqual(library.selectedModel?.id, second.id)
        let threadID = UUID()
        let draft = library.composerDraft(for: threadID)
        draft.text = "Unsent"
        draft.documents = [URL(fileURLWithPath: "/fixture/notes.txt")]
        XCTAssertTrue(library.composerDraft(for: UUID()).text.isEmpty)
        XCTAssertTrue(library.composerDraft(for: threadID) === draft)
        XCTAssertEqual(library.composerDraft(for: threadID).snapshot, draft.snapshot)
    }

    @MainActor
    private func library(models: [DiscoveredModel]) async -> ModelLibrary {
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false, scanner: Catalog(models: models))
        await library.scan()
        return library
    }

    private struct Catalog: ModelCatalogScanning {
        let models: [DiscoveredModel]
        func scan(roots: [URL]) async throws -> ModelCatalogSnapshot { .init(models: models) }
    }

    private func model(
        _ name: String,
        capabilities: ModelCapabilities = .unknown,
        format: ModelPackageFormat = .mlxSafetensors
    ) -> DiscoveredModel {
        DiscoveredModel(name: name, inspection: ModelPackageInspection(
            canonicalURL: URL(fileURLWithPath: "/fixture/\(name)", isDirectory: true),
            format: format, architecture: "qwen3", kind: .llm,
            capabilities: capabilities, weightLayout: .single("model.safetensors"),
            ggufHeader: nil, sizeBytes: 1, incompatibilities: [],
            preOpensThinking: false, directEntryCount: 1, isModelPackage: true
        ))
    }
}

final class QueuedTurnsLayoutTests: XCTestCase {
    func testViewportFollowsItsRowsUpToAboutThree() {
        XCTAssertEqual(QueuedTurnsLayoutPolicy.viewportHeight(contentHeight: 0), 16)
        XCTAssertEqual(QueuedTurnsLayoutPolicy.viewportHeight(contentHeight: .nan), 16)
        XCTAssertEqual(QueuedTurnsLayoutPolicy.viewportHeight(contentHeight: .infinity), 16)
        XCTAssertEqual(QueuedTurnsLayoutPolicy.viewportHeight(contentHeight: 26.2), 27)
        XCTAssertEqual(QueuedTurnsLayoutPolicy.viewportHeight(contentHeight: 500), 82)
    }

    @MainActor
    func testOneShortQueuedRequestAddsARowNotAFixedPanel() async throws {
        let empty = try await composerHeight(queued: [])
        let one = try await composerHeight(queued: ["так же расскажи что улучшить в этом проекте?"])
        let many = try await composerHeight(queued: (1...8).map { "Queued request \($0)" })
        // Eight rows fill the capped viewport, so the panel's own chrome
        // (header, spacing, padding) is what remains above that cap.
        let chrome = (many - empty) - QueuedTurnsLayoutPolicy.maximumViewportHeight
        let oneRowViewport = (one - empty) - chrome
        XCTAssertGreaterThan(chrome, 0)
        XCTAssertGreaterThanOrEqual(oneRowViewport, QueuedTurnsLayoutPolicy.minimumViewportHeight)
        XCTAssertLessThan(oneRowViewport, 40, "one queued request must not open an 82-point panel")
    }

    @MainActor
    private func composerHeight(queued prompts: [String]) async throws -> CGFloat {
        let field = PromptField(
            isGenerating: true, isModelLoaded: true, isInputEnabled: true,
            disabledPlaceholder: "", supportsImages: false, supportsVideo: false,
            attachmentsEnabled: false, maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes,
            queuedTurns: prompts.map { QueuedTurn(prompt: $0) },
            onSend: { _, _, _, _ in false },
            onQueue: { _, _, _, _, _, _ in false },
            onRemoveQueuedTurn: { _ in }, onStop: {}
        )
        let host = NSHostingView(rootView: field.frame(width: 720))
        host.setFrameSize(NSSize(width: 720, height: 400))
        for _ in 0..<4 {
            host.layoutSubtreeIfNeeded()
            try await Task.sleep(for: .milliseconds(30))
        }
        let size = host.fittingSize
        XCTAssertTrue(size.height.isFinite)
        if let directory = ProcessInfo.processInfo.environment["LLMINI_QUEUE_LAYOUT_SNAPSHOT_DIR"] {
            host.setFrameSize(size)
            host.layoutSubtreeIfNeeded()
            if let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) {
                host.cacheDisplay(in: host.bounds, to: bitmap)
                let url = URL(fileURLWithPath: directory).appendingPathComponent("queue-\(prompts.count).png")
                try bitmap.representation(using: .png, properties: [:])?.write(to: url)
            }
        }
        return size.height
    }
}

extension ComposerSubmissionTests {
    @MainActor
    func testDictationCancelReleasesCapturedComposerAndDraft() {
        final class Composer {
            let dictation: SpeechDictation
            var draft = String(repeating: "private draft", count: 1_024)
            init(_ dictation: SpeechDictation) { self.dictation = dictation }
        }
        let dictation = SpeechDictation()
        var composer: Composer? = Composer(dictation)
        weak var retainedComposer = composer
        dictation.onTranscript = { [owner = composer!] transcript in owner.draft = transcript }
        dictation.onFailure = { [owner = composer!] _ in owner.draft = "failed" }
        dictation.stop()
        dictation.onTranscript?("final transcript after ordinary Stop")
        XCTAssertEqual(composer?.draft, "final transcript after ordinary Stop")
        dictation.cancel()
        composer = nil
        XCTAssertNil(retainedComposer)
        XCTAssertNil(dictation.onTranscript)
        XCTAssertNil(dictation.onFailure)
    }

}


extension ComposerSubmissionTests {
    @MainActor
    func testInterruptedCouncilHistoryDoesNotKeepItsElapsedTimeLive() throws {
        let saved = CouncilFlowState.Stage(id: .critic, status: .running, model: "Fixture", activeSeconds: 12)
        let restored = try JSONDecoder().decode(CouncilFlowState.Stage.self, from: JSONEncoder().encode(saved))
        for status in [AgentRunStatus.queued, .compacting, .recovering, .retryBackoff, .waitingForApproval,
                       .completed, .incomplete, .cancelled, .failed, .pausedResumable, .pausedForContext,
                       .pausedByUser, .interruptedByShutdown] {
            XCTAssertFalse(CouncilStageRows.usesLiveElapsedTime(restored, runStatus: status), status.rawValue)
        }
        XCTAssertTrue(CouncilStageRows.usesLiveElapsedTime(restored, runStatus: .running))
        for status in [CouncilFlowState.Status.waiting, .completed, .interrupted, .failed] {
            var finished = restored; finished.status = status
            XCTAssertFalse(CouncilStageRows.usesLiveElapsedTime(finished, runStatus: .running))
        }
        XCTAssertEqual(restored, saved, "Presentation must not rewrite the saved resumable stage")
    }
}


extension ComposerSubmissionTests {
    func testP1DCopiedAudioAccountsPlanarAndInterleavedFramesAndRejectsFormatDrift() async throws {
        for interleaved in [false, true] {
            let format = try XCTUnwrap(AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 48000, channels: 2, interleaved: interleaved))
            let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 128)); buffer.frameLength = 64
            let list = UnsafeMutableAudioBufferListPointer(buffer.mutableAudioBufferList)
            for item in list { memset(item.mData!, 0x11, Int(item.mDataByteSize)) }
            let audio = DictationAudioQueue(); audio.append(buffer, expectedFormat: format)
            for item in list { memset(item.mData!, 0x22, Int(item.mDataByteSize)) }
            let next = try await audio.next()
            let copy = try XCTUnwrap(next)
            XCTAssertEqual(copy.bytes, 64 * 2 * 4)
            XCTAssertEqual(copy.buffer.frameLength, 64)
            XCTAssertNotEqual(copy.buffer, buffer)
            XCTAssertEqual(UnsafeMutableAudioBufferListPointer(copy.buffer.mutableAudioBufferList)[0].mData!.load(as: UInt8.self), 0x11)
            XCTAssertEqual(audio.accounting.acceptedFrames, 64); XCTAssertEqual(audio.accounting.deliveredFrames, 64)
            XCTAssertEqual(audio.accounting.queuedBytes, 0)
            let other = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
            audio.append(buffer, expectedFormat: other)
            do { _ = try await audio.next(); XCTFail("Format drift was silently ignored") } catch is SpeechDictation.Failure { }
            XCTAssertEqual(audio.accounting.lostFrames, 64)
        }
    }

    func testP1DStalledAudioConsumerFailsExplicitlyAndReleasesQueuedStorage() async throws {
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1))
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 65536)); buffer.frameLength = 65536
        let audio = DictationAudioQueue()
        for _ in 0...DictationAudioQueue.maximumBuffers { audio.append(buffer, expectedFormat: format) }
        XCTAssertEqual(audio.accounting.queuedBytes, 0); XCTAssertEqual(audio.accounting.queuedBuffers, 0)
        XCTAssertEqual(audio.accounting.acceptedFrames, 16 * 65536)
        XCTAssertEqual(audio.accounting.lostFrames, 17 * 65536)
        do { _ = try await audio.next(); XCTFail("Audio loss must be explicit") } catch is SpeechDictation.Failure { }
        let oversize = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 300000)); oversize.frameLength = 300000
        let bounded = DictationAudioQueue(); bounded.append(oversize, expectedFormat: format)
        XCTAssertEqual(bounded.accounting.acceptedFrames, 0)
        do { _ = try await bounded.next(); XCTFail("Oversized packet accepted") } catch is SpeechDictation.Failure { }
    }

    func testP1DAudioCancelJoinsBlockedConsumerAndFinishDrainsExactly() async throws {
        let audio = DictationAudioQueue()
        let consumer = Task { try await audio.next() }
        consumer.cancel()
        do { _ = try await consumer.value; XCTFail("Cancelled consumer succeeded") } catch is CancellationError { }
        XCTAssertEqual(audio.accounting.queuedBytes, 0)
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1))
        let source = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 480)); source.frameLength = 480
        let drain = DictationAudioQueue(); drain.append(source, expectedFormat: format); drain.finish()
        let packet = try await drain.next(); XCTAssertEqual(packet?.buffer.frameLength, 480)
        let end = try await drain.next(); XCTAssertNil(end)
        let convertedFormat = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
        let converter = DictationBufferConverter(from: format, to: convertedFormat)
        let converted = try converter.convert(try XCTUnwrap(packet).buffer)
        XCTAssertEqual(converted.format, convertedFormat); XCTAssertGreaterThan(converted.frameLength, 0)
        XCTAssertLessThanOrEqual(try DictationAudioQueue.byteCount(converted), DictationAudioQueue.maximumPacketBytes)
    }
}


extension ComposerSubmissionTests {
    func testP1DAudioFeederCancelJoinsAnInFlightCopiedPacket() async throws {
        final class Probe: @unchecked Sendable {
            let entered = DispatchSemaphore(value: 0), release = DispatchSemaphore(value: 0)
            let lock = NSLock(); var joined = false; var consumed = 0; var errors = 0
        }
        let probe = Probe()
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1))
        let feeder = DictationAudioFeeder(inputFormat: format, outputFormat: format, consume: { packet in
            XCTAssertEqual(packet.bytes, 256)
            probe.entered.signal(); probe.release.wait()
            probe.lock.withLock { probe.consumed += 1 }
        }, end: {}, failure: { _ in probe.lock.withLock { probe.errors += 1 } })
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 64)); buffer.frameLength = 64
        feeder.append(buffer)
        XCTAssertEqual(probe.entered.wait(timeout: .now() + 3), .success)
        feeder.append(buffer)
        let cancel = Task { await feeder.cancel(); probe.lock.withLock { probe.joined = true } }
        try await Task.sleep(for: .milliseconds(40))
        XCTAssertFalse(probe.lock.withLock { probe.joined })
        XCTAssertEqual(feeder.audio.accounting.queuedBytes, 0)
        probe.release.signal(); await cancel.value
        XCTAssertTrue(probe.lock.withLock { probe.joined }); XCTAssertEqual(probe.consumed, 1); XCTAssertEqual(probe.errors, 0)
        feeder.append(buffer); XCTAssertEqual(feeder.audio.accounting.queuedBytes, 0)
    }

    func testP1DAudioFeederPropagatesStalledAnalyzerLossAndJoinsFailureCleanup() async throws {
        final class Probe: @unchecked Sendable { let lock = NSLock(); var errors = 0; var count = 0 }
        let probe = Probe()
        let format = try XCTUnwrap(AVAudioFormat(standardFormatWithSampleRate: 16000, channels: 1))
        let (stream, continuation) = AsyncStream<DictationAudioPacket>.makeStream(bufferingPolicy: .bufferingOldest(1))
        let feeder = DictationAudioFeeder(inputFormat: format, outputFormat: format, consume: { packet in
            probe.lock.withLock { probe.count += 1 }
            if case .dropped = continuation.yield(packet) { throw SpeechDictation.Failure.audioProcessing }
        }, end: { continuation.finish() }, failure: { _ in probe.lock.withLock { probe.errors += 1 } })
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 64)); buffer.frameLength = 64
        feeder.append(buffer); feeder.append(buffer)
        await feeder.finish()
        XCTAssertEqual(probe.count, 2); XCTAssertEqual(probe.errors, 1); XCTAssertEqual(feeder.audio.accounting.queuedBytes, 0)
        var count = 0; for await _ in stream { count += 1 }; XCTAssertEqual(count, 1)
    }
}

@MainActor
private final class P1DDictationBackend: DictationBackend {
    let ordered = OrderedDictationSession(grace: .milliseconds(60), endAudio: {}, cancelRecognition: {})
    var onText: ((String) -> Void)? { get { ordered.onText } set { ordered.onText = newValue } }
    var onFailure: ((Error) -> Void)? { get { ordered.onFailure } set { ordered.onFailure = newValue } }
    var onFinished: (() -> Void)? { get { ordered.onFinished } set { ordered.onFinished = newValue } }
    func audioSink(inputFormat: AVAudioFormat) -> @Sendable (AVAudioPCMBuffer) -> Void { { _ in } }
    func finish() async { await ordered.finish() }
    func cancel() async { await ordered.cancel() }
}

extension ComposerSubmissionTests {
    @MainActor
    func testP1DRecognizerCallbacksAreOrderedAndStopJoinsFinalErrorOrMissingTerminal() async throws {
        for mode in 0..<3 {
            var ended = 0, cancelled = 0, text: [String] = [], errors = 0, terminal = 0
            let session = OrderedDictationSession(grace: .milliseconds(30), endAudio: { ended += 1 }, cancelRecognition: { cancelled += 1 })
            session.onText = { text.append($0) }; session.onFailure = { _ in errors += 1 }; session.onFinished = { terminal += 1 }
            let callbacks = session.callbacks
            let producer = Task.detached {
                for index in 0..<12 { callbacks.append(text: String(index)) }
                if mode == 0 { callbacks.append(text: "final", final: true) }
                if mode == 1 { callbacks.append(text: "partial before error", error: Failure.loading) }
            }
            await producer.value
            let start = ContinuousClock.now
            await session.finish()
            XCTAssertLessThan(start.duration(to: .now), .seconds(2))
            XCTAssertEqual(Array(text.prefix(12)), (0..<12).map(String.init))
            XCTAssertEqual(text.last, mode == 0 ? "final" : mode == 1 ? "partial before error" : "11")
            XCTAssertEqual(errors, mode == 1 ? 1 : 0); XCTAssertEqual(terminal, 1)
            XCTAssertEqual(ended, 1); XCTAssertEqual(cancelled, 1)
            callbacks.append(text: "late", error: Failure.loading, final: true)
            await Task.yield(); XCTAssertFalse(text.contains("late")); XCTAssertEqual(errors, mode == 1 ? 1 : 0)
            await session.cancel(); await session.cancel()
            XCTAssertEqual(ended, 1); XCTAssertEqual(cancelled, 1)
        }
    }

    @MainActor
    func testP1DRecognizerCancellationGatesAlreadyQueuedCallbacksAndOverflowIsExplicit() async {
        let session = OrderedDictationSession(grace: .milliseconds(30), endAudio: {}, cancelRecognition: {})
        var text: [String] = [], errors = 0
        session.onText = { text.append($0) }; session.onFailure = { _ in errors += 1 }
        session.callbacks.append(text: "queued")
        await session.cancel()
        session.callbacks.append(text: "late", error: Failure.loading, final: true)
        await Task.yield(); XCTAssertTrue(text.isEmpty); XCTAssertEqual(errors, 0)
        let overloaded = OrderedDictationSession(grace: .milliseconds(30), endAudio: {}, cancelRecognition: {})
        overloaded.onFailure = { _ in errors += 1 }
        for index in 0..<40 { overloaded.callbacks.append(text: String(index)) }
        await overloaded.finish(); XCTAssertEqual(errors, 1)
        await overloaded.cancel()
    }

    @MainActor
    func testP1DActualDictationStopKeepsFinalTextAndCancelDuringStopJoinsReader() async throws {
        let backend = P1DDictationBackend(), dictation = SpeechDictation(backendFactory: { _ in backend })
        var text: [String] = [], errors = 0
        dictation.onTranscript = { text.append($0) }; dictation.onFailure = { _ in errors += 1 }
        dictation.start(locale: Locale(identifier: "en-US"))
        let deadline = ContinuousClock.now + .seconds(3)
        while dictation.state != .listening, ContinuousClock.now < deadline { await Task.yield() }
        XCTAssertEqual(dictation.state, .listening)
        dictation.stop(); XCTAssertEqual(dictation.state, .processing)
        backend.ordered.callbacks.append(text: "final", final: true)
        while dictation.state != .idle, ContinuousClock.now < deadline { await Task.yield() }
        XCTAssertEqual(text, ["final"]); XCTAssertEqual(errors, 0); XCTAssertEqual(dictation.state, .idle)
        let stoppingBackend = P1DDictationBackend(), stopping = SpeechDictation(backendFactory: { _ in stoppingBackend })
        stopping.onTranscript = { text.append($0) }
        stopping.start(locale: Locale(identifier: "en-US"))
        while stopping.state != .listening, ContinuousClock.now < deadline { await Task.yield() }
        stopping.stop(); XCTAssertEqual(stopping.state, .processing)
        await stopping.cancelAndWait()
        stoppingBackend.ordered.callbacks.append(text: "cancelled final", final: true)
        await Task.yield()
        XCTAssertEqual(stopping.state, .idle); XCTAssertEqual(text, ["final"])
        XCTAssertNil(stopping.onTranscript); XCTAssertNil(stopping.onFailure)
        await dictation.cancelAndWait()
    }

    @MainActor
    func testP1DDictationCancelledPreparationRetainsJoinAndCannotPublishIntoAnotherDraft() async throws {
        var release: CheckedContinuation<any DictationBackend, Never>?, factories = 0, joined = false
        let backend = P1DDictationBackend()
        let dictation = SpeechDictation(backendFactory: { _ in
            factories += 1
            return await withCheckedContinuation { release = $0 }
        })
        var text: [String] = []
        dictation.onTranscript = { text.append($0) }
        dictation.start(locale: Locale(identifier: "en-US"))
        let deadline = ContinuousClock.now + .seconds(3)
        while release == nil, ContinuousClock.now < deadline { await Task.yield() }
        XCTAssertNotNil(release)
        let cancellation = Task { await dictation.cancelAndWait(); joined = true }
        while dictation.state != .processing, ContinuousClock.now < deadline { await Task.yield() }
        dictation.start(locale: Locale(identifier: "fr-FR"))
        XCTAssertFalse(joined); XCTAssertEqual(factories, 1)
        release?.resume(returning: backend); release = nil
        await cancellation.value
        backend.ordered.callbacks.append(text: "stale", final: true)
        await Task.yield()
        XCTAssertTrue(joined); XCTAssertEqual(dictation.state, .idle); XCTAssertTrue(text.isEmpty)
        XCTAssertNil(dictation.onTranscript)
    }
}
