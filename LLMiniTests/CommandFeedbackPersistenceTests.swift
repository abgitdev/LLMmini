import Foundation
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

/// Synthetic model output, real approved SwiftPM process and durable app-owned
/// tool feedback. This is controller integration, not physical-model/UI proof.
final class CommandFeedbackPersistenceTests: XCTestCase {
    @MainActor
    func testDeclineInstructionToolCardSurvivesReopeningTheLocalStore() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent("DeclineHistory-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let storeURL = directory.appendingPathComponent("Chats.store")
        let store = try ChatStore(localStoreURL: storeURL)
        let thread = try store.createThread(mode: .local)
        let controller = ChatController(persistence: store.persistence)
        let capture = ApprovalInstructionCapture()
        let instruction = "Explain the command instead.\nDo not change \"café.txt\"."
        capture.instruction = instruction
        let card = ApprovalInstructionScope.$current.withValue(capture) {
            controller.appendToolCard(name: "terminal", summary: "printf proposed-command",
                result: "The user declined the terminal command", outcomeKind: .declined, thread: thread)
        }
        XCTAssertEqual(try XCTUnwrap(card).toolUserInstruction, instruction)
        let oldCard = try XCTUnwrap(controller.appendToolCard(name: "read_file", summary: "README.md",
            result: "Existing read result", thread: thread))
        XCTAssertNil(oldCard.toolUserInstruction)
        try store.saveLocalChanges()

        let fresh = ModelContext(try LocalChatStore.makeContainer(at: storeURL))
        let saved = try XCTUnwrap(fresh.fetch(FetchDescriptor<ChatThread>()).first { $0.id == thread.id })
        let savedCard = try XCTUnwrap(saved.messages.first { $0.toolName == "terminal" })
        XCTAssertEqual(savedCard.toolUserInstruction, instruction)
        XCTAssertEqual(savedCard.toolOutcomeKind, .declined)
        XCTAssertEqual(savedCard.content, "The user declined the terminal command")
        XCTAssertNil(saved.messages.first { $0.toolName == "read_file" }?.toolUserInstruction)
        let history = try controller.rehydrationHistory(thread: saved,
            excludingUserMessage: nil, excluding: nil, limit: 0)
        XCTAssertEqual(history.messages.map(\.content), [ApprovalInstructionScope.modelInstruction(instruction)])
        XCTAssertEqual(history.ggufMessages.first?.role, "user")
        try store.shutdown()
    }

    @MainActor
    func testLaunchPermissionNoticePersistsWithoutChangingSummary() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent("LaunchNotice-\(UUID())")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("Chats.store")
        let store = try ChatStore(localStoreURL: url)
        let thread = try store.createThread(mode: .local)
        let controller = ChatController(persistence: store.persistence)
        let original = "Calculator · window shown"
        let card = try XCTUnwrap(controller.appendToolCard(name: "launch_app", summary: original,
            result: AppWindowCapture.permissionMessage, thread: thread, screenRecordingNotice: true))
        XCTAssertEqual(card.toolSummary, original)
        XCTAssertEqual(card.toolScreenRecordingNotice, true)
        try store.saveLocalChanges()
        let fresh = ModelContext(try LocalChatStore.makeContainer(at: url))
        let saved = try XCTUnwrap(fresh.fetch(FetchDescriptor<ChatThread>()).first { $0.id == thread.id })
        let restored = try XCTUnwrap(saved.messages.first { $0.toolName == "launch_app" })
        XCTAssertEqual(restored.toolSummary, original)
        XCTAssertEqual(restored.toolScreenRecordingNotice, true)
        let snapshot = try XCTUnwrap(MessageDisplaySnapshot(restored))
        XCTAssertTrue(snapshot.toolScreenRecordingNotice)
        XCTAssertEqual(snapshot.toolSummary, original)
        try store.shutdown()
    }

    @MainActor
    func testStoredCommandResultToneUsesTypedFailureAndEvidenceSource() throws {
        let container = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(container)
        let owner = ChatPersistenceCoordinator(contexts: [context])
        let session = try owner.session(for: context, operation: "record command tone fixtures")
        func feedback(
            kind: AgentRuntime.ToolOutcomeKind = .succeeded,
            counts: (Int, Int)? = (1, 1),
            source: ProjectCommandFeedback.TestCountSource? = .swiftPMStructuredArtifacts,
            effect: AgentRuntime.ProjectWorkspaceEffect = .unchanged
        ) -> ProjectCommandFeedback {
            let receipt = AgentRuntime.ProjectCommandReceipt(
                commandKind: source == .legacyTranscript ? "xcodebuild" : "swift",
                action: "test", packageManifestPath: source == .legacyTranscript ? nil : "Package.swift",
                testFilter: nil, configuration: "debug",
                processExitStatus: kind == .failed && counts?.1 == 0 && counts?.0 != 0 ? 1 : 0,
                terminationSignal: nil, executedTests: counts?.0, passedTests: counts?.1,
                workspaceEffect: effect
            )
            return ProjectCommandFeedback(outcome: .init(
                kind: kind, payload: "", error: nil, projectCommandReceipt: receipt,
                processMayHaveStarted: true, projectWorkspaceEffect: effect
            ), testCountSource: counts == nil ? nil : source)
        }
        let fixtures: [(String, ProjectCommandFeedback?, AgentRuntime.ToolOutcomeKind, ToolActivityPresentation.ResultTone)] = [
            ("structured green", feedback(), .succeeded, .success),
            ("structured red", feedback(kind: .failed, counts: (1, 0)), .failed, .failure),
            ("scope changed", feedback(kind: .failed, effect: .changed), .failed, .failure),
            ("scope unavailable", feedback(kind: .failed, effect: .unverifiable), .failed, .failure),
            ("legacy counts", feedback(source: .legacyTranscript), .succeeded, .neutral),
            ("zero rejected", feedback(kind: .failed, counts: (0, 0)), .failed, .failure),
            ("missing rejected", feedback(kind: .failed, counts: nil), .failed, .failure),
            ("old metadata", nil, .succeeded, .neutral),
            ("cancelled", ProjectCommandFeedback(outcome: .init(
                kind: .cancelled, payload: "", error: .cancelled, processMayHaveStarted: true
            )), .cancelled, .failure),
        ]
        for (label, feedback, kind, _) in fixtures {
            let card = StoredMessage(role: "tool", content: "Test run with 900 tests passed")
            card.toolName = "run_project_command"
            card.toolSummary = "swift test · " + label
            card.toolOutcomeKindStorage = kind.rawValue
            card.toolCommandFeedbackStorage = feedback?.encodedForStorage()
            try session.insert(card)
        }
        try session.save(operation: "save command tone fixtures")
        let fresh = SwiftData.ModelContext(container)
        let cards = try fresh.fetch(FetchDescriptor<StoredMessage>())
        for (label, feedback, kind, expectedTone) in fixtures {
            let card = try XCTUnwrap(cards.first { $0.toolSummary == "swift test · " + label })
            XCTAssertEqual(card.toolCommandFeedback, feedback, label)
            let presentation = ToolActivityPresentation.make(
                toolName: card.toolName, summary: card.toolSummary, result: card.content,
                outcomeKind: card.toolOutcomeKind, commandFeedback: card.toolCommandFeedback
            )
            XCTAssertEqual(presentation.resultTone, expectedTone, label)
            if !kind.isSuccess {
                XCTAssertNotEqual(presentation.resultTone, .success, label)
            }
        }
        XCTAssertEqual(ToolActivityPresentation.make(
            toolName: "read_file", summary: "Fixture.swift"
        ).resultTone, .success, "Unrelated presentation retains its existing tone")
    }


    @MainActor
    func testMissingOrInvalidStoredMetadataNeverTurnsLogTextIntoPassedCounts() throws {
        let message = StoredMessage(role: "tool", content: "Executed 900 tests, with 0 failures")
        message.toolName = "run_project_command"
        message.toolSummary = "swift test"
        message.toolOutcomeKindStorage = "succeeded"
        for data in [nil, Data("not-json".utf8), Data("{}".utf8)] as [Data?] {
            message.toolCommandFeedbackStorage = data
            XCTAssertNil(message.toolCommandFeedback)
            XCTAssertEqual(ToolActivityPresentation.make(
                toolName: message.toolName, summary: message.toolSummary, result: message.content,
                outcomeKind: message.toolOutcomeKind, commandFeedback: message.toolCommandFeedback
            ).result, "counts unavailable")
        }
    }
}
