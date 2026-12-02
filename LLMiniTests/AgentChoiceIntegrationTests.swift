import Foundation
import MLXLMCommon
import SwiftData
import XCTest
@testable import LLMini

final class AgentChoiceIntegrationTests: XCTestCase {
    func testOnlyAnAttachedInteractivePrimaryTaskWaitsForAnAnswer() {
        let cases: [(String, Bool, Bool, Bool, Bool, Bool)] = [
            ("interactive", true, false, true, false, true),
            ("no window", false, false, true, false, false),
            ("scheduled", true, true, true, false, false),
            ("child", true, false, false, false, false),
            ("Computer or Council", true, false, true, true, false),
        ]
        for (label, hasWindow, scheduled, primary, computerOrCouncil, expected) in cases {
            XCTAssertEqual(AgentChoiceInteractionPolicy.allowsQuestion(
                hasWindow: hasWindow, startedBySchedule: scheduled, isPrimaryTask: primary,
                computerOrCouncil: computerOrCouncil
            ), expected, label)
        }
    }

    func testNativeArgumentTypingPreservesInvalidChoiceArgumentsForStrictValidation() throws {
        let invalid: [(String, JSONValue)] = [
            ("allow_free_text", .string("true")),
            ("allow_free_text", .string("false")),
            ("allow_free_text", .null),
            ("allow_free_text", .string("none")),
            ("unknown", .null),
            ("unknown", .string("undefined")),
        ]
        for (name, value) in invalid {
            var arguments = choiceArguments
            arguments[name] = value
            let call = ToolCall(function: .init(name: "ask_user", arguments: arguments), id: "strict-choice")
            let typed = NativeToolCallArgumentPolicy.typed([call], tools: AgentToolbox.toolSpecs)
            XCTAssertEqual(typed.count, 1)
            let typedCall = try XCTUnwrap(typed.first)
            XCTAssertEqual(typedCall.function.name, call.function.name)
            XCTAssertEqual(typedCall.function.arguments, arguments, name)
            XCTAssertEqual(typedCall.id, call.id)
            XCTAssertThrowsError(try AgentChoiceQuestion.parse(arguments: typedCall.function.arguments))
        }
    }

    func testRepeatingAQuestionRequestsAFreshAnswerInsteadOfReplayingThePreviousOne() async throws {
        actor Answers {
            private(set) var count = 0
            func next() -> String {
                count += 1
                return count == 1 ? "Small" : "Large"
            }
        }
        let answers = Answers()
        let gate = MLXAgentToolDispatchGate()
        let call = ToolCall(function: .init(name: "ask_user", arguments: choiceArguments))
        let first = try await gate.dispatch(call) { _ in await answers.next() }
        let second = try await gate.dispatch(call) { _ in await answers.next() }
        XCTAssertEqual(first, "Small")
        XCTAssertEqual(second, "Large")
        let count = await answers.count
        XCTAssertEqual(count, 2)
        let finalization = await gate.finalizationPrompt(for: "Choose a size")
        XCTAssertNil(finalization)
    }

    @MainActor
    func testResumedScheduledTaskKeepsFallbackPolicy() throws {
        let container = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(container)
        context.autosaveEnabled = false
        let persistence = ChatPersistenceCoordinator(contexts: [context])
        let session = try persistence.session(for: context, operation: "save scheduled choice fixture")
        let taskID = UUID()
        let occurrence = ScheduledTaskRun(scheduledFor: .now, status: .paused)
        occurrence.agentRunID = taskID
        try session.insert(occurrence)
        try session.save(operation: "save scheduled choice fixture")

        let fresh = SwiftData.ModelContext(container)
        XCTAssertTrue(AgentChoiceInteractionPolicy.isScheduled(taskID: taskID, in: fresh))
        XCTAssertFalse(AgentChoiceInteractionPolicy.isScheduled(taskID: UUID(), in: fresh))
    }

    @MainActor
    func testStoredChoiceFieldsRoundTripThroughAFreshInMemoryContext() throws {
        let container = try TemporaryChatStore.makeContainer()
        let context = SwiftData.ModelContext(container)
        context.autosaveEnabled = false
        let persistence = ChatPersistenceCoordinator(contexts: [context])
        let session = try persistence.session(for: context, operation: "save choice fixtures")
        let records = [
            AgentChoiceRecord(question: "Which size?", answer: "Small", usedFallback: false),
            AgentChoiceRecord(question: "Which colour?", answer: "Blue", usedFallback: true),
        ]
        for record in records {
            let card = StoredMessage(role: "tool", content: record.answer)
            card.toolName = "ask_user"
            card.toolChoiceQuestion = record.question
            card.toolChoiceAnswer = record.answer
            card.toolChoiceUsedFallback = record.usedFallback
            try session.insert(card)
        }
        let legacy = StoredMessage(role: "tool", content: "Existing tool result")
        legacy.toolName = "read_file"
        try session.insert(legacy)
        try session.save(operation: "save choice fixtures")

        let fresh = SwiftData.ModelContext(container)
        let cards = try fresh.fetch(FetchDescriptor<StoredMessage>())
        XCTAssertEqual(cards.count, 3)
        XCTAssertTrue(WorkTracePresentationPolicy.unfoldedToolNames.contains("ask_user"))
        let items = ConversationTimeline.items(from: cards)
        let questionIDs = Set(items.filter { $0.message.toolName == "ask_user" }.map(\.id))
        let folds = WorkTracePresentationPolicy.folds(items: items, isLive: false)
        XCTAssertTrue(folds.allSatisfy { $0.itemIDs.isDisjoint(with: questionIDs) })
        for record in records {
            let card = try XCTUnwrap(cards.first { $0.toolChoiceQuestion == record.question })
            XCTAssertEqual(card.toolChoiceAnswer, record.answer)
            XCTAssertEqual(card.toolChoiceUsedFallback, record.usedFallback)
            XCTAssertEqual(card.toolChoiceRecord, record)
            XCTAssertEqual(card.content, record.answer)
            XCTAssertNil(card.toolUserInstruction)
            XCTAssertEqual(card.toolChoiceRecord?.lineText, record.lineText)
        }
        let oldCard = try XCTUnwrap(cards.first { $0.toolName == "read_file" })
        XCTAssertNil(oldCard.toolChoiceQuestion)
        XCTAssertNil(oldCard.toolChoiceAnswer)
        XCTAssertNil(oldCard.toolChoiceUsedFallback)
        XCTAssertNil(oldCard.toolChoiceRecord)
    }

    private var choiceArguments: [String: JSONValue] {
        [
            "question": .string("Which size?"),
            "options": .array([.string("Small"), .string("Large")]),
            "fallback": .string("Small"),
        ]
    }
}
