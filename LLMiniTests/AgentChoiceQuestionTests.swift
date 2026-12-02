import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

final class AgentChoiceQuestionTests: XCTestCase {
    private static var arguments: [String: JSONValue] {
        [
            "question": .string("Which layout?"),
            "options": .array([.string("List"), .string("Grid")]),
            "fallback": .string("List"),
        ]
    }

    func testValidOptionsAndDefaultFreeTextPolicy() throws {
        for count in 2...4 {
            var arguments = Self.arguments
            let options = (1...count).map { "Option \($0)" }
            arguments["options"] = .array(options.map { .string($0) })
            arguments["fallback"] = .string(options[0])
            let question = try AgentChoiceQuestion.parse(arguments: arguments)
            XCTAssertEqual(question.options, options)
            XCTAssertFalse(question.allowFreeText)
        }
    }

    func testRejectsWrongOptionCountsDuplicatesAndMissingFallback() {
        for options in [[], ["List"], ["1", "2", "3", "4", "5"], ["List", "List"], ["List", " "]] {
            var arguments = Self.arguments
            arguments["options"] = .array(options.map { .string($0) })
            XCTAssertThrowsError(try AgentChoiceQuestion.parse(arguments: arguments))
        }
        for fallback in ["Other", "list", " List", ""] {
            var arguments = Self.arguments
            arguments["fallback"] = .string(fallback)
            XCTAssertThrowsError(try AgentChoiceQuestion.parse(arguments: arguments))
        }
    }

    func testQuestionAndOptionCharacterLimits() throws {
        var arguments = Self.arguments
        arguments["question"] = .string(String(repeating: "Q", count: 300))
        let option = String(repeating: "A", count: 60)
        arguments["options"] = .array([.string(option), .string("Grid")])
        arguments["fallback"] = .string(option)
        _ = try AgentChoiceQuestion.parse(arguments: arguments)
        arguments["question"] = .string(String(repeating: "Q", count: 301))
        XCTAssertThrowsError(try AgentChoiceQuestion.parse(arguments: arguments))
        arguments["question"] = .string("Which layout?")
        arguments["options"] = .array([.string(String(repeating: "A", count: 61)), .string("Grid")])
        XCTAssertThrowsError(try AgentChoiceQuestion.parse(arguments: arguments))
        arguments = Self.arguments
        arguments["question"] = .string(" \n\t")
        XCTAssertThrowsError(try AgentChoiceQuestion.parse(arguments: arguments))
    }

    func testOptionsAlsoRespectAnswerByteLimit() {
        let option = String(repeating: "👨‍👩‍👧‍👦", count: 21)
        XCTAssertLessThan(option.count, 60)
        XCTAssertGreaterThan(option.utf8.count, 500)
        var arguments = Self.arguments
        arguments["options"] = .array([.string(option), .string("Grid")])
        arguments["fallback"] = .string(option)
        XCTAssertThrowsError(try AgentChoiceQuestion.parse(arguments: arguments))
    }

    func testRejectsWrongTypesUnknownKeysAndNullOptionals() {
        let invalid: [(String, JSONValue)] = [
            ("question", .int(1)), ("options", .string("List, Grid")),
            ("options", .array([.string("List"), .int(2)])),
            ("fallback", .bool(false)), ("allow_free_text", .string("true")),
            ("allow_free_text", .null), ("unexpected", .string("value")),
        ]
        for (key, value) in invalid {
            var arguments = Self.arguments
            arguments[key] = value
            XCTAssertThrowsError(try AgentChoiceQuestion.parse(arguments: arguments), key)
        }
        for key in ["question", "options", "fallback"] {
            var arguments = Self.arguments
            arguments.removeValue(forKey: key)
            XCTAssertThrowsError(try AgentChoiceQuestion.parse(arguments: arguments), key)
        }
    }

#if DEBUG
    func testInteractiveChoiceReturnsExactOptionAndRecord() async throws {
        let question = try AgentChoiceQuestion.parse(arguments: Self.arguments)
        let taskID = UUID()
        let resolution = await question.resolve(using: { requested, requestedTaskID in
            XCTAssertEqual(requested, question)
            XCTAssertEqual(requestedTaskID, taskID)
            return await withCheckedContinuation { continuation in
                let request = AgentChoiceRequest(
                    runID: ._forTesting(), question: requested,
                    responder: { continuation.resume(returning: $0) }
                )
                XCTAssertTrue(request.resolve(.answered("Grid")))
                XCTAssertFalse(request.resolve(.answered("List")))
            }
        }, taskID: taskID)
        XCTAssertEqual(resolution.outcome, .success("Grid"))
        XCTAssertEqual(resolution.record, AgentChoiceRecord(
            question: "Which layout?", answer: "Grid", usedFallback: false
        ))
    }
#endif

    func testFreeTextIsExplicitAndBoundedByUTF8Bytes() async throws {
        var arguments = Self.arguments
        var question = try AgentChoiceQuestion.parse(arguments: arguments)
        XCTAssertFalse(question.accepts("Something else"))
        arguments["allow_free_text"] = .bool(true)
        question = try AgentChoiceQuestion.parse(arguments: arguments)
        let allowed = String(repeating: "🙂", count: 125)
        let overLimit = allowed + "a"
        XCTAssertEqual(allowed.utf8.count, 500)
        XCTAssertTrue(question.accepts(allowed))
        XCTAssertFalse(question.accepts(overLimit))
        XCTAssertFalse(question.accepts(" \n"))
        let accepted = await question.resolve(using: { _, _ in .answered(allowed) })
        XCTAssertEqual(accepted.outcome.payload, allowed)
        XCTAssertEqual(accepted.record?.answer, allowed)
        let rejected = await question.resolve(using: { _, _ in .answered(overLimit) })
        XCTAssertEqual(rejected.outcome.kind, .failed)
        XCTAssertNil(rejected.record)
    }

    func testMissingHandlerUsesFallbackWithoutWaiting() async throws {
        let question = try AgentChoiceQuestion.parse(arguments: Self.arguments)
        let resolution = await question.resolve(using: nil)
        XCTAssertEqual(resolution.outcome, .success("No one answered; used the default: List."))
        XCTAssertEqual(resolution.record, AgentChoiceRecord(
            question: "Which layout?", answer: "List", usedFallback: true
        ))
    }

    func testNonInteractiveHandlerUsesDeclaredFallback() async throws {
        let question = try AgentChoiceQuestion.parse(arguments: Self.arguments)
        let resolution = await question.resolve(using: { _, _ in .fallback })
        XCTAssertEqual(resolution.outcome.payload, "No one answered; used the default: List.")
        XCTAssertTrue(resolution.record?.usedFallback == true)
    }

#if DEBUG
    @MainActor
    func testInvalidAnswerDoesNotConsumeRequestAndCancellationIsOneShot() throws {
        let question = try AgentChoiceQuestion.parse(arguments: Self.arguments)
        var answers: [AgentChoiceAnswer] = []
        let request = AgentChoiceRequest(runID: ._forTesting(), question: question) {
            answers.append($0)
        }
        XCTAssertFalse(request.resolve(.answered("Other")))
        XCTAssertTrue(answers.isEmpty)
        XCTAssertTrue(request.resolve(.cancelled))
        XCTAssertFalse(request.resolve(.answered("List")))
        XCTAssertFalse(request.resolve(.cancelled))
        XCTAssertEqual(answers, [.cancelled])
    }
#endif

    func testCancelledQuestionReturnsCancelledOutcomeWithoutRecord() async throws {
        let question = try AgentChoiceQuestion.parse(arguments: Self.arguments)
        let resolution = await question.resolve(using: { _, _ in .cancelled })
        XCTAssertEqual(resolution.outcome.kind, .cancelled)
        XCTAssertEqual(resolution.outcome.error, .cancelled)
        XCTAssertNil(resolution.record)
    }

    func testTaskCancellationWinsOverAnAnswer() async throws {
        let question = try AgentChoiceQuestion.parse(arguments: Self.arguments)
        let task = Task {
            await question.resolve(using: { _, _ in
                withUnsafeCurrentTask { $0?.cancel() }
                return .answered("Grid")
            })
        }
        let resolution = await task.value
        XCTAssertEqual(resolution.outcome.kind, .cancelled)
        XCTAssertNil(resolution.record)
    }

    func testRecordRoundTripAndOneLineText() throws {
        let locale = Locale(identifier: "en")
        for usedFallback in [false, true] {
            let record = AgentChoiceRecord(
                question: "Which\nlayout?", answer: "List", usedFallback: usedFallback
            )
            let decoded = try JSONDecoder().decode(
                AgentChoiceRecord.self, from: JSONEncoder().encode(record)
            )
            XCTAssertEqual(decoded, record)
            XCTAssertEqual(decoded.localizedLineText(locale: locale), usedFallback
                ? "Asked: Which layout? — List (no answer, default used)"
                : "Asked: Which layout? — List")
        }
    }
}
