import Foundation
import MLXLMCommon

typealias ToolUserChoiceRequest = @MainActor @Sendable (
    AgentChoiceQuestion, UUID?
) async -> AgentChoiceAnswer

struct AgentChoiceQuestion: Equatable, Sendable {
    let question: String
    let options: [String]
    let fallback: String
    let allowFreeText: Bool

    static let maximumAnswerBytes = 500

    static func parse(arguments: [String: JSONValue]) throws -> AgentChoiceQuestion {
        guard Set(arguments.keys).isSubset(of: ["question", "options", "fallback", "allow_free_text"]) else {
            throw AgentRuntime.ToolError.invalidArguments(
                "ask_user accepts only question, options, fallback and allow_free_text."
            )
        }
        guard let question = arguments["question"]?.asString(),
              !question.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              question.count <= 300 else {
            throw AgentRuntime.ToolError.invalidArguments(
                "question must be a nonempty string of at most 300 characters."
            )
        }
        guard let options = arguments["options"]?.asStringArray(),
              (2...4).contains(options.count),
              Set(options).count == options.count,
              options.allSatisfy({
                  !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                      && $0.count <= 60 && $0.utf8.count <= maximumAnswerBytes
              }) else {
            throw AgentRuntime.ToolError.invalidArguments(
                "options must contain 2–4 unique, nonempty strings, each at most 60 characters and 500 UTF-8 bytes."
            )
        }
        guard let fallback = arguments["fallback"]?.asString(), options.contains(fallback) else {
            throw AgentRuntime.ToolError.invalidArguments(
                "fallback must exactly match one of the options."
            )
        }
        let allowFreeText: Bool
        if let value = arguments["allow_free_text"] {
            guard case .bool(let allowed) = value else {
                throw AgentRuntime.ToolError.invalidArguments("allow_free_text must be a boolean.")
            }
            allowFreeText = allowed
        } else {
            allowFreeText = false
        }
        return AgentChoiceQuestion(
            question: question, options: options, fallback: fallback, allowFreeText: allowFreeText
        )
    }

    func accepts(_ text: String) -> Bool {
        text.utf8.count <= Self.maximumAnswerBytes
            && !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && (allowFreeText || options.contains(text))
    }

    func resolve(
        using request: ToolUserChoiceRequest?,
        taskID: UUID? = nil
    ) async -> AgentChoiceResolution {
        guard !Task.isCancelled else { return .cancelled }
        let answer: AgentChoiceAnswer
        if let request {
            answer = await request(self, taskID)
        } else {
            answer = .fallback
        }
        guard !Task.isCancelled else { return .cancelled }
        switch answer {
        case .answered(let text):
            guard accepts(text) else {
                return AgentChoiceResolution(
                    outcome: .failed(
                        "Error: choose an option or provide allowed, nonempty free text of at most 500 UTF-8 bytes.",
                        error: .invalidArguments("Invalid ask_user answer")
                    ),
                    record: nil
                )
            }
            return AgentChoiceResolution(
                outcome: .success(text),
                record: AgentChoiceRecord(question: question, answer: text, usedFallback: false)
            )
        case .fallback:
            return AgentChoiceResolution(
                outcome: .success("No one answered; used the default: \(fallback)."),
                record: AgentChoiceRecord(question: question, answer: fallback, usedFallback: true)
            )
        case .cancelled:
            return .cancelled
        }
    }
}

enum AgentChoiceAnswer: Equatable, Sendable {
    case answered(String)
    case fallback
    case cancelled
}

struct AgentChoiceResolution: Sendable {
    let outcome: AgentRuntime.ToolOutcome
    let record: AgentChoiceRecord?

    static var cancelled: AgentChoiceResolution {
        AgentChoiceResolution(outcome: .cancelled(), record: nil)
    }
}

struct AgentChoiceRecord: Codable, Equatable, Sendable {
    let question: String
    let answer: String
    let usedFallback: Bool

    var lineText: String { localizedLineText(locale: .current) }

    func localizedLineText(locale: Locale) -> String {
        let question = question.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        let answer = answer.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        if usedFallback {
            return String(localized: "Asked: \(question) — \(answer) (no answer, default used)", locale: locale)
        }
        return String(localized: "Asked: \(question) — \(answer)", locale: locale)
    }
}

enum AgentChoiceRecordScope {
    @TaskLocal static var current: AgentChoiceRecord?
}

/// A choice can only resume the run that asked it; it never grants an approval.
@MainActor
final class AgentChoiceRequest: Identifiable {
    let id: UUID
    let runID: RunSupervisor.RunID
    let question: AgentChoiceQuestion
    private var responder: ((AgentChoiceAnswer) -> Void)?

    init(
        id: UUID = UUID(),
        runID: RunSupervisor.RunID,
        question: AgentChoiceQuestion,
        responder: @escaping (AgentChoiceAnswer) -> Void
    ) {
        self.id = id
        self.runID = runID
        self.question = question
        self.responder = responder
    }

    func canResolve(_ answer: AgentChoiceAnswer) -> Bool {
        guard responder != nil else { return false }
        if case .answered(let text) = answer { return question.accepts(text) }
        return true
    }

    @discardableResult
    func resolve(_ answer: AgentChoiceAnswer) -> Bool {
        guard canResolve(answer), let responder else { return false }
        self.responder = nil
        responder(answer)
        return true
    }
}
