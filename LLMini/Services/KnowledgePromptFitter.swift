import Foundation

/// At most seven actual-tokenizer preflights for the six admitted hits. Budget
/// pressure drops a whole ranked suffix and commits a new receipt before retry.
/// Source, owner, I/O and cancellation failures never trigger a retry.
@MainActor
enum KnowledgePromptFitter {
    struct Fitted { let pass: KnowledgePreparedPass; let instructions: String; let promptTokens: Int }
    static func fit(initial: KnowledgePreparedPass, baseInstructions: String,
        preflight: @MainActor (String) async throws -> Int) async throws -> Fitted {
        guard initial.receipt.hits.count <= 6 else { throw KnowledgeError.bounds }
        var pass = initial
        for _ in 0...6 {
            try Task.checkCancellation(); try await pass.validatePreparedInput()
            let text = baseInstructions + "\n\n" + (try pass.receipt.sourceBlock)
            do {
                guard text.utf8.count <= ChatContentPolicy.maxInstructionsBytes else {
                    throw ChatContentLimitError.instructionsTooLarge(ChatContentPolicy.maxInstructionsBytes)
                }
                let count = try await preflight(text)
                try Task.checkCancellation(); try await pass.validatePreparedInput()
                guard count > 0 else { throw KnowledgeError.corrupt }
                return Fitted(pass: pass, instructions: text, promptTokens: count)
            } catch {
                guard isBudgetFailure(error), !pass.receipt.hits.isEmpty else { throw error }
                let previous = pass.receipt
                pass = try await pass.reducingToHitCount(previous.hits.count - 1)
                guard pass.receipt.id != previous.id, pass.receipt.runID == previous.runID,
                      pass.receipt.generationID == previous.generationID,
                      pass.receipt.bindingRevision == previous.bindingRevision,
                      pass.receipt.hits == Array(previous.hits.dropLast()) else { throw KnowledgeError.corrupt }
            }
        }
        throw KnowledgeError.bounds
    }
    static func requireFits(count: Int, outputTokens: Int, contextTokens: Int?) throws -> Int {
        guard count > 0 else { throw KnowledgeError.corrupt }
        guard let contextTokens, contextTokens > 0 else { throw KnowledgeError.unavailable }
        if case let .exceeds(required, limit) = ContextBudgetPolicy.decision(promptTokens: count,
            reservedOutputTokens: outputTokens, contextLimit: contextTokens) {
            throw ChatContentLimitError.contextWindowExceeded(requiredTokens: required, limit: limit)
        }
        return count
    }
    private static func isBudgetFailure(_ error: Error) -> Bool {
        if let value = error as? ManagedModelMemoryError, value == .sequenceTooLarge { return true }
        if let value = error as? GGUFRuntimeError, case .promptTooLong = value { return true }
        if let value = error as? ChatContentLimitError {
            switch value { case .instructionsTooLarge, .contextWindowExceeded: return true; default: break }
        }
        return false
    }
}
