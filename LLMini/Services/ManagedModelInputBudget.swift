// Local item11 draft. Source wiring is required before this is an engine gate.
import Foundation
import MLXLMCommon

enum ManagedModelMemoryError: LocalizedError, Equatable {
    case invalidBudget, staleLease, finiteOutputRequired, sequenceTooLarge
    case textOnly, modelBudgetUnavailable, memoryUnavailable

    var errorDescription: String? {
        switch self {
        case .invalidBudget, .modelBudgetUnavailable:
            String(localized: "This model's memory budget is unavailable for simultaneous models. Use one model at a time.")
        case .staleLease:
            String(localized: "The model assignment changed. Send again using the selected model.")
        case .finiteOutputRequired:
            String(localized: "Choose a finite response length within this model's simultaneous-use budget.")
        case .sequenceTooLarge:
            String(localized: "This conversation exceeds the context reserved for simultaneous models. Start a shorter conversation or use one model.")
        case .textOnly:
            String(localized: "Simultaneous models currently support text input. Use one model for this attachment.")
        case .memoryUnavailable:
            String(localized: "There is not enough available memory for both models with these settings.")
        }
    }
}

/// Frozen admission values. Prompt and output have separate allowances so a
/// processor cannot spend the output reserve before generation starts.
struct ManagedModelInputBudget: Equatable, Sendable {
    let maximumSequenceTokens: Int
    let maximumOutputTokens: Int
    let sharesSequenceBudget: Bool

    init(maximumSequenceTokens: Int, maximumOutputTokens: Int, sharesSequenceBudget: Bool = false) throws {
        guard (2_048...131_072).contains(maximumSequenceTokens),
              (1...32_768).contains(maximumOutputTokens),
              maximumOutputTokens < maximumSequenceTokens else {
            throw ManagedModelMemoryError.invalidBudget
        }
        self.maximumSequenceTokens = maximumSequenceTokens
        self.maximumOutputTokens = maximumOutputTokens
        self.sharesSequenceBudget = sharesSequenceBudget
    }

    var maximumPreparedTokens: Int { sharesSequenceBudget ? maximumSequenceTokens - 1 : maximumSequenceTokens - maximumOutputTokens }

    func validateOutput(_ count: Int?) throws {
        if sharesSequenceBudget {
            if let count, count < 0 { throw ManagedModelMemoryError.finiteOutputRequired }
            return // Resolved after the native processor counts the exact prompt.
        }
        guard let count, count > 0, count <= maximumOutputTokens else {
            throw ManagedModelMemoryError.finiteOutputRequired
        }
    }

    func resolvedOutputTokens(requested: Int?, promptTokens: Int) throws -> Int {
        try validatePreparedTokenCount(promptTokens)
        if !sharesSequenceBudget { try validateOutput(requested); return requested! }
        try validateOutput(requested)
        let remaining = maximumSequenceTokens - promptTokens
        return requested.map { $0 > 0 ? min($0, remaining) : remaining } ?? remaining
    }
    /// Shared context is a frozen profile, not a preference which may be
    /// silently clamped to this model's smaller training window.
    func validateNativeContextTokens(_ count: Int) throws {
        guard count == maximumSequenceTokens else {
            throw ManagedModelMemoryError.modelBudgetUnavailable
        }
    }

    func validatePreparedTokenCount(_ count: Int) throws {
        guard count > 0, count <= maximumPreparedTokens else {
            throw ManagedModelMemoryError.sequenceTooLarge
        }
    }
}

/// Shared by the MainActor engine and its actual model processor. Invalidating
/// a model lease fences a preparation that was suspended inside the processor.
/// This is not an operation/approval token; those remain exact owner RunIDs.
final class ManagedModelInputLease: @unchecked Sendable {
    let budget: ManagedModelInputBudget
    private let lock = NSLock()
    private var valid = true

    init(budget: ManagedModelInputBudget) { self.budget = budget }

    func invalidate() {
        lock.lock()
        valid = false
        lock.unlock()
    }

    func requireValid() throws {
        lock.lock()
        let current = valid
        lock.unlock()
        guard current else { throw ManagedModelMemoryError.staleLease }
    }
}

/// Wraps the exact already-selected processor. No second tokenization, altered
/// template, fabricated token count or independent media pipeline is used.
/// For ChatSession, the engine must supply a fresh history-only session per
/// managed run and must disallow SDK-internal tool restart: otherwise cached
/// sequence length would not be represented by this input alone.
struct ManagedModelInputProcessor: UserInputProcessor {
    let base: any UserInputProcessor
    let lease: ManagedModelInputLease
    var beforePrepare: @Sendable () async throws -> Void = {}
    var afterPrepare: @Sendable () async -> Void = {}

    func prepare(input: UserInput) async throws -> LMInput {
        try Task.checkCancellation()
        try lease.requireValid()
        guard input.images.isEmpty, input.videos.isEmpty, input.audios.isEmpty, input.tools?.isEmpty != false else {
            throw ManagedModelMemoryError.textOnly
        }
        // Structured chat is authoritative even if a caller replaced its
        // separately stored aggregate media arrays after initialization.
        if case .chat(let messages) = input.prompt,
           messages.contains(where: { !$0.images.isEmpty || !$0.videos.isEmpty || !$0.audios.isEmpty }) {
            throw ManagedModelMemoryError.textOnly
        }
        try await beforePrepare()
        do {
            let prepared = try await prepareOwned(input: input)
            await afterPrepare()
            return prepared
        } catch {
            await afterPrepare()
            throw error
        }
    }

    private func prepareOwned(input: UserInput) async throws -> LMInput {
        let prepared = try await base.prepare(input: input)
        try Task.checkCancellation()
        try lease.requireValid()
        guard prepared.image == nil, prepared.video == nil, prepared.audio == nil else {
            throw ManagedModelMemoryError.textOnly
        }
        try lease.budget.validatePreparedTokenCount(prepared.text.tokens.size)
        return prepared
    }
}
