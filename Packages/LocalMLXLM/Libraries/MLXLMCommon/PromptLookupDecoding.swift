import Foundation
import MLX

/// A bounded, request-local suffix index. It retains token IDs only in memory.
/// Deterministic proposals have q(draft)=1; they need no auxiliary model.
public struct PromptLookupIndex {
    private var tokens: [Int]
    private var positions: [Int: [Int]] = [:]
    public private(set) var blockSize = 4
    private var misses = 0
    private var cooldown = 0

    public init(tokens: [Int]) {
        self.tokens = Array(tokens.suffix(65_536))
        rebuild()
    }

    private mutating func rebuild() {
        positions.removeAll(keepingCapacity: true)
        for (position, token) in tokens.enumerated() { positions[token, default: []].append(position) }
    }

    public mutating func append(_ token: Int) {
        positions[token, default: []].append(tokens.count)
        tokens.append(token)
        if tokens.count > 131_072 {
            tokens = Array(tokens.suffix(65_536))
            rebuild()
        }
    }

    public mutating func draft(after token: Int, limit: Int) -> [Int] {
        if cooldown > 0 { cooldown -= 1; return [] }
        let suffix = Array((tokens.suffix(7) + [token]).suffix(8))
        guard suffix.count >= 2, limit > 0 else { return [] }
        for length in stride(from: suffix.count, through: 2, by: -1) {
            let pattern = Array(suffix.suffix(length))
            for start in (positions[pattern[0]] ?? []).suffix(128).reversed() {
                let end = start + length
                guard end < tokens.count, tokens[start..<end].elementsEqual(pattern) else { continue }
                return Array(tokens[end..<min(tokens.count, end + min(limit, blockSize))])
            }
        }
        return []
    }

    public mutating func observe(drafted: Int, accepted: Int) {
        guard drafted > 0 else { return }
        if accepted * 4 >= drafted * 3 {
            blockSize = min(8, blockSize + 1)
            misses = 0
        } else {
            blockSize = max(1, blockSize / 2)
            misses += 1
            if misses >= 3 { cooldown = 16; misses = 0 }
        }
    }
}

/// Transactional block verification. Unlike trimming KV alone, restoring copied
/// caches AND LMOutput.State also restores recurrent and sliding-window layers.
/// A rejected hybrid block is replayed from that exact snapshot. Cancellation
/// commits only tokens actually delivered by the generation loop.
final class PromptLookupDecoder {
    let model: any LanguageModel
    var cache: [KVCache]
    var state: LMOutput.State?
    var processor: LogitProcessor?
    let sampler: LogitSampler
    var nextToken: Int
    var mtp: HybridMTPProposal?
    var index: PromptLookupIndex
    var pending: [Int] = []
    var pendingIndex = 0
    var transactionTokenLimit = Int.max
    var isAtTransactionBoundary: Bool { pendingIndex == pending.count }
    var maximumTransactionTokens: Int { mtp == nil ? index.blockSize + 1 : 2 }
    var lastTokenSeconds: TimeInterval = 0
    /// Append-only attention leaves record only their committed offset and are
    /// trimmed back on rejection; the next write overwrites those positions.
    /// A shared copy would make each block's first write copy the whole
    /// buffer. Other leaves (recurrent, rotating, lists) keep a shared copy.
    var checkpoint: (offsets: [Int?], copies: [KVCache?], state: LMOutput.State?, fed: Int)?
    /// The owner's list of tokens in the cache; see `TokenIterator.fedTokens`.
    var fed: [Int]
    var telemetry = SpeculativeDecodingTelemetry()
    let commit: (([KVCache], LMOutput.State?) -> Void)?
    let quantize: (inout [KVCache]) -> Void

    init(model: any LanguageModel, cache: [KVCache], state: LMOutput.State?,
         processor: LogitProcessor?, sampler: LogitSampler, token: Int, context: [Int], fed: [Int],
         quantize: @escaping (inout [KVCache]) -> Void,
         commit: (([KVCache], LMOutput.State?) -> Void)?) {
        self.model = model; self.cache = cache; self.state = state; self.fed = fed
        self.processor = processor; self.sampler = sampler; self.nextToken = token
        self.index = PromptLookupIndex(tokens: context)
        self.quantize = quantize; self.commit = commit
    }

    func forward(_ tokens: [Int]) -> MLXArray {
        let input = LMInput.Text(tokens: MLXArray(tokens))
        let result = withPreparedCache(cache, lengths: input.sequenceLengths) {
            model(input[text: .newAxis], cache: cache.isEmpty ? nil : cache, state: state)
        }
        state = result.state
        fed.append(contentsOf: tokens)
        quantize(&cache)
        return result.logits
    }

    func restoreAndReplay(_ emitted: ArraySlice<Int>) {
        guard let checkpoint else { return }
        for index in cache.indices {
            if let offset = checkpoint.offsets[index] {
                _ = cache[index].trim(max(0, cache[index].offset - offset))
            } else if let copy = checkpoint.copies[index] {
                cache[index] = copy.copy()
            }
        }
        state = checkpoint.state?.speculativeSnapshot()
        fed.removeLast(fed.count - checkpoint.fed)
        if !emitted.isEmpty { eval(forward(Array(emitted))) }
        eval(cache)
        commit?(cache, state)
    }

    func next(remaining: Int) -> Int? {
        guard remaining > 0, !Task.isCancelled else { return nil }
        if pendingIndex == pending.count {
            let started = ProcessInfo.processInfo.systemUptime
            checkpoint = nil
            let snapshotState = state?.speculativeSnapshot()
            let canSnapshot = state == nil || snapshotState != nil
            var draft: [Int] = []
            var input: [Int] = []
            // State may acquire a new opaque value after initialization. In
            // that case use ordinary one-token decoding, preserving the live
            // state. A (cache, nil) checkpoint would silently erase that state
            // if cancellation subsequently tried to restore it.
            if canSnapshot {
                let offsets = cache.map { $0.rollsBackSpeculationByTrim ? $0.offset : nil }
                let copies = zip(cache, offsets).map { layer, offset -> KVCache? in offset == nil ? layer.copy() : nil }
                eval(copies.compactMap { $0 })
                checkpoint = (offsets, copies, snapshotState, fed.count)
            }
            let limit = min(remaining, transactionTokenLimit)
            if canSnapshot, limit > 1 {
                draft = mtp?.draft(after: nextToken, state: state)
                    ?? index.draft(after: nextToken, limit: limit - 1)
            }
            if Task.isCancelled {
                restoreAndReplay([])
                checkpoint = nil
                return nil
            }
            input = [nextToken] + draft
            // Supported Qwen heads use the fast batched target verifier. Its
            // floating-point reductions can round differently from M=1 decoding.
            var logits = forward(input)
            eval(logits)
            // Some models emit only the last position's logits. Their block
            // cannot verify a prefix. No sampler/processor has advanced yet,
            // so restore the exact transaction and run the ordinary position.
            if !draft.isEmpty && (logits.ndim != 3 || logits.dim(1) != input.count) {
                restoreAndReplay([])
                index.observe(drafted: draft.count, accepted: 0)
                draft = []
                input = [nextToken]
                logits = forward(input)
                eval(logits)
            }
            // No processor sees rejected drafts. For deterministic q, drawing
            // X~p and accepting iff X==d has acceptance p(d)=min(1,p(d)/q(d)).
            // On rejection X already follows normalized max(p-q,0). Thus this
            // uses the standard residual rule without a second RNG draw and
            // preserves top-p/top-k/penalties and the user's sampler exactly.
            pending = [nextToken]
            var accepted = 0
            for position in 0..<input.count {
                let row = logits[0..., position, 0...]
                let processed = processor?.process(logits: row) ?? row
                let sampled = sampler.sample(logits: processed)
                let token = sampled.item(Int.self)
                processor?.didSample(token: sampled)
                nextToken = token
                if position < draft.count, token == draft[position] {
                    pending.append(token)
                    accepted += 1
                } else { break }
            }
            mtp?.verified(input: input, hidden: state?[mtpLastHiddenStatesKey], accepted: accepted)
            if limit == 1, let proposal = mtp {
                // A one-token admission skipped the head's conditioning step.
                // Restart its optional proposal history instead of reusing a
                // stale position when a later admission allows drafting again.
                mtp = HybridMTPProposal(proposal.model, state: state)
            }
            if accepted < draft.count { restoreAndReplay(pending[...]) }
            if !draft.isEmpty {
                telemetry.recordRound(drafted: draft.count, accepted: accepted,
                    targetVerified: input.count, draftModelCalls: mtp == nil ? 0 : 1)
                index.observe(drafted: draft.count, accepted: accepted)
            }
            pendingIndex = 0
            lastTokenSeconds = (ProcessInfo.processInfo.systemUptime - started) / Double(pending.count)
            commit?(cache, state)
        }
        guard !Task.isCancelled else { return nil }
        let token = pending[pendingIndex]
        pendingIndex += 1
        index.append(token)
        telemetry.recordGeneratedToken()
        return token
    }

    func discardGeneratedToken() {
        if pendingIndex > 0 { pendingIndex -= 1 }
        telemetry.discardGeneratedToken()
    }

    func finish() {
        if pendingIndex < pending.count {
            restoreAndReplay(pending.prefix(pendingIndex))
        }
        checkpoint = nil
        pending = []; pendingIndex = 0
        commit?(cache, state)
    }

    /// All verified tokens have reached the producer. The rollback owner must
    /// retire before adaptive memory replaces any of the live cache leaves.
    func releaseCompletedTransaction() {
        precondition(isAtTransactionBoundary)
        checkpoint = nil
        pending = []; pendingIndex = 0
    }
}

extension TokenIterator {
    /// Enable only after ordinary cancellable prefill has initialized this
    /// iterator. Keeping this in the local SDK gives access to the actual
    /// sampler/processor and avoids re-tokenizing or duplicating prefill.
    public mutating func enablePromptLookup(
        context: [Int], commit: (([KVCache], LMOutput.State?) -> Void)? = nil
    ) {
        // Per-token KV quantization and a block that crosses the quantization
        // threshold have different attention inputs. Keep the owner's chosen
        // KV policy intact and fall back until exact block semantics exist.
        guard kvBits == nil, kvScheme == nil,
              state == nil || state?.speculativeSnapshot() != nil else { return }
        let bits = kvBits, group = kvGroupSize, start = quantizedKVStart, scheme = kvScheme
        promptLookup = PromptLookupDecoder(model: model, cache: cache, state: state,
            processor: processor, sampler: sampler, token: y.tokens.item(Int.self), context: context, fed: fed,
            quantize: { cache in
                maybeQuantizeKVCache(cache: &cache, kvBits: bits, kvGroupSize: group,
                    quantizedKVStart: start, kvScheme: scheme)
            }, commit: commit)
    }
}
