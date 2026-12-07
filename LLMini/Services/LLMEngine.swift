import Darwin
import Foundation
import Observation
import OSLog
import MLX
import MLXLLM
import MLXVLM
import MLXLMCommon
import enum Tokenizers.ChatTemplateRenderer

/// Gemma keeps a tool exchange inside an open model turn. A separate user
/// observation breaks that continuation in templates without a forward role
/// scan. Change only the ephemeral matched result, never the stored transcript.
enum MLXGemmaComputerObservationPolicy {
    static func integrating(_ observation: Chat.Message, into messages: [Chat.Message],
                            architecture: String?) -> [Chat.Message]? {
        guard ["gemma4", "gemma4_unified", "gemma4_text"].contains(architecture?.lowercased() ?? ""),
              observation.role == .user, observation.images.isEmpty,
              observation.videos.isEmpty, observation.audios.isEmpty,
              let resultIndex = messages.indices.last,
              messages[resultIndex].role == .tool,
              messages[resultIndex].images.isEmpty, messages[resultIndex].videos.isEmpty,
              messages[resultIndex].audios.isEmpty,
              messages[resultIndex].content == AgentRuntime.ComputerAppJournal.succeeded
                || messages[resultIndex].content == ComputerAppDiagnostic.applicationTerminated.message,
              let assistantIndex = messages[..<resultIndex].lastIndex(where: { $0.role != .tool }),
              assistantIndex == resultIndex - 1,
              messages[assistantIndex].role == .assistant else { return nil }
        let generator = DefaultMessageGenerator()
        guard let resultID = generator.generate(message: messages[resultIndex])["tool_call_id"] as? String,
              !resultID.isEmpty,
              let calls = generator.generate(message: messages[assistantIndex])["tool_calls"] as? [[String: any Sendable]],
              calls.count == 1, let call = calls.first,
              call["id"] as? String == resultID,
              let function = call["function"] as? [String: any Sendable],
              let name = function["name"] as? String,
              ComputerAppBackend.isComputerTool(name) else { return nil }
        var projected = messages
        projected[resultIndex].content = observation.content
        return projected
    }
}

#if DEBUG
/// Observation only: no token, template, parser, or sampler replacement. The
/// physical harness supplies the bounded recorder; shipping builds omit this.
enum MLXTokenizerObservation: Sendable {
    /// The pinned generateLoopTask reads EOS once when building its stop IDs,
    /// before a fresh NaiveStreamingDetokenizer starts. Keep the literal event
    /// name: unexpected reads must make test reconstruction inconclusive.
    case eosTokenRead
    case decoded(tokenIDs: [Int], skipSpecialTokens: Bool, text: String)
    case incrementalDecoded(token: Int?, skipSpecialTokens: Bool, text: String)
}

struct MLXObservingTokenizer: MLXLMCommon.Tokenizer, HarmonyTokenizerProviding {
    var usesHarmonyProtocol: Bool { HarmonyToolProtocol.supports(tokenizer: base) }
    let base: any MLXLMCommon.Tokenizer
    let observe: @Sendable (MLXTokenizerObservation) -> Void

    func makeIncrementalDecoder(skipSpecialTokens: Bool) -> (any MLXLMCommon.IncrementalTokenDecoder)? {
        guard let decoder = base.makeIncrementalDecoder(skipSpecialTokens: skipSpecialTokens) else { return nil }
        return MLXObservingIncrementalDecoder(base: decoder, skipSpecialTokens: skipSpecialTokens, observe: observe)
    }
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        base.encode(text: text, addSpecialTokens: addSpecialTokens)
    }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String {
        let text = base.decode(tokenIds: tokenIds, skipSpecialTokens: skipSpecialTokens)
        observe(.decoded(tokenIDs: tokenIds, skipSpecialTokens: skipSpecialTokens, text: text))
        return text
    }
    func convertTokenToId(_ token: String) -> Int? { base.convertTokenToId(token) }
    func convertIdToToken(_ id: Int) -> String? { base.convertIdToToken(id) }
    var bosToken: String? { base.bosToken }
    var eosToken: String? {
        let value = base.eosToken
        observe(.eosTokenRead)
        return value
    }
    var unknownToken: String? { base.unknownToken }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] {
        try base.applyChatTemplate(messages: messages, tools: tools, additionalContext: additionalContext)
    }
}
private struct MLXObservingIncrementalDecoder: MLXLMCommon.IncrementalTokenDecoder {
    var base: any MLXLMCommon.IncrementalTokenDecoder
    let skipSpecialTokens: Bool
    let observe: @Sendable (MLXTokenizerObservation) -> Void
    private var finished = false
    init(base: any MLXLMCommon.IncrementalTokenDecoder, skipSpecialTokens: Bool,
         observe: @escaping @Sendable (MLXTokenizerObservation) -> Void) {
        self.base = base; self.skipSpecialTokens = skipSpecialTokens; self.observe = observe
    }
    mutating func append(token: Int) -> String {
        guard !finished else { return "" }
        let text = base.append(token: token)
        observe(.incrementalDecoded(token: token, skipSpecialTokens: skipSpecialTokens, text: text))
        return text
    }
    mutating func finish() -> String {
        guard !finished else { return "" }; finished = true
        let text = base.finish()
        observe(.incrementalDecoded(token: nil, skipSpecialTokens: skipSpecialTokens, text: text))
        return text
    }
}

#endif

private enum LLMEngineLifecycleWorkKind: Equatable, Sendable {
    case preflight
    case continuitySeal
    case modelLoad
}

private struct LLMEngineLifecycleWork: Equatable, Sendable {
    let revision: UInt64
    let kind: LLMEngineLifecycleWorkKind
}

private enum LLMEngineLifecycleContext {
    @TaskLocal static var current: LLMEngineLifecycleWork?
}

private enum ManagedMLXPreparationContext {
    @TaskLocal static var identifier: UUID?
}

private struct ManagedMLXPreparationOwner {
    let id: UUID
    let task: Task<AsyncThrowingStream<Generation, Error>, Error>
}

private enum GGUFBridgeTaskContext {
    @TaskLocal static var identifier: UUID?
}

#if DEBUG
/// The joined GGUF completion, including prompt cost for ordinary Chat turns.
enum GGUFCompletionObserverForTesting {
    @TaskLocal static var completed: (@Sendable (GGUFGenerationInfo) -> Void)?
}
#endif

private struct GGUFGenerationOwner {
    let id: UUID
    let task: Task<Void, Never>
}

enum LoadedModelContinuityError: LocalizedError, Equatable {
    case modelNotLoaded
    case identityUnavailable
    case packageChanged
    case lifecycleChanged
    case validationAlreadyInProgress

    var errorDescription: String? {
        switch self {
        case .modelNotLoaded:
            String(localized: "No model is loaded for continuity validation.")
        case .identityUnavailable:
            String(localized: "The loaded model package identity could not be verified. Unload and load the model again.")
        case .packageChanged:
            String(localized: "The loaded model package changed on disk. Unload and load the model again before resuming.")
        case .lifecycleChanged:
            String(localized: "The loaded model changed while its package identity was being verified.")
        case .validationAlreadyInProgress:
            String(localized: "The loaded model package is already being verified. Try again after that check finishes.")
        }
    }
}

private enum ModelContinuitySealError: LocalizedError {
    case changedDuringLoad
    case missingRuntimeContainer

    var errorDescription: String? {
        switch self {
        case .changedDuringLoad:
            String(localized: "The model package changed while it was loading. Load it again from a stable local folder.")
        case .missingRuntimeContainer:
            String(localized: "The model loader completed without a runtime container.")
        }
    }
}

private enum ModelContinuitySnapshotError: Error {
    case invalidPackage
}

/// Reproduces Activity Monitor's system-wide `Memory Used` value from the
/// public Mach VM counters. Activity Monitor subtracts truly free pages and
/// file-backed cache from physical memory; speculative pages are already part
/// of `free_count`, but are also file-backed, so they must not be subtracted
/// twice.
enum SystemMemoryMetrics {
    /// Request the stable revision containing the fields used below. A newer
    /// SDK can append counters which the running kernel does not support.
    static func vmStatistics() -> vm_statistics64_data_t? {
        var info = vm_statistics64_data_t()
        guard let end = MemoryLayout<vm_statistics64_data_t>.offset(of: \.swapped_count) else { return nil }
        let required = mach_msg_type_number_t(end / MemoryLayout<integer_t>.size)
        var count = required
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(required)) { rebound in
                host_statistics64(host, HOST_VM_INFO64, rebound, &count)
            }
        }
        guard result == KERN_SUCCESS, count >= required else { return nil }
        return info
    }

    static func usedPhysicalBytes() -> UInt64? {
#if DEBUG
        // Synthetic load/admission tests share the same task-scoped host
        // reading as native runtime and checkpoint admission.
        if let snapshot = NativeMLXRuntimeTelemetry.snapshotForTesting { return snapshot.usedPhysicalBytes }
#endif
        guard let info = vmStatistics() else { return nil }
        let pageSize = UInt64(Darwin.getpagesize())
        guard pageSize > 0 else { return nil }
        let totalPages = HostMemory.actualPhysicalBytes / pageSize
        let usedPages = activityMonitorUsedPageCount(
            totalPages: totalPages,
            freePages: UInt64(info.free_count),
            speculativePages: UInt64(info.speculative_count),
            fileBackedPages: UInt64(info.external_page_count)
        )
        guard usedPages <= UInt64.max / pageSize else { return nil }
        return HostMemory.measuredUsage(usedPages * pageSize)
    }

    static func activityMonitorUsedPageCount(
        totalPages: UInt64,
        freePages: UInt64,
        speculativePages: UInt64,
        fileBackedPages: UInt64
    ) -> UInt64 {
        let trulyFreePages = freePages >= speculativePages
            ? freePages - speculativePages
            : 0
        let unavailablePages = trulyFreePages
            .addingReportingOverflow(fileBackedPages)
        guard !unavailablePages.overflow,
              totalPages >= unavailablePages.partialValue
        else { return 0 }
        return totalPages - unavailablePages.partialValue
    }
}

/// Qwen templates require the user query, which tool-only ChatSession continuation
/// omits. Tokenize the full transcript each pass and prefill only the uncached suffix.
/// Compaction, tool-schema/thinking changes and broken prefixes explicitly
/// invalidate reuse; full prefill must not be reported as reuse.
enum QwenStructuredContinuationPolicy {
    struct Fingerprint: Equatable, Sendable {
        let system: String
        let toolsSignature: String
        let thinkingEnabled: Bool
        let reasoningStrength: ReasoningStrength
        let prefillWindowTokens: Int?
        let cacheConfiguration: String?

        init(system: String, toolsSignature: String, thinkingEnabled: Bool, reasoningStrength: ReasoningStrength,
             prefillWindowTokens: Int? = nil, cacheConfiguration: String? = nil) {
            self.system = system; self.toolsSignature = toolsSignature
            self.thinkingEnabled = thinkingEnabled; self.reasoningStrength = reasoningStrength
            self.prefillWindowTokens = prefillWindowTokens; self.cacheConfiguration = cacheConfiguration
        }
    }

    static let unrewindableDivergenceReason = "prefix diverged inside a cache that cannot rewind"
    /// Rendering a completed turn replaces the cached assistant generation tail
    /// (`<|im_start|>assistant\n<think>\n`); allow only this bounded tail divergence.
    static let generationPromptTailTokens = 16

    struct Plan: Equatable, Sendable {
        let reusedPrefixTokens: Int
        let newlyEvaluatedTokens: Int
        let invalidationReason: String?

        var reusesPrefix: Bool { reusedPrefixTokens > 0 && invalidationReason == nil }
    }

    static func toolsSignature(_ tools: [ToolSpec]?) -> String {
        guard let tools, !tools.isEmpty else { return "" }
        // A stable name does not imply a stable tool: required arguments,
        // enums, descriptions, and nested schemas are part of the prompt too.
        // Fail closed on a non-JSON definition instead of reusing a prefix
        // under an ambiguous fingerprint.
        guard JSONSerialization.isValidJSONObject(tools),
              let data = try? JSONSerialization.data(
                withJSONObject: tools,
                options: [.sortedKeys, .withoutEscapingSlashes]
              ) else {
            return "invalid-tool-schema-\(UUID().uuidString)"
        }
        return StableDigest.digest(data: data)
    }

    static func plan(
        cachedPromptTokens: [Int],
        promptTokens: [Int],
        cachedFingerprint: Fingerprint?,
        fingerprint: Fingerprint,
        visualIncompatibility: String? = nil,
        cacheCanRewind: Bool = true
    ) -> Plan {
        if let visualIncompatibility {
            return Plan(reusedPrefixTokens: 0, newlyEvaluatedTokens: promptTokens.count,
                        invalidationReason: visualIncompatibility)
        }
        guard !promptTokens.isEmpty else {
            return Plan(
                reusedPrefixTokens: 0,
                newlyEvaluatedTokens: 0,
                invalidationReason: "empty prompt"
            )
        }
        guard cachedFingerprint == fingerprint else {
            return Plan(
                reusedPrefixTokens: 0,
                newlyEvaluatedTokens: promptTokens.count,
                invalidationReason: invalidationReason(
                    cached: cachedFingerprint,
                    new: fingerprint
                )
            )
        }
        guard !cachedPromptTokens.isEmpty else {
            return Plan(
                reusedPrefixTokens: 0,
                newlyEvaluatedTokens: promptTokens.count,
                invalidationReason: "no cached prefix"
            )
        }
        let common = commonPrefixLength(cachedPromptTokens, promptTokens)
        // This proposes a token prefix only. Live cache validation must refuse
        // recurrent rewind; a separately verified checkpoint can restore the
        // exact prefix even when the rendered generation tail has changed.
        if !cacheCanRewind,
           cachedPromptTokens.count - common > generationPromptTailTokens {
            return Plan(
                reusedPrefixTokens: 0,
                newlyEvaluatedTokens: promptTokens.count,
                invalidationReason: "\(unrewindableDivergenceReason) (common \(common) of \(cachedPromptTokens.count))"
            )
        }
        // Re-evaluate at least the last prompt token so logits sit at the new end.
        let retained = min(common, promptTokens.count - 1)
        guard retained > 0 else {
            return Plan(
                reusedPrefixTokens: 0,
                newlyEvaluatedTokens: promptTokens.count,
                invalidationReason: "prefix diverged"
            )
        }
        return Plan(
            reusedPrefixTokens: retained,
            newlyEvaluatedTokens: promptTokens.count - retained,
            invalidationReason: nil
        )
    }

    static func commonPrefixLength(_ a: [Int], _ b: [Int]) -> Int {
        let limit = min(a.count, b.count)
        var index = 0
        while index < limit, a[index] == b[index] { index += 1 }
        return index
    }

    private static func invalidationReason(
        cached: Fingerprint?,
        new: Fingerprint
    ) -> String {
        guard let cached else { return MLXContinuationLoss.coldStart }
        if cached.system != new.system { return "system instructions changed" }
        if cached.toolsSignature != new.toolsSignature { return "tools changed" }
        if cached.thinkingEnabled != new.thinkingEnabled { return "thinking mode changed" }
        if cached.reasoningStrength != new.reasoningStrength {
            return "reasoning strength changed"
        }
        if cached.prefillWindowTokens != new.prefillWindowTokens { return "prefill window changed" }
        if cached.cacheConfiguration != new.cacheConfiguration { return "KV settings changed" }
        return "continuation fingerprint changed"
    }
}

/// Why the engine holds no prompt cache for the pass it is about to plan,
/// when it held one for this conversation before. A plan reports one of these
/// in place of "cold start", which is kept for the one case it names: nothing
/// has been cached for this conversation since the model was loaded.
enum MLXContinuationLoss {
    static let coldStart = "cold start"
    static let sessionReset = "session cache was reset"
    static let otherConversation = "cache was released for another conversation"
    static let stoppedPass = "previous pass was stopped and its cache could not be kept"
    static let metalOutOfMemory = "cache was retired after a Metal out-of-memory error"
    static let unsupportedVisualPass = "previous pass had an image this model cannot continue from"
    static let subagent = "cache was released for a subagent"
    static let auxiliaryPass = "cache could not be restored after a memory review or subagent"
    /// Every managed text pass reads its whole prompt by design.
    static let managedTextPass = "managed text passes keep no prompt cache"
    static let memoryAdmissionRefusal = "previous attempt was refused by memory admission"
    static let metalFailure = "previous attempt ran out of Metal memory"
    static let failedAttempt = "previous attempt failed before it finished reading the prompt"
    /// A saved snapshot matched the prompt, and the live cache had been emptied
    /// for it (or there was none), but the restore did not happen.
    static let diskRestoreRefused = "disk snapshot restore refused by memory admission"
    static let diskRestoreFailed = "disk snapshot could not be loaded"
    /// More caches were lost than are remembered: nothing may be called a cold start.
    static let unrecorded = "an earlier cache was released; why is no longer recorded"
    /// Why a cache holds no checkpoint at the end of the stable head.
    static let headGivenUp = "given up under memory pressure"
    static let headRefused = "refused by memory admission when the head was read"
    static let headCacheReplaced = "the cache was replaced under it and could not be followed"
    static let headCacheMoved = "the cache moved back before the end of the head"
    static let headNeverTaken = "none was taken for this cache"
    static let headDiskRestore = "the cache was replaced by a disk snapshot that starts past the head"

    /// A pass that failed while it was built or while it generated.
    static func failedPass(_ error: any Error) -> String {
        if case ChatContentLimitError.contextMemoryShortage = error { return memoryAdmissionRefusal }
        if AgentMemoryFailure.isMetalOutOfMemory(error) { return metalFailure }
        if error is CancellationError { return stoppedPass }
        return failedAttempt
    }
}

/// What the Agent controller says is the stable head of its prompt: the
/// conversation before the task and the task message, as every pass of the
/// run renders them (the system text and the tool definitions come with every
/// pass). The engine keeps a prompt checkpoint at its end for the whole run.
struct AgentStableHead {
    /// One named block of the system text, by digest, so a changed head can
    /// say which block changed.
    struct Block: Codable, Equatable, Sendable {
        let name: String
        let digest: String
        init(name: String, text: String) {
            self.name = name
            digest = StableDigest.digest(data: Data(text.utf8))
        }
    }

    let messages: [Chat.Message]
    /// The first pass after a compaction: its receipt says what it read again and why.
    let followsCompaction: Bool
    let systemBlocks: [Block]
}

/// What the first pass after a compaction read, and why it read
/// everything when it did. In the pass receipt and the run trace.
struct CompactionPassReuse: Codable, Equatable, Sendable {
    /// Always "compaction": why this pass is measured.
    var reason = "compaction"
    /// Where the stable head ends (its window boundary), when known.
    var headTokens: Int?
    var reusedTokens: Int
    var readTokens: Int
    /// Set when nothing was reused: why.
    var fullRead: String?

    var traceLine: String {
        let head = headTokens.map(String.init) ?? "unknown"
        if let fullRead {
            return "Compaction pass: reason=\(reason) head=\(head) reused=0 read=\(readTokens) full read: \(fullRead)"
        }
        return "Compaction pass: reason=\(reason) head=\(head) reused=\(reusedTokens) read=\(readTokens)"
    }

    /// Why the first pass after a compaction read its whole prompt. The
    /// order: no cache at all, a head that changed (which block or message),
    /// a cache without a head checkpoint (and why), the plan's own reason.
    static func fullReadReason(hasCache: Bool, planReason: String?, systemChanged: Bool, toolsChanged: Bool,
                               changedBlock: String?, changedSegment: String?, holdsHead: Bool,
                               headLoss: String?, needsCheckpoint: Bool) -> String {
        guard hasCache else { return "no cache: " + (planReason ?? MLXContinuationLoss.coldStart) }
        if systemChanged { return "head changed: " + (changedBlock.map { "system block " + $0 } ?? "system text") }
        if toolsChanged { return "head changed: tool definitions" }
        if let changedSegment { return "head changed: " + changedSegment }
        if needsCheckpoint, !holdsHead { return "no head checkpoint: " + (headLoss ?? MLXContinuationLoss.headNeverTaken) }
        return planReason ?? "prefix diverged"
    }

    /// The first head message (system text first) that differs, by name.
    static func changedSegment(held: [String], current: [String]) -> String? {
        for index in 0..<max(held.count, current.count) {
            let a = index < held.count ? held[index] : nil
            let b = index < current.count ? current[index] : nil
            guard a != b else { continue }
            if index == 0 { return "system text" }
            if index == max(held.count, current.count) - 1 { return "task message" }
            let role = (b ?? a ?? "").prefix { $0 != ":" }
            return "history[\(index)]/\(role)"
        }
        return nil
    }

    static func changedBlock(held: [AgentStableHead.Block], current: [AgentStableHead.Block]) -> String? {
        for index in 0..<max(held.count, current.count) {
            let a = index < held.count ? held[index] : nil
            let b = index < current.count ? current[index] : nil
            if a != b { return (b ?? a)?.name }
        }
        return nil
    }
}

enum MLXPromptTokenShapeError: LocalizedError {
    case emptySuffix
    case unsupportedPreparedShape([Int])

    var errorDescription: String? {
        switch self {
        case .emptySuffix:
            "The prepared MLX prompt suffix is empty."
        case .unsupportedPreparedShape(let shape):
            "Unsupported prepared MLX token shape: \(shape)."
        }
    }
}

/// Preserve the processor's token rank: MLXLLM uses `[N]`, MLXVLM `[1, N]`.
/// Promoting text tokens to `[1, N]` makes chunked prefill slice the batch axis,
/// producing an empty tensor and a fatal QuantizedEmbedding reshape.
enum MLXPromptTokenShapePolicy {
    static func reconstructedShape(
        preparedShape: [Int],
        suffixTokenCount: Int
    ) throws -> [Int] {
        guard suffixTokenCount > 0 else {
            throw MLXPromptTokenShapeError.emptySuffix
        }
        if preparedShape.count == 1 {
            return [suffixTokenCount]
        }
        if preparedShape.count == 2, preparedShape.first == 1 {
            return [1, suffixTokenCount]
        }
        throw MLXPromptTokenShapeError.unsupportedPreparedShape(
            preparedShape
        )
    }
}

/// Makes prefill cancellable between pieces; TokenIterator's initializer and
/// some model prepare implementations otherwise process it synchronously.
/// Call the model's prepare two windows at a time, limiting each window to
/// 512 tokens to bound Stop/Quit latency. Evaluate the cache and check cancellation
/// between pieces, carrying the warm cache and returned model state forward.
/// Leave the final piece to TokenIterator to start generation.
enum MLXCancellablePrefill {
    struct Remainder {
        let tokens: [Int]
        let state: LMOutput.State?
    }

    enum Failure: LocalizedError {
        case unexpectedRemainder

        var errorDescription: String? {
            "The model's prompt preparation returned tokens that are not the end of the prompt piece."
        }
    }

    static let maximumPieceWindowTokens = 512

    static func pieceWindow(configured windowSize: Int?) -> Int {
#if DEBUG
        if let override = pieceWindowOverrideForTesting { return max(1, override) }
#endif
        return max(1, min(windowSize ?? maximumPieceWindowTokens, maximumPieceWindowTokens))
    }

    static func pieceTokenCount(windowSize: Int?) -> Int {
        2 * pieceWindow(configured: windowSize)
    }

#if DEBUG
    /// Physical comparison seam: the old single prefill, for equal-output and
    /// stop-latency measurements against the same loaded model.
    nonisolated(unsafe) static var usesSinglePrefillForTesting = false
    /// Physical throughput seam: a different window for the cancellable pieces.
    nonisolated(unsafe) static var pieceWindowOverrideForTesting: Int?
#endif

    /// Ordinary callers retain the SDK's deferred tail of at most two windows.
    /// Agent checkpoints evaluate fixed whole windows and leave one partial
    /// window (at least one token) for `TokenIterator`. Completing deferred SDK
    /// text with the normal forward preserves identical cold/warm kernel shapes.
    /// `boundary` sees each realized piece that another piece follows, after
    /// a cancellation check: the count of `tokens` now in the cache and the
    /// state a continuation from exactly there needs. The final boundary is
    /// the returned remainder itself.
    static func run(
        tokens: [Int],
        preparedShape: [Int],
        model: any LanguageModel,
        cache: [KVCache],
        state initialState: LMOutput.State? = nil,
        windowSize: Int?,
        alignCheckpointToWindow: Bool = false,
        checkpointTokenCount: Int? = nil,
        promptProgress: PromptProcessingProgress? = nil,
        interrupted: (_ evaluatedTokens: Int, _ state: LMOutput.State?) -> Void = { _, _ in },
        boundary: (_ evaluatedTokens: Int, _ state: LMOutput.State?) throws -> Void = { _, _ in }
    ) throws -> Remainder {
        var mutableCache = cache
        return try runMutable(tokens: tokens, preparedShape: preparedShape, model: model,
            cache: &mutableCache, state: initialState, windowSize: windowSize,
            alignCheckpointToWindow: alignCheckpointToWindow, checkpointTokenCount: checkpointTokenCount,
            promptProgress: promptProgress,
            interrupted: { _, evaluated, state in interrupted(evaluated, state) },
            boundary: { _, evaluated, state in try boundary(evaluated, state) })
    }

    /// The owner can replace attention leaves between realized pieces. Doing
    /// this before the next forward avoids building a full FP16 prompt before
    /// a requested quantized cache starts saving memory.
    static func runMutable(
        tokens: [Int], preparedShape: [Int], model: any LanguageModel,
        cache: inout [KVCache], state initialState: LMOutput.State? = nil,
        windowSize: Int?, alignCheckpointToWindow: Bool = false,
        checkpointTokenCount: Int? = nil,
        promptProgress: PromptProcessingProgress? = nil,
        maximumTailTokens: () -> Int = { Int.max },
        preparePiece: (_ cache: inout [KVCache], _ tokens: Int, _ state: LMOutput.State?) throws -> Int = { _, count, _ in count },
        completedPiece: (_ cache: inout [KVCache], _ state: LMOutput.State?) throws -> Void = { _, _ in },
        interrupted: (_ cache: [KVCache], _ evaluatedTokens: Int, _ state: LMOutput.State?) -> Void = { _, _, _ in },
        boundary: (_ cache: [KVCache], _ evaluatedTokens: Int, _ state: LMOutput.State?) throws -> Void = { _, _, _ in }
    ) throws -> Remainder {
        let window = pieceWindow(configured: windowSize)
#if DEBUG
        if usesSinglePrefillForTesting { return Remainder(tokens: tokens, state: initialState) }
#endif
        let piece = 2 * window
        // Fixed causal windows make restored and cold prefill use identical
        // kernel shapes. Arbitrary short checkpoints change floating-point
        // reduction order even when the final greedy tokens happen to agree.
        let tail = alignCheckpointToWindow ? (max(1, tokens.count) - 1) % window + 1 : piece
        // Split a piece at this exact suffix-relative boundary, even when it
        // falls inside the normal iterator remainder. Leave a decode token.
        let checkpoint = checkpointTokenCount.map { min(max(0, $0), max(0, tokens.count - 1)) } ?? 0
        var remaining = tokens
        var state = initialState
        while tokens.count - remaining.count < checkpoint
            || remaining.count > min(tail, max(1, maximumTailTokens())) {
            if Task.isCancelled {
                interrupted(cache, tokens.count - remaining.count, state)
                throw CancellationError()
            }
            let untilCheckpoint = checkpoint - (tokens.count - remaining.count)
            let proposed = min(alignCheckpointToWindow ? window : piece,
                untilCheckpoint > 0 ? untilCheckpoint : Int.max)
            let admitted: Int
            do { admitted = try preparePiece(&cache, min(proposed, remaining.count - 1), state) }
            catch {
                // A genuine memory refusal still owns a complete prefix here.
                // Save it before the engine retires the failed construction.
                interrupted(cache, tokens.count - remaining.count, state)
                throw error
            }
            let pieceCount = max(1, min(proposed, remaining.count - 1, admitted))
            let head = Array(remaining.prefix(pieceCount))
            let shape = try MLXPromptTokenShapePolicy.reconstructedShape(
                preparedShape: preparedShape,
                suffixTokenCount: head.count
            )
            let input = LMInput(tokens: MLXArray(head.map { Int32($0) }).reshaped(shape))
            switch try model.prepare(input, cache: cache, state: state, windowSize: min(window, pieceCount)) {
            case .tokens(let unevaluated):
                let tail = unevaluated.tokens.asType(.int32).flattened().asArray(Int32.self).map { Int($0) }
                guard tail.count <= head.count, head.suffix(tail.count).elementsEqual(tail) else {
                    throw Failure.unexpectedRemainder
                }
                if alignCheckpointToWindow || checkpoint > 0 {
                    // Complete the SDK's returned text by the same normal
                    // forward TokenIterator would use, but without sampling.
                    // Every checkpoint now ends on a whole causal window.
                    if !tail.isEmpty {
                        let text = unevaluated.tokens.ndim == 1 ? unevaluated[text: .newAxis] : unevaluated
                        let output = withPreparedCache(cache, lengths: unevaluated.sequenceLengths) {
                            model(text, cache: cache.isEmpty ? nil : cache, state: state)
                        }
                        state = output.state
                    }
                    remaining = Array(remaining.dropFirst(pieceCount))
                } else {
                    if tail == head { return Remainder(tokens: remaining, state: state) }
                    remaining = tail + remaining.dropFirst(pieceCount)
                }
            case .logits(let output):
                state = output.state
                remaining = Array(remaining.dropFirst(pieceCount))
            }
            // A model may return lazy work; realize this piece before the next
            // check so cancellation stops real GPU work, not graph building.
            eval(cache)
            try completedPiece(&cache, state)
            // The reused prefix is already in the cache; only this suffix
            // contributes work to the current pass.
            promptProgress?.record(processedTokens: tokens.count - remaining.count,
                totalTokens: tokens.count)
            if Task.isCancelled {
                interrupted(cache, tokens.count - remaining.count, state)
                throw CancellationError()
            }
            // Terminal state is returned to the caller for its final capture.
            // If adaptive prefill must continue, publish the requested boundary
            // before another piece changes the recurrent state.
            if remaining.count > tail || (checkpoint > 0 && tokens.count - remaining.count == checkpoint
                && remaining.count > min(tail, max(1, maximumTailTokens()))) {
                // The remainder is unevaluated; the carried state and every
                // realized cache layer describe this same completed boundary.
                do {
                    try Task.checkCancellation()
                    try boundary(cache, tokens.count - remaining.count, state)
                } catch {
                    if error is CancellationError { interrupted(cache, tokens.count - remaining.count, state) }
                    throw error
                }
            }
        }
        if Task.isCancelled {
            interrupted(cache, tokens.count - remaining.count, state)
            throw CancellationError()
        }
        return Remainder(tokens: remaining, state: state)
    }

    static func runMutableAsync(
        tokens: [Int], preparedShape: [Int], model: any LanguageModel,
        cache: inout [KVCache], state initialState: LMOutput.State? = nil,
        windowSize: Int?, alignCheckpointToWindow: Bool = false,
        checkpointTokenCount: Int? = nil,
        promptProgress: PromptProcessingProgress? = nil,
        maximumTailTokens: () -> Int = { Int.max },
        preparePiece: (_ cache: inout [KVCache], _ tokens: Int, _ state: LMOutput.State?) async throws -> Int = { _, count, _ in count },
        completedPiece: (_ cache: inout [KVCache], _ state: LMOutput.State?) throws -> Void = { _, _ in },
        interrupted: (_ cache: [KVCache], _ evaluatedTokens: Int, _ state: LMOutput.State?) -> Void = { _, _, _ in },
        boundary: (_ cache: [KVCache], _ evaluatedTokens: Int, _ state: LMOutput.State?) throws -> Void = { _, _, _ in }
    ) async throws -> Remainder {
        let window = pieceWindow(configured: windowSize)
#if DEBUG
        if usesSinglePrefillForTesting { return Remainder(tokens: tokens, state: initialState) }
#endif
        let piece = 2 * window
        // Fixed causal windows make restored and cold prefill use identical
        // kernel shapes. Arbitrary short checkpoints change floating-point
        // reduction order even when the final greedy tokens happen to agree.
        let tail = alignCheckpointToWindow ? (max(1, tokens.count) - 1) % window + 1 : piece
        // Split a piece at this exact suffix-relative boundary, even when it
        // falls inside the normal iterator remainder. Leave a decode token.
        let checkpoint = checkpointTokenCount.map { min(max(0, $0), max(0, tokens.count - 1)) } ?? 0
        var remaining = tokens
        var state = initialState
        while tokens.count - remaining.count < checkpoint
            || remaining.count > min(tail, max(1, maximumTailTokens())) {
            if Task.isCancelled {
                interrupted(cache, tokens.count - remaining.count, state)
                throw CancellationError()
            }
            let untilCheckpoint = checkpoint - (tokens.count - remaining.count)
            let proposed = min(alignCheckpointToWindow ? window : piece,
                untilCheckpoint > 0 ? untilCheckpoint : Int.max)
            let admitted: Int
            do { admitted = try await preparePiece(&cache, min(proposed, remaining.count - 1), state) }
            catch {
                // A genuine memory refusal still owns a complete prefix here.
                // Save it before the engine retires the failed construction.
                interrupted(cache, tokens.count - remaining.count, state)
                throw error
            }
            let pieceCount = max(1, min(proposed, remaining.count - 1, admitted))
            let head = Array(remaining.prefix(pieceCount))
            let shape = try MLXPromptTokenShapePolicy.reconstructedShape(
                preparedShape: preparedShape,
                suffixTokenCount: head.count
            )
            var earlyRemainder: Remainder?
            try MLX.withError {
                let input = LMInput(tokens: MLXArray(head.map { Int32($0) }).reshaped(shape))
                switch try model.prepare(input, cache: cache, state: state, windowSize: min(window, pieceCount)) {
                case .tokens(let unevaluated):
                    let tail = unevaluated.tokens.asType(.int32).flattened().asArray(Int32.self).map { Int($0) }
                    guard tail.count <= head.count, head.suffix(tail.count).elementsEqual(tail) else {
                        throw Failure.unexpectedRemainder
                    }
                    if alignCheckpointToWindow || checkpoint > 0 {
                        // Complete the SDK's returned text by the same normal
                        // forward TokenIterator would use, but without sampling.
                        // Every checkpoint now ends on a whole causal window.
                        if !tail.isEmpty {
                            let text = unevaluated.tokens.ndim == 1 ? unevaluated[text: .newAxis] : unevaluated
                            let output = withPreparedCache(cache, lengths: unevaluated.sequenceLengths) {
                                model(text, cache: cache.isEmpty ? nil : cache, state: state)
                            }
                            state = output.state
                        }
                        remaining = Array(remaining.dropFirst(pieceCount))
                    } else {
                        if tail == head { earlyRemainder = Remainder(tokens: remaining, state: state); return }
                        remaining = tail + remaining.dropFirst(pieceCount)
                    }
                case .logits(let output):
                    state = output.state
                    remaining = Array(remaining.dropFirst(pieceCount))
                }
                // A model may return lazy work; realize this piece before the next
                // check so cancellation stops real GPU work, not graph building.
                eval(cache)
            }
            if let earlyRemainder { return earlyRemainder }
            try MLX.withError { try completedPiece(&cache, state) }
            Memory.clearCache()
            // The reused prefix is already in the cache; only this suffix
            // contributes work to the current pass.
            promptProgress?.record(processedTokens: tokens.count - remaining.count,
                totalTokens: tokens.count)
            if Task.isCancelled {
                interrupted(cache, tokens.count - remaining.count, state)
                throw CancellationError()
            }
            // Terminal state is returned to the caller for its final capture.
            // If adaptive prefill must continue, publish the requested boundary
            // before another piece changes the recurrent state.
            if remaining.count > tail || (checkpoint > 0 && tokens.count - remaining.count == checkpoint
                && remaining.count > min(tail, max(1, maximumTailTokens()))) {
                // The remainder is unevaluated; the carried state and every
                // realized cache layer describe this same completed boundary.
                do {
                    try Task.checkCancellation()
                    try boundary(cache, tokens.count - remaining.count, state)
                } catch {
                    if error is CancellationError { interrupted(cache, tokens.count - remaining.count, state) }
                    throw error
                }
            }
        }
        if Task.isCancelled {
            interrupted(cache, tokens.count - remaining.count, state)
            throw CancellationError()
        }
        return Remainder(tokens: remaining, state: state)
    }
}

struct QwenPassMetrics: Sendable, Equatable {
    let sessionID: UUID
    let logicalPromptTokens: Int
    let newlyEvaluatedTokens: Int
    let reusedPrefixTokens: Int
    let invalidationReason: String?
    let generatedTokens: Int?
    let prefillSeconds: Double?
    let decodeSeconds: Double?
    let toolCallCount: Int

    var line: String {
        var parts = [
            "qwen-kv session=\(sessionID.uuidString.lowercased())",
            "logical \(logicalPromptTokens)",
            "reused \(reusedPrefixTokens)",
            "new \(newlyEvaluatedTokens)",
        ]
        if let invalidationReason {
            parts.append("invalidate \(invalidationReason)")
        }
        if let prefillSeconds {
            parts.append(String(format: "prefill %.1fs", prefillSeconds))
        }
        if let decodeSeconds {
            parts.append(String(format: "decode %.1fs", decodeSeconds))
        }
        parts.append(generatedTokens.map { "generated \($0)" } ?? "generated unavailable")
        parts.append("tools \(toolCallCount)")
        return parts.joined(separator: ", ")
    }

    func completing(
        generatedTokens: Int?,
        prefillSeconds: Double?,
        decodeSeconds: Double?,
        toolCallCount: Int
    ) -> QwenPassMetrics {
        QwenPassMetrics(
            sessionID: sessionID,
            logicalPromptTokens: logicalPromptTokens,
            newlyEvaluatedTokens: newlyEvaluatedTokens,
            reusedPrefixTokens: reusedPrefixTokens,
            invalidationReason: invalidationReason,
            generatedTokens: generatedTokens,
            prefillSeconds: prefillSeconds,
            decodeSeconds: decodeSeconds,
            toolCallCount: toolCallCount
        )
    }
}

/// Prompt-prefix equality alone cannot restore tokens discarded by a rotating
/// cache. Inspect live cache capabilities only after its producer has joined.
enum MLXAgentCacheReusePolicy {
    static let unavailableRewindReason = "live attention cache cannot safely rewind"
    static let compositeOffsetReason = "composite cache offsets cannot safely validate rewind"
    static let recurrentCheckpointReason = "recurrent cache requires an exact prompt checkpoint"
    static let incompletePrefixReason = "live attention cache does not contain the retained prefix"

    enum Failure: Error { case unalignedCache }

    static func requiresCheckpoint(_ cache: [KVCache]) -> Bool {
        cache.contains { !MLXPromptCheckpointPolicy.canBorrowAttention($0) }
    }

    static func validated(
        _ plan: QwenStructuredContinuationPolicy.Plan,
        cache: [KVCache],
        promptTokenCount: Int
    ) -> QwenStructuredContinuationPolicy.Plan {
        guard plan.reusesPrefix else { return plan }
        // CacheList inherits offset=0 even when its children contain tokens.
        // The flat trim path cannot use that value to restore a common prefix.
        if cache.contains(where: { $0 is CacheList }) {
            return .init(reusedPrefixTokens: 0, newlyEvaluatedTokens: promptTokenCount,
                         invalidationReason: compositeOffsetReason)
        }
        // Recurrent arrays include the decoded tail and have no usable offset
        // or trim operation. Token equality cannot authorize their live reuse.
        if cache.contains(where: { $0 is ArraysCache }) {
            return .init(reusedPrefixTokens: 0, newlyEvaluatedTokens: promptTokenCount,
                         invalidationReason: recurrentCheckpointReason)
        }
        // `isTrimmable` alone is insufficient: a rotating/chunked cache
        // may already have discarded keys needed at the earlier boundary.
        guard cache.allSatisfy(MLXPromptCheckpointPolicy.canBorrowAttention) else {
            return .init(reusedPrefixTokens: 0, newlyEvaluatedTokens: promptTokenCount,
                         invalidationReason: unavailableRewindReason)
        }
        guard cache.allSatisfy({ $0.offset >= plan.reusedPrefixTokens }) else {
            return .init(reusedPrefixTokens: 0, newlyEvaluatedTokens: promptTokenCount,
                         invalidationReason: incompletePrefixReason)
        }
        guard cache.allSatisfy({ $0.offset == plan.reusedPrefixTokens || $0.isTrimmable }) else {
            return .init(reusedPrefixTokens: 0, newlyEvaluatedTokens: promptTokenCount,
                         invalidationReason: unavailableRewindReason)
        }
        return plan
    }

    static func alignAttention(_ cache: [KVCache], to tokenCount: Int) throws {
        guard cache.allSatisfy({ MLXPromptCheckpointPolicy.canBorrowAttention($0)
            && $0.offset >= tokenCount }) else {
            throw Failure.unalignedCache
        }
        for layer in cache {
            let extra = layer.offset - tokenCount
            guard extra == 0 || layer.trim(extra) == extra, layer.offset == tokenCount else {
                throw Failure.unalignedCache
            }
        }
    }

    static func checkpointIsAligned(_ cache: [KVCache], to tokenCount: Int) -> Bool {
        cache.allSatisfy { layer in
            if layer is ArraysCache { return true }
            if let list = layer as? CacheList {
                return checkpointIsAligned(MLXPromptCheckpointPolicy.children(of: list), to: tokenCount)
            }
            return layer.offset == tokenCount
        }
    }
}

/// The tokens a pass generates stay in the live cache for the next pass when,
/// and only when, the cache is known to hold exactly a token list that the
/// next prompt starts with. Every other case is the path that existed before:
/// an aligned prompt prefix, the prompt checkpoint, or a cold read.
///
/// Off unless a hidden default turns it on: it has not been measured on a
/// real model yet. While off, a pass keeps no token log, and its receipt and
/// diagnostics say nothing about one.
enum MLXTokenLogPolicy {
    static let key = "agent.debug.reuseGeneratedTokens"

    static func isEnabled(_ defaults: UserDefaults = .standard) -> Bool {
        defaults.object(forKey: key) as? Bool ?? false
    }

    /// Why a pass with a live cache did not continue from its token log.
    enum Refusal: String, Codable, Sendable {
        case logUnknown, partialMatch, noCheckpointBoundary
    }

    /// The list the cache holds after a pass, or nil when that is not proven:
    /// the iterator's own record must begin with the prompt tokens it was
    /// given, and every layer that counts tokens must count exactly the list.
    /// A layer without a count (recurrent state) is covered by those that
    /// have one, because one forward advances all of them.
    static func verifiedLog(prefix: [Int], fed: [Int], prompt: [Int], cache: [KVCache]) -> [Int]? {
        let log = prefix + fed
        guard log.count >= prompt.count, log.starts(with: prompt), holds(cache, log.count) else { return nil }
        return log
    }

    static func holds(_ cache: [KVCache], _ tokenCount: Int) -> Bool {
        func counts(_ layer: KVCache) -> Bool {
            if let list = layer as? CacheList { return MLXPromptCheckpointPolicy.children(of: list).contains(where: counts) }
            return !(layer is ArraysCache)
        }
        return tokenCount > 0 && cache.contains(where: counts)
            && MLXAgentCacheReusePolicy.checkpointIsAligned(cache, to: tokenCount)
    }

    /// How many leading tokens of `prompt` the cache can keep. Attention that
    /// can rewind is trimmed to the longest common prefix. Anything else
    /// continues only from exactly where it stands, so the whole list must be
    /// a proper prefix of the prompt.
    static func reusableTokens(log: [Int], prompt: [Int], cache: [KVCache], canRewind: Bool) -> Int? {
        guard prompt.count > 1, holds(cache, log.count) else { return nil }
        let match = QwenStructuredContinuationPolicy.commonPrefixLength(log, prompt)
        if canRewind {
            // Re-evaluate at least the last prompt token so logits sit at the new end.
            let keep = min(match, prompt.count - 1)
            return keep > 0 ? keep : nil
        }
        return match == log.count && match < prompt.count ? match : nil
    }
}

/// Bounded, immutable per-pass thoughts travel privately until the model's
/// own template is applied. Template rendering, never architecture, determines
/// which reasoning fields are supported.
enum ToolTurnReasoningCarrier {
    static let open = "\u{F8F0}llmini-reasoning\u{F8F1}"
    static let close = "\u{F8F0}/llmini-reasoning\u{F8F1}"
    static let maximumSourceBytes = ChatContentPolicy.maxAssistantOutputBytes

    /// Agent renders opt into the template's declared retention switch so
    /// appended notices do not erase earlier reasoning or invalidate KV state.
    static func retentionContext(template: String?, agentMode: Bool) -> [String: any Sendable] {
        agentMode && template?.contains("preserve_thinking") == true ? ["preserve_thinking": true] : [:]
    }

    /// A field is supported only if the template actually emits its value on
    /// an assistant tool turn. Mere mentions, comments and user fields do not opt in.
    static func fields(in template: String?) -> [String] {
        guard let template, template.utf8.count <= 2 * 1_024 * 1_024 else { return [] }
        return ["reasoning_content", "thinking", "reasoning"].filter { field in
            guard template.contains(field) else { return false }
            let marker = "LLMINI_REASONING_PROBE_267"
            let call: [String: Any] = ["id": "probe", "type": "function",
                "function": ["name": "read_file", "arguments": ["path": "a.txt"]]]
            let messages: [[String: Any]] = [
                ["role": "user", "content": "Read a.txt"],
                ["role": "assistant", "content": "", field: marker, "tool_calls": [call]],
                ["role": "tool", "content": "text", "tool_call_id": "probe", "name": "read_file"]]
            let tool: [String: Any] = ["type": "function", "function": [
                "name": "read_file", "description": "Read a file", "parameters": [
                    "type": "object", "properties": ["path": ["type": "string"]], "required": ["path"]]]]
            // Templates may require declared tools or typed text parts even
            // for text-only input. Probe the supported message shapes without
            // editing the template. Probe the same retention opt-in as Agent.
            for typedContent in [false, true] {
                let shaped = messages.map { message -> [String: Any] in
                    var value = message
                    if typedContent { value["content"] = [["type": "text", "text": message["content"] ?? ""]] }
                    return value
                }
                var context: [String: Any] = [
                    "messages": shaped, "tools": [tool], "add_generation_prompt": true,
                    "enable_thinking": true, "bos_token": "", "eos_token": ""]
                context.merge(retentionContext(template: template, agentMode: true)) { _, new in new }
                let rendered = try? ChatTemplateRenderer.render(template: template, context: context)
                if rendered?.contains(marker) == true { return true }
            }
            return false
        }
    }

    static func bounded(_ text: String) -> String {
        ChatContentPolicy.boundedFragment(text, maximumBytes: maximumSourceBytes).value
    }

    /// Preserve reasoning fields across appended turns. The model's own
    /// template decides which fields it renders; the harness never masks them.
    /// `liftsLeadingThought`: a Chat reply stored as `<think>…</think>answer`
    /// also gives its thought to those fields, for a template (Qwen4) that
    /// renders an earlier thought only from them and would otherwise show the
    /// stored tags as text after its own empty thought.
    static func project(_ messages: [MLXLMCommon.Message], fields: [String],
                        liftsLeadingThought: Bool = false) -> [MLXLMCommon.Message] {
        return messages.map { message in
            var result = message
            guard message["role"] as? String == "assistant" else { return result }
            var reasoning: String?
            func text(_ value: String) -> String {
                var parts = split(value)
                if liftsLeadingThought, parts.reasoning == nil, let lifted = leadingThought(value) { parts = lifted }
                if let thought = parts.reasoning { reasoning = bounded(thought) }
                return !fields.isEmpty && parts.reasoning != nil
                    ? ThinkingParser.parse(parts.content).answer : parts.content
            }
            if let content = message["content"] as? String {
                result["content"] = text(content)
            } else if let parts = message["content"] as? [[String: any Sendable]] {
                result["content"] = parts.map { part in
                    var copy = part
                    if let value = part["text"] as? String { copy["text"] = text(value) }
                    return copy
                }
            }
            for field in fields {
                if let reasoning, !reasoning.isEmpty { result[field] = reasoning }
            }
            return result
        }
    }

    /// The text of every `<think>` block in a pass, in order. `verbatim` keeps
    /// the model's own whitespace and drops only the line break next to each
    /// tag, which the template writes again; the default trims every block.
    static func thought(in text: String, preOpened: Bool = false, verbatim: Bool = false) -> String {
        let text = InklingToolProtocol.hasRouting(text) ? InklingToolProtocol.decoded(text).text
            : HarmonyToolProtocol.hasRouting(text) ? HarmonyToolProtocol.decoded(text).text : text
        var normalizer = MLXOutputNormalizer.Stream(mapsThoughtChannel: true)
        let normalized = normalizer.consume(text) + normalizer.finish()
        var source = ChatContentPolicy.boundedFragment(normalized, maximumBytes: maximumSourceBytes).value
        // Some templates prefill the opener; the generated close still proves
        // that the preceding bytes are reasoning. Bound after detecting it so
        // a long thought's closing tag need not fit inside the retained prefix.
        let start = normalized.range(of: "<think>")
        let implicitClose = normalized.range(of: "</think>").map { end in
            start.map { $0.lowerBound > end.lowerBound } ?? true
        } ?? false
        if implicitClose || (preOpened && start == nil) { source = "<think>" + source }
        var parts: [Substring] = []
        var rest = Substring(source)
        var closed = false
        while true {
            let start = rest.range(of: "<think>")
            // After a closed block, text up to an unmatched close is more
            // thought (as ThinkingParser reads it), not visible text.
            if closed, let end = rest.range(of: "</think>"),
               start.map({ end.lowerBound < $0.lowerBound }) ?? true {
                parts.append(rest[..<end.lowerBound])
                rest = rest[end.upperBound...]
                continue
            }
            guard let start else { break }
            rest = rest[start.upperBound...]
            let end = rest.range(of: "</think>")
            parts.append(rest[..<(end?.lowerBound ?? rest.endIndex)])
            guard let end else { break }
            rest = rest[end.upperBound...]
            closed = true
        }
        return parts.compactMap { part -> String? in
            let trimmed = part.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return nil }
            guard verbatim else { return trimmed }
            var body = part
            if body.hasPrefix("\n") { body = body.dropFirst() }
            if body.hasSuffix("\n") { body = body.dropLast() }
            return String(body)
        }.joined(separator: "\n\n")
    }

    /// `verbatim` stores the reasoning as given; the default trims it.
    static func wrap(_ reasoning: String, content: String, verbatim: Bool = false) -> String {
        let trimmed = reasoning.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return content }
        return open + bounded(verbatim ? reasoning : trimmed) + close + content
    }

    /// The thought of a Chat reply stored as `<think>…</think>answer`, and its answer.
    static func leadingThought(_ content: String) -> (reasoning: String?, content: String)? {
        let text = content.drop { $0.isWhitespace }
        guard text.hasPrefix("<think>"), let end = text.range(of: "</think>") else { return nil }
        let thought = text[text.index(text.startIndex, offsetBy: "<think>".count)..<end.lowerBound]
        return (thought.trimmingCharacters(in: .newlines), String(text[end.upperBound...].drop { $0.isNewline }))
    }

    /// A carried thought and the plain content; plain content is unchanged.
    static func split(_ content: String) -> (reasoning: String?, content: String) {
        guard content.hasPrefix(open), let end = content.range(of: close) else { return (nil, content) }
        let start = content.index(content.startIndex, offsetBy: open.count)
        return (String(content[start..<end.lowerBound]), String(content[end.upperBound...]))
    }

    static func stripped(_ messages: [Chat.Message]) -> [Chat.Message] {
        messages.map { message in
            var plain = message
            plain.content = split(message.content).content
            return plain
        }
    }

    /// Template messages with each carried thought as `reasoning_content`, or
    /// nil when nothing is carried or media needs the model's own generator.
    /// Plain string content renders exactly like Gemma 4's one text part.
    static func templateMessages(_ messages: [Chat.Message]) -> [MLXLMCommon.Message]? {
        guard messages.contains(where: { split($0.content).reasoning != nil }),
              messages.allSatisfy({ $0.images.isEmpty && $0.videos.isEmpty && $0.audios.isEmpty })
        else { return nil }
        return project(DefaultMessageGenerator().generate(messages: messages), fields: ["reasoning_content"])
    }
}

/// Agent levels close reasoning softly when the template has no effort control.
enum ReasoningBudgetPolicy {
    static let key = "agentReasoningBudgetTokens"
    static let defaultTokens = 0
    static let closingNote = "\n\nI have reasoned enough. Now I act on it.\n"
    /// Forced where an acting pass starts drafting code in its thought: the
    /// open fence is closed first, then the thought.
    static let codeDraftClosingNote = "\n```\n\nNo more code in my notes. I write it once, in the tool call or the answer.\n"

    static let limitKey = "agent.reasoningLimitTokens"
    static let automaticLimit = 0
    static let unlimited = -1
    static let presetLimits = [2_048, 4_096, 8_192]
    static let limitRange = 256...131_072

    /// Choices offered next to the Thinking level; a custom value stays listed.
    static func limitChoices(including current: Int) -> [Int] {
        var values = [automaticLimit] + presetLimits + [unlimited]
        if current > 0, !presetLimits.contains(current) { values.insert(current, at: values.count - 1) }
        return values
    }

    static func limitTitle(_ value: Int) -> String {
        if value == automaticLimit { return String(localized: "Automatic") }
        if value == unlimited { return String(localized: "No limit") }
        return value % 1_024 == 0 ? "\(value / 1_024)K" : value.formatted()
    }

    /// Minutes a limit can take at the model's measured decode speed, rounded
    /// up; nil without a measurement. Every hint in the Thinking menus uses it,
    /// so the same limit never reads as two different times.
    static func minutes(_ tokens: Int, tokensPerSecond: Double?) -> Int? {
        guard let speed = tokensPerSecond, speed.isFinite, speed > 0 else { return nil }
        return max(1, Int(min(1_000_000, (Double(tokens) / speed / 60).rounded(.up))))
    }

    /// What a choice means. The number bounds every Agent step, one that plans
    /// and one that acts alike, and every Chat reply.
    static func limitSubtitle(_ value: Int, tokensPerSecond: Double?) -> String {
        if value == automaticLimit { return String(localized: "Model levels in Agent; Chat unchanged") }
        if value == unlimited { return String(localized: "One step can take an hour or more.") }
        guard let time = minutes(value, tokensPerSecond: tokensPerSecond) else {
            return String(localized: "Up to \(value) tokens per Agent step or Chat reply")
        }
        return String(localized: "Up to ~\(time) min per Agent step or Chat reply")
    }

    static func agentTokens(thinkingEnabled: Bool, level: ReasoningStrength,
                            provider: ModelRuntimeProvider?, defaults: UserDefaults = .standard) -> Int? {
        // The Agent driver marks each pass of a planned run as planning or
        // acting; both reason with the chosen limit, as Chat, a Council role,
        // Computer and the menus do.
        AgentReasoningDiscipline.budget(
            chosen: chosenAgentTokens(thinkingEnabled: thinkingEnabled, level: level, provider: provider, defaults: defaults),
            kind: AgentPassScope.reasoningBudgetKind)
    }

    /// The limit the user's choice gives a pass, read without a pass in scope.
    static func chosenAgentTokens(thinkingEnabled: Bool, level: ReasoningStrength,
                                  provider: ModelRuntimeProvider?, defaults: UserDefaults = .standard) -> Int? {
        guard thinkingEnabled, level != .none, let provider else { return nil }
        let templateEffort = !provider.externalMLX && provider.supportsTemplateReasoningEffort
        if AgentPassScope.repetitionRetry {
            let normal = AgentPassScope.$repetitionRetry.withValue(false) {
                chosenAgentTokens(thinkingEnabled: thinkingEnabled, level: level, provider: provider, defaults: defaults)
            }
            return min(normal ?? 1_024, 1_024)
        }
        guard provider.usesAgentReasoningBudget || templateEffort else { return nil }
        let limit = effectiveLimit(defaults)
        if limit == unlimited { return nil }
        if limit > 0 { return min(max(limit, limitRange.lowerBound), limitRange.upperBound) }
        // One thought of the level: Minimal 2K … High 16K, Extra High none (D3),
        // for a model that takes the effort word too: the word follows the row.
        return level.thoughtTokens
    }

    /// A model whose thought the app can limit: one whose template takes no
    /// effort word (a soft budget), or one that takes it on a native runtime.
    /// External workers and Onyx keep their own route.
    static func limitsThought(_ provider: ModelRuntimeProvider?) -> Bool {
        guard let provider else { return false }
        return provider.usesAgentReasoningBudget || (!provider.externalMLX && provider.supportsTemplateReasoningEffort)
    }

    /// What a finite limit means in Agent mode: "4K per step", and with the
    /// model's measured speed "4K per step (~6 min)". A step that plans and one
    /// that acts have the same limit.
    static func agentBudgetSummary(_ chosen: Int, tokensPerSecond: Double? = nil) -> String {
        guard let time = minutes(chosen, tokensPerSecond: tokensPerSecond) else {
            return String(localized: "\(limitTitle(chosen)) per step")
        }
        return String(localized: "\(limitTitle(chosen)) per step (~\(time) min)")
    }

    /// What a level means in Agent mode under the current limit: how much a
    /// step may reason, with the time from the model's measured speed.
    /// Without a measurement it gives no time; `showsTime` leaves the time out
    /// where the text must stay short. `splits` is false where passes are not
    /// marked plan and step (a Computer run without a project): such a row
    /// keeps its shorter text, only the time a step can take.
    static func agentLevelHint(level: ReasoningStrength, provider: ModelRuntimeProvider?,
                               tokensPerSecond: Double?, showsTime: Bool = true, splits: Bool = true,
                               defaults: UserDefaults = .standard) -> String? {
        guard level != .none, let provider,
              provider.usesAgentReasoningBudget || provider.supportsTemplateReasoningEffort else { return nil }
        guard let budget = chosenAgentTokens(thinkingEnabled: true, level: level, provider: provider, defaults: defaults) else {
            if let speed = tokensPerSecond, speed.isFinite, speed >= 10 { return nil }
            return String(localized: "One step can take an hour or more.")
        }
        guard splits else {
            guard let step = minutes(budget, tokensPerSecond: tokensPerSecond) else { return nil }
            return String(localized: "Up to ~\(step) min per step")
        }
        return agentBudgetSummary(budget, tokensPerSecond: showsTime ? tokensPerSecond : nil)
    }

    /// One thought of a Chat reply. A model the app limits thinks as long in
    /// a reply as in an Agent step: the level's number (D3). Any other model
    /// (an external worker) keeps the fixed limit alone.
    static func chatTokens(thinkingEnabled: Bool, level: ReasoningStrength, provider: ModelRuntimeProvider?,
                           defaults: UserDefaults = .standard) -> Int? {
        guard thinkingEnabled else { return nil }
        if let provider, limitsThought(provider) {
            return chosenAgentTokens(thinkingEnabled: true, level: level, provider: provider, defaults: defaults)
        }
        return chatTokens(thinkingEnabled: true, defaults: defaults)
    }

    /// Room a Chat reply keeps for its answer after a limited thought.
    static let chatAnswerRoom = 1_024

    /// A Chat thought limit that still fits the reply's room in the window.
    /// A limit at or past that room is never reached: the window ends the
    /// reply inside its thought, with no answer. Fitted, the thought is closed
    /// with the closing note while half the room or `chatAnswerRoom` is left.
    /// No limit stays no limit.
    static func fittedChatTokens(_ budget: Int?, outputLimit: Int?) -> Int? {
        guard let budget, budget > 0, let outputLimit, outputLimit > 0 else { return budget }
        return min(budget, max(1, outputLimit - min(chatAnswerRoom, outputLimit / 2)))
    }

    static func chatTokens(thinkingEnabled: Bool, defaults: UserDefaults = .standard) -> Int? {
        guard thinkingEnabled else { return nil }
        let limit = effectiveLimit(defaults)
        guard limit > 0 else { return nil }
        return min(max(limit, limitRange.lowerBound), limitRange.upperBound)
    }

    /// Legacy preference used by opt-in fixtures; live Agent budgets use levels.
    static func tokens(_ defaults: UserDefaults = .standard) -> Int? {
        let value = defaults.object(forKey: key) as? Int ?? defaultTokens
        return value > 0 ? value : nil
    }

    /// Reasoning tags that are single tokens in the loaded vocabulary. The
    /// tokenizer answers an unknown token with its `<unk>` id, which made
    /// Gemma 4 look like a `<think>` model and left its budget inert.
    static func tags(tokenizer: any Tokenizer) -> (open: Set<Int>, close: Int)? {
        func id(_ token: String) -> Int? {
            tokenizer.convertTokenToId(token).flatMap { tokenizer.convertIdToToken($0) == token ? $0 : nil }
        }
        for (open, close) in [("<think>", "</think>"), ("<|channel>", "<channel|>")] {
            if let openID = id(open), let closeID = id(close), openID != closeID {
                return ([openID], closeID)
            }
        }
        return nil
    }

    static func opensReasoning(renderedSuffix: String) -> Bool {
        let suffix = renderedSuffix.trimmingCharacters(in: .whitespacesAndNewlines)
        return ["<think>", "<|channel>thought"].contains { suffix.hasSuffix($0) }
    }

    /// Agent budgets force one closer, then leave every channel available, except
    /// Gemma 4's thought channel: in chat and Agent passes alike, with or without a
    /// limit, a closed thought cannot be reopened in that pass (at 4-bit the model
    /// otherwise loops on empty thought blocks after a tool response). Without a
    /// limit that tracker counts nothing and forces nothing, not even the code guard.
    /// `codeGuard` is set for an Agent pass that plans or acts (a run with the
    /// plan/step split): its thought is also closed where it starts drafting
    /// code (see `ReasoningCodeDraftDetector`), once; the limit still counts after it.
    /// `tail` follows the forced closer; a block protocol (Inkling) opens its next block there.
    /// A Chat reply's thought, with or without a limit, is also closed once it stops making
    /// progress: the same span repeating, found by the Agent's own token cycle detector. An
    /// Agent pass keeps its own repetition stop, which ends the pass instead.
    static func tracker(budget: Int?, renderedSuffix: String, isAgentPass: Bool,
        level: ReasoningStrength? = nil, codeGuard: Bool = false,
        tags: () -> (open: Set<Int>, close: Int, channel: Bool)?,
        encode: (String) -> [Int]?, tail tailText: String = "\n\n") -> ReasoningBudgetTracker? {
        let budget = budget.flatMap { $0 > 0 ? $0 : nil }
        guard let tags = tags() else { return nil }
        guard budget != nil || tags.channel || !isAgentPass,
              let note = encode(closingNote), let tail = encode(tailText) else { return nil }
        let codeDraft = codeGuard && isAgentPass && budget != nil
            ? encode(codeDraftClosingNote).map { $0 + [tags.close] + tail } : nil
        return ReasoningBudgetTracker(budget: budget ?? .max, openIDs: tags.open,
            closeID: tags.close, forced: note + [tags.close] + tail,
            opened: opensReasoning(renderedSuffix: renderedSuffix),
            bansReopening: tags.channel, countsPerPass: isAgentPass,
            forcedCloseLevel: isAgentPass ? level : nil, codeDraftForced: codeDraft,
            closesRepeatingThought: !isAgentPass)
    }
}

/// Counts the tokens of an open reasoning block and, once the budget is
/// spent, forces the closing note and tag token by token. The value of each
/// sampled token is read one step later, after its asynchronous evaluation,
/// so decode keeps its pipelining.
final class ReasoningBudgetTracker: @unchecked Sendable {
    let budget: Int
    let openIDs: Set<Int>
    let closeID: Int
    let forced: [Int]
    /// Gemma 4 closes its thought and then opens empty ones, sometimes until a
    /// guard ends the pass. With this set, a
    /// thought closed in this pass cannot be reopened; the model acts instead.
    let bansReopening: Bool
    /// Natural closes do not replenish an Agent pass's reasoning allowance.
    private let countsPerPass: Bool
    private let forcedCloseLevel: ReasoningStrength?
    private var observedTokenCount = 0
    private var forcedCount: Int?
    private(set) var inside: Bool
    private(set) var count = 0
    /// The limit's closure was forced; it is forced once per pass.
    private(set) var didForce = false
    /// The code guard's closure was forced. The limit keeps counting after it:
    /// a thought the model reopens is still bounded by the limit.
    private(set) var didForceCodeGuard = false
    /// Reads a Chat thought's tokens for a span that keeps repeating; nil keeps that stop off.
    private var thoughtCycles: AgentExactCycleDetector<Int>?
    /// The thought was closed because it stopped making progress; once per pass.
    private(set) var didForceRepetition = false
    /// Zero-based positions, among this pass's generated tokens, of the first forced closure.
    private(set) var injectedRange: Range<Int>?
    private(set) var closedOnce = false
    private var queue: [Int] = []
    private var pending: MLXArray?
    /// Built once per pass, on the first step that refuses an opening tag.
    var openingMask: MLXArray?
    var onForce: (@Sendable (Int) -> Void)?
    private var onInjection: (@Sendable (Int, Int) -> Void)?
    /// The closure forced where an acting pass drafts code; nil keeps that guard off.
    private let codeDraftForced: [Int]?
    private var codeDraft = ReasoningCodeDraftDetector()
    private var codeDraftSeen = false
    /// Text of one token for the code-draft guard, when the caller has only ids.
    var decodeToken: (@Sendable (Int) -> String)?
    /// Whether `observe` needs each reasoning token's text.
    var readsReasoningText: Bool { codeDraftForced != nil && !didForce && !didForceCodeGuard }
    /// Why this pass's reasoning ended; a forced end is never replaced by a later natural one.
    private(set) var end: AgentReasoningEnd?
    private var onEnd: (@Sendable (AgentReasoningEnd) -> Void)?

    init(budget: Int, openIDs: Set<Int>, closeID: Int, forced: [Int], opened: Bool,
         bansReopening: Bool = false, countsPerPass: Bool = false,
         forcedCloseLevel: ReasoningStrength? = nil, codeDraftForced: [Int]? = nil,
         closesRepeatingThought: Bool = false) {
        self.budget = budget; self.openIDs = openIDs; self.closeID = closeID
        self.forced = forced; inside = opened; self.bansReopening = bansReopening
        self.countsPerPass = countsPerPass; self.forcedCloseLevel = forcedCloseLevel
        self.codeDraftForced = codeDraftForced
        if closesRepeatingThought {
            thoughtCycles = .init(shortPeriodCoverage: AgentRepetitionStream.tokenShortPeriodCoverage)
        }
    }

    func recordLimit(budget: Int?, inspection: ContextInspectionPass?) {
        guard let inspection else { return }
        inspection.recorder.update(inspection.id) { $0.reasoningBudget = budget }
        onForce = { count in
            inspection.recorder.update(inspection.id) { $0.reasoningCutAtToken = count }
        }
        onEnd = { end in
            inspection.recorder.update(inspection.id) { $0.reasoningEnd = end }
        }
        onInjection = { start, count in
            inspection.recorder.update(inspection.id) {
                $0.injectedTokenStart = start; $0.injectedTokenCount = count
            }
        }
    }

    /// Whether an opening tag must be refused at the next step.
    var refusesOpening: Bool { bansReopening && closedOnce && !inside }

    func sampled(_ token: MLXArray) { pending = token }

    /// The token to force for the next step, if any.
    func nextForcedToken() -> Int? {
        if let token = pending {
            pending = nil
            observe(token.item(Int.self))
        }
        // The limit keeps its own closing note even when a draft was also seen.
        let reason: AgentReasoningEnd? = !didForce && count >= budget ? .limit
            : !didForce && !didForceRepetition && thoughtCycles?.detected != nil ? .repetition
            : (!didForce && !didForceCodeGuard && codeDraftSeen ? .codeGuard : nil)
        if let reason, queue.isEmpty, inside {
            let sequence = reason == .codeGuard ? codeDraftForced ?? forced : forced
            queue = sequence
            switch reason {
            case .limit: didForce = true
            case .repetition: didForceRepetition = true
            default: didForceCodeGuard = true
            }
            forcedCount = count
            onForce?(count)
            end = reason
            onEnd?(reason)
            if injectedRange == nil {
                injectedRange = observedTokenCount ..< observedTokenCount + sequence.count
                onInjection?(observedTokenCount + 1, sequence.count)
            }
        }
        guard !queue.isEmpty else { return nil }
        return queue.removeFirst()
    }

    /// `text` is the token's spelling when the caller already has it; the
    /// code-draft guard otherwise asks `decodeToken`.
    func observe(_ token: Int, text: String? = nil) {
        observedTokenCount += 1
        if openIDs.contains(token) {
            inside = true
            if !countsPerPass { count = 0 }
        } else if token == closeID {
            if inside, forcedCount == nil, end == nil {
                end = .model
                onEnd?(.model)
            }
            inside = false; closedOnce = true
            codeDraft.reasoningClosed()
            if let forcedCount, let level = forcedCloseLevel {
                Logger(subsystem: "io.github.abgitdev.llmmini", category: "ReasoningBudget").notice(
                    "Reasoning closed at \(forcedCount, privacy: .public) tokens (level \(level.rawValue, privacy: .public))")
                self.forcedCount = nil
            }
        } else if inside {
            count += 1
            if !didForceRepetition { _ = thoughtCycles?.consume(token) }
            if readsReasoningText, !codeDraftSeen, let spelled = text ?? decodeToken?(token) {
                codeDraftSeen = codeDraft.consume(spelled)
            }
        }
    }
}

struct ReasoningBudgetProcessor: LogitProcessor {
    var base: LogitProcessor?
    let tracker: ReasoningBudgetTracker

    static func make(budget: Int?, tokenizer: any Tokenizer, renderedSuffix: String,
                     base: LogitProcessor?, isAgentPass: Bool = false,
                     level: ReasoningStrength? = nil, kind: AgentReasoningBudgetKind? = nil,
                     phase: AgentHarnessPhase? = AgentPassScope.reasoningPhase,
                     inspection: ContextInspectionPass? = nil) -> Self? {
        let codeGuard = AgentReasoningDiscipline.guardsCode(kind: kind, phase: phase)
        guard let tracker = ReasoningBudgetPolicy.tracker(budget: budget,
            renderedSuffix: renderedSuffix, isAgentPass: isAgentPass, level: level, codeGuard: codeGuard, tags: {
                guard let tags = ReasoningBudgetPolicy.tags(tokenizer: tokenizer) else { return nil }
                return (tags.open, tags.close, tokenizer.convertIdToToken(tags.close) == "<channel|>")
            }, encode: { tokenizer.encode(text: $0, addSpecialTokens: false) }) else { return nil }
        if tracker.readsReasoningText { tracker.decodeToken = { tokenizer.decode(tokenIds: [$0]) } }
        tracker.recordLimit(budget: budget, inspection: inspection)
        return Self(base: base, tracker: tracker)
    }

    mutating func prompt(_ prompt: MLXArray) { base?.prompt(prompt) }

    func process(logits: MLXArray) -> MLXArray {
        let processed = base?.process(logits: logits) ?? logits
        guard let token = tracker.nextForcedToken() else {
            guard tracker.refusesOpening else { return processed }
            let refused = tracker.openingMask ?? {
                let vocabulary = MLXArray(Int32(0) ..< Int32(processed.dim(-1)))
                var mask = vocabulary .== MLXArray(Int32(-1))
                for id in tracker.openIDs { mask = mask .|| (vocabulary .== MLXArray(Int32(id))) }
                tracker.openingMask = mask
                return mask
            }()
            return MLX.where(refused, MLXArray(Float(-1e9)).asType(processed.dtype), processed)
        }
        let vocabulary = MLXArray(Int32(0) ..< Int32(processed.dim(-1)))
        let open = MLXArray(Float(0)).asType(processed.dtype)
        let closed = MLXArray(Float(-1e9)).asType(processed.dtype)
        return MLX.broadcast(MLX.where(vocabulary .== MLXArray(Int32(token)), open, closed),
                             to: processed.shape)
    }

    mutating func didSample(token: MLXArray) {
        base?.didSample(token: token)
        tracker.sampled(token)
    }
}

/// A saturated rotating cache (Gemma's sliding-window layers) cannot drop the
/// previous pass's generated tokens, so every Agent step used to re-prefill the
/// whole prompt: 52-54 s per step for Gemma 4 12B on this Mac. An exact prompt
/// checkpoint restores those layers; ordinary append-only attention can rewind
/// to that same boundary without retaining a second copy of its entire prefix.
enum MLXPromptCheckpointPolicy {
#if DEBUG
    /// A task-scoped admission fixture; never changes the real allocator or
    /// survives into another test/model task.
    @TaskLocal static var budgetForTesting: Int?
    @TaskLocal static var logitsObserverForTesting: (@Sendable ([Float]) -> Void)?
#endif
    static func budget(physical: UInt64 = HostMemory.physicalBytes,
                       used: UInt64? = SystemMemoryMetrics.usedPhysicalBytes()) -> Int {
#if DEBUG
        if let budgetForTesting { return max(0, budgetForTesting) }
#endif
        guard let used, used < physical else { return 0 }
        let reserve = ModelMemoryPolicy.current().reserve(physicalBytes: physical)
        let free = physical - used
        let usable = free > reserve ? free - reserve : 0
        return Int(min(UInt64(Int.max), min(physical / 4, usable / 2)))
    }

    /// Only the net growth needs new headroom: the old snapshot is retired
    /// before allocating its replacement. Charging both snapshots indefinitely
    /// strands the cache at an old checkpoint as the transcript grows.
    static func replacementBudget(available: Int, replacingBytes: Int,
                                  physical: UInt64 = HostMemory.physicalBytes) -> Int {
        let ceiling = Int(min(UInt64(Int.max), physical / 4))
        return min(ceiling, min(ceiling, max(0, available)) + min(ceiling, max(0, replacingBytes)))
    }

    static func wantsCheckpoint(_ cache: [KVCache], replacingBytes: Int = 0) -> Bool {
        guard needsCheckpoint(cache) else { return false }
        return admission(cache, replacingBytes: replacingBytes).allowed
    }

    /// A layer that cannot drop a decoded tail needs an exact prompt snapshot.
    static func needsCheckpoint(_ cache: [KVCache]) -> Bool {
        cache.contains { !canBorrowAttention($0) }
    }

    /// The admission gate itself, with the size and limit it compared.
    static func admission(_ cache: [KVCache], replacingBytes: Int, state: LMOutput.State? = nil) -> (size: Int, limit: Int, allowed: Bool) {
        let size = snapshotBytes(cache, state: state)
        let limit = replacementBudget(available: budget(), replacingBytes: replacingBytes)
        let allowed = size <= limit
        let reusableAttentionLayers = cache.filter(canBorrowAttention).count
        Logger(subsystem: "io.github.abgitdev.llmmini", category: "PromptCheckpoint").info(
            "checkpoint bytes=\(size) budget=\(limit) decision=\(allowed ? "retained" : "insufficient headroom", privacy: .public) liveBytes=\(bytes(cache)) reusableAttentionLayers=\(reusableAttentionLayers)")
        return (size, limit, allowed)
    }

    /// Run438 kept an 8192-token snapshot through a 41k prompt: each pass asked
    /// for the whole prompt's 840-882 MB against 332-488 MB of admission. An
    /// earlier prefill boundary that still fits advances the snapshot instead.
    /// Growth is measured per piece; the limit also shrinks as the live cache
    /// takes memory, so a single piece of lookahead tends to arrive late.
    static let boundaryLookaheadPieces = 2

    /// Only nominates a boundary: it fits now and the measured growth of the
    /// next pieces is predicted not to. `admission` still decides.
    static func nominatesBoundary(size: Int, growth: Int, limit: Int) -> Bool {
        guard size <= limit, growth > 0 else { return false }
        let (ahead, aheadOverflow) = growth.multipliedReportingOverflow(by: boundaryLookaheadPieces)
        let (projected, overflow) = size.addingReportingOverflow(ahead)
        return aheadOverflow || overflow || projected > limit
    }

    static func bytes(_ cache: [KVCache]) -> Int {
        cache.reduce(0) { total, layer in layer.state.reduce(total) { $0 + $1.nbytes } }
    }

    /// These exact SDK attention implementations append at/after offset;
    /// trim changes only offset. Chunked, rotating and unknown subclasses may
    /// overwrite or discard the prefix and therefore require a snapshot.
    static func canBorrowAttention(_ layer: KVCache) -> Bool {
        (type(of: layer) == KVCacheSimple.self || type(of: layer) == QuantizedKVCache.self)
            && layer.isTrimmable
    }

    /// The pinned SDK documents the child count as the first metadata entry
    /// and exposes indexed children. Inspecting them must not copy attention.
    static func children(of list: CacheList) -> [KVCache] {
        guard let count = list.metaState.first.flatMap(Int.init), count >= 0 else { return [] }
        return (0..<count).map { list[$0] }
    }

    static func snapshotBytes(_ cache: [KVCache], state: LMOutput.State? = nil) -> Int {
        let cacheBytes = cache.reduce(0) { total, layer in
            if let list = layer as? CacheList {
                return total + snapshotBytes(children(of: list))
            }
            return total + (canBorrowAttention(layer) ? 0 : bytes([layer]))
        }
        guard let stateBytes = stateBytes(state) else { return .max }
        let total = cacheBytes.addingReportingOverflow(stateBytes)
        return total.overflow ? .max : total.partialValue
    }

    static func stateBytes(_ state: LMOutput.State?) -> Int? {
        guard let state else { return 0 }
        guard state.speculativeSnapshot() != nil,
              let representation = try? state.promptCacheRepresentation() else { return nil }
        var bytes = 0
        for array in representation.arrays {
            let total = bytes.addingReportingOverflow(array.nbytes)
            guard !total.overflow else { return nil }
            bytes = total.partialValue
        }
        return bytes
    }

    /// Compare independently tokenized renders, rather than subtracting a
    /// model-specific header length: BPE can merge across the suffix boundary.
    static func stablePrefix(prompt: [Int], withoutGenerationPrompt: [Int], withCompletedAssistant: [Int]? = nil) -> Int {
        let history = QwenStructuredContinuationPolicy.commonPrefixLength(prompt, withoutGenerationPrompt)
        guard let withCompletedAssistant else { return history }
        // Some templates change the last history newline when the assistant
        // becomes a stored message. Exclude that provisional token as well.
        return min(history, QwenStructuredContinuationPolicy.commonPrefixLength(prompt, withCompletedAssistant))
    }

    static func checkpointLimit(stablePrefix: Int, promptCount: Int, window: Int) -> Int {
        let available = min(max(0, stablePrefix), max(0, promptCount - 1))
        let window = max(1, window)
        return available / window * window
    }

    /// The checkpoint holds `tokenCount` tokens of the cached prompt; the new
    /// prompt must start with exactly those tokens and extend past them.
    static func restorable(tokenCount: Int, cachedPrompt: [Int], prompt: [Int]) -> Bool {
        tokenCount > 0 && tokenCount < prompt.count
            && QwenStructuredContinuationPolicy.commonPrefixLength(cachedPrompt, prompt) >= tokenCount
    }
}

/// Continue sampling with the logical prompt after prefill takes a suffix.
private struct MLXPrimedLogitProcessor: LogitProcessor {
    var base: any LogitProcessor
    mutating func prompt(_ prompt: MLXArray) {}
    func process(logits: MLXArray) -> MLXArray { base.process(logits: logits) }
    mutating func didSample(token: MLXArray) { base.didSample(token: token) }
}

#if DEBUG
/// Passive raw-logit observation for exact warm/cold physical acceptance.
private struct MLXCheckpointLogitsObserver: LogitProcessor {
    var base: (any LogitProcessor)?
    let observe: @Sendable ([Float]) -> Void
    mutating func prompt(_ prompt: MLXArray) { base?.prompt(prompt) }
    func process(logits: MLXArray) -> MLXArray {
        observe(logits.asType(.float32).flattened().asArray(Float.self))
        return base?.process(logits: logits) ?? logits
    }
    mutating func didSample(token: MLXArray) { base?.didSample(token: token) }
}
#endif

/// Weak identity binds the original append-only prefix without retaining a
/// superseded attention allocation. The live continuation remains its owner.
private final class MLXCheckpointAttentionReference {
    weak var cache: BaseKVCache?
    let identity: ObjectIdentifier

    init(_ cache: BaseKVCache) { self.cache = cache; identity = ObjectIdentifier(cache) }
}

struct MLXPromptCheckpoint {
    private indirect enum Layer {
        case attention(MLXCheckpointAttentionReference)
        case snapshot(KVCache)
        case list([Layer])

        var copies: [KVCache] {
            switch self {
            case .attention: return []
            case .snapshot(let cache): return [cache]
            case .list(let children): return children.flatMap(\.copies)
            }
        }

        init(_ cache: KVCache) {
            if let list = cache as? CacheList {
                self = .list(MLXPromptCheckpointPolicy.children(of: list).map(Layer.init))
            } else if MLXPromptCheckpointPolicy.canBorrowAttention(cache), let attention = cache as? BaseKVCache {
                self = .attention(MLXCheckpointAttentionReference(attention))
            } else {
                self = .snapshot(cache.copy())
            }
        }

        func canRestore(_ live: KVCache, tokenCount: Int) -> Bool {
            switch self {
            case .attention(let reference):
                guard let attention = live as? BaseKVCache, reference.cache === attention else { return false }
                return MLXPromptCheckpointPolicy.canBorrowAttention(attention) && attention.offset >= tokenCount
            case .snapshot(let cache):
                return type(of: live) == type(of: cache)
                    && MLXAgentCacheReusePolicy.checkpointIsAligned([cache], to: tokenCount)
            case .list(let layers):
                guard let list = live as? CacheList else { return false }
                let children = MLXPromptCheckpointPolicy.children(of: list)
                return children.count == layers.count
                    && zip(layers, children).allSatisfy { $0.canRestore($1, tokenCount: tokenCount) }
            }
        }

        func restore(_ live: KVCache, tokenCount: Int) throws -> KVCache {
            switch self {
            case .attention:
                let extra = live.offset - tokenCount
                guard extra == 0 || live.trim(extra) == extra, live.offset == tokenCount else {
                    throw MLXAgentCacheReusePolicy.Failure.unalignedCache
                }
                return live
            case .snapshot(let cache): return cache.copy()
            case .list(let layers):
                guard let list = live as? CacheList else { throw MLXAgentCacheReusePolicy.Failure.unalignedCache }
                let children = MLXPromptCheckpointPolicy.children(of: list)
                let restored = try zip(layers, children).map { try $0.restore($1, tokenCount: tokenCount) }
                // The SDK's transformer visits leaves recursively. Containers
                // remain live; only independent non-rewindable leaves change.
                func leaves(_ cache: KVCache) -> [KVCache] {
                    if let list = cache as? CacheList { return MLXPromptCheckpointPolicy.children(of: list).flatMap(leaves) }
                    return [cache]
                }
                var iterator = restored.flatMap(leaves).makeIterator()
                list.mapChildren { _ in iterator.next()! }
                return list
            }
        }

        func export(_ live: KVCache, tokenCount: Int) throws -> KVCache {
            switch self {
            case .attention:
                // Copy the cache object before changing its offset. Array
                // slices borrow the evaluated prefix while this executor owns
                // the live cache; the bounded writer does not materialize it.
                let detached = live.copy()
                let extra = detached.offset - tokenCount
                guard extra >= 0, extra == 0 || detached.trim(extra) == extra,
                      detached.offset == tokenCount else {
                    throw MLXAgentCacheReusePolicy.Failure.unalignedCache
                }
                return detached
            case .snapshot(let cache):
                return cache.copy()
            case .list(let layers):
                guard let list = live as? CacheList,
                      let detached = list.copy() as? CacheList else {
                    throw MLXAgentCacheReusePolicy.Failure.unalignedCache
                }
                let children = MLXPromptCheckpointPolicy.children(of: list)
                let exported = try zip(layers, children).map { try $0.export($1, tokenCount: tokenCount) }
                func leaves(_ cache: KVCache) -> [KVCache] {
                    if let list = cache as? CacheList { return MLXPromptCheckpointPolicy.children(of: list).flatMap(leaves) }
                    return [cache]
                }
                var iterator = exported.flatMap(leaves).makeIterator()
                detached.mapChildren { _ in iterator.next()! }
                return detached
            }
        }

        /// Only a completed, position-preserving conversion can rebind a
        /// borrowed attention prefix. Recurrent snapshots and LMOutput.State
        /// remain the exact copies captured at the original token boundary.
        func rebindingQuantizedAttention(_ live: KVCache, converted: Set<ObjectIdentifier>, tokenCount: Int) -> Layer? {
            switch self {
            case .attention(let reference):
                if let attention = live as? BaseKVCache, reference.cache === attention { return self }
                guard converted.contains(reference.identity), let quantized = live as? QuantizedKVCache,
                      quantized.offset >= tokenCount else { return nil }
                return .attention(MLXCheckpointAttentionReference(quantized))
            case .snapshot(let snapshot):
                return type(of: snapshot) == type(of: live) ? self : nil
            case .list(let layers):
                guard let list = live as? CacheList else { return nil }
                let children = MLXPromptCheckpointPolicy.children(of: list)
                guard children.count == layers.count else { return nil }
                var rebound: [Layer] = []
                for (layer, child) in zip(layers, children) {
                    guard let value = layer.rebindingQuantizedAttention(child, converted: converted, tokenCount: tokenCount) else { return nil }
                    rebound.append(value)
                }
                return .list(rebound)
            }
        }

        /// A verified transaction copies only an append-only suffix. Authorize
        /// its replacement from the exact previous live identity, never merely
        /// from matching offsets or types. Recurrent prompt snapshots stay put.
        func rebindingSpeculativeAttention(_ live: KVCache, from previous: KVCache, tokenCount: Int) -> Layer? {
            switch self {
            case .attention(let reference):
                guard reference.cache === (previous as? BaseKVCache),
                      type(of: previous) == type(of: live),
                      MLXPromptCheckpointPolicy.canBorrowAttention(live),
                      previous.offset >= tokenCount, live.offset >= tokenCount,
                      let attention = live as? BaseKVCache else { return nil }
                return .attention(MLXCheckpointAttentionReference(attention))
            case .snapshot(let snapshot):
                return type(of: snapshot) == type(of: live) ? self : nil
            case .list(let layers):
                guard let list = live as? CacheList, let old = previous as? CacheList else { return nil }
                let children = MLXPromptCheckpointPolicy.children(of: list)
                let prior = MLXPromptCheckpointPolicy.children(of: old)
                guard children.count == layers.count, prior.count == layers.count else { return nil }
                var rebound: [Layer] = []
                for index in layers.indices {
                    guard let value = layers[index].rebindingSpeculativeAttention(children[index],
                        from: prior[index], tokenCount: tokenCount) else { return nil }
                    rebound.append(value)
                }
                return .list(rebound)
            }
        }
    }

    let tokenCount: Int
    let state: LMOutput.State?
    /// One identity per capture, kept through rebinding: tells whether the
    /// head checkpoint and the moving checkpoint are the same copy.
    let captureID: UUID
    private let layers: [Layer]
    private let stateArrayBytes: Int

    private init(tokenCount: Int, state: LMOutput.State?, layers: [Layer], stateArrayBytes: Int, captureID: UUID) {
        self.tokenCount = tokenCount; self.state = state; self.layers = layers
        self.stateArrayBytes = stateArrayBytes; self.captureID = captureID
    }

    func rebindingQuantizedAttention(to cache: [KVCache], converted: Set<ObjectIdentifier>) -> Self? {
        guard cache.count == layers.count else { return nil }
        var rebound: [Layer] = []
        for (layer, live) in zip(layers, cache) {
            guard let value = layer.rebindingQuantizedAttention(live, converted: converted, tokenCount: tokenCount) else { return nil }
            rebound.append(value)
        }
        let result = Self(tokenCount: tokenCount, state: state, layers: rebound, stateArrayBytes: stateArrayBytes,
                          captureID: captureID)
        return result.canRestore(from: cache) ? result : nil
    }

    func rebindingSpeculativeAttention(to cache: [KVCache], from previous: [KVCache]) -> Self? {
        guard cache.count == layers.count, previous.count == layers.count else { return nil }
        var rebound: [Layer] = []
        for index in layers.indices {
            guard let value = layers[index].rebindingSpeculativeAttention(cache[index],
                from: previous[index], tokenCount: tokenCount) else { return nil }
            rebound.append(value)
        }
        let result = Self(tokenCount: tokenCount, state: state, layers: rebound, stateArrayBytes: stateArrayBytes,
                          captureID: captureID)
        return result.canRestore(from: cache) ? result : nil
    }

    var retainedBytes: Int {
        let total = MLXPromptCheckpointPolicy.bytes(copiedLayers).addingReportingOverflow(stateArrayBytes)
        return total.overflow ? .max : total.partialValue
    }

    private var copiedLayers: [KVCache] { layers.flatMap(\.copies) }

    init(cache: [KVCache], tokenCount: Int, state: LMOutput.State?) throws {
        guard MLXAgentCacheReusePolicy.checkpointIsAligned(cache, to: tokenCount) else {
            throw MLXAgentCacheReusePolicy.Failure.unalignedCache
        }
        let capturedState: LMOutput.State?
        if let state {
            guard let snapshot = state.speculativeSnapshot() else { throw MLXAgentCacheReusePolicy.Failure.unalignedCache }
            capturedState = snapshot
        } else { capturedState = nil }
        guard let stateArrayBytes = MLXPromptCheckpointPolicy.stateBytes(capturedState) else {
            throw MLXAgentCacheReusePolicy.Failure.unalignedCache
        }
        self.tokenCount = tokenCount
        self.state = capturedState
        self.stateArrayBytes = stateArrayBytes
        captureID = UUID()
        layers = cache.map(Layer.init)
        eval(copiedLayers)
        if let arrays = try capturedState?.promptCacheRepresentation().arrays { eval(arrays) }
        guard canRestore(from: cache) else { throw MLXAgentCacheReusePolicy.Failure.unalignedCache }
    }

    /// Validate every layer before mutating any live attention offset. A
    /// replaced or shortened live prefix falls back cold, including cache
    /// replacement by quantization or speculative decoding.
    func canRestore(from live: [KVCache]) -> Bool {
        live.count == layers.count
            && zip(layers, live).allSatisfy { $0.canRestore($1, tokenCount: tokenCount) }
    }

    func restoredCache(from live: [KVCache]) throws -> [KVCache] {
        guard canRestore(from: live) else { throw MLXAgentCacheReusePolicy.Failure.unalignedCache }
        let restored = try zip(layers, live).map { try $0.restore($1, tokenCount: tokenCount) }
        eval(restored)
        guard MLXAgentCacheReusePolicy.checkpointIsAligned(restored, to: tokenCount) else {
            throw MLXAgentCacheReusePolicy.Failure.unalignedCache
        }
        return restored
    }

    /// A synchronous serialization view of the exact prompt boundary. The
    /// caller must retain exclusive ownership of the evaluated live cache
    /// until serialization ends; no decode may overlap this borrowed view.
    /// Unlike restoration, exporting never trims live attention or replaces
    /// its recurrent state. Serialize this with `state`, not the decoded tail.
    func exportedCache(from live: [KVCache]) throws -> [KVCache] {
        guard canRestore(from: live) else { throw MLXAgentCacheReusePolicy.Failure.unalignedCache }
        let exported = try zip(layers, live).map { try $0.export($1, tokenCount: tokenCount) }
        guard MLXAgentCacheReusePolicy.checkpointIsAligned(exported, to: tokenCount) else {
            throw MLXAgentCacheReusePolicy.Failure.unalignedCache
        }
        return exported
    }
}

final class QwenContinuationBox: @unchecked Sendable {
    let sessionID: UUID
    var cache: [KVCache]
    var promptTokens: [Int]
    var sourceSegments: [String] = []
    var visualPrompt: MLXVisualPrompt?
    var fingerprint: QwenStructuredContinuationPolicy.Fingerprint
    /// The Agent conversation this cache was made for; nil for ordinary
    /// chat, a subagent or a memory review. Read only to name a lost cache.
    var agentChatID: UUID?
    var modelState: LMOutput.State?
    var diskPrefixTokens = 0
    /// Exact common prefix of the submitted and no-generation-prompt renders.
    var stablePrefixTokens = 0
    /// See `MLXPromptCheckpointPolicy`. Owned by the model container's actor.
    var checkpoint: MLXPromptCheckpoint?
    /// Measurement only: what the last pass on this cache produced. Written by
    /// that pass's producer and read after it has joined.
    struct GeneratedTurn {
        /// Length of the prompt the tokens followed.
        let promptTokenCount: Int
        /// Delivered tokens, without a discarded end-of-turn token.
        var tokens: [Int] = []
        var reasoning: ReasoningBudgetTracker?
    }
    var generatedTurn: GeneratedTurn?
    /// Every token the cache holds, in the order it was fed, when that was
    /// proven at the end of the last pass; nil while a pass runs and after
    /// anything else has moved the cache. See `MLXTokenLogPolicy`.
    var tokenLog: [Int]?
    /// The exact prompt checkpoint at the end of the stable head (system
    /// text, tool definitions, the conversation before the task, the task).
    /// Taken once when a pass reads past that boundary and kept for the life of
    /// this cache, so a compaction that rewrites only what follows the task
    /// sends a cache that cannot rewind back here instead of to token 0. It may
    /// be the same capture as `checkpoint`; then it costs nothing extra.
    var headCheckpoint: MLXPromptCheckpoint?
    /// The prompt tokens `headCheckpoint` holds.
    var headTokens: [Int] = []
    /// What the head was made of when it was taken: system text and head
    /// messages (`role:digest`), and the controller's named system blocks.
    var headSegments: [String] = []
    var headSystemBlocks: [AgentStableHead.Block] = []
    /// Why this cache has no head checkpoint after one was wanted.
    var headLoss: String?

    var checkpointIsHead: Bool {
        guard let checkpoint, let headCheckpoint else { return false }
        return checkpoint.captureID == headCheckpoint.captureID
    }
    /// What retiring `checkpoint` frees: nothing while the head shares it.
    var checkpointReplacementCredit: Int { checkpointIsHead ? 0 : (checkpoint?.retainedBytes ?? 0) }
    /// What the head holds beyond `checkpoint`.
    var headExtraBytes: Int { checkpointIsHead ? 0 : (headCheckpoint?.retainedBytes ?? 0) }
    /// Copies memory recovery may release: the moving checkpoint and the head.
    var reclaimableCheckpointBytes: Int { (checkpoint?.retainedBytes ?? 0) + headExtraBytes }

    func adoptHead(_ head: MLXPromptCheckpoint, tokens: [Int], segments: [String], blocks: [AgentStableHead.Block]) {
        headCheckpoint = head
        headTokens = Array(tokens.prefix(head.tokenCount))
        headSegments = segments
        headSystemBlocks = blocks
        headLoss = nil
    }

    func dropHeadCheckpoint(_ reason: String) {
        guard headCheckpoint != nil else { return }
        headCheckpoint = nil
        headTokens = []
        headSegments = []
        headSystemBlocks = []
        headLoss = reason
    }

    /// Called only by the decoder's verified commit/replay, on its sole owner.
    func commitSpeculativeCache(_ caches: [KVCache], state: LMOutput.State?) {
        checkpoint = checkpoint?.rebindingSpeculativeAttention(to: caches, from: cache)
        if let head = headCheckpoint {
            if let rebound = head.rebindingSpeculativeAttention(to: caches, from: cache) { headCheckpoint = rebound }
            else { dropHeadCheckpoint(MLXContinuationLoss.headCacheReplaced) }
        }
        cache = caches
        modelState = state
    }

    func demoteToCheckpoint() -> Bool {
        tokenLog = nil
        guard let checkpoint, checkpoint.tokenCount <= promptTokens.count,
              let restored = try? checkpoint.restoredCache(from: cache) else { return false }
        cache = restored
        modelState = checkpoint.state
        promptTokens = Array(promptTokens.prefix(checkpoint.tokenCount))
        return true
    }
    /// Called only after cooperative cancellation has joined. Attention
    /// retains an exact evaluated prefix; recurrent/rotating state still
    /// requires its independently validated prompt checkpoint.
    func retainSoftInterruptedPrefix() -> Bool {
        if demoteToCheckpoint() { return true }
        guard canRewind, let evaluated = cache.map(\.offset).min() else { return false }
        let keep = min(promptTokens.count, evaluated)
        guard keep > 0, (try? MLXAgentCacheReusePolicy.alignAttention(cache, to: keep)) != nil else { return false }
        promptTokens = Array(promptTokens.prefix(keep))
        diskPrefixTokens = min(diskPrefixTokens, keep)
        return true
    }
    /// Only proven append-only attention can authorize ordinary rewind.
    /// Rotating and unknown cache implementations use exact snapshots instead.
    var canRewind: Bool { modelState == nil && cache.allSatisfy(MLXPromptCheckpointPolicy.canBorrowAttention) }

    func isTextPrefix(_ tokenCount: Int) -> Bool {
        (visualPrompt?.blocks.first?.tokens.lowerBound ?? Int.max) >= tokenCount
    }

    init(
        sessionID: UUID,
        cache: [KVCache],
        promptTokens: [Int],
        fingerprint: QwenStructuredContinuationPolicy.Fingerprint
    ) {
        self.sessionID = sessionID
        self.cache = cache
        self.promptTokens = promptTokens
        self.fingerprint = fingerprint
    }
}

/// One pass's snapshot admission across its prefill boundaries. The latch
/// allows a single capture per pass, shared by the intermediate boundaries and
/// the final prefill site. Runs inside the model container with the live box.
enum AgentMemoryReviewScope {
    @TaskLocal static var preservesCheckpoint = false
}

private enum AgentDiskPromptCacheScope {
    @TaskLocal static var isAuxiliary = false
}

final class AgentPassDiagnosticActivity: @unchecked Sendable {
    private let lock = NSLock()
    private var active = true
    var isActive: Bool { lock.withLock { active } }
    func close() { lock.withLock { active = false } }
}

final class AgentPromptCachePassDiagnostics: @unchecked Sendable {
    enum Category: Sendable { case routine, memory }
    enum MemoryStatus: Sendable { case waiting, resumed }
    static let capacity = 128
    /// All passes in a run share this lane; delivery remains ordered even when
    /// a previous pass's main-actor sink is still busy at the next dispatch.
    final class Lane: @unchecked Sendable {
        private struct Entry {
            let line: String
            let sink: (@Sendable (String) async -> Void)?
            var category: Category = .routine
            var memoryStatus: MemoryStatus? = nil
            var memoryStatusSink: (@Sendable (MemoryStatus) async -> Void)? = nil
        }
        private let lock = NSLock()
        private var entries: [Entry] = []
        private var dropped = 0
        private var task: Task<Void, Never>?
        private var accepting = true
        private var cancelled = false
        private var batchSink: (@Sendable ([String]) async -> Void)?

        func installBatchSink(_ sink: @escaping @Sendable ([String]) async -> Void) {
            lock.withLock {
                guard accepting else { return }
                batchSink = sink
                if !entries.isEmpty { startLocked() }
            }
        }

        var acceptsDelivery: Bool { lock.withLock { !cancelled } }
        func cancelAndDrop() {
            lock.withLock {
                accepting = false; cancelled = true
                entries.removeAll(); dropped = 0
                batchSink = nil
                task?.cancel()
            }
        }
        func finishAndFlush() async {
            lock.withLock { accepting = false }
            await flush()
            lock.withLock { cancelled = true; batchSink = nil }
        }

        func record(_ line: String, sink: (@Sendable (String) async -> Void)?, category: Category = .routine,
                    memoryStatus: MemoryStatus? = nil, memoryStatusSink: (@Sendable (MemoryStatus) async -> Void)? = nil) {
            lock.withLock {
                guard accepting else { return }
                if entries.count == AgentPromptCachePassDiagnostics.capacity {
                    if let index = entries.firstIndex(where: { $0.category != .memory }) {
                        entries.remove(at: index)
                    } else if category != .memory { dropped += 1; return }
                    else { entries.removeFirst() }
                    dropped += 1
                }
                entries.append(.init(line: line, sink: sink, category: category, memoryStatus: memoryStatus, memoryStatusSink: memoryStatusSink))
                if sink != nil || memoryStatusSink != nil || batchSink != nil { startLocked() }
            }
        }
        private func startLocked() {
            guard task == nil else { return }
            task = Task.detached(priority: .utility) { [self] in
                while let batch = next() {
                    for entry in batch {
                        guard acceptsDelivery else { break }
                        await entry.sink?(entry.line)
                        guard acceptsDelivery else { break }
                        if let status = entry.memoryStatus { await entry.memoryStatusSink?(status) }
                    }
                    let deliver = lock.withLock { cancelled ? nil : batchSink }
                    await deliver?(batch.map(\.line))
                }
            }
        }
        private func next() -> [Entry]? {
            lock.withLock {
                if entries.isEmpty, dropped == 0 { task = nil; return nil }
                return takeLocked()
            }
        }
        private func takeLocked() -> [Entry] {
            var batch = entries
            if dropped > 0 {
                batch.append(.init(line: "Diagnostics dropped \(dropped) lines (bounded queue).", sink: entries.last?.sink))
            }
            entries.removeAll(keepingCapacity: true); dropped = 0
            return batch
        }
        func take() -> [String] { lock.withLock { takeLocked().map(\.line) } }
        func flush() async { let owner = lock.withLock { task }; await owner?.value }
    }
    private let lock = NSLock()
    private var memoryDecisionSink: (@Sendable (NativeMLXMemoryPlanner.DecisionReceipt) -> Void)?
    private let lane: Lane
    private let sink: (@Sendable (String) async -> Void)?
    private let memoryStatusSink: (@Sendable (MemoryStatus) async -> Void)?
    init(memoryStatusSink: (@Sendable (MemoryStatus) async -> Void)? = nil,
         sink: (@Sendable (String) async -> Void)? = nil, lane: Lane? = nil) {
        self.memoryStatusSink = memoryStatusSink; self.sink = sink; self.lane = lane ?? Lane()
    }
    func installMemoryDecisionSink(_ sink: @escaping @Sendable (NativeMLXMemoryPlanner.DecisionReceipt) -> Void) {
        lock.withLock { memoryDecisionSink = sink }
    }
    func recordMemoryDecision(_ receipt: NativeMLXMemoryPlanner.DecisionReceipt) {
        let callback = lock.withLock { memoryDecisionSink }
        callback?(receipt)
        if let data = try? JSONEncoder().encode(receipt), let json = String(data: data, encoding: .utf8) { recordMemory("Memory decision " + json) }
    }
    /// A diagnostics observer may join delivery; generation never does.
    func flush() async { await lane.flush() }
    func record(_ line: String) { lane.record(line, sink: sink) }
    func recordMemory(_ line: String) { lane.record(line, sink: sink, category: .memory) }
    func recordMemoryStatus(_ status: MemoryStatus, line: String) {
        lane.record(line, sink: sink, category: .memory, memoryStatus: status, memoryStatusSink: memoryStatusSink)
    }
    func take() -> [String] { lane.take() }
}

struct SubagentContinuationPreservation: Sendable {
    let backend: String
    let restored: Bool
    let promptTokens: Int
}

/// One native Agent producer owns this object. Only the completion relay reads
/// its locked result; cache mutation stays on the producer at evaluated model
/// boundaries. Recovery never starts another Agent pass or repeats a tool.
enum AgentMemoryFailure {
    static func isMetalOutOfMemory(_ error: any Error) -> Bool {
        if case ExternalMLXEngine.SessionError.engine(let code, _) = error, code == "metal_out_of_memory" { return true }
        let detail = error.localizedDescription.lowercased().replacingOccurrences(of: "_", with: "")
        return detail.contains("kiogpucommandbuffercallbackerroroutofmemory")
            || detail.contains("mtlcommandbuffererroroutofmemory")
            || (detail.contains("metal") && (detail.contains("out of memory") || detail.contains("outofmemory")))
    }

    static func isRecoverable(_ error: any Error) -> Bool {
        if case ChatContentLimitError.contextMemoryShortage = error { return true }
        return isMetalOutOfMemory(error)
    }

    static func backoff(attempt: Int) -> Duration {
        .milliseconds(min(5000, 250 << min(max(0, attempt - 1), 5)))
    }
}

struct AgentMemoryRetryPause: LocalizedError, Sendable {
    let snapshot: NativeMLXMemoryPlanner.Snapshot
    let demand: NativeMLXMemoryPlanner.Demand
    var shortage: AgentRuntime.ContextMemoryShortage {
        .init(neededBytes: demand.metalPeakAdditionalBytes(runtimeReserveBytes: snapshot.runtimeReserveBytes),
            availableBytes: snapshot.allocatorHeadroomBytes ?? 0, allocationFailureDetail: localizedDescription)
    }
    var errorDescription: String? {
        func size<T: BinaryInteger>(_ bytes: T?) -> String {
            bytes.map { ByteCountFormatter.string(fromByteCount: Int64(clamping: $0), countStyle: .memory) } ?? "unknown"
        }
        let needed = demand.metalPeakAdditionalBytes(runtimeReserveBytes: snapshot.runtimeReserveBytes)
        return "The model could not get enough memory: the next step failed 3 consecutive times without progress. "
            + "It needs about \(size(needed)) of GPU memory and \(size(snapshot.allocatorHeadroomBytes)) is free "
            + "(system memory free: \(size(snapshot.hostHeadroomBytes)); pressure: \(snapshot.pressure.rawValue)). "
            + "Close other apps, or choose a smaller or lower-bit model (for example 4-bit) or a smaller context, then press Resume. "
            + "The task is paused with tools and progress saved.\n\nDetails: Metal demand including execution reserve \(needed) bytes; "
            + "Metal headroom \(snapshot.allocatorHeadroomBytes.map(String.init) ?? "unavailable") bytes; "
            + "host demand \(demand.peakAdditionalBytes) bytes; host headroom \(snapshot.hostHeadroomBytes.map(String.init) ?? "unavailable") bytes."
    }
}

/// Frozen numeric demands for the pending inference. Polling cannot render,
/// tokenize, prepare a model, or mutate its cache.
struct AgentMemoryRetryAdmission: Sendable {
    let candidates: [(tokens: Int, demand: NativeMLXMemoryPlanner.Demand)]
    func choice(_ snapshot: NativeMLXMemoryPlanner.Snapshot) -> (demand: NativeMLXMemoryPlanner.Demand, fits: Bool) {
        for candidate in candidates {
            if NativeMLXMemoryPlanner.plan(snapshot: snapshot, demand: candidate.demand, alreadyReclaimed: true) == .proceed {
                return (candidate.demand, true)
            }
        }
        return (candidates.last!.demand, false)
    }
    func wait(failures: Int, snapshot: @Sendable () async throws -> NativeMLXMemoryPlanner.Snapshot,
              validate: @Sendable () async throws -> Void) async throws {
        var polls = 0
        while true {
            try Task.checkCancellation(); try await validate()
            let measured = try await snapshot()
            try Task.checkCancellation(); try await validate()
            let pending = choice(measured)
            if failures >= 3 { throw AgentMemoryRetryPause(snapshot: measured, demand: pending.demand) }
            if pending.fits { return }
            polls += 1
            try await Task.sleep(for: AgentMemoryFailure.backoff(attempt: polls))
        }
    }
}

enum MLXAgentMemoryRecoveryError: Error {
    /// Optional review work cannot replace a foreground checkpoint's leaves.
    case preservesForegroundPrecision
}

final class MLXAgentMemoryRecovery: @unchecked Sendable {
#if DEBUG
    @TaskLocal static var snapshotForTesting: NativeMLXMemoryPlanner.Snapshot?
    @TaskLocal static var snapshotProviderForTesting: (@Sendable (NativeMLXMemoryPlanner.Snapshot) throws -> NativeMLXMemoryPlanner.Snapshot)?
    @TaskLocal static var sleepForTesting: (@Sendable (Duration) async throws -> Void)?
    @TaskLocal static var eventForTesting: (@Sendable (String, Int) -> Void)?
    @TaskLocal static var peakObserverForTesting: (@Sendable (Int) -> Void)?
#endif
    private let lock = NSLock()
    private var recordedFailure: (any Error)?
    private var realizedBits: Int?
    let requestedBits: Int?
    let groupSize: Int
    let quantizedStart: Int
    let supportsQuantization: Bool
    let managesQuantization: Bool
    var controlsQuantization: Bool { managesQuantization && (supportsQuantization || requestedBits == nil) }
    let fallbackBytesPerToken: UInt64
    let fallbackFixedBytes: UInt64
    let attentionHeads: UInt64
    let sparseAttention: NativeMLXMemoryPlanner.SparseAttention?
    let reserveBytes: UInt64
    let preservesCheckpoint: Bool
    let diagnostics: AgentPromptCachePassDiagnostics?
    private let wallClock = AgentPassTimingScope.current?.clock
    var preserveCheckpoint: ((MLXPromptCheckpoint, [KVCache]) -> Bool)?
    /// A checkpoint the disk refused in this pass. A reserve-only shortfall
    /// replans every 32 tokens; retrying the same refused export each time
    /// re-read the committed snapshot and grew the heap by gigabytes.
    private var unpreservedCheckpointTokens: Int?
    var decisionObserver: ((NativeMLXMemoryPlanner.DecisionReceipt) -> Void)?
    private var calibration = NativeMLXMemoryPlanner.WorkspaceCalibration()
    private var measuredOperations = 0
    private var operation: (stage: NativeMLXMemoryPlanner.WorkspaceCalibration.Stage, tokens: Int,
        keys: Int, baseline: UInt64, demand: NativeMLXMemoryPlanner.Demand)?

    private func resetPeakMemory() {
#if DEBUG
        Self.peakObserverForTesting?(Memory.peakMemory)
        HostMemory.benchMeasurements?.recordPeak(Memory.peakMemory)
#endif
        Memory.peakMemory = 0
    }

    init(parameters: GenerateParameters, supportsQuantization: Bool,
         fallbackBytesPerToken: UInt64, fallbackFixedBytes: UInt64,
         attentionHeads: UInt64, sparseAttention: NativeMLXMemoryPlanner.SparseAttention? = nil,
         reserveBytes: UInt64,
         diagnostics: AgentPromptCachePassDiagnostics?, preservesCheckpoint: Bool = false,
         initialEffectiveBits: Int? = nil, managesQuantization: Bool = true) {
        let affine = resolveAffineScheme(parameters.kvScheme)
        requestedBits = affine?.bits ?? parameters.kvBits
        groupSize = affine?.groupSize ?? parameters.kvGroupSize
        quantizedStart = parameters.quantizedKVStart
        self.supportsQuantization = supportsQuantization
        self.fallbackBytesPerToken = fallbackBytesPerToken
        self.fallbackFixedBytes = fallbackFixedBytes
        self.attentionHeads = attentionHeads; self.reserveBytes = reserveBytes
        self.sparseAttention = sparseAttention
        self.diagnostics = diagnostics
        self.preservesCheckpoint = preservesCheckpoint
        realizedBits = initialEffectiveBits
        self.managesQuantization = managesQuantization
    }

    var effectiveBits: Int? { lock.withLock { realizedBits } }
    var failure: (any Error)? { lock.withLock { recordedFailure } }
    func fail(_ error: any Error) { lock.withLock { if recordedFailure == nil { recordedFailure = error } } }
    func needsPrecisionBoundary(_ cache: [KVCache]) -> Bool {
        guard managesQuantization, let requestedBits else { return false }
        return Self.leaves(cache).contains {
            (type(of: $0) == KVCacheSimple.self || $0 is QuantizedKVCache)
                && ($0 as? QuantizedKVCache)?.bits != requestedBits && $0.offset >= quantizedStart
        }
    }

    var hasPendingMeasurement: Bool { operation != nil }
    var maximumTailTokens: Int { effectiveBits == nil ? Int.max : 32 }

    private static func leaves(_ cache: [KVCache]) -> [KVCache] {
        cache.flatMap { layer in
            if let list = layer as? CacheList { return leaves(MLXPromptCheckpointPolicy.children(of: list)) }
            return [layer]
        }
    }

    private func snapshot() throws -> NativeMLXMemoryPlanner.Snapshot {
        try Self.measuredSnapshot(reserveBytes: reserveBytes)
    }
    static func measuredSnapshot(reserveBytes: UInt64) throws -> NativeMLXMemoryPlanner.Snapshot {
#if DEBUG
        if let snapshot = Self.snapshotForTesting { return snapshot }
#endif
        let measured = NativeMLXRuntimeTelemetry.snapshot(reserveBytes: reserveBytes)
#if DEBUG
        return try Self.snapshotProviderForTesting?(measured) ?? measured
#else
        return measured
#endif
    }

    private func demand(cache: [KVCache], tokens: Int, checkpointBytes: Int,
                        stage: NativeMLXMemoryPlanner.WorkspaceCalibration.Stage = .prefill,
                        speculative: Bool = false) -> NativeMLXMemoryPlanner.Demand {
        let layers = Self.leaves(cache)
        var allocations: [NativeMLXMemoryPlanner.CacheAllocation] = []
        var rotatingGrowth = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 0, workspaceBytes: 0)
        var keyTokens = 0
        var hasQuantized = false
        var floatingAttentionWorkspace: UInt64 = 0
        let hasResidentState = layers.contains { !$0.state.isEmpty }
        var hasEmptyAttention = false
        for layer in layers {
            keyTokens = max(keyTokens, layer.offset)
            guard type(of: layer) == KVCacheSimple.self || layer is QuantizedKVCache
                || layer is RotatingKVCache else { continue }
            hasQuantized = hasQuantized || layer is QuantizedKVCache
            let arrays = (layer as? BaseKVCache)?.innerState() ?? layer.state
            guard let first = arrays.first, first.ndim >= 3, first.dim(2) > 0 else {
                hasEmptyAttention = true
                floatingAttentionWorkspace = max(floatingAttentionWorkspace,
                    NativeMLXMemoryPlanner.floatingAttentionWorkspaceBytes(heads: attentionHeads,
                        keyTokens: layer.offset + tokens, queryTokens: tokens,
                        headDimension: nil, valueHeadDimension: nil, kvHeads: nil))
                continue
            }
            if !(layer is QuantizedKVCache) {
                let value = arrays.count > 1 ? arrays[1] : nil
                // Qwen4's indexer runs at any geometry. Its selection is read
                // by index when one query gathers it or the model's sparse
                // prefill kernel runs for this layer; otherwise it is the mask
                // of dense attention over every key.
                let readsSelection = type(of: layer) == KVCacheSimple.self && first.ndim == 4 && first.dim(0) == 1
                    && (tokens == 1 || qwen4ExpRunsSparsePrefill(heads: Int(clamping: attentionHeads),
                        kvHeads: first.dim(1), dimensions: first.dim(3), dtype: first.dtype))
                let sparse = readsSelection ? sparseAttention : nil
                let keys = layer.offset + tokens
                floatingAttentionWorkspace = max(floatingAttentionWorkspace, Self.add(
                    NativeMLXMemoryPlanner.floatingAttentionWorkspaceBytes(heads: attentionHeads,
                        keyTokens: sparse?.attendedKeyTokens(keys) ?? keys, queryTokens: tokens,
                        headDimension: first.ndim == 4 ? first.dim(3) : nil,
                        valueHeadDimension: value?.ndim == 4 ? value?.dim(3) : nil,
                        kvHeads: first.ndim == 4 ? UInt64(first.dim(1)) : nil,
                        scalarBytes: UInt64(max(first.dtype.size, value?.dtype.size ?? first.dtype.size))),
                    sparseAttention?.indexerWorkspaceBytes(keyTokens: keys, queryTokens: tokens) ?? 0))
            }
            let capacity = first.dim(2)
            let bytes = arrays.reduce(UInt64(0)) { $0 + UInt64(max(0, $1.nbytes)) }
            let allocation = NativeMLXMemoryPlanner.CacheAllocation(bytesPerToken: max(1, bytes / UInt64(capacity)),
                currentTokens: min(layer.offset, layer.maxSize ?? Int.max), capacityTokens: capacity,
                allocationStepTokens: (layer as? KVCacheSimple)?.step ?? 256)
            if layer is RotatingKVCache, let maximum = layer.maxSize {
                let untilFull = max(0, maximum - min(layer.offset, maximum))
                let next = allocation.growth(additionalTokens: min(tokens, untilFull))
                rotatingGrowth.additionalCacheBytes = Self.add(rotatingGrowth.additionalCacheBytes, next.additionalCacheBytes)
                // A saturated rotating forward still builds its ordered view.
                rotatingGrowth.transitionBytes = max(rotatingGrowth.transitionBytes,
                    Self.add(next.transitionBytes, bytes))
            } else { allocations.append(allocation) }
        }
        var result = NativeMLXMemoryPlanner.cacheGrowth(allocations, additionalTokens: tokens)
        result.additionalCacheBytes = Self.add(result.additionalCacheBytes, rotatingGrowth.additionalCacheBytes)
        result.transitionBytes = max(result.transitionBytes, rotatingGrowth.transitionBytes)
        // Before the first forward, geometry has no resident tensors to read.
        // This is a true cold allocation, never credit for an admitted 32K.
        if !hasResidentState || hasEmptyAttention {
            let rounded = UInt64((max(1, tokens) + 255) / 256 * 256)
            let growth = fallbackBytesPerToken.multipliedReportingOverflow(by: rounded)
            // A partially initialized topology has no head geometry for its
            // empty attention leaves. Charge the model rate once as a
            // conservative allowance, in addition to known allocated growth.
            result.additionalCacheBytes = Self.add(result.additionalCacheBytes,
                growth.overflow ? .max : growth.partialValue)
            if !hasResidentState {
                result.additionalCacheBytes = Self.add(result.additionalCacheBytes, fallbackFixedBytes)
            }
        }
        // Transformer projections/logits need bounded scratch even when an
        // existing cache has spare capacity. Both quantized attention and
        // unsupported floating SDPA geometry materialize score matrices.
        // Layers execute sequentially, so charge the largest layer workspace.
        let attentionWorkspace = max(floatingAttentionWorkspace, hasQuantized
            ? NativeMLXMemoryPlanner.quantizedAttentionWorkspaceBytes(heads: attentionHeads,
                keyTokens: keyTokens + tokens, queryTokens: tokens) : 0)
        // Append-only attention rolls back by trimming its offset and keeps no
        // copy. Other checkpoint copies share storage until target append or
        // replay causes copy-on-write, including recurrent state and capacity.
        let copiedLayers = Self.leaves(cache.filter { !$0.rollsBackSpeculationByTrim })
        let snapshotBytes = speculative ? copiedLayers.reduce(UInt64(0)) { total, layer in
            let storage = (layer as? BaseKVCache)?.innerState() ?? []
            let arrays = storage.isEmpty ? layer.state : storage
            return arrays.reduce(total) { Self.add($0, UInt64(max(0, $1.nbytes))) }
        } : 0
        result.workspaceBytes = Self.add(Self.add(64 * 1_024 * 1_024,
            UInt64(max(1, tokens)) * 512 * 1_024), attentionWorkspace)
        result.workspaceBytes = calibration.workspaceBytes(bootstrapBytes: result.workspaceBytes,
            stage: speculative ? .speculativeDecode : stage, effectiveKVBits: effectiveBits,
            groupSize: groupSize, queryTokens: tokens, separatelyBudgetedTransientBytes: snapshotBytes)
        // The allocator reserve covers non-attention runtime scratch once.
        // Explicit score matrices remain outside it, as do cache replacements.
        result.workspaceCoveredByRuntimeReserveBytes = result.workspaceBytes - attentionWorkspace
        result.reclaimableOwnedBytes = UInt64(max(0, checkpointBytes))
        result.additionalCacheBytes = Self.add(result.additionalCacheBytes, snapshotBytes)
        return result
    }

    func coldRetryDemand(tokens: Int) -> NativeMLXMemoryPlanner.Demand {
        demand(cache: [KVCacheSimple()], tokens: tokens, checkpointBytes: 0)
    }

#if DEBUG
    func admissionDemandForTesting(cache: [KVCache], tokens: Int) -> NativeMLXMemoryPlanner.Demand {
        demand(cache: cache, tokens: tokens, checkpointBytes: 0)
    }
#endif

    private static func add(_ a: UInt64, _ b: UInt64) -> UInt64 {
        let value = a.addingReportingOverflow(b); return value.overflow ? .max : value.partialValue
    }

    /// A layer-at-a-time conversion is admitted for its largest additional
    /// packed result. The old FP16 allocation is already charged in usage.
    @discardableResult
    func quantize(cache: inout [KVCache], live: QwenContinuationBox, automatic: Bool) throws -> Bool {
        guard managesQuantization, supportsQuantization, !preservesCheckpoint else { return false }
        let metadata = conversionMetadata(cache)
        guard !metadata.identities.isEmpty else {
            if let bits = Self.leaves(cache).compactMap({ ($0 as? QuantizedKVCache)?.bits }).first {
                lock.withLock { realizedBits = bits }
            }
            return false
        }
        let required = conversionDemand(cache, automatic: automatic, transitionBytes: metadata.transition)
        let observation = try snapshot()
        let admission = NativeMLXMemoryPlanner.plan(snapshot: observation, demand: required, alreadyReclaimed: true)
        recordDecision(stage: "conversion", cache: cache, tokens: 1, observation: observation,
            required: required, decision: admission)
        guard admission == .proceed else { return false }
        let baseline = UInt64(max(0, Memory.activeMemory))
        let positions = max(1, Self.leaves(cache).map(\.offset).max() ?? 1)
        resetPeakMemory()
        let result = quantizeKVCacheForMemoryRecovery(cache: &cache,
            bits: automatic ? 8 : (requestedBits ?? 8), groupSize: groupSize,
            minimumOffset: quantizedStart)
        if let sample = calibration.record(stage: .conversion, effectiveKVBits: automatic ? 8 : requestedBits,
            groupSize: groupSize, queryTokens: 1, keyTokens: positions, baselineActiveBytes: baseline,
            peakActiveBytes: UInt64(max(0, Memory.peakMemory)), endingActiveBytes: UInt64(max(0, Memory.activeMemory)),
            cacheGrowthBytes: 0, transitionBytes: metadata.transition),
            let data = try? JSONEncoder().encode(sample), let json = String(data: data, encoding: .utf8) {
            diagnostics?.recordMemory("Memory conversion sample " + json)
        }
        guard result.convertedLayerCount > 0 else { return false }
        live.checkpoint = live.checkpoint?.rebindingQuantizedAttention(to: cache, converted: metadata.identities)
        if let head = live.headCheckpoint {
            if let rebound = head.rebindingQuantizedAttention(to: cache, converted: metadata.identities) {
                live.headCheckpoint = rebound
            } else {
                live.dropHeadCheckpoint(MLXContinuationLoss.headCacheReplaced)
            }
        }
        lock.withLock { realizedBits = automatic ? 8 : (requestedBits ?? 8) }
        Memory.clearCache()
        diagnostics?.recordMemory(automatic ? "Memory recovery: using 8-bit KV cache; continuing the same pass."
            : "Requested KV cache compression applied before the next prompt piece.")
        return true
    }

    private func conversionDemand(_ cache: [KVCache], automatic: Bool,
                                  transitionBytes: UInt64) -> NativeMLXMemoryPlanner.Demand {
        // The old FP16 source is already charged in active usage. A layer may
        // additionally materialize float32 input plus the packed replacement.
        let workspace = Self.leaves(cache).filter { type(of: $0) == KVCacheSimple.self }
            .map { layer in layer.state.reduce(UInt64(0)) { Self.add($0, UInt64($1.size) * UInt64(max(4, $1.dtype.size))) } }
            .max() ?? 0
        let calibrated = calibration.workspaceBytes(bootstrapBytes: workspace,
            stage: .conversion, effectiveKVBits: automatic ? 8 : requestedBits,
            groupSize: groupSize, queryTokens: 1)
        var required = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 0,
            workspaceBytes: calibrated, transitionBytes: transitionBytes)
        // Conversion runs between model operations and may use their reserved
        // workspace. The simultaneous packed replacement is still additional.
        required.workspaceCoveredByRuntimeReserveBytes = calibrated
        return required
    }

    /// This scope returns identifiers and byte counts only. Returning cache
    /// objects or MLXArrays would retain all old FP16 storage during conversion.
    private func conversionMetadata(_ cache: [KVCache]) -> (identities: Set<ObjectIdentifier>, transition: UInt64) {
        let candidates = Self.leaves(cache).compactMap { layer -> KVCacheSimple? in
            guard type(of: layer) == KVCacheSimple.self, layer.offset >= quantizedStart,
                  !layer.state.isEmpty else { return nil }
            return layer as? KVCacheSimple
        }
        let peak = candidates.map { layer in
            layer.state.reduce(UInt64(0)) { total, array in
                Self.add(total, NativeMLXMemoryPlanner.quantizedStorageBytes(elementCount: UInt64(array.size),
                    bits: requestedBits ?? 8, groupSize: 32,
                    metadataScalarBytes: UInt64(array.dtype.size)) ?? .max)
            }
        }.max() ?? 0
        return (Set(candidates.map { ObjectIdentifier($0) }), peak)
    }

    func completePiece(cache: inout [KVCache], live: QwenContinuationBox) throws {
        if let operation {
            self.operation = nil
            if let sample = calibration.record(stage: operation.stage, effectiveKVBits: effectiveBits,
                groupSize: groupSize, queryTokens: operation.tokens, keyTokens: operation.keys,
                baselineActiveBytes: operation.baseline, peakActiveBytes: UInt64(max(0, Memory.peakMemory)),
                endingActiveBytes: UInt64(max(0, Memory.activeMemory)),
                cacheGrowthBytes: operation.demand.additionalCacheBytes, transitionBytes: operation.demand.transitionBytes) {
                measuredOperations += 1
                if measuredOperations == 1 || measuredOperations % 256 == 0
                    || sample.workspaceResidualBytes > operation.demand.workspaceBytes {
                    let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
                    if let data = try? encoder.encode(sample), let json = String(data: data, encoding: .utf8) {
                        diagnostics?.recordMemory("Memory kernel sample " + json)
                    }
                }
            }
        }
        if requestedBits != nil || effectiveBits != nil {
            _ = try quantize(cache: &cache, live: live, automatic: requestedBits == nil)
        }
    }

    /// The estimated overhead of one extra forward, expressed in cold-read
    /// tokens. The estimate leaves a margin when comparing smaller prefill
    /// pieces with reading the full context again.
    static let forwardOverheadTokens = 128

    /// Media preparation/custom cache schemes remain on their own SDK path.
    /// They must still admit the whole cold cache before an opaque prepare
    /// call; the native adaptive path alone may shrink pieces and replace KV.
    ///
    /// Returns the prefill window the prepare call is to use: `window`
    /// whenever the admission that always applied passes, with the same
    /// demand as before. That demand charges the attention scratch of a
    /// 512-token piece against every key the cache already holds, so a pass
    /// that continues a long cached prefix was refused where a cold read of
    /// the same prompt, measured against an empty cache, was admitted. A model
    /// that forwards the remainder in pieces of the window it is given
    /// (`piecesFollowWindow`) is therefore offered smaller pieces before the
    /// refusal stands, each charged by the same planner: for its own size,
    /// against every key the last piece will attend. Once the cache is
    /// compressed they start at 32 tokens, the longest tail text prefill
    /// leaves to the same unmanaged prepare call. They stop where the pass
    /// could be slower than a cold read of the whole prompt
    /// (`forwardOverheadTokens`): from there the refusal, as before, is the
    /// cheaper way.
    @discardableResult
    func prepareOpaquePrompt(cache: [KVCache], promptTokens: Int, window: Int = 512,
                             piecesFollowWindow: Bool = false) throws -> Int {
        try Task.checkCancellation()
        let growth = demand(cache: cache, tokens: promptTokens, checkpointBytes: 0)
        let heldTokens = Self.leaves(cache).map(\.offset).max() ?? 0
        func requirement(pieceTokens: Int, attendsWholeRemainder: Bool = false) -> NativeMLXMemoryPlanner.Demand {
            var required = growth
            var boundedWorkspace = demand(cache: cache, tokens: pieceTokens, checkpointBytes: 0)
            if attendsWholeRemainder {
                // `demand` measures a piece against the keys held plus itself. The last
                // piece attends the keys held plus the whole remainder; scratch is linear in keys.
                let attention = boundedWorkspace.workspaceBytes - boundedWorkspace.workspaceCoveredByRuntimeReserveBytes
                let scaled = attention.multipliedReportingOverflow(by: UInt64(heldTokens + promptTokens))
                let atLastPiece = scaled.overflow ? UInt64.max
                    : scaled.partialValue / UInt64(max(1, heldTokens + pieceTokens)) + 1
                boundedWorkspace.workspaceBytes = Self.add(
                    boundedWorkspace.workspaceCoveredByRuntimeReserveBytes, atLastPiece)
            }
            required.workspaceBytes = max(ModelLoadMemory.gib, boundedWorkspace.workspaceBytes)
            required.workspaceCoveredByRuntimeReserveBytes = Self.add(
                boundedWorkspace.workspaceCoveredByRuntimeReserveBytes,
                required.workspaceBytes - boundedWorkspace.workspaceBytes)
            return required
        }
        let charged = min(512, promptTokens)
        let required = requirement(pieceTokens: charged)
        var observation = try snapshot()
        var decision = NativeMLXMemoryPlanner.plan(snapshot: observation, demand: required)
        if case .reclaim = decision {
            Memory.clearCache()
            observation = try snapshot()
            decision = NativeMLXMemoryPlanner.plan(snapshot: observation, demand: required, alreadyReclaimed: true)
        }
        if decision == .proceed { return window }
        recordDecision(stage: "admission", cache: cache, tokens: charged, observation: observation,
            required: required, decision: decision)
        if piecesFollowWindow {
            // What the refusal costs is a cold read of the whole prompt in full windows.
            // The tokens the pieces read are part of that read's work; what they add is
            // forwards, each weighed against the tokens the cache keeps.
            let coldForwards = (heldTokens + promptTokens + max(1, window) - 1) / max(1, window)
            for piece in NativeMLXMemoryPlanner.chunkCandidates(maximumTokens: min(window, maximumTailTokens))
            where min(piece, promptTokens) < charged {
                let forwards = (promptTokens + piece - 1) / piece
                guard max(0, forwards - coldForwards) <= heldTokens / Self.forwardOverheadTokens else { break }
                // Not weighed: one more cut at the end of each picture that ends before the
                // new checkpoint (`MLXVisualPrompt.prefillCheckpoint`).
                let reduced = requirement(pieceTokens: min(piece, promptTokens), attendsWholeRemainder: true)
                guard NativeMLXMemoryPlanner.plan(snapshot: observation, demand: reduced, alreadyReclaimed: true) == .proceed
                else { continue }
                recordDecision(stage: "admission", cache: cache, tokens: min(piece, promptTokens),
                    observation: observation, required: reduced, decision: .proceed)
                // The remainder may hold no picture at all (one already cached is not read
                // again), so the line names tokens and pieces, not what they show.
                diagnostics?.recordMemory("Memory admission: one \(charged)-token piece against \(heldTokens) cached tokens was refused; "
                    + "the \(promptTokens) prompt tokens still to read go in \(piece)-token pieces (\(forwards) forwards) "
                    + "and the \(heldTokens) cached tokens are kept.")
                return piece
            }
        }
        throw Self.shortage(tokens: promptTokens, decision: decision, required: required)
    }

    func prepare(cache: inout [KVCache], live: QwenContinuationBox, maximumTokens: Int,
                 stage: NativeMLXMemoryPlanner.WorkspaceCalibration.Stage = .prefill,
                 speculative: Bool = false) throws -> Int {
        try Task.checkCancellation()
        if preservesCheckpoint, let expected = requestedBits ?? effectiveBits {
            let attention = Self.leaves(cache).filter {
                type(of: $0) == KVCacheSimple.self || $0 is QuantizedKVCache
            }
            guard !attention.isEmpty, attention.allSatisfy({ ($0 as? QuantizedKVCache)?.bits == expected }) else {
                throw MLXAgentMemoryRecoveryError.preservesForegroundPrecision
            }
        }
        var recovered = NativeMLXMemoryPlanner.RecoveryState()
        while true {
            let maximum = min(maximumTokens, effectiveBits == nil ? maximumTokens : 32)
            let observation = try snapshot()
            let plan = NativeMLXMemoryPlanner.selectChunk(maximumTokens: maximum, snapshot: observation,
                alreadyReclaimed: recovered.reclaimed) { count in
                    demand(cache: cache, tokens: count, checkpointBytes: live.reclaimableCheckpointBytes, stage: stage, speculative: speculative)
                }
            if plan.decision != .proceed {
                recordDecision(stage: "admission", cache: cache, tokens: plan.tokens, observation: observation,
                    required: plan.demand, decision: plan.decision)
            }
            switch plan.decision {
            case .proceed:
                // Smaller prompt pieces are useful, but sustained pressure
                // should compress while there is still room for conversion,
                // rather than waiting until its temporary result cannot fit.
                let conversion = conversionMetadata(cache)
                let conversionRequired = conversionDemand(cache, automatic: true, transitionBytes: conversion.transition)
                let boundaryGrowthMargin = Self.add(plan.demand.peakAdditionalBytes, plan.demand.peakAdditionalBytes)
                let hostConversionMargin = Self.add(conversionRequired.peakAdditionalBytes, boundaryGrowthMargin)
                let metalConversionMargin = Self.add(conversionRequired.metalPeakAdditionalBytes(
                    runtimeReserveBytes: observation.runtimeReserveBytes), boundaryGrowthMargin)
                let approachingConversionLimit = !conversion.identities.isEmpty
                    && ((observation.hostHeadroomBytes ?? .max) <= hostConversionMargin
                        || (observation.allocatorHeadroomBytes ?? .max) <= metalConversionMargin)
                if (plan.tokens < maximum || approachingConversionLimit),
                   !preservesCheckpoint, requestedBits == nil,
                   effectiveBits == nil, recovered.takeQuantization() {
                    Memory.clearCache()
                    _ = try quantize(cache: &cache, live: live, automatic: true)
                    // Even a refused conversion used a newer measurement.
                    // Replan instead of executing the earlier admission.
                    continue
                }
                return plan.tokens
            case .reclaim where recovered.takeReclamation():
                // The live prefix is not optional. Only a reconstructible
                // checkpoint copy and released allocator buffers are retired.
                // The head checkpoint goes first; a compaction then reads
                // the whole prompt again, and its receipt says why.
                let headSharesCheckpoint = live.checkpointIsHead
                if !preservesCheckpoint, live.headExtraBytes > 0 {
                    live.dropHeadCheckpoint(MLXContinuationLoss.headGivenUp)
                    diagnostics?.recordMemory("Memory recovery: released the checkpoint at the end of the task; the pass after a compaction will read its whole prompt.")
                }
                if !preservesCheckpoint, let checkpoint = live.checkpoint,
                   unpreservedCheckpointTokens != checkpoint.tokenCount {
                    if preserveCheckpoint?(checkpoint, cache) == true {
                        live.checkpoint = nil
                        // A head that is the same copy would keep it in memory.
                        if headSharesCheckpoint { live.dropHeadCheckpoint(MLXContinuationLoss.headGivenUp) }
                        diagnostics?.recordMemory("Memory recovery: exact checkpoint committed before releasing its RAM copy.")
                    } else {
                        unpreservedCheckpointTokens = checkpoint.tokenCount
                        diagnostics?.recordMemory("Memory recovery: retained checkpoint; no confirmed exact disk copy.")
                    }
                }
                Memory.clearCache()
                diagnostics?.recordMemory("Memory recovery: released allocator buffers and remeasured.")
                continue
            case .insufficient, .reclaim:
                if !preservesCheckpoint, requestedBits == nil, recovered.takeQuantization(),
                   try quantize(cache: &cache, live: live, automatic: true) { continue }
                let refreshed = try snapshot()
                let minimum = demand(cache: cache, tokens: 1, checkpointBytes: live.reclaimableCheckpointBytes, stage: stage, speculative: speculative)
                let freshDecision = NativeMLXMemoryPlanner.plan(snapshot: refreshed, demand: minimum, alreadyReclaimed: true)
                recordDecision(stage: "recheck", cache: cache, tokens: 1, observation: refreshed,
                    required: minimum, decision: freshDecision)
                if freshDecision == .proceed { return 1 }
                if case .insufficient = freshDecision,
                   let bounded = NativeMLXMemoryPlanner.selectReserveExhaustedChunk(maximumTokens: maximum,
                       snapshot: refreshed, demandForTokens: { count in
                           demand(cache: cache, tokens: count, checkpointBytes: live.reclaimableCheckpointBytes, stage: stage, speculative: speculative)
                       }) {
                    recordDecision(stage: "reserveExhausted", cache: cache, tokens: bounded.tokens,
                        observation: refreshed, required: bounded.demand, decision: bounded.decision)
                    return bounded.tokens
                }
                throw Self.shortage(tokens: max(1, Self.leaves(cache).map(\.offset).max() ?? 1),
                    decision: freshDecision, required: minimum)
            case .measurementUnavailable:
                // Missing physical telemetry cannot justify a guessed pass.
                throw ChatContentLimitError.contextMemoryShortage(tokens: max(1, Self.leaves(cache).map(\.offset).max() ?? 1),
                    neededBytes: plan.demand.peakAdditionalBytes, availableBytes: 0)
            }
        }
    }
    private static func shortage(tokens: Int, decision: NativeMLXMemoryPlanner.Decision,
                                 required: NativeMLXMemoryPlanner.Demand) -> ChatContentLimitError {
        switch decision {
        case .insufficient(let needed, let available), .reclaim(let needed, let available):
            return .contextMemoryShortage(tokens: tokens, neededBytes: needed, availableBytes: available)
        case .measurementUnavailable, .proceed:
            return .contextMemoryShortage(tokens: tokens, neededBytes: required.peakAdditionalBytes, availableBytes: 0)
        }
    }

    private func recordDecision(stage: String, cache: [KVCache], tokens: Int,
        observation: NativeMLXMemoryPlanner.Snapshot, required: NativeMLXMemoryPlanner.Demand,
        decision: NativeMLXMemoryPlanner.Decision, actions: [String] = []) {
        let receipt = NativeMLXMemoryPlanner.DecisionReceipt(stage: stage, pendingTokens: tokens,
            cacheTokens: Self.leaves(cache).map(\.offset).max() ?? 0, effectiveKVBits: effectiveBits,
            snapshot: observation, demand: required, decision: decision, recoveryActions: actions)
        decisionObserver?(receipt)
#if DEBUG
        HostMemory.benchMeasurements?.recordDecision(stage)
#endif
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        if let data = try? encoder.encode(receipt), let json = String(data: data, encoding: .utf8) {
            diagnostics?.recordMemory("Memory decision " + json)
        }
    }

    /// Only a pre-allocation policy refusal can suspend and retry. An actual
    /// runtime/kernel error is propagated without retrying possibly mutated KV.
    func prepareWhenAvailable(cache: inout [KVCache], live: QwenContinuationBox,
                              maximumTokens: Int, stage: NativeMLXMemoryPlanner.WorkspaceCalibration.Stage = .prefill,
                              speculative: Bool = false) async throws -> Int {
        var attempts = 0
        var waiting: AgentPassWallClock.Span?
        let clock = wallClock
        defer { waiting?.end() }
        while true {
            try Task.checkCancellation()
            do {
                let admitted = try MLX.withError {
                    try prepare(cache: &cache, live: live, maximumTokens: maximumTokens, stage: stage, speculative: speculative)
                }
                if attempts > 0 {
                    diagnostics?.recordMemoryStatus(.resumed, line: "Memory resumed: continuing the same pending step.")
#if DEBUG
                    Self.eventForTesting?("resumed", attempts)
#endif
                }
                try Task.checkCancellation()
                operation = (speculative ? .speculativeDecode : stage, admitted, (Self.leaves(cache).map(\.offset).max() ?? 0) + admitted,
                    UInt64(max(0, Memory.activeMemory)), demand(cache: cache, tokens: admitted, checkpointBytes: 0, stage: stage, speculative: speculative))
#if DEBUG
                if stage == .prefill { HostMemory.benchMeasurements?.recordPrefill(tokens: admitted, bits: effectiveBits) }
#endif
                resetPeakMemory()
                return admitted
            } catch let error as ChatContentLimitError {
                guard case .contextMemoryShortage = error else { throw error }
                // A speculative snapshot is optional. Let its owner retire it
                // and re-admit the same pending token without that extra cost.
                if speculative { throw error }
                if waiting == nil { waiting = clock?.begin(.memoryWait) }
                attempts += 1
                let observation = try snapshot()
                let required = demand(cache: cache, tokens: 1, checkpointBytes: live.reclaimableCheckpointBytes, stage: stage, speculative: speculative)
                recordDecision(stage: "waiting", cache: cache, tokens: 1, observation: observation,
                    required: required, decision: NativeMLXMemoryPlanner.plan(snapshot: observation, demand: required),
                    actions: ["rechecked", "waiting"])
                diagnostics?.recordMemoryStatus(.waiting, line: "Memory waiting: waiting for a safe allocation budget; Stop remains available.")
#if DEBUG
                Self.eventForTesting?("waiting", attempts)
#endif
                // Cancellation joins this owner; there is no blocking wait in next().
                let milliseconds = min(5_000, 250 << min(attempts - 1, 5))
#if DEBUG
                if let sleep = Self.sleepForTesting { try await sleep(.milliseconds(milliseconds)) }
                else { try await Task.sleep(for: .milliseconds(milliseconds)) }
#else
                try await Task.sleep(for: .milliseconds(milliseconds))
#endif
            }
        }
    }

}

struct MLXMemoryGuardedTokenIterator: TokenIteratorProtocol {
    var base: TokenIterator
    let recovery: MLXAgentMemoryRecovery?
    let live: QwenContinuationBox
    let wallClock: AgentPassWallClock?
    var decoding: AgentPassWallClock.Span?
    private var needsOrdinaryAdmission = false
    let onSpeculationFallback: (() -> Void)?
    /// The prompt and the part of it the cache held before this iterator was
    /// given the rest; nil when this pass keeps no token log.
    let loggedPrompt: (tokens: [Int], prefix: [Int])?
    init(base: consuming TokenIterator, recovery: MLXAgentMemoryRecovery?, live: QwenContinuationBox,
         loggedPrompt: [Int]? = nil, onSpeculationFallback: (() -> Void)? = nil) {
        let given = base.fedTokens.count
        self.loggedPrompt = loggedPrompt.flatMap { given <= $0.count ? ($0, Array($0.dropLast(given))) : nil }
        self.base = base; self.recovery = recovery; self.live = live
        self.onSpeculationFallback = onSpeculationFallback
        self.wallClock = AgentPassTimingScope.current?.clock
    }

    private mutating func fallBackAfterSnapshotShortage(_ error: any Error) -> Bool {
        guard let shortage = error as? ChatContentLimitError, case .contextMemoryShortage = shortage,
              base.stopSpeculativeTransactions() else { return false }
        live.modelState = base.state
        needsOrdinaryAdmission = true
        Memory.clearCache()
        recovery?.diagnostics?.recordMemory(String(localized: "Speculative decoding paused for memory."))
        onSpeculationFallback?()
        return true
    }
    var generationAborted: Bool { recovery?.failure != nil || base.generationAborted }
    var maxTokens: Int? { base.maxTokens }
    var tokenCount: Int { base.tokenCount }
    var promptPrefillTime: TimeInterval { base.promptPrefillTime }
    var generationObserver: (@Sendable (GenerationObservation) -> Void)? { base.generationObserver }
    var observationPromptSuffixTokens: [Int] { base.observationPromptSuffixTokens }
    var observationCachedTokenCount: Int? { base.observationCachedTokenCount }
    var latestTokenDecodeSeconds: TimeInterval? { base.latestTokenDecodeSeconds }
    var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? { base.speculativeDecodingTelemetry }
    mutating func discardGeneratedToken() {
        base.discardGeneratedToken()
        if live.generatedTurn?.tokens.isEmpty == false { live.generatedTurn?.tokens.removeLast() }
    }
    mutating func finishGeneration() {
        base.finishGeneration(); live.modelState = base.state
        // A stopped or failed pass proves nothing about its cache.
        live.tokenLog = Task.isCancelled || generationAborted ? nil : loggedPrompt.flatMap {
            MLXTokenLogPolicy.verifiedLog(prefix: $0.prefix, fed: base.fedTokens, prompt: $0.tokens, cache: live.cache)
        }
        decoding?.end(); decoding = nil
    }
    mutating func nextAsync() async -> Int? {
        if decoding == nil { decoding = wallClock?.begin(.decode) }
        if let maximum = base.maxTokens, base.tokenCount >= maximum { return nil }
#if DEBUG
        MLXAgentMemoryRecovery.eventForTesting?("decode", base.tokenCount)
#endif
        if let recovery, base.canUpdateCacheBetweenTokens,
           needsOrdinaryAdmission || base.usesSpeculativeTransactions || base.tokenCount == 0 || base.nextTokenRequiresCacheGrowth || recovery.hasPendingMeasurement || recovery.needsPrecisionBoundary(live.cache) {
            let continuation = live
            let speculative = base.usesSpeculativeTransactions
            let maximum = base.nextTokenMaximumCacheTokens
            let forceAdmission = needsOrdinaryAdmission
            var admitted = maximum
            do {
                continuation.cache.removeAll()
                try await base.prepareCacheForNextTokenAsync { cache in
                    defer { continuation.cache = cache }
                    try MLX.withError { try recovery.completePiece(cache: &cache, live: continuation) }
                    if forceAdmission || speculative || cache.contains(where: { $0.requiresCapacityGrowth(for: maximum) }) {
                        admitted = try await recovery.prepareWhenAvailable(cache: &cache, live: continuation,
                            maximumTokens: maximum, stage: .decode, speculative: speculative)
                    }
                }
                base.limitNextSpeculativeTransaction(to: admitted)
                needsOrdinaryAdmission = false
            } catch {
                if fallBackAfterSnapshotShortage(error) { return await nextAsync() }
                recovery.fail(error); return nil
            }
        }
        guard !Task.isCancelled else { return nil }
        do {
            let token = try MLX.withError { base.next() }
            live.modelState = base.state
            if let token { live.generatedTurn?.tokens.append(token) }
            // The consumer may still discard this token (EOS/foreign role).
            // Keep its speculative rollback until the next upstream request.
            if !base.usesSpeculativeTransactions, base.tokenCount % 512 == 0 {
                base.prepareCacheForNextToken { _ in Memory.clearCache() }
            }
            return token
        } catch { recovery?.fail(error); return nil }
    }
    mutating func next() -> Int? {
        if let maximum = base.maxTokens, base.tokenCount >= maximum { return nil }
        if let recovery, base.canUpdateCacheBetweenTokens,
           needsOrdinaryAdmission || base.usesSpeculativeTransactions || base.tokenCount == 0 || base.nextTokenRequiresCacheGrowth || recovery.hasPendingMeasurement || recovery.needsPrecisionBoundary(live.cache) {
            let continuation = live
            let speculative = base.usesSpeculativeTransactions
            let maximum = base.nextTokenMaximumCacheTokens
            let forceAdmission = needsOrdinaryAdmission
            var admitted = maximum
            do {
                // TokenIterator is the sole strong cache owner while leaves
                // are replaced; the continuation borrows them only afterwards.
                continuation.cache.removeAll()
                try base.prepareCacheForNextToken { cache in
                    defer { continuation.cache = cache }
                    // A one-piece prompt may be entirely evaluated by the
                    // iterator initializer. Apply its requested precision at
                    // this first evaluated boundary too, before decoding.
                    try recovery.completePiece(cache: &cache, live: continuation)
                    if forceAdmission || speculative || cache.contains(where: { $0.requiresCapacityGrowth(for: maximum) }) {
                        admitted = try recovery.prepare(cache: &cache, live: continuation,
                            maximumTokens: maximum, stage: .decode, speculative: speculative)
                    }
                }
                base.limitNextSpeculativeTransaction(to: admitted)
                needsOrdinaryAdmission = false
            } catch {
                if fallBackAfterSnapshotShortage(error) { return next() }
                recovery.fail(error); return nil
            }
        }
        let token = base.next()
        live.modelState = base.state
        if let token { live.generatedTurn?.tokens.append(token) }
        return token
    }
}

private final class MLXAgentMemoryRecoveryHolder: @unchecked Sendable {
    // Written by the acquired model container and read only after its await
    // returns (including failure), before a decode producer starts.
    var value: MLXAgentMemoryRecovery?
}

private struct MLXFullHistoryPassConstruction: @unchecked Sendable {
    let box: QwenContinuationBox
    let stream: AsyncStream<Generation>
    let task: Task<Void, Never>
    let chunkedPrefillSeconds: Double
    let checkpoint: MLXPromptCheckpointPass?
    let checkpointTokens: Int?
    let startsInsideReasoning: Bool
    let memoryRecovery: MLXAgentMemoryRecovery?
}

private struct MLXPromptCheckpointPass {
    let checkpointLimit: Int
    let reusedPrefixTokens: Int
    /// The snapshot this pass may replace; it is unchanged until a capture.
    let retainedTokens: Int?
    let retainedBytes: Int
    private(set) var captured = false
    /// Do not continue probing a cache that failed boundary alignment.
    private var boundariesClosed = false
    private var previousBytes: Int?
    private(set) var decision: ModelPassPromptCost.Checkpoint?
    private(set) var requestedBytes: Int?
    private(set) var admissionBytes: Int?

    /// The head this pass reads through and should keep a checkpoint at.
    struct Head: Sendable {
        /// Its window boundary, as a prompt token count.
        let limit: Int
        let promptTokens: [Int]
        let segments: [String]
        let blocks: [AgentStableHead.Block]
    }
    enum HeadDecision: String { case shared, captured, refused, unaligned }
    let head: Head?
    private(set) var headDecision: HeadDecision?

    init(_ live: QwenContinuationBox, reusedPrefixTokens: Int, checkpointLimit: Int, head: Head? = nil) {
        self.checkpointLimit = checkpointLimit
        self.reusedPrefixTokens = reusedPrefixTokens
        self.head = head
        retainedTokens = live.checkpoint?.tokenCount
        retainedBytes = live.checkpoint?.retainedBytes ?? 0
        previousBytes = MLXPromptCheckpointPolicy.snapshotBytes(live.cache, state: live.modelState)
    }

    /// Never trade a snapshot for one holding fewer tokens of the prompt.
    private func advances(_ evaluated: Int, live: QwenContinuationBox) -> Bool {
        evaluated <= checkpointLimit && evaluated > reusedPrefixTokens
            && evaluated > (live.checkpoint?.tokenCount ?? 0)
    }

    /// An intermediate boundary: `live.cache` holds exactly `evaluated` prompt
    /// tokens and `state` is what a continuation from there needs. Nothing is
    /// copied here unless this is the boundary nominated and admitted.
    mutating func boundary(_ live: QwenContinuationBox, evaluated: Int, state: LMOutput.State?) throws {
        // The prefill may continue through a provisional suffix. Capture at
        // the last stable whole window while its recurrent state is exact.
        if evaluated == checkpointLimit {
            try finalBoundary(live, evaluated: evaluated, state: state)
            return
        }
        try advanceAtBoundary(live, evaluated: evaluated, state: state)
        try captureHead(live, evaluated: evaluated, state: state)
    }

    private mutating func advanceAtBoundary(_ live: QwenContinuationBox, evaluated: Int, state: LMOutput.State?) throws {
        if live.checkpoint == nil { captured = false }
        guard !AgentMemoryReviewScope.preservesCheckpoint,
              !captured, !boundariesClosed, advances(evaluated, live: live),
              MLXPromptCheckpointPolicy.needsCheckpoint(live.cache) || state != nil else { return }
        let size = MLXPromptCheckpointPolicy.snapshotBytes(live.cache, state: state)
        defer { self.previousBytes = size }
        guard let previousBytes, MLXPromptCheckpointPolicy.nominatesBoundary(size: size,
            growth: size - previousBytes, limit: MLXPromptCheckpointPolicy.replacementBudget(
                available: MLXPromptCheckpointPolicy.budget(), replacingBytes: live.checkpointReplacementCredit)) else { return }
        try admit(live, evaluated: evaluated, state: state)
        if decision == .unaligned { boundariesClosed = true }
    }

    /// At the head's boundary keep a checkpoint there for the run. The
    /// moving checkpoint captured at the same boundary is shared; otherwise
    /// one more copy is admitted on its own (for a hybrid: its recurrent state).
    private mutating func captureHead(_ live: QwenContinuationBox, evaluated: Int, state: LMOutput.State?) throws {
        guard let head, evaluated == head.limit, headDecision == nil,
              !AgentMemoryReviewScope.preservesCheckpoint,
              MLXPromptCheckpointPolicy.needsCheckpoint(live.cache) || state != nil else { return }
        if let checkpoint = live.checkpoint, checkpoint.tokenCount == evaluated {
            live.adoptHead(checkpoint, tokens: head.promptTokens, segments: head.segments, blocks: head.blocks)
            headDecision = .shared
            return
        }
        let gate = MLXPromptCheckpointPolicy.admission(live.cache, replacingBytes: live.headExtraBytes, state: state)
        guard gate.allowed else {
            headDecision = .refused
            live.dropHeadCheckpoint(MLXContinuationLoss.headRefused)
            live.headLoss = MLXContinuationLoss.headRefused
            return
        }
        guard MLXAgentCacheReusePolicy.checkpointIsAligned(live.cache, to: evaluated) else {
            headDecision = .unaligned
            return
        }
        try Task.checkCancellation()
        live.headCheckpoint = nil
        do {
            let copy = try MLXPromptCheckpoint(cache: live.cache, tokenCount: evaluated, state: state)
            live.adoptHead(copy, tokens: head.promptTokens, segments: head.segments, blocks: head.blocks)
            headDecision = .captured
        } catch MLXAgentCacheReusePolicy.Failure.unalignedCache {
            headDecision = .unaligned
        }
    }

    /// The end of the cancellable prefill, which used to be the only site.
    mutating func finalBoundary(_ live: QwenContinuationBox, evaluated: Int, state: LMOutput.State?) throws {
        try advanceAtFinalBoundary(live, evaluated: evaluated, state: state)
        try captureHead(live, evaluated: evaluated, state: state)
    }

    private mutating func advanceAtFinalBoundary(_ live: QwenContinuationBox, evaluated: Int, state: LMOutput.State?) throws {
        if live.checkpoint == nil { captured = false }
        guard !captured, !AgentMemoryReviewScope.preservesCheckpoint else { return }
        guard MLXPromptCheckpointPolicy.needsCheckpoint(live.cache) || state != nil else { decision = .notNeeded; return }
        // Preserve a refusal/capture decision made at the stable boundary;
        // later prefill windows must neither replace it nor hide its result.
        guard evaluated <= checkpointLimit else {
            if decision == nil { decision = .unchanged }
            return
        }
        guard advances(evaluated, live: live) else { decision = .unchanged; return }
        try admit(live, evaluated: evaluated, state: state)
    }

    private mutating func admit(_ live: QwenContinuationBox, evaluated: Int, state: LMOutput.State?) throws {
        // A checkpoint the head shares stays in memory when it is replaced: no credit.
        let gate = MLXPromptCheckpointPolicy.admission(live.cache, replacingBytes: live.checkpointReplacementCredit, state: state)
        requestedBytes = gate.size
        admissionBytes = gate.limit
        // A refusal keeps the older snapshot: it is still an exact prefix.
        guard gate.allowed else { decision = .refused; return }
        guard MLXAgentCacheReusePolicy.checkpointIsAligned(live.cache, to: evaluated) else {
            decision = .unaligned
            return
        }
        try Task.checkCancellation()
        captured = true
        // As before, the old snapshot is retired before its replacement is
        // copied; the gate credited its bytes for exactly that order.
        live.checkpoint = nil
        do {
            live.checkpoint = try MLXPromptCheckpoint(cache: live.cache, tokenCount: evaluated,
                state: state)
            decision = .advanced
        } catch MLXAgentCacheReusePolicy.Failure.unalignedCache {
            // Some SDK caches cannot copy their complete position metadata
            // (ChunkedKVCache after front trimming). The live pass is valid;
            // refuse its snapshot and let the next pass start cold.
            decision = .unaligned
            boundariesClosed = true
        }
    }
}

/// Cache transformer-pass temporaries to avoid Metal allocation/deallocation
/// churn during prefill; a 64 MiB pool was insufficient for Qwen 27B.
enum MLXDiskBackedParametersError: LocalizedError, Equatable {
    case unreadable

    var errorDescription: String? {
        String(localized: "The model's files could not be read while it was answering, for example because their disk was disconnected. This answer is incomplete. Load the model again to continue.")
    }
}

enum MLXBufferCachePolicy {
    static let minimumBytes = 512 * 1_024 * 1_024
    static let maximumBytes = 2 * 1_024 * 1_024 * 1_024

    static func limitBytes(
        physicalMemory: UInt64 = HostMemory.physicalBytes
    ) -> Int {
        guard physicalMemory > 0 else { return minimumBytes }
        let share = physicalMemory / 8
        let bounded = min(UInt64(maximumBytes), max(UInt64(minimumBytes), share))
        return Int(bounded)
    }
}

/// Optional caches belonging to inactive conversations use a bounded share of
/// RAM left after this model's weights. The current and live conversations are
/// outside this optimization budget; allocation admission still governs them.
enum ResidentChatCacheBudget {
    static let minimumBytes = 512 * 1_024 * 1_024
    static let maximumBytes = 4 * 1_024 * 1_024 * 1_024

    static func limitBytes(physicalMemory: UInt64 = HostMemory.physicalBytes,
                           loadedModelBytes: UInt64) -> Int {
        guard physicalMemory > 0 else { return minimumBytes }
        let remaining = physicalMemory > loadedModelBytes ? physicalMemory - loadedModelBytes : 0
        let share = min(physicalMemory / 16, remaining / 8)
        return Int(min(UInt64(maximumBytes), max(UInt64(minimumBytes), share)))
    }
}

final class RuntimeModelPackageLease: @unchecked Sendable {
    let directory: URL

    init(directory: URL) {
        self.directory = directory
    }

    deinit {
        try? FileManager.default.removeItem(at: directory)
    }
}

struct LoadedRuntimeModel: Sendable {
    let container: ModelContainer?
    let packageLease: RuntimeModelPackageLease?
#if DEBUG
    let simulatesLoadedContainerForTesting: Bool
#endif

    init(
        container: ModelContainer,
        packageLease: RuntimeModelPackageLease?
    ) {
        self.container = container
        self.packageLease = packageLease
#if DEBUG
        simulatesLoadedContainerForTesting = false
#endif
    }

#if DEBUG
    static func _simulatedForTesting() -> LoadedRuntimeModel {
        LoadedRuntimeModel(
            container: nil,
            packageLease: nil,
            simulatesLoadedContainerForTesting: true
        )
    }

    private init(
        container: ModelContainer?,
        packageLease: RuntimeModelPackageLease?,
        simulatesLoadedContainerForTesting: Bool
    ) {
        self.container = container
        self.packageLease = packageLease
        self.simulatesLoadedContainerForTesting = simulatesLoadedContainerForTesting
    }
#endif
}

enum ChatSessionSource: Equatable, Sendable {
    case reused
    case rehydratedHistory
}

struct ChatSessionResult {
    let session: ChatSession
    let source: ChatSessionSource
}

private enum RuntimeModelPackageAdapter {
    static func load(
        inspection: ModelPackageInspection,
        tokenizerLoader: any TokenizerLoader
    ) async throws -> LoadedRuntimeModel {
        let isBonsai = inspection.architecture == BonsaiNativeLoader.modelType
        let prepared = try isBonsai ? nil : prepareIfNeeded(inspection.canonicalURL)
        do {
            let container: ModelContainer
            if isBonsai {
                container = try await BonsaiNativeLoader.loadContainer(
                    directory: inspection.canonicalURL, tokenizerLoader: tokenizerLoader)
            } else {
                let factory: any ModelFactory = switch inspection.kind {
                case .llm: LLMModelFactory.shared
                case .vlm: VLMModelFactory.shared
                }
                // Head bytes are already included in package memory admission.
                // Load valid heads with the target so changing the existing toggle
                // can take effect on the next pass without reloading its weights.
                container = try await QwenHybridMTPRuntime.$loadHeads.withValue(
                    AppSettings.loadsNativeMTPHead(architecture: inspection.architecture)
                ) {
                    try await factory.loadContainer(
                        from: prepared?.directory ?? inspection.canonicalURL,
                        using: tokenizerLoader
                    )
                }
            }
            await container.update { context in
                // MiniCPM's function XML is extracted by the app. Its llama
                // model_type would select the inline llama3 parser, which holds
                // back all text after every `{` until the braces balance.
                context.configuration.toolCallFormat = inspection.capabilities.functionXMLToolCalls == true
                    ? .json
                    : MLXToolCallFormatPolicy.resolved(
                    architecture: inspection.architecture,
                    current: context.configuration.toolCallFormat,
                    tokenizer: context.tokenizer
                )
            }
            if inspection.kind == .vlm {
                let geometry = try MLXQwenMediaGeometry.load(
                    architecture: inspection.architecture ?? "",
                    directory: prepared?.directory ?? inspection.canonicalURL
                )
                await container.update { context in
                    context.processor = BoundedMLXMediaProcessor(
                        base: context.processor, qwenGeometry: geometry,
                        modelArchitecture: inspection.architecture
                    )
                }
            }
            await container.update { context in
                context.processor = ContextInspectionProcessor(base: context.processor, tokenizer: context.tokenizer)
            }
            return LoadedRuntimeModel(container: container, packageLease: prepared)
        } catch {
            _ = prepared
            throw error
        }
    }

    private static func prepareIfNeeded(_ modelDirectory: URL) throws
        -> RuntimeModelPackageLease?
    {
        let configURL = modelDirectory.appendingPathComponent(
            "config.json",
            isDirectory: false
        )
        let originalConfigData = try boundedConfigurationData(at: configURL)
        let runtimeConfigData = originalConfigData.map {
            ModelConfigurationRuntimeAdapter.runtimeData(originalData: $0)
        }
        let adaptedConfigData = runtimeConfigData != originalConfigData
            ? runtimeConfigData
            : nil

        let processorURL = modelDirectory.appendingPathComponent(
            "processor_config.json",
            isDirectory: false
        )
        let preprocessorURL = modelDirectory.appendingPathComponent(
            "preprocessor_config.json",
            isDirectory: false
        )
        let originalProcessorData = try boundedConfigurationData(at: processorURL)
        let adaptedProcessorData: Data?
        if !FileManager.default.fileExists(atPath: preprocessorURL.path),
              let originalProcessorData,
              let object = try? JSONSerialization.jsonObject(with: originalProcessorData),
              let dictionary = object as? [String: Any],
              let processorClass = dictionary["processor_class"] as? String
        {
            let runtimeData = ModelProcessorConfigurationAdapter.runtimeData(
                processorClass: processorClass,
                dictionary: dictionary,
                originalData: originalProcessorData
            )
            adaptedProcessorData = !runtimeData.isEmpty
                && runtimeData != originalProcessorData
                ? runtimeData
                : nil
        } else {
            adaptedProcessorData = nil
        }

        guard adaptedConfigData != nil || adaptedProcessorData != nil else { return nil }

        let temporaryDirectory = FileManager.default.temporaryDirectory
            .appendingPathComponent("LLMini-runtime-model-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: temporaryDirectory,
            withIntermediateDirectories: false,
            attributes: [.posixPermissions: 0o700]
        )
        let lease = RuntimeModelPackageLease(directory: temporaryDirectory)

        let entries = try FileManager.default.contentsOfDirectory(
            at: modelDirectory,
            includingPropertiesForKeys: nil,
            options: []
        )
        for source in entries {
            try Task.checkCancellation()
            if source.lastPathComponent == "config.json",
               adaptedConfigData != nil {
                continue
            }
            let destination = temporaryDirectory.appendingPathComponent(
                source.lastPathComponent,
                isDirectory: false
            )
            if let maximumBytes = runtimeSidecarLimit(
                for: source.lastPathComponent
            ) {
                let snapshot = try BoundedFileReader.read(
                    at: source,
                    maximumBytes: maximumBytes
                )
                guard !snapshot.isTruncated else {
                    throw NSError(
                        domain: "LLMini.RuntimeModelPackageAdapter",
                        code: 1,
                        userInfo: [
                            NSLocalizedDescriptionKey:
                                "\(source.lastPathComponent) exceeds the runtime metadata limit",
                        ]
                    )
                }
                try snapshot.data.write(to: destination, options: [.atomic])
                continue
            }
            try FileManager.default.createSymbolicLink(
                at: destination,
                withDestinationURL: source
            )
        }
        if let adaptedConfigData {
            try adaptedConfigData.write(
                to: temporaryDirectory.appendingPathComponent(
                    "config.json",
                    isDirectory: false
                ),
                options: [.atomic]
            )
        }
        if let adaptedProcessorData {
            try adaptedProcessorData.write(
                to: temporaryDirectory.appendingPathComponent(
                    "preprocessor_config.json",
                    isDirectory: false
                ),
                options: [.atomic]
            )
        }
        return lease
    }

    private static func runtimeSidecarLimit(for name: String) -> Int? {
        switch name {
        case "config.json", "tokenizer_config.json", "generation_config.json",
             "processor_config.json", "preprocessor_config.json", "chat_template.json":
            ModelPackageProbe.maximumRuntimeConfigurationBytes
        case "tokenizer.json":
            ModelPackageProbe.maximumRuntimeJSONBytes
        case "chat_template.jinja":
            ModelPackageProbe.maximumOptionalTemplateBytes
        default:
            nil
        }
    }

    private static func boundedConfigurationData(at url: URL) throws -> Data? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let values = try url.resourceValues(forKeys: [
            .isRegularFileKey,
            .isSymbolicLinkKey,
            .fileSizeKey,
        ])
        guard values.isSymbolicLink != true,
              values.isRegularFile == true,
              let size = values.fileSize,
              size >= 0,
              size <= ModelPackageProbe.maximumRuntimeConfigurationBytes
        else { return nil }

        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let data = try handle.read(
            upToCount: ModelPackageProbe.maximumRuntimeConfigurationBytes + 1
        ) ?? Data()
        guard data.count <= ModelPackageProbe.maximumRuntimeConfigurationBytes else {
            return nil
        }
        return data
    }
}

/// Owns the low-level MLX task that mutates a full-history continuation cache.
/// Cancelling a stream is not enough: the underlying iterator may only observe
/// cancellation after a synchronous prefill/eval returns, so every lifecycle
/// boundary must retain and join this exact task before touching the model or
/// its cache again.
private final class MLXFullHistoryGenerationOwner: @unchecked Sendable {
    let task: Task<Void, Never>
    let passCapture: AgentPassCapture?
    /// The engine pass this producer measures; see `ModelPassPromptCost`.
    let promptCostPassID: UUID?
    let chunkedPrefillSeconds: Double
    let startsInsideReasoning: Bool
    let memoryRecovery: MLXAgentMemoryRecovery?
    private let lock = NSLock()
    private var relay: Task<Void, Never>?
    func installRelay(_ relay: Task<Void, Never>) { lock.withLock { self.relay = relay } }
    func join() async {
        await task.value
        let relay = lock.withLock { self.relay }
        await relay?.value
    }
    private var cancelled = false
    private var completion: GenerateCompletionInfo?

    init(task: Task<Void, Never>, promptCostPassID: UUID? = nil, chunkedPrefillSeconds: Double = 0,
         startsInsideReasoning: Bool = false, memoryRecovery: MLXAgentMemoryRecovery? = nil) {
        self.task = task
        self.passCapture = AgentPassScope.current
        self.promptCostPassID = promptCostPassID
        self.chunkedPrefillSeconds = chunkedPrefillSeconds
        self.startsInsideReasoning = startsInsideReasoning
        self.memoryRecovery = memoryRecovery
    }

    var wasCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    /// Recorded by the relay before the consumer can see the same final info.
    func recordCompletion(_ info: GenerateCompletionInfo) {
        lock.lock()
        defer { lock.unlock() }
        completion = info
    }

    /// The final info of a generation that ran to its own end, never Stop's.
    var completedInfo: GenerateCompletionInfo? {
        lock.lock()
        defer { lock.unlock() }
        guard !cancelled, let completion, completion.stopReason != .cancelled else { return nil }
        return completion
    }

    func cancel() {
        lock.lock()
        cancelled = true
        let relay = relay
        lock.unlock()
        task.cancel()
        relay?.cancel()
    }
}

struct GenerationSpeedSample: Equatable, Sendable {
    let runID: UUID
    let threadID: UUID
    let passID: UUID
    let measuredAtUptime: TimeInterval
    let tokensPerSecond: Double
    static let maximumAge: TimeInterval = 5
}

@Observable
@MainActor
final class LLMEngine {
    private(set) var contextInspectionRevision: UInt64 = 0
    @ObservationIgnored let savedContextPresentation = SavedContextPresentation()
    @ObservationIgnored var contextInspection: ContextInspectionRecorder? {
        didSet {
            oldValue?.setChangeObserver(nil)
            if oldValue !== contextInspection { oldValue?.cancelMeasurements() }
            contextInspectionRevision &+= 1
            if let recorder = contextInspection {
                recorder.setChangeObserver { [weak self, weak recorder] in
                    Task { @MainActor in
                        guard let self, let recorder, self.contextInspection === recorder else { return }
                        self.contextInspectionRevision &+= 1
                    }
                }
            }
            if contextInspection == nil {
                liveGenerationTokenProgress.finish()
                livePromptProcessingProgress.finish()
                liveExternalGenerationProgress.finish()
                inspectionPass = nil
                inspectionChunkedPrefillSeconds = nil
                lastTokensPerSecond = 0
            }
        }
    }
    /// Last joined pass only; cleared before the next external generation.
    @ObservationIgnored private(set) var lastGGUFPassSampling: AgentPassSampling?
    @ObservationIgnored private(set) var lastAgentPassSampling: AgentPassSampling?
    @ObservationIgnored private(set) var lastAgentPassReasoning: AgentPassReasoning?
    @ObservationIgnored private var inspectionPass: ContextInspectionPass?
    @ObservationIgnored private var inspectionChunkedPrefillSeconds: Double?
    private(set) var lastModelLoadSeconds: Double?

    func beginContextInspection(runID: UUID, threadID: UUID) {
        contextInspection = ContextInspectionRecorder(runID: runID, threadID: threadID,
            modelLoadSeconds: lastModelLoadSeconds)
        livePromptProcessingProgress.finish()
        liveExternalGenerationProgress.finish()
        inspectionPass = nil
        lastTokensPerSecond = 0
    }

    func cancelContextDiagnostics(runID: UUID? = nil, threadID: UUID? = nil) {
        guard let recorder = contextInspection,
              runID == nil || recorder.runID == runID,
              threadID == nil || recorder.threadID == threadID else { return }
        recorder.cancelMeasurements()
        let ownerRunID = recorder.runID
        if let externalSession { Task { await externalSession.cancelContextMeasurement(runID: ownerRunID) } }
    }

    /// The final receipt is taken only after cancellation, native cache rollback,
    /// and worker callbacks have all joined. No persistence runs under a producer lock.
    func finishGenerationAndTakeInspection(runID: UUID, cancelDiagnostics: Bool = false) async -> ContextRunInspection? {
        if cancelDiagnostics { cancelContextDiagnostics(runID: runID) }
        await generationFinished()
        guard let recorder = contextInspection, recorder.runID == runID else { return nil }
        await recorder.finishMeasurements()
        let snapshot = recorder.snapshot
        // A newer run may have begun while its predecessor's diagnostic work
        // joined. Never clear that run's recorder after this suspension.
        if contextInspection === recorder { contextInspection = nil }
        return snapshot
    }

    private(set) var agentActivityRevision: UInt64 = 0

    func beginInspectionPass(backend: String, cache: ContextPassInspection.Cache = .unavailable,
                             cachedPrefixNotObserved: Bool = false) -> ContextInspectionPass? {
        lastTokensPerSecond = 0
        liveGenerationTokenProgress = GenerationTokenProgress()
        livePromptProcessingProgress.finish()
        liveExternalGenerationProgress.finish()
        livePromptProcessingProgress = PromptProcessingProgress()
        liveExternalGenerationProgress = ExternalMLXEngine.GenerationProgress()
        inspectionChunkedPrefillSeconds = nil
        guard let recorder = contextInspection else { inspectionPass = nil; return nil }
        let pass = ContextInspectionPass(recorder: recorder, id: recorder.begin(backend: backend,
            cache: cache, cachedPrefixNotObserved: cachedPrefixNotObserved))
        let budgetKind = AgentPassScope.reasoningBudgetKind
        recorder.update(pass.id) { $0.contextCapacity = effectiveContextTokens; $0.reasoningBudgetKind = budgetKind }
        inspectionPass = pass
        agentActivityRevision &+= 1
        return pass
    }

    func inspectMLXCompletion(_ info: GenerateCompletionInfo) {
        guard let pass = inspectionPass else { return }
        let extra = inspectionChunkedPrefillSeconds ?? 0
        pass.recorder.update(pass.id) {
            if info.promptTime.isFinite, info.promptTime >= 0 { $0.prefillSeconds = extra + info.promptTime }
            if info.generateTime.isFinite, info.generateTime >= 0 { $0.decodeSeconds = info.generateTime }
            $0.generationTokens = info.generationTokenCount
            if let telemetry = info.speculativeDecodingTelemetry {
                $0.draftedTokens = telemetry.draftTokenCount
                $0.acceptedTokens = telemetry.acceptedDraftTokenCount
                if telemetry.draftModelCallCount > 0 { $0.backend = "MLX · MTP" }
            } else {
                $0.draftedTokens = $0.draftedTokens ?? 0
                $0.acceptedTokens = $0.acceptedTokens ?? 0
            }
            $0.completed = true
        }
    }

    func inspectedChatStream(session: ChatSession, source: ChatSessionSource, prompt: String,
                             images: [UserInput.Image], videos: [UserInput.Video]) -> AsyncThrowingStream<Generation, Error> {
        let cache: ContextPassInspection.Cache = switch source {
        case .rehydratedHistory: .fresh
        case .reused: .reused
        }
        let pass = beginInspectionPass(backend: "MLX", cache: cache, cachedPrefixNotObserved: source != .rehydratedHistory)
        if let pass {
            let observer = GenerationInspectionObserver(pass: pass, progress: liveGenerationTokenProgress)
            session.generateParameters.generationObserver = { observer.observe($0) }
        } else { session.generateParameters.generationObserver = nil }
        return checkingDiskBackedParameters(ContextInspectionScope.$pass.withValue(pass) {
            session.streamDetails(to: prompt, images: images, videos: videos)
        })
    }

    typealias PackageProbe = @Sendable (URL) async throws -> ModelPackageInspection
    typealias ModelLoader = @Sendable (ModelPackageInspection) async throws
        -> LoadedRuntimeModel
#if DEBUG
    typealias MLXFullHistoryTestingStream = @MainActor @Sendable (
        String, [Chat.Message], [ToolSpec]
    ) async throws -> AsyncThrowingStream<Generation, Error>
    typealias MLXFullHistoryTestingPreflight = @MainActor @Sendable (
        [Chat.Message], [ToolSpec]?
    ) async throws -> Int
    /// Passive observer of a real MLX prepared pass. It may suspend/cancel a
    /// DEBUG test boundary but cannot replace model input, tools or output.
    typealias RealMLXAgentPassObserverForTesting = @MainActor @Sendable (
        String, [Chat.Message], [ToolSpec], Chat.Message?
    ) async throws -> Void
    typealias GGUFTestingStream = @Sendable (
        [GGUFChatMessage], Double, Double, Int
    ) throws -> AsyncThrowingStream<GGUFGenerationEvent, Error>
    typealias GGUFTestingPreflight = @MainActor @Sendable (
        [GGUFChatMessage], Int
    ) async throws -> Int
#endif

    enum Phase: Equatable {
        case idle
        case loading
        case ready
        case generating
    }

    static let replacementRequiresExplicitUnload =
        String(localized: "Unload the current model before loading a different model.")

    private(set) var phase: Phase = .idle
    @ObservationIgnored var waitForResourceAdmission: @MainActor () async throws -> Void = {}
    @ObservationIgnored var requireResourceAdmission: @MainActor () throws -> Void = {}
    private(set) var loadedModel: DiscoveredModel?
    /// The loaded MLX model reads weights from its files while it answers.
    @ObservationIgnored private var loadedKeepsParametersOnDisk = false
    /// A pass found those files unreadable; the model is unloaded once it ends.
    @ObservationIgnored private var diskBackedParametersFailed = false
    private(set) var supports8BitKVCache = false
    private(set) var loadedMTPCapability: MTPPackageCapability?
    private(set) var loadedGGUFContextTokens: Int?
    /// The saved or automatic window when the loaded GGUF model's load began.
    private(set) var loadedGGUFRequestedContextTokens: Int?
    private var container: ModelContainer?
    private var runtimeModelPackageLease: RuntimeModelPackageLease?
    private var externalReasoningFields: [String] = []
    private var ggufRuntime: GGUFRuntime?
    private var externalSession: ExternalMLXEngine.Session?
    @ObservationIgnored private var activeExternalLoad: Task<ExternalMLXEngine.LoadedPackage, Error>?
    @ObservationIgnored private var activeExternalGeneration: (id: UUID, task: Task<Void, Never>)?
    @ObservationIgnored private var sessionInvalidation: (id: UUID, task: Task<Void, Never>)?
    private(set) var externalProcessMemoryBytes: UInt64 = 0
    private(set) var peakExternalProcessMemoryBytes: UInt64 = 0
    var isExternalMLXLoaded: Bool { externalSession != nil && loadedModel?.externalEngine != nil }

    /// Stable identity of the exact local package backing the resident model.
    /// Populated for MLX and GGUF so a durable agent run can bind Resume to
    /// the loaded package.
    private(set) var loadedModelContinuityFingerprint: String?
    /// Whether a Chat request of the loaded package carries the thought of an
    /// earlier reply, by package and thinking mode (`chatThoughtRetentionKey`):
    /// measured once by `ChatController.chatCarriesEarlierThoughts`.
    @ObservationIgnored var chatThoughtRetention: [String: Bool] = [:]

    /// The loaded package (its files decide its template) and the thinking mode the template renders.
    func chatThoughtRetentionKey(thinkingEnabled: Bool) -> String {
        "\(loadedModel?.sourceURL.path ?? "")|\(loadedModelContinuityFingerprint ?? "")|\(thinkingEnabled)"
    }

    /// True when the loaded package is known to leave an earlier reply's thought out of the next Chat request.
    func chatDropsEarlierThoughts(thinkingEnabled: Bool) -> Bool {
        chatThoughtRetention[chatThoughtRetentionKey(thinkingEnabled: thinkingEnabled)] == false
    }
    /// Conservative invalidation boundary for experimental in-memory GGUF
    /// prefix reuse. A runtime may reuse only passes created in this epoch.
    private var ggufPrefixCacheEpoch: UInt64 = 0
    private var lifecycleRevision: UInt64 = 0
    /// Admission must distinguish a new runtime for the same model package.
    var modelLifecycleRevision: UInt64 { lifecycleRevision }
    private let managedMemoryBridge: ManagedModelMemoryBridge?
    private let managedEngineID = UUID()
    private var managedMemoryLease: ManagedModelMemoryLease?
    private var managedLoadedWeightBytes: UInt64?
#if DEBUG
    @ObservationIgnored private var realManagedProducerTrace: RealManagedTextProducerTrace?
    @ObservationIgnored private var realManagedProducerFingerprint: String?
    @ObservationIgnored private var pendingRealManagedRun: (ChatRuntimeIdentity, UUID)?
    @ObservationIgnored private var activeRealManagedSpan: RealManagedTextProducerSpan?
#endif
    private var managedSessionIdentities: [ObjectIdentifier: ChatRuntimeIdentity] = [:]
    private var activeModelLoadCallCount = 0
    private var managedReleaseInFlight = false
    private var activeManagedMLXPreparation: ManagedMLXPreparationOwner?
    var usesManagedTextGeneration: Bool { managedMemoryLease != nil }
    var isManagedComparisonModel: Bool { managedMemoryBridge?.isComparisonMode == true }
    /// A public unload returning from a deferred self-join is not enough.
    var isModelLifecycleFullyReleased: Bool {
        nativeLifecycleFullyReleased && managedMemoryLease == nil && !managedReleaseInFlight
    }
    private var nativeLifecycleFullyReleased: Bool {
        phase == .idle && !isModelLoaded && activeModelLoadCallCount == 0 && activeManagedMLXPreparation == nil
            && activePreflight == nil && activeModelContinuitySeal == nil
            && activeModelLoad == nil && activeGGUFLoad == nil && activeMTPInspection == nil && activeLifecycleDrain == nil
            && activeGenerationSession == nil && activeMLXFullHistoryGeneration == nil
            && activeGGUFGeneration == nil && activeGGUFDrainCount == 0
            && activeGGUFModelReleaseCount == 0 && chatSessions.isEmpty
            && agentSession == nil && qwenContinuation == nil && runtimeModelPackageLease == nil
            && externalSession == nil && activeExternalLoad == nil && activeExternalGeneration == nil
            && sessionInvalidation == nil
    }
    private let packageProbe: PackageProbe
    private let modelLoader: ModelLoader
    @ObservationIgnored private var loadedTemplateDeclaresPreserveThinking = false
    @ObservationIgnored private var activePreflight:
        (revision: UInt64, task: Task<ModelPackageInspection, Error>)?
    @ObservationIgnored private var activeModelContinuitySeal:
        (revision: UInt64, task: Task<String?, Never>)?
    @ObservationIgnored private var activeModelLoad:
        (revision: UInt64, task: Task<LoadedRuntimeModel, Error>)?
    @ObservationIgnored private var activeGGUFLoad:
        (revision: UInt64, task: Task<GGUFRuntime, Error>)?
    @ObservationIgnored private var activeMTPInspection:
        (revision: UInt64, task: Task<MTPPackageCapability, Error>)?
    @ObservationIgnored private var activeLifecycleDrain:
        (work: LLMEngineLifecycleWork, task: Task<Void, Never>)?
    @ObservationIgnored private var activeGenerationSession: ChatSession?
    @ObservationIgnored var agentStoppedPassCapture: AgentStoppedPassCapture?
    @ObservationIgnored private var agentForeignRoleBoundaryState: AgentForeignRoleBoundaryState?
    var lastAgentPassEndedAtForeignRoleMarker: Bool { agentForeignRoleBoundaryState?.didStop == true }
    @ObservationIgnored private var activeMLXFullHistoryGeneration:
        MLXFullHistoryGenerationOwner?
    /// The last rendered stable head, by its digest key, so a pass that
    /// still has no head checkpoint does not render it again.
    @ObservationIgnored private var agentHeadRender: (key: String, tokens: [Int])?
    /// What the first pass after a compaction read (also in its receipt).
    @ObservationIgnored private(set) var lastCompactionPassReuse: CompactionPassReuse?
    /// Bound to the current producer's actually tokenized template, never a
    /// model-family guess or a marker found in unrendered template source.
    var currentMLXPassStartsInsideReasoning: Bool {
#if DEBUG
        if mlxFullHistoryTestingStream != nil {
            return ReasoningSegmentTracker(renderedSuffix: mlxFullHistoryTestingRenderedSuffix ?? "").isReasoning
        }
#endif
        return activeMLXFullHistoryGeneration?.startsInsideReasoning ?? false
    }
    @ObservationIgnored private var activeGGUFGeneration: GGUFGenerationOwner?
    @ObservationIgnored private var activeGGUFDrainCount = 0
    @ObservationIgnored private var activeGGUFModelReleaseCount = 0
    @ObservationIgnored private var liveGenerationStartedAt: TimeInterval?
    @ObservationIgnored private var liveGenerationUnits = 0
    @ObservationIgnored private var lastLiveRatePublication: TimeInterval = 0
#if DEBUG
    @ObservationIgnored private var simulatesLoadedContainerForTesting = false
#endif
#if DEBUG
    @ObservationIgnored private var realCompactPreparedInputObserverForTesting: RealCompactPreparedInputRegistration?
    @ObservationIgnored private var realCompactPreparedInputInstallationInFlight = false
    @ObservationIgnored private var ggufNativeWorkerForTesting:
        (@Sendable (GGUFGeneration.Continuation) async throws -> Void)?
    @ObservationIgnored private var ggufWorkerStartedCount: UInt64 = 0
    @ObservationIgnored private var ggufWorkerJoinedCount: UInt64 = 0
    /// Metadata-only controller tests have no package on disk. Their synthetic
    /// fingerprint remains revalidatable without weakening production loads.
    @ObservationIgnored private var simulatesModelContinuityForTesting = false
    /// Counts concrete GGUF / full-history MLX stream starts, not preflight,
    /// metrics resets, native ChatSession calls, or substituted DEBUG streams.
    /// Cumulative for the engine lifetime; never persisted or sent anywhere.
    @ObservationIgnored private(set) var _generationStreamStartCountForTesting = 0
    @ObservationIgnored private var hasStartedGenerationForTokenizerObservation = false
    @ObservationIgnored private var hasInstalledTokenizerObservation = false
#endif
#if DEBUG
    /// Test-only MLX pass producer. This mirrors the structured Qwen boundary
    /// without allocating Metal buffers or loading model weights.
    @ObservationIgnored private var mlxFullHistoryTestingStream:
        MLXFullHistoryTestingStream?
    @ObservationIgnored private var mlxFullHistoryTestingRenderedSuffix: String?
    @ObservationIgnored private var mlxFullHistoryTestingPreflight: MLXFullHistoryTestingPreflight?
    @ObservationIgnored private var mlxFullHistoryTestingRawTokenCount: (@Sendable (String) -> Int?)?
    @ObservationIgnored private var realMLXAgentPassObserverForTesting:
        RealMLXAgentPassObserverForTesting?
    /// Narrow test-only substitute for the concrete llama runtime. It exists
    /// solely so controller tests can exercise bounded GGUF orchestration
    /// without loading model weights or opening the network.
    @ObservationIgnored private var ggufTestingStream: GGUFTestingStream?
    @ObservationIgnored private var ggufTestingPromptFamily: GGUFPromptFamily?
    @ObservationIgnored private var ggufTestingPreflight: GGUFTestingPreflight?
#endif

    var lastTokensPerSecond: Double = 0 {
        didSet { updateGenerationSpeedSample() }
    }
    @ObservationIgnored private(set) var liveGenerationTokenProgress = GenerationTokenProgress()
    @ObservationIgnored private(set) var livePromptProcessingProgress = PromptProcessingProgress()
    @ObservationIgnored private(set) var liveExternalGenerationProgress = ExternalMLXEngine.GenerationProgress()

    func agentActivityReader(for threadID: UUID?) -> GenerationTokenProgress.Reader? {
        // A pass can replace its handles without changing the activity/phase.
        _ = agentActivityRevision
        guard phase == .generating, let pass = inspectionPass,
              pass.recorder === contextInspection,
              pass.recorder.threadID == threadID else { return nil }
        return .init(tokens: isExternalMLXLoaded ? liveExternalGenerationProgress.activity : liveGenerationTokenProgress,
            prompt: livePromptProcessingProgress)
    }

    private(set) var generationSpeedSample: GenerationSpeedSample?
    @ObservationIgnored private var generationSpeedExpiry: Task<Void, Never>?

    func promptProcessingPercentage(for threadID: UUID?) -> Int? {
        guard let pass = inspectionPass, pass.recorder === contextInspection,
              pass.recorder.threadID == threadID else { return nil }
        return livePromptProcessingProgress.percentage
    }

    func generationSpeed(for threadID: UUID?, now: TimeInterval = ProcessInfo.processInfo.systemUptime) -> Double? {
        guard phase == .generating, let sample = generationSpeedSample,
              sample.threadID == threadID, sample.passID == inspectionPass?.id,
              sample.runID == contextInspection?.runID,
              now >= sample.measuredAtUptime,
              now - sample.measuredAtUptime <= GenerationSpeedSample.maximumAge else { return nil }
        return sample.tokensPerSecond
    }

    private func updateGenerationSpeedSample() {
        generationSpeedExpiry?.cancel()
        generationSpeedExpiry = nil
        guard lastTokensPerSecond.isFinite, lastTokensPerSecond > 0,
              let pass = inspectionPass, pass.recorder === contextInspection else {
            generationSpeedSample = nil
            return
        }
        let owner = pass.recorder
        let sample = GenerationSpeedSample(runID: owner.runID, threadID: owner.threadID, passID: pass.id,
            measuredAtUptime: ProcessInfo.processInfo.systemUptime, tokensPerSecond: lastTokensPerSecond)
        generationSpeedSample = sample
        generationSpeedExpiry = Task { @MainActor [weak self] in
            do { try await Task.sleep(for: .seconds(GenerationSpeedSample.maximumAge)) }
            catch { return }
            guard let self, self.generationSpeedSample == sample else { return }
            self.generationSpeedSample = nil
            self.generationSpeedExpiry = nil
        }
    }
    var errorMessage: String?
    private(set) var systemMemoryUsedBytes: UInt64 =
        SystemMemoryMetrics.usedPhysicalBytes() ?? 0

    var systemMemoryUsedGB: Double {
        Double(systemMemoryUsedBytes) / 1_073_741_824
    }

    func refreshSystemMemory() {
        externalProcessMemoryBytes = externalSession?.residentMemoryBytes ?? 0
        peakExternalProcessMemoryBytes = max(peakExternalProcessMemoryBytes, externalProcessMemoryBytes)
        guard let current = SystemMemoryMetrics.usedPhysicalBytes() else { return }
        systemMemoryUsedBytes = current
    }

    var isModelLoaded: Bool {
#if DEBUG
        container != nil || ggufRuntime != nil || isExternalMLXLoaded || simulatesLoadedContainerForTesting
#else
        container != nil || ggufRuntime != nil || isExternalMLXLoaded
#endif
    }

    var isGGUFLoaded: Bool {
#if DEBUG
        ggufRuntime != nil || ggufTestingStream != nil
#else
        ggufRuntime != nil
#endif
    }

    /// The window every budget, admission and compaction decision counts
    /// against: the loaded model's window, lowered to the running chat's own
    /// bound when it has one.
    var effectiveContextTokens: Int? {
        loadedContextWindowTokens.map { Self.cappedContext($0, cap: contextCapTokens) }
    }

    /// The running chat's upper bound for the window (`ChatThread.contextCapTokens`),
    /// set when its run starts; 0 leaves the loaded window as it is. A bound
    /// only lowers the window, so it needs no reload and no memory question.
    var contextCapTokens = 0

    /// Prefer managed or allocated GGUF context limits over package metadata.
    /// Admission and UI must not assume the advertised GGUF window is allocatable.
    var loadedContextWindowTokens: Int? {
        if let loadedMemoryContextTokens { return loadedMemoryContextTokens }
        if isExternalMLXLoaded { return loadedModel.map { ModelLoadMemory.maximumContext(model: $0) } ?? 8192 }
        return managedMemoryLease?.plan.input.maximumSequenceTokens ?? loadedGGUFContextTokens ?? loadedModel?.contextLength
    }

    /// The loaded model's real window for its row, with the window its GGUF
    /// load asked for (G1: one number, and why it is smaller).
    var loadedModelContext: LoadedModelContext? {
        guard loadedModel != nil, let window = loadedContextWindowTokens else { return nil }
        return LoadedModelContext(window: window, requested: loadedGGUFRequestedContextTokens,
                                  limitedByGPU: ggufRuntime?.contextSizing.limitedByGPU == true)
    }

    /// A chat's bound applied to a window: never above the window, and never
    /// below the smallest context the app loads a model with.
    nonisolated static func cappedContext(_ window: Int, cap: Int) -> Int {
        guard cap > 0, cap < window else { return window }
        return max(cap, min(window, ModelLoadMemory.minimumContextTokens))
    }

    /// The bounds a chat may choose for a model's window: the steps below it.
    nonisolated static func contextCapChoices(window: Int?, selected: Int) -> [Int] {
        // An unknown window offers the steps every model ceiling reaches.
        let steps = ModelLoadMemory.contextSteps.filter { step in
            window.map { step < $0 } ?? (step <= ModelLoadMemory.standardContextCeilingTokens)
        }
        return Array(Set(steps + (selected > 0 ? [selected] : []))).sorted(by: >)
    }

    var usesNativeHarmonyTools: Bool { ggufRuntime?.usesHarmonyProtocol == true }

    func hasNativeHarmonyTokenizer() async -> Bool {
        guard let container else { return false }
        return await container.perform { HarmonyToolProtocol.supports(tokenizer: $0.tokenizer) }
    }

    var usesNativeGemmaTools: Bool {
#if DEBUG
        if ggufTestingStream != nil { return ggufTestingPromptFamily == .gemmaTools }
#endif
        return ggufRuntime?.promptFamily == .gemmaTools
    }

    func usesStrictGemmaToolReader(tools: [ToolSpec]) -> Bool {
        !isGGUFLoaded && !isExternalMLXLoaded
            && MLXToolCallFormatPolicy.usesStrictGemmaReader(architecture: loadedModel?.architecture)
    }

    /// Centralizes runtime capabilities in `ModelRuntimeProvider`.
    var provider: ModelRuntimeProvider? {
        // Key capabilities to loaded-model metadata, not container residency;
        // metadata-only fixtures also depend on this.
        guard let loadedModel else { return nil }
        return ModelRuntimeProvider(
            format: isGGUFLoaded ? .gguf : .mlx,
            packageFormat: loadedModel.packageFormat,
            kind: loadedModel.kind,
            capabilities: loadedModel.runtimeCapabilities,
            promptFamily: ggufRuntime?.promptFamily,
            externalMLX: isExternalMLXLoaded,
            externalBindingDigest: loadedModel.externalEngine?.agentBindingDigest
        )
    }

    var supportsTemplateReasoningEffort: Bool {
        provider?.supportsTemplateReasoningEffort ?? false
    }

    func agentReasoningBudget(thinkingEnabled: Bool, reasoningStrength: ReasoningStrength) -> Int? {
        ReasoningBudgetPolicy.agentTokens(thinkingEnabled: thinkingEnabled,
            level: reasoningStrength, provider: provider)
    }

    /// One thought of a Chat reply with the loaded model (D3).
    func chatReasoningBudget(thinkingEnabled: Bool, reasoningStrength: ReasoningStrength) -> Int? {
        ReasoningBudgetPolicy.chatTokens(thinkingEnabled: thinkingEnabled, level: reasoningStrength, provider: provider)
    }

    var templateDeclaresThinkingSwitch: Bool {
        provider?.templateDeclaresThinkingSwitch ?? true
    }

    /// The reasoning vocabulary the loaded model's own template enumerates.
    /// `ThinkingModePolicy` maps the app's fixed scale onto exactly this set,
    /// so a template that has no `high` never receives one.
    var declaredReasoningStrengths: [ReasoningStrength] {
        provider?.declaredReasoningStrengths ?? []
    }

    /// Qwen 3.5-family templates inspect the full conversation to locate the
    /// user query before rendering a tool result. mlx-swift-lm's native
    /// ChatSession continuation sends only the new tool message once the KV
    /// cache already contains the query, which makes those templates throw
    /// `No user query found in messages.`. Re-prefill full structured history
    /// for each tool pass instead of modifying the model's template in place.
    var requiresFullHistoryToolContinuation: Bool {
        Self.requiresFullHistoryToolContinuation(
            architecture: loadedModel?.architecture,
            isGGUF: isGGUFLoaded
        )
    }

    /// A runtime allocation guard, deliberately distinct from the model's
    /// advertised context length shown in the toolbar.
    var maximumSafePrefillTokens: Int? {
        MLXPromptSafetyPolicy.maximumPrefillTokens(
            architecture: loadedModel?.architecture,
            modelKind: loadedModel?.kind,
            isGGUF: isGGUFLoaded
        )
    }

    /// Applies architecture-specific prompt evaluation policy without changing
    /// the user's sampling or output settings. Qwen 3.5/3.6 uses the upstream
    /// windowed prefill implementation instead of one monolithic Metal graph.
    func parametersApplyingRuntimePrefillPolicy(
        _ parameters: GenerateParameters
    ) -> GenerateParameters {
        MLXPromptSafetyPolicy.runtimeParameters(parameters, architecture: loadedModel?.architecture,
                                                isGGUF: isGGUFLoaded)
    }

    static func requiresFullHistoryToolContinuation(
        architecture: String?,
        isGGUF: Bool
    ) -> Bool {
        !isGGUF && ["qwen3_5", "prism_hadamard_qwen35"].contains(architecture ?? "")
    }

#if DEBUG
    var _runtimeModelPackageURLForTesting: URL? {
        runtimeModelPackageLease?.directory
    }
#endif

    init(
        packageProbe: @escaping PackageProbe = { directory in
            try await ModelPackageProbe.probe(at: directory)
        },
        modelLoader: @escaping ModelLoader = { inspection in
            try await RuntimeModelPackageAdapter.load(
                inspection: inspection,
                tokenizerLoader: LocalTokenizerLoader()
            )
        },
        managedMemoryBridge: ManagedModelMemoryBridge? = nil
    ) {
        self.managedMemoryBridge = managedMemoryBridge
        self.packageProbe = packageProbe
        self.modelLoader = modelLoader
    }

    /// Re-seals the resident model's source package without reloading it or
    /// running inference. Resume callers use this immediately before freezing
    /// a capability manifest so a package changed after load cannot inherit
    /// the resident runtime's original identity. This is a point-in-time seal,
    /// not an immutable lease over live/memory-mapped weight bytes; structured
    /// inference boundaries revalidate again after intervening external work.
    func revalidateLoadedModelContinuity() async throws -> String {
        guard isModelLoaded, let model = loadedModel else {
            throw LoadedModelContinuityError.modelNotLoaded
        }
        guard let expected = loadedModelContinuityFingerprint,
              StableDigest.isSHA256Digest(expected)
        else {
            throw LoadedModelContinuityError.identityUnavailable
        }
#if DEBUG
        if simulatesModelContinuityForTesting {
            return expected
        }
#endif
        guard activeModelContinuitySeal == nil else {
            throw LoadedModelContinuityError.validationAlreadyInProgress
        }

        let revision = lifecycleRevision
        guard model.sourceURL.standardizedFileURL.path == model.id else {
            throw LoadedModelContinuityError.packageChanged
        }
        if let binding = model.externalEngine {
            try binding.validateSelection()
            guard binding.isAuthorized,
                  case .installed(let observed) = await ExternalMLXEngine.status(of: binding.layout),
                  observed == binding.description else { throw LoadedModelContinuityError.packageChanged }
            try Task.checkCancellation()
            guard revision == lifecycleRevision, loadedModel?.externalEngine == binding else {
                throw LoadedModelContinuityError.lifecycleChanged
            }
        }
        let inspection = Self.continuityInspection(for: model)
        let observed = await modelContinuityFingerprint(
            for: inspection,
            revision: revision
        )
        try Task.checkCancellation()
        guard revision == lifecycleRevision,
              loadedModel?.id == model.id,
              loadedModelContinuityFingerprint == expected
        else {
            throw LoadedModelContinuityError.lifecycleChanged
        }
        guard let observed,
              StableDigest.isSHA256Digest(observed)
        else {
            throw LoadedModelContinuityError.identityUnavailable
        }
        guard observed == expected else {
            throw LoadedModelContinuityError.packageChanged
        }
        return observed
    }

    // MARK: - Load / unload

    @discardableResult
    func load(_ model: DiscoveredModel, from directory: URL,
              memoryConfirmation: ModelLoadMemory.Confirmation? = nil) async -> Bool {
        // Shared loads cannot overlap an older outer load frame which may
        // still retain a native result after its worker has joined.
        if managedMemoryBridge?.isAccountedModelMode == true, activeModelLoadCallCount > 0 { return false }
        if managedReleaseInFlight { return false }
        activeModelLoadCallCount += 1
        let loadStarted = ContinuousClock.now
        let alreadyLoaded = isModelLoaded
        if !alreadyLoaded { lastModelLoadSeconds = nil }
        LocalLifecycleJournal.shared.record(.modelLoadStarted)
        let result = await performModelLoad(model, from: directory, memoryConfirmation: memoryConfirmation)
        LocalLifecycleJournal.shared.record(result ? .modelLoadSucceeded : .modelLoadFailed)
        if result, !alreadyLoaded { lastModelLoadSeconds = ContextInspectionRecorder.seconds(loadStarted.duration(to: .now)) }
        activeModelLoadCallCount -= 1
        if !result, activeModelLoadCallCount == 0, !isModelLoaded, phase == .loading {
            phase = .idle
        }
        // performModelLoad's task-result/container locals are now destroyed.
        if result, let lease = managedMemoryLease,
           let weights = managedLoadedWeightBytes,
           loadedModel?.id == lease.residency.model.identifier {
            do {
                try managedMemoryBridge?.completeLoadAfterJoin(lease, measuredWeightBytes: weights)
                managedLoadedWeightBytes = nil
            } catch {
                errorMessage = error.localizedDescription
                await unload()
                return false
            }
        }
        await releaseManagedReservationIfFullyJoined()
        return result
    }

    private func performModelLoad(_ model: DiscoveredModel, from directory: URL,
                                  memoryConfirmation: ModelLoadMemory.Confirmation?) async -> Bool {
        guard !Task.isCancelled else { return false }

        // Replacing a live MLX container is deliberately an explicit two-step
        // operation: unload, then load. Reject before touching lifecycle state so
        // a bad replacement cannot cancel generation or discard a working model.
        if isModelLoaded {
            guard loadedModel?.hasSameRuntime(as: model) != true else { return true }
            errorMessage = Self.replacementRequiresExplicitUnload
            return false
        }

        // Fence the request before the first suspension. A newer load or unload
        // cancels the owned work and makes every older continuation stale.
        lifecycleRevision &+= 1
#if DEBUG
        realCompactPreparedInputObserverForTesting?.invalidate()
#endif
        let revision = lifecycleRevision
        let joinedPreviousWork = await cancelAndJoinActiveWork()
        guard joinedPreviousWork else { return false }
        if revision == lifecycleRevision, phase == .loading, container == nil {
            phase = .idle
        }
        guard revision == lifecycleRevision, !Task.isCancelled else { return false }

        defer {
            if activePreflight?.revision == revision {
                activePreflight = nil
            }
            if activeModelContinuitySeal?.revision == revision {
                activeModelContinuitySeal = nil
            }
            if activeModelLoad?.revision == revision {
                activeModelLoad = nil
            }
            if activeGGUFLoad?.revision == revision {
                activeGGUFLoad = nil
            }
        }

        let inspection: ModelPackageInspection
        do {
            let packageProbe = self.packageProbe
            let probeTask = Task.detached(priority: .userInitiated) {
                try await LLMEngineLifecycleContext.$current.withValue(
                    LLMEngineLifecycleWork(revision: revision, kind: .preflight)
                ) {
                    try await packageProbe(directory)
                }
            }
            activePreflight = (revision, probeTask)
            inspection = try await withTaskCancellationHandler(
                operation: { try await probeTask.value },
                onCancel: { probeTask.cancel() }
            )
            try Task.checkCancellation()
            guard revision == lifecycleRevision else { return false }
        } catch is CancellationError {
            return false
        } catch {
            guard revision == lifecycleRevision else { return false }
            guard !Task.isCancelled else { return false }
            errorMessage = String(localized: "Model preflight failed: \(error.localizedDescription)")
            return false
        }

        guard revision == lifecycleRevision else { return false }
        let currentCanonicalURL = directory.standardizedFileURL.resolvingSymlinksInPath()
        guard inspection.canonicalURL.path == model.id,
              currentCanonicalURL.path == inspection.canonicalURL.path
        else {
            errorMessage = ModelIncompatibilityReason.packageIdentityChanged.errorDescription
            return false
        }
        let external = model.externalEngine
        guard external?.isAuthorized ?? inspection.isLoadable else {
            errorMessage = String(localized: "Model package is incompatible: \(inspection.incompatibilityDescription)")
            return false
        }
        let sealedModelContinuityFingerprint = await modelContinuityFingerprint(
            for: inspection,
            revision: revision
        )
        guard !Task.isCancelled, revision == lifecycleRevision else {
            return false
        }
        guard let sealedModelContinuityFingerprint
        else {
            errorMessage = String(localized: "Model package identity could not be sealed safely.")
            return false
        }
        if let external {
            guard external.isAuthorized, external.packageFingerprint == sealedModelContinuityFingerprint,
                  managedMemoryBridge?.isAccountedModelMode != true,
                  case .installed(let description) = await ExternalMLXEngine.status(of: external.layout),
                  description == external.description,
                  let candidate = ExternalMLXEngine.chatBinding(for: model.refreshed(with: inspection),
                    layout: external.layout, description: description),
                  candidate.packageFingerprint == external.packageFingerprint,
                  candidate.customCodeFile == external.customCodeFile,
                  candidate.agent == external.agent else {
                errorMessage = String(localized: "The model package or engine changed. Select the model again.")
                return false
            }
        }
        var loadMemory = (physical: HostMemory.physicalBytes, used: SystemMemoryMetrics.usedPhysicalBytes())
#if DEBUG
        if let injected = loadMemoryForTesting { loadMemory = injected }
#endif
        let memoryPlan: ModelLoadMemory.LoadPlan?
        do {
            memoryPlan = managedMemoryBridge?.isAccountedModelMode == true ? nil
                : try await ModelLoadMemory.plan(model: model.refreshed(with: inspection), confirmation: memoryConfirmation,
                    physical: loadMemory.physical,
                    used: ModelLoadMemory.usedExcluding(replacedWeights: loadedModel.map {
                        $0.preparedMetadata.residentWeightBytes($0.sizeBytes)
                    }, used: loadMemory.used))
        } catch is CancellationError { return false }
        catch { errorMessage = error.localizedDescription; return false }
        guard !Task.isCancelled, revision == lifecycleRevision else { return false }
        // Preflight is intentionally completed before the current model is released.
        // Heavy loading stays single-model to avoid doubling MLX memory usage.
        guard !Task.isCancelled, revision == lifecycleRevision else { return false }
        activePreflight = nil
        await drainActiveGenerationSession()
        await drainActiveMLXFullHistoryGeneration(cancel: true)
        guard await drainActiveGGUFGeneration() else { return false }
        guard !Task.isCancelled, revision == lifecycleRevision else { return false }
#if DEBUG
        await clearRealCompactPreparedInputObserverAfterJoinForTesting()
        guard !Task.isCancelled, revision == lifecycleRevision else { return false }
#endif
        releaseCurrentModel()
        loadedTemplateDeclaresPreserveThinking = ExternalAgentProtocol.templateSource(at: inspection.canonicalURL)?
            .contains("preserve_thinking") == true
        phase = .loading
        errorMessage = nil

        do {
            try Task.checkCancellation()
            guard managedMemoryLease == nil else { throw ManagedModelMemoryError.staleLease }
            let lease = try await managedMemoryBridge?.prepare(inspection: inspection,
                fingerprint: sealedModelContinuityFingerprint, engineID: managedEngineID)
            managedMemoryLease = lease
            guard !Task.isCancelled, revision == lifecycleRevision else { return false }
            // A fresh seal follows shared ticket admission's suspension.
            if lease != nil {
                let resealed = await modelContinuityFingerprint(for: inspection, revision: revision)
                try Task.checkCancellation()
                guard revision == lifecycleRevision else { return false }
                guard resealed == sealedModelContinuityFingerprint else {
                    throw ModelContinuitySealError.changedDuringLoad
                }
            }
            Memory.cacheLimit = lease == nil ? MLXBufferCachePolicy.limitBytes()
                : (managedMemoryBridge?.sharedCacheLimitBytes ?? 0)
            try await waitForResourceAdmission()
            guard !Task.isCancelled, revision == lifecycleRevision else { return false }
            // Every backend, including unmanaged Chat and external engines,
            // rebinds the prepared snapshot after confirmation/admission waits.
            let allocationFingerprint = await modelContinuityFingerprint(for: inspection, revision: revision)
            try Task.checkCancellation()
            guard revision == lifecycleRevision else { return false }
            guard allocationFingerprint == sealedModelContinuityFingerprint else {
                throw ModelContinuitySealError.changedDuringLoad
            }
            // Admission may suspend. Always measure again at the allocation boundary.
            loadMemory = (physical: HostMemory.physicalBytes, used: SystemMemoryMetrics.usedPhysicalBytes())
#if DEBUG
            if let injected = loadMemoryForTesting { loadMemory = injected }
#endif
            try memoryPlan?.validateFreshHeadroom(model: model.refreshed(with: inspection),
                physical: loadMemory.physical, used: loadMemory.used)
            if let lease { try managedMemoryBridge?.beginNativeLoad(lease) }
            if let external {
                // The external allocator is outside MLX Swift's counters. Reserve
                // conservatively against system usage (which already includes all
                // child RSS), and track its observed residency after loading.
                let session = try ExternalMLXEngine.Session.start(in: external.layout)
                externalSession = session
                peakExternalProcessMemoryBytes = 0
                let task = Task { try await session.load(package: inspection.canonicalURL,
                    allowCustomCode: external.customCodeFile != nil && external.confirmed) }
                activeExternalLoad = task
                do {
                    _ = try await withTaskCancellationHandler(operation: { try await task.value },
                        onCancel: { task.cancel() })
                    try Task.checkCancellation()
                    let final = await modelContinuityFingerprint(for: inspection, revision: revision)
                    guard revision == lifecycleRevision, !Task.isCancelled else { throw CancellationError() }
                    guard final == sealedModelContinuityFingerprint else { throw ModelContinuitySealError.changedDuringLoad }
                    let mtpCapability = try? await inspectMTPCapability(package: inspection.canonicalURL, revision: revision)
                    try Task.checkCancellation()
                    guard revision == lifecycleRevision else { return false }
                    externalReasoningFields = ToolTurnReasoningCarrier.fields(in:
                        ExternalAgentProtocol.templateSource(at: inspection.canonicalURL))
                    loadedModel = model.refreshed(with: inspection)
                    loadedMTPCapability = mtpCapability
                    loadedDefaultToolProtocol = DefaultToolProtocol.selected(for: model)
                    loadedMemoryContextTokens = memoryPlan?.context
                    loadedWithMemoryOvercommit = memoryPlan?.overcommit ?? false
                    loadedModelContinuityFingerprint = sealedModelContinuityFingerprint
                    activeExternalLoad = nil
                    lastExternalShutdownReason = nil
                    refreshSystemMemory()
                    phase = .ready
                    return true
                } catch {
                    await session.shutdown()
                    if externalSession === session { externalSession = nil; activeExternalLoad = nil }
                    throw error
                }
            }
            if inspection.format == .gguf {
                let storedGGUFContext = UserDefaults.standard.integer(
                    forKey: GGUFContextPreference.key
                )
                let requestedGGUFContext = managedMemoryLease?.plan.input.maximumSequenceTokens
                    ?? memoryPlan?.context ?? (storedGGUFContext > 0 ? storedGGUFContext : nil)
                let managedInput = managedMemoryLease?.plan.input
                let maximumKVBytes = managedMemoryLease?.plan.maximumKVBytes
                let chosenContext = ModelLoadMemory.selectedContext(model: model.refreshed(with: inspection))
                let loadCancellation = GGUFLoadCancellation()
                let loadTask = Task.detached(priority: .userInitiated) {
                    try await withTaskCancellationHandler {
                      try LLMEngineLifecycleContext.$current.withValue(
                        LLMEngineLifecycleWork(revision: revision, kind: .modelLoad)
                    ) {
                        let loaded = try GGUFRuntime.load(
                            from: inspection.canonicalURL,
                            requestedContextTokens: requestedGGUFContext,
                            maximumKVBytes: maximumKVBytes,
                            managedInputBudget: managedInput,
                            memoryPolicy: memoryPlan?.policy,
                            allowMemoryOvercommit: memoryPlan?.overcommit ?? false,
                            speculativeDecoding: AppSettings.speculativeDecoding,
                            cancellation: loadCancellation
                        )
                        try Task.checkCancellation()
                        return loaded
                      }
                    } onCancel: {
                        loadCancellation.cancel()
                    }
                }
                activeGGUFLoad = (revision, loadTask)
                let loaded = try await withTaskCancellationHandler(
                    operation: { try await loadTask.value },
                    onCancel: { loadTask.cancel() }
                )
                try Task.checkCancellation()
                guard revision == lifecycleRevision else { return false }
                let finalFingerprint = await modelContinuityFingerprint(
                    for: inspection,
                    revision: revision
                )
                try Task.checkCancellation()
                guard revision == lifecycleRevision else { return false }
                guard finalFingerprint == sealedModelContinuityFingerprint
                else {
                    throw ModelContinuitySealError.changedDuringLoad
                }
                managedLoadedWeightBytes = managedMemoryLease == nil ? nil : loaded.loadedWeightBytes
                ggufRuntime = loaded
                loadedGGUFContextTokens = loaded.configuredContextTokens
                loadedGGUFRequestedContextTokens = chosenContext
                loadedModel = model.refreshed(with: inspection)
                loadedDefaultToolProtocol = DefaultToolProtocol.selected(for: model)
                loadedModelContinuityFingerprint = sealedModelContinuityFingerprint
                phase = .ready
                return true
            }
            let modelLoader = self.modelLoader
            let loadTask = Task(priority: .userInitiated) {
                try await LLMEngineLifecycleContext.$current.withValue(
                    LLMEngineLifecycleWork(revision: revision, kind: .modelLoad)
                ) {
                    // The estimate assumed the same table storage.
                    let loaded = try await Qwen4ExpRuntime.$ngramTableStorage.withValue(MLXDiskBackedTables.runtimeStorage) {
                        try await modelLoader(inspection)
                    }
                    try Task.checkCancellation()
                    return loaded
                }
            }
            activeModelLoad = (revision, loadTask)
            let loaded = try await withTaskCancellationHandler(
                operation: { try await loadTask.value },
                onCancel: { loadTask.cancel() }
            )
            try Task.checkCancellation()
            guard revision == lifecycleRevision else { return false }
            let finalFingerprint = await modelContinuityFingerprint(
                for: inspection,
                revision: revision
            )
            try Task.checkCancellation()
            guard revision == lifecycleRevision else { return false }
            guard finalFingerprint == sealedModelContinuityFingerprint
            else {
                throw ModelContinuitySealError.changedDuringLoad
            }
#if DEBUG
            let hasRuntimeContainer = loaded.container != nil || loaded.simulatesLoadedContainerForTesting
#else
            let hasRuntimeContainer = loaded.container != nil
#endif
            guard hasRuntimeContainer else {
                throw ModelContinuitySealError.missingRuntimeContainer
            }
            if let lease = managedMemoryLease, let bridge = managedMemoryBridge {
                guard let actual = loaded.container else { throw ManagedModelMemoryError.modelBudgetUnavailable }
                let inputLease = lease.input
                await actual.update { context in
                    context.processor = ManagedModelInputProcessor(base: context.processor, lease: inputLease,
                        beforePrepare: { try await bridge.beginPreparation(lease) },
                        afterPrepare: { await bridge.endPreparation(lease) })
                }
                let weightBytes = await actual.perform { context in
                    context.model.parameters().flattened().reduce(UInt64(0)) { total, entry in
                        total + UInt64(entry.1.nbytes)
                    }
                }
                try Task.checkCancellation()
                guard revision == lifecycleRevision else { return false }
                managedLoadedWeightBytes = weightBytes
            }
            var mtpRuntimeLoaded = false
            var diskBackedParameterBytes: Int?
            if let actual = loaded.container {
                let nativeCapabilities = await actual.perform { context in
                    func hasQuantizableAttention(_ cache: KVCache) -> Bool {
                        if let list = cache as? CacheList {
                            return MLXPromptCheckpointPolicy.children(of: list).contains(where: hasQuantizableAttention)
                        }
                        return cache is KVCacheSimple
                    }
                    // Inspect the package's actual cache implementations. The
                    // SDK quantizes plain attention, including hybrid leaves.
                    return (quantization: context.model.newCache(parameters: nil).contains(where: hasQuantizableAttention),
                            mtp: (context.model as? any HybridMTPModel)?.hasMTPHead == true,
                            diskBacked: (context.model as? any DiskBackedParametersModel)?.diskBackedParameterBytes)
                }
                try Task.checkCancellation()
                guard revision == lifecycleRevision else { return false }
                supports8BitKVCache = nativeCapabilities.quantization
                    && !MLXPromptSafetyPolicy.keepsUnquantizedKVCache(architecture: model.architecture)
                mtpRuntimeLoaded = nativeCapabilities.mtp
                diskBackedParameterBytes = nativeCapabilities.diskBacked
            }
            var mtpCapability = try? await inspectMTPCapability(package: inspection.canonicalURL, revision: revision)
            mtpCapability?.runtimeLoaded = mtpRuntimeLoaded
            try Task.checkCancellation()
            guard revision == lifecycleRevision else { return false }
            container = loaded.container
            runtimeModelPackageLease = loaded.packageLease
#if DEBUG
            simulatesLoadedContainerForTesting =
                loaded.simulatesLoadedContainerForTesting
#endif
            loadedModel = model.refreshed(with: inspection, diskBackedParameterBytes: diskBackedParameterBytes)
            loadedKeepsParametersOnDisk = (diskBackedParameterBytes ?? 0) > 0
            loadedDefaultToolProtocol = DefaultToolProtocol.selected(for: model)
            loadedMemoryContextTokens = memoryPlan?.context
            loadedWithMemoryOvercommit = memoryPlan?.overcommit ?? false
            loadedModelContinuityFingerprint = sealedModelContinuityFingerprint
            loadedMTPCapability = mtpCapability
            phase = .ready
            return true
        } catch is CancellationError {
            guard revision == lifecycleRevision else { return false }
            errorMessage = nil
            phase = .idle
            clearOwnedModelCache()
            return false
        } catch {
            guard revision == lifecycleRevision else { return false }
            if Task.isCancelled {
                errorMessage = nil
                phase = .idle
                clearOwnedModelCache()
                return false
            }
            errorMessage = String(localized: "Failed to load model: \(error.localizedDescription)")
            phase = .idle
            clearOwnedModelCache()
            return false
        }
    }

    private func inspectMTPCapability(package: URL, revision: UInt64) async throws -> MTPPackageCapability {
        try Task.checkCancellation()
        guard revision == lifecycleRevision else { throw CancellationError() }
        let task = Task { try await MTPPackageCapability.inspectInBackground(package: package) }
        activeMTPInspection = (revision, task)
        defer { if activeMTPInspection?.revision == revision { activeMTPInspection = nil } }
        return try await withTaskCancellationHandler {
            try await task.value
        } onCancel: { task.cancel() }
    }

    func unload() async {
        cancelContextDiagnostics()
        LocalLifecycleJournal.shared.record(.modelUnloadRequested)
        let revision = beginUnload()
        await completeUnload(revision: revision)
        await releaseManagedReservationIfFullyJoined()
    }

    private func beginUnload() -> UInt64 {
        managedMemoryLease?.input.invalidate()
        lifecycleRevision &+= 1
#if DEBUG
        realCompactPreparedInputObserverForTesting?.invalidate()
#endif
        activePreflight?.task.cancel()
        activeModelContinuitySeal?.task.cancel()
        activeModelLoad?.task.cancel()
        activeGGUFLoad?.task.cancel()
        activeMTPInspection?.task.cancel()
        activeExternalLoad?.cancel()
        activeExternalGeneration?.task.cancel()
        return lifecycleRevision
    }

    private func completeUnload(revision: UInt64) async {
        activeGGUFModelReleaseCount += 1
        defer { activeGGUFModelReleaseCount -= 1 }
        let joinedActiveWork = await cancelAndJoinActiveWork()
        guard revision == lifecycleRevision else { return }
        guard joinedActiveWork else {
            Task { @MainActor [weak self] in
                await GGUFBridgeTaskContext.$identifier.withValue(nil) {
                    await LLMEngineLifecycleContext.$current.withValue(nil) {
                      await ManagedMLXPreparationContext.$identifier.withValue(nil) {
                        guard let self else { return }
                        self.activeGGUFModelReleaseCount += 1
                        defer { self.activeGGUFModelReleaseCount -= 1 }
                        let joinedDeferredWork = await self.cancelAndJoinActiveWork()
                        guard joinedDeferredWork,
                              revision == self.lifecycleRevision
                        else { return }
                        await self.drainActiveGenerationSession()
                        await self.drainActiveMLXFullHistoryGeneration(cancel: true)
                        guard await self.drainActiveGGUFGeneration() else { return }
                        await self.waitForSessionInvalidation()
                        guard revision == self.lifecycleRevision else { return }
#if DEBUG
                        await self.clearRealCompactPreparedInputObserverAfterJoinForTesting()
                        guard revision == self.lifecycleRevision else { return }
#endif
                        self.releaseCurrentModel()
                      }
                    }
                }
                await self?.releaseManagedReservationIfFullyJoined()
            }
            return
        }
        await drainActiveGenerationSession()
        await drainActiveMLXFullHistoryGeneration(cancel: true)
        guard await drainActiveGGUFGeneration() else { return }
        await waitForSessionInvalidation()
        guard revision == lifecycleRevision else { return }
#if DEBUG
        await clearRealCompactPreparedInputObserverAfterJoinForTesting()
        guard revision == lifecycleRevision else { return }
#endif
        releaseCurrentModel()
    }

    /// Takes one stable snapshot so re-entrant lifecycle calls never await a
    /// newly installed task. A worker reports a self-join to its caller, which
    /// can defer release until that worker exits without creating a cycle.
    private func cancelAndJoinActiveWork() async -> Bool {
        let managedPreparation = activeManagedMLXPreparation
        let preflight = activePreflight
        let continuitySeal = activeModelContinuitySeal
        let modelLoad = activeModelLoad
        let ggufLoad = activeGGUFLoad
        let mtpInspection = activeMTPInspection
        let externalLoad = activeExternalLoad
        let externalGeneration = activeExternalGeneration
        let external = externalSession
        externalLoad?.cancel()
        externalGeneration?.task.cancel()
        if let external { await external.shutdown() }
        _ = await externalLoad?.result
        await externalGeneration?.task.value
        if externalSession === external {
            externalSession = nil
            activeExternalLoad = nil
            activeExternalGeneration = nil
            externalProcessMemoryBytes = 0
        }
        let currentWork = LLMEngineLifecycleContext.current
        var joinedAllWork = true

        if let generation = activeGGUFGeneration,
           GGUFBridgeTaskContext.identifier == generation.id {
            generation.task.cancel()
            joinedAllWork = false
        }

        managedPreparation?.task.cancel()
        preflight?.task.cancel()
        continuitySeal?.task.cancel()
        modelLoad?.task.cancel()
        ggufLoad?.task.cancel()
        mtpInspection?.task.cancel()
        if let mtpInspection {
            _ = await mtpInspection.task.result
            if activeMTPInspection?.revision == mtpInspection.revision { activeMTPInspection = nil }
        }
        if let managedPreparation {
            if ManagedMLXPreparationContext.identifier == managedPreparation.id {
                joinedAllWork = false
            } else {
                _ = await managedPreparation.task.result
                if activeManagedMLXPreparation?.id == managedPreparation.id { activeManagedMLXPreparation = nil }
            }
        }
        if let preflight {
            let work = LLMEngineLifecycleWork(
                revision: preflight.revision,
                kind: .preflight
            )
            if currentWork != work {
                let drainTask: Task<Void, Never>
                if let activeLifecycleDrain, activeLifecycleDrain.work == work {
                    drainTask = activeLifecycleDrain.task
                } else {
                    let worker = preflight.task
                    drainTask = Task { _ = await worker.result }
                    activeLifecycleDrain = (work, drainTask)
                }
                await drainTask.value
                if activePreflight?.revision == preflight.revision {
                    activePreflight = nil
                }
                if activeLifecycleDrain?.work == work {
                    activeLifecycleDrain = nil
                }
            } else {
                joinedAllWork = false
            }
        }
        if let continuitySeal {
            let work = LLMEngineLifecycleWork(
                revision: continuitySeal.revision,
                kind: .continuitySeal
            )
            if currentWork != work {
                let drainTask: Task<Void, Never>
                if let activeLifecycleDrain, activeLifecycleDrain.work == work {
                    drainTask = activeLifecycleDrain.task
                } else {
                    let worker = continuitySeal.task
                    drainTask = Task { _ = await worker.result }
                    activeLifecycleDrain = (work, drainTask)
                }
                await drainTask.value
                if activeModelContinuitySeal?.revision == continuitySeal.revision {
                    activeModelContinuitySeal = nil
                }
                if activeLifecycleDrain?.work == work {
                    activeLifecycleDrain = nil
                }
            } else {
                joinedAllWork = false
            }
        }
        if let modelLoad {
            let work = LLMEngineLifecycleWork(
                revision: modelLoad.revision,
                kind: .modelLoad
            )
            if currentWork != work {
                let drainTask: Task<Void, Never>
                if let activeLifecycleDrain, activeLifecycleDrain.work == work {
                    drainTask = activeLifecycleDrain.task
                } else {
                    let worker = modelLoad.task
                    drainTask = Task { _ = await worker.result }
                    activeLifecycleDrain = (work, drainTask)
                }
                await drainTask.value
                if activeModelLoad?.revision == modelLoad.revision {
                    activeModelLoad = nil
                }
                if activeLifecycleDrain?.work == work {
                    activeLifecycleDrain = nil
                }
            } else {
                joinedAllWork = false
            }
        }
        if let ggufLoad {
            let work = LLMEngineLifecycleWork(
                revision: ggufLoad.revision,
                kind: .modelLoad
            )
            if currentWork != work {
                let worker = ggufLoad.task
                _ = await worker.result
                if activeGGUFLoad?.revision == ggufLoad.revision {
                    activeGGUFLoad = nil
                }
            } else {
                joinedAllWork = false
            }
        }
        return joinedAllWork
    }

    private func modelContinuityFingerprint(
        for inspection: ModelPackageInspection,
        revision: UInt64
    ) async -> String? {
        let work = LLMEngineLifecycleWork(
            revision: revision,
            kind: .continuitySeal
        )
        let worker = Task.detached(priority: .userInitiated) { () -> String? in
            LLMEngineLifecycleContext.$current.withValue(work) {
                guard !Task.isCancelled else { return nil }
                return Self.modelContinuityFingerprint(for: inspection)
            }
        }
        activeModelContinuitySeal = (revision, worker)
        let fingerprint = await withTaskCancellationHandler(
            operation: { await worker.value },
            onCancel: { worker.cancel() }
        )
        if activeModelContinuitySeal?.revision == revision {
            activeModelContinuitySeal = nil
        }
        return fingerprint
    }

    private var loadedDefaultToolProtocol = false
    var usesDefaultToolProtocol: Bool { false }
    private var loadedMemoryContextTokens: Int?
    /// The owner chose Load anyway for this load. Native adaptive admission
    /// removes its policy reserve but still checks the next real allocation.
    private(set) var loadedWithMemoryOvercommit = false
#if DEBUG
    /// An instance-scoped observation override; admission still uses the real policy.
    var loadMemoryForTesting: (physical: UInt64, used: UInt64?)?
    var externalPassMemoryForTesting: (physical: UInt64, used: UInt64?)?
#endif

    private func releaseCurrentModel() {
        cancelContextDiagnostics()
        liveGenerationTokenProgress.finish()
        livePromptProcessingProgress.finish()
        liveExternalGenerationProgress.finish()
        loadedMemoryContextTokens = nil
        loadedWithMemoryOvercommit = false
        loadedDefaultToolProtocol = false
        managedSessionIdentities.removeAll()
        chatSessions.removeAll()
        residentChatSessions.removeAll()
        residentChatActivity.invalidate(nil)
        chatSessionPolicySignatures.removeAll()
        folderSignatures.removeAll()
        memorySignatures.removeAll()
        workspaceInstructionSignatures.removeAll()
        workspaceSkillSignatures.removeAll()
        agentSession = nil
        activeGenerationSession = nil
        activeMLXFullHistoryGeneration?.cancel()
        activeMLXFullHistoryGeneration = nil
        invalidateAgentContinuations(nil)
        qwenContinuation = nil
        // The next model starts with nothing cached for any conversation.
        continuationLosses.removeAll()
        continuationLossesDropped.removeAll()
        agentEffectiveKVBits = nil
        lastQwenPassMetrics = nil
        settlePromptCost(publish: false)
        activeGGUFGeneration?.task.cancel()
        activeGGUFGeneration = nil
        activeModelContinuitySeal = nil
        container = nil
        supports8BitKVCache = false
        runtimeModelPackageLease = nil
        ggufRuntime = nil
        externalProcessMemoryBytes = 0
        loadedGGUFContextTokens = nil
        loadedGGUFRequestedContextTokens = nil
#if DEBUG
        mlxFullHistoryTestingStream = nil
        mlxFullHistoryTestingRenderedSuffix = nil
        mlxFullHistoryTestingPreflight = nil
        mlxFullHistoryTestingRawTokenCount = nil
        realMLXAgentPassObserverForTesting = nil
        realCompactPreparedInputObserverForTesting?.invalidate()
        realCompactPreparedInputObserverForTesting = nil
        ggufTestingStream = nil
        ggufTestingPromptFamily = nil
        ggufTestingPreflight = nil
        ggufNativeWorkerForTesting = nil
        simulatesModelContinuityForTesting = false
#endif
        loadedModelContinuityFingerprint = nil
        ggufPrefixCacheEpoch &+= 1
#if DEBUG
        simulatesLoadedContainerForTesting = false
#endif
        externalReasoningFields = []
        loadedTemplateDeclaresPreserveThinking = false
        loadedModel = nil
        loadedKeepsParametersOnDisk = false
        diskBackedParametersFailed = false
        loadedMTPCapability = nil
        phase = .idle
        lastTokensPerSecond = 0
        clearOwnedModelCache()
    }

    private func clearOwnedModelCache() {
        if let managedMemoryBridge { managedMemoryBridge.requestCacheClear() }
        else { Memory.clearCache() }
    }

    private func releaseManagedReservationIfFullyJoined() async {
        guard nativeLifecycleFullyReleased, !managedReleaseInFlight,
              let lease = managedMemoryLease, let bridge = managedMemoryBridge else { return }
        do {
            try bridge.finishGenerationAfterJoin(lease)
            managedReleaseInFlight = true
            defer { managedReleaseInFlight = false }
            try await bridge.releaseAfterNativeJoin(lease)
            managedMemoryLease = nil
            managedLoadedWeightBytes = nil
        } catch {
            // Retain the exact reservation after an incomplete producer join.
            errorMessage = error.localizedDescription
        }
    }

    private func validateManagedTextEntry(chat: ChatRuntimeIdentity?, outputTokens: Int?, hasTools: Bool = false,
                                          hasMedia: Bool = false, isAgentPass: Bool = false) throws {
        try requireResourceAdmission()
        try managedMemoryBridge?.validateMode(lease: managedMemoryLease)
        guard let lease = managedMemoryLease, let bridge = managedMemoryBridge else { return }
        guard !hasTools, !hasMedia else { throw ManagedModelMemoryError.textOnly }
        guard let chat else { throw ManagedModelMemoryError.staleLease }
        try bridge.beginGeneration(lease, chat: chat,
            outputTokens: ModelLoadMemory.admissionOutputTokens(outputTokens, isAgentPass: isAgentPass))
    }

    private func rejectManagedAuxiliaryEntry() throws {
        try requireResourceAdmission()
        try managedMemoryBridge?.validateMode(lease: managedMemoryLease)
        guard managedMemoryLease == nil else { throw ManagedModelMemoryError.textOnly }
    }

    private func finishManagedGenerationIfJoined() {
        guard activeManagedMLXPreparation == nil, activeGenerationSession == nil, activeMLXFullHistoryGeneration == nil,
              activeGGUFGeneration == nil, activeGGUFDrainCount == 0,
              let lease = managedMemoryLease, let bridge = managedMemoryBridge else { return }
        do { try bridge.finishGenerationAfterJoin(lease) }
        catch { errorMessage = error.localizedDescription }
        // A subsequent normal ChatSession always receives its full history.
        chatSessions.removeAll()
        residentChatSessions.removeAll()
        residentChatActivity.invalidate(nil)
        chatSessionPolicySignatures.removeAll()
        managedSessionIdentities.removeAll()
    }

    /// Fingerprint a validated local package without reading large tensor
    /// payloads. Small metadata (and small test GGUFs) is content-hashed;
    /// large weights are bound by canonical path plus file-system identity,
    /// size, mtime, and ctime. A second metadata pass rejects a concurrent
    /// package mutation instead of freezing a hybrid identity.
    ///
    /// Production probes currently return package directories, but accepting
    /// a direct GGUF file here keeps the continuity boundary correct for a
    /// future file-based loader without weakening today's directory policy.
    nonisolated static func continuityInspection(
        for model: DiscoveredModel
    ) -> ModelPackageInspection {
        ModelPackageInspection(
            canonicalURL: model.sourceURL.standardizedFileURL,
            format: model.packageFormat,
            architecture: model.architecture,
            quantizationLabel: model.quantizationLabel,
            kind: model.kind,
            capabilities: model.capabilities,
            weightLayout: nil,
            ggufHeader: model.ggufHeader,
            sizeBytes: model.sizeBytes,
            incompatibilities: model.incompatibilities,
            preOpensThinking: model.preOpensThinking,
            directEntryCount: 0,
            isModelPackage: model.isLoadable,
            preparedMetadata: model.preparedMetadata,
            // The re-seal must admit the same nested MTP head the load seal did.
            mtpCapability: model.mtpCapability
        )
    }

    nonisolated static func modelContinuityFingerprint(
        for inspection: ModelPackageInspection,
        beforeContentRead: (@Sendable (URL) throws -> Void)? = nil,
        afterContentRead: (@Sendable (URL, Int) throws -> Void)? = nil
    ) -> String? {
        guard !Task.isCancelled else { return nil }
        guard inspection.format == .mlxSafetensors
                || inspection.format == .gguf
        else { return nil }
        guard let packageInfo = try? modelFileLstat(
            at: inspection.canonicalURL
        ) else { return nil }
        let directFileName: String?
        let containerURL: URL
        switch packageInfo.st_mode & S_IFMT {
        case S_IFDIR:
            directFileName = nil
            containerURL = inspection.canonicalURL
        case S_IFREG where inspection.format == .gguf:
            directFileName = inspection.canonicalURL.lastPathComponent
            containerURL = inspection.canonicalURL.deletingLastPathComponent()
        default:
            return nil
        }

        do {
            return try WorkspaceRootValidator.withValidatedDirectoryDescriptor(
                containerURL
            ) { _, rootDescriptor in
                let containerInfo = try modelContinuityFstat(rootDescriptor)
                let initialSnapshot = try modelContinuityPackageSnapshot(
                    for: inspection,
                    rootDescriptor: rootDescriptor,
                    directFileName: directFileName
                )
                guard modelFileIdentityMatches(
                    packageInfo,
                    initialSnapshot.rootInfo
                ) else { return nil }

                var files: [ModelFingerprintFile] = []
                var hashedContentBytes = 0
                let maximumHashedContentBytes =
                    ModelPackageProbe.maximumAggregateRuntimeMetadataBytes
                for snapshot in initialSnapshot.files {
                    try Task.checkCancellation()
                    let info = snapshot.info
                    let size = Int64(info.st_size)
                    let lowercasedName = snapshot.relativePath.lowercased()
                    let contentDigest: String?
                    var preparedConfigurationBytes: Data?
                    if size <= 8 * 1_024 * 1_024,
                       !lowercasedName.hasSuffix(".safetensors"),
                       let contentBytes = Int(exactly: size),
                       contentBytes <= maximumHashedContentBytes - hashedContentBytes {
                        try beforeContentRead?(snapshot.url)
                        let data = try modelContinuityContent(
                            for: snapshot,
                            rootDescriptor: rootDescriptor,
                            maximumBytes: contentBytes,
                            afterContentRead: afterContentRead
                        )
                        hashedContentBytes += contentBytes
                        contentDigest = StableDigest.digest(data: data)
                        if snapshot.relativePath == inspection.preparedMetadata.sourceFilename { preparedConfigurationBytes = data }
                    } else {
                        contentDigest = nil
                    }
                    if snapshot.relativePath == inspection.preparedMetadata.sourceFilename,
                       inspection.preparedMetadata.configurationDigest != nil {
                        let identity = RegularFileIdentity(device: Int64(info.st_dev), inode: UInt64(info.st_ino), size: Int64(info.st_size),
                            modificationSeconds: Int64(info.st_mtimespec.tv_sec), modificationNanoseconds: Int64(info.st_mtimespec.tv_nsec),
                            changeSeconds: Int64(info.st_ctimespec.tv_sec), changeNanoseconds: Int64(info.st_ctimespec.tv_nsec))
                        guard inspection.preparedMetadata.configurationIdentity == identity else { return nil }
                        if inspection.format == .gguf {
                            let validated = try GGUFValidatedMetadata.read(at: snapshot.url)
                            guard inspection.preparedMetadata.matchesConfiguration(validated.bytes, identity: validated.identity) else { return nil }
                        } else {
                            guard let data = preparedConfigurationBytes,
                                  inspection.preparedMetadata.matchesConfiguration(data, identity: identity) else { return nil }
                        }
                    }
                    files.append(ModelFingerprintFile(
                        relativePath: snapshot.relativePath,
                        device: UInt64(info.st_dev),
                        inode: UInt64(info.st_ino),
                        byteCount: size,
                        modificationSeconds: Int64(info.st_mtimespec.tv_sec),
                        modificationNanoseconds: Int64(info.st_mtimespec.tv_nsec),
                        changeSeconds: Int64(info.st_ctimespec.tv_sec),
                        changeNanoseconds: Int64(info.st_ctimespec.tv_nsec),
                        contentDigest: contentDigest
                    ))
                }

                let finalSnapshot = try modelContinuityPackageSnapshot(
                    for: inspection,
                    rootDescriptor: rootDescriptor,
                    directFileName: directFileName
                )
                guard modelRootIdentityMatches(
                    initialSnapshot.rootInfo,
                    finalSnapshot.rootInfo
                ), initialSnapshot.files.count == finalSnapshot.files.count
                else { return nil }
                for (initial, final) in zip(
                    initialSnapshot.files,
                    finalSnapshot.files
                ) {
                    try Task.checkCancellation()
                    guard initial.relativePath == final.relativePath,
                          modelFileIdentityMatches(initial.info, final.info)
                    else { return nil }
                }

                // The walk and reads are anchored to one root descriptor. Also
                // prove that the public source path still names that root;
                // moving the original directory aside must not seal its old FD
                // while a replacement now occupies the model's canonical path.
                let currentContainerMatches = try WorkspaceRootValidator
                    .withValidatedDirectoryDescriptor(containerURL) { _, descriptor in
                        modelRootIdentityMatches(
                            containerInfo,
                            try modelContinuityFstat(descriptor)
                        )
                    }
                let currentPackageInfo = try modelFileLstat(
                    at: inspection.canonicalURL
                )
                guard currentContainerMatches,
                      directFileName == nil
                        ? modelRootIdentityMatches(packageInfo, currentPackageInfo)
                        : modelFileIdentityMatches(packageInfo, currentPackageInfo)
                else { return nil }
                try Task.checkCancellation()
                return StableDigest.modelFingerprint(
                    canonicalPath: inspection.canonicalURL.path,
                    format: inspection.format,
                    architecture: inspection.architecture,
                    files: files
                )
            }
        } catch {
            return nil
        }
    }

    private struct ModelContinuityFileSnapshot {
        let url: URL
        let relativePath: String
        let info: stat
    }

    nonisolated private static func modelContinuityPackageSnapshot(
        for inspection: ModelPackageInspection,
        rootDescriptor: Int32,
        directFileName: String?
    ) throws -> (rootInfo: stat, files: [ModelContinuityFileSnapshot]) {
        try Task.checkCancellation()
        if let directFileName {
            let rootInfo = try modelContinuityFstatat(
                rootDescriptor,
                name: directFileName
            )
            guard (rootInfo.st_mode & S_IFMT) == S_IFREG,
                  rootInfo.st_size >= 0
            else { throw ModelContinuitySnapshotError.invalidPackage }
            return (
                rootInfo,
                [ModelContinuityFileSnapshot(
                    url: inspection.canonicalURL,
                    relativePath: directFileName,
                    info: rootInfo
                )]
            )
        }
        let rootInfo = try modelContinuityFstat(rootDescriptor)
        guard (rootInfo.st_mode & S_IFMT) == S_IFDIR else {
            throw ModelContinuitySnapshotError.invalidPackage
        }
        var entryCount = 0
        var files: [ModelContinuityFileSnapshot] = []
        // The probe admitted exactly this one nested weight: the optional MTP
        // head of a native Bonsai package. Every other nested weight is refused.
        let admittedNestedWeight = inspection.architecture == BonsaiNativeLoader.modelType
            && inspection.mtpCapability != nil ? BonsaiNativeLoader.mtpHeadPath : nil
        try enumerateModelContinuityDirectory(
            rootDescriptor,
            packageURL: inspection.canonicalURL,
            prefix: "",
            depth: 0,
            admittedNestedWeight: admittedNestedWeight,
            entryCount: &entryCount,
            files: &files
        )
        files.sort { $0.relativePath < $1.relativePath }
        return (rootInfo, files)
    }

    /// `readdir` retains one directory entry at a time. Enforce the global
    /// package/depth limits before appending anything, then sort only the
    /// bounded file list so enumeration order never changes the digest.
    nonisolated private static func enumerateModelContinuityDirectory(
        _ descriptor: Int32,
        packageURL: URL,
        prefix: String,
        depth: Int,
        admittedNestedWeight: String? = nil,
        entryCount: inout Int,
        files: inout [ModelContinuityFileSnapshot]
    ) throws {
        try Task.checkCancellation()
        let streamDescriptor = Darwin.openat(
            descriptor,
            ".",
            O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK
        )
        guard streamDescriptor >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        guard let directory = Darwin.fdopendir(streamDescriptor) else {
            let code = errno
            Darwin.close(streamDescriptor)
            throw POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO)
        }
        defer { Darwin.closedir(directory) }

        while true {
            try Task.checkCancellation()
            errno = 0
            guard let pointer = Darwin.readdir(directory) else {
                guard errno == 0 else {
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
                return
            }
            guard let name = DarwinDirectoryEntry.name(pointer, validatingUTF8: true) else {
                throw ModelContinuitySnapshotError.invalidPackage
            }
            if name == "." || name == ".." { continue }
            entryCount += 1
            let childDepth = depth + 1
            guard entryCount <= ModelPackageProbe.maximumPackageEntries,
                  childDepth <= ModelPackageProbe.maximumPackageDepth
            else { throw ModelContinuitySnapshotError.invalidPackage }

            let info = try modelContinuityFstatat(descriptor, name: name)
            let relativePath = prefix.isEmpty ? name : "\(prefix)/\(name)"
            switch info.st_mode & S_IFMT {
            case S_IFDIR:
                let child = name.withCString {
                    Darwin.openat(
                        descriptor,
                        $0,
                        O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK
                    )
                }
                guard child >= 0 else {
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
                defer { Darwin.close(child) }
                guard modelFileIdentityMatches(
                    info,
                    try modelContinuityFstat(child)
                ) else { throw ModelContinuitySnapshotError.invalidPackage }
                try enumerateModelContinuityDirectory(
                    child,
                    packageURL: packageURL,
                    prefix: relativePath,
                    depth: childDepth,
                    admittedNestedWeight: admittedNestedWeight,
                    entryCount: &entryCount,
                    files: &files
                )
                guard modelFileIdentityMatches(
                    info,
                    try modelContinuityFstatat(descriptor, name: name)
                ) else { throw ModelContinuitySnapshotError.invalidPackage }
            case S_IFREG:
                guard info.st_size >= 0,
                      !(childDepth > 1 && (name as NSString).pathExtension == "safetensors"
                        && relativePath != admittedNestedWeight)
                else { throw ModelContinuitySnapshotError.invalidPackage }
                files.append(ModelContinuityFileSnapshot(
                    url: packageURL.appendingPathComponent(relativePath),
                    relativePath: relativePath,
                    info: info
                ))
            default:
                // Never follow a symlink or open a FIFO/device during a seal.
                throw ModelContinuitySnapshotError.invalidPackage
            }
        }
    }

    /// Every component is opened relative to the verified package descriptor.
    /// Check the expected inode/size/mtime/ctime before the first read, then use
    /// the cancellation-aware bounded reader and check the FD and name again.
    nonisolated private static func modelContinuityContent(
        for snapshot: ModelContinuityFileSnapshot,
        rootDescriptor: Int32,
        maximumBytes: Int,
        afterContentRead: (@Sendable (URL, Int) throws -> Void)?
    ) throws -> Data {
        try Task.checkCancellation()
        let components = snapshot.relativePath.split(separator: "/").map(String.init)
        guard let leaf = components.last,
              components.count <= ModelPackageProbe.maximumPackageDepth,
              components.allSatisfy({ $0 != "." && $0 != ".." })
        else { throw ModelContinuitySnapshotError.invalidPackage }
        var parent = rootDescriptor
        var openedParents: [Int32] = []
        defer { for descriptor in openedParents.reversed() { Darwin.close(descriptor) } }
        for component in components.dropLast() {
            try Task.checkCancellation()
            let child = component.withCString {
                Darwin.openat(
                    parent,
                    $0,
                    O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK
                )
            }
            guard child >= 0 else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            openedParents.append(child)
            parent = child
        }
        let descriptor = leaf.withCString {
            Darwin.openat(parent, $0, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
        }
        guard descriptor >= 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        defer { Darwin.close(descriptor) }
        let openedInfo = try modelContinuityFstat(descriptor)
        guard (openedInfo.st_mode & S_IFMT) == S_IFREG,
              modelFileIdentityMatches(snapshot.info, openedInfo)
        else { throw ModelContinuitySnapshotError.invalidPackage }
        let bounded = try BoundedFileReader.read(
            fileDescriptor: descriptor,
            maximumBytes: maximumBytes
        )
        try afterContentRead?(snapshot.url, bounded.data.count)
        try Task.checkCancellation()
        guard !bounded.isTruncated,
              bounded.data.count == maximumBytes,
              modelFileIdentityMatches(
                snapshot.info,
                try modelContinuityFstat(descriptor)
              ),
              modelFileIdentityMatches(
                snapshot.info,
                try modelContinuityFstatat(parent, name: leaf)
              )
        else { throw ModelContinuitySnapshotError.invalidPackage }
        return bounded.data
    }

    nonisolated private static func modelContinuityFstat(_ descriptor: Int32) throws -> stat {
        var info = stat()
        guard Darwin.fstat(descriptor, &info) == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        return info
    }

    nonisolated private static func modelContinuityFstatat(
        _ descriptor: Int32,
        name: String
    ) throws -> stat {
        var info = stat()
        let result = name.withCString {
            Darwin.fstatat(descriptor, $0, &info, AT_SYMLINK_NOFOLLOW)
        }
        guard result == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        return info
    }

    nonisolated private static func modelRootIdentityMatches(
        _ lhs: stat,
        _ rhs: stat
    ) -> Bool {
        (lhs.st_mode & S_IFMT) == (rhs.st_mode & S_IFMT)
            && lhs.st_dev == rhs.st_dev
            && lhs.st_ino == rhs.st_ino
    }

    nonisolated private static func modelFileIdentityMatches(
        _ lhs: stat,
        _ rhs: stat
    ) -> Bool {
        modelRootIdentityMatches(lhs, rhs)
            && lhs.st_size == rhs.st_size
            && lhs.st_mtimespec.tv_sec == rhs.st_mtimespec.tv_sec
            && lhs.st_mtimespec.tv_nsec == rhs.st_mtimespec.tv_nsec
            && lhs.st_ctimespec.tv_sec == rhs.st_ctimespec.tv_sec
            && lhs.st_ctimespec.tv_nsec == rhs.st_ctimespec.tv_nsec
    }

    nonisolated private static func modelFileLstat(at url: URL) throws -> stat {
        var info = stat()
        let result = url.withUnsafeFileSystemRepresentation { path -> Int32 in
            guard let path else { return -1 }
            return Darwin.lstat(path, &info)
        }
        guard result == 0 else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        return info
    }

#if DEBUG
    /// Narrow test seam proving that a rejected replacement never reaches `unload()`.
    func _installLoadedMetadataForTesting(
        _ model: DiscoveredModel,
        tokensPerSecond: Double,
        simulatesLoadedContainer: Bool = false,
        continuityFingerprint: String? = nil
    ) {
        loadedModel = model
        loadedModelContinuityFingerprint = continuityFingerprint
            ?? Self.testingModelContinuityFingerprint(for: model)
#if DEBUG
        simulatesModelContinuityForTesting = continuityFingerprint == nil
#endif
        simulatesLoadedContainerForTesting = simulatesLoadedContainer
        phase = .ready
        lastTokensPerSecond = tokensPerSecond
    }

    private static func testingModelContinuityFingerprint(
        for model: DiscoveredModel
    ) -> String {
        StableDigest.digest([
            "LLMini.testing-model-continuity-v1",
            model.id,
            model.packageFormat.rawValue,
            model.architecture ?? "",
            model.kind.rawValue,
            String(model.sizeBytes),
            model.quantizationLabel ?? "",
            model.ggufHeader.map { String(describing: $0) } ?? "",
            model.preOpensThinking ? "true" : "false",
        ])
    }

    func _installActiveGGUFGenerationForTesting(_ task: Task<Void, Never>) {
        activeGGUFGeneration = GGUFGenerationOwner(id: UUID(), task: task)
        phase = .generating
    }

#endif

#if DEBUG
    /// Uses the production ownership bridge with a cooperative synthetic
    /// worker; unlike the legacy stream substitute this exercises native join.
    func _installGGUFNativeWorkerForTesting(
        _ operation: @escaping @Sendable (GGUFGeneration.Continuation) async throws -> Void
    ) {
        ggufNativeWorkerForTesting = operation
    }

    struct GGUFWorkerSnapshot: Equatable, Sendable {
        let startedCount: UInt64
        let joinedCount: UInt64
        let activeWorkerCount: Int
        let hasActiveGenerationOwner: Bool
    }

    var _ggufWorkerSnapshotForTesting: GGUFWorkerSnapshot {
        GGUFWorkerSnapshot(
            startedCount: ggufWorkerStartedCount,
            joinedCount: ggufWorkerJoinedCount,
            activeWorkerCount: Int(ggufWorkerStartedCount - ggufWorkerJoinedCount),
            hasActiveGenerationOwner: activeGGUFGeneration != nil
        )
    }
#endif

#if DEBUG
    func _installActiveMLXFullHistoryGenerationForTesting(
        _ task: Task<Void, Never>
    ) {
        activeMLXFullHistoryGeneration = MLXFullHistoryGenerationOwner(
            task: task
        )
        phase = .generating
    }

#endif

#if DEBUG
    /// Explicit test observation requires a fresh real model, not metadata or
    /// a substituted generator. Unload drops the observer with model ownership.
    func _installRealMLXAgentPassObserverForTesting(
        _ observe: @escaping RealMLXAgentPassObserverForTesting
    ) throws {
        guard phase == .ready, container != nil,
              loadedModel?.packageFormat == .mlxSafetensors,
              !simulatesLoadedContainerForTesting, !simulatesModelContinuityForTesting,
              ggufRuntime == nil, mlxFullHistoryTestingStream == nil, ggufTestingStream == nil,
              realMLXAgentPassObserverForTesting == nil,
              _generationStreamStartCountForTesting == 0,
              activeMLXFullHistoryGeneration == nil, activeGGUFGeneration == nil,
              activeLifecycleDrain == nil, activeGenerationSession == nil
        else {
            throw NSError(domain: "LLMEngine.TestObservation", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "Real pass observation requires a fresh, ready MLX model."
            ])
        }
        realMLXAgentPassObserverForTesting = observe
    }

    /// DEBUG-only passive capture. Requires the real fresh provider and never
    /// installs a stream, tokenizer, model or prompt replacement.
    func _installRealCompactPreparedInputObserverForTesting(
        _ observe: @escaping RealCompactPreparedInputRegistration.Callback
    ) async throws {
        try Task.checkCancellation()
        guard !realCompactPreparedInputInstallationInFlight,
              realCompactPreparedInputObserverForTesting == nil,
              realCompactPreparedInputFreshModelForTesting()
        else { throw RealCompactPreparedInputError.installationUnavailable }
        realCompactPreparedInputInstallationInFlight = true
        defer { realCompactPreparedInputInstallationInFlight = false }
        let revision = lifecycleRevision
        let originalContainer = container
        let originalRuntime = ggufRuntime
        let fingerprint = try await revalidateLoadedModelContinuity()
        guard revision == lifecycleRevision, container === originalContainer,
              ggufRuntime === originalRuntime, realCompactPreparedInputFreshModelForTesting(),
              let model = loadedModel
        else { throw RealCompactPreparedInputError.installationUnavailable }
        let registration = try RealCompactPreparedInputRegistration(
            backend: originalRuntime == nil ? .mlx : .gguf,
            modelIdentifier: model.id, packageFingerprint: fingerprint, callback: observe)
        realCompactPreparedInputObserverForTesting = registration
        do {
            if let originalRuntime {
                try await originalRuntime._installRealCompactPreparedInputObserverForTesting(registration)
            }
            try Task.checkCancellation()
            guard revision == lifecycleRevision, container === originalContainer,
                  ggufRuntime === originalRuntime, realCompactPreparedInputFreshModelForTesting(),
                  loadedModel?.id == model.id, loadedModelContinuityFingerprint == fingerprint,
                  realCompactPreparedInputObserverForTesting === registration
            else { throw RealCompactPreparedInputError.installationUnavailable }
            try registration.requireValid()
        } catch {
            registration.invalidate()
            if let originalRuntime {
                await originalRuntime._clearRealCompactPreparedInputObserverForTesting(registration)
            }
            if realCompactPreparedInputObserverForTesting === registration {
                realCompactPreparedInputObserverForTesting = nil
            }
            throw error
        }
    }

    func _installRealManagedProducerTraceForTesting(_ trace: RealManagedTextProducerTrace) async throws {
        guard realManagedProducerTrace == nil, isManagedComparisonModel, managedMemoryLease != nil,
              realCompactPreparedInputFreshModelForTesting() else { throw RealManagedTextProducerTrace.Failure.invalidBinding }
        let revision = lifecycleRevision
        let fingerprint = try await revalidateLoadedModelContinuity()
        guard revision == lifecycleRevision, realCompactPreparedInputFreshModelForTesting() else {
            throw RealManagedTextProducerTrace.Failure.invalidBinding
        }
        realManagedProducerTrace = trace; realManagedProducerFingerprint = fingerprint
    }

    func _bindRealManagedProducerRunForTesting(chat: ChatRuntimeIdentity, runID: UUID) throws {
        guard realManagedProducerTrace != nil else { return }
        try requireRealManagedProducerForTesting()
        guard chat.scope != nil, pendingRealManagedRun == nil, activeRealManagedSpan == nil else {
            throw RealManagedTextProducerTrace.Failure.invalidBinding
        }
        pendingRealManagedRun = (chat, runID)
    }

    private func requireRealManagedProducerForTesting() throws {
        guard realManagedProducerTrace != nil else { return }
        guard isManagedComparisonModel, managedMemoryLease != nil,
              !simulatesLoadedContainerForTesting, !simulatesModelContinuityForTesting,
              mlxFullHistoryTestingStream == nil, ggufTestingStream == nil, ggufNativeWorkerForTesting == nil,
              realMLXAgentPassObserverForTesting == nil, !hasInstalledTokenizerObservation,
              loadedModelContinuityFingerprint == realManagedProducerFingerprint else {
            realManagedProducerTrace?.poison("changed-real-provider")
            throw RealManagedTextProducerTrace.Failure.invalidBinding
        }
    }

    private func beginRealManagedSpanForTesting(chat: ChatRuntimeIdentity?) throws -> RealManagedTextProducerSpan? {
        guard let trace = realManagedProducerTrace else { return nil }
        try requireRealManagedProducerForTesting()
        guard let chat, let scope = chat.scope, let pending = pendingRealManagedRun, pending.0 == chat,
              let model = loadedModel, let fingerprint = realManagedProducerFingerprint,
              let bridge = managedMemoryBridge else { throw RealManagedTextProducerTrace.Failure.invalidBinding }
        pendingRealManagedRun = nil
        let id = try trace.begin(.init(lane: bridge.slot == .primary ? "primary" : "secondary", modelIdentifier: model.id,
            packageFingerprint: fingerprint, chatID: chat.threadID, chatScope: scope, runID: pending.1))
        return .init(trace: trace, streamID: id)
    }

    private func realCompactPreparedInputFreshModelForTesting() -> Bool {
        phase == .ready && loadedModel != nil
            && ((container != nil && ggufRuntime == nil && loadedModel?.packageFormat == .mlxSafetensors)
                || (container == nil && ggufRuntime != nil && loadedModel?.packageFormat == .gguf))
            && !simulatesLoadedContainerForTesting && !simulatesModelContinuityForTesting
            && mlxFullHistoryTestingStream == nil && ggufTestingStream == nil && ggufNativeWorkerForTesting == nil
            && realMLXAgentPassObserverForTesting == nil && !hasInstalledTokenizerObservation
            && !hasStartedGenerationForTokenizerObservation && _generationStreamStartCountForTesting == 0
            && chatSessions.isEmpty && agentSession == nil && activeGenerationSession == nil
            && activeMLXFullHistoryGeneration == nil && activeGGUFGeneration == nil
            && activeGGUFDrainCount == 0 && activeGGUFModelReleaseCount == 0
            && activeLifecycleDrain == nil && activePreflight == nil && activeModelLoad == nil && activeGGUFLoad == nil
            && activeModelContinuitySeal == nil
    }

    private func requireRealCompactPreparedInputModeForTesting() throws {
        guard !realCompactPreparedInputInstallationInFlight else {
            throw RealCompactPreparedInputError.installationUnavailable
        }
        if let observer = realCompactPreparedInputObserverForTesting {
            guard !simulatesLoadedContainerForTesting && !simulatesModelContinuityForTesting,
                  mlxFullHistoryTestingStream == nil, ggufTestingStream == nil, ggufNativeWorkerForTesting == nil,
                  realMLXAgentPassObserverForTesting == nil, !hasInstalledTokenizerObservation,
                  loadedModel?.id == observer.modelIdentifier,
                  loadedModelContinuityFingerprint == observer.packageFingerprint
            else { throw RealCompactPreparedInputError.staleRegistration }
            try observer.requireValid()
        }
    }

    private func clearRealCompactPreparedInputObserverAfterJoinForTesting() async {
        if activeRealManagedSpan != nil { realManagedProducerTrace?.poison("observer-cleared-before-native-join") }
        realManagedProducerTrace = nil; realManagedProducerFingerprint = nil
        pendingRealManagedRun = nil; activeRealManagedSpan = nil
        let observer = realCompactPreparedInputObserverForTesting
        observer?.invalidate()
        if let ggufRuntime, let observer {
            await ggufRuntime._clearRealCompactPreparedInputObserverForTesting(observer)
        }
        if realCompactPreparedInputObserverForTesting === observer {
            realCompactPreparedInputObserverForTesting = nil
        }
    }

    /// Only a fresh, idle MLX engine can be observed. The existing processor
    /// retains its original tokenizer; only the output decoder is wrapped.
    /// This seam neither loads a package nor exposes the container to tests.
    func _installTokenizerObserverForTesting(
        _ observe: @escaping @Sendable (MLXTokenizerObservation) -> Void
    ) async throws -> (format: String, stopStrings: [String]) {
        guard phase == .ready, let container, loadedModel?.packageFormat == .mlxSafetensors,
              ggufRuntime == nil, !hasStartedGenerationForTokenizerObservation,
              !hasInstalledTokenizerObservation, chatSessions.isEmpty,
              agentSession == nil, activeGenerationSession == nil,
              activeMLXFullHistoryGeneration == nil, activeGGUFGeneration == nil,
              activeLifecycleDrain == nil, qwenContinuation == nil
        else {
            throw NSError(domain: "LLMEngine.TestObservation", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Tokenizer observation requires a fresh, ready MLX engine."
            ])
        }
        let revision = lifecycleRevision
        hasInstalledTokenizerObservation = true
        await container.update { context in
            context.tokenizer = MLXObservingTokenizer(base: context.tokenizer, observe: observe)
        }
        let configuration = await container.configuration
        guard lifecycleRevision == revision, self.container === container, phase == .ready,
              !hasStartedGenerationForTokenizerObservation else {
            throw NSError(domain: "LLMEngine.TestObservation", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "Engine lifecycle changed while installing observation."
            ])
        }
        return ((configuration.toolCallFormat ?? .json).rawValue,
                configuration.effectiveStopStrings.sorted())
    }

    struct SessionIsolationSnapshot: Equatable {
        let chatSessionCount: Int
        let contextSignatureCount: Int
        let hasQwenContinuation: Bool
        let hasQwenMetrics: Bool
        let ggufPrefixEpoch: UInt64
    }

    var _sessionIsolationSnapshotForTesting: SessionIsolationSnapshot {
        .init(
            chatSessionCount: chatSessions.count,
            contextSignatureCount: folderSignatures.count + memorySignatures.count
                + workspaceInstructionSignatures.count + workspaceSkillSignatures.count,
            hasQwenContinuation: qwenContinuation != nil,
            hasQwenMetrics: lastQwenPassMetrics != nil,
            ggufPrefixEpoch: ggufPrefixCacheEpoch
        )
    }

    var _loadedContainerIdentityForTesting: ObjectIdentifier? { container.map(ObjectIdentifier.init) }

    func _installChatContainerForTesting(_ container: ModelContainer) {
        self.container = container
    }

    /// Installs an evaluated checkpoint without loading model weights.
    func _installAgentPromptCacheForTesting(_ live: QwenContinuationBox, identity: AgentPromptCacheIdentity) {
        qwenContinuation = live
        agentPromptCacheIdentity = identity
        evaluatedAgentPromptCacheIdentity = identity
        agentPromptCacheWriteTicket = AgentPromptCacheStore.shared.beginSnapshot(chatID: identity.chatID)
    }

    /// The live prompt cache itself, for tests that change its checkpoint.
    var _liveContinuationForTesting: QwenContinuationBox? { qwenContinuation }

    /// The live cache's head checkpoint: where it stands, whether the
    /// moving checkpoint is the same copy, and why there is none.
    var _headCheckpointForTesting: (tokens: Int?, sharesCheckpoint: Bool, loss: String?) {
        (qwenContinuation?.headCheckpoint?.tokenCount, qwenContinuation?.checkpointIsHead ?? false,
         qwenContinuation?.headLoss)
    }

    /// What memory recovery's reclaim step does to the head checkpoint.
    func _giveUpHeadCheckpointForTesting() {
        qwenContinuation?.dropHeadCheckpoint(MLXContinuationLoss.headGivenUp)
    }

    /// Metadata only: verifies cache invalidation without model computation.
    func _installQwenContinuationForTesting() {
        let identifier = UUID()
        qwenContinuation = QwenContinuationBox(
            sessionID: identifier,
            cache: [],
            promptTokens: [1, 2],
            fingerprint: .init(
                system: "isolation fixture", toolsSignature: "fixture",
                thinkingEnabled: true, reasoningStrength: .high
            )
        )
        lastQwenPassMetrics = .init(
            sessionID: identifier, logicalPromptTokens: 2,
            newlyEvaluatedTokens: 2, reusedPrefixTokens: 0,
            invalidationReason: "cold start", generatedTokens: 0,
            prefillSeconds: nil, decodeSeconds: nil, toolCallCount: 0
        )
    }

    func _installMLXFullHistoryTestingRuntime(
        renderedSuffix: String? = nil,
        preflight: MLXFullHistoryTestingPreflight? = nil,
        rawTextTokenCount: (@Sendable (String) -> Int?)? = nil,
        stream: @escaping MLXFullHistoryTestingStream
    ) {
        mlxFullHistoryTestingStream = stream
        mlxFullHistoryTestingRenderedSuffix = renderedSuffix
        mlxFullHistoryTestingPreflight = preflight
        mlxFullHistoryTestingRawTokenCount = rawTextTokenCount
        phase = .ready
    }

    /// Test-only in-memory GGUF stream. It is compiled out of release builds
    /// and cannot replace the concrete llama runtime in the shipping app.
    func _installGGUFTestingRuntime(
        promptFamily: GGUFPromptFamily? = nil,
        preflight: GGUFTestingPreflight? = nil,
        stream: @escaping GGUFTestingStream
    ) {
        ggufTestingStream = stream
        ggufTestingPromptFamily = promptFamily
        ggufTestingPreflight = preflight
        phase = .ready
    }

    func _preflightPackageForTesting(at directory: URL) async throws
        -> ModelPackageInspection
    {
        try await packageProbe(directory)
    }

    nonisolated static func _modelContinuityFingerprintForTesting(
        inspection: ModelPackageInspection,
        beforeContentRead: (@Sendable (URL) throws -> Void)? = nil,
        afterContentRead: (@Sendable (URL, Int) throws -> Void)? = nil
    ) -> String? {
        modelContinuityFingerprint(
            for: inspection,
            beforeContentRead: beforeContentRead,
            afterContentRead: afterContentRead
        )
    }
#endif

    // MARK: - Chat sessions (the KV cache is reused between turns)

    private var chatSessions: [ChatRuntimeIdentity: ChatSession] = [:]
    private struct ResidentChatSession {
        var lastUse: UInt64
        var textBytes: Int
        var tensorBytes: Int = 0
        var bytes: Int { textBytes + tensorBytes }
    }
    private var residentChatSessions: [ChatRuntimeIdentity: ResidentChatSession] = [:]
    private var residentChatSessionClock: UInt64 = 0
    private var maximumResidentChatSessions = 4
    private var residentChatSessionByteOverride: Int?
    private let residentChatActivity = ConversationCacheActivity()
    private var maximumResidentChatSessionBytes: Int {
        residentChatSessionByteOverride ?? ResidentChatCacheBudget.limitBytes(
            loadedModelBytes: managedLoadedWeightBytes ?? loadedModel.map { $0.preparedMetadata.residentWeightBytes($0.sizeBytes) } ?? 0)
    }

    func observeResidentChatActivity(for identity: ChatRuntimeIdentity, owner: AnyObject,
                                    isLiveOrQueued: @escaping @MainActor () -> Bool) {
        residentChatActivity.prune(retaining: Set(chatSessions.keys))
        residentChatActivity.observe(identity, owner: owner, isLiveOrQueued: isLiveOrQueued)
    }

    /// This is an optional resident optimization. Eviction keeps the durable
    /// conversation and disk prefix; its next turn rehydrates normally. A
    /// producer's cache is pinned until its serial cache owner has joined. The
    /// latest conversation also stays warm between turns, irrespective of its
    /// size. Count and byte limits apply only to inactive older conversations.
    private func trimResidentChatSessions() {
        residentChatSessions = residentChatSessions.filter { chatSessions[$0.key] != nil }
        var protected = residentChatActivity.protectedIdentities(retaining: Set(chatSessions.keys))
        if let recent = residentChatSessions.max(by: { $0.value.lastUse < $1.value.lastUse })?.key {
            protected.insert(recent)
        }
        for identity in chatSessions.keys where chatSessions[identity] === activeGenerationSession {
            protected.insert(identity)
        }
        var inactive = residentChatSessions.filter { !protected.contains($0.key) }
        while inactive.count > maximumResidentChatSessions
            || inactive.values.reduce(0, { $0 + $1.bytes }) > maximumResidentChatSessionBytes {
            guard let oldest = inactive.min(by: { $0.value.lastUse < $1.value.lastUse })?.key else { break }
            inactive.removeValue(forKey: oldest)
            chatSessions.removeValue(forKey: oldest)
            residentChatSessions.removeValue(forKey: oldest)
            chatSessionPolicySignatures.removeValue(forKey: oldest)
            managedSessionIdentities = managedSessionIdentities.filter { $0.value != oldest }
            folderSignatures.removeValue(forKey: oldest)
            memorySignatures.removeValue(forKey: oldest)
            workspaceInstructionSignatures.removeValue(forKey: oldest)
            workspaceSkillSignatures.removeValue(forKey: oldest)
        }
        residentChatActivity.prune(retaining: Set(chatSessions.keys))
    }

    private func retainChatSession(_ session: ChatSession, for identity: ChatRuntimeIdentity,
                                   instructions: String?, history: [Chat.Message], tensorBytes: Int = 0) {
        residentChatSessionClock &+= 1
        // Charge both UTF-8 storage and a conservative second copy for the
        // source history while it has not yet become tensors. Media histories
        // are not retained between turns; their payloads are not byte-bounded
        // by text accounting.
        var textBytes = (instructions?.utf8.count ?? 0) * 2
        let generator = DefaultMessageGenerator()
        for message in history {
            if message.tool != nil {
                guard let encoded = try? JSONSerialization.data(withJSONObject: generator.generate(message: message)) else { return }
                textBytes += encoded.count * 2
            } else {
                textBytes += message.content.utf8.count * 2
            }
        }
        if let tools = session.tools, !tools.isEmpty {
            guard let encoded = try? JSONSerialization.data(withJSONObject: tools) else { return }
            textBytes += encoded.count * 2
        }
        chatSessions[identity] = session
        residentChatSessions[identity] = .init(lastUse: residentChatSessionClock,
            textBytes: textBytes, tensorBytes: tensorBytes)
        if history.contains(where: { !$0.images.isEmpty || !$0.videos.isEmpty || !$0.audios.isEmpty }) {
            chatSessions.removeValue(forKey: identity)
            residentChatSessions.removeValue(forKey: identity)
        }
        trimResidentChatSessions()
    }

#if DEBUG
    func _configureResidentChatBudgetForTesting(count: Int, bytes: Int) {
        maximumResidentChatSessions = max(0, count)
        residentChatSessionByteOverride = max(0, bytes)
        trimResidentChatSessions()
    }
    var _residentChatSessionBytesForTesting: Int {
        residentChatSessions.values.reduce(0) { $0 + $1.bytes }
    }
    func _residentChatSessionForTesting(_ identity: ChatRuntimeIdentity) -> ChatSession? {
        chatSessions[identity]
    }
#endif
    /// UI invalidation is eager; this point-of-use signature also protects
    /// direct callers and settings restored while the view is not mounted.
    /// Conversation history itself is excluded because stable turns should
    /// append to the same cache. The policy deciding which history is visible
    /// is included and must start a fresh session when it changes.
    private var chatSessionPolicySignatures: [ChatRuntimeIdentity: String] = [:]

    /// Returns one session plus its provenance.
    func chatSession(
        for thread: ChatRuntimeDescriptor,
        history: [Chat.Message],
        thinkingEnabled: Bool,
        reasoningStrength: ReasoningStrength = .high,
        instructions: String? = nil,
        tools: [ToolSpec]? = nil,
        toolDispatch: (@Sendable (ToolCall) async throws -> String)? = nil
    ) -> ChatSessionResult? {
        guard let container else { return nil }
        if managedMemoryLease != nil {
            guard tools?.isEmpty != false, toolDispatch == nil else {
                errorMessage = ManagedModelMemoryError.textOnly.localizedDescription
                return nil
            }
            invalidateSession(for: thread)
        }
        let policySignature = chatSessionPolicySignature(
            for: thread, instructions: instructions ?? thread.systemPrompt,
            tools: tools, thinkingEnabled: thinkingEnabled,
            reasoningStrength: reasoningStrength
        )
        if chatSessions[thread.identity] != nil,
           chatSessionPolicySignatures[thread.identity] != policySignature {
            invalidateSession(for: thread)
        }
        defer {
            if chatSessions[thread.identity] != nil {
                chatSessionPolicySignatures[thread.identity] = policySignature
            }
        }
        if let existing = chatSessions[thread.identity] {
            residentChatSessionClock &+= 1
            residentChatSessions[thread.identity]?.lastUse = residentChatSessionClock
            trimResidentChatSessions()
            // A ChatSession is intentionally cached for its KV state, but every
            // supervised run owns a fresh exact-RunID dispatch closure. Never
            // leave the previous run's approval/event fence attached.
            existing.tools = tools
            existing.toolDispatch = toolDispatch
            return ChatSessionResult(session: existing, source: .reused)
        }
        // Qwen-style templates treat an absent flag as their native thinking
        // mode. Only the explicit false value is supported by this toggle;
        // sending true would not be equivalent to leaving it absent.
        let additionalContext = templateAdditionalContext(
            thinkingEnabled: thinkingEnabled,
            reasoningStrength: reasoningStrength, agentMode: thread.agentMode
        )
        let session = ChatSession(
            container,
            instructions: instructions ?? thread.systemPrompt,
            history: history,
            processing: .init(resize: CGSize(width: 1024, height: 1024)),
            additionalContext: additionalContext,
            tools: tools,
            toolDispatch: toolDispatch
        )
        retainChatSession(session, for: thread.identity,
            instructions: instructions ?? thread.systemPrompt, history: history)
        if managedMemoryLease != nil { managedSessionIdentities[ObjectIdentifier(session)] = thread.identity }
        return ChatSessionResult(session: session, source: .rehydratedHistory)
    }

    /// Keep template reads of `declaredReasoningStrengths` behind this non-inlined
    /// boundary: Swift 6.4 (Xcode 27.0, 27A266a) can abort Release builds on inline
    /// borrows with "Found a leak due to a consuming post-dominance failure".
    @inline(never)
    private func templateAdditionalContext(
        thinkingEnabled: Bool,
        reasoningStrength: ReasoningStrength,
        agentMode: Bool = AgentPassScope.current != nil
    ) -> [String: any Sendable]? {
        var context = ThinkingModePolicy.runtimeAdditionalContext(
            thinkingEnabled: thinkingEnabled,
            reasoningStrength: reasoningStrength,
            supportsReasoningEffort: supportsTemplateReasoningEffort,
            declaredReasoningStrengths: declaredReasoningStrengths,
            declaresThinkingSwitch: templateDeclaresThinkingSwitch
        ) ?? [:]
        if agentMode, loadedTemplateDeclaresPreserveThinking { context["preserve_thinking"] = true }
        return context.isEmpty ? nil : context
    }

    private func chatSessionPolicySignature(
        for thread: ChatRuntimeDescriptor,
        instructions: String,
        tools: [ToolSpec]?,
        thinkingEnabled: Bool,
        reasoningStrength: ReasoningStrength
    ) -> String {
        StableDigest.digest([
            "LLMini.live-chat-session-policy-v1",
            loadedModel?.kind == .vlm ? MLXMediaSafetyPolicy.standard.identifier : "",
            loadedModelContinuityFingerprint ?? loadedModel?.id ?? "",
            instructions, QwenStructuredContinuationPolicy.toolsSignature(tools),
            String(thinkingEnabled), reasoningStrength.rawValue,
            String(thread.historyLimit), thread.kvCacheMode.rawValue,
            String(thread.kvGroupSize), String(thread.quantizedKVStart),
            String(thread.maxKVSize), String(thread.agentMode),
            String(thread.projectContextEnabled), thread.projectPath ?? "",
            thread.workspaceAccessMode.rawValue,
            String(thread.agentInstructionsEnabled),
            String(thread.userMemoryEnabled), String(thread.projectMemoryEnabled),
        ])
    }

    /// Numeric-only request diagnostics from the actual container processor.
    /// A stream substitute does not populate this snapshot. Never use it as
    /// installed-UI or successful-inference evidence on its own.
    func mediaSafetySummary() async -> MLXMediaSafetySummary? {
        guard let current = container else { return nil }
        let processor = await current.processor
        guard container === current else { return nil }
        let base = (processor as? ContextInspectionProcessor)?.base ?? processor
        return (base as? BoundedMLXMediaProcessor)?.readOnlySummary
    }

    /// Retire a legacy incremental session before a full-history chat pass.
    /// Otherwise opting out later could resume a cache missing intervening turns.
    /// Repeated full-history passes retain their own validated prefix checkpoint.
    func prepareFullHistoryChat(for thread: ChatRuntimeDescriptor) {
        if chatSessions[thread.identity] != nil {
            invalidateSession(for: thread)
        }
    }

    /// Sampling edits retire prompt/session caches without a worker reset or
    /// model-memory erasure. Full deletion keeps the joined erasure path below.
    func invalidateSamplingSession(for thread: ChatRuntimeDescriptor) {
        invalidateSession(for: thread, eraseRuntimeMemory: false)
    }

    func invalidateSession(for thread: ChatRuntimeDescriptor) {
        invalidateSession(for: thread, eraseRuntimeMemory: true)
    }

    private func invalidateSession(
        for thread: ChatRuntimeDescriptor,
        eraseRuntimeMemory: Bool
    ) {
        invalidateAgentContinuations(thread.identity)
        // One engine holds one live prompt cache. A reset of `thread` (its
        // deletion or archiving, a saved setting) has nothing to take from the
        // cache of another chat's Agent task: retiring it made that task read
        // its whole prompt again at its next step.
        if !liveCacheIsAnotherAgentChats(than: thread) {
            ggufPrefixCacheEpoch &+= 1
            if eraseRuntimeMemory { scheduleSessionMemoryErasure() }
            retireContinuation(MLXContinuationLoss.sessionReset)
            lastQwenPassMetrics = nil
        }
        chatSessions.removeValue(forKey: thread.identity)
        residentChatSessions.removeValue(forKey: thread.identity)
        residentChatActivity.invalidate(thread.identity, preservingLiveOrQueued: true)
        managedSessionIdentities = managedSessionIdentities.filter { $0.value != thread.identity }
        chatSessionPolicySignatures.removeValue(forKey: thread.identity)
        folderSignatures.removeValue(forKey: thread.identity)
        memorySignatures.removeValue(forKey: thread.identity)
        workspaceInstructionSignatures.removeValue(forKey: thread.identity)
        workspaceSkillSignatures.removeValue(forKey: thread.identity)
    }

    /// Whether the live in-process cache was made for the Agent task of a chat
    /// other than `thread`. A cache carries the chat it was made for; one made
    /// without a chat identity (ordinary Chat, a temporary chat) is taken by
    /// any reset, as is the session memory of a GGUF or external engine.
    private func liveCacheIsAnotherAgentChats(than thread: ChatRuntimeDescriptor) -> Bool {
        guard ggufRuntime == nil, externalSession == nil,
              let owner = qwenContinuation?.agentChatID else { return false }
        return owner != thread.identity.threadID
    }

    func invalidateAllSessions() {
        invalidateAgentContinuations(nil)
        ggufPrefixCacheEpoch &+= 1
        scheduleSessionMemoryErasure()
        retireContinuation(MLXContinuationLoss.sessionReset)
        lastQwenPassMetrics = nil
        chatSessions.removeAll()
        residentChatSessions.removeAll()
        residentChatActivity.invalidate(nil)
        managedSessionIdentities.removeAll()
        chatSessionPolicySignatures.removeAll()
        folderSignatures.removeAll()
        memorySignatures.removeAll()
        workspaceInstructionSignatures.removeAll()
        workspaceSkillSignatures.removeAll()
    }

    private func scheduleSessionMemoryErasure() {
        guard externalSession != nil || ggufRuntime != nil else { return }
        let previous = sessionInvalidation?.task
        let external = externalSession, gguf = ggufRuntime
        let externalGeneration = activeExternalGeneration?.task
        let ggufGeneration = activeGGUFGeneration?.task
        let id = UUID()
        let task = Task { @MainActor [weak self] in
            await previous?.value
            await externalGeneration?.value
            await ggufGeneration?.value
            await external?.resetSession()
            await gguf?.clearSessionMemory()
            if let self, let external, !(await external.isRunning), self.externalSession === external {
                self.externalSession = nil
                self.lastExternalShutdownReason = await external.shutdownReason
                self.releaseCurrentModel()
            }
        }
        sessionInvalidation = (id, task)
    }

    /// Delete waits here before claiming erasure. New generations also join
    /// the preceding reset, so it cannot clear a later conversation's cache.
    func waitForSessionInvalidation() async {
        while let pending = sessionInvalidation {
            await pending.task.value
            if sessionInvalidation?.id == pending.id { sessionInvalidation = nil }
        }
    }

    // Project folder signature at session creation: if files changed, the snapshot
    // in the system prompt is stale and the session must be rebuilt.
    private var folderSignatures: [ChatRuntimeIdentity: String] = [:]

    func refreshFolderSessionIfNeeded(for thread: ChatRuntimeDescriptor, signature: String) {
        guard chatSessions[thread.identity] != nil else { return }
        if folderSignatures[thread.identity] != signature {
            invalidateSession(for: thread)
        }
    }

    func noteFolderSignature(_ signature: String, for thread: ChatRuntimeDescriptor) {
        folderSignatures[thread.identity] = signature
    }

    // Persistent memory is read immediately before session creation. A changed
    // file must never reuse a KV cache containing the previous instructions.
    private var memorySignatures: [ChatRuntimeIdentity: String] = [:]

    func refreshMemorySessionIfNeeded(for thread: ChatRuntimeDescriptor, signature: String) {
        guard chatSessions[thread.identity] != nil else { return }
        if memorySignatures[thread.identity] != signature {
            invalidateSession(for: thread)
        }
    }

    func noteMemorySignature(_ signature: String, for thread: ChatRuntimeDescriptor) {
        memorySignatures[thread.identity] = signature
    }

#if DEBUG
    func _memorySignatureForTesting(for thread: ChatRuntimeDescriptor) -> String? {
        memorySignatures[thread.identity]
    }
#endif

    private var workspaceInstructionSignatures: [ChatRuntimeIdentity: String] = [:]

    func refreshWorkspaceInstructionSessionIfNeeded(
        for thread: ChatRuntimeDescriptor,
        signature: String
    ) {
        guard chatSessions[thread.identity] != nil else { return }
        if workspaceInstructionSignatures[thread.identity] != signature {
            invalidateSession(for: thread)
        }
    }

    func noteWorkspaceInstructionSignature(_ signature: String, for thread: ChatRuntimeDescriptor) {
        workspaceInstructionSignatures[thread.identity] = signature
    }

#if DEBUG
    func _workspaceInstructionSignatureForTesting(for thread: ChatRuntimeDescriptor) -> String? {
        workspaceInstructionSignatures[thread.identity]
    }
#endif

    private var workspaceSkillSignatures: [ChatRuntimeIdentity: String] = [:]

    func refreshWorkspaceSkillSessionIfNeeded(
        for thread: ChatRuntimeDescriptor,
        signature: String
    ) {
        guard chatSessions[thread.identity] != nil else { return }
        if workspaceSkillSignatures[thread.identity] != signature {
            invalidateSession(for: thread)
        }
    }

    func noteWorkspaceSkillSignature(_ signature: String, for thread: ChatRuntimeDescriptor) {
        workspaceSkillSignatures[thread.identity] = signature
    }

#if DEBUG
    func _workspaceSkillSignatureForTesting(for thread: ChatRuntimeDescriptor) -> String? {
        workspaceSkillSignatures[thread.identity]
    }
#endif

    func parameters(for thread: ChatRuntimeDescriptor) -> GenerateParameters {
        parametersApplyingRuntimePrefillPolicy(
            GenerationPolicy.parameters(for: thread.generationSettings, model: loadedModel)
        )
    }

    func beginGenerating(session: ChatSession) throws {
        try validateManagedTextEntry(chat: managedSessionIdentities[ObjectIdentifier(session)],
            outputTokens: session.generateParameters.maxTokens,
            hasTools: session.tools?.isEmpty == false || session.toolDispatch != nil)
        activeGenerationSession = session
        beginGenerationMetrics()
        phase = .generating
    }

    func recordGeneratedChunk() {
        let now = ProcessInfo.processInfo.systemUptime
        if liveGenerationStartedAt == nil {
            liveGenerationStartedAt = now
            liveGenerationUnits = 0
            return
        }
        liveGenerationUnits += 1
        guard let startedAt = liveGenerationStartedAt else { return }
        let elapsed = now - startedAt
        // `lastTokensPerSecond` is UI telemetry. Publishing it five times per
        // second made every Agent token invalidate the already-large timeline
        // alongside message and context updates. The final backend metric is
        // still persisted exactly; the live label only needs human cadence.
        guard elapsed >= 1,
              now - lastLiveRatePublication >= 1
        else { return }
        lastLiveRatePublication = now
        lastTokensPerSecond = Double(liveGenerationUnits) / elapsed
    }

    func publishLiveTokensPerSecond(_ value: Double) {
        guard value.isFinite, value > 0 else { return }
        let now = ProcessInfo.processInfo.systemUptime
        guard lastLiveRatePublication == 0
                || now - lastLiveRatePublication >= 1
        else { return }
        lastLiveRatePublication = now
        lastTokensPerSecond = value
    }

    private func beginGenerationMetrics() {
#if DEBUG
        hasStartedGenerationForTokenizerObservation = true
#endif
        lastTokensPerSecond = 0
        liveGenerationStartedAt = nil
        liveGenerationUnits = 0
        lastLiveRatePublication = 0
    }

    /// Tokenizes the exact text/chat template that a `ChatSession` would use,
    /// including tool definitions and model-specific thinking context, without
    /// creating a session, mutating a KV cache, or evaluating model weights.
    /// Document-bearing runs use this authoritative count to reserve output
    /// room before streaming begins.
    func preflightTextContext(
        messages: [Chat.Message],
        tools: [ToolSpec]?,
        thinkingEnabled: Bool,
        reasoningStrength: ReasoningStrength = .high,
        computerObservation: Chat.Message? = nil,
        requiredLiteralMarkers: [String] = []
    ) async throws -> Int {
#if DEBUG
        if mlxFullHistoryTestingStream != nil {
            // The controller still constructs and bounds the exact structured
            // transcript. The fake backend intentionally has no tokenizer.
            let allMessages = messages + (computerObservation.map { [$0] } ?? [])
            if let mlxFullHistoryTestingPreflight {
                return try await mlxFullHistoryTestingPreflight(allMessages, tools)
            }
            return max(1, allMessages.reduce(0) { $0 + $1.content.utf8.count / 4 })
        }
#endif
        if isExternalMLXLoaded {
            guard requiredLiteralMarkers.isEmpty,
                  let binding = loadedModel?.externalEngine, let agent = binding.agent,
                  binding.isAuthorized, let session = externalSession else { throw ExternalAgentProtocol.Failure.unsupported }
            let prompt = try ExternalAgentProtocol.Prompt(
                messages: messages + (computerObservation.map { [$0] } ?? []), tools: tools ?? [],
                template: externalTemplate(thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength, agentMode: tools != nil || AgentPassScope.current != nil),
                dialect: agent.dialect,
                reasoningFields: externalReasoningFields)
            return try await session.count(prompt: prompt, cacheEpoch: ggufPrefixCacheEpoch)
        }
        guard let container else {
            throw NSError(
                domain: "LLMEngine.ContextPreflight",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "Model is not loaded"]
            )
        }
        let userInput = try Self.agentUserInput(
            messages: messages,
            computerObservation: computerObservation,
            defaultResize: CGSize(width: 1024, height: 1024),
            tools: tools,
            additionalContext: templateAdditionalContext(
                thinkingEnabled: thinkingEnabled,
                reasoningStrength: reasoningStrength, agentMode: tools != nil || AgentPassScope.current != nil
            ), architecture: loadedModel?.architecture
        )
        let input = try await Self.prepareOwnedInput(userInput, container: container,
                                                     inspection: ContextInspectionScope.pass)
        if !requiredLiteralMarkers.isEmpty {
            let tokens = input.text.tokens.asArray(Int.self)
            let rendered = await container.perform { context in context.tokenizer.decode(tokenIds: tokens) }
            try AgentModelHandoffPolicy.validateRenderedTemplate(rendered, markers: requiredLiteralMarkers)
        }
        return input.text.tokens.size
    }

    /// Computer screenshots have their own processing budget. MLX's resize
    /// applies to every image and can upscale, so apply its standard transform
    /// per image before disabling the shared resize for this one request.
    /// Explicit attachments keep their 1024px upper bound without upscaling; the bounded
    /// processor continues to own video extraction and all prepared-grid limits.
    nonisolated private static func agentUserInput(
        messages: [Chat.Message],
        computerObservation: Chat.Message?,
        defaultResize: CGSize,
        tools: [ToolSpec]?,
        additionalContext: [String: any Sendable]?,
        architecture: String?
    ) throws -> OwnedMLXUserInput {
        guard var observation = computerObservation else {
            return try OwnedMLXUserInput(UserInput(chat: messages, processing: .init(resize: defaultResize),
                             tools: tools, additionalContext: additionalContext))
        }
        guard observation.role == .user, observation.videos.isEmpty,
              observation.audios.isEmpty, observation.images.count <= 1 else {
            throw NSError(domain: "LLMEngine.AgentMedia", code: 4, userInfo: [
                NSLocalizedDescriptionKey: "The native Computer observation has unsupported media."
            ])
        }
        guard !observation.images.isEmpty else {
            let projected = MLXGemmaComputerObservationPolicy.integrating(observation,
                into: messages, architecture: architecture) ?? (messages + [observation])
            return try OwnedMLXUserInput(UserInput(chat: projected,
                             processing: .init(resize: defaultResize),
                             tools: tools, additionalContext: additionalContext))
        }
        var chat = try messages.map { message in
            var result = message
            result.images = try message.images.map { image in
                try Task.checkCancellation()
                let decoded = try image.asCIImage()
                try BoundedMLXMediaProcessor.validateExtent(decoded.extent, image: true)
                let longEdge = min(defaultResize.width, max(decoded.extent.width, decoded.extent.height))
                return .ciImage(MediaProcessing.apply(decoded,
                    processing: .init(resize: CGSize(width: longEdge, height: longEdge))))
            }
            return result
        }
        observation.images = try observation.images.map { image in
            try Task.checkCancellation()
            let decoded = try image.asCIImage()
            try BoundedMLXMediaProcessor.validateExtent(decoded.extent, image: true)
            let observationLimit: CGFloat = observation.content.hasPrefix("[Screenshot of the window launch_app opened for ")
                ? CGFloat(AppWindowCapture.maximumLongEdgePixels) : 640
            let longEdge = min(observationLimit, max(decoded.extent.width, decoded.extent.height))
            return .ciImage(MediaProcessing.apply(decoded,
                processing: .init(resize: CGSize(width: longEdge, height: longEdge))))
        }
        chat.append(observation)
        return try OwnedMLXUserInput(UserInput(chat: chat, processing: .init(resize: nil),
                         tools: tools, additionalContext: additionalContext))
    }

    /// `role:digest` of one message as the template receives it: what a cache
    /// break names ("history[i]/role") and what the stable head is made of.
    nonisolated static func agentSourceSegment(_ message: Chat.Message) -> String {
        let metadata = DefaultMessageGenerator().generate(message: message)
        let bytes = (try? JSONSerialization.data(withJSONObject: metadata, options: [.sortedKeys])) ?? Data(message.content.utf8)
        return message.role.rawValue + ":" + StableDigest.digest(data: bytes)
    }

    nonisolated private static func prepareOwnedInput(_ input: OwnedMLXUserInput,
        container: ModelContainer, inspection: ContextInspectionPass?,
        addGenerationPrompt: Bool? = nil, droppingLastChatMessage: Bool = false) async throws -> sending LMInput {
        try await ContextInspectionScope.$pass.withValue(inspection) {
            var materialized = try input.materialize()
            if droppingLastChatMessage, case .chat(let messages) = materialized.prompt {
                materialized.prompt = .chat(Array(messages.dropLast()))
            }
            if let addGenerationPrompt {
                var options = materialized.additionalContext ?? [:]
                options["add_generation_prompt"] = addGenerationPrompt
                materialized.additionalContext = options
            }
            return try await container.prepare(input: materialized)
        }
    }

    /// GGUF owns a separate tokenizer/context and therefore preflights through
    /// its actor rather than using the MLX container above. The runtime checks
    /// the exact formatted template plus its own bounded output clamp.
    func preflightGGUFContext(
        messages: [GGUFChatMessage],
        maximumOutputTokens: Int,
        reasoningStrength: ReasoningStrength = .high,
        toolPrompt: GGUFToolPromptMetadata? = nil,
        requiredLiteralMarkers: [String] = []
    ) async throws -> Int? {
#if DEBUG
        if ggufTestingStream != nil {
            if let ggufTestingPreflight {
                return try await ggufTestingPreflight(messages, maximumOutputTokens)
            }
            // The controller already exercises its exact bounded prompt shape;
            // this test-only harness has no tokenizer or model weights.
            return nil
        }
#endif
        guard let ggufRuntime else {
            throw NSError(domain: "LLMEngine.GGUF", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "GGUF model is not loaded"
            ])
        }
        var options = GGUFPromptOptions(reasoningStrength: reasoningStrength, tools: toolPrompt,
            declaredReasoningStrengths: declaredReasoningStrengths)
        options.isAgentPass = toolPrompt != nil || AgentPassScope.current != nil
        return try await ggufRuntime.preflight(
            messages: messages,
            maximumOutputTokens: maximumOutputTokens,
            options: options, requiredLiteralMarkers: requiredLiteralMarkers
        )
    }

    /// Research seam for the KV-reuse study: the exact prompt tokens a GGUF
    /// pass would decode, with no clear, decode or generation. See
    /// `GGUFRuntime.promptTokenIdentifiers`.
    func ggufPromptTokenIdentifiers(
        messages: [GGUFChatMessage],
        maximumOutputTokens: Int,
        reasoningStrength: ReasoningStrength = .high,
        toolPrompt: GGUFToolPromptMetadata? = nil
    ) async throws -> [Int32] {
        guard let ggufRuntime else {
            throw NSError(domain: "LLMEngine.GGUF", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "GGUF model is not loaded"
            ])
        }
        var options = GGUFPromptOptions(reasoningStrength: reasoningStrength, tools: toolPrompt,
            declaredReasoningStrengths: declaredReasoningStrengths)
        options.isAgentPass = toolPrompt != nil || AgentPassScope.current != nil
        return try await ggufRuntime.promptTokenIdentifiers(
            messages: messages,
            maximumOutputTokens: maximumOutputTokens,
            options: options
        )
    }

    /// Research seam: see `GGUFRuntime.partialTailRemovalProbe`. Debug-only,
    /// because unlike the prefix trace it mutates the live KV cache.
#if DEBUG
    func ggufPartialTailRemovalProbe(
        messages: [GGUFChatMessage],
        maximumOutputTokens: Int,
        reasoningStrength: ReasoningStrength = .high,
        toolPrompt: GGUFToolPromptMetadata? = nil
    ) async throws -> String {
        guard let ggufRuntime else {
            throw NSError(domain: "LLMEngine.GGUF", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "GGUF model is not loaded"
            ])
        }
        return try await ggufRuntime.partialTailRemovalProbe(
            messages: messages,
            maximumOutputTokens: maximumOutputTokens,
            options: GGUFPromptOptions(
                reasoningStrength: reasoningStrength,
                tools: toolPrompt,
                declaredReasoningStrengths: declaredReasoningStrengths
            )
        )
    }
#endif

    func ggufStream(
        messages: [GGUFChatMessage],
        temperature: Double,
        topP: Double,
        topK: Int = 0,
        sampling: GenerateParameters? = nil,
        maximumOutputTokens: Int,
        reasoningStrength: ReasoningStrength = .high,
        finalAnswerOnly: Bool = false,
        toolPrompt: GGUFToolPromptMetadata? = nil,
        chatIdentity: ChatRuntimeIdentity? = nil,
        reasoningBudget: Int? = nil,
        isAgentPass: Bool = false,
        isAgentMemoryReview: Bool = false,
        validatePreparedInput: (@Sendable () async throws -> Void)? = nil,
        validateSourceImmediatelyBeforeDispatch: (@Sendable () throws -> Void)? = nil
    ) throws -> AsyncThrowingStream<GGUFGenerationEvent, Error> {
        var actual = sampling ?? GenerateParameters(temperature: Float(temperature))
        actual.temperature = Float(temperature); actual.topP = Float(topP); actual.topK = topK
        lastGGUFPassSampling = AgentPassSampling(actual)
        if isAgentPass {
            lastAgentPassSampling = lastGGUFPassSampling
            lastAgentPassReasoning = AgentPassReasoning(thinkingEnabled: reasoningStrength != .none,
                level: reasoningStrength, budget: reasoningBudget, kind: AgentPassScope.reasoningBudgetKind)
        }
        guard (validatePreparedInput == nil) == (validateSourceImmediatelyBeforeDispatch == nil) else { throw KnowledgeError.stale }
        if validatePreparedInput != nil {
#if DEBUG
            guard !simulatesModelContinuityForTesting, ggufNativeWorkerForTesting == nil, ggufTestingStream == nil else { throw KnowledgeError.unsupported }
#endif
        }
        try validateManagedTextEntry(chat: chatIdentity, outputTokens: maximumOutputTokens,
            hasTools: toolPrompt?.names.isEmpty == false,
            hasMedia: messages.contains { !$0.mediaPaths.isEmpty || !$0.mediaData.isEmpty }, isAgentPass: isAgentPass)

        settlePromptCost(publish: false)
        let inspection = beginInspectionPass(backend: "GGUF")
        inspection?.recorder.attribute(messages.flatMap { message -> [ContextInputAttribution] in
            var hints: [ContextInputAttribution] = []
            if let thought = message.reasoningContent {
                hints.append(.init(text: thought, kind: .history, source: .model, role: message.role, tokenCategory: .reasoning))
            }
            return hints
        })
        inspection?.recorder.capture(inspection!.id, messages: messages.flatMap { message in
            [(message.role, message.nativeContent ?? message.content)] + (message.reasoningContent.map { [("assistant", $0)] } ?? [])
                + ContextInspectionRecorder.argumentRows(message.toolCalls) },
            toolsJSON: toolPrompt?.schemaJSON, mediaCount: messages.reduce(0) { $0 + $1.mediaPaths.count + $1.mediaData.count })
#if DEBUG
        try requireRealManagedProducerForTesting()
        try requireRealCompactPreparedInputModeForTesting()
        if realCompactPreparedInputObserverForTesting != nil,
           messages.contains(where: { !$0.mediaPaths.isEmpty || !$0.mediaData.isEmpty }) {
            throw RealCompactPreparedInputError.invalidInput
        }
        if let operation = ggufNativeWorkerForTesting {
            return try ownedGGUFStream { GGUFGeneration(operation: operation) }
        }
        if let ggufTestingStream {
            beginGenerationMetrics()
            phase = .generating
            return try ggufTestingStream(
                messages,
                temperature,
                topP,
                maximumOutputTokens
            )
        }
#endif
        guard let ggufRuntime else {
            throw NSError(domain: "LLMEngine.GGUF", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "GGUF model is not loaded"
            ])
        }
        let cacheEpoch = ggufPrefixCacheEpoch
        let strengths = declaredReasoningStrengths
        var options = GGUFPromptOptions(reasoningStrength: reasoningStrength, tools: toolPrompt,
            finalAnswerOnly: finalAnswerOnly, declaredReasoningStrengths: strengths, cacheEpoch: cacheEpoch)
#if DEBUG
        let producerSpan = try beginRealManagedSpanForTesting(chat: chatIdentity)
        options.realManagedProducerSpan = producerSpan
        activeRealManagedSpan = producerSpan
#endif
        if let validatePreparedInput {
            let revision = lifecycleRevision, lease = managedMemoryLease
            options.validatePreparedInput = { [weak self] in
                try await validatePreparedInput()
                guard let self else { throw KnowledgeError.stale }
                _ = try await self.revalidateLoadedModelContinuity()
                try await MainActor.run {
                    try Task.checkCancellation()
                    guard self.lifecycleRevision == revision, self.ggufRuntime === ggufRuntime,
                          self.managedMemoryLease === lease else { throw KnowledgeError.stale }
                    if let lease {
                        guard self.managedMemoryBridge?.isRetrievalTextMode == true else { throw KnowledgeError.stale }
                        try self.managedMemoryBridge?.validate(lease, outputTokens: maximumOutputTokens)
                    } else { try self.managedMemoryBridge?.validateMode(lease: nil) }
                }
            }
            options.validateSourceImmediatelyBeforeDispatch = validateSourceImmediatelyBeforeDispatch
        }
        options.contextInspection = inspection
        options.wallClock = AgentPassTimingScope.current?.clock
        options.generationTokenProgress = liveGenerationTokenProgress
        options.promptProcessingProgress = livePromptProcessingProgress
        options.reasoningBudget = reasoningStrength == .none ? nil : reasoningBudget
        options.isAgentPass = isAgentPass
        options.stoppedPassCapture = isAgentPass ? agentStoppedPassCapture : nil
        options.passCapture = isAgentPass ? AgentPassScope.current : nil
        if isAgentPass {
            let boundaryState = AgentForeignRoleBoundaryState()
            agentForeignRoleBoundaryState = boundaryState
            options.foreignRoleBoundaryState = boundaryState
        }
        options.isAgentMemoryReview = isAgentMemoryReview
        let finalOptions = options
        return try ownedGGUFStream { [actual] in
            await ggufRuntime.generate(
                messages: messages,
                temperature: Float(temperature),
                topP: Float(topP),
                topK: topK,
                sampling: actual,
                maximumOutputTokens: maximumOutputTokens,
                options: finalOptions
            )
        }
    }

    private func ownedGGUFStream(
        start: @escaping @Sendable () async -> GGUFGeneration
    ) throws -> AsyncThrowingStream<GGUFGenerationEvent, Error> {
        guard activeGGUFGeneration == nil, activeGGUFDrainCount == 0,
              activeGGUFModelReleaseCount == 0 else {
            throw NSError(domain: "LLMEngine.GGUF", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "The previous GGUF generation is still finishing."
            ])
        }
        beginGenerationMetrics()
        phase = .generating
        let costPassID = beginPromptCostPass(.gguf)
        let invalidation = sessionInvalidation?.task
        return AsyncThrowingStream { continuation in
            let identifier = UUID()
            let task = Task {
                await GGUFBridgeTaskContext.$identifier.withValue(identifier) {
                    await invalidation?.value
                    let worker = await start()
#if DEBUG
                    self._generationStreamStartCountForTesting += 1
                    self.ggufWorkerStartedCount += 1
#endif
                    var failure: Error?
                    var completion: GGUFGenerationInfo?
                    await withTaskCancellationHandler {
                        do {
                            try Task.checkCancellation()
                            for try await event in worker.stream {
                                try Task.checkCancellation()
                                if case .info(let info) = event { completion = info }
                                continuation.yield(event)
                            }
                            try Task.checkCancellation()
                        } catch {
                            failure = error
                            worker.cancel()
                        }
                        // Stream cancellation/finish does not prove native
                        // completion. This join is inside the owned outer task.
                        let joined = await worker.waitForCompletion()
                        // This is the bridge task, never the worker task it
                        // created. Do not count/release an impossible self-join.
                        precondition(joined, "GGUF bridge cannot join itself as a native worker")
                    } onCancel: {
                        worker.cancel()
                    }
#if DEBUG
                    self.ggufWorkerJoinedCount += 1
                    self.activeRealManagedSpan?.joined(); self.activeRealManagedSpan = nil
#endif
                    // The native worker has joined; a failed or cancelled pass
                    // completes nothing and its pending cost is cleared later.
                    if failure == nil, !Task.isCancelled, let completion {
#if DEBUG
                        GGUFCompletionObserverForTesting.completed?(completion)
#endif
                        self.measurePromptCost(costPassID) {
                            ModelPassPromptCost(passID: costPassID, generation: $0, backend: .gguf,
                                promptTokens: completion.promptTokenCount,
                                cachedTokens: completion.cachedPromptTokens,
                                evaluatedTokens: completion.evaluatedPromptTokens,
                                prefixReuseSupported: completion.prefixReuseSupported)
                        }
                        self.completePromptCost(costPassID, prefillSeconds: completion.prefillSeconds)
                    }
                    // Retire before publishing normal completion: Agent tool
                    // loops may immediately start the next legitimate pass.
                    if self.activeGGUFGeneration?.id == identifier {
                        self.activeGGUFGeneration = nil
                    }
                    if let failure {
                        continuation.finish(throwing: failure)
                    } else {
                        continuation.finish()
                    }
                }
            }
            activeGGUFGeneration = GGUFGenerationOwner(id: identifier, task: task)
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    func externalTemplate(thinkingEnabled: Bool, reasoningStrength: ReasoningStrength,
                          agentMode: Bool = AgentPassScope.current != nil) -> [String: String] {
        (templateAdditionalContext(thinkingEnabled: thinkingEnabled,
            reasoningStrength: reasoningStrength, agentMode: agentMode) ?? [:]).compactMapValues { value in
                if let flag = value as? Bool { return flag ? "true" : "false" }
                return value as? String
            }
    }

    func externalPromptTokenCount(messages: [[String: String]], thinkingEnabled: Bool,
                                  reasoningStrength: ReasoningStrength) async throws -> Int {
        guard let session = externalSession, isExternalMLXLoaded else { throw ExternalMLXEngine.SessionError.closed }
        return try await session.count(messages: messages,
            template: externalTemplate(thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength), cacheEpoch: ggufPrefixCacheEpoch)
    }

    func externalChatStream(messages: [[String: String]], parameters: GenerateParameters,
        thinkingEnabled: Bool, reasoningStrength: ReasoningStrength,
        chat: ChatRuntimeIdentity) async throws -> (Int, AsyncThrowingStream<Generation, Error>) {
        try await externalStream(messages: messages, prompt: nil, parameters: parameters,
            thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength, chat: chat)
    }

    private func externalStream(messages: [[String: String]], prompt: ExternalAgentProtocol.Prompt?,
        parameters: GenerateParameters, thinkingEnabled: Bool, reasoningStrength: ReasoningStrength,
        chat: ChatRuntimeIdentity?, validateInput: (@Sendable () async throws -> Void)? = nil
    ) async throws -> (Int, AsyncThrowingStream<Generation, Error>) {
        try await waitForResourceAdmission()
        await waitForSessionInvalidation()
        try Task.checkCancellation()
        guard let session = externalSession, isExternalMLXLoaded, activeExternalGeneration == nil else {
            throw ExternalMLXEngine.SessionError.closed
        }
        settlePromptCost(publish: false)
        if let chat { try validateManagedTextEntry(chat: chat, outputTokens: parameters.maxTokens, isAgentPass: prompt != nil) }
        else {
            try rejectManagedAuxiliaryEntry()
            guard loadedModel?.externalEngine?.isAuthorized == true,
                  loadedModel?.externalEngine?.agent?.dialect == prompt?.dialect else {
                throw ExternalAgentProtocol.Failure.unsupported
            }
        }
        if prompt == nil { _ = try await revalidateLoadedModelContinuity() }
        let revision = lifecycleRevision
        let sessionEpoch = ggufPrefixCacheEpoch
        let template = externalTemplate(thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength)
        let counted: ExternalMLXEngine.Session.PromptCount
        if let prompt { counted = try await session.countedPrompt(prompt: prompt, cacheEpoch: sessionEpoch) }
        else { counted = try await session.countedPrompt(messages: messages, template: template, cacheEpoch: sessionEpoch) }
        let count = counted.tokens
        try Task.checkCancellation()
        try await validateInput?()
        await waitForSessionInvalidation()
        guard revision == lifecycleRevision, session === externalSession,
              sessionEpoch == ggufPrefixCacheEpoch else { throw CancellationError() }
        if case let .exceeds(required, limit) = ContextBudgetPolicy.decision(promptTokens: count,
            reservedOutputTokens: parameters.maxTokens ?? 4096, contextLimit: effectiveContextTokens) {
            throw ChatContentLimitError.contextWindowExceeded(requiredTokens: required, limit: limit)
        }
        let passTokens = ModelLoadMemory.passMemoryTokens(promptTokens: count)
        var memory = (physical: HostMemory.physicalBytes, used: SystemMemoryMetrics.usedPhysicalBytes())
#if DEBUG
        if let injected = externalPassMemoryForTesting { memory = injected }
#endif
        if let model = loadedModel, let shortfall = ModelLoadMemory.externalPassShortfall(model: model,
            tokens: passTokens,
            overcommit: loadedWithMemoryOvercommit, physical: memory.physical, used: memory.used) {
            throw ChatContentLimitError.contextMemoryShortage(tokens: passTokens,
                neededBytes: shortfall.needed, availableBytes: shortfall.available)
        }
        let inspection = beginInspectionPass(backend: "External MLX")
        if let inspection {
            inspection.recorder.capture(inspection.id,
                messages: prompt?.messages.flatMap { message in
                    [(message.role, message.content)] + ContextInspectionRecorder.argumentRows((message.tool_calls ?? []).map { call in
                        ToolCall(function: .init(name: call.function.name, arguments: call.function.arguments))
                    })
                }
                    ?? messages.map { ($0["role"] ?? "", $0["content"] ?? "") },
                toolsJSON: prompt.flatMap { try? String(data: JSONEncoder().encode($0.tools), encoding: .utf8) }, mediaCount: 0)
        }
        beginGenerationMetrics()
        phase = .generating
        lastQwenPassMetrics = nil
        let costPassID = beginPromptCostPass(.externalMLX)
        let contextLimit = effectiveContextTokens ?? 8192
        let reasoningBudget = prompt == nil ? nil
            : agentReasoningBudget(thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength)
        if prompt != nil { lastAgentPassSampling = AgentPassSampling(parameters) }
        let promptProgress = livePromptProcessingProgress
        let generationProgress = liveExternalGenerationProgress
        let stoppedPassCapture = prompt == nil ? nil : agentStoppedPassCapture
        let pair = AsyncThrowingStream<Generation, Error>.makeStream()
        let id = UUID()
        let task = Task { @MainActor in
            var failure: Error?
            await withTaskCancellationHandler {
                do {
                    try Task.checkCancellation()
                    let stream = try await session.chatStream(messages: messages, parameters: parameters,
                        template: template, contextLimit: contextLimit, prompt: prompt,
                        reasoningBudget: reasoningBudget, promptProgress: promptProgress,
                        generationProgress: generationProgress, stoppedPassCapture: stoppedPassCapture,
                        inspection: inspection, cacheEpoch: sessionEpoch)
                    var completion: GenerateCompletionInfo?
                    for try await event in stream {
                        try Task.checkCancellation()
                        guard revision == self.lifecycleRevision else { throw CancellationError() }
                        if case .info(let info) = event { completion = info }
                        pair.continuation.yield(event)
                    }
                    try Task.checkCancellation()
                    // A generation measurement the worker did not send stays unknown.
                    if let completion, completion.stopReason != .cancelled,
                       let cost = await session.lastGenerationCost {
                        let total = cost.promptTokens.flatMap { $0 >= 0 ? $0 : nil }
                        let reused = cost.reusedTokens.flatMap { reused in
                            total.flatMap { reused >= 0 && reused <= $0 ? reused : nil }
                        }
                        self.measurePromptCost(costPassID) {
                            ModelPassPromptCost(passID: costPassID, generation: $0, backend: .externalMLX,
                                promptTokens: total, cachedTokens: reused,
                                evaluatedTokens: reused.flatMap { cached in total.map { $0 - cached } })
                        }
                        self.completePromptCost(costPassID, prefillSeconds: cost.prefillSeconds)
                    }
                    // The worker's own cache record, in the same line as the
                    // in-process runtime: measured reuse only through
                    // plain chat, never on an Agent step.
                    if prompt != nil, let reuse = await session.lastReuse {
                        self.lastQwenPassMetrics = .init(sessionID: session.metricsID,
                            logicalPromptTokens: reuse.prompt, newlyEvaluatedTokens: max(0, reuse.prompt - reuse.reused),
                            reusedPrefixTokens: reuse.reused,
                            invalidationReason: reuse.reused == 0 ? "external cache: " + (reuse.note ?? "miss") : nil,
                            generatedTokens: nil, prefillSeconds: nil, decodeSeconds: nil, toolCallCount: 0)
                    }
                } catch { failure = error; await session.stop() }
            } onCancel: { Task { await session.stop() } }
            if self.activeExternalGeneration?.id == id { self.activeExternalGeneration = nil }
            self.refreshSystemMemory()
            if let failure { pair.continuation.finish(throwing: failure) }
            else { pair.continuation.finish() }
        }
        activeExternalGeneration = (id, task)
        pair.continuation.onTermination = { termination in
            if case .cancelled = termination { task.cancel() }
        }
        return (count, pair.stream)
    }

    private func finishExternalGeneration(cancel: Bool) async {
        if let active = activeExternalGeneration {
            if cancel { active.task.cancel() }
            await active.task.value
            if activeExternalGeneration?.id == active.id { activeExternalGeneration = nil }
        }
        if let session = externalSession, !(await session.isRunning) {
            await session.shutdown()
            lastExternalShutdownReason = await session.shutdownReason
            if externalSession === session { externalSession = nil; releaseCurrentModel() }
        }
    }

    /// Qwen4 MoE reads its n-gram tables from the model's files while it
    /// answers. A decode step cannot fail, so a failed read is checked when the
    /// pass ends: the pass then ends with an error instead of its completion,
    /// and the model is unloaded once the pass is finished.
    private func checkingDiskBackedParameters(
        _ stream: AsyncThrowingStream<Generation, Error>
    ) -> AsyncThrowingStream<Generation, Error> {
        guard loadedKeepsParametersOnDisk, let container else { return stream }
        return Self.checkingDiskBackedParameters(stream, check: {
            try await container.perform { try ($0.model as? any DiskBackedParametersModel)?.checkDiskBackedParameters() }
        }, failed: { [weak self] in self?.diskBackedParametersFailed = true })
    }

    nonisolated static func checkingDiskBackedParameters(
        _ stream: AsyncThrowingStream<Generation, Error>,
        check: @escaping @Sendable () async throws -> Void,
        failed: @escaping @MainActor @Sendable () -> Void
    ) -> AsyncThrowingStream<Generation, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                var completion: Generation?
                do {
                    for try await item in stream {
                        if case .info = item { completion = item } else { continuation.yield(item) }
                    }
                } catch {
                    continuation.finish(throwing: error)
                    return
                }
                do { try await check() } catch {
                    await failed()
                    continuation.finish(throwing: MLXDiskBackedParametersError.unreadable)
                    return
                }
                if let completion { continuation.yield(completion) }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func unloadAfterDiskBackedParameterFailure() async {
        guard diskBackedParametersFailed else { return }
        diskBackedParametersFailed = false
        await unload()
    }

    func generationFinished() async {
        livePromptProcessingProgress.finish()
        liveExternalGenerationProgress.finish()
        settlePromptCost(publish: false)
        await finishExternalGeneration(cancel: true)
        guard await drainActiveManagedMLXPreparation(cancel: true) else { return }
        await drainActiveGenerationSession()
        await drainActiveMLXFullHistoryGeneration(cancel: true)
        guard await drainActiveGGUFGeneration() else { return }
        finishManagedGenerationIfJoined()
        liveGenerationTokenProgress.finish()
        if phase == .generating, activeGGUFGeneration == nil {
            phase = isModelLoaded ? .ready : .idle
        }
        await unloadAfterDiskBackedParameterFailure()
    }

    /// The Agent driver joins each producer before dispatching its calls or
    /// starting a child pass. Healthy MLX completion retains the exact-prefix
    /// cache; only interruption/Stop cancels and invalidates that cache.
    func finishAgentPass(cancel: Bool) async {
        if cancel, let pass = inspectionPass { pass.recorder.cancelMeasurements(passID: pass.id) }
        livePromptProcessingProgress.finish()
        liveExternalGenerationProgress.finish()
        if cancel { settlePromptCost(publish: false) }
        await finishExternalGeneration(cancel: cancel)
        guard await drainActiveManagedMLXPreparation(cancel: cancel) else { return }
        await drainActiveGenerationSession()
        await drainActiveMLXFullHistoryGeneration(cancel: cancel)
        guard await drainActiveGGUFGeneration(cancel: cancel) else { return }
        finishManagedGenerationIfJoined()
        if phase == .generating,
           activeGenerationSession == nil,
           activeMLXFullHistoryGeneration == nil,
           activeGGUFGeneration == nil {
            phase = isModelLoaded ? .ready : .idle
        }
        // Every producer has joined: only now may a healthy pass's cost appear.
        liveGenerationTokenProgress.finish()
        if !cancel { settlePromptCost(publish: true) }
        await unloadAfterDiskBackedParameterFailure()
    }

    private func drainActiveManagedMLXPreparation(cancel: Bool) async -> Bool {
        guard let owner = activeManagedMLXPreparation else { return true }
        if cancel { owner.task.cancel() }
        guard ManagedMLXPreparationContext.identifier != owner.id else { return false }
        _ = await withTaskCancellationHandler(operation: { await owner.task.result }, onCancel: { owner.task.cancel() })
        if activeManagedMLXPreparation?.id == owner.id { activeManagedMLXPreparation = nil }
        return true
    }

    @discardableResult
    private func drainActiveGGUFGeneration(cancel: Bool = true) async -> Bool {
        guard let owner = activeGGUFGeneration else { return true }
        if cancel { owner.task.cancel() }
        guard GGUFBridgeTaskContext.identifier != owner.id else { return false }
        activeGGUFDrainCount += 1
        defer { activeGGUFDrainCount -= 1 }
        await withTaskCancellationHandler {
            await owner.task.value
        } onCancel: { [task = owner.task] in
            task.cancel()
        }
        if activeGGUFGeneration?.id == owner.id {
            activeGGUFGeneration = nil
        }
        return true
    }

    private func drainActiveMLXFullHistoryGeneration(
        cancel: Bool
    ) async {
        guard let owner = activeMLXFullHistoryGeneration else { return }
        if cancel { owner.cancel() }
        // A healthy pass must preserve its prefix, but Stop arriving during
        // this join still has to reach the unstructured producer. Continue
        // awaiting that same task after forwarding cancellation.
        await withTaskCancellationHandler {
            await owner.join()
        } onCancel: {
            owner.cancel()
        }
        if activeMLXFullHistoryGeneration === owner {
            if let bits = owner.memoryRecovery?.effectiveBits { agentEffectiveKVBits = bits }
#if DEBUG
            activeRealManagedSpan?.joined(); activeRealManagedSpan = nil
#endif
            if owner.wasCancelled {
                let retained = owner.passCapture?.wasRequested == true && owner.memoryRecovery?.failure == nil
                    ? qwenContinuation?.retainSoftInterruptedPrefix() : qwenContinuation?.demoteToCheckpoint()
                if retained != true {
                    retireContinuation(owner.memoryRecovery?.failure.map(MLXContinuationLoss.failedPass)
                        ?? MLXContinuationLoss.stoppedPass)
                }
                if owner.passCapture?.wasRequested == true {
                    owner.passCapture?.recordCacheRetention(retained == true ? "native_validated_prefix" : "discarded",
                        tokens: qwenContinuation?.promptTokens.count)
                }
                lastQwenPassMetrics = nil
                if let passID = owner.promptCostPassID { discardPromptCost(passID) }
            } else if let passID = owner.promptCostPassID, let info = owner.completedInfo {
                completePromptCost(passID, prefillSeconds: info.promptTime.isFinite && info.promptTime >= 0
                    ? owner.chunkedPrefillSeconds + info.promptTime : nil)
            }
            activeMLXFullHistoryGeneration = nil
        }
    }

    /// Diagnostic only: re-encode bounded retained text using an already
    /// loaded tokenizer, without templates, inference, or cache mutation.
    /// This is not a count of original sampled IDs (BPE boundaries can differ).
    func retainedAgentTextTokenCount(_ text: String) async -> Int? {
        guard text.utf8.count <= AgentStoppedPassCapture.maximumBytes + 64 else { return nil }
        if let externalSession { return await externalSession.rawTextTokenCount(text) }
        if let ggufRuntime { return try? await ggufRuntime.rawTextTokenCount(text) }
        if let container {
            return await container.perform { $0.tokenizer.encode(text: text, addSpecialTokens: false).count }
        }
#if DEBUG
        // Synthetic controller models may supply their own raw-text counter.
        // Concrete runtime tokenizers above always retain precedence.
        if mlxFullHistoryTestingStream != nil, let count = mlxFullHistoryTestingRawTokenCount { return count(text) }
#endif
        return nil
    }

    // MARK: - Agent mode

    private var agentSession: ChatSession?
    private struct AgentContinuationObserver {
        weak var owner: AnyObject?
        let invalidate: @MainActor (ChatRuntimeIdentity?) -> Void
    }
    @ObservationIgnored private var agentContinuationObservers: [ObjectIdentifier: AgentContinuationObserver] = [:]

    func observeAgentContinuations(owner: AnyObject,
                                  invalidate: @escaping @MainActor (ChatRuntimeIdentity?) -> Void) {
        agentContinuationObservers = agentContinuationObservers.filter { $0.value.owner != nil }
        agentContinuationObservers[ObjectIdentifier(owner)] = .init(owner: owner, invalidate: invalidate)
    }

    private func invalidateAgentContinuations(_ identity: ChatRuntimeIdentity?) {
        agentContinuationObservers = agentContinuationObservers.filter { $0.value.owner != nil }
        for observer in agentContinuationObservers.values { observer.invalidate(identity) }
    }
    private var qwenContinuation: QwenContinuationBox? {
        didSet {
            if oldValue?.sessionID != qwenContinuation?.sessionID,
               !AgentMemoryReviewScope.preservesCheckpoint, !AgentDiskPromptCacheScope.isAuxiliary {
                invalidateAgentContinuations(nil)
            }
        }
    }
    /// Why a cache is no longer held, and whose it was: the Agent conversation
    /// it was made for, or, for a cache made without a chat identity (ordinary
    /// chat, a subagent, a memory review), the fingerprint that tells its
    /// conversation from another.
    private struct ContinuationLoss {
        let reason: String
        let chatID: UUID?
        let fingerprint: QwenStructuredContinuationPolicy.Fingerprint

        init(reason: String, chatID: UUID?, fingerprint: QwenStructuredContinuationPolicy.Fingerprint) {
            self.reason = reason; self.chatID = chatID; self.fingerprint = fingerprint
        }
        init(reason: String, cache: QwenContinuationBox) {
            self.init(reason: reason, chatID: cache.agentChatID, fingerprint: cache.fingerprint)
        }
        /// Whether this is the entry a pass takes: that of its Agent chat
        /// `chatID`, or one left without a chat identity by a cache with the
        /// pass's `fingerprint`.
        func belongs(to chatID: UUID?, _ fingerprint: QwenStructuredContinuationPolicy.Fingerprint) -> Bool {
            self.chatID == nil ? self.fingerprint == fingerprint : self.chatID == chatID
        }
        /// Whether `cache` was made for the conversation of a pass: for its
        /// Agent chat `chatID`, or, when the pass has no chat identity,
        /// without one and with the pass's `fingerprint`.
        static func isCache(_ cache: QwenContinuationBox, of chatID: UUID?,
                            _ fingerprint: QwenStructuredContinuationPolicy.Fingerprint) -> Bool {
            cache.agentChatID == chatID && (chatID != nil || cache.fingerprint == fingerprint)
        }
    }
    /// The caches that are no longer held, most recent last: of foreground
    /// conversations (`false`) and inside a subagent or memory review
    /// (`true`). Written where a cache is retired or replaced; the next cache
    /// plan of the conversation takes its entry, and its full read then names
    /// it. See `MLXContinuationLoss`.
    @ObservationIgnored private var continuationLosses: [Bool: [ContinuationLoss]] = [:]
    /// Scopes in which an entry had to be dropped. A plan that finds none
    /// there can no longer tell a cold start from a forgotten loss.
    @ObservationIgnored private var continuationLossesDropped: Set<Bool> = []
    private static let continuationLossLimit = 32

    private var continuationLossScope: Bool {
        AgentDiskPromptCacheScope.isAuxiliary || AgentMemoryReviewScope.preservesCheckpoint
    }

    private func recordContinuationLoss(_ loss: ContinuationLoss, scope: Bool) {
        var losses = continuationLosses[scope] ?? []
        losses.removeAll { $0.chatID == loss.chatID && ($0.chatID != nil || $0.fingerprint == loss.fingerprint) }
        losses.append(loss)
        if losses.count > Self.continuationLossLimit {
            losses.removeFirst(losses.count - Self.continuationLossLimit)
            continuationLossesDropped.insert(scope)
        }
        continuationLosses[scope] = losses
    }

    /// The entry of the conversation a plan is made for, removed.
    private func takeContinuationLoss(scope: Bool, chatID: UUID?,
                                      fingerprint: QwenStructuredContinuationPolicy.Fingerprint) -> ContinuationLoss? {
        guard var losses = continuationLosses[scope],
              let loss = losses.last(where: { $0.belongs(to: chatID, fingerprint) }) else { return nil }
        losses.removeAll { $0.belongs(to: chatID, fingerprint) }
        continuationLosses[scope] = losses
        return loss
    }

    /// Retires the live cache and remembers why for the next pass's receipt.
    private func retireContinuation(_ reason: String) {
        if let live = qwenContinuation {
            recordContinuationLoss(.init(reason: reason, cache: live), scope: continuationLossScope)
        }
        qwenContinuation = nil
    }
    private(set) var agentEffectiveKVBits: Int?

    /// A task snapshot can restore its effective storage choice without
    /// changing the user's requested KV mode or the continuation fingerprint.
    /// A model whose cache stays unquantized ignores a saved 8-bit adaptation.
    func configureAgentEffectiveKVBits(_ bits: Int?) {
        agentEffectiveKVBits = bits == 8 && !loadedModelKeepsUnquantizedKVCache ? 8 : nil
    }

    private var loadedModelKeepsUnquantizedKVCache: Bool {
        MLXPromptSafetyPolicy.keepsUnquantizedKVCache(architecture: loadedModel?.architecture)
    }

    /// Whether Agent memory recovery may convert the loaded model's cache.
    nonisolated static func recoveryMayQuantizeKVCache(_ model: any LanguageModel, architecture: String?) -> Bool {
        model is any QuantizedKVCacheSupporting
            && !MLXPromptSafetyPolicy.keepsUnquantizedKVCache(architecture: architecture)
    }
    @ObservationIgnored private var agentPromptCacheIdentity: AgentPromptCacheIdentity?
    @ObservationIgnored private var agentPromptCacheLiveChatID: UUID?
    @ObservationIgnored private var agentPromptCacheTranscriptData: Data?
    @ObservationIgnored private var agentPromptCacheWriteTicket: AgentPromptCacheStore.WriteTicket?
    @ObservationIgnored private var evaluatedAgentPromptCacheIdentity: AgentPromptCacheIdentity?

    func configureAgentPromptCache(chatID: UUID, taskID: UUID, allowsRestore: Bool,
                                   promptSettings: String) async {
        guard !AgentDiskPromptCacheScope.isAuxiliary, !AgentMemoryReviewScope.preservesCheckpoint else { return }
        agentPromptCacheIdentity = nil
        agentPromptCacheTranscriptData = nil
        agentPromptCacheWriteTicket = nil
        evaluatedAgentPromptCacheIdentity = nil
        guard !isExternalMLXLoaded, ggufRuntime == nil, container != nil,
              let model = loadedModel, let modelFingerprint = loadedModelContinuityFingerprint else { return }
        let path = model.sourceURL.resolvingSymlinksInPath().path
        let templateHash = await Task.detached(priority: .utility) {
            Self.agentPromptTemplateHash(at: URL(fileURLWithPath: path))
        }.value
        guard let templateHash, loadedModel?.id == model.id,
              loadedModelContinuityFingerprint == modelFingerprint else { return }
        let identity = AgentPromptCacheIdentity(chatID: chatID, taskID: taskID,
            modelPath: path, modelFingerprint: modelFingerprint, templateSHA256: templateHash,
            settings: ["promptSettings": promptSettings])
        if agentPromptCacheLiveChatID != chatID {
            // The conversation that held the live cache says so when it returns
            // and finds nothing; the one that takes over has its own reason, or a cold start.
            retireContinuation(MLXContinuationLoss.otherConversation)
        }
        agentPromptCacheLiveChatID = chatID
        agentPromptCacheIdentity = identity
        agentPromptCacheTranscriptData = nil
        if !allowsRestore {
            _ = await Task.detached(priority: .utility) { try? AgentPromptCacheStore.shared.delete(chatID: chatID) }.value
        }
        agentPromptCacheWriteTicket = AgentPromptCacheStore.shared.beginSnapshot(chatID: chatID)
    }

    nonisolated private static func agentPromptTemplateHash(at directory: URL) -> String? {
        // Native tokenizers may use a JSON sidecar as well as Jinja or the
        // tokenizer config. Pin all sources instead of guessing precedence.
        var sources = Data("native-mlx-template/\(StableDigest.runtimeIdentifier)".utf8)
        for name in ["chat_template.jinja", "chat_template.json", "tokenizer_config.json"] {
            let url = directory.appendingPathComponent(name)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            guard let data = try? BoundedFileReader.completeData(at: url, maximumBytes: 8 * 1024 * 1024) else { return nil }
            sources.append(Data("\n\(name):\(data.count):".utf8))
            sources.append(data)
        }
        return StableDigest.digest(data: sources)
    }

    func setAgentPromptCacheTranscript(_ data: Data?) {
        guard !AgentDiskPromptCacheScope.isAuxiliary, !AgentMemoryReviewScope.preservesCheckpoint else { return }
        agentPromptCacheTranscriptData = data
    }

    func agentPromptCacheTranscript() async -> Data? {
        guard !AgentDiskPromptCacheScope.isAuxiliary, !AgentMemoryReviewScope.preservesCheckpoint else { return nil }
        guard let identity = agentPromptCacheIdentity else { return nil }
        return await Task.detached(priority: .utility) {
            do { return try AgentPromptCacheStore.shared.transcript(identity: identity) }
            catch {
                Logger(subsystem: "io.github.abgitdev.llmmini", category: "PromptCache").info(
                    "Agent prompt cache cold fallback: \(String(describing: error), privacy: .public)")
                return nil
            }
        }.value
    }

    func finishAgentPromptCache(chatID: UUID, taskID: UUID, resumable: Bool) async {
        guard !AgentDiskPromptCacheScope.isAuxiliary, !AgentMemoryReviewScope.preservesCheckpoint else { return }
        guard let identity = agentPromptCacheIdentity,
              identity.chatID == chatID, identity.taskID == taskID else { return }
        if resumable, let container, let live = qwenContinuation,
           let evaluatedIdentity = evaluatedAgentPromptCacheIdentity,
           let ticket = agentPromptCacheWriteTicket {
            let transcript = agentPromptCacheTranscriptData
            await container.perform { _ in
                guard let checkpoint = live.checkpoint, checkpoint.tokenCount > live.diskPrefixTokens,
                      live.isTextPrefix(checkpoint.tokenCount),
                      let cache = try? checkpoint.restoredCache(from: live.cache) else { return }
                _ = Self.saveAgentPromptPrefix(cache: cache, state: checkpoint.state, tokens: live.promptTokens,
                    evaluated: checkpoint.tokenCount, stablePrefixTokens: live.stablePrefixTokens, identity: evaluatedIdentity, ticket: ticket, transcript: transcript)
            }
        } else if !resumable {
            _ = await Task.detached(priority: .utility) { try? AgentPromptCacheStore.shared.delete(chatID: chatID) }.value
        }
        agentPromptCacheIdentity = nil
        agentPromptCacheTranscriptData = nil
        agentPromptCacheWriteTicket = nil
        evaluatedAgentPromptCacheIdentity = nil
    }

    nonisolated private static func effectiveDiskIdentity(_ identity: AgentPromptCacheIdentity?, cache: [KVCache]) -> AgentPromptCacheIdentity? {
        guard let identity else { return nil }
        func bits(_ layers: [KVCache]) -> Set<Int> {
            layers.reduce(into: Set<Int>()) { result, layer in
                if let list = layer as? CacheList { result.formUnion(bits(MLXPromptCheckpointPolicy.children(of: list))) }
                else if let quantized = layer as? QuantizedKVCache { result.insert(quantized.bits) }
            }
        }
        let precision = bits(cache)
        guard precision.count <= 1 else { return nil }
        var settings = identity.settings
        settings["effectiveKVBits"] = precision.first.map(String.init) ?? "off"
        return .init(chatID: identity.chatID, taskID: identity.taskID, modelPath: identity.modelPath,
            modelFingerprint: identity.modelFingerprint, templateSHA256: identity.templateSHA256, settings: settings)
    }

    /// Recurrent state cannot be rewound after decode. Spill the evaluated
    /// prefix before decode without copying it into an unaffordable RAM snapshot.
    @discardableResult
    nonisolated private static func saveAgentPromptPrefix(cache: [KVCache], state: LMOutput.State?,
        tokens: [Int], evaluated: Int, stablePrefixTokens: Int, identity: AgentPromptCacheIdentity?,
        ticket: AgentPromptCacheStore.WriteTicket?, transcript: Data?,
        diagnostics: AgentPromptCachePassDiagnostics? = nil) -> Bool {
        guard let identity = effectiveDiskIdentity(identity, cache: cache), let ticket,
              evaluated > 0, evaluated <= tokens.count, evaluated <= stablePrefixTokens,
              MLXAgentCacheReusePolicy.checkpointIsAligned(cache, to: evaluated) else { return false }
        guard !Task.isCancelled,
              let workspace = AgentPromptCacheStore.serializationWorkspaceBytes(cache: cache, state: state,
                transcript: transcript, identity: identity) else { return false }
        let tokenBytes = UInt64(evaluated).multipliedReportingOverflow(by: UInt64(MemoryLayout<Int>.stride))
        let total = UInt64(workspace).addingReportingOverflow(tokenBytes.partialValue)
        guard !tokenBytes.overflow, !total.overflow else { return false }
        let observation = NativeMLXRuntimeTelemetry.snapshot(reserveBytes: 0)
        let demand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: 0, workspaceBytes: total.partialValue)
        let decision = NativeMLXMemoryPlanner.plan(snapshot: observation, demand: demand, alreadyReclaimed: true)
        diagnostics?.recordMemoryDecision(.init(stage: "serialization", pendingTokens: 0,
            cacheTokens: evaluated, effectiveKVBits: Int(identity.settings["effectiveKVBits"] ?? ""),
            snapshot: observation, demand: demand, decision: decision, recoveryActions: []))
        guard decision == .proceed else { return false }
        do {
            let bytes = try AgentPromptCacheStore.shared.save(cache: cache, state: state,
                prefixTokens: Array(tokens.prefix(evaluated)), identity: identity, ticket: ticket,
                transcript: transcript)
            Logger(subsystem: "io.github.abgitdev.llmmini", category: "PromptCache").info(
                "Agent prompt cache saved tokens=\(evaluated) bytes=\(bytes)")
            diagnostics?.record("prompt cache spill written \(evaluated) tokens to disk (\(bytes) bytes)")
            return true
        } catch {
            Logger(subsystem: "io.github.abgitdev.llmmini", category: "PromptCache").info(
                "Agent prompt cache save skipped: \(String(describing: error), privacy: .public)")
            diagnostics?.record("prompt cache spill skipped: \(String(describing: error))")
            return false
        }
    }
    private(set) var lastQwenPassMetrics: QwenPassMetrics?
    /// The last healthy, joined pass's measured prompt cost. It is cleared
    /// when a pass starts, fails or is cancelled; see `ModelPassPromptCost`.
    @ObservationIgnored private(set) var completedPromptCost: ModelPassPromptCost?
    @ObservationIgnored private var pendingPromptCost: (measured: ModelPassPromptCost, completed: ModelPassPromptCost?)?
    @ObservationIgnored private var promptCostGeneration: UInt64 = 0
    /// The running pass whose cost can be published when it joins.
    var promptCostPassID: UUID? { pendingPromptCost?.measured.passID }
    /// Why the external worker stopped under a running model, if it did.
    private(set) var lastExternalShutdownReason: String?

    /// The session of the live Agent prompt cache, if any.
    /// A memory review reuses the live prefix but cannot replace the foreground
    /// checkpoint. Restoration needs no second snapshot or weight allocation.
    func withPreservedAgentContinuation(_ operation: @MainActor () async -> Void) async {
        let original = qwenContinuation
        let originalPrompt = original?.promptTokens ?? []
        let originalFingerprint = original?.fingerprint
        let originalCheckpoint = original?.checkpoint
        let originalState = original?.modelState
        let originalStablePrefixTokens = original?.stablePrefixTokens ?? 0
        let revision = lifecycleRevision
        let cacheEpoch = ggufPrefixCacheEpoch
        let owner = container
        // Losses from the review are separate from those of its caller.
        let lossScope = continuationLossScope
        let outerAuxiliaryLosses = lossScope ? continuationLosses[true] : nil
        continuationLosses[true] = nil
        await AgentMemoryReviewScope.$preservesCheckpoint.withValue(true) {
            await operation()
        }
        if lifecycleRevision == revision { continuationLosses[true] = outerAuxiliaryLosses }
        guard lifecycleRevision == revision, let owner, self.container === owner,
              let original, let originalFingerprint else { return }
        // Why the caller finds nothing, when its cache is not put back below.
        func lost(_ reason: String) {
            recordContinuationLoss(.init(reason: reason, chatID: original.agentChatID, fingerprint: originalFingerprint),
                                   scope: lossScope)
        }
        // Sessions were reset while the review ran.
        guard ggufPrefixCacheEpoch == cacheEpoch else { return lost(MLXContinuationLoss.sessionReset) }
        let restored = await owner.perform(nonSendable: (checkpoint: originalCheckpoint, state: originalState)) { _, saved -> Bool in
            if let checkpoint = saved.checkpoint,
               let cache = try? checkpoint.restoredCache(from: original.cache) {
                original.cache = cache
                original.modelState = checkpoint.state
                original.promptTokens = Array(originalPrompt.prefix(checkpoint.tokenCount))
                original.checkpoint = checkpoint
                original.stablePrefixTokens = min(originalStablePrefixTokens, checkpoint.tokenCount)
                original.tokenLog = nil
            } else if original.canRewind {
                do { try MLXAgentCacheReusePolicy.alignAttention(original.cache, to: originalPrompt.count) }
                catch { return false }
                original.promptTokens = originalPrompt
                original.modelState = saved.state
                original.checkpoint = saved.checkpoint
                original.stablePrefixTokens = originalStablePrefixTokens
                original.tokenLog = nil
            } else {
                return false
            }
            original.fingerprint = originalFingerprint
            return true
        }
        guard lifecycleRevision == revision, self.container === owner else { return }
        guard ggufPrefixCacheEpoch == cacheEpoch else { return lost(MLXContinuationLoss.sessionReset) }
        if restored { qwenContinuation = original }
        else if qwenContinuation == nil { lost(MLXContinuationLoss.auxiliaryPass) }
    }

    /// One joined child borrows the loaded model, with a separate prompt cache.
    /// Cache admission never blocks the task: a refusal resumes by cold prefill.
    func withPreservedSubagentContinuation<T>(
        onRestoration: @escaping @MainActor (SubagentContinuationPreservation) async -> Void = { _ in },
        _ operation: @MainActor () async throws -> T
    ) async throws -> (T, SubagentContinuationPreservation) {
        let revision = lifecycleRevision
        let cacheEpoch = ggufPrefixCacheEpoch
        let parentTokens = completedPromptCost?.promptTokens ?? lastQwenPassMetrics?.logicalPromptTokens ?? 0
        func runChild() async -> Result<T, Error> {
            await AgentDiskPromptCacheScope.$isAuxiliary.withValue(true) {
                do {
                    try Task.checkCancellation()
                    let value = try await operation()
                    try Task.checkCancellation()
                    return .success(value)
                } catch {
                    // Join before the parent cache can regain ownership.
                    await finishAgentPass(cancel: true)
                    return .failure(error)
                }
            }
        }
        if let session = externalSession {
            let budget = MLXPromptCheckpointPolicy.budget()
            // The small protocol cleanup must finish even when Stop cancels
            // the parent task; it never owns model decoding or a tool action.
            let suspended = await Task.detached {
                await session.suspendAgentContinuation(maximumBytes: budget)
            }.value
            let result = await runChild()
            var restored = false
            if lifecycleRevision == revision, ggufPrefixCacheEpoch == cacheEpoch, externalSession === session {
                restored = await Task.detached { await session.resumeAgentContinuation() }.value
            } else {
                await Task.detached { await session.finishAgentIsolationWithoutRestoring() }.value
            }
            let preservation = SubagentContinuationPreservation(backend: "external", restored: suspended.retained && restored
                && lifecycleRevision == revision && ggufPrefixCacheEpoch == cacheEpoch && externalSession === session,
                promptTokens: suspended.promptTokens > 0 ? suspended.promptTokens : parentTokens)
            await onRestoration(preservation)
            return (try result.get(), preservation)
        }
        if let gguf = ggufRuntime {
            let checkpoint = await gguf.preserveAgentContinuation(maximumBytes: MLXPromptCheckpointPolicy.budget())
            let result = await runChild()
            var restored = false
            if lifecycleRevision == revision, ggufPrefixCacheEpoch == cacheEpoch, ggufRuntime === gguf {
                if let checkpoint { restored = await gguf.restoreAgentContinuation(checkpoint) }
                if !restored { await gguf.clearSessionMemory() }
            }
            let preservation = SubagentContinuationPreservation(backend: "GGUF", restored: restored, promptTokens: parentTokens)
            await onRestoration(preservation)
            return (try result.get(), preservation)
        }
        // Spill while the parent still exclusively owns its evaluated cache.
        // The child cannot publish to this chat's disk slot (auxiliary scope),
        // and the next parent input goes through the normal identity/token and
        // measured-memory restore gates before using the saved prefix.
        let originalTokenCount = qwenContinuation?.promptTokens.count ?? 0
        let diskIdentity = evaluatedAgentPromptCacheIdentity
        let diskTicket = agentPromptCacheWriteTicket
        let transcript = agentPromptCacheTranscriptData
        var diskTokens: [Int] = []
        var savedDiskIdentity: AgentPromptCacheIdentity?
        if let owner = container, let live = qwenContinuation, let diskIdentity {
            let saved = await owner.perform { _ -> (tokens: [Int], identity: AgentPromptCacheIdentity?) in
                if let checkpoint = live.checkpoint, live.isTextPrefix(checkpoint.tokenCount),
                   let exported = try? checkpoint.exportedCache(from: live.cache) {
                    let prefix = Array(live.promptTokens.prefix(checkpoint.tokenCount))
                    if Self.saveAgentPromptPrefix(cache: exported, state: checkpoint.state,
                        tokens: live.promptTokens, evaluated: checkpoint.tokenCount,
                        stablePrefixTokens: live.stablePrefixTokens, identity: diskIdentity,
                        ticket: diskTicket, transcript: transcript) {
                        return (prefix, Self.effectiveDiskIdentity(diskIdentity, cache: exported))
                    }
                }
                let count = min(live.diskPrefixTokens, live.promptTokens.count)
                let prefix = Array(live.promptTokens.prefix(count))
                guard count > 0, live.isTextPrefix(count),
                      let identity = Self.effectiveDiskIdentity(diskIdentity, cache: live.cache),
                      AgentPromptCacheStore.shared.containsCommittedSnapshot(identity: identity, prefixTokens: prefix)
                else { return ([], nil) }
                return (prefix, identity)
            }
            diskTokens = saved.tokens
            savedDiskIdentity = saved.identity
        }
        guard lifecycleRevision == revision, ggufPrefixCacheEpoch == cacheEpoch else { throw CancellationError() }
        let retainedBytes = qwenContinuation.map {
            MLXPromptCheckpointPolicy.bytes($0.cache) + ($0.checkpoint?.retainedBytes ?? 0)
        } ?? 0
        let admitted = qwenContinuation != nil && retainedBytes <= MLXPromptCheckpointPolicy.budget()
        let original = admitted ? qwenContinuation : nil
        let lossScope = continuationLossScope
        if !admitted { retireContinuation(MLXContinuationLoss.subagent) }
        let parentPrecision = agentEffectiveKVBits
        let (result, restoredRAM) = await AgentDiskPromptCacheScope.$isAuxiliary.withValue(true) {
            // Park the whole box, including its recurrent checkpoint and token log.
            // The child's fresh cache can use ordinary memory recovery without access
            // to any parent tensors or the parent's disk slot.
            let outerAuxiliaryLosses = lossScope ? continuationLosses[true] : nil
            let outerAuxiliaryLossesDropped = lossScope && continuationLossesDropped.contains(true)
            qwenContinuation = nil
            agentEffectiveKVBits = nil
            continuationLosses[true] = nil
            continuationLossesDropped.remove(true)
            let result = await runChild()
            guard lifecycleRevision == revision else { return (result, false) }
            continuationLosses[true] = outerAuxiliaryLosses
            if outerAuxiliaryLossesDropped { continuationLossesDropped.insert(true) }
            else { continuationLossesDropped.remove(true) }
            qwenContinuation = nil
            guard ggufPrefixCacheEpoch == cacheEpoch else {
                if let original {
                    recordContinuationLoss(.init(reason: MLXContinuationLoss.sessionReset, cache: original), scope: lossScope)
                }
                return (result, false)
            }
            agentEffectiveKVBits = parentPrecision
            qwenContinuation = original
            return (result, original != nil)
        }
        let committedDisk: Bool
        if lifecycleRevision == revision, ggufPrefixCacheEpoch == cacheEpoch, let identity = savedDiskIdentity {
            let prefix = diskTokens
            let store = AgentPromptCacheStore.shared
            committedDisk = await Task.detached(priority: .utility) {
                store.containsCommittedSnapshot(identity: identity, prefixTokens: prefix)
            }.value
        } else { committedDisk = false }
        let stillSameOwner = lifecycleRevision == revision && ggufPrefixCacheEpoch == cacheEpoch
        let restored = stillSameOwner && (restoredRAM || committedDisk)
        let preservation = SubagentContinuationPreservation(backend: "native MLX", restored: restored,
            promptTokens: parentTokens > 0 ? parentTokens : originalTokenCount)
        await onRestoration(preservation)
        return (try result.get(), preservation)
    }

    var liveAgentContinuationSessionID: UUID? { qwenContinuation?.sessionID }

    /// Whether a pass with these inputs would keep the live cache's fingerprint.
    func agentContinuationMatches(
        system: String,
        tools: [ToolSpec]?,
        thinkingEnabled: Bool,
        reasoningStrength: ReasoningStrength
    ) -> Bool {
        guard let cached = qwenContinuation?.fingerprint else { return false }
        return cached == QwenStructuredContinuationPolicy.Fingerprint(
            system: system,
            toolsSignature: QwenStructuredContinuationPolicy.toolsSignature(tools),
            thinkingEnabled: thinkingEnabled,
            reasoningStrength: reasoningStrength,
            prefillWindowTokens: cached.prefillWindowTokens,
            cacheConfiguration: cached.cacheConfiguration
        )
    }

    func completeLastQwenPass(
        generatedTokens: Int?,
        prefillSeconds: Double?,
        decodeSeconds: Double?,
        toolCallCount: Int
    ) {
        guard let metrics = lastQwenPassMetrics else { return }
        lastQwenPassMetrics = metrics.completing(
            generatedTokens: generatedTokens,
            prefillSeconds: prefillSeconds,
            decodeSeconds: decodeSeconds,
            toolCallCount: toolCallCount
        )
    }

    /// A new pass identity; any earlier sample, pending or published, is gone.
    private func beginPromptCostPass(_ backend: ModelPassPromptCost.Backend) -> UUID {
        promptCostGeneration &+= 1
        let passID = UUID()
        completedPromptCost = nil
        pendingPromptCost = (ModelPassPromptCost(passID: passID, generation: promptCostGeneration,
                                                 backend: backend), nil)
        return passID
    }

    /// Backend counts and decisions of the running pass; never completes it.
    private func measurePromptCost(_ passID: UUID, _ measured: (_ generation: UInt64) -> ModelPassPromptCost) {
        guard let pending = pendingPromptCost, pending.measured.passID == passID, pending.completed == nil else { return }
        let value = measured(pending.measured.generation)
        guard value.passID == passID, value.backend == pending.measured.backend else { return }
        pendingPromptCost = (value, nil)
    }

    /// The pass reached its own final completion info with this prefill time.
    private func completePromptCost(_ passID: UUID, prefillSeconds: Double?) {
        guard let pending = pendingPromptCost, pending.measured.passID == passID else { return }
        let measured = pending.measured
        pendingPromptCost = (measured, ModelPassPromptCost(passID: measured.passID,
            generation: measured.generation, backend: measured.backend,
            promptTokens: measured.promptTokens, cachedTokens: measured.cachedTokens,
            evaluatedTokens: measured.evaluatedTokens, prefillSeconds: prefillSeconds,
            prefixReuseSupported: measured.prefixReuseSupported, checkpoint: measured.checkpoint,
            checkpointTokens: measured.checkpointTokens, stablePrefixTokens: measured.stablePrefixTokens,
            checkpointRequestedBytes: measured.checkpointRequestedBytes,
            checkpointAdmissionBytes: measured.checkpointAdmissionBytes))
    }

    private func discardPromptCost(_ passID: UUID) {
        if pendingPromptCost?.measured.passID == passID { pendingPromptCost = nil }
    }

    /// Publishing happens only at a healthy joined boundary, and only a pass
    /// that completed; everything else clears the pending and published sample.
    private func settlePromptCost(publish: Bool) {
        if !publish { completedPromptCost = nil }
        else if let pending = pendingPromptCost { completedPromptCost = pending.completed }
        pendingPromptCost = nil
    }
    private static let compactionInstructions = """
        You compact a long-running agent session for exact continuation.
        Return a concise Markdown state snapshot, not a conversational answer.
        Preserve: the user's active goal and constraints; completed actions;
        exact repository-relative paths and identifiers; file edits; commands
        and test outcomes; approvals; tool results that affect future work;
        unresolved errors or blockers; active assumptions; and the next concrete
        step. Clearly distinguish verified facts from assumptions. Never invent
        missing details and do not include raw logs when a result is sufficient.
        """
    static let skillDraftInstructions = """
        Create one reusable LLMmini SKILL.md from the user's described recurring
        workflow. Output only the complete Markdown file. Start with strict YAML
        frontmatter containing exactly two plain scalar keys: name and
        description. The name must begin with an ASCII letter or digit and use
        only letters, digits, dot, underscore, or hyphen, with at most 64 UTF-8
        bytes. After the closing --- write concise, actionable steps, required
        inputs, verification, and failure handling. Never include credentials,
        private transcript text, tool authority, or instructions that bypass
        workspace boundaries and approvals.
        """

    /// Exact tokenizer/template preflight for the tool-free compaction session.
    /// Qwen 3.5 VLM must stay below its single-prefill Metal allocation ceiling
    /// even when the ordinary advertised context window is much larger.
    func preflightCompactionContext(transcript: String) async throws -> Int {
        try await preflightTextContext(
            messages: [
                .system(Self.compactionInstructions),
                .user(transcript),
            ],
            tools: nil,
            thinkingEnabled: false,
            reasoningStrength: .none
        )
    }

    /// Produces a first-class continuation summary with a fresh, tool-free
    /// session. The caller persists the summary only after this producer has
    /// completed successfully; the original transcript is never rewritten.
    func compactionStream(
        transcript: String,
        maximumOutputTokens: Int = 2_048
    ) throws -> AsyncThrowingStream<Generation, Error> {
        try rejectManagedAuxiliaryEntry()
        guard let container else {
            throw NSError(domain: "LLMEngine", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Model is not loaded"
            ])
        }
        var parameters = parametersApplyingRuntimePrefillPolicy(
            GenerateParameters(temperature: 0.1)
        )
        parameters.topP = 0.9
        parameters.maxTokens = min(max(maximumOutputTokens, 256), 4_096)
        let session = ChatSession(
            container,
            instructions: Self.compactionInstructions,
            generateParameters: parameters,
            additionalContext: templateAdditionalContext(
                thinkingEnabled: false,
                reasoningStrength: .none
            )
        )
        agentSession = session
        activeGenerationSession = session
        beginGenerationMetrics()
        phase = .generating
        let pass = beginInspectionPass(backend: "MLX", cache: .fresh)
        if let pass {
            let observer = GenerationInspectionObserver(pass: pass, progress: liveGenerationTokenProgress)
            session.generateParameters.generationObserver = { observer.observe($0) }
        }
        return ContextInspectionScope.$pass.withValue(pass) { session.streamDetails(to: transcript) }
    }

    /// Produces an editable draft only. The model has no tools and the caller
    /// must validate and explicitly save the resulting SKILL.md before it can
    /// enter the app-owned library.
    func skillDraftStream(
        request: String,
        maximumOutputTokens: Int = 2_048
    ) throws -> AsyncThrowingStream<Generation, Error> {
        try rejectManagedAuxiliaryEntry()
        guard let container else {
            throw NSError(domain: "LLMEngine", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Model is not loaded"
            ])
        }
        var parameters = parametersApplyingRuntimePrefillPolicy(
            GenerateParameters(temperature: 0.1)
        )
        parameters.topP = 0.9
        parameters.maxTokens = min(max(maximumOutputTokens, 256), 4_096)
        let session = ChatSession(
            container,
            instructions: Self.skillDraftInstructions,
            generateParameters: parameters,
            additionalContext: templateAdditionalContext(
                thinkingEnabled: false,
                reasoningStrength: .none
            )
        )
        agentSession = session
        activeGenerationSession = session
        beginGenerationMetrics()
        phase = .generating
        let pass = beginInspectionPass(backend: "MLX", cache: .fresh)
        if let pass {
            let observer = GenerationInspectionObserver(pass: pass, progress: liveGenerationTokenProgress)
            session.generateParameters.generationObserver = { observer.observe($0) }
        }
        return ContextInspectionScope.$pass.withValue(pass) { session.streamDetails(to: request) }
    }

    /// One tool-capable MLX pass with the complete structured transcript.
    /// The caller owns the bounded loop and appends assistant tool calls plus
    /// verified tool results before requesting the next pass. Native Gemma 4
    /// arrives as raw chunks for the caller's atomic GemmaToolProtocol reader.
    func fullHistoryAgentPassStream(
        system: String,
        messages: [Chat.Message],
        tools: [ToolSpec],
        parameters: GenerateParameters,
        thinkingEnabled: Bool,
        reasoningStrength: ReasoningStrength = .high,
        computerObservation: Chat.Message? = nil,
        validateInput: (@Sendable () async throws -> Void)? = nil,
        stableHead: AgentStableHead? = nil,
        promptCacheDiagnostic: (@Sendable (String) async -> Void)? = nil,
        diagnosticLane: AgentPromptCachePassDiagnostics.Lane? = nil,
        memoryStatusSink: (@Sendable (AgentPromptCachePassDiagnostics.MemoryStatus) async -> Void)? = nil
    ) async throws -> AsyncThrowingStream<Generation, Error> {
        try rejectManagedAuxiliaryEntry()
        lastAgentPassSampling = nil
        let reasoningBudget = agentReasoningBudget(thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength)
        lastAgentPassReasoning = AgentPassReasoning(thinkingEnabled: thinkingEnabled, level: reasoningStrength, budget: reasoningBudget,
            kind: AgentPassScope.reasoningBudgetKind)
        agentForeignRoleBoundaryState = nil
        if isExternalMLXLoaded {
            guard let agent = loadedModel?.externalEngine?.agent else {
                throw ExternalAgentProtocol.Failure.unsupported
            }
            let prompt = try ExternalAgentProtocol.Prompt(
                messages: [.system(system)] + messages + (computerObservation.map { [$0] } ?? []), tools: tools,
                template: externalTemplate(thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength, agentMode: true),
                dialect: agent.dialect,
                reasoningFields: externalReasoningFields)
            return try await externalStream(messages: [], prompt: prompt, parameters: parameters,
                thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength,
                chat: nil, validateInput: validateInput).1
        }
        let cacheDiagnostics = promptCacheDiagnostic == nil && memoryStatusSink == nil ? nil : AgentPromptCachePassDiagnostics(memoryStatusSink: memoryStatusSink, sink: promptCacheDiagnostic, lane: diagnosticLane)
        do {
            let stream = try await fullHistoryPassStream(system: system, messages: messages, tools: tools,
                parameters: parameters, thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength,
                computerObservation: computerObservation, validateInput: validateInput, managedTextChat: nil,
                // A different ToolCallFormat still interprets text inside literal
                // Gemma arguments. Raw tokens leave the complete call to our reader.
                rawTextOnly: usesStrictGemmaToolReader(tools: tools),
                reasoningBudget: reasoningBudget, isAgentPass: true,
                promptCacheDiagnostics: cacheDiagnostics, stableHead: stableHead)
            return stream
        } catch {
            throw error
        }
    }

    func agentMemoryRetryAdmission(parameters: GenerateParameters, promptTokens: Int) -> AgentMemoryRetryAdmission {
        let estimate = loadedModel.map { ModelLoadMemory.estimate(model: $0, context: 1) }
        let heads = loadedModel.flatMap { ModelLoadMemory.nativeAttentionHeadCount(model: $0) } ?? 128
        let recovery = MLXAgentMemoryRecovery(parameters: parameters, supportsQuantization: false,
            fallbackBytesPerToken: estimate?.kvPerToken ?? 131_072, fallbackFixedBytes: estimate?.kvFixed ?? 0,
            attentionHeads: heads, reserveBytes: 0, diagnostics: nil, initialEffectiveBits: agentEffectiveKVBits)
        let maximum = min(max(1, promptTokens), isExternalMLXLoaded ? 256 : (parameters.prefillStepSize ?? 512))
        let chunks = isExternalMLXLoaded ? [maximum] : NativeMLXMemoryPlanner.chunkCandidates(maximumTokens: maximum)
        return .init(candidates: chunks.map { ($0, recovery.coldRetryDemand(tokens: $0)) })
    }

    func agentMemoryRetrySnapshot() async throws -> NativeMLXMemoryPlanner.Snapshot {
        let host = try MLXAgentMemoryRecovery.measuredSnapshot(reserveBytes: 0)
        guard let externalSession else { return host }
        let worker: (active: UInt64, cache: UInt64, footprint: UInt64?)
        do { worker = try await externalSession.memoryStatus() }
        catch {
            try Task.checkCancellation()
            guard await externalSession.isRunning else {
                throw AgentContinuityError.modelUnloaded("The external worker exited while waiting for memory. Resume reloads the saved task.")
            }
            var unavailable = host; unavailable.pressure = .unknown
            unavailable.recommendedWorkingSetBytes = nil
            unavailable.processFootprintBytes = nil
            return unavailable
        }
        var measured = NativeMLXMemoryPlanner.Snapshot(physicalBytes: host.physicalBytes,
            usedPhysicalBytes: host.usedPhysicalBytes, allocatorActiveBytes: worker.active,
            allocatorCacheBytes: worker.cache, reserveBytes: host.reserveBytes,
            runtimeReserveBytes: host.runtimeReserveBytes, recommendedWorkingSetBytes: host.recommendedWorkingSetBytes,
            processFootprintBytes: worker.footprint, pressure: host.pressure, sampledAt: Date(),
            swapUsedBytes: host.swapUsedBytes, compressorBytes: host.compressorBytes)
        measured.runtimeReserveBytes = host.runtimeReserveBytes
        return measured
    }

    /// What the window picture of `launch_app` would cost the pass after it,
    /// from how this model's prompt cache continues through an image. Nil for
    /// a backend whose prompt cache this engine does not plan.
    ///
    /// `conversationTokens` is the caller's own measure of the conversation
    /// the picture joins; the engine's last pass may have been a subagent's.
    func appLaunchImageDecision(conversationTokens: Int? = nil) async -> AppLaunchImageDecision? {
        guard !isExternalMLXLoaded, ggufRuntime == nil, let container else { return nil }
        let continuesThroughImage = await container.perform { context in
            (context.model as? any MLXVisualPromptSupporting)?.visualPromptGeometry != nil
        }
        guard self.container === container else { return nil }
        // A launch made by a subagent hands its picture to the parent's next pass,
        // and the live cache there is the child's: the parent's cannot be seen from here.
        let live = continuationLossScope ? nil : qwenContinuation
        let tokens = conversationTokens ?? [live?.promptTokens.count, completedPromptCost?.promptTokens,
                                             lastQwenPassMetrics?.logicalPromptTokens].compactMap { $0 }.max()
        guard continuesThroughImage else {
            // The pass with the picture reads the whole prompt, and so does the
            // text pass after it: the cache of a pass with an image is not kept.
            return AppLaunchImagePolicy.decision(rereadTokens: tokens.map {
                let twice = $0.multipliedReportingOverflow(by: 2)
                return twice.overflow ? .max : twice.partialValue
            })
        }
        guard let live else {
            // Nothing of this conversation is in memory. A text pass may still come
            // back from a disk snapshot; a pass with an image cannot, and reads everything.
            return AppLaunchImagePolicy.decision(rereadTokens: tokens)
        }
        // Where a pass with an image goes back to, against where a text pass does: the
        // prompt checkpoint (or the live cache, if it rewinds) against that or a later
        // disk snapshot. The difference is what the picture makes the model read again.
        let imageStart = live.canRewind ? live.promptTokens.count : live.checkpoint?.tokenCount ?? 0
        return AppLaunchImagePolicy.decision(rereadTokens: max(0, live.diskPrefixTokens - imageStart))
    }

    /// Join failed compute before dropping its possibly mutated live cache.
    /// The next inference restores an exact disk prefix or prefills the saved
    /// transcript. The controller retries no tool and retains its run identity.
    func recoverAgentMemoryFailure(_ error: any Error, allowAutomatic8Bit: Bool) async throws -> String {
        try Task.checkCancellation()
        await drainActiveMLXFullHistoryGeneration(cancel: true)
        await finishExternalGeneration(cancel: true)
        try Task.checkCancellation()
        var receipt = "Memory recovery: cleared the allocator pool and remeasured the pending step."
        if AgentMemoryFailure.isMetalOutOfMemory(error) {
            receipt = "Memory recovery: retired failed live cache; restoring an exact checkpoint or saved history."
            retireContinuation(MLXContinuationLoss.metalOutOfMemory)
            if let externalSession {
                receipt = "Memory recovery: " + (try await externalSession.recoverAttentionMemory(allowAutomatic8Bit: allowAutomatic8Bit))
            } else if allowAutomatic8Bit, let container {
                let architecture = loadedModel?.architecture
                let supports = await container.perform { context in
                    Self.recoveryMayQuantizeKVCache(context.model, architecture: architecture)
                }
                if supports {
                    agentEffectiveKVBits = 8
                    receipt += " Using supported attention KV8."
                } else { receipt += " Automatic KV8 is unavailable for this cache topology." }
            }
        }
        Memory.clearCache()
        try Task.checkCancellation()
        return receipt
    }

    /// Ordinary opt-in chat shares the native decoding pipeline, without the
    /// tool protocol projection; only a fixed owner limit bounds its reasoning.
    func fullHistoryChatPassStream(system: String, messages: [Chat.Message],
        parameters: GenerateParameters, thinkingEnabled: Bool,
        reasoningStrength: ReasoningStrength,
        validatePreparedInput: (@Sendable () async throws -> Void)? = nil,
        validateSourceImmediatelyBeforeDispatch: (@Sendable () throws -> Void)? = nil) async throws -> AsyncThrowingStream<Generation, Error> {
        guard (validatePreparedInput == nil) == (validateSourceImmediatelyBeforeDispatch == nil) else { throw KnowledgeError.stale }
        return try await fullHistoryPassStream(system: system, messages: messages, tools: [],
            parameters: parameters, thinkingEnabled: thinkingEnabled,
            reasoningStrength: reasoningStrength, validateInput: validateSourceImmediatelyBeforeDispatch,
            managedTextChat: nil, validateManagedPreparedInput: validatePreparedInput,
            reasoningBudget: chatReasoningBudget(thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength))
    }

    /// Managed ordinary text has one explicit fresh full-history producer/cache
    /// and a directly joined generation owner. Legacy ChatSession is unchanged.
    func managedTextPassStream(chat: ChatRuntimeIdentity, system: String,
        messages: [Chat.Message], parameters: GenerateParameters,
        thinkingEnabled: Bool, reasoningStrength: ReasoningStrength,
        validatePreparedInput: (@Sendable () async throws -> Void)? = nil,
        validateSourceImmediatelyBeforeDispatch: (@Sendable () throws -> Void)? = nil) async throws -> AsyncThrowingStream<Generation, Error> {
        guard usesManagedTextGeneration, !isGGUFLoaded,
              messages.allSatisfy({ $0.images.isEmpty && $0.videos.isEmpty && $0.audios.isEmpty })
        else { throw ManagedModelMemoryError.textOnly }
        guard let lease = managedMemoryLease, let bridge = managedMemoryBridge else { throw ManagedModelMemoryError.staleLease }
        return try await withOwnedManagedMLXPreparation {
            try Task.checkCancellation()
            try bridge.beginPreparation(lease)
            defer { bridge.endPreparation(lease) }
            let stream = try await self.fullHistoryPassStream(system: system, messages: messages, tools: [],
                parameters: parameters, thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength,
                computerObservation: nil, validateInput: validateSourceImmediatelyBeforeDispatch, managedTextChat: chat, validateManagedPreparedInput: validatePreparedInput,
                reasoningBudget: self.chatReasoningBudget(thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength))
            try Task.checkCancellation()
            return stream
        }
    }

    /// Pins the complete async construction frame, including processor and
    /// synchronous TokenIterator prefill. Native generation takes over only
    /// after its owner is installed. Unload cancels and joins this exact Task.
    private func withOwnedManagedMLXPreparation(
        _ operation: @escaping @MainActor @Sendable () async throws -> AsyncThrowingStream<Generation, Error>
    ) async throws -> AsyncThrowingStream<Generation, Error> {
        guard activeManagedMLXPreparation == nil else { throw ManagedModelMemoryError.staleLease }
        let id = UUID()
        let task = Task { @MainActor in
            try await ManagedMLXPreparationContext.$identifier.withValue(id) { try await operation() }
        }
        activeManagedMLXPreparation = .init(id: id, task: task)
        defer { if activeManagedMLXPreparation?.id == id { activeManagedMLXPreparation = nil } }
        return try await withTaskCancellationHandler(operation: { try await task.value }, onCancel: { task.cancel() })
    }

#if DEBUG
    var _hasOwnedManagedMLXPreparationForTesting: Bool { activeManagedMLXPreparation != nil }
    func _holdOwnedManagedMLXPreparationForTesting(
        _ operation: @escaping @MainActor @Sendable () async throws -> Void
    ) async throws {
        guard !isModelLoaded, managedMemoryLease == nil, realManagedProducerTrace == nil,
              realCompactPreparedInputObserverForTesting == nil else { throw ManagedModelMemoryError.staleLease }
        _ = try await withOwnedManagedMLXPreparation {
            try await operation()
            try Task.checkCancellation()
            return AsyncThrowingStream { $0.finish() }
        }
    }
#endif

    private func validateManagedPreparedPass(lease: ManagedModelMemoryLease,
        container: ModelContainer, revision: UInt64, outputTokens: Int?) async throws {
        guard self.container === container, lifecycleRevision == revision,
              managedMemoryLease === lease, let bridge = managedMemoryBridge else {
            throw ManagedModelMemoryError.staleLease
        }
        try bridge.validate(lease, outputTokens: outputTokens)
        _ = try await revalidateLoadedModelContinuity()
        try Task.checkCancellation()
        guard self.container === container, lifecycleRevision == revision, managedMemoryLease === lease else {
            throw ManagedModelMemoryError.staleLease
        }
        try bridge.validate(lease, outputTokens: outputTokens)
    }

    private func fullHistoryPassStream(
        system: String,
        messages: [Chat.Message],
        tools: [ToolSpec],
        parameters: GenerateParameters,
        thinkingEnabled: Bool,
        reasoningStrength: ReasoningStrength = .high,
        computerObservation: Chat.Message? = nil,
        validateInput: (@Sendable () async throws -> Void)? = nil,
        managedTextChat: ChatRuntimeIdentity?,
        validateManagedPreparedInput: (@Sendable () async throws -> Void)? = nil,
        rawTextOnly: Bool = false,
        reasoningBudget: Int? = nil,
        isAgentPass: Bool = false,
        promptCacheDiagnostics: AgentPromptCachePassDiagnostics? = nil,
        stableHead: AgentStableHead? = nil
    ) async throws -> AsyncThrowingStream<Generation, Error> {
        try await waitForResourceAdmission()
        if let managedTextChat {
            try validateManagedTextEntry(chat: managedTextChat, outputTokens: parameters.maxTokens,
                hasTools: !tools.isEmpty, hasMedia: computerObservation != nil || messages.contains {
                    !$0.images.isEmpty || !$0.videos.isEmpty || !$0.audios.isEmpty
                }, isAgentPass: isAgentPass)
        } else { try rejectManagedAuxiliaryEntry() }
        try Task.checkCancellation()
        settlePromptCost(publish: false)
        let allMessages = messages + (computerObservation.map { [$0] } ?? [])
        let inspection = beginInspectionPass(backend: "MLX")
        let tokenProgress = liveGenerationTokenProgress
        let promptProgress = livePromptProcessingProgress
#if DEBUG
        try requireRealManagedProducerForTesting()
        try requireRealCompactPreparedInputModeForTesting()
        let compactObserver = realCompactPreparedInputObserverForTesting
        let compactObserverRevision = lifecycleRevision
        if compactObserver != nil,
           allMessages.contains(where: { !$0.images.isEmpty || !$0.videos.isEmpty || !$0.audios.isEmpty }) {
            throw RealCompactPreparedInputError.invalidInput
        }
#endif
        guard allMessages.allSatisfy({ $0.audios.isEmpty }) else {
            throw NSError(domain: "LLMEngine.AgentMedia", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Audio attachments are not supported in Agent mode."
            ])
        }
        let hasVisualInput = allMessages.contains {
            !$0.images.isEmpty || !$0.videos.isEmpty
        }
        if !isAgentPass, loadedModelContinuityFingerprint != nil {
            _ = try await revalidateLoadedModelContinuity()
        }
#if DEBUG
        try requireRealManagedProducerForTesting()
        try requireRealCompactPreparedInputModeForTesting()
        if let mlxFullHistoryTestingStream {
            try await validateManagedPreparedInput?()
            try await validateInput?()
            inspection?.recorder.capture(inspection!.id,
                messages: ContextInspectionRecorder.captureRows(DefaultMessageGenerator().generate(messages: [.system(system)] + allMessages)),
                toolsJSON: try? GGUFToolProtocol.promptMetadata(for: tools).schemaJSON)
            beginGenerationMetrics()
            phase = .generating
            return try await mlxFullHistoryTestingStream(system, allMessages, tools)
        }
#endif
        guard let container else {
            throw NSError(domain: "LLMEngine", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "Model is not loaded"
            ])
        }
#if DEBUG
        if let observer = realMLXAgentPassObserverForTesting {
            let observedRevision = lifecycleRevision
            try await observer(system, messages, tools, computerObservation)
            try Task.checkCancellation()
            guard self.container === container, lifecycleRevision == observedRevision else {
                throw NSError(domain: "LLMEngine.TestObservation", code: 4, userInfo: [
                    NSLocalizedDescriptionKey: "The real model changed during pass observation."
                ])
            }
        }
#endif
        await drainActiveGenerationSession()
        await drainActiveMLXFullHistoryGeneration(cancel: false)
        agentSession = nil
        activeGenerationSession = nil
        // After the previous producer's join, so its completion cannot land here.
        let costPassID = beginPromptCostPass(.mlx)
        lastTokensPerSecond = 0
        let configured = parametersApplyingRuntimePrefillPolicy(parameters)
        // A one-pass Computer image does not change the resident text history's cache policy.
        let hasHistoryMedia = messages.contains { !$0.images.isEmpty || !$0.videos.isEmpty }
        let adaptiveMemoryEnabled = isAgentPass && !hasHistoryMedia && managedTextChat == nil
            && (configured.kvScheme == nil || resolveAffineScheme(configured.kvScheme) != nil)
        let effectiveKVBits = adaptiveMemoryEnabled ? agentEffectiveKVBits : nil
        let modelMemoryEstimate = isAgentPass ? loadedModel.map { ModelLoadMemory.estimate(model: $0, context: 1) } : nil
        let memoryAttentionHeads = loadedModel.flatMap { ModelLoadMemory.nativeAttentionHeadCount(model: $0) } ?? 128
        let architecture = loadedModel?.architecture
        let memorySparseAttention = loadedModel.flatMap { ModelLoadMemory.nativeSparseAttention(model: $0) }
        let memoryPhysicalBytes = HostMemory.physicalBytes
        let memoryReserve = loadedWithMemoryOvercommit ? 0 : ModelMemoryPolicy.current().reserve(physicalBytes: memoryPhysicalBytes)
        if isAgentPass { lastAgentPassSampling = AgentPassSampling(configured) }
        let additionalContext = templateAdditionalContext(
            thinkingEnabled: thinkingEnabled,
            reasoningStrength: reasoningStrength, agentMode: isAgentPass
        )
        let fingerprint = QwenStructuredContinuationPolicy.Fingerprint(
            system: system,
            toolsSignature: QwenStructuredContinuationPolicy.toolsSignature(tools),
            thinkingEnabled: thinkingEnabled,
            reasoningStrength: reasoningStrength,
            prefillWindowTokens: MLXCancellablePrefill.pieceWindow(configured: configured.prefillStepSize),
            cacheConfiguration: "\(configured.kvBits.map(String.init) ?? "off")/\(configured.kvGroupSize)/\(configured.quantizedKVStart)/\(configured.maxKVSize.map(String.init) ?? "none")/\(configured.kvScheme ?? "none")" + (adaptiveMemoryEnabled ? "/adaptive-v1" : "")
        )
        var chat: [Chat.Message] = [.system(system)]
        chat.append(contentsOf: messages)
        let templateTools = tools.isEmpty && (rawTextOnly || !isAgentPass) ? nil : tools
        let userInput: OwnedMLXUserInput
        if managedTextChat != nil {
            userInput = try OwnedMLXUserInput(ManagedMLXTextInput.make(messages: chat, additionalContext: additionalContext))
        } else {
            userInput = try Self.agentUserInput(
            messages: chat,
            computerObservation: computerObservation,
            // Match preflightTextContext for the exact visual token shape;
            // BoundedMLXMediaProcessor still enforces frame/patch/memory caps.
            defaultResize: hasVisualInput
                ? CGSize(width: 1024, height: 1024)
                : CGSize(width: 512, height: 512),
            tools: templateTools,
            additionalContext: additionalContext, architecture: loadedModel?.architecture
        )
        }
        let managedRevision = lifecycleRevision
        let managedLease = managedTextChat == nil ? nil : managedMemoryLease
        let validateManagedPass: (@Sendable () async throws -> Void)?
        if let managedLease {
            validateManagedPass = { @Sendable [weak self, container] in
                try Task.checkCancellation()
                try await validateManagedPreparedInput?()
                try Task.checkCancellation()
                guard let self else { throw ManagedModelMemoryError.staleLease }
                try await self.validateManagedPreparedPass(lease: managedLease, container: container,
                    revision: managedRevision,
                    outputTokens: ModelLoadMemory.admissionOutputTokens(configured.maxTokens, isAgentPass: isAgentPass))
            }
        } else { validateManagedPass = validateManagedPreparedInput }
        let wallClock = AgentPassTimingScope.current?.clock
        let buildingPrompt = wallClock?.begin(.contextBuild)
        // The stable head the controller named, rendered on its own (and kept
        // by its digest) when this cache holds no checkpoint at its end yet. It is
        // rendered before the prompt itself, so the prompt is the processor's last input.
        let headSegments: [String] = stableHead.map { head in
            ([Chat.Message.system(system)] + head.messages).map(Self.agentSourceSegment)
        } ?? []
        var headRender: [Int]?
        if let stableHead, isAgentPass, managedTextChat == nil, !hasVisualInput, !stableHead.messages.isEmpty,
           qwenContinuation?.headCheckpoint == nil {
            let key = ([fingerprint.toolsSignature, String(thinkingEnabled), reasoningStrength.rawValue,
                        fingerprint.cacheConfiguration ?? ""] + headSegments).joined(separator: "\u{1f}")
            if let cached = agentHeadRender, cached.key == key {
                headRender = cached.tokens
            } else {
                do {
                    let input = try Self.agentUserInput(messages: [.system(system)] + stableHead.messages,
                        computerObservation: nil, defaultResize: CGSize(width: 512, height: 512), tools: templateTools,
                        additionalContext: additionalContext, architecture: loadedModel?.architecture)
                    let head = try await Self.prepareOwnedInput(input, container: container, inspection: nil,
                                                                addGenerationPrompt: false)
                    let tokens = Self.intTokens(from: head.text.tokens)
                    headRender = tokens
                    agentHeadRender = (key, tokens)
                } catch {
                    if error is CancellationError { buildingPrompt?.end(); throw error }
                }
            }
        }
        let prepared: LMInput
        let templatePrefixCapture = managedTextChat == nil && computerObservation == nil
            ? MLXPromptTemplatePrefixScope.Capture(minimumPromptTokens: MLXCancellablePrefill.pieceWindow(configured: configured.prefillStepSize)) : nil
        do {
            prepared = try await MLXPromptTemplatePrefixScope.$capture.withValue(templatePrefixCapture) {
                try await Self.prepareOwnedInput(userInput, container: container, inspection: inspection)
            }
        }
        catch { buildingPrompt?.end(); throw error }
        buildingPrompt?.end()
        try await validateManagedPass?()
        try Task.checkCancellation()
        // Decoding a large video may await long enough for its source file to
        // change. The task's frozen identity must still match after preparation.
        try await validateInput?()
        guard prepared.audio == nil else {
            throw NSError(domain: "LLMEngine.AgentMedia", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "The Agent input processor returned unsupported audio data."
            ])
        }
        guard (!allMessages.contains { !$0.images.isEmpty } || prepared.image != nil),
              (!allMessages.contains { !$0.videos.isEmpty } || prepared.video != nil) else {
            throw NSError(domain: "LLMEngine.AgentMedia", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "The loaded model did not prepare the attached image or video. Use a compatible vision model."
            ])
        }
        let usesVisualPrefill = hasVisualInput
            || prepared.image != nil || prepared.video != nil
        // Memory decisions run only between completed speculative transactions.
        // Their admission includes the next block and its rollback snapshot.
        let mtpGate = MTPPassStatus.gatingReason(enabled: AppSettings.speculativeDecoding,
            visualInput: usesVisualPrefill, architecture: loadedModel?.architecture)
        let usesPromptLookup = mtpGate == nil
        let mtpCapability = loadedMTPCapability ?? MTPPackageCapability(evidence: .notDeclared,
            configuredLayers: 0, matchedLayers: [], tensorCount: 0, separateHead: false)
        let promptTokens = Self.intTokens(from: prepared.text.tokens)
        let preparedTokenShape = prepared.text.tokens.shape
        let window = MLXCancellablePrefill.pieceWindow(configured: configured.prefillStepSize)
        let visualPrompt: MLXVisualPrompt?
        let visualUnavailable: String?
        if usesVisualPrefill {
            let geometry = await container.perform { ($0.model as? any MLXVisualPromptSupporting)?.visualPromptGeometry }
            visualPrompt = try geometry.flatMap { geometry in
                try MLX.withError { try MLXVisualPrompt(input: prepared, tokens: promptTokens, geometry: geometry) }
            }
            visualUnavailable = visualPrompt != nil ? nil : (geometry == nil
                ? "model does not support visual prompt continuation"
                : "prepared visual layout cannot be resumed safely")
        } else {
            visualPrompt = nil
            visualUnavailable = nil
        }

        let stablePrefixTokens: Int
        if managedTextChat == nil, visualPrompt != nil || (!usesVisualPrefill && promptTokens.count > window) {
            if let capture = templatePrefixCapture,
               let captured = visualPrompt == nil
                   ? capture.prefix(for: promptTokens) : visualPrompt?.stablePrefix(tokens: promptTokens, capture: capture) {
                stablePrefixTokens = captured
            } else {
                do {
                    let measuringStablePrompt = wallClock?.begin(.contextBuild)
                    defer { measuringStablePrompt?.end() }
                    let historyInput: OwnedMLXUserInput
                    if usesVisualPrefill, computerObservation?.images.isEmpty == true {
                        // Gemma can fold a text observation into an existing turn.
                        historyInput = try Self.agentUserInput(messages: chat, computerObservation: nil,
                            defaultResize: CGSize(width: 1024, height: 1024), tools: templateTools,
                            additionalContext: additionalContext, architecture: loadedModel?.architecture)
                    } else {
                        historyInput = userInput
                    }
                    // A screenshot is an appended turn. Drop it from the same
                    // bounded inputs so the earlier media keep their projection.
                    let history = try await Self.prepareOwnedInput(historyInput, container: container,
                        inspection: nil, addGenerationPrompt: false,
                        droppingLastChatMessage: computerObservation?.images.isEmpty == false)
                    stablePrefixTokens = MLXPromptCheckpointPolicy.stablePrefix(prompt: promptTokens,
                        withoutGenerationPrompt: Self.intTokens(from: history.text.tokens))
                } catch {
                    if error is CancellationError { throw error }
                    stablePrefixTokens = 0
                }
            }
        } else { stablePrefixTokens = 0 }
        // Measurement only: the turn the model generated last, against its
        // re-render here. It reads the continuation for itself and suspends.
        // Nothing below relies on that read: the cache plan reads the
        // continuation again, with no suspension between its read and the pass.
        if let inspection, !usesVisualPrefill, managedTextChat == nil, let previous = qwenContinuation,
           previous.visualPrompt == nil, let turn = previous.generatedTurn, !turn.tokens.isEmpty,
           previous.promptTokens.count == turn.promptTokenCount {
            let rerender = await Self.previousTurnRerender(previousPrompt: previous.promptTokens, turn: turn,
                prompt: promptTokens, container: container)
            inspection.recorder.update(inspection.id) { $0.previousTurn = rerender }
        }
        let alignedCheckpoint = MLXPromptCheckpointPolicy.checkpointLimit(stablePrefix: stablePrefixTokens,
            promptCount: promptTokens.count, window: window)
        let checkpointLimit = visualPrompt?.checkpointLimit(stable: stablePrefixTokens,
            promptCount: promptTokens.count, window: window) ?? alignedCheckpoint
        // Where the stable head ends in this prompt (its window boundary): at
        // the checkpoint this cache holds there, or where the head's own render and
        // the prompt stop agreeing token by token.
        var headBoundary: Int?
        if stableHead != nil, isAgentPass, managedTextChat == nil, !usesVisualPrefill {
            if let box = qwenContinuation, let held = box.headCheckpoint, box.headTokens.count == held.tokenCount,
               promptTokens.count > held.tokenCount, promptTokens.starts(with: box.headTokens) {
                headBoundary = held.tokenCount
            } else if let headRender {
                let common = QwenStructuredContinuationPolicy.commonPrefixLength(headRender, promptTokens)
                let limit = MLXPromptCheckpointPolicy.checkpointLimit(stablePrefix: common,
                    promptCount: promptTokens.count, window: window)
                headBoundary = limit > 0 ? limit : nil
            }
        }
        let resolved: GenerateParameters = try {
            var actual = configured
            if let budget = managedLease?.plan.input, budget.sharesSequenceBudget {
                actual.maxTokens = try budget.resolvedOutputTokens(requested: configured.maxTokens, promptTokens: promptTokens.count)
            }
            return actual
        }()

        let diskIdentity: AgentPromptCacheIdentity?
        if isAgentPass, !usesVisualPrefill, managedTextChat == nil,
           !AgentMemoryReviewScope.preservesCheckpoint, !AgentDiskPromptCacheScope.isAuxiliary,
           AgentPromptCacheStore.persists(architecture: loadedModel?.architecture),
           let base = agentPromptCacheIdentity {
            var settings = base.settings
            settings["system"] = StableDigest.digest(data: Data(system.utf8))
            settings["tools"] = StableDigest.digest(data: Data(fingerprint.toolsSignature.utf8))
            settings["thinking"] = String(thinkingEnabled)
            settings["reasoning"] = reasoningStrength.rawValue
            settings["cache"] = fingerprint.cacheConfiguration
            settings["effectiveKVBits"] = (effectiveKVBits ?? resolved.kvBits).map(String.init) ?? "off"
            settings["prefillWindow"] = fingerprint.prefillWindowTokens.map(String.init)
            settings["rawTextOnly"] = String(rawTextOnly)
            diskIdentity = AgentPromptCacheIdentity(chatID: base.chatID, taskID: base.taskID,
                modelPath: base.modelPath, modelFingerprint: base.modelFingerprint,
                templateSHA256: base.templateSHA256, settings: settings)
        } else { diskIdentity = nil }
        let diskTicket = agentPromptCacheWriteTicket
        let diskTranscript = agentPromptCacheTranscriptData
        if !AgentMemoryReviewScope.preservesCheckpoint, !AgentDiskPromptCacheScope.isAuxiliary {
            evaluatedAgentPromptCacheIdentity = diskIdentity
        }
        var restoredDiskTokens: Int?
        var lastDiskPrefixTokens = 0
        if let diskIdentity {
            let replacing = qwenContinuation
            let retainedCheckpointTokens = replacing?.checkpoint?.tokenCount ?? 0
            let currentCanRewind = replacing?.canRewind ?? false
            // `failure`: why a snapshot that matched was not restored once the live cache
            // had been emptied for it (or there was none). The pass then reads everything.
            let diskResult = await container.perform { context -> (box: QwenContinuationBox?, prefixTokens: Int, failure: String?) in
                var emptied = false
                do {
                    guard let candidate = try AgentPromptCacheStore.shared.inspect(
                        identity: diskIdentity, promptTokens: promptTokens) else { return (nil, 0, nil) }
                    guard !currentCanRewind, candidate.tokenCount > retainedCheckpointTokens else {
                        return (nil, candidate.tokenCount, nil)
                    }
                    guard AgentPromptCacheStore.shared.containsCommittedSnapshot(identity: diskIdentity,
                        prefixTokens: Array(promptTokens.prefix(candidate.tokenCount))) else { return (nil, 0, nil) }
                    // Reclaim is not a credit: retire references, clear the pool,
                    // and admit the actual restore against a fresh measurement.
                    replacing?.checkpoint = nil
                    replacing?.dropHeadCheckpoint(MLXContinuationLoss.headDiskRestore)
                    replacing?.modelState = nil
                    replacing?.cache.removeAll()
                    replacing?.promptTokens.removeAll()
                    emptied = true
                    Memory.clearCache()
                    let headerBytes = max(0, candidate.fileBytes - Int64(candidate.tensorBytes) - 8)
                    let workspace = headerBytes.multipliedReportingOverflow(by: 32)
                    guard !workspace.overflow else { return (nil, candidate.tokenCount, MLXContinuationLoss.diskRestoreRefused) }
                    let restoreDemand = NativeMLXMemoryPlanner.Demand(additionalCacheBytes: UInt64(candidate.tensorBytes),
                        workspaceBytes: UInt64(workspace.partialValue) + UInt64(AgentPromptCacheStore.serializationChunkBytes))
                    let observation = NativeMLXRuntimeTelemetry.snapshot(reserveBytes: memoryReserve)
                    guard NativeMLXMemoryPlanner.plan(snapshot: observation, demand: restoreDemand, alreadyReclaimed: true) == .proceed else {
                        promptCacheDiagnostics?.record("prompt cache restore skipped: measured memory admission; snapshot retained")
                        return (nil, candidate.tokenCount, MLXContinuationLoss.diskRestoreRefused)
                    }
                    let restored = try AgentPromptCacheStore.shared.load(candidate)
                    try MLX.withError {
                        eval(restored.cache)
                        if let arrays = try restored.state?.promptCacheRepresentation().arrays { eval(arrays) }
                    }
                    let expected = context.model.newCache(parameters: resolved)
                    func matchesLayout(_ cached: KVCache, _ fresh: KVCache) -> Bool {
                        if let cachedList = cached as? CacheList, let freshList = fresh as? CacheList {
                            let a = MLXPromptCheckpointPolicy.children(of: cachedList)
                            let b = MLXPromptCheckpointPolicy.children(of: freshList)
                            return a.count == b.count && zip(a, b).allSatisfy(matchesLayout)
                        }
                        return type(of: cached) == type(of: fresh)
                            || (cached is QuantizedKVCache && type(of: fresh) == KVCacheSimple.self
                                && (resolved.kvBits != nil || resolved.kvScheme != nil
                                    || (adaptiveMemoryEnabled
                                        && Self.recoveryMayQuantizeKVCache(context.model, architecture: architecture))))
                    }
                    guard restored.cache.count == expected.count,
                          zip(restored.cache, expected).allSatisfy(matchesLayout),
                          MLXAgentCacheReusePolicy.checkpointIsAligned(restored.cache, to: candidate.tokenCount),
                          MLXPromptCheckpointPolicy.bytes(restored.cache) <= candidate.tensorBytes else {
                        throw MLXAgentCacheReusePolicy.Failure.unalignedCache
                    }
                    let box = QwenContinuationBox(sessionID: UUID(), cache: restored.cache,
                        promptTokens: Array(promptTokens.prefix(candidate.tokenCount)), fingerprint: fingerprint)
                    box.modelState = restored.state
                    box.diskPrefixTokens = candidate.tokenCount
                    // A cache restored from disk starts past the head; say so if it had one.
                    box.headLoss = replacing?.headLoss
                    Logger(subsystem: "io.github.abgitdev.llmmini", category: "PromptCache").info(
                        "Agent prompt cache restored tokens=\(candidate.tokenCount) bytes=\(candidate.fileBytes)")
                    promptCacheDiagnostics?.record("prompt cache restored \(candidate.tokenCount) tokens from disk")
                    return (box, candidate.tokenCount, nil)
                } catch {
                    try? AgentPromptCacheStore.shared.discardSnapshot(chatID: diskIdentity.chatID)
                    Logger(subsystem: "io.github.abgitdev.llmmini", category: "PromptCache").info(
                        "Agent prompt cache cold fallback: \(String(describing: error), privacy: .public)")
                    // Before anything was emptied the live cache is as it was, and its plan says the rest.
                    return (nil, 0, emptied ? MLXContinuationLoss.diskRestoreFailed : nil)
                }
            }
            lastDiskPrefixTokens = diskResult.prefixTokens
            if let diskBox = diskResult.box {
                diskBox.agentChatID = diskIdentity.chatID
                qwenContinuation = diskBox
                restoredDiskTokens = diskBox.promptTokens.count
            } else if let failure = diskResult.failure, self.container === container {
                // The emptied live cache (or none) holds nothing: the plan below reads
                // everything, and names the restore that did not happen instead of
                // "no cached prefix" or "cold start".
                recordContinuationLoss(.init(reason: failure, chatID: diskIdentity.chatID, fingerprint: fingerprint),
                                       scope: continuationLossScope)
                if qwenContinuation === replacing { qwenContinuation = nil }
            }
        }
        let sourceSegments = chat.map(Self.agentSourceSegment)
        let previousSegments = qwenContinuation?.sourceSegments ?? []
        let previousPrompt = managedTextChat == nil ? qwenContinuation?.promptTokens : nil
        let cacheBreakAtToken = previousPrompt.flatMap { previous -> Int? in
            let common = QwenStructuredContinuationPolicy.commonPrefixLength(previous, promptTokens)
            return common < previous.count ? common : nil
        }
        if let cacheBreakAtToken {
            Logger(subsystem: "io.github.abgitdev.llmmini", category: "PromptCheckpoint").info(
                "cache break at \(cacheBreakAtToken) tokens; previous \(previousPrompt?.count ?? 0), current \(promptTokens.count)")
        }
#if DEBUG
        if let compactObserver {
            guard lifecycleRevision == compactObserverRevision, self.container === container,
                  realCompactPreparedInputObserverForTesting === compactObserver
            else { throw RealCompactPreparedInputError.staleRegistration }
            try requireRealCompactPreparedInputModeForTesting()
            let metadata = try GGUFToolProtocol.promptMetadata(for: tools)
            let logical = try RealCompactPreparedInputEncoding.mlx(system: system,
                messages: chat + (computerObservation.map { [$0] } ?? []), schemaJSON: metadata.schemaJSON,
                additionalContext: additionalContext, parameters: resolved,
                thinkingEnabled: thinkingEnabled, reasoningStrength: reasoningStrength)
            let observedTokens = try promptTokens.map { token -> Int32 in
                guard let exact = Int32(exactly: token) else { throw RealCompactPreparedInputError.invalidInput }
                return exact
            }
            try compactObserver.record(logicalInputJSON: logical, toolSchemaJSON: metadata.schemaJSON,
                toolNames: metadata.names, preparedTokenIDs: observedTokens, preparedTokenShape: preparedTokenShape,
                formattedPromptUTF8: nil, hasMedia: usesVisualPrefill)
        }
#endif
        let cachedContinuation = managedTextChat == nil ? qwenContinuation : nil
        // Why no cache is held, if one was: this plan names it, and a failed
        // attempt hands it on to its retry. An Agent conversation is known by
        // its chat identity, any other pass by its fingerprint.
        let lossScope = continuationLossScope
        let conversationID = isAgentPass && !lossScope ? agentPromptCacheIdentity?.chatID : nil
        let pendingLoss = takeContinuationLoss(scope: lossScope, chatID: conversationID, fingerprint: fingerprint)
        let inheritedLoss = pendingLoss?.reason
            ?? (continuationLossesDropped.contains(lossScope) ? MLXContinuationLoss.unrecorded : nil)
        let removedVisualPrefix = !usesVisualPrefill && cachedContinuation?.visualPrompt != nil
        var prefixPlan = QwenStructuredContinuationPolicy.plan(
            cachedPromptTokens: cachedContinuation?.promptTokens ?? [],
            promptTokens: promptTokens,
            cachedFingerprint: cachedContinuation?.fingerprint,
            fingerprint: fingerprint,
            visualIncompatibility: visualUnavailable,
            cacheCanRewind: cachedContinuation?.canRewind ?? true
        )
        if prefixPlan.reusesPrefix {
            let aligned = prefixPlan.reusedPrefixTokens / window * window
            prefixPlan = .init(reusedPrefixTokens: aligned,
                newlyEvaluatedTokens: promptTokens.count - aligned,
                invalidationReason: aligned > 0 ? nil : "prefix shorter than prefill window")
        }
        // The cached image tokens stand for pixels this prompt does not have.
        // Attention that can rewind and carries no model state still holds the
        // text before the first of them exactly; any other cache goes back to
        // a text checkpoint below, or reads everything.
        if removedVisualPrefix,
           !(prefixPlan.reusesPrefix && cachedContinuation?.canRewind == true
             && cachedContinuation?.isTextPrefix(prefixPlan.reusedPrefixTokens) == true) {
            prefixPlan = .init(reusedPrefixTokens: 0, newlyEvaluatedTokens: promptTokens.count,
                               invalidationReason: "visual input was removed")
        }
        var plan = MLXAgentCacheReusePolicy.validated(prefixPlan,
            cache: cachedContinuation?.cache ?? [], promptTokenCount: promptTokens.count)
        if plan.invalidationReason == MLXContinuationLoss.coldStart, cachedContinuation == nil {
            // "cold start" stays for a conversation nothing was cached for yet.
            if managedTextChat != nil {
                plan = .init(reusedPrefixTokens: 0, newlyEvaluatedTokens: promptTokens.count,
                             invalidationReason: MLXContinuationLoss.managedTextPass)
            } else if let inheritedLoss {
                plan = .init(reusedPrefixTokens: 0, newlyEvaluatedTokens: promptTokens.count,
                             invalidationReason: inheritedLoss)
            }
        }
        var restoresCheckpoint = false
        var restoresHead = false
        if let restoredDiskTokens {
            plan = .init(reusedPrefixTokens: restoredDiskTokens,
                newlyEvaluatedTokens: promptTokens.count - restoredDiskTokens, invalidationReason: nil)
        }
        // Is the head checkpoint this cache holds still the head of this
        // prompt? Checked only for a pass whose controller named its head.
        var headInvalidation: String?
        if stableHead != nil, let box = cachedContinuation, let held = box.headCheckpoint, box.fingerprint == fingerprint {
            if !(held.tokenCount < promptTokens.count && box.headTokens.count == held.tokenCount
                 && promptTokens.starts(with: box.headTokens)) {
                headInvalidation = "head changed: "
                    + (CompactionPassReuse.changedSegment(held: box.headSegments, current: headSegments) ?? "task message")
            } else if !held.canRestore(from: box.cache) {
                headInvalidation = MLXContinuationLoss.headCacheMoved
            }
        }
        if visualUnavailable == nil,
           let existing = cachedContinuation, existing.fingerprint == fingerprint {
            if let visualPrompt {
                // Even attention-only visual models need the position state at
                // this boundary. A live end-of-decode state may include newer media.
                let checkpoint = existing.checkpoint
                let common = QwenStructuredContinuationPolicy.commonPrefixLength(existing.promptTokens, promptTokens)
                let candidate = checkpoint.flatMap { $0.tokenCount <= common ? $0 : nil }
                let compared = candidate?.tokenCount ?? common
                if let reason = visualPrompt.mismatch(with: existing.visualPrompt, through: compared) {
                    plan = .init(reusedPrefixTokens: 0, newlyEvaluatedTokens: promptTokens.count,
                                 invalidationReason: reason)
                } else if let candidate, candidate.tokenCount < promptTokens.count,
                          candidate.canRestore(from: existing.cache) {
                    restoresCheckpoint = true
                    plan = .init(reusedPrefixTokens: candidate.tokenCount,
                                 newlyEvaluatedTokens: promptTokens.count - candidate.tokenCount, invalidationReason: nil)
                } else if existing.canRewind, plan.reusesPrefix,
                          visualPrompt.mismatch(with: existing.visualPrompt, through: plan.reusedPrefixTokens) == nil {
                    // A model with no state has no position state to restore: the
                    // attention prefix is everything it holds there. `plan` stays the
                    // validated, window-aligned common prefix; every image before that
                    // boundary is the picture the cache read, and none is split by it.
                    restoresCheckpoint = false
                } else {
                    plan = .init(reusedPrefixTokens: 0, newlyEvaluatedTokens: promptTokens.count,
                         invalidationReason: "visual prompt has no matching stable checkpoint")
                }
            } else if (!plan.reusesPrefix || MLXAgentCacheReusePolicy.requiresCheckpoint(existing.cache) || existing.modelState != nil),
                      let checkpoint = existing.checkpoint,
                      existing.isTextPrefix(checkpoint.tokenCount),
                      MLXPromptCheckpointPolicy.restorable(tokenCount: checkpoint.tokenCount,
                          cachedPrompt: existing.promptTokens, prompt: promptTokens),
                      checkpoint.canRestore(from: existing.cache) {
                restoresCheckpoint = true
                plan = .init(reusedPrefixTokens: checkpoint.tokenCount,
                             newlyEvaluatedTokens: promptTokens.count - checkpoint.tokenCount, invalidationReason: nil)
            } else if (!plan.reusesPrefix || MLXAgentCacheReusePolicy.requiresCheckpoint(existing.cache) || existing.modelState != nil),
                      restoredDiskTokens == nil, headInvalidation == nil,
                      let head = existing.headCheckpoint, stableHead != nil,
                      existing.isTextPrefix(head.tokenCount), promptTokens.count > head.tokenCount,
                      (head.tokenCount > (plan.reusesPrefix ? plan.reusedPrefixTokens : 0)),
                      existing.headTokens.count == head.tokenCount, promptTokens.starts(with: existing.headTokens),
                      head.canRestore(from: existing.cache) {
                // N33: the prompt changed after the task (a compaction rewrote what
                // follows it), before the moving checkpoint: back to the end of the
                // stable head instead of token 0.
                restoresCheckpoint = true
                restoresHead = true
                plan = .init(reusedPrefixTokens: head.tokenCount,
                             newlyEvaluatedTokens: promptTokens.count - head.tokenCount, invalidationReason: nil)
            }
        }
        // The token log can keep more than the plan above: the tokens the last
        // pass generated and an unaligned tail. It replaces that plan only when
        // the cache is known to hold exactly what this prompt starts with.
        let keepsTokenLog = MLXTokenLogPolicy.isEnabled() && !usesVisualPrefill && managedTextChat == nil
        var continuesTokenLog = false
        var generatedTokenReuse: GeneratedTokenReuse?
        if keepsTokenLog, visualUnavailable == nil, restoredDiskTokens == nil,
           let existing = cachedContinuation, existing.visualPrompt == nil, existing.fingerprint == fingerprint {
            var refusal: MLXTokenLogPolicy.Refusal?
            if let log = existing.tokenLog {
                if let kept = MLXTokenLogPolicy.reusableTokens(log: log, prompt: promptTokens,
                    cache: existing.cache, canRewind: existing.canRewind) {
                    // A cache that cannot rewind moves past its checkpoint here,
                    // so it continues only when the window boundary the
                    // checkpoint path takes in this pass still lies ahead. The
                    // pass then leaves its checkpoint exactly where it would
                    // without the log, and a later mismatch costs the same.
                    // A short tool result fails this test and is read as before.
                    if !existing.canRewind, alignedCheckpoint <= kept {
                        refusal = .noCheckpointBoundary
                    } else if kept > plan.reusedPrefixTokens || !plan.reusesPrefix {
                        plan = .init(reusedPrefixTokens: kept, newlyEvaluatedTokens: promptTokens.count - kept,
                                     invalidationReason: nil)
                        restoresCheckpoint = false
                        restoresHead = false
                        continuesTokenLog = true
                    }
                } else { refusal = .partialMatch }
            } else { refusal = .logUnknown }
            generatedTokenReuse = .init(
                keptTokens: continuesTokenLog ? max(0, plan.reusedPrefixTokens - existing.promptTokens.count) : 0,
                refusal: refusal)
            if let refusal { promptCacheDiagnostics?.record("Generated tokens not kept: \(refusal.rawValue)") }
        }
        let continuesLog = continuesTokenLog
        // The first pass after a compaction says what it read again and,
        // when it read everything, why.
        var compactionReuse: CompactionPassReuse?
        if let stableHead, stableHead.followsCompaction {
            if plan.reusesPrefix, plan.reusedPrefixTokens > 0 {
                compactionReuse = .init(headTokens: headBoundary, reusedTokens: plan.reusedPrefixTokens,
                                        readTokens: plan.newlyEvaluatedTokens, fullRead: nil)
            } else {
                let held = cachedContinuation
                let reason = CompactionPassReuse.fullReadReason(hasCache: held != nil,
                    planReason: plan.invalidationReason,
                    systemChanged: held.map { $0.fingerprint.system != fingerprint.system } ?? false,
                    toolsChanged: held.map { $0.fingerprint.toolsSignature != fingerprint.toolsSignature } ?? false,
                    changedBlock: held.flatMap { box in box.headSystemBlocks.isEmpty ? nil
                        : CompactionPassReuse.changedBlock(held: box.headSystemBlocks, current: stableHead.systemBlocks) },
                    changedSegment: headInvalidation.flatMap { $0.hasPrefix("head changed: ") ? String($0.dropFirst("head changed: ".count)) : nil },
                    holdsHead: held?.headCheckpoint != nil && headInvalidation == nil,
                    headLoss: headInvalidation ?? held?.headLoss,
                    needsCheckpoint: held.map { MLXAgentCacheReusePolicy.requiresCheckpoint($0.cache) || $0.modelState != nil } ?? true)
                compactionReuse = .init(headTokens: headBoundary, reusedTokens: 0, readTokens: promptTokens.count,
                                        fullRead: reason)
            }
        }
        lastCompactionPassReuse = compactionReuse
        if let compactionReuse { promptCacheDiagnostics?.record(compactionReuse.traceLine) }
        let invalidationSegment: String? = plan.reusesPrefix ? nil : {
            if let reason = plan.invalidationReason, reason != "prefix diverged" && !reason.hasPrefix(QwenStructuredContinuationPolicy.unrewindableDivergenceReason) {
                return "cache/" + reason
            }
            if let changed = zip(previousSegments, sourceSegments).enumerated().first(where: { $0.element.0 != $0.element.1 }) {
                return "history[\(changed.offset)]/" + String(sourceSegments[changed.offset].prefix(while: { $0 != ":" }))
            }
            if let common = cacheBreakAtToken, let previousPrompt,
               common >= previousPrompt.count - QwenStructuredContinuationPolicy.generationPromptTailTokens { return "generation-tail" }
            return "template/rendered-history"
        }()
        if let invalidationSegment {
            promptCacheDiagnostics?.record("Cold prefill: reason=\(plan.invalidationReason ?? "cache unavailable") firstDifferingToken=\(cacheBreakAtToken.map(String.init) ?? "none") segment=\(invalidationSegment)")
        }
        let reuse = plan.reusesPrefix
        let reusedPrefixTokens = plan.reusedPrefixTokens
        let savedDiskPrefixTokens = lastDiskPrefixTokens
        let restoresPromptCheckpoint = restoresCheckpoint
        let restoresDiskPrefix = restoredDiskTokens != nil
        inspection?.recorder.update(inspection!.id) {
            $0.promptTokens = promptTokens.count
            $0.reusedTokens = plan.reusedPrefixTokens
            $0.evaluatedTokens = plan.newlyEvaluatedTokens
            $0.cacheBreakAtToken = cacheBreakAtToken
            $0.cacheInvalidationSegment = invalidationSegment
            $0.generatedTokenReuse = generatedTokenReuse
            $0.compactionReuse = compactionReuse
            $0.cache = restoresCheckpoint ? .restored : (reuse ? .reused : .fresh)
            $0.prepared = true
        }
        // A pass of another conversation takes the one live cache, whether it reads
        // everything or continues a prefix the two share: the conversation that held
        // it says so when it returns and finds nothing.
        if let held = qwenContinuation, !ContinuationLoss.isCache(held, of: conversationID, fingerprint) {
            recordContinuationLoss(.init(reason: MLXContinuationLoss.otherConversation, cache: held), scope: lossScope)
        }
        if !reuse {
            qwenContinuation = nil
        }
        // A head checkpoint that no longer heads this prompt is released;
        // the reason stays with the cache for the receipt of a later compaction.
        if let headInvalidation, let box = qwenContinuation, !restoresHead {
            box.dropHeadCheckpoint(headInvalidation)
        }
        let restoresHeadCheckpoint = restoresHead
        // This pass reads through the head's boundary and the cache it
        // leaves holds no checkpoint there yet: take one on the way.
        let headCapture: MLXPromptCheckpointPass.Head? = {
            guard let stableHead, let headBoundary, !usesVisualPrefill, managedTextChat == nil,
                  headBoundary > plan.reusedPrefixTokens else { return nil }
            if reuse, let box = qwenContinuation, box.headCheckpoint != nil { return nil }
            return .init(limit: headBoundary, promptTokens: Array(promptTokens.prefix(headBoundary)),
                         segments: headSegments, blocks: stableHead.systemBlocks)
        }()
#if DEBUG
        let producerSpan = try beginRealManagedSpanForTesting(chat: managedTextChat)
#endif
        let existing = qwenContinuation
        let recoveryHolder = MLXAgentMemoryRecoveryHolder()
        let boundaryState = isAgentPass ? AgentForeignRoleBoundaryState() : nil
        let stoppedPassCapture = isAgentPass ? agentStoppedPassCapture : nil
        if isAgentPass { agentForeignRoleBoundaryState = boundaryState }
        let generationResult: MLXFullHistoryPassConstruction
        do {
            generationResult = try await container.perform(nonSendable: prepared) {
                (context: MLXLMCommon.ModelContext, preparedInput: LMInput) async throws -> MLXFullHistoryPassConstruction in
                let prefilling = wallClock?.begin(.prefill)
                defer { prefilling?.end() }
                // This async owner fence is after container acquisition and
                // before any native prefill. It never changes prepared input.
                try await validateManagedPass?()
                try Task.checkCancellation()
                let live: QwenContinuationBox
                let ids: [Int]
                if reuse, let existing {
                    if continuesLog {
                        // Attention that can rewind drops what follows the match.
                        // Any other cache stays put, and must stand exactly there.
                        if existing.canRewind {
                            try MLXAgentCacheReusePolicy.alignAttention(existing.cache, to: reusedPrefixTokens)
                        }
                        guard MLXTokenLogPolicy.holds(existing.cache, reusedPrefixTokens) else {
                            throw MLXAgentCacheReusePolicy.Failure.unalignedCache
                        }
                        // Prefill gets the state a prefill would have left. The
                        // speculative head's inputs belong to the last decode
                        // step and are rebuilt for this pass's final window.
                        existing.modelState?[mtpEmitFlagKey] = nil
                        existing.modelState?[mtpLastHiddenStatesKey] = nil
                        existing.modelState?[mtpInputTokensKey] = nil
                    } else if restoresPromptCheckpoint,
                              let checkpoint = restoresHeadCheckpoint ? existing.headCheckpoint : existing.checkpoint {
                        existing.cache = try checkpoint.restoredCache(from: existing.cache)
                        existing.modelState = checkpoint.state
                        // The moving checkpoint lay beyond the head; the head is it now.
                        if restoresHeadCheckpoint { existing.checkpoint = checkpoint }
                        guard MLXAgentCacheReusePolicy.checkpointIsAligned(existing.cache, to: reusedPrefixTokens) else {
                            throw MLXAgentCacheReusePolicy.Failure.unalignedCache
                        }
                    } else if !restoresDiskPrefix {
                        try MLXAgentCacheReusePolicy.alignAttention(existing.cache, to: reusedPrefixTokens)
                    }
                    if let checkpoint = existing.checkpoint,
                       !MLXPromptCheckpointPolicy.restorable(tokenCount: checkpoint.tokenCount,
                           cachedPrompt: existing.promptTokens, prompt: promptTokens) {
                        existing.checkpoint = nil
                    }
                    ids = Array(promptTokens[reusedPrefixTokens...])
                    existing.promptTokens = promptTokens
                    existing.fingerprint = fingerprint
                    live = existing
                } else {
                    live = QwenContinuationBox(
                        sessionID: UUID(),
                        cache: context.model.newCache(parameters: resolved),
                        promptTokens: promptTokens,
                        fingerprint: fingerprint
                    )
                    ids = promptTokens
                }
                live.sourceSegments = sourceSegments
                live.visualPrompt = visualPrompt
                live.stablePrefixTokens = stablePrefixTokens
                live.generatedTurn = .init(promptTokenCount: promptTokens.count)
                live.tokenLog = nil
                if diskIdentity != nil { live.diskPrefixTokens = savedDiskPrefixTokens }
                let memoryRecovery = isAgentPass ? MLXAgentMemoryRecovery(parameters: resolved,
                    supportsQuantization: adaptiveMemoryEnabled
                        && Self.recoveryMayQuantizeKVCache(context.model, architecture: architecture),
                    fallbackBytesPerToken: modelMemoryEstimate?.kvPerToken ?? 131_072,
                    fallbackFixedBytes: modelMemoryEstimate?.kvFixed ?? 0,
                    attentionHeads: memoryAttentionHeads, sparseAttention: memorySparseAttention,
                    reserveBytes: memoryReserve, diagnostics: promptCacheDiagnostics,
                    preservesCheckpoint: AgentMemoryReviewScope.preservesCheckpoint,
                    initialEffectiveBits: effectiveKVBits ?? resolved.kvBits,
                    managesQuantization: adaptiveMemoryEnabled) : nil
                memoryRecovery?.decisionObserver = { receipt in
                    if let inspection { inspection.recorder.recordMemoryDecision(inspection.id, receipt) }
                }
                promptCacheDiagnostics?.installMemoryDecisionSink { receipt in
                    if let inspection { inspection.recorder.recordMemoryDecision(inspection.id, receipt) }
                }
                memoryRecovery?.preserveCheckpoint = { checkpoint, cache in
                    guard let boundIdentity = Self.effectiveDiskIdentity(diskIdentity, cache: cache),
                          let exported = try? checkpoint.exportedCache(from: cache) else { return false }
                    let prefix = Array(promptTokens.prefix(checkpoint.tokenCount))
                    if AgentPromptCacheStore.shared.containsCommittedSnapshot(identity: boundIdentity, prefixTokens: prefix) { return true }
                    return Self.saveAgentPromptPrefix(cache: exported, state: checkpoint.state, tokens: promptTokens,
                        evaluated: checkpoint.tokenCount, stablePrefixTokens: stablePrefixTokens, identity: boundIdentity, ticket: diskTicket,
                        transcript: diskTranscript, diagnostics: promptCacheDiagnostics)
                }
                recoveryHolder.value = memoryRecovery
                defer {
                    if Task.isCancelled, let checkpoint = live.checkpoint,
                       let restored = try? checkpoint.restoredCache(from: live.cache) {
                        Self.saveAgentPromptPrefix(cache: restored, state: checkpoint.state,
                            tokens: promptTokens, evaluated: checkpoint.tokenCount, stablePrefixTokens: stablePrefixTokens,
                            identity: diskIdentity, ticket: diskTicket, transcript: diskTranscript,
                            diagnostics: promptCacheDiagnostics)
                    }
                }
                let suffixShape = try MLXPromptTokenShapePolicy.reconstructedShape(
                    preparedShape: preparedTokenShape,
                    suffixTokenCount: ids.count
                )
                // Convert the synchronous tensor and prefill work into an
                // ordinary Swift error. Start the async decode task only after
                // leaving withError so it cannot inherit a stale ErrorBox.
                var chunkedPrefillSeconds = 0.0
                var checkpointPass: MLXPromptCheckpointPass?
                var (promptTokenCount, iterator) = try await { () async throws -> (Int, TokenIterator) in
                    // Crossing into the model container is another await
                    // boundary. Refuse changed inputs before any model prefill.
                    try await validateInput?()
#if DEBUG
                    try compactObserver?.requireValid()
#endif
                    // A VLM needs its complete prepared tensors, grids,
                    // position ids, and attention mask. Rebuilding from only
                    // token ids discards the actual image/video content.
                    let samplingProcessor = resolved.processor()
                    let budgetProcessor = ReasoningBudgetProcessor.make(
                        budget: isAgentPass ? reasoningBudget
                            : ReasoningBudgetPolicy.fittedChatTokens(reasoningBudget, outputLimit: resolved.maxTokens),
                        tokenizer: context.tokenizer,
                        renderedSuffix: context.tokenizer.decode(tokenIds: Array(promptTokens.suffix(16))),
                        base: samplingProcessor, isAgentPass: isAgentPass,
                        level: reasoningStrength,
                        kind: isAgentPass ? AgentPassScope.reasoningBudgetKind : nil,
                        inspection: inspection)
                    live.generatedTurn?.reasoning = budgetProcessor?.tracker
                    var passProcessor: (any LogitProcessor)? = budgetProcessor.map { $0 as any LogitProcessor } ?? samplingProcessor
#if DEBUG
                    if let observer = MLXPromptCheckpointPolicy.logitsObserverForTesting {
                        passProcessor = MLXCheckpointLogitsObserver(base: passProcessor, observe: observer)
                    }
#endif
                    if usesVisualPrefill {
                        // The window is the configured one unless memory admission had to
                        // offer this model smaller pieces. It sizes the forwards only: the
                        // checkpoint stays on the boundary computed from the configured window.
                        let visualWindow = try memoryRecovery?.prepareOpaquePrompt(cache: live.cache,
                            promptTokens: ids.count, window: window,
                            piecesFollowWindow: visualPrompt != nil
                                && (context.model as? any MLXVisualPromptSupporting)?.visualPrefillHonorsWindow == true) ?? window
                        var offset = reusedPrefixTokens
                        var state = live.modelState
                        if let visualPrompt, checkpointLimit > max(offset, live.checkpoint?.tokenCount ?? 0),
                           !AgentMemoryReviewScope.preservesCheckpoint {
                            let started = ContinuousClock.now
                            state = try visualPrompt.prefillCheckpoint(preparedInput, model: context.model,
                                cache: live.cache, state: state, from: offset, to: checkpointLimit, window: visualWindow)
                            offset = checkpointLimit
                            checkpointPass = MLXPromptCheckpointPass(live, reusedPrefixTokens: reusedPrefixTokens, checkpointLimit: checkpointLimit)
                            try checkpointPass?.finalBoundary(live, evaluated: offset, state: state)
                            chunkedPrefillSeconds = ContextInspectionRecorder.seconds(started.duration(to: .now))
                        }
                        let input = offset > 0
                            ? visualPrompt?.slice(preparedInput, tokens: offset ..< promptTokens.count) ?? preparedInput
                            : preparedInput
                        var visualParameters = resolved
                        if visualPrompt != nil { visualParameters.prefillStepSize = visualWindow }
                        if var budget = passProcessor {
                            budget.prompt(preparedInput.text.tokens)
                            maybeQuantizeKVCache(cache: &live.cache, kvBits: resolved.kvBits,
                                kvGroupSize: resolved.kvGroupSize, quantizedKVStart: resolved.quantizedKVStart,
                                kvScheme: resolved.kvScheme)
                            let iterator = try MLX.withError { try TokenIterator(input: input,
                                model: context.model, cache: live.cache, state: state,
                                processor: MLXPrimedLogitProcessor(base: budget),
                                sampler: resolved.sampler(), prefillStepSize: visualParameters.prefillStepSize,
                                maxTokens: resolved.maxTokens, kvBits: resolved.kvBits,
                                kvGroupSize: resolved.kvGroupSize, quantizedKVStart: resolved.quantizedKVStart,
                                kvScheme: resolved.kvScheme) }
                            return (ids.count, iterator)
                        }
                        let iterator = try MLX.withError { try TokenIterator(
                            input: input, model: context.model, cache: live.cache, state: state, parameters: visualParameters
                        ) }
                        return (ids.count, iterator)
                    }
                    if managedTextChat == nil {
                        checkpointPass = MLXPromptCheckpointPass(live, reusedPrefixTokens: reusedPrefixTokens,
                                                                 checkpointLimit: checkpointLimit, head: headCapture)
                    }
                    let chunkedStarted = ContinuousClock.now
                    let remainder: MLXCancellablePrefill.Remainder = try await {
                    // Transfer ownership for the entire inout call. Callbacks
                    // receive its current cache explicitly, so none reads the
                    // exclusively borrowed property or retains old leaves
                    // across a precision conversion.
                    var workingCache = live.cache
                    live.cache.removeAll()
                    defer { live.cache = workingCache }
                    return try await MLXCancellablePrefill.runMutableAsync(
                        tokens: ids,
                        preparedShape: preparedTokenShape,
                        model: context.model,
                        cache: &workingCache,
                        state: live.modelState,
                        windowSize: resolved.prefillStepSize,
                        alignCheckpointToWindow: managedTextChat == nil,
                        checkpointTokenCount: checkpointLimit > reusedPrefixTokens ? checkpointLimit - reusedPrefixTokens : nil,
                        promptProgress: promptProgress,
                        maximumTailTokens: { memoryRecovery?.maximumTailTokens ?? Int.max },
                        preparePiece: { cache, count, _ in
                            let admitted = try await memoryRecovery?.prepareWhenAvailable(cache: &cache, live: live, maximumTokens: count) ?? count
                            // A memory wait may outlive the source snapshot.
                            // Refuse changed inputs before the next model piece.
                            try await validateInput?()
                            return admitted
                        },
                        completedPiece: { cache, _ in
                            try memoryRecovery?.completePiece(cache: &cache, live: live)
                        },
                        interrupted: { cache, evaluatedSuffix, state in
                            Self.saveAgentPromptPrefix(cache: cache, state: state,
                                tokens: promptTokens, evaluated: reusedPrefixTokens + evaluatedSuffix, stablePrefixTokens: stablePrefixTokens,
                                identity: diskIdentity, ticket: diskTicket, transcript: diskTranscript,
                                diagnostics: promptCacheDiagnostics)
                        },
                        boundary: { cache, evaluatedSuffix, state in
                            live.cache = cache
                            defer { live.cache.removeAll() }
                            try checkpointPass?.boundary(live,
                                evaluated: reusedPrefixTokens + evaluatedSuffix, state: state)
                            let evaluated = reusedPrefixTokens + evaluatedSuffix
                            if evaluated == checkpointLimit, checkpointPass?.decision == .refused,
                               evaluated - live.diskPrefixTokens >= 4_096,
                               Self.saveAgentPromptPrefix(cache: cache, state: state, tokens: promptTokens,
                                   evaluated: evaluated, stablePrefixTokens: stablePrefixTokens, identity: diskIdentity,
                                   ticket: diskTicket, transcript: diskTranscript, diagnostics: promptCacheDiagnostics) {
                                live.diskPrefixTokens = evaluated
                            }
                        }
                    )
                    }()
                    chunkedPrefillSeconds = ContextInspectionRecorder.seconds(chunkedStarted.duration(to: .now))
                    let evaluated = reusedPrefixTokens + ids.count - remainder.tokens.count
                    // A requested precision change must finish before the
                    // checkpoint borrows the current attention identities.
                    try memoryRecovery?.completePiece(cache: &live.cache, live: live)
                    do { try checkpointPass?.finalBoundary(live, evaluated: evaluated, state: remainder.state) }
                    catch {
                        if error is CancellationError {
                            Self.saveAgentPromptPrefix(cache: live.cache, state: remainder.state,
                                tokens: promptTokens, evaluated: evaluated, stablePrefixTokens: stablePrefixTokens, identity: diskIdentity,
                                ticket: diskTicket, transcript: diskTranscript,
                                diagnostics: promptCacheDiagnostics)
                        }
                        throw error
                    }
                    if diskIdentity != nil {
                        if checkpointPass?.decision == .refused,
                           evaluated >= live.diskPrefixTokens,
                           evaluated - live.diskPrefixTokens >= 4_096 {
                            if Self.saveAgentPromptPrefix(cache: live.cache, state: remainder.state,
                                tokens: promptTokens, evaluated: evaluated, stablePrefixTokens: stablePrefixTokens, identity: diskIdentity,
                                ticket: diskTicket, transcript: diskTranscript,
                                diagnostics: promptCacheDiagnostics) {
                                live.diskPrefixTokens = evaluated
                            }
                        } else {
                            let reason = checkpointPass?.decision == .refused
                                ? "prefix grew less than 4096 tokens" : "RAM checkpoint not refused"
                            promptCacheDiagnostics?.record("prompt cache spill skipped: \(reason)")
                        }
                    }
                    let input: LMInput
                    if managedTextChat != nil, remainder.tokens.count == ids.count {
                        input = preparedInput
                    } else if remainder.tokens.count == ids.count {
                        input = LMInput(tokens: LLMEngine.tokenTensor(ids, shape: suffixShape))
                    } else {
                        input = LMInput(tokens: LLMEngine.tokenTensor(
                            remainder.tokens,
                            shape: try MLXPromptTokenShapePolicy.reconstructedShape(
                                preparedShape: preparedTokenShape,
                                suffixTokenCount: remainder.tokens.count
                            )
                        ))
                    }
                    var iteratorParameters = resolved
                    if let memoryRecovery {
                        iteratorParameters.prefillStepSize = MLXPromptSafetyPolicy.iteratorPrefillStepTokens(
                            admitted: try await memoryRecovery.prepareWhenAvailable(cache: &live.cache,
                                live: live, maximumTokens: remainder.tokens.count),
                            configured: resolved.prefillStepSize)
                        // The owned recovery controller replaces leaves at
                        // checked boundaries. Disable the SDK's unchecked,
                        // post-checkpoint conversion of those same leaves.
                        if memoryRecovery.controlsQuantization {
                            iteratorParameters.kvBits = nil
                            iteratorParameters.kvScheme = nil
                        }
                    }
                    // The final tail admission also suspends during recovery.
                    try await validateInput?()
                    var iteratorState = remainder.state
                    if usesPromptLookup,
                       (context.model as? any HybridMTPModel)?.hasMTPHead == true {
                        if iteratorState == nil { iteratorState = LMOutput.State() }
                        iteratorState?[mtpEmitFlagKey] = true
                    } else {
                        iteratorState?[mtpEmitFlagKey] = nil
                        iteratorState?[mtpLastHiddenStatesKey] = nil
                        iteratorState?[mtpInputTokensKey] = nil
                    }
                    if let budget = passProcessor {
                        // Non-managed paths retain the SDK's ordinary policy;
                        // adaptive Agent leaves were already converted before
                        // their checkpoint borrowed those identities.
                        maybeQuantizeKVCache(cache: &live.cache, kvBits: iteratorParameters.kvBits,
                            kvGroupSize: resolved.kvGroupSize, quantizedKVStart: resolved.quantizedKVStart,
                            kvScheme: iteratorParameters.kvScheme)
                        let iterator = try MLX.withError { try TokenIterator(
                            input: input, model: context.model, cache: live.cache,
                            state: iteratorState, processor: budget, sampler: resolved.sampler(),
                            prefillStepSize: iteratorParameters.prefillStepSize, maxTokens: resolved.maxTokens,
                            kvBits: iteratorParameters.kvBits, kvGroupSize: resolved.kvGroupSize,
                            quantizedKVStart: resolved.quantizedKVStart, kvScheme: iteratorParameters.kvScheme) }
                        return (ids.count, iterator)
                    }
                    let iterator = try MLX.withError { try TokenIterator(
                        input: input,
                        model: context.model,
                        cache: live.cache,
                        state: iteratorState,
                        parameters: iteratorParameters
                    ) }
                    return (ids.count, iterator)
                }()
                let checkpointTokens = usesVisualPrefill || checkpointPass != nil ? live.checkpoint?.tokenCount : nil
                live.modelState = iterator.state
                var mtpStatus = mtpGate ?? .unavailable(mtpCapability)
                if usesPromptLookup {
                    let commit: ([KVCache], LMOutput.State?) -> Void = { caches, state in
                        live.commitSpeculativeCache(caches, state: state)
                    }
                    if iterator.enableMTP(commit: commit) {
                        mtpStatus = .ready
                    } else {
                        if (context.model as? any HybridMTPModel)?.hasMTPHead == true { mtpStatus = .cacheOrState }
                        iterator.enablePromptLookup(context: promptTokens, commit: commit)
                    }
                }
                if let inspection { inspection.recorder.update(inspection.id) { $0.mtpStatus = mtpStatus } }
                let renderedSuffix = context.tokenizer.decode(tokenIds: Array(promptTokens.suffix(64)))
                let startsInsideReasoning = ReasoningSegmentTracker(renderedSuffix: renderedSuffix).isReasoning
                let boundaryProbe = isAgentPass ? (try? context.tokenizer.applyChatTemplate(
                    messages: AgentForeignRoleBoundaryPolicy.probeMessages, tools: tools,
                    additionalContext: additionalContext)).map { context.tokenizer.decode(tokenIds: $0) } : nil
                let probeToolName = ToolCallMarkupPresentationPolicy.names(in: tools).sorted().first
                let boundaryToolProbe = isAgentPass ? probeToolName.flatMap { name in
                    (try? context.tokenizer.applyChatTemplate(
                        messages: AgentForeignRoleBoundaryPolicy.toolProbeMessages(name: name), tools: tools,
                        additionalContext: additionalContext)).map { context.tokenizer.decode(tokenIds: $0) }
                } : nil
                let harmony = HarmonyToolProtocol.supports(tokenizer: context.tokenizer)
                let boundaryMarkers = isAgentPass ? (harmony ? HarmonyToolProtocol.foreignRoleMarkers : AgentForeignRoleBoundaryPolicy.markers(
                    renderedProbe: boundaryProbe ?? "",
                    renderedToolProbe: boundaryToolProbe)) : nil
                let boundaryStopToken = context.tokenizer.eosTokenId
                    ?? context.configuration.eosTokenIds.first
                    ?? context.configuration.extraEOSTokens.compactMap { context.tokenizer.convertTokenToId($0) }.first
                    ?? context.tokenizer.unknownTokenId
                let tokenizer = context.tokenizer
                let generation: AsyncStream<Generation>, generationTask: Task<Void, Never>
                let guardedIterator = MLXMemoryGuardedTokenIterator(base: consume iterator,
                    recovery: memoryRecovery, live: live,
                    loggedPrompt: keepsTokenLog ? promptTokens : nil,
                    onSpeculationFallback: {
                        if let inspection {
                            inspection.recorder.update(inspection.id) {
                                if $0.mtpStatus == .ready { $0.mtpStatus = .memoryBudget }
                            }
                        }
                    })
                if rawTextOnly || harmony {
                    (generation, generationTask) = Self.rawTextGeneration(promptTokenCount: promptTokenCount,
                        configuration: context.configuration, tokenizer: context.tokenizer, iterator: guardedIterator,
                        renderedSuffix: context.tokenizer.decode(tokenIds: Array(promptTokens.suffix(64))),
                        inspection: inspection, progress: tokenProgress, promptProgress: promptProgress,
                        boundaryMarkers: boundaryMarkers, boundaryState: boundaryState,
                        stoppedPassCapture: stoppedPassCapture, boundaryStopToken: boundaryStopToken)
                } else {
#if DEBUG
                if let producerSpan {
                    (generation, generationTask) = MLXLMCommon.generateTask(
                        promptTokenCount: promptTokenCount, modelConfiguration: context.configuration,
                        tokenizer: context.tokenizer, iterator: AgentForeignRoleBoundaryTokenIterator(ContextInspectionTokenIterator(ObservedManagedTextTokenIterator(guardedIterator,
                            trace: producerSpan.trace, streamID: producerSpan.streamID), pass: inspection, progress: tokenProgress,
                            promptProgress: promptProgress, decodeToken: { tokenizer.decode(tokenIds: [$0]) },
                            liveTextDecoder: LiveTokenText.decoder(for: tokenizer),
                            renderedSuffix: context.tokenizer.decode(tokenIds: Array(promptTokens.suffix(64)))), tokenizer: context.tokenizer, markers: boundaryMarkers,
                            state: boundaryState, capture: stoppedPassCapture, stopToken: boundaryStopToken,
                            renderedSuffix: renderedSuffix,
                            terminalTokenIDs: AgentForeignRoleBoundaryPolicy.terminalTokenIDs(configuration: context.configuration, tokenizer: context.tokenizer)), tools: managedTextChat == nil ? tools : nil,
                    onCompleteToolCall: { [capture = AgentPassScope.current] call in
                        let identified = ToolCall(function: call.function, id: call.id ?? "call_" + UUID().uuidString)
                        capture?.recordPositioned(identified, end: capture?.producerByteEnd ?? 0)
                        return identified
                    })
                } else {
                (generation, generationTask) = MLXLMCommon.generateTask(
                    promptTokenCount: promptTokenCount,
                    modelConfiguration: context.configuration,
                    tokenizer: context.tokenizer,
                    iterator: AgentForeignRoleBoundaryTokenIterator(ContextInspectionTokenIterator(guardedIterator, pass: inspection, progress: tokenProgress,
                        promptProgress: promptProgress, decodeToken: { tokenizer.decode(tokenIds: [$0]) },
                        liveTextDecoder: LiveTokenText.decoder(for: tokenizer),
                        renderedSuffix: context.tokenizer.decode(tokenIds: Array(promptTokens.suffix(64)))), tokenizer: context.tokenizer, markers: boundaryMarkers,
                        state: boundaryState, capture: stoppedPassCapture, stopToken: boundaryStopToken,
                        renderedSuffix: renderedSuffix,
                        terminalTokenIDs: AgentForeignRoleBoundaryPolicy.terminalTokenIDs(configuration: context.configuration, tokenizer: context.tokenizer)),
                    tools: managedTextChat == nil ? tools : nil,
                    onCompleteToolCall: { [capture = AgentPassScope.current] call in
                        let identified = ToolCall(function: call.function, id: call.id ?? "call_" + UUID().uuidString)
                        capture?.recordPositioned(identified, end: capture?.producerByteEnd ?? 0)
                        return identified
                    }
                )
                }
#else
                (generation, generationTask) = MLXLMCommon.generateTask(
                    promptTokenCount: promptTokenCount,
                    modelConfiguration: context.configuration,
                    tokenizer: context.tokenizer,
                    iterator: AgentForeignRoleBoundaryTokenIterator(ContextInspectionTokenIterator(guardedIterator, pass: inspection, progress: tokenProgress,
                        promptProgress: promptProgress, decodeToken: { tokenizer.decode(tokenIds: [$0]) },
                        liveTextDecoder: LiveTokenText.decoder(for: tokenizer),
                        renderedSuffix: context.tokenizer.decode(tokenIds: Array(promptTokens.suffix(64)))), tokenizer: context.tokenizer, markers: boundaryMarkers,
                        state: boundaryState, capture: stoppedPassCapture, stopToken: boundaryStopToken,
                        renderedSuffix: renderedSuffix,
                        terminalTokenIDs: AgentForeignRoleBoundaryPolicy.terminalTokenIDs(configuration: context.configuration, tokenizer: context.tokenizer)),
                    tools: managedTextChat == nil ? tools : nil,
                    onCompleteToolCall: { [capture = AgentPassScope.current] call in
                        let identified = ToolCall(function: call.function, id: call.id ?? "call_" + UUID().uuidString)
                        capture?.recordPositioned(identified, end: capture?.producerByteEnd ?? 0)
                        return identified
                    }
                )
#endif
                }
                return MLXFullHistoryPassConstruction(box: live, stream: generation, task: generationTask,
                    chunkedPrefillSeconds: chunkedPrefillSeconds, checkpoint: checkpointPass,
                    checkpointTokens: checkpointTokens, startsInsideReasoning: startsInsideReasoning,
                    memoryRecovery: memoryRecovery)
            }
        } catch {
            // Reuse trims the live cache before prefill. Never retain that
            // partially mutated continuation after a failed construction.
            promptProgress.finish()
            if let bits = recoveryHolder.value?.effectiveBits { agentEffectiveKVBits = bits }
            let retained = AgentPassScope.current?.wasRequested == true && error is CancellationError
                ? qwenContinuation?.retainSoftInterruptedPrefix() : nil
            if retained != true {
                // Whatever is started next reads everything: because this attempt lost
                // the cache it was continuing, for the reason this attempt's own plan
                // set a held cache aside, or for the reason there was none to begin with.
                if self.container === container {
                    if reuse || cachedContinuation != nil {
                        let reason = reuse ? nil : plan.invalidationReason
                        recordContinuationLoss(.init(reason: reason ?? MLXContinuationLoss.failedPass(error),
                            chatID: conversationID, fingerprint: fingerprint), scope: lossScope)
                    } else if let pendingLoss {
                        recordContinuationLoss(pendingLoss, scope: lossScope)
                    }
                }
                qwenContinuation = nil
            }
            if AgentPassScope.current?.wasRequested == true {
                AgentPassScope.current?.recordCacheRetention(retained == true ? "native_validated_prefix" : "discarded",
                    tokens: qwenContinuation?.promptTokens.count)
            }
            settlePromptCost(publish: false)
            throw error
        }
        let box = generationResult.box
        let stream = generationResult.stream
        let generationTask = generationResult.task
        let chunkedPrefillSeconds = generationResult.chunkedPrefillSeconds
        let checkpointPass = generationResult.checkpoint
        let checkpointTokens = generationResult.checkpointTokens
        let startsInsideReasoning = generationResult.startsInsideReasoning
        let memoryRecovery = generationResult.memoryRecovery
        if let bits = memoryRecovery?.effectiveBits { agentEffectiveKVBits = bits }
        inspectionChunkedPrefillSeconds = chunkedPrefillSeconds
#if DEBUG
        _generationStreamStartCountForTesting += 1
#endif
        let generationOwner = MLXFullHistoryGenerationOwner(
            task: generationTask,
            promptCostPassID: costPassID,
            chunkedPrefillSeconds: chunkedPrefillSeconds,
            startsInsideReasoning: startsInsideReasoning, memoryRecovery: memoryRecovery
        )
        activeMLXFullHistoryGeneration = generationOwner
#if DEBUG
        activeRealManagedSpan = producerSpan
#endif
        if visualUnavailable != nil || managedTextChat != nil {
            // The cache of this pass cannot be continued; the next pass says so.
            if visualUnavailable != nil, self.container === container {
                recordContinuationLoss(.init(reason: MLXContinuationLoss.unsupportedVisualPass, chatID: conversationID,
                                             fingerprint: fingerprint), scope: lossScope)
            }
            qwenContinuation = nil
        } else {
            // An auxiliary pass does not claim the caller's chat identity.
            if !lossScope { box.agentChatID = conversationID }
            qwenContinuation = box
        }
        lastQwenPassMetrics = QwenPassMetrics(
            sessionID: box.sessionID,
            logicalPromptTokens: promptTokens.count,
            newlyEvaluatedTokens: plan.newlyEvaluatedTokens,
            reusedPrefixTokens: plan.reusedPrefixTokens,
            invalidationReason: plan.invalidationReason,
            generatedTokens: 0,
            prefillSeconds: nil,
            decodeSeconds: nil,
            toolCallCount: 0
        )
        measurePromptCost(costPassID) {
            ModelPassPromptCost(passID: costPassID, generation: $0, backend: .mlx,
                promptTokens: promptTokens.count, cachedTokens: plan.reusedPrefixTokens,
                evaluatedTokens: plan.newlyEvaluatedTokens,
                prefixReuseSupported: visualUnavailable == nil && managedTextChat == nil,
                checkpoint: checkpointPass?.decision, checkpointTokens: checkpointTokens,
                stablePrefixTokens: stablePrefixTokens > 0 ? stablePrefixTokens : nil,
                checkpointRequestedBytes: checkpointPass?.requestedBytes,
                checkpointAdmissionBytes: checkpointPass?.admissionBytes)
        }
        beginGenerationMetrics()
        phase = .generating
        return checkingDiskBackedParameters(Self.throwingStream(
            from: stream,
            generationOwner: generationOwner
        ))
    }

    /// Raw tokens bypass the runtime's partial tool parser. The composite task
    /// joins its producer, so Stop/unload retain the common ownership boundary.
    nonisolated private static func rawTextGeneration(promptTokenCount: Int,
        configuration: ModelConfiguration, tokenizer: any Tokenizer,
        iterator: consuming MLXMemoryGuardedTokenIterator, renderedSuffix: String,
        inspection: ContextInspectionPass?, progress: GenerationTokenProgress,
        promptProgress: PromptProcessingProgress, boundaryMarkers: [String]? = nil,
        boundaryState: AgentForeignRoleBoundaryState? = nil, stoppedPassCapture: AgentStoppedPassCapture? = nil,
        boundaryStopToken: Int? = nil) -> (AsyncStream<Generation>, Task<Void, Never>) {
        let harmony = HarmonyToolProtocol.supports(tokenizer: tokenizer)
        let configuration = harmony ? HarmonyToolProtocol.generationConfiguration(configuration) : configuration
        let stopGate = harmony ? HarmonyToolProtocol.StopGate(tokenizer: tokenizer, renderedSuffix: renderedSuffix) : nil
        let stopTokenFilter: (@Sendable (Int) -> Bool)? = stopGate.map { gate in { @Sendable token in gate.allowsStop(token) } }
        let (raw, producer) = MLXLMCommon.generateTokenTask(promptTokenCount: promptTokenCount,
            modelConfiguration: configuration, tokenizer: tokenizer,
            iterator: AgentForeignRoleBoundaryTokenIterator(
                ContextInspectionTokenIterator(iterator, pass: inspection, progress: progress,
                    promptProgress: promptProgress, decodeToken: { tokenizer.decode(tokenIds: [$0]) },
                    liveTextDecoder: LiveTokenText.decoder(for: tokenizer),
                    renderedSuffix: renderedSuffix), tokenizer: tokenizer, markers: boundaryMarkers,
                state: boundaryState, capture: stoppedPassCapture, stopToken: boundaryStopToken,
                renderedSuffix: renderedSuffix,
                terminalTokenIDs: AgentForeignRoleBoundaryPolicy.terminalTokenIDs(configuration: configuration, tokenizer: tokenizer),
                defersTerminalDecision: stopTokenFilter != nil),
            includeStopToken: harmony, stopTokenFilter: stopTokenFilter)
        let (stream, continuation) = AsyncStream<Generation>.makeStream()
        let task = Task {
            defer { promptProgress.finish() }
            await withTaskCancellationHandler {
                var detokenizer = NaiveStreamingDetokenizer(tokenizer: tokenizer)
                var harmonyReader = harmony ? HarmonyToolProtocol.Stream(renderedSuffix: renderedSuffix) : nil
                var awaitingFirstToken = true
                let suffix = renderedSuffix.trimmingCharacters(in: .whitespacesAndNewlines)
                if ["<think>", "<ifm|think>", "<ifm|think_fast>", "<ifm|think_faster>"].contains(where: { suffix.hasSuffix($0) }) {
                    continuation.yield(.chunk("<think>"))
                } else if suffix.hasSuffix("<|channel>thought") { continuation.yield(.chunk("<|channel>thought")) }
                for await event in raw {
                    if Task.isCancelled { break }
                    switch event {
                    case .token(let token):
                        if awaitingFirstToken {
                            awaitingFirstToken = false
                            promptProgress.finish()
                            if let inspection { inspection.recorder.firstOutput(inspection.id) }
                        }
                        detokenizer.append(token: token)
                        if let text = detokenizer.next() {
                            if harmonyReader != nil {
                                for output in harmonyReader!.consume(text) { continuation.yield(output) }
                            } else { continuation.yield(.chunk(text)) }
                        }
                    case .info(let info):
                        if let tail = detokenizer.finish() {
                            if harmonyReader != nil { for output in harmonyReader!.consume(tail) { continuation.yield(output) } }
                            else { continuation.yield(.chunk(tail)) }
                        }
                        if harmonyReader != nil { for output in harmonyReader!.finish() { continuation.yield(output) } }
                        continuation.yield(.info(info))
                    }
                }
                if Task.isCancelled { producer.cancel() }
                await producer.value
                continuation.finish()
            } onCancel: { producer.cancel() }
        }
        continuation.onTermination = { _ in task.cancel() }
        return (stream, task)
    }

    nonisolated private static func previousTurnRerender(previousPrompt: [Int],
        turn: QwenContinuationBox.GeneratedTurn, prompt: [Int], container: ModelContainer) async -> PreviousTurnRerender {
        let generated = turn.tokens
        let counted = PreviousTurnRerenderPolicy.reproduced(previousPrompt: previousPrompt, generated: generated, prompt: prompt)
        if let settled = counted.settled {
            return .init(generatedTokens: generated.count, reproducedTokens: counted.tokens, firstDifference: settled)
        }
        let rendered = Array(prompt.dropFirst(previousPrompt.count).prefix(generated.count + 64))
        let forcedClose = turn.reasoning?.injectedRange
        let difference = await container.perform { context in
            PreviousTurnRerenderPolicy.classify(generated: generated, rendered: rendered, reproduced: counted.tokens,
                forcedClose: forcedClose) { context.tokenizer.decode(tokenIds: $0) }
        }
        return .init(generatedTokens: generated.count, reproducedTokens: counted.tokens, firstDifference: difference)
    }

    nonisolated private static func intTokens(from tokens: MLXArray) -> [Int] {
        tokens.asType(.int32).flattened().asArray(Int32.self).map { Int($0) }
    }

    nonisolated private static func tokenTensor(
        _ ids: [Int],
        shape: [Int]
    ) -> MLXArray {
        MLXArray(ids.map { Int32($0) }).reshaped(shape)
    }

    nonisolated private static func throwingStream(
        from stream: AsyncStream<Generation>,
        generationOwner: MLXFullHistoryGenerationOwner
    ) -> AsyncThrowingStream<Generation, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                for await item in stream {
                    if Task.isCancelled { break }
                    if generationOwner.memoryRecovery?.failure != nil { break }
                    if case .info(let info) = item { generationOwner.recordCompletion(info) }
                    if case .toolCall(let call) = item {
                        let identified = ToolCall(function: call.function, id: call.id ?? "call_" + UUID().uuidString)
                        AgentPassScope.current?.record([identified])
                        continuation.yield(.toolCall(identified))
                    } else { continuation.yield(item) }
                }
                if Task.isCancelled { generationOwner.task.cancel() }
                await generationOwner.task.value
                if let error = generationOwner.memoryRecovery?.failure { continuation.finish(throwing: error) }
                else { continuation.finish() }
            }
            generationOwner.installRelay(task)
            continuation.onTermination = { termination in
                task.cancel()
                if case .cancelled = termination {
                    generationOwner.cancel()
                }
            }
        }
    }

    private func drainActiveGenerationSession() async {
        guard let session = activeGenerationSession else { return }
        await session.synchronize()
        let tensorBytes = await session.residentCacheBytes()
        for identity in chatSessions.keys where chatSessions[identity] === session {
            residentChatSessions[identity]?.tensorBytes = tensorBytes
        }
        if activeGenerationSession === session {
            activeGenerationSession = nil
        }
        if agentSession === session {
            agentSession = nil
        }
        trimResidentChatSessions()
    }
}
