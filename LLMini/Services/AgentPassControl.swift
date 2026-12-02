import Foundation
import Observation
import MLXLMCommon

/// Shared only by the exact pass that owns it. A soft interruption never
/// cancels the supervising task, changes permissions, or admits another run.
final class AgentPassCapture: @unchecked Sendable {
    private let lock = NSLock()
    private var requested = false
    private var completeCalls: [ToolCall] = []
    private var positionedCalls: [(call: ToolCall, end: Int)] = []
    private var producerObserved = false
    private var generatedUnit = false
    var hasGeneratedUnits: Bool { lock.withLock { generatedUnit } }
    func recordGeneratedUnit() { lock.withLock { generatedUnit = true } }
    private var reasoningPrefix = false
    var startsInsideReasoning: Bool { lock.withLock { reasoningPrefix } }
    func setReasoningPrefix(_ value: Bool) { lock.withLock { reasoningPrefix = value } }
    private var repetitionOwnsStop = false
    var repetitionCountsAsStop: Bool { lock.withLock { repetitionOwnsStop } }
    private var producerEnd = 0
    var producerByteEnd: Int { lock.withLock { producerEnd } }
    func recordProducerEnd(_ end: Int) { lock.withLock { producerEnd = end } }
    private var repetitionStorage: (receipt: AgentRepetitionReceipt, retained: String, parsePrefix: String, completePrefix: Bool)?
    private var fallback: AgentRepetitionStream?
    var repetition: (receipt: AgentRepetitionReceipt, retained: String, parsePrefix: String, completePrefix: Bool)? {
        lock.withLock { repetitionStorage }
    }
    func markProducerObservation() { lock.withLock { producerObserved = true } }
    func recordRepetition(_ receipt: AgentRepetitionReceipt, retained: String, parsePrefix: String, completePrefix: Bool) {
        lock.withLock {
            guard repetitionStorage == nil else { return }
            repetitionOwnsStop = !requested
            repetitionStorage = (receipt, retained, parsePrefix, completePrefix); requested = true
        }
    }
    func recordPositioned(_ call: ToolCall, end: Int) {
        lock.withLock { if !requested { positionedCalls.append((call, end)) } }
    }
    var callsBeforeRepetition: [ToolCall] {
        lock.withLock {
            guard let repetitionStorage else { return [] }
            return positionedCalls.filter { $0.end <= repetitionStorage.receipt.cutByte }.map(\.call)
        }
    }
    func observeFallback(_ text: String) -> Bool {
        guard !lock.withLock({ producerObserved }) else { return false }
        if fallback == nil { fallback = AgentRepetitionStream(capture: self) }
        return fallback!.consumeText(text)
    }

    let passID: UUID
    let passIndex: Int
    private var cacheReceipt = "unmeasured"
    init(passID: UUID = UUID(), passIndex: Int = 0) {
        self.passID = passID; self.passIndex = passIndex
    }
    func recordCacheRetention(_ outcome: String, tokens: Int?) {
        let supported = ["native_validated_prefix", "discarded", "discarded_or_unsupported", "gguf_evaluated_prefix",
                         "external_evaluated_prefix", "external_checkpoint", "discarded_or_unmeasured"]
        let kind = supported.contains(outcome) ? outcome : "unmeasured"
        lock.withLock { cacheReceipt = kind + " retainedPrefixTokens=" + (tokens.map(String.init) ?? "unmeasured") }
    }
    var cacheRetention: String { lock.withLock { cacheReceipt } }
    var wasRequested: Bool { lock.withLock { requested } }
    func request() { lock.withLock { requested = true } }

    /// Whether this pass plans or acts; both keep the chosen limit. Nil outside
    /// the split (Chat, a Council role, Computer, any run without the plan tool).
    /// Set by the driver before the engine is asked for the pass.
    private var budgetKind: AgentReasoningBudgetKind?
    var reasoningBudgetKind: AgentReasoningBudgetKind? {
        get { lock.withLock { budgetKind } }
        set { lock.withLock { budgetKind = newValue } }
    }

    /// Read when decoding starts, after any prompt rebase or owner instruction.
    var phaseForGeneration: (@Sendable (AgentReasoningBudgetKind?, Bool) -> AgentHarnessPhase)? {
        get { lock.withLock { phaseSource } }
        set { lock.withLock { phaseSource = newValue } }
    }
    private var phaseSource: (@Sendable (AgentReasoningBudgetKind?, Bool) -> AgentHarnessPhase)?

    var reasoningPhase: AgentHarnessPhase? {
        phaseForGeneration?(reasoningBudgetKind, passIndex == 0)
    }

    /// Installed by the driver when its run can refuse a streamed `write_file`.
    private var writeGuard: AgentStreamedWriteGuard?
    private var writeRefusal: AgentWriteRefusal?
    var streamedWriteGuard: AgentStreamedWriteGuard? {
        get { lock.withLock { writeGuard } }
        set { lock.withLock { writeGuard = newValue } }
    }
    var streamedWriteRefusal: AgentWriteRefusal? { lock.withLock { writeRefusal } }
    /// The producer stopped this pass at a `write_file` the app refuses. Like
    /// an interruption it ends the pass softly, so the cache keeps its prefix;
    /// it yields to an interruption or repetition cut that came first.
    func recordStreamedWriteRefusal(_ refusal: AgentWriteRefusal) -> Bool {
        lock.withLock {
            guard !requested, writeRefusal == nil else { return false }
            writeRefusal = refusal
            requested = true
            return true
        }
    }
    func record(_ calls: [ToolCall]) {
        lock.withLock {
            for call in calls where call.id == nil || !completeCalls.contains(where: { $0.id == call.id }) { completeCalls.append(call) }
        }
    }
    var calls: [ToolCall] { lock.withLock { completeCalls } }
}

enum AgentPassScope {
    @TaskLocal static var current: AgentPassCapture?
    @TaskLocal static var repetitionRetry = false
    /// The plan/step kind of the pass this task is generating. An auxiliary
    /// pass nested in it (the memory review before compaction) has none.
    static var reasoningBudgetKind: AgentReasoningBudgetKind? {
        AgentMemoryReviewScope.preservesCheckpoint ? nil : current?.reasoningBudgetKind
    }

    static var reasoningPhase: AgentHarnessPhase? { current?.reasoningPhase }
}

@MainActor @Observable
final class AgentPassControl {
    let passID: UUID
    let capture: AgentPassCapture
    private(set) var isOpen = true
    private(set) var interruptionRequested = false
    @ObservationIgnored private var cancel: (() -> Void)?
    @ObservationIgnored var onRequest: (() -> Void)?
    @ObservationIgnored var onJoin: (() -> Void)?
    init(passID: UUID, passIndex: Int = 0) {
        self.passID = passID; capture = AgentPassCapture(passID: passID, passIndex: passIndex)
    }
    func bind(_ cancel: @escaping () -> Void) { self.cancel = cancel }
    @discardableResult func interrupt() -> Bool {
        guard isOpen, !interruptionRequested, !capture.wasRequested, let cancel else { return false }
        interruptionRequested = true; capture.request(); onRequest?(); cancel(); return true
    }
    func finish() {
        guard isOpen else { return }
        isOpen = false; cancel = nil
        if interruptionRequested { onJoin?() }
        onRequest = nil; onJoin = nil
    }
}

/// Interrupted output is a prefix, never an invitation to repair JSON or
/// manufacture a closing sentinel. Ordinary full-response parsers stay strict.
enum AgentCompletedCallPrefix {
    static func calls(in raw: String, tools: [ToolSpec], nativeGemma: Bool = false) -> [ToolCall] {
        // An Inkling call counts only once its block has closed.
        if InklingToolProtocol.hasRouting(raw) { return identified(InklingToolProtocol.decoded(raw).calls) }
        if nativeGemma {
            let calls = ToolCallScanner.scan(raw).filter { $0.complete && $0.executable }.flatMap { span in
                (try? GemmaToolProtocol.parseGeneratedOutput(String(raw[span.range]))) ?? []
            }
            return identified(calls)
        }
        var result: [ToolCall] = []
        for span in ToolCallScanner.scan(raw, toolNames: ToolCallMarkupPresentationPolicy.names(in: tools)) where span.complete && span.executable {
            let envelope = String(raw[span.range])
            if envelope.hasPrefix(DefaultToolProtocol.opening) {
                let body = String(envelope.dropFirst(DefaultToolProtocol.opening.count).dropLast(DefaultToolProtocol.closing.count))
                if (try? JSONDecoder().decode(JSONValue.self, from: Data(body.utf8))) != nil {
                    result += DefaultToolProtocol.functions(in: body).map { ToolCall(function: $0) }
                }
            } else if envelope.hasPrefix("<llmini_tool_call>") || envelope.hasPrefix("<atem:function_calls>") {
                result += GGUFToolProtocol.calls(in: envelope)
            } else {
                result += FunctionXMLToolCallPolicy.extract(from: envelope).calls
            }
        }
        return identified(result)
    }

    private static func identified(_ calls: [ToolCall]) -> [ToolCall] {
        calls.map { ToolCall(function: $0.function, id: $0.id ?? "interrupted_" + UUID().uuidString) }
    }

}
