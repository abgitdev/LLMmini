import Foundation
import MLXLMCommon

#if DEBUG
/// Passive fixed-memory evidence only. No callbacks, sleeps, stream replacement
/// or token transformation. Release builds have no trace type or hook.
final class RealManagedTextProducerTrace: @unchecked Sendable {
    enum Failure: Error { case invalidBinding, tracePoisoned, boundExceeded }
    struct Binding: Codable, Equatable, Sendable {
        let lane: String
        let modelIdentifier: String
        let packageFingerprint: String
        let chatID: UUID
        let chatScope: UUID
        let runID: UUID
    }
    struct Stream: Codable, Sendable {
        let id: UUID
        let ordinal: Int
        let binding: Binding
        let beganAt: Double
        var nativeSamples: [Double] = []
        var joinedAt: Double?
    }
    struct Snapshot: Codable, Sendable {
        let streams: [Stream]
        let failure: String?
    }
    private let lock = NSLock()
    private var streams: [Stream] = []
    private var failure: String?

    func begin(_ binding: Binding) throws -> UUID {
        lock.lock(); defer { lock.unlock() }
        guard failure == nil else { throw Failure.tracePoisoned }
        guard ["primary", "secondary"].contains(binding.lane),
              binding.modelIdentifier.hasPrefix("/"), binding.modelIdentifier.utf8.count <= 4096,
              binding.packageFingerprint.range(of: "^[0-9a-f]{64}$", options: .regularExpression) != nil,
              !streams.contains(where: { $0.binding.lane == binding.lane && $0.joinedAt == nil })
        else { failure = "invalid-or-busy-binding"; throw Failure.invalidBinding }
        guard streams.count < 4, streams.filter({ $0.binding.lane == binding.lane }).count < 2 else {
            failure = "stream-bound"; throw Failure.boundExceeded
        }
        let id = UUID()
        streams.append(.init(id: id, ordinal: streams.count + 1, binding: binding,
            beganAt: ProcessInfo.processInfo.systemUptime))
        return id
    }

    /// Called only after the real iterator.next() or successful native decode.
    /// The timestamp is captured at that producer boundary, never by a consumer.
    func sampled(_ id: UUID) {
        let now = ProcessInfo.processInfo.systemUptime
        lock.lock(); defer { lock.unlock() }
        guard failure == nil else { return }
        guard let index = streams.firstIndex(where: { $0.id == id }), streams[index].joinedAt == nil else {
            failure = "sample-without-live-native-owner"; return
        }
        guard streams[index].nativeSamples.count < 1025 else { failure = "sample-bound"; return }
        streams[index].nativeSamples.append(now)
    }

    /// Called after the actual native task join returns. It does not release it.
    func joined(_ id: UUID) {
        let now = ProcessInfo.processInfo.systemUptime
        lock.lock(); defer { lock.unlock() }
        guard failure == nil else { return }
        guard let index = streams.firstIndex(where: { $0.id == id }), streams[index].joinedAt == nil else {
            failure = "duplicate-or-foreign-native-join"; return
        }
        streams[index].joinedAt = now
    }

    func poison(_ reason: String) {
        lock.lock(); defer { lock.unlock() }
        if failure == nil { failure = String(reason.prefix(256)) }
    }

    func snapshot() -> Snapshot {
        lock.lock(); defer { lock.unlock() }
        return .init(streams: streams, failure: failure)
    }
}

struct RealManagedTextProducerSpan: Sendable {
    let trace: RealManagedTextProducerTrace
    let streamID: UUID
    func sampled() { trace.sampled(streamID) }
    func joined() { trace.joined(streamID) }
}

/// Exact public pinned protocol forwarding. Each successful next() is the real
/// TokenIterator evaluation; returned tokens and all counters remain unchanged.
struct ObservedManagedTextTokenIterator<Base: TokenIteratorProtocol>: TokenIteratorProtocol {
    private var base: Base
    private let trace: RealManagedTextProducerTrace
    private let streamID: UUID
    init(_ base: consuming Base, trace: RealManagedTextProducerTrace, streamID: UUID) {
        self.base = base; self.trace = trace; self.streamID = streamID
    }
    var maxTokens: Int? { base.maxTokens }
    var tokenCount: Int { base.tokenCount }
    var generationAborted: Bool { base.generationAborted }
    var promptPrefillTime: TimeInterval { base.promptPrefillTime }
    var generationObserver: (@Sendable (GenerationObservation) -> Void)? { base.generationObserver }
    var observationPromptSuffixTokens: [Int] { base.observationPromptSuffixTokens }
    var observationCachedTokenCount: Int? { base.observationCachedTokenCount }
    var latestTokenDecodeSeconds: TimeInterval? { base.latestTokenDecodeSeconds }
    var speculativeDecodingTelemetry: SpeculativeDecodingTelemetry? { base.speculativeDecodingTelemetry }
    mutating func discardGeneratedToken() { base.discardGeneratedToken() }
    mutating func finishGeneration() { base.finishGeneration() }
    mutating func next() -> Int? {
        let token = base.next()
        if token != nil { trace.sampled(streamID) }
        return token
    }
    mutating func nextAsync() async -> Int? {
        let token = await base.nextAsync()
        if token != nil { trace.sampled(streamID) }
        return token
    }
}
#endif
