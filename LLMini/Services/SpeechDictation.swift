import AVFoundation
import AppKit
import Carbon.HIToolbox
import Foundation
import os
import Observation
import Speech

/// Voice input for the composer's microphone button. Audio capture and on-device recognition share one explicit session lifetime.
@MainActor
@Observable
final class SpeechDictation {
    enum State: Equatable {
        case idle
        /// Permission prompts, or the system downloading the dictation model.
        case preparing(String)
        case listening
        case processing
    }

    enum Failure: LocalizedError {
        case microphoneDenied
        case speechRecognitionDenied
        case unsupportedLanguage(String)
        case noMicrophone
        case audioProcessing

        var errorDescription: String? {
            switch self {
            case .microphoneDenied:
                String(localized: "Microphone access is off for LLMmini. Turn it on in System Settings → Privacy & Security → Microphone.")
            case .speechRecognitionDenied:
                String(localized: "Speech Recognition is off for LLMmini. Turn it on in System Settings → Privacy & Security → Speech Recognition.")
            case .unsupportedLanguage(let language):
                String(localized: "On-device dictation in \(language) is not available on this Mac. Choose another language from the microphone button's menu.")
            case .noMicrophone:
                String(localized: "No microphone is available.")
            case .audioProcessing:
                String(localized: "Dictation stopped because audio could not be processed. Try again.")
            }
        }
    }

    private(set) var state: State = .idle
    /// Called on the main actor with the whole recognized text of this session.
    @ObservationIgnored var onTranscript: ((String) -> Void)?
    @ObservationIgnored var onFailure: ((Error) -> Void)?

    @ObservationIgnored private var engine: AVAudioEngine?
    @ObservationIgnored private var session: (any DictationBackend)?
    /// The newest session. Its final words arrive after Stop, so it keeps
    /// delivering text until the next session starts.
    @ObservationIgnored private weak var latestSession: (any DictationBackend)?
    @ObservationIgnored private var startTask: Task<Void, Never>?
    @ObservationIgnored private var generation = UUID()

    var isActive: Bool { state != .idle }

    @ObservationIgnored private var cleanupTask: Task<Void, Never>?
    @ObservationIgnored private var endingSession: (any DictationBackend)?
    @ObservationIgnored private let backendFactory: (@MainActor (Locale) async throws -> any DictationBackend)?

    @ObservationIgnored private let permissions: any MacOSPermissionProviding

    init(permissions: any MacOSPermissionProviding = SystemComputerPermissionClient.shared,
         backendFactory: (@MainActor (Locale) async throws -> any DictationBackend)? = nil) {
        self.permissions = permissions
        self.backendFactory = backendFactory
    }

    func start(locale: Locale) {
        guard state == .idle else { return }
        state = .preparing(String(localized: "Preparing dictation…"))
        let token = UUID(); generation = token
        startTask = Task { [weak self] in
            guard let self else { return }
            defer { if self.generation == token { self.startTask = nil } }
            do { try await self.begin(locale: locale, token: token) }
            catch is CancellationError { }
            catch {
                guard self.generation == token, self.state != .processing else { return }
                self.stopAudio(); self.session = nil; self.latestSession = nil; self.state = .idle
                self.onFailure?(error)
            }
        }
    }

    /// Stop retains the final transcript and joins startup, backend input and
    /// terminal callbacks before permitting another listening session.
    func stop() {
        guard state != .idle, state != .processing else { return }
        let token = generation, starting = startTask, finishing = session
        starting?.cancel(); startTask = nil
        stopAudio(); session = nil; endingSession = finishing
        guard starting != nil || finishing != nil else { state = .idle; return }
        state = .processing
        cleanupTask = Task { [weak self] in
            await finishing?.finish()
            await starting?.value
            guard let self, self.generation == token else { return }
            self.endingSession = nil; self.latestSession = nil; self.cleanupTask = nil; self.state = .idle
        }
    }

    func cancel() {
        onTranscript = nil; onFailure = nil
        let token = UUID(); generation = token; latestSession = nil
        let starting = startTask, backend = session ?? endingSession, previous = cleanupTask
        starting?.cancel(); startTask = nil; session = nil; endingSession = nil; stopAudio()
        guard starting != nil || backend != nil || previous != nil else { state = .idle; return }
        state = .processing
        cleanupTask = Task { [weak self] in
            await backend?.cancel()
            await starting?.value
            await previous?.value
            guard let self, self.generation == token else { return }
            self.cleanupTask = nil; self.state = .idle
        }
    }

    func cancelAndWait() async { cancel(); await cleanupTask?.value }

    private func begin(locale: Locale, token: UUID) async throws {
        let backend: any DictationBackend
        if let backendFactory { backend = try await backendFactory(locale) }
        else {
            guard await permissions.request(.microphone) else { throw Failure.microphoneDenied }
            try Task.checkCancellation()
            if #available(macOS 26, *) {
                backend = try await AnalyzerDictationBackend.make(locale: locale, progress: { [weak self] message in
                    guard let self, self.generation == token, self.state != .processing else { return }
                    self.state = .preparing(message)
                })
            } else {
                guard await permissions.request(.speechRecognition) else { throw Failure.speechRecognitionDenied }
                try Task.checkCancellation()
                backend = try RecognizerDictationBackend.make(locale: locale)
            }
        }
        do {
            try Task.checkCancellation()
            backend.onText = { [weak self, weak backend] text in
                guard let self, let backend, self.generation == token, self.latestSession === backend else { return }
                self.onTranscript?(text)
            }
            backend.onFailure = { [weak self, weak backend] error in
                guard let self, let backend, self.generation == token, self.latestSession === backend else { return }
                self.stop(); self.onFailure?(error)
            }
            backend.onFinished = { [weak self, weak backend] in
                guard let self, let backend, self.generation == token, self.latestSession === backend else { return }
                self.stop()
            }
            session = backend; latestSession = backend
            if backendFactory == nil {
                let engine = AVAudioEngine()
                let input = engine.inputNode, format = input.outputFormat(forBus: 0)
                guard format.sampleRate > 0, format.channelCount > 0 else { throw Failure.noMicrophone }
                let sink = backend.audioSink(inputFormat: format)
                input.installTap(onBus: 0, bufferSize: 4_096, format: format) { buffer, _ in sink(buffer) }
                self.engine = engine
                engine.prepare(); try engine.start()
            }
            try Task.checkCancellation()
            state = .listening
        } catch {
            if session === backend { stopAudio(); session = nil; latestSession = nil }
            await backend.cancel()
            throw error
        }
    }

    private func stopAudio() {
        guard let engine else { return }
        engine.inputNode.removeTap(onBus: 0); engine.stop(); self.engine = nil
    }
}

/// Which language the microphone button listens for.
enum DictationLanguagePolicy {
    /// Stored identifier; empty means "the current keyboard layout's language".
    static let storageKey = "dictationLanguageIdentifier"

    static func locale(stored: String) -> Locale {
        if !stored.isEmpty { return Locale(identifier: stored) }
        if let keyboard = keyboardLanguage() { return Locale(identifier: keyboard) }
        return Locale(identifier: Locale.preferredLanguages.first ?? "en-US")
    }

    /// The Mac's preferred languages plus the keyboard layout's, without duplicates.
    static func choices() -> [String] {
        var seen = Set<String>()
        return ([keyboardLanguage()].compactMap { $0 } + Locale.preferredLanguages).filter { identifier in
            let language = Locale(identifier: identifier).language.languageCode?.identifier ?? identifier
            return seen.insert(language).inserted
        }
    }

    static func displayName(_ identifier: String) -> String {
        Locale.current.localizedString(forIdentifier: identifier) ?? identifier
    }

    static func keyboardLanguage() -> String? {
        guard let source = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue(),
              let pointer = TISGetInputSourceProperty(source, kTISPropertyInputSourceLanguages)
        else { return nil }
        let languages = Unmanaged<CFArray>.fromOpaque(pointer).takeUnretainedValue() as? [String]
        return languages?.first
    }
}

@MainActor
protocol DictationBackend: AnyObject {
    var onText: ((String) -> Void)? { get set }
    var onFailure: ((Error) -> Void)? { get set }
    var onFinished: (() -> Void)? { get set }
    /// A thread-safe consumer for microphone buffers in the input format.
    func audioSink(inputFormat: AVAudioFormat) -> @Sendable (AVAudioPCMBuffer) -> Void
    func finish() async
    func cancel() async
}

/// One copied PCM packet; the tap never lends reusable storage to a consumer.
struct DictationAudioPacket: @unchecked Sendable {
    let buffer: AVAudioPCMBuffer
    let bytes: Int
}

/// A single consumer and a bounded copied queue. No callback or I/O occurs
/// under the lock. Failure clears retained audio and is delivered explicitly.
final class DictationAudioQueue: @unchecked Sendable {
    static let maximumPacketBytes = 1_048_576
    static let maximumQueuedBytes = 4 * maximumPacketBytes
    static let maximumBuffers = 16
    struct Accounting: Equatable { var acceptedFrames: UInt64 = 0; var deliveredFrames: UInt64 = 0; var lostFrames: UInt64 = 0; var acceptedBytes = 0; var deliveredBytes = 0; var discardedBytes = 0; var queuedBytes = 0; var queuedBuffers = 0 }
    private let lock = NSLock()
    private var packets: [DictationAudioPacket] = []
    private var waiter: CheckedContinuation<DictationAudioPacket?, Error>?
    private var closed = false
    private var failure: Error?
    private var counters = Accounting()
    var accounting: Accounting { lock.withLock { counters } }

    static func byteCount(_ buffer: AVAudioPCMBuffer) throws -> Int {
        let format = buffer.format, description = format.streamDescription.pointee
        guard format.sampleRate.isFinite, format.sampleRate > 0, format.channelCount > 0,
              buffer.frameLength > 0, buffer.frameLength <= buffer.frameCapacity,
              description.mFormatID == kAudioFormatLinearPCM, description.mBytesPerFrame > 0 else { throw SpeechDictation.Failure.audioProcessing }
        let list = UnsafeMutableAudioBufferListPointer(buffer.mutableAudioBufferList)
        let expectedBuffers = format.isInterleaved ? 1 : Int(format.channelCount)
        let (perBuffer, overflow) = Int(buffer.frameLength).multipliedReportingOverflow(by: Int(description.mBytesPerFrame))
        let (total, totalOverflow) = perBuffer.multipliedReportingOverflow(by: expectedBuffers)
        guard !overflow, !totalOverflow, total <= maximumPacketBytes, list.count == expectedBuffers,
              list.allSatisfy({ $0.mData != nil && Int($0.mDataByteSize) >= perBuffer
                  && $0.mNumberChannels == (format.isInterleaved ? format.channelCount : 1) }) else { throw SpeechDictation.Failure.audioProcessing }
        return total
    }

    func append(_ buffer: AVAudioPCMBuffer, expectedFormat: AVAudioFormat) {
        var resume: CheckedContinuation<DictationAudioPacket?, Error>?
        var result: Result<DictationAudioPacket?, Error>?
        lock.withLock {
            guard !closed else { return }
            do {
                guard buffer.format == expectedFormat else { throw SpeechDictation.Failure.audioProcessing }
                let bytes = try Self.byteCount(buffer)
                guard packets.count < Self.maximumBuffers, bytes <= Self.maximumQueuedBytes - counters.queuedBytes,
                      let copy = AVAudioPCMBuffer(pcmFormat: buffer.format, frameCapacity: buffer.frameLength) else { throw SpeechDictation.Failure.audioProcessing }
                copy.frameLength = buffer.frameLength
                let source = UnsafeMutableAudioBufferListPointer(buffer.mutableAudioBufferList)
                let destination = UnsafeMutableAudioBufferListPointer(copy.mutableAudioBufferList)
                for index in source.indices { memcpy(destination[index].mData!, source[index].mData!, bytes / source.count) }
                let packet = DictationAudioPacket(buffer: copy, bytes: bytes)
                counters.acceptedFrames += UInt64(buffer.frameLength); counters.acceptedBytes += bytes
                if let waiting = waiter {
                    waiter = nil; resume = waiting; result = .success(packet)
                    counters.deliveredFrames += UInt64(buffer.frameLength); counters.deliveredBytes += bytes
                } else {
                    packets.append(packet); counters.queuedBytes += bytes; counters.queuedBuffers = packets.count
                }
            } catch {
                counters.discardedBytes += (try? Self.byteCount(buffer)) ?? 0
                counters.discardedBytes += counters.queuedBytes
                counters.lostFrames += UInt64(buffer.frameLength) + packets.reduce(0) { $0 + UInt64($1.buffer.frameLength) }
                packets.removeAll(); counters.queuedBytes = 0; counters.queuedBuffers = 0
                closed = true; failure = error; resume = waiter; waiter = nil; result = .failure(error)
            }
        }
        if let resume, let result { resume.resume(with: result) }
    }

    func next() async throws -> DictationAudioPacket? {
        try await withTaskCancellationHandler {
            try Task.checkCancellation()
            return try await withCheckedThrowingContinuation { continuation in
                let result: Result<DictationAudioPacket?, Error>? = lock.withLock {
                    if let failure { return .failure(failure) }
                    if !packets.isEmpty {
                        let packet = packets.removeFirst(); counters.queuedBytes -= packet.bytes; counters.queuedBuffers = packets.count
                        counters.deliveredFrames += UInt64(packet.buffer.frameLength); counters.deliveredBytes += packet.bytes; return .success(packet)
                    }
                    if closed { return .success(nil) }
                    precondition(waiter == nil, "Dictation has one audio consumer")
                    waiter = continuation; return nil
                }
                if let result { continuation.resume(with: result) }
            }
        } onCancel: { self.cancel() }
    }

    func finish() { close(error: nil, discard: false) }
    func cancel() { close(error: CancellationError(), discard: true) }
    func fail(_ error: Error) { close(error: error, discard: true) }
    private func close(error: Error?, discard: Bool) {
        let pending = lock.withLock { () -> CheckedContinuation<DictationAudioPacket?, Error>? in
            if discard {
                counters.discardedBytes += counters.queuedBytes
                counters.lostFrames += packets.reduce(0) { $0 + UInt64($1.buffer.frameLength) }
                packets.removeAll(); counters.queuedBytes = 0; counters.queuedBuffers = 0
            }
            closed = true
            if let error { failure = error }
            let pending = waiter; waiter = nil; return pending
        }
        if let pending { if let error { pending.resume(throwing: error) } else { pending.resume(returning: nil) } }
    }
}

/// Converts microphone buffers to the format a recognizer wants. Only the audio
/// tap's thread uses it after creation.
final class DictationBufferConverter: @unchecked Sendable {
    private let converter: AVAudioConverter?
    private let outputFormat: AVAudioFormat
    private let inputFormat: AVAudioFormat

    init(from input: AVAudioFormat, to output: AVAudioFormat) {
        outputFormat = output
        inputFormat = input
        converter = input == output ? nil : AVAudioConverter(from: input, to: output)
    }

    func convert(_ buffer: AVAudioPCMBuffer) throws -> AVAudioPCMBuffer {
        guard buffer.format == inputFormat else { throw SpeechDictation.Failure.audioProcessing }
        _ = try DictationAudioQueue.byteCount(buffer)
        guard let converter else {
            guard inputFormat == outputFormat else { throw SpeechDictation.Failure.audioProcessing }
            return buffer
        }
        let ratio = outputFormat.sampleRate / buffer.format.sampleRate
        let frames = (Double(buffer.frameLength) * ratio).rounded(.up) + 1
        let bytes = frames * Double(outputFormat.streamDescription.pointee.mBytesPerFrame) * Double(outputFormat.isInterleaved ? 1 : outputFormat.channelCount)
        guard frames.isFinite, frames > 0, frames <= Double(UInt32.max), bytes.isFinite,
              bytes <= Double(DictationAudioQueue.maximumPacketBytes),
              let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: AVAudioFrameCount(frames)) else { throw SpeechDictation.Failure.audioProcessing }
        var supplied = false
        var error: NSError?
        let status = converter.convert(to: output, error: &error) { _, inputStatus in
            if supplied {
                inputStatus.pointee = .noDataNow
                return nil
            }
            supplied = true
            inputStatus.pointee = .haveData
            return buffer
        }
        guard status != .error, error == nil, output.frameLength > 0 else { throw SpeechDictation.Failure.audioProcessing }
        _ = try DictationAudioQueue.byteCount(output)
        return output
    }
}

/// Shared transport for the real analyzer and model-free injected consumers.
/// Conversion is serial and cancellation owns the worker until I/O returns.
final class DictationAudioFeeder: @unchecked Sendable {
    let audio = DictationAudioQueue()
    private let inputFormat: AVAudioFormat
    private let worker: Task<Void, Never>
    init(inputFormat: AVAudioFormat, outputFormat: AVAudioFormat,
         consume: @escaping @Sendable (DictationAudioPacket) throws -> Void,
         end: @escaping @Sendable () -> Void,
         failure: @escaping @Sendable (Error) async -> Void) {
        self.inputFormat = inputFormat
        let audio = audio
        let converter = DictationBufferConverter(from: inputFormat, to: outputFormat)
        worker = Task.detached {
            do {
                while let packet = try await audio.next() {
                    try Task.checkCancellation()
                    let converted = try converter.convert(packet.buffer)
                    try consume(.init(buffer: converted, bytes: try DictationAudioQueue.byteCount(converted)))
                }
                end()
            } catch is CancellationError { end() }
            catch { audio.fail(error); end(); await failure(error) }
        }
    }
    func append(_ buffer: AVAudioPCMBuffer) { audio.append(buffer, expectedFormat: inputFormat) }
    func revoke() { audio.cancel(); worker.cancel() }
    func finish() async { audio.finish(); await worker.value }
    func cancel() async { revoke(); await worker.value }
}

@available(macOS 26, *)
@MainActor
private final class AnalyzerDictationBackend: DictationBackend {
    var onText: ((String) -> Void)?
    var onFailure: ((Error) -> Void)?
    var onFinished: (() -> Void)?
    private var hasFailed = false
    private var cancellation: Task<Void, Never>?

    private let analyzer: SpeechAnalyzer
    private let format: AVAudioFormat
    private let input: AsyncStream<AnalyzerInput>.Continuation
    private var results: Task<Void, Never>?
    private var feeder: DictationAudioFeeder?

    private init(analyzer: SpeechAnalyzer, format: AVAudioFormat, input: AsyncStream<AnalyzerInput>.Continuation) {
        self.analyzer = analyzer
        self.format = format
        self.input = input
    }

    static func make(locale: Locale, progress: @escaping (String) -> Void) async throws -> AnalyzerDictationBackend {
        guard let supported = await DictationTranscriber.supportedLocale(equivalentTo: locale) else {
            throw SpeechDictation.Failure.unsupportedLanguage(DictationLanguagePolicy.displayName(locale.identifier))
        }
        let transcriber = DictationTranscriber(
            locale: supported,
            contentHints: [],
            transcriptionOptions: [.punctuation],
            reportingOptions: [.volatileResults, .frequentFinalization],
            attributeOptions: []
        )
        if await AssetInventory.status(forModules: [transcriber]) != .installed,
           let installation = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
            progress(String(localized: "Downloading the \(DictationLanguagePolicy.displayName(supported.identifier)) dictation model…"))
            try await installation.downloadAndInstall()
        }
        guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber]) else {
            throw SpeechDictation.Failure.unsupportedLanguage(DictationLanguagePolicy.displayName(supported.identifier))
        }
        let (stream, continuation) = AsyncStream<AnalyzerInput>.makeStream(bufferingPolicy: .bufferingOldest(4))
        let analyzer = SpeechAnalyzer(modules: [transcriber])
        let backend = AnalyzerDictationBackend(analyzer: analyzer, format: format, input: continuation)
        backend.results = Task { [weak backend] in
            var finalized = ""
            do {
                for try await result in transcriber.results {
                    let text = String(result.text.characters)
                    if result.isFinal {
                        finalized += text
                        backend?.onText?(finalized)
                    } else {
                        backend?.onText?(finalized + text)
                    }
                }
                if !Task.isCancelled { backend?.onFinished?() }
            } catch is CancellationError {
            } catch {
                await backend?.failed(error)
            }
        }
        do { try await analyzer.start(inputSequence: stream) }
        catch { await backend.cancel(); throw error }
        return backend
    }

    func audioSink(inputFormat: AVAudioFormat) -> @Sendable (AVAudioPCMBuffer) -> Void {
        let input = input
        let feeder = DictationAudioFeeder(inputFormat: inputFormat, outputFormat: format, consume: { packet in
            switch input.yield(AnalyzerInput(buffer: packet.buffer)) {
            case .enqueued: break
            case .dropped: throw SpeechDictation.Failure.audioProcessing
            case .terminated: throw CancellationError()
            @unknown default: throw SpeechDictation.Failure.audioProcessing
            }
        }, end: { input.finish() }, failure: { [weak self] error in await self?.failed(error) })
        self.feeder = feeder
        return { buffer in feeder.append(buffer) }
    }

    private func failed(_ error: Error) async {
        guard !hasFailed else { return }
        hasFailed = true
        feeder?.revoke(); input.finish()
        onFailure?(error)
        results?.cancel()
        await cancelAnalysis()
    }

    private func cancelAnalysis() async {
        if cancellation == nil { let analyzer = analyzer; cancellation = Task { await analyzer.cancelAndFinishNow() } }
        await cancellation?.value
    }

    func finish() async {
        await feeder?.finish()
        input.finish()
        do { if !hasFailed { try await analyzer.finalizeAndFinishThroughEndOfInput() } }
        catch is CancellationError { }
        catch { onFailure?(error) }
        await results?.value
    }

    func cancel() async {
        onText = nil; onFailure = nil; onFinished = nil
        feeder?.revoke(); input.finish(); results?.cancel()
        await cancelAnalysis()
        await feeder?.cancel()
        await results?.value
    }
}

/// Callback invocations are linearized before crossing to MainActor. Only
/// immutable values cross; a closed gate cannot publish into a new session.
final class OrderedDictationCallbacks: @unchecked Sendable {
    struct Event: @unchecked Sendable { let text: String?; let error: Error? }
    private let lock = NSLock()
    let events: AsyncStream<Event>
    private let continuation: AsyncStream<Event>.Continuation
    private var closed = false
    private var cancelled = false
    private var loss: Error?
    init() { (events, continuation) = AsyncStream<Event>.makeStream(bufferingPolicy: .bufferingOldest(32)) }
    var acceptsDelivery: Bool { lock.withLock { !cancelled } }
    var terminalError: Error? { lock.withLock { loss } }
    func append(text: String?, error: Error? = nil, final: Bool = false) {
        lock.withLock {
            guard !closed else { return }
            if case .dropped = continuation.yield(Event(text: text, error: error)) {
                loss = SpeechDictation.Failure.audioProcessing; closed = true; continuation.finish()
            } else if final || error != nil { closed = true; continuation.finish() }
        }
    }
    func finish() { lock.withLock { closed = true; continuation.finish() } }
    func cancel() { lock.withLock { cancelled = true; closed = true; continuation.finish() } }
}

/// The same ordered reader and finite Stop grace serve the real recognizer
/// and tests with injected callbacks, without microphone/model permission.
@MainActor
final class OrderedDictationSession {
    let callbacks = OrderedDictationCallbacks()
    var onText: ((String) -> Void)?
    var onFailure: ((Error) -> Void)?
    var onFinished: (() -> Void)?
    private var reader: Task<Void, Never>?
    private let endAudio: () -> Void
    private let cancelRecognition: () -> Void
    private let grace: Duration
    private var inputEnded = false
    private var recognitionCancelled = false
    init(grace: Duration = .seconds(2), endAudio: @escaping () -> Void, cancelRecognition: @escaping () -> Void) {
        self.grace = grace; self.endAudio = endAudio; self.cancelRecognition = cancelRecognition
        let callbacks = callbacks
        reader = Task { [weak self] in
            for await event in callbacks.events {
                guard !Task.isCancelled, callbacks.acceptsDelivery else { break }
                if let text = event.text { self?.onText?(text) }
                if let error = event.error { self?.onFailure?(error) }
            }
            if callbacks.acceptsDelivery, !Task.isCancelled {
                if let error = callbacks.terminalError { self?.onFailure?(error) }
                self?.onFinished?()
            }
        }
    }
    private func endInput() { if !inputEnded { inputEnded = true; endAudio() } }
    private func retireRecognition() { if !recognitionCancelled { recognitionCancelled = true; cancelRecognition() } }
    func finish() async {
        endInput()
        let callbacks = callbacks, grace = grace
        let timeout = Task {
            do { try await Task.sleep(for: grace); callbacks.finish() } catch { }
        }
        await reader?.value
        timeout.cancel(); await timeout.value
        retireRecognition()
    }
    func cancel() async {
        onText = nil; onFailure = nil; onFinished = nil
        callbacks.cancel(); endInput(); retireRecognition(); reader?.cancel()
        await reader?.value
    }
}

/// macOS 15: the system recognizer, only when it runs on this Mac.
@MainActor
private final class RecognizerDictationBackend: DictationBackend {
    var onText: ((String) -> Void)? { get { ordered.onText } set { ordered.onText = newValue } }
    var onFailure: ((Error) -> Void)? { get { ordered.onFailure } set { ordered.onFailure = newValue } }
    var onFinished: (() -> Void)? { get { ordered.onFinished } set { ordered.onFinished = newValue } }
    private let request: SFSpeechAudioBufferRecognitionRequest
    private var task: SFSpeechRecognitionTask?
    private var ordered: OrderedDictationSession!
    private init(request: SFSpeechAudioBufferRecognitionRequest) {
        self.request = request
        ordered = OrderedDictationSession(endAudio: { request.endAudio() }, cancelRecognition: { [weak self] in self?.task?.cancel(); self?.task = nil })
    }
    static func make(locale: Locale) throws -> RecognizerDictationBackend {
        guard let recognizer = SFSpeechRecognizer(locale: locale), recognizer.isAvailable,
              recognizer.supportsOnDeviceRecognition else {
            throw SpeechDictation.Failure.unsupportedLanguage(DictationLanguagePolicy.displayName(locale.identifier))
        }
        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true; request.requiresOnDeviceRecognition = true; request.addsPunctuation = true
        let backend = RecognizerDictationBackend(request: request)
        let callbacks = backend.ordered.callbacks
        backend.task = recognizer.recognitionTask(with: request) { result, error in
            callbacks.append(text: result?.bestTranscription.formattedString, error: error, final: result?.isFinal == true)
        }
        return backend
    }
    func audioSink(inputFormat: AVAudioFormat) -> @Sendable (AVAudioPCMBuffer) -> Void {
        let request = UncheckedRequest(request), callbacks = ordered.callbacks
        return { buffer in if callbacks.acceptsDelivery { request.value.append(buffer) } }
    }
    func finish() async { await ordered.finish() }
    func cancel() async { await ordered.cancel() }
    private struct UncheckedRequest: @unchecked Sendable {
        let value: SFSpeechAudioBufferRecognitionRequest
        init(_ value: SFSpeechAudioBufferRecognitionRequest) { self.value = value }
    }
}

@MainActor
protocol SpeechPlaybackBackend: AnyObject {
    var onFinished: (() -> Void)? { get set }
    func speak(_ text: String, voiceIdentifier: String?)
    func stop()
}

@MainActor
private final class SystemSpeechPlaybackBackend: NSObject, SpeechPlaybackBackend, AVSpeechSynthesizerDelegate {
    var onFinished: (() -> Void)?
    private let synthesizer = AVSpeechSynthesizer()
    private var current: AVSpeechUtterance?
    private var currentCompletionID: UUID?
    // The delegate may be called off the main actor. It reads only a receipt
    // under a checked SDK lock; AV objects stay on the playback actor. A UUID
    // also prevents a delayed callback from matching a reused object address.
    nonisolated private let completionIdentifiers = OSAllocatedUnfairLock(
        initialState: [ObjectIdentifier: UUID]())
    override init() { super.init(); synthesizer.delegate = self }
    func speak(_ text: String, voiceIdentifier: String?) {
        stop()
        let utterance = AVSpeechUtterance(string: text)
        utterance.voice = voiceIdentifier.flatMap(AVSpeechSynthesisVoice.init(identifier:))
        let completionID = UUID()
        let utteranceIdentifier = ObjectIdentifier(utterance)
        completionIdentifiers.withLock { $0[utteranceIdentifier] = completionID }
        currentCompletionID = completionID
        current = utterance
        synthesizer.speak(utterance)
    }
    func stop() {
        if let current {
            let utteranceIdentifier = ObjectIdentifier(current)
            _ = completionIdentifiers.withLock { $0.removeValue(forKey: utteranceIdentifier) }
        }
        currentCompletionID = nil
        current = nil
        synthesizer.stopSpeaking(at: .immediate)
    }
    nonisolated func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        let utteranceIdentifier = ObjectIdentifier(utterance)
        guard let completionID = completionIdentifiers.withLock({ $0[utteranceIdentifier] }) else { return }
        Task { @MainActor [weak self] in
            guard let self, self.currentCompletionID == completionID, let current = self.current else { return }
            let currentIdentifier = ObjectIdentifier(current)
            _ = self.completionIdentifiers.withLock { $0.removeValue(forKey: currentIdentifier) }
            self.currentCompletionID = nil
            self.current = nil
            self.onFinished?()
        }
    }
}

@MainActor
@Observable
final class SpeechPlayback {
    static let shared = SpeechPlayback()
    static let voiceKey = "speechPlaybackVoice"
    private(set) var messageID: ObjectIdentifier?
    private(set) var error: String?
    @ObservationIgnored private let backend: any SpeechPlaybackBackend
    @ObservationIgnored private let resolveVoice: (String, String) -> String?
    @ObservationIgnored private let voiceCatalog: @Sendable () -> [AVSpeechSynthesisVoice]
    @ObservationIgnored private var voiceChoicesLoaded = false
    @ObservationIgnored private var voiceRefreshPending = false
    @ObservationIgnored private var voiceRefreshRequested = false
    private(set) var voiceChoices: [AVSpeechSynthesisVoice] = []
    @ObservationIgnored private var voicesObserver: NSObjectProtocol?
    @ObservationIgnored private var terminationObserver: NSObjectProtocol?

    init(backend: (any SpeechPlaybackBackend)? = nil,
         resolveVoice: ((String, String) -> String?)? = nil,
         voiceCatalog: (@Sendable () -> [AVSpeechSynthesisVoice])? = nil) {
        self.voiceCatalog = voiceCatalog ?? { Self.voices }
        self.backend = backend ?? SystemSpeechPlaybackBackend()
        self.resolveVoice = resolveVoice ?? { content, selected in
            let voices = Self.voices
            let language = AgentAnswerLanguagePolicy.language(for: content)
            if !selected.isEmpty { return voices.first(where: { $0.identifier == selected })?.identifier }
            let preferred = language.map { [$0] } ?? Locale.preferredLanguages
            for identifier in preferred {
                let code = Locale(identifier: identifier).language.languageCode?.identifier ?? identifier
                if let voice = voices.first(where: { $0.language.hasPrefix(code) }) { return voice.identifier }
            }
            return nil
        }
        self.backend.onFinished = { [weak self] in self?.messageID = nil }
        terminationObserver = NotificationCenter.default.addObserver(
            forName: NSApplication.willTerminateNotification, object: nil, queue: .main
        ) { [weak self] _ in MainActor.assumeIsolated { self?.stop() } }
        voicesObserver = NotificationCenter.default.addObserver(
            forName: AVSpeechSynthesizer.availableVoicesDidChangeNotification, object: nil, queue: .main
        ) { [weak self] _ in MainActor.assumeIsolated { self?.loadVoiceChoices(refresh: true) } }
    }

    isolated deinit {
        if let terminationObserver { NotificationCenter.default.removeObserver(terminationObserver) }
        if let voicesObserver { NotificationCenter.default.removeObserver(voicesObserver) }
    }

    /// Voice discovery can synchronously enter Accessibility internals. Keep it
    /// outside SwiftUI rendering and Swift task execution, with one query in flight.
    func loadVoiceChoices(refresh: Bool = false) {
        if voiceRefreshPending {
            if refresh { voiceRefreshRequested = true }
            return
        }
        guard refresh || !voiceChoicesLoaded else { return }
        voiceRefreshPending = true
        let catalog = voiceCatalog
        DispatchQueue.global(qos: .utility).async { [weak self] in
            let voices = catalog()
            DispatchQueue.main.async { [weak self] in
                guard let self else { return }
                self.voiceChoices = voices
                self.voiceChoicesLoaded = true
                self.voiceRefreshPending = false
                if self.voiceRefreshRequested {
                    self.voiceRefreshRequested = false
                    self.loadVoiceChoices(refresh: true)
                }
            }
        }
    }

    nonisolated static var voices: [AVSpeechSynthesisVoice] {
        AVSpeechSynthesisVoice.speechVoices().sorted { ($0.language, $0.name) < ($1.language, $1.name) }
    }

    func speak(_ text: String, messageID: ObjectIdentifier, voiceIdentifier: String = "") {
        stop()
        let content = ThinkingParser.parse(text).answer.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !content.isEmpty else { return }
        guard let voice = resolveVoice(content, voiceIdentifier) else {
            error = String(localized: "The selected voice is unavailable. Choose an installed voice.")
            return
        }
        error = nil
        self.messageID = messageID
        backend.speak(content, voiceIdentifier: voice)
    }

    func stop() { backend.stop(); messageID = nil }
    func retainOnly(messageIDs: Set<ObjectIdentifier>) {
        if let messageID, !messageIDs.contains(messageID) { stop() }
    }
}

/// A local event monitor works throughout the app's active window and requires
/// no global keyboard capture permission. Only the focused composer owns it.
@MainActor
final class PushToTalkShortcut {
    static let shared = PushToTalkShortcut()
    private var owner: UUID?
    private var monitor: Any?
    private var held = false
    private var begin: (() -> Void)?
    private var end: (() -> Void)?
    func install(owner: UUID, begin: @escaping () -> Void, end: @escaping () -> Void) {
        remove()
        self.owner = owner
        self.begin = begin
        self.end = end
        monitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp, .flagsChanged]) { [weak self] event in
            guard let self else { return event }
            return self.handle(event)
        }
    }
    func handle(_ event: NSEvent) -> NSEvent? {
        guard owner != nil else { return event }
        if held, (event.type == .keyUp && event.keyCode == 49)
            || (event.type == .flagsChanged && !event.modifierFlags.contains(.option)) {
            held = false; end?(); return event.type == .keyUp ? nil : event
        }
        let modifiers = event.modifierFlags.intersection([.command, .control, .option, .shift])
        if event.type == .keyDown, event.keyCode == 49, modifiers == .option {
            if !held && !event.isARepeat { held = true; begin?() }
            return nil
        }
        return event
    }
    func remove() {
        if held { end?() }
        if let monitor { NSEvent.removeMonitor(monitor) }
        monitor = nil; held = false; owner = nil; begin = nil; end = nil
    }
    func isOwned(by owner: UUID) -> Bool { self.owner == owner }
    func remove(owner: UUID) { if self.owner == owner { remove() } }
}
