import AppKit
import ApplicationServices
import AVFoundation
import CoreImage
import CoreGraphics
import CoreMedia
import Foundation
import Speech
@preconcurrency import ScreenCaptureKit

/// Native providers share one process gate and retain the selected identity
/// scheme. A failed kernel query can never downgrade an existing selection.
enum ComputerWindowProcessAuthority {
    static func isCurrent(_ target: ComputerWindowIdentity) -> Bool {
        guard ComputerUsePolicy.hasValidProcessAuthority(target) else { return false }
        if target.processIdentity != nil {
            let current = ComputerAppProcessIdentity.live(
                bundleIdentifier: target.bundleIdentifier, processID: target.processID)
            return ComputerUsePolicy.matchesProcessAuthority(
                target, currentProcessIdentity: current,
                currentBundleIdentifier: current?.bundleIdentifier, currentLaunchDate: nil)
        }
        guard let running = NSRunningApplication(processIdentifier: target.processID),
              !running.isTerminated else { return false }
        return ComputerUsePolicy.matchesProcessAuthority(
            target, currentProcessIdentity: nil,
            currentBundleIdentifier: running.bundleIdentifier,
            currentLaunchDate: running.launchDate)
    }
}

enum MacOSPermission: String, CaseIterable, Sendable {
    case screenRecording, accessibility, microphone, speechRecognition

    var settingsURL: URL {
        let pane: String
        switch self {
        case .screenRecording: pane = "Privacy_ScreenCapture"
        case .accessibility: pane = "Privacy_Accessibility"
        case .microphone: pane = "Privacy_Microphone"
        case .speechRecognition: pane = "Privacy_SpeechRecognition"
        }
        return URL(string: "x-apple.systempreferences:com.apple.preference.security?" + pane)!
    }

    func canRequest(_ status: MacOSPermissionStatus) -> Bool {
        switch self {
        // For these Boolean checks macOS cannot tell us whether it has
        // already asked. System Settings is also available for either case.
        case .screenRecording, .accessibility: status == .notAllowed
        case .microphone, .speechRecognition: status == .notAskedYet
        }
    }

    /// macOS applies a new grant only to a process started after it was given,
    /// so the running app keeps reading "not allowed". Accessibility is read
    /// live; Microphone and Speech Recognition are answered in a system prompt
    /// whose answer applies to the running app.
    var grantNeedsRestart: Bool {
        switch self {
        case .screenRecording: true
        case .accessibility, .microphone, .speechRecognition: false
        }
    }
}

enum MacOSPermissionStatus: Equatable, Sendable {
    case allowed, notAllowed, notAskedYet, denied

    init(granted: Bool) {
        self = granted ? .allowed : .notAllowed
    }

    init(_ status: AVAuthorizationStatus) {
        switch status {
        case .authorized: self = .allowed
        case .notDetermined: self = .notAskedYet
        case .denied: self = .denied
        case .restricted: self = .notAllowed
        @unknown default: self = .notAllowed
        }
    }

    init(_ status: SFSpeechRecognizerAuthorizationStatus) {
        switch status {
        case .authorized: self = .allowed
        case .notDetermined: self = .notAskedYet
        case .denied: self = .denied
        case .restricted: self = .notAllowed
        @unknown default: self = .notAllowed
        }
    }
}

@MainActor
protocol MacOSPermissionProviding: ComputerPermissionProviding {
    func status(for permission: MacOSPermission) -> MacOSPermissionStatus
    @discardableResult func request(_ permission: MacOSPermission) async -> Bool
}

extension MacOSPermissionProviding {
    func currentState() -> ComputerPermissionState {
        .init(screenCapture: status(for: .screenRecording) == .allowed,
              accessibility: status(for: .accessibility) == .allowed)
    }
}

extension Notification.Name {
    static let macOSPermissionRequestFinished = Self("LLMini.macOSPermissionRequestFinished")
}

@MainActor
final class SystemComputerPermissionClient: MacOSPermissionProviding {
    nonisolated static let shared = SystemComputerPermissionClient()

    nonisolated init() {}

    nonisolated func status(for permission: MacOSPermission) -> MacOSPermissionStatus {
        switch permission {
        // These two APIs return only whether the current process is allowed.
        case .screenRecording: .init(granted: CGPreflightScreenCaptureAccess())
        case .accessibility: .init(granted: AXIsProcessTrusted())
        case .microphone: .init(AVCaptureDevice.authorizationStatus(for: .audio))
        case .speechRecognition: .init(SFSpeechRecognizer.authorizationStatus())
        }
    }

    nonisolated func currentState() -> ComputerPermissionState {
        .init(screenCapture: status(for: .screenRecording) == .allowed,
              accessibility: status(for: .accessibility) == .allowed)
    }

    @discardableResult
    func request(_ permission: MacOSPermission) async -> Bool {
        guard !AppLaunchPolicy.suppressesPermissionRequests() else { return false }
        let current = status(for: permission)
        if current == .allowed { return true }
        guard permission.canRequest(current) else { return false }
        switch permission {
        case .screenRecording: return requestScreenCapture()
        case .accessibility: return requestAccessibility()
        case .microphone:
            defer { notifyRequestFinished() }
            return await AVCaptureDevice.requestAccess(for: .audio)
        case .speechRecognition:
            defer { notifyRequestFinished() }
            return await withCheckedContinuation { continuation in
                SFSpeechRecognizer.requestAuthorization { continuation.resume(returning: $0 == .authorized) }
            }
        }
    }

    @discardableResult
    func requestScreenCapture() -> Bool {
        guard !AppLaunchPolicy.suppressesPermissionRequests() else { return false }
        defer { notifyRequestFinished() }
        return CGRequestScreenCaptureAccess()
    }

    @discardableResult
    func requestAccessibility() -> Bool {
        guard !AppLaunchPolicy.suppressesPermissionRequests() else { return false }
        defer { notifyRequestFinished() }
        let options = [
            // The SDK declares its immutable CFString option as a mutable C
            // global. Use its documented option name in the call-local dictionary.
            "AXTrustedCheckOptionPrompt": true,
        ] as CFDictionary
        return AXIsProcessTrustedWithOptions(options)
    }

    private func notifyRequestFinished() {
        NotificationCenter.default.post(name: .macOSPermissionRequestFinished, object: nil)
    }
}

protocol ComputerCaptureStreamLifecycle: Sendable {
    func start() async throws
    func stop() async
}

actor ComputerCaptureLifecycleOwner {
    private let stream: any ComputerCaptureStreamLifecycle
    private var startTask: Task<Void, Error>?
    private var stopTask: Task<Void, Never>?

    init(stream: any ComputerCaptureStreamLifecycle) {
        self.stream = stream
    }

    func start() async throws {
        if let startTask {
            try await startTask.value
            return
        }
        let stream = self.stream
        let task = Task {
            try await stream.start()
        }
        startTask = task
        try await task.value
    }

    func stopAndJoin() async {
        if let stopTask {
            await stopTask.value
            return
        }
        let stream = self.stream
        let startTask = self.startTask
        let task = Task {
            if let startTask {
                _ = try? await startTask.value
            }
            await stream.stop()
        }
        stopTask = task
        await task.value
    }
}

struct ComputerCaptureAdmission {
    private(set) var activeID: UUID?

    mutating func acquire() throws -> UUID {
        guard activeID == nil else {
            throw ComputerUseError.operationInProgress
        }
        let id = UUID()
        activeID = id
        return id
    }

    mutating func release(_ id: UUID) {
        guard activeID == id else { return }
        activeID = nil
    }
}

private actor ScreenCaptureStreamLifecycle: ComputerCaptureStreamLifecycle {
    private let stream: SCStream

    init(stream: SCStream) {
        self.stream = stream
    }

    func start() async throws {
        try await stream.startCapture()
    }

    func stop() async {
        try? await stream.stopCapture()
    }
}

actor ScreenCaptureComputerClient: ComputerWindowProviding {
    private var captureAdmission = ComputerCaptureAdmission()
    private final class SingleFrameReceiver: NSObject, SCStreamOutput, SCStreamDelegate, @unchecked Sendable {
        private let lock = NSLock()
        private let context = CIContext(options: [.cacheIntermediates: false])
        private var continuation: CheckedContinuation<CGImage, Error>?
        private var pendingResult: Result<CGImage, Error>?

        func nextFrame() async throws -> CGImage {
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    lock.lock()
                    if let result = pendingResult {
                        pendingResult = nil
                        lock.unlock()
                        continuation.resume(with: result)
                    } else {
                        self.continuation = continuation
                        lock.unlock()
                    }
                }
            } onCancel: {
                self.finish(.failure(CancellationError()))
            }
        }

        func stream(
            _ stream: SCStream,
            didOutputSampleBuffer sampleBuffer: CMSampleBuffer,
            of outputType: SCStreamOutputType
        ) {
            guard outputType == .screen,
                  sampleBuffer.isValid,
                  let pixelBuffer = sampleBuffer.imageBuffer
            else { return }
            let image = CIImage(cvPixelBuffer: pixelBuffer)
            guard let cgImage = context.createCGImage(image, from: image.extent) else {
                finish(.failure(ComputerUseError.captureFailed("Could not create an image from the captured frame")))
                return
            }
            finish(.success(cgImage))
        }

        func stream(_ stream: SCStream, didStopWithError error: Error) {
            finish(.failure(ComputerUseError.captureFailed(error.localizedDescription)))
        }

        private func finish(_ result: Result<CGImage, Error>) {
            lock.lock()
            if let continuation {
                self.continuation = nil
                lock.unlock()
                continuation.resume(with: result)
            } else if pendingResult == nil {
                pendingResult = result
                lock.unlock()
            } else {
                lock.unlock()
            }
        }
    }

    func availableWindows() async throws -> [ComputerWindowIdentity] {
        let content = try await SCShareableContent.excludingDesktopWindows(
            true,
            onScreenWindowsOnly: true
        )
        return Array(content.windows.compactMap(Self.identity(for:))
            .filter { ComputerUsePolicy.permitsTarget($0) }
            .sorted {
                if $0.applicationName == $1.applicationName {
                    return $0.windowTitle.localizedCaseInsensitiveCompare(
                        $1.windowTitle
                    ) == .orderedAscending
                }
                return $0.applicationName.localizedCaseInsensitiveCompare(
                    $1.applicationName
                ) == .orderedAscending
            }
            .prefix(ComputerUsePolicy.maxWindowCandidates))
    }

    func validate(_ target: ComputerWindowIdentity) async throws {
        _ = try await resolveWindow(target)
    }

    func currentTarget(for selected: ComputerWindowIdentity) async throws -> ComputerWindowIdentity {
        let window = try await resolveWindow(selected, matchingFrozenDescriptor: false)
        guard let current = Self.identity(for: window),
              ComputerUsePolicy.matchesTargetAuthority(selected, current: current),
              ComputerUsePolicy.permitsTarget(current) else {
            throw ComputerUseError.targetChanged
        }
        return current
    }

    func capture(_ target: ComputerWindowIdentity) async throws -> ComputerPreview {
        try Task.checkCancellation()
        let captureID = try captureAdmission.acquire()
        defer {
            captureAdmission.release(captureID)
        }
        let window = try await resolveWindow(target)
        let filter = SCContentFilter(desktopIndependentWindow: window)
        let size = ComputerUsePolicy.boundedPreviewSize(for: window.frame)
        guard size.width > 0, size.height > 0 else {
            throw ComputerUseError.invalidTarget
        }

        let configuration = SCStreamConfiguration()
        configuration.width = Int(size.width)
        configuration.height = Int(size.height)
        configuration.showsCursor = false
        configuration.capturesAudio = false

        configuration.queueDepth = 1
        configuration.minimumFrameInterval = CMTime(value: 1, timescale: 30)
        let receiver = SingleFrameReceiver()
        let stream = SCStream(
            filter: filter,
            configuration: configuration,
            delegate: receiver
        )
        let lifecycle = ComputerCaptureLifecycleOwner(
            stream: ScreenCaptureStreamLifecycle(stream: stream)
        )
        let outputQueue = DispatchQueue(
            label: "io.github.abgitdev.llmmini.computer-capture",
            qos: .userInitiated
        )
        return try await withTaskCancellationHandler {
            do {
                try stream.addStreamOutput(
                    receiver,
                    type: .screen,
                    sampleHandlerQueue: outputQueue
                )
                try await lifecycle.start()
                try Task.checkCancellation()
                let image = try await receiver.nextFrame()
                // Stop is joined before potentially expensive encoding and
                // before any preview can escape this actor.
                await lifecycle.stopAndJoin()
                try Task.checkCancellation()
                let data = try Self.encodeBoundedJPEG(image)
                try Task.checkCancellation()
                return ComputerPreview(
                    imageData: data,
                    width: image.width,
                    height: image.height,
                    targetName: target.displayName
                )
            } catch is CancellationError {
                await lifecycle.stopAndJoin()
                throw CancellationError()
            } catch let error as ComputerUseError {
                await lifecycle.stopAndJoin()
                throw error
            } catch {
                await lifecycle.stopAndJoin()
                throw ComputerUseError.captureFailed(error.localizedDescription)
            }
        } onCancel: {
            // The owner serializes this with the operation-side cleanup. Its
            // stop task first joins an in-flight start and is itself joined by
            // the catch path before capture() returns.
            Task {
                await lifecycle.stopAndJoin()
            }
        }
    }

    private func resolveWindow(
        _ target: ComputerWindowIdentity,
        matchingFrozenDescriptor: Bool = true
    ) async throws -> SCWindow {
        guard ComputerUsePolicy.permitsTarget(target) else {
            throw ComputerUseError.invalidTarget
        }
        let content = try await SCShareableContent.excludingDesktopWindows(
            true,
            onScreenWindowsOnly: true
        )
        guard let window = content.windows.first(where: {
            guard let owner = $0.owningApplication else { return false }
            return $0.windowID == target.windowID
                && owner.processID == target.processID
                && owner.bundleIdentifier == target.bundleIdentifier
                && $0.isOnScreen
        }) else {
            throw ComputerUseError.targetUnavailable
        }
        guard ComputerWindowProcessAuthority.isCurrent(target) else {
            throw ComputerUseError.targetChanged
        }
        guard let current = Self.identity(for: window),
              ComputerUsePolicy.matchesTargetAuthority(target, current: current),
              ComputerUsePolicy.permitsTarget(current) else {
            throw ComputerUseError.targetChanged
        }
        if matchingFrozenDescriptor,
           !ComputerUsePolicy.matchesFrozenWindow(
                target, title: current.windowTitle, frame: current.frame
           ) {
            throw ComputerUseError.targetChanged
        }
        let sameApplicationWindows = content.windows.compactMap { candidate in
            guard let owner = candidate.owningApplication,
                  owner.processID == target.processID,
                  owner.bundleIdentifier == target.bundleIdentifier,
                  candidate.isOnScreen else { return nil as ComputerWindowIdentity? }
            return Self.identity(for: candidate)
        }
        guard ComputerUsePolicy.hasUniqueFrozenWindowMatch(
            current, candidates: sameApplicationWindows
        ) else {
            throw ComputerUseError.targetChanged
        }
        return window
    }

    private static func identity(for window: SCWindow) -> ComputerWindowIdentity? {
        guard let owner = window.owningApplication else { return nil }
        let running = NSRunningApplication(processIdentifier: owner.processID)
        return ComputerWindowIdentity(
            processID: owner.processID,
            bundleIdentifier: ComputerUsePolicy.boundedString(owner.bundleIdentifier),
            applicationName: ComputerUsePolicy.boundedString(owner.applicationName),
            launchDate: running?.launchDate,
            windowID: window.windowID,
            windowTitle: ComputerUsePolicy.boundedString(window.title ?? ""),
            frame: window.frame,
            isOnScreen: window.isOnScreen,
            processIdentity: ComputerAppProcessIdentity.live(
                bundleIdentifier: owner.bundleIdentifier, processID: owner.processID)
        )
    }

    private static func encodeBoundedJPEG(_ image: CGImage) throws -> Data {
        let bitmap = NSBitmapImageRep(cgImage: image)
        for quality in [0.75, 0.6, 0.45, 0.3] {
            if let data = bitmap.representation(
                using: .jpeg,
                properties: [.compressionFactor: quality]
            ), data.count <= ComputerUsePolicy.maxPreviewBytes {
                return data
            }
        }
        throw ComputerUseError.snapshotTooLarge
    }
}
