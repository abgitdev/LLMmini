// Explicit opt-in real native GGUF cancellation with isolated output and exact runner ownership.
import CryptoKit
import Darwin
import Foundation
import XCTest
@testable import LLMini

final class PhysicalGGUFChunkCancellationTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    @MainActor
    func testCancelActualMuseAfterFirstVideoImageEntry() async throws {
        let configuration = try Configuration.require()
        executionTimeAllowance = 630 // Root additionally owns a 660s hard process watchdog.
        let harness = try Harness(configuration)
        var failure: String?
        do { try await harness.run() } catch { failure = String(describing: error) }
        await harness.cleanup()
        try await harness.finish(failure)
    }

    private struct Configuration: Sendable {
        static let expectedSourceSHA256 = "0a83061354ec3266bdd78b581972784e20a6c7ffc6239df6d877940c94a4b411"
        let output: URL
        let package: URL
        let source: URL
        let nonce: String
        let sourceSnapshotSHA256: String
        let buildReceiptSHA256: String

        static func require() throws -> Self {
            let env = ProcessInfo.processInfo.environment
            guard env["LLMINI_GGUF_CHUNK_CANCELLATION"] == "1" else {
                throw XCTSkip("Explicit one-row physical GGUF cancellation opt-in required")
            }
            try requireCancel(env["LLMINI_TEST_HOST"] == "1"
                && env["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1", "exclusive-test-host-required")
            let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
                .resolvingSymlinksInPath()
            let package = try PhysicalTestPaths.required("LLMINI_GGUF_CANCEL_MODEL_PATH", environment: env)
            let expectedPackage = try PhysicalTestPaths.package(named: "Muse-Glimmer-30B-GGUF", environment: env)
            let source = try PhysicalTestPaths.required("LLMINI_GGUF_CANCEL_VIDEO_PATH", environment: env)
            let output = URL(fileURLWithPath: try XCTUnwrap(env["LLMINI_GGUF_CANCEL_OUTPUT"])).standardizedFileURL
            let nonce = try XCTUnwrap(env["LLMINI_GGUF_CANCEL_NONCE"])
            let sourceHash = try XCTUnwrap(env["LLMINI_GGUF_CANCEL_SOURCE_SNAPSHOT_SHA256"])
            let buildHash = try XCTUnwrap(env["LLMINI_GGUF_CANCEL_BUILD_RECEIPT_SHA256"])
            try requireCancel(package == expectedPackage
                && package == package.resolvingSymlinksInPath(), "exact-preserved-Muse-required")
            try requireCancel(source == source.resolvingSymlinksInPath(), "canonical-read-only-MOV-required")
            try requireCancel(output == output.resolvingSymlinksInPath()
                && output.path.hasPrefix(repository.appendingPathComponent(".local").path + "/")
                && (try FileManager.default.contentsOfDirectory(atPath: output.path)).isEmpty,
                "existing-empty-canonical-local-output-required")
            try requireCancel(UUID(uuidString: nonce)?.uuidString.lowercased() == nonce
                && [sourceHash, buildHash].allSatisfy(isSHA256), "fresh-nonce-and-runner-bindings-required")
            return .init(output: output, package: package, source: source, nonce: nonce,
                sourceSnapshotSHA256: sourceHash, buildReceiptSHA256: buildHash)
        }
    }

    @MainActor
    private final class Harness {
        let configuration: Configuration
        let engine: LLMEngine
        let runtime: RuntimeCoordinator
        let outputPolicy: WorkspacePathPolicy
        let host: HostIdentity
        let started = Date()
        let deadline = ContinuousClock.now.advanced(by: .seconds(600))
        var timer: Timer?
        var revision = 0
        var status = "loading"
        var publicationFailure: String?
        var cleanupFailure: String?
        var sourceIdentity: RegularFileIdentity?
        var sourceBeforeSHA256 = ""
        var sourceAfterSHA256 = ""
        var packageFingerprint = ""
        var packageFingerprintAfter = ""
        var frames: [Data] = []
        var extractedFrameCount = 0
        var consumer: Task<Void, Never>?
        var consumerFinished = false
        var consumerCancelled = false
        var consumerError: String?
        var outputBytes = 0
        var generationInfoCount = 0
        var request: CancelRequest?
        var requestSHA256: String?
        var cancellationRequestedAt: Date?
        var producerJoinedAt: Date?
        var cancellationJoinSeconds: Double?
        var cancellationAccepted = false
        var cleanupJoined = false

        init(_ configuration: Configuration) throws {
            self.configuration = configuration
            outputPolicy = WorkspacePathPolicy(rootURL: configuration.output)
            host = try HostIdentity.capture()
            engine = LLMEngine()
            runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
            // No ChatStore, ChatController, media/UI adapter, tools or grants.
            try publish(initial: true)
            timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in
                Task { @MainActor [weak self] in
                    guard let self, self.timer != nil else { return }
                    do { try self.publish() } catch { self.publicationFailure = String(describing: error) }
                }
            }
        }

        func run() async throws {
            sourceIdentity = try BoundedFileReader.identity(at: configuration.source)
            sourceBeforeSHA256 = try await hashReadOnlyVideo(configuration.source)
            try requireCancel(sourceBeforeSHA256 == Configuration.expectedSourceSHA256, "wrong-or-changed-MOV")
            try check()
            let inspection = try await engine._preflightPackageForTesting(at: configuration.package)
            try requireCancel(inspection.isLoadable && inspection.format == .gguf
                && inspection.canonicalURL == configuration.package && inspection.kind == .vlm
                && inspection.capabilities.visionInput == .declared && inspection.capabilities.videoInput == .declared,
                "actual-compatible-Muse-required")
            let model = DiscoveredModel(inspection: inspection)
            let loadDeadline = ContinuousClock.now.advanced(by: .seconds(180))
            let load = Task { @MainActor [runtime] in try await runtime.load(model) }
            let loadTimer = Task { try await Task.sleep(for: .seconds(180)); load.cancel() }
            do { try await load.value } catch {
                loadTimer.cancel(); _ = await loadTimer.result; throw error
            }
            loadTimer.cancel(); _ = await loadTimer.result
            try requireCancel(ContinuousClock.now < loadDeadline, "model-load-180-second-bound")
            try check()
            packageFingerprint = try await engine.revalidateLoadedModelContinuity()
            try requireCancel(engine.isModelLoaded && engine.isGGUFLoaded && engine.loadedModel?.id == model.id
                && engine._generationStreamStartCountForTesting == 0
                && engine._ggufWorkerSnapshotForTesting.startedCount == 0,
                "fresh-real-provider-required")
            let extracted = try await GGUFVideoFrameExtractor.extract(from: [configuration.source])
            frames = extracted.frameData
            extractedFrameCount = frames.count
            // This exact retained MOV currently yields four production frames.
            // No truncation, alternate timestamps, resizing or synthetic image.
            try requireCancel(extracted.sourceVideoCount == 1 && frames.count == 4 && frames.count >= 2,
                "unchanged-four-frame-production-extraction-required")
            try check()
            try publishObject(["sourceSHA256": sourceBeforeSHA256, "frameCount": frames.count,
                "frames": frames.enumerated().map { ["index": $0.offset, "bytes": $0.element.count,
                    "sha256": cancelDigest($0.element)] },
                "maximumPixelDimension": GGUFVideoFrameExtractor.maximumPixelDimension,
                "maximumFramesPerVideo": GGUFVideoFrameExtractor.maximumFramesPerVideo,
                "maximumFramesPerMessage": GGUFVideoFrameExtractor.maximumFramesPerMessage,
                "targetSecondsPerFrame": GGUFVideoFrameExtractor.targetSecondsPerFrame], name: "extraction.json")
            let stream = try engine.ggufStream(messages: [.init(role: "user",
                content: "Describe briefly what is visible in this video sequence.", mediaData: frames)],
                temperature: 0, topP: 1, topK: 0, maximumOutputTokens: 2048,
                reasoningStrength: .low, toolPrompt: nil)
            consumer = Task { @MainActor [weak self] in
                guard let self else { return }
                do {
                    for try await event in stream {
                        switch event {
                        case .chunk(let text):
                            self.outputBytes += text.utf8.count
                            try requireCancel(self.outputBytes <= 64 * 1024, "unexpected-output-bound")
                        case .info: self.generationInfoCount += 1
                        case .progress: break
                        }
                    }
                } catch is CancellationError { self.consumerCancelled = true }
                catch { self.consumerError = String(describing: error) }
                self.consumerFinished = true
            }
            status = "awaiting-native-entry"
            try publish()
            let requestDeadline = ContinuousClock.now.advanced(by: .seconds(300))
            while request == nil {
                try check()
                try requireCancel(ContinuousClock.now < requestDeadline && !consumerFinished,
                    "native-entry-request-not-received-with-active-consumer-in-300-seconds")
                let requestURL = configuration.output.appendingPathComponent("cancel-request.json")
                if FileManager.default.fileExists(atPath: requestURL.path) {
                    let snapshot = try BoundedFileReader.read(at: requestURL, maximumBytes: 4096)
                    try requireCancel(!snapshot.isTruncated, "bounded-cancel-request-required")
                    let decoded = try JSONDecoder().decode(CancelRequest.self, from: snapshot.data)
                    let keys = try XCTUnwrap(JSONSerialization.jsonObject(with: snapshot.data) as? [String: Any])
                    try requireCancel(Set(keys.keys) == CancelRequest.keys, "exact-cancel-request-schema-required")
                    let now = Date().timeIntervalSince1970
                    try requireCancel(decoded.schemaVersion == 1 && decoded.fixtureNonce == configuration.nonce
                        && decoded.hostPID == host.pid && decoded.checkpointRevision > 0 && decoded.checkpointRevision <= revision
                        && decoded.reason == "cancel-after-first-image-entry" && decoded.nativeEntryLogByteOffset >= 0
                        && decoded.requestedAtEpochSeconds <= now && decoded.expiresAtEpochSeconds >= now
                        && abs(decoded.expiresAtEpochSeconds - decoded.requestedAtEpochSeconds - 3) < 0.01,
                        "stale-or-unbound-cancel-request")
                    let workers = engine._ggufWorkerSnapshotForTesting
                    try requireCancel(engine._generationStreamStartCountForTesting == 1 && workers.startedCount == 1
                        && workers.joinedCount == 0 && workers.activeWorkerCount == 1 && workers.hasActiveGenerationOwner,
                        "one-active-actual-worker-required-before-cancel")
                    request = decoded
                    requestSHA256 = cancelDigest(snapshot.data)
                    // Preserve exact external request before awaiting native join.
                    _ = try outputPolicy.createFileExclusively(at: "accepted-cancel-request.json", data: snapshot.data)
                } else { try await Task.sleep(for: .milliseconds(50)) }
            }
            cancellationRequestedAt = .now
            let monotonicCancellationStart = ContinuousClock.now
            status = "canceling"
            try publish()
            await engine.finishAgentPass(cancel: true)
            await consumer?.value
            producerJoinedAt = .now
            cancellationJoinSeconds = seconds(monotonicCancellationStart.duration(to: .now))
            status = "joined"
            try publish()
            try requireCancel(cancellationJoinSeconds! <= 120 && consumerFinished && consumerCancelled
                && consumerError == nil && outputBytes == 0 && generationInfoCount == 0,
                "actual-cancellation-and-consumer-join-within-120-seconds-required")
            let joined = engine._ggufWorkerSnapshotForTesting
            try requireCancel(joined.startedCount == 1 && joined.joinedCount == 1 && joined.activeWorkerCount == 0
                && !joined.hasActiveGenerationOwner && engine._generationStreamStartCountForTesting == 1,
                "exact-one-native-worker-must-join")
            packageFingerprintAfter = try await engine.revalidateLoadedModelContinuity()
            try requireCancel(packageFingerprintAfter == packageFingerprint, "actual-loaded-package-changed")
            try check()
            cancellationAccepted = true
        }

        func check() throws {
            try Task.checkCancellation()
            try requireCancel(ContinuousClock.now < deadline, "overall-600-second-bound")
            try requireCancel(publicationFailure == nil, "checkpoint-write-failed: \(publicationFailure ?? "")")
            try requireCancel(try HostIdentity.capture() == host, "own-kernel-host-identity-changed")
            if let sourceIdentity {
                try requireCancel(sourceIdentity == BoundedFileReader.identity(at: configuration.source), "owner-MOV-identity-changed")
            }
            try requireCancel(engine._generationStreamStartCountForTesting <= 1, "only-one-actual-stream-per-attempt")
        }

        func cleanup() async {
            await engine.finishAgentPass(cancel: true)
            await consumer?.value
            do { try await runtime.shutdown() } catch { cleanupFailure = String(describing: error) }
            let workers = engine._ggufWorkerSnapshotForTesting
            cleanupJoined = !engine.isModelLoaded && !runtime.runtimeOperationActive
                && !runtime.runSupervisor.hasActiveRun && !workers.hasActiveGenerationOwner
                && workers.activeWorkerCount == 0 && workers.startedCount == workers.joinedCount
                && (consumer == nil || consumerFinished)
            frames.removeAll()
            if !cleanupJoined { cleanupFailure = cleanupFailure ?? "native-consumer-or-runtime-not-joined" }
        }

        func finish(_ runFailure: String?) async throws {
            var failure = runFailure ?? cleanupFailure ?? publicationFailure
            var sourceIdentityUnchanged = false
            do {
                sourceAfterSHA256 = try await hashReadOnlyVideo(configuration.source)
                try requireCancel(sourceAfterSHA256 == sourceBeforeSHA256
                    && sourceIdentity == BoundedFileReader.identity(at: configuration.source), "owner-source-changed-after-cleanup")
                sourceIdentityUnchanged = true
                try requireCancel(ContinuousClock.now < deadline, "overall-600-second-bound")
            } catch { failure = failure ?? String(describing: error) }
            failure = failure ?? cleanupFailure ?? publicationFailure
            let success = failure == nil && cancellationAccepted && cleanupJoined
            status = success ? "closed" : "failed"
            // Stop the publisher before writing its final revision.
            timer?.invalidate(); timer = nil
            do { try publish() } catch { failure = failure ?? String(describing: error); status = "failed" }
            let value: [String: Any] = ["schemaVersion": 1, "status": failure == nil && success ? "passed" : "failed",
                "failure": failure as Any? ?? NSNull(), "fixtureNonce": configuration.nonce, "hostPID": host.pid,
                "hostProcessIdentity": host.report, "packagePath": configuration.package.path,
                "packageFingerprintBefore": packageFingerprint, "packageFingerprintAfter": packageFingerprintAfter,
                "sourcePath": configuration.source.path, "sourceSHA256Before": sourceBeforeSHA256,
                "sourceSHA256After": sourceAfterSHA256, "sourceIdentityUnchanged": sourceIdentityUnchanged,
                "extractedFrameCount": extractedFrameCount,
                "cancelRequestSHA256": requestSHA256 as Any? ?? NSNull(),
                "cancellationRequestedAtEpochSeconds": cancellationRequestedAt?.timeIntervalSince1970 as Any? ?? NSNull(),
                "producerJoinedAtEpochSeconds": producerJoinedAt?.timeIntervalSince1970 as Any? ?? NSNull(),
                "cancellationJoinSeconds": cancellationJoinSeconds as Any? ?? NSNull(),
                "streamStarts": engine._generationStreamStartCountForTesting, "workers": workerReport(),
                "consumerFinished": consumerFinished, "consumerCancelled": consumerCancelled,
                "consumerError": consumerError as Any? ?? NSNull(), "outputUTF8Bytes": outputBytes,
                "generationInfoCount": generationInfoCount, "cleanupJoined": cleanupJoined,
                "elapsedSeconds": Date().timeIntervalSince(started),
                "runnerSourceSnapshotSHA256": configuration.sourceSnapshotSHA256,
                "runnerBuildReceiptSHA256": configuration.buildReceiptSHA256,
                "nativeEntryAndSingleImageOracle": "requires-independent-owned-runner-log-validation",
                "semanticAcceptanceClaimed": false, "nativeUIAcceptanceClaimed": false,
                "intrachunkCancellationBoundClaimed": false]
            try publishObject(value, name: "result.json")
            try requireCancel(failure == nil && success, failure ?? "physical-cancellation-not-accepted")
        }

        func workerReport() -> [String: Any] {
            let v = engine._ggufWorkerSnapshotForTesting
            return ["started": v.startedCount, "joined": v.joinedCount, "active": v.activeWorkerCount,
                    "hasOwner": v.hasActiveGenerationOwner]
        }
        func publish(initial: Bool = false) throws {
            revision += 1
            let now = Date().timeIntervalSince1970
            let value: [String: Any] = ["schemaVersion": 1, "revision": revision, "status": status,
                "fixtureNonce": configuration.nonce, "hostPID": host.pid, "hostProcessIdentity": host.report,
                "refreshedAtEpochSeconds": now, "expiresAtEpochSeconds": now + 3,
                "modelName": "Muse-Glimmer-30B-GGUF", "packagePath": configuration.package.path,
                "packageFingerprint": packageFingerprint, "sourcePath": configuration.source.path,
                "sourceSHA256": sourceBeforeSHA256, "frameCount": extractedFrameCount,
                "streamStarts": engine._generationStreamStartCountForTesting, "workers": workerReport(),
                "consumerFinished": consumerFinished,
                "requestPath": configuration.output.appendingPathComponent("cancel-request.json").path,
                "runnerSourceSnapshotSHA256": configuration.sourceSnapshotSHA256,
                "runnerBuildReceiptSHA256": configuration.buildReceiptSHA256]
            let data = try JSONSerialization.data(withJSONObject: value, options: [.sortedKeys])
            try requireCancel(data.count <= 16 * 1024, "bounded-checkpoint-required")
            if initial { _ = try outputPolicy.createFileExclusively(at: "checkpoint.json", data: data) }
            else { try data.write(to: configuration.output.appendingPathComponent("checkpoint.json"), options: .atomic) }
        }
        func publishObject(_ object: [String: Any], name: String) throws {
            let bytes = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
            try requireCancel(bytes.count <= 64 * 1024, "bounded-result-required")
            _ = try outputPolicy.createFileExclusively(at: name, data: bytes)
        }
    }
}

private struct CancelRequest: Codable {
    static let keys: Set<String> = ["schemaVersion", "fixtureNonce", "hostPID", "checkpointRevision",
        "requestedAtEpochSeconds", "expiresAtEpochSeconds", "reason", "nativeEntryLogByteOffset"]
    let schemaVersion: Int
    let fixtureNonce: String
    let hostPID: Int32
    let checkpointRevision: Int
    let requestedAtEpochSeconds: Double
    let expiresAtEpochSeconds: Double
    let reason: String
    let nativeEntryLogByteOffset: Int
}

private struct HostIdentity: Equatable, Sendable {
    let pid: pid_t
    let seconds: UInt64
    let microseconds: UInt64
    let executablePath: String
    static func capture() throws -> Self {
        let pid = ProcessInfo.processInfo.processIdentifier
        func birth() throws -> (UInt64, UInt64) {
            var info = proc_bsdinfo()
            let size = Int32(MemoryLayout<proc_bsdinfo>.size)
            let count = withUnsafeMutablePointer(to: &info) { proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, $0, size) }
            try requireCancel(count == size && info.pbi_pid == UInt32(pid) && info.pbi_status != UInt32(SZOMB)
                && info.pbi_start_tvsec > 0 && info.pbi_start_tvusec < 1_000_000, "own-kernel-birth-unavailable")
            return (info.pbi_start_tvsec, info.pbi_start_tvusec)
        }
        let before = try birth()
        var buffer = [UInt8](repeating: 0, count: 4 * Int(PATH_MAX))
        let count = buffer.withUnsafeMutableBytes { proc_pidpath(pid, $0.baseAddress, UInt32($0.count)) }
        guard count > 0, count < buffer.count, let end = buffer.firstIndex(of: 0), end > 0, end <= count,
              let path = String(bytes: buffer[..<end], encoding: .utf8), path.hasPrefix("/"), try birth() == before
        else { throw CancelFailure("own-kernel-executable-unavailable") }
        return .init(pid: pid, seconds: before.0, microseconds: before.1,
            executablePath: URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath().path)
    }
    var report: [String: Any] {
        ["pid": pid, "startSeconds": seconds, "startMicroseconds": microseconds, "executablePath": executablePath]
    }
}

private func hashReadOnlyVideo(_ url: URL) async throws -> String {
    let task = Task.detached(priority: .utility) {
        let descriptor = url.path.withCString { Darwin.open($0, O_RDONLY | O_CLOEXEC | O_NOFOLLOW) }
        try requireCancel(descriptor >= 0, "read-only-video-open-failed")
        let handle = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        defer { try? handle.close() }
        let before = try BoundedFileReader.identity(fileDescriptor: descriptor)
        try requireCancel(before.size > 0 && before.size <= Int64(AttachmentPolicy.maxVideoBytes)
            && before == BoundedFileReader.identity(at: url), "bounded-identical-source-required")
        var hash = SHA256(); var bytes: Int64 = 0
        while true {
            try Task.checkCancellation()
            let part = try handle.read(upToCount: 1024 * 1024) ?? Data()
            if part.isEmpty { break }
            bytes += Int64(part.count)
            try requireCancel(bytes <= before.size, "video-grew-during-read-only-hash")
            hash.update(data: part)
        }
        try requireCancel(bytes == before.size && before == BoundedFileReader.identity(fileDescriptor: descriptor)
            && before == BoundedFileReader.identity(at: url), "video-changed-during-read-only-hash")
        return hash.finalize().map { String(format: "%02x", $0) }.joined()
    }
    return try await withTaskCancellationHandler { try await task.value } onCancel: { task.cancel() }
}
private func isSHA256(_ value: String) -> Bool {
    value.utf8.count == 64 && value.utf8.allSatisfy { (48...57).contains($0) || (97...102).contains($0) }
}
private func cancelDigest(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }
private func seconds(_ value: Duration) -> Double {
    Double(value.components.seconds) + Double(value.components.attoseconds) / 1e18
}
private func requireCancel(_ condition: Bool, _ value: String) throws { if !condition { throw CancelFailure(value) } }
private struct CancelFailure: Error, CustomStringConvertible {
    let description: String
    init(_ value: String) { description = value }
}
