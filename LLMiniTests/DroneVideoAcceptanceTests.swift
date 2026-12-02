import AppKit
import Foundation
import SwiftData
import SwiftUI
import ImageIO
import UniformTypeIdentifiers
@preconcurrency import AVFoundation
import XCTest
@testable import LLMini

/// Private .xctestrun opt-ins only; keep LLMINI_TEST_HOST=1. Select one method,
/// disable parallel testing, and use an external deadline. The native UI case
/// waits for real external input. The model case records its exact answer for
/// a separate visual semantic oracle; transport success does not prove accuracy.
final class DroneVideoAcceptanceTests: XCTestCase {
    @MainActor
    func testBoundedDroneSourceMetadataAndReferenceFrames() async throws {
        let config = try Configuration.require("LLMINI_DRONE_ACCEPTANCE_SOURCE")
        let evidence = try await sourceEvidence(config)
        try writeReceipt(evidence, name: "drone-source", root: config.evidence)
    }

    @MainActor
    func testNativePromptFieldAcceptsExplicitDroneVideoSelection() async throws {
        let config = try Configuration.require("LLMINI_DRONE_ACCEPTANCE_UI")
        let initialIdentity = try BoundedFileReader.identity(at: config.video)
        let selection = Selection()
        let field = PromptField(
            isGenerating: false, isModelLoaded: true, isInputEnabled: true,
            disabledPlaceholder: "", supportsImages: true, supportsVideo: true,
            attachmentsEnabled: true, maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes,
            queuedTurns: [],
            onSend: { prompt, images, videos, documents in
                selection.value = (prompt, images, videos, documents)
                return true
            },
            onQueue: { _, _, _, _, _, _ in false },
            onRemoveQueuedTurn: { _ in }, onStop: {}
        )
        let host = NSHostingView(rootView: field.padding(20).frame(width: 860, height: 300))
        let window = NSWindow(
            contentRect: NSRect(x: 80, y: 80, width: 860, height: 300),
            styleMask: [.titled, .closable], backing: .buffered, defer: false
        )
        window.isReleasedWhenClosed = false
        window.title = "Drone attachment acceptance — file picker only, no inference"
        window.contentView = host
        defer { window.contentView = nil; window.close() }
        window.makeKeyAndOrderFront(nil)
        print("[DroneAcceptance] NATIVE READY: click Attach files, select the configured video, type a prompt, then Send within 180 seconds.")
        let deadline = ContinuousClock.now.advanced(by: .seconds(180))
        while selection.value == nil {
            guard window.isVisible, ContinuousClock.now < deadline else {
                throw Failure("No real PromptField submission before the window closed or deadline expired")
            }
            try await Task.sleep(for: .milliseconds(100))
        }
        let value = try XCTUnwrap(selection.value)
        guard !value.0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              value.1.isEmpty, value.3.isEmpty, value.2.count == 1,
              value.2.first?.standardizedFileURL == config.video,
              initialIdentity.matchesContents(of: try BoundedFileReader.identity(at: config.video)) else {
            throw Failure("The actual submitted attachment or prompt did not match the requested UI case")
        }
        try writeReceipt([
            "kind": "actual-native-PromptField-submission-no-inference",
            "status": "passed", "videoPath": config.video.path,
            "videoBytes": initialIdentity.size, "prompt": value.0,
            "receivedVideoCount": value.2.count,
            "externalClickObservationsRequired": true
        ], name: "drone-ui", root: config.evidence)
    }

    @MainActor
    func testRealQwenAgentReceivesAttachedDroneVideo() async throws {
        let config = try Configuration.require("LLMINI_DRONE_ACCEPTANCE_MODEL")
        guard ProcessInfo.processInfo.environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1",
              let modelPath = ProcessInfo.processInfo.environment["LLMINI_DRONE_MODEL_PATH"],
              modelPath.hasPrefix("/") else { throw Failure("An exact model path and exclusive host confirmation are required") }
        executionTimeAllowance = 900
        let initialIdentity = try BoundedFileReader.identity(at: config.video)
        let caseSeconds = Int(ProcessInfo.processInfo.environment["LLMINI_DRONE_CASE_SECONDS"] ?? "600") ?? 0
        guard (1...600).contains(caseSeconds) else { throw Failure("Model generation deadline must be 1–600 seconds") }
        let referenceFrames = try await sourceEvidence(config)
        let workspace = TestFixtureDirectory.root.appendingPathComponent("drone-agent-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: false)
        let binding = try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path)
        let container = try TemporaryChatStore.makeContainer()
        guard container.configurations.allSatisfy(\.isStoredInMemoryOnly) else { throw Failure("The acceptance store is not RAM-only") }
        let context = ModelContext(container)
        context.autosaveEnabled = false
        let thread = ChatThread(systemPrompt: "Describe only what is visible in attached video frames. Be concise and explicitly distinguish uncertainty.")
        thread.isTemporaryStorage = true
        thread.agentMode = true
        thread.projectContextEnabled = true
        thread.projectPath = workspace.path
        thread.workspaceAccessMode = .askEveryTime
        thread.agentInstructionsEnabled = false
        thread.userMemoryEnabled = false
        thread.projectMemoryEnabled = false
        thread.councilEnabled = false
        thread.kvCacheMode = .off
        thread.reasoningStrength = .none
        thread.maxTokens = 768
        thread.temperature = 0
        thread.seed = 18
        thread.automaticLongTaskContinuation = false
        context.insert(thread)
        try context.save()
        let engine = LLMEngine()
        let runtime = RuntimeCoordinator(engine: engine, runSupervisor: RunSupervisor())
        let controller = ChatController()
        let prompt = "Inspect the attached video frames. Describe the visible scene, objects, and camera movement in 3–5 sentences. Use the visual content directly; do not infer the location from a filename. No file tools are needed."
        let started = Date()
        var media: MLXMediaSafetySummary?
        var failure: Error?
        do {
            let modelURL = URL(fileURLWithPath: modelPath).standardizedFileURL
            let inspection = try await engine._preflightPackageForTesting(at: modelURL)
            guard inspection.canonicalURL.lastPathComponent == "Qwen3.8-27B-4bit",
                  inspection.isLoadable, inspection.kind == .vlm,
                  inspection.capabilities.videoInput == .declared,
                  inspection.capabilities.toolCalling == .declared,
                  await engine.load(DiscoveredModel(inspection: inspection), from: modelURL) else {
                throw Failure("The selected Qwen VLM package could not be loaded with video and tools")
            }
            guard try FileManager.default.contentsOfDirectory(atPath: workspace.path).isEmpty else {
                throw Failure("The selected Agent workspace must remain empty before Send")
            }
            print("[DroneAcceptance] REAL MODEL READY; starting actual ChatController Agent attachment request.")
            guard controller.send(prompt: prompt, images: [], videos: [config.video], docs: [], thread: thread, runtime: runtime) else {
                throw Failure("ChatController rejected the attached Agent request")
            }
            let deadline = ContinuousClock.now.advanced(by: .seconds(caseSeconds))
            while controller.isActive(thread: thread) || runtime.runSupervisor.state != .idle {
                guard controller.pendingApproval == nil else { throw Failure("Unexpected tool approval during visual-only acceptance") }
                guard ContinuousClock.now < deadline else { throw Failure("The actual Agent request exceeded \(caseSeconds) seconds") }
                try await Task.sleep(for: .milliseconds(200))
            }
            media = await engine.mediaSafetySummary()
            let summary = try XCTUnwrap(media)
            let final = thread.sortedMessages.last(where: { $0.role == "assistant" })?.content ?? ""
            guard thread.runRecords.count == 1, thread.runRecords.first?.status == .completed,
                  controller.pendingApproval == nil, engine._generationStreamStartCountForTesting > 0,
                  !ThinkingParser.parse(final).answer.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                  summary.outcome == "prepared", summary.videoSourceCount == 1,
                  summary.suppliedVideoFrameCounts.count == 1,
                  summary.suppliedVideoFrameCounts.allSatisfy({ (1...12).contains($0) }),
                  summary.maximumVideoEdge <= 384, summary.qwenGridGuardApplied,
                  !summary.preparedVideoGrids.isEmpty,
                  summary.preparedVideoGrids.allSatisfy({ $0.t > 0 && $0.h > 0 && $0.w > 0 }),
                  let patches = summary.preparedVisionPatches, patches > 0,
                  patches <= summary.maximumVisionPatches,
                  initialIdentity.matchesContents(of: try BoundedFileReader.identity(at: config.video)) else {
                throw Failure("Actual Agent completion, bounded native video preparation, or source continuity was not established")
            }
        } catch { failure = error }
        // Retain observations BEFORE unloading clears the real processor.
        if media == nil { media = await engine.mediaSafetySummary() }
        let rawAnswers = thread.sortedMessages.filter { $0.role == "assistant" }.map(\.content)
        var receipt: [String: Any] = [
            "kind": "real-Qwen-ChatController-Agent-video-transport",
            "status": failure == nil ? "passed-transport-semantic-review-required" : "failed",
            "failure": failure.map(String.init(describing:)) ?? "",
            "videoPath": config.video.path, "videoBytes": initialIdentity.size,
            "modelPath": modelPath, "prompt": prompt, "assistantMessages": rawAnswers,
            "runStatus": thread.runRecords.first?.status.rawValue ?? "missing",
            "generationStreamStarts": engine._generationStreamStartCountForTesting,
            "elapsedSeconds": Date().timeIntervalSince(started), "semanticAcceptance": "not-automatically-assessed",
            "referenceFrames": referenceFrames
        ]
        if let media { receipt["mediaPreparation"] = try JSONSerialization.jsonObject(with: JSONEncoder().encode(media)) }
        await controller.stopAndWait(using: runtime)
        try await runtime.unload()
        guard !engine.isModelLoaded, runtime.runSupervisor.state == .idle,
              controller.pendingApproval == nil, !controller.isActive(thread: thread),
              try AgentRuntime.WorkspaceRootBinding.capture(path: workspace.path) == binding else {
            throw Failure("Cleanup was not joined; retained owned workspace for inspection")
        }
        context.delete(thread)
        try context.save()
        try FileManager.default.removeItem(at: workspace)
        receipt["cleanupJoined"] = true
        receipt["modelUnloaded"] = true
        try writeReceipt(receipt, name: "drone-agent", root: config.evidence)
        if let failure { throw failure }
    }

    @MainActor
    private func sourceEvidence(_ config: Configuration) async throws -> [String: Any] {
        let initial = try BoundedFileReader.identity(at: config.video)
        guard try await AttachmentPolicy.validationError(images: [], videos: [config.video], documents: []) == nil else {
            throw Failure("The actual video failed production attachment metadata admission")
        }
        let asset = AVURLAsset(url: config.video)
        let duration = try await asset.load(.duration).seconds
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard duration > 0, duration <= 60, !tracks.isEmpty else { throw Failure("Invalid source duration or tracks") }
        let generator = AVAssetImageGenerator(asset: asset)
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 384, height: 384)
        generator.requestedTimeToleranceBefore = CMTime(seconds: 0.1, preferredTimescale: 600)
        generator.requestedTimeToleranceAfter = CMTime(seconds: 0.1, preferredTimescale: 600)
        defer { generator.cancelAllCGImageGeneration() }
        var frames: [[String: Any]] = []
        for (index, time) in [0.0, duration / 2, max(0, duration - 0.1)].enumerated() {
            try Task.checkCancellation()
            let (image, actual) = try await generator.image(at: CMTime(seconds: time, preferredTimescale: 60_000))
            guard image.width > 0, image.height > 0, max(image.width, image.height) <= 384 else {
                throw Failure("A reference frame exceeded the bounded decode size")
            }
            let bytes = NSMutableData()
            guard let destination = CGImageDestinationCreateWithData(bytes, UTType.png.identifier as CFString, 1, nil) else {
                throw Failure("Reference PNG encoding could not begin")
            }
            CGImageDestinationAddImage(destination, image, nil)
            guard CGImageDestinationFinalize(destination), bytes.length <= 1_048_576 else { throw Failure("Reference PNG encoding failed or exceeded its limit") }
            let output = config.evidence.appendingPathComponent("drone-frame-\(index)-\(UUID().uuidString).png")
            try (bytes as Data).write(to: output, options: .withoutOverwriting)
            frames.append(["path": output.path, "requestedSeconds": time, "actualSeconds": actual.seconds,
                           "width": image.width, "height": image.height])
        }
        guard initial.matchesContents(of: try BoundedFileReader.identity(at: config.video)) else { throw Failure("Source changed while extracting reference frames") }
        return ["videoPath": config.video.path, "videoBytes": initial.size, "durationSeconds": duration,
                "videoTrackCount": tracks.count, "frames": frames, "sourceUnchanged": true]
    }

    private struct Configuration {
        let video: URL
        let evidence: URL

        static func require(_ key: String) throws -> Self {
            let env = ProcessInfo.processInfo.environment
            guard let optIn = env[key] else { throw XCTSkip("Explicit private \(key)=1 opt-in is required") }
            guard optIn == "1", env["LLMINI_TEST_HOST"] == "1",
                  let path = env["LLMINI_DRONE_VIDEO_PATH"], path.hasPrefix("/"),
                  let output = env["LLMINI_DRONE_EVIDENCE_ROOT"], output.hasPrefix("/") else {
                throw Failure("Invalid explicit video/evidence/test-host configuration")
            }
            let video = URL(fileURLWithPath: path).standardizedFileURL
            _ = try BoundedFileReader.identity(at: video)
            let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
            let allowed = repository.appendingPathComponent(".local", isDirectory: true).pathComponents
            let evidence = URL(fileURLWithPath: output, isDirectory: true).standardizedFileURL
            guard evidence == evidence.resolvingSymlinksInPath(),
                  evidence.pathComponents.count > allowed.count,
                  Array(evidence.pathComponents.prefix(allowed.count)) == allowed,
                  (try? evidence.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else {
                throw Failure("Evidence must select an existing real directory under repository .local")
            }
            return Self(video: video, evidence: evidence)
        }
    }

    private func writeReceipt(_ receipt: [String: Any], name: String, root: URL) throws {
        let url = root.appendingPathComponent("\(name)-\(UUID().uuidString).json")
        try JSONSerialization.data(withJSONObject: receipt, options: [.prettyPrinted, .sortedKeys])
            .write(to: url, options: .withoutOverwriting)
        print("[DroneAcceptance] RECEIPT: \(url.path)")
    }

    @MainActor private final class Selection {
        var value: (String, [URL], [URL], [URL])?
    }
    private struct Failure: Error, CustomStringConvertible {
        let description: String
        init(_ description: String) { self.description = description }
    }
}
