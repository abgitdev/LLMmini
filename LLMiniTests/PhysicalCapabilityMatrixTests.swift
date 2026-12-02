import Foundation
import CryptoKit
import CoreGraphics
import CoreImage
import CoreVideo
import ImageIO
import UniformTypeIdentifiers
@preconcurrency import AVFoundation
import MLXLMCommon
import MLXVLM
import XCTest
@testable import LLMini

/// Local, opt-in runtime acceptance, NOT installed-app/UI acceptance.
/// Run one model at a time, with the installed app closed. Put these values in
/// the test target's EnvironmentVariables in a private .xctestrun copy:
///   LLMINI_PHYSICAL_CAPABILITY_MATRIX=1 LLMINI_MATRIX_EXCLUSIVE_HOST=1
///   LLMINI_MATRIX_MODELS=agents,muse,nemotron,ornith,qwen
///   LLMINI_MATRIX_CASES=reasoning,vision,video
/// Use xcodebuild test-without-building -xctestrun <private copy>,
/// -only-testing:LLMiniTests/PhysicalCapabilityMatrixTests,
/// -parallel-testing-enabled NO, and -test-timeouts-enabled YES. Shell-only
/// TEST_RUNNER_ variables did not reach this host in earlier physical runs.
/// Optional LLMINI_MATRIX_<MODEL_ID_UPPERCASE>_PACKAGE selects an exact local
/// package directory/file. Otherwise set LLMINI_TEST_MODELS_ROOT; registered
/// display names resolve inside that directory. No search, network, or downloads.
/// Missing fixture configuration skips; selected missing/incompatible packages fail.
/// JSON XCTest attachments are the evidence artifact. A missing attachment,
/// unfinished row, interrupted test, or failed row is not acceptance.
final class PhysicalCapabilityMatrixTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    private var evidenceDirectory: URL?
    func testMatrixSelectionFailsClosedAndHasCompleteRegisteredCoverage() throws {
        XCTAssertNil(try MatrixSelection.parse([:]))
        XCTAssertThrowsError(try MatrixSelection.parse([
            "LLMINI_PHYSICAL_CAPABILITY_MATRIX": "yes",
        ]))
        XCTAssertThrowsError(try MatrixSelection.parse([
            "LLMINI_PHYSICAL_CAPABILITY_MATRIX": "1",
        ]))
        let base = [
            "LLMINI_PHYSICAL_CAPABILITY_MATRIX": "1",
            "LLMINI_MATRIX_EXCLUSIVE_HOST": "1",
        ]
        let selection = try XCTUnwrap(MatrixSelection.parse(base))
        XCTAssertEqual(selection.models.count, 5)
        XCTAssertEqual(selection.axes, MatrixAxis.allCases)
        XCTAssertEqual(selection.models.flatMap { $0.caseIDs(for: selection.axes) }.count, 24)
        for invalid in ["", "agents,agents", "agents,unknown", "agents,"] {
            var environment = base
            environment["LLMINI_MATRIX_MODELS"] = invalid
            XCTAssertThrowsError(try MatrixSelection.parse(environment))
        }
        var invalidAxis = base
        invalidAxis["LLMINI_MATRIX_CASES"] = "reasoning,skip-video"
        XCTAssertThrowsError(try MatrixSelection.parse(invalidAxis))
        XCTAssertEqual(MatrixModel.qwen.settings.map(\.id), ["off", "low", "medium", "xhigh"])
        XCTAssertEqual(MatrixModel.muse.settings.map(\.id), ["low", "medium", "high", "xhigh"])
    }

    func testMatrixOracleRequiresCompleteFinalSemanticAnswer() {
        XCTAssertTrue(MatrixAxis.reasoning.accepts(#"{"answer":33}"#))
        XCTAssertFalse(MatrixAxis.reasoning.accepts(#"{"answer":"33"}"#))
        XCTAssertFalse(MatrixAxis.reasoning.accepts(#"{"answer":true}"#))
        XCTAssertFalse(MatrixAxis.reasoning.accepts(#"{"answer":33,"extra":0}"#))
        XCTAssertFalse(MatrixAxis.reasoning.accepts(#"Let me calculate. {"answer":33}"#))
        XCTAssertTrue(MatrixAxis.vision.accepts(#"{"left":"blue circle","right":"red square"}"#))
        XCTAssertFalse(MatrixAxis.vision.accepts(#"{"left":"red square","right":"blue circle"}"#))
        XCTAssertTrue(MatrixAxis.video.accepts(#"{"sequence":["red","green","blue"]}"#))
        XCTAssertFalse(MatrixAxis.video.accepts(#"{"sequence":["blue","green","red"]}"#))
        let unfinished = ThinkingParser.parse(#"<think>{"answer":33}"#)
        XCTAssertFalse(unfinished.isThinkingFinished)
        XCTAssertFalse(MatrixAxis.reasoning.accepts(unfinished.answer))
        let wrongFinal = ThinkingParser.parse(#"<think>{"answer":33}</think>{"answer":34}"#)
        XCTAssertFalse(MatrixAxis.reasoning.accepts(wrongFinal.answer))
    }

    func testSyntheticVideoFixtureRetainsThreeOrderedProductionSamples() async throws {
        let temporary = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-MatrixFixtureTest-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: temporary, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: temporary) }
        let fixtures = try await MatrixFixtures.make(in: temporary)
        let tracks = try await AVURLAsset(url: fixtures.video).loadTracks(withMediaType: .video)
        let track = try XCTUnwrap(tracks.first)
        let descriptions = try await track.load(.formatDescriptions)
        let description = try XCTUnwrap(descriptions.first)
        XCTAssertEqual(CMFormatDescriptionGetExtension(description,
            extensionKey: kCMFormatDescriptionExtension_ColorPrimaries) as? String,
            AVVideoColorPrimaries_ITU_R_709_2)
        XCTAssertEqual(CMFormatDescriptionGetExtension(description,
            extensionKey: kCMFormatDescriptionExtension_TransferFunction) as? String,
            AVVideoTransferFunction_ITU_R_709_2)
        XCTAssertEqual(CMFormatDescriptionGetExtension(description,
            extensionKey: kCMFormatDescriptionExtension_YCbCrMatrix) as? String,
            AVVideoYCbCrMatrix_ITU_R_601_4)
        let extracted = try await GGUFVideoFrameExtractor.extract(from: [fixtures.video])
        XCTAssertEqual(extracted.sourceVideoCount, 1)
        XCTAssertEqual(extracted.frameData.count, 3)
        XCTAssertEqual(try extracted.frameData.map(MatrixFixtures.centralColor), ["red", "green", "blue"])
    }

    func testSyntheticVideoURLRetainsPrimaryColorOrderThroughBoundedNativeFrames() async throws {
        let temporary = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-MatrixBoundedVideoTest-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: temporary, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: temporary) }
        let fixtures = try await MatrixFixtures.make(in: temporary)
        let spy = MatrixBoundedVideoCaptureProcessor()
        let policy = MLXMediaSafetyPolicy.standard
        let wrapper = BoundedMLXMediaProcessor(base: spy, policy: policy,
            qwenGeometry: .init(patchSize: 16, mergeSize: 2, temporalPatchSize: 2,
                                minimumPixels: 65_536, maximumPixels: 16_777_216,
                                attentionHeads: 16))
        // Match the ordinary production ChatSession's original resize setting.
        // The real wrapper must decode the URL and remove this upscale before
        // the spy captures the native frames; no model or tokenizer is created.
        let input = UserInput(chat: [.user("Inspect the synthetic video.", videos: [.url(fixtures.video)])],
                              processing: .init(resize: CGSize(width: 1_024, height: 1_024)))
        do {
            _ = try await wrapper.prepare(input: input)
            XCTFail("The capture-only processor must stop before model preparation")
        } catch MatrixBoundedVideoCaptureSignal.captured {}
        XCTAssertEqual(spy.callCount, 1)
        let captured = try XCTUnwrap(spy.input)
        XCTAssertNil(captured.processing.resize)
        XCTAssertEqual(captured.videos.count, 1)
        guard case .frames(let frames) = try XCTUnwrap(captured.videos.first) else {
            return XCTFail("The URL was not replaced with bounded native video frames")
        }
        XCTAssertFalse(frames.isEmpty)
        XCTAssertLessThanOrEqual(frames.count, policy.maximumVideoFrames)
        XCTAssertEqual(wrapper.readOnlySummary?.suppliedVideoFrameCounts, [frames.count])
        let times = frames.map(\.timeStamp.seconds)
        XCTAssertTrue(frames.allSatisfy { $0.timeStamp.isNumeric && $0.timeStamp.seconds.isFinite })
        XCTAssertEqual(try XCTUnwrap(times.first), 0, accuracy: 0.000_001)
        XCTAssertEqual(times, times.sorted())
        XCTAssertLessThanOrEqual(try XCTUnwrap(times.last), 15)
        for frame in frames {
            let extent = frame.frame.extent
            XCTAssertTrue(!extent.isInfinite && !extent.isNull)
            XCTAssertGreaterThan(extent.width, 0)
            XCTAssertGreaterThan(extent.height, 0)
            XCTAssertLessThanOrEqual(max(extent.width, extent.height), CGFloat(policy.maximumVideoEdge))
        }
        func collapsed(_ colors: [String]) -> [String] {
            colors.reduce(into: []) { result, color in
                if result.last != color { result.append(color) }
            }
        }
        let nativeColors = try frames.map { try MatrixFixtures.centralColor($0.frame) }
        XCTAssertEqual(collapsed(nativeColors), ["red", "green", "blue"])

        // Exercise the pinned processor's further 2-fps native-frame sampling,
        // which may legitimately reduce the supplied count. Check actual chosen
        // CIImage colors, not timestamps or the expected source-phase labels.
        var sampledColors: [String] = []
        let sampled = try await MediaProcessing.asProcessedSequence(
            .frames(frames), targetFPS: { _ in 2 }
        ) { frame in
            sampledColors.append(try MatrixFixtures.centralColor(frame.frame))
            return frame
        }
        XCTAssertFalse(sampled.frames.isEmpty)
        XCTAssertEqual(sampled.frames.count, sampledColors.count)
        XCTAssertLessThanOrEqual(sampled.frames.count, policy.maximumVideoFrames)
        XCTAssertEqual(collapsed(sampledColors), ["red", "green", "blue"])
        XCTAssertEqual(MatrixFixtures.digest(try Data(contentsOf: fixtures.video)), fixtures.videoSHA256)
    }

    @MainActor
    func testPhysicalInstalledPackageCapabilityMatrix() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let selection = try MatrixSelection.parse(environment) else {
            throw XCTSkip("Opt in with LLMINI_PHYSICAL_CAPABILITY_MATRIX=1 and exclusive host confirmation")
        }
        for model in selection.models where environment["LLMINI_MATRIX_\(model.rawValue.uppercased())_PACKAGE"] == nil {
            _ = try PhysicalTestPaths.required("LLMINI_TEST_MODELS_ROOT", environment: environment)
        }
        // Also enable xcodebuild test timeouts: cooperative cancellation cannot
        // forcibly interrupt a stalled native Metal/decoder call.
        executionTimeAllowance = 7_200
        let repository = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let day = ISO8601DateFormatter().string(from: Date()).prefix(10)
        let temporary = repository.appendingPathComponent(".local/verification/\(day)/capability-matrix-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: temporary, withIntermediateDirectories: true)
        // Keep these bounded synthetic artifacts outside Git for the subsequent
        // installed-UI pass. This exact path belongs only in private xcresult/logs.
        print("LLMINI_MATRIX_FIXTURE_DIRECTORY=\(temporary.path)")
        evidenceDirectory = temporary
        let fixtures = try await MatrixFixtures.make(in: temporary)
        for (url, type) in [(fixtures.image, UTType.png), (fixtures.video, UTType.quickTimeMovie)] {
            let attachment = XCTAttachment(data: try Data(contentsOf: url), uniformTypeIdentifier: type.identifier)
            attachment.name = url.lastPathComponent
            attachment.lifetime = .keepAlways
            add(attachment)
        }
        var report = MatrixReport(
            selectedModels: selection.models.map(\.rawValue),
            selectedAxes: selection.axes.map(\.rawValue),
            fixtureDirectory: temporary.path,
            imageSHA256: fixtures.imageSHA256,
            videoSHA256: fixtures.videoSHA256
        )
        defer { attach(report, name: "physical-capability-matrix-final") }
        let evaluationSource = try EvaluationSourceIdentity.capture()

        for model in selection.models {
            var evidence = MatrixModelEvidence(model: model, axes: selection.axes)
            let engine = LLMEngine()
            do {
                let package = try model.packageURL(environment: environment)
                let inspection = try await engine._preflightPackageForTesting(at: package)
                guard inspection.canonicalURL.lastPathComponent == model.displayName,
                      inspection.isLoadable,
                      inspection.format == model.packageFormat else {
                    throw MatrixFailure("package-identity-or-compatibility")
                }
                evidence.architecture = inspection.architecture
                evidence.packageBytes = inspection.sizeBytes
                evidence.capabilities = inspection.capabilities
                guard await engine.load(DiscoveredModel(inspection: inspection), from: package),
                      engine.isModelLoaded,
                      let provider = engine.provider,
                      provider.packageFormat == model.packageFormat else {
                    throw MatrixFailure("production-runtime-load")
                }
                evidence.runtime = provider.format.rawValue
                evidence.packageFingerprint = try await engine.revalidateLoadedModelContinuity()
                let runtimeSettings = MatrixSetting.selectable(for: provider)
                evidence.runtimeSettings = runtimeSettings.map(\.id)
                guard runtimeSettings == model.settings else {
                    throw MatrixFailure("declared-reasoning-roster-changed")
                }
                for index in evidence.rows.indices {
                    let axis = evidence.rows[index].axis
                    print("LLMINI_MATRIX_CASE_START=\(model.rawValue)/\(evidence.rows[index].id)")
                    if axis != .reasoning, !model.supportsMedia {
                        let capability = axis == .vision
                            ? provider.capabilities.visionInput : provider.capabilities.videoInput
                        // These MLX packages declare no visual configuration:
                        // raw metadata is UNKNOWN, not a fabricated UNAVAILABLE.
                        // Production ConversationView/ChatController enables media
                        // only for DECLARED capabilities. Assert both exact facts.
                        let disabled = provider.kind == .llm && capability == .unknown
                        evidence.rows[index].evidenceKind = "loaded-provider-control-disabled-assertion"
                        evidence.rows[index].capability = capability.rawValue
                        evidence.rows[index].mediaEnabled = capability == .declared
                        evidence.rows[index].passed = disabled
                        evidence.rows[index].status = disabled ? "passed" : "failed"
                        evidence.rows[index].failure = disabled ? nil : "expected-unknown-text-only-media-disabled"
                        print("LLMINI_MATRIX_CASE_END=\(model.rawValue)/\(evidence.rows[index].id) status=\(evidence.rows[index].status)")
                        attach(evidence, name: "physical-capability-\(model.rawValue)-progress")
                        continue
                    }
                    let capability = axis == .vision ? provider.capabilities.visionInput
                        : axis == .video ? provider.capabilities.videoInput : nil
                    evidence.rows[index].capability = capability?.rawValue
                    evidence.rows[index].mediaEnabled = capability.map { $0 == .declared }
                    if let capability, capability != .declared {
                        evidence.rows[index].status = "failed"
                        evidence.rows[index].failure = "selected-modality-not-declared"
                        continue
                    }
                    let setting = evidence.rows[index].setting
                    evidence.rows[index] = await runCase(
                        evidence.rows[index], setting: setting, engine: engine,
                        provider: provider, inspection: inspection, fixtures: fixtures
                    )
                    let finished = evidence.rows[index]
                    print("LLMINI_MATRIX_CASE_END=\(model.rawValue)/\(finished.id) status=\(finished.status) failure=\(finished.failure ?? "none") tokens=\(finished.generatedTokens) seconds=\(Int(finished.elapsedSeconds))")
                    attach(evidence, name: "physical-capability-\(model.rawValue)-progress")
                }
                guard try await engine.revalidateLoadedModelContinuity() == evidence.packageFingerprint else {
                    throw MatrixFailure("package-changed-during-matrix")
                }
            } catch {
                evidence.failure = MatrixFailure.safeCode(error)
            }
            await engine.generationFinished()
            await engine.unload()
            evidence.unloaded = !engine.isModelLoaded
            evidence.passed = evidence.failure == nil && evidence.unloaded
                && evidence.rows.allSatisfy { $0.passed && $0.status == "passed" }
                && evidence.rows.map(\.id) == model.caseIDs(for: selection.axes)
            report.models.append(evidence)
            attach(evidence, name: "physical-capability-\(model.rawValue)-complete")
            for row in evidence.rows {
                try LocalEvaluationRecord(schemaVersion: 1, runID: UUID(), model: evidence.displayName,
                    packageFingerprint: evidence.packageFingerprint, sourceRevision: evaluationSource.revision,
                    sourceFingerprint: evaluationSource.fingerprint, task: row.id,
                    passed: row.passed && evidence.failure == nil && evidence.unloaded,
                    durationSeconds: row.elapsedSeconds, toolCalls: 0, failedToolCalls: 0,
                    failureReason: row.failure ?? evidence.failure ?? (!evidence.unloaded ? "model-unload-incomplete" : row.passed ? nil : row.status),
                    evidence: ["physical-capability-\(model.rawValue)-complete.json"])
                    .write(to: temporary.appendingPathComponent("\(model.rawValue)-\(row.id)-evaluation.json"))
            }
            XCTAssertTrue(evidence.passed, "\(model.rawValue): \(evidence.failure ?? evidence.rows.filter { !$0.passed }.map(\.id).joined(separator: ","))")
        }
        report.completed = report.models.count == selection.models.count
        report.passed = report.completed && report.models.allSatisfy(\.passed)
        XCTAssertTrue(report.passed, "Selected physical matrix is incomplete or failed; inspect JSON attachments")
    }

    @MainActor
    private func runCase(
        _ initial: MatrixCaseEvidence, setting: MatrixSetting, engine: LLMEngine,
        provider: ModelRuntimeProvider, inspection: ModelPackageInspection, fixtures: MatrixFixtures
    ) async -> MatrixCaseEvidence {
        var row = initial
        row.evidenceKind = "physical-runtime-generation"
        let caseSeconds = row.axis == .video ? MatrixLimits.videoCaseSeconds : MatrixLimits.caseSeconds
        row.deadlineSeconds = caseSeconds
        row.templateContext = ThinkingModePolicy.runtimeAdditionalContext(
            thinkingEnabled: setting.thinkingEnabled, reasoningStrength: setting.strength,
            supportsReasoningEffort: provider.supportsTemplateReasoningEffort,
            declaredReasoningStrengths: provider.declaredReasoningStrengths,
            declaresThinkingSwitch: provider.templateDeclaresThinkingSwitch
        )?.mapValues { String(describing: $0) } ?? [:]
        row.reasoningRoute = provider.format == .gguf ? "GGUFPromptOptions.reasoningStrength"
            : provider.supportsTemplateReasoningEffort ? "MLX-template-additionalContext" : "MLX-enable_thinking"
        engine.invalidateAllSessions()
        let capture = MatrixCapture()
        let start = Date()
        let axis = row.axis
        let worker = Task { @MainActor in
            try await self.generate(
                axis: axis, setting: setting, engine: engine, provider: provider,
                fixtures: fixtures, capture: capture
            )
        }
        let deadline = Task { @MainActor in
            do { try await Task.sleep(for: .seconds(caseSeconds)) }
            catch { return }
            capture.timedOut = true
            worker.cancel()
        }
        do {
            try await worker.value
        } catch {
            row.failure = MatrixFailure.safeCode(error)
        }
        deadline.cancel()
        await engine.generationFinished()
        row.mediaPreparation = await engine.mediaSafetySummary()
        engine.invalidateAllSessions()
        row.elapsedSeconds = Date().timeIntervalSince(start)
        row.promptTokens = capture.promptTokens
        row.generatedTokens = capture.generatedTokens
        row.completionInfoCount = capture.infoCount
        row.stopReason = capture.stopReason
        row.rawOutputBytes = capture.raw.utf8.count
        row.rawOutputSHA256 = MatrixFixtures.digest(Data(capture.raw.utf8))
        row.sampledVideoFrames = capture.videoFrames
        var display = provider.format == .gguf
            ? GGUFOutputNormalizer.displayText(from: capture.raw, thinkingEnabled: setting.thinkingEnabled)
            : MLXOutputNormalizer.sanitizedText(capture.raw)
        if provider.format == .mlx {
            display = MLXAgentThinkingPresentationPolicy.presentedChunk(
                display, messageIsEmpty: true, presentationThinkingEnabled: setting.thinkingEnabled,
                preOpensThinking: inspection.preOpensThinking
            )
        }
        let parsed = ThinkingParser.parse(display)
        row.thinkingBytes = parsed.thinking?.utf8.count ?? 0
        row.thinkingFinished = parsed.isThinkingFinished
        row.finalAnswer = AgentToolbox.boundedUTF8(parsed.answer, maximumBytes: 1_024)
        if capture.timedOut || row.elapsedSeconds > Double(caseSeconds) {
            row.failure = "case-deadline"
        } else if row.failure == nil {
            if capture.infoCount != 1 || capture.generatedTokens < 1 || capture.promptTokens < 1 {
                row.failure = "missing-or-invalid-completion-info"
            } else if capture.stopReason != "stop" {
                row.failure = "nonterminal-or-length-stop"
            } else if !parsed.isThinkingFinished {
                row.failure = "unfinished-thinking"
            } else if !setting.thinkingEnabled && row.thinkingBytes > 0 {
                row.failure = "thinking-off-produced-reasoning"
            } else if row.axis == .video && provider.format == .mlx,
                      row.mediaPreparation?.outcome != "prepared"
                        || row.mediaPreparation?.videoSourceCount != 1
                        || row.mediaPreparation?.qwenGridGuardApplied != true
                        || row.mediaPreparation?.preparedVideoGrids.isEmpty != false {
                row.failure = "missing-production-bounded-video-proof"
            } else if !row.axis.accepts(parsed.answer) {
                row.failure = "final-semantic-or-format-mismatch"
            }
        }
        row.passed = row.failure == nil
        row.status = row.passed ? "passed" : "failed"
        return row
    }

    @MainActor
    private func generate(
        axis: MatrixAxis, setting: MatrixSetting, engine: LLMEngine,
        provider: ModelRuntimeProvider, fixtures: MatrixFixtures, capture: MatrixCapture
    ) async throws {
        let instructions = "You are evaluating a synthetic local fixture. Give only the requested final JSON, without Markdown or commentary."
            + ThinkingModePolicy.responseInstruction(thinkingEnabled: setting.thinkingEnabled)
        if provider.format == .mlx {
            let thread = ChatThread(systemPrompt: instructions)
            guard let session = engine.chatSession(
                for: thread.runtimeDescriptor, history: [], thinkingEnabled: setting.thinkingEnabled,
                reasoningStrength: setting.strength, instructions: instructions
            )?.session else { throw MatrixFailure("missing-mlx-session") }
            defer { engine.invalidateSession(for: thread.runtimeDescriptor) }
            // Use the same architecture-specific language prefill policy as
            // ChatController. This is parity, not a vision-allocation guard.
            session.generateParameters = engine.parametersApplyingRuntimePrefillPolicy(
                GenerateParameters(maxTokens: MatrixLimits.outputTokens, temperature: 0)
            )
            try engine.beginGenerating(session: session)
            for try await event in session.streamDetails(
                to: axis.prompt,
                images: axis == .vision ? [.url(fixtures.image)] : [],
                videos: axis == .video ? [.url(fixtures.video)] : []
            ) {
                try Task.checkCancellation()
                switch event {
                case .chunk(let chunk): try capture.append(chunk)
                case .info(let info):
                    capture.infoCount += 1
                    capture.promptTokens = info.promptTokenCount
                    capture.generatedTokens = info.generationTokenCount
                    capture.stopReason = String(describing: info.stopReason)
                case .toolCall: throw MatrixFailure("unexpected-tool-call")
                }
            }
            await session.synchronize()
        } else {
            var prompt = axis.prompt
            var frames: [Data] = []
            if axis == .video {
                let extracted = try await GGUFVideoFrameExtractor.extract(from: [fixtures.video])
                guard extracted.sourceVideoCount == 1, extracted.frameData.count == 3 else {
                    throw MatrixFailure("ordered-video-extraction-count")
                }
                // Test the actual production extractor's outputs, not only its
                // requested timestamps; tolerant AV seeking must retain order.
                guard try extracted.frameData.map(MatrixFixtures.centralColor) == ["red", "green", "blue"] else {
                    throw MatrixFailure("ordered-video-extraction-content")
                }
                frames = extracted.frameData
                capture.videoFrames = frames.count
                prompt += "\n\n[Local video preprocessing]\nLLMmini uniformly sampled \(frames.count) ordered frames from 1 attached video file(s). Interpret them in attachment order as a temporal sequence."
            }
            let messages = [
                GGUFChatMessage(role: "system", content: instructions),
                GGUFChatMessage(role: "user", content: prompt,
                    mediaPaths: axis == .vision ? [fixtures.image.path] : [], mediaData: frames),
            ]
            let preflight = try await engine.preflightGGUFContext(
                messages: messages, maximumOutputTokens: MatrixLimits.outputTokens,
                reasoningStrength: setting.strength
            )
            guard let preflight, preflight > 0 else { throw MatrixFailure("missing-gguf-preflight") }
            let stream = try engine.ggufStream(
                messages: messages, temperature: 0, topP: 1,
                maximumOutputTokens: MatrixLimits.outputTokens, reasoningStrength: setting.strength
            )
            for try await event in stream {
                try Task.checkCancellation()
                switch event {
                case .chunk(let chunk): try capture.append(chunk)
                case .progress: break
                case .info(let info):
                    capture.infoCount += 1
                    capture.promptTokens = info.promptTokenCount
                    capture.generatedTokens = info.generationTokenCount
                    switch info.stopReason {
                    case .stop: capture.stopReason = "stop"
                    case .length: capture.stopReason = "length"
                    }
                }
            }
        }
    }

    private func attach<T: Encodable>(_ value: T, name: String) {
        do {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(value)
            if let evidenceDirectory {
                try data.write(to: evidenceDirectory.appendingPathComponent(name + ".json"), options: .atomic)
            }
            let attachment = XCTAttachment(data: data, uniformTypeIdentifier: "public.json")
            attachment.name = name
            attachment.lifetime = .keepAlways
            add(attachment)
        } catch {
            XCTFail("Could not encode physical matrix evidence")
        }
    }
}

private enum MatrixLimits {
    static let outputTokens = 2_048
    static let outputBytes = 65_536
    static let caseSeconds = 240
    // The same bounded 15-second clip produces >15k native MLX prompt tokens.
    // Keep a finite, predeclared larger video budget for the 27B model; this
    // changes no semantic oracle, output cap or normal-stop requirement.
    static let videoCaseSeconds = 900
}

private struct MatrixFailure: Error {
    let code: String
    init(_ code: String) { self.code = code }
    static func safeCode(_ error: Error) -> String {
        if let failure = error as? Self { return failure.code }
        if error is CancellationError { return "cancelled" }
        // Do not put localized errors (which often contain private paths) in evidence.
        return "runtime-error-\((error as NSError).code)"
    }
}

private enum MatrixAxis: String, CaseIterable, Codable, Sendable {
    case reasoning, vision, video
    var prompt: String {
        switch self {
        case .reasoning:
            "Calculate (17 times 3) minus (9 times 2). Return only a JSON object with one integer field named answer."
        case .vision:
            "Inspect the attached image. Identify the color and shape of the left object and of the right object. Return only a JSON object with exactly two string fields named left and right; each value is the lowercase color followed by a space and shape."
        case .video:
            "Inspect the attached video. It has three consecutive solid-color phases. Identify their colors in chronological order, counting each phase once, not each sampled frame. Return only a JSON object with one field named sequence containing an array of three lowercase color names."
        }
    }
    func accepts(_ answer: String) -> Bool {
        guard answer.utf8.count <= 1_024,
              let value = try? JSONSerialization.jsonObject(with: Data(answer.utf8)) as? [String: Any]
        else { return false }
        switch self {
        case .reasoning:
            guard Set(value.keys) == ["answer"], let number = value["answer"] as? NSNumber,
                  CFGetTypeID(number) != CFBooleanGetTypeID() else { return false }
            return number.doubleValue == 33
        case .vision:
            return Set(value.keys) == ["left", "right"]
                && value["left"] as? String == "blue circle"
                && value["right"] as? String == "red square"
        case .video:
            return Set(value.keys) == ["sequence"]
                && value["sequence"] as? [String] == ["red", "green", "blue"]
        }
    }
}

private struct MatrixSetting: Equatable, Encodable, Sendable {
    let id: String
    let thinkingEnabled: Bool
    let strength: ReasoningStrength
    static let off = Self(id: "off", thinkingEnabled: false, strength: .none)
    static let on = Self(id: "on", thinkingEnabled: true, strength: .high)
    static func level(_ strength: ReasoningStrength) -> Self {
        strength == .none ? .off : Self(id: strength.rawValue, thinkingEnabled: true, strength: strength)
    }
    static func selectable(for provider: ModelRuntimeProvider) -> [Self] {
        if provider.supportsReasoningStrengthSelection {
            return provider.selectableReasoningStrengths.map(level)
        }
        return provider.capabilities.thinkingControl == .declared ? [.off, .on] : []
    }
}

private enum MatrixModel: String, CaseIterable, Sendable {
    case agents, muse, nemotron, ornith, qwen
    var displayName: String {
        switch self {
        case .agents: "Agents-A1-4B"
        case .muse: "Muse-Glimmer-30B-GGUF"
        case .nemotron: "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-4bit"
        case .ornith: "Ornith-1.5-9B-MLX-4bit"
        case .qwen: "Qwen3.8-27B-4bit"
        }
    }
    var packageFormat: ModelPackageFormat { self == .muse ? .gguf : .mlxSafetensors }
    var supportsMedia: Bool { self == .agents || self == .muse || self == .qwen }
    var settings: [MatrixSetting] {
        switch self {
        case .agents, .nemotron, .ornith: [.off, .on]
        case .muse: [ReasoningStrength.low, .medium, .high, .xhigh].map(MatrixSetting.level)
        case .qwen: [ReasoningStrength.none, .low, .medium, .xhigh].map(MatrixSetting.level)
        }
    }
    func caseIDs(for axes: [MatrixAxis]) -> [String] {
        axes.flatMap { axis in
            axis == .reasoning ? settings.map { "reasoning.\($0.id)" } : [axis.rawValue]
        }
    }
    func packageURL(environment: [String: String]) throws -> URL {
        let key = "LLMINI_MATRIX_\(rawValue.uppercased())_PACKAGE"
        let selection: URL
        if let configured = environment[key] {
            guard configured.hasPrefix("/"), !configured.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                throw MatrixFailure("invalid-explicit-package-path")
            }
            selection = URL(fileURLWithPath: configured)
        } else {
            selection = try PhysicalTestPaths.package(named: displayName, environment: environment)
        }
        let root = try ModelSourceSelection.catalogRoot(for: selection)
        guard root.lastPathComponent == displayName else { throw MatrixFailure("wrong-selected-package-name") }
        return root
    }
}

private struct MatrixSelection {
    let models: [MatrixModel]
    let axes: [MatrixAxis]
    static func parse(_ environment: [String: String]) throws -> Self? {
        guard let optIn = environment["LLMINI_PHYSICAL_CAPABILITY_MATRIX"] else { return nil }
        guard optIn == "1", environment["LLMINI_MATRIX_EXCLUSIVE_HOST"] == "1" else {
            throw MatrixFailure("invalid-opt-in-or-missing-exclusive-host-confirmation")
        }
        func select<T: RawRepresentable>(_ raw: String?, all: [T]) throws -> [T] where T.RawValue == String {
            guard let raw else { return all }
            let names = raw.components(separatedBy: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            let allowed = Dictionary(uniqueKeysWithValues: all.map { ($0.rawValue, $0) })
            guard !names.isEmpty, Set(names).count == names.count,
                  names.allSatisfy({ allowed[$0] != nil }) else { throw MatrixFailure("unknown-or-duplicate-selection") }
            return names.compactMap { allowed[$0] }
        }
        return Self(
            models: try select(environment["LLMINI_MATRIX_MODELS"], all: MatrixModel.allCases),
            axes: try select(environment["LLMINI_MATRIX_CASES"], all: MatrixAxis.allCases)
        )
    }
}

private struct MatrixReport: Encodable {
    let schemaVersion = 1
    let evidenceKind = "physical-runtime-harness-not-installed-ui"
    let createdAt = ISO8601DateFormatter().string(from: Date())
    let sourceBuild = Bundle.main.object(forInfoDictionaryKey: "CFBundleVersion") as? String ?? "unknown"
    let selectedModels: [String]
    let selectedAxes: [String]
    let fixtureDirectory: String
    let imageSHA256: String
    let videoSHA256: String
    let outputTokenLimit = MatrixLimits.outputTokens
    let caseDeadlineSeconds = MatrixLimits.caseSeconds
    let videoCaseDeadlineSeconds = MatrixLimits.videoCaseSeconds
    let imageFixture = "384x256 white; blue circle left; red square right"
    let videoFixture = "256x256; 15 seconds; 1 fps; red 0..<5s, green 5..<10s, blue 10..<15s"
    var models: [MatrixModelEvidence] = []
    var completed = false
    var passed = false
}

private struct MatrixModelEvidence: Encodable {
    let modelID: String
    let displayName: String
    var architecture: String?
    var packageBytes: Int64?
    var packageFingerprint: String?
    var capabilities: ModelCapabilities?
    var runtime: String?
    var runtimeSettings: [String] = []
    var rows: [MatrixCaseEvidence]
    var unloaded = false
    var failure: String?
    var passed = false
    init(model: MatrixModel, axes: [MatrixAxis]) {
        modelID = model.rawValue
        displayName = model.displayName
        rows = axes.flatMap { axis in
            let settings = axis == .reasoning ? model.settings : [model.settings[0]]
            return settings.map { setting in
                MatrixCaseEvidence(id: axis == .reasoning ? "reasoning.\(setting.id)" : axis.rawValue,
                    axis: axis, setting: setting)
            }
        }
    }
}

private struct MatrixCaseEvidence: Encodable {
    let id: String
    let axis: MatrixAxis
    let setting: MatrixSetting
    var evidenceKind = "not-run"
    var capability: String?
    var mediaEnabled: Bool?
    var status = "not-run"
    var passed = false
    var failure: String?
    var reasoningRoute: String?
    var templateContext: [String: String] = [:]
    var elapsedSeconds: Double = 0
    var deadlineSeconds: Int?
    var promptTokens = 0
    var generatedTokens = 0
    var completionInfoCount = 0
    var stopReason: String?
    var rawOutputBytes = 0
    var rawOutputSHA256: String?
    var finalAnswer: String?
    var thinkingBytes = 0
    var thinkingFinished = false
    // GGUF exposes exact extracted images. MLX still receives the original URL
    // at ChatSession; its shared processor records supplied frames AND actual
    // padded grids separately, without claiming every supplied frame was used.
    var sampledVideoFrames: Int?
    var mediaPreparation: MLXMediaSafetySummary?
}

@MainActor
private final class MatrixCapture {
    var raw = ""
    var infoCount = 0
    var promptTokens = 0
    var generatedTokens = 0
    var stopReason: String?
    var videoFrames: Int?
    var timedOut = false
    func append(_ chunk: String) throws {
        guard raw.utf8.count + chunk.utf8.count <= MatrixLimits.outputBytes else {
            throw MatrixFailure("output-byte-budget")
        }
        raw += chunk
    }
}

private enum MatrixBoundedVideoCaptureSignal: Error { case captured }

/// Deliberately has no model/tokenizer and cannot return prepared model input.
private final class MatrixBoundedVideoCaptureProcessor: UserInputProcessor, @unchecked Sendable {
    private let lock = NSLock()
    private var capturedInput: UserInput?
    private var calls = 0

    var input: UserInput? {
        lock.lock()
        defer { lock.unlock() }
        return capturedInput
    }

    var callCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return calls
    }

    private func capture(_ input: UserInput) {
        lock.lock()
        defer { lock.unlock() }
        capturedInput = input
        calls += 1
    }

    func prepare(input: UserInput) async throws -> LMInput {
        capture(input)
        throw MatrixBoundedVideoCaptureSignal.captured
    }
}

private struct MatrixFixtures: Sendable {
    let image: URL
    let video: URL
    let imageSHA256: String
    let videoSHA256: String

    static func digest(_ data: Data) -> String { SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined() }

    static func make(in directory: URL) async throws -> Self {
        let imageURL = directory.appendingPathComponent("shapes.png")
        let videoURL = directory.appendingPathComponent("phases.mov")
        guard let context = CGContext(data: nil, width: 384, height: 256, bitsPerComponent: 8,
            bytesPerRow: 384 * 4, space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { throw MatrixFailure("image-context") }
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 384, height: 256))
        context.setFillColor(CGColor(red: 0, green: 0, blue: 1, alpha: 1))
        context.fillEllipse(in: CGRect(x: 32, y: 64, width: 128, height: 128))
        context.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1))
        context.fill(CGRect(x: 224, y: 64, width: 128, height: 128))
        guard let image = context.makeImage(), let destination = CGImageDestinationCreateWithURL(
            imageURL as CFURL, UTType.png.identifier as CFString, 1, nil
        ) else { throw MatrixFailure("image-encoding") }
        CGImageDestinationAddImage(destination, image, nil)
        guard CGImageDestinationFinalize(destination) else { throw MatrixFailure("image-finalize") }
        try await writeVideo(to: videoURL)
        let imageData = try Data(contentsOf: imageURL)
        let videoData = try Data(contentsOf: videoURL)
        guard imageData.count < 1_000_000, videoData.count < 5_000_000 else { throw MatrixFailure("fixture-byte-budget") }
        let asset = AVURLAsset(url: videoURL)
        let duration = try await asset.load(.duration).seconds
        guard abs(duration - 15) < 0.05,
              GGUFVideoFrameExtractor.frameCounts(for: [duration]) == [3] else {
            throw MatrixFailure("fixture-duration")
        }
        return Self(image: imageURL, video: videoURL,
            imageSHA256: digest(imageData), videoSHA256: digest(videoData))
    }

    static func writeVideo(to url: URL) async throws {
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.jpeg, AVVideoWidthKey: 256, AVVideoHeightKey: 256,
            // Motion JPEG uses the 601 YCbCr matrix. Leaving these tags absent
            // let AV decode green as [68,251,0] on the acceptance host. Tag the
            // conversion rather than weakening the strict primary-color oracle.
            AVVideoColorPropertiesKey: [
                AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_601_4,
            ],
        ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: 256, kCVPixelBufferHeightKey as String: 256,
            ])
        guard writer.canAdd(input) else { throw MatrixFailure("video-input") }
        writer.add(input)
        guard writer.startWriting() else { throw MatrixFailure("video-start") }
        writer.startSession(atSourceTime: .zero)
        for second in 0..<15 {
            var pixelBuffer: CVPixelBuffer?
            guard CVPixelBufferCreate(kCFAllocatorDefault, 256, 256, kCVPixelFormatType_32BGRA,
                nil, &pixelBuffer) == kCVReturnSuccess, let pixelBuffer else { throw MatrixFailure("video-pixel-buffer") }
            guard CVPixelBufferLockBaseAddress(pixelBuffer, []) == kCVReturnSuccess else { throw MatrixFailure("video-buffer-lock") }
            let bytes = CVPixelBufferGetBaseAddress(pixelBuffer)?.assumingMemoryBound(to: UInt8.self)
            guard let bytes else {
                CVPixelBufferUnlockBaseAddress(pixelBuffer, [])
                throw MatrixFailure("video-buffer-address")
            }
            let stride = CVPixelBufferGetBytesPerRow(pixelBuffer)
            // BGRA pixels: exact, saturated colors with no text/metadata oracle.
            for y in 0..<256 {
                for x in 0..<256 {
                    let offset = y * stride + x * 4
                    bytes[offset] = second >= 10 ? 255 : 0
                    bytes[offset + 1] = (5..<10).contains(second) ? 255 : 0
                    bytes[offset + 2] = second < 5 ? 255 : 0
                    bytes[offset + 3] = 255
                }
            }
            CVPixelBufferUnlockBaseAddress(pixelBuffer, [])
            let readyDeadline = Date().addingTimeInterval(5)
            while !input.isReadyForMoreMediaData {
                guard writer.status == .writing, Date() < readyDeadline else { throw MatrixFailure("video-writer-backpressure") }
                try await Task.sleep(for: .milliseconds(10))
            }
            guard adaptor.append(pixelBuffer, withPresentationTime: CMTime(value: CMTimeValue(second), timescale: 1)) else {
                throw MatrixFailure("video-append")
            }
        }
        writer.endSession(atSourceTime: CMTime(value: 15, timescale: 1))
        input.markAsFinished()
        await writer.finishWriting()
        guard writer.status == .completed else { throw MatrixFailure("video-finish") }
    }

    static func centralColor(_ data: Data) throws -> String {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw MatrixFailure("frame-decode") }
        return try centralColor(image)
    }

    static func centralColor(_ image: CIImage) throws -> String {
        let extent = image.extent
        guard !extent.isNull, !extent.isInfinite,
              extent.width.isFinite, extent.height.isFinite,
              extent.width >= 1, extent.height >= 1 else { throw MatrixFailure("frame-ci-extent") }
        let sample = CGRect(x: floor(extent.midX), y: floor(extent.midY), width: 1, height: 1)
        let renderer = CIContext(options: [.useSoftwareRenderer: true])
        guard let colorSpace = CGColorSpace(name: CGColorSpace.sRGB),
              let rendered = renderer.createCGImage(image, from: sample, format: .RGBA8, colorSpace: colorSpace)
        else { throw MatrixFailure("frame-ci-render") }
        return try centralColor(rendered)
    }

    private static func centralColor(_ image: CGImage) throws -> String {
        var pixel: [UInt8] = [0, 0, 0, 0]
        let drawn = pixel.withUnsafeMutableBytes { bytes -> Bool in
            guard let context = CGContext(data: bytes.baseAddress, width: 1, height: 1,
                bitsPerComponent: 8, bytesPerRow: 4, space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: 1, height: 1))
            return true
        }
        guard drawn, let largest = pixel.prefix(3).max(), largest > 200,
              pixel.prefix(3).filter({ $0 > 50 }).count == 1,
              let channel = pixel.prefix(3).firstIndex(of: largest) else { throw MatrixFailure("frame-not-solid-primary") }
        return ["red", "green", "blue"][channel]
    }
}
