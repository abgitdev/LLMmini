@preconcurrency import AVFoundation
import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN
import XCTest
@testable import LLMini

private final class MediaSafetyProcessorSpy: UserInputProcessor, @unchecked Sendable {
    private let lock = NSLock()
    private var captured: UserInput?
    private var calls = 0
    let reply: @Sendable (UserInput) throws -> LMInput

    init(reply: @escaping @Sendable (UserInput) throws -> LMInput = { _ in LMInput(tokens: MLXArray([1])) }) {
        self.reply = reply
    }
    private func record(_ input: UserInput) {
        lock.lock(); defer { lock.unlock() }
        captured = input
        calls += 1
    }
    var input: UserInput? {
        lock.lock(); defer { lock.unlock() }
        return captured
    }
    var callCount: Int {
        lock.lock(); defer { lock.unlock() }
        return calls
    }
    func prepare(input: UserInput) async throws -> LMInput {
        record(input)
        return try reply(input)
    }
}

private final class MediaSafetyNoGenerationModel: Module, LanguageModel {
    func prepare(_ input: LMInput, cache: [KVCache], state: LMOutput.State?, windowSize: Int?) throws -> PrepareResult {
        XCTFail("Media safety fixtures must stop before inference")
        throw CancellationError()
    }
    func callAsFunction(_ input: MLXArray, cache: [KVCache]?) -> MLXArray {
        XCTFail("Media safety fixtures must never decode")
        return input
    }
    func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
}

private struct MediaSafetyNoGenerationTokenizer: MLXLMCommon.Tokenizer {
    let bosToken: String? = nil
    let eosToken: String? = nil
    let unknownToken: String? = nil
    func encode(text: String, addSpecialTokens: Bool) -> [Int] { [] }
    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    func applyChatTemplate(messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
                           additionalContext: [String: any Sendable]?) throws -> [Int] {
        XCTFail("Media safety fixtures must not tokenize")
        throw CancellationError()
    }
}

final class MLXMediaSafetyTests: XCTestCase {
    private var geometry: MLXQwenMediaGeometry {
        .init(patchSize: 16, mergeSize: 2, temporalPatchSize: 2,
              minimumPixels: 65_536, maximumPixels: 16_777_216, attentionHeads: 16)
    }

    func testPolicyLimitsAreBoundedAndVersioned() throws {
        try MLXMediaSafetyPolicy.standard.validate()
        for policy in [MLXMediaSafetyPolicy(maximumVideoFrames: 0),
                       .init(maximumVideoFrames: 13), .init(maximumVideoEdge: 385),
                       .init(maximumVisionPatches: 6_145)] {
            XCTAssertThrowsError(try policy.validate())
        }
        XCTAssertNotEqual(MLXMediaSafetyPolicy.standard.identifier,
                          MLXMediaSafetyPolicy(maximumVideoFrames: 6).identifier)
        XCTAssertTrue(MLXQwenMediaGeometry.supports(architecture: "qwen3_5"))
        XCTAssertFalse(MLXQwenMediaGeometry.supports(architecture: "model-display-name"))
    }

    func testFrameBudgetIsAggregateAndNeverDropsAnEntireClip() {
        let counts = BoundedMLXMediaProcessor.frameCounts(
            sources: [(20, nil), (20, nil), (20, nil)], maximum: 12)
        XCTAssertEqual(counts, [4, 4, 4])
        XCTAssertEqual(counts.reduce(0, +), 12)
        XCTAssertEqual(BoundedMLXMediaProcessor.frameCounts(sources: [(0, 1), (20, 100)], maximum: 12), [1, 11])
        XCTAssertTrue(BoundedMLXMediaProcessor.frameCounts(sources: [(.nan, nil)], maximum: 12).isEmpty)
        XCTAssertTrue(BoundedMLXMediaProcessor.frameCounts(sources: [(1, 0)], maximum: 12).isEmpty)
        XCTAssertTrue(BoundedMLXMediaProcessor.frameCounts(sources: Array(repeating: (1, nil), count: 13), maximum: 12).isEmpty)
    }

    func testNativeFramesAreBoundedOrderedAndStartAtZero() async throws {
        let spy = MediaSafetyProcessorSpy()
        let wrapper = BoundedMLXMediaProcessor(base: spy)
        _ = try await wrapper.prepare(input: UserInput(prompt: "Keep sequence", videos: [
            frames(count: 60, size: CGSize(width: 3_840, height: 2_160), start: 10, step: 0.5),
        ]))
        let prepared = try XCTUnwrap(spy.input)
        let extracted = try frameValues(prepared.videos[0])
        XCTAssertEqual(extracted.count, 12)
        XCTAssertEqual(extracted.first?.timeStamp.seconds, 0)
        XCTAssertEqual(extracted.last?.timeStamp.seconds, 29.5)
        XCTAssertTrue(zip(extracted, extracted.dropFirst()).allSatisfy { pair in
            pair.0.timeStamp.seconds <= pair.1.timeStamp.seconds
        })
        XCTAssertTrue(extracted.allSatisfy { max($0.frame.extent.width, $0.frame.extent.height) <= 384 })
        XCTAssertEqual(wrapper.readOnlySummary?.suppliedVideoFrameCounts, [12])
        XCTAssertFalse(try XCTUnwrap(wrapper.readOnlySummary).qwenGridGuardApplied)
    }

    func testChatAndFlattenedMediaStayConsistentWithoutRewritingTextOrTools() async throws {
        let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("file.txt")]), id: "call-id")
        let messages: [Chat.Message] = [
            .system("Private system text"),
            .user("First clip", images: [.ciImage(image(width: 800, height: 400))],
                  videos: [frames(count: 20, start: 50, step: 0.5)], audios: [.url(URL(fileURLWithPath: "/unread/audio.wav"))]),
            .assistant("Tool preface", toolCalls: [call]),
            .tool("Tool result", id: "call-id"),
            .user("Second clip", videos: [frames(count: 20, start: 100, step: 0.5)]),
        ]
        var input = UserInput(chat: messages,
                              processing: .init(resize: CGSize(width: 1_024, height: 1_024), minPixels: 1, maxPixels: 100_000),
                              tools: [["name": "untouched"]], additionalContext: ["enable_thinking": false])
        input.videos = [.url(URL(string: "https://invalid.example/must-not-read.mp4")!)]
        let spy = MediaSafetyProcessorSpy()
        let wrapper = BoundedMLXMediaProcessor(base: spy)
        _ = try await wrapper.prepare(input: input)
        let received = try XCTUnwrap(spy.input)
        guard case .chat(let chat) = received.prompt else { return XCTFail("Structured chat was lost") }
        XCTAssertEqual(chat.map(\.content), messages.map(\.content))
        XCTAssertEqual(chat.map { $0.role.rawValue }, messages.map { $0.role.rawValue })
        XCTAssertEqual(chat.map { $0.videos.count }, [0, 1, 0, 0, 1])
        XCTAssertEqual(received.videos.count, 2)
        XCTAssertEqual(try received.videos.map { try frameValues($0).count }, [6, 6])
        XCTAssertEqual(received.audios.count, 1)
        XCTAssertEqual(chat[1].audios.count, 1)
        let raw = DefaultMessageGenerator().generate(messages: chat)
        XCTAssertEqual(raw[3]["tool_call_id"] as? String, "call-id")
        XCTAssertNotNil(raw[2]["tool_calls"])
        XCTAssertEqual(received.tools?.first?["name"] as? String, "untouched")
        XCTAssertEqual(received.additionalContext?["enable_thinking"] as? Bool, false)
        XCTAssertNil(received.processing.resize)
        XCTAssertEqual(received.processing.minPixels, 1)
        XCTAssertEqual(received.processing.maxPixels, 100_000)
        XCTAssertEqual(try received.images[0].asCIImage().extent.size, CGSize(width: 800, height: 400))
        XCTAssertEqual(try chat[1].images[0].asCIImage().extent.size, CGSize(width: 800, height: 400))
        XCTAssertTrue(try received.videos.flatMap { try frameValues($0) }.allSatisfy { $0.frame.extent.width <= 384 })
    }

    func testTextAndRawMessagePromptsRetainStandaloneVideoBindings() async throws {
        for prompt in [UserInput.Prompt.text("Raw text"), .messages([["role": "user", "content": "Raw dictionaries"]])] {
            let spy = MediaSafetyProcessorSpy()
            _ = try await BoundedMLXMediaProcessor(base: spy).prepare(input: UserInput(
                prompt: prompt, videos: [frames(count: 20)]))
            let received = try XCTUnwrap(spy.input)
            XCTAssertEqual(received.prompt.description, prompt.description)
            XCTAssertEqual(try frameValues(received.videos[0]).count, 12)
        }
    }

    func testInvalidVideoInputsFailBeforeUnderlyingProcessor() async throws {
        let invalid: [UserInput.Video] = [
            .frames([]),
            .frames([.init(frame: image(), timeStamp: .invalid)]),
            .frames([.init(frame: CIImage(color: .red), timeStamp: .zero)]),
            .frames([.init(frame: image(), timeStamp: CMTime(seconds: 2, preferredTimescale: 600)),
                     .init(frame: image(), timeStamp: CMTime(seconds: 1, preferredTimescale: 600))]),
            .url(URL(string: "https://invalid.example/video.mp4")!),
            .avAsset(AVURLAsset(url: URL(string: "https://invalid.example/video.mp4")!)),
            .avAsset(AVMutableComposition()),
            frames(count: 2, step: 61),
        ]
        for video in invalid {
            let spy = MediaSafetyProcessorSpy()
            await assertFails { _ = try await BoundedMLXMediaProcessor(base: spy).prepare(input: UserInput(prompt: "x", videos: [video])) }
            XCTAssertEqual(spy.callCount, 0)
        }
    }

    func testHistoricalVideoAggregateFailsBeforeDecodeOrProcessor() async throws {
        for videos in [Array(repeating: frames(count: 1), count: 13),
                       [frames(count: 2, step: 31), frames(count: 2, step: 31)]] {
            let spy = MediaSafetyProcessorSpy()
            await assertFails { _ = try await BoundedMLXMediaProcessor(base: spy).prepare(input: UserInput(
                chat: videos.map { .user("retained", videos: [$0]) })) }
            XCTAssertEqual(spy.callCount, 0)
        }
    }

    func testLargeMOVContainerUsesBoundedFramesInMLXAndGGUF() async throws {
        let directory = try makeVideoFixtureDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("large-container.mov")
        try await writeVideo(to: url, duration: 10)
        // A valid QuickTime free atom changes source size without allocating
        // hundreds of MiB or changing the actual encoded video samples.
        try extendMOVWithSparseFreeAtom(at: url, totalBytes: 512 * 1_048_576)
        let validation = try await AttachmentPolicy.validationError(images: [], videos: [url], documents: [])
        XCTAssertNil(validation)

        for video in [UserInput.Video.url(url), .avAsset(AVURLAsset(url: url))] {
            let spy = MediaSafetyProcessorSpy { _ in Self.prepared(videos: [THW(6, 24, 24)]) }
            let wrapper = BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry)
            _ = try await wrapper.prepare(input: UserInput(prompt: "Inspect the clip", videos: [video]))
            let received = try XCTUnwrap(spy.input)
            let samples = try frameValues(try XCTUnwrap(received.videos.first))
            XCTAssertEqual(samples.count, 12)
            XCTAssertTrue(samples.allSatisfy { max($0.frame.extent.width, $0.frame.extent.height) <= 384 })
            XCTAssertEqual(wrapper.readOnlySummary?.preparedVisionPatches, 3_456)
            XCTAssertEqual(wrapper.readOnlySummary?.outcome, "prepared")
        }

        let gguf = try await GGUFVideoFrameExtractor.extract(from: [url])
        XCTAssertEqual(gguf.sourceVideoCount, 1)
        XCTAssertFalse(gguf.frameData.isEmpty)
        XCTAssertLessThanOrEqual(gguf.frameData.count, GGUFVideoFrameExtractor.maximumFramesPerVideo)
        for data in gguf.frameData {
            let sample = try XCTUnwrap(CIImage(data: data))
            XCTAssertLessThanOrEqual(max(sample.extent.width, sample.extent.height),
                                     CGFloat(GGUFVideoFrameExtractor.maximumPixelDimension))
        }
    }

    @MainActor
    func testCancelledAttachmentValidationDoesNotAdmitTheDraft() async {
        let task = Task { @MainActor in
            try await AttachmentPolicy.validationError(images: [], videos: [], documents: [])
        }
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("Cancelled validation admitted attachments")
        } catch is CancellationError {
        } catch {
            XCTFail("Unexpected validation error: \(error)")
        }
    }

    func testVideoContainerOver512MiBIsRejectedByComposerAndBothExtractors() async throws {
        let directory = try makeVideoFixtureDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("oversized-container.mov")
        try await writeVideo(to: url, duration: 10)
        try extendMOVWithSparseFreeAtom(at: url, totalBytes: 512 * 1_048_576 + 1)
        let validation = try await AttachmentPolicy.validationError(images: [], videos: [url], documents: [])
        let error = try XCTUnwrap(validation)
        XCTAssertTrue(error.contains("512"))
        for video in [UserInput.Video.url(url), .avAsset(AVURLAsset(url: url))] {
            let spy = MediaSafetyProcessorSpy()
            await assertFails(.localMediaRequired) {
                _ = try await BoundedMLXMediaProcessor(base: spy).prepare(input: UserInput(prompt: "x", videos: [video]))
            }
            XCTAssertEqual(spy.callCount, 0)
        }
        do {
            _ = try await GGUFVideoFrameExtractor.extract(from: [url])
            XCTFail("GGUF accepted an oversized video container")
        } catch {
            guard let runtimeError = error as? GGUFRuntimeError,
                  case .videoFrameExtractionFailed = runtimeError else {
                return XCTFail("Unexpected GGUF error: \(error)")
            }
        }
    }

    func testValidMOVOverOneMinuteIsRejectedByComposerAndBothExtractors() async throws {
        let directory = try makeVideoFixtureDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("overlong.mov")
        try await writeVideo(to: url, duration: 61)
        let actualDuration = try await AVURLAsset(url: url).load(.duration).seconds
        XCTAssertGreaterThan(actualDuration, 60)
        let validation = try await AttachmentPolicy.validationError(images: [], videos: [url], documents: [])
        XCTAssertNotNil(validation)
        let spy = MediaSafetyProcessorSpy()
        await assertFails(.videoLimit) {
            _ = try await BoundedMLXMediaProcessor(base: spy).prepare(input: UserInput(prompt: "x", videos: [.url(url)]))
        }
        XCTAssertEqual(spy.callCount, 0)
        do {
            _ = try await GGUFVideoFrameExtractor.extract(from: [url])
            XCTFail("GGUF accepted an overlong video")
        } catch {
            guard let runtimeError = error as? GGUFRuntimeError,
                  case .videoFrameExtractionFailed = runtimeError else {
                return XCTFail("Unexpected GGUF error: \(error)")
            }
        }
    }

    func testConfiguredMinimumAndAspectInflationFailBeforeProcessor() async throws {
        for geometry in [MLXQwenMediaGeometry(patchSize: 16, mergeSize: 2, temporalPatchSize: 2,
                                             minimumPixels: 1_048_576, maximumPixels: 16_777_216, attentionHeads: 16),
                         self.geometry] {
            let spy = MediaSafetyProcessorSpy()
            let wrapper = BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry)
            let video = geometry.minimumPixels > 384 * 384
                ? frames(count: 4) : frames(count: 4, size: CGSize(width: 384, height: 16))
            await assertFails(.incompatibleResolution) {
                _ = try await wrapper.prepare(input: UserInput(prompt: "x", videos: [video]))
            }
            XCTAssertEqual(spy.callCount, 0)
        }
        XCTAssertThrowsError(try geometry.validateVideoExtent(CGSize(width: CGFloat.infinity, height: 1), policy: .standard))
    }

    func testUnknownGeometryDoesNotClaimQwenGridProtection() async throws {
        let spy = MediaSafetyProcessorSpy { _ in
            LMInput(text: .init(tokens: MLXArray([1])), video: .init(pixels: zeros([1, 2, 3])))
        }
        let wrapper = BoundedMLXMediaProcessor(base: spy)
        _ = try await wrapper.prepare(input: UserInput(prompt: "x", videos: [frames(count: 4)]))
        XCTAssertFalse(try XCTUnwrap(wrapper.readOnlySummary).qwenGridGuardApplied)
        XCTAssertNil(wrapper.readOnlySummary?.preparedVisionPatches)
    }

    func testImageOnlyBoundsLargeSourceAndDisablesSharedUpscale() async throws {
        let spy = MediaSafetyProcessorSpy { _ in Self.prepared(images: [THW(1, 64, 64)]) }
        let wrapper = BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry)
        _ = try await wrapper.prepare(input: UserInput(chat: [.user("Image", images: [.ciImage(image(width: 2_048, height: 2_048))])],
                                                       processing: .init(resize: CGSize(width: 1_024, height: 1_024))))
        let received = try XCTUnwrap(spy.input)
        XCTAssertNil(received.processing.resize)
        XCTAssertEqual(try received.images[0].asCIImage().extent.size, CGSize(width: 1_024, height: 1_024))
        XCTAssertEqual(wrapper.readOnlySummary?.preparedVisionPatches, 4_096)
        XCTAssertEqual(wrapper.readOnlySummary?.outcome, "prepared")
    }

    func testThreeScreenshotsShareBudgetAndKeepHistoryBindings() async throws {
        // Fixed expected grids for the pinned 16px-patch/2x-merge processor:
        // 3 × 800×640 = 6,000 raw patches, below the unchanged 6,144 cap.
        let spy = MediaSafetyProcessorSpy { _ in
            Self.prepared(images: Array(repeating: THW(1, 40, 50), count: 3))
        }
        let wrapper = BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry,
                                              maximumMetalBufferBytes: 3 * 1_024 * 1_024 * 1_024)
        let screenshot = UserInput.Image.ciImage(image(width: 3_048, height: 2_454))
        _ = try await wrapper.prepare(input: UserInput(chat: [
            .user("Earlier screenshot", images: [screenshot]),
            .assistant("Retained answer"),
            .user("Compare these", images: [screenshot, screenshot]),
        ], processing: .init(resize: CGSize(width: 1_024, height: 1_024))))
        let received = try XCTUnwrap(spy.input)
        guard case .chat(let messages) = received.prompt else { return XCTFail("Lost chat bindings") }
        XCTAssertEqual(messages.map { $0.images.count }, [1, 0, 2])
        XCTAssertEqual(messages.map(\.content), ["Earlier screenshot", "Retained answer", "Compare these"])
        XCTAssertNil(received.processing.resize)
        for source in received.images {
            let size = try source.asCIImage().extent.size
            XCTAssertGreaterThanOrEqual(size.width, 768)
            XCTAssertLessThan(size.width, 1_024)
            XCTAssertEqual(size.height / size.width, 2_454.0 / 3_048.0, accuracy: 1.0 / 768)
        }
        let summary = try XCTUnwrap(wrapper.readOnlySummary)
        XCTAssertEqual(summary.currentImageCount, 2)
        XCTAssertEqual(summary.historyImageCount, 1)
        XCTAssertEqual(summary.preparedVisionPatches, 6_000)
        XCTAssertEqual(summary.predictedImageSizes, summary.preparedImageSizes)
        XCTAssertEqual(summary.preparedImageSizes,
                       Array(repeating: .init(CGSize(width: 800, height: 640)), count: 3))
        XCTAssertLessThanOrEqual(try XCTUnwrap(summary.estimatedDenseVisionBytes),
                                 MLXMediaSafetyPolicy.standard.maximumDenseVisionBytes)
        XCTAssertNotNil(summary.resizeNotice)
        XCTAssertEqual(spy.callCount, 1)
    }

    func testAlreadyReducedImagesAreNotEnlargedBeforeJointAnalysis() async throws {
        let spy = MediaSafetyProcessorSpy { _ in
            Self.prepared(images: Array(repeating: THW(1, 40, 50), count: 3))
        }
        let wrapper = BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry,
                                              maximumMetalBufferBytes: nil)
        let reduced = UserInput.Image.ciImage(image(width: 800, height: 640))
        _ = try await wrapper.prepare(input: UserInput(chat: [.user("Compare", images: [reduced, reduced, reduced])],
            processing: .init(resize: CGSize(width: 1_024, height: 1_024))))
        let received = try XCTUnwrap(spy.input)
        XCTAssertNil(received.processing.resize)
        XCTAssertEqual(try received.images.map { try $0.asCIImage().extent.size },
                       Array(repeating: CGSize(width: 800, height: 640), count: 3))
        XCTAssertEqual(wrapper.readOnlySummary?.preparedVisionPatches, 6_000)
        XCTAssertNil(wrapper.readOnlySummary?.resizeNotice)
    }

    func testTinyStillIsEnlargedOnlyToMinimumPatchSideBeforeProcessor() async throws {
        let spy = MediaSafetyProcessorSpy { _ in Self.prepared(images: [THW(1, 16, 16)]) }
        let wrapper = BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry,
                                              maximumMetalBufferBytes: nil)
        _ = try await wrapper.prepare(input: UserInput(chat: [.user("Icon", images: [.ciImage(image(width: 16, height: 16))])],
            processing: .init(resize: CGSize(width: 1_024, height: 1_024))))
        let received = try XCTUnwrap(spy.input)
        XCTAssertEqual(try received.images[0].asCIImage().extent.size, CGSize(width: 32, height: 32))
        // Smart resize, rather than the shared 1024px resize, supplies the
        // model-declared 65,536px minimum after the wrapper's patch-side floor.
        XCTAssertEqual(wrapper.readOnlySummary?.preparedImageSizes, [.init(CGSize(width: 256, height: 256))])
        XCTAssertEqual(wrapper.readOnlySummary?.preparedVisionPatches, 256)
    }

    func testTooManyScreenshotsFailBeforeProcessorWithoutRaisingCaps() async throws {
        let spy = MediaSafetyProcessorSpy()
        let wrapper = BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry,
                                              maximumMetalBufferBytes: nil)
        let screenshot = UserInput.Image.ciImage(image(width: 3_048, height: 2_454))
        do {
            _ = try await wrapper.prepare(input: UserInput(chat: [.user("Compare", images: Array(repeating: screenshot, count: 4))],
                processing: .init(resize: CGSize(width: 1_024, height: 1_024))))
            XCTFail("Unreadable reduction was accepted")
        } catch {
            let failure = try XCTUnwrap(error as? MLXVisionBudgetError)
            guard case .readableResolution = failure.limit else { return XCTFail("Unexpected limit: \(failure.limit)") }
            XCTAssertGreaterThan(failure.actual, failure.maximum)
            XCTAssertEqual(failure.maximum, 6_144)
            XCTAssertEqual(failure.summary.currentImageCount, 4)
        }
        XCTAssertEqual(spy.callCount, 0)
        XCTAssertEqual(wrapper.readOnlySummary?.outcome, "visionBudget")
    }

    func testQwenImagePredictionFollowsProcessorFamilyPixelOverrides() throws {
        let current = MLXQwenMediaGeometry(patchSize: 16, mergeSize: 2, temporalPatchSize: 2,
            minimumPixels: 1_024, maximumPixels: 16_777_216, attentionHeads: 16)
        let legacy = MLXQwenMediaGeometry(patchSize: 16, mergeSize: 2, temporalPatchSize: 2,
            minimumPixels: 1_024, maximumPixels: 16_777_216, attentionHeads: 16, usesLegacyImageBudget: true)
        let processing = UserInput.Processing(minPixels: 1_024, maxPixels: 262_144)
        XCTAssertEqual(try current.preparedImageSize(CGSize(width: 800, height: 640), processing: processing),
                       CGSize(width: 800, height: 640))
        XCTAssertEqual(try legacy.preparedImageSize(CGSize(width: 800, height: 640), processing: processing),
                       CGSize(width: 544, height: 448))
    }

    func testUnexpectedStillGridIsRejectedEvenInsideBudget() async throws {
        let spy = MediaSafetyProcessorSpy { _ in Self.prepared(images: [THW(1, 24, 24)]) }
        let wrapper = BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry,
                                              maximumMetalBufferBytes: nil)
        await assertFails(.invalidPreparedMedia) {
            _ = try await wrapper.prepare(input: UserInput(prompt: "Image",
                images: [.ciImage(image(width: 800, height: 640))]))
        }
        XCTAssertEqual(spy.callCount, 1)
        XCTAssertEqual(wrapper.readOnlySummary?.outcome, "invalidPreparedMedia")
    }

    func testMixedImageSourceGeometryRetainsExistingImageLimitsWithoutRasterAllocation() throws {
        // Pure CGRect checks: no CIImage render, MLX array, or 64/100MP raster.
        let largePermittedImage = CGRect(x: 0, y: 0, width: 8_000, height: 8_000)
        try BoundedMLXMediaProcessor.validateExtent(largePermittedImage, image: true)
        XCTAssertThrowsError(try BoundedMLXMediaProcessor.validateExtent(largePermittedImage, image: false))
        try BoundedMLXMediaProcessor.validateExtent(
            CGRect(x: 0, y: 0, width: 10_000, height: 10_000), image: true)
        XCTAssertThrowsError(try BoundedMLXMediaProcessor.validateExtent(
            CGRect(x: 0, y: 0, width: 10_001, height: 10_000), image: true))
        try BoundedMLXMediaProcessor.validateExtent(
            CGRect(x: 0, y: 0, width: AttachmentPolicy.maxImageDimension, height: 1), image: true)
        XCTAssertThrowsError(try BoundedMLXMediaProcessor.validateExtent(
            CGRect(x: 0, y: 0, width: AttachmentPolicy.maxImageDimension + 1, height: 1), image: true))
        try BoundedMLXMediaProcessor.validateExtent(
            CGRect(x: 0, y: 0, width: AttachmentPolicy.maxVideoDimension, height: 1), image: false)
        XCTAssertThrowsError(try BoundedMLXMediaProcessor.validateExtent(
            CGRect(x: 0, y: 0, width: AttachmentPolicy.maxVideoDimension + 1, height: 1), image: false))
    }

    func testCombinedImageVideoPatchBudgetRejectsBeforeReturningToModel() async throws {
        let spy = MediaSafetyProcessorSpy { _ in Self.prepared(images: [THW(1, 64, 64)], videos: [THW(6, 24, 24)]) }
        let wrapper = BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry)
        await assertFails(.visionBudget) {
            _ = try await wrapper.prepare(input: UserInput(prompt: "secret prompt", images: [.ciImage(image(width: 1_024, height: 1_024))],
                                                           videos: [frames(count: 20)]))
        }
        XCTAssertEqual(spy.callCount, 1)
        XCTAssertEqual(wrapper.readOnlySummary?.preparedVisionPatches, 7_552)
        XCTAssertEqual(wrapper.readOnlySummary?.outcome, "visionBudget")
        let json = String(decoding: try JSONEncoder().encode(wrapper.readOnlySummary), as: UTF8.self)
        XCTAssertFalse(json.contains("secret prompt"))
        XCTAssertFalse(json.contains("file:"))
    }

    func testActualVideoGridAndTemporalPaddingAreBounded() async throws {
        let accepted = MediaSafetyProcessorSpy { _ in Self.prepared(videos: [THW(6, 24, 24)]) }
        let wrapper = BoundedMLXMediaProcessor(base: accepted, qwenGeometry: geometry)
        _ = try await wrapper.prepare(input: UserInput(prompt: "x", videos: [frames(count: 20)]))
        XCTAssertEqual(wrapper.readOnlySummary?.preparedVisionPatches, 3_456)
        XCTAssertEqual(wrapper.readOnlySummary?.visionAttentionHeads, 16)
        XCTAssertEqual(wrapper.readOnlySummary?.estimatedDenseVisionBytes, 3_456 * 3_456 * 17 * 4)
        for invalid in [THW(7, 24, 24), THW(1, 26, 24)] {
            let spy = MediaSafetyProcessorSpy { _ in Self.prepared(videos: [invalid]) }
            await assertFails(.invalidPreparedMedia) {
                _ = try await BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry).prepare(
                    input: UserInput(prompt: "x", videos: [frames(count: 20)]))
            }
        }
    }

    func testDenseAttentionBudgetUsesActualHeadsAndMetalBufferBound() async throws {
        for heads in [nil, 0, Int.max] as [Int?] {
            let metadata = MLXQwenMediaGeometry(patchSize: 16, mergeSize: 2, temporalPatchSize: 2,
                                               minimumPixels: 65_536, maximumPixels: 16_777_216, attentionHeads: heads)
            let spy = MediaSafetyProcessorSpy { _ in Self.prepared(images: [THW(1, 64, 64)]) }
            await assertFails {
                _ = try await BoundedMLXMediaProcessor(base: spy, qwenGeometry: metadata).prepare(
                    input: UserInput(prompt: "x", images: [.ciImage(image())]))
            }
            XCTAssertEqual(spy.callCount, 0)
        }
        let denseLimited = MLXQwenMediaGeometry(patchSize: 16, mergeSize: 2, temporalPatchSize: 2,
            minimumPixels: 65_536, maximumPixels: 16_777_216, attentionHeads: 64)
        let maximum = try denseLimited.maximumSafePatches(policy: .standard, maximumMetalBufferBytes: nil)
        XCTAssertLessThan(maximum, MLXMediaSafetyPolicy.standard.maximumVisionPatches)
        XCTAssertLessThanOrEqual(4 * maximum * maximum * 65, MLXMediaSafetyPolicy.standard.maximumDenseVisionBytes)
        XCTAssertGreaterThan(4 * (maximum + 1) * (maximum + 1) * 65, MLXMediaSafetyPolicy.standard.maximumDenseVisionBytes)
        let spy = MediaSafetyProcessorSpy { _ in Self.prepared(images: [THW(1, 64, 64)]) }
        await assertFails(.visionBudget) {
            _ = try await BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry,
                                                  maximumMetalBufferBytes: 1_024).prepare(
                input: UserInput(prompt: "x", images: [.ciImage(image())]))
        }
        XCTAssertEqual(spy.callCount, 0)
    }

    func testPreparedGridProductsSumsAndPixelRowsFailClosed() throws {
        for grids in [[THW(0, 1, 1)], [THW(1, -1, 1)], [THW(Int.max, 2, 2)],
                      [THW(Int.max, 1, 1), THW(1, 1, 1)]] {
            XCTAssertThrowsError(try MLXMediaSafetyArithmetic.patches(grids))
        }
        XCTAssertThrowsError(try BoundedMLXMediaProcessor.validateGrids(nil, pixelShape: [1, 1], expectedSources: 1))
        XCTAssertThrowsError(try BoundedMLXMediaProcessor.validateGrids([THW(1, 2, 2)], pixelShape: [3, 1], expectedSources: 1))
        XCTAssertThrowsError(try BoundedMLXMediaProcessor.validateGrids([THW(1, 2, 2)], pixelShape: [4, 1, 1], expectedSources: 1))
        XCTAssertThrowsError(try BoundedMLXMediaProcessor.validateGrids([THW(1, 2, 2)], pixelShape: [4, 1], expectedSources: 0))
        XCTAssertThrowsError(try BoundedMLXMediaProcessor.validateGrids([THW(1, 2, 2)], pixelShape: [4, 1],
                                                                       expectedSources: 1, expectedPixelWidth: 1_536))
    }

    func testMissingPreparedVideoAndNonpositiveGridFailBeforeModel() async throws {
        for invalidCase in 0..<2 {
            let spy = MediaSafetyProcessorSpy { _ in
                if invalidCase == 0 { return Self.prepared() }
                return LMInput(text: .init(tokens: MLXArray([1])),
                    video: .init(pixels: zeros([1, 1]), frames: [THW(0, 1, 1)]))
            }
            await assertFails(.invalidPreparedMedia) {
                _ = try await BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry).prepare(
                    input: UserInput(prompt: "x", videos: [frames(count: 4)]))
            }
        }
    }

    func testTextOnlyPassIsUnchangedAndCancelledPreparationNeverCallsBase() async throws {
        let spy = MediaSafetyProcessorSpy()
        let wrapper = BoundedMLXMediaProcessor(base: spy, qwenGeometry: geometry)
        _ = try await wrapper.prepare(input: UserInput(chat: [.user("Plain text")],
                                                       processing: .init(resize: CGSize(width: 1_024, height: 1_024))))
        XCTAssertEqual(spy.input?.prompt.description, "Plain text")
        XCTAssertEqual(spy.input?.processing.resize, CGSize(width: 1_024, height: 1_024))
        let cancelledSpy = MediaSafetyProcessorSpy()
        let cancelledWrapper = BoundedMLXMediaProcessor(base: cancelledSpy)
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            _ = try await cancelledWrapper.prepare(input: UserInput(prompt: "cancel"))
        }
        do { _ = try await task.value; XCTFail("Cancellation was ignored") }
        catch { XCTAssertTrue(error is CancellationError) }
        XCTAssertEqual(cancelledSpy.callCount, 0)
    }

    func testEffectiveProcessorMetadataReadsMinPixelsAndVisionHeadCount() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent("LLMini-MediaMetadata-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"vision_config":{"num_heads":16}}"#.utf8).write(to: directory.appendingPathComponent("config.json"))
        try Data(#"{"processor_class":"Qwen3VLProcessor","image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"patch_size":16,"merge_size":2,"temporal_patch_size":2,"image_processor_type":"Qwen2VLImageProcessor","size":{"shortest_edge":65536,"longest_edge":16777216}}"#.utf8)
            .write(to: directory.appendingPathComponent("preprocessor_config.json"))
        let loaded = try XCTUnwrap(MLXQwenMediaGeometry.load(architecture: "qwen3_5", directory: directory))
        XCTAssertEqual(loaded, geometry)
        XCTAssertNil(try MLXQwenMediaGeometry.load(architecture: "smolvlm", directory: directory))
    }

    /// mlx-community Qwen4 MoE conversions ship this preprocessor without `processor_class`.
    func testQwen4MoEGeometryLoadsWithoutAProcessorClassAndOnlyForThatArchitecture() throws {
        let directory = TestFixtureDirectory.root.appendingPathComponent("LLMini-MediaMetadata-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try Data(#"{"vision_config":{"num_heads":16}}"#.utf8).write(to: directory.appendingPathComponent("config.json"))
        try Data(#"{"size":{"longest_edge":16777216,"shortest_edge":65536},"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"image_processor_type":"Qwen2VLImageProcessorFast"}"#.utf8)
            .write(to: directory.appendingPathComponent("preprocessor_config.json"))
        XCTAssertTrue(MLXQwenMediaGeometry.supports(architecture: "qwen4_moe"))
        XCTAssertEqual(try MLXQwenMediaGeometry.load(architecture: "qwen4_moe", directory: directory), geometry)
        XCTAssertThrowsError(try MLXQwenMediaGeometry.load(architecture: "qwen3_5", directory: directory))
    }

    func testRealContainerProcessorUpdateAppliesBoundaryWithoutGeneration() async throws {
        let spy = MediaSafetyProcessorSpy { _ in Self.prepared(videos: [THW(6, 24, 24)]) }
        let container = MLXLMCommon.ModelContainer(context: .init(
            configuration: .init(id: "media-safety-no-generation"), model: MediaSafetyNoGenerationModel(),
            processor: spy, tokenizer: MediaSafetyNoGenerationTokenizer()))
        let metadata = geometry
        await container.update { context in
            context.processor = BoundedMLXMediaProcessor(base: context.processor, qwenGeometry: metadata)
        }
        _ = try await container.prepare(input: UserInput(prompt: "x", videos: [frames(count: 20)]))
        let actual = await container.processor
        let wrapper = try XCTUnwrap(actual as? BoundedMLXMediaProcessor)
        XCTAssertEqual(wrapper.readOnlySummary?.suppliedVideoFrameCounts, [12])
        XCTAssertEqual(wrapper.readOnlySummary?.preparedVisionPatches, 3_456)
        XCTAssertEqual(spy.callCount, 1)
    }

    private static func prepared(images: [THW] = [], videos: [THW] = []) -> LMInput {
        let image = images.isEmpty ? nil : LMInput.ProcessedImage(
            pixels: zeros([images.reduce(0) { $0 + $1.t * $1.h * $1.w }, 1_536]), frames: images)
        let video = videos.isEmpty ? nil : LMInput.ProcessedVideo(
            pixels: zeros([videos.reduce(0) { $0 + $1.t * $1.h * $1.w }, 1_536]), frames: videos)
        return LMInput(text: .init(tokens: MLXArray([1])), image: image, video: video)
    }

    private func image(width: Int = 384, height: Int = 384) -> CIImage {
        CIImage(color: .red).cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
    }

    private func frames(count: Int, size: CGSize = CGSize(width: 384, height: 384),
                        start: Double = 0, step: Double = 1) -> UserInput.Video {
        .frames((0..<count).map { index in
            .init(frame: image(width: Int(size.width), height: Int(size.height)),
                  timeStamp: CMTime(seconds: start + Double(index) * step, preferredTimescale: 60_000))
        })
    }

    private func frameValues(_ video: UserInput.Video) throws -> [UserInput.VideoFrame] {
        guard case .frames(let values) = video else { throw MLXMediaSafetyError.invalidVideo }
        return values
    }

    private func makeVideoFixtureDirectory() throws -> URL {
        let directory = TestFixtureDirectory.root.appendingPathComponent("LLMini-MediaVideo-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private func extendMOVWithSparseFreeAtom(at url: URL, totalBytes: Int) throws {
        let handle = try FileHandle(forWritingTo: url)
        defer { try? handle.close() }
        let initialSize = try handle.seekToEnd()
        guard totalBytes > 0, UInt64(totalBytes) > initialSize else {
            throw NSError(domain: "LLMiniTests.MediaVideo", code: 1)
        }
        let atomSize = UInt64(totalBytes) - initialSize
        guard atomSize >= 8, atomSize <= UInt64(UInt32.max) else {
            throw NSError(domain: "LLMiniTests.MediaVideo", code: 1)
        }
        let size = UInt32(atomSize)
        try handle.write(contentsOf: Data([
            UInt8(truncatingIfNeeded: size >> 24), UInt8(truncatingIfNeeded: size >> 16),
            UInt8(truncatingIfNeeded: size >> 8), UInt8(truncatingIfNeeded: size),
            0x66, 0x72, 0x65, 0x65,
        ]))
        try handle.truncate(atOffset: UInt64(totalBytes))
    }

    private func writeVideo(to url: URL, duration: Double) async throws {
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.jpeg,
            AVVideoWidthKey: 384,
            AVVideoHeightKey: 384,
        ])
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: 384,
                kCVPixelBufferHeightKey as String: 384,
            ])
        guard writer.canAdd(input) else { throw NSError(domain: "LLMiniTests.MediaVideo", code: 2) }
        writer.add(input)
        guard writer.startWriting() else {
            throw writer.error ?? NSError(domain: "LLMiniTests.MediaVideo", code: 3)
        }
        writer.startSession(atSourceTime: .zero)
        for index in 0..<2 {
            var buffer: CVPixelBuffer?
            guard CVPixelBufferCreate(kCFAllocatorDefault, 384, 384, kCVPixelFormatType_32BGRA,
                                      nil, &buffer) == kCVReturnSuccess,
                  let buffer else { throw NSError(domain: "LLMiniTests.MediaVideo", code: 4) }
            CVPixelBufferLockBaseAddress(buffer, [])
            if let bytes = CVPixelBufferGetBaseAddress(buffer) {
                memset(bytes, index == 0 ? 0x22 : 0xCC, CVPixelBufferGetDataSize(buffer))
            }
            CVPixelBufferUnlockBaseAddress(buffer, [])
            guard adaptor.append(buffer, withPresentationTime: CMTime(
                seconds: Double(index) * duration / 2, preferredTimescale: 600)) else {
                throw writer.error ?? NSError(domain: "LLMiniTests.MediaVideo", code: 5)
            }
        }
        writer.endSession(atSourceTime: CMTime(seconds: duration, preferredTimescale: 600))
        input.markAsFinished()
        await writer.finishWriting()
        guard writer.status == .completed else {
            throw writer.error ?? NSError(domain: "LLMiniTests.MediaVideo", code: 6)
        }
    }

    private func assertFails(_ expected: MLXMediaSafetyError? = nil,
                             operation: () async throws -> Void,
                             file: StaticString = #filePath, line: UInt = #line) async {
        do { try await operation(); XCTFail("Unsafe media was accepted", file: file, line: line) }
        catch {
            if expected == .visionBudget, error is MLXVisionBudgetError { return }
            if let expected { XCTAssertEqual(error as? MLXMediaSafetyError, expected, file: file, line: line) }
        }
    }
}
