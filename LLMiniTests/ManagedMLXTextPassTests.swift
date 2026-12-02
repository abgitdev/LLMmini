import Foundation
import CoreImage
import MLX
import MLXLMCommon
import MLXVLM
import XCTest
@testable import LLMini

final class ManagedMLXTextPassTests: XCTestCase {
    func testOwnedInputRejectsOversizedLazyAggregateAndFrameCountBeforeRendering() throws {
        // Each source is permitted geometry but their float staging aggregate
        // is not. These lazy images must never turn into multi-GiB rasters.
        let lazy = CIImage(color: CIColor(red: 0, green: 1, blue: 0))
            .cropped(to: CGRect(x: 0, y: 0, width: 10_000, height: 10_000))
        let huge = UserInput(chat: [.user("large", images: [.ciImage(lazy), .ciImage(lazy), .ciImage(lazy)])])
        XCTAssertThrowsError(try OwnedMLXUserInput(huge)) {
            XCTAssertEqual($0 as? MLXMediaSafetyError, .visionBudget)
        }
        let small = CIImage(color: CIColor(red: 1, green: 0, blue: 0))
            .cropped(to: CGRect(x: 0, y: 0, width: 1, height: 1))
        let frames = (0...MLXMediaSafetyPolicy.standard.maximumVideoFrames).map {
            UserInput.VideoFrame(frame: small, timeStamp: .init(value: Int64($0), timescale: 1))
        }
        XCTAssertThrowsError(try OwnedMLXUserInput(UserInput(chat: [.user("video", videos: [.frames(frames)])]))) {
            XCTAssertEqual($0 as? MLXMediaSafetyError, .videoLimit)
        }
    }

    func testOwnedInputPreservesStructuredToolHistoryAndTemplateOptions() throws {
        let call = ToolCall(function: .init(name: "read_file", arguments: ["path": .string("main.swift")]), id: "literal-call")
        let messages: [Chat.Message] = [.system("Keep α exactly"), .user("Read main.swift"),
            .assistant("carried", toolCalls: [call]), .tool("line1\nline2", id: "literal-call")]
        let tools: [ToolSpec] = [["type": "function", "function": ["name": "read_file"]]]
        let original = UserInput(chat: messages, processing: .init(resize: CGSize(width: 1024, height: 1024)),
            tools: tools, additionalContext: ["enable_thinking": false])
        let restored = try OwnedMLXUserInput(original).materialize()
        let generator = DefaultMessageGenerator()
        XCTAssertEqual(try JSONSerialization.data(withJSONObject: generator.generate(from: original), options: [.sortedKeys]),
                       try JSONSerialization.data(withJSONObject: generator.generate(from: restored), options: [.sortedKeys]))
        XCTAssertEqual(restored.processing.resize, original.processing.resize)
        XCTAssertEqual(restored.additionalContext?["enable_thinking"] as? Bool, false)
        XCTAssertEqual(restored.tools?.count, original.tools?.count)
    }

    func testOwnedInputRecreatesInMemoryImageGraphsAndKeepsLocalMediaURLs() throws {
        let image = CIImage(color: CIColor(red: 1, green: 0, blue: 0))
            .cropped(to: CGRect(x: 3, y: 5, width: 4, height: 6))
        let imageURL = URL(fileURLWithPath: "/fixture/photo.png")
        let videoURL = URL(fileURLWithPath: "/fixture/movie.mov")
        let original = UserInput(chat: [.user("Inspect", images: [.ciImage(image), .url(imageURL)], videos: [.url(videoURL)])])
        let restored = try OwnedMLXUserInput(original).materialize()
        guard case .ciImage(let fresh) = restored.images.first else { return XCTFail("image required") }
        XCTAssertFalse(fresh === image, "The model may not retain the caller's lazy CIImage graph")
        XCTAssertEqual(fresh.extent, image.extent)
        guard case .url(let restoredImage) = restored.images.last,
              case .url(let restoredVideo) = restored.videos.first else { return XCTFail("local media URLs required") }
        XCTAssertEqual(restoredImage, imageURL); XCTAssertEqual(restoredVideo, videoURL)
        let context = CIContext(options: [.cacheIntermediates: false])
        var source = [UInt8](repeating: 0, count: 4 * 6 * 4)
        var result = source
        source.withUnsafeMutableBytes { context.render(image, toBitmap: $0.baseAddress!, rowBytes: 16,
            bounds: image.extent, format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB()) }
        result.withUnsafeMutableBytes { context.render(fresh, toBitmap: $0.baseAddress!, rowBytes: 16,
            bounds: fresh.extent, format: .RGBA8, colorSpace: CGColorSpaceCreateDeviceRGB()) }
        XCTAssertEqual(source, result)
    }

    func testOwnedInputPreservesFractionalExtentAndNativeFloatPixels() throws {
        // Vision resizing can leave nonintegral extents. Rounding the staged
        // CG raster may not round the CI extent or change the processor's grid.
        let extent = CGRect(x: 3.25, y: 5.5, width: 7.6, height: 9.6)
        let gradient = try XCTUnwrap(CIFilter(name: "CILinearGradient", parameters: [
            "inputPoint0": CIVector(x: extent.minX, y: extent.minY),
            "inputPoint1": CIVector(x: extent.maxX, y: extent.maxY),
            "inputColor0": CIColor(red: 0.125, green: 0.25, blue: 0.875),
            "inputColor1": CIColor(red: 0.75, green: 0.625, blue: 0.375),
        ])?.outputImage).cropped(to: extent)
        let restored = try OwnedMLXUserInput(UserInput(chat: [.user("gradient", images: [.ciImage(gradient)])]))
            .materialize()
        guard case .ciImage(let fresh) = restored.images.first else { return XCTFail("image required") }
        XCTAssertEqual(fresh.extent, gradient.extent)
        let source = MediaProcessing.asMLXArray(gradient)
        let result = MediaProcessing.asMLXArray(fresh)
        XCTAssertEqual(result.shape, source.shape)
        let expected = source.asArray(Float.self), actual = result.asArray(Float.self)
        XCTAssertEqual(actual.count, expected.count)
        for (lhs, rhs) in zip(actual, expected) { XCTAssertEqual(lhs, rhs, accuracy: 0.000_01) }
    }

    func testInputMatchesOrdinaryFreshChatSessionConstructorIncludingNilTools() throws {
        let messages: [Chat.Message] = [.system("System and Session fact"), .user("Earlier"), .assistant("Earlier answer"), .user("Current")]
        let actual = try ManagedMLXTextInput.make(messages: messages, additionalContext: nil)
        let expected = UserInput(chat: messages, processing: .init(resize: CGSize(width: 1024, height: 1024)), tools: nil, additionalContext: nil)
        guard case .chat(let a) = actual.prompt, case .chat(let e) = expected.prompt else { return XCTFail("structured input required") }
        XCTAssertEqual(a.map(\.content), e.map(\.content))
        XCTAssertEqual(a.map(\.role.rawValue), e.map(\.role.rawValue))
        XCTAssertNil(actual.tools); XCTAssertNil(actual.additionalContext)
        XCTAssertEqual(actual.processing.resize, expected.processing.resize)
        XCTAssertTrue(actual.images.isEmpty && actual.videos.isEmpty && actual.audios.isEmpty)
    }

    func testThinkingTemplateArgumentsAndMemoryTextArePreservedExactly() throws {
        let system = "Keep this exact Session fact: SENTINEL_α"
        let value = try ManagedMLXTextInput.make(messages: [.system(system), .user("Question")],
            additionalContext: ["enable_thinking": false])
        guard case .chat(let messages) = value.prompt else { return XCTFail() }
        XCTAssertEqual(messages.first?.content, system)
        XCTAssertEqual(value.additionalContext?["enable_thinking"] as? Bool, false)
        XCTAssertNil(value.tools)
    }

    func testEmptyMediaAndToolHistoryRefuseBeforeAnyProcessorEntry() {
        let path = URL(fileURLWithPath: "/nonexistent-unused-media")
        for messages in [[], [.user("image", images: [.url(path)])], [.user("video", videos: [.url(path)])],
                         [.init(role: .tool, content: "untrusted result")]] as [[Chat.Message]] {
            XCTAssertThrowsError(try ManagedMLXTextInput.make(messages: messages, additionalContext: nil))
        }
    }

    private final class Processor: UserInputProcessor, @unchecked Sendable {
        let tokens: [Int32]
        init(_ tokens: [Int32]) { self.tokens = tokens }
        func prepare(input: UserInput) async throws -> LMInput {
            guard case .chat(let messages) = input.prompt, messages.map(\.content) == ["System", "Question"], input.tools == nil else {
                throw ManagedModelMemoryError.textOnly
            }
            return LMInput(tokens: MLXArray(tokens).reshaped(1, tokens.count))
        }
    }
    func testManagedProcessorKeepsFinalPreparedTokenShapeAndValues() async throws {
        let expected: [Int32] = [17, 655, 2, 91]
        let lease = ManagedModelInputLease(budget: try .init(maximumSequenceTokens: 4096, maximumOutputTokens: 1024))
        let input = try ManagedMLXTextInput.make(messages: [.system("System"), .user("Question")], additionalContext: nil)
        let prepared = try await ManagedModelInputProcessor(base: Processor(expected), lease: lease).prepare(input: input)
        XCTAssertEqual(prepared.text.tokens.shape, [1, 4])
        XCTAssertEqual(prepared.text.tokens.asArray(Int32.self), expected)
        XCTAssertNil(prepared.image); XCTAssertNil(prepared.video); XCTAssertNil(prepared.audio)
    }

#if DEBUG
    @MainActor private final class ConstructionGate {
        var entered = false
        var released = false
        private var continuation: CheckedContinuation<Void, Never>?
        func wait() async {
            entered = true
            if released { return }
            await withCheckedContinuation { continuation = $0 }
        }
        func release() { released = true; continuation?.resume(); continuation = nil }
    }

    @MainActor
    func testUnloadJoinsEntireManagedConstructionFrameBeforeRelease() async throws {
        let engine = LLMEngine()
        let gate = ConstructionGate()
        let work = Task { @MainActor in
            try await engine._holdOwnedManagedMLXPreparationForTesting { await gate.wait() }
        }
        let deadline = ContinuousClock.now.advanced(by: .seconds(3))
        while !gate.entered && ContinuousClock.now < deadline { await Task.yield() }
        XCTAssertTrue(gate.entered)
        XCTAssertTrue(engine._hasOwnedManagedMLXPreparationForTesting)
        XCTAssertFalse(engine.isModelLifecycleFullyReleased)
        var unloaded = false
        let unload = Task { @MainActor in await engine.unload(); unloaded = true }
        for _ in 0..<20 { await Task.yield() }
        // The controlled operation deliberately ignores cooperative cancellation
        // until released, just as synchronous native construction can do.
        XCTAssertFalse(unloaded)
        XCTAssertFalse(engine.isModelLifecycleFullyReleased)
        gate.release()
        _ = await work.result
        await unload.value
        XCTAssertTrue(unloaded)
        XCTAssertFalse(engine._hasOwnedManagedMLXPreparationForTesting)
        XCTAssertTrue(engine.isModelLifecycleFullyReleased)
    }

    @MainActor
    func testConstructionSelfUnloadDefersReleaseWithoutSelfJoinDeadlock() async throws {
        let engine = LLMEngine()
        var returnedFromSelfUnload = false
        do {
            try await engine._holdOwnedManagedMLXPreparationForTesting {
                await engine.unload()
                returnedFromSelfUnload = true
                XCTAssertFalse(engine.isModelLifecycleFullyReleased)
            }
            XCTFail("self-unload must cancel its construction frame")
        } catch is CancellationError { }
        catch { XCTFail("unexpected error: \(error)") }
        XCTAssertTrue(returnedFromSelfUnload)
        // Self-unload schedules cleanup outside the construction Task. Its
        // return is not a release claim; observe that original cleanup finish
        // without a second unload replacing its lifecycle revision.
        let releaseDeadline = ContinuousClock.now.advanced(by: .seconds(3))
        while !engine.isModelLifecycleFullyReleased && ContinuousClock.now < releaseDeadline {
            await Task.yield()
        }
        XCTAssertFalse(engine._hasOwnedManagedMLXPreparationForTesting)
        XCTAssertTrue(engine.isModelLifecycleFullyReleased)
        await engine.unload()
    }

    @MainActor
    func testUnaccountedSyntheticEngineCannotEnterManagedNativePathOrInstallTrace() async throws {
        let engine = LLMEngine()
        engine._installMLXFullHistoryTestingRuntime { _, _, _ in XCTFail("provider must not be entered"); return AsyncThrowingStream { $0.finish() } }
        do {
            _ = try await engine.managedTextPassStream(chat: .init(scope: UUID(), threadID: UUID()),
                system: "System", messages: [.user("Question")], parameters: .init(), thinkingEnabled: false, reasoningStrength: .none)
            XCTFail("unaccounted engine admitted")
        } catch { XCTAssertEqual(error as? ManagedModelMemoryError, .textOnly) }
        do { try await engine._installRealManagedProducerTraceForTesting(.init()); XCTFail("fake trace admitted") } catch { }
        await engine.unload()
        XCTAssertTrue(engine.isModelLifecycleFullyReleased)
    }

    func testTraceBindsTwoOwnersAndRejectsReuseBeforeActualJoin() throws {
        let trace = RealManagedTextProducerTrace()
        let binding = RealManagedTextProducerTrace.Binding(lane: "primary", modelIdentifier: "/owned/model",
            packageFingerprint: String(repeating: "a", count: 64), chatID: UUID(), chatScope: UUID(), runID: UUID())
        let id = try trace.begin(binding)
        trace.sampled(id)
        XCTAssertEqual(trace.snapshot().streams.first?.nativeSamples.count, 1)
        XCTAssertThrowsError(try trace.begin(binding))
        XCTAssertNotNil(trace.snapshot().failure)
    }

    func testTraceKeepsJoinedEvidenceAndPoisonsLateProducerOutput() throws {
        let trace = RealManagedTextProducerTrace()
        let id = try trace.begin(.init(lane: "secondary", modelIdentifier: "/owned/model",
            packageFingerprint: String(repeating: "b", count: 64), chatID: UUID(), chatScope: UUID(), runID: UUID()))
        trace.sampled(id); trace.joined(id)
        XCTAssertNotNil(trace.snapshot().streams.first?.joinedAt)
        XCTAssertNil(trace.snapshot().failure)
        trace.sampled(id)
        XCTAssertNotNil(trace.snapshot().failure)
        XCTAssertEqual(trace.snapshot().streams.first?.nativeSamples.count, 1)
    }
#endif
}
