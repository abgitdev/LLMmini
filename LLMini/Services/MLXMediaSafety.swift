@preconcurrency import AVFoundation
import CoreImage
import CryptoKit
import Foundation
import ImageIO
import MLX
import MLXLMCommon
import MLXVLM
import Metal

/// Only models with causal visual blocks and a resumable position state opt in.
protocol MLXVisualPromptSupporting {
    var visualPromptGeometry: MLXVisualPrompt.Geometry? { get }
    /// Whether `prepare` forwards an image-bearing remainder in pieces of the
    /// window it is given, so that its attention scratch is `[heads, window,
    /// keys]`. Only then may memory admission offer it a smaller window; a
    /// model that forwards the remainder in one piece keeps the default.
    var visualPrefillHonorsWindow: Bool { get }
}

extension MLXVisualPromptSupporting {
    var visualPrefillHonorsWindow: Bool { false }
}

extension MLXVLM.Qwen35: MLXVisualPromptSupporting {
    var visualPromptGeometry: MLXVisualPrompt.Geometry? {
        guard config.imageTokenIndex == config.imageTokenId, config.videoTokenIndex == config.videoTokenId else { return nil }
        return .init(start: config.visionStartTokenId, end: config.visionEndTokenId,
                     image: config.imageTokenIndex, video: config.videoTokenIndex,
                     merge: config.visionConfiguration.spatialMergeSize)
    }
    /// `Qwen35.prepareContinuation` runs the vision tower once and then drives
    /// the language model in `windowSize` chunks; a remainder no longer than
    /// the window on an empty cache is a single forward of at most that size.
    var visualPrefillHonorsWindow: Bool { true }
}

extension MLXVLM.Qwen3VL: MLXVisualPromptSupporting {
    var visualPromptGeometry: MLXVisualPrompt.Geometry? {
        .init(start: config.visionStartTokenId, end: config.visionEndTokenId,
              image: config.imageTokenIndex, video: config.videoTokenIndex,
              merge: config.visionConfiguration.spatialMergeSize)
    }
}

struct MLXVisualPrompt: Sendable {
    struct Geometry: Sendable {
        let start: Int
        let end: Int
        let image: Int
        let video: Int
        let merge: Int
    }

    struct Block: Equatable, Sendable {
        let tokens: Range<Int>
        let isVideo: Bool
        let rows: Range<Int>
        let frameIndex: Int
        let digest: SHA256.Digest
    }

    let blocks: [Block]

    init?(input: LMInput, tokens: [Int], geometry: Geometry) throws {
        guard input.text.tokens.shape == [1, tokens.count], input.audio == nil,
              geometry.merge > 0, geometry.merge <= 16 else { return nil }
        if let mask = input.text.mask {
            guard mask.shape == input.text.tokens.shape,
                  mask.asArray(Int32.self).allSatisfy({ $0 == 1 }) else { return nil }
        }

        let images = input.image?.frames ?? []
        let videos = input.video?.frames ?? []
        if let image = input.image, images.isEmpty || image.positionIds != nil { return nil }
        if let video = input.video, videos.isEmpty || video.positionIds != nil { return nil }

        var blocks: [Block] = []
        var imageCount = 0, videoCount = 0
        var imageRows = 0, videoRows = 0
        var index = 0
        let mergeArea = geometry.merge * geometry.merge
        while index < tokens.count {
            let token = tokens[index]
            if token != geometry.start {
                guard token != geometry.image, token != geometry.video, token != geometry.end else { return nil }
                index += 1
                continue
            }
            try Task.checkCancellation()
            guard index + 2 < tokens.count else { return nil }
            let pad = tokens[index + 1]
            let isVideo = pad == geometry.video
            guard isVideo || pad == geometry.image else { return nil }
            // These Qwen forwards consume the concatenated image rows before
            // the video rows. Only split prompts with the same ordering.
            guard isVideo || videoCount == 0 else { return nil }
            let frames = isVideo ? videos : images
            let frameIndex = isVideo ? videoCount : imageCount
            let rowStart = isVideo ? videoRows : imageRows
            guard frames.indices.contains(frameIndex),
                  let pixels = isVideo ? input.video?.pixels : input.image?.pixels else { return nil }
            let frame = frames[frameIndex]
            let (area, areaOverflow) = frame.h.multipliedReportingOverflow(by: frame.w)
            let (patches, patchOverflow) = area.multipliedReportingOverflow(by: frame.t)
            guard frame.t > 0, frame.h > 0, frame.w > 0,
                  frame.h.isMultiple(of: geometry.merge), frame.w.isMultiple(of: geometry.merge),
                  !areaOverflow, !patchOverflow, pixels.ndim == 2,
                  patches <= pixels.dim(0) - rowStart else { return nil }
            let count = patches / mergeArea
            guard count <= tokens.count - index - 3 else { return nil }
            let end = index + count + 2
            guard tokens[index + 1 ..< end - 1].allSatisfy({ $0 == pad }),
                  tokens[end - 1] == geometry.end else { return nil }

            let rows = rowStart ..< rowStart + patches
            let pixelsForBlock = pixels[rows, 0...]
            // Hash the exact prepared tensor bytes. Dtype, grid, patch width
            // and merge size bind the preprocessing and its spatial layout.
            let metadata = "\(pixels.dtype)/\(frame.t)/\(frame.h)/\(frame.w)/\(pixels.dim(1))/\(geometry.merge)\n"
            var hash = SHA256()
            hash.update(data: Data(metadata.utf8))
            withExtendedLifetime(pixelsForBlock) {
                hash.update(data: pixelsForBlock.asData(access: .noCopyIfContiguous).data)
            }
            blocks.append(Block(tokens: index ..< end, isVideo: isVideo, rows: rows,
                                frameIndex: frameIndex, digest: hash.finalize()))
            if isVideo {
                videoCount += 1
                videoRows = rows.upperBound
            } else {
                imageCount += 1
                imageRows = rows.upperBound
            }
            index = end
        }
        guard imageCount == images.count, videoCount == videos.count,
              imageRows == (input.image?.pixels.dim(0) ?? 0), videoRows == (input.video?.pixels.dim(0) ?? 0),
              !blocks.isEmpty else { return nil }
        self.blocks = blocks
    }

    /// Compare only the tensors covered by this exact cache offset.
    func mismatch(with cached: MLXVisualPrompt?, through boundary: Int) -> String? {
        let previous = (cached?.blocks ?? []).prefix { $0.tokens.lowerBound < boundary }
        let current = blocks.prefix { $0.tokens.lowerBound < boundary }
        for (old, new) in zip(previous, current) where old != new {
            return "visual \(new.isVideo ? "video" : "image") changed at token \(min(old.tokens.lowerBound, new.tokens.lowerBound))"
        }
        if previous.count != current.count {
            let block = previous.count > current.count ? previous.dropFirst(current.count).first : current.dropFirst(previous.count).first
            if let block { return "visual placeholder changed at token \(block.tokens.lowerBound)" }
        }
        if let block = current.last, block.tokens.upperBound > boundary {
            return "cache boundary splits visual input at token \(block.tokens.lowerBound)"
        }
        return nil
    }

    /// Text windows start at the end of the last complete visual block.
    /// This keeps the first screenshot reusable even in a short prompt and
    /// gives cold and warm recurrent forwards the same causal window cuts.
    func checkpointLimit(stable: Int, promptCount: Int, window: Int) -> Int {
        let available = min(stable, promptCount - 1)
        let anchor = blocks.last { $0.tokens.upperBound <= available }?.tokens.upperBound ?? 0
        let nextVisual = blocks.first { $0.tokens.upperBound > available }?.tokens.lowerBound ?? available
        let limit = min(available, nextVisual)
        return anchor + (limit - anchor) / window * window
    }

    func prefillCheckpoint(_ input: LMInput, model: any LanguageModel, cache: [KVCache],
                           state: LMOutput.State?, from start: Int, to checkpoint: Int,
                           window: Int) throws -> LMOutput.State? {
        var ends = blocks.map(\.tokens.upperBound).filter { $0 > start && $0 < checkpoint }
        ends.append(checkpoint)
        var offset = start
        var state = state
        for end in ends {
            let prefix = slice(input, tokens: offset ..< end)
            state = try MLX.withError {
                let result = try model.prepare(prefix, cache: cache, state: state, windowSize: window)
                guard case .logits(let output) = result else { throw MLXCancellablePrefill.Failure.unexpectedRemainder }
                eval(cache)
                return output.state
            }
            offset = end
            try Task.checkCancellation()
        }
        return state
    }

    /// Template capture sees one padding token per block. Match that exact
    /// render, then expand its stable boundary back into prepared coordinates.
    func stablePrefix(tokens: [Int], capture: MLXPromptTemplatePrefixScope.Capture) -> Int? {
        var compact = tokens
        for block in blocks.reversed() {
            compact.removeSubrange(block.tokens.lowerBound + 2 ..< block.tokens.upperBound - 1)
        }
        guard let measured = capture.prefix(for: compact), measured > 0 else { return nil }
        var expanded = measured
        for block in blocks where block.tokens.lowerBound < expanded {
            guard block.tokens.lowerBound + 3 <= expanded else { return block.tokens.lowerBound }
            expanded += block.tokens.count - 3
        }
        return expanded
    }

    func slice(_ input: LMInput, tokens: Range<Int>) -> LMInput {
        let used = blocks.filter { tokens.contains($0.tokens.lowerBound) }
        func media(_ isVideo: Bool, pixels: MLXArray, frames: [THW]) -> (MLXArray, [THW])? {
            let selected = used.filter { $0.isVideo == isVideo }
            guard let first = selected.first, let last = selected.last else { return nil }
            return (pixels[first.rows.lowerBound ..< last.rows.upperBound, 0...],
                    Array(frames[first.frameIndex ... last.frameIndex]))
        }
        let image = input.image.flatMap { media(false, pixels: $0.pixels, frames: $0.frames ?? []) }
        let video = input.video.flatMap { media(true, pixels: $0.pixels, frames: $0.frames ?? []) }
        return LMInput(text: input.text[0..., tokens],
                       image: image.map { .init(pixels: $0.0, frames: $0.1) },
                       video: video.map { .init(pixels: $0.0, frames: $0.1) })
    }
}

/// App-owned request limits, not modifications to a model's processor metadata.
struct MLXMediaSafetyPolicy: Equatable, Sendable {
    static let standard = Self()
    let maximumVideoFrames: Int
    let maximumVideoEdge: Int
    let maximumVisionPatches: Int
    let maximumDenseVisionBytes = 3 * 1_024 * 1_024 * 1_024

    init(maximumVideoFrames: Int = 12, maximumVideoEdge: Int = 384,
         maximumVisionPatches: Int = 6_144) {
        self.maximumVideoFrames = maximumVideoFrames
        self.maximumVideoEdge = maximumVideoEdge
        self.maximumVisionPatches = maximumVisionPatches
    }

    var identifier: String {
        "LLMini.mlx-media-safety-v2/\(maximumVideoFrames)/\(maximumVideoEdge)/\(maximumVisionPatches)/\(maximumDenseVisionBytes)"
    }

    func validate() throws {
        guard (1...12).contains(maximumVideoFrames),
              (1...384).contains(maximumVideoEdge),
              (1...6_144).contains(maximumVisionPatches) else {
            throw MLXMediaSafetyError.invalidPolicy
        }
    }
}

enum MLXMediaSafetyError: String, LocalizedError {
    case invalidPolicy, invalidVideo, localMediaRequired, videoLimit
    case invalidImage, incompatibleResolution, invalidPreparedMedia, visionBudget

    var errorDescription: String? {
        switch self {
        case .invalidPolicy:
            String(localized: "The local media safety configuration is invalid.")
        case .invalidVideo:
            String(localized: "The video could not be safely decoded. Use a valid local video with finite, ordered frames.")
        case .localMediaRequired:
            String(localized: "Local media processing only accepts regular files on this Mac.")
        case .videoLimit:
            String(localized: "The attached video sequence exceeds the local frame or duration safety limit. Shorten it or send fewer videos.")
        case .invalidImage:
            String(localized: "An image has invalid or oversized dimensions and cannot be safely processed.")
        case .incompatibleResolution:
            String(localized: "This model's video processor requires a resolution above the local video safety limit. Use another compatible model or send selected still images.")
        case .invalidPreparedMedia:
            String(localized: "The model's prepared media does not match the bounded input. Generation was stopped before the vision model.")
        case .visionBudget:
            String(localized: "The visual input exceeds the local safety budget. Reduce the visual content in this request.")
        }
    }
}

/// Geometry and runtime identifiers only. No paths, prompts, pixels or answers.
struct MLXMediaSafetySummary: Codable, Equatable, Sendable {
    struct ImageSize: Codable, Equatable, Sendable {
        let width: Int
        let height: Int
        init(_ size: CGSize) { width = Int(size.width.rounded()); height = Int(size.height.rounded()) }
        var label: String { "\(width) × \(height)" }
    }
    struct Grid: Codable, Equatable, Sendable {
        let t: Int
        let h: Int
        let w: Int
        init(_ value: THW) { t = value.t; h = value.h; w = value.w }
    }
    let policyIdentifier: String
    let maximumVideoFrames: Int
    let maximumVideoEdge: Int
    let maximumVisionPatches: Int
    var videoSourceCount = 0
    var suppliedVideoFrameCounts: [Int] = []
    var preparedImageGrids: [Grid] = []
    var preparedVideoGrids: [Grid] = []
    var preparedVisionPatches: Int?
    var estimatedDenseVisionBytes: Int?
    var visionAttentionHeads: Int?
    var qwenGridGuardApplied = false
    var processorIdentifier: String?
    var modelArchitecture: String?
    var currentImageCount = 0
    var historyImageCount = 0
    var sourceImageSizes: [ImageSize] = []
    var boundedImageSizes: [ImageSize] = []
    var predictedImageSizes: [ImageSize] = []
    var preparedImageSizes: [ImageSize] = []
    var effectiveMaximumVisionPatches: Int?
    var plannedVisionPatches: Int?
    var minimumReadableVisionPatches: Int?
    var maximumDenseVisionBytes: Int?
    var maximumMetalBufferBytes: Int?
    var stage = "sourceValidation"
    var outcome = "preparing"

    var resizeNotice: String? {
        guard outcome == "prepared", sourceImageSizes.count == preparedImageSizes.count,
              zip(sourceImageSizes, preparedImageSizes).contains(where: {
                  Double($0.1.width) < Double($0.0.width) * 0.9
                      || Double($0.1.height) < Double($0.0.height) * 0.9
              }) else { return nil }
        let details = zip(sourceImageSizes, preparedImageSizes).enumerated().map { index, sizes in
            String(localized: "Image \(index + 1): \(sizes.0.label) → \(sizes.1.label) pixels")
        }.joined(separator: "\n")
        return String(localized: "Images were resized for joint analysis. Small text may be harder to read; crop important areas for more detail.")
            + "\n" + details
    }

    init(policy: MLXMediaSafetyPolicy) {
        policyIdentifier = policy.identifier
        maximumVideoFrames = policy.maximumVideoFrames
        maximumVideoEdge = policy.maximumVideoEdge
        maximumVisionPatches = policy.maximumVisionPatches
    }
}

struct MLXVisionBudgetError: LocalizedError {
    enum Limit { case patches, denseMemory, metalBuffer, readableResolution }
    let limit: Limit
    let actual: Int
    let maximum: Int
    let summary: MLXMediaSafetySummary

    var errorDescription: String? {
        let reason: String
        switch limit {
        case .patches:
            reason = String(localized: "Visual input requires \(actual) patches; the local limit is \(maximum).")
        case .denseMemory:
            reason = String(localized: "Estimated vision memory is \(actual) bytes; the local limit is \(maximum) bytes.")
        case .metalBuffer:
            reason = String(localized: "Estimated vision buffer size is \(actual) bytes; the device limit is \(maximum) bytes.")
        case .readableResolution:
            reason = String(localized: "These images cannot fit the local visual budget without excessive reduction. Required: \(actual) patches; available: \(maximum).")
        }
        let counts = String(localized: "Images in this request: \(summary.currentImageCount) current, \(summary.historyImageCount) from history.")
        let action = summary.videoSourceCount == 0
            ? String(localized: "Send fewer images together or crop the relevant areas. Reducing file size alone does not reduce visual context.")
            : String(localized: "Send fewer images together or shorten the attached videos.")
        return reason + "\n" + counts + "\n" + action
    }
}

/// Geometry is interpreted only for the pinned runtime's known Qwen VLM routes.
/// Other VLMs still receive bounded native videos, but do not claim THW protection.
struct MLXQwenMediaGeometry: Equatable, Sendable {
    let patchSize: Int
    let mergeSize: Int
    let temporalPatchSize: Int
    let minimumPixels: Int
    let maximumPixels: Int
    let attentionHeads: Int?
    /// The pinned Qwen2/2.5 processors honor per-call pixel overrides and
    /// default to 1,280 merged tokens. Qwen3/3.5 ignores those overrides.
    let usesLegacyImageBudget: Bool

    init(patchSize: Int, mergeSize: Int, temporalPatchSize: Int,
         minimumPixels: Int, maximumPixels: Int, attentionHeads: Int? = nil,
         usesLegacyImageBudget: Bool = false) {
        self.patchSize = patchSize
        self.mergeSize = mergeSize
        self.temporalPatchSize = temporalPatchSize
        self.minimumPixels = minimumPixels
        self.maximumPixels = maximumPixels
        self.attentionHeads = attentionHeads
        self.usesLegacyImageBudget = usesLegacyImageBudget
    }

    static func supports(architecture: String) -> Bool {
        ["qwen2_vl", "qwen2_5_vl", "qwen3_vl", "qwen3_5", "qwen3_5_moe", "qwen4_moe"]
            .contains(architecture.lowercased())
    }

    static func load(architecture: String, directory: URL) throws -> Self? {
        guard supports(architecture: architecture) else { return nil }
        let preprocessor = directory.appendingPathComponent("preprocessor_config.json")
        let path = FileManager.default.fileExists(atPath: preprocessor.path)
            ? preprocessor : directory.appendingPathComponent("processor_config.json")
        let read = try BoundedFileReader.read(at: path, maximumBytes: 1_048_576)
        guard !read.isTruncated else { throw MLXMediaSafetyError.invalidPreparedMedia }
        struct Header: Decodable { let processor_class: String? }
        let decoder = JSONDecoder()
        let header = try decoder.decode(Header.self, from: read.data)
        let processorClass = header.processor_class
            ?? ModelProcessorConfigurationAdapter.impliedProcessorClass(architecture: architecture.lowercased())
        struct VisionHeader: Decodable {
            struct Vision: Decodable { let num_heads: Int? }
            let vision_config: Vision?
        }
        let modelConfig = try BoundedFileReader.read(
            at: directory.appendingPathComponent("config.json"), maximumBytes: 1_048_576)
        guard !modelConfig.isTruncated else { throw MLXMediaSafetyError.invalidPreparedMedia }
        let heads = (try? decoder.decode(VisionHeader.self, from: modelConfig.data))?.vision_config?.num_heads
        switch processorClass {
        case "Qwen2VLProcessor":
            let value = try decoder.decode(Qwen2VLProcessorConfiguration.self, from: read.data)
            return Self(patchSize: value.patchSize, mergeSize: value.mergeSize,
                        temporalPatchSize: value.temporalPatchSize,
                        minimumPixels: value.minPixels, maximumPixels: value.maxPixels, attentionHeads: heads,
                        usesLegacyImageBudget: true)
        case "Qwen2_5_VLProcessor":
            let value = try decoder.decode(Qwen25VLProcessorConfiguration.self, from: read.data)
            return Self(patchSize: value.patchSize, mergeSize: value.mergeSize,
                        temporalPatchSize: value.temporalPatchSize,
                        minimumPixels: value.minPixels, maximumPixels: value.maxPixels, attentionHeads: heads,
                        usesLegacyImageBudget: true)
        case "Qwen3VLProcessor":
            let value = try decoder.decode(Qwen3VLProcessorConfiguration.self, from: read.data)
            return Self(patchSize: value.patchSize, mergeSize: value.mergeSize,
                        temporalPatchSize: value.temporalPatchSize,
                        minimumPixels: value.minPixels, maximumPixels: value.maxPixels, attentionHeads: heads)
        default:
            throw MLXMediaSafetyError.invalidPreparedMedia
        }
    }

    func videoEdge(policy: MLXMediaSafetyPolicy) throws -> Int {
        let factor = try MLXMediaSafetyArithmetic.product(patchSize, mergeSize)
        let area = try MLXMediaSafetyArithmetic.product(policy.maximumVideoEdge, policy.maximumVideoEdge)
        guard factor <= policy.maximumVideoEdge, temporalPatchSize > 0,
              temporalPatchSize <= policy.maximumVideoFrames,
              minimumPixels > 0, minimumPixels <= area,
              maximumPixels >= minimumPixels else {
            throw MLXMediaSafetyError.incompatibleResolution
        }
        return policy.maximumVideoEdge / factor * factor
    }

    /// Predict one still image after MediaProcessing.apply and the pinned
    /// QwenVL.targetSize Float-based smart resize. The wrapper can shrink the
    /// actual image before calling the processor; this method itself neither
    /// changes metadata nor assumes that a requested pixel override is honored.
    func preparedImageSize(
        _ size: CGSize,
        processing: UserInput.Processing
    ) throws -> CGSize {
        let maximumDimension = AttachmentPolicy.maxImageDimension
        // A still is repeated to temporalPatchSize by patchify. Bound that
        // replication to the same native-frame cap used for request videos.
        guard patchSize > 0, patchSize <= maximumDimension,
              mergeSize > 0, mergeSize <= maximumDimension,
              temporalPatchSize > 0,
              temporalPatchSize <= MLXMediaSafetyPolicy.standard.maximumVideoFrames,
              minimumPixels > 0, maximumPixels >= minimumPixels,
              maximumPixels <= 1_000_000_000 else {
            throw MLXMediaSafetyError.invalidPreparedMedia
        }
        let factor = try MLXMediaSafetyArithmetic.product(patchSize, mergeSize)
        guard factor <= maximumDimension else {
            throw MLXMediaSafetyError.invalidPreparedMedia
        }
        func validateSize(_ value: CGSize) throws {
            guard value.width.isFinite, value.height.isFinite,
                  value.width >= 1, value.height >= 1,
                  value.width <= CGFloat(maximumDimension),
                  value.height <= CGFloat(maximumDimension),
                  value.width * value.height <= CGFloat(AttachmentPolicy.maxImagePixels) else {
                throw MLXMediaSafetyError.invalidImage
            }
        }
        try validateSize(size)
        var processed = size
        if let resize = processing.resize {
            try validateSize(resize)
            // MediaProcessing.apply can upscale. Match it exactly here; the
            // wrapper owns its separate no-upscale preprocessing decision.
            let scale = min(resize.width / size.width, resize.height / size.height)
            processed = CGSize(width: size.width * scale, height: size.height * scale)
            try validateSize(processed)
        }
        let height = Int(processed.height)
        let width = Int(processed.width)
        guard height >= factor, width >= factor,
              max(height, width) / min(height, width) <= 200 else {
            throw MLXMediaSafetyError.invalidImage
        }
        let minimum = usesLegacyImageBudget ? (processing.minPixels ?? minimumPixels) : minimumPixels
        let maximum: Int
        if usesLegacyImageBudget {
            let defaultMaximum = try MLXMediaSafetyArithmetic.product(
                1_280, MLXMediaSafetyArithmetic.product(factor, factor))
            maximum = processing.maxPixels ?? min(maximumPixels, defaultMaximum)
        } else {
            maximum = maximumPixels
        }
        guard minimum > 0, maximum >= minimum, maximum <= 1_000_000_000 else {
            throw MLXMediaSafetyError.invalidPreparedMedia
        }
        func dimension(_ multiples: Float) throws -> Int {
            guard multiples.isFinite, multiples >= 1,
                  // The initial nearest-factor rounding may briefly exceed
                  // the source dimension before maxPixels scales it down.
                  multiples <= Float(maximumDimension / factor + 1) else {
                throw MLXMediaSafetyError.invalidImage
            }
            return try MLXMediaSafetyArithmetic.product(Int(multiples), factor)
        }
        var h = try dimension(max(1, round(Float(height) / Float(factor))))
        var w = try dimension(max(1, round(Float(width) / Float(factor))))
        let roundedArea = try MLXMediaSafetyArithmetic.product(h, w)
        let sourceArea = try MLXMediaSafetyArithmetic.product(height, width)
        if roundedArea > maximum {
            let beta = sqrt(Float(sourceArea) / Float(maximum))
            h = try dimension(floor(Float(height) / beta / Float(factor)))
            w = try dimension(floor(Float(width) / beta / Float(factor)))
        } else if roundedArea < minimum {
            let beta = sqrt(Float(minimum) / Float(sourceArea))
            h = try dimension(ceil(Float(height) * beta / Float(factor)))
            w = try dimension(ceil(Float(width) * beta / Float(factor)))
        }
        let result = CGSize(width: w, height: h)
        try validateSize(result)
        return result
    }

    /// patchify pads a single still to one temporal group, hence t == 1.
    /// These are pre-merge vision patches; prompt image tokens divide by m².
    func imagePatches(for size: CGSize, processing: UserInput.Processing) throws -> Int {
        let prepared = try preparedImageSize(size, processing: processing)
        return try MLXMediaSafetyArithmetic.product(
            Int(prepared.height) / patchSize, Int(prepared.width) / patchSize)
    }

    /// Invert the existing dense-attention guard without increasing any
    /// allowance. Qwen concatenates raw patches before building its mask, so
    /// N is the sum across all request media, not a per-image allowance.
    /// The conservative Float32 estimate remains 4 * N² * (heads + 1), with
    /// separate Metal-buffer bounds for the attention and mask allocations.
    func maximumSafePatches(
        policy: MLXMediaSafetyPolicy,
        maximumMetalBufferBytes: Int?
    ) throws -> Int {
        try policy.validate()
        guard let heads = attentionHeads, heads > 0, heads <= 65_536,
              maximumMetalBufferBytes.map({ $0 > 0 }) ?? true else {
            throw MLXMediaSafetyError.invalidPreparedMedia
        }
        func fits(_ patches: Int) -> Bool {
            do {
                let square = try MLXMediaSafetyArithmetic.product(patches, patches)
                let mask = try MLXMediaSafetyArithmetic.product(square, 4)
                let attention = try MLXMediaSafetyArithmetic.product(mask, heads)
                let dense = try MLXMediaSafetyArithmetic.sum(mask, attention)
                return dense <= policy.maximumDenseVisionBytes
                    && (maximumMetalBufferBytes.map { mask <= $0 && attention <= $0 } ?? true)
            } catch {
                // Overflow cannot turn an oversized candidate into an
                // accepted budget, including with malformed head metadata.
                return false
            }
        }
        var lower = 1
        var upper = policy.maximumVisionPatches
        var best = 0
        while lower <= upper {
            let candidate = lower + (upper - lower) / 2
            if fits(candidate) {
                best = candidate
                lower = candidate + 1
            } else {
                upper = candidate - 1
            }
        }
        guard best > 0 else { throw MLXMediaSafetyError.visionBudget }
        return best
    }

    /// Mirrors the pinned Qwen smart-resize geometry, using checked arithmetic
    /// and bounded conversion, without changing its min/max-pixel policy.
    func validateVideoExtent(_ size: CGSize, policy: MLXMediaSafetyPolicy) throws {
        _ = try videoEdge(policy: policy)
        guard size.width.isFinite, size.height.isFinite,
              size.width >= 1, size.height >= 1,
              size.width <= CGFloat(policy.maximumVideoEdge),
              size.height <= CGFloat(policy.maximumVideoEdge) else {
            throw MLXMediaSafetyError.invalidVideo
        }
        let factor = try MLXMediaSafetyArithmetic.product(patchSize, mergeSize)
        let height = Int(size.height)
        let width = Int(size.width)
        guard height > 0, width > 0 else { throw MLXMediaSafetyError.invalidVideo }
        func dimension(_ value: Float) throws -> Int {
            guard value.isFinite, value > 0,
                  value <= Float(policy.maximumVideoEdge / factor) else {
                throw MLXMediaSafetyError.incompatibleResolution
            }
            return try MLXMediaSafetyArithmetic.product(Int(value), factor)
        }
        var h = max(factor, Int(round(Float(height) / Float(factor))) * factor)
        var w = max(factor, Int(round(Float(width) / Float(factor))) * factor)
        let roundedArea = try MLXMediaSafetyArithmetic.product(h, w)
        let sourceArea = try MLXMediaSafetyArithmetic.product(height, width)
        if roundedArea > maximumPixels {
            let beta = sqrt(Float(sourceArea) / Float(maximumPixels))
            h = try dimension(floor(Float(height) / beta / Float(factor)))
            w = try dimension(floor(Float(width) / beta / Float(factor)))
        } else if roundedArea < minimumPixels {
            let beta = sqrt(Float(minimumPixels) / Float(sourceArea))
            h = try dimension(ceil(Float(height) * beta / Float(factor)))
            w = try dimension(ceil(Float(width) * beta / Float(factor)))
        }
        guard h <= policy.maximumVideoEdge, w <= policy.maximumVideoEdge else {
            throw MLXMediaSafetyError.incompatibleResolution
        }
    }
}

enum MLXMediaSafetyArithmetic {
    static func product(_ lhs: Int, _ rhs: Int) throws -> Int {
        let result = lhs.multipliedReportingOverflow(by: rhs)
        guard lhs > 0, rhs > 0, !result.overflow else {
            throw MLXMediaSafetyError.invalidPreparedMedia
        }
        return result.partialValue
    }

    static func sum(_ lhs: Int, _ rhs: Int) throws -> Int {
        let result = lhs.addingReportingOverflow(rhs)
        guard lhs >= 0, rhs >= 0, !result.overflow else {
            throw MLXMediaSafetyError.invalidPreparedMedia
        }
        return result.partialValue
    }

    static func patches(_ grids: [THW]) throws -> Int {
        try grids.reduce(0) { total, grid in
            try sum(total, product(product(grid.t, grid.h), grid.w))
        }
    }
}

/// Wraps the actual processor once at model load, so ChatSession, full-history
/// generation, and exact context preflight all share the same safety boundary.
final class BoundedMLXMediaProcessor: UserInputProcessor, @unchecked Sendable {
    private let base: any UserInputProcessor
    let policy: MLXMediaSafetyPolicy
    let qwenGeometry: MLXQwenMediaGeometry?
    private let maximumMetalBufferBytes: Int?
    private let modelArchitecture: String?
    private let summaryLock = NSLock()
    private var lastSummary: MLXMediaSafetySummary?

    init(base: any UserInputProcessor, policy: MLXMediaSafetyPolicy = .standard,
         qwenGeometry: MLXQwenMediaGeometry? = nil,
         modelArchitecture: String? = nil,
         maximumMetalBufferBytes: Int? = MTLCreateSystemDefaultDevice()?.maxBufferLength) {
        self.base = base
        self.policy = policy
        self.qwenGeometry = qwenGeometry
        self.modelArchitecture = modelArchitecture
        self.maximumMetalBufferBytes = maximumMetalBufferBytes
    }

    var readOnlySummary: MLXMediaSafetySummary? {
        summaryLock.lock()
        defer { summaryLock.unlock() }
        return lastSummary
    }

    private func record(_ summary: MLXMediaSafetySummary) {
        summaryLock.lock()
        defer { summaryLock.unlock() }
        lastSummary = summary
    }

    func prepare(input: UserInput) async throws -> LMInput {
        var summary = MLXMediaSafetySummary(policy: policy)
        summary.processorIdentifier = String(reflecting: type(of: base))
        summary.modelArchitecture = modelArchitecture
        summary.maximumDenseVisionBytes = policy.maximumDenseVisionBytes
        summary.maximumMetalBufferBytes = maximumMetalBufferBytes
        record(summary)
        do {
            try policy.validate()
            try Task.checkCancellation()
            var bounded = input
            // Structured messages are authoritative; do not let an independently
            // changed flattened array leave stale original videos in the prompt.
            if case .chat(let messages) = bounded.prompt { bounded.prompt = .chat(messages) }
            if case .chat(let messages) = bounded.prompt,
               let current = messages.lastIndex(where: { $0.role == .user }) {
                summary.currentImageCount = messages[current].images.count
                summary.historyImageCount = bounded.images.count - summary.currentImageCount
            } else {
                summary.currentImageCount = bounded.images.count
            }
            summary.videoSourceCount = bounded.videos.count
            guard bounded.videos.count <= policy.maximumVideoFrames else {
                throw MLXMediaSafetyError.videoLimit
            }
            if !bounded.videos.isEmpty {
                let edge = try qwenGeometry?.videoEdge(policy: policy) ?? policy.maximumVideoEdge
                let sources = try await inspectVideos(bounded.videos)
                let counts = Self.frameCounts(sources: sources.map { ($0.duration, $0.availableFrames) },
                                             maximum: policy.maximumVideoFrames)
                var videos: [UserInput.Video] = []
                for (source, count) in zip(sources, counts) {
                    try Task.checkCancellation()
                    let frames = try await extract(source: source, count: count, edge: edge)
                    summary.suppliedVideoFrameCounts.append(frames.count)
                    videos.append(.frames(frames))
                }
                let images = bounded.images
                Self.replaceMedia(in: &bounded, images: images, videos: videos)
            }
            try prepareImages(in: &bounded, summary: &summary)
            // Shared resize must not regrow either planned stills or bounded
            // video frames. Model-owned smart resize remains enabled.
            if !bounded.images.isEmpty || !bounded.videos.isEmpty { bounded.processing.resize = nil }
            summary.stage = "processorPreparation"
            record(summary)
            try Task.checkCancellation()
            if let geometry = qwenGeometry, !bounded.images.isEmpty || !bounded.videos.isEmpty {
                guard let heads = geometry.attentionHeads, heads > 0 else {
                    throw MLXMediaSafetyError.invalidPreparedMedia
                }
            }
            let prepared = try await base.prepare(input: bounded)
            try Task.checkCancellation()
            summary.stage = "preparedValidation"
            summary.preparedImageGrids = Array((prepared.image?.frames ?? []).prefix(64)).map(MLXMediaSafetySummary.Grid.init)
            summary.preparedVideoGrids = Array((prepared.video?.frames ?? []).prefix(12)).map(MLXMediaSafetySummary.Grid.init)
            if let geometry = qwenGeometry {
                summary.qwenGridGuardApplied = true
                let pixelWidth: Int?
                if bounded.images.isEmpty && bounded.videos.isEmpty {
                    pixelWidth = nil
                } else {
                    pixelWidth = try MLXMediaSafetyArithmetic.product(
                        MLXMediaSafetyArithmetic.product(3, geometry.temporalPatchSize),
                        MLXMediaSafetyArithmetic.product(geometry.patchSize, geometry.patchSize))
                }
                let imagePatches = try Self.validateGrids(prepared.image?.frames,
                    pixelShape: prepared.image?.pixels.shape, expectedSources: bounded.images.count,
                    expectedPixelWidth: pixelWidth)
                let videoPatches = try Self.validateGrids(prepared.video?.frames,
                    pixelShape: prepared.video?.pixels.shape, expectedSources: bounded.videos.count,
                    expectedPixelWidth: pixelWidth)
                let total = try MLXMediaSafetyArithmetic.sum(imagePatches, videoPatches)
                summary.preparedVisionPatches = total
                summary.preparedImageSizes = try (prepared.image?.frames ?? []).map { grid in
                    MLXMediaSafetySummary.ImageSize(CGSize(
                        width: try MLXMediaSafetyArithmetic.product(grid.w, geometry.patchSize),
                        height: try MLXMediaSafetyArithmetic.product(grid.h, geometry.patchSize)))
                }
                guard summary.preparedImageSizes == summary.predictedImageSizes else {
                    throw MLXMediaSafetyError.invalidPreparedMedia
                }
                guard total <= policy.maximumVisionPatches else {
                    throw MLXVisionBudgetError(limit: .patches, actual: total,
                        maximum: policy.maximumVisionPatches, summary: summary)
                }
                if total > 0 {
                    guard let heads = geometry.attentionHeads, heads > 0 else {
                        throw MLXMediaSafetyError.invalidPreparedMedia
                    }
                    summary.visionAttentionHeads = heads
                    let maskBytes = try MLXMediaSafetyArithmetic.product(
                        MLXMediaSafetyArithmetic.product(total, total), 4)
                    let attentionBytes = try MLXMediaSafetyArithmetic.product(maskBytes, heads)
                    let denseBytes = try MLXMediaSafetyArithmetic.sum(attentionBytes, maskBytes)
                    summary.estimatedDenseVisionBytes = denseBytes
                    guard denseBytes <= policy.maximumDenseVisionBytes else {
                        throw MLXVisionBudgetError(limit: .denseMemory, actual: denseBytes,
                            maximum: policy.maximumDenseVisionBytes, summary: summary)
                    }
                    if let maximumMetalBufferBytes,
                       max(attentionBytes, maskBytes) > maximumMetalBufferBytes {
                        throw MLXVisionBudgetError(limit: .metalBuffer, actual: max(attentionBytes, maskBytes),
                            maximum: maximumMetalBufferBytes, summary: summary)
                    }
                }
                for (grid, suppliedCount) in zip(prepared.video?.frames ?? [], summary.suppliedVideoFrameCounts) {
                    let width = try MLXMediaSafetyArithmetic.product(grid.w, geometry.patchSize)
                    let height = try MLXMediaSafetyArithmetic.product(grid.h, geometry.patchSize)
                    let paddedFrames = try MLXMediaSafetyArithmetic.product(grid.t, geometry.temporalPatchSize)
                    let padding = geometry.temporalPatchSize - 1
                    let roundedInput = try MLXMediaSafetyArithmetic.sum(suppliedCount, padding)
                        / geometry.temporalPatchSize * geometry.temporalPatchSize
                    guard width <= policy.maximumVideoEdge, height <= policy.maximumVideoEdge,
                          paddedFrames <= roundedInput else {
                        throw MLXMediaSafetyError.invalidPreparedMedia
                    }
                }
            }
            summary.outcome = "prepared"
            summary.stage = "readyForVision"
            record(summary)
            return prepared
        } catch {
            summary.outcome = (error as? MLXMediaSafetyError)?.rawValue
                ?? (error is MLXVisionBudgetError ? "visionBudget"
                    : error is CancellationError ? "cancelled" : "processorError")
            record(summary)
            throw error
        }
    }

    /// Plan against the same in-memory images passed to the processor. Source
    /// decoding limits are separate from the smaller model-input budget.
    private func prepareImages(in input: inout UserInput, summary: inout MLXMediaSafetySummary) throws {
        guard !input.images.isEmpty else { return }
        var processing = input.processing
        let resize = processing.resize
        if let resize { try Self.validateExtent(CGRect(origin: .zero, size: resize), image: true) }
        processing.resize = nil
        let minimumSide = try qwenGeometry.map {
            try MLXMediaSafetyArithmetic.product($0.patchSize, $0.mergeSize)
        } ?? 1
        let nominalImages = try input.images.map { source -> CIImage in
            try Task.checkCancellation()
            let decoded = try Self.decodeImage(source)
            summary.sourceImageSizes.append(.init(decoded.extent.size))
            let requestedScale = resize.map { min(1, $0.width / decoded.extent.width, $0.height / decoded.extent.height) } ?? 1
            // Only the model's minimum patch side may require enlargement
            // (e.g. a 16px icon). Never enlarge ordinary reduced screenshots.
            let scale = max(requestedScale, CGFloat(minimumSide) / decoded.extent.width,
                            CGFloat(minimumSide) / decoded.extent.height)
            let image = decoded.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            try Self.validateExtent(image.extent, image: true)
            return image
        }
        var images = nominalImages
        if let geometry = qwenGeometry {
            summary.stage = "imageBudgetPlanning"
            let safePatches = try geometry.maximumSafePatches(policy: policy,
                maximumMetalBufferBytes: maximumMetalBufferBytes)
            summary.effectiveMaximumVisionPatches = safePatches
            summary.visionAttentionHeads = geometry.attentionHeads
            let factor = try MLXMediaSafetyArithmetic.product(geometry.patchSize, geometry.mergeSize)
            func scaledImage(_ image: CIImage, scale: CGFloat) -> CIImage {
                // Never make an already-small image too narrow for patchify.
                let floorScale = min(1, max(CGFloat(factor) / image.extent.width,
                                           CGFloat(factor) / image.extent.height))
                let value = max(scale, floorScale)
                return image.transformed(by: CGAffineTransform(scaleX: value, y: value))
            }
            func patchCount(scale: CGFloat) throws -> Int {
                try nominalImages.reduce(0) { count, image in
                    try MLXMediaSafetyArithmetic.sum(count,
                        geometry.imagePatches(for: scaledImage(image, scale: scale).extent.size, processing: processing))
                }
            }
            summary.boundedImageSizes = nominalImages.map { .init($0.extent.size) }
            summary.predictedImageSizes = try nominalImages.map {
                .init(try geometry.preparedImageSize($0.extent.size, processing: processing))
            }
            summary.plannedVisionPatches = try patchCount(scale: 1)
            // Keep the existing video sampling/geometry budget independent.
            // Its actual combined grids still pass the checks below. Only
            // still-only requests receive this joint resolution adjustment.
            if input.videos.isEmpty, (summary.plannedVisionPatches ?? 0) > safePatches {
                // Limit additional loss to one quarter of the ordinary input
                // edge (1024 -> at least 768 before patch-grid rounding).
                // Do not silently turn text-heavy screenshots into thumbnails.
                var lower: CGFloat = 0.75
                var upper: CGFloat = 1
                let minimumPatches = try patchCount(scale: lower)
                summary.minimumReadableVisionPatches = minimumPatches
                guard minimumPatches <= safePatches else {
                    throw MLXVisionBudgetError(limit: .readableResolution, actual: minimumPatches,
                        maximum: safePatches, summary: summary)
                }
                for _ in 0..<24 {
                    try Task.checkCancellation()
                    let candidate = (lower + upper) / 2
                    if try patchCount(scale: candidate) <= safePatches { lower = candidate }
                    else { upper = candidate }
                }
                images = nominalImages.map { scaledImage($0, scale: lower) }
            }
            summary.predictedImageSizes = try images.map {
                .init(try geometry.preparedImageSize($0.extent.size, processing: processing))
            }
            if input.videos.isEmpty {
                let total = try images.reduce(0) { count, image in
                    try MLXMediaSafetyArithmetic.sum(count,
                        geometry.imagePatches(for: image.extent.size, processing: processing))
                }
                summary.plannedVisionPatches = total
                guard total <= safePatches else {
                    throw MLXVisionBudgetError(limit: .patches, actual: total,
                        maximum: safePatches, summary: summary)
                }
            }
        }
        summary.boundedImageSizes = images.map { .init($0.extent.size) }
        let videos = input.videos
        Self.replaceMedia(in: &input, images: images.map { .ciImage($0) }, videos: videos)
    }

    /// Normal-chat preflight and generation share this immutable, bounded
    /// snapshot. A later retry reads the file again; no cross-run image cache.
    static func imageSnapshot(at url: URL) throws -> UserInput.Image {
        .ciImage(try decodeImage(.url(url)))
    }

    private static func decodeImage(_ image: UserInput.Image) throws -> CIImage {
        let decoded: CIImage
        switch image {
        case .url(let url):
            try validateLocalFile(url, maximumBytes: AttachmentPolicy.maxImageBytes)
            let snapshot = try BoundedFileReader.read(at: url, maximumBytes: AttachmentPolicy.maxImageBytes)
            guard !snapshot.isTruncated,
                  let source = CGImageSourceCreateWithData(snapshot.data as CFData,
                    [kCGImageSourceShouldCache: false] as CFDictionary),
                  AttachmentPolicy.imageSourceIsAllowed(source),
                  let result = CIImage(data: snapshot.data) else {
                throw MLXMediaSafetyError.invalidImage
            }
            decoded = result
        case .array(let array):
            guard array.ndim == 3, array.shape.allSatisfy({
                $0 > 0 && $0 <= AttachmentPolicy.maxImageDimension
            }), array.size <= AttachmentPolicy.maxImagePixels * 4 else {
                throw MLXMediaSafetyError.invalidImage
            }
            decoded = try image.asCIImage()
        case .ciImage(let value):
            decoded = value
        }
        try validateExtent(decoded.extent, image: true)
        return decoded
    }

    static func validateGrids(_ grids: [THW]?, pixelShape: [Int]?, expectedSources: Int,
                              expectedPixelWidth: Int? = nil) throws -> Int {
        guard expectedSources > 0 else {
            guard grids == nil, pixelShape == nil else { throw MLXMediaSafetyError.invalidPreparedMedia }
            return 0
        }
        guard let grids, grids.count == expectedSources, let pixelShape,
              pixelShape.count == 2, pixelShape.allSatisfy({ $0 > 0 }) else {
            throw MLXMediaSafetyError.invalidPreparedMedia
        }
        let count = try MLXMediaSafetyArithmetic.patches(grids)
        guard pixelShape[0] == count,
              expectedPixelWidth.map({ pixelShape[1] == $0 }) ?? true else {
            throw MLXMediaSafetyError.invalidPreparedMedia
        }
        return count
    }

    private static func replaceMedia(in input: inout UserInput,
                                     images: [UserInput.Image], videos: [UserInput.Video]) {
        if case .chat(var messages) = input.prompt {
            var imageOffset = 0
            var videoOffset = 0
            for index in messages.indices {
                let imageCount = messages[index].images.count
                let videoCount = messages[index].videos.count
                messages[index].images = Array(images[imageOffset..<(imageOffset + imageCount)])
                messages[index].videos = Array(videos[videoOffset..<(videoOffset + videoCount)])
                imageOffset += imageCount
                videoOffset += videoCount
            }
            input.prompt = .chat(messages)
        } else {
            input.images = images
            input.videos = videos
        }
    }

    private struct VideoSource {
        let video: UserInput.Video
        let duration: Double
        let availableFrames: Int?
    }

    static func frameCounts(sources: [(duration: Double, availableFrames: Int?)], maximum: Int) -> [Int] {
        guard (1...12).contains(maximum), !sources.isEmpty, sources.count <= maximum,
              sources.allSatisfy({ $0.duration.isFinite && $0.duration >= 0
                  && ($0.availableFrames.map { $0 > 0 } ?? true) }) else { return [] }
        var counts = sources.map { source in
            min(maximum, source.availableFrames ?? maximum,
                max(1, Int(ceil(min(60, max(0, source.duration)) * 2))))
        }
        while counts.reduce(0, +) > maximum {
            guard let index = counts.indices.max(by: { counts[$0] < counts[$1] }), counts[index] > 1 else { break }
            counts[index] -= 1
        }
        return counts
    }

    private func inspectVideos(_ videos: [UserInput.Video]) async throws -> [VideoSource] {
        var result: [VideoSource] = []
        var aggregateDuration = 0.0
        for video in videos {
            try Task.checkCancellation()
            let duration: Double
            let available: Int?
            switch video {
            case .frames(let frames):
                guard !frames.isEmpty, frames.count <= 3_600 else { throw MLXMediaSafetyError.videoLimit }
                var prior: Double?
                for frame in frames {
                    try Task.checkCancellation()
                    try Self.validateExtent(frame.frame.extent, image: false)
                    let seconds = frame.timeStamp.seconds
                    guard frame.timeStamp.isNumeric, seconds.isFinite,
                          prior.map({ seconds >= $0 }) ?? true else { throw MLXMediaSafetyError.invalidVideo }
                    prior = seconds
                }
                duration = frames.last!.timeStamp.seconds - frames.first!.timeStamp.seconds
                available = frames.count
            case .url(let url):
                try Self.validateLocalFile(url, maximumBytes: AttachmentPolicy.maxVideoBytes)
                duration = try await Self.assetDuration(AVURLAsset(url: url))
                available = nil
            case .avAsset(let asset):
                guard let local = asset as? AVURLAsset else { throw MLXMediaSafetyError.localMediaRequired }
                try Self.validateLocalFile(local.url, maximumBytes: AttachmentPolicy.maxVideoBytes)
                duration = try await Self.assetDuration(local)
                available = nil
            }
            guard duration.isFinite, duration >= 0, duration <= 60 else { throw MLXMediaSafetyError.videoLimit }
            aggregateDuration += duration
            guard aggregateDuration.isFinite, aggregateDuration <= 60 else { throw MLXMediaSafetyError.videoLimit }
            result.append(VideoSource(video: video, duration: duration, availableFrames: available))
        }
        return result
    }

    private static func validateLocalFile(_ url: URL, maximumBytes: Int) throws {
        guard url.isFileURL, url.host == nil || url.host == "" || url.host == "localhost" else {
            throw MLXMediaSafetyError.localMediaRequired
        }
        let values = try url.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
        guard values.isRegularFile == true, let bytes = values.fileSize,
              bytes > 0, bytes <= maximumBytes else { throw MLXMediaSafetyError.localMediaRequired }
    }

    /// Geometry-only validation: large permitted source images can be resized
    /// without first allocating a source-sized raster in a safety test.
    static func validateExtent(_ extent: CGRect, image: Bool) throws {
        let width = extent.width
        let height = extent.height
        let maximumDimension = image ? AttachmentPolicy.maxImageDimension : AttachmentPolicy.maxVideoDimension
        let maximumPixels = image ? AttachmentPolicy.maxImagePixels : AttachmentPolicy.maxVideoPixels
        guard !extent.isNull, !extent.isInfinite, extent.origin.x.isFinite, extent.origin.y.isFinite,
              width.isFinite, height.isFinite, width >= 1, height >= 1,
              width <= CGFloat(maximumDimension), height <= CGFloat(maximumDimension),
              width * height <= CGFloat(maximumPixels) else {
            throw image ? MLXMediaSafetyError.invalidImage : MLXMediaSafetyError.invalidVideo
        }
    }

    private static func assetDuration(_ asset: AVURLAsset) async throws -> Double {
        let duration = try await asset.load(.duration)
        guard duration.isNumeric, duration.seconds.isFinite, duration.seconds > 0 else {
            throw MLXMediaSafetyError.invalidVideo
        }
        let tracks = try await asset.loadTracks(withMediaType: .video)
        guard !tracks.isEmpty, tracks.count <= 16 else { throw MLXMediaSafetyError.invalidVideo }
        for track in tracks {
            try Task.checkCancellation()
            let size = try await track.load(.naturalSize)
            try validateExtent(CGRect(origin: .zero, size: size), image: false)
        }
        return duration.seconds
    }

    private func extract(source: VideoSource, count: Int, edge: Int) async throws -> [UserInput.VideoFrame] {
        guard count > 0, count <= policy.maximumVideoFrames else { throw MLXMediaSafetyError.videoLimit }
        var frames: [UserInput.VideoFrame] = []
        switch source.video {
        case .frames(let original):
            for index in 0..<count {
                let selected = count == 1 ? 0 : index * (original.count - 1) / (count - 1)
                frames.append(original[selected])
            }
        case .url, .avAsset:
            let asset: AVAsset
            switch source.video {
            case .url(let url): asset = AVURLAsset(url: url)
            case .avAsset(let value): asset = value
            case .frames: throw MLXMediaSafetyError.invalidVideo
            }
            let generator = AVAssetImageGenerator(asset: asset)
            generator.appliesPreferredTrackTransform = true
            generator.maximumSize = CGSize(width: edge, height: edge)
            generator.requestedTimeToleranceBefore = .zero
            generator.requestedTimeToleranceAfter = .zero
            defer { generator.cancelAllCGImageGeneration() }
            for index in 0..<count {
                try Task.checkCancellation()
                let end = source.duration - min(0.001, source.duration / 1_000)
                let seconds = count == 1 ? 0 : end * Double(index) / Double(count - 1)
                let (image, actual) = try await generator.image(at: CMTime(seconds: seconds, preferredTimescale: 60_000))
                try Task.checkCancellation()
                frames.append(.init(frame: CIImage(cgImage: image), timeStamp: actual))
            }
        }
        guard let first = frames.first, first.timeStamp.isNumeric else { throw MLXMediaSafetyError.invalidVideo }
        var previous = -Double.infinity
        return try frames.map { frame in
            try Task.checkCancellation()
            try Self.validateExtent(frame.frame.extent, image: false)
            let time = CMTimeSubtract(frame.timeStamp, first.timeStamp)
            guard time.isNumeric, time.seconds.isFinite, time.seconds >= previous else {
                throw MLXMediaSafetyError.invalidVideo
            }
            previous = time.seconds
            let size = frame.frame.extent.size
            let scale = min(1, CGFloat(edge) / max(size.width, size.height))
            let bounded = frame.frame.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
            try Self.validateExtent(bounded.extent, image: false)
            try qwenGeometry?.validateVideoExtent(bounded.extent.size, policy: policy)
            return .init(frame: bounded, timeStamp: time)
        }
    }
}
