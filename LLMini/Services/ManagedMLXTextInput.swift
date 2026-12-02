import Foundation
import AVFoundation
import CoreImage
import CoreMedia
import MLXLMCommon

/// Only immutable Swift/CG snapshots cross into native preparation. SDK
/// Chat.Message can retain mutable MLX arrays and non-Sendable CIImage graphs;
/// retaining the transcript while sending those same graphs is not ownership.
/// Local media URLs stay URLs; in-memory media becomes immutable CG pixels.
struct OwnedMLXUserInput: Sendable {
    private enum Image: Sendable {
        case url(URL)
        case pixels(CGImage, CGRect)

        init(_ image: UserInput.Image) throws {
            try Task.checkCancellation()
            if case .url(let url) = image { self = .url(url); return }
            let decoded = try image.asCIImage()
            try BoundedMLXMediaProcessor.validateExtent(decoded.extent, image: true)
            let extent = decoded.extent
            // CGImage's SDK Sendable conformance represents immutable pixel
            // storage. Render a lazy/mutable source once before transfer.
            try Task.checkCancellation()
            guard let pixels = decoded.cgImage ?? CIContext(options: [.cacheIntermediates: false])
                .createCGImage(decoded, from: extent, format: .RGBAf,
                               colorSpace: decoded.colorSpace ?? CGColorSpaceCreateDeviceRGB())
            else { throw MLXMediaSafetyError.invalidImage }
            self = .pixels(pixels, extent)
        }

        func materialize() -> UserInput.Image {
            switch self {
            case .url(let url): return .url(url)
            case .pixels(let pixels, let extent):
                return .ciImage(CIImage(cgImage: pixels).transformed(by:
                    CGAffineTransform(translationX: extent.origin.x, y: extent.origin.y))
                    .cropped(to: extent))
            }
        }
    }
    private struct Frame: Sendable {
        let image: Image
        let value: Int64, scale: Int32, flags: UInt32, epoch: Int64
        init(_ frame: UserInput.VideoFrame) throws {
            try BoundedMLXMediaProcessor.validateExtent(frame.frame.extent, image: false)
            image = try Image(.ciImage(frame.frame))
            value = frame.timeStamp.value; scale = frame.timeStamp.timescale
            flags = frame.timeStamp.flags.rawValue; epoch = frame.timeStamp.epoch
        }
        func materialize() throws -> UserInput.VideoFrame {
            .init(frame: try image.materialize().asCIImage(),
                  timeStamp: CMTime(value: value, timescale: scale,
                                    flags: .init(rawValue: flags), epoch: epoch))
        }
    }
    private enum Video: Sendable {
        case url(URL)
        case frames([Frame])
        init(_ video: UserInput.Video) throws {
            switch video {
            case .url(let url): self = .url(url)
            case .avAsset(let asset):
                guard let asset = asset as? AVURLAsset else { throw MLXMediaSafetyError.localMediaRequired }
                self = .url(asset.url)
            case .frames(let frames):
                guard !frames.isEmpty, frames.count <= MLXMediaSafetyPolicy.standard.maximumVideoFrames
                else { throw MLXMediaSafetyError.videoLimit }
                self = .frames(try frames.map(Frame.init))
            }
        }
        func materialize() throws -> UserInput.Video {
            switch self {
            case .url(let url): return .url(url)
            case .frames(let frames): return .frames(try frames.map { try $0.materialize() })
            }
        }
    }
    private struct Message: Sendable {
        let role: Chat.Message.Role, content: String, tool: Chat.Message.Tool?
        let images: [Image], videos: [Video]
        init(_ message: Chat.Message) throws {
            guard message.audios.isEmpty else { throw MLXMediaSafetyError.invalidPreparedMedia }
            role = message.role; content = message.content; tool = message.tool
            images = try message.images.map(Image.init); videos = try message.videos.map(Video.init)
        }
        func materialize() throws -> Chat.Message {
            .init(role: role, content: content, images: images.map { $0.materialize() },
                  videos: try videos.map { try $0.materialize() }, tool: tool)
        }
    }
    private enum Prompt: Sendable { case text(String), messages([MLXLMCommon.Message]), chat([Message]) }
    private let prompt: Prompt
    private let images: [Image], videos: [Video]
    private let processing: UserInput.Processing
    private let tools: [ToolSpec]?
    private let additionalContext: [String: any Sendable]?

    /// Reject an oversized aggregate of lazy media before rendering ANY of
    /// it. Float RGBA preserves source precision, at most16 bytes per pixel;
    /// the conservative row alignment also covers CoreGraphics staging.
    private static func pixelBytes(_ extent: CGRect, image: Bool) throws -> Int {
        try BoundedMLXMediaProcessor.validateExtent(extent, image: image)
        let width = Int(ceil(extent.width)), height = Int(ceil(extent.height))
        let row = ((width * 16 + 255) / 256) * 256
        let bytes = row.multipliedReportingOverflow(by: height)
        guard !bytes.overflow else { throw MLXMediaSafetyError.visionBudget }
        return bytes.partialValue
    }
    private static func pixelBytes(_ image: UserInput.Image) throws -> Int {
        switch image {
        case .url: return 0
        case .ciImage(let image):
            let estimate = try pixelBytes(image.extent, image: true)
            if let pixels = image.cgImage {
                let actual = pixels.bytesPerRow.multipliedReportingOverflow(by: pixels.height)
                guard !actual.overflow else { throw MLXMediaSafetyError.visionBudget }
                return max(estimate, actual.partialValue)
            }
            return estimate
        case .array(let array):
            guard array.ndim == 3, array.shape.allSatisfy({ $0 > 0 && $0 <= AttachmentPolicy.maxImageDimension })
            else { throw MLXMediaSafetyError.invalidImage }
            let planar = array.dim(0) == 3 || array.dim(0) == 4
            return try pixelBytes(CGRect(x: 0, y: 0,
                width: array.dim(planar ? 2 : 1), height: array.dim(planar ? 1 : 0)), image: true)
        }
    }
    private static func validatePixelStaging(_ input: UserInput) throws {
        var total = 0
        let limit = MLXMediaSafetyPolicy.standard.maximumDenseVisionBytes
        func reserve(_ bytes: Int) throws {
            try Task.checkCancellation()
            guard bytes <= limit - total else { throw MLXMediaSafetyError.visionBudget }
            total += bytes
        }
        func videos(_ videos: [UserInput.Video]) throws {
            for video in videos {
                try Task.checkCancellation()
                if case .frames(let frames) = video {
                    guard !frames.isEmpty, frames.count <= MLXMediaSafetyPolicy.standard.maximumVideoFrames
                    else { throw MLXMediaSafetyError.videoLimit }
                    for frame in frames { try reserve(pixelBytes(frame.frame.extent, image: false)) }
                }
            }
        }
        if case .chat(let messages) = input.prompt {
            for message in messages {
                for image in message.images { try reserve(pixelBytes(image)) }
                try videos(message.videos)
            }
        } else {
            for image in input.images { try reserve(pixelBytes(image)) }
            try videos(input.videos)
        }
    }

    init(_ input: UserInput) throws {
        try Self.validatePixelStaging(input)
        guard input.audios.isEmpty else { throw MLXMediaSafetyError.invalidPreparedMedia }
        switch input.prompt {
        case .text(let text): prompt = .text(text)
        case .messages(let messages): prompt = .messages(messages)
        case .chat(let messages): prompt = .chat(try messages.map(Message.init))
        }
        // A structured prompt already owns its media; avoid evaluating or
        // retaining a duplicate snapshot of its flattened SDK convenience list.
        if case .chat = input.prompt { images = []; videos = [] }
        else { images = try input.images.map(Image.init); videos = try input.videos.map(Video.init) }
        processing = input.processing; tools = input.tools; additionalContext = input.additionalContext
    }

    nonisolated func materialize() throws -> sending UserInput {
        switch prompt {
        case .chat(let messages):
            return UserInput(chat: try messages.map { try $0.materialize() }, processing: processing,
                             tools: tools, additionalContext: additionalContext)
        case .messages(let messages):
            var input = UserInput(messages: messages, tools: tools, additionalContext: additionalContext)
            input.processing = processing
            input.images = images.map { $0.materialize() }; input.videos = try videos.map { try $0.materialize() }
            return input
        case .text(let text):
            var input = UserInput(prompt: text, tools: tools, additionalContext: additionalContext)
            input.prompt = .text(text); input.processing = processing
            input.images = images.map { $0.materialize() }; input.videos = try videos.map { try $0.materialize() }
            return input
        }
    }
}

/// Matches the pinned ordinary ChatSession's UserInput constructor exactly for
/// its already-required fresh text history. It never formats a chat template.
enum ManagedMLXTextInput {
    static func make(messages: [Chat.Message],
                     additionalContext: [String: any Sendable]?) throws -> UserInput {
        guard !messages.isEmpty,
              messages.allSatisfy({ message in
                  guard case nil = message.tool else { return false }
                  return message.images.isEmpty && message.videos.isEmpty && message.audios.isEmpty && message.role != .tool
              }) else {
            throw ManagedModelMemoryError.textOnly
        }
        return UserInput(chat: messages, processing: .init(resize: CGSize(width: 1024, height: 1024)),
            tools: nil, additionalContext: additionalContext)
    }
}
