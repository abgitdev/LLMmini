import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers
import XCTest
@testable import LLMini

final class AgentAttachmentSnapshotTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = TestFixtureDirectory.root.appendingPathComponent(
            "AgentAttachments-\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
    }

    override func tearDownWithError() throws {
        if let root { try FileManager.default.removeItem(at: root) }
    }

    func testVisualSnapshotRoundTripsIdentityWithoutEmbeddingFileBytes() async throws {
        let image = try makeImage()
        let snapshot = try await capture(images: [image])
        let data = try JSONEncoder().encode(snapshot)
        let restored = try JSONDecoder().decode(AgentAttachmentSnapshot.self, from: data)
        XCTAssertEqual(restored, snapshot)
        XCTAssertNotEqual(restored.imageURLs, [image])
        XCTAssertEqual(restored.images.first?.originalPath, image.path)
        XCTAssertEqual(try Data(contentsOf: XCTUnwrap(restored.imageURLs.first)), try Data(contentsOf: image))
        XCTAssertTrue(restored.videoURLs.isEmpty)
        XCTAssertTrue(restored.hasVisualMedia)
        XCTAssertFalse(restored.isEmpty)
        XCTAssertEqual(restored.images.first?.size, try BoundedFileReader.identity(at: image).size)
        XCTAssertLessThan(data.count, 2_048)
        try restored.validateSources()
    }

    func testP1CPersistedPreparationRejectsMalformedEnvelopeWithoutReopeningFrozenDocuments() async throws {
        let image = try makeImage(), document = root.appendingPathComponent("input.txt")
        try Data("Frozen receipt document.".utf8).write(to: document)
        let input = try await PreparedAttachmentInput.capture(images: [image], videos: [], documents: [document])
        let bytes = try input.encoded()
        try FileManager.default.removeItem(at: document)
        let restored = try PreparedAttachmentInput.decode(bytes)
        XCTAssertEqual(restored, input)
        try await restored.validateFresh()
        XCTAssertTrue(restored.matches(images: [image], videos: [], documents: [document]))
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
        object["documentPaths"] = ["relative.txt"]
        XCTAssertThrowsError(try PreparedAttachmentInput.decode(JSONSerialization.data(withJSONObject: object)))
        object = try XCTUnwrap(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
        var snapshot = try XCTUnwrap(object["snapshot"] as? [String: Any]); snapshot["documentCount"] = 0
        object["snapshot"] = snapshot
        XCTAssertThrowsError(try PreparedAttachmentInput.decode(JSONSerialization.data(withJSONObject: object)))
        XCTAssertThrowsError(try PreparedAttachmentInput.decode(Data(repeating: 0, count: PreparedAttachmentInput.maximumEncodedBytes + 1)))
    }

    func testAtomicReplacementOfOriginalPreservesPrivateSnapshot() async throws {
        let image = try makeImage()
        let snapshot = try await capture(images: [image])
        let bytes = try Data(contentsOf: image)
        try bytes.write(to: image, options: .atomic)
        try snapshot.validateSources()
        XCTAssertEqual(snapshot.availableImages.count, 1)
    }

    func testInPlaceOriginalChangePreservesPrivateSnapshot() async throws {
        let image = try makeImage()
        let snapshot = try await capture(images: [image])
        let handle = try FileHandle(forWritingTo: image)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data([0]))
        try handle.close()
        try snapshot.validateSources()
        XCTAssertEqual(snapshot.availableImages.count, 1)
    }

    func testDeletedOriginalStillAvailableOnNextPassAndResume() async throws {
        let image = try makeImage()
        let snapshot = try await capture(images: [image])
        try FileManager.default.removeItem(at: image)
        try snapshot.validateSources()
        let resumed = try JSONDecoder().decode(AgentAttachmentSnapshot.self, from: JSONEncoder().encode(snapshot))
        try await resumed.validateSourcesAsync()
        XCTAssertEqual(resumed.availableImages.count, 1)
        XCTAssertTrue(resumed.unavailableMediaNote.isEmpty)
    }

    func testSymlinkAtOriginalIsRejectedForNewCaptureButDoesNotAffectCopy() async throws {
        let image = try makeImage()
        let target = root.appendingPathComponent("other.png")
        try FileManager.default.copyItem(at: image, to: target)
        let snapshot = try await capture(images: [image])
        try FileManager.default.removeItem(at: image)
        try FileManager.default.createSymbolicLink(at: image, withDestinationURL: target)
        try snapshot.validateSources()
        XCTAssertEqual(snapshot.availableImages.count, 1)
        do {
            _ = try await capture(images: [image])
            XCTFail("A symlink must not be accepted as a newly attached source")
        } catch let error as AgentAttachmentSnapshot.SnapshotError {
            XCTAssertEqual(error, .missingOrUnreadable(image.lastPathComponent))
        }
    }

    func testMetadataOnlyPermissionChangePreservesVisualSnapshot() async throws {
        let image = try makeImage()
        let snapshot = try await capture(images: [image])
        try FileManager.default.setAttributes([.posixPermissions: NSNumber(value: 0o600)], ofItemAtPath: image.path)
        try snapshot.validateSources()
    }

    func testFrozenDocumentSurvivesOriginalDeletionAndReattachmentReplay() async throws {
        let document = root.appendingPathComponent("notes.txt")
        try Data("Frozen evidence: jade coast, marker 9182.\n".utf8).write(to: document)
        let snapshot = try await capture(documents: [document])
        XCTAssertTrue(snapshot.documentPromptBlock.contains("jade coast, marker 9182"))
        XCTAssertEqual(snapshot.documentCount, 1)
        XCTAssertFalse(snapshot.hasVisualMedia)
        try FileManager.default.removeItem(at: document)
        try snapshot.validateSources()
        let replay = try await AgentAttachmentSnapshot.capture(
            sourceUserMessageID: "saved-message-2",
            images: [], videos: [], documents: [document],
            reusingDocumentPromptBlock: snapshot.documentPromptBlock
        )
        XCTAssertEqual(replay.documentPromptBlock, snapshot.documentPromptBlock)
        try replay.validateSources()
    }

    func testEmptyAttachmentSnapshotNeedsNoOldFilesAndRemainsCodable() async throws {
        let snapshot = try await capture()
        XCTAssertTrue(snapshot.isEmpty)
        XCTAssertFalse(snapshot.hasVisualMedia)
        XCTAssertTrue(snapshot.documentPromptBlock.isEmpty)
        let restored = try JSONDecoder().decode(
            AgentAttachmentSnapshot.self, from: JSONEncoder().encode(snapshot)
        )
        try restored.validateSources()
        XCTAssertEqual(restored, snapshot)
    }

    func testCorruptFrozenDocumentAndEnvelopeAreRejectedBeforeSourceReads() async throws {
        let invalidBlocks = ["unwrapped text", "\n\n" + String(repeating: "x", count: FileTextExtractor.maxPromptBlockBytes)]
        for block in invalidBlocks {
            let snapshot = AgentAttachmentSnapshot(
                sourceUserMessageID: "saved-message", images: [], videos: [],
                documentPromptBlock: block, documentCount: 0
            )
            XCTAssertThrowsError(try snapshot.validateSources()) { error in
                XCTAssertEqual(error as? AgentAttachmentSnapshot.SnapshotError, .corruptSnapshot)
            }
            do {
                _ = try await AgentAttachmentSnapshot.capture(
                    sourceUserMessageID: "saved-message", images: [], videos: [], documents: [],
                    reusingDocumentPromptBlock: block
                )
                XCTFail("Invalid document block was accepted")
            } catch let error as AgentAttachmentSnapshot.SnapshotError {
                XCTAssertEqual(error, .corruptSnapshot)
            }
        }
        for id in ["", String(repeating: "x", count: AgentAttachmentSnapshot.maximumSourceIDBytes + 1)] {
            let snapshot = AgentAttachmentSnapshot(
                sourceUserMessageID: id, images: [], videos: [], documentPromptBlock: "", documentCount: 0
            )
            XCTAssertThrowsError(try snapshot.validateSources())
        }
    }

    func testVisualCountAndForgedByteLimitsFailClosedAfterDecoding() async throws {
        let image = try makeImage()
        let snapshot = try await capture(images: [image])
        let binding = try XCTUnwrap(snapshot.images.first)
        let tooMany = AgentAttachmentSnapshot(
            sourceUserMessageID: "saved-message",
            images: Array(repeating: binding, count: AttachmentPolicy.maxImageCount + 1),
            videos: [], documentPromptBlock: "", documentCount: 0
        )
        XCTAssertThrowsError(try tooMany.validateSources())
        let encoded = try JSONEncoder().encode(snapshot)
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        var imageObjects = try XCTUnwrap(object["images"] as? [[String: Any]])
        imageObjects[0]["size"] = AttachmentPolicy.maxImageBytes + 1
        object["images"] = imageObjects
        let forged = try JSONDecoder().decode(
            AgentAttachmentSnapshot.self, from: JSONSerialization.data(withJSONObject: object)
        )
        XCTAssertThrowsError(try forged.validateSources()) { error in
            XCTAssertEqual(error as? AgentAttachmentSnapshot.SnapshotError, .corruptSnapshot)
        }
    }

    func testOversizedVideoIsRejectedWithoutReadingItsPayload() async throws {
        let video = root.appendingPathComponent("oversized.mov")
        XCTAssertTrue(FileManager.default.createFile(atPath: video.path, contents: nil))
        let handle = try FileHandle(forWritingTo: video)
        try handle.truncate(atOffset: UInt64(AttachmentPolicy.maxVideoBytes) + 1)
        try handle.close()
        do {
            _ = try await capture(videos: [video])
            XCTFail("Oversized sparse video passed the byte guard")
        } catch let error as AgentAttachmentSnapshot.SnapshotError {
            guard case .unsupported(let reason) = error else { return XCTFail("Wrong rejection: \(error)") }
            XCTAssertTrue(reason.contains("exceeds"))
        }
    }

    func testInvalidVisualMetadataCannotCreateSnapshot() async throws {
        let image = root.appendingPathComponent("broken.png")
        try Data("This is not image data".utf8).write(to: image)
        do {
            _ = try await capture(images: [image])
            XCTFail("Invalid image metadata was accepted")
        } catch let error as AgentAttachmentSnapshot.SnapshotError {
            guard case .unsupported(let reason) = error else { return XCTFail("Wrong rejection: \(error)") }
            XCTAssertTrue(reason.contains("image dimensions"))
        }
    }

    func testLegacyReferenceOnlySnapshotDecodesAndMissingMediaIsNonfatal() async throws {
        let image = try makeImage()
        let binding = AgentAttachmentSnapshot.FileBinding(url: image, identity: try BoundedFileReader.identity(at: image))
        let legacy = AgentAttachmentSnapshot(sourceUserMessageID: "legacy", images: [binding], videos: [],
            documentPromptBlock: "", documentCount: 0)
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: JSONEncoder().encode(legacy)) as? [String: Any])
        var images = try XCTUnwrap(object["images"] as? [[String: Any]])
        images[0].removeValue(forKey: "originalPath"); object["images"] = images
        let restored = try JSONDecoder().decode(AgentAttachmentSnapshot.self, from: JSONSerialization.data(withJSONObject: object))
        try restored.validateSources()
        XCTAssertEqual(restored.availableImages.count, 1)
        try FileManager.default.removeItem(at: image)
        try await restored.validateSourcesAsync()
        XCTAssertTrue(restored.availableImages.isEmpty)
        XCTAssertTrue(restored.unavailableMediaNote.contains("no longer available"))
    }

    func testCopyStoreBoundsDeduplicationPermissionsCleanupAndRetention() throws {
        let store = AgentAttachmentStore(rootURL: root.appendingPathComponent("store"))
        let image = try makeImage(), owner = UUID()
        let binding = AgentAttachmentSnapshot.FileBinding(url: image, identity: try BoundedFileReader.identity(at: image))
        var remaining = AgentAttachmentStore.maximumTaskBytes
        let first = try store.copy(binding, owner: owner, remaining: &remaining)
        let second = try store.copy(binding, owner: owner, remaining: &remaining)
        XCTAssertEqual(first.path, second.path)
        XCTAssertNotEqual(first.path, image.path)
        XCTAssertEqual(first.url.deletingPathExtension().lastPathComponent.count, 64)
        XCTAssertEqual((try FileManager.default.attributesOfItem(atPath: first.path)[.posixPermissions] as? NSNumber)?.intValue, 0o600)
        XCTAssertEqual((try FileManager.default.attributesOfItem(atPath: first.url.deletingLastPathComponent().path)[.posixPermissions] as? NSNumber)?.intValue, 0o700)
        try store.remove(bindings: [first])
        XCTAssertFalse(FileManager.default.fileExists(atPath: first.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: image.path))
        _ = try store.copy(binding, owner: owner, remaining: &remaining)
        store.pruneExpired(now: Date().addingTimeInterval(AgentAttachmentStore.retentionSeconds + 1))
        XCTAssertFalse(FileManager.default.fileExists(atPath: first.path))
        let video = root.appendingPathComponent("large.mov")
        XCTAssertTrue(FileManager.default.createFile(atPath: video.path, contents: nil))
        let handle = try FileHandle(forWritingTo: video)
        try handle.truncate(atOffset: UInt64(AgentAttachmentStore.maximumFileBytes + 1)); try handle.close()
        let large = AgentAttachmentSnapshot.FileBinding(url: video, identity: try BoundedFileReader.identity(at: video))
        XCTAssertEqual(try store.copy(large, owner: owner, remaining: &remaining), large)
        let snapshot = AgentAttachmentSnapshot(sourceUserMessageID: "large", images: [], videos: [large], documentPromptBlock: "", documentCount: 0)
        try FileManager.default.removeItem(at: video)
        try snapshot.validateSources()
        XCTAssertTrue(snapshot.availableVideos.isEmpty)
        XCTAssertFalse(snapshot.unavailableMediaNote.isEmpty)
        remaining = 0
        XCTAssertEqual(try store.copy(binding, owner: owner, remaining: &remaining), binding)
    }

    private func capture(images: [URL] = [], videos: [URL] = [], documents: [URL] = []) async throws -> AgentAttachmentSnapshot {
        try await AgentAttachmentSnapshot.capture(
            sourceUserMessageID: "saved-message-1", images: images, videos: videos, documents: documents
        )
    }

    private func makeImage() throws -> URL {
        let url = root.appendingPathComponent("frame.png")
        let colorSpace = try XCTUnwrap(CGColorSpace(name: CGColorSpace.sRGB))
        let context = try XCTUnwrap(CGContext(
            data: nil, width: 8, height: 8, bitsPerComponent: 8, bytesPerRow: 32,
            space: colorSpace, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ))
        context.setFillColor(CGColor(red: 0.1, green: 0.6, blue: 0.3, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: 8, height: 8))
        let image = try XCTUnwrap(context.makeImage())
        let destination = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
        CGImageDestinationAddImage(destination, image, nil)
        XCTAssertTrue(CGImageDestinationFinalize(destination))
        return url
    }
}
