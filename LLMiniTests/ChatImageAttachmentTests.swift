import AppKit
import SwiftUI
import UniformTypeIdentifiers
import XCTest
@testable import LLMini

/// Drops and pastes are exercised through private pasteboards and the views'
/// own entry points. Nothing here starts a drag session or reads the screen.
@MainActor
final class ChatImageAttachmentTests: XCTestCase {
    private var root: URL!
    private var store: AgentAttachmentStore!
    private let vision = IncomingAttachments.Acceptance(canAttach: true, supportsImages: true)
    private let textOnly = IncomingAttachments.Acceptance(canAttach: true, supportsImages: false)

    override func setUpWithError() throws {
        root = TestFixtureDirectory.root.appendingPathComponent("ChatImages-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        store = AgentAttachmentStore(rootURL: root.appendingPathComponent("Attachments"))
    }

    override func tearDownWithError() throws {
        if let root { try FileManager.default.removeItem(at: root) }
    }

    private func bitmap(width: Int = 12, height: Int = 8) throws -> NSBitmapImageRep {
        let rep = try XCTUnwrap(NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: width, pixelsHigh: height,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0))
        rep.setColor(.systemBlue, atX: 1, y: 1)
        return rep
    }

    private func imageData(_ type: NSBitmapImageRep.FileType) throws -> Data {
        try XCTUnwrap(bitmap().representation(using: type, properties: [:]))
    }

    private func pasteboard(_ fill: (NSPasteboard) -> Void) -> NSPasteboard {
        let pasteboard = NSPasteboard.withUniqueName()
        pasteboard.clearContents()
        fill(pasteboard)
        addTeardownBlock { pasteboard.releaseGlobally() }
        return pasteboard
    }

    private func resolve(_ content: IncomingAttachments.Content,
                         _ acceptance: IncomingAttachments.Acceptance) async -> IncomingAttachmentDelivery {
        await withCheckedContinuation { continuation in
            IncomingAttachments.resolve(content, acceptance: acceptance, store: store,
                now: Date(timeIntervalSince1970: 1_795_000_000)) { continuation.resume(returning: $0) }
        }
    }

    private func storedDirectories() -> [String] {
        (try? FileManager.default.contentsOfDirectory(atPath: store.rootURL.path)) ?? []
    }

    private func permissions(_ url: URL) throws -> Int {
        try XCTUnwrap(FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? NSNumber).intValue
    }

    // MARK: Pasteboard contents

    func testFileURLOnPasteboardIsOfferedAsAFile() throws {
        let file = root.appendingPathComponent("shot.png")
        try imageData(.png).write(to: file)
        let board = pasteboard { $0.writeObjects([file as NSURL]) }
        XCTAssertTrue(IncomingAttachments.offersContent(board, includingPromises: false))
        guard case .files(let urls)? = IncomingAttachments.content(of: board, includingPromises: false) else {
            return XCTFail("A copied file must be offered as a file")
        }
        XCTAssertEqual(urls.map(\.standardizedFileURL), [file.standardizedFileURL])
    }

    func testPNGDataBecomesAPrivateTimestampedFile() async throws {
        let png = try imageData(.png)
        let board = pasteboard { $0.setData(png, forType: .png) }
        let content = try XCTUnwrap(IncomingAttachments.content(of: board, includingPromises: false))
        guard case .image(let data, let type) = content else { return XCTFail("PNG data must be offered as an image") }
        XCTAssertEqual(data, png)
        XCTAssertEqual(type, .png)

        let delivery = await resolve(content, vision)
        XCTAssertNil(delivery.rejection)
        let file = try XCTUnwrap(delivery.urls.first)
        XCTAssertEqual(delivery.urls.count, 1)
        XCTAssertEqual(try Data(contentsOf: file), png)
        XCTAssertTrue(file.lastPathComponent.hasPrefix("Image 20"), file.lastPathComponent)
        XCTAssertEqual(file.pathExtension, "png")
        let directory = file.deletingLastPathComponent()
        XCTAssertEqual(directory.deletingLastPathComponent().path, store.rootURL.path)
        XCTAssertNotNil(UUID(uuidString: directory.lastPathComponent))
        XCTAssertEqual(try permissions(store.rootURL), 0o700)
        XCTAssertEqual(try permissions(directory), 0o700)
        XCTAssertEqual(try permissions(file), 0o600)
        XCTAssertNil(AttachmentPolicy.fileValidationError(images: [file], videos: [], documents: []))
    }

    func testTIFFDataIsStoredAsPNG() async throws {
        let tiff = try imageData(.tiff)
        let board = pasteboard { $0.setData(tiff, forType: .tiff) }
        let content = try XCTUnwrap(IncomingAttachments.content(of: board, includingPromises: false))
        guard case .image(_, let type) = content else { return XCTFail("TIFF data must be offered as an image") }
        XCTAssertEqual(type, .tiff)
        let delivery = await resolve(content, vision)
        let file = try XCTUnwrap(delivery.urls.first)
        XCTAssertEqual(file.pathExtension, "png")
        let stored = try XCTUnwrap(NSBitmapImageRep(data: try Data(contentsOf: file)))
        XCTAssertEqual([stored.pixelsWide, stored.pixelsHigh], [12, 8])
        XCTAssertEqual(try Data(contentsOf: file).prefix(4), Data([0x89, 0x50, 0x4E, 0x47]))
    }

    func testJPEGAndHEICFlavorsAreRecognised() throws {
        let jpeg = try imageData(.jpeg)
        let jpegBoard = pasteboard { $0.setData(jpeg, forType: .init(UTType.jpeg.identifier)) }
        guard case .image(_, let jpegType)? = IncomingAttachments.content(of: jpegBoard, includingPromises: false) else {
            return XCTFail("JPEG data must be offered as an image")
        }
        XCTAssertEqual(jpegType, .jpeg)
        let heicBoard = pasteboard { $0.setData(Data([1, 2, 3]), forType: .init(UTType.heic.identifier)) }
        guard case .image(_, let heicType)? = IncomingAttachments.content(of: heicBoard, includingPromises: false) else {
            return XCTFail("HEIC data must be offered as an image")
        }
        XCTAssertEqual(heicType, .heic)
        XCTAssertEqual(IncomingAttachments.imageFileName(type: .heic, now: Date(timeIntervalSince1970: 0)).suffix(5), ".heic")
    }

    func testTextOnlyPasteboardOffersNothing() {
        let board = pasteboard { $0.setString("plain words", forType: .string) }
        XCTAssertFalse(IncomingAttachments.offersContent(board, includingPromises: true))
        XCTAssertNil(IncomingAttachments.content(of: board, includingPromises: true))
    }

    func testMixedPasteboardsPreferFilesThenImagesAndLeaveRichTextAlone() throws {
        let png = try imageData(.png)
        // A browser's Copy Image: the picture and its address as text.
        let browser = pasteboard {
            $0.declareTypes([.png, .string], owner: nil)
            $0.setData(png, forType: .png)
            $0.setString("https://example.invalid/picture.png", forType: .string)
        }
        guard case .image? = IncomingAttachments.content(of: browser, includingPromises: false) else {
            return XCTFail("A copied picture with a text address is an image")
        }
        // A word processor's selection: rich text and a rendering of it.
        let document = pasteboard {
            $0.declareTypes([.rtf, .string, .png], owner: nil)
            $0.setData(Data(#"{\rtf1 words}"#.utf8), forType: .rtf)
            $0.setString("words", forType: .string)
            $0.setData(png, forType: .png)
        }
        XCTAssertFalse(IncomingAttachments.offersContent(document, includingPromises: false))
        XCTAssertNil(IncomingAttachments.content(of: document, includingPromises: false))
        // Finder's copy: the file and its icon.
        let file = root.appendingPathComponent("report.pdf")
        try Data("%PDF-1.4".utf8).write(to: file)
        let finder = pasteboard {
            $0.writeObjects([file as NSURL])
            $0.addTypes([.tiff], owner: nil)
            $0.setData((try? self.imageData(.tiff)) ?? Data(), forType: .tiff)
        }
        guard case .files(let urls)? = IncomingAttachments.content(of: finder, includingPromises: false) else {
            return XCTFail("A copied file wins over its icon")
        }
        XCTAssertEqual(urls.map(\.lastPathComponent), ["report.pdf"])
    }

    // MARK: Vision decisions

    func testImageDataForAModelWithoutVisionIsRefusedAndNotStored() async throws {
        let delivery = await resolve(.image(try imageData(.png), .png), textOnly)
        XCTAssertTrue(delivery.urls.isEmpty)
        guard case .imagesUnsupported(let name?)? = delivery.rejection else {
            return XCTFail("The refusal must name the image")
        }
        XCTAssertTrue(name.hasSuffix(".png"))
        XCTAssertEqual(delivery.rejection?.message,
            String(localized: "The selected model cannot read images. Choose a model with vision to attach \(name)."))
        XCTAssertTrue(storedDirectories().isEmpty, "A refused image leaves nothing behind")
    }

    func testOversizedImageDataIsRefusedAndNotStored() async throws {
        let delivery = await resolve(.image(Data(count: AttachmentPolicy.maxImageBytes + 1), .png), vision)
        XCTAssertTrue(delivery.urls.isEmpty)
        guard case .failed(let message)? = delivery.rejection else { return XCTFail("Oversized data must be refused") }
        XCTAssertTrue(message.contains("32"), message)
        XCTAssertTrue(storedDirectories().isEmpty)
    }

    func testNothingIsStoredWhenAttachmentsAreUnavailable() async throws {
        let closed = IncomingAttachments.Acceptance(canAttach: false, supportsImages: true)
        let delivery = await resolve(.image(try imageData(.png), .png), closed)
        XCTAssertTrue(delivery.urls.isEmpty)
        XCTAssertNil(delivery.rejection)
        XCTAssertTrue(storedDirectories().isEmpty)
    }

    func testFilesPassThroughForTheComposerToCheck() async throws {
        let file = root.appendingPathComponent("notes.txt")
        try Data("notes".utf8).write(to: file)
        let delivery = await resolve(.files([file]), textOnly)
        XCTAssertEqual(delivery.urls, [file])
        XCTAssertNil(delivery.rejection)
    }

    // MARK: File promises

    private final class Promise: PromisedFileSource {
        let promisedTypeIdentifiers: [String]
        let source: URL?
        private(set) var received = false

        init(types: [String], source: URL?) {
            promisedTypeIdentifiers = types
            self.source = source
        }

        func receivePromisedFiles(into directory: URL, completion: @escaping @MainActor ([URL], (any Error)?) -> Void) {
            received = true
            guard let source else { return completion([], CocoaError(.fileReadNoSuchFile)) }
            let destination = directory.appendingPathComponent(source.lastPathComponent)
            do {
                try FileManager.default.copyItem(at: source, to: destination)
                Task { @MainActor in completion([destination], nil) }
            } catch { completion([], error) }
        }
    }

    func testPromisedScreenshotLandsInThePrivateFolderUnderItsOwnName() async throws {
        let screenshot = root.appendingPathComponent("Screenshot 2026-11-18 at 18.40.12.png")
        try imageData(.png).write(to: screenshot)
        let promise = Promise(types: [UTType.png.identifier], source: screenshot)
        let delivery = await resolve(.promises([promise]), vision)
        XCTAssertNil(delivery.rejection)
        let file = try XCTUnwrap(delivery.urls.first)
        XCTAssertEqual(file.lastPathComponent, screenshot.lastPathComponent)
        XCTAssertEqual(file.deletingLastPathComponent().deletingLastPathComponent().path, store.rootURL.path)
        XCTAssertEqual(try permissions(file.deletingLastPathComponent()), 0o700)
        XCTAssertEqual(try Data(contentsOf: file), try Data(contentsOf: screenshot))
    }

    func testPromisedImageIsNotReceivedForAModelWithoutVision() async throws {
        let screenshot = root.appendingPathComponent("shot.png")
        try imageData(.png).write(to: screenshot)
        let image = Promise(types: ["png"], source: screenshot)
        let delivery = await resolve(.promises([image]), textOnly)
        XCTAssertFalse(image.received, "Receiving would move the screenshot away from its owner")
        XCTAssertTrue(delivery.urls.isEmpty)
        XCTAssertEqual(delivery.rejection, .imagesUnsupported(name: nil))
        XCTAssertTrue(storedDirectories().isEmpty)

        let document = root.appendingPathComponent("letter.pdf")
        try Data("%PDF-1.4".utf8).write(to: document)
        let mixed = await resolve(.promises([Promise(types: [UTType.pdf.identifier], source: document),
                                             Promise(types: [UTType.jpeg.identifier], source: screenshot)]), textOnly)
        XCTAssertEqual(mixed.urls.map(\.lastPathComponent), ["letter.pdf"])
        XCTAssertEqual(mixed.rejection, .imagesUnsupported(name: nil))
    }

    func testFailedPromiseReportsTheErrorAndRemovesItsFolder() async throws {
        let delivery = await resolve(.promises([Promise(types: [UTType.png.identifier], source: nil)]), vision)
        XCTAssertTrue(delivery.urls.isEmpty)
        guard case .failed? = delivery.rejection else { return XCTFail("A failed promise must be reported") }
        XCTAssertTrue(storedDirectories().isEmpty)
    }

    // MARK: Storage

    func testImportFolderIsPrivateAndFollowsTheStoreRetention() throws {
        let directory = try store.makeImportDirectory()
        XCTAssertEqual(try permissions(directory), 0o700)
        let file = try store.importData(Data("x".utf8), named: "../../evil:name.png")
        XCTAssertEqual(file.lastPathComponent, "attachment....evilname.png", "A supplied name stays one visible path component")
        XCTAssertEqual(file.deletingLastPathComponent().deletingLastPathComponent().path, store.rootURL.path)

        let old = Date().addingTimeInterval(-AgentAttachmentStore.retentionSeconds - 60)
        try FileManager.default.setAttributes([.modificationDate: old], ofItemAtPath: directory.path)
        store.pruneExpired()
        XCTAssertFalse(FileManager.default.fileExists(atPath: directory.path), "Idle imports expire with the store")
        XCTAssertTrue(FileManager.default.fileExists(atPath: file.path), "A fresh import stays")

        let outside = root.appendingPathComponent("outside", isDirectory: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: false)
        store.removeImportDirectory(outside)
        XCTAssertTrue(FileManager.default.fileExists(atPath: outside.path), "Only store folders are ever removed")
        XCTAssertEqual(AgentAttachmentStore.importFileName(""), "attachment")
        XCTAssertEqual(AgentAttachmentStore.importFileName(".hidden"), "attachment.hidden")
    }

    // MARK: Editor paste

    func testEditorPasteTurnsACopiedImageIntoAnAttachmentAndKeepsTheText() throws {
        let editor = PromptEditorTextView(frame: NSRect(x: 0, y: 0, width: 300, height: 60))
        editor.string = "draft stays"
        var pasted: [IncomingAttachments.Content] = []
        editor.onPasteAttachments = { pasted.append($0) }
        let png = try imageData(.png)
        editor.attachmentPasteboard = pasteboard { $0.setData(png, forType: .png) }
        let menuItem = NSMenuItem(title: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        XCTAssertTrue(editor.validateUserInterfaceItem(menuItem), "Paste must be enabled for an image-only clipboard")
        editor.paste(nil)
        XCTAssertEqual(pasted.count, 1)
        guard case .image(let data, _)? = pasted.first else { return XCTFail("The image must reach the composer") }
        XCTAssertEqual(data, png)
        XCTAssertEqual(editor.string, "draft stays")

        // Text is never claimed, so the editor's own paste handles it.
        editor.attachmentPasteboard = pasteboard { $0.setString("words", forType: .string) }
        XCTAssertNil(IncomingAttachments.content(of: editor.attachmentPasteboard, includingPromises: false))

        // Without a composer to hand it to, an image does not enable Paste.
        editor.attachmentPasteboard = pasteboard { $0.setData(png, forType: .png) }
        editor.onPasteAttachments = nil
        editor.isEditable = false
        XCTAssertFalse(editor.validateUserInterfaceItem(menuItem))
    }

    // MARK: Composer

    private func composer(draft: ComposerDraft, supportsImages: Bool, attachmentsEnabled: Bool = true) -> PromptField {
        PromptField(isGenerating: false, isModelLoaded: true, isInputEnabled: true, disabledPlaceholder: "",
            supportsImages: supportsImages, supportsVideo: false, attachmentsEnabled: attachmentsEnabled,
            maximumPromptBytes: ChatContentPolicy.maxUserPromptBytes, queuedTurns: [],
            onSend: { _, _, _, _ in false }, onQueue: { _, _, _, _, _, _ in false },
            onRemoveQueuedTurn: { _ in }, onStop: {}, draft: draft)
    }

    private func mount<Content: View>(_ view: Content, size: NSSize) -> (NSHostingView<Content>, NSWindow) {
        let host = NSHostingView(rootView: view)
        let window = NSWindow(contentRect: NSRect(origin: .zero, size: size), styleMask: [.titled],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.contentView = host
        window.setFrameOrigin(NSPoint(x: (NSScreen.screens.map { $0.frame.maxX }.max() ?? 2000) + 100, y: 100))
        window.orderFrontRegardless()
        host.layoutSubtreeIfNeeded()
        addTeardownBlock { @MainActor in window.contentView = nil; window.close() }
        return (host, window)
    }

    private func descendants(_ view: NSView) -> [NSView] { view.subviews.flatMap { [$0] + descendants($0) } }

    func testComposerAttachesDeliveredImagesAndRefusesThemWithoutVision() async throws {
        let image = root.appendingPathComponent("picture.png")
        try imageData(.png).write(to: image)
        let second = root.appendingPathComponent("second.png")
        try imageData(.png).write(to: second)

        let seeing = ComposerDraft()
        seeing.text = "look at this"
        _ = mount(composer(draft: seeing, supportsImages: true).frame(width: 600).padding(12),
                  size: NSSize(width: 624, height: 260))
        seeing.incomingAttachments.append(.init(urls: [image]))
        seeing.incomingAttachments.append(.init(urls: [second]))
        try await Task.sleep(for: .milliseconds(600))
        XCTAssertEqual(seeing.images, [image, second], "Batches queue behind the attachment check; none is dropped")
        XCTAssertTrue(seeing.incomingAttachments.isEmpty)
        XCTAssertEqual(seeing.text, "look at this")

        let blind = ComposerDraft()
        blind.text = "keep my words"
        let (host, _) = mount(composer(draft: blind, supportsImages: false).frame(width: 600).padding(12),
                              size: NSSize(width: 624, height: 260))
        blind.incomingAttachments.append(.init(urls: [image]))
        blind.incomingAttachments.append(.init(rejection: .imagesUnsupported(name: nil)))
        try await Task.sleep(for: .milliseconds(400))
        XCTAssertTrue(blind.images.isEmpty)
        XCTAssertTrue(blind.incomingAttachments.isEmpty, "A refused drop is consumed, not left pending")
        XCTAssertEqual(blind.text, "keep my words")
        let editor = try XCTUnwrap(descendants(host).compactMap { $0 as? PromptEditorTextView }.first)
        XCTAssertNotNil(editor.onPasteAttachments, "The composer wires image paste into its editor")

        let council = ComposerDraft()
        _ = mount(composer(draft: council, supportsImages: true, attachmentsEnabled: false).frame(width: 600).padding(12),
                  size: NSSize(width: 624, height: 260))
        council.incomingAttachments.append(.init(urls: [image]))
        try await Task.sleep(for: .milliseconds(300))
        XCTAssertTrue(council.images.isEmpty, "Council stays without attachments")
        XCTAssertTrue(council.incomingAttachments.isEmpty)
    }

    // MARK: Pane drop target

    func testDropViewDeliversPasteboardFilesAndLetsMouseEventsThrough() throws {
        let view = AttachmentDropView(frame: NSRect(x: 0, y: 0, width: 200, height: 200))
        view.acceptance = vision
        view.store = store
        XCTAssertNil(view.hitTest(NSPoint(x: 100, y: 100)))
        let registered = Set(view.registeredDraggedTypes)
        XCTAssertTrue(registered.isSuperset(of: [.fileURL, .png, .tiff]))
        XCTAssertTrue(registered.isSuperset(of: NSFilePromiseReceiver.readableDraggedTypes.map { NSPasteboard.PasteboardType($0) }))

        var targeted: [Bool] = []
        var deliveries: [IncomingAttachmentDelivery] = []
        view.onTargetChange = { targeted.append($0) }
        view.deliver = { deliveries.append($0) }
        let file = root.appendingPathComponent("dropped.png")
        try imageData(.png).write(to: file)
        XCTAssertTrue(view.receive(pasteboard { $0.writeObjects([file as NSURL]) }))
        XCTAssertEqual(deliveries.first?.urls.map(\.lastPathComponent), ["dropped.png"])
        XCTAssertEqual(targeted, [false], "A drop ends the highlight")
        XCTAssertFalse(view.receive(pasteboard { $0.setString("text", forType: .string) }))
        XCTAssertEqual(deliveries.count, 1)
    }

    func testPaneDropTargetCoversTheConversationWithoutBlockingIt() async throws {
        let draft = ComposerDraft()
        var presses = 0
        let pane = VStack(spacing: 0) {
            ScrollView { Button("Message action") { presses += 1 }.frame(maxWidth: .infinity, minHeight: 300) }
            composer(draft: draft, supportsImages: true).padding(12)
        }
        .frame(width: 560, height: 520)
        .attachmentDropTarget(draft: draft, acceptance: vision)
        let (host, window) = mount(pane, size: NSSize(width: 560, height: 520))
        try await Task.sleep(for: .milliseconds(150))
        let drop = try XCTUnwrap(descendants(host).compactMap { $0 as? AttachmentDropView }.first)
        XCTAssertEqual(drop.frame.size.width, 560, accuracy: 1)
        XCTAssertEqual(drop.frame.size.height, 520, accuracy: 1)
        let frame = try XCTUnwrap(window.contentView?.superview)
        for point in [NSPoint(x: 280, y: 400), NSPoint(x: 280, y: 60)] {
            let hit = frame.hitTest(point)
            XCTAssertNotNil(hit)
            XCTAssertFalse(hit is AttachmentDropView, "Clicks and scrolling reach the conversation")
        }
        // AppKit resolves a drag destination by registered types. The lookup is
        // private, so it is checked only where this system still exposes it.
        let lookup = NSSelectorFromString("_hitTest:dragTypes:")
        if let method = class_getInstanceMethod(type(of: frame), lookup) {
            typealias Lookup = @convention(c) (AnyObject, Selector, UnsafeMutablePointer<NSPoint>, NSSet) -> Unmanaged<NSView>?
            let find = unsafeBitCast(method_getImplementation(method), to: Lookup.self)
            for point in [NSPoint(x: 280, y: 400), NSPoint(x: 280, y: 60)] {
                var location = point
                let files = find(frame, lookup, &location, NSSet(array: [NSPasteboard.PasteboardType.fileURL.rawValue]))
                XCTAssertTrue(files?.takeUnretainedValue() === drop, "Files dropped at \(point) belong to the pane")
                location = point
                let images = find(frame, lookup, &location, NSSet(array: [NSPasteboard.PasteboardType.png.rawValue]))
                XCTAssertTrue(images?.takeUnretainedValue() === drop, "Image data dropped at \(point) belongs to the pane")
            }
        }

        let file = root.appendingPathComponent("pane.png")
        try imageData(.png).write(to: file)
        XCTAssertTrue(drop.receive(pasteboard { $0.writeObjects([file as NSURL]) }))
        try await Task.sleep(for: .milliseconds(400))
        XCTAssertEqual(draft.images.map(\.lastPathComponent), ["pane.png"])
    }

    // MARK: Evidence renders

    /// Writes the drop highlight over a chat at two widths. Opt-in: the output
    /// directory comes from the environment and must be a verification folder.
    func testDropHighlightRendersOverAChat() async throws {
        guard let output = ProcessInfo.processInfo.environment["LLMINI_N26_RENDER_OUTPUT"] else {
            throw XCTSkip("Drop highlight renders require an output directory")
        }
        let directory = URL(fileURLWithPath: output, isDirectory: true)
        XCTAssertTrue(directory.path.contains("/.local/verification/"))
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let language = Bundle.main.preferredLocalizations.first ?? "en"
        let russian = language.hasPrefix("ru")
        for width in [560, 1000] {
            let draft = ComposerDraft()
            let pane = VStack(alignment: .leading, spacing: 0) {
                VStack(alignment: .leading, spacing: 14) {
                    Text(verbatim: russian ? "Что на этом снимке экрана?" : "What is on this screenshot?")
                        .padding(10).background(LLMiniUI.surfaceRaised, in: RoundedRectangle(cornerRadius: 10))
                        .frame(maxWidth: .infinity, alignment: .trailing)
                    Text(verbatim: russian
                         ? "Перетащите снимок в любое место беседы — он прикрепится к сообщению."
                         : "Drag the screenshot anywhere onto the conversation and it is attached to the message.")
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .font(LLMiniType.body).foregroundStyle(LLMiniUI.textPrimary)
                .padding(24)
                Spacer(minLength: 0)
                composer(draft: draft, supportsImages: true).padding(.horizontal, 24).padding(.bottom, 20)
            }
            .frame(width: CGFloat(width), height: 460)
            .background(LLMiniUI.surfaceBase)
            .attachmentDropTarget(draft: draft, acceptance: vision)
            let (host, _) = mount(pane, size: NSSize(width: width, height: 460))
            try await Task.sleep(for: .milliseconds(200))
            let drop = try XCTUnwrap(descendants(host).compactMap { $0 as? AttachmentDropView }.first)
            drop.onTargetChange?(true)
            try await Task.sleep(for: .milliseconds(200))
            host.layoutSubtreeIfNeeded()
            let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
            host.cacheDisplay(in: host.bounds, to: bitmap)
            let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            try png.write(to: directory.appendingPathComponent("drop-highlight-\(language)-\(width).png"))
        }
    }
}
