import AppKit
import UniformTypeIdentifiers

/// One batch of files a drop or a paste hands to a composer.
struct IncomingAttachmentDelivery: Identifiable, Equatable {
    enum Rejection: Equatable {
        /// The selected model has no vision input; `name` is nil when the source never named the image.
        case imagesUnsupported(name: String?)
        case failed(String)

        var message: String {
            switch self {
            case .imagesUnsupported(let name?):
                String(localized: "The selected model cannot read images. Choose a model with vision to attach \(name).")
            case .imagesUnsupported(nil):
                String(localized: "The selected model cannot read images. Choose a model with vision to attach this image.")
            case .failed(let message): message
            }
        }
    }

    let id = UUID()
    var urls: [URL] = []
    var rejection: Rejection?
}

/// Files a drag promises to write on request: the screenshot thumbnail, Photos, Mail.
@MainActor
protocol PromisedFileSource: AnyObject {
    var promisedTypeIdentifiers: [String] { get }
    func receivePromisedFiles(into directory: URL, completion: @escaping @MainActor ([URL], (any Error)?) -> Void)
}

extension NSFilePromiseReceiver: PromisedFileSource {
    var promisedTypeIdentifiers: [String] { fileTypes }

    func receivePromisedFiles(into directory: URL, completion: @escaping @MainActor ([URL], (any Error)?) -> Void) {
        let expected = max(1, fileTypes.count)
        let collector = PromisedFileCollector(expected: expected, completion: completion)
        receivePromisedFiles(atDestination: directory, options: [:], operationQueue: collector.queue) { url, error in
            collector.record(url, error)
        }
    }
}

/// The promise reader is called once per file on a background queue.
private final class PromisedFileCollector: @unchecked Sendable {
    let queue: OperationQueue = {
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        return queue
    }()
    private let expected: Int
    private let completion: @MainActor ([URL], (any Error)?) -> Void
    private var urls: [URL] = []
    private var failure: (any Error)?
    private var seen = 0

    init(expected: Int, completion: @escaping @MainActor ([URL], (any Error)?) -> Void) {
        self.expected = expected
        self.completion = completion
    }

    // Only the serial queue above calls this.
    func record(_ url: URL, _ error: (any Error)?) {
        seen += 1
        if let error { failure = error } else { urls.append(url) }
        guard seen == expected else { return }
        let urls = urls, failure = failure, completion = completion
        Task { @MainActor in completion(urls, failure) }
    }
}

/// Reads what a pasteboard offers a composer and turns it into attachable files.
@MainActor
enum IncomingAttachments {
    struct Acceptance: Equatable {
        /// Attachments are allowed and the composer accepts input.
        var canAttach: Bool
        var supportsImages: Bool
    }

    enum Content {
        case files([URL])
        case promises([any PromisedFileSource])
        case image(Data, UTType)
    }

    /// Raw image flavors in order of preference; TIFF is the largest encoding.
    static let imageTypes: [(pasteboard: NSPasteboard.PasteboardType, type: UTType)] = [
        (.png, .png),
        (NSPasteboard.PasteboardType(UTType.jpeg.identifier), .jpeg),
        (NSPasteboard.PasteboardType(UTType.heic.identifier), .heic),
        (.tiff, .tiff),
    ]

    static var draggedTypes: [NSPasteboard.PasteboardType] {
        [.fileURL] + NSFilePromiseReceiver.readableDraggedTypes.map { NSPasteboard.PasteboardType($0) }
            + imageTypes.map(\.pasteboard)
    }

    /// A cheap check for menu validation and drag feedback; it reads no data.
    static func offersContent(_ pasteboard: NSPasteboard, includingPromises: Bool) -> Bool {
        if pasteboard.canReadObject(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) { return true }
        if includingPromises, pasteboard.canReadObject(forClasses: [NSFilePromiseReceiver.self], options: nil) { return true }
        return rawImageType(on: pasteboard) != nil
    }

    static func content(of pasteboard: NSPasteboard, includingPromises: Bool) -> Content? {
        if let urls = pasteboard.readObjects(forClasses: [NSURL.self],
                                             options: [.urlReadingFileURLsOnly: true]) as? [URL], !urls.isEmpty {
            return .files(urls)
        }
        if includingPromises,
           let receivers = pasteboard.readObjects(forClasses: [NSFilePromiseReceiver.self], options: nil)
            as? [NSFilePromiseReceiver], !receivers.isEmpty {
            return .promises(receivers)
        }
        guard let flavor = rawImageType(on: pasteboard),
              let data = pasteboard.data(forType: flavor.pasteboard), !data.isEmpty else { return nil }
        return .image(data, flavor.type)
    }

    /// Rich text that carries a rendering of itself stays text: Word, Pages
    /// and spreadsheets put an image of the selection beside the RTF.
    private static func rawImageType(on pasteboard: NSPasteboard) -> (pasteboard: NSPasteboard.PasteboardType, type: UTType)? {
        let types = pasteboard.types ?? []
        guard !types.contains(.rtf), !types.contains(.rtfd) else { return nil }
        return imageTypes.first { types.contains($0.pasteboard) }
    }

    /// Promised files must start arriving before the drop returns, so the
    /// receiving starts synchronously and the delivery follows on the main actor.
    static func resolve(_ content: Content, acceptance: Acceptance, store: AgentAttachmentStore = .shared,
                        now: Date = .now, completion: @escaping @MainActor (IncomingAttachmentDelivery) -> Void) {
        guard acceptance.canAttach else { completion(.init()); return }
        switch content {
        case .files(let urls):
            completion(.init(urls: urls))
        case .image(let data, let type):
            completion(storeImage(data, type: type, acceptance: acceptance, store: store, now: now))
        case .promises(let sources):
            receive(sources, acceptance: acceptance, store: store, completion: completion)
        }
    }

    static func imageFileName(type: UTType, now: Date) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.dateFormat = "yyyy-MM-dd HH.mm.ss"
        return "Image \(formatter.string(from: now)).\(type.preferredFilenameExtension ?? "png")"
    }

    private static func storeImage(_ data: Data, type: UTType, acceptance: Acceptance,
                                   store: AgentAttachmentStore, now: Date) -> IncomingAttachmentDelivery {
        // An uncompressed TIFF of a Retina screenshot exceeds the image limit; PNG keeps every pixel.
        let storedType: UTType = type == .tiff ? .png : type
        let name = imageFileName(type: storedType, now: now)
        guard acceptance.supportsImages else { return .init(rejection: .imagesUnsupported(name: name)) }
        let encoded = type == .tiff
            ? NSBitmapImageRep(data: data)?.representation(using: .png, properties: [:])
            : data
        guard let encoded else {
            return .init(rejection: .failed(String(localized: "\(name) is not a supported attachment type.")))
        }
        guard encoded.count <= AttachmentPolicy.maxImageBytes else {
            return .init(rejection: .failed(String(localized:
                "\(name) exceeds the \(AttachmentPolicy.maxImageBytes / 1_048_576) MB limit.")))
        }
        do {
            return .init(urls: [try store.importData(encoded, named: name)])
        } catch {
            return .init(rejection: .failed(error.localizedDescription))
        }
    }

    private static func receive(_ sources: [any PromisedFileSource], acceptance: Acceptance,
                                store: AgentAttachmentStore,
                                completion: @escaping @MainActor (IncomingAttachmentDelivery) -> Void) {
        // A refused promise is never received: receiving moves a screenshot out of its owner's hands.
        let accepted = acceptance.supportsImages ? sources : sources.filter { !promisesOnlyImages($0) }
        let refusal: IncomingAttachmentDelivery.Rejection? =
            accepted.count == sources.count ? nil : .imagesUnsupported(name: nil)
        guard !accepted.isEmpty else { completion(.init(rejection: refusal)); return }
        let directory: URL
        do { directory = try store.makeImportDirectory() } catch {
            completion(.init(rejection: .failed(error.localizedDescription)))
            return
        }
        var pending = accepted.count
        var delivery = IncomingAttachmentDelivery(rejection: refusal)
        for source in accepted {
            source.receivePromisedFiles(into: directory) { urls, error in
                delivery.urls += urls
                if let error, delivery.rejection == nil { delivery.rejection = .failed(error.localizedDescription) }
                pending -= 1
                guard pending == 0 else { return }
                if delivery.urls.isEmpty { store.removeImportDirectory(directory) }
                completion(delivery)
            }
        }
    }

    private static func promisesOnlyImages(_ source: any PromisedFileSource) -> Bool {
        let identifiers = source.promisedTypeIdentifiers
        return !identifiers.isEmpty && identifiers.allSatisfy {
            (UTType($0) ?? UTType(filenameExtension: $0))?.conforms(to: .image) == true
        }
    }
}
