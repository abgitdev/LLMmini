import SwiftUI
import AppKit
@preconcurrency import AVFoundation
import ImageIO
import UniformTypeIdentifiers

enum ComposerContextRingState: Equatable {
    case unavailable, normal, warning, overLimit

    init(_ meter: ContextMeterPresentation?) {
        guard let meter, let limit = meter.contextLimit else { self = .unavailable; return }
        let fraction = Double(meter.usedTokens) / Double(limit)
        if fraction > 1 { self = .overLimit }
        else if fraction >= 0.85 { self = .warning }
        else { self = .normal }
    }
}

enum AttachmentPolicy {
    @TaskLocal static var fileValidationObserver: (@Sendable () -> Void)?
    enum Kind {
        case image
        case video
        case document
    }

    static let maxTotalCount = 20
    static let maxImageCount = 8
    static let maxVideoCount = 4
    static let maxDocumentCount = 20
    static let maxImageBytes = 32 * 1024 * 1024
    // Container size is independent of the bounded frames sent to the model.
    static let maxVideoBytes = 512 * 1024 * 1024
    static let maxDocumentBytes = 32 * 1024 * 1024
    static let maxImageDimension = 16_384
    static let maxImagePixels = 100_000_000
    static let maxImageFrames = 100
    static let maxVideoDimension = 8_192
    static let maxVideoPixels = 33_000_000
    static let maxVideoDurationSeconds = 60.0
    static let maxTotalVideoDurationSeconds = 60.0
    static let maxVideoTracks = 16

    static func validationError(
        images: [URL],
        videos: [URL],
        documents: [URL]
    ) async throws -> String? {
        let worker = Task.detached(priority: .userInitiated) {
            try await validationErrorOnWorker(images: images, videos: videos, documents: documents)
        }
        return try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
    }

    private static func validationErrorOnWorker(images: [URL], videos: [URL], documents: [URL]) async throws -> String? {
        try Task.checkCancellation()
        if let error = fileValidationError(images: images, videos: videos, documents: documents) {
            return error
        }
        var totalVideoDuration = 0.0
        for url in videos {
            guard let metadata = try await videoMetadata(at: url) else {
                return String(localized: "\(url.lastPathComponent) has invalid or unreadable video metadata.")
            }
            totalVideoDuration += metadata.duration
            guard totalVideoDuration.isFinite,
                  totalVideoDuration <= maxTotalVideoDurationSeconds else {
                return String(localized: "Attached videos can total at most \(Int(maxTotalVideoDurationSeconds)) seconds.")
            }
        }
        try Task.checkCancellation()
        return nil
    }

    // Synchronous admission checks never open an AVAsset. Full metadata checks
    // run asynchronously in the composer and again at each point of media use.
    static func fileValidationError(
        images: [URL], videos: [URL], documents: [URL]
    ) -> String? {
        fileValidationObserver?()
        guard images.count + videos.count + documents.count <= maxTotalCount else {
            return String(localized: "You can attach up to \(maxTotalCount) files per message.")
        }
        guard images.count <= maxImageCount else {
            return String(localized: "You can attach up to \(maxImageCount) images per message.")
        }
        guard videos.count <= maxVideoCount else {
            return String(localized: "You can attach up to \(maxVideoCount) videos per message.")
        }
        guard documents.count <= maxDocumentCount else {
            return String(localized: "You can attach up to \(maxDocumentCount) documents per message.")
        }

        for url in images {
            if let error = fileValidationError(
                for: url,
                kind: .image,
                totalCount: 0,
                kindCount: 0
            ) {
                return error
            }
        }
        for url in videos {
            if let error = fileValidationError(
                for: url,
                kind: .video,
                totalCount: 0,
                kindCount: 0
            ) {
                return error
            }
        }
        for url in documents {
            if let error = fileValidationError(
                for: url,
                kind: .document,
                totalCount: 0,
                kindCount: 0
            ) {
                return error
            }
        }
        return nil
    }

    static func fileValidationError(
        for url: URL,
        kind: Kind,
        totalCount: Int,
        kindCount: Int
    ) -> String? {
        guard totalCount < maxTotalCount else {
            return String(localized: "You can attach up to \(maxTotalCount) files per message.")
        }
        let kindLimit: Int
        let byteLimit: Int
        switch kind {
        case .image:
            kindLimit = maxImageCount
            byteLimit = maxImageBytes
        case .video:
            kindLimit = maxVideoCount
            byteLimit = maxVideoBytes
        case .document:
            kindLimit = maxDocumentCount
            byteLimit = maxDocumentBytes
        }
        guard kindCount < kindLimit else {
            return String(localized: "Too many attachments of this type (maximum \(kindLimit)).")
        }
        guard let values = try? url.resourceValues(forKeys: [
            .isRegularFileKey,
            .isSymbolicLinkKey,
            .fileSizeKey,
        ]), values.isRegularFile == true,
            values.isSymbolicLink != true,
            let fileSize = values.fileSize,
            fileSize >= 0
        else {
            return String(localized: "Only regular files can be attached.")
        }
        guard fileSize <= byteLimit else {
            return String(localized: "\(url.lastPathComponent) exceeds the \(byteLimit / 1_048_576) MB limit.")
        }
        switch kind {
        case .image:
            guard imageMetadataIsAllowed(at: url) else {
                return String(localized: "\(url.lastPathComponent) has invalid or oversized image dimensions.")
            }
        case .video, .document:
            break
        }
        return nil
    }

    static func dimensionsAreAllowed(
        width: Int,
        height: Int,
        maximumDimension: Int,
        maximumPixels: Int
    ) -> Bool {
        guard width > 0,
              height > 0,
              width <= maximumDimension,
              height <= maximumDimension,
              height <= maximumPixels / width
        else { return false }
        return true
    }

    static func imageMetadataIsAllowed(at url: URL) -> Bool {
        guard let snapshot = try? BoundedFileReader.read(
            at: url,
            maximumBytes: maxImageBytes
        ), !snapshot.isTruncated else { return false }
        return imageDataIsAllowed(snapshot.data)
    }

    /// The same frame and dimension limits for bytes already read.
    static func imageDataIsAllowed(_ data: Data) -> Bool {
        guard data.count <= maxImageBytes,
              let source = CGImageSourceCreateWithData(
                data as CFData,
                [kCGImageSourceShouldCache: false] as CFDictionary
              ),
              (1...maxImageFrames).contains(CGImageSourceGetCount(source)),
              let properties = CGImageSourceCopyPropertiesAtIndex(
                source,
                0,
                [kCGImageSourceShouldCache: false] as CFDictionary
              ) as? [CFString: Any],
              let width = (properties[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
              let height = (properties[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue
        else { return false }
        return dimensionsAreAllowed(
            width: width,
            height: height,
            maximumDimension: maxImageDimension,
            maximumPixels: maxImagePixels
        )
    }

    static func thumbnail(at url: URL, maximumPixelSize: Int) -> CGImage? {
        guard maximumPixelSize > 0,
              let snapshot = try? BoundedFileReader.read(
                at: url,
                maximumBytes: maxImageBytes
              ), !snapshot.isTruncated,
              let source = CGImageSourceCreateWithData(
                snapshot.data as CFData,
                [kCGImageSourceShouldCache: false] as CFDictionary
              ),
              imageSourceIsAllowed(source)
        else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maximumPixelSize,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        return CGImageSourceCreateThumbnailAtIndex(
            source,
            0,
            options as CFDictionary
        )
    }

    private struct VideoMetadata {
        let duration: Double
    }

    private static func videoMetadata(at url: URL) async throws -> VideoMetadata? {
        let asset = AVURLAsset(
            url: url,
            options: [AVURLAssetPreferPreciseDurationAndTimingKey: false]
        )
        do {
            return try await withTaskCancellationHandler {
                try Task.checkCancellation()
                let duration = try await asset.load(.duration).seconds
                guard duration.isFinite,
                      duration > 0,
                      duration <= maxVideoDurationSeconds
                else { return nil }

                let allTracks = try await asset.load(.tracks)
                guard !allTracks.isEmpty, allTracks.count <= maxVideoTracks else { return nil }
                let videoTracks = allTracks.filter { $0.mediaType == .video }
                guard !videoTracks.isEmpty else { return nil }
                for track in videoTracks {
                    try Task.checkCancellation()
                    guard try await track.load(.isDecodable) else { return nil }
                    let size = try await track.load(.naturalSize)
                    let transform = try await track.load(.preferredTransform)
                    let transformed = CGRect(
                        origin: .zero,
                        size: size
                    ).applying(transform)
                    let rawWidth = abs(transformed.width)
                    let rawHeight = abs(transformed.height)
                    guard rawWidth.isFinite,
                          rawHeight.isFinite,
                          rawWidth <= CGFloat(Int.max),
                          rawHeight <= CGFloat(Int.max)
                    else { return nil }
                    let width = Int(rawWidth.rounded(.up))
                    let height = Int(rawHeight.rounded(.up))
                    guard dimensionsAreAllowed(
                        width: width,
                        height: height,
                        maximumDimension: maxVideoDimension,
                        maximumPixels: maxVideoPixels
                    ) else { return nil }
                }
                return VideoMetadata(duration: duration)
            } onCancel: {
                asset.cancelLoading()
            }
        } catch {
            try Task.checkCancellation()
            return nil
        }
    }

    static func imageSourceIsAllowed(_ source: CGImageSource) -> Bool {
        guard (1...maxImageFrames).contains(CGImageSourceGetCount(source)),
              let properties = CGImageSourceCopyPropertiesAtIndex(
                source,
                0,
                [kCGImageSourceShouldCache: false] as CFDictionary
              ) as? [CFString: Any],
              let width = (properties[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
              let height = (properties[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue
        else { return false }
        return dimensionsAreAllowed(
            width: width,
            height: height,
            maximumDimension: maxImageDimension,
            maximumPixels: maxImagePixels
        )
    }
}

enum PromptAttachmentPresentationPolicy {
    static let councilUnavailableHelp =
        String(localized: "Attachments are not available in Council yet. Use a standard Chat for images, video, or documents.")
    static let videoSamplingHelp =
        String(localized: "Videos are analyzed as a bounded sequence of sampled frames, not at full frame rate. Brief events may be missed.")

    static func allowsAttachments(isCouncil: Bool) -> Bool {
        !isCouncil
    }

    static func shouldClearPendingAttachments(
        wasAllowed: Bool,
        isAllowed: Bool
    ) -> Bool {
        wasAllowed && !isAllowed
    }

    static func help(
        isAllowed: Bool,
        supportsImages: Bool,
        supportsVideo: Bool
    ) -> String {
        guard isAllowed else { return councilUnavailableHelp }
        if supportsVideo { return String(localized: "Attach documents, photos or videos. ") + videoSamplingHelp }
        if supportsImages { return String(localized: "Attach documents or photos") }
        return String(localized: "Attach documents (PDF, DOCX, text)")
    }
}

/// Composer sizing is driven by text and the proposed width, never a measured
/// SwiftUI frame published back into the layout. The native editor owns scrolling.
enum PromptEditorMetrics {
    static let fontSize: CGFloat = 14
    static let lineSpacing: CGFloat = 3
    static let minimumHeight: CGFloat = 24
    static let maximumHeight: CGFloat = 108
    static let verticalInset: CGFloat = 3

    @MainActor
    static var paragraphStyle: NSParagraphStyle {
        let style = NSMutableParagraphStyle()
        style.lineSpacing = lineSpacing
        style.lineBreakMode = .byWordWrapping
        return style
    }

    @MainActor
    static func height(for text: String, width: CGFloat, maximumHeight: CGFloat) -> CGFloat {
        guard width.isFinite, width > 0 else { return minimumHeight }
        let ceiling = max(minimumHeight, maximumHeight)
        let storage = NSTextStorage(string: text, attributes: [
            .font: NSFont.systemFont(ofSize: fontSize),
            .paragraphStyle: paragraphStyle,
        ])
        let layout = NSLayoutManager()
        // A bounded container avoids laying out a huge pasted draft beyond the
        // visible well. Any remaining glyphs mean the editor needs its maximum.
        let container = NSTextContainer(containerSize: NSSize(
            width: width,
            height: ceiling
        ))
        container.lineFragmentPadding = 0
        layout.addTextContainer(container)
        storage.addLayoutManager(layout)
        layout.ensureLayout(for: container)
        let fitted = layout.glyphRange(for: container)
        if NSMaxRange(fitted) < layout.numberOfGlyphs { return ceiling }
        let lastLine = layout.extraLineFragmentTextContainer === container
            ? layout.extraLineFragmentRect.maxY : 0
        let contentHeight = max(layout.usedRect(for: container).maxY, lastLine)
        return min(ceiling, max(minimumHeight, ceil(contentHeight + verticalInset * 2)))
    }
}

/// Puts the caret into the composer's editor once a choice in one of the
/// composer's own controls is done, so the next keystroke is the message.
struct ComposerFocusKey: EnvironmentKey {
    static let defaultValue: (@MainActor () -> Void)? = nil
}

extension EnvironmentValues {
    var focusComposer: (@MainActor () -> Void)? {
        get { self[ComposerFocusKey.self] }
        set { self[ComposerFocusKey.self] = newValue }
    }
}

/// The composer of a conversation the user has just created takes the caret
/// once. `take` drops the request, whether or not the editor accepts input.
struct NewConversationFocusRequest: Sendable {
    let id: UUID
    let take: @MainActor @Sendable () -> Void
}

struct NewConversationFocusKey: EnvironmentKey {
    static let defaultValue: NewConversationFocusRequest? = nil
}

extension EnvironmentValues {
    var newConversationFocus: NewConversationFocusRequest? {
        get { self[NewConversationFocusKey.self] }
        set { self[NewConversationFocusKey.self] = newValue }
    }
}

struct GrowingPromptEditor: NSViewRepresentable {
    @Binding var text: String
    @Binding var isFocused: Bool
    let isEnabled: Bool
    let maximumHeight: CGFloat
    let accessibilityLabel: String
    let accessibilityHint: String
    let onSubmit: () -> Void
    var onDropFiles: (([URL]) -> Void)? = nil
    var onPasteAttachments: ((IncomingAttachments.Content) -> Void)? = nil
    var accessibilityIdentifier = "composer.editor"
    var autofocus = false
    var focusRequest: UUID? = nil
    /// A new value makes the editor first responder and keeps its caret and
    /// selection: a choice in the composer's own controls (`focusComposer`).
    var keepingSelectionFocusRequest: UUID? = nil

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeNSView(context: Context) -> PromptEditorScrollView {
        let scrollView = PromptEditorScrollView()
        scrollView.focusEditorOnAttachment = autofocus
        scrollView.editor.delegate = context.coordinator
        updateNSView(scrollView, context: context)
        return scrollView
    }

    func updateNSView(_ scrollView: PromptEditorScrollView, context: Context) {
        context.coordinator.parent = self
        let editor = scrollView.editor
        editor.onSubmit = onSubmit
        editor.onDropFiles = onDropFiles
        editor.onPasteAttachments = onPasteAttachments
        editor.onFocusChange = { context.coordinator.parent.isFocused = $0 }
        editor.isEditable = isEnabled
        editor.isSelectable = isEnabled
        editor.setAccessibilityLabel(accessibilityLabel)
        editor.setAccessibilityHelp(accessibilityHint)
        editor.setAccessibilityIdentifier(accessibilityIdentifier)
        editor.applyDraftText(text)
        if let focusRequest, context.coordinator.lastFocusRequest != focusRequest, isEnabled {
            context.coordinator.lastFocusRequest = focusRequest
            DispatchQueue.main.async { [weak editor] in
                guard let editor else { return }
                editor.window?.makeFirstResponder(editor)
                editor.setSelectedRange(NSRange(location: 0, length: 0))
                editor.scrollRangeToVisible(editor.selectedRange())
            }
        }
        if let request = keepingSelectionFocusRequest, context.coordinator.lastKeepingSelectionRequest != request, isEnabled {
            context.coordinator.lastKeepingSelectionRequest = request
            DispatchQueue.main.async { [weak editor] in
                guard let editor else { return }
                let selection = editor.selectedRanges
                editor.window?.makeFirstResponder(editor)
                editor.selectedRanges = selection
                editor.scrollRangeToVisible(editor.selectedRange())
            }
        }
    }

    static func dismantleNSView(_ scrollView: PromptEditorScrollView, coordinator: Coordinator) {
        scrollView.editor.delegate = nil
        scrollView.editor.onSubmit = nil
        scrollView.editor.onDropFiles = nil
        scrollView.editor.onPasteAttachments = nil
        scrollView.editor.onFocusChange = nil
        scrollView.editor.undoManager?.removeAllActions()
    }

    func sizeThatFits(
        _ proposal: ProposedViewSize,
        nsView: PromptEditorScrollView,
        context: Context
    ) -> CGSize? {
        let width = proposal.width.map { $0.isFinite ? max(0, $0) : 300 } ?? 300
        return CGSize(width: width, height: PromptEditorMetrics.height(
            for: text, width: width, maximumHeight: maximumHeight
        ))
    }

    final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: GrowingPromptEditor
        var lastFocusRequest: UUID?
        var lastKeepingSelectionRequest: UUID?

        init(_ parent: GrowingPromptEditor) { self.parent = parent }

        func textDidChange(_ notification: Notification) {
            guard let editor = notification.object as? NSTextView else { return }
            parent.text = editor.string
        }
    }
}

final class PromptEditorScrollView: NSScrollView {
    #if DEBUG
    /// Builds the next editors on TextKit 2, as the composer was built before
    /// the pasted-prompt fix. Only the paste measurements set it.
    static var buildsTextKit2EditorForTesting = false
    #endif
    /// TextKit 1, like every other text view of the app and like the
    /// composer's own height measurement (`PromptEditorMetrics.height`).
    /// `NSTextView(frame:)` makes a TextKit 2 view, which lays out only the
    /// lines in view and estimates the rest. After an 8,466-character paste
    /// into the empty composer it took the text for 3,150 pt tall (it is
    /// 3,783 pt), showed y 2,308…2,416, and had no line laid out there: the
    /// editor was at its full height and empty until some later layout.
    /// `ComposerPasteVisibilityTests` measures both.
    let editor: PromptEditorTextView = {
        #if DEBUG
        if PromptEditorScrollView.buildsTextKit2EditorForTesting { return PromptEditorTextView(frame: .zero) }
        #endif
        return PromptEditorTextView(usingTextLayoutManager: false)
    }()
    var focusEditorOnAttachment = false

    init() {
        super.init(frame: .zero)
        borderType = .noBorder
        drawsBackground = false
        hasHorizontalScroller = false
        hasVerticalScroller = true
        scrollerStyle = .overlay
        autohidesScrollers = true
        editor.isRichText = false
        editor.importsGraphics = false
        editor.allowsUndo = true
        editor.drawsBackground = false
        editor.font = .systemFont(ofSize: PromptEditorMetrics.fontSize)
        editor.defaultParagraphStyle = PromptEditorMetrics.paragraphStyle
        editor.typingAttributes = [
            .font: NSFont.systemFont(ofSize: PromptEditorMetrics.fontSize),
            .paragraphStyle: PromptEditorMetrics.paragraphStyle,
            .foregroundColor: NSColor(LLMiniUI.textPrimary),
        ]
        editor.textColor = NSColor(LLMiniUI.textPrimary)
        editor.insertionPointColor = LLMiniUI.Native.ink
        editor.textContainerInset = NSSize(width: 0, height: PromptEditorMetrics.verticalInset)
        editor.isVerticallyResizable = true
        editor.isHorizontallyResizable = false
        editor.autoresizingMask = [.width]
        editor.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        editor.textContainer?.containerSize = NSSize(width: 300, height: CGFloat.greatestFiniteMagnitude)
        editor.textContainer?.widthTracksTextView = true
        editor.textContainer?.lineFragmentPadding = 0
        editor.setAccessibilityIdentifier("composer.editor")
        documentView = editor
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        guard focusEditorOnAttachment, window != nil else { return }
        focusEditorOnAttachment = false
        // Focus publishes a binding; wait until SwiftUI finishes mounting.
        DispatchQueue.main.async { [weak self] in
            guard let self, let window = self.window else { return }
            window.makeFirstResponder(self.editor)
        }
    }

    override func layout() {
        super.layout()
        editor.minSize = NSSize(width: 0, height: contentSize.height)
        if editor.frame.width != contentSize.width {
            editor.setFrameSize(NSSize(width: contentSize.width, height: editor.frame.height))
        }
        editor.sizeToFit()
    }
}

final class PromptEditorTextView: NSTextView {
    var onSubmit: (() -> Void)?
    var onFocusChange: ((Bool) -> Void)?
    /// Files dropped on the text area become attachments instead of pasted paths.
    var onDropFiles: (([URL]) -> Void)?

    override func performDragOperation(_ sender: any NSDraggingInfo) -> Bool {
        if let onDropFiles,
           let urls = sender.draggingPasteboard.readObjects(
               forClasses: [NSURL.self],
               options: [.urlReadingFileURLsOnly: true]
           ) as? [URL], !urls.isEmpty {
            onDropFiles(urls)
            return true
        }
        return super.performDragOperation(sender)
    }

    /// A copied image or file becomes an attachment; text pastes as text.
    var onPasteAttachments: ((IncomingAttachments.Content) -> Void)?
    /// What Paste reads. A test gives the editor a pasteboard of its own, so
    /// the user's clipboard is neither read nor replaced.
    var attachmentPasteboard = NSPasteboard.general

    override func paste(_ sender: Any?) {
        if let onPasteAttachments,
           let content = IncomingAttachments.content(of: attachmentPasteboard, includingPromises: false) {
            onPasteAttachments(content)
            return
        }
        if attachmentPasteboard.name == .general {
            super.paste(sender)
        } else {
            // What AppKit's paste does with the general pasteboard.
            _ = readSelection(from: attachmentPasteboard)
        }
    }

    // A plain-text editor disables Paste for an image-only pasteboard.
    override func validateUserInterfaceItem(_ item: any NSValidatedUserInterfaceItem) -> Bool {
        if item.action == #selector(paste(_:)), isEditable, onPasteAttachments != nil,
           IncomingAttachments.offersContent(attachmentPasteboard, includingPromises: false) {
            return true
        }
        return super.validateUserInterfaceItem(item)
    }
    private let draftUndoManager = UndoManager()

    // One editor belongs to one conversation; window-wide undo must not reach
    // a hidden conversation or apply old ranges after an accepted submission.
    override var undoManager: UndoManager? { draftUndoManager }

    func applyDraftText(_ text: String) {
        guard string != text else { return }
        let selection = selectedRange()
        breakUndoCoalescing()
        draftUndoManager.removeAllActions()
        string = text
        let length = (text as NSString).length
        let location = min(selection.location, length)
        setSelectedRange(NSRange(location: location, length: min(selection.length, length - location)))
        sizeToFit()
        scrollRangeToVisible(selectedRange())
    }

    override func becomeFirstResponder() -> Bool {
        let accepted = super.becomeFirstResponder()
        if accepted { onFocusChange?(true) }
        return accepted
    }

    override func resignFirstResponder() -> Bool {
        let accepted = super.resignFirstResponder()
        if accepted { onFocusChange?(false) }
        return accepted
    }

    override func keyDown(with event: NSEvent) {
        if (event.keyCode == 36 || event.keyCode == 76),
           !event.modifierFlags.contains(.shift), !hasMarkedText() {
            onSubmit?()
            return
        }
        super.keyDown(with: event)
    }
}

enum QueuedTurnsLayoutPolicy {
    static let maximumViewportHeight: CGFloat = 82
    static let minimumViewportHeight: CGFloat = 16

    static func viewportHeight(contentHeight: CGFloat) -> CGFloat {
        guard contentHeight.isFinite, contentHeight > 0 else { return minimumViewportHeight }
        return min(maximumViewportHeight, max(minimumViewportHeight, contentHeight.rounded(.up)))
    }
}

struct PromptField: View {

    let isGenerating: Bool
    let isModelLoaded: Bool
    let isInputEnabled: Bool
    let disabledPlaceholder: String
    let supportsImages: Bool
    let supportsVideo: Bool
    let attachmentsEnabled: Bool
    let maximumPromptBytes: Int
    let queuedTurns: [QueuedTurn]
    let onSend: (String, [URL], [URL], [URL]) -> Bool
    let onQueue: (String, [URL], [URL], [URL], Date?, QueuedTurnDisposition) -> Bool
    let onRemoveQueuedTurn: (QueuedTurn) -> Void
    let onStop: () -> Void
    var draft: ComposerDraft = ComposerDraft()
    var onEditQueuedTurn: ((QueuedTurn) -> Bool)? = nil
    var canSteerCurrentRun = false
    var canDeliverNow: (QueuedTurn) -> Bool = { _ in false }
    var onDeliverNow: (QueuedTurn) -> Void = { _ in }
    var selectedModelAvailable = false
    var selectedModelIsLoaded: Bool? = nil
    var submissionBlocked = false
    var submissionContext: ComposerSubmissionContext? = nil
    var onPrepareAndSend: (@MainActor (
        String, [URL], [URL], [URL], @escaping @MainActor () -> Bool
    ) async throws -> Bool)? = nil
    var onPrepareAndQueue: (@MainActor (
        String, [URL], [URL], [URL], Date?, QueuedTurnDisposition, @escaping @MainActor () -> Bool
    ) async -> Bool)? = nil
    var leadingControls: AnyView? = nil
    var trailingControls: AnyView? = nil
    var contextControls: AnyView? = nil
    var accessControls: AnyView? = nil
    /// Controls of the row under the editor. Each keeps its own
    /// identity, so a control that appears or leaves never remounts another.
    var leadingItems: [ComposerControlItem] = []
    var trailingItems: [ComposerControlItem] = []
    /// The first row inside the composer while a run has something to say.
    var runLine: AnyView? = nil
    /// The share of plan steps done, on the composer's top edge.
    var planProgress: PlanProgressLineModel? = nil
    /// A new value puts the caret into the editor: "Continue with a note".
    var focusRequest: UUID? = nil
    var contextMeter: ContextMeterPresentation? = nil
    /// Shown in a popover under the context count; without it the count opens `onShowContext`.
    var contextDetails: AnyView? = nil
    var onShowContext: (() -> Void)? = nil
    var onCreateSkill: (() -> Void)? = nil
    var onOpenSkills: (() -> Void)? = nil
    var onOpenMCPServers: (() -> Void)? = nil
    var onScheduleTask: (() -> Void)? = nil
    var onOpenRunDetails: (() -> Void)? = nil
    var onRestoreCheckpoint: (() -> Void)? = nil
    var canRestoreCheckpoint = true
    var attachmentsUnavailableReason = String(localized: "Council supports text only. Remove the attachments or use Chat.")
    var attachmentValidator: @MainActor ([URL], [URL], [URL]) async throws -> String? = {
        try await AttachmentPolicy.validationError(images: $0, videos: $1, documents: $2)
    }

    @State private var showFileImporter = false
    @State private var attachmentError: String?
    @State private var attachmentValidationTask: Task<Void, Never>?
    @State private var attachmentValidationID: UUID?
    @State private var checkingSubmissionAttachments = false
    @State private var submissionTask: Task<Void, Never>?
    @State private var submissionID: UUID?
    @State private var submittedDraft: ComposerDraftSnapshot?
    @Environment(\.shortComposerPane) private var shortPane
    @Environment(\.colorSchemeContrast) private var contrast
    @Environment(\.scheduledTasks) private var scheduledTasks
    @State private var scheduledQueueRemoval: ScheduledQueueRemoval?
    @State private var showsContextDetails = false
    @State private var compactControls = false
    @State private var isFocused = false
    @State private var editorFocusRequest: UUID?
    @State private var controlsFocusRequest: UUID?
    @Environment(\.newConversationFocus) private var newConversationFocus
    @State private var queuedTurnsContentHeight: CGFloat = 0
    @State private var dictation = SpeechDictation()
    @State private var pushToTalkOwner = UUID()
    @State private var restorePushToTalkOnActivation = false
    /// The draft before dictation started, and the text dictation last wrote.
    @State private var dictationBase: (prefix: String, written: String)?
    @AppStorage(DictationLanguagePolicy.storageKey) private var dictationLanguage = ""

    private var text: String {
        get { draft.text }
        nonmutating set { draft.text = newValue }
    }
    private var imageURLs: [URL] {
        get { draft.images }
        nonmutating set { draft.images = newValue }
    }
    private var videoURLs: [URL] {
        get { draft.videos }
        nonmutating set { draft.videos = newValue }
    }
    private var docURLs: [URL] {
        get { draft.documents }
        nonmutating set { draft.documents = newValue }
    }
    private var needsModelLoad: Bool { !(selectedModelIsLoaded ?? isModelLoaded) }
    private var needsModelSwitch: Bool { isModelLoaded && needsModelLoad && selectedModelAvailable }
    private var isPreparingSubmission: Bool { submissionID != nil }
    private var isCheckingAttachments: Bool {
        attachmentValidationID != nil || checkingSubmissionAttachments
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            // Below the composer's 1 pt hairline, so all 2 pt of colour show.
            if let planProgress { PlanProgressLine(model: planProgress).padding(.top, 1) }
            VStack(alignment: .leading, spacing: LLMiniUI.Space.md) {
                if let runLine { runLine }
                if shortPane, hasTopNotices {
                    ScrollView { VStack(alignment: .leading, spacing: LLMiniUI.Space.md) { topNotices } }
                        .frame(height: 66)
                } else {
                    topNotices
                }

                HStack(alignment: .top, spacing: LLMiniUI.Space.md) {
                    ZStack(alignment: .topLeading) {
                        // Do not paint placeholder glyphs under the insertion caret.
                        // The native editor owns its caret geometry; showing both at x=0 made
                        // the caret appear to cut through the first letter.
                        if text.isEmpty && !isFocused {
                            Text(promptPlaceholder)
                                .font(.system(size: PromptEditorMetrics.fontSize))
                                .lineSpacing(PromptEditorMetrics.lineSpacing)
                                .foregroundStyle(RunMarkPalette.mutedText(increasedContrast: contrast == .increased))
                                // An instruction such as "Project unavailable. Choose the
                                // folder again." takes a second line instead of losing its end.
                                .lineLimit(2)
                                .fixedSize(horizontal: false, vertical: true)
                                .padding(.vertical, PromptEditorMetrics.verticalInset)
                                .allowsHitTesting(false)
                                .accessibilityHidden(true)
                        }

                        GrowingPromptEditor(
                            text: Binding(get: { text }, set: { text = $0 }),
                            isFocused: $isFocused,
                            isEnabled: isInputEnabled,
                            maximumHeight: shortPane || compactControls
                                ? PromptEditorMetrics.maximumHeight - 40
                                : PromptEditorMetrics.maximumHeight,
                            accessibilityLabel: isGenerating && canSteerCurrentRun
                                ? String(localized: "Correct current task")
                                : isGenerating ? String(localized: "Follow-up message") : String(localized: "Message"),
                            accessibilityHint: editorAccessibilityHint,
                            onSubmit: submit,
                            onDropFiles: { _ = addDroppedFiles($0) },
                            onPasteAttachments: { content in
                                IncomingAttachments.resolve(content, acceptance: .init(
                                    canAttach: attachmentsEnabled && isInputEnabled, supportsImages: supportsImages
                                )) { [draft] in draft.incomingAttachments.append($0) }
                            },
                            focusRequest: editorFocusRequest,
                            keepingSelectionFocusRequest: controlsFocusRequest
                        )
                    }
                    .frame(maxWidth: .infinity, alignment: .topLeading)
                    .padding(.top, 2)
                    .background(Color.clear)
                    .onChange(of: text) {
                        let bounded = ChatContentPolicy.boundedFragment(
                            text,
                            maximumBytes: ChatContentPolicy.maxUserPromptBytes,
                            marker: ""
                        )
                        if bounded.wasTruncated {
                            text = bounded.value
                            attachmentError = "Messages are limited to \(ChatContentPolicy.maxUserPromptBytes / 1024) KB."
                        }
                    }
                    .disabled(!isInputEnabled)
                    dictationButton
                }

                if dictation.isActive {
                    Text(dictation.state == .listening ? String(localized: "Listening…") :
                         dictation.state == .processing ? String(localized: "Processing speech…") : String(localized: "Preparing dictation…"))
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                }
                controlsRow
                if let accessControls {
                    accessControls
                }
            }
            .padding(.horizontal, ConversationLayoutMetrics.surfaceInset)
            .padding(.top, LLMiniUI.Space.lg)
            .padding(.bottom, LLMiniUI.Space.md + 2)
        }
        .background(LLMiniUI.surfaceRaised)
        .clipShape(RoundedRectangle(cornerRadius: LLMiniUI.Radius.composer, style: .continuous))
        .overlay {
            // One neutral hairline in every mode; the progress line owns the top edge.
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.composer, style: .continuous)
                .strokeBorder(RunMarkPalette.hairline(increasedContrast: contrast == .increased), lineWidth: 1)
                .allowsHitTesting(false)
        }
        .conversationGeometrySurface("composer")
        .onGeometryChange(for: CGFloat.self) { $0.size.width } action: {
            compactControls = $0 < 470
        }
        .dropDestination(for: URL.self) { urls, _ in
            addDroppedFiles(urls)
        }

        .fileImporter(
            isPresented: $showFileImporter,
            allowedContentTypes: allowedTypes,
            allowsMultipleSelection: true
        ) { result in
            guard let urls = try? result.get() else { return }
            addAttachments(urls)
        }
        // Dictation writes into this draft only; leaving the chat ends it.
        .onAppear {
            installPushToTalk()
            // A new conversation's empty draft: the caret is at its start.
            if let request = newConversationFocus {
                request.take()
                if isInputEnabled { controlsFocusRequest = request.id }
            }
        }
        .onChange(of: isFocused) { _, focused in if focused { installPushToTalk() } }
        .onChange(of: focusRequest) { _, request in if request != nil { editorFocusRequest = request } }
        .onChange(of: ObjectIdentifier(draft)) {
            dictationBase = nil; dictation.cancel(); cancelAttachmentValidation()
        }
        .onChange(of: draft.incomingAttachments.first?.id, initial: true) { receiveIncomingAttachments() }
        .onChange(of: attachmentValidationID) { receiveIncomingAttachments() }
        .onDisappear {
            PushToTalkShortcut.shared.remove(owner: pushToTalkOwner)
            dictationBase = nil; dictation.cancel()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didResignActiveNotification)) { _ in
            restorePushToTalkOnActivation = PushToTalkShortcut.shared.isOwned(by: pushToTalkOwner)
            PushToTalkShortcut.shared.remove(owner: pushToTalkOwner)
            stopDictation()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            if restorePushToTalkOnActivation { installPushToTalk() }
        }
        .onChange(of: attachmentsEnabled) { _, isAllowed in
            guard !isAllowed else { return }
            showFileImporter = false
            cancelAttachmentValidation()
            cancelSubmission(message: "Task settings changed. Your draft is saved.")
        }
        .onChange(of: draft.snapshot) { _, current in
            if let submittedDraft, current != submittedDraft {
                cancelSubmission(message: "The draft changed. Send again when ready.")
            }
        }
        .onChange(of: submissionContext) {
            cancelAttachmentValidation()
            cancelSubmission(message: String(localized: "Task or model selection changed. Your draft is saved."))
        }
        .onChange(of: isInputEnabled) { _, enabled in
            if !enabled { cancelAttachmentValidation(); cancelSubmission(message: nil) }
        }
        .onDisappear { cancelAttachmentValidation(); cancelSubmission(message: nil) }
    }

    private var hasTopNotices: Bool {
        !queuedTurns.isEmpty
            || promptLimitError != nil || attachmentError != nil || isCheckingAttachments
            || !imageURLs.isEmpty || !videoURLs.isEmpty || !docURLs.isEmpty
    }

    @ViewBuilder
    private var topNotices: some View {
        if !queuedTurns.isEmpty {
            queuedTurnsView
        }
        if let inputError = promptLimitError ?? attachmentError {
            Label(inputError, systemImage: "exclamationmark.triangle.fill")
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
        }
        if isCheckingAttachments {
            HStack(spacing: 6) {
                ProgressView().controlSize(.small)
                Text("Checking attachments…")
                    .font(LLMiniType.caption)
            }
            .accessibilityIdentifier("composer.checking-attachments")
        }
        if !imageURLs.isEmpty || !videoURLs.isEmpty || !docURLs.isEmpty {
            ScrollView(.horizontal, showsIndicators: false) {
                attachmentsPreview
            }
        }
    }

    /// Mode, access, project and reasoning on the leading side; context,
    /// model and Send on the trailing side. Always one row: when it is too
    /// narrow the labels give way in the order `ComposerRowLayout` states.
    private var controlsRow: some View {
        ComposerRowLayout {
            attachmentMenu.composerControlRole(.add)
            if let leadingControls { leadingControls.composerControlRole(.other) }
            ForEach(leadingItems) { item in
                item.view
                    .conversationGeometrySurface("composer-item-" + item.id)
                    .composerControlRole(ComposerControlRole(itemID: item.id))
            }
            if let contextControls { contextControls.composerControlRole(.project) }
            if let contextMeter {
                contextControl(contextMeter).composerControlRole(.context).composerTrailing()
            }
            ForEach(trailingItems) { item in
                item.view
                    .conversationGeometrySurface("composer-item-" + item.id)
                    .composerControlRole(ComposerControlRole(itemID: item.id))
                    .composerTrailing()
            }
            if let trailingControls { trailingControls.composerControlRole(.other).composerTrailing() }
            HStack(spacing: LLMiniUI.Space.md) { submissionControls }
                .fixedSize()
                .conversationGeometrySurface("composer-actions")
                .composerControlRole(.actions)
                .composerTrailing()
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .conversationGeometrySurface("composer-controls")
        // Only an editor that takes input asks; a request is not kept for later.
        .environment(\.focusComposer) { if isInputEnabled { controlsFocusRequest = UUID() } }
    }

    /// Plain muted text; it turns to the primary colour when compaction is
    /// near and gains weight past the limit. It opens Runtime details.
    private func contextControl(_ meter: ContextMeterPresentation) -> some View {
        let state = ComposerContextRingState(meter)
        return Button {
            if contextDetails != nil { showsContextDetails = true } else { onShowContext?() }
        } label: {
            // The whole reading, the used part alone, then nothing: the
            // toolbar's details menu shows the same numbers.
            ViewThatFits(in: .horizontal) {
                Text(verbatim: meter.composerLabel ?? String(localized: "Context")).lineLimit(1).fixedSize()
                if let used = meter.composerUsedLabel {
                    Text(verbatim: used).lineLimit(1).fixedSize()
                }
                Color.clear.frame(width: 0, height: 0)
            }
            .font(LLMiniType.metric)
            .fontWeight(state == .overLimit ? .semibold : .medium)
            .foregroundStyle(contextCountColor)
            .frame(minHeight: ComposerControlMetrics.height)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(contextDetails == nil && onShowContext == nil)
        .help(meter.composerHelp)
        .accessibilityLabel(meter.accessibilityLabel)
        .accessibilityIdentifier("composer.contextCount")
        .conversationGeometrySurface("composer-context")
        .popover(isPresented: $showsContextDetails, arrowEdge: .bottom) {
            VStack(alignment: .leading, spacing: 0) {
                contextDetails
                if let onShowContext {
                    Divider()
                    Button {
                        showsContextDetails = false
                        onShowContext()
                    } label: {
                        Label("Context inspector", systemImage: "text.magnifyingglass")
                            .font(LLMiniType.body)
                            .foregroundStyle(LLMiniUI.textPrimary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .padding(LLMiniUI.Space.lg)
                    .accessibilityIdentifier("composer.contextInspector")
                }
            }
            .background(LLMiniUI.canvas)
        }
    }

    private var dictationButton: some View {
        let listening = dictation.state == .listening
        let preparing: String? = if case .preparing(let message) = dictation.state { message }
            else if dictation.state == .processing { String(localized: "Processing speech…") } else { nil }
        return Button {
            if dictation.isActive { stopDictation() } else { startDictation() }
        } label: {
            Group {
                if preparing != nil {
                    ProgressView().controlSize(.small)
                } else {
                    Image(systemName: listening ? "mic.fill" : "mic")
                        .font(.system(size: 14, weight: .regular))
                        .foregroundStyle(listening ? LLMiniUI.textPrimary : LLMiniUI.textSecondary)
                        .symbolEffect(.pulse, isActive: listening)
                }
            }
            .frame(width: ComposerControlMetrics.height, height: ComposerControlMetrics.height)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(!isInputEnabled)
        .help(preparing ?? (listening
            ? String(localized: "Stop dictation")
            : String(localized: "Dictate in \(DictationLanguagePolicy.displayName(DictationLanguagePolicy.locale(stored: dictationLanguage).identifier)) — right-click to choose the language")))
        .help(String(localized: "Hold Option-Space to dictate"))
        .accessibilityLabel(dictation.isActive ? String(localized: "Stop dictation") : String(localized: "Dictate"))
        .accessibilityValue(preparing ?? (listening ? String(localized: "Listening…") : String(localized: "Hold Option-Space to dictate")))
        .contextMenu {
            Button {
                dictationLanguage = ""
            } label: {
                Label("Keyboard layout language", systemImage: dictationLanguage.isEmpty ? "checkmark" : "")
            }
            Divider()
            ForEach(DictationLanguagePolicy.choices(), id: \.self) { identifier in
                Button {
                    dictationLanguage = identifier
                } label: {
                    Label(DictationLanguagePolicy.displayName(identifier),
                          systemImage: dictationLanguage == identifier ? "checkmark" : "")
                }
            }
        }
    }

    private func startDictation() {
        guard isInputEnabled, !dictation.isActive else { return }
        SpeechPlayback.shared.stop()
        attachmentError = nil
        let current = text
        let prefix = current.isEmpty || current.last?.isWhitespace == true ? current : current + " "
        dictationBase = (prefix, current)
        dictation.onTranscript = { transcript in
            guard let base = dictationBase else { return }
            // Typing into the field during dictation hands the text back to the user.
            guard text == base.written else {
                stopDictation()
                return
            }
            let updated = transcript.isEmpty ? base.written : base.prefix + transcript
            dictationBase = (base.prefix, updated)
            text = updated
        }
        dictation.onFailure = { error in
            dictationBase = nil
            attachmentError = error.localizedDescription
        }
        dictation.start(locale: DictationLanguagePolicy.locale(stored: dictationLanguage))
    }

    private func stopDictation() {
        guard dictation.isActive else { return }
        dictation.stop()
    }

    private func installPushToTalk() {
        PushToTalkShortcut.shared.install(owner: pushToTalkOwner,
            begin: { startDictation() }, end: { stopDictation() })
    }

    private var attachmentMenu: some View {
        Menu {
            Button("Attach files…", systemImage: "paperclip") { showFileImporter = true }
                .disabled(!attachmentsEnabled || !isInputEnabled || isCheckingAttachments)
            if let onOpenMCPServers {
                Divider()
                Button("MCP servers…", systemImage: "puzzlepiece.extension", action: onOpenMCPServers)
                    .accessibilityIdentifier("composer.mcp")
            }
            if let onOpenSkills {
                Divider()
                Button("Skills…", systemImage: "sparkles", action: onOpenSkills)
            }
            if let onCreateSkill {
                Button("Create skill from this work…", systemImage: "sparkles", action: onCreateSkill)
            }
            if let onScheduleTask {
                Divider()
                Button("Schedule…", systemImage: "calendar.badge.clock", action: onScheduleTask)
            }
            if onOpenRunDetails != nil || onRestoreCheckpoint != nil {
                Divider()
                if let onOpenRunDetails {
                    Button("Run details…", systemImage: "list.bullet.rectangle", action: onOpenRunDetails)
                }
                if let onRestoreCheckpoint {
                    Button("Restore file checkpoint…", systemImage: "clock.arrow.circlepath",
                        action: onRestoreCheckpoint)
                        .disabled(!canRestoreCheckpoint)
                }
            }
        } label: {
            Image(systemName: "plus")
                .font(.system(size: 15, weight: .regular))
                .foregroundStyle(LLMiniUI.textSecondary)
                .frame(width: ComposerControlMetrics.height, height: ComposerControlMetrics.height)
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .help(attachmentHelp)
        .accessibilityLabel("Add files or skill")
        .accessibilityIdentifier("composer.add")
        .conversationGeometrySurface("composer-add")
    }

    /// Send, Stop and their neighbours are neutral round buttons: the primary
    /// one is the text colour on the surface, a secondary one is a hairline fill.
    private func roundActionLabel(_ systemImage: String, size: CGFloat, primary: Bool, enabled: Bool) -> some View {
        Image(systemName: systemImage)
            .font(.system(size: size, weight: .semibold))
            .foregroundStyle(!enabled ? LLMiniUI.inkFaint : primary ? LLMiniUI.surfaceRaised : LLMiniUI.textPrimary)
            .frame(width: ComposerControlMetrics.actionSize, height: ComposerControlMetrics.actionSize)
            .background(Circle().fill(!enabled ? LLMiniUI.control : primary ? LLMiniUI.textPrimary : LLMiniUI.line))
            .contentShape(Circle())
    }

    @ViewBuilder
    private var submissionControls: some View {
                if isPreparingSubmission {
                    Button {
                        cancelSubmission(message: String(localized: "Loading cancelled. Your draft is saved."))
                    } label: {
                        roundActionLabel("stop.fill", size: 10, primary: true, enabled: true)
                    }
                    .buttonStyle(.plain)
                    .keyboardShortcut(.escape, modifiers: [])
                    .help("Cancel loading and keep the draft")
                    .accessibilityLabel("Cancel loading")
                } else if isGenerating {
                    if canSteerCurrentRun {
                        Button(action: submit) {
                            roundActionLabel("arrow.turn.up.right", size: 13, primary: false, enabled: canSendCorrection)
                        }
                        .buttonStyle(.plain)
                        .disabled(!canSendCorrection)
                        .help("Send a correction to the running task")
                        .accessibilityLabel("Correct current task")
                        .accessibilityIdentifier("composer.send")
                        .conversationGeometrySurface("composer-send")
                    }

                    followUpMenu

                    Button(action: onStop) {
                        roundActionLabel("stop.fill", size: 10, primary: true, enabled: true)
                    }
                    .buttonStyle(.plain)
                    .keyboardShortcut(.escape, modifiers: [])
                    .help("Stop generation")
                    .accessibilityLabel("Stop generation")
                    .accessibilityIdentifier("composer.stop")
                    .conversationGeometrySurface("composer-stop")
                } else {
                    sendControl
                }
    }

    private var followUpMenu: some View {
        Menu {
            Button("After current run") {
                queue(scheduledFor: nil, disposition: .afterCurrentRun)
            }
            Button("Correct current task") {
                queue(scheduledFor: nil, disposition: .steerCurrentRun)
            }
            .disabled(!canSendCorrection)
            .help("Corrections keep the reviewed requirements, access and limits. Changing them requires a new task.")
            Button("Stop and replace") {
                queue(scheduledFor: nil, disposition: .interruptAndApply)
            }
            Divider()
            Button("In 5 minutes") {
                queue(
                    scheduledFor: Date().addingTimeInterval(5 * 60),
                    disposition: .afterCurrentRun
                )
            }
            Button("In 30 minutes") {
                queue(
                    scheduledFor: Date().addingTimeInterval(30 * 60),
                    disposition: .afterCurrentRun
                )
            }
        } label: {
            if canSteerCurrentRun {
                Image(systemName: "chevron.down")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(LLMiniUI.textSecondary)
                    .frame(width: 20, height: ComposerControlMetrics.actionSize)
                    .contentShape(Rectangle())
            } else {
                roundActionLabel("tray.and.arrow.down.fill", size: 11, primary: false, enabled: canSend)
            }
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .disabled(!canSend)
        .help("Queue or schedule this follow-up")
        .accessibilityLabel("Queue or schedule follow-up")
        .accessibilityIdentifier("composer.followUp")
        .conversationGeometrySurface("composer-follow-up")
    }

    /// Muted while there is room, the primary text colour once compaction is
    /// near (the composer's existing 85 % threshold) and past the limit.
    private var contextCountColor: Color {
        switch ComposerContextRingState(contextMeter) {
        case .warning, .overLimit: LLMiniUI.textPrimary
        case .unavailable, .normal: RunMarkPalette.mutedText(increasedContrast: contrast == .increased)
        }
    }

    private var sendControl: some View {
        Button(action: send) {
            roundActionLabel("arrow.up", size: 13, primary: true, enabled: canSend)
        }
        .buttonStyle(.plain)
        .disabled(!canSend)
        .help(needsModelSwitch
              ? String(localized: "Switch to the selected local model and send this message")
              : needsModelLoad && selectedModelAvailable
              ? String(localized: "Load the selected local model and send this message") : String(localized: "Send message"))
        .accessibilityLabel(needsModelSwitch ? String(localized: "Switch & Send")
                            : needsModelLoad && selectedModelAvailable
                            ? String(localized: "Load & Send") : String(localized: "Send message"))
        .accessibilityIdentifier("composer.send")
        .conversationGeometrySurface("composer-send")
    }

    private var allowedTypes: [UTType] {
        var types: [UTType] = [.pdf, .plainText, .sourceCode, .json, .yaml, .xml, .commaSeparatedText]
        if let wordDocument = UTType(filenameExtension: "docx") {
            types.append(wordDocument)
        }
        if supportsImages { types.append(.image) }
        if supportsVideo { types.append(.movie) }
        return types
    }

    private var attachmentHelp: String {
        if !attachmentsEnabled { return attachmentsUnavailableReason }
        return PromptAttachmentPresentationPolicy.help(
            isAllowed: attachmentsEnabled,
            supportsImages: supportsImages,
            supportsVideo: supportsVideo
        )
    }

    /// Files dropped from Finder or the Desktop pass the same checks as the + button.
    private func addDroppedFiles(_ urls: [URL]) -> Bool {
        let files = urls.filter(\.isFileURL)
        guard !files.isEmpty else { return false }
        guard attachmentsEnabled, isInputEnabled else {
            attachmentError = attachmentHelp
            return true
        }
        let accepted = files.filter { url in
            guard let type = UTType(filenameExtension: url.pathExtension),
                  allowedTypes.contains(where: { type.conforms(to: $0) })
            else {
                let isImage = UTType(filenameExtension: url.pathExtension)?.conforms(to: .image) == true
                attachmentError = isImage
                    ? String(localized: "The selected model cannot read images. Choose a model with vision to attach \(url.lastPathComponent).")
                    : String(localized: "\(url.lastPathComponent) is not a supported attachment type.")
                return false
            }
            return true
        }
        addAttachments(accepted)
        return true
    }

    /// Drops on the conversation and pastes arrive one batch at a time, after
    /// the previous batch has been checked.
    private func receiveIncomingAttachments() {
        guard attachmentValidationID == nil, let delivery = draft.incomingAttachments.first else { return }
        draft.incomingAttachments.removeFirst()
        guard attachmentsEnabled, isInputEnabled else {
            attachmentError = attachmentHelp
            return
        }
        _ = addDroppedFiles(delivery.urls)
        if let rejection = delivery.rejection { attachmentError = rejection.message }
    }

    private func addAttachments(_ urls: [URL]) {
        guard !urls.isEmpty, attachmentValidationID == nil, attachmentsEnabled, isInputEnabled else { return }
        let identifier = UUID()
        let owner = draft
        attachmentValidationID = identifier
        attachmentValidationTask = Task { @MainActor in
            defer {
                if attachmentValidationID == identifier {
                    attachmentValidationID = nil; attachmentValidationTask = nil
                }
            }
            for url in urls.prefix(AttachmentPolicy.maxTotalCount + 1) {
                guard !Task.isCancelled, attachmentValidationID == identifier,
                      draft === owner, attachmentsEnabled, isInputEnabled else { return }
                let type = UTType(filenameExtension: url.pathExtension)
                let kind: AttachmentPolicy.Kind = type?.conforms(to: .image) == true ? .image
                    : type?.conforms(to: .movie) == true ? .video : .document
                var images = imageURLs, videos = videoURLs, documents = docURLs
                switch kind {
                case .image: images.append(url)
                case .video: videos.append(url)
                case .document: documents.append(url)
                }
                let scoped = url.startAccessingSecurityScopedResource()
                defer { if scoped { url.stopAccessingSecurityScopedResource() } }
                do {
                    let error = try await attachmentValidator(images, videos, documents)
                    guard !Task.isCancelled, attachmentValidationID == identifier,
                          draft === owner, attachmentsEnabled, isInputEnabled else { return }
                    if let error { attachmentError = error; continue }
                    attachmentError = nil
                    switch kind {
                    case .image: imageURLs.append(url)
                    case .video: videoURLs.append(url)
                    case .document: docURLs.append(url)
                    }
                } catch is CancellationError { return }
                catch {
                    guard !Task.isCancelled, attachmentValidationID == identifier, draft === owner,
                          attachmentsEnabled, isInputEnabled else { return }
                    attachmentError = error.localizedDescription
                }
            }
        }
    }

    private func cancelAttachmentValidation() {
        attachmentValidationID = nil
        attachmentValidationTask?.cancel()
        attachmentValidationTask = nil
    }

    private var canSend: Bool {
        isInputEnabled
            && !isPreparingSubmission
            && !isCheckingAttachments
            && !submissionBlocked
            && (isModelLoaded || (selectedModelAvailable && onPrepareAndSend != nil))
            && ChatContentPolicy.isWithin(
                text,
                maximumBytes: maximumPromptBytes
            )
            && !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var canSendCorrection: Bool {
        canSend && isGenerating && canSteerCurrentRun
            && imageURLs.isEmpty && videoURLs.isEmpty && docURLs.isEmpty
    }

    private var promptLimitError: String? {
        guard !ChatContentPolicy.isWithin(
            text,
            maximumBytes: maximumPromptBytes
        ) else { return nil }
        if maximumPromptBytes == CouncilToolProvider.maximumQuestionBytes {
            return String(localized: "Council questions are limited to \(maximumPromptBytes / 1024) KB. Shorten the question or use Chat.")
        }
        return String(localized: "Messages are limited to \(maximumPromptBytes / 1024) KB.")
    }

    private var promptPlaceholder: String {
        if !isInputEnabled { return disabledPlaceholder }
        // The field steers the running task, as its accessibility label says.
        if isGenerating && canSteerCurrentRun { return String(localized: "Correct current task…") }
        return String(localized: "Describe a task or ask a question…")
    }

    private var editorAccessibilityHint: String {
        guard isInputEnabled else { return promptPlaceholder }
        if canSendCorrection {
            return String(localized: "Return sends a correction to the running task. Shift-Return inserts a new line.")
        }
        return isGenerating
            ? String(localized: "Return queues this message after the current run. Shift-Return inserts a new line.")
            : needsModelSwitch
            ? String(localized: "Return switches to the selected local model and sends this message. Shift-Return inserts a new line.")
            : needsModelLoad && selectedModelAvailable
            ? String(localized: "Return loads the selected local model and sends this message. Shift-Return inserts a new line.")
            : String(localized: "Return sends this message. Shift-Return inserts a new line.")
    }

    private func submit() {
        stopDictation()
        if isGenerating {
            queue(scheduledFor: nil, disposition: canSendCorrection ? .steerCurrentRun : .afterCurrentRun)
        } else {
            send()
        }
    }

    private func send() {
        guard canSend, !isGenerating else { return }
        guard attachmentsEnabled || (imageURLs.isEmpty && videoURLs.isEmpty && docURLs.isEmpty) else {
            attachmentError = attachmentsUnavailableReason
            return
        }
        let pending = draft.snapshot
        attachmentError = nil
        let identifier = UUID()
        submissionID = identifier
        submittedDraft = pending
        checkingSubmissionAttachments = !pending.images.isEmpty || !pending.videos.isEmpty || !pending.documents.isEmpty
        submissionTask = Task { @MainActor in
            defer {
                if submissionID == identifier {
                    submissionID = nil
                    submissionTask = nil
                    submittedDraft = nil
                    checkingSubmissionAttachments = false
                }
            }
            do {
                let error = try await attachmentValidator(pending.images, pending.videos, pending.documents)
                guard !Task.isCancelled, submissionID == identifier, draft.snapshot == pending,
                      isInputEnabled else { return }
                checkingSubmissionAttachments = false
                if let error { attachmentError = error; return }
                let accepted: Bool
                if let onPrepareAndSend {
                    accepted = try await onPrepareAndSend(
                        pending.text, pending.images, pending.videos, pending.documents,
                        { submissionID == identifier && draft.snapshot == pending })
                } else {
                    accepted = onSend(pending.text, pending.images, pending.videos, pending.documents)
                }
                guard submissionID == identifier else { return }
                if accepted {
                    submittedDraft = nil
                    draft.clear(ifMatching: pending)
                }
            } catch is CancellationError {
                if submissionID == identifier {
                    attachmentError = String(localized: "Loading cancelled. Your draft is saved.")
                }
            } catch {
                if submissionID == identifier { attachmentError = error.localizedDescription }
            }
        }
    }

    private func cancelSubmission(message: String?) {
        guard isPreparingSubmission else { return }
        submissionID = nil
        submittedDraft = nil
        checkingSubmissionAttachments = false
        submissionTask?.cancel()
        submissionTask = nil
        if let message { attachmentError = message }
    }

    private func queue(
        scheduledFor: Date?,
        disposition: QueuedTurnDisposition
    ) {
        guard canSend, isGenerating else { return }
        if disposition == .steerCurrentRun {
            guard canSendCorrection else { return }
        }
        guard attachmentsEnabled || (imageURLs.isEmpty && videoURLs.isEmpty && docURLs.isEmpty) else {
            attachmentError = attachmentsUnavailableReason
            return
        }
        let pending = draft.snapshot
        let identifier = UUID()
        submissionID = identifier
        submittedDraft = pending
        checkingSubmissionAttachments = !pending.images.isEmpty || !pending.videos.isEmpty || !pending.documents.isEmpty
        submissionTask = Task { @MainActor in
            defer {
                if submissionID == identifier {
                    submissionID = nil; submissionTask = nil; submittedDraft = nil
                    checkingSubmissionAttachments = false
                }
            }
            do {
                let error = try await attachmentValidator(pending.images, pending.videos, pending.documents)
                guard !Task.isCancelled, submissionID == identifier, draft.snapshot == pending,
                      isInputEnabled else { return }
                checkingSubmissionAttachments = false
                if let error { attachmentError = error; return }
                let accepted: Bool
                if let onPrepareAndQueue {
                    accepted = await onPrepareAndQueue(
                        pending.text, pending.images, pending.videos, pending.documents, scheduledFor, disposition,
                        { submissionID == identifier && draft.snapshot == pending })
                } else {
                    accepted = onQueue(pending.text, pending.images, pending.videos, pending.documents,
                                       scheduledFor, disposition)
                }
                if accepted, submissionID == identifier {
                    submittedDraft = nil
                    draft.clear(ifMatching: pending)
                    attachmentError = nil
                }
            } catch is CancellationError {
                return
            } catch {
                if submissionID == identifier { attachmentError = error.localizedDescription }
            }
        }
    }

    private var queuedTurnsView: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Label("Request queue", systemImage: "tray.full")
                    .font(.system(size: 11, weight: .semibold))
                Spacer()
                Text("\(queuedTurns.count)")
                    .font(LLMiniType.monoSmall.monospacedDigit())
                    .foregroundStyle(LLMiniUI.textSecondary)
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(queuedTurns) { turn in
                        #if DEBUG
                        let _ = ConversationRenderProbe.record("queue." + turn.id.uuidString)
                        #endif
                        HStack(spacing: 8) {
                            VStack(alignment: .leading, spacing: 2) {
                                if let scheduled = scheduledTasks?.queuedRequest(for: turn) {
                                    // A request a schedule queued is its task: the title and
                                    // what the user wrote, not the request written around them.
                                    Text(scheduled.title)
                                        .font(LLMiniType.captionStrong)
                                        .lineLimit(1)
                                    Text(scheduled.instructions.split(whereSeparator: \.isWhitespace).joined(separator: " "))
                                        .font(LLMiniType.caption)
                                        .foregroundStyle(LLMiniUI.textSecondary)
                                        .lineLimit(1)
                                        .textSelection(.enabled)
                                } else {
                                    Text(turn.prompt)
                                        .font(LLMiniType.caption)
                                        .lineLimit(2)
                                        .textSelection(.enabled)
                                }
                                if turn.disposition == .steerCurrentRun {
                                    HStack(spacing: 8) {
                                        Text(turn.correctionDeliveryStatus ?? "")
                                            .font(LLMiniType.micro).foregroundStyle(LLMiniUI.textSecondary)
                                        if canDeliverNow(turn) {
                                            Button("Deliver now") { onDeliverNow(turn) }
                                                .buttonStyle(.plain).font(LLMiniType.micro)
                                                .foregroundStyle(LLMiniUI.textSecondary)
                                                .accessibilityIdentifier("queued-message.deliver-now")
                                                .conversationGeometrySurface("queued-message.deliver-now")
                                        }
                                    }
                                } else if let scheduledFor = turn.scheduledFor,
                                          scheduledTasks?.occurrence(forQueued: turn) != nil {
                                    // A request a schedule placed here says why it has not
                                    // started; its task's own model is selected when it starts.
                                    ScheduledQueueTurnNote(turn: turn, scheduledFor: scheduledFor)
                                        .font(LLMiniType.micro)
                                        .foregroundStyle(LLMiniUI.textSecondary)
                                } else if turn.needsModelChoiceReview {
                                    Text("Model changed. Queue this request again to run it.")
                                        .font(LLMiniType.micro)
                                        .foregroundStyle(LLMiniUI.textPrimary)
                                        .help("Edit this request and queue it again with the current model.")
                                } else if let scheduledFor = turn.scheduledFor {
                                    Text("Scheduled \(scheduledFor.formatted(date: .abbreviated, time: .shortened))")
                                        .font(LLMiniType.micro)
                                        .foregroundStyle(LLMiniUI.textSecondary)
                                } else if turn.disposition == .interruptAndApply {
                                    Text("Interrupt and apply")
                                        .font(LLMiniType.micro)
                                        .foregroundStyle(LLMiniUI.textPrimary)
                                }
                            }
                            Spacer()
                            if let onEditQueuedTurn {
                                Button("Edit", systemImage: "pencil") {
                                    stopDictation()
                                    leavingQueue(turn) {
                                        if onEditQueuedTurn(turn) { editorFocusRequest = UUID() }
                                    }
                                }
                                .buttonStyle(.plain).font(LLMiniType.caption)
                                .disabled(!isInputEnabled || isPreparingSubmission || isCheckingAttachments)
                                .help("Edit queued request")
                                .accessibilityLabel("Edit queued request")
                                .accessibilityValue(turn.prompt)
                                .accessibilityIdentifier("queued-message.edit")
                            }
                            Button {
                                leavingQueue(turn) { onRemoveQueuedTurn(turn) }
                            } label: {
                                Image(systemName: "xmark.circle.fill")
                                    .foregroundStyle(LLMiniUI.textSecondary)
                            }
                            .buttonStyle(.plain)
                            .help("Remove queued request")
                            .accessibilityLabel("Remove queued request")
                            .accessibilityValue(turn.prompt)
                        }
                    }
                }
                .onGeometryChange(for: CGFloat.self) { $0.size.height } action: {
                    queuedTurnsContentHeight = $0
                }
            }
            .frame(height: QueuedTurnsLayoutPolicy.viewportHeight(contentHeight: queuedTurnsContentHeight))
        }
        .padding(8)
        .background(
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.md)
                .fill(LLMiniUI.field)
        )
        .scheduledQueueRemovalConfirmation($scheduledQueueRemoval)
    }

    /// Editing or removing a request a schedule queued cancels that run of
    /// its task, so it asks first; any other request leaves at once.
    private func leavingQueue(_ turn: QueuedTurn, perform: @escaping () -> Void) {
        if let request = ScheduledQueueRemoval.request(for: turn, coordinator: scheduledTasks, perform: perform) {
            scheduledQueueRemoval = request
        } else {
            perform()
        }
    }

    private var attachmentsPreview: some View {
        HStack(spacing: 8) {
            ForEach(imageURLs, id: \.self) { url in
                attachmentChip(url: url, icon: "photo") {
                    imageURLs.removeAll { $0 == url }
                }
            }
            ForEach(videoURLs, id: \.self) { url in
                attachmentChip(url: url, icon: "video") {
                    videoURLs.removeAll { $0 == url }
                }
                .help(PromptAttachmentPresentationPolicy.videoSamplingHelp)
                .accessibilityHint(PromptAttachmentPresentationPolicy.videoSamplingHelp)
            }
            ForEach(docURLs, id: \.self) { url in
                attachmentChip(url: url, icon: "doc.text") {
                    docURLs.removeAll { $0 == url }
                }
            }
        }
    }

    private func attachmentChip(url: URL, icon: String, onRemove: @escaping () -> Void) -> some View {
        HStack(spacing: 4) {
            Image(systemName: icon)
                .accessibilityHidden(true)
            Text(url.lastPathComponent).lineLimit(1)
            Button(action: onRemove) {
                Image(systemName: "xmark.circle.fill")
            }
            .buttonStyle(.plain)
            .help("Remove \(url.lastPathComponent)")
            .accessibilityLabel("Remove attachment \(url.lastPathComponent)")
        }
        .font(LLMiniType.caption)
        .padding(.horizontal, 8)
        .frame(height: 24)
        .background(
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm)
                .fill(LLMiniUI.subtleFill)
                .overlay(
                    RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm)
                        .strokeBorder(LLMiniUI.divider)
                )
        )
    }
}
