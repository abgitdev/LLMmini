import AppKit
import SwiftUI
import Observation
import Darwin

struct WorkspaceFileOpenRequest {
    let id = UUID()
    let path: String
    let line: Int?
    let rootPath: String
    let threadKey: String
}

/// View-owned transient presentation. Changing text invalidates only the leaf;
/// the split container observes the visibility boundary, never the growing body.
@MainActor @Observable
final class StreamedFilePreviewPresentation {
    /// The user's choice to follow live writes and edits beside the chat.
    static let visibilityKey = "streamedFilePreviewVisible"
    private(set) var isVisible = false
    private(set) var preview: StreamedFilePreview?
    private(set) var label = ""

    static func hasPreview(in snapshot: GenerationTokenProgress.Snapshot?) -> Bool {
        snapshot?.filePreview != nil
    }

    func update(_ snapshot: GenerationTokenProgress.Snapshot?) {
        let next = snapshot?.filePreview
        if preview?.revision != next?.revision { preview = next }
        let nextLabel = next == nil ? "" : (snapshot?.label() ?? "")
        if label != nextLabel { label = nextLabel }
        let nextVisible = Self.hasPreview(in: snapshot)
        if isVisible != nextVisible { isVisible = nextVisible }
    }
}

/// Whether the live file preview fits beside the chat; a narrow window shows
/// it in a popover from the run line instead.
private struct LiveFilePreviewFitsInlineKey: EnvironmentKey {
    static let defaultValue = true
}

extension EnvironmentValues {
    var liveFilePreviewFitsInline: Bool {
        get { self[LiveFilePreviewFitsInlineKey.self] }
        set { self[LiveFilePreviewFitsInlineKey.self] = newValue }
    }
}

struct StreamedFilePreviewPane: View {
    let presentation: StreamedFilePreviewPresentation
    var onClose: (() -> Void)? = nil
    @AppStorage(StreamedFilePreviewPresentation.visibilityKey) private var showsPreview = true
    var body: some View {
        if let preview = presentation.preview {
            VStack(spacing: 0) {
                HStack(spacing: LLMiniUI.Space.md) {
                    Label(presentation.label, systemImage: "doc.text")
                        .font(LLMiniType.control).lineLimit(1).truncationMode(.middle)
                    Spacer(minLength: 0)
                    Button {
                        if let onClose { onClose() } else { showsPreview = false }
                    } label: { Image(systemName: "xmark") }
                        .buttonStyle(.plain).foregroundStyle(LLMiniUI.textSecondary)
                        .help(String(localized: "Hide preview"))
                        .accessibilityLabel(String(localized: "Hide preview"))
                        .accessibilityIdentifier("workspace.streamingFilePreview.hide")
                }
                .padding(LLMiniUI.Space.md)
                .background(LLMiniUI.surfaceSidebar)
                Divider()
                WorkspaceFileViewer(document: preview.document, revision: preview.revision, line: nil,
                    wrapsLines: true, preservesScrollOnRevision: true)
                if preview.document.isTruncated {
                    Text("Showing the latest 64 KiB.")
                        .font(LLMiniType.caption).foregroundStyle(LLMiniUI.textSecondary)
                        .padding(LLMiniUI.Space.sm)
                }
            }
            .background(LLMiniUI.surfaceBase)
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("workspace.streamingFilePreview")
            .conversationGeometrySurface("live-file-preview")
        }
    }
}

/// TextKit owns the document and selection; SwiftUI never measures the file as
/// a Text value or builds a view for each line.
struct WorkspaceFileViewer: NSViewRepresentable {
    let document: WorkspaceFileDocument
    let revision: UUID
    let line: Int?
    var wrapsLines = true
    var preservesScrollOnRevision = false
    @Environment(\.colorScheme) private var colorScheme

    func makeNSView(context: Context) -> WorkspaceFileScrollView {
        WorkspaceFileScrollView()
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: WorkspaceFileScrollView, context: Context) -> CGSize? {
        // The enclosing pane owns its viewport; the document scrolls inside it.
        CGSize(width: max(0, proposal.width ?? 0), height: max(0, proposal.height ?? 0))
    }

    func updateNSView(_ view: WorkspaceFileScrollView, context: Context) {
        view.apply(document, revision: revision, line: line, colorScheme: colorScheme, wrapsLines: wrapsLines, preservesScrollOnRevision: preservesScrollOnRevision)
    }
}

@MainActor
final class WorkspaceFileScrollView: NSScrollView {
    private let editor = WorkspaceFileTextView(usingTextLayoutManager: false)
    private var wrapsLines = true
    private var revision: UUID?
    private var colorScheme: ColorScheme?
    private var pendingLine: NSRange?
    private var resetsScroll = false
    private var needsDocumentLayout = true
    private var measuredContentSize = NSSize.zero
    private var measuredGutterWidth: CGFloat = 30
    private(set) var mainThreadWorkSeconds: TimeInterval = 0

    init() {
        super.init(frame: .zero)
        clipsToBounds = true
        contentView.clipsToBounds = true
        borderType = .noBorder
        drawsBackground = false
        hasHorizontalScroller = true
        hasVerticalScroller = true
        autohidesScrollers = true
        scrollerStyle = .overlay
        automaticallyAdjustsContentInsets = false
        contentView.automaticallyAdjustsContentInsets = false

        editor.isEditable = false
        editor.isSelectable = true
        editor.isRichText = false
        editor.importsGraphics = false
        editor.allowsUndo = false
        editor.isAutomaticLinkDetectionEnabled = false
        editor.isContinuousSpellCheckingEnabled = false
        editor.drawsBackground = true
        editor.textContainerInset = NSSize(width: 16, height: 16)
        editor.isVerticallyResizable = true
        editor.isHorizontallyResizable = true
        editor.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        editor.textContainer?.widthTracksTextView = false
        editor.textContainer?.heightTracksTextView = false
        editor.textContainer?.containerSize = editor.maxSize
        editor.textContainer?.lineFragmentPadding = 0
        editor.setAccessibilityLabel(String(localized: "File contents"))
        editor.setAccessibilityIdentifier("workspace.file.contents")
        documentView = editor

        let gutter = WorkspaceFileLineRuler(scrollView: self, orientation: .verticalRuler)
        gutter.clipsToBounds = true
        gutter.clientView = editor
        gutter.reservedThicknessForMarkers = 0
        gutter.reservedThicknessForAccessoryView = 0
        verticalRulerView = gutter
        hasVerticalRuler = true
        hasHorizontalRuler = false
        rulersVisible = true
    }

    required init?(coder: NSCoder) { return nil }

    func apply(_ document: WorkspaceFileDocument, revision: UUID, line: Int?, colorScheme: ColorScheme, wrapsLines: Bool = true, preservesScrollOnRevision: Bool = false) {
        let hadDocument = self.revision != nil
        let changedFile = self.revision != revision
        let changedWrapping = self.wrapsLines != wrapsLines
        guard changedFile || changedWrapping || self.colorScheme != colorScheme,
              let text = document.text, let lines = document.lines else { return }
        let started = Date()
        defer { mainThreadWorkSeconds += Date().timeIntervalSince(started) }
        let selection = editor.selectedRanges
        let font = NSFont.monospacedSystemFont(
            ofSize: 14,
            weight: .regular
        )
        self.wrapsLines = wrapsLines
        hasHorizontalScroller = !wrapsLines
        editor.isHorizontallyResizable = !wrapsLines
        let paragraph = NSMutableParagraphStyle()
        paragraph.lineBreakMode = .byWordWrapping
        paragraph.lineHeightMultiple = 1.5
        paragraph.headIndent = font.maximumAdvancement.width * 2
        let content = NSMutableAttributedString(string: text, attributes: [
            .font: font,
            .foregroundColor: LLMiniUI.Native.ink,
            .ligature: 0,
            .paragraphStyle: paragraph,
        ])
        // Reads are capped at AgentToolbox.maxReadBytes and tokenization happens
        // on the read task. Only the bounded attributed-text installation is UI work.
        for token in document.tokens {
            let color = WorkspaceSyntaxPalette.color(token.kind, dark: colorScheme == .dark)
            content.addAttribute(.foregroundColor, value: color, range: token.range)
        }
        editor.font = font
        editor.backgroundColor = NSColor(LLMiniUI.surfaceBase)
        editor.textStorage?.setAttributedString(content)
        editor.lines = lines
        editor.highlightedRange = line.map { lines.range(for: $0) }
        if changedFile && (!preservesScrollOnRevision || !hadDocument) {
            editor.setSelectedRange(NSRange(location: 0, length: 0))
            resetsScroll = true
            pendingLine = editor.highlightedRange
        } else {
            if changedFile, line != nil { pendingLine = editor.highlightedRange; resetsScroll = true }
            if changedWrapping {
                contentView.scroll(to: NSPoint(x: 0, y: contentView.bounds.minY))
            }
            editor.selectedRanges = selection.map {
                let range = $0.rangeValue
                let location = min(range.location, content.length)
                return NSValue(range: NSRange(location: location, length: min(range.length, content.length - location)))
            }
        }
        self.revision = revision
        self.colorScheme = colorScheme
        let digits = String(lines.lineCount).count
        let numberWidth = (String(repeating: "8", count: digits) as NSString)
            .size(withAttributes: [.font: font]).width
        measuredGutterWidth = ceil(numberWidth) + 20
        verticalRulerView?.ruleThickness = measuredGutterWidth
        verticalRulerView?.needsDisplay = true
        needsDocumentLayout = true
        // Retile after changing ruler width before restoring the document origin.
        tile()
        needsLayout = true
    }

    override func tile() {
        let scrollOrigin = contentView.bounds.origin
        super.tile()
        guard rulersVisible, hasVerticalRuler, let ruler = verticalRulerView else { return }
        // With overlay scrollers AppKit can leave the clip view underneath the
        // ruler when automatic insets are off. Give the gutter its own width.
        if !NSEdgeInsetsEqual(contentView.contentInsets, NSEdgeInsetsZero) {
            contentView.contentInsets = NSEdgeInsetsZero
        }
        // Own both frames: the ruler's transient AppKit bounds can still be
        // zero during the first SwiftUI layout, even with a nonzero thickness.
        // Native subviews can otherwise paint outside a short SwiftUI host.
        // AppKit's transient tile frames may exceed the viewport at tiny sizes.
        let viewport = bounds
        let proposed = contentView.frame
        let finite = [proposed.minX, proposed.minY, proposed.maxX, proposed.maxY].allSatisfy(\.isFinite)
        let left = finite ? min(viewport.maxX, max(viewport.minX, proposed.minX)) : viewport.minX
        let top = finite ? min(viewport.maxY, max(viewport.minY, proposed.minY)) : viewport.minY
        let rightEdge = finite ? min(viewport.maxX, max(left, proposed.maxX)) : left
        let bottom = finite ? min(viewport.maxY, max(top, proposed.maxY)) : top
        var clip = NSRect(x: left, y: top, width: rightEdge - left, height: bottom - top)
        let right = clip.maxX
        let gutterWidth = min(measuredGutterWidth, max(0, bounds.width))
        ruler.frame = NSRect(x: bounds.minX, y: clip.minY,
                             width: gutterWidth, height: clip.height)
        clip.origin.x = bounds.minX + gutterWidth
        clip.size.width = max(0, right - clip.minX)
        contentView.frame = clip
        // Tiling temporarily widens the clip view beneath the ruler and clamps
        // a right-edge scroll. Restore it after reserving the gutter.
        contentView.scroll(to: scrollOrigin)
    }

    override func layout() {
        super.layout()
        guard let layout = editor.layoutManager, let container = editor.textContainer else { return }
        let viewport = contentView.bounds.size
        guard viewport.width > 0, viewport.height > 0 else { return }
        let started = Date()
        defer { mainThreadWorkSeconds += Date().timeIntervalSince(started) }
        let containerWidth = wrapsLines
            ? max(1, viewport.width - editor.textContainerInset.width * 2)
            : CGFloat.greatestFiniteMagnitude
        if container.containerSize.width != containerWidth {
            container.containerSize = NSSize(width: containerWidth, height: CGFloat.greatestFiniteMagnitude)
            needsDocumentLayout = true
        }
        if needsDocumentLayout {
            layout.ensureLayout(for: container)
            let used = layout.usedRect(for: container)
            let trailingHeight = layout.extraLineFragmentTextContainer === container
                ? layout.extraLineFragmentRect.maxY : 0
            let inset = editor.textContainerInset
            measuredContentSize = NSSize(width: ceil(used.maxX + inset.width * 2),
                height: ceil(max(used.maxY, trailingHeight) + inset.height * 2))
            needsDocumentLayout = false
        }
        let size = NSSize(width: wrapsLines ? viewport.width : max(viewport.width, measuredContentSize.width),
                          height: max(viewport.height, measuredContentSize.height))
        editor.setFrameOrigin(.zero)
        if editor.frame.size != size { editor.setFrameSize(size) }
        if resetsScroll {
            let target = pendingLine.map { editor.lineRect(for: $0) }
            let y = target.map { max(0, $0.midY - viewport.height / 2) } ?? 0
            contentView.scroll(to: NSPoint(x: 0, y: min(y, max(0, size.height - viewport.height))))
            reflectScrolledClipView(contentView)
            pendingLine = nil
            resetsScroll = false
        }
        verticalRulerView?.needsDisplay = true
    }

    #if DEBUG
    var firstGlyphAndGutterFrames: (NSRect, NSRect)? {
        guard let manager = editor.layoutManager, let container = editor.textContainer,
              let ruler = verticalRulerView, !editor.string.isEmpty else { return nil }
        var rect = manager.boundingRect(forGlyphRange: NSRange(location: 0, length: 1), in: container)
        rect.origin.x += editor.textContainerOrigin.x
        rect.origin.y += editor.textContainerOrigin.y
        return (convert(rect, from: editor), convert(ruler.bounds, from: ruler))
    }
    #endif

    override func reflectScrolledClipView(_ clipView: NSClipView) {
        super.reflectScrolledClipView(clipView)
        verticalRulerView?.needsDisplay = true
    }
}

@MainActor
private final class WorkspaceFileTextView: NSTextView {
    var lines = WorkspaceFileLineIndex(text: "")
    var highlightedRange: NSRange?

    func lineRect(for range: NSRange) -> NSRect {
        guard let layoutManager, textContainer != nil else { return .zero }
        let rect: NSRect
        if range.location == (string as NSString).length {
            rect = layoutManager.extraLineFragmentRect
        } else {
            let glyph = layoutManager.glyphIndexForCharacter(at: range.location)
            rect = layoutManager.lineFragmentRect(forGlyphAt: glyph, effectiveRange: nil)
        }
        let height = rect.height > 0 ? rect.height
            : layoutManager.defaultLineHeight(for: font ?? NSFont.systemFont(ofSize: 13))
        return NSRect(x: 0, y: rect.minY + textContainerOrigin.y,
                      width: bounds.width, height: height)
    }

    override func drawBackground(in rect: NSRect) {
        super.drawBackground(in: rect)
        guard let highlightedRange else { return }
        NSColor(LLMiniUI.accentSoft).setFill()
        lineRect(for: highlightedRange).intersection(rect).fill()
    }
}

@MainActor
private final class WorkspaceFileLineRuler: NSRulerView {
    override func drawHashMarksAndLabels(in rect: NSRect) {
        NSGraphicsContext.saveGraphicsState()
        defer { NSGraphicsContext.restoreGraphicsState() }
        NSBezierPath(rect: bounds).addClip()
        NSColor(LLMiniUI.surfaceBase).setFill()
        bounds.intersection(rect).fill()
        guard let editor = clientView as? WorkspaceFileTextView,
              let layout = editor.layoutManager,
              let container = editor.textContainer,
              let font = editor.font else { return }
        let origin = editor.textContainerOrigin
        // Horizontal scrolling must not remove numbers for shorter lines.
        let visible = NSRect(x: 0, y: editor.visibleRect.minY - origin.y,
                             width: editor.bounds.width, height: editor.visibleRect.height)
        let glyphs = layout.glyphRange(forBoundingRect: visible, in: container)
        let attributes: [NSAttributedString.Key: Any] = [
            .font: font,
            .foregroundColor: LLMiniUI.Native.inkMuted,
        ]
        func drawNumber(_ line: Int, in fragment: NSRect) {
            let top = convert(NSPoint(x: 0, y: fragment.minY + origin.y), from: editor).y
            guard top + fragment.height >= rect.minY, top <= rect.maxY else { return }
            let label = String(line) as NSString
            let size = label.size(withAttributes: attributes)
            label.draw(at: NSPoint(x: ruleThickness - size.width - 10,
                                   y: top + (fragment.height - size.height) / 2),
                       withAttributes: attributes)
        }
        // Enumerate only visible fragments; a file with many short lines has
        // the same gutter drawing cost as an ordinary source file.
        layout.enumerateLineFragments(forGlyphRange: glyphs) { fragment, _, _, range, _ in
            let offset = layout.characterIndexForGlyph(at: range.location)
            let line = editor.lines.line(atUTF16Offset: offset)
            if offset == editor.lines.range(for: line).location {
                drawNumber(line, in: fragment)
            }
        }
        if layout.extraLineFragmentTextContainer === container {
            drawNumber(editor.lines.lineCount, in: layout.extraLineFragmentRect)
        } else if layout.numberOfGlyphs == 0 {
            drawNumber(1, in: NSRect(x: 0, y: 0, width: 0,
                                     height: layout.defaultLineHeight(for: font)))
        }
    }
}

struct WorkspaceLargePreview: View {
    let document: WorkspaceFileDocument
    var line: Int? = nil
    var wrapsLines: Binding<Bool> = .constant(true)
    let dismiss: () -> Void
    @State private var revision = UUID()

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(document.path).font(LLMiniType.bodyStrong).lineLimit(1).truncationMode(.middle)
                Spacer()
                WorkspaceWrapToggle(wrapsLines: wrapsLines)
                Button("Done", action: dismiss)
            }.padding(16)
            if document.text != nil {
                WorkspaceFileViewer(document: document, revision: revision, line: line, wrapsLines: wrapsLines.wrappedValue)
            } else { Text("Binary or non-text file").padding(16) }
            if document.isTruncated {
                Text("Preview is truncated.").font(LLMiniType.caption).padding(8)
            }
        }
        .llminiSheetSize(minWidth: 900, idealWidth: 1000, minHeight: 700, idealHeight: 800)
        .background(LLMiniUI.surfaceBase)
    }
}

struct WorkspaceWrapToggle: View {
    @Binding var wrapsLines: Bool

    var body: some View {
        Toggle(isOn: $wrapsLines) {
            Image(systemName: "arrow.turn.down.left")
        }
        .toggleStyle(.button)
        .controlSize(.small)
        .help("Wrap lines")
        .accessibilityLabel("Wrap lines")
        .accessibilityIdentifier("workspace.preview.wrap")
    }
}


/// Each tab retains its native text view while hidden, including its selection
/// and scroll offset. File reads and tokenization remain bounded worker work.
@MainActor @Observable
final class WorkspaceDocumentTabs {
    @Observable final class Tab: Identifiable {
        let id = UUID()
        let path: String
        var document: WorkspaceFileDocument?
        var error: String?
        var line: Int?
        var revision = UUID()
        init(path: String, line: Int?) { self.path = path; self.line = line }
    }
    private(set) var tabs: [Tab] = []
    var selectedID: UUID?
    var selectedPath: String? { tabs.first { $0.id == selectedID }?.path }
    var selectedLine: Int? { tabs.first { $0.id == selectedID }?.line }
    private struct DirectoryIdentity: Equatable, Sendable {
        let device: Int64
        let inode: UInt64
        let birthSeconds: Int64
        let birthNanoseconds: Int64
        init(_ status: stat) {
            device = Int64(status.st_dev); inode = status.st_ino
            birthSeconds = Int64(status.st_birthtimespec.tv_sec)
            birthNanoseconds = Int64(status.st_birthtimespec.tv_nsec)
        }
    }
    private final class TabObservation {
        let policy: WorkspacePathPolicy
        var directories: [DirectoryIdentity] = []
        var directorySources: [DispatchSourceFileSystemObject] = []
        var fileIdentity: RegularFileIdentity?
        var fileSource: DispatchSourceFileSystemObject?
        var task: Task<Void, Never>?
        var dirty = false
        init(policy: WorkspacePathPolicy) { self.policy = policy }
        deinit {
            task?.cancel()
            for source in directorySources { source.cancel() }
            fileSource?.cancel()
        }
    }
    private struct Refresh: Sendable {
        let directories: [DirectoryIdentity]
        let identity: RegularFileIdentity?
        let document: Result<WorkspaceFileDocument, Error>?
    }
    @ObservationIgnored private var observations: [UUID: TabObservation] = [:]
    @ObservationIgnored private let readDocument: @Sendable (String, WorkspacePathPolicy) throws -> WorkspaceFileDocument

    init(readDocument: @escaping @Sendable (String, WorkspacePathPolicy) throws -> WorkspaceFileDocument = {
        try WorkspaceFileDocument.read(path: $0, policy: $1)
    }) { self.readDocument = readDocument }

    isolated deinit {
        for observation in observations.values {
            observation.task?.cancel()
            for source in observation.directorySources { source.cancel() }
            observation.fileSource?.cancel()
        }
    }

    func open(_ request: WorkspaceFileOpenRequest) {
        let policy = WorkspacePathPolicy(rootURL: URL(fileURLWithPath: request.rootPath))
        guard let path = try? policy.relativeLabel(request.path),
              !path.split(separator: "/", omittingEmptySubsequences: false).contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }) else { return }
        let tab: Tab
        if let existing = tabs.first(where: { $0.path == path }) {
            tab = existing
            if tab.line != request.line { tab.line = request.line; tab.revision = UUID() }
        } else {
            tab = Tab(path: path, line: request.line); tabs.append(tab)
            observations[tab.id] = TabObservation(policy: policy)
        }
        selectedID = tab.id
        scheduleRefresh(tab, immediately: tab.document == nil && tab.error == nil)
    }

    /// A fixed coalescing window also makes progress during continuous build
    /// activity. Events during a read request another metadata check, not a
    /// competing read or a cancelled tokenization worker.
    private func scheduleRefresh(_ tab: Tab, immediately: Bool = false) {
        guard let observation = observations[tab.id] else { return }
        if observation.task != nil { observation.dirty = true; return }
        observation.dirty = false
        let baseline = tab.document?.fileIdentity
        let path = tab.path, policy = observation.policy, reader = readDocument
        observation.task = Task { [weak self, weak tab] in
            do {
                if !immediately { try await Task.sleep(for: .milliseconds(200)) }
                let worker = Task.detached(priority: .userInitiated) {
                    let descriptors = (try? policy.fileDirectoryObservationDescriptors(at: path)) ?? []
                    defer { for descriptor in descriptors { Darwin.close(descriptor) } }
                    let directories = descriptors.compactMap { descriptor -> DirectoryIdentity? in
                        var status = stat()
                        return fstat(descriptor, &status) == 0 ? DirectoryIdentity(status) : nil
                    }
                    let identity = try? policy.fileIdentity(at: path)
                    let unchanged = identity.map { baseline?.matchesContents(of: $0) == true } ?? false
                    return Refresh(directories: directories, identity: identity,
                        document: unchanged ? nil : Result { try reader(path, policy) })
                }
                let result = await withTaskCancellationHandler { await worker.value } onCancel: { worker.cancel() }
                try Task.checkCancellation()
                guard let self, let tab, self.observations[tab.id] === observation else {
                    observation.task = nil
                    return
                }
                let rearmed = self.updateObservers(tab, observation: observation, refresh: result)
                if let document = result.document {
                    if baseline != nil || tab.error != nil { tab.line = nil }
                    switch document {
                    case .success(let value): tab.document = value; tab.error = nil
                    case .failure(let error): tab.document = nil; tab.error = error.localizedDescription
                    }
                    tab.revision = UUID()
                }
                observation.task = nil
                // Verify once after newly arming descriptors to cover a write
                // between the bounded read and observer registration.
                if observation.dirty || rearmed { self.scheduleRefresh(tab) }
            } catch { observation.task = nil }
        }
    }

    private func updateObservers(_ tab: Tab, observation: TabObservation, refresh: Refresh) -> Bool {
        var rearmed = false
        func source(_ descriptor: Int32, events: DispatchSource.FileSystemEvent) -> DispatchSourceFileSystemObject {
            let source = DispatchSource.makeFileSystemObjectSource(fileDescriptor: descriptor,
                eventMask: events, queue: .global(qos: .utility))
            source.setEventHandler { [weak self, weak tab] in
                Task { @MainActor in
                    guard let self, let tab else { return }
                    self.scheduleRefresh(tab)
                }
            }
            source.setCancelHandler { Darwin.close(descriptor) }
            source.resume()
            return source
        }
        if observation.directories != refresh.directories {
            for source in observation.directorySources { source.cancel() }
            let descriptors = (try? observation.policy.fileDirectoryObservationDescriptors(at: tab.path)) ?? []
            observation.directories = []
            observation.directorySources = descriptors.compactMap { descriptor in
                var status = stat()
                guard fstat(descriptor, &status) == 0 else { Darwin.close(descriptor); return nil }
                observation.directories.append(DirectoryIdentity(status))
                return source(descriptor, events: [.write, .rename, .delete])
            }
            rearmed = !observation.directorySources.isEmpty
        }
        if observation.fileIdentity?.device != refresh.identity?.device
            || observation.fileIdentity?.inode != refresh.identity?.inode
            || (refresh.identity != nil && observation.fileSource == nil) {
            observation.fileSource?.cancel(); observation.fileSource = nil; observation.fileIdentity = nil
            if let descriptor = try? observation.policy.withReadOnlyFileDescriptor(at: tab.path, { fcntl($0, F_DUPFD_CLOEXEC, 0) }), descriptor >= 0 {
                if let identity = try? BoundedFileReader.identity(fileDescriptor: descriptor) {
                    observation.fileIdentity = identity
                    observation.fileSource = source(descriptor, events: [.write, .extend, .rename, .delete])
                    rearmed = true
                } else { Darwin.close(descriptor) }
            }
        }
        return rearmed
    }

    func close(_ id: UUID) {
        observations.removeValue(forKey: id)?.task?.cancel()
        let index = tabs.firstIndex { $0.id == id } ?? 0
        tabs.removeAll { $0.id == id }
        if selectedID == id { selectedID = tabs.isEmpty ? nil : tabs[min(index, tabs.count - 1)].id }
    }
    func closeAll() {
        for observation in observations.values { observation.task?.cancel() }
        observations.removeAll(); tabs.removeAll(); selectedID = nil
    }
}

struct WorkspaceDocumentPane: View {
    @Bindable var model: WorkspaceDocumentTabs
    var onClose: () -> Void
    @State private var wrapsLines = true

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 0) {
                ScrollView(.horizontal) {
                HStack(spacing: 0) {
                    ForEach(model.tabs) { tab in
                        HStack(spacing: 8) {
                            Button { model.selectedID = tab.id } label: {
                                Label((tab.path as NSString).lastPathComponent, systemImage: "doc.text")
                                    .lineLimit(1)
                            }.buttonStyle(.plain)
                            Button {
                                model.close(tab.id)
                                if model.tabs.isEmpty { onClose() }
                            } label: { Image(systemName: "xmark") }
                                .buttonStyle(.plain).help("Close file")
                                .accessibilityLabel(String(localized: "Close file"))
                        }
                        .font(LLMiniType.control).padding(.horizontal, 12).frame(height: 38)
                        .background(model.selectedID == tab.id ? LLMiniUI.surfaceBase : LLMiniUI.surfaceSidebar)
                    }
                }
                }
                WorkspaceWrapToggle(wrapsLines: $wrapsLines).padding(.horizontal, 8)
            }
            Divider()
            ZStack {
                ForEach(model.tabs) { tab in
                    Group {
                        if let document = tab.document {
                            VStack(spacing: 0) {
                                if document.text != nil {
                                    WorkspaceFileViewer(document: document, revision: tab.revision, line: tab.line, wrapsLines: wrapsLines, preservesScrollOnRevision: true)
                                } else { Text("Binary or non-text file").padding(16) }
                                if document.isTruncated { Text("Preview is truncated.").font(LLMiniType.caption).padding(8) }
                            }
                        } else if let error = tab.error { Text(error).padding(16) }
                        else { ProgressView().controlSize(.small) }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .opacity(model.selectedID == tab.id ? 1 : 0)
                    .allowsHitTesting(model.selectedID == tab.id)
                    .accessibilityHidden(model.selectedID != tab.id)
                }
            }
        }
        .background(LLMiniUI.surfaceBase)
        .onExitCommand { model.closeAll(); onClose() }
        .accessibilityIdentifier("workspace.documentPane")
    }
}

enum WorkspaceSyntaxPalette {
    static func color(_ kind: WorkspaceFileToken.Kind, dark: Bool) -> NSColor {
        let rgb: (Double, Double, Double)
        switch kind {
        case .keyword: rgb = dark ? (0.84, 0.52, 0.73) : (0.60, 0.18, 0.43)
        case .type: rgb = dark ? (0.48, 0.77, 0.75) : (0.12, 0.43, 0.44)
        case .function: rgb = dark ? (0.56, 0.72, 0.91) : (0.16, 0.35, 0.62)
        case .member: rgb = dark ? (0.79, 0.75, 0.59) : (0.44, 0.36, 0.18)
        case .string: rgb = dark ? (0.77, 0.65, 0.47) : (0.58, 0.33, 0.16)
        case .number: rgb = dark ? (0.80, 0.62, 0.85) : (0.49, 0.27, 0.60)
        case .comment: rgb = dark ? (0.46, 0.58, 0.48) : (0.34, 0.44, 0.34)
        case .diffAdded: return LLMiniUI.Native.diffAdded
        case .diffRemoved: return LLMiniUI.Native.diffRemoved
        case .diffHeader: return LLMiniUI.Native.inkMuted
        }
        return NSColor(srgbRed: rgb.0, green: rgb.1, blue: rgb.2, alpha: 1)
    }
}

