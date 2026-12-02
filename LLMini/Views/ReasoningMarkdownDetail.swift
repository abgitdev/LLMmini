import AppKit
import SwiftUI

/// Mounted only while a reasoning disclosure is open. One native text surface
/// keeps long code and lists out of the transcript's SwiftUI layout graph.
struct ReasoningMarkdownDetail: View {
    let text: String
    @StateObject private var snapshot = ReasoningMarkdownSnapshot()

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ReasoningMarkdownViewport(document: snapshot.document)
                .frame(maxWidth: .infinity, alignment: .leading)
            if snapshot.document.isTruncated {
                Text("Showing the beginning and the end. Open it in a window to read all of it.")
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, LLMiniUI.Space.lg)
                    .padding(.bottom, LLMiniUI.Space.md)
            }
        }
        .background(LLMiniUI.field, in: RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
        .overlay {
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.md)
                .strokeBorder(LLMiniUI.line, lineWidth: 1)
        }
        .padding(.top, LLMiniUI.Space.xxs)
        .padding(.bottom, LLMiniUI.Space.md)
        .confirmsLinkOpening()
        .onAppear { snapshot.update(text) }
        .onChange(of: text) { _, value in snapshot.update(value) }
        .onDisappear { snapshot.cancel() }
    }
}

enum ReasoningMarkdownPolicy {
    enum Block: Equatable, Sendable {
        case prose(AttributedString)
        case heading(AttributedString)
        case code(String, language: String?)
    }

    struct Document: Equatable, Sendable {
        var blocks: [Block] = []
        var isTruncated = false
    }

    static func parse(_ text: String) -> Document {
        let preview = ToolResultRenderPolicy.preview(text)
        var blocks: [Block] = []
        var lines: [String] = []
        var fence: (marker: Character, count: Int, language: String?)?

        func appendProse() {
            for block in MarkdownProseParsingPolicy.blocks(in: lines.joined(separator: "\n")) {
                switch block {
                case .paragraph(let text): blocks.append(.prose(inline(text)))
                case .heading(_, let text): blocks.append(.heading(inline(text)))
                }
            }
            lines.removeAll(keepingCapacity: true)
        }

        for line in preview.text.components(separatedBy: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if let current = fence {
                let markerCount = trimmed.prefix { $0 == current.marker }.count
                if markerCount >= current.count,
                   trimmed.dropFirst(markerCount).trimmingCharacters(in: .whitespaces).isEmpty {
                    blocks.append(.code(lines.joined(separator: "\n"), language: current.language))
                    lines.removeAll(keepingCapacity: true)
                    fence = nil
                } else {
                    lines.append(line)
                }
            } else if let marker = trimmed.first, marker == "`" || marker == "~",
                      trimmed.prefix(while: { $0 == marker }).count >= 3 {
                appendProse()
                let count = trimmed.prefix { $0 == marker }.count
                let language = trimmed.dropFirst(count).split(whereSeparator: \.isWhitespace).first.map(String.init)
                fence = (marker, count, language)
            } else {
                lines.append(line)
            }
        }
        if let fence {
            blocks.append(.code(lines.joined(separator: "\n"), language: fence.language))
        } else {
            appendProse()
        }
        return Document(blocks: blocks, isTruncated: preview.isTruncated)
    }

    private static func inline(_ text: String) -> AttributedString {
        let normalized = MarkdownListMarkers.normalized(text)
        return (try? AttributedString(markdown: normalized, options: .init(
            allowsExtendedAttributes: false,
            interpretedSyntax: .inlineOnlyPreservingWhitespace
        ))).map(MarkdownLinkPolicy.sanitized) ?? AttributedString(normalized)
    }
}

@MainActor
private final class ReasoningMarkdownSnapshot: ObservableObject {
    @Published private(set) var document = ReasoningMarkdownPolicy.Document()
    private var pendingText: String?
    private var requestedText: String?
    private var task: Task<Void, Never>?

    func update(_ text: String) {
        guard text != requestedText else { return }
        requestedText = text
        pendingText = text
        guard task == nil else { return }
        task = Task {
            while let source = pendingText {
                pendingText = nil
                let worker = Task.detached(priority: .utility) {
                    ReasoningMarkdownPolicy.parse(source)
                }
                let parsed = await withTaskCancellationHandler(
                    operation: { await worker.value },
                    onCancel: { worker.cancel() }
                )
                guard !Task.isCancelled else { return }
                document = parsed
                // Coalesce token updates without postponing rendering until
                // generation stops. Closed disclosures cancel this task.
                do { try await Task.sleep(for: .milliseconds(250)) }
                catch { return }
            }
            task = nil
        }
    }

    func cancel() {
        task?.cancel()
        task = nil
        pendingText = nil
        requestedText = nil
    }
}

private struct ReasoningMarkdownViewport: NSViewRepresentable {
    let document: ReasoningMarkdownPolicy.Document
    @Environment(\.confirmedLinkOpen) private var openLink

    func makeNSView(context: Context) -> ReasoningMarkdownScrollView {
        let view = ReasoningMarkdownScrollView()
        view.onOpenLink = openLink
        view.apply(document)
        return view
    }

    func updateNSView(_ view: ReasoningMarkdownScrollView, context: Context) {
        view.onOpenLink = openLink
        view.apply(document)
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: ReasoningMarkdownScrollView,
                     context: Context) -> CGSize? {
        nsView.size(proposedWidth: proposal.width)
    }
}

@MainActor
private final class ReasoningMarkdownScrollView: NSScrollView, NSTextViewDelegate {
    /// Asks the user before a titled link opens. Nil leaves such links inert.
    var onOpenLink: MarkdownLinkClick.Ask?

    /// Always handled: AppKit never opens a link in reasoning text by itself.
    func textView(_ textView: NSTextView, clickedOnLink link: Any, at charIndex: Int) -> Bool {
        MarkdownLinkClick.handle(link, at: charIndex, in: textView.textStorage, ask: onOpenLink)
        return true
    }

    private let editor = GuardedLinkTextView(usingTextLayoutManager: false)
    private var document: ReasoningMarkdownPolicy.Document?
    private var rendered = NSAttributedString(string: "")
    private var pendingOrigin: NSPoint?
    private let inset = LLMiniUI.Space.lg

    init() {
        super.init(frame: .zero)
        borderType = .noBorder
        drawsBackground = false
        hasHorizontalScroller = false
        hasVerticalScroller = true
        scrollerStyle = .overlay
        autohidesScrollers = true
        automaticallyAdjustsContentInsets = false
        contentInsets = .init(top: 0, left: 0, bottom: 0, right: 0)
        verticalScroller?.controlSize = .small
        editor.isEditable = false
        editor.isSelectable = true
        editor.isRichText = true
        editor.importsGraphics = false
        editor.allowsUndo = false
        editor.drawsBackground = false
        editor.textContainerInset = NSSize(width: inset, height: inset)
        editor.isVerticallyResizable = true
        editor.isHorizontallyResizable = false
        editor.autoresizingMask = [.width]
        editor.maxSize = NSSize(width: 640, height: CGFloat.greatestFiniteMagnitude)
        editor.textContainer?.containerSize = NSSize(width: 640 - inset * 2, height: CGFloat.greatestFiniteMagnitude)
        editor.textContainer?.lineFragmentPadding = 0
        editor.textContainer?.widthTracksTextView = true
        editor.textContainer?.heightTracksTextView = false
        editor.setAccessibilityIdentifier("transcript.reasoning.markdown")
        editor.delegate = self
        documentView = editor
    }

    required init?(coder: NSCoder) { return nil }

    func apply(_ value: ReasoningMarkdownPolicy.Document) {
        guard document != value else { return }
        pendingOrigin = pendingOrigin ?? contentView.bounds.origin
        let selections = editor.selectedRanges
        let result = NSMutableAttributedString(string: "")
        for block in value.blocks {
            if result.length > 0 { result.append(plain("\n\n")) }
            switch block {
            case .prose(let text):
                result.append(SelectableMarkdownParagraphRenderer.render(text))
            case .heading(let text):
                let heading = NSMutableAttributedString(attributedString: SelectableMarkdownParagraphRenderer.render(text))
                heading.addAttribute(.font, value: NSFont.systemFont(ofSize: 13, weight: .semibold),
                                     range: NSRange(location: 0, length: heading.length))
                result.append(heading)
            case .code(let code, let language):
                if let language, !language.isEmpty {
                    result.append(NSAttributedString(string: language + "\n", attributes: [
                        .font: NSFont.systemFont(ofSize: 11),
                        .foregroundColor: LLMiniUI.Native.inkMuted,
                    ]))
                }
                let paragraph = NSMutableParagraphStyle()
                paragraph.lineBreakMode = .byCharWrapping
                paragraph.lineSpacing = 2
                result.append(NSAttributedString(string: code, attributes: [
                    .font: NSFont.monospacedSystemFont(ofSize: 12, weight: .regular),
                    .foregroundColor: LLMiniUI.Native.ink,
                    .paragraphStyle: paragraph,
                ]))
            }
        }
        document = value
        rendered = NSAttributedString(attributedString: result)
        editor.textStorage?.setAttributedString(rendered)
        editor.selectedRanges = selections.map {
            NSValue(range: SelectableMarkdownParagraphRenderer.clampedSelection($0.rangeValue, text: rendered.string))
        }
        needsLayout = true
    }

    private func plain(_ text: String) -> NSAttributedString {
        SelectableMarkdownParagraphRenderer.render(AttributedString(text))
    }

    func size(proposedWidth: CGFloat?) -> CGSize {
        let width = proposedWidth.map { $0.isNaN ? 640 : min(max(0, $0), 16_384) } ?? 640
        let maximum = LLMiniUI.detailMaximumHeight
        guard width > 0, rendered.length > 0 else { return CGSize(width: width, height: 28) }
        let storage = NSTextStorage(attributedString: rendered)
        let layout = NSLayoutManager()
        let container = NSTextContainer(containerSize: NSSize(width: max(1, width - inset * 2),
                                                              height: max(1, maximum - inset * 2)))
        container.lineFragmentPadding = 0
        layout.addTextContainer(container)
        storage.addLayoutManager(layout)
        layout.ensureLayout(for: container)
        guard NSMaxRange(layout.glyphRange(for: container)) >= layout.numberOfGlyphs else {
            return CGSize(width: width, height: maximum)
        }
        let trailing = layout.extraLineFragmentTextContainer === container ? layout.extraLineFragmentRect.maxY : 0
        let used = max(layout.usedRect(for: container).maxY, trailing)
        return CGSize(width: width, height: min(maximum, max(28, ceil(used + inset * 2))))
    }

    override func layout() {
        let origin = pendingOrigin ?? contentView.bounds.origin
        super.layout()
        let size = contentView.bounds.size
        guard size.width.isFinite, size.height.isFinite, size.width > 0, size.height >= 0 else { return }
        editor.minSize = NSSize(width: 0, height: size.height)
        editor.maxSize = NSSize(width: size.width, height: CGFloat.greatestFiniteMagnitude)
        if editor.frame.width != size.width {
            editor.setFrameSize(NSSize(width: size.width, height: editor.frame.height))
        }
        editor.textContainer?.containerSize = NSSize(width: max(1, size.width - inset * 2),
                                                    height: CGFloat.greatestFiniteMagnitude)
        editor.sizeToFit()
        let maximumY = max(0, editor.frame.height - size.height)
        contentView.scroll(to: NSPoint(x: 0, y: min(max(0, origin.y.isFinite ? origin.y : 0), maximumY)))
        reflectScrolledClipView(contentView)
        pendingOrigin = nil
    }
}
