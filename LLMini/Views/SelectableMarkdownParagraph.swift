import AppKit
import SwiftUI

/// The answer paragraph's native selection surface. Unlike selectable SwiftUI
/// Text, its height is measured from the proposed width, never its current frame.
/// Headings, tables and fenced code use their existing renderers.
struct SelectableMarkdownParagraph: NSViewRepresentable {
    let text: AttributedString
    @Environment(\.confirmedLinkOpen) private var openLink
    @Environment(\.markdownProseSize) private var proseSize

    func makeNSView(context: Context) -> SelectableMarkdownParagraphTextField {
        let field = SelectableMarkdownParagraphTextField(frame: .zero)
        field.onOpenLink = openLink
        field.apply(rendered)
        return field
    }

    func updateNSView(_ field: SelectableMarkdownParagraphTextField, context: Context) {
        field.onOpenLink = openLink
        field.apply(rendered)
    }

    /// The feed draws the model's text at 15 with the canvas line height.
    private var rendered: NSAttributedString {
        SelectableMarkdownParagraphRenderer.render(text, fontSize: proseSize,
            lineSpacing: proseSize >= 15 ? FeedType.proseLeading : SelectableMarkdownParagraphRenderer.lineSpacing)
    }

    func sizeThatFits(
        _ proposal: ProposedViewSize,
        nsView: SelectableMarkdownParagraphTextField,
        context: Context
    ) -> CGSize? {
        SelectableMarkdownParagraphRenderer.size(
            of: nsView.attributedStringValue,
            proposedWidth: proposal.width
        )
    }
}

/// The size of the model's text in its paragraphs: 13 unless a feed says otherwise.
struct MarkdownProseSizeKey: EnvironmentKey {
    static let defaultValue: CGFloat = 13
}

extension EnvironmentValues {
    var markdownProseSize: CGFloat {
        get { self[MarkdownProseSizeKey.self] }
        set { self[MarkdownProseSizeKey.self] = newValue }
    }
}

/// Which links in text a model wrote stay links, and what a click on one
/// does. Only `http` and `https` addresses with a host remain links; `file:`,
/// `shortcuts:`, app schemes and everything else become plain text followed
/// by the address, because one click on them can start a program. A link
/// that shows its own address opens as it always did; a link whose text is
/// something else asks first, showing where it leads.
enum MarkdownLinkPolicy {
    static func allows(_ url: URL) -> Bool {
        guard let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https",
              let host = url.host(percentEncoded: false), !host.isEmpty else { return false }
        return true
    }

    /// Hands an address the user chose to the system. Tests replace it so
    /// that no test ever opens a browser.
    @MainActor static var open: @MainActor (URL) -> Void = { url in _ = NSWorkspace.shared.open(url) }

    static let maximumShownAddressLength = 300

    /// The text with every link that is not allowed turned into plain text
    /// that still shows its address: `text (address)`.
    static func sanitized(_ text: AttributedString) -> AttributedString {
        guard text.runs.contains(where: { $0.link.map { !allows($0) } ?? false }) else { return text }
        var result = AttributedString()
        var open: (address: URL, shown: String, attributes: AttributeContainer)?
        func close(_ group: (address: URL, shown: String, attributes: AttributeContainer)?) {
            guard let group, let note = addressNote(group.address, shown: group.shown) else { return }
            result.append(AttributedString(" (\(note))", attributes: group.attributes))
        }
        for run in text.runs {
            var piece = AttributedString(text[run.range])
            if let link = run.link, !allows(link) {
                if let group = open, group.address != link { close(group); open = nil }
                piece.link = nil
                var attributes = run.attributes
                attributes.link = nil
                open = (link, (open?.shown ?? "") + String(text[run.range].characters), attributes)
            } else {
                close(open)
                open = nil
            }
            result.append(piece)
        }
        close(open)
        return result
    }

    /// The address to show after a removed link's text; nil when the text
    /// already is that address (`<ftp://host/file>`, an e-mail autolink).
    private static func addressNote(_ address: URL, shown: String) -> String? {
        let value = address.absoluteString
        let text = shown.trimmingCharacters(in: .whitespacesAndNewlines)
        if text == value { return nil }
        if let scheme = address.scheme, value == scheme + ":" + text || value == scheme + "://" + text { return nil }
        let visible = ApprovalTextSanitizer.escaped(value)
        return visible.count > maximumShownAddressLength
            ? String(visible.prefix(maximumShownAddressLength)) + "…" : visible
    }

    /// True when a link's text is its own address, so the user already sees
    /// where a click goes: the same once the scheme, a leading `www.` and one
    /// trailing slash are set aside. The host is compared as it is stored;
    /// a host with non-ASCII letters is stored encoded (`xn--…`) and never
    /// equals its text, so a look-alike name asks. The path may be shown in
    /// its readable form (`/wiki/Привет` for `/wiki/%D0%9F…`). An address
    /// with a user name before the host always asks.
    static func showsItsOwnAddress(_ shown: String, _ url: URL) -> Bool {
        guard allows(url), url.user(percentEncoded: true) == nil else { return false }
        let visible = shown.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !visible.unicodeScalars.contains(where: hidesOrReorders),
              let text = comparable(visible), let target = comparable(url.absoluteString),
              text.host == target.host else { return false }
        return text.rest == target.rest || text.rest == target.rest.removingPercentEncoding
    }

    /// Characters that take no space or change the order text is drawn in.
    static func hidesOrReorders(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.properties.generalCategory {
        case .control, .format, .lineSeparator, .paragraphSeparator, .privateUse, .surrogate, .unassigned:
            return true
        default:
            return scalar.properties.isDefaultIgnorableCodePoint
        }
    }

    private static func comparable(_ address: String) -> (host: String, rest: String)? {
        var value = Substring(address)
        for scheme in ["https://", "http://"] where value.lowercased().hasPrefix(scheme) {
            value = value.dropFirst(scheme.count)
            break
        }
        let end = value.firstIndex(where: { "/?#".contains($0) }) ?? value.endIndex
        var host = value[..<end].lowercased()
        if host.hasPrefix("www.") { host.removeFirst(4) }
        guard !host.isEmpty, host.allSatisfy(\.isASCII) else { return nil }
        var rest = String(value[end...])
        if rest.hasSuffix("/") { rest.removeLast() }
        return (host, rest)
    }

    /// Characters a web address can contain (RFC 3986). Text made of them,
    /// right next to a link, reads as more of the same address.
    static func isAddressCharacter(_ unit: unichar) -> Bool {
        guard unit < 0x80, let scalar = Unicode.Scalar(UInt32(unit)) else { return false }
        return addressCharacters.contains(Character(scalar))
    }

    private static let addressCharacters = Set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~:/?#[]@!$&'()*+,;=%")
    /// Address characters that ordinary writing puts around an address: an
    /// opening bracket or quote before it, closing and sentence punctuation
    /// after it. They are passed over when looking at what is next to a link.
    private static let openingPunctuation = Set("([{'".utf16)
    private static let closingPunctuation = Set(".,;:!?')]}".utf16)

    /// True when nothing next to a link's text could be read as part of its
    /// address. Two links side by side, or a link right after text such as
    /// `https://good.example/`, are displayed as one address; the reader
    /// takes the whole for where a click goes, and the click opens only the
    /// part under the pointer. `range` is the link's text in `string`;
    /// `isLink` says whether a position belongs to a link.
    static func standsApart(_ range: NSRange, in string: NSString, isLink: (Int) -> Bool) -> Bool {
        let end = NSMaxRange(range)
        guard range.location >= 0, end <= string.length else { return false }
        if range.location > 0, isLink(range.location - 1) { return false }
        if end < string.length, isLink(end) { return false }
        var before = range.location - 1
        while before >= 0, openingPunctuation.contains(string.character(at: before)) { before -= 1 }
        if before >= 0, isAddressCharacter(string.character(at: before)) { return false }
        var after = end
        while after < string.length, closingPunctuation.contains(string.character(at: after)) { after += 1 }
        if after < string.length, isAddressCharacter(string.character(at: after)) { return false }
        return true
    }

    /// For text that reports only the address that was clicked (SwiftUI):
    /// true when every link to `url` in `text` shows that address and stands
    /// apart from what is around it.
    static func opensDirectly(_ url: URL, in text: AttributedString) -> Bool {
        var plain = "", length = 0
        var links: [(range: NSRange, url: URL)] = []
        for run in text.runs {
            let piece = String(text[run.range].characters)
            let count = piece.utf16.count
            if let link = run.link {
                if let last = links.last, last.url == link, NSMaxRange(last.range) == length {
                    links[links.count - 1].range.length += count
                } else {
                    links.append((NSRange(location: length, length: count), link))
                }
            }
            plain += piece
            length += count
        }
        let string = plain as NSString
        let mine = links.filter { $0.url == url }
        guard !mine.isEmpty else { return false }
        return mine.allSatisfy { link in
            showsItsOwnAddress(string.substring(with: link.range), url)
                && standsApart(link.range, in: string) { position in
                    links.contains { NSLocationInRange(position, $0.range) }
                }
        }
    }

    /// The text each link to `url` shows in `text`; adjacent runs of one link
    /// (`[**a** b](…)`) are one text.
    static func texts(shownFor url: URL, in text: AttributedString) -> [String] {
        var found: [String] = []
        var current: String?
        for run in text.runs {
            if run.link == url {
                current = (current ?? "") + String(text[run.range].characters)
            } else if let value = current {
                found.append(value)
                current = nil
            }
        }
        if let current { found.append(current) }
        return found
    }
}

/// What a click on a link in answer text does, for native text and for
/// SwiftUI text alike. An address that is not allowed does nothing. Without
/// `ask`, a link that needs the confirmation does nothing either.
@MainActor
enum MarkdownLinkClick {
    typealias Ask = @MainActor @Sendable (URL) -> Void

    /// Native text: `index` is the clicked character in `text`.
    static func handle(_ link: Any, at index: Int, in text: NSAttributedString?, ask: Ask?) {
        guard let url = link as? URL, MarkdownLinkPolicy.allows(url) else { return }
        var direct = false
        if let text, index >= 0, index < text.length {
            var range = NSRange(location: 0, length: 0)
            let stored = text.attribute(.link, at: index, longestEffectiveRange: &range,
                                        in: NSRange(location: 0, length: text.length))
            if (stored as? URL) == url {
                let string = text.string as NSString
                // Its text is its address, and nothing next to it reads as
                // more of that address or is another link.
                direct = MarkdownLinkPolicy.showsItsOwnAddress(string.substring(with: range), url)
                    && MarkdownLinkPolicy.standsApart(range, in: string) { position in
                        text.attribute(.link, at: position, effectiveRange: nil) != nil
                    }
            }
        }
        route(url, direct: direct, ask: ask)
    }

    /// SwiftUI text reports only the address: it opens directly when every
    /// link to it in `text` shows that address and stands apart.
    static func handle(_ url: URL, in text: AttributedString, ask: Ask?) {
        guard MarkdownLinkPolicy.allows(url) else { return }
        route(url, direct: MarkdownLinkPolicy.opensDirectly(url, in: text), ask: ask)
    }

    private static func route(_ url: URL, direct: Bool, ask: Ask?) {
        if direct { MarkdownLinkPolicy.open(url) } else { ask?(url) }
    }
}

/// A text view for model-authored text. AppKit's handling of a click on a
/// link ends in the system's opener when no delegate takes the click; this
/// view asks its delegate and otherwise does nothing.
@MainActor
final class GuardedLinkTextView: NSTextView {
    override func clicked(onLink link: Any, at charIndex: Int) {
        _ = delegate?.textView?(self, clickedOnLink: link, at: charIndex)
    }
}

/// One guarded field editor per window, used by the answer paragraphs in it.
@MainActor
enum GuardedLinkFieldEditors {
    private static let editors = NSMapTable<NSWindow, GuardedLinkTextView>.weakToStrongObjects()

    static func editor(for window: NSWindow) -> GuardedLinkTextView {
        if let editor = editors.object(forKey: window) { return editor }
        let editor = GuardedLinkTextView(frame: .zero)
        editor.isFieldEditor = true
        editors.setObject(editor, forKey: window)
        return editor
    }
}

/// Set by `confirmsLinkOpening()`. Nil outside it: a native paragraph mounted
/// without the confirmation opens only links that show their own address.
private struct ConfirmedLinkOpenKey: EnvironmentKey {
    static let defaultValue: MarkdownLinkClick.Ask? = nil
}

extension EnvironmentValues {
    var confirmedLinkOpen: MarkdownLinkClick.Ask? {
        get { self[ConfirmedLinkOpenKey.self] }
        set { self[ConfirmedLinkOpenKey.self] = newValue }
    }
}

struct PendingLinkOpen: Identifiable, Equatable, Sendable {
    let id = UUID()
    let url: URL
}

/// The link waiting for the user's answer.
@MainActor
final class LinkOpenConfirmationModel: ObservableObject {
    @Published var pending: PendingLinkOpen?

    nonisolated init() {}

    func ask(_ url: URL) {
        if MarkdownLinkPolicy.allows(url) { pending = PendingLinkOpen(url: url) }
    }

    func confirm() {
        guard let link = pending else { return }
        pending = nil
        MarkdownLinkPolicy.open(link.url)
    }

    func cancel() { pending = nil }
}

/// A click on a link whose text is not its own address shows where it leads
/// and opens it only after the user agrees. Covers the native paragraphs
/// (through `confirmedLinkOpen`) and SwiftUI text below it; SwiftUI text that
/// did not say what it shows (`opensLinks(in:)`) always asks.
struct LinkOpenConfirmation: ViewModifier {
    @StateObject private var model = LinkOpenConfirmationModel()

    func body(content: Content) -> some View {
        let requests = model
        return content
            .environment(\.confirmedLinkOpen, { url in requests.ask(url) })
            // SwiftUI text never reaches the system's opener from here: an
            // address that is not allowed is dropped, an allowed one asks.
            .environment(\.openURL, OpenURLAction { url in
                requests.ask(url)
                return .handled
            })
            .sheet(item: $model.pending) { link in
                LinkOpenConfirmationSheet(url: link.url,
                    onOpen: { requests.confirm() },
                    onCancel: { requests.cancel() })
            }
    }
}

/// For SwiftUI `Text` built from `text`: a link that shows its own address
/// opens directly, any other goes to the confirmation above.
private struct TextLinkOpening: ViewModifier {
    let text: AttributedString
    @Environment(\.confirmedLinkOpen) private var ask

    func body(content: Content) -> some View {
        let text = text, ask = ask
        return content.environment(\.openURL, OpenURLAction { url in
            MarkdownLinkClick.handle(url, in: text, ask: ask)
            return .handled
        })
    }
}

extension View {
    func confirmsLinkOpening() -> some View { modifier(LinkOpenConfirmation()) }
    func opensLinks(in text: AttributedString) -> some View { modifier(TextLinkOpening(text: text)) }
}

struct LinkOpenConfirmationSheet: View {
    let url: URL
    let onOpen: () -> Void
    let onCancel: () -> Void

    /// The whole address, with characters that could hide or reorder part of
    /// it shown as escapes.
    static func displayedAddress(_ url: URL) -> String {
        ApprovalTextSanitizer.escaped(url.absoluteString)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            VStack(spacing: 8) {
                Image(systemName: "link")
                    .font(.system(size: 26, weight: .semibold))
                    .foregroundStyle(LLMiniUI.warning)
                Text("Open this link?")
                    .font(LLMiniType.section)
                Text("Check the full address before you open it.")
                    .font(LLMiniType.body)
                    .foregroundStyle(LLMiniUI.textSecondary)
                    .multilineTextAlignment(.center)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity)

            // Native text: SwiftUI breaks a long address with hyphens that
            // are not part of it.
            TranscriptDetailText(text: Self.displayedAddress(url), monospaced: true,
                maximumHeight: 170, minimumHeight: 44)
                .llminiSurface(cornerRadius: LLMiniUI.Radius.md)
                .accessibilityIdentifier("link.address")

            HStack {
                Button("Cancel", role: .cancel, action: onCancel)
                    .keyboardShortcut(.cancelAction)
                    .accessibilityIdentifier("link.cancel")
                Spacer()
                Button("Copy Address") {
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(url.absoluteString, forType: .string)
                }
                .accessibilityIdentifier("link.copy")
                Button("Open Link", action: onOpen)
                    .keyboardShortcut(.defaultAction)
                    .buttonStyle(.borderedProminent)
                    .tint(LLMiniUI.accent)
                    .accessibilityIdentifier("link.open")
            }
        }
        .padding(22)
        .llminiSheetSize(width: 520)
    }
}

@MainActor
enum SelectableMarkdownParagraphRenderer {
    static let fontSize: CGFloat = 13
    /// Unspecified/NaN proposals use a finite ideal width; maximum probes clamp separately.
    static let fallbackWidth: CGFloat = 640
    static let maximumMeasurementWidth: CGFloat = 16_384

    static let lineSpacing: CGFloat = 3

    static func render(_ source: AttributedString,
                       fontSize: CGFloat = SelectableMarkdownParagraphRenderer.fontSize,
                       lineSpacing: CGFloat = SelectableMarkdownParagraphRenderer.lineSpacing) -> NSAttributedString {
        let text = MarkdownLinkPolicy.sanitized(source)
        let result = NSMutableAttributedString(string: "")
        let paragraph = NSMutableParagraphStyle()
        paragraph.lineBreakMode = .byWordWrapping
        paragraph.lineSpacing = lineSpacing
        for run in text.runs {
            let intent = run[AttributeScopes.FoundationAttributes.InlinePresentationIntentAttribute.self] ?? []
            var font = intent.contains(.code)
                ? NSFont.monospacedSystemFont(ofSize: fontSize - 1, weight: .regular)
                : NSFont.systemFont(ofSize: fontSize)
            if intent.contains(.stronglyEmphasized) {
                font = NSFontManager.shared.convert(font, toHaveTrait: .boldFontMask)
            }
            if intent.contains(.emphasized) {
                font = NSFontManager.shared.convert(font, toHaveTrait: .italicFontMask)
            }
            var attributes: [NSAttributedString.Key: Any] = [
                .font: font,
                .foregroundColor: LLMiniUI.Native.ink,
                .paragraphStyle: paragraph,
            ]
            if intent.contains(.strikethrough) {
                attributes[.strikethroughStyle] = NSUnderlineStyle.single.rawValue
            }
            // The real address, so Copy Link, a rich-text copy, a drag and
            // the hover tooltip carry it. Any other address is ordinary text
            // by now; see `MarkdownLinkPolicy`.
            if let link = run[AttributeScopes.FoundationAttributes.LinkAttribute.self],
               MarkdownLinkPolicy.allows(link) {
                attributes[.link] = link
                attributes[.foregroundColor] = NSColor.linkColor
            }
            result.append(NSAttributedString(
                string: String(text[run.range].characters),
                attributes: attributes
            ))
        }
        applyListIndents(to: result, lineSpacing: lineSpacing)
        return NSAttributedString(attributedString: result)
    }

    /// `•<tab>` and `12.<tab>` paragraphs (see `MarkdownListMarkers`) wrap
    /// under their text, not under the marker. Leading tabs nest one level.
    private static func applyListIndents(to result: NSMutableAttributedString, lineSpacing: CGFloat) {
        let value = result.string as NSString
        guard value.contains("\t") else { return }
        value.enumerateSubstrings(in: NSRange(location: 0, length: value.length),
                                  options: .byParagraphs) { substring, _, enclosing, _ in
            guard let substring else { return }
            let level = CGFloat(substring.prefix { $0 == "\t" }.count)
            let body = substring.drop { $0 == "\t" }
            guard let tab = body.firstIndex(of: "\t") else { return }
            let marker = body[..<tab]
            guard marker == "\u{2022}" || (marker.dropLast().allSatisfy(\.isNumber) && marker.last == "."
                && marker.count > 1) else { return }
            let step: CGFloat = marker == "\u{2022}" ? 16 : 22
            let base = level * 20
            let style = NSMutableParagraphStyle()
            style.lineBreakMode = .byWordWrapping
            style.lineSpacing = lineSpacing
            style.paragraphSpacingBefore = 2
            style.tabStops = (0...Int(level)).map {
                NSTextTab(textAlignment: .left, location: CGFloat($0) * 20)
            }.filter { $0.location > 0 } + [NSTextTab(textAlignment: .left, location: base + step)]
            style.defaultTabInterval = 20
            style.headIndent = base + step
            style.firstLineHeadIndent = 0
            result.addAttribute(.paragraphStyle, value: style, range: enclosing)
        }
    }

    static func size(of text: NSAttributedString, proposedWidth: CGFloat?) -> CGSize {
        let width: CGFloat
        if let proposedWidth, !proposedWidth.isNaN {
            // +infinity asks for maximum width, not the ideal fallback. Clamp both
            // infinities before AppKit; inconsistent probes break HStack sizing.
            width = min(max(0, proposedWidth), maximumMeasurementWidth)
        } else {
            width = fallbackWidth
        }
        guard width > 0, text.length > 0 else { return CGSize(width: width, height: 0) }

        // Allow one UTF-16 unit per line with room for fallback glyphs, keeping
        // measurement finite without a fixed height cap that could truncate text.
        let heightCeiling = (CGFloat(text.length) + 1) * fontSize * 4
        // Measured by the cell that draws the paragraph. The string's own
        // measure wraps and spaces lines differently, and the cell leaves out
        // a last line that does not fit whole, so a shorter answer is cut.
        measuringField.attributedStringValue = text
        let fitted = measuringField.cell?.cellSize(
            forBounds: NSRect(x: 0, y: 0, width: max(1, width), height: heightCeiling)
        ).height ?? heightCeiling
        let height = fitted.isFinite
            ? min(heightCeiling, max(0, ceil(fitted)))
            : heightCeiling
        return CGSize(width: width, height: height)
    }

    private static let measuringField = SelectableMarkdownParagraphTextField(frame: .zero)

    static func clampedSelection(_ range: NSRange, text: String) -> NSRange {
        let value = text as NSString
        let location = min(max(0, range.location), value.length)
        let length = min(max(0, range.length), value.length - location)
        if length == 0 {
            // An old UTF-16 caret may now sit inside an emoji or a composed
            // character after the text changes. Land at a whole-character edge.
            let caret = location < value.length
                ? value.rangeOfComposedCharacterSequence(at: location).location
                : location
            return NSRange(location: caret, length: 0)
        }
        return value.rangeOfComposedCharacterSequences(
            for: NSRange(location: location, length: length)
        )
    }
}

@MainActor
final class SelectableMarkdownParagraphTextField: NSTextField, NSTextViewDelegate {
    /// Asks the user before a titled link opens. Nil leaves such links inert.
    var onOpenLink: MarkdownLinkClick.Ask?

    /// The field is its field editor's delegate, so a click on a link comes
    /// here. Returning true always means AppKit never opens it by itself.
    func textView(_ textView: NSTextView, clickedOnLink link: Any, at charIndex: Int) -> Bool {
        MarkdownLinkClick.handle(link, at: charIndex, in: textView.textStorage, ask: onOpenLink)
        return true
    }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        cell = SelectableMarkdownParagraphCell(textCell: "")
        isEditable = false
        isSelectable = true
        isBordered = false
        isBezeled = false
        drawsBackground = false
        focusRingType = .none
        font = .systemFont(ofSize: SelectableMarkdownParagraphRenderer.fontSize)
        textColor = LLMiniUI.Native.ink
        maximumNumberOfLines = 0
        allowsDefaultTighteningForTruncation = false
        allowsEditingTextAttributes = true
        importsGraphics = false
        cell?.wraps = true
        cell?.isScrollable = false
        cell?.usesSingleLineMode = false
        cell?.lineBreakMode = .byWordWrapping
        setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
    }

    required init?(coder: NSCoder) { return nil }

    /// Avoid resetting an active selection during unrelated streaming updates.
    @discardableResult
    func apply(_ text: NSAttributedString) -> Bool {
        guard !attributedStringValue.isEqual(to: text) else { return false }
        let editor = currentEditor()
        let selection = editor?.selectedRange
        attributedStringValue = text
        if let editor, let selection, currentEditor() === editor {
            editor.selectedRange = SelectableMarkdownParagraphRenderer.clampedSelection(
                selection, text: text.string
            )
        }
        return true
    }
}

/// Remove NSTextField's default inset so drawing and measurement use the same area.
@MainActor
private final class SelectableMarkdownParagraphCell: NSTextFieldCell {
    /// The paragraph is selected and clicked through a field editor that
    /// cannot open a link by itself.
    override func fieldEditor(for controlView: NSView) -> NSTextView? {
        controlView.window.map(GuardedLinkFieldEditors.editor(for:))
    }

    override func drawingRect(forBounds rect: NSRect) -> NSRect { rect }
    override func titleRect(forBounds rect: NSRect) -> NSRect { rect }
}

/// A bounded transcript detail owns one native vertical scroll surface. The
/// proposed width drives both TextKit measurement and the visible text wrap.
/// How a read-only transcript text colours its lines. The characters are
/// never changed; styling only dims gutters and marks diff lines.
enum TranscriptDetailStyling: Equatable, Sendable {
    case plain
    /// `   12 | text` pages from read tools: the number column is dimmed.
    case numberedLines
    case terminal
    /// Unified diff: additions and removals are coloured, headers dimmed.
    case diff
}

/// Built away from the view update. The attributed text is immutable and its
/// dynamic colors resolve in the receiving text view's appearance.
final class PreparedTranscriptDetail: @unchecked Sendable {
    let attributedText: NSAttributedString
    let usesMaximumHeight: Bool

    init(text: String, monospaced: Bool, styling: TranscriptDetailStyling) {
        attributedText = NSAttributedString(attributedString:
            TranscriptDetailMetrics.attributedText(text, monospaced: monospaced, styling: styling, singleFileDiff: true))
        usesMaximumHeight = text.utf8.count > 4096
    }
}

struct TranscriptDetailText: NSViewRepresentable {
    let text: String
    @Environment(\.openWorkspaceFile) private var openFile
    var monospaced: Bool = false
    var maximumHeight: CGFloat = 240
    var minimumHeight: CGFloat = 36
    var styling: TranscriptDetailStyling = .plain
    /// For a text that can be a megabyte long (an approval's whole file or
    /// diff): only what is scrolled into view is laid out, as in a text
    /// editor, instead of the whole text when the view appears.
    var laysOutOnDemand = false
    var prepared: PreparedTranscriptDetail? = nil

    func makeNSView(context: Context) -> TranscriptDetailScrollView {
        let scrollView = TranscriptDetailScrollView()
        scrollView.openFile = openFile
        scrollView.laysOutOnDemand = laysOutOnDemand
        scrollView.apply(text: text, monospaced: monospaced, styling: styling, prepared: prepared)
        return scrollView
    }

    func updateNSView(_ scrollView: TranscriptDetailScrollView, context: Context) {
        scrollView.openFile = openFile
        scrollView.laysOutOnDemand = laysOutOnDemand
        scrollView.apply(text: text, monospaced: monospaced, styling: styling, prepared: prepared)
    }

    func sizeThatFits(
        _ proposal: ProposedViewSize,
        nsView: TranscriptDetailScrollView,
        context: Context
    ) -> CGSize? {
        if prepared?.usesMaximumHeight == true {
            return CGSize(width: proposal.width ?? TranscriptDetailMetrics.fallbackWidth, height: maximumHeight)
        }
        return TranscriptDetailMetrics.size(
            text: text,
            monospaced: monospaced,
            proposedWidth: proposal.width,
            minimumHeight: minimumHeight,
            maximumHeight: maximumHeight
        )
    }
}

private enum TranscriptDetailMetrics {
    static let inset: CGFloat = LLMiniUI.Space.lg
    static let fallbackWidth: CGFloat = 640
    static let maximumWidth: CGFloat = 16_384

    static func font(monospaced: Bool) -> NSFont {
        monospaced
            ? .monospacedSystemFont(ofSize: 12, weight: .regular)
            : .systemFont(ofSize: 13)
    }

    static var paragraphStyle: NSParagraphStyle {
        let style = NSMutableParagraphStyle()
        style.lineBreakMode = .byWordWrapping
        style.lineSpacing = 2
        return style
    }

    static func attributes(monospaced: Bool) -> [NSAttributedString.Key: Any] {
        [
            .font: font(monospaced: monospaced),
            .foregroundColor: LLMiniUI.Native.ink,
            .paragraphStyle: paragraphStyle,
        ]
    }

    /// Colour only; font and paragraph attributes stay uniform so the bounded
    /// measurement below and the rendered text lay out identically.
    static func attributedText(
        _ text: String,
        monospaced: Bool,
        styling: TranscriptDetailStyling,
        singleFileDiff: Bool = false
    ) -> NSAttributedString {
        let result = NSMutableAttributedString(string: text, attributes: attributes(monospaced: monospaced))
        guard styling != .plain else { return result }
        let value = text as NSString
        var location = 0
        var reachedDiffHunk = false
        while location < value.length {
            let line = value.lineRange(for: NSRange(location: location, length: 0))
            let content = value.substring(with: line)
            switch styling {
            case .plain:
                break
            case .numberedLines:
                if let bar = content.range(of: " | "),
                   content[..<bar.lowerBound].allSatisfy({ $0 == " " || $0.isNumber }),
                   content[..<bar.lowerBound].contains(where: \.isNumber) {
                    let gutter = (String(content[..<bar.upperBound]) as NSString).length
                    result.addAttribute(.foregroundColor, value: LLMiniUI.Native.inkFaint,
                        range: NSRange(location: line.location, length: gutter))
                } else if content.hasPrefix("[") {
                    result.addAttribute(.foregroundColor, value: LLMiniUI.Native.inkMuted, range: line)
                }
            case .terminal:
                if content.localizedCaseInsensitiveContains("error:") || content.hasPrefix("Error:") {
                    result.addAttribute(.foregroundColor, value: LLMiniUI.Native.diffRemoved, range: line)
                }
                if let regex = try? NSRegularExpression(pattern: #"^((?!/)[^:\n]+\.[A-Za-z0-9_]+):([0-9]+):(?:[0-9]+:)?"#) {
                    for match in regex.matches(in: content, range: NSRange(content.startIndex..., in: content)) {
                        let source = content as NSString
                        let path = source.substring(with: match.range(at: 1))
                        guard !path.split(separator: "/").contains("..") else { continue }
                        var url = URLComponents(); url.scheme = "llmini-source"; url.host = "file"
                        url.queryItems = [.init(name: "path", value: path), .init(name: "line", value: source.substring(with: match.range(at: 2)))]
                        if let link = url.url {
                            let range = NSRange(location: line.location + match.range(at: 1).location,
                                length: NSMaxRange(match.range) - match.range(at: 1).location)
                            result.addAttribute(.link, value: link, range: range)
                        }
                    }
                }
            case .diff:
                let hunk = content.hasPrefix("@@")
                let fileHeader = (!singleFileDiff || !reachedDiffHunk)
                    && (content.hasPrefix("+++") || content.hasPrefix("---"))
                let color: NSColor? = if hunk || fileHeader {
                    LLMiniUI.Native.inkFaint
                } else if content.hasPrefix("+") {
                    LLMiniUI.Native.diffAdded
                } else if content.hasPrefix("-") {
                    LLMiniUI.Native.diffRemoved
                } else { nil }
                if let color { result.addAttribute(.foregroundColor, value: color, range: line) }
                reachedDiffHunk = reachedDiffHunk || hunk
            }
            location = NSMaxRange(line)
        }
        return result
    }

    /// True when `text` has so many line breaks that it cannot fit below
    /// `maximum`; stops counting as soon as that is known.
    static func fillsMaximumHeight(_ text: String, monospaced: Bool, maximum: CGFloat) -> Bool {
        let needed = Int((maximum / font(monospaced: monospaced).pointSize).rounded(.up)) + 1
        var breaks = 0
        for byte in text.utf8 where byte == 0x0A {
            breaks += 1
            if breaks >= needed { return true }
        }
        return false
    }

    static func size(
        text: String,
        monospaced: Bool,
        proposedWidth: CGFloat?,
        minimumHeight: CGFloat,
        maximumHeight: CGFloat
    ) -> CGSize {
        let width: CGFloat
        if let proposedWidth, !proposedWidth.isNaN {
            width = min(max(0, proposedWidth), maximumWidth)
        } else {
            width = fallbackWidth
        }
        let minimum = minimumHeight.isFinite ? max(0, minimumHeight) : 36
        let maximum = maximumHeight.isFinite ? max(minimum, maximumHeight) : max(minimum, 240)
        guard width > 0, !text.isEmpty else {
            return CGSize(width: width, height: minimum)
        }
        // A text with more lines than the surface can show is at its maximum
        // height whatever its wrapping: every line is at least as tall as
        // the font. Counting that far costs nothing; laying out a megabyte
        // to learn the same answer cost tens of milliseconds on every probe.
        if fillsMaximumHeight(text, monospaced: monospaced, maximum: maximum) {
            return CGSize(width: width, height: maximum)
        }
        // Overlay scrollers take no width, so text wraps at the full surface.
        let scrollerWidth: CGFloat = 0
        let storage = NSTextStorage(string: text, attributes: attributes(monospaced: monospaced))
        let layout = NSLayoutManager()
        let container = NSTextContainer(containerSize: NSSize(
            width: max(1, width - scrollerWidth - inset * 2),
            height: max(1, maximum - inset * 2)
        ))
        container.lineFragmentPadding = 0
        layout.addTextContainer(container)
        storage.addLayoutManager(layout)
        layout.ensureLayout(for: container)
        let fitted = layout.glyphRange(for: container)
        guard NSMaxRange(fitted) >= layout.numberOfGlyphs else {
            return CGSize(width: width, height: maximum)
        }
        let lastLine = layout.extraLineFragmentTextContainer === container
            ? layout.extraLineFragmentRect.maxY : 0
        let usedHeight = max(layout.usedRect(for: container).maxY, lastLine)
        let height = min(maximum, max(minimum, ceil(usedHeight + inset * 2)))
        return CGSize(width: width, height: height)
    }
}

@MainActor
final class TranscriptDetailScrollView: NSScrollView, NSTextViewDelegate {
    var openFile = OpenWorkspaceFileAction { _, _ in }
    /// See `TranscriptDetailText.laysOutOnDemand`.
    var laysOutOnDemand = false {
        didSet {
            if laysOutOnDemand != oldValue { editor.layoutManager?.allowsNonContiguousLayout = laysOutOnDemand }
        }
    }

    func textView(_ textView: NSTextView, clickedOnLink link: Any, at charIndex: Int) -> Bool {
        guard let url = link as? URL, url.scheme == "llmini-source",
              let items = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems,
              let path = items.first(where: { $0.name == "path" })?.value else { return true }
        openFile(path, line: items.first(where: { $0.name == "line" })?.value.flatMap(Int.init))
        return true
    }
    // Rendering and bounded measurement must use the same TextKit engine.
    private let editor = NSTextView(usingTextLayoutManager: false)
    private var usesMonospacedFont = false
    private var hasAppliedText = false
    private var pendingScrollOrigin: NSPoint?

    init() {
        super.init(frame: .zero)
        borderType = .noBorder
        drawsBackground = false
        hasHorizontalScroller = false
        hasVerticalScroller = true
        // A permanent legacy track drew a grey bar beside every short result.
        scrollerStyle = .overlay
        autohidesScrollers = true
        automaticallyAdjustsContentInsets = false
        contentInsets = .init(top: 0, left: 0, bottom: 0, right: 0)
        verticalScroller?.controlSize = .small

        editor.delegate = self
        editor.isEditable = false
        editor.isSelectable = true
        editor.isRichText = false
        editor.importsGraphics = false
        editor.allowsUndo = false
        editor.drawsBackground = false
        editor.font = TranscriptDetailMetrics.font(monospaced: false)
        editor.textColor = LLMiniUI.Native.ink
        editor.defaultParagraphStyle = TranscriptDetailMetrics.paragraphStyle
        editor.textContainerInset = NSSize(
            width: TranscriptDetailMetrics.inset,
            height: TranscriptDetailMetrics.inset
        )
        editor.isVerticallyResizable = true
        editor.isHorizontallyResizable = false
        editor.autoresizingMask = [.width]
        editor.maxSize = NSSize(width: TranscriptDetailMetrics.fallbackWidth,
                                height: CGFloat.greatestFiniteMagnitude)
        editor.textContainer?.containerSize = NSSize(
            width: TranscriptDetailMetrics.fallbackWidth - TranscriptDetailMetrics.inset * 2,
            height: CGFloat.greatestFiniteMagnitude
        )
        editor.textContainer?.lineFragmentPadding = 0
        editor.textContainer?.widthTracksTextView = true
        editor.textContainer?.heightTracksTextView = false
        editor.setAccessibilityIdentifier("transcript.detail.text")
        documentView = editor
    }

    required init?(coder: NSCoder) { return nil }

    private var appliedStyling: TranscriptDetailStyling = .plain
    private var appliedPreparation: PreparedTranscriptDetail?

    func apply(text: String, monospaced: Bool, styling: TranscriptDetailStyling = .plain,
               prepared: PreparedTranscriptDetail? = nil) {
        let hasSameText = prepared.map { $0 === appliedPreparation } ?? (appliedPreparation == nil && editor.string == text)
        guard !hasAppliedText || !hasSameText || usesMonospacedFont != monospaced
            || appliedStyling != styling else { return }
        // Text replacement can make AppKit reveal a caret automatically. Keep
        // the reader's viewport instead, including while content is appended.
        if pendingScrollOrigin == nil {
            pendingScrollOrigin = hasAppliedText ? contentView.bounds.origin
                : (styling == .terminal ? NSPoint(x: 0, y: CGFloat.greatestFiniteMagnitude) : .zero)
        }
        let selections = editor.selectedRanges
        editor.textStorage?.setAttributedString(prepared?.attributedText ?? TranscriptDetailMetrics.attributedText(
            text, monospaced: monospaced, styling: styling
        ))
        appliedStyling = styling
        appliedPreparation = prepared
        editor.selectedRanges = selections.map {
            NSValue(range: SelectableMarkdownParagraphRenderer.clampedSelection($0.rangeValue, text: text))
        }
        usesMonospacedFont = monospaced
        hasAppliedText = true
        needsLayout = true
    }

    override func layout() {
        let origin = pendingScrollOrigin ?? contentView.bounds.origin
        super.layout()
        let clipSize = contentView.bounds.size
        guard clipSize.width.isFinite, clipSize.height.isFinite,
              clipSize.width > 0, clipSize.height >= 0 else { return }
        editor.minSize = NSSize(width: 0, height: clipSize.height)
        editor.maxSize = NSSize(width: clipSize.width, height: CGFloat.greatestFiniteMagnitude)
        if editor.frame.width != clipSize.width {
            editor.setFrameSize(NSSize(width: clipSize.width, height: editor.frame.height))
        }
        editor.textContainer?.containerSize = NSSize(
            width: max(1, clipSize.width - TranscriptDetailMetrics.inset * 2),
            height: CGFloat.greatestFiniteMagnitude
        )
        editor.sizeToFit()
        let maximumY = max(0, editor.frame.height - clipSize.height)
        let desiredY = origin.y.isFinite ? origin.y : 0
        contentView.scroll(to: NSPoint(x: 0, y: min(max(0, desiredY), maximumY)))
        reflectScrolledClipView(contentView)
        pendingScrollOrigin = nil
    }
}
