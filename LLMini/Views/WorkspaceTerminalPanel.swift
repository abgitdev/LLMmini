import AppKit
import SwiftUI

struct WorkspaceTerminalPanel: View {
    let rootURL: URL
    let threadKey: String
    var authorizeShell: (() async -> Bool)? = nil
    @State private var shellCreationTask: Task<Void, Never>?
    @Environment(\.colorScheme) private var colorScheme

    private var shells: WorkspaceShellGroup {
        WorkspaceShellSessions.shared.group(for: rootURL)
    }

    var body: some View {
        let group = shells
        VStack(spacing: 0) {
            HStack(spacing: 4) {
                Button { group.selectedShellID = nil } label: {
                    Text("Agent")
                        .padding(.horizontal, 10)
                        .padding(.vertical, 7)
                        .background(group.selectedShellID == nil ? LLMiniUI.surfaceRaised : .clear)
                        .clipShape(RoundedRectangle(cornerRadius: 4))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("workspace.terminal.agent")

                ScrollView(.horizontal) {
                    HStack(spacing: 4) {
                        ForEach(group.tabs, id: \.id) { tab in
                            HStack(spacing: 6) {
                                Button { group.selectedShellID = tab.id } label: {
                                    Text(tab.title).lineLimit(1)
                                }
                                .buttonStyle(.plain)
                                Button { group.closeShell(id: tab.id) } label: {
                                    Image(systemName: "xmark").font(LLMiniType.micro)
                                }
                                .buttonStyle(.plain)
                                .help("Close shell")
                                .accessibilityLabel("Close shell")
                            }
                            .padding(.horizontal, 9)
                            .padding(.vertical, 7)
                            .background(group.selectedShellID == tab.id ? LLMiniUI.surfaceRaised : .clear)
                            .clipShape(RoundedRectangle(cornerRadius: 4))
                        }
                    }
                }
                .scrollIndicators(.hidden)

                Button {
                    shellCreationTask?.cancel()
                    shellCreationTask = Task { @MainActor in
                        if await authorizeShell?() ?? true, !Task.isCancelled { group.addShell() }
                    }
                } label: {
                    Image(systemName: "plus").frame(width: 26, height: 28)
                }
                .buttonStyle(.plain)
                .help("New shell")
                .accessibilityLabel("New shell")
            }
            .font(LLMiniType.caption)
            .foregroundStyle(LLMiniUI.textPrimary)
            .padding(.horizontal, 6)
            .padding(.vertical, 4)
            .background(LLMiniUI.surfaceSidebar)
            Divider()

            if let tab = group.tabs.first(where: { $0.id == group.selectedShellID }) {
                WorkspaceShellTerminalView(tab: tab, colorScheme: colorScheme)
                    .id(tab.id)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if let chatID = UUID(uuidString: threadKey) {
                let feed = AgentTerminalFeed.shared
                AgentTerminalOutputView(chatID: chatID, revision: feed.revision,
                    commands: feed.snapshot(chatID: chatID))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .background(LLMiniUI.surfaceBase)
        .task(id: rootURL.path) {
            if await authorizeShell?() ?? true, !Task.isCancelled { group.openInitialShellIfNeeded() }
        }
        .onDisappear { shellCreationTask?.cancel() }
        .onChange(of: rootURL.path) { _, _ in shellCreationTask?.cancel() }
    }
}

private struct AgentTerminalOutputView: NSViewRepresentable {
    let chatID: UUID
    let revision: UInt64
    let commands: [AgentTerminalFeed.Command]
    @Environment(\.colorScheme) private var colorScheme

    func makeNSView(context: Context) -> AgentTerminalScrollView {
        AgentTerminalScrollView()
    }

    func updateNSView(_ view: AgentTerminalScrollView, context: Context) {
        view.apply(chatID: chatID, revision: revision, commands: commands, colorScheme: colorScheme)
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: AgentTerminalScrollView, context: Context) -> CGSize? {
        CGSize(width: max(0, proposal.width ?? 0), height: max(0, proposal.height ?? 0))
    }
}

@MainActor
private final class AgentTerminalScrollView: NSScrollView {
    private let editor = NSTextView(usingTextLayoutManager: false)
    private var chatID: UUID?
    private var revision: UInt64?
    private var colorScheme: ColorScheme?
    private var renderedCommands: [(id: UUID, text: String)] = []
    private var viewportSize = NSSize.zero
    private var sizingDocument = false

    init() {
        super.init(frame: .zero)
        borderType = .noBorder
        drawsBackground = false
        hasVerticalScroller = true
        autohidesScrollers = true
        scrollerStyle = .overlay
        automaticallyAdjustsContentInsets = false
        editor.isEditable = false
        editor.isSelectable = true
        editor.isRichText = false
        editor.allowsUndo = false
        editor.isContinuousSpellCheckingEnabled = false
        editor.isAutomaticLinkDetectionEnabled = false
        editor.drawsBackground = true
        editor.textContainerInset = NSSize(width: 10, height: 10)
        editor.isVerticallyResizable = true
        editor.isHorizontallyResizable = false
        editor.autoresizingMask = [.width]
        editor.minSize = .zero
        editor.maxSize = NSSize(width: CGFloat.greatestFiniteMagnitude, height: CGFloat.greatestFiniteMagnitude)
        editor.textContainer?.widthTracksTextView = true
        editor.textContainer?.lineFragmentPadding = 0
        editor.setAccessibilityLabel(String(localized: "Agent terminal output"))
        documentView = editor
    }

    required init?(coder: NSCoder) { return nil }

    override func tile() {
        let followsBottom = editor.bounds.height <= contentView.bounds.maxY + 4
        super.tile()
        guard !sizingDocument, viewportSize != contentSize else { return }
        sizingDocument = true
        viewportSize = contentSize
        sizeDocument()
        if followsBottom { scrollToBottom() }
        sizingDocument = false
    }

    private func sizeDocument() {
        editor.frame.size.width = max(0, contentSize.width)
        guard let container = editor.textContainer, let layout = editor.layoutManager else { return }
        layout.ensureLayout(for: container)
        let height = layout.usedRect(for: container).height + 20
        editor.setFrameSize(NSSize(width: max(0, contentSize.width), height: max(contentSize.height, height)))
    }

    private func scrollToBottom() {
        contentView.scroll(to: NSPoint(x: 0, y: max(0, editor.frame.height - contentSize.height)))
        reflectScrolledClipView(contentView)
    }

    func apply(chatID: UUID, revision: UInt64, commands: [AgentTerminalFeed.Command], colorScheme: ColorScheme) {
        let changedChat = self.chatID != chatID
        let changedTheme = self.colorScheme != colorScheme
        guard changedChat || changedTheme || self.revision != revision else { return }
        let followsBottom = changedChat || editor.bounds.height <= contentView.bounds.maxY + 4
        var origin = contentView.bounds.origin
        let selection = editor.selectedRanges
        var removedUTF16 = 0
        let next = commands.map { command in
            var text = command.prompt + (command.prompt.hasSuffix("\n") ? "" : "\n") + command.output
            if let status = command.status {
                if !text.hasSuffix("\n") { text += "\n" }
                text += status + "\n\n"
            }
            if !text.hasSuffix("\n") { text += "\n" }
            return (id: command.id, text: text)
        }
        let font = NSFont.monospacedSystemFont(
            ofSize: NSFont.preferredFont(forTextStyle: .body).pointSize, weight: .regular)
        let attributes: [NSAttributedString.Key: Any] = [
            .font: font, .foregroundColor: LLMiniUI.Native.ink,
        ]
        editor.backgroundColor = NSColor(LLMiniUI.surfaceBase)
        editor.insertionPointColor = LLMiniUI.Native.ink
        editor.frame.size.width = contentSize.width

        // Append the changing tail; whole-command eviction removes the prefix.
        // TextKit retains the user's selection and reading position in the rest.
        let storage = editor.textStorage!
        storage.beginEditing()
        if changedChat {
            storage.setAttributedString(NSAttributedString(string: next.map(\.text).joined(), attributes: attributes))
        } else {
            if let first = next.first, let index = renderedCommands.firstIndex(where: { $0.id == first.id }), index > 0 {
                let removed = renderedCommands.prefix(index).map(\.text).joined()
                let removedRange = NSRange(location: 0, length: (removed as NSString).length)
                editor.layoutManager?.ensureLayout(for: editor.textContainer!)
                let glyphs = editor.layoutManager!.glyphRange(forCharacterRange: removedRange, actualCharacterRange: nil)
                let removedHeight = editor.layoutManager!.boundingRect(forGlyphRange: glyphs, in: editor.textContainer!).height
                storage.deleteCharacters(in: removedRange)
                removedUTF16 = removedRange.length
                renderedCommands.removeFirst(index)
                origin.y = max(0, origin.y - removedHeight)
            }
            var stableCount = 0
            while stableCount < min(renderedCommands.count, next.count),
                  renderedCommands[stableCount].id == next[stableCount].id,
                  renderedCommands[stableCount].text == next[stableCount].text {
                stableCount += 1
            }
            let stableLength = renderedCommands.prefix(stableCount).reduce(0) { $0 + ($1.text as NSString).length }
            storage.replaceCharacters(in: NSRange(location: stableLength, length: storage.length - stableLength),
                with: NSAttributedString(string: next.dropFirst(stableCount).map(\.text).joined(), attributes: attributes))
            if changedTheme { storage.setAttributes(attributes, range: NSRange(location: 0, length: storage.length)) }
        }
        var offset = 0
        for (index, command) in commands.enumerated() {
            let text = next[index].text as NSString
            if let status = command.status {
                let statusRange = text.range(of: status, options: .backwards)
                if statusRange.location != NSNotFound {
                    storage.addAttribute(.foregroundColor, value: LLMiniUI.Native.inkMuted,
                        range: NSRange(location: offset + statusRange.location, length: statusRange.length))
                }
            }
            offset += text.length
        }
        storage.endEditing()
        renderedCommands = next
        self.chatID = chatID
        self.revision = revision
        self.colorScheme = colorScheme
        if !changedChat {
            editor.selectedRanges = selection.map { value in
                let range = value.rangeValue
                let location = min(max(0, range.location - removedUTF16), storage.length)
                let end = min(max(0, NSMaxRange(range) - removedUTF16), storage.length)
                return NSValue(range: NSRange(location: location, length: max(0, end - location)))
            }
        }
        sizeDocument()
        if followsBottom {
            scrollToBottom()
        } else {
            contentView.scroll(to: NSPoint(x: origin.x, y: min(origin.y, max(0, editor.frame.height - contentSize.height))))
        }
        reflectScrolledClipView(contentView)
    }
}
