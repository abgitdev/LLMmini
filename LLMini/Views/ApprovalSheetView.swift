import AppKit
import SwiftUI

/// The colours of the permission window that the shared palette has no name for.
enum ApprovalPalette {
    private static func adaptive(_ light: UInt32, _ dark: UInt32, alpha: (CGFloat, CGFloat) = (1, 1)) -> Color {
        func color(_ hex: UInt32, _ alpha: CGFloat) -> NSColor {
            NSColor(srgbRed: CGFloat((hex >> 16) & 0xFF) / 255, green: CGFloat((hex >> 8) & 0xFF) / 255,
                    blue: CGFloat(hex & 0xFF) / 255, alpha: alpha)
        }
        return Color(nsColor: NSColor(name: nil) { appearance in
            appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua ? color(dark, alpha.1) : color(light, alpha.0)
        })
    }
    /// The band that carries code, a diff or arguments: one step below the sheet.
    static let band = adaptive(0xF6F5F2, 0x1F1F1E)
    static let sheet = adaptive(0xFFFFFF, 0x262625)
    static let quietButton = adaptive(0xE9E9E7, 0x3A3A38)
    static let quietButtonPressed = adaptive(0xE1E1DE, 0x444442)
    static let addedRow = adaptive(0x1A6F37, 0x7BD396, alpha: (0.08, 0.10))
    static let removedRow = adaptive(0xB03A2E, 0xE78A82, alpha: (0.07, 0.10))
    static let addedMark = adaptive(0x1A6F37, 0x7BD396)
    static let removedMark = adaptive(0xB03A2E, 0xE78A82)
}

enum ApprovalMetrics {
    static let sheetWidth: CGFloat = 520
    static let inset: CGFloat = 24
    /// The sentence's text starts here, after the eye.
    static let textLead: CGFloat = 29
    /// The whole file or diff, opened: it scrolls inside this height.
    static let openHeight: CGFloat = 320
    static let openHeightWhileTyping: CGFloat = 150
}

/// The one main button (Return) and the quiet buttons beside it.
struct ApprovalButtonStyle: ButtonStyle {
    var main = false
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 13, weight: .medium))
            .lineLimit(1)
            .fixedSize()
            .foregroundStyle(main ? LLMiniUI.onAccent : LLMiniUI.textPrimary)
            .padding(.horizontal, 13)
            .frame(height: 28)
            .background(main ? LLMiniUI.accent : configuration.isPressed ? ApprovalPalette.quietButtonPressed : ApprovalPalette.quietButton,
                        in: RoundedRectangle(cornerRadius: 7, style: .continuous))
            .opacity(isEnabled ? (configuration.isPressed && main ? 0.85 : 1) : 0.45)
            .contentShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
    }
}

/// The answers that live under "…".
struct ApprovalMenuItem: Identifiable, Equatable {
    enum Action: Equatable { case allowInChat, deny, instruct, pause }
    let action: Action
    var id: Action { action }

    var title: String {
        switch action {
        case .allowInChat: String(localized: "Allow in this chat")
        case .deny: String(localized: "Don’t allow")
        case .instruct: String(localized: "Tell the model what to do instead…")
        case .pause: String(localized: "Pause the task")
        }
    }

    var explanation: String? {
        switch action {
        case .allowInChat: String(localized: "Until this chat ends; other chats still ask.")
        case .pause: String(localized: "Nothing runs. It asks again after Resume.")
        case .deny, .instruct: nil
        }
    }

    var accessibilityIdentifier: String {
        switch action {
        case .allowInChat: "approval.mcp.chat"
        case .deny: "approval.deny"
        case .instruct: "approval.declineWithInstruction"
        case .pause: "approval.pauseTask"
        }
    }

    /// What a request offers, in the order the menu lists it.
    static func items(chatGrant: Bool, instruct: Bool, pause: Bool) -> [ApprovalMenuItem] {
        (chatGrant ? [.init(action: .allowInChat)] : []) + [.init(action: .deny)]
            + (instruct ? [.init(action: .instruct)] : []) + (pause ? [.init(action: .pause)] : [])
    }
}

/// The content of the "…" menu: plain rows, the explanation in a half-line.
struct ApprovalMenuList: View {
    let items: [ApprovalMenuItem]
    let choose: (ApprovalMenuItem.Action) -> Void
    @State private var hovered: ApprovalMenuItem.Action?

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(items.enumerated()), id: \.element.id) { index, item in
                if index > 0, item.action == .deny || item.action == .pause {
                    Rectangle().fill(LLMiniUI.divider).frame(height: 1).padding(.horizontal, 8).padding(.vertical, 4)
                }
                Button { choose(item.action) } label: {
                    VStack(alignment: .leading, spacing: 1) {
                        Text(item.title).font(.system(size: 13))
                        if let explanation = item.explanation {
                            Text(explanation).font(.system(size: 11.5)).opacity(hovered == item.action ? 0.85 : 1)
                                .foregroundStyle(hovered == item.action ? LLMiniUI.onAccent : LLMiniUI.textMuted)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    .foregroundStyle(hovered == item.action ? LLMiniUI.onAccent : LLMiniUI.textPrimary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 10).padding(.vertical, 5)
                    .background(hovered == item.action ? LLMiniUI.accent : Color.clear,
                                in: RoundedRectangle(cornerRadius: 5, style: .continuous))
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .onHover { hovered = $0 ? item.action : (hovered == item.action ? nil : hovered) }
                .accessibilityIdentifier(item.accessibilityIdentifier)
            }
        }
        .padding(5)
        .frame(width: 290)
    }
}

/// The small eye that looks at the user while the run waits for an answer.
struct ApprovalEye: View {
    var side: CGFloat = 18
    var body: some View {
        EyeMark(behaviour: .waitingForYou, side: side)
            .accessibilityHidden(true)
    }
}

/// Code with its line numbers, folded to its first lines.
struct ApprovalCodeRows: View {
    let code: ApprovalCode

    var body: some View {
        Grid(alignment: .topLeading, horizontalSpacing: 12, verticalSpacing: 0) {
            ForEach(Array(code.head.enumerated()), id: \.offset) { index, line in
                GridRow {
                    Text(verbatim: "\(index + 1)").foregroundStyle(LLMiniUI.inkFaint)
                        .frame(minWidth: 22, alignment: .trailing)
                    Text(verbatim: line.isEmpty ? " " : line).foregroundStyle(LLMiniUI.textPrimary)
                        .lineLimit(4).fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
        .font(.system(size: 11.5, design: .monospaced))
        .lineSpacing(3.5)
        .textSelection(.enabled)
    }
}

/// A diff as rows: line number, a + or − mark, the text, the row tinted.
struct ApprovalDiffRows: View {
    let diff: ApprovalDiff

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(diff.rows.enumerated()), id: \.offset) { _, row in
                if row.mark == .gap {
                    Text(verbatim: row.text).font(.system(size: 11.5)).foregroundStyle(LLMiniUI.inkFaint)
                        .padding(.vertical, 2)
                } else {
                    HStack(alignment: .top, spacing: 0) {
                        Text(verbatim: row.number.map(String.init) ?? "").frame(width: 28, alignment: .trailing)
                            .padding(.trailing, 6)
                            .foregroundStyle(markColor(row.mark) ?? LLMiniUI.inkFaint)
                        Text(verbatim: row.mark == .added ? "+" : row.mark == .removed ? "−" : "")
                            .frame(width: 14, alignment: .center)
                            .foregroundStyle(markColor(row.mark) ?? LLMiniUI.inkFaint)
                        Text(verbatim: row.text.isEmpty ? " " : row.text).foregroundStyle(LLMiniUI.textPrimary)
                            .lineLimit(4).fixedSize(horizontal: false, vertical: true)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .padding(.vertical, 1.5)
                    .background(rowColor(row.mark))
                }
            }
        }
        .font(.system(size: 11.5, design: .monospaced))
        .textSelection(.enabled)
    }

    private func markColor(_ mark: ApprovalDiff.Row.Mark) -> Color? {
        switch mark { case .added: ApprovalPalette.addedMark; case .removed: ApprovalPalette.removedMark; default: nil }
    }
    private func rowColor(_ mark: ApprovalDiff.Row.Mark) -> Color {
        switch mark { case .added: ApprovalPalette.addedRow; case .removed: ApprovalPalette.removedRow; default: .clear }
    }
}

/// "name  value" lines: the name quiet and monospaced, the value as text.
struct ApprovalArgumentRows: View {
    let arguments: [ApprovalArgument]

    var body: some View {
        if arguments.count > 6 || arguments.contains(where: { $0.name.utf8.count + $0.value.utf8.count > 260 }) {
            ScrollView {
                rows
            }
            .frame(maxHeight: 220)
        } else {
            rows
        }
    }

    private var rows: some View {
        let shown = arguments.prefix(ApprovalPresentation.maximumArgumentRows)
        return Grid(alignment: .topLeading, horizontalSpacing: 14, verticalSpacing: 4) {
            ForEach(Array(shown.enumerated()), id: \.offset) { _, argument in
                GridRow {
                    Text(verbatim: argument.name).font(.system(size: 12, design: .monospaced))
                        .foregroundStyle(LLMiniUI.textMuted).padding(.top, 1)
                        .frame(maxWidth: 150, alignment: .leading)
                        .fixedSize(horizontal: false, vertical: true)
                    Text(verbatim: argument.value).font(.system(size: 13)).foregroundStyle(LLMiniUI.textPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            if arguments.count > shown.count {
                GridRow {
                    Text(verbatim: "").gridCellUnsizedAxes(.horizontal)
                    Text("and \(arguments.count - shown.count) more").font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                }
            }
        }
        .textSelection(.enabled)
    }
}

/// What a request is about, shown as what it is. Code and diffs are folded
/// to their first lines; "Show all" opens the whole text in a view that
/// scrolls inside a fixed height, so the window never grows past the screen.
struct ApprovalContentView: View {
    let presentation: ApprovalPresentation
    @Binding var showsAll: Bool
    var isTyping = false

    var body: some View {
        if let review = presentation.fullReview, showsAll {
            note
            band {
                VStack(alignment: .leading, spacing: 8) {
                    TranscriptDetailText(text: review.text, monospaced: true,
                        maximumHeight: isTyping ? ApprovalMetrics.openHeightWhileTyping : ApprovalMetrics.openHeight,
                        minimumHeight: 44, styling: review.isDiff ? .diff : .plain, laysOutOnDemand: true,
                        prepared: review.styling)
                        .accessibilityIdentifier("approval.fullDetail")
                    Text("Scroll to review the full details before you allow this action.")
                        .font(.system(size: 12))
                        .foregroundStyle(LLMiniUI.textMuted)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("approval.fullDetail.note")
                    Button { showsAll = false } label: {
                        Text("Show less").font(.system(size: 12, weight: .medium)).foregroundStyle(LLMiniUI.textPrimary)
                    }
                    .buttonStyle(.plain)
                    .frame(maxWidth: .infinity)
                    .accessibilityIdentifier("approval.showFewer")
                }
            }
        } else {
            preview
            if presentation.fullReview != nil {
                Button { showsAll = true } label: {
                    Text("Show all").font(.system(size: 12, weight: .medium)).foregroundStyle(LLMiniUI.textPrimary)
                }
                .buttonStyle(.plain)
                .frame(maxWidth: .infinity)
                .padding(.top, 8)
                .accessibilityIdentifier("approval.showAll")
            }
        }
    }

    @ViewBuilder private var preview: some View {
        switch presentation.content {
        case .commandLine(let line) where presentation.kind != .command:
            Text(verbatim: line)
                .font(.system(size: 12, design: .monospaced)).foregroundStyle(LLMiniUI.textSecondary)
                .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.leading, ApprovalMetrics.textLead).padding(.horizontal, ApprovalMetrics.inset).padding(.top, 10)
                .accessibilityIdentifier("approval.commandLine")
            note
            if !presentation.arguments.isEmpty { band { ApprovalArgumentRows(arguments: presentation.arguments) } }
        case .none:
            note
            if !presentation.arguments.isEmpty { band { ApprovalArgumentRows(arguments: presentation.arguments) } }
        default:
            note
            band {
                VStack(alignment: .leading, spacing: 10) {
                    if !presentation.arguments.isEmpty { ApprovalArgumentRows(arguments: presentation.arguments) }
                    content
                }
            }
            if let omission = presentation.omissionNote {
                Text(verbatim: omission).font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, ApprovalMetrics.inset).padding(.top, 8)
                    .accessibilityIdentifier("approval.omission")
            }
        }
    }

    @ViewBuilder private var note: some View {
        if let note = presentation.note {
            Text(verbatim: note).font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                .lineSpacing(1.5).fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.leading, ApprovalMetrics.textLead).padding(.horizontal, ApprovalMetrics.inset).padding(.top, 8)
                .accessibilityIdentifier("approval.note")
        }
    }

    @ViewBuilder private var content: some View {
        switch presentation.content {
        case .commandLine(let line):
            Text(verbatim: line).font(.system(size: 12.5, design: .monospaced)).foregroundStyle(LLMiniUI.textPrimary)
                .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .accessibilityIdentifier("approval.commandLine")
        case .code(let code):
            folded(ApprovalCodeRows(code: code), fades: code.lineCount > code.head.count)
        case .diff(let diff):
            folded(ApprovalDiffRows(diff: diff), fades: diff.rowCount > diff.rows.count)
        case .text(let text):
            Text(verbatim: text).font(.system(size: 13.5)).foregroundStyle(LLMiniUI.textPrimary)
                .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
        case .list(let items):
            VStack(alignment: .leading, spacing: 3) {
                ForEach(Array(items.enumerated()), id: \.offset) { _, item in
                    Text(verbatim: "• " + item).font(.system(size: 13)).foregroundStyle(LLMiniUI.textPrimary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        case .none:
            EmptyView()
        }
    }

    private func folded(_ rows: some View, fades: Bool) -> some View {
        rows
            .frame(maxWidth: .infinity, alignment: .leading)
            .overlay(alignment: .bottom) {
                if fades {
                    LinearGradient(colors: [ApprovalPalette.band.opacity(0), ApprovalPalette.band],
                                   startPoint: .top, endPoint: .bottom)
                        .frame(height: 64).allowsHitTesting(false)
                }
            }
    }

    private func band(@ViewBuilder _ inner: () -> some View) -> some View {
        inner()
            .padding(.horizontal, ApprovalMetrics.inset).padding(.top, 11).padding(.bottom, 12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(ApprovalPalette.band)
            .overlay(alignment: .top) { Rectangle().fill(LLMiniUI.divider).frame(height: 1) }
            .overlay(alignment: .bottom) { Rectangle().fill(LLMiniUI.divider).frame(height: 1) }
            .padding(.top, 16)
    }
}

/// The permission window: one sentence, one quiet line, the content as what
/// it is, one main button (Return) and the other answers under "…".
struct ApprovalSheet: View {
    let request: ApprovalRequest
    let onResolve: (_ approved: Bool, _ allowAll: Bool) -> Void
    let onDecline: ((String) -> Void)?
    let onPause: (@MainActor () async -> Bool)?
    /// Opens with the whole code or diff shown, as after "Show all".
    let startsUnfolded: Bool
    /// Opens with the "…" answers shown.
    let startsWithMenu: Bool
    /// Opens with the instruction field shown.
    let startsTyping: Bool
    @State private var isPausing = false
    @State private var isEditingInstruction = false
    @State private var instruction = ""
    @State private var instructionIsFocused = false
    @State private var showsAll = false
    @State private var showsMenu = false
    /// The one-time question of "Always allow for this server", while it is asked.
    @State private var confirming: MCPAlwaysAllowConfirmation?
    /// The choice could not be stored: the server changed after the question.
    @State private var isStale = false
    init(request: ApprovalRequest, onResolve: @escaping (_ approved: Bool, _ allowAll: Bool) -> Void,
         onDecline: ((String) -> Void)? = nil, onPause: (@MainActor () async -> Bool)? = nil,
         startsUnfolded: Bool = false, startsWithMenu: Bool = false, startsTyping: Bool = false,
         startsConfirming: MCPAlwaysAllowConfirmation? = nil, startsStale: Bool = false) {
        self.request = request
        self.onResolve = onResolve
        self.onDecline = onDecline
        self.onPause = onPause
        self.startsUnfolded = startsUnfolded
        self.startsWithMenu = startsWithMenu
        self.startsTyping = startsTyping
        _showsAll = State(initialValue: startsUnfolded)
        _showsMenu = State(initialValue: startsWithMenu)
        _isEditingInstruction = State(initialValue: startsTyping && onDecline != nil)
        _confirming = State(initialValue: startsConfirming)
        _isStale = State(initialValue: startsStale)
    }

    var presentation: ApprovalPresentation { request.presentation }

    var menuItems: [ApprovalMenuItem] {
        let presentation = presentation
        guard presentation.offersMenu else { return [] }
        return ApprovalMenuItem.items(chatGrant: presentation.offersChatGrant,
                                      instruct: onDecline != nil, pause: onPause != nil)
    }

    var body: some View {
        let presentation = presentation
        VStack(alignment: .leading, spacing: 0) {
            ApprovalHeader(presentation: presentation, showsNote: false)
                .padding(.horizontal, ApprovalMetrics.inset)
            ApprovalContentView(presentation: presentation, showsAll: $showsAll, isTyping: isEditingInstruction)
            if isEditingInstruction { instructionField.padding(.horizontal, ApprovalMetrics.inset).padding(.top, 14) }
            if let confirming {
                ApprovalAlwaysAllowQuestion(confirmation: confirming, confirm: {
                    self.confirming = nil
                    if confirmAlwaysAllow() == .stale { isStale = true }
                }, cancel: { self.confirming = nil })
                .padding(.horizontal, ApprovalMetrics.inset).padding(.top, 16)
            } else {
                if isStale {
                    Text("This server changed after the question was asked. Choose again.")
                        .font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.horizontal, ApprovalMetrics.inset).padding(.top, 12)
                        .accessibilityIdentifier("approval.mcp.always.stale")
                }
                footer(presentation).padding(.horizontal, ApprovalMetrics.inset).padding(.top, 16)
            }
        }
        .padding(.top, 20).padding(.bottom, 18)
        .frame(width: ApprovalMetrics.sheetWidth, alignment: .leading)
        .background(ApprovalPalette.sheet)
        .llminiSheetSize(width: ApprovalMetrics.sheetWidth)
        .interactiveDismissDisabled()
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("approval.sheet")
    }

    private var instructionField: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.sm) {
            GrowingPromptEditor(
                text: $instruction,
                isFocused: $instructionIsFocused,
                isEnabled: !isPausing,
                maximumHeight: 68,
                accessibilityLabel: String(localized: "Tell the agent what to do instead"),
                accessibilityHint: String(localized: "Return sends this message. Shift-Return inserts a new line."),
                onSubmit: { send(instruction) },
                accessibilityIdentifier: "approval.instruction",
                autofocus: true
            )
            .frame(minHeight: 40)
            .padding(.horizontal, 12).padding(.vertical, 9)
            .background(LLMiniUI.field, in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            if instruction.utf8.count > ChatContentPolicy.maxUserPromptBytes {
                Text("Messages are limited to \(ChatContentPolicy.maxUserPromptBytes / 1024) KB.")
                    .font(LLMiniType.caption)
                    .foregroundStyle(LLMiniUI.warning)
            }
        }
    }

    @ViewBuilder
    private func footer(_ presentation: ApprovalPresentation) -> some View {
        HStack(spacing: 8) {
            if isEditingInstruction {
                Spacer(minLength: 0)
                Button(String(localized: "Cancel"), role: .cancel) {
                    isEditingInstruction = false
                    instruction = ""
                }
                .buttonStyle(ApprovalButtonStyle())
                .accessibilityIdentifier("approval.cancelInstruction")
                Button(String(localized: "Send")) { send(instruction) }
                    .buttonStyle(ApprovalButtonStyle(main: true))
                    .keyboardShortcut(.defaultAction)
                    .disabled(!canSendInstruction)
                    .accessibilityIdentifier("approval.sendInstruction")
            } else {
                let items = menuItems
                if items.count > 1 {
                    Button { showsMenu.toggle() } label: {
                        Text(verbatim: "…").font(.system(size: 15, weight: .medium))
                            .foregroundStyle(LLMiniUI.textSecondary)
                            .frame(width: 30, height: 28)
                            .background(showsMenu ? ApprovalPalette.quietButtonPressed : ApprovalPalette.quietButton,
                                        in: RoundedRectangle(cornerRadius: 7, style: .continuous))
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help(String(localized: "More answers"))
                    .accessibilityLabel(String(localized: "More answers"))
                    .accessibilityIdentifier("approval.more")
                    .popover(isPresented: $showsMenu, arrowEdge: .bottom) {
                        ApprovalMenuList(items: items) { action in
                            showsMenu = false
                            choose(action)
                        }
                    }
                }
                if isPausing {
                    Text("Pausing safely…").font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                        .accessibilityIdentifier("approval.pausing")
                }
                Spacer(minLength: 8)
                if let decline = presentation.declineTitle {
                    Button(decline) { self.decline() }
                        .buttonStyle(ApprovalButtonStyle())
                        .accessibilityIdentifier("approval.deny")
                } else if items.count == 1 {
                    // Only a refusal to offer: it stands as a button of its own.
                    Button(items[0].title) { choose(items[0].action) }
                        .buttonStyle(ApprovalButtonStyle())
                        .accessibilityIdentifier(items[0].accessibilityIdentifier)
                }
                if showsAlwaysAllow, !isStale {
                    Button(String(localized: "Always allow for this server")) {
                        switch alwaysAllow() {
                        case .confirm: confirming = request.mcpAlwaysAllowConfirmation
                        case .stale: isStale = true
                        case .stored: break
                        }
                    }
                    .buttonStyle(ApprovalButtonStyle())
                    .accessibilityIdentifier("approval.mcp.always")
                }
                Button(presentation.mainTitle) { allow() }
                    .buttonStyle(ApprovalButtonStyle(main: true))
                    .keyboardShortcut(.defaultAction)
                    .accessibilityIdentifier("approval.allow")
            }
        }
        .disabled(isPausing)
    }

    /// The main button: the request is allowed once, as "Allow Once" did.
    func allow() { onResolve(true, false) }

    /// A visible refusal ("Not in this project"): the same answer as "Don't allow".
    func decline() { onResolve(false, false) }

    /// Every answer under "…" reaches the same callback as before.
    func choose(_ action: ApprovalMenuItem.Action) {
        switch action {
        case .allowInChat:
            request.selectMCPServerGrant()
            onResolve(true, false)
        case .deny:
            onResolve(false, false)
        case .instruct:
            isEditingInstruction = true
        case .pause:
            guard let onPause else { return }
            isPausing = true
            Task { @MainActor in
                if !(await onPause()) { isPausing = false }
            }
        }
    }

    private var canSendInstruction: Bool { !isPausing && Self.canSend(instruction) }

    static func canSend(_ text: String) -> Bool {
        !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && text.utf8.count <= ChatContentPolicy.maxUserPromptBytes
    }

    /// "Send" in the instruction field: the request is declined with these words.
    func send(_ text: String) {
        guard !isPausing, Self.canSend(text) else { return }
        onDecline?(text)
    }
}

/// The eye, the sentence, the quiet line and the half-line under them.
struct ApprovalHeader: View {
    let presentation: ApprovalPresentation
    var sentenceSize: CGFloat = 15
    var showsNote = true

    var body: some View {
        HStack(alignment: .top, spacing: 11) {
            ApprovalEye().padding(.top, 1)
            VStack(alignment: .leading, spacing: 3) {
                Text(verbatim: presentation.sentence)
                    .font(.system(size: sentenceSize, weight: .semibold))
                    .foregroundStyle(LLMiniUI.textPrimary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("approval.sentence")
                if let subline = presentation.subline {
                    Text(verbatim: subline).font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("approval.subline")
                }
                if showsNote, let note = presentation.note {
                    Text(verbatim: note).font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                        .lineSpacing(1.5)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.top, 5)
                        .accessibilityIdentifier("approval.note")
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .accessibilityElement(children: .combine)
    }
}

/// What "Always allow for this server" did.
enum ApprovalAlwaysAllowStep: Equatable {
    /// The server's tools need the one plain question first.
    case confirm
    /// Stored; the request is allowed.
    case stored
    /// The server or its tools changed since the question was asked.
    case stale
}

/// The one-time question before a server is always allowed: true for tools
/// that run code or change data, and for tools that do not say what they do.
enum ApprovalAlwaysAllow {
    static func needsConfirmation(_ confirmation: MCPAlwaysAllowConfirmation) -> Bool {
        !confirmation.writeOrCodeToolNames.isEmpty || confirmation.unknownToolCount > 0
    }

    static func question(_ confirmation: MCPAlwaysAllowConfirmation) -> String {
        let server = ApprovalPresentation.reviewText(confirmation.serverName)
        var parts: [String] = []
        if !confirmation.writeOrCodeToolNames.isEmpty {
            let names = confirmation.writeOrCodeToolNames.map(ApprovalPresentation.reviewText).joined(separator: ", ")
            parts.append(String(localized: "\(server)’s tools can run code or change data on this Mac: \(names)."))
        }
        let unknown = confirmation.unknownToolCount
        if unknown == 1 {
            parts.append(String(localized: "1 of \(server)’s tools does not say what it can do."))
        } else if unknown > 1 {
            parts.append(String(localized: "\(unknown) of \(server)’s tools do not say what they can do."))
        }
        parts.append(String(localized: "Always allow?"))
        return parts.joined(separator: " ")
    }

    static var explanation: String {
        String(localized: "Its launch and its ticked tools will run without asking, in every chat. If the server’s command, arguments or tools change, it goes back to Ask every time.")
    }
}

/// The question as a small panel: the sentence, what it means, Cancel and Always allow.
struct ApprovalAlwaysAllowQuestion: View {
    let confirmation: MCPAlwaysAllowConfirmation
    let confirm: () -> Void
    let cancel: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(verbatim: ApprovalAlwaysAllow.question(confirmation))
                .font(.system(size: 13.5, weight: .semibold)).foregroundStyle(LLMiniUI.textPrimary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("approval.mcp.always.question")
            Text(verbatim: ApprovalAlwaysAllow.explanation)
                .font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                .lineSpacing(1.5).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                Spacer(minLength: 0)
                Button(String(localized: "Cancel"), action: cancel)
                    .buttonStyle(ApprovalButtonStyle())
                    .accessibilityIdentifier("approval.mcp.always.cancel")
                Button(String(localized: "Always allow"), action: confirm)
                    .buttonStyle(ApprovalButtonStyle(main: true))
                    .keyboardShortcut(.defaultAction)
                    .accessibilityIdentifier("approval.mcp.always.confirm")
            }
            .padding(.top, 6)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

extension ApprovalSheet {
    /// The second button of a launch or a tool call of an app server.
    var showsAlwaysAllow: Bool { request.canOfferMCPAlwaysAllow && presentation.offersAlwaysAllow }

    /// "Always allow for this server": asks once where the tools call for
    /// it, stores the choice at once where they do not.
    func alwaysAllow() -> ApprovalAlwaysAllowStep {
        guard let confirmation = request.mcpAlwaysAllowConfirmation else { return .stale }
        return ApprovalAlwaysAllow.needsConfirmation(confirmation) ? .confirm : confirmAlwaysAllow()
    }

    /// The choice is stored and the request allowed, or it is stale and the window stays.
    func confirmAlwaysAllow() -> ApprovalAlwaysAllowStep {
        request.selectMCPAlwaysAllow() ? .stored : .stale
    }
}
