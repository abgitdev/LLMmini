import SwiftUI
import AppKit

private struct WindowActivityVisibleKey: EnvironmentKey {
    static let defaultValue = true
}

extension EnvironmentValues {
    var windowActivityVisible: Bool {
        get { self[WindowActivityVisibleKey.self] }
        set { self[WindowActivityVisibleKey.self] = newValue }
    }
}

@MainActor
class WindowActivityNSView: NSView {
    private static let notifications: [Notification.Name] = [
        NSWindow.didChangeOcclusionStateNotification, NSWindow.didMiniaturizeNotification,
        NSWindow.didDeminiaturizeNotification
    ]
    private(set) var windowActivityVisible = false

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        let center = NotificationCenter.default
        for name in Self.notifications {
            center.removeObserver(self, name: name, object: nil)
            if let window {
                center.addObserver(self, selector: #selector(windowVisibilityNotification(_:)), name: name, object: window)
            }
        }
        updateWindowActivity()
    }

    @objc private func windowVisibilityNotification(_ notification: Notification) {
        updateWindowActivity()
    }

    private func updateWindowActivity() {
        let visible = window.map { !$0.isMiniaturized && $0.occlusionState.contains(.visible) } ?? false
        guard windowActivityVisible != visible else { return }
        windowActivityVisible = visible
        windowActivityDidChange()
    }

    func windowActivityDidChange() {}
}

struct WindowActivityReader: NSViewRepresentable {
    let update: (Bool) -> Void

    func makeNSView(context: Context) -> Reporter {
        let reporter = Reporter()
        reporter.update = update
        return reporter
    }

    func updateNSView(_ view: Reporter, context: Context) { view.update = update }

    final class Reporter: WindowActivityNSView {
        var update: ((Bool) -> Void)?

        override func windowActivityDidChange() {
            let visible = windowActivityVisible
            DispatchQueue.main.async { [weak self] in
                guard let self, windowActivityVisible == visible else { return }
                update?(visible)
            }
        }
    }
}

/// Reports that the window hosting it closes. A view that merely leaves the
/// hierarchy, as a hidden pane does, is not a close.
struct WindowCloseReader: NSViewRepresentable {
    let closed: () -> Void

    func makeNSView(context: Context) -> Reporter {
        let reporter = Reporter()
        reporter.closed = closed
        return reporter
    }

    func updateNSView(_ view: Reporter, context: Context) { view.closed = closed }

    final class Reporter: NSView {
        var closed: (() -> Void)?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            let center = NotificationCenter.default
            center.removeObserver(self, name: NSWindow.willCloseNotification, object: nil)
            if let window {
                center.addObserver(self, selector: #selector(windowWillClose(_:)),
                    name: NSWindow.willCloseNotification, object: window)
            }
        }

        @objc private func windowWillClose(_ notification: Notification) { closed?() }
    }
}

/// Semantic text styles keep the visual hierarchy
/// while following the user's macOS text-size preference; metric and mono
/// faces remain tabular so the toolbar cannot twitch while tokens stream in.
enum LLMiniType {
    static let display = Font.system(.title2, design: .default, weight: .semibold)
    static let title = Font.system(.headline, design: .default, weight: .semibold)
    static let rowTitle = Font.system(.subheadline, design: .default, weight: .medium)
    static let body = Font.system(.body)
    static let bodyStrong = Font.system(.body, design: .default, weight: .semibold)
    static let caption = Font.system(.caption)
    static let sectionLabel = Font.system(.caption2, design: .monospaced, weight: .semibold)
    static let metric = Font.system(.caption, design: .monospaced, weight: .medium)
        .monospacedDigit()

    // Existing call sites retain their roles while the owner tokens are adopted.
    static let welcome = display
    static let section = rowTitle
    static let control = Font.system(.body, design: .default, weight: .medium)
    static let controlStrong = Font.system(.body, design: .default, weight: .semibold)
    static let captionStrong = Font.system(.caption, design: .default, weight: .medium)
    static let micro = Font.system(.caption2)
    static let monoSmall = Font.system(.caption2, design: .monospaced)
    static let metricLabel = Font.system(.caption2, design: .monospaced)
    static let groupHeader = sectionLabel
    static let badge = Font.system(.caption2, design: .monospaced, weight: .medium)
    /// Paths and names in a tool row: data, so monospaced, one step below body.
    static let toolTarget = Font.system(.callout, design: .monospaced)
}

enum SamplingStylePreset: String, CaseIterable {
    case automatic, precise, balanced, creative, custom

    var title: String {
        switch self {
        case .automatic: String(localized: "Automatic")
        case .precise: String(localized: "Precise")
        case .balanced: String(localized: "Balanced")
        case .creative: String(localized: "Creative")
        case .custom: String(localized: "Custom")
        }
    }

    var values: (temperature: Double, topP: Double)? {
        switch self {
        case .precise: (0.6, 0.95)
        case .balanced: (ChatGenerationDefaults.temperature, ChatGenerationDefaults.topP)
        case .creative: (1.1, 0.95)
        case .automatic, .custom: nil
        }
    }

    static func matching(temperature: Double, topP: Double) -> Self {
        for preset in [Self.precise, .balanced, .creative] {
            if let values = preset.values,
               abs(temperature - values.temperature) < 0.001,
               abs(topP - values.topP) < 0.001 { return preset }
        }
        return .custom
    }
}

@MainActor
enum AgentSamplingDefaults {
    static func applyIfNeeded(to thread: ChatThread, model: DiscoveredModel? = nil) {
        if let model {
            ModelProfileDefaults.applyIfNeeded(to: thread, model: model)
            return
        }
        guard ModelProfileDefaults.isUntouched(thread) else { return }
        thread.samplingStyleChoiceStorage = "automatic"

    }
}

/// Neutral native surfaces shared by the owner-approved workspace design.
enum LLMiniUI {
    /// A saved note represents memory facts and project memory, rather than RAM.
    static let memorySymbol = "note.text"

    // Window, sidebar, raised surface, hairline, text and secondary text are
    // the values approved for the lighter look; every screen shares them.
    static let canvas = adaptive(light: rgb(0xFAF9F6), dark: rgb(0x191918))
    static let sidebar = adaptive(light: rgb(0xF3F2EE), dark: rgb(0x1D1D1C))
    static let raised = adaptive(light: rgb(0xFFFFFF), dark: rgb(0x242423))
    /// The quiet block of the chat feed: a prompt, a commands block, a card.
    static let box = adaptive(light: rgb(0xF2F1ED), dark: rgb(0x232322))
    static let field = adaptive(light: rgb(0xF2F2F0), dark: rgb(0x2E2E2C))
    static let control = adaptive(light: rgb(0xE9E9E7), dark: rgb(0x3D3D3B))
    static let track = adaptive(light: rgb(0xE2E2E1), dark: rgb(0x3A3A38))
    /// A dialog's input well (text field, pop-up, segmented track): one step
    /// below the raised dialog surface, as on the Scheduled tasks canvas.
    static let well = adaptive(light: rgb(0xF3F2EE), dark: rgb(0x1B1B1A))
    /// The neutral riser of the selected segment inside a well.
    static let wellSelected = adaptive(light: rgb(0xFFFFFF), dark: rgb(0x3A3A37))
    static let line = Color(nsColor: Native.line)
    // Slightly stronger than the draft token so the off toggle outline stays
    // visible against its own track in both appearances (WCAG 3:1).
    static let outline = Color(nsColor: Native.outline)
    static let ink = Color(nsColor: Native.ink)
    static let inkMuted = Color(nsColor: Native.inkMuted)
    /// Muted text for service rows, counters and captions. It reads at 4.5:1
    /// on the window, the sidebar and a raised surface, and is not for `field`.
    static let inkQuiet = Color(nsColor: Native.inkQuiet)
    static let inkFaint = Color(nsColor: Native.inkFaint)
    /// The blue of the app icon's pupil. It marks where the model is working
    /// right now (a filled pupil or dot) or where the run waits for a tool or
    /// the user (a ring), and nothing else in the conversation window.
    /// A mark colour: 3:1 on every surface, never used for text.
    static let live = Color(nsColor: Native.live)
    /// The same mark for Increase Contrast: 4.5:1 on every surface.
    static let liveStrong = Color(nsColor: Native.liveStrong)
    static let accent = adaptive(light: rgb(0x3864B8), dark: rgb(0x8AABEB))
    static let onAccent = adaptive(light: rgb(0xFFFFFF), dark: rgb(0x0F1D38))
    static let accentSoft = adaptive(light: rgb(0xE6ECF6), dark: rgb(0x22314D))
    static let knob = adaptive(light: rgb(0xFFFFFF), dark: rgb(0xD9D9D5))
    static let agent = adaptive(light: rgb(0xA8520E), dark: rgb(0xF0A35C))
    static let ok = adaptive(light: rgb(0x2D7A4C), dark: rgb(0x6CC28E))
    static let warn = adaptive(light: rgb(0x8F6200), dark: rgb(0xE0B04A))
    static let warnSoft = adaptive(light: rgb(0xF8EFD9), dark: rgb(0x382B10))
    /// A run or step that stopped with an error.
    static let danger = Color(nsColor: Native.danger)

    static let surfaceSunken = field
    static let surfaceSidebar = sidebar
    static let surfaceBase = canvas
    static let surfaceRaised = raised
    static let surfaceDock = canvas
    static let textPrimary = ink
    static let textSecondary = inkMuted
    static let textTertiary = inkMuted
    static let textMuted = inkQuiet
    static let divider = line
    static let success = ok
    static let warning = warn
    static let critical = danger
    static let onCritical = adaptive(light: rgb(0xFFFFFF), dark: rgb(0x1B1B1A))

    enum Space {
        static let one: CGFloat = 4
        static let two: CGFloat = 8
        static let three: CGFloat = 12
        static let four: CGFloat = 16
        static let five: CGFloat = 24
        static let six: CGFloat = 32
        static let xxs: CGFloat = 2
        static let xs = one
        static let sm: CGFloat = 6
        static let md = two
        static let lg = three
        static let xl = four
        static let xxl = five
    }

    enum Radius {
        static let xs: CGFloat = 4
        static let sm: CGFloat = 6
        static let md: CGFloat = 10
        static let lg: CGFloat = 14
        static let composer: CGFloat = 16
    }

    static let cardRadius = Radius.md
    static let compactRadius = Radius.sm
    static let toolbarHeight: CGFloat = 46
    static let fieldHeight: CGFloat = 30
    static let compactButtonHeight: CGFloat = 26
    static let agentRowHeight: CGFloat = 24
    static let detailMaximumHeight: CGFloat = 240
    static let sidebarWidth: CGFloat = 232
    static let compactSidebarWidth: CGFloat = 236
    static let compactBreakpoint: CGFloat = 1_040
    static let inspectorMinimumWidth: CGFloat = 260
    static let inspectorIdealWidth: CGFloat = 300

    // Historical fixture compatibility only. The native composer and sidebar
    // footer now use independent intrinsic heights and do not consume a shared
    // dock-size result.
    static let bottomDockMinimumHeight: CGFloat = 200

    /// Patch wells. Additions and removals are their own tokens: reusing
    /// `warning` for a removed line makes every diff look like a problem.
    static let diffAdded = Color(nsColor: Native.diffAdded)
    static let diffRemoved = Color(nsColor: Native.diffRemoved)

    /// The user's message is a soft borderless block on the raised surface.
    static let userBubble = raised

    /// The lifted chip inside a segmented track. Blue is reserved for user
    /// intent, so a selected segment is a neutral riser, not an accent fill.
    static let segmentSelected = raised

    static var hairline: Color { line }
    static var subtleFill: Color { field }
    static var selectedFill: Color { accentSoft }

    /// The Identity canvas states every token as an sRGB hex triplet. macOS's
    /// calibrated RGB space uses a different transfer curve, so the same
    /// literals decoded through `calibratedRed:` land roughly ten levels light
    /// and wash the graphite ramp out. Decode in sRGB so the shipped surface
    /// matches the token.
    private static func rgb(_ value: UInt32) -> NSColor {
        NSColor(
            srgbRed: CGFloat((value >> 16) & 0xff) / 255,
            green: CGFloat((value >> 8) & 0xff) / 255,
            blue: CGFloat(value & 0xff) / 255,
            alpha: 1
        )
    }

    private static func adaptive(light: NSColor, dark: NSColor) -> Color {
        Color(nsColor: adaptiveNS(light: light, dark: dark))
    }

    fileprivate static func adaptiveNS(light: NSColor, dark: NSColor) -> NSColor {
        NSColor(name: nil) { appearance in
            appearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua ? dark : light
        }
    }

    /// AppKit text surfaces (tool output, code) resolve the same tokens per
    /// appearance instead of falling back to system label colours.
    /// Each of these values is stated once; the SwiftUI token of the same
    /// name wraps it.
    enum Native {
        static let ink = adaptiveNS(light: rgb(0x1C1B19), dark: rgb(0xEDECE8))
        static let inkMuted = adaptiveNS(light: rgb(0x55534D), dark: rgb(0xAEACA5))
        static let inkQuiet = adaptiveNS(light: rgb(0x6A6861), dark: rgb(0x93918A))
        static let inkFaint = adaptiveNS(light: rgb(0x9D9D99), dark: rgb(0x6F6F6A))
        /// The app icon's blue, as approved: #74AEF5 on dark, #2A6FD6 on light.
        static let live = adaptiveNS(light: rgb(0x2A6FD6), dark: rgb(0x74AEF5))
        static let liveStrong = adaptiveNS(light: rgb(0x1B57B4), dark: rgb(0x8FC2F4))
        static let line = adaptiveNS(light: rgb(0xE4E2DB), dark: rgb(0x31312F))
        static let outline = adaptiveNS(light: rgb(0x81817D), dark: rgb(0x858581))
        static let danger = adaptiveNS(light: rgb(0xB3372B), dark: rgb(0xF0857A))
        static let diffAdded = adaptiveNS(light: rgb(0x1A6F37), dark: rgb(0x7BD396))
        static let diffRemoved = adaptiveNS(light: rgb(0xB03A2E), dark: rgb(0xE78A82))
    }
}

private struct WorkspaceWallpaperEnabledKey: EnvironmentKey {
    static let defaultValue = false
}

extension EnvironmentValues {
    var workspaceWallpaperEnabled: Bool {
        get { self[WorkspaceWallpaperEnabledKey.self] }
        set { self[WorkspaceWallpaperEnabledKey.self] = newValue }
    }
}

/// One image spans the workspace; individual panes only add their own tint.
struct WorkspaceWallpaperView: View {
    let wallpaper: AppWallpaper
    let opacity: Double

    var body: some View {
        ZStack {
            LLMiniUI.canvas
            if let assetName = wallpaper.assetName {
                GeometryReader { geometry in
                    Image(assetName)
                        .resizable()
                        .scaledToFill()
                        .frame(width: geometry.size.width, height: geometry.size.height)
                        .clipped()
                        .opacity(AppWallpaper.resolvedOpacity(opacity))
                }
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

private struct WorkspaceSurface: ViewModifier {
    @Environment(\.workspaceWallpaperEnabled) private var wallpaperEnabled
    let color: Color
    let wallpaperOpacity: Double

    func body(content: Content) -> some View {
        content.background(color.opacity(wallpaperEnabled ? wallpaperOpacity : 1))
    }
}

extension View {
    func workspaceSurface(_ color: Color, wallpaperOpacity: Double = 0) -> some View {
        modifier(WorkspaceSurface(color: color, wallpaperOpacity: wallpaperOpacity))
    }
}

struct LLMiniEmptyPanel: View {
    let section: String
    let title: String
    let explanation: String
    var actionTitle: String? = nil
    var action: (() -> Void)? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: LLMiniUI.Space.three) {
            Text(section.uppercased())
                .font(LLMiniType.sectionLabel)
                .foregroundStyle(LLMiniUI.inkMuted)
            Text(title)
                .font(LLMiniType.rowTitle)
                .foregroundStyle(LLMiniUI.ink)
            Text(explanation)
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.inkMuted)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: LLMiniUI.Space.two) {
                Capsule().fill(LLMiniUI.track).frame(width: 82, height: 5)
                Capsule().fill(LLMiniUI.track).frame(width: 48, height: 5)
                Capsule().fill(LLMiniUI.track).frame(width: 28, height: 5)
            }
            .accessibilityHidden(true)
            if let actionTitle, let action {
                Button(actionTitle, action: action)
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }
        }
        .padding(LLMiniUI.Space.four)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(LLMiniUI.field)
        .clipShape(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
        .overlay {
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.md)
                .strokeBorder(LLMiniUI.line)
        }
    }
}

struct LLMiniToggleStyle: ToggleStyle {
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func makeBody(configuration: Configuration) -> some View {
        HStack(spacing: LLMiniUI.Space.two) {
            configuration.label
            Spacer(minLength: LLMiniUI.Space.two)
            Button {
                configuration.isOn.toggle()
            } label: {
                Capsule()
                    .fill(configuration.isOn ? LLMiniUI.accent : LLMiniUI.track)
                    .frame(width: 38, height: 22)
                    .overlay {
                        Capsule().strokeBorder(configuration.isOn ? LLMiniUI.accent : LLMiniUI.outline)
                    }
                    .overlay(alignment: configuration.isOn ? .trailing : .leading) {
                        Circle()
                            .fill(LLMiniUI.knob)
                            .frame(width: 18, height: 18)
                            .padding(2)
                    }
            }
            .buttonStyle(.plain)
            .disabled(!isEnabled)
            .accessibilityValue(configuration.isOn ? String(localized: "On") : String(localized: "Off"))
            .animation(reduceMotion ? nil : .easeOut(duration: 0.15), value: configuration.isOn)
        }
    }
}

struct PromptProcessingStatusText: View {
    @Environment(\.windowActivityVisible) private var windowActivityVisible
    let state: RunActivityState
    var promptPercentage: (@MainActor () -> Int?)? = nil
    var streamActivity: (@MainActor () -> GenerationTokenProgress.Snapshot?)? = nil
    /// The single-line native label of a run line; plain text otherwise.
    var hasSweep = false
    var summarizesPromptProcessing = false
    var stacksToolProgress = false
    /// The run line leaves the streamed-file counter to its clock's details.
    var showsToolProgress = true
    /// The run line's mark already says the action is going on.
    var trimsEllipsis = false
    var prefix = ""
    var suffix = ""

    var body: some View {
        if state.observesGenerationProgress && (promptPercentage != nil || streamActivity != nil) {
            // Poll only this leaf; native prefill never schedules UI work.
            TimelineView(.animation(minimumInterval: GenerationTokenProgress.refreshInterval,
                                    paused: !windowActivityVisible)) { _ in
                #if DEBUG
                let _ = ConversationRenderProbe.record("status.tick")
                #endif
                let percentage = promptPercentage?()
                let activity = streamActivity?()
                if !state.isWaitingForMemory && !state.isWaitingForUser, percentage == nil,
                   let activity, let caption = activity.toolProgressCaption(),
                   let phrase = activity.label(includesProgress: false) {
                    // The run line has its own clock: it adds only the call's size.
                    if !showsToolProgress, let lines = activity.call?.lineCount, lines >= 2 {
                        statusText(RunMarkPolicy.actionText(phrase) + " · " + String(localized: "\(lines) lines"))
                    } else {
                        statusText(phrase, progress: showsToolProgress ? caption : nil)
                    }
                } else {
                    statusText(summarizesPromptProcessing && !state.isWaitingForMemory && (activity?.isProcessingPrompt == true || percentage != nil)
                        ? String(localized: "Preparing the next step…")
                        : AgentActivityPresentationPolicy.liveLabel(state, promptPercentage: percentage, streamActivity: activity))
                }
            }
        } else {
            statusText(state.displayLabel)
        }
    }

    @ViewBuilder
    private func statusText(_ text: String, progress: String? = nil) -> some View {
        if let progress {
            if stacksToolProgress {
                VStack(alignment: .leading, spacing: 2) {
                    phraseText(text)
                    Text(verbatim: progress).font(LLMiniType.caption).monospacedDigit().fixedSize()
                }
            } else {
                HStack(spacing: 6) {
                    phraseText(text)
                    Text(verbatim: progress).monospacedDigit().fixedSize().layoutPriority(1)
                }
            }
        } else { phraseText(text) }
    }

    @ViewBuilder
    private func phraseText(_ text: String) -> some View {
        let trimmed = trimsEllipsis ? RunMarkPolicy.actionText(text) : text
        let phrase = !suffix.isEmpty && trimmed.hasSuffix("…") ? String(trimmed.dropLast()) : trimmed
        let text = prefix + phrase + suffix
        if hasSweep { LiveStatusText(text: text, fillsAvailableWidth: streamActivity != nil) }
        else { Text(verbatim: text).monospacedDigit() }
    }
}

/// The live status text: what the model is doing now, on one line that ends
/// in an ellipsis when it is too long. The words do not move or shimmer; the
/// eye beside them is what says the run is going on. An AppKit label,
/// so a long transcript is never re-laid out when the words change.
struct LiveStatusText: NSViewRepresentable {
    let text: String
    var fillsAvailableWidth = false

    func makeNSView(context: Context) -> LiveStatusTextView { LiveStatusTextView() }

    func updateNSView(_ view: LiveStatusTextView, context: Context) {
        #if DEBUG
        ConversationRenderProbe.record("status.update")
        #endif
        view.update(text: text)
    }

    func sizeThatFits(_ proposal: ProposedViewSize, nsView: LiveStatusTextView, context: Context) -> CGSize? {
        let ideal = nsView.intrinsicContentSize
        let available = proposal.width.flatMap { $0.isFinite ? max(0, $0) : nil } ?? ideal.width
        return CGSize(width: fillsAvailableWidth ? available : min(ideal.width, available), height: ideal.height)
    }
}

@MainActor
final class LiveStatusTextView: NSView {
    private let label = NSTextField(labelWithString: "")

    init() {
        super.init(frame: .zero)
        label.font = .monospacedDigitSystemFont(ofSize: 13, weight: .regular)
        label.textColor = LLMiniUI.Native.ink
        label.lineBreakMode = .byTruncatingTail
        label.maximumNumberOfLines = 1
        label.cell?.truncatesLastVisibleLine = true
        label.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        addSubview(label)
        setAccessibilityRole(.staticText)
    }

    required init?(coder: NSCoder) { return nil }

    override var intrinsicContentSize: NSSize {
        // The field draws with a small cell inset on each side; measure the
        // string itself and add it, or the last letters truncate.
        let font = label.font ?? .systemFont(ofSize: 13)
        let text = (label.stringValue as NSString).size(withAttributes: [.font: font])
        return NSSize(width: ceil(text.width) + 8, height: ceil(max(text.height, label.intrinsicContentSize.height)))
    }

    func update(text: String) {
        guard label.stringValue != text else { return }
        label.stringValue = text
        label.toolTip = text
        setAccessibilityLabel(text)
        invalidateIntrinsicContentSize()
    }

    override func layout() {
        super.layout()
        label.frame = bounds
    }
}

/// Secondary text actions (Load now, Unload, Rescan): accent text, no bezel.
struct QuietLinkButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .foregroundStyle(isEnabled ? LLMiniUI.accent : LLMiniUI.inkFaint)
            .opacity(configuration.isPressed ? 0.6 : 1)
            .contentShape(Rectangle())
    }
}

/// A quiet icon action in the transcript (copy, open, regenerate). The tooltip
/// and accessibility label carry the words the icon leaves out.
struct TranscriptIconButton: View {
    let symbol: String
    let help: String
    var tint: Color = LLMiniUI.inkMuted
    var disabled = false
    let action: () -> Void
    @State private var hovering = false

    var body: some View {
        Button(action: action) {
            Image(systemName: symbol)
                .font(.system(size: 12, weight: .regular))
                .foregroundStyle(tint)
                .frame(width: 26, height: 24)
                .background(
                    RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm, style: .continuous)
                        .fill(hovering && !disabled ? LLMiniUI.control : Color.clear)
                )
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(disabled)
        .opacity(disabled ? 0.45 : 1)
        .onHover { hovering = $0 }
        .help(help)
        .accessibilityLabel(help)
    }
}

enum ConversationLayoutMetrics {
    /// The transcript and the composer share one centred reading column.
    static let maximumWidth: CGFloat = 760
    /// Row symbols stay inside the content column so they align with the composer edge.
    static let railWidth: CGFloat = 16
    static let railSpacing = LLMiniUI.Space.md
    /// Where a row's text starts after its symbol; nested detail uses it.
    static let contentInset = railWidth + railSpacing
    static let messageSpacing = LLMiniUI.Space.xxl
    static let surfaceInset = LLMiniUI.Space.xl
    static let controlSize: CGFloat = 32

    static func gutter(for width: CGFloat) -> CGFloat {
        width < 760 ? LLMiniUI.Space.xl : LLMiniUI.Space.xxl
    }
}

/// Width comes from the parent proposal, never a child-height measurement.
/// Both the scrolling document and the dock use this exact layout.
struct ConversationColumn: Layout {
    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.width.flatMap { $0.isFinite ? max(0, $0) : nil }
            ?? ConversationLayoutMetrics.maximumWidth
        let inner = contentWidth(for: width)
        let height = subviews.first?.sizeThatFits(.init(width: inner, height: nil)).height ?? 0
        return CGSize(width: width, height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let width = contentWidth(for: bounds.width)
        subviews.first?.place(at: CGPoint(x: bounds.midX - width / 2, y: bounds.minY),
                              proposal: .init(width: width, height: nil))
    }

    private func contentWidth(for width: CGFloat) -> CGFloat {
        min(ConversationLayoutMetrics.maximumWidth,
            max(0, width - 2 * ConversationLayoutMetrics.gutter(for: width)))
    }
}

/// Actions stay individually usable when a narrow pane or a translation needs
/// another row. Unlike a compressed HStack, no button label loses its width.
struct ConversationActionsLayout: Layout {
    var spacing = LLMiniUI.Space.lg

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.width ?? ConversationLayoutMetrics.maximumWidth
        let frames = frames(width: width, subviews: subviews)
        return CGSize(width: width, height: frames.map(\.maxY).max() ?? 0)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        for (index, frame) in frames(width: bounds.width, subviews: subviews).enumerated() {
            subviews[index].place(at: CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY),
                                 proposal: .init(frame.size))
        }
    }

    private func frames(width: CGFloat, subviews: Subviews) -> [CGRect] {
        var x: CGFloat = 0, y: CGFloat = 0, rowHeight: CGFloat = 0
        return subviews.map { view in
            let ideal = view.sizeThatFits(.unspecified)
            let size = view.sizeThatFits(.init(width: min(width, ideal.width), height: nil))
            if x > 0, x + size.width > width {
                x = 0; y += rowHeight + LLMiniUI.Space.md; rowHeight = 0
            }
            let frame = CGRect(x: x, y: y, width: size.width, height: size.height)
            x += size.width + spacing; rowHeight = max(rowHeight, size.height)
            return frame
        }
    }
}

extension View {
    func conversationColumn(viewportWidth: CGFloat? = nil, reservesRail: Bool = false) -> some View {
        // Every surface shares one left edge; nothing reserves an outer rail.
        ConversationColumn { self }
        .frame(width: viewportWidth)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    func conversationGeometrySurface(_ name: String) -> some View {
        #if DEBUG
        modifier(ConversationGeometryInspection(name: name))
        #else
        self
        #endif
    }
}

#if DEBUG
private struct ConversationGeometryInspectionKey: EnvironmentKey {
    static let defaultValue = false
}

extension EnvironmentValues {
    var inspectsConversationGeometry: Bool {
        get { self[ConversationGeometryInspectionKey.self] }
        set { self[ConversationGeometryInspectionKey.self] = newValue }
    }
}

private struct ConversationGeometryInspection: ViewModifier {
    let name: String
    @Environment(\.inspectsConversationGeometry) private var enabled
    func body(content: Content) -> some View {
        content.background {
            if enabled { ConversationGeometryLeaf(name: name) }
        }
    }
}

/// Passive owned-window measurements, present only in an opted-in test host.
private struct ConversationGeometryLeaf: NSViewRepresentable {
    let name: String
    func makeNSView(context: Context) -> NSView {
        precondition(AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment))
        let view = Leaf()
        view.setAccessibilityElement(false)
        view.identifier = NSUserInterfaceItemIdentifier("conversation.geometry." + name)
        return view
    }
    func updateNSView(_ view: NSView, context: Context) {
        view.identifier = NSUserInterfaceItemIdentifier("conversation.geometry." + name)
    }
    private final class Leaf: NSView {
        override func hitTest(_ point: NSPoint) -> NSView? { nil }
    }
}
#endif

enum AgentBarLayout: Equatable {
    case modesOnly
    case inlineWorkspace
    case stackedWorkspace
}

/// One width decision for the composer's agent controls.
///
/// Measuring either rendered view would create the layout feedback loop the
/// design brief explicitly forbids. The four fixed controls occupy 472 pt; the
/// workspace group receives 420 pt for its path, access mode and Browse button.
enum AgentBarLayoutPolicy {
    static let inlineWorkspaceMinimumWidth: CGFloat = 420
    static let inlineMinimumWidth: CGFloat =
        LLMiniModeControlMetrics.rowWidth(
            for: LLMiniModeControlMetrics.composerControlCount,
            columnWidth: LLMiniModeControlMetrics.width
        )
        + LLMiniUI.Space.md
        + inlineWorkspaceMinimumWidth

    static func resolved(
        showsWorkspaceControls: Bool,
        availableContentWidth: CGFloat,
        hasResizableSiblingPane: Bool = false
    ) -> AgentBarLayout {
        guard showsWorkspaceControls else { return .modesOnly }
        // HSplitView panes are user-resizable. Their real widths are not
        // available to the root without feeding rendered geometry back into
        // dock sizing, so a split stays in the safe two-row form even when
        // its initial equal division would be wide enough for one row.
        if hasResizableSiblingPane { return .stackedWorkspace }
        return availableContentWidth >= inlineMinimumWidth
            ? .inlineWorkspace
            : .stackedWorkspace
    }
}

private struct ShortComposerPaneKey: EnvironmentKey {
    static let defaultValue = false
}

extension EnvironmentValues {
    var shortComposerPane: Bool {
        get { self[ShortComposerPaneKey.self] }
        set { self[ShortComposerPaneKey.self] = newValue }
    }
}

/// Reserves usable composer space before admitting any resizable columns.
enum ConversationPaneWidthPolicy {
    static let fixedDivider: CGFloat = 0
    static let splitDividerAllowance: CGFloat = 8
    static let composerHorizontalInsets: CGFloat = 56
    static let chatPaneMinimumWidth: CGFloat = 340
    static let previewMinimumWidth: CGFloat = 260

    struct Layout: Equatable {
        let sidebarWidth: CGFloat
        let inspectorFitsInline: Bool
        let previewFitsInline: Bool
        let showsInspector: Bool
        let showsPreview: Bool
        let stacksConversations: Bool
        let chatPaneWidth: CGFloat
    }

    static func layout(totalWidth: CGFloat, sidebar: Bool, inspector: Bool, preview: Bool,
                       paneCount: Int = 1, inspectorWidth: CGFloat = LLMiniUI.inspectorIdealWidth) -> Layout {
        let availableSidebar = min(LLMiniUI.sidebarWidth, max(0, totalWidth - chatPaneMinimumWidth))
        let sidebarWidth = sidebar && availableSidebar >= 180 ? availableSidebar : 0
        let contentWidth = totalWidth - sidebarWidth
        let spareWidth = contentWidth - chatPaneMinimumWidth
        let previewColumn = previewMinimumWidth + splitDividerAllowance
        let inspectorColumn = inspectorWidth + splitDividerAllowance
        let previewFitsInline = paneCount == 1 && spareWidth >= previewColumn
        let inspectorFitsInline = paneCount == 1 && spareWidth >= inspectorColumn + (preview ? previewColumn : 0)
        let showsPreview = preview && previewFitsInline
        let showsInspector = inspector && inspectorFitsInline
        let stacksConversations = paneCount > 1 && contentWidth < 2 * chatPaneMinimumWidth + splitDividerAllowance
        var chatPaneWidth = contentWidth - (showsPreview ? previewColumn : 0) - (showsInspector ? inspectorColumn : 0)
        if paneCount > 1 && !stacksConversations {
            chatPaneWidth = (chatPaneWidth - splitDividerAllowance) / 2
        }
        return Layout(sidebarWidth: sidebarWidth, inspectorFitsInline: inspectorFitsInline, previewFitsInline: previewFitsInline,
            showsInspector: showsInspector, showsPreview: showsPreview, stacksConversations: stacksConversations,
            chatPaneWidth: max(0, chatPaneWidth))
    }

    static func narrowestPaneWidth(
        totalWidth: CGFloat,
        showsInlineSidebar: Bool,
        showsInlineInspector: Bool,
        paneCount: Int
    ) -> CGFloat {
        var width = max(0, totalWidth)
        if showsInlineSidebar {
            width -= LLMiniUI.sidebarWidth + fixedDivider
        }
        if showsInlineInspector {
            width -= LLMiniUI.inspectorIdealWidth + fixedDivider
        }
        let count = max(1, paneCount)
        if count > 1 {
            width = (width - splitDividerAllowance * CGFloat(count - 1))
                / CGFloat(count)
        }
        return max(0, width)
    }

    static func agentBarContentWidth(
        totalWidth: CGFloat,
        showsInlineSidebar: Bool,
        showsInlineInspector: Bool,
        paneCount: Int
    ) -> CGFloat {
        max(
            0,
            narrowestPaneWidth(
                totalWidth: totalWidth,
                showsInlineSidebar: showsInlineSidebar,
                showsInlineInspector: showsInlineInspector,
                paneCount: paneCount
            ) - composerHorizontalInsets
        )
    }
}

/// How long a run has been going, for a caption that needs no SwiftUI state.
enum AgentLiveIndicatorPolicy {
    static func elapsedCaption(startedAt: Date, now: Date) -> String {
        let total = max(0, Int(now.timeIntervalSince(startedAt)))
        return String(format: "%d:%02d", total / 60, total % 60)
    }
}

struct LLMiniSurfaceModifier: ViewModifier {
    let cornerRadius: CGFloat
    let prominence: Double

    func body(content: Content) -> some View {
        content
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(LLMiniUI.surfaceRaised)
                    .overlay(
                        RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                            .strokeBorder(LLMiniUI.hairline, lineWidth: 1)
                    )
            )
    }
}

extension View {
    func llminiSurface(
        cornerRadius: CGFloat = LLMiniUI.cardRadius,
        prominence: Double = 1
    ) -> some View {
        modifier(
            LLMiniSurfaceModifier(
                cornerRadius: cornerRadius,
                prominence: prominence
            )
        )
    }
}

struct LLMiniModePillBackground: View {
    let active: Bool
    var tint: Color = LLMiniUI.accent

    var body: some View {
        RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm, style: .continuous)
            .fill(active ? tint.opacity(0.12) : LLMiniUI.subtleFill)
            .overlay(
                RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm, style: .continuous)
                    .strokeBorder(active ? tint.opacity(0.40) : LLMiniUI.hairline)
            )
    }
}

/// Sheet chrome shared by Chat Settings, App Settings and Session Memory. The
/// canvas draws one continuous panel divided by hairlines — not a stack of
/// floating cards — so the three sheets read as the same object at three
/// scopes.
enum LLMiniSheet {
    static let width: CGFloat = 560
    /// Section padding from the canvas: 12 vertical, 16 horizontal.
    static let sectionInsets = EdgeInsets(top: 12, leading: 16, bottom: 12, trailing: 16)
    /// Width of a right-hand segmented control inside a settings row.
    static let inlineControlWidth: CGFloat = 196
}

/// Display Strings are localized at their app-owned call sites. Dynamic chat,
/// model and file names remain verbatim and are never used as localization keys.
/// Sheet title plus the object the sheet is scoped to, so a per-chat sheet
/// always names its chat.
struct LLMiniSheetHeader: View {
    let title: String
    var scope: String?

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 9) {
            Text(title)
                .font(LLMiniType.section)
                .foregroundStyle(LLMiniUI.textPrimary)
            if let scope, !scope.isEmpty {
                Text(scope)
                    .font(LLMiniType.monoSmall)
                    .foregroundStyle(LLMiniUI.textTertiary)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
            Spacer(minLength: 8)
        }
        .padding(.horizontal, 16)
        .padding(.top, 14)
        .padding(.bottom, 12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(LLMiniUI.surfaceRaised)
        .overlay(alignment: .bottom) {
            Rectangle().fill(LLMiniUI.divider).frame(height: 1)
        }
    }
}

/// One hairline-separated block with an uppercase monospaced group header.
struct LLMiniSheetSection<Content: View>: View {
    let title: String?
    var showsDivider = true
    @ViewBuilder var content: Content

    var body: some View {
        VStack(alignment: .leading, spacing: 9) {
            if let title {
                Text(title.uppercased())
                    .font(LLMiniType.groupHeader)
                    .tracking(0.5)
                    .foregroundStyle(LLMiniUI.textTertiary)
            }
            content
        }
        .padding(LLMiniSheet.sectionInsets)
        .frame(maxWidth: .infinity, alignment: .leading)
        .overlay(alignment: .bottom) {
            if showsDivider {
                Rectangle().fill(LLMiniUI.divider).frame(height: 1)
            }
        }
    }
}

/// The canvas settings row: a 12 pt label over an optional 10.5 pt reason,
/// with the control held at the trailing edge.
struct LLMiniSheetRow<Control: View>: View {
    let title: String
    var subtitle: String?
    var titleColor: Color = LLMiniUI.textPrimary
    @ViewBuilder var control: Control

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(LLMiniType.control)
                    .foregroundStyle(titleColor)
                if let subtitle {
                    Text(subtitle)
                        .font(LLMiniType.micro)
                        .foregroundStyle(LLMiniUI.textTertiary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            control
        }
    }
}

/// Numeric drafts commit as a whole on Return or focus loss. The range is the
/// same one used by the slider; invalid input never clamps to another value.
enum LLMiniNumericInput {
    /// Integer drafts accept localized digits/grouping and clamp only when
    /// committed. Empty, fractional, malformed and overflowing input is invalid;
    /// nonpositive input is also invalid for a positive-only range.
    static func integer(_ text: String, in range: ClosedRange<Int>, locale: Locale = .current) -> Int? {
        var text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, text.utf8.count <= 128 else { return nil }
        let sign = text.first == "-" || text.first == "+" ? String(text.removeFirst()) : ""
        let formatter = NumberFormatter()
        formatter.locale = locale; formatter.numberStyle = .decimal
        let separator = formatter.groupingSeparator ?? ","
        let groups = text.components(separatedBy: separator)
        if groups.count > 1 {
            let primary = max(1, formatter.groupingSize)
            let secondary = formatter.secondaryGroupingSize > 0 ? formatter.secondaryGroupingSize : primary
            guard let first = groups.first, !first.isEmpty, first.count <= secondary,
                  groups.last?.count == primary,
                  groups.dropFirst().dropLast().allSatisfy({ $0.count == secondary }) else { return nil }
        }
        var digits = ""
        for character in groups.joined() {
            guard let digit = character.wholeNumberValue, (0...9).contains(digit) else { return nil }
            digits += String(digit)
        }
        guard let parsed = Int(sign + digits), range.lowerBound <= 0 || parsed > 0 else { return nil }
        return min(range.upperBound, max(range.lowerBound, parsed))
    }

    /// Only slider actions snap; reading a typed value never changes it.
    static func sliderValue(_ value: Double, in range: ClosedRange<Double>, step: Double?) -> Double {
        let snapped = step.map { (value / $0).rounded() * $0 } ?? value
        return min(range.upperBound, max(range.lowerBound, snapped))
    }

    static func value(_ text: String, in range: ClosedRange<Double>, locale: Locale = .current) -> Double? {
        var normalized = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalized.isEmpty, normalized.utf8.count <= 128 else { return nil }
        if let separator = locale.decimalSeparator, separator != "." {
            normalized = normalized.replacingOccurrences(of: separator, with: ".")
        }
        normalized = normalized.map { character in
            if let digit = character.wholeNumberValue, (0...9).contains(digit) { return String(digit) }
            return String(character)
        }.joined()
        guard let value = Double(normalized), value.isFinite, range.contains(value),
              // Sampling uses Float. Accept only decimals that its display can
              // preserve, rather than silently replacing a typed number.
              Double(SamplingPresentation.number(value)) == value else { return nil }
        return value
    }
}

struct LLMiniDecimalField: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    @Environment(\.locale) private var locale
    @State private var draft: String
    @FocusState private var focused: Bool

    init(title: String, value: Binding<Double>, range: ClosedRange<Double>) {
        self.title = title; _value = value; self.range = range
        _draft = State(initialValue: SamplingPresentation.number(value.wrappedValue))
    }

    private func commit() {
        if let parsed = LLMiniNumericInput.value(draft, in: range, locale: locale), Float(parsed) != Float(value) {
            value = parsed
        }
        // Read the binding after persistence/canonicalization, including a
        // failed save. The field must never claim an uncommitted value.
        draft = SamplingPresentation.number(value)
    }

    var body: some View {
        TextField("", text: $draft)
            .focused($focused)
            .onSubmit { commit() }
            .onChange(of: focused) { _, focused in if !focused { commit() } }
            .onChange(of: value) { _, value in draft = SamplingPresentation.number(value) }
            .accessibilityLabel(title)
            .textFieldStyle(.plain)
            .font(LLMiniType.metric)
            .foregroundStyle(LLMiniUI.textPrimary)
            .multilineTextAlignment(.trailing)
            .padding(.horizontal, 6)
            .padding(.vertical, 3)
            .frame(width: 96)
            .background(RoundedRectangle(cornerRadius: 5, style: .continuous)
                .fill(LLMiniUI.subtleFill)
                .overlay(RoundedRectangle(cornerRadius: 5, style: .continuous).strokeBorder(LLMiniUI.hairline)))
    }
}

/// One row shares the slider's exact value with its numeric editor.
struct LLMiniSliderRow: View {
    let title: String
    @Binding var value: Double
    let range: ClosedRange<Double>
    var step: Double? = 0.01
    var editable = true
    var help: String?

    private var sliderValue: Binding<Double> {
        Binding(get: { value }, set: { value = LLMiniNumericInput.sliderValue($0, in: range, step: step) })
    }

    var body: some View {
        HStack(spacing: 12) {
            Text(title)
                .font(LLMiniType.control)
                .foregroundStyle(LLMiniUI.textPrimary)
                .frame(width: 88, alignment: .leading)
            LLMiniSlider(value: editable ? sliderValue : $value, range: range, step: editable ? nil : step)
                .frame(maxWidth: .infinity)
                .accessibilityLabel(title)
            if editable { LLMiniDecimalField(title: title, value: $value, range: range) }
            else { LLMiniValueChip(text: SamplingPresentation.number(value), width: 96) }
        }
        .help(help ?? title)
    }
}

/// Numeric entry that matches `LLMiniValueChip` instead of AppKit's bezel, so a
/// value you can edit and one you can only read look like the same thing.
struct LLMiniNumberField: View {
    let title: String
    var subtitle: String?
    var placeholder: String = "0"
    @Binding var value: Int
    var width: CGFloat = 88
    /// Opt in where edits must remain private until Return/focus loss. Existing
    /// GGUF context and KV-default fields retain their immediate bindings.
    var commitRange: ClosedRange<Int>? = nil
    @Environment(\.locale) private var locale
    @State private var draft = ""
    @FocusState private var focused: Bool

    private var valueText: String {
        // Nonpositive values represent modes such as Automatic/No limit, not
        // an editable number within this field's positive-only range.
        if let commitRange, commitRange.lowerBound > 0, value <= 0 { return "" }
        return value.formatted(.number.locale(locale))
    }

    private func commit(in range: ClosedRange<Int>) {
        guard draft != valueText else { return }
        if let parsed = LLMiniNumericInput.integer(draft, in: range, locale: locale), parsed != value { value = parsed }
        draft = valueText
    }

    @ViewBuilder private var entry: some View {
        if let commitRange {
            TextField(placeholder, text: $draft)
                .focused($focused)
                .onAppear { draft = valueText }
                .onSubmit {
                    commit(in: commitRange)
                    // AppKit can retain the submitted draft in its active field editor.
                    focused = false
                }
                .onChange(of: focused) { _, focused in if !focused { commit(in: commitRange) } }
                .onChange(of: value) { draft = valueText }
        } else {
            TextField(placeholder, value: $value, format: .number)
        }
    }

    var body: some View {
        LLMiniSheetRow(title: title, subtitle: subtitle) {
            entry
                .accessibilityLabel(title)
                .textFieldStyle(.plain)
                .font(LLMiniType.metric)
                .foregroundStyle(LLMiniUI.textPrimary)
                .multilineTextAlignment(.trailing)
                .padding(.horizontal, 6)
                .padding(.vertical, 3)
                .frame(width: width)
                .background(
                    RoundedRectangle(cornerRadius: 5, style: .continuous)
                        .fill(LLMiniUI.subtleFill)
                        .overlay(
                            RoundedRectangle(cornerRadius: 5, style: .continuous)
                                .strokeBorder(LLMiniUI.hairline)
                        )
                )
        }
    }
}

/// Tabular read-out beside a slider. Fixed width so dragging cannot reflow the
/// row it sits in.
struct LLMiniValueChip: View {
    let text: String
    var width: CGFloat = 58

    var body: some View {
        Text(text)
            .font(LLMiniType.metric)
            .foregroundStyle(LLMiniUI.textPrimary)
            .lineLimit(1)
            .padding(.horizontal, 6)
            .padding(.vertical, 3)
            .frame(width: width, alignment: .trailing)
            .background(
                RoundedRectangle(cornerRadius: 5, style: .continuous)
                    .fill(LLMiniUI.subtleFill)
                    .overlay(
                        RoundedRectangle(cornerRadius: 5, style: .continuous)
                            .strokeBorder(LLMiniUI.hairline)
                    )
            )
    }
}

/// Footer strip: the sheet's scope stated as a fact on the left, the single
/// confirming action on the right.
struct LLMiniSheetFooter<Trailing: View>: View {
    let note: String
    @ViewBuilder var trailing: Trailing

    var body: some View {
        HStack(spacing: 10) {
            // The note says what cannot be undone: it wraps, it is never cut.
            Text(note)
                .font(LLMiniType.caption)
                .foregroundStyle(LLMiniUI.textTertiary)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
            HStack(spacing: 10) { trailing }
                .fixedSize()
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
        .background(LLMiniUI.surfaceRaised)
        .overlay(alignment: .top) {
            Rectangle().fill(LLMiniUI.divider).frame(height: 1)
        }
    }
}

/// The one accent-filled button a sheet is allowed: its default action.
struct LLMiniPrimaryButton: View {
    let title: String
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Text(title)
                .font(LLMiniType.controlStrong)
                .foregroundStyle(LLMiniUI.onAccent)
                .fixedSize(horizontal: true, vertical: false)
                .padding(.horizontal, 12)
                .frame(height: 24)
                .background(
                    RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm, style: .continuous)
                        .fill(LLMiniUI.accent)
                )
        }
        .buttonStyle(.plain)
    }
}

/// A neutral, non-committing control: Cancel, Browse…, Rescan, Apply.
struct LLMiniSecondaryButton: View {
    let title: String
    var isDestructive = false
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            Text(title)
                .font(LLMiniType.control)
                .foregroundStyle(isDestructive ? LLMiniUI.critical : LLMiniUI.textPrimary)
                .fixedSize(horizontal: true, vertical: false)
                .padding(.horizontal, 12)
                .frame(height: 24)
                .background(LLMiniModePillBackground(active: false))
        }
        .buttonStyle(.plain)
    }
}

/// The canvas segmented track: a 24 pt sunken rail with a neutral riser on the
/// selected item. AppKit's `.segmented` picker paints its selection in the
/// system accent, which would spend blue on a preference rather than on user
/// intent, so the control is drawn from tokens instead.
struct LLMiniSegmentedControl<Value: Hashable>: View {
    struct Item: Identifiable {
        let value: Value
        let title: String
        var systemImage: String?
        var isEnabled = true

        var id: Value { value }
    }

    @Binding var selection: Value
    let items: [Item]
    var height: CGFloat = 24

    var body: some View {
        HStack(spacing: 2) {
            ForEach(items) { item in
                let isSelected = item.value == selection

                Button {
                    selection = item.value
                } label: {
                    HStack(spacing: 4) {
                        if let systemImage = item.systemImage {
                            Image(systemName: systemImage)
                                .font(.system(size: 10, weight: .medium))
                                .symbolRenderingMode(.monochrome)
                        }
                        Text(item.title)
                            .font(LLMiniType.captionStrong)
                            .lineLimit(1)
                    }
                    .foregroundStyle(isSelected
                        ? LLMiniUI.textPrimary
                        : LLMiniUI.textSecondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .background(
                        RoundedRectangle(cornerRadius: LLMiniUI.Radius.xs, style: .continuous)
                            .fill(isSelected ? LLMiniUI.segmentSelected : Color.clear)
                            .shadow(
                                color: .black.opacity(isSelected ? 0.30 : 0),
                                radius: 1,
                                y: 1
                            )
                    )
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(!item.isEnabled)
                .llminiUnavailable(!item.isEnabled)
                .accessibilityAddTraits(isSelected ? [.isSelected] : [])
            }
        }
        .padding(2)
        .frame(height: height)
        .background(
            RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm, style: .continuous)
                .fill(LLMiniUI.subtleFill)
                .overlay(
                    RoundedRectangle(cornerRadius: LLMiniUI.Radius.sm, style: .continuous)
                        .strokeBorder(LLMiniUI.hairline)
                )
        )
    }
}

enum LLMiniModeControlMetrics {
    static let composerControlCount = 4
    static let width: CGFloat = 112
    static let minimumWidth: CGFloat = 88
    static let height = LLMiniUI.fieldHeight

    static func rowWidth(for count: Int, columnWidth: CGFloat) -> CGFloat {
        guard count > 0 else { return 0 }
        return CGFloat(count) * columnWidth + CGFloat(count - 1) * LLMiniUI.Space.md
    }

    static func columnWidth(availableWidth: CGFloat, count: Int) -> CGFloat {
        guard count > 0 else { return 0 }
        let available = (availableWidth - CGFloat(count - 1) * LLMiniUI.Space.md)
            / CGFloat(count)
        return min(width, max(minimumWidth, available))
    }
}

extension View {
    /// `.buttonStyle(.plain)` blocks the hit test when disabled but leaves the
    /// control at full strength, so an unavailable control reads as live and
    /// simply fails to respond. Dim it the way the canvas does.
    func llminiUnavailable(_ isUnavailable: Bool) -> some View {
        opacity(isUnavailable ? 0.42 : 1)
    }

    /// Sizes the control itself, not merely its label. Menu otherwise collapses
    /// to its intrinsic label width and breaks the equal-column layout.
    func llminiModeControlFrame(flexible: Bool = false) -> some View {
        frame(
            minWidth: flexible ? 0 : LLMiniModeControlMetrics.width,
            maxWidth: flexible ? .infinity : LLMiniModeControlMetrics.width
        )
        .frame(height: LLMiniModeControlMetrics.height)
    }
}

struct LLMiniModeChipLabel: View {
    let title: String
    let systemImage: String
    var showsChevron = false

    var body: some View {
        HStack(spacing: LLMiniUI.Space.sm) {
            Image(systemName: systemImage)
                .font(.system(size: 12, weight: .medium))
                .symbolRenderingMode(.monochrome)
                .frame(width: 14, height: 14)
            Text(title)
                .font(.system(size: 12, weight: .medium))
                .lineLimit(1)
            if showsChevron {
                Image(systemName: "chevron.down")
                    .font(.system(size: 8, weight: .bold))
                    .frame(width: 9, height: 14)
            }
        }
        .padding(.horizontal, 4)
        .frame(height: LLMiniModeControlMetrics.height)
        .layoutPriority(1)
    }
}

/// Native sliders retain keyboard focus, arrow-key steps and the system's
/// accessible slider role. A drag-only custom track loses those behaviors.
struct LLMiniSlider: View {
    @Binding var value: Double
    let range: ClosedRange<Double>
    let step: Double?

    var body: some View {
        Group {
            if let step { Slider(value: $value, in: range, step: step) }
            else { Slider(value: $value, in: range) }
        }
            .labelsHidden()
            .controlSize(.small)
            .tint(LLMiniUI.accent)
            .frame(height: 20)
    }
}

#if DEBUG
/// Passive counters; enabled only by model-free native layout tests.
final class ConversationRenderProbe: @unchecked Sendable {
    private static let shared = ConversationRenderProbe()
    private let lock = NSLock()
    private var active = false
    private var values: [String: Int] = [:]
    static var enabled: Bool {
        get { shared.lock.withLock { shared.active } }
        set { shared.lock.withLock { shared.active = newValue } }
    }
    static var counts: [String: Int] {
        get { shared.lock.withLock { shared.values } }
        set { shared.lock.withLock { shared.values = newValue } }
    }
    static func record(_ key: String) {
        shared.lock.withLock {
            if shared.active { shared.values[key, default: 0] += 1 }
        }
    }
}
#endif

extension View {
    func llminiPopoverWidth(_ width: CGFloat, minimum: CGFloat = 260) -> some View {
        frame(minWidth: minimum, idealWidth: width, maxWidth: width, alignment: .leading)
    }

    func llminiSheetSize(width: CGFloat, height: CGFloat? = nil) -> some View {
        llminiSheetSize(minWidth: width, idealWidth: width, maxWidth: width,
            minHeight: height, idealHeight: height, maxHeight: height)
    }

    func llminiSheetSize(minWidth: CGFloat, idealWidth: CGFloat, maxWidth: CGFloat? = nil,
                         minHeight: CGFloat? = nil, idealHeight: CGFloat? = nil, maxHeight: CGFloat? = nil) -> some View {
        modifier(LLMiniScreenBoundSheet(minimum: CGSize(width: minWidth, height: minHeight ?? 0),
            ideal: CGSize(width: idealWidth, height: idealHeight ?? 0),
            maximum: CGSize(width: maxWidth ?? .greatestFiniteMagnitude, height: maxHeight ?? .greatestFiniteMagnitude)))
    }
}

private struct LLMiniScreenBoundSheet: ViewModifier {
    let minimum: CGSize
    let ideal: CGSize
    let maximum: CGSize
    @State private var workArea = NSScreen.main?.visibleFrame.size

    func body(content: Content) -> some View {
        let width = workArea.map { max(1, $0.width - 16) } ?? maximum.width
        let height = workArea.map { max(1, $0.height - 16) } ?? maximum.height
        content.frame(minWidth: min(minimum.width, width), idealWidth: min(ideal.width, width),
            maxWidth: min(maximum.width, width), minHeight: minimum.height > 0 ? min(minimum.height, height) : nil,
            idealHeight: ideal.height > 0 ? min(ideal.height, height) : nil, maxHeight: min(maximum.height, height),
            alignment: .topLeading)
            .background {
                SheetWorkAreaReader { size in
                    if workArea != size { workArea = size }
                }
                .allowsHitTesting(false)
                .accessibilityHidden(true)
            }
    }
}

/// A sheet follows its parent window's screen, including after the window moves.
private struct SheetWorkAreaReader: NSViewRepresentable {
    var update: (CGSize?) -> Void

    func makeNSView(context: Context) -> Reader { Reader() }
    func updateNSView(_ view: Reader, context: Context) { view.update = update; view.publish() }

    final class Reader: NSView {
        var update: ((CGSize?) -> Void)?
        private var lastSize: CGSize?

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            NotificationCenter.default.removeObserver(self)
            guard let window else { return }
            let owner = window.sheetParent ?? window
            NotificationCenter.default.addObserver(self, selector: #selector(screenChanged),
                name: NSWindow.didChangeScreenNotification, object: owner)
            NotificationCenter.default.addObserver(self, selector: #selector(screenChanged),
                name: NSApplication.didChangeScreenParametersNotification, object: nil)
            publish()
        }

        @objc private func screenChanged() { publish() }

        func publish() {
            guard let window, let value = (window.sheetParent?.screen ?? window.screen)?.visibleFrame.size,
                  value != lastSize else { return }
            lastSize = value
            DispatchQueue.main.async { [weak self] in self?.update?(value) }
        }
    }
}
