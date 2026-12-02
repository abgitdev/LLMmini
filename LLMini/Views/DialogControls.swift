import AppKit
import SwiftUI

/// Controls of the dialog canvas (Scheduled tasks). A dialog is one raised
/// panel divided by hairlines. Inputs are wells, one step below the panel;
/// buttons are borderless grey fills; the confirming button is text-colour on
/// the panel. Nothing here is blue: blue marks only a model that is working.
enum LLMiniDialog {
    static let controlHeight: CGFloat = 32
    static let controlRadius: CGFloat = 8
    static let labelWidth: CGFloat = 84
    static let labelSpacing: CGFloat = 12
    /// Leading inset of a dialog's content, from the canvas.
    static let inset: CGFloat = 24

    /// The canvas states text as a size and a line height (1.5, or 1.45 for
    /// hints). AppKit's own line is shorter, so the difference is added
    /// around and between the lines.
    static func extraLeading(size: CGFloat, lineHeight: CGFloat) -> CGFloat {
        let font = NSFont.systemFont(ofSize: size)
        let natural = (font.ascender - font.descender + font.leading).rounded(.up)
        return max(0, (size * lineHeight).rounded(.toNearestOrAwayFromZero) - natural)
    }
}

/// Text of the dialog canvas. It states sizes the shared semantic scale
/// (`LLMiniType`) does not have: 15 for a dialog title, 14 for its sentence
/// and a row heading, 13.5 for field values, 12.5 for hints and facts, and 16
/// for a row's time. 13 is `LLMiniType.body`, `control` and `bodyStrong`.
enum LLMiniDialogType {
    static let title = Font.system(.title3, design: .default, weight: .semibold)
    static let sentence = Font.system(size: 14)
    static let heading = Font.system(size: 14, weight: .medium)
    static let field = Font.system(size: 13.5)
    static let fieldStrong = Font.system(size: 13.5, weight: .medium)
    static let hint = Font.system(size: 12.5)
    static let time = Font.system(size: 16, weight: .medium).monospacedDigit()
}

extension View {
    /// Gives text the line height the canvas states for its size.
    func llminiDialogLeading(size: CGFloat, lineHeight: CGFloat = 1.5) -> some View {
        let extra = LLMiniDialog.extraLeading(size: size, lineHeight: lineHeight)
        return lineSpacing(extra).padding(.vertical, extra / 2)
    }

    /// The well behind a dialog input. A field being typed in shows it with
    /// a stronger grey line, not with the system's blue ring.
    func llminiDialogWell(radius: CGFloat = LLMiniDialog.controlRadius, isFocused: Bool = false) -> some View {
        background(
            RoundedRectangle(cornerRadius: radius, style: .continuous)
                .fill(LLMiniUI.well)
                .overlay(
                    RoundedRectangle(cornerRadius: radius, style: .continuous)
                        .strokeBorder(isFocused ? LLMiniUI.outline : LLMiniUI.line, lineWidth: 1)
                )
        )
    }
}

/// The line icons of the dialog canvas, drawn from its own paths on a
/// 16-unit grid so they match it at any size.
struct LLMiniDialogIcon: View {
    enum Glyph {
        case plus, pencil, more, pause, close, checklist, calendar, clock, chevrons, folder, warning
    }

    let glyph: Glyph
    var size: CGFloat = 12

    init(_ glyph: Glyph, size: CGFloat = 12) {
        self.glyph = glyph
        self.size = size
    }

    var body: some View {
        Outline(glyph: glyph)
            .frame(width: size, height: size)
            .accessibilityHidden(true)
    }

    /// Stroke width on the 16-unit grid, as the canvas states it per icon.
    private static func weight(_ glyph: Glyph) -> CGFloat {
        switch glyph {
        case .plus, .close, .chevrons: 1.6
        case .pencil, .checklist, .warning: 1.4
        case .calendar, .clock, .folder: 1.3
        case .more, .pause: 0
        }
    }

    private struct Outline: View {
        let glyph: Glyph

        var body: some View {
            GeometryReader { proxy in
                let scale = min(proxy.size.width, proxy.size.height) / 16
                let path = LLMiniDialogIcon.path(glyph).applying(CGAffineTransform(scaleX: scale, y: scale))
                if LLMiniDialogIcon.weight(glyph) == 0 {
                    path.fill()
                } else {
                    path.stroke(style: StrokeStyle(lineWidth: LLMiniDialogIcon.weight(glyph) * scale,
                                                   lineCap: .round, lineJoin: .round))
                }
            }
        }
    }

    private static func path(_ glyph: Glyph) -> Path {
        var path = Path()
        func line(_ points: [(CGFloat, CGFloat)], closed: Bool = false) {
            guard let first = points.first else { return }
            path.move(to: CGPoint(x: first.0, y: first.1))
            for point in points.dropFirst() { path.addLine(to: CGPoint(x: point.0, y: point.1)) }
            if closed { path.closeSubpath() }
        }
        switch glyph {
        case .plus:
            line([(8, 3), (8, 13)]); line([(3, 8), (13, 8)])
        case .pencil:
            line([(10.5, 2.5), (13.5, 5.5), (6, 13), (3, 13), (3, 10)], closed: true)
        case .more:
            for x in [3.5, 8, 12.5] as [CGFloat] {
                path.addEllipse(in: CGRect(x: x - 1.2, y: 8 - 1.2, width: 2.4, height: 2.4))
            }
        case .pause:
            // Two bars of the canvas's 12-unit glyph, on the 16-unit grid.
            for x in [2.2, 7.2] as [CGFloat] {
                path.addRoundedRect(in: CGRect(x: x * 16 / 12, y: 1.5 * 16 / 12, width: 2.6 * 16 / 12, height: 9 * 16 / 12),
                                    cornerSize: CGSize(width: 0.8 * 16 / 12, height: 0.8 * 16 / 12))
            }
        case .close:
            line([(4, 4), (12, 12)]); line([(12, 4), (4, 12)])
        case .checklist:
            line([(2.5, 4.5), (3.7, 5.7), (5.7, 3.5)]); line([(2.5, 10.5), (3.7, 11.7), (5.7, 9.5)])
            line([(8, 4.5), (13.5, 4.5)]); line([(8, 10.5), (13.5, 10.5)])
        case .calendar:
            path.addRoundedRect(in: CGRect(x: 2.5, y: 3.5, width: 11, height: 10), cornerSize: CGSize(width: 1.5, height: 1.5))
            line([(2.5, 6.5), (13.5, 6.5)]); line([(5.5, 2), (5.5, 5)]); line([(10.5, 2), (10.5, 5)])
        case .clock:
            path.addEllipse(in: CGRect(x: 8 - 5.8, y: 8 - 5.8, width: 11.6, height: 11.6))
            line([(8, 4.8), (8, 8), (10.2, 9.4)])
        case .chevrons:
            line([(5, 6), (8, 3), (11, 6)]); line([(5, 10), (8, 13), (11, 10)])
        case .folder:
            path.move(to: CGPoint(x: 2, y: 4.5))
            path.addArc(tangent1End: CGPoint(x: 2, y: 3.5), tangent2End: CGPoint(x: 3, y: 3.5), radius: 1)
            path.addLine(to: CGPoint(x: 6, y: 3.5))
            path.addLine(to: CGPoint(x: 7.5, y: 5))
            path.addLine(to: CGPoint(x: 13, y: 5))
            path.addArc(tangent1End: CGPoint(x: 14, y: 5), tangent2End: CGPoint(x: 14, y: 6), radius: 1)
            path.addLine(to: CGPoint(x: 14, y: 12))
            path.addArc(tangent1End: CGPoint(x: 14, y: 13), tangent2End: CGPoint(x: 13, y: 13), radius: 1)
            path.addLine(to: CGPoint(x: 3, y: 13))
            path.addArc(tangent1End: CGPoint(x: 2, y: 13), tangent2End: CGPoint(x: 2, y: 12), radius: 1)
            path.closeSubpath()
        case .warning:
            line([(8, 2.5), (14, 13), (2, 13)], closed: true)
            line([(8, 7), (8, 10)]); line([(8, 11.8), (8, 12)])
        }
        return path
    }
}

/// A hairline between the parts of a dialog.
struct LLMiniDialogDivider: View {
    var body: some View {
        Rectangle().fill(LLMiniUI.line).frame(height: 1).accessibilityHidden(true)
    }
}

/// Dialog title, the object it is about, and one trailing control.
struct LLMiniDialogHeader<Trailing: View>: View {
    let title: String
    var scope: String? = nil
    var trailingInset: CGFloat = 14
    @ViewBuilder var trailing: Trailing

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            Text(title)
                .font(LLMiniDialogType.title)
                .foregroundStyle(LLMiniUI.ink)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .accessibilityAddTraits(.isHeader)
            if let scope, !scope.isEmpty {
                Text(scope)
                    .font(LLMiniType.body)
                    .foregroundStyle(LLMiniUI.inkQuiet)
                    .lineLimit(1)
                    .truncationMode(.tail)
            }
            Spacer(minLength: 12)
            trailing
        }
        .frame(minHeight: 30)
        .padding(.leading, LLMiniDialog.inset)
        .padding(.trailing, trailingInset)
        .padding(.vertical, 14)
    }
}

/// A dialog button: a grey fill without a border, or the one confirming
/// button, drawn in the text colour.
struct LLMiniDialogButtonStyle: ButtonStyle {
    enum Kind { case primary, secondary, quiet, destructive }

    var kind: Kind = .secondary
    var height: CGFloat = LLMiniDialog.controlHeight
    var horizontalPadding: CGFloat = 16
    var radius: CGFloat = LLMiniDialog.controlRadius
    var font: Font = LLMiniDialogType.field

    /// Schedule, Save changes, Done.
    static let confirm = Self(kind: .primary, horizontalPadding: 18, font: LLMiniDialogType.fieldStrong)
    /// Cancel.
    static let cancel = Self(kind: .secondary, horizontalPadding: 16)
    /// Delete task.
    static let delete = Self(kind: .destructive, horizontalPadding: 12)
    /// Change…, Review requirements, New task.
    static let inline = Self(kind: .secondary, height: 30, horizontalPadding: 12, font: LLMiniType.body)
    /// A control beside a 32 pt well.
    static let beside = Self(kind: .secondary, horizontalPadding: 12, font: LLMiniType.body)
    /// Run now, Edit: an action in a list row.
    static let row = Self(kind: .secondary, height: 28, horizontalPadding: 10, radius: 7, font: LLMiniType.body)

    func makeBody(configuration: Configuration) -> some View {
        Face(style: self, configuration: configuration)
    }

    private struct Face: View {
        let style: LLMiniDialogButtonStyle
        let configuration: ButtonStyleConfiguration
        @Environment(\.isEnabled) private var isEnabled

        var body: some View {
            configuration.label
                .font(style.font)
                .foregroundStyle(foreground)
                .lineLimit(1)
                .fixedSize(horizontal: true, vertical: false)
                .padding(.horizontal, style.horizontalPadding)
                .frame(height: style.height)
                .background(
                    RoundedRectangle(cornerRadius: style.radius, style: .continuous).fill(fill)
                )
                .contentShape(RoundedRectangle(cornerRadius: style.radius, style: .continuous))
                .opacity(isEnabled ? (configuration.isPressed ? 0.72 : 1) : 0.45)
        }

        private var foreground: Color {
            switch style.kind {
            case .primary: LLMiniUI.raised
            case .secondary, .quiet: LLMiniUI.ink
            case .destructive: LLMiniUI.danger
            }
        }

        private var fill: Color {
            switch style.kind {
            case .primary: LLMiniUI.ink
            case .secondary: LLMiniUI.line
            case .quiet, .destructive: .clear
            }
        }
    }
}

/// A square button with one symbol and no fill: Close, Remove folder, More.
struct LLMiniDialogIconButtonStyle: ButtonStyle {
    var size: CGFloat = 30
    var radius: CGFloat = LLMiniDialog.controlRadius

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .foregroundStyle(LLMiniUI.inkMuted)
            .frame(width: size, height: size)
            .background(
                RoundedRectangle(cornerRadius: radius, style: .continuous)
                    .fill(configuration.isPressed ? LLMiniUI.line : Color.clear)
            )
            .contentShape(RoundedRectangle(cornerRadius: radius, style: .continuous))
    }
}

/// A label in the fixed left column and its control.
struct LLMiniDialogRow<Control: View>: View {
    let label: String
    @ViewBuilder var control: Control

    var body: some View {
        HStack(alignment: .center, spacing: LLMiniDialog.labelSpacing) {
            Text(label)
                .font(LLMiniType.body)
                .foregroundStyle(LLMiniUI.inkMuted)
                .lineLimit(2)
                .minimumScaleFactor(0.85)
                .multilineTextAlignment(.leading)
                .frame(width: LLMiniDialog.labelWidth, alignment: .leading)
            control.frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(minHeight: LLMiniDialog.controlHeight)
    }
}

// MARK: - Menus

/// One line of a native menu opened from a custom-drawn control.
struct LLMiniMenuItem {
    var title = ""
    /// A quieter second line under the title.
    var subtitle: String?
    var isOn = false
    var isEnabled = true
    var isSeparator = false
    var identifier: String?
    var action: @MainActor () -> Void = {}

    static var separator: LLMiniMenuItem { LLMiniMenuItem(isSeparator: true) }
}

/// Opens a native menu under the view it is anchored to. The control is drawn
/// from tokens, while the list keeps the system's keyboard and VoiceOver
/// behaviour.
@MainActor
final class LLMiniMenuPresenter {
    fileprivate weak var anchor: NSView?

    func menu(for items: [LLMiniMenuItem]) -> NSMenu {
        let menu = NSMenu()
        menu.autoenablesItems = false
        for item in items {
            if item.isSeparator {
                menu.addItem(.separator())
                continue
            }
            let target = LLMiniMenuTarget(item.action)
            let entry = NSMenuItem(title: item.title, action: #selector(LLMiniMenuTarget.invoke), keyEquivalent: "")
            entry.target = target
            // The menu item owns its target for as long as the menu lives.
            entry.representedObject = target
            entry.state = item.isOn ? .on : .off
            entry.isEnabled = item.isEnabled
            if let subtitle = item.subtitle, !subtitle.isEmpty { entry.subtitle = subtitle }
            if let identifier = item.identifier {
                entry.identifier = NSUserInterfaceItemIdentifier(identifier)
            }
            menu.addItem(entry)
        }
        return menu
    }

    func present(_ items: [LLMiniMenuItem]) {
        guard let anchor, anchor.window != nil else { return }
        let menu = menu(for: items)
        menu.minimumWidth = anchor.bounds.width
        menu.popUp(positioning: nil, at: NSPoint(x: 0, y: anchor.bounds.maxY + 4), in: anchor)
    }
}

@MainActor
private final class LLMiniMenuTarget: NSObject {
    private let action: @MainActor () -> Void
    init(_ action: @escaping @MainActor () -> Void) { self.action = action }
    @objc func invoke() { action() }
}

private struct LLMiniMenuAnchor: NSViewRepresentable {
    let presenter: LLMiniMenuPresenter

    final class Anchor: NSView {
        override var isFlipped: Bool { true }
        override func hitTest(_ point: NSPoint) -> NSView? { nil }
    }

    func makeNSView(context: Context) -> Anchor {
        let view = Anchor()
        presenter.anchor = view
        return view
    }

    func updateNSView(_ view: Anchor, context: Context) { presenter.anchor = view }
}

extension View {
    /// Anchors a native menu to this view; `presenter.present` opens it.
    func llminiMenuAnchor(_ presenter: LLMiniMenuPresenter) -> some View {
        background(LLMiniMenuAnchor(presenter: presenter).accessibilityHidden(true))
    }
}

/// A pop-up drawn as a well: its value, and the two chevrons that say more
/// values exist.
struct LLMiniDialogSelect<Value: Hashable>: View {
    struct Option: Identifiable {
        let value: Value
        let title: String
        /// A quieter fact after the title: a model's runtime.
        var detail: String?
        /// A second line in the menu: what the choice means, or why it is
        /// unavailable.
        var subtitle: String?
        var isEnabled = true

        var id: Value { value }
    }

    /// What VoiceOver calls the control; the value follows it.
    let label: String
    @Binding var selection: Value
    let options: [Option]
    var icon: LLMiniDialogIcon.Glyph?
    /// Shown when the selection is none of the options.
    var placeholder = ""

    @State private var presenter = LLMiniMenuPresenter()
    @Environment(\.isEnabled) private var isEnabled

    private var current: Option? { options.first { $0.value == selection } }

    var body: some View {
        Button {
            presenter.present(Self.menuItems(options, selection: selection) { selection = $0 })
        } label: {
            HStack(spacing: 8) {
                if let icon {
                    LLMiniDialogIcon(icon, size: 13).foregroundStyle(LLMiniUI.inkMuted)
                }
                valueText
                    .font(LLMiniDialogType.field)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .frame(maxWidth: .infinity, alignment: .leading)
                LLMiniDialogIcon(.chevrons, size: 11).foregroundStyle(LLMiniUI.inkQuiet)
            }
            .padding(.leading, 12)
            .padding(.trailing, 10)
            .frame(height: LLMiniDialog.controlHeight)
            .llminiDialogWell()
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .llminiMenuAnchor(presenter)
        .llminiUnavailable(!isEnabled)
        .accessibilityLabel(label)
        .accessibilityValue(current?.title ?? placeholder)
    }

    private var valueText: Text {
        guard let current else { return Text(placeholder).foregroundStyle(LLMiniUI.inkQuiet) }
        let title = Text(current.title).foregroundStyle(LLMiniUI.ink)
        guard let detail = current.detail, !detail.isEmpty else { return title }
        return title + Text(verbatim: " · " + detail).foregroundStyle(LLMiniUI.inkQuiet)
    }

    static func menuItems(_ options: [Option], selection: Value,
                          choose: @escaping @MainActor (Value) -> Void) -> [LLMiniMenuItem] {
        options.map { option in
            LLMiniMenuItem(
                title: option.detail.map { option.title + " · " + $0 } ?? option.title,
                subtitle: option.subtitle,
                isOn: option.value == selection,
                isEnabled: option.isEnabled,
                action: { choose(option.value) }
            )
        }
    }
}

/// A well that opens something else: the date, the time.
struct LLMiniDialogValueButton: View {
    let label: String
    let value: String
    let icon: LLMiniDialogIcon.Glyph
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                LLMiniDialogIcon(icon, size: 14).foregroundStyle(LLMiniUI.inkQuiet)
                Text(value)
                    .font(LLMiniDialogType.field)
                    .monospacedDigit()
                    .foregroundStyle(LLMiniUI.ink)
                    .lineLimit(1)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .padding(.horizontal, 12)
            .frame(height: LLMiniDialog.controlHeight)
            .llminiDialogWell()
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(label)
        .accessibilityValue(value)
    }
}

/// Two or three choices in one well; the chosen one is a neutral riser.
struct LLMiniDialogSegmented<Value: Hashable>: View {
    struct Item: Identifiable {
        let value: Value
        let title: String
        /// Share of the width, as on the canvas: a longer title gets more.
        var weight: CGFloat = 1
        var isEnabled = true

        var id: Value { value }
    }

    let label: String
    @Binding var selection: Value
    let items: [Item]

    @Environment(\.colorScheme) private var colorScheme

    var body: some View {
        WeightedRow {
            ForEach(items) { item in
                let isSelected = item.value == selection
                Button {
                    selection = item.value
                } label: {
                    Text(item.title)
                        .font(LLMiniType.body)
                        .foregroundStyle(isSelected ? LLMiniUI.ink : LLMiniUI.inkMuted)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                        .padding(.horizontal, 8)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                        .background(
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .fill(isSelected ? LLMiniUI.wellSelected : Color.clear)
                                .shadow(
                                    color: .black.opacity(isSelected ? (colorScheme == .dark ? 0.4 : 0.14) : 0),
                                    radius: 1, y: 1
                                )
                        )
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .disabled(!item.isEnabled)
                .llminiUnavailable(!item.isEnabled)
                .layoutValue(key: SegmentWeight.self, value: item.weight)
                .accessibilityAddTraits(isSelected ? [.isSelected] : [])
            }
        }
        .padding(2)
        .frame(height: LLMiniDialog.controlHeight)
        .llminiDialogWell()
        .accessibilityElement(children: .contain)
        .accessibilityLabel(label)
    }

    private struct SegmentWeight: LayoutValueKey {
        static var defaultValue: CGFloat { 1 }
    }

    /// Divides the width by weight, like the canvas's flex row.
    private struct WeightedRow: Layout {
        func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
            let ideal = subviews.map { $0.sizeThatFits(.unspecified) }
            return CGSize(
                width: proposal.width ?? ideal.reduce(0) { $0 + $1.width },
                height: proposal.height ?? (ideal.map(\.height).max() ?? 0)
            )
        }

        func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
            let total = max(subviews.reduce(0) { $0 + $1[SegmentWeight.self] }, 0.001)
            var x = bounds.minX
            for subview in subviews {
                let width = bounds.width * subview[SegmentWeight.self] / total
                subview.place(at: CGPoint(x: x, y: bounds.minY), anchor: .topLeading,
                              proposal: ProposedViewSize(width: width, height: bounds.height))
                x += width
            }
        }
    }
}

/// The canvas switch: text-colour when on, with the panel's colour as knob.
struct LLMiniDialogSwitchStyle: ToggleStyle {
    func makeBody(configuration: Configuration) -> some View {
        Face(configuration: configuration)
    }

    private struct Face: View {
        let configuration: ToggleStyleConfiguration
        @Environment(\.isEnabled) private var isEnabled
        @Environment(\.accessibilityReduceMotion) private var reduceMotion

        var body: some View {
            HStack(alignment: .center, spacing: 12) {
                Button {
                    configuration.isOn.toggle()
                } label: {
                    // The border of a switch that is off is the capsule
                    // itself with the track one point inside it: a stroked
                    // capsule this small draws flat ends.
                    Capsule()
                        .fill(configuration.isOn ? LLMiniUI.ink : LLMiniUI.outline)
                        .overlay {
                            if !configuration.isOn { Capsule().fill(LLMiniUI.track).padding(1) }
                        }
                        .frame(width: 34, height: 20)
                        .overlay(alignment: configuration.isOn ? .trailing : .leading) {
                            Circle()
                                .fill(configuration.isOn ? LLMiniUI.raised : LLMiniUI.knob)
                                .frame(width: 16, height: 16)
                                .padding(2)
                        }
                        .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .accessibilityHidden(true)
                .animation(reduceMotion ? nil : .easeOut(duration: 0.15), value: configuration.isOn)
                configuration.label
            }
            .llminiUnavailable(!isEnabled)
            .accessibilityElement(children: .combine)
            .accessibilityAddTraits(.isToggle)
            .accessibilityValue(configuration.isOn ? String(localized: "On") : String(localized: "Off"))
            .accessibilityAction { configuration.isOn.toggle() }
        }
    }
}
