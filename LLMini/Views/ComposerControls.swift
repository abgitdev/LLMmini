import SwiftUI

// MARK: - Composer controls

/// What a control of the composer's row is. The row reads it to decide which
/// control gives way first; a label reads it to know the forms it can take.
enum ComposerControlRole: String, Equatable, Sendable {
    case add, mode, roles, access, app, project, reasoning, context, model, actions, other

    /// The identifiers `ComposerControlItem`s are made with.
    init(itemID: String) {
        switch itemID {
        case "mode": self = .mode
        case "roles": self = .roles
        case "access": self = .access
        case "app": self = .app
        case "project": self = .project
        case "thinking": self = .reasoning
        case "model": self = .model
        default: self = .other
        }
    }
}

private struct ComposerControlRoleKey: EnvironmentKey {
    static let defaultValue = ComposerControlRole.other
}

extension EnvironmentValues {
    var composerControlRole: ComposerControlRole {
        get { self[ComposerControlRoleKey.self] }
        set { self[ComposerControlRoleKey.self] = newValue }
    }
}

/// A composer control is a word that opens a menu: no pill, no outline, no
/// colour. It brightens under the pointer.
///
/// The label takes the widest of its forms that fits the width it is given,
/// so the composer's row can ask it to give way (`ComposerRowLayout`):
/// - a project or an allowed app shortens its name, then keeps its icon alone;
/// - reasoning drops its limit ("Medium · 4K" becomes "Medium"), then leaves
///   the row: the model's menu has the same control;
/// - access drops what follows " · ", then keeps the warning triangle alone;
/// - any other word is cut at its end, as the last resort.
struct ComposerTextControlLabel: View {
    let title: String
    var systemImage: String? = nil
    var isEmphasized = false
    /// The same thing in fewer words ("Medium" for "Medium · 4K").
    var compactTitle: String? = nil
    @Environment(\.isEnabled) private var isEnabled
    @Environment(\.composerControlRole) private var role
    @State private var hovering = false

    /// One form of the label.
    enum Form: Equatable {
        /// The icon and these words, whole.
        case words(String)
        /// The icon and these words, cut at the end to the given room, never
        /// below `minimum` points of text.
        case shortened(String, minimum: CGFloat)
        case iconOnly
        /// No room is taken at all.
        case hidden
    }

    /// The forms a label takes as its room shrinks, widest first. The last
    /// one is what remains when nothing fits.
    static func forms(role: ComposerControlRole, title: String, compactTitle: String?, hasIcon: Bool) -> [Form] {
        var short = compactTitle
        if short == nil, role == .access, let separator = title.range(of: " · ") {
            short = String(title[..<separator.lowerBound])
        }
        if short == title || short?.isEmpty == true { short = nil }
        var forms: [Form] = [.words(title)]
        switch role {
        case .project, .app:
            forms.append(.shortened(title, minimum: ComposerControlMetrics.minimumNameWidth))
            if hasIcon { forms.append(.iconOnly) }
        case .reasoning:
            if let short { forms.append(.words(short)) }
            forms.append(.hidden)
        case .access:
            if let short { forms.append(.words(short)) }
            forms.append(hasIcon ? .iconOnly : .shortened(short ?? title, minimum: ComposerControlMetrics.minimumWordWidth))
        case .add, .mode, .roles, .context, .model, .actions, .other:
            forms.append(.shortened(short ?? title, minimum: ComposerControlMetrics.minimumWordWidth))
        }
        return forms
    }

    var body: some View {
        let forms = Self.forms(role: role, title: title, compactTitle: compactTitle, hasIcon: systemImage != nil)
        ViewThatFits(in: .horizontal) {
            ForEach(Array(forms.enumerated()), id: \.offset) { form($0.element) }
        }
        .font(LLMiniType.body)
        .foregroundStyle(isEmphasized || (hovering && isEnabled) ? LLMiniUI.textPrimary : LLMiniUI.textSecondary)
        .frame(minHeight: ComposerControlMetrics.height)
        .contentShape(Rectangle())
        .onHover { hovering = $0 }
    }

    @ViewBuilder
    private func form(_ form: Form) -> some View {
        switch form {
        case .hidden:
            Color.clear.frame(width: 0, height: 0)
        case .iconOnly:
            // The icon now stands for the words. A menu whose label has
            // nothing to read is not offered to VoiceOver at all.
            icon(standsForWords: true)
        case .words(let words):
            HStack(spacing: ComposerControlMetrics.iconSpacing) {
                icon()
                Text(verbatim: words).lineLimit(1).fixedSize()
            }
        case .shortened(let words, let minimum):
            HStack(spacing: ComposerControlMetrics.iconSpacing) {
                icon()
                // The small ideal width is what lets this form be chosen for
                // any room between `minimum` and the whole words.
                Text(verbatim: words).lineLimit(1).truncationMode(.tail)
                    .frame(minWidth: minimum, idealWidth: minimum, maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    @ViewBuilder
    private func icon(standsForWords: Bool = false) -> some View {
        if let systemImage {
            Image(systemName: systemImage)
                .font(.system(size: 11, weight: .regular))
                .accessibilityLabel(Text(verbatim: title))
                .accessibilityHidden(!standsForWords)
        }
    }
}

enum ComposerControlMetrics {
    static let height: CGFloat = 28
    static let spacing: CGFloat = 12
    /// Between the controls once their short forms are not enough.
    static let tightSpacing: CGFloat = 8
    static let rowSpacing: CGFloat = 2
    /// Round Send and Stop.
    static let actionSize: CGFloat = 30
    /// Between a label's icon and its words.
    static let iconSpacing: CGFloat = 5
    /// A project's or an app's name is cut no shorter than this; with less
    /// room the icon stays alone.
    static let minimumNameWidth: CGFloat = 40
    /// What is left of a word that is cut as the last resort.
    static let minimumWordWidth: CGFloat = 12
    /// A long access level is cut no shorter than this while other labels
    /// can still give way.
    static let minimumPhraseWidth: CGFloat = 60
    /// A model's name is cut in the middle no shorter than this; with less
    /// room its state mark stays alone.
    static let minimumModelNameWidth: CGFloat = 56
    /// Enough of a model's name to tell it from its neighbours (about 15
    /// characters): reasoning and the context reading leave the row before
    /// the name is cut below this.
    static let readableModelNameWidth: CGFloat = 110
    /// Between the model's state mark and its name.
    static let modelMarkSpacing: CGFloat = 6
    /// The model's mark, name and quantization are never wider than this: a
    /// longer name is cut in the middle even in a wide row.
    static let maximumModelWidth: CGFloat = 320
}

/// A quiet 28 pt icon button of the composer and the run line.
struct ComposerIconButtonLabel: View {
    let systemImage: String
    var size: CGFloat = 13
    @Environment(\.isEnabled) private var isEnabled
    @State private var hovering = false

    var body: some View {
        Image(systemName: systemImage)
            .font(.system(size: size, weight: .regular))
            .foregroundStyle(hovering && isEnabled ? LLMiniUI.textPrimary : LLMiniUI.textSecondary)
            .frame(width: ComposerControlMetrics.height, height: ComposerControlMetrics.height)
            .contentShape(Rectangle())
            .onHover { hovering = $0 }
    }
}

/// One control of the composer's row, with a stable identity.
struct ComposerControlItem: Identifiable {
    let id: String
    let view: AnyView

    init<Content: View>(_ id: String, _ view: Content) {
        self.id = id
        self.view = AnyView(view)
    }
}

private struct ComposerTrailingKey: LayoutValueKey {
    static let defaultValue = false
}

private struct ComposerRoleLayoutKey: LayoutValueKey {
    static let defaultValue = ComposerControlRole.other
}

extension View {
    /// This control and those after it on the same row sit at the trailing edge.
    func composerTrailing(_ trailing: Bool = true) -> some View {
        layoutValue(key: ComposerTrailingKey.self, value: trailing)
    }

    /// Names a control of the composer's row, for the row and for the labels inside the control.
    func composerControlRole(_ role: ComposerControlRole) -> some View {
        environment(\.composerControlRole, role)
            .layoutValue(key: ComposerRoleLayoutKey.self, value: role)
    }
}

/// Offers its one subview no more than `maximum` points of width and takes
/// exactly what the subview takes, so a label under it never reports room it
/// does not fill.
struct ComposerWidthLimit: Layout {
    var maximum: CGFloat

    private func limited(_ proposal: ProposedViewSize) -> ProposedViewSize {
        .init(width: min(proposal.width ?? maximum, maximum), height: proposal.height)
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        subviews.first?.sizeThatFits(limited(proposal)) ?? .zero
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        subviews.first?.place(at: bounds.origin, proposal: limited(.init(width: bounds.width, height: bounds.height)))
    }
}

/// The composer's controls in one row, at every width.
///
/// While there is room every control has its whole label, and what is left
/// over separates the leading controls from the trailing ones. The model's
/// name is whole up to `maximumModelWidth`; a longer one is cut in the middle.
/// When the row is too narrow the controls give way one step at a time, in
/// this order, and stop as soon as the row fits:
///
///  1. the project's name is cut at its end, then only the folder icon stays;
///  2. the allowed app's name does the same;
///  3. reasoning drops its limit ("Medium · 4K" becomes "Medium");
///  4. the context reading drops the limit ("8.4K / 128K" becomes "8.4K");
///  5. access drops "· No commands"; then its words go and the warning
///     triangle stays, or, without a triangle, they are cut at the end
///     (never below `minimumPhraseWidth` at this step);
///  6. the model loses its quantization and its name is cut in the middle,
///     as long as `readableModelNameWidth` of it stays;
///  7. the space between the controls goes from 12 pt to 8 pt;
///  8. reasoning leaves the row (the model's menu has the same control);
///  9. the context reading leaves the row (the toolbar's details menu has it);
/// 10. the model's name is cut further, down to `minimumModelNameWidth`;
/// 11. the model keeps its state mark alone (the name is its tooltip);
/// 12. what remains (Roles, access without a triangle, the mode) is cut at its end.
///
/// What the last step leaves over goes back: to the model's name first, and
/// then the context reading and reasoning return if they fit. The add
/// button, Send, Stop and the queue button never change. Nothing wraps, and
/// no control is laid over another.
struct ComposerRowLayout: Layout {
    /// Offered to a control beyond its width, so that rounding inside the
    /// control never drops it to a shorter form.
    static let proposalSlack: CGFloat = 0.25

    struct Item: Equatable {
        var role: ComposerControlRole
        /// The control with its whole label.
        var ideal: CGFloat
        /// The control in its smallest form; zero when it can leave the row.
        var minimum: CGFloat
        var isTrailing = false
    }

    struct Arrangement: Equatable {
        /// One width per control; zero for a control that is not shown.
        var widths: [CGFloat]
        var spacing: CGFloat

        var occupied: CGFloat {
            let shown = widths.filter { $0 > 0 }
            return shown.reduce(0, +) + spacing * CGFloat(max(0, shown.count - 1))
        }
    }

    /// How far a control is squeezed in one step.
    enum Floor: Equatable {
        /// The model keeps its mark and `readableModelNameWidth` of its name.
        case readableName
        /// The model keeps its mark and `minimumModelNameWidth` of its name.
        case shortName
        /// Words keep `minimumPhraseWidth`.
        case phrase
        /// The control's smallest form.
        case smallest
    }

    enum Step: Equatable {
        /// The control gives up what the row is missing, no further than the floor.
        case squeeze(ComposerControlRole, Floor)
        /// The control takes its next shorter form, if it has one that still shows something.
        case shorten(ComposerControlRole)
        /// The space between the controls becomes `tightSpacing`.
        case tighten
        /// The control leaves the row, if it can.
        case hide(ComposerControlRole)
    }

    /// The order in which the controls give way. See the type's description.
    static let steps: [Step] = [
        .squeeze(.project, .smallest),
        .squeeze(.app, .smallest),
        .shorten(.reasoning),
        .shorten(.context),
        .shorten(.access),
        .squeeze(.access, .phrase),
        .squeeze(.model, .readableName),
        .tighten,
        .hide(.reasoning),
        .hide(.context),
        .squeeze(.model, .shortName),
        .squeeze(.model, .smallest),
        .squeeze(.other, .smallest),
        .squeeze(.roles, .smallest),
        .squeeze(.access, .smallest),
        .squeeze(.mode, .smallest),
    ]

    /// Pure geometry, shared with the tests. `fit` answers how wide a control
    /// is when it is offered a width: a label takes its widest form that fits.
    static func arrange(_ items: [Item], width: CGFloat, fit: (Int, CGFloat) -> CGFloat) -> Arrangement {
        let width = max(0, width)
        var result = Arrangement(widths: items.map { max(0, $0.ideal) }, spacing: ComposerControlMetrics.spacing)
        func missing() -> CGFloat { result.occupied - width }
        func fits() -> Bool { missing() <= 0.5 }
        func indices(_ role: ComposerControlRole) -> [Int] {
            items.indices.filter { items[$0].role == role && result.widths[$0] > 0 }
        }

        func squeeze(_ role: ComposerControlRole, floor: (Item) -> CGFloat) {
            for index in indices(role) where !fits() {
                let item = items[index], current = result.widths[index]
                let lowest = max(item.minimum, min(current, floor(item)))
                var target = max(lowest, current - missing())
                // A name that would be cut below what reads as a name is not shown at all.
                if role == .project || role == .app,
                   target < item.minimum + ComposerControlMetrics.iconSpacing + ComposerControlMetrics.minimumNameWidth {
                    target = item.minimum
                }
                guard target < current - 0.5 else { continue }
                // What the control takes of the offer: a label may fall to a shorter form.
                result.widths[index] = min(current, max(0, fit(index, target)))
            }
        }

        func shorten(_ role: ComposerControlRole) {
            for index in indices(role) where !fits() {
                let current = result.widths[index]
                guard current > 1 else { continue }
                let taken = fit(index, current - 1)
                if taken > 0.5, taken < current - 1.5 { result.widths[index] = taken }
            }
        }

        /// Controls that left the row, with the width of the form they had, last one first.
        var hidden: [(index: Int, width: CGFloat)] = []
        func hide(_ role: ComposerControlRole) {
            for index in indices(role) where !fits() && items[index].minimum < 0.5 {
                hidden.insert((index, result.widths[index]), at: 0)
                result.widths[index] = 0
            }
        }

        for step in steps where !fits() {
            switch step {
            case .squeeze(let role, .readableName):
                squeeze(role) {
                    $0.minimum + ComposerControlMetrics.modelMarkSpacing + ComposerControlMetrics.readableModelNameWidth
                }
            case .squeeze(let role, .shortName):
                squeeze(role) {
                    $0.minimum + ComposerControlMetrics.modelMarkSpacing + ComposerControlMetrics.minimumModelNameWidth
                }
            case .squeeze(let role, .phrase):
                squeeze(role) { _ in ComposerControlMetrics.minimumPhraseWidth }
            case .squeeze(let role, .smallest):
                squeeze(role) { $0.minimum }
            case .shorten(let role):
                shorten(role)
            case .tighten:
                result.spacing = ComposerControlMetrics.tightSpacing
            case .hide(let role):
                hide(role)
            }
        }
        // What the last step left over goes back to the model's name.
        for index in indices(.model) where fits() {
            let current = result.widths[index], spare = width - result.occupied
            guard spare > 0.5, current < items[index].ideal - 0.5 else { continue }
            let offer = min(items[index].ideal, current + spare)
            let taken = fit(index, offer)
            if taken > current, taken <= offer + 0.5 { result.widths[index] = taken }
        }
        // Room the name could not use takes back a control that left the row: the context reading first.
        for (index, shown) in hidden where fits() {
            if result.occupied + shown + result.spacing <= width + 0.5 { result.widths[index] = shown }
        }
        return result
    }

    struct Placement: Equatable {
        var frames: [CGRect]
        var height: CGFloat
    }

    /// Leading controls from the leading edge; the first trailing control and
    /// those after it end at the trailing edge. Every control is centred on the row.
    static func place(_ arrangement: Arrangement, heights: [CGFloat], trailing: [Bool], width: CGFloat) -> Placement {
        var frames = Array(repeating: CGRect.zero, count: arrangement.widths.count)
        let shown = arrangement.widths.indices.filter { arrangement.widths[$0] > 0 }
        let height = shown.map { heights[$0] }.max() ?? 0
        var cursor: CGFloat = 0
        for index in shown {
            frames[index] = CGRect(x: cursor, y: (height - heights[index]) / 2,
                                   width: arrangement.widths[index], height: heights[index])
            cursor += arrangement.widths[index] + arrangement.spacing
        }
        let slack = max(0, width - arrangement.occupied)
        if slack > 0, let first = shown.first(where: { trailing[$0] }) {
            for index in shown where index >= first { frames[index].origin.x += slack }
        }
        return Placement(frames: frames, height: height)
    }

    struct Cache {
        var width: CGFloat?
        var arrangement: Arrangement?
        var heights: [CGFloat] = []
    }

    func makeCache(subviews: Subviews) -> Cache { Cache() }
    func updateCache(_ cache: inout Cache, subviews: Subviews) { cache = Cache() }

    private func offered(_ width: CGFloat) -> ProposedViewSize {
        .init(width: width + Self.proposalSlack, height: nil)
    }

    private func resolve(_ subviews: Subviews, width: CGFloat?, cache: inout Cache) -> (Arrangement, [CGFloat]) {
        if let arrangement = cache.arrangement, cache.width == width, cache.heights.count == subviews.count {
            return (arrangement, cache.heights)
        }
        let items = subviews.map { subview -> Item in
            let smallest = subview.sizeThatFits(.init(width: 0, height: nil)).width
            let minimum = smallest.isFinite ? max(0, smallest) : 0
            let whole = subview.sizeThatFits(.unspecified).width
            let ideal = whole.isFinite ? max(0, whole) : minimum
            return Item(role: subview[ComposerRoleLayoutKey.self], ideal: ideal, minimum: min(ideal, minimum),
                        isTrailing: subview[ComposerTrailingKey.self])
        }
        let arrangement: Arrangement
        if let width {
            arrangement = Self.arrange(items, width: width) { index, offer in
                offer <= 0 ? 0 : subviews[index].sizeThatFits(offered(offer)).width
            }
        } else {
            arrangement = Arrangement(widths: items.map(\.ideal), spacing: ComposerControlMetrics.spacing)
        }
        let heights = subviews.indices.map { index -> CGFloat in
            arrangement.widths[index] > 0 ? subviews[index].sizeThatFits(offered(arrangement.widths[index])).height : 0
        }
        cache = Cache(width: width, arrangement: arrangement, heights: heights)
        return (arrangement, heights)
    }

    private func width(of proposal: ProposedViewSize) -> CGFloat? {
        proposal.width.flatMap { $0.isFinite ? max(0, $0) : nil }
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout Cache) -> CGSize {
        let proposed = width(of: proposal)
        let (arrangement, heights) = resolve(subviews, width: proposed, cache: &cache)
        let height = subviews.indices.filter { arrangement.widths[$0] > 0 }.map { heights[$0] }.max() ?? 0
        return CGSize(width: proposed ?? arrangement.occupied, height: height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout Cache) {
        let (arrangement, heights) = resolve(subviews, width: bounds.width, cache: &cache)
        let placement = Self.place(arrangement, heights: heights,
                                   trailing: subviews.map { $0[ComposerTrailingKey.self] }, width: bounds.width)
        for (index, subview) in subviews.enumerated() {
            let frame = placement.frames[index]
            guard frame.width > 0 else {
                // A control that left the row takes no room and shows nothing.
                subview.place(at: CGPoint(x: bounds.minX, y: bounds.midY), anchor: .leading, proposal: .init(width: 0, height: nil))
                continue
            }
            subview.place(at: CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY),
                          proposal: .init(width: frame.width + Self.proposalSlack, height: frame.height))
        }
    }
}

/// One wrapping row of controls, for the line of a run that rests
/// (`ComposerRunStateLine`). Controls keep their order and their own
/// width; a row that is full continues on the next one, so a narrow window or
/// a long translation never pushes a control out of the composer. A control
/// that is wider than a whole row is given the row and truncates its text.
struct ComposerFlowLayout: Layout {
    var spacing = ComposerControlMetrics.spacing
    var rowSpacing = ComposerControlMetrics.rowSpacing

    struct Item: Equatable {
        var size: CGSize
        var isTrailing = false
    }

    struct Arrangement: Equatable {
        var frames: [CGRect]
        var height: CGFloat
        var rows: Int
    }

    /// Pure geometry, shared with the tests. No frame leaves the row: a
    /// control wider than the row is given the row's width.
    static func arrange(_ items: [Item], width: CGFloat, spacing: CGFloat, rowSpacing: CGFloat) -> Arrangement {
        let width = max(0, width)
        var frames = Array(repeating: CGRect.zero, count: items.count)
        var rows: [[Int]] = []
        var cursor: CGFloat = 0
        for (index, item) in items.enumerated() where item.size.width > 0 && item.size.height > 0 {
            let itemWidth = min(item.size.width, width)
            if rows.isEmpty || cursor + itemWidth > width + 0.5 {
                rows.append([])
                cursor = 0
            }
            rows[rows.count - 1].append(index)
            frames[index] = CGRect(x: cursor, y: 0, width: itemWidth, height: item.size.height)
            cursor += itemWidth + spacing
        }
        var top: CGFloat = 0
        for row in rows {
            let height = row.map { items[$0].size.height }.max() ?? 0
            let used = row.last.map { frames[$0].maxX } ?? 0
            let slack = max(0, width - used)
            var shifts = false
            for index in row {
                if items[index].isTrailing { shifts = true }
                if shifts { frames[index].origin.x += slack }
                frames[index].origin.y = top + (height - items[index].size.height) / 2
            }
            top += height + rowSpacing
        }
        return Arrangement(frames: frames, height: rows.isEmpty ? 0 : top - rowSpacing, rows: rows.count)
    }

    private func items(_ subviews: Subviews, width: CGFloat?) -> [Item] {
        subviews.map { subview in
            let ideal = subview.sizeThatFits(.unspecified)
            guard let width, ideal.width > width else {
                return Item(size: ideal, isTrailing: subview[ComposerTrailingKey.self])
            }
            return Item(size: subview.sizeThatFits(.init(width: width, height: nil)),
                        isTrailing: subview[ComposerTrailingKey.self])
        }
    }

    private func width(of proposal: ProposedViewSize) -> CGFloat? {
        proposal.width.flatMap { $0.isFinite ? max(0, $0) : nil }
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let proposed = width(of: proposal)
        let measured = items(subviews, width: proposed)
        let visible = measured.filter { $0.size.width > 0 && $0.size.height > 0 }
        let ideal = visible.reduce(0) { $0 + $1.size.width } + spacing * CGFloat(max(0, visible.count - 1))
        let width = proposed ?? ideal
        return CGSize(width: width,
            height: Self.arrange(measured, width: width, spacing: spacing, rowSpacing: rowSpacing).height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let measured = items(subviews, width: bounds.width)
        let arrangement = Self.arrange(measured, width: bounds.width, spacing: spacing, rowSpacing: rowSpacing)
        for (index, subview) in subviews.enumerated() {
            let frame = arrangement.frames[index]
            subview.place(at: CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY),
                          proposal: .init(frame.size))
        }
    }
}
