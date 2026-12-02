import AppKit
import SwiftUI

// The chat feed draws each block from its presentation value. Body text is
// 14 pt, model text 15, quiet text 13, thoughts 13.5, and monospaced text 12 and
// 12.5. Blue is used only where the model is working now.

// MARK: - Type and measures

enum FeedType {
    static let text = Font.system(size: 14)
    static let textMedium = Font.system(size: 14, weight: .medium)
    static let stepTitle = Font.system(size: 15, weight: .semibold)
    static let prose = Font.system(size: 15)
    static let quiet = Font.system(size: 13)
    static let quietMedium = Font.system(size: 13, weight: .medium)
    static let thought = Font.system(size: 13.5)
    static let thoughtMedium = Font.system(size: 13.5, weight: .medium)
    static let small = Font.system(size: 12)
    static let note = Font.system(size: 12.5)
    static let mono = Font.system(size: 12, design: .monospaced)
    static let monoCommand = Font.system(size: 12.5, design: .monospaced)

    /// Extra space between lines that gives the canvas line heights.
    static let textLeading: CGFloat = 4       // 14 at 1.5
    static let proseLeading: CGFloat = 6      // 15 at 1.6
    static let thoughtLeading: CGFloat = 4.5  // 13.5 at 1.55
}

enum FeedMetrics {
    /// A step row: mark, number, title, time, chevron.
    static let markColumn: CGFloat = 16
    static let numberColumn: CGFloat = 14
    static let chevronColumn: CGFloat = 10
    static let columnGap: CGFloat = 10
    static let rowInset: CGFloat = 10
    static let rowHeight: CGFloat = 34
    static let currentRowHeight: CGFloat = 36
    /// Where a step's content starts: under its title.
    static let contentInset: CGFloat = 60
    /// Between the blocks of the open step, and of a finished one.
    static let openGap: CGFloat = 14
    static let finishedGap: CGFloat = 12
    /// Between the title, the prompt, the plan and whatever follows.
    static let sectionGap: CGFloat = 22
    static let cardRadius: CGFloat = 14
    /// One line of a thought: 13.5 pt at 1.55.
    static let thoughtLine: CGFloat = 21
    /// The live thought's window: six lines and the half line that fades out above them.
    static let liveThoughtWindow: CGFloat = thoughtLine * 6.5
    static let commandsRadius: CGFloat = 12
    /// A long commands block shows its newest rows; the rest open on click.
    static let commandsShown = 6
    static let commandsFoldAbove = 8
}

// MARK: - Marks

/// The small marks of the feed, drawn without animation: a transcript can
/// stay on screen for hours.
struct FeedMark: View {
    enum Kind: Equatable { case done, working, stopped, paused, next, waiting, succeeded, failed, running }
    let kind: Kind
    /// The summary draws its check a step brighter.
    var strong = false
    @Environment(\.colorSchemeContrast) private var contrast

    private var muted: Color {
        strong ? LLMiniUI.textSecondary : RunMarkPalette.mutedText(increasedContrast: contrast == .increased)
    }
    private var live: Color { RunMarkPalette.color(.live, increasedContrast: contrast == .increased) }

    var body: some View {
        Group {
            switch kind {
            case .done, .succeeded:
                CheckShape().stroke(muted, style: .init(lineWidth: 1.3, lineCap: .round, lineJoin: .round))
                    .frame(width: 12, height: 12)
            case .failed:
                CrossShape().stroke(LLMiniUI.danger, style: .init(lineWidth: 1.3, lineCap: .round, lineJoin: .round))
                    .frame(width: 12, height: 12)
            case .working: Circle().fill(live).frame(width: 7, height: 7)
            case .stopped: Circle().fill(LLMiniUI.danger).frame(width: 7, height: 7)
            case .paused: Circle().fill(muted).frame(width: 7, height: 7)
            case .next: Circle().strokeBorder(muted, lineWidth: 1).frame(width: 7, height: 7)
            case .waiting, .running: Circle().strokeBorder(live, lineWidth: 1.5).frame(width: 8, height: 8)
            }
        }
        .frame(width: 12, height: 12)
        .accessibilityHidden(true)
    }

    var label: String {
        switch kind {
        case .done: String(localized: "Done")
        case .working: String(localized: "Working")
        case .stopped: String(localized: "Stopped")
        case .paused: String(localized: "Paused")
        case .next: String(localized: "Waiting")
        case .waiting: String(localized: "Waiting for you")
        case .succeeded: String(localized: "Completed")
        case .failed: String(localized: "Failed")
        case .running: String(localized: "Running")
        }
    }
}

/// The canvas check: M3.5 8.5 l3 3 l6 -7 in a 16-point box.
private struct CheckShape: Shape {
    func path(in rect: CGRect) -> Path {
        let s = rect.width / 16
        var path = Path()
        path.move(to: .init(x: 3.5 * s, y: 8.5 * s))
        path.addLine(to: .init(x: 6.5 * s, y: 11.5 * s))
        path.addLine(to: .init(x: 12.5 * s, y: 4.5 * s))
        return path
    }
}

private struct CrossShape: Shape {
    func path(in rect: CGRect) -> Path {
        let s = rect.width / 16
        var path = Path()
        path.move(to: .init(x: 4.5 * s, y: 4.5 * s)); path.addLine(to: .init(x: 11.5 * s, y: 11.5 * s))
        path.move(to: .init(x: 11.5 * s, y: 4.5 * s)); path.addLine(to: .init(x: 4.5 * s, y: 11.5 * s))
        return path
    }
}

/// The disclosure chevron: right when closed, down when open.
struct FeedChevron: View {
    let expanded: Bool
    var body: some View {
        ChevronShape(down: expanded)
            .stroke(style: .init(lineWidth: 1.15, lineCap: .round, lineJoin: .round))
            .frame(width: 10, height: 10)
            .accessibilityHidden(true)
    }
}

private struct ChevronShape: Shape {
    let down: Bool
    func path(in rect: CGRect) -> Path {
        let s = rect.width / 16
        var path = Path()
        if down {
            path.move(to: .init(x: 3.5 * s, y: 6 * s)); path.addLine(to: .init(x: 8 * s, y: 10.5 * s))
            path.addLine(to: .init(x: 12.5 * s, y: 6 * s))
        } else {
            path.move(to: .init(x: 6 * s, y: 3.5 * s)); path.addLine(to: .init(x: 10.5 * s, y: 8 * s))
            path.addLine(to: .init(x: 6 * s, y: 12.5 * s))
        }
        return path
    }
}

/// "+142" in green and "−18" in red, monospaced.
struct FeedLineCounts: View {
    let added: Int?
    let removed: Int?
    var body: some View {
        HStack(spacing: 6) {
            if let added { Text(verbatim: "+\(added.formatted())").foregroundStyle(LLMiniUI.diffAdded) }
            if let removed, removed > 0 { Text(verbatim: "−\(removed.formatted())").foregroundStyle(LLMiniUI.danger) }
        }
        .font(FeedType.mono).monospacedDigit().fixedSize()
    }
}

// MARK: - Values

/// What a step's line says after its title: the files it changed and the last
/// thing the model said or the check that passed.
struct FeedStepResult: Equatable {
    struct File: Equatable {
        let name: String
        let added: Int?
    }
    var files: [File] = []
    /// More files than the line names.
    var moreFiles = 0
    var phrase: String? = nil

    var isEmpty: Bool { files.isEmpty && (phrase ?? "").isEmpty }

    var plainText: String {
        var parts = files.map { $0.name + ($0.added.map { " +\($0)" } ?? "") }
        if moreFiles > 0 { parts.append(String(localized: "\(files.count + moreFiles) files")) }
        if let phrase, !phrase.isEmpty { parts.append(phrase) }
        return parts.joined(separator: " · ")
    }
}

enum FeedStepState: Equatable {
    /// Marked done by the plan.
    case done
    /// Worked on and left without the plan marking it done.
    case left
    /// The model is working on it now.
    case working
    /// The run waits for the user inside this step.
    case waiting
    /// The run stopped here with an error.
    case failed(String)
    /// The run was paused or stopped here.
    case paused(String)
    case next
}

struct FeedStepLine: Equatable, Identifiable {
    let id: String
    let number: Int?
    let title: String
    var state: FeedStepState
    var result = FeedStepResult()
    /// "6:05"; nil for a step that was never worked on.
    var time: String? = nil
    /// "3.2 tok/s", for the open step.
    var speed: String? = nil
    /// The start of the running clock of the step the model works on now.
    var clockStart: Date? = nil
    var hasContent = false
    /// The work a run did before it wrote its plan: a row like a finished
    /// step's, without a number, that is not one of the plan's steps.
    var isBeforePlan = false

    var accessibilityState: String {
        switch state {
        case .done: String(localized: "Done")
        case .left, .next: String(localized: "Waiting")
        case .working: String(localized: "Working")
        case .waiting: String(localized: "Waiting for you")
        case .failed, .paused: String(localized: "Stopped")
        }
    }
}

// MARK: - The plan's header

/// The count and the chip share a baseline. The labeled chip gives
/// the user a visible control for opening the whole plan.
struct FeedPlanHeader: View {
    let done: Int
    let total: Int
    /// "25 min" of a run that ended; a running one counts from `startedAt`.
    var duration: String? = nil
    var startedAt: Date? = nil
    /// The plan the chip opens, and what a click on one of its steps does.
    var outline: FeedPlanOutline? = nil
    var select: ((FeedPlanOutline.Row) -> Void)? = nil
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("Plan").font(FeedType.quietMedium).foregroundStyle(LLMiniUI.textSecondary)
            count
            // A plan of one step has it on screen: nothing more to open.
            if let outline, let select, let title = outline.allStepsTitle {
                FeedPlanButton(outline: outline, identifier: "feed-plan-open", chip: title, arrowEdge: .top, select: select)
                    .fixedSize()
                    .padding(.leading, 2)
            }
            Spacer(minLength: 0)
        }
        .padding(.horizontal, FeedMetrics.rowInset)
        .padding(.bottom, 8)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("feed-plan-header")
        .conversationGeometrySurface("feed-plan-header")
    }

    @ViewBuilder private var count: some View {
        if let startedAt {
            // An AppKit label has no baseline SwiftUI knows: it is given its own.
            // The label's cell draws 2 pt in from its edge.
            FeedClock(startedAt: startedAt, style: .coarse, prefix: caption(nil) + " · ", size: 13, monospaced: false)
                .baselineAligned()
                .padding(.leading, -2)
        } else {
            Text(verbatim: caption(duration))
                .font(FeedType.quiet).monospacedDigit()
                .foregroundStyle(RunMarkPalette.mutedText(increasedContrast: contrast == .increased))
                .lineLimit(1)
        }
    }

    private func caption(_ duration: String?) -> String {
        let position = String.localizedStringWithFormat(String(localized: "%d of %d done"), done, total)
        return [position, duration].compactMap { $0 }.joined(separator: " · ")
    }
}

// MARK: - The whole plan

/// Every step of a plan on one line each, for the popover that opens from the
/// plan's header and from the composer. The feed itself draws only the steps
/// that began; this is the one place where the steps ahead are listed.
struct FeedPlanOutline: Equatable {
    struct Row: Equatable, Identifiable {
        /// What the feed's row of this step is scrolled to by.
        let id: String
        let number: Int
        let title: String
        let mark: FeedMark.Kind
        /// The feed has a row for this step: a click scrolls to it.
        var opensStep: Bool

        var isCurrent: Bool { [.working, .waiting, .stopped, .paused].contains(mark) }
    }

    var rows: [Row]

    var done: Int { rows.filter { $0.mark == .done }.count }
    var total: Int { rows.count }
    var current: Row? { rows.first(where: \.isCurrent) }

    /// "8 of 12 done".
    var caption: String { String.localizedStringWithFormat(String(localized: "%d of %d done"), done, total) }
    /// "8 of 12", what a run that is not going on says.
    var position: String { String.localizedStringWithFormat(String(localized: "%d of %d"), done, total) }
    /// "All 12 steps", the chip of the plan's header; a plan of one step has none.
    var allStepsTitle: String? { total > 1 ? String(localized: "All \(total) steps") : nil }
    /// "Step 9 of 12" and "Run tests and fix errors", what the live run line
    /// says: the step's place always, its title as far as there is room.
    var runLine: (step: String, title: String?) {
        guard let current, current.mark != .stopped, current.mark != .paused else { return (position, nil) }
        return (String.localizedStringWithFormat(String(localized: "Step %d of %d"), current.number, total), current.title)
    }
    var runLineText: String { [runLine.step, runLine.title].compactMap { $0 }.joined(separator: " · ") }
    /// "4/13": the run line's chip in the narrowest window.
    var runLineCompact: String {
        guard let current, current.mark != .stopped, current.mark != .paused else { return "\(done)/\(total)" }
        return "\(current.number)/\(total)"
    }

    /// The scroll identity of the newest run's step rows, which the
    /// composer knows by the step alone.
    static func scrollID(_ key: PlanStepKey) -> String { "feed-plan-step." + key.title + "#\(key.occurrence)" }

    /// The plan of the run the composer speaks for. A finished step and the
    /// step the run is at have rows in the feed; the steps ahead do not.
    static func make(tasks: [AgentRuntime.TaskItem], mark: RunMark?) -> FeedPlanOutline? {
        guard !tasks.isEmpty else { return nil }
        let steps = PlanJournal.steps(of: tasks)
        let keys = PlanStepKey.keys(for: steps.map(\.title))
        let current = PlanJournalEntry(at: .distantPast, steps: steps).current
        return FeedPlanOutline(rows: steps.enumerated().map { index, step in
            let kind: FeedMark.Kind
            if step.status == .done {
                kind = .done
            } else if keys[index] == current, let mark, mark != .done {
                switch mark {
                case .working, .waitingForTool, .waiting: kind = .working
                case .waitingForUser: kind = .waiting
                case .failed: kind = .stopped
                case .paused, .stopped, .done: kind = .paused
                }
            } else {
                kind = .next
            }
            return Row(id: scrollID(keys[index]), number: index + 1, title: MCPToolLabels.shared.displayText(step.title),
                       mark: kind, opensStep: kind != .next)
        })
    }
}

/// The plan, compact: a header and one line a step, in the feed's own type
/// and marks. A long plan scrolls inside the popover, at its current step.
struct FeedPlanPopover: View {
    let outline: FeedPlanOutline
    let select: (FeedPlanOutline.Row) -> Void
    @Environment(\.colorSchemeContrast) private var contrast

    static let rowHeight: CGFloat = 26
    /// More steps than this scroll.
    static let rowsShown = 16

    private var muted: Color { RunMarkPalette.mutedText(increasedContrast: contrast == .increased) }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Text("Plan").font(FeedType.quietMedium).foregroundStyle(LLMiniUI.textSecondary)
                Text(verbatim: outline.caption).font(FeedType.quiet).monospacedDigit().foregroundStyle(muted)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 8)
            .accessibilityElement(children: .combine)
            if outline.rows.count > Self.rowsShown {
                ScrollViewReader { proxy in
                    ScrollView { rows }
                        .frame(height: Self.rowHeight * CGFloat(Self.rowsShown))
                        .onAppear { if let current = outline.current { proxy.scrollTo(current.id, anchor: .center) } }
                }
            } else {
                rows
            }
        }
        .padding(.horizontal, 8).padding(.top, 12).padding(.bottom, 8)
        .llminiPopoverWidth(440, minimum: 300)
        .background(LLMiniUI.surfaceRaised)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("plan-popover")
        .conversationGeometrySurface("plan-popover")
    }

    private var rows: some View {
        VStack(alignment: .leading, spacing: 0) {
            ForEach(outline.rows) { row in
                FeedPlanPopoverRow(row: row, numberWidth: outline.total >= 10 ? 18 : 10) { select(row) }.id(row.id)
            }
        }
    }
}

private struct FeedPlanPopoverRow: View {
    let row: FeedPlanOutline.Row
    let numberWidth: CGFloat
    let action: () -> Void
    @State private var hovering = false
    @Environment(\.colorSchemeContrast) private var contrast

    private var muted: Color { RunMarkPalette.mutedText(increasedContrast: contrast == .increased) }

    private var line: some View {
        HStack(alignment: .center, spacing: 8) {
            FeedMark(kind: row.mark).frame(width: 16)
            Text(verbatim: String(row.number))
                .font(FeedType.mono).foregroundStyle(muted)
                .frame(width: numberWidth, alignment: .trailing)
            Text(verbatim: row.title)
                .font(row.isCurrent ? FeedType.textMedium : FeedType.text)
                .foregroundStyle(row.mark == .next ? muted : LLMiniUI.textPrimary)
                .lineLimit(1).truncationMode(.tail)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, 8)
        .frame(height: FeedPlanPopover.rowHeight)
        .background(RoundedRectangle(cornerRadius: 6, style: .continuous)
            .fill(hovering && row.opensStep ? LLMiniUI.box : Color.clear))
        .contentShape(Rectangle())
    }

    private var label: String {
        [String(localized: "Step \(row.number)"), row.title,
         row.mark == .next ? String(localized: "Not started") : FeedMark(kind: row.mark).label].joined(separator: ", ")
    }

    var body: some View {
        if row.opensStep {
            Button(action: action) { line }
                .buttonStyle(.plain)
                .onHover { hovering = $0 }
                .help(row.title)
                .accessibilityLabel(label)
                .accessibilityIdentifier("plan-popover-step-\(row.number)")
        } else {
            line.help(row.title)
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(label)
                .accessibilityIdentifier("plan-popover-step-\(row.number)")
        }
    }
}

/// What opens the plan: "All 12 steps" in the plan's header, "Step 9 of 12"
/// or "8 of 12" in the composer's run line. The words stand in a chip with a
/// chevron, framed at rest so that they read as a control without a hover;
/// quiet words after the chip (the step's title) give way first in a narrow
/// window and open the plan too.
struct FeedPlanButton: View {
    let outline: FeedPlanOutline
    let identifier: String
    let chip: String
    /// A shorter form of the chip ("4/13") for a window too narrow for the
    /// whole one beside what the model is doing.
    var compactChip: String? = nil
    var trailing: String? = nil
    var font: Font = FeedType.quiet
    var arrowEdge: Edge = .bottom
    let select: (FeedPlanOutline.Row) -> Void
    @State private var shows = false
    @State private var hovering = false
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        Button { shows.toggle() } label: {
            label
                .font(font)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovering = $0 }
        .pointerStyle(.link)
        .help(String(localized: "Show the plan"))
        .accessibilityLabel(String(localized: "Show the plan") + ", " + outline.caption)
        .accessibilityIdentifier(identifier)
        .popover(isPresented: $shows, arrowEdge: arrowEdge) {
            FeedPlanPopover(outline: outline) { row in
                shows = false
                select(row)
            }
        }
    }

    /// The largest form that fits: the chip and the whole title, the chip and
    /// a title cut to no less than a few words, the chip alone, the short
    /// chip. A title never stands as a lone "…".
    @ViewBuilder private var label: some View {
        let lit = hovering || shows
        if trailing == nil && compactChip == nil {
            FeedPlanChip(text: chip, lit: lit).fixedSize()
        } else {
            ViewThatFits(in: .horizontal) {
                if let trailing {
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        FeedPlanChip(text: chip, lit: lit).fixedSize()
                        title(trailing).fixedSize()
                    }
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        FeedPlanChip(text: chip, lit: lit).fixedSize()
                        title(trailing).frame(minWidth: 60, idealWidth: 60, maxWidth: .infinity, alignment: .leading)
                    }
                }
                FeedPlanChip(text: chip, lit: lit).fixedSize()
                if let compactChip { FeedPlanChip(text: compactChip, lit: lit).fixedSize() }
            }
        }
    }

    private func title(_ text: String) -> some View {
        Text(verbatim: text)
            .foregroundStyle(RunMarkPalette.mutedText(increasedContrast: contrast == .increased))
            .lineLimit(1).truncationMode(.tail)
            .help(text)
    }
}

/// The chip of the plan's control: its words and a chevron that points down
/// at the plan it opens. A hairline frame at rest; filled on hover and while
/// the plan is open. Its baseline is its words', so it stands on the line of
/// the text beside it.
struct FeedPlanChip: View {
    let text: String
    var lit = false
    @Environment(\.colorSchemeContrast) private var contrast

    static let radius: CGFloat = 7
    static let horizontalPadding: CGFloat = 8
    static let verticalPadding: CGFloat = 3
    /// The chevron's box and the gap before it.
    static let chevronRoom: CGFloat = 14

    private var increased: Bool { contrast == .increased }

    var body: some View {
        let shape = RoundedRectangle(cornerRadius: Self.radius, style: .continuous)
        Text(verbatim: text)
            .monospacedDigit()
            .lineLimit(1)
            .foregroundStyle(lit ? LLMiniUI.textPrimary : LLMiniUI.textSecondary)
            // The chevron is an overlay: the chip's baseline stays its words'.
            .padding(.trailing, Self.chevronRoom)
            .overlay(alignment: .trailing) {
                FeedChevron(expanded: true)
                    .foregroundStyle(lit ? LLMiniUI.textSecondary : RunMarkPalette.mutedText(increasedContrast: increased))
            }
            .padding(.horizontal, Self.horizontalPadding)
            .padding(.vertical, Self.verticalPadding)
            .background(shape.fill(lit ? LLMiniUI.control : Color.clear))
            .overlay(shape.strokeBorder(LLMiniUI.outline.opacity(increased ? 0.8 : (lit ? 0.45 : 0.32)), lineWidth: 1))
            .contentShape(shape)
    }
}

enum FeedDuration {
    /// "31 min", "1 hr 47 min": whole minutes, in the user's language.
    static func coarse(_ seconds: TimeInterval) -> String {
        let value = max(0, seconds.isFinite ? seconds : 0)
        if value < 60 {
            return Duration.seconds(max(1, value.rounded())).formatted(.units(allowed: [.seconds], width: .abbreviated))
        }
        return Duration.seconds((value / 60).rounded() * 60)
            .formatted(.units(allowed: [.hours, .minutes], width: .abbreviated))
    }

    /// "3.1s", "0:42": how long a command ran.
    static func command(_ seconds: TimeInterval) -> String {
        guard seconds.isFinite, seconds >= 0 else { return "" }
        if seconds < 60 { return String(format: "%.1fs", seconds) }
        return PlanFeedTiming.clock(seconds)
    }
}

// MARK: - A clock

/// A running time in the feed: the open step's, the live thought's, the
/// plan's. An AppKit label that its own timer rewrites while the window is
/// on screen, as the run line's clock is: a tick re-evaluates no SwiftUI
/// view and lays nothing out again unless the text grows wider.
struct FeedClock: NSViewRepresentable {
    enum Style: Equatable { case clock, coarse }
    let startedAt: Date
    /// "8:12", or whole minutes: "25 min".
    var style = Style.clock
    var prefix = ""
    var suffix = ""
    var size: CGFloat = 12
    var monospaced = true
    var alignment = NSTextAlignment.left

    func makeNSView(context: Context) -> FeedClockView { FeedClockView() }
    func updateNSView(_ view: FeedClockView, context: Context) { view.configure(self) }
    func sizeThatFits(_ proposal: ProposedViewSize, nsView: FeedClockView, context: Context) -> CGSize? {
        nsView.intrinsicContentSize
    }
    static func dismantleNSView(_ view: FeedClockView, coordinator: ()) { view.stopClock() }

    func text(at now: Date) -> String {
        let elapsed = max(0, now.timeIntervalSince(startedAt))
        return prefix + (style == .clock ? PlanFeedTiming.clock(elapsed) : FeedDuration.coarse(elapsed)) + suffix
    }

    var font: NSFont {
        monospaced ? .monospacedSystemFont(ofSize: size, weight: .regular) : .monospacedDigitSystemFont(ofSize: size, weight: .regular)
    }

    /// Where the label's text stands, from its top. SwiftUI does not know the
    /// baseline of an AppKit view and would align the label's top with the
    /// baseline of the text beside it: "Plan" stood above its count.
    @MainActor private static var baselines: [String: CGFloat] = [:]
    @MainActor var baseline: CGFloat {
        let key = "\(size)-\(monospaced)"
        if let known = Self.baselines[key] { return known }
        let field = NSTextField(labelWithString: "0")
        field.font = font
        field.sizeToFit()
        let value = field.firstBaselineOffsetFromTop
        Self.baselines[key] = value
        return value
    }

    /// The label on the baseline of the text beside it.
    @MainActor func baselineAligned() -> some View {
        let baseline = baseline
        return alignmentGuide(.firstTextBaseline) { _ in baseline }
            .alignmentGuide(.lastTextBaseline) { _ in baseline }
    }
}

@MainActor
final class FeedClockView: WindowActivityNSView {
    private let label = NSTextField(labelWithString: "")
    private var timer: Timer?
    private var clock: FeedClock?
    private var textWidth: CGFloat = 0

    init() {
        super.init(frame: .zero)
        label.textColor = LLMiniUI.Native.inkQuiet
        label.lineBreakMode = .byTruncatingTail
        label.maximumNumberOfLines = 1
        addSubview(label)
        setAccessibilityElement(false)
    }
    @available(*, unavailable) required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    override var intrinsicContentSize: NSSize {
        NSSize(width: textWidth, height: ceil(label.intrinsicContentSize.height))
    }
    override func layout() {
        super.layout()
        label.frame = bounds
    }

    /// A clock is only words: a click goes to what holds it, such as a step's
    /// row that opens on click.
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    func configure(_ clock: FeedClock) {
        let restarts = self.clock?.style != clock.style
        self.clock = clock
        label.font = clock.font
        label.alignment = clock.alignment
        refresh()
        if restarts, timer != nil { stopClock(); startClock() }
    }

    override func windowActivityDidChange() {
        guard windowActivityVisible else { stopClock(); return }
        startClock()
        refresh()
    }

    private func startClock() {
        guard timer == nil, let clock else { return }
        let timer = Timer(timeInterval: clock.style == .clock ? 1 : 15, target: self, selector: #selector(ticked),
                          userInfo: nil, repeats: true)
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }
    func stopClock() { timer?.invalidate(); timer = nil }
    @objc private func ticked() { refresh() }

    private func refresh() {
        guard let clock else { return }
        let text = clock.text(at: .now)
        guard label.stringValue != text else { return }
        label.stringValue = text
        // The cell draws with a small inset on each side.
        let width = ceil((text as NSString).size(withAttributes: [.font: label.font as Any]).width) + 6
        if abs(width - textWidth) > 0.5 {
            textWidth = width
            invalidateIntrinsicContentSize()
        }
    }
}

// MARK: - Step lines

/// One line of the plan: a finished step with its result and time, the step
/// in work, a stopped step with its reason, or a step ahead.
struct FeedStepRow: View {
    let line: FeedStepLine
    var expanded = false
    var toggle: (() -> Void)? = nil
    @State private var hovering = false
    @Environment(\.colorSchemeContrast) private var contrast

    private var muted: Color { RunMarkPalette.mutedText(increasedContrast: contrast == .increased) }
    private var isOpenStep: Bool { line.state == .working || line.state == .waiting }
    private var isNext: Bool { line.state == .next }
    private var isStopped: Bool {
        switch line.state {
        case .failed, .paused: true
        default: false
        }
    }

    private var mark: FeedMark.Kind {
        switch line.state {
        case .done: .done
        case .left, .next: .next
        case .working: .working
        case .waiting: .waiting
        case .failed: .stopped
        case .paused: .paused
        }
    }

    var body: some View {
        if let toggle, line.hasContent, !isOpenStep {
            Button(action: toggle) { row }
                .buttonStyle(.plain)
                .onHover { hovering = $0 }
                .help(line.isBeforePlan
                      ? (expanded ? String(localized: "Show less") : String(localized: "Show more"))
                      : (expanded ? String(localized: "Hide the steps") : String(localized: "Show every step")))
                .accessibilityLabel(accessibilityLabel)
                .accessibilityValue(expanded ? String(localized: "Expanded") : String(localized: "Collapsed"))
                .accessibilityIdentifier("feed-step-" + line.id)
        } else {
            row
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(accessibilityLabel)
                .accessibilityAddTraits(isOpenStep ? .isHeader : [])
                .accessibilityIdentifier("feed-step-" + line.id)
        }
    }

    private var accessibilityLabel: String {
        let number = line.number.map { String(localized: "Step \($0)") }
        var reason: String?
        switch line.state {
        case .failed(let text), .paused(let text): reason = text
        default: reason = expanded ? nil : line.result.plainText
        }
        return [number, line.title, line.accessibilityState, reason, line.time]
            .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: ", ")
    }

    private var row: some View {
        HStack(alignment: .center, spacing: FeedMetrics.columnGap) {
            FeedMark(kind: mark).frame(width: FeedMetrics.markColumn)
            Text(verbatim: line.number.map { String($0) } ?? "")
                .font(FeedType.mono).foregroundStyle(muted)
                .lineLimit(1).fixedSize()
                .frame(width: FeedMetrics.numberColumn, alignment: .leading)
            HStack(alignment: .firstTextBaseline, spacing: 12) {
                Text(verbatim: line.title)
                    .font(isOpenStep ? FeedType.stepTitle : FeedType.text)
                    .foregroundStyle(isNext ? muted : LLMiniUI.textPrimary)
                    .lineLimit(1).truncationMode(.tail)
                    .layoutPriority(1)
                detail
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            trailing
            if toggle != nil, line.hasContent, !isOpenStep, !isStopped {
                FeedChevron(expanded: expanded).foregroundStyle(muted)
                    .frame(width: FeedMetrics.chevronColumn)
            }
        }
        .padding(.horizontal, FeedMetrics.rowInset)
        .frame(height: isOpenStep ? FeedMetrics.currentRowHeight : FeedMetrics.rowHeight)
        .background(RoundedRectangle(cornerRadius: 8, style: .continuous)
            .fill(hovering ? LLMiniUI.box : Color.clear))
        .contentShape(Rectangle())
        .conversationGeometrySurface("feed-step-" + (line.isBeforePlan ? "before-plan" : line.number.map { String($0) } ?? "x"))
    }

    @ViewBuilder private var detail: some View {
        switch line.state {
        case .failed(let reason):
            Text(verbatim: reason).font(FeedType.quiet).foregroundStyle(LLMiniUI.danger)
                .lineLimit(1).truncationMode(.tail).help(reason)
        case .paused(let reason):
            Text(verbatim: reason).font(FeedType.quiet).foregroundStyle(muted)
                .lineLimit(1).truncationMode(.tail).help(reason)
        case .done, .left:
            if !expanded, !line.result.isEmpty {
                resultText.font(FeedType.quiet).lineLimit(1).truncationMode(.tail)
                    .help(line.result.plainText)
            }
        case .working, .waiting, .next: EmptyView()
        }
    }

    /// "CalculatorEngine.swift +142 · build ok", the count in green.
    private var resultText: Text {
        var text = Text(verbatim: "")
        var first = true
        func separator() { if !first { text = text + Text(verbatim: " · ").foregroundStyle(muted) }; first = false }
        for (index, file) in line.result.files.enumerated() {
            if index == 0 { separator() } else { text = text + Text(verbatim: ", ").foregroundStyle(muted) }
            text = text + Text(verbatim: file.name).foregroundStyle(muted)
            if let added = file.added {
                text = text + Text(verbatim: " +\(added.formatted())").foregroundStyle(LLMiniUI.diffAdded)
            }
        }
        if line.result.moreFiles > 0 {
            separator()
            text = text + Text("\(line.result.files.count + line.result.moreFiles) files").foregroundStyle(muted)
        }
        if let phrase = line.result.phrase, !phrase.isEmpty {
            separator()
            text = text + Text(verbatim: phrase).foregroundStyle(muted)
        }
        return text
    }

    @ViewBuilder private var trailing: some View {
        if isOpenStep, let start = line.clockStart {
            FeedClock(startedAt: start, suffix: line.speed.map { " · " + $0 } ?? "", alignment: .right)
        } else if let time = line.time {
            Text(verbatim: [time, isOpenStep ? line.speed : nil].compactMap { $0 }.joined(separator: " · "))
                .font(FeedType.mono).monospacedDigit().foregroundStyle(muted).fixedSize()
        }
    }
}

/// A feed action: "Retry step" on the quiet grey, "Allow" on ink.
struct FeedActionStyle: ButtonStyle {
    enum Kind { case primary, secondary, plain }
    var kind = Kind.secondary
    var height: CGFloat = 28
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(kind == .plain ? FeedType.quiet : FeedType.quietMedium)
            .lineLimit(1)
            .foregroundStyle(kind == .primary ? LLMiniUI.canvas : kind == .plain ? LLMiniUI.textSecondary : LLMiniUI.textPrimary)
            .padding(.horizontal, height >= 30 ? 14 : 12)
            .frame(height: height)
            .background(kind == .primary ? LLMiniUI.textPrimary : kind == .plain ? Color.clear : LLMiniUI.line,
                        in: RoundedRectangle(cornerRadius: 8, style: .continuous))
            .opacity(isEnabled ? (configuration.isPressed ? 0.75 : 1) : 0.45)
            .contentShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
    }
}

/// A quiet text link of the feed: "Show more", "Edit task", "Show diff".
struct FeedLinkStyle: ButtonStyle {
    var strong = false
    @Environment(\.colorSchemeContrast) private var contrast
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(FeedType.quiet)
            .foregroundStyle(strong ? LLMiniUI.textSecondary : RunMarkPalette.mutedText(increasedContrast: contrast == .increased))
            .opacity(configuration.isPressed ? 0.7 : 1)
            .contentShape(Rectangle())
    }
}

// MARK: - A thought

struct FeedThought: Equatable {
    /// The reasoning of every pass this thought stands for, oldest first.
    var passes: [String]
    var seconds: Double? = nil
    var tokens: Int? = nil
    /// "Stopped" or "Paused" for a thought the user ended; "Thought" otherwise.
    var word: String? = nil

    var text: String { passes.joined(separator: "\n\n") }

    /// "Thought 14s".
    var title: String {
        let word = word ?? String(localized: "Thought")
        guard let seconds, seconds.isFinite, seconds >= 0.5 else { return word }
        let time = seconds < 60 ? "\(Int(seconds.rounded()))s" : PlanFeedTiming.clock(seconds)
        return word + " " + time
    }
}

/// A thought: closed, its last phrases, which is what the model decided;
/// open, the whole chain with that part brighter.
struct FeedThoughtBlock: View {
    let thought: FeedThought
    let expanded: Bool
    let toggle: () -> Void
    var copy: (() -> Void)? = nil
    var openInWindow: (() -> Void)? = nil
    @Environment(\.colorSchemeContrast) private var contrast

    private var muted: Color { RunMarkPalette.mutedText(increasedContrast: contrast == .increased) }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if expanded {
                HStack(spacing: 8) {
                    Button(action: toggle) {
                        HStack(spacing: 8) {
                            FeedChevron(expanded: true)
                            Text(verbatim: thought.title).font(FeedType.thoughtMedium).foregroundStyle(LLMiniUI.textSecondary)
                            if let tokens = thought.tokens {
                                Text("\(tokens.formatted()) tokens").font(FeedType.thought).monospacedDigit()
                            }
                        }
                        .foregroundStyle(muted)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(thought.title)
                    .accessibilityValue(String(localized: "Expanded"))
                    .accessibilityIdentifier("feed-thought-toggle")
                    Spacer(minLength: 0)
                    if let copy {
                        TranscriptIconButton(symbol: "doc.on.doc", help: String(localized: "Copy reasoning"), action: copy)
                    }
                    if let openInWindow {
                        TranscriptIconButton(symbol: "arrow.up.left.and.arrow.down.right",
                            help: String(localized: "Open in a window"), action: openInWindow)
                    }
                }
                VStack(alignment: .leading, spacing: 8) {
                    let chain = ThoughtExcerpt.chain(ToolResultRenderPolicy.preview(thought.text).text)
                    ForEach(Array(chain.enumerated()), id: \.offset) { _, paragraph in
                        if paragraph.appNote != nil {
                            // Why the thought ends here: the app closed it, in the app's own quiet words.
                            Text(verbatim: paragraph.text)
                                .font(FeedType.note).italic()
                                .foregroundStyle(muted)
                                .fixedSize(horizontal: false, vertical: true)
                                .accessibilityIdentifier("feed-thought-app-note")
                        } else if paragraph.isCode {
                            Text(verbatim: paragraph.text)
                                .font(FeedType.mono).lineSpacing(3)
                                .foregroundStyle(muted)
                                .fixedSize(horizontal: false, vertical: true)
                        } else {
                            Text(verbatim: paragraph.text)
                                .foregroundStyle(paragraph.isConclusion ? LLMiniUI.textPrimary : muted)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                .font(FeedType.thought).lineSpacing(FeedType.thoughtLeading + 0.7)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 14).padding(.vertical, 10)
                .background(LLMiniUI.box, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                .padding(.leading, 18)
                .accessibilityIdentifier("feed-thought-chain")
            } else {
                Button(action: toggle) {
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        FeedChevron(expanded: false).alignmentGuide(.firstTextBaseline) { $0[.bottom] - 1 }
                        (Text(verbatim: thought.title).font(FeedType.thoughtMedium).foregroundColor(LLMiniUI.textSecondary)
                            + Text(verbatim: "  " + ThoughtExcerpt.lastPhrases(thought.text)))
                            .font(FeedType.thought).lineSpacing(FeedType.thoughtLeading)
                            .lineLimit(2).truncationMode(.tail)
                            .multilineTextAlignment(.leading)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .foregroundStyle(muted)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(thought.title + ", " + ThoughtExcerpt.lastPhrases(thought.text))
                .accessibilityValue(String(localized: "Collapsed"))
                .accessibilityIdentifier("feed-thought-toggle")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("feed-thought")
    }
}

/// The model thinking now: its reasoning as it is written, the sentence being
/// written brighter, and a blue caret. A long thought keeps a window of its
/// last lines, where a line once written stays as it is and the older ones
/// leave at the top; a click opens all of it.
struct FeedThinkingBlock: View {
    /// What is already written, ending with what separates it from the
    /// sentence being written, and that sentence.
    let settled: String
    let writing: String
    /// "0:07" of a still picture; a live block counts from `startedAt`.
    var elapsed: String? = nil
    var startedAt: Date? = nil
    /// All of the thought, not the window of its last lines.
    var expanded = false
    var toggle: (() -> Void)? = nil
    @Environment(\.colorSchemeContrast) private var contrast

    private var muted: Color { RunMarkPalette.mutedText(increasedContrast: contrast == .increased) }
    private var live: Color { RunMarkPalette.color(.live, increasedContrast: contrast == .increased) }

    /// The whole text at its own height: the window cuts it, never the text itself.
    private var thought: some View {
        (Text(verbatim: settled).foregroundColor(muted)
            + Text(verbatim: writing).foregroundColor(LLMiniUI.textSecondary)
            + Text(verbatim: "▏").foregroundColor(live))
            .font(FeedType.thought).lineSpacing(FeedType.thoughtLeading)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 10) {
                FeedMark(kind: .working).frame(width: 7)
                Text("Thinking").font(FeedType.textMedium).foregroundStyle(LLMiniUI.textPrimary)
                if let startedAt {
                    FeedClock(startedAt: startedAt)
                } else if let elapsed {
                    Text(verbatim: elapsed).font(FeedType.mono).monospacedDigit().foregroundStyle(muted)
                }
            }
            if !(settled + writing).isEmpty {
                // A short thought stands whole; a long one shows its last lines,
                // and the line leaving at the top fades instead of being cut.
                FeedTailWindow(height: expanded ? .infinity : FeedMetrics.liveThoughtWindow) { thought }
                    .clipped()
                    .mask {
                        GeometryReader { geometry in
                            let cut = !expanded && geometry.size.height >= FeedMetrics.liveThoughtWindow - 0.5
                            VStack(spacing: 0) {
                                LinearGradient(colors: [cut ? .clear : .black, .black], startPoint: .top, endPoint: .bottom)
                                    .frame(height: FeedMetrics.thoughtLine)
                                Color.black
                            }
                        }
                    }
                .padding(.leading, 17)
                .contentShape(Rectangle())
                .onTapGesture { toggle?() }
                .help(toggle == nil ? "" : (expanded ? String(localized: "Show the last lines") : String(localized: "Show the whole thought")))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(String(localized: "Thinking"))
        .accessibilityIdentifier("feed-thinking")
    }
}

/// A window of fixed height on the end of its content: the content keeps its
/// own height and stands on the window's bottom edge, so what does not fit
/// leaves at the top.
struct FeedTailWindow: Layout {
    let height: CGFloat

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let content = subviews.first else { return .zero }
        let size = content.sizeThatFits(.init(width: proposal.width, height: nil))
        return CGSize(width: proposal.width ?? size.width, height: min(size.height, height))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard let content = subviews.first else { return }
        let size = content.sizeThatFits(.init(width: bounds.width, height: nil))
        content.place(at: CGPoint(x: bounds.minX, y: bounds.maxY - size.height), anchor: .topLeading,
                      proposal: .init(width: bounds.width, height: size.height))
    }
}

/// A tool call being written: the eye, "Writing" and the tool, what it has
/// written so far, and its last lines fading at the top.
struct FeedWritingCallBlock: View {
    let call: FeedWritingCall
    @Environment(\.colorSchemeContrast) private var contrast

    private var muted: Color { RunMarkPalette.mutedText(increasedContrast: contrast == .increased) }
    static let line: CGFloat = 19

    var body: some View {
        VStack(alignment: .leading, spacing: 7) {
            HStack(alignment: .firstTextBaseline, spacing: 9) {
                EyeMark(behaviour: .writing, side: 18).alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + 4.5 }
                    .accessibilityHidden(true)
                Text("Writing").font(FeedType.textMedium).foregroundStyle(LLMiniUI.textPrimary)
                Text(verbatim: call.tool).font(FeedType.text).foregroundStyle(LLMiniUI.textSecondary)
                    .lineLimit(1).truncationMode(.middle)
                Spacer(minLength: 8)
                if let counter = call.counter {
                    Text(verbatim: counter).font(FeedType.note).monospacedDigit().foregroundStyle(muted)
                        .lineLimit(1).fixedSize()
                        .accessibilityIdentifier("feed-writing-counter")
                }
            }
            if !call.tail.isEmpty {
                VStack(alignment: .leading, spacing: 0) {
                    ForEach(Array(call.tail.enumerated()), id: \.offset) { index, line in
                        Text(verbatim: line.isEmpty ? " " : line)
                            .font(.system(size: 11.5, design: .monospaced))
                            .foregroundStyle(index == call.tail.count - 1 ? LLMiniUI.textPrimary : LLMiniUI.textSecondary)
                            .lineLimit(1).truncationMode(.tail)
                            .frame(height: Self.line, alignment: .leading)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .mask {
                    LinearGradient(stops: [.init(color: call.tail.count > 2 ? .clear : .black, location: 0),
                                           .init(color: .black, location: 0.5)],
                                   startPoint: .top, endPoint: .bottom)
                }
                .padding(.leading, 27)
                .accessibilityIdentifier("feed-writing-tail")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("feed-writing-call")
    }
}

// MARK: - Commands

struct FeedCommand: Equatable, Identifiable {
    enum Outcome: Equatable { case succeeded, failed, running }
    let id: String
    /// The command in full, on one line.
    let text: String
    var outcome = Outcome.succeeded
    /// "3.1s"; "0:12" for a command that is running.
    var duration: String? = nil
    /// "0": a one-line output, shown after an arrow.
    var result: String? = nil
    /// The first line of what went wrong.
    var error: String? = nil
    var exitCode: Int? = nil
    /// The output for the open row: its last lines.
    var output: String = ""

    var exitText: String? { exitCode.map { String(localized: "exit \($0)") } }

    static func oneLine(_ command: String) -> String {
        command.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }.joined(separator: "; ")
    }

    /// "CalculatorView.swift:42: cannot find 'engine' in scope" from a
    /// compiler line; otherwise the first line that says something.
    static func errorLine(in output: String) -> String? {
        let lines = output.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        guard let line = lines.first(where: { $0.contains("error:") }) ?? lines.first(where: { $0.lowercased().contains("error") })
            ?? lines.first else { return nil }
        if let regex = try? NSRegularExpression(pattern: #"^(?:.*/)?([^/:\s]+):(\d+):(?:\d+:)? error: (.+)$"#),
           let match = regex.firstMatch(in: line, range: NSRange(line.startIndex..., in: line)),
           let file = Range(match.range(at: 1), in: line), let row = Range(match.range(at: 2), in: line),
           let message = Range(match.range(at: 3), in: line) {
            return "\(line[file]):\(line[row]): \(line[message])"
        }
        if let range = line.range(of: "error: ") , line.distance(from: line.startIndex, to: range.lowerBound) < 12 {
            return String(line[range.upperBound...])
        }
        return String(line.prefix(240))
    }

    /// A value the command printed, worth showing in the row: `→ 0`. A
    /// sentence such as "Build complete!" is not a value.
    static func inlineResult(_ output: String) -> String? {
        let lines = output.split(whereSeparator: \.isNewline).map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        guard lines.count == 1, let line = lines.first, line.count <= 16 else { return nil }
        return line
    }
}

/// Commands that follow one another, as one monospaced block: each in full,
/// its duration, `→ result`; a failed one says what went wrong first, in red,
/// with its exit code. A click opens a command's output.
struct FeedCommandsBlock: View {
    let commands: [FeedCommand]
    var expandedIDs: Set<String> = []
    var showsAll = false
    var toggle: ((FeedCommand) -> Void)? = nil
    var toggleAll: (() -> Void)? = nil
    var copyOutput: ((FeedCommand) -> Void)? = nil
    var openOutput: ((FeedCommand) -> Void)? = nil
    @Environment(\.colorSchemeContrast) private var contrast

    private var muted: Color { RunMarkPalette.mutedText(increasedContrast: contrast == .increased) }
    private var folds: Bool { commands.count > FeedMetrics.commandsFoldAbove && !showsAll }
    private var shown: [FeedCommand] { folds ? Array(commands.suffix(FeedMetrics.commandsShown)) : commands }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            if commands.count > FeedMetrics.commandsFoldAbove, let toggleAll {
                let hidden = commands.count - FeedMetrics.commandsShown
                let failed = commands.dropLast(FeedMetrics.commandsShown).filter { $0.outcome == .failed }.count
                Button(action: toggleAll) {
                    HStack(spacing: 10) {
                        FeedChevron(expanded: showsAll).frame(width: 12)
                        Text(verbatim: earlierCaption(hidden: hidden, failed: failed))
                            .lineLimit(1).truncationMode(.tail)
                        Spacer(minLength: 0)
                    }
                    .foregroundStyle(muted)
                    .padding(.horizontal, 14).padding(.vertical, 5)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityValue(showsAll ? String(localized: "Expanded") : String(localized: "Collapsed"))
                .accessibilityIdentifier("feed-commands-earlier")
            }
            ForEach(shown) { command in
                if expandedIDs.contains(command.id) {
                    openRow(command, isLast: command.id == shown.last?.id)
                } else {
                    closedRow(command)
                }
            }
        }
        .font(FeedType.monoCommand)
        .padding(.vertical, 6)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(LLMiniUI.box, in: RoundedRectangle(cornerRadius: FeedMetrics.commandsRadius, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(String(localized: "Commands"))
        .accessibilityIdentifier("feed-commands")
    }

    private func earlierCaption(hidden: Int, failed: Int) -> String {
        let earlier = String(localized: "\(hidden) earlier commands")
        return failed > 0 ? earlier + " · " + String(localized: "\(failed) failed") : earlier
    }

    private func mark(_ command: FeedCommand) -> FeedMark.Kind {
        switch command.outcome {
        case .succeeded: .succeeded
        case .failed: .failed
        case .running: .running
        }
    }

    private func label(_ command: FeedCommand) -> String {
        let state = FeedMark(kind: mark(command)).label
        return [command.text, state, command.error, command.exitText, command.result, command.duration]
            .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: ", ")
    }

    @ViewBuilder private func closedRow(_ command: FeedCommand) -> some View {
        let content = VStack(alignment: .leading, spacing: 2) {
            HStack(alignment: .center, spacing: 10) {
                FeedMark(kind: mark(command))
                HStack(spacing: 10) {
                    Text(verbatim: command.text)
                        .foregroundStyle(command.outcome == .running ? LLMiniUI.textPrimary : LLMiniUI.textSecondary)
                        .lineLimit(1).truncationMode(.tail)
                    if let result = command.result, command.outcome == .succeeded {
                        Text(verbatim: "→ " + result).foregroundStyle(muted).lineLimit(1).fixedSize()
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                if let duration = command.duration {
                    Text(verbatim: duration).font(FeedType.mono).monospacedDigit()
                        .foregroundStyle(command.outcome == .running ? LLMiniUI.textSecondary : muted).fixedSize()
                }
            }
            if command.outcome == .failed, command.error != nil || command.exitCode != nil {
                HStack(alignment: .center, spacing: 10) {
                    Color.clear.frame(width: 12, height: 1)
                    Text(verbatim: command.error ?? "")
                        .lineLimit(1).truncationMode(.tail)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    if let exit = command.exitText { Text(verbatim: exit).fixedSize() }
                }
                .font(FeedType.mono).foregroundStyle(LLMiniUI.danger)
            }
        }
        .padding(.horizontal, 14).padding(.vertical, 5)
        .frame(maxWidth: .infinity, alignment: .leading)
        .contentShape(Rectangle())
        if let toggle, command.outcome != .running {
            Button { toggle(command) } label: { content }
                .buttonStyle(.plain)
                .help(command.text)
                .accessibilityLabel(label(command))
                .accessibilityValue(String(localized: "Collapsed"))
                .accessibilityIdentifier("feed-command")
        } else {
            content
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(label(command))
                .accessibilityIdentifier("feed-command")
        }
    }

    private func openRow(_ command: FeedCommand, isLast: Bool) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(alignment: .center, spacing: 10) {
                Button { toggle?(command) } label: {
                    HStack(alignment: .center, spacing: 10) {
                        FeedMark(kind: mark(command))
                        Text(verbatim: command.text).foregroundStyle(LLMiniUI.textSecondary)
                            .lineLimit(3).multilineTextAlignment(.leading)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Text(verbatim: [command.exitText, command.duration].compactMap { $0 }.joined(separator: " · "))
                            .font(FeedType.mono).monospacedDigit()
                            .foregroundStyle(command.outcome == .failed ? LLMiniUI.danger : muted).fixedSize()
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(label(command))
                .accessibilityValue(String(localized: "Expanded"))
                .accessibilityIdentifier("feed-command")
                if let copyOutput {
                    FeedIconButton(symbol: "doc.on.doc", help: String(localized: "Copy output")) { copyOutput(command) }
                        .accessibilityIdentifier("feed-command-copy")
                }
                if let openOutput {
                    FeedIconButton(symbol: "arrow.up.left.and.arrow.down.right", help: String(localized: "Open in a window")) {
                        openOutput(command)
                    }
                    .accessibilityIdentifier("feed-command-open")
                }
            }
            .padding(.leading, 14).padding(.trailing, 8).padding(.vertical, 6)
            Rectangle().fill(LLMiniUI.line).frame(height: 1)
            FeedCommandOutput(text: command.output)
                .padding(.leading, 36).padding(.trailing, 14).padding(.top, 10).padding(.bottom, isLast ? 6 : 12)
            if !isLast { Rectangle().fill(LLMiniUI.line).frame(height: 1) }
        }
    }
}

private struct FeedIconButton: View {
    let symbol: String
    let help: String
    let action: () -> Void
    @Environment(\.colorSchemeContrast) private var contrast
    var body: some View {
        Button(action: action) {
            Image(systemName: symbol).font(.system(size: 12))
                .foregroundStyle(RunMarkPalette.mutedText(increasedContrast: contrast == .increased))
                .frame(width: 28, height: 28)
                .contentShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
        }
        .buttonStyle(.plain)
        .help(help)
        .accessibilityLabel(help)
    }
}

/// A command's output: grey, the lines that name an error brighter and the
/// word "error:" red.
struct FeedCommandOutput: View {
    let text: String
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        Text(Self.attributed(text.isEmpty ? String(localized: "No text was returned.") : text,
                             muted: RunMarkPalette.mutedText(increasedContrast: contrast == .increased)))
            .font(FeedType.mono).lineSpacing(4)
            .textSelection(.enabled)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            .accessibilityIdentifier("feed-command-output")
    }

    static func attributed(_ text: String, muted: Color) -> AttributedString {
        var result = AttributedString()
        let lines = text.components(separatedBy: "\n")
        for (index, line) in lines.enumerated() {
            var piece = AttributedString(line + (index + 1 < lines.count ? "\n" : ""))
            if line.contains("error:") {
                piece.swiftUI.foregroundColor = LLMiniUI.textSecondary
                if let range = piece.range(of: "error:") { piece[range].swiftUI.foregroundColor = LLMiniUI.danger }
            } else {
                piece.swiftUI.foregroundColor = muted
            }
            result.append(piece)
        }
        return result
    }
}

// MARK: - Files

struct FeedFile: Equatable, Identifiable {
    let id: String
    let path: String
    var created = false
    var deleted = false
    var added: Int? = nil
    var removed: Int? = nil
    /// More than one change of the file stands behind this row.
    var edits = 1

    var action: String {
        deleted ? String(localized: "Deleted") : created ? String(localized: "Created") : String(localized: "Edited")
    }
}

/// A file the model created or changed, with its line counts. A click opens
/// what changed.
struct FeedFileRow: View {
    let file: FeedFile
    var expanded = false
    var toggle: (() -> Void)? = nil
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        let muted = RunMarkPalette.mutedText(increasedContrast: contrast == .increased)
        let row = HStack(alignment: .center, spacing: 8) {
            Image(systemName: "doc").font(.system(size: 11.5)).foregroundStyle(muted).frame(width: 13)
                .accessibilityHidden(true)
            Text(verbatim: file.action).font(FeedType.quiet).foregroundStyle(muted).fixedSize()
            Text(verbatim: file.path).font(FeedType.monoCommand).foregroundStyle(LLMiniUI.textSecondary)
                .lineLimit(1).truncationMode(.middle)
            FeedLineCounts(added: file.added, removed: file.removed)
            if file.edits > 1 {
                Text(verbatim: "×\(file.edits)").font(FeedType.mono).foregroundStyle(muted).fixedSize()
            }
            Spacer(minLength: 0)
        }
        .frame(minHeight: 20)
        .contentShape(Rectangle())
        let label = [file.action, file.path, file.added.map { "+\($0)" }, file.removed.flatMap { $0 > 0 ? "−\($0)" : nil }]
            .compactMap { $0 }.joined(separator: " ")
        if let toggle {
            Button(action: toggle) { row }
                .buttonStyle(.plain)
                .help(file.path)
                .accessibilityLabel(label)
                .accessibilityValue(expanded ? String(localized: "Expanded") : String(localized: "Collapsed"))
                .accessibilityIdentifier("feed-file")
        } else {
            row.accessibilityElement(children: .ignore).accessibilityLabel(label)
                .accessibilityIdentifier("feed-file")
        }
    }
}

// MARK: - The prompt, a scheduled task, a note

/// The user's task: three lines, the rest on click.
struct FeedPromptBubble<Accessory: View>: View {
    let text: AttributedString
    let collapses: Bool
    @Binding var expanded: Bool
    var maximumWidthShare: CGFloat = 0.82
    @ViewBuilder var accessory: Accessory
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        FeedTrailingLayout(share: maximumWidthShare) { bubble }
    }

    private var bubble: some View {
        VStack(alignment: .leading, spacing: 6) {
            accessory
            Text(text)
                .font(FeedType.text).lineSpacing(FeedType.textLeading)
                .foregroundStyle(LLMiniUI.textPrimary)
                .multilineTextAlignment(.leading)
                .lineLimit(collapses && !expanded ? 3 : nil)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
            if collapses {
                Button(expanded ? String(localized: "Show less") : String(localized: "Show more")) { expanded.toggle() }
                    .buttonStyle(FeedLinkStyle())
                    .accessibilityIdentifier("user-message-show-more")
            }
        }
        .padding(.horizontal, 16).padding(.vertical, 12)
        .background(LLMiniUI.box, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
    }
}

/// Content on the right, no wider than a share of the column.
struct FeedTrailingLayout: Layout {
    var share: CGFloat = 0.82

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let child = subviews.first else { return .zero }
        let available = proposal.width.flatMap { $0.isFinite ? $0 : nil }
        let size = child.sizeThatFits(.init(width: available.map { $0 * share }, height: nil))
        return CGSize(width: available ?? size.width, height: size.height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard let child = subviews.first else { return }
        let size = child.sizeThatFits(.init(width: bounds.width * share, height: nil))
        child.place(at: CGPoint(x: bounds.maxX - size.width, y: bounds.minY),
                    proposal: .init(width: size.width, height: size.height))
    }
}

struct FeedScheduledTask: Equatable {
    let title: String
    /// "started 4:00 AM".
    let started: String?
    let instructions: String
    /// "Once · Agent · Agents-A1-4bit · a1-4bit · Full access".
    let facts: [String]
}

/// A run a schedule started: the task's card stands where the long message
/// with its instructions would.
struct FeedScheduledTaskCard: View {
    let task: FeedScheduledTask
    var edit: (() -> Void)? = nil
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        let muted = RunMarkPalette.mutedText(increasedContrast: contrast == .increased)
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .center, spacing: 8) {
                Image(systemName: "clock").font(.system(size: 12.5)).foregroundStyle(LLMiniUI.textSecondary)
                    .frame(width: 14).accessibilityHidden(true)
                Text(verbatim: task.title).font(FeedType.textMedium).foregroundStyle(LLMiniUI.textPrimary)
                    .lineLimit(1).truncationMode(.tail).layoutPriority(1)
                Text(verbatim: [String(localized: "Scheduled task"), task.started].compactMap { $0 }.joined(separator: " · "))
                    .font(FeedType.quiet).foregroundStyle(muted).lineLimit(1).truncationMode(.tail)
                Spacer(minLength: 8)
                if let edit {
                    Button(String(localized: "Edit task"), action: edit)
                        .buttonStyle(FeedLinkStyle(strong: true))
                        .fixedSize()
                        .accessibilityIdentifier("feed-scheduled-edit")
                }
            }
            Text(verbatim: FeedCommand.oneLine(task.instructions))
                .font(FeedType.thought).foregroundStyle(LLMiniUI.textSecondary)
                .lineLimit(1).truncationMode(.tail)
                .help(task.instructions)
            if !task.facts.isEmpty {
                Text(verbatim: task.facts.joined(separator: " · "))
                    .font(FeedType.note).foregroundStyle(muted).lineLimit(1).truncationMode(.tail)
            }
        }
        .padding(.horizontal, 16).padding(.top, 12).padding(.bottom, 13)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(LLMiniUI.box, in: RoundedRectangle(cornerRadius: FeedMetrics.cardRadius, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("feed-scheduled-task")
    }
}

/// A scheduled occurrence that was skipped or could not start. Nothing ran,
/// so there is no message to show: the card says what happened, why, and
/// offers what fixes it.
struct FeedScheduledNoticeCard: View {
    let notice: ScheduledTaskNotice
    /// An action of this card is at work.
    var isBusy = false
    /// What the last action answered, when it failed.
    var errorMessage: String? = nil
    let perform: (ScheduledTaskNotice.Action) -> Void
    @Environment(\.colorSchemeContrast) private var contrast

    static func title(_ action: ScheduledTaskNotice.Action) -> String {
        switch action {
        case .allowApp(let app): String(localized: "Allow \(app) for this task")
        case .runNow: String(localized: "Run now")
        case .editTask: String(localized: "Edit task")
        }
    }

    static func identifier(_ action: ScheduledTaskNotice.Action) -> String {
        switch action {
        case .allowApp: "feed-scheduled-notice-allow"
        case .runNow: "feed-scheduled-notice-run"
        case .editTask: "feed-scheduled-notice-edit"
        }
    }

    var body: some View {
        let muted = RunMarkPalette.mutedText(increasedContrast: contrast == .increased)
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .center, spacing: 8) {
                Image(systemName: "clock").font(.system(size: 12.5)).foregroundStyle(LLMiniUI.textSecondary)
                    .frame(width: 14).accessibilityHidden(true)
                Text(verbatim: notice.title).font(FeedType.textMedium).foregroundStyle(LLMiniUI.textPrimary)
                    .lineLimit(1).truncationMode(.tail).layoutPriority(1)
                Text(verbatim: String(localized: "Scheduled task") + " · " + notice.caption)
                    .font(FeedType.quiet).foregroundStyle(muted).lineLimit(1).truncationMode(.tail)
                Spacer(minLength: 0)
            }
            Text(verbatim: errorMessage ?? notice.reason)
                .font(FeedType.thought).lineSpacing(FeedType.thoughtLeading)
                .foregroundStyle(errorMessage == nil ? LLMiniUI.textSecondary : LLMiniUI.critical)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
                .accessibilityIdentifier("feed-scheduled-notice-reason")
            HStack(spacing: 8) {
                ForEach(Array(notice.actions.enumerated()), id: \.offset) { index, action in
                    Button(Self.title(action)) { perform(action) }
                        .buttonStyle(FeedActionStyle(kind: index == 0 ? .secondary : .plain))
                        .accessibilityIdentifier(Self.identifier(action))
                }
            }
            .disabled(isBusy)
        }
        .padding(.horizontal, 16).padding(.top, 12).padding(.bottom, 12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(LLMiniUI.box, in: RoundedRectangle(cornerRadius: FeedMetrics.cardRadius, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("feed-scheduled-notice")
    }
}

/// A note the user added while the model worked.
struct FeedNoteBubble: View {
    /// "Note · read before step 6".
    let caption: String
    let text: AttributedString
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        FeedTrailingLayout(share: 0.88) { note }
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("feed-note")
    }

    private var note: some View {
        VStack(alignment: .trailing, spacing: 4) {
            Text(verbatim: caption).font(FeedType.small)
                .foregroundStyle(RunMarkPalette.mutedText(increasedContrast: contrast == .increased))
                .accessibilityIdentifier("user-message-delivered")
            Text(text)
                .font(FeedType.text).lineSpacing(FeedType.textLeading)
                .foregroundStyle(LLMiniUI.textPrimary)
                .multilineTextAlignment(.leading)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.horizontal, 14).padding(.vertical, 10)
                .background(LLMiniUI.box, in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        }
    }
}

// MARK: - A step that stopped

/// Under a stopped step: what can be done about it.
struct FeedStoppedActions: View {
    /// "Retry step", "Resume".
    var primaryTitle: String? = nil
    var primary: (() -> Void)? = nil
    var continueWithNote: (() -> Void)? = nil
    var disabled = false

    var body: some View {
        HStack(spacing: 8) {
            if let primaryTitle, let primary {
                Button(primaryTitle, action: primary)
                    .buttonStyle(FeedActionStyle(kind: .secondary))
                    .accessibilityIdentifier("feed-step-retry")
            }
            if let continueWithNote {
                Button(String(localized: "Continue with a note"), action: continueWithNote)
                    .buttonStyle(FeedActionStyle(kind: .plain))
                    .accessibilityIdentifier("feed-step-continue")
            }
        }
        .disabled(disabled)
        .padding(.leading, FeedMetrics.contentInset)
    }
}

// MARK: - The run's summary

struct FeedRunSummary: Equatable {
    enum Outcome: Equatable { case done, stopped, failed }
    var outcome = Outcome.done
    /// "31 min".
    var duration: String? = nil
    var stepsDone: Int? = nil
    var stepsTotal: Int? = nil
    /// "3.1 tok/s".
    var speed: String? = nil
    var filesChanged: Int? = nil
    var added: Int? = nil
    var removed: Int? = nil
    var testsPassed: Int? = nil
    /// A run that is only paused says so instead of "Stopped".
    var pausedTitle: String? = nil

    var title: String {
        if let pausedTitle { return pausedTitle }
        switch outcome {
        case .done: return duration.map { String(localized: "Done in \($0)") } ?? String(localized: "Done")
        case .stopped, .failed:
            return duration.map { String(localized: "Stopped after \($0)") } ?? String(localized: "Stopped")
        }
    }

    var caption: String {
        var parts: [String] = []
        if let stepsDone, let stepsTotal, stepsTotal > 0 {
            parts.append(String(localized: "\(stepsDone) of \(stepsTotal) steps"))
        }
        if let speed { parts.append(String(localized: "\(speed) on average")) }
        return parts.joined(separator: " · ")
    }
}

/// The end of a finished run: how long it took, how far the plan got, what
/// changed and what passed, and the two things to do next.
struct FeedRunSummaryBlock: View {
    let summary: FeedRunSummary
    var showChanges: (() -> Void)? = nil
    var changesShown = false
    var runDetails: (() -> Void)? = nil
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        let muted = RunMarkPalette.mutedText(increasedContrast: contrast == .increased)
        VStack(alignment: .leading, spacing: 10) {
            HStack(alignment: .center, spacing: 10) {
                FeedMark(kind: summary.outcome == .done ? .done : summary.outcome == .failed ? .stopped : .paused, strong: true)
                    .frame(width: 13)
                Text(verbatim: summary.title).font(FeedType.textMedium).foregroundStyle(LLMiniUI.textPrimary)
                    .accessibilityIdentifier("feed-summary-title")
                if !summary.caption.isEmpty {
                    Text(verbatim: summary.caption).font(FeedType.quiet).monospacedDigit().foregroundStyle(muted)
                        .lineLimit(1).truncationMode(.tail)
                }
                Spacer(minLength: 0)
            }
            if let facts {
                facts.font(FeedType.quiet).foregroundStyle(LLMiniUI.textSecondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("feed-summary-facts")
            }
            if showChanges != nil || runDetails != nil {
                HStack(spacing: 8) {
                    if let showChanges {
                        Button(changesShown ? String(localized: "Hide changes") : String(localized: "Show changes"), action: showChanges)
                            .buttonStyle(FeedActionStyle(kind: .secondary, height: 30))
                            .accessibilityIdentifier("feed-summary-show-changes")
                    }
                    if let runDetails {
                        Spacer(minLength: 8)
                        Button(String(localized: "Run details…"), action: runDetails)
                            .buttonStyle(FeedLinkStyle())
                            .accessibilityIdentifier("feed-summary-details")
                    }
                }
            }
        }
        .padding(.horizontal, 16).padding(.vertical, 14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(LLMiniUI.box, in: RoundedRectangle(cornerRadius: FeedMetrics.cardRadius, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("agent-run-summary")
    }

    /// "9 files changed +412 −18 · 18 tests passed".
    private var facts: Text? {
        var parts: [Text] = []
        if let files = summary.filesChanged {
            var text = Text("\(files) files changed")
            if let added = summary.added {
                text = text + Text(verbatim: " +\(added.formatted())").font(FeedType.mono).foregroundColor(LLMiniUI.diffAdded)
            }
            if let removed = summary.removed {
                text = text + Text(verbatim: " −\(removed.formatted())").font(FeedType.mono).foregroundColor(LLMiniUI.danger)
            }
            parts.append(text)
        }
        if let tests = summary.testsPassed { parts.append(Text("\(tests) tests passed")) }
        guard var result = parts.first else { return nil }
        for part in parts.dropFirst() { result = result + Text(verbatim: " · ") + part }
        return result
    }
}

// MARK: - Waiting for the user

struct FeedApproval: Equatable {
    /// The permission window's sentence: "The agent wants to change AGENTS.md."
    let sentence: String
    /// Its quiet line: the path and the size of the change.
    var subline: String? = nil
    var mainTitle = String(localized: "Allow")
    var declineTitle = String(localized: "Don’t allow")
    var showsDiff = false

    /// The same words and answers as the permission window.
    init(_ presentation: ApprovalPresentation) {
        sentence = presentation.sentence
        subline = presentation.subline
        mainTitle = presentation.mainTitle
        declineTitle = presentation.declineTitle ?? String(localized: "Don’t allow")
        if case .diff = presentation.content { showsDiff = true }
    }

    init(sentence: String, subline: String? = nil, showsDiff: Bool = false) {
        self.sentence = sentence
        self.subline = subline
        self.showsDiff = showsDiff
    }
}

/// The run waits for the user: the eye, the request's sentence and its answers.
struct FeedApprovalBlock: View {
    let approval: FeedApproval
    var showDetails: (() -> Void)? = nil
    var allow: (() -> Void)? = nil
    var deny: (() -> Void)? = nil

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top, spacing: 10) {
                ApprovalEye(side: 16).padding(.top, 1)
                VStack(alignment: .leading, spacing: 3) {
                    Text(verbatim: approval.sentence).font(.system(size: 14, weight: .semibold))
                        .foregroundStyle(LLMiniUI.textPrimary).fixedSize(horizontal: false, vertical: true)
                    if approval.subline != nil || showDetails != nil {
                        HStack(spacing: 0) {
                            if let subline = approval.subline {
                                Text(verbatim: subline).font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                                    .lineLimit(1).truncationMode(.middle)
                            }
                            if let showDetails {
                                if approval.subline != nil {
                                    Text(verbatim: " · ").font(.system(size: 12)).foregroundStyle(LLMiniUI.textMuted)
                                }
                                Button(approval.showsDiff ? String(localized: "Show diff") : String(localized: "Details"), action: showDetails)
                                    .buttonStyle(.plain).font(.system(size: 12, weight: .medium))
                                    .foregroundStyle(LLMiniUI.textPrimary).fixedSize()
                                    .accessibilityIdentifier("feed-approval-details")
                            }
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            if allow != nil || deny != nil {
                HStack(spacing: 8) {
                    Spacer(minLength: 0)
                    if let deny {
                        Button(approval.declineTitle, action: deny)
                            .buttonStyle(ApprovalButtonStyle())
                            .accessibilityIdentifier("feed-approval-deny")
                    }
                    if let allow {
                        Button(approval.mainTitle, action: allow)
                            .buttonStyle(ApprovalButtonStyle(main: true))
                            .accessibilityIdentifier("feed-approval-allow")
                    }
                }
            }
        }
        .padding(.horizontal, 18).padding(.top, 14).padding(.bottom, 14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(LLMiniUI.raised, in: RoundedRectangle(cornerRadius: FeedMetrics.cardRadius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: FeedMetrics.cardRadius, style: .continuous).strokeBorder(LLMiniUI.divider))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(String(localized: "Waiting for you"))
        .accessibilityIdentifier("feed-approval")
    }
}

// MARK: - A pass that was cut

/// A pass that did not end by itself: one quiet grey line with the reason.
/// What the pass kept, its thought and the beginning of its text, opens on click.
struct FeedCutPassBlock: View {
    /// "The response reached the output limit."
    let words: String
    let kept: String
    let expanded: Bool
    let toggle: () -> Void
    @Environment(\.colorSchemeContrast) private var contrast

    private var muted: Color { RunMarkPalette.mutedText(increasedContrast: contrast == .increased) }

    private var line: some View {
        HStack(alignment: .center, spacing: 8) {
            if !kept.isEmpty { FeedChevron(expanded: expanded) }
            Text(verbatim: words).font(FeedType.quiet).lineLimit(1).truncationMode(.tail)
            Spacer(minLength: 0)
        }
        .foregroundStyle(muted)
        .frame(minHeight: 20)
        .contentShape(Rectangle())
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if kept.isEmpty {
                line.accessibilityElement(children: .combine)
            } else {
                Button(action: toggle) { line }
                    .buttonStyle(.plain)
                    .accessibilityLabel(words)
                    .accessibilityValue(expanded ? String(localized: "Expanded") : String(localized: "Collapsed"))
                    .accessibilityIdentifier("feed-cut-pass-toggle")
            }
            if expanded, !kept.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(Array(ThoughtExcerpt.paragraphs(ToolResultRenderPolicy.preview(kept).text).enumerated()), id: \.offset) { _, paragraph in
                        Text(verbatim: paragraph).fixedSize(horizontal: false, vertical: true)
                    }
                }
                .font(FeedType.thought).lineSpacing(FeedType.thoughtLeading + 0.7)
                .foregroundStyle(muted)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 14).padding(.vertical, 10)
                .background(LLMiniUI.box, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                .padding(.leading, 18)
                .accessibilityIdentifier("feed-cut-pass-kept")
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("feed-cut-pass")
    }
}

// MARK: - A quiet line

/// A notice that needs no more than a line: the context was compacted.
struct FeedRuleNote: View {
    let text: String
    @Environment(\.colorSchemeContrast) private var contrast

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            Rectangle().fill(RunMarkPalette.hairline(increasedContrast: contrast == .increased)).frame(height: 1)
            Text(verbatim: text).font(FeedType.note).monospacedDigit()
                .foregroundStyle(RunMarkPalette.mutedText(increasedContrast: contrast == .increased))
                .lineLimit(1).truncationMode(.tail)
                .layoutPriority(1)
            Rectangle().fill(RunMarkPalette.hairline(increasedContrast: contrast == .increased)).frame(height: 1)
        }
        .frame(height: 28)
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("feed-rule-note")
    }
}

/// "2.9 tok/s · 3.1K tokens" under a finished step.
struct FeedStepFooter: View {
    let text: String
    @Environment(\.colorSchemeContrast) private var contrast
    var body: some View {
        Text(verbatim: text).font(FeedType.mono).monospacedDigit()
            .foregroundStyle(RunMarkPalette.mutedText(increasedContrast: contrast == .increased))
            .accessibilityIdentifier("feed-step-footer")
    }
}
