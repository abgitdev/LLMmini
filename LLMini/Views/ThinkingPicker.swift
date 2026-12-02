import SwiftUI
import AppKit

/// UI choices project onto the existing preference. Opening Custom never writes
/// a preset or a sentinel; the number field commits through the existing parser.
enum ThinkingBudgetChoice: Hashable, Identifiable {
    case automatic, preset(Int), custom, unlimited

    static var choices: [Self] {
        [.automatic] + ReasoningBudgetPolicy.presetLimits.map(Self.preset) + [.custom, .unlimited]
    }
    var id: String {
        switch self {
        case .automatic: "automatic"
        case .preset(let tokens): "\(tokens)"
        case .custom: "custom"
        case .unlimited: "unlimited"
        }
    }
    static func selected(for value: Int) -> Self {
        if value == ReasoningBudgetPolicy.automaticLimit { return .automatic }
        if value == ReasoningBudgetPolicy.unlimited { return .unlimited }
        return ReasoningBudgetPolicy.presetLimits.contains(value) ? .preset(value) : .custom
    }
    func storedValue(keeping current: Int) -> Int {
        switch self {
        case .automatic: ReasoningBudgetPolicy.automaticLimit
        case .preset(let value): value
        case .custom: current
        case .unlimited: ReasoningBudgetPolicy.unlimited
        }
    }
    var title: String {
        switch self {
        case .custom: String(localized: "Custom")
        default: ReasoningBudgetPolicy.limitTitle(storedValue(keeping: 0))
        }
    }
}

/// The one Thinking menu: the same rows for every model and
/// every mode, the word first and the number as a hint. Where the app limits
/// thinking (a model whose template takes no effort word) a level is the
/// longest one thought may be, in an Agent step and a Chat reply alike:
/// Minimal 2K, Low 4K, Medium 8K, High 16K, Extra High no limit. A model
/// whose template takes the effort word offers its own words and the same
/// numbers; Onyx and external workers keep their words without a number.
enum ThinkingMenu {
    /// The levels of the menu for a model: every level where its template
    /// takes no effort word; its own words otherwise, with Minimal added where
    /// the app limits its thought (the template then receives its lowest word).
    static func levels(provider: ModelRuntimeProvider?) -> [ReasoningStrength] {
        guard let provider else { return [] }
        return offeringMinimal(provider.selectableAgentReasoningStrengths, provider: provider)
    }

    /// Minimal after Off for a model whose thought the app limits; never for
    /// Onyx or an external worker, and never into an empty list.
    static func offeringMinimal(_ levels: [ReasoningStrength], provider: ModelRuntimeProvider?) -> [ReasoningStrength] {
        guard ReasoningBudgetPolicy.limitsThought(provider), !levels.isEmpty, !levels.contains(.minimal) else { return levels }
        var result = levels
        result.insert(.minimal, at: result.first == ReasoningStrength.none ? 1 : 0)
        return result
    }

    /// The number a level stands for with this model; nil where the app sets
    /// none (an effort-word model, Off). `.some(nil)` is Extra High: no limit.
    static func tokens(_ level: ReasoningStrength, provider: ModelRuntimeProvider?,
                       defaults: UserDefaults = .standard) -> Int?? {
        guard level != .none, let provider, ReasoningBudgetPolicy.limitsThought(provider) else { return nil }
        return .some(ReasoningBudgetPolicy.chosenAgentTokens(thinkingEnabled: true, level: level,
                                                             provider: provider, defaults: defaults))
    }

    /// "4K", "No limit".
    static func size(_ tokens: Int?) -> String {
        tokens.map(ReasoningBudgetPolicy.limitTitle) ?? String(localized: "No limit")
    }

    /// The hint of a row: "4K per step" in an Agent-like mode, "4K per reply"
    /// in Chat, with the time at the model's measured speed when known; "No
    /// limit" for Extra High. Nil where the app sets no limit.
    static func hint(_ level: ReasoningStrength, provider: ModelRuntimeProvider?, agentLike: Bool,
                     tokensPerSecond: Double? = nil, defaults: UserDefaults = .standard) -> String? {
        guard let limit = tokens(level, provider: provider, defaults: defaults) else { return nil }
        guard let tokens = limit else { return String(localized: "No limit") }
        if agentLike { return ReasoningBudgetPolicy.agentBudgetSummary(tokens, tokensPerSecond: tokensPerSecond) }
        let size = ReasoningBudgetPolicy.limitTitle(tokens)
        guard let time = ReasoningBudgetPolicy.minutes(tokens, tokensPerSecond: tokensPerSecond) else {
            return String(localized: "\(size) per reply")
        }
        return String(localized: "\(size) per reply (~\(time) min)")
    }

    /// A row of a native menu: "Low · 4K per step"; the name alone without a number.
    static func rowTitle(_ level: ReasoningStrength, provider: ModelRuntimeProvider?, agentLike: Bool,
                         defaults: UserDefaults = .standard) -> String {
        guard let hint = hint(level, provider: provider, agentLike: agentLike, defaults: defaults) else {
            return level.displayName
        }
        return level.displayName + " · " + hint
    }

    /// The closed control: "Low · 4K", "Extra High · No limit"; the name
    /// alone without a number.
    static func label(_ level: ReasoningStrength, provider: ModelRuntimeProvider?,
                      defaults: UserDefaults = .standard) -> String {
        guard let limit = tokens(level, provider: provider, defaults: defaults) else { return level.displayName }
        return level.displayName + " · " + size(limit)
    }

    /// A level and its number without a model, where every level carries one
    /// (Settings: the level new chats start with).
    static func plainLabel(_ level: ReasoningStrength) -> String {
        level == .none ? level.displayName : level.displayName + " · " + size(level.thoughtTokens)
    }

    /// The caption under the menu: "Up to ~4 min per step" or "per reply" at
    /// the measured speed; Extra High on a slow model warns. Nil otherwise.
    static func caption(_ level: ReasoningStrength, provider: ModelRuntimeProvider?, agentLike: Bool,
                        tokensPerSecond: Double?, defaults: UserDefaults = .standard) -> String? {
        guard let limit = tokens(level, provider: provider, defaults: defaults) else { return nil }
        guard let tokens = limit else {
            if let speed = tokensPerSecond, speed.isFinite, speed >= 10 { return nil }
            return String(localized: "One step can take an hour or more.")
        }
        guard let time = ReasoningBudgetPolicy.minutes(tokens, tokensPerSecond: tokensPerSecond) else { return nil }
        return agentLike ? String(localized: "Up to ~\(time) min per step") : String(localized: "Up to ~\(time) min per reply")
    }
}

extension ThinkingMenu {
    /// The rows of the composer's Thinking popover: each level by name, with
    /// what it means here ("4K per step (~6 min)") or, without a number, a
    /// line about the level. A switch reads On and Off.
    static func options(levels: [ReasoningStrength], provider: ModelRuntimeProvider?, agentLike: Bool,
                        binary: Bool, recommended: ReasoningStrength?, tokensPerSecond: Double?,
                        defaults: UserDefaults = .standard) -> [ThinkingPickerOption] {
        levels.map { strength in
            ThinkingPickerOption(id: strength.rawValue,
                title: binary && strength != .none ? String(localized: "On") : strength.displayName,
                detail: hint(strength, provider: provider, agentLike: agentLike, tokensPerSecond: tokensPerSecond,
                             defaults: defaults) ?? ThinkingPickerPolicy.detail(for: strength),
                gauge: binary ? ComposerThinkingPresentation.binary(strength != .none).gauge(budget: nil) : .strength(strength),
                recommended: strength == recommended,
                costly: strength == .high || strength == .xhigh)
        }
    }
}

enum ThinkingPickerPolicy {
    /// Same fallback order as model-profile adoption, restricted to choices the
    /// current provider can actually send. This never adopts the recommendation.
    static func recommended(_ suggested: ReasoningStrength?, options: [ReasoningStrength]) -> ReasoningStrength? {
        let enabled = options.filter { $0 != .none }
        if let suggested, enabled.contains(suggested) { return suggested }
        if enabled.contains(.medium) { return .medium }
        if enabled.contains(.high) { return .high }
        return enabled.last
    }
    static func detail(for strength: ReasoningStrength) -> String {
        switch strength {
        case .none: String(localized: "Direct replies without extra reasoning.")
        case .minimal: String(localized: "The shortest reasoning for the fastest replies.")
        case .low: String(localized: "Less reasoning for faster replies.")
        case .medium: String(localized: "A balance of depth and response time.")
        case .high: String(localized: "More reasoning for demanding tasks.")
        case .xhigh: String(localized: "The most reasoning; takes the longest.")
        }
    }
}

/// Shared visual scale, independent of localized captions. Dotted gauges ship on
/// macOS 14 (deployment target: 15); retain the older speedometer as a fallback.
enum ThinkingGauge: CaseIterable, Equatable {
    case off, low, medium, high, maximum, automatic

    static func strength(_ value: ReasoningStrength) -> Self {
        switch value {
        case .none: .off
        case .minimal, .low: .low
        case .medium: .medium
        case .high: .high
        case .xhigh: .maximum
        }
    }

    /// Fixed budgets use upper-bound buckets: ≤2K→33, ≤4K→50, ≤8K→67,
    /// >8K/unlimited→100. Custom values follow the same monotonic scale.
    /// Automatic has an undotted gauge, so it never implies a fixed budget.
    static func budget(_ tokens: Int) -> Self {
        switch tokens {
        case ReasoningBudgetPolicy.automaticLimit: .automatic
        case ReasoningBudgetPolicy.unlimited: .maximum
        case ...0: .off
        case ...2_048: .low
        case ...4_096: .medium
        case ...8_192: .high
        default: .maximum
        }
    }

    var preferredSymbol: String {
        switch self {
        case .off: "gauge.with.dots.needle.0percent"
        case .low: "gauge.with.dots.needle.33percent"
        case .medium: "gauge.with.dots.needle.50percent"
        case .high: "gauge.with.dots.needle.67percent"
        case .maximum: "gauge.with.dots.needle.100percent"
        case .automatic: "gauge.with.needle"
        }
    }

    func resolvedSymbol(isAvailable: (String) -> Bool) -> String {
        isAvailable(preferredSymbol) ? preferredSymbol : "speedometer"
    }

    var systemImage: String {
        resolvedSymbol { NSImage(systemSymbolName: $0, accessibilityDescription: nil) != nil }
    }
}

private struct ThinkingPickerKeyboardActivation: ViewModifier {
    @Environment(\.isEnabled) private var isEnabled
    let action: () -> Void

    func body(content: Content) -> some View {
        content.focusable(isEnabled)
            .onKeyPress(.return) { activate() }
            .onKeyPress(.space) { activate() }
    }
    private func activate() -> KeyPress.Result {
        guard isEnabled else { return .ignored }
        action()
        return .handled
    }
}

extension View {
    /// Plain SwiftUI buttons need an explicit activation route after opting into
    /// focus independently of the owner's system-wide keyboard-navigation mode.
    func thinkingPickerKeyboardAction(_ action: @escaping () -> Void) -> some View {
        modifier(ThinkingPickerKeyboardActivation(action: action))
    }
}

/// Settings and the thinking popover use this compact, adaptive trigger. In
/// the composer (`plain`) the same control is a word without a pill.
struct ThinkingPickerLabel: View {
    let title: String
    /// The title without its detail, for the composer's row when it is narrow.
    var compactTitle: String? = nil
    var active = true
    var adjustable = true
    var gauge: ThinkingGauge = .automatic
    var plain = false

    var body: some View {
        if plain { ComposerTextControlLabel(title: title, compactTitle: compactTitle) } else { pill }
    }

    private var pill: some View {
        HStack(spacing: 5) {
            Image(systemName: gauge.systemImage)
                .foregroundStyle(active ? LLMiniUI.accent : LLMiniUI.inkMuted)
                .accessibilityHidden(true)
            Text(title).foregroundStyle(LLMiniUI.ink).lineLimit(1)
            if adjustable {
                Image(systemName: "chevron.down").font(LLMiniType.micro)
                    .foregroundStyle(LLMiniUI.inkMuted).accessibilityHidden(true)
            }
        }
        .font(LLMiniType.captionStrong)
        .padding(.horizontal, 9)
        .frame(height: LLMiniUI.fieldHeight)
        .background(active ? LLMiniUI.accentSoft : LLMiniUI.field, in: RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
        .overlay(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md).strokeBorder(LLMiniUI.hairline))
        .contentShape(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
    }
}

struct ThinkingPickerOption: Identifiable {
    let id: String
    let title: String
    let detail: String
    let gauge: ThinkingGauge
    var recommended = false
    var costly = false
}

/// Native buttons retain Space/Return and VoiceOver actions. Arrow keys move
/// focus without changing settings; Tab also reaches the budget and number field.
struct ThinkingChoiceList: View {
    let options: [ThinkingPickerOption]
    let selectedID: String?
    let identifier: String
    let select: (String) -> Void
    @FocusState private var focusedID: String?

    var body: some View {
        VStack(spacing: 3) {
            ForEach(options) { option in choiceButton(option) }
        }
        .onAppear { focusedID = selectedID ?? options.first?.id }
        .onMoveCommand { direction in
            guard direction == .up || direction == .down, !options.isEmpty else { return }
            let current = options.firstIndex { $0.id == focusedID } ?? 0
            let next = (current + (direction == .down ? 1 : -1) + options.count) % options.count
            focusedID = options[next].id
        }
    }

    private func choiceButton(_ option: ThinkingPickerOption) -> some View {
        let selected = option.id == selectedID
        let hint = [option.detail,
            option.recommended ? String(localized: "Recommended") : "",
            option.costly ? String(localized: "More time") : ""].filter { !$0.isEmpty }.joined(separator: ". ")
        return Button { select(option.id) } label: {
            ThinkingChoiceRow(option: option, selected: selected, focused: focusedID == option.id)
        }
        .buttonStyle(.plain)
        .thinkingPickerKeyboardAction { select(option.id) }
        .focused($focusedID, equals: option.id)
        .accessibilityLabel(option.title)
        .accessibilityValue(selected ? String(localized: "Selected") : "")
        .accessibilityHint(hint)
        .accessibilityAddTraits(selected ? [.isSelected] : [])
        .accessibilityIdentifier(identifier + "." + option.id)
    }
}

private struct ThinkingChoiceRow: View {
    let option: ThinkingPickerOption
    let selected: Bool
    let focused: Bool

    var body: some View {
        HStack(alignment: .top, spacing: 9) {
            Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                .font(.system(size: 15))
                .foregroundStyle(selected ? LLMiniUI.accent : LLMiniUI.inkMuted)
                .padding(.top, 1).accessibilityHidden(true)
            Image(systemName: option.gauge.systemImage)
                .foregroundStyle(LLMiniUI.inkMuted)
                .frame(width: 18).padding(.top, 1).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(option.title).font(LLMiniType.captionStrong).foregroundStyle(LLMiniUI.ink)
                    Spacer(minLength: 0)
                    if option.recommended {
                        ThinkingPickerBadge(title: String(localized: "Recommended"))
                    } else if option.costly {
                        ThinkingPickerBadge(title: String(localized: "More time"), warning: true)
                    }
                }
                Text(option.detail).font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(9)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(selected ? LLMiniUI.accentSoft : Color.clear,
                    in: RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
        .overlay(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md)
            .strokeBorder(focused ? LLMiniUI.accent : Color.clear, lineWidth: 2))
        .contentShape(RoundedRectangle(cornerRadius: LLMiniUI.Radius.md))
    }
}

private struct ThinkingPickerBadge: View {
    let title: String
    var warning = false
    var body: some View {
        Text(title).font(LLMiniType.micro)
            .foregroundStyle(warning ? LLMiniUI.warn : LLMiniUI.inkMuted)
            .padding(.horizontal, 5).padding(.vertical, 2)
            .background(warning ? LLMiniUI.warnSoft : LLMiniUI.field, in: Capsule())
    }
}

struct ThinkingPickerHeading: View {
    let title: String
    let detail: String
    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            Text(title).font(LLMiniType.rowTitle).foregroundStyle(LLMiniUI.ink)
            Text(detail).font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(9)
        .accessibilityElement(children: .combine)
    }
}

/// The Thinking popover: one list of levels, each with what it means here,
/// and under it the time the chosen level can take. There is no separate
/// limit any more (D3). It is previewable without a runtime, a model or a store.
struct ThinkingEffortContent: View {
    let options: [ThinkingPickerOption]
    let selectedID: String?
    /// "Up to ~4 min per step": the chosen level at the measured speed.
    var footnote: String? = nil
    let select: (String) -> Void
    var dismiss: () -> Void = {}

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            ThinkingPickerHeading(title: String(localized: "Thinking"),
                detail: String(localized: "More reasoning can take longer and use more tokens."))
            ThinkingChoiceList(options: options, selectedID: selectedID,
                               identifier: "composer.thinking", select: select)
            if let footnote {
                Text(footnote)
                    .font(LLMiniType.caption).foregroundStyle(LLMiniUI.inkMuted)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 9).padding(.vertical, 6)
                    .accessibilityIdentifier("composer.thinking.caption")
            }
        }
        .padding(8).frame(width: 304).background(LLMiniUI.raised)
        .onExitCommand(perform: dismiss)
    }
}
