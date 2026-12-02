import AppKit
import SwiftUI

extension ThinkingPickerPreview {
    @MainActor static func renderGauges(output: URL, language: String, locale: Locale) throws {
        for dark in [false, true] {
            let suffix = "\(language)-\(dark ? "dark" : "light")"
            for level in ReasoningStrength.allCases {
                try render(ThinkingPickerLabel(title: level.displayName, active: level != .none,
                    gauge: .strength(level)).padding(16), name: "chip-\(level.rawValue)-" + suffix,
                    width: 240, dark: dark, locale: locale, output: output)
            }
            for budget in [0, 2048, 4096, 8192, 6000, 16384, -1] {
                try render(ThinkingPickerLabel(title: ReasoningBudgetPolicy.limitTitle(budget),
                    gauge: .budget(budget)).padding(16), name: "chip-budget-\(budget)-" + suffix,
                    width: 240, dark: dark, locale: locale, output: output)
            }
            let options = ReasoningStrength.allCases.map { level in
                ThinkingPickerOption(id: level.rawValue, title: level.displayName,
                    detail: ThinkingPickerPolicy.detail(for: level), gauge: .strength(level),
                    recommended: level == .medium, costly: level == .high || level == .xhigh)
            }
            try render(ThinkingEffortContent(options: options, selectedID: "medium", budget: .constant(2048), select: { _ in }),
                name: "menu-" + suffix, width: 304, dark: dark, locale: locale, output: output)
            try render(ThinkingBudgetContent(selection: .constant(6000)), name: "budget-menu-" + suffix,
                width: 304, dark: dark, locale: locale, output: output)
            try render(SettingsSpecimen(modern: true), name: "settings-" + suffix,
                width: 620, dark: dark, locale: locale, output: output)
            try render(MemoryIconsSpecimen(), name: "memory-" + suffix,
                width: 620, dark: dark, locale: locale, output: output)
            try render(GaugeOverview(), name: "overview-" + suffix,
                width: 620, dark: dark, locale: locale, output: output)
        }
    }
}

private struct GaugeOverview: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Thinking").font(LLMiniType.rowTitle)
            ViewThatFits(in: .horizontal) {
                HStack { effortChips }
                VStack(alignment: .leading, spacing: 8) { effortChips }
            }
            Text("Reasoning limit").font(LLMiniType.rowTitle)
            ViewThatFits(in: .horizontal) {
                HStack { budgetChips }
                VStack(alignment: .leading, spacing: 8) { budgetChips }
            }
            Text("Memory facts").font(LLMiniType.rowTitle)
            MemoryEntrySpecimen()
        }.padding(18)
    }

    private var effortChips: some View {
        ForEach(ReasoningStrength.allCases) { level in
            ThinkingPickerLabel(title: level.displayName, active: level != .none, gauge: .strength(level))
        }
    }

    private var budgetChips: some View {
        ForEach([0, 2048, 4096, 8192, -1], id: \.self) { tokens in
            ThinkingPickerLabel(title: ReasoningBudgetPolicy.limitTitle(tokens), gauge: .budget(tokens))
        }
    }
}

/// Expressions for these entry points are extracted from production files by
/// the runner. This scaffold never constructs a runtime, chat, or approval request.
private struct MemoryIconsSpecimen: View {
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            MemoryEntrySpecimen()
            Divider()
            MemoryUnavailableSpecimen()
            Divider()
            Label(String(localized: "Memory fact"), systemImage:
                MemoryApprovalSymbols(request: .init(scope: .structuredMemoryMutation)).scopeSymbol)
            Label(String(localized: "Project memory change"), systemImage:
                MemoryApprovalSymbols(request: .init(scope: .projectMemoryMutation)).scopeSymbol)
        }.font(LLMiniType.body).padding(16)
    }
}
