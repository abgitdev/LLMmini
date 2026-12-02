import SwiftUI

extension AgentGoalOutcome {
    var localizedTitle: LocalizedStringKey {
        switch kind {
        case .achieved: "Goal achieved"
        case .limitReached: "Goal limit reached"
        case .blocked: "Goal blocked"
        case .error: "Goal error"
        }
    }
}

extension AgentGoalOutcome.Limit {
    var localizedTitle: LocalizedStringKey {
        switch self {
        case .time: "Time limit reached"
        case .steps: "Execution step limit reached"
        case .attempts: "Model attempt limit reached"
        }
    }
}

struct AgentGoalProgressView: View {
    let progress: AgentGoalProgress
    var isActive: Bool = true

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Label {
                if let outcome = progress.outcome {
                    Text(outcome.localizedTitle)
                } else if !isActive {
                    Text("Goal paused")
                } else {
                    Text("Goal in progress")
                }
            } icon: {
                Image(systemName: symbolName).foregroundStyle(statusColor)
            }
            .font(.headline)
            .accessibilityIdentifier("goal-status")

            if let limit = progress.outcome?.limit {
                Text(limit.localizedTitle).font(.callout).foregroundStyle(LLMiniUI.inkMuted)
            } else if progress.outcome == nil && progress.lastVerificationSummary == nil {
                Text("Waiting for the first verification.").font(.callout).foregroundStyle(LLMiniUI.inkMuted)
            }

            Grid(alignment: .leading, horizontalSpacing: 20, verticalSpacing: 6) {
                GridRow {
                    Text("Execution steps")
                    Text(verbatim: "\(progress.reservedSteps) / \(progress.policy.maximumSteps)")
                        .monospacedDigit()
                }
                GridRow {
                    Text("Model attempts")
                    Text(verbatim: "\(progress.reservedAttempts) / \(progress.policy.maximumAttempts)")
                        .monospacedDigit()
                }
                GridRow {
                    if progress.outcome == nil && isActive {
                        Text("Time remaining")
                        TimelineView(.periodic(from: .now, by: 1)) { context in
                            Text(verbatim: remainingTime(at: context.date)).monospacedDigit()
                        }
                    } else {
                        Text("Time remaining at stop")
                        Text(verbatim: remainingTime(at: progress.lastObservedAt)).monospacedDigit()
                    }
                }
            }.font(.callout)

            if progress.lastVerificationSummary != nil || progress.outcome != nil {
                DisclosureGroup("Verification details") {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 8) {
                            if let summary = progress.lastVerificationSummary {
                                Text(verbatim: summary).textSelection(.enabled)
                            }
                            if let outcome = progress.outcome,
                               outcome.reason != progress.lastVerificationSummary {
                                Text(verbatim: outcome.reason).textSelection(.enabled)
                            }
                        }
                        .font(.callout)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.top, 4)
                    }
                    .frame(maxHeight: 160)
                }
            }
        }
        .padding(14)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(LLMiniUI.field, in: RoundedRectangle(cornerRadius: 10))
    }

    private var symbolName: String {
        switch progress.outcome?.kind {
        case .achieved: "checkmark.circle"
        case .limitReached: "hourglass.circle"
        case .blocked: "exclamationmark.triangle"
        case .error: "xmark.octagon"
        case nil: "target"
        }
    }

    /// The symbol says what happened. Only an error has a colour.
    private var statusColor: Color {
        progress.outcome?.kind == .error ? LLMiniUI.danger : LLMiniUI.inkMuted
    }

    private func remainingTime(at date: Date) -> String {
        let observedDate = max(date, progress.lastObservedAt)
        let bounded = min(progress.policy.maximumDurationSeconds,
            max(0, progress.deadline.timeIntervalSince(observedDate)))
        let seconds = Int(bounded.rounded(.up))
        return String(format: "%02d:%02d:%02d", seconds / 3_600, (seconds / 60) % 60, seconds % 60)
    }
}
