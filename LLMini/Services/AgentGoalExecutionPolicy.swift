import Foundation

enum AgentGoalExecutionPolicy {
    struct Evaluation: Sendable {
        let satisfied: Bool
        let signature: String
        let summary: String
        let observedReadFacts: [String]
    }

    static func evaluate(_ state: AgentRuntime.AgentState, currentMutationIsValid: Bool = true) -> Evaluation {
        let assessment = AgentRuntime.AgentCompletionGate.assess(text: "", state: state, includeActionClaims: false)
        var remaining = assessment.remainingWork
        if !currentMutationIsValid {
            remaining.append("The current files no longer match the committed changes. Inspect them before continuing.")
        }
        // Ignore call IDs, timestamps, trace rows, model prose and counter
        // changes. Only distinct observed facts can reset repeated-state stops.
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        func digest<T: Encodable>(_ value: T) -> String {
            MutationReceipt.digest((try? encoder.encode(value)) ?? Data())
        }
        let currentReads = state.canonicalToolExchanges.compactMap { exchange -> String? in
            guard exchange.call.name == "read_file", let result = exchange.result,
                  result.callID == exchange.call.id, result.toolName == exchange.call.name,
                  result.providerWasInvokedStorage == true,
                  result.succeeded, !result.isToolPresentationOnly,
                  case .string(let path)? = exchange.call.arguments["path"],
                  let canonicalPath = try? AgentTaskContractPathPolicy.validatedReadPath(path),
                  !result.content.contains("Duplicate unchanged observation"),
                  !result.content.contains("[read refused:") else { return nil }
            // The app-owned read result already carries the actual path and
            // returned line range. Equivalent default/explicit arguments must
            // not manufacture progress when they returned the same facts.
            return digest([digest(canonicalPath), MutationReceipt.digest(Data(result.content.utf8))])
        }
        let reads = Array(Set(state.goalObservedReadFacts + currentReads)
            .sorted().prefix(AgentRuntime.AgentState.maximumGoalObservedReadFacts))
        let files = state.fileContentReceipts.map {
            digest($0.criterion) + ":" + $0.status.rawValue + ":" + ($0.contentSHA256 ?? "unavailable")
        }.sorted()
        let net = RunNetMutationSnapshot(receipts: state.mutationReceipts).paths.map {
            $0.relativePath + ":" + ($0.baselineDigest ?? "missing") + ":" + $0.resultingDigest
        }.sorted()
        let verified = assessment.verifiedRequirements.map(\.rawValue).sorted()
        let facts = [digest(reads), digest(files), digest(net), digest(verified), digest(state.goalClarifications),
            digest(state.verifiedRequiredReadPaths.sorted()),
            digest(state.verifiedRequiredGitDiffScopes.map(\.rawValue).sorted()),
            digest(remaining), String(currentMutationIsValid),
            String(AppLaunchObservationPolicy.hasCurrentObservation(state))]
        let summary = remaining.isEmpty
            ? String(localized: "All reviewed Goal criteria are verified.")
            : AgentToolbox.boundedUTF8(remaining.joined(separator: "\n"), maximumBytes: AgentGoalProgress.maximumSummaryBytes)
        return Evaluation(satisfied: remaining.isEmpty,
            signature: MutationReceipt.digest(Data(facts.joined(separator: "|").utf8)),
            summary: summary, observedReadFacts: reads)
    }

    static func report(_ outcome: AgentGoalOutcome) -> String {
        let title: String
        switch outcome.kind {
        case .achieved: title = String(localized: "Goal achieved")
        case .limitReached: title = String(localized: "Goal limit reached")
        case .blocked: title = String(localized: "Goal blocked")
        case .error: title = String(localized: "Goal error")
        }
        let guidance = outcome.kind == .blocked
            ? "\n\n" + String(localized: "Review the unmet criteria, provide more information or change the workspace, then choose Resume. The saved limits still apply.") : ""
        return title + "\n" + outcome.reason + guidance
    }
}
