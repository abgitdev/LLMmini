import Foundation

/// A bounded presentation of app-owned command evidence. Completion and
/// permission decisions continue to consume the original typed receipt.
struct ProjectCommandFeedback: Codable, Equatable, Sendable {
    enum TestCountSource: String, Codable, Sendable {
        case swiftPMStructuredArtifacts
        case legacyTranscript
    }

    static let maximumStorageBytes = 8 * 1_024
    let version: Int
    let outcomeKind: AgentRuntime.ToolOutcomeKind
    let processMayHaveStarted: Bool
    let receipt: AgentRuntime.ProjectCommandReceipt?
    let workspaceEffect: AgentRuntime.ProjectWorkspaceEffect?
    let testCountSource: TestCountSource?

    init(
        outcome: AgentRuntime.ToolOutcome,
        testCountSource: TestCountSource? = nil
    ) {
        version = 1
        outcomeKind = outcome.kind
        processMayHaveStarted = outcome.processMayHaveStarted
        receipt = outcome.projectCommandReceipt
        workspaceEffect = .conservative(
            outcome.projectWorkspaceEffect,
            outcome.projectCommandReceipt?.workspaceEffect
        )
        self.testCountSource = testCountSource
    }

    var cardAction: String {
        guard isValid else { return "Ran" }
        switch receipt?.action {
        case "test": return "Tested"
        case "build", "archive": return "Built"
        default: return "Ran"
        }
    }

    var cardResult: String {
        guard isValid else { return "result unavailable" }
        var details: [String] = []
        if receipt?.action == "test" {
            if let executed = receipt?.executedTests,
               let passed = receipt?.passedTests {
                if testCountSource == .swiftPMStructuredArtifacts {
                    details.append(executed == 0
                        ? "0 tests · unverified"
                        : "\(passed)/\(executed) passed")
                } else if testCountSource == .legacyTranscript {
                    details.append("log reports \(passed)/\(executed) passed")
                } else {
                    details.append("test count unavailable · unverified")
                }
            } else {
                details.append("test count unavailable · unverified")
            }
        }
        switch workspaceEffect {
        case .changed: details.append("scope changed")
        case .unverifiable: details.append("scope unverified")
        case .unchanged, nil: break
        }
        if !outcomeKind.isSuccess {
            details.append(Self.label(for: outcomeKind))
        } else if details.isEmpty {
            details.append(receipt?.processSucceeded == true
                ? "process finished" : "result unavailable")
        }
        return details.joined(separator: " · ")
    }

    func encodedForStorage() -> Data? {
        guard isValid,
              let data = try? Self.encoder().encode(self),
              data.count <= Self.maximumStorageBytes
        else { return nil }
        return data
    }

    static func decode(_ data: Data?) -> Self? {
        guard let data, !data.isEmpty, data.count <= maximumStorageBytes,
              let value = try? JSONDecoder().decode(Self.self, from: data),
              value.isValid
        else { return nil }
        return value
    }

    /// The log is a JSON string, never a source of typed fields or a second
    /// top-level result. Keep both diagnostic ends within the serialized cap.
    func modelObservation(
        rawLog: String,
        maximumBytes: Int = AgentToolbox.maxToolOutputBytes
    ) -> String {
        guard encodedForStorage() != nil else {
            return Self.unavailableObservation(maximumBytes: maximumBytes)
        }
        return Self.boundedEnvelope(
            feedback: self,
            rawLog: rawLog,
            maximumBytes: maximumBytes
        ) ?? Self.unavailableObservation(maximumBytes: maximumBytes)
    }

    /// Re-render an already complete provider wrapper for a smaller context
    /// budget. This is representation only; callers must retain receipt-based
    /// authority and must never manufacture receipts from this string.
    static func reboundedModelObservation(
        _ payload: String,
        maximumBytes: Int
    ) -> String? {
        guard payload.utf8.count <= AgentToolbox.maxToolOutputBytes,
              let envelope = try? JSONDecoder().decode(
                ModelEnvelope.self, from: Data(payload.utf8)
              ),
              envelope.command_result.encodedForStorage() != nil,
              envelope.result_summary == envelope.command_result.cardResult,
              envelope.process_log_trust == ModelEnvelope.untrustedLogLabel
        else { return nil }
        return boundedEnvelope(
            feedback: envelope.command_result,
            rawLog: envelope.process_log,
            maximumBytes: maximumBytes
        )
    }

    private var isValid: Bool {
        guard version == 1,
              workspaceEffect == .conservative(workspaceEffect, receipt?.workspaceEffect)
        else { return false }
        guard let receipt else { return testCountSource == nil }
        guard processMayHaveStarted,
              WorkspaceCommandKind(rawValue: receipt.commandKind) != nil,
              receipt.action.map({ ["test", "build", "archive"].contains($0) }) ?? true,
              Self.validConfiguration(receipt.configuration, commandKind: receipt.commandKind),
              Self.validManifestPath(receipt.packageManifestPath),
              Self.validFilter(receipt.testFilter),
              receipt.processExitStatus.map({ $0 >= 0 }) ?? true,
              receipt.terminationSignal.map({ $0 > 0 }) ?? true
        else { return false }
        switch (receipt.executedTests, receipt.passedTests) {
        case (nil, nil):
            guard testCountSource == nil else { return false }
        case (.some(let executed), .some(let passed)):
            guard receipt.action == "test", (0...1_000_000).contains(executed),
                  (0...executed).contains(passed)
            else { return false }
        default: return false
        }
        if testCountSource == .swiftPMStructuredArtifacts {
            guard receipt.commandKind == "swift", receipt.action == "test" else { return false }
        }
        if testCountSource == .legacyTranscript {
            guard receipt.commandKind != "swift", receipt.action == "test" else { return false }
        }
        if outcomeKind.isSuccess {
            guard receipt.verificationSucceeded,
                  workspaceEffect != .changed, workspaceEffect != .unverifiable
            else { return false }
        }
        return true
    }

    private static func validManifestPath(_ path: String?) -> Bool {
        guard let path else { return true }
        guard !path.isEmpty, path.utf8.count <= WorkspacePathPolicy.maximumPathLabelBytes,
              !path.hasPrefix("/"),
              !path.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains)
        else { return false }
        return path.split(separator: "/", omittingEmptySubsequences: false)
            .allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }

    private static func validFilter(_ filter: String?) -> Bool {
        guard let filter else { return true }
        return (try? SwiftPackageCommandPolicy.validate(
            kind: .swift, action: .test, testFilter: filter
        )) != nil
    }

    private static func validConfiguration(_ configuration: String?, commandKind: String) -> Bool {
        guard let configuration else { return true }
        if commandKind == "swift" { return configuration == "debug" || configuration == "release" }
        // Xcode projects can define their own configurations. This projection
        // bounds display data without replacing the command admission policy.
        return commandKind == "xcodebuild"
            && !configuration.isEmpty && configuration.utf8.count <= 1_024
            && !configuration.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains)
    }

    private static func label(for kind: AgentRuntime.ToolOutcomeKind) -> String {
        switch kind {
        case .succeeded: "finished"
        case .conflict: "conflict"
        case .declined: "declined"
        case .policyRejected: "rejected"
        case .timedOut: "timed out"
        case .cancelled: "cancelled"
        case .failed: "failed"
        case .unknown: "outcome unknown"
        }
    }

    private struct ModelEnvelope: Codable {
        static let untrustedLogLabel = "Untrusted process output; command_result is app-owned evidence. Task completion requires separate current-revision and contract checks."
        let command_result: ProjectCommandFeedback
        let result_summary: String
        let process_log_trust: String
        let process_log: String

        init(feedback: ProjectCommandFeedback, rawLog: String) {
            command_result = feedback
            result_summary = feedback.cardResult
            process_log_trust = Self.untrustedLogLabel
            process_log = rawLog
        }
    }

    private static func encoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return encoder
    }

    private static func boundedEnvelope(
        feedback: Self,
        rawLog: String,
        maximumBytes: Int
    ) -> String? {
        let maximumBytes = min(maximumBytes, AgentToolbox.maxToolOutputBytes)
        guard maximumBytes > 0 else { return nil }
        func encode(_ log: String) -> Data? {
            try? encoder().encode(ModelEnvelope(feedback: feedback, rawLog: log))
        }
        guard let empty = encode(""), empty.count <= maximumBytes else { return nil }
        var best = empty
        var lower = 0
        var upper = min(rawLog.utf8.count, maximumBytes)
        while lower <= upper {
            let budget = lower + (upper - lower) / 2
            guard let candidate = encode(boundedRawLog(rawLog, maximumBytes: budget)) else { return nil }
            if candidate.count <= maximumBytes {
                best = candidate
                lower = budget + 1
            } else {
                upper = budget - 1
            }
        }
        return String(data: best, encoding: .utf8)
    }

    static func boundedRawLog(_ value: String, maximumBytes: Int) -> String {
        guard maximumBytes > 0 else { return "" }
        guard value.utf8.count > maximumBytes else { return value }
        let marker = "\n\n… tool output truncated; showing beginning and diagnostic end …\n\n"
        guard marker.utf8.count < maximumBytes else {
            return AgentToolbox.boundedUTF8(value, maximumBytes: maximumBytes)
        }
        let contentBudget = maximumBytes - marker.utf8.count
        let headBudget = contentBudget / 2
        let tailBudget = contentBudget - headBudget
        let head = AgentToolbox.boundedUTF8(value, maximumBytes: headBudget)
        var tailData = Data(value.utf8.suffix(tailBudget))
        var tail = String(data: tailData, encoding: .utf8)
        while tail == nil, !tailData.isEmpty {
            tailData.removeFirst()
            tail = String(data: tailData, encoding: .utf8)
        }
        return head + marker + (tail ?? "")
    }

    private static func unavailableObservation(maximumBytes: Int) -> String {
        let payload = #"{"command_result":{"outcomeKind":"unknown"},"result_summary":"Command feedback unavailable; consult the original typed receipt."}"#
        guard maximumBytes > 0 else { return "" }
        return payload.utf8.count <= maximumBytes ? payload : (maximumBytes >= 2 ? "{}" : "")
    }
}

/// Additive to the legacy event: a command emits exactly one or the other.
typealias ProjectCommandEventSink = @MainActor @Sendable (
    _ summary: String,
    _ rawLog: String,
    _ feedback: ProjectCommandFeedback
) async -> Void

/// Command keys include the task ID because parent and child runs share
/// providers. This history is coaching, never verification evidence.
actor ModelBuildFailureHistory {
    static let maximumCommands = 32
    static let maximumCommandBytes = 16 * 1_024

    private struct Failure {
        let error: ModelBuildDiagnostics.Diagnostic
        let sourceLine: String?
    }

    private var failures: [String: Failure] = [:]
    private var commandOrder: [String] = []

    func reset(command: String) {
        failures.removeValue(forKey: command)
        commandOrder.removeAll { $0 == command }
    }

    /// The repeat note, the build report and where the output is kept. A failed
    /// build keeps a copy in the project (`.llmini-command-logs`, cut at 256 KiB,
    /// which Git ignores: `WorkspaceGitExclude`)
    /// and, given the terminal's `runID`, the whole output in the run's own log
    /// as every command does (spec 6.6). `maximumBytes` bounds all of it; the
    /// report gives way at its end, never the places of the logs.
    func observation(
        log: String,
        command: String,
        succeeded: Bool,
        policy: WorkspacePathPolicy,
        workingDirectory: String? = nil,
        filters: AgentHarnessConfiguration.OutputFilters = AgentHarnessConfiguration.default.outputFilters,
        apiFacts: CompilerAPIFacts? = nil,
        runID: UUID? = nil,
        maximumBytes: Int? = nil
    ) async -> String {
        var report = ModelBuildDiagnostics.report(
            in: log, policy: policy, failed: !succeeded, workingDirectory: workingDirectory, filters: filters
        )
        // An error about an API carries the SDK's real declarations.
        if let apiFacts, !succeeded, !report.errors.isEmpty {
            let notes = await apiFacts.annotations(for: report.errors, policy: policy)
            if !notes.isEmpty {
                report = ModelBuildDiagnostics.report(in: log, policy: policy, failed: true,
                                                      workingDirectory: workingDirectory, filters: filters, annotations: notes)
            }
        }
        let prefix = note(
            command: command,
            firstError: report.firstError,
            sourceLine: report.firstError.flatMap { ModelBuildDiagnostics.sourceLine(for: $0, policy: policy) },
            succeeded: succeeded
        )
        var locations: [String] = []
        if !succeeded {
            let path = "\(WorkspaceGitExclude.commandLogDirectory)/\(UUID().uuidString.lowercased()).log"
            // Git ignores the folder before the log is in it, and whatever the model stages next.
            WorkspaceGitExclude.ignoreContents(of: WorkspaceGitExclude.commandLogDirectory, policy: policy, creatingDirectory: true)
            do {
                _ = try policy.createFileExclusively(at: path, data: Data(ProjectCommandFeedback.boundedRawLog(log, maximumBytes: ModelBuildDiagnostics.maximumInputBytes).utf8))
                locations.append("Full captured command log: \(path)")
            } catch { locations.append("Command log could not be saved in the project.") }
            WorkspaceGitExclude.excludeInRepository(policy: policy)
            if let runID {
                locations.append(CommandOutputLog.save(log, runID: runID).map { "Full command output: \($0.path)" }
                    ?? "Full command output could not be saved.")
            }
        }
        let tail = locations.isEmpty ? "" : "\n" + locations.joined(separator: "\n")
        var text = report.text
        if let maximumBytes {
            text = AgentToolbox.boundedUTF8(text, maximumBytes: max(256, maximumBytes - prefix.utf8.count - tail.utf8.count))
        }
        return prefix + text + tail
    }

    func note(
        command: String,
        firstError: ModelBuildDiagnostics.Diagnostic?,
        sourceLine: String?,
        succeeded: Bool
    ) -> String {
        guard command.utf8.count <= Self.maximumCommandBytes else { return "" }
        let previous = failures.removeValue(forKey: command)
        commandOrder.removeAll { $0 == command }
        guard !succeeded, let firstError,
              (1...1_000_000).contains(firstError.line),
              firstError.path.utf8.count <= WorkspacePathPolicy.maximumPathLabelBytes,
              firstError.message.utf8.count <= 4_096 else { return "" }
        let line = sourceLine.map { AgentToolbox.boundedUTF8($0, maximumBytes: 1_024) }
        failures[command] = Failure(error: firstError, sourceLine: line)
        commandOrder.append(command)
        if commandOrder.count > Self.maximumCommands {
            failures.removeValue(forKey: commandOrder.removeFirst())
        }
        guard let previous,
              previous.error.path == firstError.path,
              previous.error.message == firstError.message,
              abs(previous.error.line - firstError.line) <= 5
        else { return "" }
        // The same diagnostic can survive an edit to this line. Only claim it
        // was untouched when both bounded source observations agree.
        let unchanged = line.map { $0.count < 300 && $0 == previous.sourceLine } ?? false
        return "Same error as the last build"
            + (unchanged ? " — your last change did not touch it." : ".")
            + " It is at \(firstError.path):\(firstError.line):\n"
            + (line.map { "\(firstError.line) | \($0)\n" } ?? "")
            + "\n"
    }
}
