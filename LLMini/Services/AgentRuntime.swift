import CryptoKit
import Foundation
import MLXLMCommon

/// Shared contracts for the autonomous runtime. The namespace avoids colliding
/// with `MLXLMCommon.ToolCall` while keeping the app-facing vocabulary stable.
enum AgentRuntime {
    /// Hash full calls/results before app-owned suffixes or transcript shortening.
    /// Keep only digests so large reads never become another retained transcript.
    struct RepeatedToolCallTracker: Codable, Hashable, Sendable {
        static let reminder = "You repeated the same call 3 times with the same result; change the approach or explain the blocker."
        private var lastDigest: String?
        private(set) var consecutive = 0
        private var remindedDigests: Set<String> = []

        mutating func record(call: ToolCall, result: ToolResult) -> Bool {
            guard result.error != .cancelled, !result.isToolPresentationOnly else {
                lastDigest = nil; consecutive = 0
                return false
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            guard let arguments = try? encoder.encode(call.arguments) else {
                lastDigest = nil; consecutive = 0
                return false
            }
            var hash = SHA256()
            for bytes in [Data(call.name.utf8), arguments, Data(result.content.utf8),
                          Data((result.error?.localizedDescription ?? "").utf8), Data(result.outcomeKind.rawValue.utf8)] {
                // Length framing avoids ambiguous boundaries between fields.
                hash.update(data: Data("\(bytes.count):".utf8))
                hash.update(data: bytes)
            }
            let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
            consecutive = digest == lastDigest ? min(3, consecutive + 1) : 1
            lastDigest = digest
            guard consecutive == 3, !remindedDigests.contains(digest),
                  remindedDigests.count < 1_024 else { return false }
            remindedDigests.insert(digest)
            return true
        }
    }

    static let efficientCodingWorkflowInstruction = """
        Respect task-specific discovery and verification order. Edit tools return the committed region; read additional context when needed. Within that order, check the smallest useful part with an appropriate build or other relevant check before expanding the implementation. Repair the exact reported diagnostics with focused edits, group related fixes, and change the architecture only when the evidence requires it. Run tests only within the user's verification scope, including any instruction not to run tests. Report success only from actual tool results for the current files.
        """

    enum ToolPermission: String, Codable, CaseIterable, Hashable, Sendable {
        case readOnly
        case workspaceMutation
        case processExecution
        case computerControl
        case networkAccess
        case destructive
    }

    enum ComputerOperation: String, Codable, Hashable, Sendable {
        case observation
        case mutation
    }

    enum ToolArgumentKind: String, Codable, Hashable, Sendable {
        case string
        case integer
        case number
        case boolean
        case array
        case object
        /// MCP mixed/nullable arguments retain their original schema and are
        /// checked by the MCP provider before approval and wire dispatch.
        case json

        func accepts(_ value: JSONValue) -> Bool {
            switch (self, value) {
            case (.json, _): true
            case (.string, .string), (.integer, .int), (.number, .int),
                 (.number, .double), (.boolean, .bool), (.array, .array),
                 (.object, .object):
                true
            default:
                false
            }
        }
    }

    struct ToolArgumentDefinition: Codable, Hashable, Sendable {
        let kind: ToolArgumentKind
        let description: String
        let isRequired: Bool
        let arrayElementKind: ToolArgumentKind?
        let allowedStringValues: Set<String>?
        let constraintIsPolicy: Bool

        init(
            kind: ToolArgumentKind,
            description: String = "",
            isRequired: Bool = false,
            arrayElementKind: ToolArgumentKind? = nil,
            allowedStringValues: Set<String>? = nil,
            constraintIsPolicy: Bool = false
        ) {
            self.kind = kind
            self.description = description
            self.isRequired = isRequired
            self.arrayElementKind = arrayElementKind
            self.allowedStringValues = allowedStringValues
            self.constraintIsPolicy = constraintIsPolicy
        }
    }

    enum ToolTimeoutKind: String, Codable, Hashable, Sendable {
        case unlimited
    }

    enum ToolOutputAllowance: Sendable { case standard, skillDocument }

    struct ToolDefinition: Codable, Hashable, Sendable {
        let name: String
        let description: String
        let arguments: [String: ToolArgumentDefinition]
        let permission: ToolPermission
        let timeoutSeconds: TimeInterval
        /// Nil retains finite legacy metadata. Delegation has no deadline;
        /// its child owns silence/loop detection and cancellation instead.
        let timeoutKind: ToolTimeoutKind?
        let maximumOutputBytes: Int
        /// Native Computer effects need stricter cancellation/no-replay rules
        /// than generic providers. Nil retains the pre-app-backend format.
        let computerOperation: ComputerOperation?

        init(
            name: String,
            description: String,
            arguments: [String: ToolArgumentDefinition] = [:],
            permission: ToolPermission,
            timeoutSeconds: TimeInterval = 120,
            timeoutKind: ToolTimeoutKind? = nil,
            maximumOutputBytes: Int = AgentToolbox.maxToolOutputBytes,
            outputAllowance: ToolOutputAllowance = .standard,
            computerOperation: ComputerOperation? = nil
        ) {
            self.name = name
            self.description = description
            self.arguments = arguments
            self.permission = permission
            self.timeoutSeconds = timeoutKind == .unlimited ? 0
                : min(max(timeoutSeconds, 0.1), 2 * 60 * 60)
            self.timeoutKind = timeoutKind
            self.maximumOutputBytes = min(
                max(maximumOutputBytes, 1),
                outputAllowance == .skillDocument ? AppSkillLibrary.maximumDocumentBytes + 256 : AgentToolbox.maxToolOutputBytes
            )
            self.computerOperation = computerOperation
        }

        var effectiveComputerOperation: ComputerOperation? {
            if let computerOperation { return computerOperation }
            if name == "computer_inspect" { return .observation }
            if ["computer_perform_action", "computer_set_text"].contains(name) {
                return .mutation
            }
            return nil
        }

        /// Short form of a rejected value, so the model and the run record can
        /// see what actually arrived instead of only the expected type.
        private static func describe(_ value: JSONValue) -> String {
            switch value {
            case .null: return "null"
            case .bool(let flag): return "boolean \(flag)"
            case .int(let number): return "integer \(number)"
            case .double(let number): return "number \(number)"
            case .string(let text):
                return "string \"" + (text.count > 40 ? String(text.prefix(40)) + "…" : text) + "\""
            case .array: return "an array"
            case .object: return "an object"
            }
        }

        func normalized(_ call: ToolCall) throws -> ToolCall {
            var values = call.arguments
            let aliases = ["path": ["file_path", "filepath", "filename", "file"],
                           "old_string": ["old_str", "old_text"], "new_string": ["new_str", "new_text"],
                           "content": ["text", "contents"], "command": ["cmd"]]
            for canonical in aliases.keys.sorted() where arguments[canonical] != nil {
                for alias in aliases[canonical] ?? [] where arguments[alias] == nil {
                    if let value = values.removeValue(forKey: alias), values[canonical] == nil { values[canonical] = value }
                }
            }
            if name == TerminalToolbox.toolName {
                if values["timeout_seconds"] == nil, values["timeout"] != nil || values["timeout_ms"] != nil {
                    let seconds = TerminalToolbox.timeoutSeconds(arguments: values).rounded(.up)
                    values["timeout_seconds"] = seconds < Double(Int.max) ? .int(Int(seconds)) : .double(seconds)
                }
                values.removeValue(forKey: "timeout")
                values.removeValue(forKey: "timeout_ms")
            }
            if name == AgentPlanning.toolName { values = try AgentPlanning.normalizedArguments(values) }
            // Accept a redundant UTF-8 encoding hint for file tools.
            if arguments["encoding"] == nil, case .string(let encoding)? = values["encoding"],
               ["utf-8", "utf8"].contains(encoding.lowercased()) {
                values.removeValue(forKey: "encoding")
            }
            for (key, definition) in arguments {
                guard case .string(let text)? = values[key],
                      definition.kind == .array || definition.kind == .object,
                      let decoded = AgentStructuredArgument.decode(text),
                      definition.kind.accepts(decoded) else { continue }
                values[key] = decoded
            }
            return ToolCall(id: call.id, name: call.name, arguments: values)
        }

        func validate(_ call: ToolCall) throws {
            let call = try normalized(call)
            guard call.name == name else {
                throw ToolError.unknownTool(call.name)
            }
            let missing = arguments.compactMap { argumentName, definition in
                definition.isRequired && call.arguments[argumentName] == nil
                    ? argumentName : nil
            }.sorted()
            guard missing.isEmpty else {
                // cli60-1: A1 sent action "workspace_executable" without kind and was
                // told only that kind was missing.
                if missing == ["kind"], name == WorkspaceCommandToolbox.toolName,
                   case .string(let value)? = call.arguments["action"],
                   let kind = WorkspaceCommandKind(rawValue: value) {
                    throw ToolError.invalidArguments(
                        "\(kind.rawValue) is a kind, not an action. Send \"kind\": \"\(kind.rawValue)\"; action is only for swift and xcodebuild commands."
                    )
                }
                throw ToolError.missingArguments(missing)
            }
            for (argumentName, definition) in arguments {
                guard let value = call.arguments[argumentName] else {
                    continue
                }
                guard definition.kind.accepts(value) else {
                    throw ToolError.invalidArguments(
                        "Argument \(argumentName) must be \(definition.kind.rawValue), received \(Self.describe(value))"
                    )
                }
                if let allowed = definition.allowedStringValues {
                    guard case .string(let string) = value,
                          allowed.contains(string)
                    else {
                        let message = "Argument \(argumentName) must be one of: "
                            + allowed.sorted().joined(separator: ", ")
                        if definition.constraintIsPolicy {
                            throw ToolError.policyRejected(message)
                        }
                        if argumentName == "action", name == WorkspaceCommandToolbox.toolName,
                           case .string(let verb) = value,
                           WorkspaceCommandShellVerbPolicy.verbs.contains(verb) {
                            throw ToolError.invalidArguments(message + ". " + WorkspaceCommandShellVerbPolicy.guidance(verb))
                        }
                        throw ToolError.invalidArguments(message)
                    }
                }
                if let elementKind = definition.arrayElementKind {
                    guard case .array(let values) = value,
                          values.allSatisfy(elementKind.accepts)
                    else {
                        throw ToolError.invalidArguments(
                            "Every item in \(argumentName) must be \(elementKind.rawValue)"
                        )
                    }
                }
            }
            let unknown = Set(call.arguments.keys).subtracting(arguments.keys)
            guard unknown.isEmpty else {
                // Other native dialects still use the upstream parser. Keep
                // their split-value correction even though Gemma 4 has its own reader.
                let splitValue = unknown.contains { $0.range(of: "^[A-Za-z_][A-Za-z0-9_.-]*$", options: .regularExpression) == nil }
                throw ToolError.invalidArguments(
                    "Unknown argument(s): \(unknown.sorted().joined(separator: ", "))"
                        + (splitValue ? ". A text value was split into argument names at its commas: wrap every string value in your tool format's string quotes (Gemma: <|\"|>text<|\"|>) and send the call again." : "")
                )
            }
        }
    }

    struct ToolCall: Codable, Hashable, Sendable {
        let id: UUID
        let name: String
        let arguments: [String: JSONValue]

        init(
            id: UUID = UUID(),
            name: String,
            arguments: [String: JSONValue] = [:]
        ) {
            self.id = id
            self.name = name
            self.arguments = arguments
        }

        init(_ call: MLXLMCommon.ToolCall) {
            let stableID = call.id.flatMap(UUID.init(uuidString:)) ?? UUID()
            self.init(
                id: stableID,
                name: call.function.name,
                arguments: call.function.arguments
            )
        }

        var reliabilitySignature: String {
            name + "|" + arguments.keys.sorted().map { key in
                key + "=" + Self.canonical(arguments[key] ?? .null)
            }.joined(separator: "&")
        }

        private static func canonical(_ value: JSONValue) -> String {
            switch value {
            case .null: return "null"
            case .bool(let value): return value ? "true" : "false"
            case .int(let value): return String(value)
            case .double(let value): return String(value)
            case .string(let value): return String(reflecting: value)
            case .array(let values):
                return "[" + values.map(canonical).joined(separator: ",") + "]"
            case .object(let object):
                return "{" + object.keys.sorted().map { key in
                    String(reflecting: key) + ":" + canonical(object[key] ?? .null)
                }.joined(separator: ",") + "}"
            }
        }
    }

    enum ToolRecoveryGuidance: Codable, Hashable, Sendable {
        case pathNotFound
        case skillNotFound
        case oldStringNotFound
        case missingArguments([String])
        case permissionOrPolicy
        case frozenFocusedCommand(AgentTaskContract.FocusedCommandCorrection)
        /// A project-command toolchain outside its allowlist. The value is refused, not the task.
        case allowlistedValue

        var modelInstruction: String {
            switch self {
            case .pathNotFound:
                return "Call list_files on the nearest valid workspace-relative parent, then use a listed path."
            case .skillNotFound:
                return "Use an exact available skill name, or continue with the available tools. Do not invent a missing skill body."
            case .oldStringNotFound:
                return "Call read_file for the current file or relevant range, then rebuild the edit from the latest text."
            case .missingArguments(let arguments):
                return "Retry the same tool with all required arguments: "
                    + arguments.sorted().joined(separator: ", ") + "."
            case .permissionOrPolicy:
                // "Stop this operation" read as "stop the task": Muse retried the
                // same declined command 21 times instead of moving on.
                return "This action was declined by the user or is not allowed. Do not repeat it and do not look for another way to do the same thing. Continue with the rest of the task without it, and say in your final report that this step was not done."
            case .frozenFocusedCommand(let correction):
                return correction.modelInstruction
            case .allowlistedValue:
                return "Only the listed values are available for that argument; this refuses the value, not the task. Retry with a listed value or reach the goal another way: write shell commands such as bash, ls or cp into a .sh file and run it with run_project_command kind script, and inspect files with list_files or read_file."
            }
        }
    }

    /// A native pre-effect refusal, never inferred from a model response or
    /// provider diagnostic. Restoring access requires the user's explicit
    /// selection and the existing frozen-target Resume checks.
    enum ComputerRecoveryReason: String, Codable, Hashable, Sendable, CaseIterable {
        case permissionRequired
        case targetUnavailable
        case targetChanged
        case applicationPermissionRequired
        case applicationAccessChanged
        /// A scheduled run could not start the application it was allowed.
        case applicationLaunchFailed
        /// The application of a scheduled task is no longer the one allowed.
        case scheduledApplicationChanged
        /// A scheduled task's app access was revoked or replaced.
        case scheduledAccessEnded

        var message: String {
            switch self {
            case .permissionRequired:
                "Computer Use paused because Screen Recording or Accessibility permission is unavailable. Restore both permissions, select the original window in Computer Use, then Resume this task."
            case .targetUnavailable:
                "Computer Use paused because the selected window is unavailable. Make the original window available, select it in Computer Use, then Resume this task."
            case .targetChanged:
                "Computer Use paused because the selected application or window changed. Select the original window in Computer Use, then Resume this task. A different application process or window requires a new task."
            case .applicationPermissionRequired:
                "Computer Use paused because Screen Recording or Accessibility permission is unavailable. Restore both permissions, allow the original app in Computer, then Resume."
            case .applicationAccessChanged:
                "Computer Use paused because application access ended. Allow the original app in Computer, then Resume this task."
            case .applicationLaunchFailed:
                "Computer Use paused because LLMmini could not start the allowed app. Open the app, then Resume this task."
            case .scheduledApplicationChanged:
                "Computer Use paused because the app has changed since it was allowed for this scheduled task, for example after an update. Open Edit task, allow the app again, then run the task again."
            case .scheduledAccessEnded:
                "Computer Use paused because this scheduled task no longer has access to its app. Open Edit task, allow the app, then run the task again."
            }
        }
    }

    /// A Computer call that was refused before any effect because access to
    /// the application ended or changed. The model cannot restore access, so
    /// the refusal is not handed to it to try again: the run pauses at once
    /// and waits for the user, with the same state Resume reads.
    enum ComputerRunPausePolicy {
        static func pause(after result: ToolResult) -> ComputerRecoveryReason? {
            guard case .computerRecoveryRequired(let reason) = result.error else { return nil }
            return reason
        }
    }

    enum ToolError: Error, Codable, Hashable, LocalizedError, Sendable {
        case unknownTool(String)
        case invalidArguments(String)
        case missingArguments([String])
        case pathNotFound
        case skillNotFound
        case oldStringNotFound
        case permissionDenied(String)
        case policyRejected(String)
        case frozenFocusedCommandMismatch(AgentTaskContract.FocusedCommandCorrection)
        case timedOut(TimeInterval)
        case cancelled
        case providerFailure(String)
        case repetitiveGenerationPause
        case computerRecoveryRequired(ComputerRecoveryReason)
        /// A concurrent identity/content conflict. Distinct from a generic
        /// provider failure so the model, UI, and gate all see `conflict`.
        case conflict(String)
        /// A side effect may have happened without durable proof.
        case unknownOutcome(String)

        var errorDescription: String? {
            switch self {
            case .unknownTool(let name):
                "Unknown tool: \(name)"
            case .invalidArguments(let message):
                "Invalid tool arguments: \(message)"
            case .missingArguments(let arguments):
                "Missing required tool argument(s): \(arguments.sorted().joined(separator: ", "))"
            case .pathNotFound:
                "The requested workspace path was not found"
            case .skillNotFound:
                "The requested skill is missing or disabled in this task’s saved skills"
            case .oldStringNotFound:
                "The edit's old_string was not found in the current file"
            case .permissionDenied(let message):
                "Tool permission denied: \(message)"
            case .policyRejected(let message):
                "Tool operation rejected by policy: \(message)"
            case .frozenFocusedCommandMismatch(let correction):
                "Frozen focused Swift test request rejected: \(correction.issueDescription)."
            case .timedOut(let seconds):
                "Tool timed out after \(seconds.formatted()) seconds"
            case .cancelled:
                "Tool execution was cancelled"
            case .repetitiveGenerationPause:
                AgentRepetitionPause().localizedDescription
            case .providerFailure(let message):
                "Tool failed: \(message)"
            case .computerRecoveryRequired(let reason):
                reason.message
            case .conflict(let message):
                message
            case .unknownOutcome(let message):
                message
            }
        }

        var isRetryable: Bool {
            switch self {
            case .timedOut, .providerFailure:
                true
            case .unknownTool, .invalidArguments, .missingArguments,
                 .pathNotFound, .skillNotFound, .oldStringNotFound, .permissionDenied,
                 .policyRejected, .frozenFocusedCommandMismatch, .cancelled, .conflict, .unknownOutcome,
                 .computerRecoveryRequired, .repetitiveGenerationPause:
                false
            }
        }

        var recoveryGuidance: ToolRecoveryGuidance? {
            switch self {
            case .pathNotFound:
                .pathNotFound
            case .skillNotFound:
                .skillNotFound
            case .oldStringNotFound:
                .oldStringNotFound
            case .missingArguments(let arguments):
                .missingArguments(arguments)
            case .policyRejected(let message)
                where message.hasPrefix("Argument tool must be one of: "):
                // A1 sent run_project_command tool "bash" and was told to stop the whole
                // task. Safe Shell program refusals stay prohibitions.
                .allowlistedValue
            case .permissionDenied, .policyRejected:
                .permissionOrPolicy
            case .frozenFocusedCommandMismatch(let correction):
                .frozenFocusedCommand(correction)
            case .unknownTool, .invalidArguments, .timedOut, .cancelled,
                 .providerFailure, .conflict, .unknownOutcome, .computerRecoveryRequired, .repetitiveGenerationPause:
                nil
            }
        }
    }

    struct ToolResult: Codable, Hashable, Sendable {
        let callID: UUID
        let toolName: String
        var content: String
        let error: ToolError?
        let startedAt: Date
        let finishedAt: Date
        let attempt: Int
        var wasTruncated: Bool
        /// Nil on snapshots written before typed outcomes existed.
        var outcomeKindStorage: ToolOutcomeKind?
        /// App-owned AX geometry facts, preserved even if tool text is compacted.
        var appLayoutFindingsStorage: [String]?
        /// Structured command evidence. Nil for non-command tools and for
        /// snapshots written before Build 144.
        var projectCommandReceiptStorage: ProjectCommandReceipt?
        /// Whether execution crossed the provider boundary. Nil preserves a
        /// fail-closed interpretation for snapshots written before Build 145.
        var providerWasInvokedStorage: Bool?
        /// Whether a project process may actually have started. This is more
        /// precise than provider entry because validation and approval live
        /// inside the command provider. Nil legacy evidence stays fail-closed.
        var processMayHaveStartedStorage: Bool?
        /// Before/after command observation. Nil means unobserved/legacy.
        var projectWorkspaceEffectStorage: ProjectWorkspaceEffect?
        /// Group selection written by builds before 252; decoded, never used.
        var toolExposureLoadProposalStorage: JSONValue?

        /// Minted only by the concrete app-owned local metadata provider.
        var toolPresentationKindStorage: ToolPresentationKind?
        var toolExposureDirectoryReceiptStorage: JSONValue?
        /// Exact owner input accompanying a denial; absent in older snapshots.
        var userInstruction: String?
        /// App-owned language reference delivered with this result, retained
        /// intact when the provider's observation is shortened for persistence.
        var languageGuideSuffixStorage: String?
        var loopReminderSuffixStorage: String?
        /// Transient runner evidence, reduced to the per-run record at the tool boundary.
        var testFailures: [TestFailureDigest.Failure]?
        var nonTestFileEdits: Int?

        var isToolPresentationOnly: Bool {
            isToolExposureLoad || toolPresentationKindStorage == .directory
        }

        var isToolExposureLoad: Bool { toolName == AgentToolExposurePolicy.loaderName }

        var outcomeKind: ToolOutcomeKind {
            outcomeKindStorage ?? ToolOutcomeKind.inferred(from: error)
        }

        /// True only for a typed success. Conflict, decline, timeout, and
        /// unknown are not success, even when a provider historically returned
        /// them as a string with `error == nil`.
        var succeeded: Bool { outcomeKind == .succeeded }

        var modelVisibleStatus: String { outcomeKind.modelVisibleStatus }

        var projectCommandReceipt: ProjectCommandReceipt? {
            projectCommandReceiptStorage
        }

        var providerWasInvoked: Bool {
            providerWasInvokedStorage
                ?? outcomeKind.mayHaveProducedSideEffect
        }

        var processMayHaveStarted: Bool {
            processMayHaveStartedStorage ?? providerWasInvoked
        }

        var projectWorkspaceEffect: ProjectWorkspaceEffect? {
            projectWorkspaceEffectStorage
        }

        init(
            callID: UUID,
            toolName: String,
            content: String,
            error: ToolError?,
            startedAt: Date,
            finishedAt: Date,
            attempt: Int,
            wasTruncated: Bool,
            outcomeKind: ToolOutcomeKind? = nil,
            projectCommandReceipt: ProjectCommandReceipt? = nil,
            providerWasInvoked: Bool? = nil,
            processMayHaveStarted: Bool? = nil,
            projectWorkspaceEffect: ProjectWorkspaceEffect? = nil,
            toolExposureLoadProposal: JSONValue? = nil,
            toolPresentationKind: ToolPresentationKind? = nil,
            toolExposureDirectoryReceipt: JSONValue? = nil,
            userInstruction: String? = nil,
            languageGuideSuffix: String? = nil,
            loopReminderSuffix: String? = nil,
            appLayoutFindings: [String]? = nil,
            testFailures: [TestFailureDigest.Failure]? = nil,
            nonTestFileEdits: Int? = nil
        ) {
            self.callID = callID
            self.toolName = toolName
            // A pre-provider refusal or thrown failure has no provider payload.
            // Keep its reason visible to the next pass without a receipt wrapper;
            // existing diagnostics and successful output retain their exact bytes.
            if let error, content.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                self.content = toolName == SubagentToolProvider.toolName
                    ? SubagentToolProvider.failureMessage(error) : "Error: \(error.localizedDescription)"
            } else {
                self.content = content
            }
            self.error = error
            self.startedAt = startedAt
            self.finishedAt = finishedAt
            self.attempt = attempt
            self.wasTruncated = wasTruncated
            if let outcomeKind {
                self.outcomeKindStorage = outcomeKind
            } else {
                self.outcomeKindStorage = ToolOutcomeKind.inferred(from: error)
            }
            self.projectCommandReceiptStorage = projectCommandReceipt
            self.providerWasInvokedStorage = providerWasInvoked
            self.processMayHaveStartedStorage = processMayHaveStarted
            self.projectWorkspaceEffectStorage = projectWorkspaceEffect
            self.testFailures = testFailures
            self.nonTestFileEdits = nonTestFileEdits
            self.toolExposureLoadProposalStorage = toolExposureLoadProposal
            self.toolPresentationKindStorage = toolPresentationKind
            self.toolExposureDirectoryReceiptStorage = toolExposureDirectoryReceipt
            self.userInstruction = userInstruction
            self.languageGuideSuffixStorage = languageGuideSuffix
            self.loopReminderSuffixStorage = loopReminderSuffix
            self.appLayoutFindingsStorage = appLayoutFindings
        }
    }

    /// Native application state and action arguments belong only to the live
    /// model context. Durable recovery needs identity and typed status, never
    /// a copy of an application's text (including provider error diagnostics).
    enum ComputerAppJournal {
        static let succeeded = "Native Computer operation completed. Application contents are available only in the current live observation."
        static let failed = "Native Computer operation failed. Inspect the current application state before continuing."
        static let unknown = ComputerAppDiagnostic.unknownPreamble

        static func call(_ call: ToolCall) -> ToolCall {
            ToolCall(id: call.id, name: call.name)
        }

        static func result(_ result: ToolResult) -> ToolResult {
            // Only fixed app-owned diagnostic sentences survive persistence.
            // Never trust an error's arbitrary string payload or live AX text.
            let diagnostic = ComputerAppDiagnostic.allCases.first {
                result.content == $0.message || result.content == $0.unknownMessage
            }
            let safeDiagnostic = diagnostic.map {
                result.outcomeKind == .unknown ? $0.unknownMessage : result.content
            }
            // An argument refusal keeps its fixed text naming the tool, the
            // reason and the accepted arguments, whether the backend refused
            // it or the runtime's schema check did.
            let refusal: String? = result.outcomeKind == .unknown || result.succeeded ? nil
                : result.error.flatMap { argumentRefusal($0, tool: result.toolName) }
                    ?? (ComputerAppArgumentRefusal.recognizes(result.content, tool: result.toolName) ? result.content : nil)
            let error: ToolError?
            switch result.error {
            case nil: error = nil
            case .computerRecoveryRequired(let reason): error = .computerRecoveryRequired(reason)
            case .unknownOutcome: error = .unknownOutcome(safeDiagnostic ?? unknown)
            case .timedOut(let seconds): error = .timedOut(seconds)
            case .cancelled: error = .cancelled
            case .permissionDenied: error = .permissionDenied("Native Computer action was declined")
            case .policyRejected, .frozenFocusedCommandMismatch:
                error = .policyRejected("Native Computer action was rejected")
            case .conflict: error = .conflict("Native Computer state changed")
            case .invalidArguments, .missingArguments: error = .invalidArguments(refusal ?? "Invalid native Computer request")
            case .unknownTool, .pathNotFound, .skillNotFound, .oldStringNotFound,
                 .providerFailure: error = .providerFailure(safeDiagnostic ?? refusal ?? failed)
            case .repetitiveGenerationPause: error = .repetitiveGenerationPause
            }
            let content: String
            if result.outcomeKind == .unknown { content = safeDiagnostic ?? unknown }
            else if case .computerRecoveryRequired(let reason) = error { content = reason.message }
            else { content = result.succeeded ? (safeDiagnostic ?? succeeded) : (safeDiagnostic ?? refusal ?? failed) }
            return ToolResult(callID: result.callID, toolName: result.toolName,
                content: content, error: error, startedAt: result.startedAt,
                finishedAt: result.finishedAt, attempt: result.attempt,
                wasTruncated: false, outcomeKind: result.outcomeKind,
                providerWasInvoked: result.providerWasInvokedStorage,
                processMayHaveStarted: result.processMayHaveStartedStorage,
                userInstruction: result.userInstruction)
        }

        /// The runtime's own schema refusal, rebuilt from its typed error. Only
        /// an argument name the tool accepts is kept, never a model value.
        static func argumentRefusal(_ error: ToolError, tool: String) -> String? {
            let names = ComputerAppArgumentRefusal.accepted[tool]?.map(\.name) ?? []
            let reason: ComputerAppArgumentRefusal.Reason
            switch error {
            case .missingArguments(let missing):
                reason = missing.sorted().first(where: names.contains).map { .missing($0) } ?? .schema
            case .invalidArguments(let message):
                if message.hasPrefix("Unknown argument") { reason = .unexpected }
                else if let name = names.first(where: { message.hasPrefix("Argument \($0) ") }) { reason = .value(name) }
                else { reason = .schema }
            default: return nil
            }
            return ComputerAppArgumentRefusal.message(tool: tool, reason: reason)
        }
    }

    /// A built-in toolbox can retain its bounded human/UI diagnostic while
    /// reporting a typed runtime failure. Model-facing recovery remains owned
    /// by `ToolError.recoveryGuidance`, not by this diagnostic text.
    struct ToolReportedFailure: Error, Sendable {
        let error: ToolError
        let diagnostic: String
        let allowsAutomaticRetry: Bool
        init(error: ToolError, diagnostic: String, allowsAutomaticRetry: Bool = true) {
            self.error = error; self.diagnostic = diagnostic
            self.allowsAutomaticRetry = allowsAutomaticRetry
        }
    }

    /// Per-dispatch native-entry proof. Provider entry alone includes an
    /// unapproved modal and cannot establish a possible Computer side effect.
    final class ComputerMutationExecutionProof: @unchecked Sendable {
        private let lock = NSLock()
        private var enteredNativeMutation = false

        func markNativeEntry() { lock.withLock { enteredNativeMutation = true } }
        func markPreEffectRefusal() { lock.withLock { enteredNativeMutation = false } }
        var mayHaveChangedWindow: Bool { lock.withLock { enteredNativeMutation } }

        var interruptedOutcome: ToolError {
            .unknownOutcome("Computer Use stopped after entering an approved native action. Its effect is unknown. Inspect the application yourself, then start a new task; Resume is disabled to avoid repeating the action.")
        }
    }

    enum ComputerMutationExecutionScope {
        @TaskLocal static var current: ComputerMutationExecutionProof?
    }

    struct ToolExecutionContext: Sendable {
        let taskID: UUID
        let workspaceRoot: URL?
        let permissionProfile: Set<ToolPermission>
        let taskContract: AgentTaskContract?

        init(
            taskID: UUID,
            workspaceRoot: URL? = nil,
            permissionProfile: Set<ToolPermission> = Set(ToolPermission.allCases),
            taskContract: AgentTaskContract? = nil
        ) {
            self.taskID = taskID
            self.workspaceRoot = workspaceRoot
            self.permissionProfile = permissionProfile
            self.taskContract = taskContract
        }
    }

    protocol ToolProvider: Sendable {
        var definitions: [ToolDefinition] { get }
        func execute(
            _ call: ToolCall,
            context: ToolExecutionContext
        ) async throws -> ToolOutcome
    }

    struct ClosureToolProvider: ToolProvider, Sendable {
        let definitions: [ToolDefinition]
        private let body: @Sendable (ToolCall, ToolExecutionContext) async throws -> ToolOutcome

        init(
            definitions: [ToolDefinition],
            body: @escaping @Sendable (
                ToolCall,
                ToolExecutionContext
            ) async throws -> ToolOutcome
        ) {
            self.definitions = definitions
            self.body = body
        }

        func execute(
            _ call: ToolCall,
            context: ToolExecutionContext
        ) async throws -> ToolOutcome {
            try await body(call, context)
        }
    }

    struct ToolTraceEntry: Codable, Hashable, Sendable {
        let result: ToolResult
        let permission: ToolPermission
    }

    /// Kept to read results of the removed tool-group directory.
    enum ToolPresentationKind: String, Codable, Hashable, Sendable { case directory }

    actor ToolRuntime {
        private struct Registration: Sendable {
            let definition: ToolDefinition
            let provider: any ToolProvider
        }

        private var registrations: [String: Registration] = [:]
        private var trace: [ToolTraceEntry] = []
        private let maximumTraceEntries: Int

        init(
            providers: [any ToolProvider],
            maximumTraceEntries: Int = 512
        ) throws {
            self.maximumTraceEntries = min(max(maximumTraceEntries, 1), 4_096)
            for provider in providers {
                for definition in provider.definitions {
                    guard !definition.name.isEmpty,
                          definition.name.utf8.count <= AgentToolbox.maxToolNameBytes
                    else {
                        throw ToolError.invalidArguments("Invalid tool name")
                    }
                    guard registrations[definition.name] == nil else {
                        throw ToolError.invalidArguments(
                            "Duplicate tool definition: \(definition.name)"
                        )
                    }
                    registrations[definition.name] = Registration(
                        definition: definition,
                        provider: provider
                    )
                }
            }
        }

        var definitions: [ToolDefinition] {
            registrations.values.map(\.definition).sorted { $0.name < $1.name }
        }

        func permission(for toolName: String) -> ToolPermission? {
            registrations[toolName]?.definition.permission
        }

        /// MCP tools that declare themselves read-only.
        func readOnlyMCPToolNames() -> Set<String> {
            Set(registrations.compactMap { name, registration in
                (registration.provider as? MCPToolProvider)?.routes[name]?.isReadOnly == true ? name : nil
            })
        }

        func isSuccessfulMCPAction(_ result: ToolResult) -> Bool {
            guard result.succeeded, result.providerWasInvokedStorage == true,
                  let provider = registrations[result.toolName]?.provider as? MCPToolProvider else { return false }
            return provider.routes[result.toolName]?.isReadOnly == false
        }

        func executionTrace() -> [ToolTraceEntry] { trace }

        func execute(
            _ incomingCall: ToolCall,
            context: ToolExecutionContext,
            maximumAttempts: Int = 2
        ) async -> ToolResult {
            let startedAt = Date()
            var call = incomingCall
            guard let registration = registrations[call.name] else {
                return record(
                    failure: .unknownTool(call.name),
                    call: call,
                    startedAt: startedAt,
                    attempt: 1,
                    permission: .readOnly
                )
            }
            do {
                call = try registration.definition.normalized(incomingCall)
                try registration.definition.validate(call)
            } catch let error as ToolError {
                // Missing/mistyped frozen fields fail schema validation before
                // the contract gate. Supply the same bounded correction only
                // for this registered, currently permitted command. Keep
                // ordinary schema and permission failures on their own path.
                let correction: AgentTaskContract.FocusedCommandCorrection?
                if registration.definition.name == WorkspaceCommandToolbox.toolName,
                   registration.definition.permission == .processExecution,
                   context.permissionProfile.contains(.processExecution) {
                    correction = context.taskContract?.focusedCommandCorrection(for: call)
                } else {
                    correction = nil
                }
                return record(
                    failure: correction.map(ToolError.frozenFocusedCommandMismatch)
                        ?? (call.name == WorkspaceCommandToolbox.toolName
                            ? WorkspaceCommandToolbox.schemaError(error, arguments: call.arguments) : error),
                    call: call,
                    startedAt: startedAt,
                    attempt: 1,
                    permission: registration.definition.permission
                )
            } catch {
                return record(
                    failure: .invalidArguments(error.localizedDescription),
                    call: call,
                    startedAt: startedAt,
                    attempt: 1,
                    permission: registration.definition.permission
                )
            }
            guard context.permissionProfile.contains(registration.definition.permission) else {
                return record(
                    failure: .permissionDenied(registration.definition.permission.rawValue),
                    call: call,
                    startedAt: startedAt,
                    attempt: 1,
                    permission: registration.definition.permission
                )
            }

            let attempts = registration.definition.effectiveComputerOperation == .mutation
                ? 1 : min(max(maximumAttempts, 1), 4)
            var providerWasInvoked = false
            for attempt in 1...attempts {
                let computerMutation = registration.definition.effectiveComputerOperation == .mutation
                    ? ComputerMutationExecutionProof() : nil
                do {
                    try Task.checkCancellation()
                    providerWasInvoked = true
                    let outcome = try await ComputerMutationExecutionScope.$current.withValue(computerMutation) {
                        try await registration.provider.execute(call, context: context)
                    }
                    // A returned native success/unknown result remains actual
                    // evidence even if cancellation arrived at stream teardown.
                    // Do not replace it with a replayable generic cancellation.
                    if Task.isCancelled, computerMutation?.mayHaveChangedWindow != true {
                        return record(
                            failure: .cancelled,
                            call: call,
                            startedAt: startedAt,
                            attempt: attempt,
                            permission: registration.definition.permission,
                            providerWasInvoked: true,
                            processMayHaveStarted: outcome.processMayHaveStarted,
                            projectWorkspaceEffect: outcome.projectWorkspaceEffect
                        )
                    }
                    if let error = outcome.error,
                       error.isRetryable,
                       attempt < attempts {
                        continue
                    }
                    let bounded = Self.boundedOutput(
                        outcome.payload,
                        maximumBytes: registration.definition.maximumOutputBytes
                    )
                    return record(
                        result: ToolResult(
                            callID: call.id,
                            toolName: call.name,
                            content: bounded.text,
                            error: outcome.error,
                            startedAt: startedAt,
                            finishedAt: Date(),
                            attempt: attempt,
                            wasTruncated: bounded.wasTruncated || outcome.wasTruncated,
                            outcomeKind: outcome.kind,
                            projectCommandReceipt: outcome.projectCommandReceipt,
                            providerWasInvoked: true,
                            processMayHaveStarted: outcome.processMayHaveStarted,
                            projectWorkspaceEffect: outcome.projectWorkspaceEffect,
                            appLayoutFindings: outcome.appLayoutFindings,
                            testFailures: outcome.testFailures,
                            nonTestFileEdits: outcome.nonTestFileEdits
                        ),
                        permission: registration.definition.permission
                    )
                } catch is CancellationError {
                    return record(
                        failure: computerMutation.flatMap {
                            $0.mayHaveChangedWindow ? $0.interruptedOutcome : nil
                        } ?? .cancelled,
                        call: call,
                        startedAt: startedAt,
                        attempt: attempt,
                        permission: registration.definition.permission,
                        providerWasInvoked: providerWasInvoked
                    )
                } catch let reported as ToolReportedFailure {
                    if attempt < attempts, reported.allowsAutomaticRetry, reported.error.isRetryable { continue }
                    let outcome = ToolOutcome.from(
                        error: reported.error,
                        payload: reported.diagnostic
                    )
                    let bounded = Self.boundedOutput(
                        outcome.payload,
                        maximumBytes: registration.definition.maximumOutputBytes
                    )
                    return record(
                        result: ToolResult(
                            callID: call.id,
                            toolName: call.name,
                            content: bounded.text,
                            error: outcome.error,
                            startedAt: startedAt,
                            finishedAt: Date(),
                            attempt: attempt,
                            wasTruncated: bounded.wasTruncated || outcome.wasTruncated,
                            outcomeKind: outcome.kind,
                            projectCommandReceipt: outcome.projectCommandReceipt,
                            providerWasInvoked: true,
                            processMayHaveStarted: outcome.processMayHaveStarted,
                            projectWorkspaceEffect: outcome.projectWorkspaceEffect,
                            appLayoutFindings: outcome.appLayoutFindings
                        ),
                        permission: registration.definition.permission
                    )
                } catch let error as ToolError {
                    if case .timedOut = error, let computerMutation,
                       computerMutation.mayHaveChangedWindow {
                        return record(
                            failure: computerMutation.interruptedOutcome,
                            call: call,
                            startedAt: startedAt,
                            attempt: attempt,
                            permission: registration.definition.permission,
                            providerWasInvoked: providerWasInvoked
                        )
                    }
                    if attempt < attempts, error.isRetryable { continue }
                    return record(
                        failure: error,
                        call: call,
                        startedAt: startedAt,
                        attempt: attempt,
                        permission: registration.definition.permission,
                        providerWasInvoked: providerWasInvoked
                    )
                } catch is AgentRepetitionPause {
                    return record(failure: .repetitiveGenerationPause, call: call, startedAt: startedAt,
                        attempt: attempt, permission: registration.definition.permission,
                        providerWasInvoked: providerWasInvoked)
                } catch {
                    let toolError = ToolError.providerFailure(error.localizedDescription)
                    if attempt < attempts { continue }
                    return record(
                        failure: toolError,
                        call: call,
                        startedAt: startedAt,
                        attempt: attempt,
                        permission: registration.definition.permission,
                        providerWasInvoked: providerWasInvoked
                    )
                }
            }
            return record(
                failure: .providerFailure("Retry budget exhausted"),
                call: call,
                startedAt: startedAt,
                attempt: attempts,
                permission: registration.definition.permission,
                providerWasInvoked: providerWasInvoked
            )
        }

        private func record(
            failure: ToolError,
            call: ToolCall,
            startedAt: Date,
            attempt: Int,
            permission: ToolPermission,
            providerWasInvoked: Bool = false,
            processMayHaveStarted: Bool? = nil,
            projectWorkspaceEffect: ProjectWorkspaceEffect? = nil
        ) -> ToolResult {
            record(
                result: ToolResult(
                    callID: call.id,
                    toolName: call.name,
                    content: "",
                    error: failure,
                    startedAt: startedAt,
                    finishedAt: Date(),
                    attempt: attempt,
                    wasTruncated: false,
                    providerWasInvoked: providerWasInvoked,
                    processMayHaveStarted: processMayHaveStarted,
                    projectWorkspaceEffect: projectWorkspaceEffect
                ),
                permission: permission
            )
        }

        private func record(
            result: ToolResult,
            permission: ToolPermission
        ) -> ToolResult {
            trace.append(ToolTraceEntry(result: result, permission: permission))
            if trace.count > maximumTraceEntries {
                trace.removeFirst(trace.count - maximumTraceEntries)
            }
            return result
        }

        private nonisolated static func boundedOutput(
            _ text: String,
            maximumBytes: Int
        ) -> (text: String, wasTruncated: Bool) {
            guard text.utf8.count > maximumBytes else { return (text, false) }
            let marker = "\n\n… tool output truncated …\n\n"
            let contentBudget = max(0, maximumBytes - marker.utf8.count)
            let headBytes = contentBudget / 2
            let tailBytes = contentBudget - headBytes
            let head = AgentToolbox.boundedUTF8(text, maximumBytes: headBytes)
            var tailData = Data(text.utf8.suffix(tailBytes))
            while !tailData.isEmpty, String(data: tailData, encoding: .utf8) == nil {
                tailData.removeFirst()
            }
            return (head + marker + (String(data: tailData, encoding: .utf8) ?? ""), true)
        }
    }

    enum AgentPhase: String, Codable, Hashable, Sendable {
        case planning
        case acting
        case observing
        case evaluating
        case compacting
        case recovering
        case finished
        case failed
        case cancelled
    }

    enum TraceStopReason: String, Codable, Hashable, Sendable {
        case budgetExceeded
        case modelUnloaded
        case modelRestoreLimitReached
        case repetitiveGeneration
        case emptyGeneration
        case maxSteps
        case toolFailure
        case cancelled
        case compactionFailed
        case unverifiedCompletion
        case unknown
    }

    enum StopReason: String, Codable, Hashable, Sendable {
        case success
        case failure
        case maximumSteps
        case userCancelled
        case unverifiedCompletion
    }

    enum GoalStateError: Error, LocalizedError {
        case missingProgress
        case unexpectedProgress
        case policyMismatch
        case alreadyStarted
        case unknownMutationOutcome
        case invalidClarification
        case clarificationLimitReached
        case clarificationUnavailable

        var errorDescription: String? {
            switch self {
            case .missingProgress:
                "The saved Goal task has no durable progress. Start a new task."
            case .unexpectedProgress:
                "Saved Goal progress has no matching reviewed Goal contract. Start a new task."
            case .policyMismatch:
                "The saved Goal limits do not match the reviewed contract. Start a new task."
            case .alreadyStarted:
                "Goal accounting cannot start after execution has already begun. Start a new task."
            case .unknownMutationOutcome:
                "A previous mutation has an unknown outcome. Inspect the workspace and start a new task."
            case .invalidClarification:
                String(localized: "Goal clarification must contain at most 4096 UTF-8 bytes, without null characters.")
            case .clarificationLimitReached:
                String(localized: "Goal clarifications are limited to 8 entries and 16 KiB in total.")
            case .clarificationUnavailable:
                String(localized: "Additional information can only be added to a blocked Goal.")
            }
        }
    }

    enum CompletionRequirement: String, Codable, CaseIterable, Hashable, Sendable {
        case workspaceMutation
        case build
        case test
        /// Derived only from an explicit frozen exact-path task contract.
        case requiredFileRead
        /// A scoped Git observation explicitly required by the frozen task.
        case requiredGitDiff
        case expectedFileContent
        /// Decode-only compatibility for Build 90 runtime snapshots. The
        /// AgentState accessor re-derives strict build/test requirements from
        /// the original task and new snapshots never write this value.
        case legacyBuildOrTest = "buildOrTest"
    }

    /// Durable lifecycle for the exact bounded input shared by all three
    /// Council roles. Optional storage distinguishes pre-hardening snapshots
    /// (which may be migrated once) from a current run whose freeze was
    /// interrupted or failed and must never be rebuilt from changed controls.
    enum CouncilRoleContextPreparation: String, Codable, Hashable, Sendable {
        case pending
        case frozen
        case failed
    }

    /// Descriptor identity for the project authority boundary. The lexical
    /// path alone is insufficient because a directory can be replaced at the
    /// same path while an Agent/Council run is paused.
    struct WorkspaceRootBinding: Codable, Hashable, Sendable {
        let path: String
        let device: Int64
        let inode: UInt64
        let birthSeconds: Int64
        let birthNanoseconds: Int64

        init(validatedRoot: ValidatedWorkspaceRoot) {
            path = validatedRoot.url.path
            device = validatedRoot.device
            inode = validatedRoot.inode
            birthSeconds = validatedRoot.birthSeconds
            birthNanoseconds = validatedRoot.birthNanoseconds
        }

        static func capture(path: String) throws -> Self {
            let validated = try WorkspaceRootValidator.validatedDirectory(
                URL(fileURLWithPath: path, isDirectory: true)
            )
            return Self(validatedRoot: validated)
        }
    }

    /// Durable lifecycle for the exact execution and model-visible tool surface
    /// of one structured run. A pending or failed freeze is never rebuilt on
    /// Resume because doing so could silently grant a different capability set.
    enum ToolCapabilityManifestPreparation: String, Codable, Hashable, Sendable {
        case pending
        case frozen
        case failed
    }

    /// Stable projection of the loaded local runtime. Keep this separate from
    /// `ModelRuntimeProvider`, whose concrete GGUF prompt-family type is not
    /// Codable and whose future capability additions must not silently alter a
    /// previously frozen run.
    struct ModelRuntimeBinding: Codable, Hashable, Sendable {
        let format: ModelRuntimeFormat
        let packageFormat: ModelPackageFormat
        let modelKind: ModelKind
        let toolCalling: ModelCapabilityState
        let promptFamily: String?
        let modelIdentifier: String
        let architecture: String?
        let packageFingerprint: String
        var externalBindingDigest: String? = nil

        init(
            provider: ModelRuntimeProvider,
            modelIdentifier: String,
            architecture: String?,
            packageFingerprint: String
        ) {
            format = provider.format
            packageFormat = provider.packageFormat
            modelKind = provider.kind
            toolCalling = provider.capabilities.toolCalling
            switch provider.promptFamily {
            case .onyxATEM: promptFamily = "onyxATEM"
            case .gemmaTurn: promptFamily = "gemmaTurn"
            case .gemmaTools: promptFamily = "gemmaTools"
            case .qwen4: promptFamily = "qwen4"
            case .embedded: promptFamily = "embedded"
            case .generic: promptFamily = "generic"
            case .inkling: promptFamily = "inkling"
            case nil: promptFamily = nil
            }
            self.modelIdentifier = modelIdentifier
            self.architecture = architecture
            self.packageFingerprint = packageFingerprint
            self.externalBindingDigest = provider.externalBindingDigest
        }

        init(
            format: ModelRuntimeFormat,
            packageFormat: ModelPackageFormat,
            modelKind: ModelKind,
            toolCalling: ModelCapabilityState,
            promptFamily: String? = nil,
            modelIdentifier: String = "/tmp/Build165Model",
            architecture: String? = "qwen3",
            packageFingerprint: String = String(repeating: "c", count: 64)
        ) {
            self.format = format
            self.packageFormat = packageFormat
            self.modelKind = modelKind
            self.toolCalling = toolCalling
            self.promptFamily = promptFamily
            self.modelIdentifier = modelIdentifier
            self.architecture = architecture
            self.packageFingerprint = packageFingerprint
        }
    }

    /// Authority identity for one explicitly selected Computer Use window.
    /// Presentation fields such as title and frame intentionally do not belong
    /// here: they can change without transferring authority to another target.
    struct ComputerTargetBinding: Codable, Hashable, Sendable {
        /// Explicitly distinguishes kernel birth from legacy AppKit dates.
        /// Missing extension retains historical JSON and canonical bytes.
        struct KernelProcessBinding: Codable, Hashable, Sendable {
            let schemaVersion: Int
            let startSeconds: UInt64
            let startMicroseconds: UInt64
            let executablePath: String

            init(schemaVersion: Int = 1, startSeconds: UInt64,
                 startMicroseconds: UInt64, executablePath: String) {
                self.schemaVersion = schemaVersion
                self.startSeconds = startSeconds
                self.startMicroseconds = startMicroseconds
                self.executablePath = executablePath
            }
        }

        let processID: Int64
        let bundleIdentifier: String
        // Under kernelProcess these integer fields mirror the explicitly
        // tagged kernel birth. They are never materialized as an AppKit Date.
        let launchSeconds: Int64
        let launchNanoseconds: Int64
        let windowID: UInt64
        let kernelProcess: KernelProcessBinding?

        init?(target: ComputerWindowIdentity, matchingFrozenIdentity frozen: Self? = nil) {
            if let frozen, !frozen.isValid { return nil }
            if let identity = target.processIdentity {
                guard identity.isValid, identity.processID == target.processID,
                      identity.bundleIdentifier == target.bundleIdentifier else { return nil }
            }
            // Old saved runs retain their original date-based restriction and
            // digest even when a fresh selection also supplies kernel identity.
            let requiresLegacyDate = frozen != nil && frozen?.kernelProcess == nil
            if !requiresLegacyDate, let identity = target.processIdentity {
                self.init(processID: Int64(target.processID), bundleIdentifier: target.bundleIdentifier,
                    launchSeconds: Int64(identity.startSeconds),
                    launchNanoseconds: Int64(identity.startMicroseconds) * 1_000,
                    windowID: UInt64(target.windowID), kernelProcess: .init(
                        startSeconds: identity.startSeconds, startMicroseconds: identity.startMicroseconds,
                        executablePath: identity.executablePath))
                return
            }
            guard frozen?.kernelProcess == nil else { return nil }
            guard let launchDate = target.launchDate else { return nil }
            let interval = launchDate.timeIntervalSince1970
            let seconds = floor(interval)
            guard interval.isFinite, seconds >= Double(Int64.min),
                  seconds < Double(Int64.max) else { return nil }
            var nanoseconds = Int64(
                ((interval - seconds) * 1_000_000_000).rounded()
            )
            var wholeSeconds = Int64(seconds)
            if nanoseconds == 1_000_000_000 {
                wholeSeconds += 1
                nanoseconds = 0
            }
            self.init(processID: Int64(target.processID), bundleIdentifier: target.bundleIdentifier,
                launchSeconds: wholeSeconds, launchNanoseconds: nanoseconds,
                windowID: UInt64(target.windowID), kernelProcess: nil)
        }

        init(
            processID: Int64,
            bundleIdentifier: String,
            launchSeconds: Int64,
            launchNanoseconds: Int64,
            windowID: UInt64,
            kernelProcess: KernelProcessBinding? = nil
        ) {
            self.processID = processID
            self.bundleIdentifier = bundleIdentifier
            self.launchSeconds = launchSeconds
            self.launchNanoseconds = launchNanoseconds
            self.windowID = windowID
            self.kernelProcess = kernelProcess
        }

        var isValid: Bool {
            guard processID > 0, windowID > 0, !bundleIdentifier.isEmpty,
                  (0..<1_000_000_000).contains(launchNanoseconds) else { return false }
            guard let kernelProcess else { return true }
            guard kernelProcess.schemaVersion == 1, let pid = pid_t(exactly: processID),
                  let seconds = Int64(exactly: kernelProcess.startSeconds),
                  kernelProcess.startMicroseconds < 1_000_000,
                  launchSeconds == seconds,
                  launchNanoseconds == Int64(kernelProcess.startMicroseconds) * 1_000 else { return false }
            return ComputerAppProcessIdentity(bundleIdentifier: bundleIdentifier, processID: pid,
                startSeconds: kernelProcess.startSeconds, startMicroseconds: kernelProcess.startMicroseconds,
                executablePath: kernelProcess.executablePath).isValid
        }
    }

    /// App authority is intentionally separate from legacy window authority.
    /// A new RAM grant may have a different revision after relaunch, but it
    /// must explicitly select the same bundle and exact backend semantics.
    struct ComputerAppBinding: Codable, Hashable, Sendable {
        let bundleIdentifier: String
        let backendIdentifier: String
        let backendRevision: String
        var observationMode: String? = nil

        var isValid: Bool {
            !bundleIdentifier.isEmpty && bundleIdentifier.utf8.count <= 512
                && !backendIdentifier.isEmpty && backendIdentifier.utf8.count <= 512
                && backendRevision.utf8.count == 40
                && backendRevision.unicodeScalars.allSatisfy {
                    ("0"..."9").contains(String($0)) || ("a"..."f").contains(String($0))
                }
                && (observationMode == nil || ComputerAppObservationMode(rawValue: observationMode!) != nil)
        }
    }

    /// Stable, secret-minimizing projection of one enabled project MCP server.
    /// Arguments affect authority but may contain private values, so the
    /// runtime persists only their ordered, domain-separated digest. A
    /// descriptor-safe executable digest closes the same-inode/same-size
    /// replacement gap without making provenance-only ctime changes terminal.
    struct MCPServerBinding: Codable, Hashable, Sendable {
        let name: String
        let executable: String
        let argumentsSHA256: String
        let executableSHA256: String
        let device: Int64
        let inode: UInt64
        let size: Int64
        let modificationSeconds: Int64
        let modificationNanoseconds: Int64

        init(
            name: String,
            executable: String,
            arguments: [String],
            executableSHA256: String,
            identity: RegularFileIdentity
        ) throws {
            self.name = name
            self.executable = executable
            argumentsSHA256 = try Self.argumentsDigest(arguments)
            self.executableSHA256 = executableSHA256
            device = identity.device
            inode = identity.inode
            size = identity.size
            modificationSeconds = identity.modificationSeconds
            modificationNanoseconds = identity.modificationNanoseconds
        }

        init(
            name: String,
            executable: String,
            argumentsSHA256: String,
            executableSHA256: String,
            device: Int64,
            inode: UInt64,
            size: Int64,
            modificationSeconds: Int64,
            modificationNanoseconds: Int64
        ) {
            self.name = name
            self.executable = executable
            self.argumentsSHA256 = argumentsSHA256
            self.executableSHA256 = executableSHA256
            self.device = device
            self.inode = inode
            self.size = size
            self.modificationSeconds = modificationSeconds
            self.modificationNanoseconds = modificationNanoseconds
        }

        private static func argumentsDigest(_ arguments: [String]) throws -> String {
            var writer = try ToolCapabilityManifestWriter(
                domain: "LLMini.tool-capability-mcp-argv.v1"
            )
            try writer.append(arguments.count)
            for argument in arguments {
                try writer.append(argument)
            }
            return writer.finalize()
        }
    }

    enum ToolCapabilityManifestError: LocalizedError, Equatable, Sendable {
        case invalidCandidate
        case incompleteFreeze
        case failedFreeze
        case corruptSnapshot
        case capabilityMismatch([String])

        var errorDescription: String? {
            switch self {
            case .invalidCandidate:
                "The current Agent tool capability manifest is invalid. Start a new task after checking the selected model and tools."
            case .incompleteFreeze:
                "Resume was refused because the original Agent tool capability freeze did not finish. Start a new task."
            case .failedFreeze:
                "Resume was refused because the original Agent tool capability freeze failed. Start a new task."
            case .corruptSnapshot:
                "Resume was refused because the saved Agent tool capability manifest is incomplete or corrupt. Start a new task."
            case .capabilityMismatch(let names):
                if names.isEmpty {
                    "Resume was refused because the Agent tool capabilities no longer match the frozen run. Start a new task."
                } else {
                    "Resume was refused because the Agent tool capabilities changed for: \(names.joined(separator: ", ")). Start a new task."
                }
            }
        }
    }

    /// Complete, bounded continuity identity for one structured run. Runtime
    /// definitions and the exact canonical schema text shown to the parent
    /// model are both retained because Council and overview flows deliberately
    /// register tools that are not model-visible.
    struct ToolCapabilityManifest: Codable, Hashable, Sendable {
        static let currentSchemaVersion = 1
        /// Bump whenever provider execution semantics, containment, or launch
        /// policy changes without an accompanying schema-text change.
        static let currentToolRuntimeABIVersion = 1
        static let maximumDefinitions = 512
        static let maximumVisibleSchemaBytes = 256 * 1_024
        static let maximumCanonicalBytes = 768 * 1_024

        let schemaVersion: Int
        let toolRuntimeABIVersion: Int
        let registeredDefinitions: [ToolDefinition]
        let modelVisibleSchemaJSON: String
        let modelVisibleToolNames: [String]
        let permissionProfile: Set<ToolPermission>
        let projectMemoryEnabled: Bool
        let automaticLongTaskContinuationEnabled: Bool
        let modelRuntime: ModelRuntimeBinding
        let workspaceRoot: WorkspaceRootBinding?
        let computerTarget: ComputerTargetBinding?
        let computerApp: ComputerAppBinding?
        let mcpServers: [MCPServerBinding]
        /// Nil retains the exact fixed legacy presentation and canonical bytes.
        /// For compact runs modelVisibleSchemaJSON holds the full potential
        /// catalog; active per-pass subsets are separate durable state.
        /// Tool groups frozen by builds before 252; a manifest with one is legacy.
        let toolExposureBinding: JSONValue?

        init(
            registeredDefinitions: [ToolDefinition],
            modelVisibleSchemaJSON: String,
            modelVisibleToolNames: [String],
            permissionProfile: Set<ToolPermission>,
            modelRuntime: ModelRuntimeBinding,
            workspaceRoot: WorkspaceRootBinding?,
            computerTarget: ComputerTargetBinding?,
            mcpServers: [MCPServerBinding],
            projectMemoryEnabled: Bool = true,
            automaticLongTaskContinuationEnabled: Bool = false,
            computerApp: ComputerAppBinding? = nil,
            toolExposureBinding: JSONValue? = nil
        ) throws {
            schemaVersion = Self.currentSchemaVersion
            toolRuntimeABIVersion = Self.currentToolRuntimeABIVersion
            self.registeredDefinitions = registeredDefinitions.sorted {
                $0.name < $1.name
            }
            self.modelVisibleSchemaJSON = modelVisibleSchemaJSON
            self.modelVisibleToolNames = modelVisibleToolNames
            self.permissionProfile = permissionProfile
            self.projectMemoryEnabled = projectMemoryEnabled
            self.automaticLongTaskContinuationEnabled =
                automaticLongTaskContinuationEnabled
            self.modelRuntime = modelRuntime
            self.workspaceRoot = workspaceRoot
            self.computerTarget = computerTarget
            self.computerApp = computerApp
            self.toolExposureBinding = toolExposureBinding
            self.mcpServers = mcpServers.sorted {
                if $0.name != $1.name { return $0.name < $1.name }
                return $0.executable < $1.executable
            }
            _ = try canonicalSHA256()
        }

        func canonicalSHA256() throws -> String {
            guard schemaVersion == Self.currentSchemaVersion,
                  toolRuntimeABIVersion == Self.currentToolRuntimeABIVersion,
                  registeredDefinitions.count <= Self.maximumDefinitions,
                  Set(registeredDefinitions.map(\.name)).count
                    == registeredDefinitions.count,
                  modelVisibleSchemaJSON.utf8.count
                    <= Self.maximumVisibleSchemaBytes,
                  Set(modelVisibleToolNames).count
                    == modelVisibleToolNames.count,
                  Set(modelVisibleToolNames).isSubset(
                    of: Set(registeredDefinitions.map(\.name))
                  ),
                  Set(mcpServers.map(\.name)).count == mcpServers.count,
                  computerTarget.map(\.isValid) ?? true,
                  computerApp.map(\.isValid) ?? true,
                  computerApp == nil || computerTarget == nil,
                  mcpServers.allSatisfy({
                      Self.isSHA256($0.argumentsSHA256)
                        && Self.isSHA256($0.executableSHA256)
                  })
            else { throw ToolCapabilityManifestError.invalidCandidate }

            var writer = try ToolCapabilityManifestWriter(
                domain: "LLMini.tool-capability-manifest.v1",
                maximumBytes: Self.maximumCanonicalBytes
            )
            try writer.append(schemaVersion)
            try writer.append(toolRuntimeABIVersion)
            try writer.append(registeredDefinitions.count)
            for definition in registeredDefinitions.sorted(by: { $0.name < $1.name }) {
                guard !definition.name.isEmpty,
                      definition.name.utf8.count <= AgentToolbox.maxToolNameBytes,
                      definition.timeoutSeconds.isFinite
                else { throw ToolCapabilityManifestError.invalidCandidate }
                try writer.append(definition.name)
                try writer.append(definition.description)
                try writer.append(definition.permission.rawValue)
                try writer.append(definition.timeoutSeconds.bitPattern)
                if let timeoutKind = definition.timeoutKind {
                    try writer.append(timeoutKind.rawValue)
                }
                try writer.append(definition.maximumOutputBytes)
                let arguments = definition.arguments.sorted { $0.key < $1.key }
                try writer.append(arguments.count)
                for (name, argument) in arguments {
                    try writer.append(name)
                    try writer.append(argument.kind.rawValue)
                    try writer.append(argument.description)
                    try writer.append(argument.isRequired)
                    try writer.append(argument.arrayElementKind != nil)
                    if let element = argument.arrayElementKind {
                        try writer.append(element.rawValue)
                    }
                    try writer.append(argument.allowedStringValues != nil)
                    if let allowed = argument.allowedStringValues {
                        let values = allowed.sorted()
                        try writer.append(values.count)
                        for value in values { try writer.append(value) }
                    }
                    try writer.append(argument.constraintIsPolicy)
                }
            }
            try writer.append(modelVisibleSchemaJSON)
            try writer.append(modelVisibleToolNames.count)
            for name in modelVisibleToolNames { try writer.append(name) }
            let permissions = permissionProfile.map(\.rawValue).sorted()
            try writer.append(permissions.count)
            for permission in permissions { try writer.append(permission) }
            try writer.append(projectMemoryEnabled)
            try writer.append(automaticLongTaskContinuationEnabled)
            try writer.append(modelRuntime.format.rawValue)
            try writer.append(modelRuntime.packageFormat.rawValue)
            if let external = modelRuntime.externalBindingDigest {
                guard Self.isSHA256(external) else { throw ToolCapabilityManifestError.invalidCandidate }
                try writer.append("external-agent-v2")
                try writer.append(external)
            }
            try writer.append(modelRuntime.modelKind.rawValue)
            try writer.append(modelRuntime.toolCalling.rawValue)
            try writer.append(modelRuntime.promptFamily != nil)
            if let family = modelRuntime.promptFamily { try writer.append(family) }
            guard !modelRuntime.modelIdentifier.isEmpty,
                  modelRuntime.modelIdentifier.utf8.count
                    <= AgentToolbox.maxPathBytes,
                  modelRuntime.architecture.map({
                      !$0.isEmpty && $0.utf8.count <= 256
                  }) ?? true,
                  Self.isSHA256(modelRuntime.packageFingerprint)
            else { throw ToolCapabilityManifestError.invalidCandidate }
            try writer.append(modelRuntime.modelIdentifier)
            try writer.append(modelRuntime.architecture != nil)
            if let architecture = modelRuntime.architecture {
                try writer.append(architecture)
            }
            try writer.append(modelRuntime.packageFingerprint)
            try Self.append(workspaceRoot, to: &writer)
            try Self.append(computerTarget, to: &writer)
            let servers = mcpServers.sorted {
                if $0.name != $1.name { return $0.name < $1.name }
                return $0.executable < $1.executable
            }
            try writer.append(servers.count)
            for server in servers {
                try writer.append(server.name)
                try writer.append(server.executable)
                try writer.append(server.argumentsSHA256)
                try writer.append(server.executableSHA256)
                try writer.append(server.device)
                try writer.append(server.inode)
                try writer.append(server.size)
                try writer.append(server.modificationSeconds)
                try writer.append(server.modificationNanoseconds)
            }
            // Preserve historical nil-app digests byte-for-byte. New app
            // authority and execution metadata are a domain-tagged extension.
            if let computerApp {
                try writer.append("LLMini.computer-app-authority.v1")
                try writer.append(computerApp.bundleIdentifier)
                try writer.append(computerApp.backendIdentifier)
                try writer.append(computerApp.backendRevision)
            }
            let computerDefinitions = registeredDefinitions.filter { $0.computerOperation != nil }
                .sorted { $0.name < $1.name }
            if !computerDefinitions.isEmpty {
                try writer.append("LLMini.computer-operation-metadata.v1")
                try writer.append(computerDefinitions.count)
                for definition in computerDefinitions {
                    try writer.append(definition.name)
                    try writer.append(definition.computerOperation!.rawValue)
                }
            }
            if let kernel = computerTarget?.kernelProcess {
                try writer.append("LLMini.computer-window-kernel-authority.v1")
                try writer.append(kernel.schemaVersion)
                try writer.append(kernel.startSeconds)
                try writer.append(kernel.startMicroseconds)
                try writer.append(kernel.executablePath)
            }
            // Tool groups were removed; their tools no longer exist to match.
            if toolExposureBinding != nil { throw ToolCapabilityManifestError.invalidCandidate }
            return writer.finalize()
        }

        static func toolSchemaValue(_ value: JSONValue) -> any Sendable {
            switch value {
            case .null: return NSNull()
            case .bool(let value): return value
            case .int(let value): return value
            case .double(let value): return value
            case .string(let value): return value
            case .array(let values): return values.map(toolSchemaValue)
            case .object(let values): return values.mapValues(toolSchemaValue)
            }
        }

        private static func append(
            _ binding: WorkspaceRootBinding?,
            to writer: inout ToolCapabilityManifestWriter
        ) throws {
            try writer.append(binding != nil)
            guard let binding else { return }
            try writer.append(binding.path)
            try writer.append(binding.device)
            try writer.append(binding.inode)
            try writer.append(binding.birthSeconds)
            try writer.append(binding.birthNanoseconds)
        }

        private static func append(
            _ binding: ComputerTargetBinding?,
            to writer: inout ToolCapabilityManifestWriter
        ) throws {
            try writer.append(binding != nil)
            guard let binding else { return }
            try writer.append(binding.processID)
            try writer.append(binding.bundleIdentifier)
            try writer.append(binding.launchSeconds)
            try writer.append(binding.launchNanoseconds)
            try writer.append(binding.windowID)
        }

        static func isSHA256(_ value: String) -> Bool {
            value.utf8.count == 64 && value.unicodeScalars.allSatisfy {
                ("0"..."9").contains(String($0))
                    || ("a"..."f").contains(String($0))
            }
        }
    }

    enum ToolCapabilityManifestResumePolicy {
        enum Resolution: Equatable, Sendable {
            case freeze(String)
            case matched
        }

        /// A preparation that never froze any authority and never reserved or
        /// recorded an action can be prepared again after an explicit Resume.
        /// A partly frozen manifest, compacted evidence, or any possible tool
        /// effect must retain the ordinary fail-closed resume checks.
        static func permitsUnstartedPreparationRetry(_ state: AgentState) -> Bool {
            guard state.toolCapabilityManifestPreparationStorage == .pending
                    || state.toolCapabilityManifestPreparationStorage == .failed,
                  state.toolCapabilityManifestStorage == nil,
                  state.toolCapabilityManifestSHA256Storage == nil,
                  let workspace = state.workspaceRootBindingStorage,
                  state.workspaceRootPathStorage == workspace.path,
                  state.councilConfiguration == nil, state.councilRoleContextPreparationStorage == nil,
                  state.councilRoleContextSnapshotStorage == nil, state.councilReviewReceiptStorage == nil, state.councilFlowStorage == nil,
                  state.modelHandoffsStorage?.isEmpty != false,
                  state.taskContract?.goalPolicy == nil, state.goalProgress == nil,
                  state.currentStep == 0, state.dispatchedActionCount == 0,
                  state.toolHistory.isEmpty, state.contextState.exchanges.isEmpty,
                  state.contextState.compactedSummary == nil, state.contextState.relevantObservations.isEmpty,
                  state.mutationReceipts.isEmpty, state.verificationReceipts.isEmpty,
                  state.workspaceRevision == .zero, state.verifiedCompletionRequirements.isEmpty,
                  !state.executionTrace.contains(where: { $0.step > 0 || $0.phase == .acting || $0.phase == .observing }),
                  state.requiredReadReceiptsStorage?.isEmpty != false,
                  state.requiredGitDiffReceiptsStorage?.isEmpty != false,
                  state.fileContentReceipts.isEmpty, state.requiredArtifactReceipts.isEmpty,
                  state.pendingGitReadApprovalStorage == nil,
                  state.computerRecoveryStorage == nil, state.computerUnknownOutcomeStorage == nil,
                  state.computerObservationReceiptStorage == nil,
                  state.appWindowObservationReceiptsStorage?.isEmpty != false,
                  state.terminalChangedWorkspaceStorage != true,
                  state.contractWorkspaceEffectViolationStorage == nil,
                  state.completionFinalizationStateStorage == nil,
                  state.evaluationToolResultCountStorage == nil || state.evaluationToolResultCountStorage == 0,
                  state.evaluationFailedToolResultCountStorage == nil || state.evaluationFailedToolResultCountStorage == 0
            else { return false }
            return true
        }

        /// Rejects known authority changes before beginning a Computer session
        /// or launching an MCP process. Legacy nil snapshots may perform one
        /// trust-on-first-use freeze before their next model generation.
        static func validatePreflight(
            preparation: ToolCapabilityManifestPreparation?,
            manifest: ToolCapabilityManifest?,
            digest: String?,
            isResuming: Bool,
            modelRuntime: ModelRuntimeBinding,
            workspaceRoot: WorkspaceRootBinding?,
            computerTarget: ComputerTargetBinding?,
            mcpServers: [MCPServerBinding],
            projectMemoryEnabled: Bool = true,
            automaticLongTaskContinuationEnabled: Bool = false,
            computerApp: ComputerAppBinding? = nil
        ) throws {
            guard isResuming else { return }
            switch (preparation, manifest, digest) {
            case (nil, nil, nil):
                return
            case (.pending?, nil, nil):
                throw ToolCapabilityManifestError.incompleteFreeze
            case (.failed?, _, _):
                throw ToolCapabilityManifestError.failedFreeze
            case (.frozen?, let stored?, let storedDigest?):
                guard ToolCapabilityManifest.isSHA256(storedDigest),
                      try stored.canonicalSHA256() == storedDigest
                else { throw ToolCapabilityManifestError.corruptSnapshot }
                var changed: [String] = []
                if stored.modelRuntime != modelRuntime { changed.append("model runtime") }
                if stored.workspaceRoot != workspaceRoot { changed.append("Folder") }
                if stored.computerTarget != computerTarget { changed.append("Computer Use") }
                if stored.computerApp != computerApp { changed.append("Computer application") }
                if stored.projectMemoryEnabled != projectMemoryEnabled {
                    changed.append("project memory")
                }
                if stored.automaticLongTaskContinuationEnabled
                    != automaticLongTaskContinuationEnabled {
                    changed.append("Long Task continuation")
                }
                if stored.mcpServers != mcpServers.sorted(by: {
                    if $0.name != $1.name { return $0.name < $1.name }
                    return $0.executable < $1.executable
                }) { changed.append("MCP") }
                guard changed.isEmpty else {
                    throw ToolCapabilityManifestError.capabilityMismatch(changed)
                }
            default:
                throw ToolCapabilityManifestError.corruptSnapshot
            }
        }

        static func resolve(
            preparation: ToolCapabilityManifestPreparation?,
            manifest: ToolCapabilityManifest?,
            digest: String?,
            candidate: ToolCapabilityManifest,
            isResuming: Bool
        ) throws -> Resolution {
            let candidateDigest = try candidate.canonicalSHA256()
            switch (preparation, manifest, digest) {
            case (nil, nil, nil):
                return .freeze(candidateDigest)
            case (.pending?, nil, nil) where !isResuming:
                return .freeze(candidateDigest)
            case (.pending?, nil, nil):
                throw ToolCapabilityManifestError.incompleteFreeze
            case (.failed?, _, _):
                throw ToolCapabilityManifestError.failedFreeze
            case (.frozen?, let stored?, let storedDigest?):
                guard ToolCapabilityManifest.isSHA256(storedDigest),
                      try stored.canonicalSHA256() == storedDigest
                else { throw ToolCapabilityManifestError.corruptSnapshot }
                guard storedDigest == candidateDigest, stored == candidate else {
                    let storedByName = Dictionary(
                        uniqueKeysWithValues: stored.registeredDefinitions.map {
                            ($0.name, $0)
                        }
                    )
                    let candidateByName = Dictionary(
                        uniqueKeysWithValues: candidate.registeredDefinitions.map {
                            ($0.name, $0)
                        }
                    )
                    let names = Set(storedByName.keys).union(candidateByName.keys)
                        .filter { storedByName[$0] != candidateByName[$0] }
                        .sorted()
                    throw ToolCapabilityManifestError.capabilityMismatch(
                        Array(names.prefix(12))
                    )
                }
                return .matched
            default:
                throw ToolCapabilityManifestError.corruptSnapshot
            }
        }
    }

    private struct ToolCapabilityManifestWriter {
        private var hasher = SHA256()
        private var byteCount = 0
        private let maximumBytes: Int

        init(
            domain: String,
            maximumBytes: Int = ToolCapabilityManifest.maximumCanonicalBytes
        ) throws {
            self.maximumBytes = maximumBytes
            try append(domain)
        }

        mutating func append(_ value: String) throws {
            try append(Data(value.utf8))
        }

        mutating func append(_ value: Bool) throws {
            try append(value ? UInt64(1) : UInt64(0))
        }

        mutating func append(_ value: Int) throws {
            try append(UInt64(bitPattern: Int64(value)))
        }

        mutating func append(_ value: Int64) throws {
            try append(UInt64(bitPattern: value))
        }

        mutating func append(_ value: UInt64) throws {
            var bigEndian = value.bigEndian
            try withUnsafeBytes(of: &bigEndian) { bytes in
                try append(Data(bytes))
            }
        }

        mutating func append(_ value: Data) throws {
            let required = 8 + value.count
            guard required <= maximumBytes - byteCount else {
                throw ToolCapabilityManifestError.invalidCandidate
            }
            var length = UInt64(value.count).bigEndian
            withUnsafeBytes(of: &length) { hasher.update(data: Data($0)) }
            hasher.update(data: value)
            byteCount += required
        }

        mutating func finalize() -> String {
            hasher.finalize().map { String(format: "%02x", $0) }.joined()
        }
    }

    struct CompletionCorrectionState: Codable, Hashable, Sendable {
        var progressSignature: String
        var attempts: Int
    }

    struct EmptyTestCompletionState: Codable, Hashable, Sendable {
        let count: Int
        let reminders: Int
    }

    struct CompletionFinalizationState: Codable, Hashable, Sendable {
        var progressSignature: String
        var attempts: Int
    }

    enum TaskStatus: String, Codable, Hashable, Sendable {
        case pending
        case running
        case done
        case blocked
    }

    struct TaskItem: Codable, Hashable, Identifiable, Sendable {
        let id: UUID
        var title: String
        var status: TaskStatus
        var dependencies: [UUID]
        /// The tool call currently occupying this row. Receipts complete this
        /// node, not whichever blocked item happens to be last.
        var callID: UUID?

        init(
            id: UUID = UUID(),
            title: String,
            status: TaskStatus = .pending,
            dependencies: [UUID] = [],
            callID: UUID? = nil
        ) {
            self.id = id
            self.title = title
            self.status = status
            self.dependencies = dependencies
            self.callID = callID
        }
    }

    /// Every planning pass replaces the whole task graph with whatever the model
    /// returned, so a plan that repeats the same step produces one visible row
    /// per repetition. Collapsing repeated titles keeps the graph readable and
    /// preserves the identity and progress of a task the run already started.
    static func mergedTasks(
        existing: [TaskItem],
        incoming: [TaskItem]
    ) -> [TaskItem] {
        func normalized(_ title: String) -> String {
            title
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
                .split(whereSeparator: \.isWhitespace)
                .joined(separator: " ")
        }

        var existingByTitle: [String: TaskItem] = [:]
        for task in existing where existingByTitle[normalized(task.title)] == nil {
            existingByTitle[normalized(task.title)] = task
        }

        var emitted: Set<String> = []
        var merged: [TaskItem] = []
        for task in incoming {
            let key = normalized(task.title)
            guard !key.isEmpty else {
                merged.append(task)
                continue
            }
            guard !emitted.contains(key) else { continue }
            emitted.insert(key)
            guard let known = existingByTitle[key] else {
                merged.append(task)
                continue
            }
            // A repeated plan entry must not reset a step the run already
            // finished or started; only a genuine forward move is accepted.
            let status: TaskStatus
            switch (known.status, task.status) {
            case (.done, _): status = .done
            case (.running, .pending): status = .running
            default: status = task.status
            }
            merged.append(
                TaskItem(
                    id: known.id,
                    title: task.title,
                    status: status,
                    dependencies: task.dependencies,
                    callID: task.callID ?? known.callID
                )
            )
        }
        return merged
    }

    struct AgentErrorRecord: Codable, Hashable, Sendable {
        let step: Int
        let message: String
        let occurredAt: Date
    }

    /// The model-facing part of a tool exchange. Raw bounded output remains in
    /// the SwiftData activity card; this durable state stores the exact call
    /// plus a small reference/summary that is safe to inject on every pass.
    struct DurableToolExchange: Codable, Hashable, Sendable {
        let call: ToolCall
        var result: ToolResult?
        let startedAt: Date

        init(call: ToolCall, result: ToolResult? = nil, startedAt: Date = .now) {
            self.call = call
            self.result = result
            self.startedAt = startedAt
        }
    }

    /// A user paused this exact built-in Git read while its approval was still
    /// pending. The payload remains in its original cancelled exchange; this
    /// bounded reference is neither permission nor a general retry queue.
    struct PendingGitReadApproval: Codable, Hashable, Sendable {
        static let toolNames: Set<String> = [
            "git_repository_info", "git_status", "git_diff",
        ]

        let taskID: UUID
        let callID: UUID
        let approvalID: UUID
        let callSignature: String
        let workspace: WorkspaceRootBinding

        func validatedCall(in state: AgentState) throws -> ToolCall {
            let matches = state.contextState.exchanges.filter { $0.call.id == callID }
            guard taskID == state.id,
                  workspace == state.workspaceRootBindingStorage,
                  state.toolCapabilityManifestPreparationStorage == .frozen,
                  state.toolCapabilityManifestStorage?.workspaceRoot == workspace,
                  matches.count == 1,
                  let exchange = matches.first,
                  Self.toolNames.contains(exchange.call.name),
                  exchange.call.reliabilitySignature == callSignature,
                  let result = exchange.result,
                  result.callID == callID,
                  result.toolName == exchange.call.name,
                  result.error == .cancelled,
                  result.outcomeKindStorage == .cancelled,
                  result.providerWasInvokedStorage == true,
                  result.processMayHaveStartedStorage != true,
                  result.projectCommandReceipt == nil,
                  result.projectWorkspaceEffect == nil,
                  state.stopReason != .failure,
                  state.contractWorkspaceEffectViolation == nil
            else {
                throw ToolError.policyRejected(
                    "The paused Git approval cannot be matched to its cancelled read. Start a new task."
                )
            }
            return exchange.call
        }
    }

    /// App-owned proof of a required read. Kept separately from model-facing
    /// history so compaction cannot erase completed work or manufacture proof.
    /// The owning run and both sides of the typed exchange must still agree
    /// after decoding; an old transcript or a successful-looking string is not
    /// sufficient. At most one receipt per frozen path is retained.
    struct RequiredReadReceipt: Codable, Hashable, Sendable {
        let runID: UUID
        let exchange: DurableToolExchange

        var relativePath: String? {
            guard let value = exchange.call.arguments["path"],
                  case .string(let path) = value else {
                return nil
            }
            return path
        }

        func isValid(in state: AgentState) -> Bool {
            guard runID == state.id,
                  let path = relativePath,
                  state.taskContract?.requiredReadPaths?.contains(path) == true,
                  exchange.call.name == "read_file",
                  let result = exchange.result
            else { return false }
            return result.callID == exchange.call.id
                && result.toolName == "read_file"
                && result.outcomeKindStorage == .succeeded
                && result.error == nil
                && result.providerWasInvokedStorage == true
        }
    }

    /// Required Git inspection is an observation, not a claim in the final
    /// answer. Keep its bounded typed exchange outside compactable history.
    struct RequiredGitDiffReceipt: Codable, Hashable, Sendable {
        let runID: UUID
        let exchange: DurableToolExchange

        var scope: AgentTaskContract.GitDiffScope? {
            guard exchange.call.arguments.count == 1,
                  case .string(let raw)? = exchange.call.arguments["scope"]
            else { return nil }
            return AgentTaskContract.GitDiffScope(rawValue: raw)
        }

        func isValid(in state: AgentState) -> Bool {
            guard runID == state.id,
                  let scope,
                  state.taskContract?.requiredGitDiffScopes?.contains(scope) == true,
                  exchange.call.name == "git_diff",
                  let result = exchange.result
            else { return false }
            return result.callID == exchange.call.id
                && result.toolName == "git_diff"
                && result.outcomeKindStorage == .succeeded
                && result.error == nil
                && result.providerWasInvokedStorage == true
                && result.content.utf8.count <= StateStore.maximumSnapshotToolResultBytes
        }
    }

    /// Recovery policy for a call persisted before dispatch whose result was
    /// never durably recorded. Read-only inspection is safe to repeat. Every
    /// other call may have changed external state and must fail closed.
    enum InterruptedToolCallPolicy {
        static let safelyRepeatableReadTools: Set<String> = [
            "list_files",
            "read_file",
            "read_files",
            "read_skill",
            "search_code",
            "git_repository_info",
            "git_status",
            "git_diff",
            "computer_inspect",
            "get_app_state",
            // Council children are hard-restricted to read-only tools. If the
            // app stops before the parent receives their result, restarting
            // the three-role review cannot mutate the workspace or repeat an
            // external side effect.
            "consult_council",
            // Listing the schedule reads app state and changes nothing.
            ScheduledTaskToolProvider.listToolName,
        ]

        static func firstUnknownSideEffect(
            in state: AgentState
        ) -> DurableToolExchange? {
            if let unknown = state.computerUnknownOutcomeStorage { return unknown }
            return state.contextState.exchanges.first {
                $0.result == nil
                    && !safelyRepeatableReadTools.contains($0.call.name)
                    && state.computerOperation(for: $0.call.name) != .observation
            }
        }

        static func recoveryObservation(
            for exchange: DurableToolExchange,
            computerOperation: ComputerOperation? = nil
        ) -> String {
            if safelyRepeatableReadTools.contains(exchange.call.name)
                || computerOperation == .observation {
                return """
                    [tool-result status=interrupted outcome=unknown]
                    The app stopped before this read-only tool returned. No result is verified. You may repeat this read-only call if it is still needed.
                    """
            }
            return """
                [tool-result status=interrupted outcome=unknown]
                The app stopped before this side-effecting tool returned. Its outcome is unknown. Do not repeat this operation or claim that it succeeded. Stop and ask the user to inspect the external state.
                """
        }

        static func manualReviewMessage(
            for exchange: DurableToolExchange
        ) -> String {
            if ComputerAppBackend.isComputerTool(exchange.call.name),
               let result = exchange.result, result.outcomeKind == .unknown,
               let diagnostic = ComputerAppDiagnostic.allCases.first(where: {
                   result.content == $0.unknownMessage || result.content == $0.message
               }) {
                return diagnostic.unknownMessage
            }
            return "Outcome unknown: \(exchange.call.name) may have executed before the app stopped. Resume is disabled so LLMmini cannot repeat a possible side effect. Inspect the project or external state, then start a new task."
        }
    }

    struct AgentContextState: Codable, Hashable, Sendable {
        static let maximumExchanges = 48
        static let maximumExchangeBytes = 1 * 1_024 * 1_024
        static let retainedExchangesAfterCompaction = 10
        static let maximumObservations = 24

        var originalTask: String
        var compactedSummary: String?
        var exchanges: [DurableToolExchange]
        var relevantObservations: [String]
        var currentPromptTokens: Int
        var budget: AgentContextBudget?
        var lastCompactionReason: TraceStopReason?
        var updatedAt: Date

        init(originalTask: String) {
            self.originalTask = AgentToolbox.boundedUTF8(
                originalTask,
                maximumBytes: ChatContentPolicy.maxUserPromptBytes
            )
            self.compactedSummary = nil
            self.exchanges = []
            self.relevantObservations = []
            self.currentPromptTokens = 0
            self.budget = nil
            self.lastCompactionReason = nil
            self.updatedAt = .now
        }

        mutating func prepare(_ call: ToolCall) {
            if exchanges.contains(where: { $0.call.id == call.id }) { return }
            exchanges.append(.init(call: call))
            trimExchanges()
            updatedAt = .now
        }

        mutating func record(_ result: ToolResult) {
            if let index = exchanges.lastIndex(where: { $0.call.id == result.callID }) {
                exchanges[index].result = result
            } else {
                exchanges.append(.init(
                    call: ToolCall(id: result.callID, name: result.toolName),
                    result: result,
                    startedAt: result.startedAt
                ))
            }
            let observation = "\(result.toolName) [\(result.callID.uuidString.lowercased())]: "
                + AgentToolbox.boundedUTF8(result.content, maximumBytes: 768)
            if !result.isToolPresentationOnly {
                relevantObservations.append(observation)
                relevantObservations = Array(relevantObservations.suffix(Self.maximumObservations))
            }
            trimExchanges(protecting: result.callID)
            updatedAt = .now
        }

        /// Pending/unknown effects and the first Council handoff remain exact.
        /// Everything else is an optional recent recovery projection; durable
        /// activity previews and file checkpoints have independent ownership.
        mutating func trimExchanges(retainingCompleted limit: Int = Self.maximumExchanges,
                                    protecting currentCallID: UUID? = nil) {
            let councilID = exchanges.first {
                $0.call.name == CouncilToolProvider.toolName && $0.result?.succeeded == true
            }?.call.id
            func isProtected(_ exchange: DurableToolExchange) -> Bool {
                if exchange.result == nil || exchange.call.id == currentCallID || exchange.call.id == councilID { return true }
                if exchange.result?.outcomeKind == .unknown { return true }
                if case .unknownOutcome? = exchange.result?.error { return true }
                return false
            }
            let encoder = JSONEncoder()
            var count = 0
            var bytes = 0
            var retained: Set<UUID> = []
            for exchange in exchanges where isProtected(exchange) {
                retained.insert(exchange.call.id)
                count += 1
                bytes += (try? encoder.encode(exchange).count) ?? Self.maximumExchangeBytes
            }
            for exchange in exchanges.reversed() where !isProtected(exchange) {
                let cost = (try? encoder.encode(exchange).count) ?? Self.maximumExchangeBytes
                guard count < max(0, limit), cost <= Self.maximumExchangeBytes - min(bytes, Self.maximumExchangeBytes) else { continue }
                retained.insert(exchange.call.id)
                count += 1
                bytes += cost
            }
            exchanges.removeAll { !retained.contains($0.call.id) }
        }

        mutating func compact(
            summary: String,
            promptTokens: Int,
            reason: TraceStopReason
        ) {
            let previous = exchanges
            let recent = Set(previous.suffix(Self.retainedExchangesAfterCompaction).map { $0.call.id })
            trimExchanges(retainingCompleted: Self.retainedExchangesAfterCompaction)
            var retained = Set(exchanges.map { $0.call.id })
            let encoder = JSONEncoder()
            var bytes = exchanges.reduce(0) { $0 + ((try? encoder.encode($1).count) ?? Self.maximumExchangeBytes) }
            // Keep earlier errors beside the recent tail when the resident
            // budget permits. Their compact error records also survive outside
            // this optional full-argument projection.
            for exchange in previous.reversed() where exchange.result?.error != nil
                && !recent.contains(exchange.call.id) && !retained.contains(exchange.call.id) {
                let cost = (try? encoder.encode(exchange).count) ?? Self.maximumExchangeBytes
                guard retained.count < Self.maximumExchanges,
                      cost <= Self.maximumExchangeBytes - min(bytes, Self.maximumExchangeBytes) else { continue }
                retained.insert(exchange.call.id)
                bytes += cost
            }
            exchanges = previous.filter { retained.contains($0.call.id) }
            compactedSummary = AgentToolbox.boundedUTF8(
                summary,
                maximumBytes: ChatContentPolicy.maxUserPromptBytes
            )
            relevantObservations = Array(
                relevantObservations.suffix(Self.maximumObservations)
            )
            currentPromptTokens = max(1, promptTokens)
            lastCompactionReason = reason
            updatedAt = .now
        }
    }

    struct ExecutionTraceEvent: Codable, Hashable, Identifiable, Sendable {
        let id: UUID
        let timestamp: Date
        let phase: AgentPhase
        let step: Int
        let summary: String
        let stopReason: TraceStopReason?

        init(
            id: UUID = UUID(),
            timestamp: Date = .now,
            phase: AgentPhase,
            step: Int,
            summary: String,
            stopReason: TraceStopReason? = nil
        ) {
            self.id = id
            self.timestamp = timestamp
            self.phase = phase
            self.step = step
            self.summary = AgentToolbox.boundedUTF8(summary, maximumBytes: 2 * 1_024)
            self.stopReason = stopReason
        }
    }

    struct SteeringCorrection: Codable, Hashable, Sendable {
        let id: UUID
        let text: String
        let appliedAfterStep: Int
    }

    struct ContextMemoryShortage: Codable, Hashable, Sendable {
        let neededBytes: UInt64
        let availableBytes: UInt64
        var allocationFailureDetail: String? = nil

        var detail: String {
            if let allocationFailureDetail { return allocationFailureDetail }
            let needed = ModelLoadMemory.size(neededBytes)
            let available = ModelLoadMemory.size(availableBytes)
            return String(localized: "At the last memory check, the next step required \(needed) additional memory and the available budget was \(available). This is a historical reading. Resume checks memory again.")
        }
    }

    /// Run-owned cache adaptation is separate from the person's saved chat
    /// settings. It may be restored only for the same model and cache request.
    struct NativeMemoryAdaptation: Codable, Hashable, Sendable {
        let modelIdentifier: String
        let requestedCacheConfiguration: String
        let effectiveKVBits: Int

        init?(modelIdentifier: String, settings: ChatGenerationSettings, effectiveKVBits: Int?) {
            guard let effectiveKVBits, effectiveKVBits == 8,
                  settings.kvCacheMode == .off else { return nil }
            self.modelIdentifier = modelIdentifier
            requestedCacheConfiguration = Self.configuration(settings)
            self.effectiveKVBits = effectiveKVBits
        }

        func restoredBits(modelIdentifier: String, settings: ChatGenerationSettings) -> Int? {
            guard self.modelIdentifier == modelIdentifier, effectiveKVBits == 8,
                  settings.kvCacheMode == .off,
                  requestedCacheConfiguration == Self.configuration(settings) else { return nil }
            return effectiveKVBits
        }

        private static func configuration(_ settings: ChatGenerationSettings) -> String {
            "\(settings.kvCacheMode.rawValue)/\(settings.kvGroupSize)/\(settings.quantizedKVStart)/\(settings.maxKVSize)"
        }
    }

    struct AgentState: Codable, Hashable, Sendable {
        let id: UUID
        let task: String
        var phase: AgentPhase
        var currentStep: Int
        var maximumSteps: Int
        var recoveryCount: Int
        var maximumRecoveries: Int
        var tasks: [TaskItem]
        var planningEnabledStorage: Bool?
        var lastAccessModeNoticeStorage: String?
        var planCreatedStorage: Bool?
        var planCurrentStepNudgePendingStorage: Bool?
        var planCurrentStepNudgeDeliveredStorage: Bool?
        var planActionsSinceUpdateStorage: Int?
        var planActiveSecondsSinceReminderStorage: TimeInterval?
        var planActiveSecondsSinceUpdateStorage: TimeInterval?
        var planReceiptProgressStorage: Bool?
        var planProgressReminderDeliveredStorage: Bool?
        var planActionsWithoutPlanStorage: Int?
        var missingPlanReminderDeliveredStorage: Bool?
        var missingPlanReminderActionStorage: Int?
        var planFreshnessReminderDeliveredStorage: Bool?
        var planFreshnessReminderActionStorage: Int?
        var planFinalReminderDeliveredStorage: Bool?
        /// The next pass plans: the plan was replaced, or a failing-check loop
        /// notice asked the model to diagnose. Taken once.
        var planReplacedReasoningPendingStorage: Bool?
        /// Passes this run has marked as planning or acting; while no plan
        /// exists only the first few plan.
        var reasoningPassCountStorage: Int?
        /// Long files a terminal command removed and refused writes per path.
        var writeLedgerStorage: AgentWriteLedger.Snapshot?
        /// Loop notices of each delegated child already copied into this run's trace.
        var subagentCheckNoticesStorage: [UUID: Int]?
        var repeatedToolCallStorage: RepeatedToolCallTracker?
        /// Failing build and test runs in a row, and whether each streak has had its notice.
        var checkFailureStreaksStorage: AgentCheckFailureStreaks?
        var failedTestRunRecord: FailedTestRunRecord?
        var emptyTestCompletionStorage: EmptyTestCompletionState?
        var repetitiveGenerationPassesStorage: Int?
        var repetitiveGenerationPassIDStorage: UUID?
        var successfulGenerationProgressStorage: UInt64?
        /// Typed successes retained by tool name after bounded history is trimmed.
        var successfulToolNamesStorage: Set<String>?
        var hasSuccessfulToolWorkStorage: Bool?
        var generationRecoveryTextStorage: String?
        var generationRecoveryPendingStorage: Bool?
        var subagentGenerationProgressStorage: [UUID: UInt64]?
        var stopsOnRepeatedToolCallsStorage: Bool?
        /// The harness's loop detectors watch this run (AgentHarnessRunMonitor):
        /// the older repeated-call reminder and check-loop notice stay silent.
        var harnessOwnsLoopsStorage: Bool?
        var toolHistory: [ToolResult]
        /// Child transcripts remain in their own records; only action counts
        /// are carried by the parent so Resume cannot count a child twice.
        var subagentStepsStorage: [UUID: Int]?
        var errors: [AgentErrorRecord]
        var progressSummary: String
        var finalAnswer: String?
        var stopReason: StopReason?
        var updatedAt: Date
        /// Ordered publication prevents delayed diagnostics from replacing newer tool receipts.
        var publicationRevisionStorage: UInt64?
        /// Optional storage keeps runtime snapshots from earlier builds
        /// decodable while preserving active-file/task context across semantic
        /// transcript compaction and application restarts.
        var activeFilesStorage: [String]?
        var contextCompactionCountStorage: Int?
        /// Preserve the typed pause reason without parsing localized errors.
        var contextMemoryShortageStorage: ContextMemoryShortage?
        /// Optional for decoding snapshots created before automatic KV recovery.
        var nativeMemoryAdaptationStorage: NativeMemoryAdaptation?
        /// Exact tokenizer count after the last context compaction or measured
        /// no-op attempt. Run-local hysteresis survives Resume; nil is legacy.
        var lastCompactedPromptTokensStorage: Int?
        var replanningCountStorage: Int?
        var executionTraceStorage: [ExecutionTraceEvent]?
        var tokenUsageStorage: Int?
        var tokenBudgetStorage: Int?
        var permissionProfileStorage: Set<ToolPermission>?
        var contextStateStorage: AgentContextState?
        var completionRequirementsStorage: Set<CompletionRequirement>?
        var verifiedCompletionRequirementsStorage: Set<CompletionRequirement>?
        /// Proof that a tool call actually wrote bytes. Optional so snapshots
        /// written before receipts existed still decode.
        var mutationReceiptsStorage: [MutationReceipt]?
        var workspaceRevisionStorage: WorkspaceRevision?
        var verificationReceiptsStorage: [VerificationReceipt]?
        /// Nil legacy state has no required-read proof. Never infer it from
        /// completion flags, project snapshots, or another run's transcript.
        var requiredReadReceiptsStorage: [RequiredReadReceipt]?
        /// Nil legacy state has no Git inspection proof. Do not manufacture
        /// receipts from a cancelled exchange, old history or completion flags.
        var requiredGitDiffReceiptsStorage: [RequiredGitDiffReceipt]?
        /// App-owned current-file checks, separate from model-requested reads.
        var fileContentReceiptsStorage: [AgentFileContentReceipt]?
        /// Literal output files named by a positive creation directive. These
        /// are obligations, never a mutation allowlist or additional authority.
        /// Nil legacy storage is not re-inferred from a later resume prompt.
        var requiredArtifactPathsStorage: [String]?
        var requiredArtifactPathsOverflowStorage: Bool?
        var requiredArtifactBaselinesStorage: [AgentRequiredArtifactBaseline]?
        var requiredArtifactReceiptsStorage: [AgentRequiredArtifactReceipt]?
        /// Nil preserves legacy model-driven cancellation recovery.
        var pendingGitReadApprovalStorage: PendingGitReadApproval?
        /// An explicit native pre-effect refusal remains unresolved through
        /// compaction and relaunch until a fresh approved inspection succeeds.
        var computerRecoveryStorage: ComputerRecoveryReason?
        /// A bounded native mutation whose effect is uncertain is retained
        /// outside compactable history. It requires manual review and is never
        /// cleared by a model response or a later inspection.
        var computerUnknownOutcomeStorage: DurableToolExchange?
        /// A real observation from the current native backend instance. Every
        /// Computer attempt invalidates it; only successful observation renews
        /// it. Controller clears it when it begins/reconstructs a native lease.
        var computerObservationReceiptStorage: DurableToolExchange?
        /// One run-local date/time instruction; ordinary Computer Resume never
        /// reinterprets tomorrow using a later day or time zone.
        var computerExecutionClockStorage: String?

        func computerOperation(for name: String) -> ComputerOperation? {
            if let definition = toolCapabilityManifestStorage?.registeredDefinitions
                .first(where: { $0.name == name }) {
                return definition.effectiveComputerOperation
            }
            if name == "computer_inspect" { return .observation }
            if ["computer_perform_action", "computer_set_text"].contains(name) { return .mutation }
            return nil
        }
        var completionCorrectionStateStorage: CompletionCorrectionState?
        var completionFinalizationStateStorage: CompletionFinalizationState?
        /// Reminders sent after a text-only answer that promised an action
        /// the run never took. Nil before the first reminder and in old snapshots.
        var actionPromiseReminderCountStorage: Int?
        /// Run progress when the latest reminder was spent. Successful tool
        /// progress after it gives the reminders back. Nil before the first
        /// reminder and in old snapshots.
        var actionPromiseReminderProgressStorage: UInt64?
        /// Required work the app could not confirm when the model gave its
        /// final answer. Shown in the finish line instead of "Finished";
        /// never sent back to the model. Nil when everything was confirmed.
        var unconfirmedAtFinishStorage: [String]?
        /// Retains successful non-read-only MCP evidence beyond bounded tool history.
        /// Nil in older runs and until the first qualifying result.
        var hasSuccessfulMCPActionStorage: Bool?
        /// The run's MCP tools that declare themselves read-only, recorded
        /// with the first tool result. Nil before it and in older runs.
        var readOnlyMCPToolNamesStorage: Set<String>?
        /// Finish time of the latest failed build/test command per action.
        var failedVerificationAtStorage: [String: Date]?
        /// Set before each completion review: the workspace holds a program
        /// with a window. Nil in old snapshots and runs without launch_app.
        var guiApplicationWorkspaceStorage: Bool?
        var guiApplicationAssessmentStorage: ProjectDetectionOutcome?
        /// Set before each completion review: the workspace holds a Swift package
        /// or Xcode project run_project_command can build. Nil in old snapshots
        /// and runs without project commands.
        var verifiableProjectWorkspaceStorage: Bool?
        var verifiableProjectAssessmentStorage: ProjectDetectionOutcome?
        /// A terminal command changed project files outside the file tools.
        /// Nil in old snapshots and runs without the terminal.
        var terminalChangedWorkspaceStorage: Bool?
        /// launch_app window observations, each bound to a workspace revision.
        var appWindowCorrectionRoundsStorage: Int?
        var appWindowObservationReceiptsStorage: [AppWindowObservationReceipt]?
        /// The window sizes of the last launch_app looks; Resume keeps the streak.
        var appWindowSizeLooksStorage: AppWindowSizeLooks?
        /// The repository snapshot this run showed the model; follow-ups reuse it.
        var agentFolderContextStorage: AgentFolderContextSnapshot?
        /// Frozen at the start of a new Agent run. Nil means a pre-Build-93
        /// snapshot that never captured workspace instruction files.
        var workspaceInstructionSnapshotStorage: WorkspaceInstructionSnapshot?
        /// Frozen at the start of a new Agent run. Nil means a pre-Build-96
        /// snapshot that never captured project skill metadata and bodies.
        var workspaceSkillSnapshotStorage: WorkspaceSkillSnapshot?
        var mcpRunSystemSnapshotStorage: MCPRunSystemSnapshot?
        /// Bound skills (`MCPRunSystemSnapshot.skillBindings`) this run read
        /// with read_skill. Nil before the first and in older snapshots.
        var mcpBoundSkillsReadStorage: Set<String>?
        /// Servers whose first call was held once for their skill.
        var mcpSkillHeldServersStorage: Set<String>?
        var deliveredLanguageGuidePathsStorage: [String]?
        /// Bounded original system bytes for explicit cross-model continuation.
        /// Legacy or attachment-bearing runs without this evidence fail closed.
        var handoffContextStorage: AgentHandoffContext?
        var modelHandoffsStorage: [AgentModelHandoffReceipt]?
        /// Evaluation totals survive bounded-history eviction and handoff.
        var evaluationToolResultCountStorage: Int?
        var evaluationFailedToolResultCountStorage: Int?
        /// Canonical workspace authority boundary captured before a new
        /// project Council starts. Resume must match it exactly; changing the
        /// current Folder never transfers an interrupted run's authority.
        /// Nil keeps pre-hardening snapshots decodable.
        var workspaceRootPathStorage: String?
        /// Descriptor identity paired with `workspaceRootPathStorage`. New
        /// project Council resumes fail closed when this is absent/mismatched.
        var workspaceRootBindingStorage: WorkspaceRootBinding?
        /// The exact three local personas selected when this run started.
        /// Optional keeps snapshots from builds before Council decodable.
        var councilConfigurationStorage: CouncilConfiguration?
        var councilFlowStorage: CouncilFlowState?
        /// The complete bounded context supplied identically to Expert,
        /// Critic, and Chair. It is frozen before Expert starts so Pause,
        /// relaunch, and Resume cannot silently substitute a different Folder,
        /// system prompt, memory snapshot, or prior conversation.
        /// Optional keeps pre-hardening runtime snapshots decodable.
        var councilRoleContextSnapshotStorage: String?
        /// Nil is legacy. New Council runs persist `pending` before any async
        /// snapshot work, then `frozen` only with the exact durable bytes or
        /// `failed` when those bytes could not be captured.
        var councilRoleContextPreparationStorage:
            CouncilRoleContextPreparation?
        /// A typed-success Council exchange kept outside bounded tool history.
        /// The receipt preserves both exactly-once orchestration and the Chair
        /// handoff after ordinary exchanges are compacted away. Optional keeps
        /// snapshots written before deterministic Council execution decodable.
        var councilReviewReceiptStorage: DurableToolExchange?
        /// Frozen from the explicit current user prompt. Optional fields keep
        /// Build 143 and earlier snapshots decodable.
        var taskContractStorage: AgentTaskContract?
        /// Nil is the legacy/non-Goal state. A frozen Goal contract requires
        /// this accounting before any model pass or provider may begin.
        var goalProgressStorage: AgentGoalProgress?
        /// Hash-only facts survive transcript compaction. At most one novel
        /// read per reserved action is possible under the 256-step Goal cap.
        var goalObservedReadFactsStorage: [String]?
        /// Explicit owner replies retained outside compactable model history.
        var steeringCorrectionsStorage: [SteeringCorrection]?
        var goalClarificationsStorage: [String]?
        /// Number of dispatch permissions durably reserved before provider
        /// execution. This is separate from completed-result currentStep.
        var dispatchedActionCountStorage: Int?
        /// Sticky fail-closed evidence that a contract-bound process changed
        /// (or could not prove it preserved) the command-visible workspace.
        var contractWorkspaceEffectViolationStorage: ProjectWorkspaceEffect?
        /// Full runtime and model-visible capability surface frozen before the
        /// first structured generation. Optional storage keeps Build 164 and
        /// earlier snapshots decodable for a one-time fail-closed migration.
        var toolCapabilityManifestPreparationStorage:
            ToolCapabilityManifestPreparation?
        var toolCapabilityManifestStorage: ToolCapabilityManifest?
        var toolCapabilityManifestSHA256Storage: String?
        /// Independent of trimmed exchanges. Nil means legacy fixed tools,
        /// never implicit compact initialization during Resume.
        /// Group selection of builds before 252; decoded, never used.
        var toolExposureStateStorage: JSONValue?
        /// Explicitly attached inputs belong to this durable run, independently
        /// of compacted tool history. Nil preserves older text-only snapshots.
        var attachmentSnapshotStorage: AgentAttachmentSnapshot?

        var activeFiles: [String] {
            get { activeFilesStorage ?? [] }
            set { activeFilesStorage = Array(newValue.suffix(AgentContextEngine.maximumActiveFiles)) }
        }

        var contextCompactionCount: Int {
            get { max(0, contextCompactionCountStorage ?? 0) }
            set { contextCompactionCountStorage = max(0, newValue) }
        }

        var replanningCount: Int {
            get { max(0, replanningCountStorage ?? 0) }
            set { replanningCountStorage = max(0, newValue) }
        }

        var executionTrace: [ExecutionTraceEvent] {
            get { executionTraceStorage ?? [] }
            set { executionTraceStorage = Self.retainedTrace(newValue) }
        }

        static let traceTailEvents = 256
        static let traceStepSummaries = 1_536

        /// Per-step cost lines: decode, reasoning and its limit, wall-clock
        /// split (tools, prefill, memory wait), cache reuse and cold prefills,
        /// and the two interventions a long run is later judged by: a refused
        /// whole-file write and a failing-check loop notice.
        static let stepSummaryPrefixes = ["pass: ", "reasoning: ", "Pass wall ", "prompt cost: ",
                                          "qwen-kv ", "Cold prefill", "write refused: ", "check loop notice: ",
                                          "command rewrite: ",
                                          // A long run keeps its compactions and what each cost.
                                          "Working context ", "Reactive context recovery", "Compaction pass: "]

        static func retainedTrace(_ events: [ExecutionTraceEvent]) -> [ExecutionTraceEvent] {
            guard events.count > traceTailEvents else { return events }
            let older = events.dropLast(traceTailEvents).filter { event in
                stepSummaryPrefixes.contains { event.summary.hasPrefix($0) }
            }
            return Array(older.suffix(traceStepSummaries)) + events.suffix(traceTailEvents)
        }

        var tokenUsage: Int {
            get { max(0, tokenUsageStorage ?? 0) }
            set { tokenUsageStorage = max(0, newValue) }
        }

        var tokenBudget: Int? {
            get { tokenBudgetStorage.flatMap { $0 > 0 ? $0 : nil } }
            set { tokenBudgetStorage = newValue.map { max(1, $0) } }
        }

        var permissionProfile: Set<ToolPermission> {
            get { permissionProfileStorage ?? Set(ToolPermission.allCases) }
            set { permissionProfileStorage = newValue }
        }

        var contextState: AgentContextState {
            get { contextStateStorage ?? AgentContextState(originalTask: task) }
            set { contextStateStorage = newValue }
        }

        var completionRequirements: Set<CompletionRequirement> {
            get {
                var strict = completionRequirementsStorage
                    ?? AgentCompletionGate.requirements(for: task)
                if strict.contains(.legacyBuildOrTest) {
                    strict.remove(.legacyBuildOrTest)
                    strict.formUnion(AgentCompletionGate.requirements(for: task))
                }
                if taskContract?.exactAllowedMutationPaths != nil {
                    strict.insert(.workspaceMutation)
                }
                if taskContract?.requiredSwiftFocusedTest != nil {
                    strict.insert(.test)
                }
                if let command = taskContract?.requiredProjectCommand {
                    strict.insert(command.action == .test ? .test : .build)
                }
                strict.remove(.requiredFileRead)
                if taskContract?.requiredReadPaths?.isEmpty == false {
                    strict.insert(.requiredFileRead)
                }
                strict.remove(.requiredGitDiff)
                if taskContract?.requiredGitDiffScopes?.isEmpty == false {
                    strict.insert(.requiredGitDiff)
                }
                strict.remove(.expectedFileContent)
                if taskContract?.requiredFileContents?.isEmpty == false {
                    strict.insert(.expectedFileContent)
                }
                return strict
            }
            set {
                completionRequirementsStorage = newValue.subtracting([
                    .legacyBuildOrTest,
                ])
            }
        }

        var completionCorrectionState: CompletionCorrectionState? {
            get { completionCorrectionStateStorage }
            set { completionCorrectionStateStorage = newValue }
        }

        var mutationReceipts: [MutationReceipt] {
            get { mutationReceiptsStorage ?? [] }
            set { mutationReceiptsStorage = newValue }
        }

        /// Monotonic progress generation for dispatch de-duplication. One tool
        /// call can commit more than one file receipt, so count distinct calls,
        /// not rows. Byte-identical writes deliberately do not advance it.
        var committedContentMutationEpoch: UInt64 {
            let changedCallIDs = Set(
                mutationReceipts.lazy
                    .filter(\.changedContents)
                    .map(\.callID)
            )
            return UInt64(changedCallIDs.count)
        }

        var workspaceRevision: WorkspaceRevision {
            get { workspaceRevisionStorage ?? .zero }
            set { workspaceRevisionStorage = newValue }
        }

        var verificationReceipts: [VerificationReceipt] {
            get { verificationReceiptsStorage ?? [] }
            set { verificationReceiptsStorage = newValue }
        }

        var fileContentReceipts: [AgentFileContentReceipt] {
            get { fileContentReceiptsStorage ?? [] }
            set { fileContentReceiptsStorage = Array(newValue.prefix(AgentTaskContract.maximumRequiredFileContents)) }
        }

        var requiredArtifactPaths: [String] { requiredArtifactPathsStorage ?? [] }

        var requiredArtifactReceipts: [AgentRequiredArtifactReceipt] {
            get { requiredArtifactReceiptsStorage ?? [] }
            set { requiredArtifactReceiptsStorage = Array(newValue.prefix(AgentRequiredArtifactVerifier.maximumPaths)) }
        }

        var verifiedRequiredArtifactPaths: Set<String> {
            Set(requiredArtifactReceipts.filter { $0.isValid(in: self) }.map(\.path))
        }

        /// Content-changing operations advance the revision so earlier
        /// build/test receipts stop describing the tree.
        mutating func advanceWorkspaceRevision(
            with receipts: [MutationReceipt] = []
        ) {
            workspaceRevision = workspaceRevision.advancing(with: receipts)
        }

        /// Binds a complete post-command workspace observation to one
        /// provisional verification receipt, or validates every previously
        /// bound receipt immediately before completion. Partial/unreadable
        /// observations never preserve evidence.
        mutating func noteWorkspaceObservation(
            _ observation: WorkspaceVerificationObservation,
            binding callID: UUID?
        ) {
            if let callID {
                guard let index = verificationReceipts.lastIndex(where: {
                    $0.callID == callID
                }) else { return }
                verificationReceipts[index].workspaceObservation = observation
                return
            }
            guard observation.isComplete else {
                verificationReceipts.removeAll()
                return
            }
            verificationReceipts.removeAll {
                $0.workspaceObservation != observation
            }
        }

        /// True when this call is proven to have changed the workspace.
        ///
        /// A write that committed byte-identical content did run, but it
        /// changed nothing, so it is not progress and does not invalidate a
        /// build or a test either.
        func committedMutation(for callID: UUID) -> Bool {
            mutationReceipts.contains {
                $0.callID == callID && $0.changedContents
            }
        }

        var verifiedCompletionRequirements: Set<CompletionRequirement> {
            get {
                (verifiedCompletionRequirementsStorage ?? []).subtracting([
                    .legacyBuildOrTest,
                ])
            }
            set {
                verifiedCompletionRequirementsStorage = newValue.subtracting([
                    .legacyBuildOrTest,
                ])
            }
        }

        var completionFinalizationState: CompletionFinalizationState? {
            get { completionFinalizationStateStorage }
            set { completionFinalizationStateStorage = newValue }
        }

        var workspaceInstructionSnapshot: WorkspaceInstructionSnapshot {
            get { workspaceInstructionSnapshotStorage ?? .empty }
            set { workspaceInstructionSnapshotStorage = newValue }
        }

        var workspaceSkillSnapshot: WorkspaceSkillSnapshot {
            get { workspaceSkillSnapshotStorage ?? .empty }
            set { workspaceSkillSnapshotStorage = newValue }
        }

        var councilConfiguration: CouncilConfiguration? {
            get { councilConfigurationStorage }
            set { councilConfigurationStorage = newValue }
        }

        /// A Council is complete only when the durable call and typed result
        /// agree on identity/name and the result succeeded. A pending call or
        /// a model-authored failure can never satisfy automatic orchestration.
        var councilReviewReceipt: DurableToolExchange? {
            if let stored = councilReviewReceiptStorage,
               Self.isValidCouncilReviewReceipt(stored) {
                return stored
            }
            return contextState.exchanges.first(where: {
                Self.isValidCouncilReviewReceipt($0)
            })
        }

        /// Canonical recovery must retain the successful Council result even
        /// after AgentContextState has trimmed its normal exchange window.
        /// Once a receipt exists, failed/pending attempts are diagnostics, not
        /// parent-model context. Remove those superseded attempts, replace a
        /// same-ID pending row, or prepend the older receipt exactly once;
        /// both MLX and GGUF transcript builders consume this view.
        var canonicalToolExchanges: [DurableToolExchange] {
            var exchanges = contextState.exchanges
            guard let receipt = councilReviewReceipt else { return exchanges }
            exchanges.removeAll {
                $0.call.name == CouncilToolProvider.toolName
                    && $0.call.id != receipt.call.id
            }
            if let index = exchanges.firstIndex(where: {
                $0.call.id == receipt.call.id
            }) {
                exchanges[index] = receipt
            } else {
                exchanges.insert(receipt, at: 0)
            }
            return exchanges
        }

        mutating func migrateCouncilReviewReceiptIfNeeded() {
            guard councilReviewReceiptStorage == nil,
                  let legacy = contextState.exchanges.first(where: {
                      Self.isValidCouncilReviewReceipt($0)
                  })
            else { return }
            councilReviewReceiptStorage = legacy
        }

        /// Keeps the first valid Council success sticky, while allowing a
        /// malformed, pending, or failed decoded value to heal on the next
        /// successful review. Invalid storage must not prevent the valid
        /// exchange from surviving ordinary context trimming.
        mutating func retainCouncilReviewReceiptIfNeeded(
            _ exchange: DurableToolExchange
        ) {
            guard Self.isValidCouncilReviewReceipt(exchange) else { return }
            if let stored = councilReviewReceiptStorage,
               Self.isValidCouncilReviewReceipt(stored) {
                return
            }
            councilReviewReceiptStorage = exchange
        }

        private static func isValidCouncilReviewReceipt(
            _ exchange: DurableToolExchange
        ) -> Bool {
            guard exchange.call.name == CouncilToolProvider.toolName,
                  let result = exchange.result
            else { return false }
            return result.callID == exchange.call.id
                && result.toolName == CouncilToolProvider.toolName
                && result.succeeded
        }

        var taskContract: AgentTaskContract? {
            get { taskContractStorage }
            set { taskContractStorage = newValue }
        }

        var goalProgress: AgentGoalProgress? {
            get { goalProgressStorage }
            set { goalProgressStorage = newValue }
        }

        static let maximumGoalObservedReadFacts = 256

        static func isGoalReadFactDigest(_ value: String) -> Bool {
            value.utf8.count == 64 && value.utf8.allSatisfy {
                (48...57).contains($0) || (97...102).contains($0)
            }
        }

        var goalObservedReadFacts: [String] {
            get {
                Array(Set((goalObservedReadFactsStorage ?? []).filter(Self.isGoalReadFactDigest))
                    .sorted().prefix(Self.maximumGoalObservedReadFacts))
            }
            set {
                goalObservedReadFactsStorage = Array(Set(newValue.filter(Self.isGoalReadFactDigest))
                    .sorted().prefix(Self.maximumGoalObservedReadFacts))
            }
        }

        var steeringPromptSuffix: String {
            guard let corrections = steeringCorrectionsStorage, !corrections.isEmpty else { return "" }
            return "\nMessages the user sent during this task (already delivered):\n" + corrections.map(\.text).joined(separator: "\n\n")
        }

        var goalClarifications: [String] { goalClarificationsStorage ?? [] }

        private static func validateGoalClarifications(_ values: [String]) throws {
            guard values.count <= 8 else { throw GoalStateError.clarificationLimitReached }
            guard values.allSatisfy({ !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                && !$0.contains("\0") && $0.utf8.count <= 4_096 }),
                  Set(values.map { Data($0.utf8) }).count == values.count
            else { throw GoalStateError.invalidClarification }
            guard values.reduce(0, { $0 + $1.utf8.count }) <= 16 * 1_024 else {
                throw GoalStateError.clarificationLimitReached
            }
        }

        mutating func addGoalClarification(_ text: String) throws {
            try validateGoalBinding()
            guard goalProgress?.outcome?.kind == .blocked else {
                throw GoalStateError.clarificationUnavailable
            }
            guard InterruptedToolCallPolicy.firstUnknownSideEffect(in: self) == nil else {
                throw GoalStateError.unknownMutationOutcome
            }
            guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { return }
            guard !goalClarifications.contains(where: { $0.utf8.elementsEqual(text.utf8) }) else { return }
            let proposed = goalClarifications + [text]
            try Self.validateGoalClarifications(proposed)
            goalClarificationsStorage = proposed
            updatedAt = .now
        }

        func validateGoalBinding() throws {
            try Self.validateGoalClarifications(goalClarifications)
            guard goalClarifications.isEmpty || (taskContract?.goalPolicy != nil && goalProgress != nil) else {
                throw GoalStateError.unexpectedProgress
            }
            switch (taskContract?.goalPolicy, goalProgress) {
            case (nil, nil): return
            case (.some, nil): throw GoalStateError.missingProgress
            case (nil, .some): throw GoalStateError.unexpectedProgress
            case (let policy?, let progress?):
                guard policy == progress.policy else { throw GoalStateError.policyMismatch }
            }
        }

        /// Only initial execution admission may create a clock. Queue waiting
        /// is excluded; retry and Resume must reuse the already frozen clock.
        mutating func admitGoal(at now: Date) throws {
            guard let policy = taskContract?.goalPolicy else {
                try validateGoalBinding()
                return
            }
            if goalProgress == nil {
                guard currentStep == 0, dispatchedActionCount == 0,
                      toolHistory.isEmpty, contextState.exchanges.isEmpty,
                      mutationReceipts.isEmpty, verificationReceipts.isEmpty,
                      goalClarifications.isEmpty
                else { throw GoalStateError.alreadyStarted }
                goalProgress = try AgentGoalProgress(policy: policy, startedAt: now)
            }
            try validateGoalBinding()
            _ = goalProgress?.checkTime(at: now)
            if let progress = goalProgress { updatedAt = progress.lastObservedAt }
        }

        /// A blocked task needs explicit foreground Resume. Neither that
        /// action nor an ordinary pause/restart may replenish any budget.
        @discardableResult
        mutating func prepareGoalForResume(
            at now: Date,
            explicitBlockedResume: Bool
        ) throws -> Bool {
            try validateGoalBinding()
            guard var progress = goalProgress else { return true }
            guard InterruptedToolCallPolicy.firstUnknownSideEffect(in: self) == nil else {
                throw GoalStateError.unknownMutationOutcome
            }
            let admitted: Bool
            if progress.outcome?.kind == .blocked, explicitBlockedResume {
                admitted = progress.clearBlockedForResume(at: now)
            } else {
                admitted = progress.checkTime(at: now)
            }
            goalProgress = progress
            updatedAt = progress.lastObservedAt
            return admitted
        }

        mutating func applyReviewedTaskContract(_ contract: AgentTaskContract) {
            // The visible command selection replaces the text parser's command
            // guess. Keep non-command completion evidence and permission gates.
            completionRequirements = completionRequirements.subtracting([.build, .test])
            taskContract = contract
        }

        var verifiedRequiredReadPaths: Set<String> {
            let receipts = requiredReadReceiptsStorage ?? []
            guard receipts.count <= AgentTaskContract.maximumRequiredReadPaths else {
                return []
            }
            return Set(receipts.compactMap {
                $0.isValid(in: self) ? $0.relativePath : nil
            })
        }

        mutating func retainRequiredReadReceipt(_ receipt: RequiredReadReceipt) {
            guard receipt.isValid(in: self), let path = receipt.relativePath else {
                return
            }
            var retained = Array((requiredReadReceiptsStorage ?? [])
                .prefix(AgentTaskContract.maximumRequiredReadPaths))
                .filter { $0.isValid(in: self) }
            guard !retained.contains(where: { $0.relativePath == path }) else {
                return
            }
            retained.append(receipt)
            requiredReadReceiptsStorage = Array(retained.prefix(
                AgentTaskContract.maximumRequiredReadPaths
            ))
        }

        var verifiedRequiredGitDiffScopes: Set<AgentTaskContract.GitDiffScope> {
            let receipts = requiredGitDiffReceiptsStorage ?? []
            guard receipts.count <= AgentTaskContract.maximumRequiredGitDiffScopes,
                  Set(receipts.map(\.exchange.call.id)).count == receipts.count
            else { return [] }
            return Set(receipts.compactMap {
                $0.isValid(in: self) ? $0.scope : nil
            })
        }

        mutating func retainRequiredGitDiffReceipt(_ receipt: RequiredGitDiffReceipt) {
            guard receipt.isValid(in: self), let scope = receipt.scope else { return }
            var retained = Array((requiredGitDiffReceiptsStorage ?? [])
                .prefix(AgentTaskContract.maximumRequiredGitDiffScopes))
                .filter { $0.isValid(in: self) }
            guard !retained.contains(where: {
                $0.scope == scope || $0.exchange.call.id == receipt.exchange.call.id
            }) else { return }
            retained.append(receipt)
            requiredGitDiffReceiptsStorage = Array(retained.prefix(
                AgentTaskContract.maximumRequiredGitDiffScopes
            ))
        }

        var dispatchedActionCount: Int {
            get { max(currentStep, dispatchedActionCountStorage ?? currentStep) }
            set { dispatchedActionCountStorage = max(currentStep, newValue) }
        }

        var contractWorkspaceEffectViolation: ProjectWorkspaceEffect? {
            get { contractWorkspaceEffectViolationStorage }
            set { contractWorkspaceEffectViolationStorage = newValue }
        }

        init(
            id: UUID = UUID(),
            task: String,
            maximumSteps: Int = RunToolCallBudget.defaultLimit,
            maximumRecoveries: Int = 3
        ) {
            self.id = id
            self.task = task
            self.phase = .planning
            self.currentStep = 0
            self.maximumSteps = RunToolCallBudget.configuredLimit(maximumSteps)
            self.recoveryCount = 0
            self.maximumRecoveries = min(max(maximumRecoveries, 0), 16)
            self.tasks = []
            self.toolHistory = []
            self.errors = []
            self.progressSummary = ""
            self.updatedAt = .now
            self.activeFilesStorage = []
            self.contextCompactionCountStorage = 0
            self.replanningCountStorage = 0
            self.executionTraceStorage = []
            self.tokenUsageStorage = 0
            self.tokenBudgetStorage = nil
            self.permissionProfileStorage = Set(ToolPermission.allCases)
            self.contextStateStorage = AgentContextState(originalTask: task)
            self.completionRequirementsStorage = AgentCompletionGate.requirements(
                for: task
            )
            self.verifiedCompletionRequirementsStorage = []
            let artifacts = AgentCompletionGate.requiredArtifacts(for: task)
            self.requiredArtifactPathsStorage = artifacts.paths
            self.requiredArtifactPathsOverflowStorage = artifacts.overflow
            self.requiredArtifactBaselinesStorage = nil
            self.requiredArtifactReceiptsStorage = []
            // Non-nil marks this run as one that carries its own proof, which
            // is what closes the migration path above.
            self.mutationReceiptsStorage = []
            self.workspaceRevisionStorage = .zero
            self.verificationReceiptsStorage = []
            self.requiredReadReceiptsStorage = []
            self.requiredGitDiffReceiptsStorage = []
            self.pendingGitReadApprovalStorage = nil
            self.computerRecoveryStorage = nil
            self.computerUnknownOutcomeStorage = nil
            self.completionCorrectionStateStorage = nil
            self.completionFinalizationStateStorage = nil
            self.workspaceInstructionSnapshotStorage = nil
            self.workspaceSkillSnapshotStorage = nil
            self.workspaceRootPathStorage = nil
            self.workspaceRootBindingStorage = nil
            self.councilConfigurationStorage = nil
            self.councilFlowStorage = nil
            self.councilRoleContextSnapshotStorage = nil
            self.councilRoleContextPreparationStorage = nil
            self.councilReviewReceiptStorage = nil
            self.taskContractStorage = nil
            self.goalProgressStorage = nil
            self.goalObservedReadFactsStorage = nil
            self.goalClarificationsStorage = nil
            self.dispatchedActionCountStorage = 0
            self.contractWorkspaceEffectViolationStorage = nil
            self.toolCapabilityManifestPreparationStorage = nil
            self.toolCapabilityManifestStorage = nil
            self.toolCapabilityManifestSHA256Storage = nil
            self.toolExposureStateStorage = nil
        }

        mutating func trimRecoveryEvidence() {
            if errors.count > 64 || errors.contains(where: { $0.message.utf8.count > 2 * 1_024 }) {
                errors = errors.suffix(64).map {
                    .init(step: $0.step, message: AgentToolbox.boundedUTF8($0.message, maximumBytes: 2 * 1_024), occurredAt: $0.occurredAt)
                }
            }
            struct VerificationEvidence: Hashable {
                let requirement: CompletionRequirement
                let revision: WorkspaceRevision
                let toolName: String
                let action: String?
                let succeeded: Bool
                let observation: WorkspaceVerificationObservation?
                let command: ProjectCommandReceipt?
            }
            var seen: Set<VerificationEvidence> = []
            verificationReceipts = Array(verificationReceipts.reversed().filter { receipt in
                guard receipt.revision == workspaceRevision else { return false }
                let key = VerificationEvidence(requirement: receipt.requirement, revision: receipt.revision,
                    toolName: receipt.toolName, action: receipt.action, succeeded: receipt.succeeded,
                    observation: receipt.workspaceObservation, command: receipt.projectCommandReceipt)
                return seen.insert(key).inserted
            }.reversed())
        }

        mutating func noteDiagnostic(_ summary: String) {
            updatedAt = .now
            executionTrace.append(.init(
                timestamp: updatedAt,
                phase: phase,
                step: currentStep,
                summary: summary,
                stopReason: nil
            ))
        }

        mutating func transition(
            to phase: AgentPhase,
            summary: String? = nil,
            stopReason: TraceStopReason? = nil
        ) {
            self.phase = phase
            if let summary { progressSummary = summary }
            updatedAt = .now
            executionTrace.append(.init(
                timestamp: updatedAt,
                phase: phase,
                step: currentStep,
                summary: summary ?? progressSummary,
                stopReason: stopReason
            ))
        }
    }

    /// Serializes state mutations made by model/tool callbacks. Tool output in
    /// the durable snapshot is intentionally smaller than the UI/tool result;
    /// the complete bounded result remains in the message timeline.
    actor StateStore {
        static let maximumSnapshotToolResultBytes = 8 * 1_024
        static let maximumSnapshotToolResults = 64
        /// A terminal result's copy: the bounded result whole, with its header
        /// and the error line before it (harness spec 6.6).
        static var terminalSnapshotBytes: Int {
            max(maximumSnapshotToolResultBytes, AgentHarnessConfiguration.processWide.value.outputFilters.storedResultBytes)
        }

        private var state: AgentState {
            didSet {
                state.publicationRevisionStorage = (oldValue.publicationRevisionStorage ?? 0) + 1
                state.trimRecoveryEvidence()
            }
        }

        private let planningClock: AgentPlanning.ActiveClock?
        private func accruePlanningTime() {
            guard let delta = planningClock?.takeElapsed(), delta.isFinite else { return }
            state.planActiveSecondsSinceReminderStorage = max(0, state.planActiveSecondsSinceReminderStorage ?? 0) + delta
            state.planActiveSecondsSinceUpdateStorage = max(0, state.planActiveSecondsSinceUpdateStorage ?? 0) + delta
        }

        init(state: AgentState, planningClock: AgentPlanning.ActiveClock? = nil) {
            self.planningClock = planningClock
            var normalized = state
            normalized.migrateCouncilReviewReceiptIfNeeded()
            normalized.contextState.trimExchanges()
            normalized.trimRecoveryEvidence()
            if state.completionRequirementsStorage != nil || !AgentCompletionGate.suppressesWorkspaceInference(state) {
                normalized.completionRequirements = state.completionRequirements
            }
            normalized.verifiedCompletionRequirements =
                state.verifiedCompletionRequirements
            // Disk observations are refreshed by the owner before finishing.
            // A loaded receipt is never evidence that a resumed file still exists.
            normalized.requiredArtifactReceipts = []
            normalized.contractWorkspaceEffectViolation =
                Self.migratedContractWorkspaceEffectViolation(in: state)
            self.state = normalized
        }

        /// Build 144 snapshots can contain an exact-file contract and a
        /// launched project command without the later before/after workspace
        /// observation. A clean retry from a newer build must never erase that
        /// older uncertainty, so reconstruct the sticky latch from every
        /// durable representation while the state is loaded.
        private static func migratedContractWorkspaceEffectViolation(
            in state: AgentState
        ) -> ProjectWorkspaceEffect? {
            guard state.taskContract?.exactAllowedMutationPaths != nil else {
                return state.contractWorkspaceEffectViolation
            }
            if let existing = state.contractWorkspaceEffectViolation {
                return existing
            }

            var effectsByCallID: [UUID: Set<ProjectWorkspaceEffect>] = [:]
            var unobservedCallIDs: Set<UUID> = []
            var standaloneEffects: [ProjectWorkspaceEffect] = []

            func record(
                callID: UUID,
                effect: ProjectWorkspaceEffect?
            ) {
                if let effect {
                    effectsByCallID[callID, default: []].insert(effect)
                } else {
                    unobservedCallIDs.insert(callID)
                }
            }

            func record(_ result: ToolResult) {
                guard result.toolName == WorkspaceCommandToolbox.toolName,
                      result.processMayHaveStarted
                else { return }
                record(
                    callID: result.callID,
                    effect: ProjectWorkspaceEffect.conservative(
                        result.projectWorkspaceEffect,
                        result.projectCommandReceipt?.workspaceEffect
                    )
                )
            }

            for result in state.toolHistory {
                record(result)
            }
            for exchange in state.contextState.exchanges {
                if let result = exchange.result {
                    record(result)
                }
            }
            // Verification receipts can outlive the bounded tool history.
            for receipt in state.verificationReceipts {
                guard let command = receipt.projectCommandReceipt else {
                    continue
                }
                if let callID = receipt.callID {
                    record(callID: callID, effect: command.workspaceEffect)
                } else {
                    standaloneEffects.append(
                        command.workspaceEffect ?? .unverifiable
                    )
                }
            }

            var sawUnverifiable = standaloneEffects.contains(.unverifiable)
            if standaloneEffects.contains(.changed) { return .changed }
            for callID in Set(effectsByCallID.keys).union(unobservedCallIDs) {
                let effects = effectsByCallID[callID] ?? []
                if effects.contains(.changed) { return .changed }
                if effects.contains(.unverifiable) {
                    sawUnverifiable = true
                }
                if unobservedCallIDs.contains(callID) {
                    // Tool-call UUIDs are model supplied and are not proof
                    // that two durable rows describe one physical launch. An
                    // unobserved legacy row therefore remains fail-closed even
                    // when another row reuses its ID and claims unchanged.
                    sawUnverifiable = true
                }
            }
            return sawUnverifiable ? .unverifiable : nil
        }

        func snapshot() -> AgentState { accruePlanningTime(); return state }

        func takeAccessModeNotice(_ mode: WorkspaceAccessMode, commandsDisabled: Bool = false) -> String? {
            let key = CommandHandlingPolicy.noticeKey(mode, commandsDisabled: commandsDisabled)
            guard state.lastAccessModeNoticeStorage != key else { return nil }
            state.lastAccessModeNoticeStorage = key
            return CommandHandlingPolicy.permissionInstruction(mode, commandsDisabled: commandsDisabled)
        }

        func takePlanFreshnessReminder() -> String? {
            accruePlanningTime()
            return AgentPlanning.takeCurrentStepReminder(in: &state)
                ?? AgentPlanning.takeMissingPlanReminder(in: &state)
                ?? AgentPlanning.takeFreshnessReminder(in: &state)
        }

        func takePlanFinalReminder() -> String? {
            AgentPlanning.takeFinalReminder(in: &state)
        }

        /// True once per server per run, while the run has not read the
        /// server's bound skill: that call is answered without the server.
        func takeMCPSkillHold(server: String, skill: String) -> Bool {
            guard state.mcpSkillHeldServersStorage?.contains(server) != true,
                  state.mcpBoundSkillsReadStorage?.contains(skill) != true else { return false }
            state.mcpSkillHeldServersStorage = (state.mcpSkillHeldServersStorage ?? []).union([server])
            return true
        }

        /// Whether the next pass plans or acts; both reason with the chosen
        /// limit. Only a run with the plan tool has planning and acting passes;
        /// any other is not marked.
        func takeReasoningBudgetKind(firstPass: Bool, ownerInstruction: Bool) -> AgentReasoningBudgetKind? {
            guard state.planningEnabledStorage == true else { return nil }
            let replaced = state.planReplacedReasoningPendingStorage == true
            if replaced { state.planReplacedReasoningPendingStorage = nil }
            let before = state.reasoningPassCountStorage ?? 0
            state.reasoningPassCountStorage = min(1_000_000, before + 1)
            return AgentReasoningDiscipline.kind(firstPass: firstPass, planExists: state.planCreatedStorage == true,
                planReplaced: replaced, ownerInstruction: ownerInstruction, passesBefore: before)
        }

        /// A delegated child has no plan tool: its first pass, which reads the
        /// task, plans, and so does the pass after a loop notice; every other
        /// pass acts. All of them reason with the chosen limit.
        func takeDelegatedReasoningBudgetKind(firstPass: Bool) -> AgentReasoningBudgetKind {
            let owed = state.planReplacedReasoningPendingStorage == true
            if owed { state.planReplacedReasoningPendingStorage = nil }
            return AgentReasoningDiscipline.kind(firstPass: firstPass, planExists: true, planReplaced: owed,
                                                 ownerInstruction: false)
        }

        private func proposedSteering(_ corrections: [SteeringCorrection]) throws -> AgentState {
            guard state.toolCapabilityManifestStorage?.computerApp == nil,
                  state.toolCapabilityManifestStorage?.computerTarget == nil,
                  state.councilConfigurationStorage == nil,
                  InterruptedToolCallPolicy.firstUnknownSideEffect(in: state) == nil else {
                throw ToolError.policyRejected("This task cannot accept a correction at this boundary.")
            }
            var retained = state.steeringCorrectionsStorage ?? []
            for correction in corrections where !retained.contains(where: { $0.id == correction.id }) {
                guard retained.count < 16, correction.text.utf8.count <= 4096 else {
                    throw ToolError.policyRejected("The task correction limit was reached.")
                }
                retained.append(.init(id: correction.id, text: correction.text, appliedAfterStep: state.currentStep))
            }
            var proposed = state
            proposed.steeringCorrectionsStorage = retained
            proposed.updatedAt = .now
            proposed.publicationRevisionStorage = (state.publicationRevisionStorage ?? 0) + 1
            return proposed
        }

        func applySteering(_ corrections: [SteeringCorrection]) throws -> AgentState {
            state = try proposedSteering(corrections)
            return state
        }

        func commitSteering(_ corrections: [SteeringCorrection],
                            commit: @Sendable (AgentState) async throws -> Void) async throws {
            let proposed = try proposedSteering(corrections)
            try await commit(proposed)
            // Diagnostic publication may interleave with the awaited save;
            // merge only delivery metadata, retaining every newer observation.
            state.steeringCorrectionsStorage = proposed.steeringCorrectionsStorage
            state.updatedAt = .now
        }

        func reserveGoalAttempt() throws -> (state: AgentState, admitted: Bool) {
            try state.validateGoalBinding()
            guard var progress = state.goalProgress else { return (state, true) }
            let admitted = progress.reserveAttempt(at: .now)
            state.goalProgress = progress
            state.updatedAt = progress.lastObservedAt
            return (state, admitted)
        }

        func reserveGoalStep() throws -> (state: AgentState, admitted: Bool) {
            try state.validateGoalBinding()
            guard var progress = state.goalProgress else { return (state, true) }
            let admitted = progress.reserveStep(at: .now)
            state.goalProgress = progress
            state.updatedAt = progress.lastObservedAt
            return (state, admitted)
        }

        func checkGoalTime() throws -> (state: AgentState, admitted: Bool) {
            try state.validateGoalBinding()
            guard var progress = state.goalProgress else { return (state, true) }
            let admitted = progress.checkTime(at: .now)
            state.goalProgress = progress
            state.updatedAt = progress.lastObservedAt
            return (state, admitted)
        }

        func noteGoalVerification(
            satisfied: Bool,
            signature: String,
            summary: String,
            afterStep: Bool,
            observedReadFacts: [String] = []
        ) throws -> AgentState {
            try state.validateGoalBinding()
            guard var progress = state.goalProgress else { return state }
            if progress.outcome == nil {
                state.goalObservedReadFacts += observedReadFacts
            }
            if !satisfied {
                progress.invalidateAchievement(reason: summary, at: .now)
            }
            progress.verify(satisfied: satisfied, signature: signature,
                summary: summary, afterStep: afterStep, at: .now)
            state.goalProgress = progress
            state.updatedAt = progress.lastObservedAt
            return state
        }

        func failGoal(reason: String) throws -> AgentState {
            try state.validateGoalBinding()
            guard var progress = state.goalProgress else { return state }
            progress.fail(reason: reason, at: .now)
            state.goalProgress = progress
            state.updatedAt = progress.lastObservedAt
            return state
        }

        /// Reserves one hard-contract action and returns the updated state so
        /// the controller can cross a persistence fence before any provider,
        /// approval UI, or project process is entered.
        func reserveContractDispatch() -> (
            state: AgentState,
            exhaustedLimit: Int?,
            didReserve: Bool
        ) {
            guard let limit = state.taskContract?.hardLifetimeActionLimit else {
                return (state, nil, false)
            }
            guard state.dispatchedActionCount < limit else {
                state.stopReason = .maximumSteps
                state.transition(
                    to: .failed,
                    summary: "Hard task action limit reached (\(limit))",
                    stopReason: .maxSteps
                )
                return (state, limit, false)
            }
            state.dispatchedActionCount += 1
            state.updatedAt = .now
            state.noteDiagnostic(
                "reserved contract action \(state.dispatchedActionCount)/\(limit)"
            )
            return (state, nil, true)
        }

        func noteDiagnostic(_ summary: String, contextCompacted: Bool = false,
                            compactedPromptTokens: Int? = nil) -> AgentState {
            if contextCompacted {
                state.contextCompactionCount += 1
                state.contextState.compact(summary: AgentContextEngine.canonicalCompactionSummary(for: state),
                    promptTokens: compactedPromptTokens ?? state.contextState.currentPromptTokens,
                    reason: .budgetExceeded)
            }
            if let compactedPromptTokens, compactedPromptTokens >= 0 {
                state.lastCompactedPromptTokensStorage = compactedPromptTokens
            }
            state.noteDiagnostic(summary)
            return state
        }

        func noteRepetitiveGeneration(passID: UUID, startedAtProgress: UInt64, receipt: String, history: String) -> AgentState {
            guard state.repetitiveGenerationPassIDStorage != passID else { return state }
            state.repetitiveGenerationPassIDStorage = passID
            state.generationRecoveryTextStorage = AgentStoppedPassCapture.displaySuffix(history)
            state.generationRecoveryPendingStorage = true
            let madeProgress = (state.successfulGenerationProgressStorage ?? 0) != startedAtProgress
            state.repetitiveGenerationPassesStorage = madeProgress ? 0
                : min(AgentRepetitionPause.maximumConsecutivePasses, min(AgentRepetitionPause.maximumConsecutivePasses, max(0, state.repetitiveGenerationPassesStorage ?? 0)) + 1)
            state.noteDiagnostic(receipt + " consecutiveWithoutProgress=\(state.repetitiveGenerationPassesStorage ?? 0)")
            return state
        }

        func mirrorRepetitiveGeneration(passID: UUID, count: Int, history: String, receipt: String) -> AgentState {
            state.repetitiveGenerationPassIDStorage = passID
            state.repetitiveGenerationPassesStorage = count
            state.generationRecoveryTextStorage = AgentStoppedPassCapture.displaySuffix(history)
            state.noteDiagnostic(receipt + " sharedConsecutiveWithoutProgress=\(count)")
            return state
        }

        func takeGenerationRecoveryInstruction() -> (AgentState, String?) {
            guard state.generationRecoveryPendingStorage == true else { return (state, nil) }
            return (state, AgentRepetitionReceipt.instruction)
        }

        func acknowledgeGenerationRecovery() -> AgentState {
            state.generationRecoveryPendingStorage = false
            return state
        }

        func noteDiagnostics(_ summaries: [String]) -> AgentState {
            for summary in summaries { state.noteDiagnostic(summary) }
            return state
        }

        func recordSubagentWork(_ child: AgentState) -> AgentState {
            // A delegated child starts from this run's failing-check counts and
            // hands them back, so the same failure is one streak across both;
            // each transcript is told about it once, so this run keeps its own notices.
            if let streaks = child.checkFailureStreaksStorage {
                var own = state.checkFailureStreaksStorage ?? AgentCheckFailureStreaks()
                own.takeBack(streaks)
                if own != state.checkFailureStreaksStorage { state.checkFailureStreaksStorage = own }
            }
            // A notice the child was given also leaves a line in this run's trace.
            let childNotices = child.executionTrace.map(\.summary).filter { $0.hasPrefix(AgentCheckDiscipline.tracePrefix) }
            let copied = state.subagentCheckNoticesStorage?[child.id] ?? 0
            if childNotices.count > copied {
                for line in childNotices.dropFirst(copied) where !line.hasSuffix(" in=child") {
                    state.noteDiagnostic(line + " in=child")
                }
                var copiedNotices = state.subagentCheckNoticesStorage ?? [:]
                copiedNotices[child.id] = childNotices.count
                state.subagentCheckNoticesStorage = copiedNotices
            }
            let progress = child.successfulGenerationProgressStorage ?? 0
            var epochs = state.subagentGenerationProgressStorage ?? [:]
            let priorProgress = epochs[child.id] ?? 0
            if progress > priorProgress {
                state.successfulGenerationProgressStorage = (state.successfulGenerationProgressStorage ?? 0) &+ (progress - priorProgress)
                state.repetitiveGenerationPassesStorage = 0
                epochs[child.id] = progress
                state.subagentGenerationProgressStorage = epochs
            }
            let knownMutations = Set(state.mutationReceipts.map(\.callID))
            let newMutations = child.mutationReceipts.filter { !knownMutations.contains($0.callID) }
            if !newMutations.isEmpty { _ = recordMutationReceipts(newMutations) }
            let previous = state.subagentStepsStorage?[child.id] ?? 0
            let delta = max(0, child.currentStep - previous)
            guard delta > 0 else { return state }
            var counts = state.subagentStepsStorage ?? [:]
            counts[child.id] = child.currentStep
            state.subagentStepsStorage = counts
            state.currentStep += delta
            state.activeFiles = Array((state.activeFiles + child.activeFiles)
                .reduce(into: [String]()) { if !$0.contains($1) { $0.append($1) } }
                .suffix(AgentContextEngine.maximumActiveFiles))
            // Feed the existing plan/workspace accounting with actions, without
            // copying the child's long observations into the parent prompt.
            for result in child.toolHistory.suffix(delta) {
                accruePlanningTime()
                AgentPlanning.record(result, in: &state)
                recordProcessSideEffect(result, on: &state)
                AgentPlanning.observeReceiptProgress(result, in: &state)
                AgentPlanning.reconcileReceipts(in: &state)
                var receipt = result
                receipt.content = AgentToolbox.boundedUTF8(result.content, maximumBytes: 512)
                receipt.wasTruncated = result.wasTruncated || receipt.content != result.content
                state.toolHistory.append(receipt)
                if let error = result.error {
                    state.errors.append(.init(step: state.currentStep, message: error.localizedDescription,
                                              occurredAt: result.finishedAt))
                }
            }
            if state.toolHistory.count > Self.maximumSnapshotToolResults {
                state.toolHistory.removeFirst(state.toolHistory.count - Self.maximumSnapshotToolResults)
            }
            state.updatedAt = .now
            return state
        }

        func noteWorkspaceObservation(
            _ observation: WorkspaceVerificationObservation,
            binding callID: UUID?
        ) -> AgentState {
            state.noteWorkspaceObservation(observation, binding: callID)
            return state
        }

        func noteFileContentVerification(_ receipts: [AgentFileContentReceipt]) -> AgentState {
            state.fileContentReceipts = receipts.filter {
                $0.runID == state.id && $0.revision == state.workspaceRevision
                    && state.taskContract?.requiredFileContents?.contains($0.criterion) == true
            }
            return state
        }

        func noteRequiredArtifactVerification(_ receipts: [AgentRequiredArtifactReceipt]) -> AgentState {
            state.requiredArtifactReceipts = receipts.filter {
                $0.runID == state.id && $0.revision == state.workspaceRevision
                    && state.requiredArtifactPaths.contains($0.path)
            }
            return state
        }

        /// Receipts arrive after the result was recorded, so the task the write
        /// belongs to is corrected here rather than guessed earlier.
        func recordMutationReceipts(_ receipts: [MutationReceipt]) -> AgentState {
            state.mutationReceipts.append(contentsOf: receipts)
            if receipts.contains(where: \.changedContents) { state.planReceiptProgressStorage = true }
            guard receipts.contains(where: \.changedContents) else {
                return state
            }
            state.advanceWorkspaceRevision(with: receipts)
            let net = RunNetMutationSnapshot(receipts: state.mutationReceipts)
            let mutationSatisfied = state.taskContract?
                .netMutationIsSatisfied(by: net) ?? net.hasChanges
            if mutationSatisfied {
                state.verifiedCompletionRequirements.insert(.workspaceMutation)
            } else {
                // A later write can return every path to its run baseline.
                // Historical receipt success must not survive that revert.
                state.verifiedCompletionRequirements.remove(.workspaceMutation)
            }
            // Whatever was built or tested described the tree before this
            // write. It has to be earned again.
            state.verifiedCompletionRequirements.subtract([.build, .test])
            let changedCallIDs = Set(
                receipts.filter(\.changedContents).map(\.callID)
            )
            for callID in changedCallIDs {
                guard let taskIndex = state.tasks.lastIndex(where: {
                    $0.callID == callID
                }) else { continue }
                state.tasks[taskIndex].status = .done
                state.replanningCountStorage = max(
                    0,
                    (state.replanningCountStorage ?? 1) - 1
                )
            }
            AgentPlanning.reconcileReceipts(in: &state)
            return state
        }

        func preparingTool(_ call: ToolCall) -> AgentState {
            if state.computerOperation(for: call.name) != nil {
                state.computerObservationReceiptStorage = nil
            }
            let call = state.toolCapabilityManifestStorage?.computerApp != nil
                && state.computerOperation(for: call.name) != nil
                ? ComputerAppJournal.call(call) : call
            var canonicalContext = state.contextState
            canonicalContext.prepare(call)
            state.contextState = canonicalContext
            do {
                state.activeFiles = AgentContextEngine.updatingActiveFiles(
                    state.activeFiles,
                    with: call
                )
                AgentTaskBoard.prepare(call: call, state: &state)
            }
            state.transition(to: .acting, summary: "Running \(call.name)")
            return state
        }

        func recordToolExecution(_ result: ToolResult, call: ToolCall, forTaskID taskID: UUID,
                                 createdGuideEntries: [WorkspaceEnumerationEntry] = [],
                                 mutations: [MutationReceipt] = [],
                                 workspacePolicy: WorkspacePathPolicy? = nil,
                                 successfulMCPAction: Bool = false,
                                 readOnlyMCPToolNames: Set<String>? = nil) -> (state: AgentState, result: ToolResult) {
            if successfulMCPAction { state.hasSuccessfulMCPActionStorage = true }
            if let readOnlyMCPToolNames { state.readOnlyMCPToolNamesStorage = readOnlyMCPToolNames }
            // A skill an MCP server of this run is bound to, read: its first
            // call is no longer held. Runs without a bound skill keep no record.
            if result.toolName == FrozenSkillToolProvider.toolName, result.succeeded, result.providerWasInvokedStorage == true,
               let name = call.arguments["name"]?.asString(),
               state.mcpRunSystemSnapshotStorage?.skillBindings?.contains(where: { $0.skill == name }) == true {
                state.mcpBoundSkillsReadStorage = (state.mcpBoundSkillsReadStorage ?? []).union([name])
            }
            var delivered = result
            delivered.testFailures = nil
            delivered.nonTestFileEdits = nil
            if result.succeeded, var failures = state.failedTestRunRecord {
                failures.recordEdits(paths: mutations.filter(\.changedContents).map(\.relativePath),
                                     observedCommandEdits: result.nonTestFileEdits ?? 0)
                state.failedTestRunRecord = failures
            }
            var tracker = state.repeatedToolCallStorage ?? RepeatedToolCallTracker()
            let newLoop = tracker.record(call: call, result: result)
            state.repeatedToolCallStorage = tracker
            if newLoop, state.stopsOnRepeatedToolCallsStorage != true, state.harnessOwnsLoopsStorage != true {
                let suffix = "\n" + RepeatedToolCallTracker.reminder
                delivered.content += suffix
                delivered.loopReminderSuffixStorage = suffix
            }
            // The same kind of check failing again and again: one notice per
            // streak, delivered and kept like the repeated-call reminder.
            if let check = AgentCheckDiscipline.verdict(call: call, result: result) {
                if check.kind == "test" {
                    if check.failed {
                        var failures = state.failedTestRunRecord ?? FailedTestRunRecord()
                        var proof = workspacePolicy.map(TestFailureSourceProof.init)
                        failures.recordFailure(result.testFailures ?? FailedTestRunRecord.failures(in: result.content)) {
                            proof?.orderedValues($0, $1)
                        }
                        state.failedTestRunRecord = failures
                    } else {
                        state.failedTestRunRecord = nil
                    }
                }
                var streaks = state.checkFailureStreaksStorage ?? AgentCheckFailureStreaks()
                if let notice = streaks.record(kind: check.kind, failed: check.failed), state.harnessOwnsLoopsStorage != true {
                    let suffix = "\n" + notice
                    delivered.content += suffix
                    delivered.loopReminderSuffixStorage = (delivered.loopReminderSuffixStorage ?? "") + suffix
                    state.noteDiagnostic(AgentCheckDiscipline.trace(kind: check.kind, failures: streaks.failures(of: check.kind)))
                    // The model must now diagnose: its next pass is a planning pass.
                    state.planReplacedReasoningPendingStorage = true
                }
                state.checkFailureStreaksStorage = streaks
            }
            // The window kept its size across three looks while the source changed.
            if let paragraph = AppWindowSizeLooks.observe(result, on: &state) {
                let suffix = "\n\n" + paragraph
                delivered.content += suffix
                delivered.loopReminderSuffixStorage = (delivered.loopReminderSuffixStorage ?? "") + suffix
                state.noteDiagnostic("window size unchanged: looks=\(state.appWindowSizeLooksStorage?.streak ?? 0)")
            }
            if AgentWriteDiscipline.isRefusal(result) { state.noteDiagnostic(AgentWriteDiscipline.trace(result)) }
            // A long file a command replaced whole: one numeric line per file.
            if result.toolName == TerminalToolbox.toolName || result.toolName == WorkspaceCommandToolbox.toolName {
                for line in AgentWriteDiscipline.commandReplacementTraces(in: result.content) { state.noteDiagnostic(line) }
            }
            if let suffix = AgentLanguageGuidePolicy.takeLateDelivery(for: result, createdEntries: createdGuideEntries, in: &state) {
                delivered.content += suffix
                delivered.languageGuideSuffixStorage = suffix
            }
            return (record(delivered, forTaskID: taskID, successfulMCPAction: successfulMCPAction), delivered)
        }

        func record(_ result: ToolResult, forTaskID taskID: UUID? = nil,
                    successfulMCPAction: Bool = false) -> AgentState {
            let isNewResult = !state.toolHistory.contains { $0.callID == result.callID }
            state.evaluationToolResultCountStorage = (state.evaluationToolResultCountStorage ?? state.toolHistory.count) + 1
            state.evaluationFailedToolResultCountStorage = (state.evaluationFailedToolResultCountStorage
                ?? state.toolHistory.filter { !$0.succeeded }.count) + (result.succeeded ? 0 : 1)
            let isPrivateComputerResult = state.toolCapabilityManifestStorage?.computerApp != nil
                && state.computerOperation(for: result.toolName) != nil
            let result = isPrivateComputerResult ? ComputerAppJournal.result(result) : result
            state.currentStep += 1
            if state.computerOperation(for: result.toolName) != nil,
               case .computerRecoveryRequired(let reason) = result.error {
                state.computerRecoveryStorage = reason
            } else if state.computerOperation(for: result.toolName) == .observation, result.succeeded,
                      result.providerWasInvoked {
                state.computerRecoveryStorage = nil
            }
            // Expert + Critic + Chair are already individually bounded by the
            // Council provider. The generic 4 KiB diagnostic summarizer would
            // cut the Chair hand-off before the parent ever sees it, so the
            // durable Council receipt gets its own provider-sized allowance.
            let observationBytes: Int
            if state.computerOperation(for: result.toolName) != nil {
                observationBytes = AgentToolbox.maxToolOutputBytes
            } else if result.toolPresentationKindStorage == .directory {
                observationBytes = min(8 * 1_024, Self.maximumSnapshotToolResultBytes)
            } else if case .frozenFocusedCommandMismatch = result.error {
                observationBytes = min(AgentContextEngine.observationLimit(for: result), Self.maximumSnapshotToolResultBytes)
            } else if result.toolName == WorkspaceCommandToolbox.toolName,
                      result.projectCommandReceipt != nil {
                observationBytes = min(AgentContextEngine.observationLimit(for: result), Self.maximumSnapshotToolResultBytes)
            } else if result.toolName == TerminalToolbox.toolName {
                // A command's result is already bounded (spec 6.6, `maximumResultBytes`):
                // its copy here keeps it whole, so a Resume, a canonical recovery and
                // the progress and finish lines read what the model read.
                observationBytes = Self.terminalSnapshotBytes
            } else if result.toolName == CouncilToolProvider.toolName {
                observationBytes = AgentContextEngine.maximumCouncilToolSummaryBytes
            } else {
                observationBytes = AgentContextEngine.maximumToolSummaryBytes
            }
            let guideSuffix = result.languageGuideSuffixStorage ?? ""
            let loopSuffix = result.loopReminderSuffixStorage ?? ""
            let deliverySuffix = loopSuffix + guideSuffix
            var observation = result
            if !guideSuffix.isEmpty, observation.content.hasSuffix(guideSuffix) {
                observation.content = String(observation.content.dropLast(guideSuffix.count))
                observation.languageGuideSuffixStorage = nil
            }
            if !loopSuffix.isEmpty, observation.content.hasSuffix(loopSuffix) {
                observation.content = String(observation.content.dropLast(loopSuffix.count))
                observation.loopReminderSuffixStorage = nil
            }
            let resultBytes = result.toolName == TerminalToolbox.toolName
                ? Self.terminalSnapshotBytes : Self.maximumSnapshotToolResultBytes
            let summarized = AgentContextEngine.modelObservation(
                for: observation,
                maximumBytes: deliverySuffix.isEmpty ? observationBytes
                    : resultBytes - deliverySuffix.utf8.count
            ) + deliverySuffix
            let boundedContent = AgentToolbox.boundedUTF8(
                summarized,
                maximumBytes: resultBytes
            )
            state.toolHistory.append(
                ToolResult(
                    callID: result.callID,
                    toolName: result.toolName,
                    content: boundedContent,
                    error: result.error,
                    startedAt: result.startedAt,
                    finishedAt: result.finishedAt,
                    attempt: result.attempt,
                    wasTruncated: result.wasTruncated
                        || boundedContent.utf8.count < result.content.utf8.count,
                    outcomeKind: result.outcomeKind,
                    projectCommandReceipt: result.projectCommandReceipt,
                    providerWasInvoked: result.providerWasInvoked,
                    // Preserve evidence, not the conservative computed
                    // fallback: provider entry may only be an approval wait.
                    // The getter still treats nil as potentially started.
                    processMayHaveStarted: result.processMayHaveStartedStorage,
                    projectWorkspaceEffect: result.projectWorkspaceEffect,
                    toolExposureLoadProposal: result.toolExposureLoadProposalStorage,
                    toolPresentationKind: result.toolPresentationKindStorage,
                    toolExposureDirectoryReceipt: result.toolExposureDirectoryReceiptStorage,
                    userInstruction: result.userInstruction,
                    languageGuideSuffix: result.languageGuideSuffixStorage,
                    loopReminderSuffix: result.loopReminderSuffixStorage,
                    appLayoutFindings: result.appLayoutFindingsStorage
                )
            )
            var canonicalContext = state.contextState
            if let call = canonicalContext.exchanges.last(where: {
                $0.call.id == result.callID
            })?.call {
                // A mutation has no receipt at this moment by construction:
                // the write has returned, but proof that bytes landed is
                // attributed afterwards. Crediting it here from the tool's name
                // is precisely the defect; `recordMutationReceipts` credits it
                // when the proof exists.
                state.verifiedCompletionRequirements.formUnion(
                    AgentCompletionGate.verifiedRequirements(
                        for: call,
                        result: result,
                        committedMutation: state.committedMutation(
                            for: result.callID
                        )
                    )
                )
            }
            canonicalContext.record(state.toolHistory[state.toolHistory.count - 1])
            state.contextState = canonicalContext
            if state.computerOperation(for: result.toolName) == .mutation,
               result.providerWasInvoked, case .unknownOutcome = result.error,
               let exchange = canonicalContext.exchanges.last(where: { $0.call.id == result.callID }) {
                state.computerUnknownOutcomeStorage = exchange
            }
            if state.computerOperation(for: result.toolName) == .observation
                || result.toolName == ComputerAppBrowserPolicy.openURLToolName,
               result.succeeded, result.error == nil, result.providerWasInvoked,
               let exchange = canonicalContext.exchanges.last(where: { $0.call.id == result.callID }) {
                state.computerObservationReceiptStorage = exchange
            }
            if let taskID, taskID == state.id, !result.isToolPresentationOnly,
               result.outcomeKindStorage == .succeeded,
               result.providerWasInvokedStorage == true,
               result.error == nil,
               let exchange = canonicalContext.exchanges.last(where: {
                   $0.call.id == result.callID
               }) {
                if isNewResult, exchange.call.name == result.toolName {
                    var names = state.successfulToolNamesStorage ?? []
                    names.insert(result.toolName)
                    state.successfulToolNamesStorage = names
                    if result.toolName != AgentPlanning.toolName {
                        state.repetitiveGenerationPassesStorage = 0
                        state.successfulGenerationProgressStorage = (state.successfulGenerationProgressStorage ?? 0) &+ 1
                        if successfulMCPAction || AgentCompletionGate.isToolWork(result, state: state) {
                            state.hasSuccessfulToolWorkStorage = true
                        }
                    }
                }
                state.retainRequiredReadReceipt(.init(
                    runID: taskID,
                    exchange: exchange
                ))
                state.retainRequiredGitDiffReceipt(.init(
                    runID: taskID,
                    exchange: exchange
                ))
            }
            if result.toolName == CouncilToolProvider.toolName,
               result.succeeded,
               let receipt = canonicalContext.exchanges.last(where: {
                   $0.call.name == CouncilToolProvider.toolName
                       && $0.call.id == result.callID
                       && $0.result?.callID == result.callID
               }) {
                // Sticky first success: a later model guess or retry cannot
                // replace the frozen Council evidence for this run. A decoded
                // invalid placeholder is healed by the first valid success.
                state.retainCouncilReviewReceiptIfNeeded(receipt)
            }
            if state.toolHistory.count > Self.maximumSnapshotToolResults {
                state.toolHistory.removeFirst(
                    state.toolHistory.count - Self.maximumSnapshotToolResults
                )
            }
            if let error = result.error {
                state.errors.append(
                    AgentErrorRecord(
                        step: state.currentStep,
                        message: error.localizedDescription,
                        occurredAt: result.finishedAt
                    )
                )
            }
            if !result.isToolPresentationOnly {
                AgentTaskBoard.observe(result, state: &state)
            }
            accruePlanningTime()
            AgentPlanning.record(result, in: &state)
            recordProcessSideEffect(result, on: &state)
            AppLaunchObservationPolicy.record(result, on: &state)
            AgentPlanning.observeReceiptProgress(result, in: &state)
            AgentPlanning.reconcileReceipts(in: &state)
            state.transition(
                to: .observing,
                summary: result.succeeded
                    ? "Observed \(result.toolName)"
                    : "\(result.toolName) failed"
            )
            state.contextState.trimExchanges()
            return state
        }

        private func recordProcessSideEffect(
            _ result: ToolResult,
            on state: inout AgentState
        ) {
            let isTerminal = result.toolName == TerminalToolbox.toolName
            guard result.toolName == "run_project_command" || isTerminal,
                  result.processMayHaveStarted
            else {
                // Provider-side validation and the approval sheet happen
                // before the runner boundary. A rejection there cannot stale
                // evidence about the unchanged workspace.
                return
            }
            if state.taskContract?.exactAllowedMutationPaths != nil {
                let effect = ProjectWorkspaceEffect.conservative(
                    result.projectWorkspaceEffect,
                    result.projectCommandReceipt?.workspaceEffect
                ) ?? .unverifiable
                if effect != .unchanged,
                   state.contractWorkspaceEffectViolation == nil {
                    // Never let a later clean retry hide that an earlier
                    // command escaped the exact-file mutation scope.
                    state.contractWorkspaceEffectViolation = effect
                    state.noteDiagnostic(
                        "contract workspace effect violation: \(effect.rawValue)"
                    )
                }
            }
            // A terminal command that left the tree unchanged (git log, a
            // commit, a test run) keeps the build and test evidence standing.
            if !isTerminal || result.projectWorkspaceEffect != .unchanged {
                state.advanceWorkspaceRevision()
                state.verifiedCompletionRequirements.subtract([.build, .test])
            }
            if isTerminal, result.projectWorkspaceEffect == .changed, state.taskContract == nil {
                state.terminalChangedWorkspaceStorage = true
            }
            if let failed = result.projectCommandReceipt, let action = failed.action,
               action == "test" || action == "build",
               !(result.succeeded && failed.verificationSucceeded) {
                state.failedVerificationAtStorage = (state.failedVerificationAtStorage ?? [:])
                    .merging([action: result.finishedAt]) { max($0, $1) }
            }
            guard result.succeeded,
                  let projectReceipt = result.projectCommandReceipt,
                  projectReceipt.verificationSucceeded,
                  let action = projectReceipt.action,
                  action == "test" || action == "build"
            else { return }
            let requirement: CompletionRequirement = action == "test" ? .test : .build
            state.verificationReceipts.append(
                VerificationReceipt(
                    requirement: requirement,
                    revision: state.workspaceRevision,
                    toolName: result.toolName,
                    action: action,
                    succeeded: true,
                    recordedAt: result.finishedAt,
                    callID: result.callID,
                    workspaceObservation: projectReceipt.workspaceObservation,
                    projectCommandReceipt: projectReceipt
                )
            )
            state.verifiedCompletionRequirements.insert(requirement)
        }

        func finish(answer: String?) -> AgentState {
            AgentCompletionGate.finish(answer: answer, state: &state)
            return state
        }

        func fail(_ error: Error) -> AgentState {
            state.errors.append(
                AgentErrorRecord(
                    step: state.currentStep,
                    message: error.localizedDescription,
                    occurredAt: .now
                )
            )
            state.stopReason = .failure
            state.transition(
                to: .failed,
                summary: error.localizedDescription,
                stopReason: .toolFailure
            )
            return state
        }

        func cancel() -> AgentState {
            state.stopReason = .userCancelled
            state.transition(
                to: .cancelled,
                summary: "Stopped by user",
                stopReason: .cancelled
            )
            return state
        }

        func recordContinuityTransition(
            phase: AgentPhase,
            summary: String,
            stopReason: TraceStopReason? = nil,
            compactionCount: Int? = nil
        ) -> AgentState {
            if let compactionCount {
                state.contextCompactionCount = compactionCount
            }
            state.transition(
                to: phase,
                summary: summary,
                stopReason: stopReason
            )
            return state
        }

        func applyCompaction(
            summary: String,
            promptTokens: Int,
            reason: TraceStopReason = .budgetExceeded
        ) -> AgentState {
            var canonicalContext = state.contextState
            canonicalContext.compact(
                summary: summary,
                promptTokens: promptTokens,
                reason: reason
            )
            state.contextState = canonicalContext
            state.tokenUsage = max(1, promptTokens)
            state.lastCompactedPromptTokensStorage = max(0, promptTokens)
            state.transition(
                to: .recovering,
                summary: "Canonical Agent context compacted; recovering"
            )
            return state
        }

        func reviewEmptyTestCompletion(_ report: EmptyTestReport?) -> (reminder: String?, changedState: AgentState?) {
            let previous = state.emptyTestCompletionStorage
            let reminder: String?
            if let report {
                let attempts = previous.map { report.count < $0.count ? 0 : $0.reminders } ?? 0
                let retry = attempts < AgentCompletionGate.maximumCorrectionsPerProgressState
                state.emptyTestCompletionStorage = .init(count: report.count, reminders: attempts + (retry ? 1 : 0))
                reminder = retry ? "Before finishing: " + report.note : nil
            } else {
                state.emptyTestCompletionStorage = nil
                reminder = nil
            }
            guard previous != state.emptyTestCompletionStorage else { return (reminder, nil) }
            state.updatedAt = .now
            return (reminder, state)
        }

        /// This gate is independent of task plans. Two rounds total, even when edits change the revision.
        func reviewAppWindowCompletion() -> (CompletionReview, AgentState) {
            let work = AppLaunchObservationPolicy.completionWork(state)
            guard !work.isEmpty else { return (.proceed, state) }
            let rounds = state.appWindowCorrectionRoundsStorage ?? 0
            guard rounds < 2 else {
                state.unconfirmedAtFinishStorage = ["checks"]
                return (.incompleteReport(AppLaunchObservationPolicy.incompleteReport(state)), state)
            }
            state.appWindowCorrectionRoundsStorage = rounds + 1
            return (.retry(prompt: work.joined(separator: "\n\n"), attempt: rounds + 1), state)
        }

        func reviewTextCompletion(_ text: String) -> (CompletionReview, AgentState) {
            let assessment = AgentCompletionGate.assess(text: text, state: state)
            guard !assessment.remainingWork.isEmpty else {
                state.completionCorrectionState = nil
                state.unconfirmedAtFinishStorage = AgentCompletionGate.unconfirmedKeys(assessment, state: state)
                state.updatedAt = .now
                return (.proceed, state)
            }
            if state.contractWorkspaceEffectViolation != nil {
                state.stopReason = .unverifiedCompletion
                state.transition(
                    to: .failed,
                    summary: "A project command violated the frozen workspace scope",
                    stopReason: .unverifiedCompletion
                )
                return (.terminalFailure(assessment.remainingWork), state)
            }

            // A declined side-effecting operation is not successful work, but it must
            // not become a completion-correction instruction to perform that
            // operation again. Only an app-recorded, call-bound typed denial
            // can stop this path; model prose cannot manufacture a refusal.
            if AgentCompletionGate.hasBoundSideEffectDenial(in: state) {
                state.completionCorrectionState = nil
                state.stopReason = .failure
                state.transition(to: .failed,
                    summary: "Stopped after a permission denial; requested work remains incomplete",
                    stopReason: .toolFailure)
                return (.permissionDeclined, state)
            }

            // Computer runs keep the fresh-observation correction: an action in
            // another application has no confirmed outcome until it is looked at.
            if state.toolCapabilityManifestStorage?.computerApp != nil {
                let previous = state.completionCorrectionState
                let attempts = previous?.progressSignature == assessment.progressSignature
                    ? previous?.attempts ?? 0 : 0
                guard attempts < AgentCompletionGate.maximumCorrectionsPerProgressState else {
                    state.stopReason = .unverifiedCompletion
                    state.transition(to: .failed,
                        summary: "The model claimed completion before required work was verified",
                        stopReason: .unverifiedCompletion)
                    return (.terminalFailure(assessment.remainingWork), state)
                }
                state.completionCorrectionState = CompletionCorrectionState(
                    progressSignature: assessment.progressSignature, attempts: attempts + 1)
                state.transition(to: .recovering, summary: "Asking for a fresh application observation")
                return (.retry(prompt: AgentCompletionGate.correctionPrompt(remainingWork: assessment.remainingWork),
                               attempt: attempts + 1), state)
            }
            state.completionCorrectionState = nil
            state.unconfirmedAtFinishStorage = AgentCompletionGate.unconfirmedKeys(assessment, state: state)
            state.updatedAt = .now
            return (.proceed, state)
        }

        /// A pass that offered tools ended with text only. When that text just
        /// promises an action and the run has taken none, remind the model
        /// twice to call the tool or say why it cannot, then stop honestly
        /// instead of recording a completed task.
        func reviewToolPassAnswer(_ text: String) -> (CompletionReview, AgentState) {
            let (review, _) = reviewTextCompletion(text)
            let started = AgentActionPromisePolicy.hasStartedWork(state.toolHistory)
            var promise = AgentActionPromisePolicy.promise(in: text, hasActed: started)
            if promise == nil, !started, !AgentCompletionGate.requirements(for: state.task).isEmpty {
                promise = AgentActionPromisePolicy.planOnlyStop(text)
            }
            guard case .proceed = review,
                  let manifest = state.toolCapabilityManifestStorage,
                  !manifest.modelVisibleToolNames.isEmpty,
                  let promise
            else { return (review, state) }
            // Agents-A1-4B edited App.swift, ran a build, then ended
            // with "Let's read the top of the file to check imports." A run
            // that has already acted is reminded the same way; if it still
            // only promises, its turn ends and the finish line says so.
            guard let attempt = takeActionPromiseReminder()?.actionPromiseReminderCountStorage
            else { return (review, state) }
            state.transition(
                to: .recovering,
                summary: "The model promised an action without calling a tool; reminder \(attempt) of \(AgentActionPromisePolicy.maximumReminders)"
            )
            return (.retry(
                prompt: AgentActionPromisePolicy.reminderPrompt(promise: promise),
                attempt: attempt
            ), state)
        }

        func takeActionPromiseReminder() -> AgentState? {
            let progress = state.successfulGenerationProgressStorage ?? 0
            var used = state.actionPromiseReminderCountStorage ?? 0
            // The budget bounds one stall, not the run: successful tool
            // progress since the last reminder gives the reminders back.
            if used > 0, let spentAt = state.actionPromiseReminderProgressStorage, progress > spentAt { used = 0 }
            guard used < AgentActionPromisePolicy.maximumReminders else { return nil }
            state.actionPromiseReminderCountStorage = used + 1
            state.actionPromiseReminderProgressStorage = progress
            state.updatedAt = .now
            return state
        }

        func noteWorkspaceClassification(gui: ProjectDetectionOutcome?, buildable: ProjectDetectionOutcome?) -> AgentState {
            if let gui {
                state.guiApplicationAssessmentStorage = gui
                state.guiApplicationWorkspaceStorage = gui == .incomplete ? nil : gui == .detected
            }
            if let buildable {
                state.verifiableProjectAssessmentStorage = buildable
                state.verifiableProjectWorkspaceStorage = buildable == .incomplete ? nil : buildable == .detected
            }
            state.updatedAt = .now
            return state
        }

        func requestPostVerificationFinalization()
            -> (PostVerificationFinalizationReview, AgentState) {
            let assessment = AgentCompletionGate.assess(
                text: "",
                state: state,
                includeActionClaims: false
            )
            let requirements = state.completionRequirements
            let hasVerifiedMutation = requirements.contains(.workspaceMutation)
                && assessment.verifiedRequirements.contains(.workspaceMutation)
            let verificationRequirements = requirements.intersection([.build, .test])
            let hasVerifiedVerification = !assessment.verifiedRequirements
                .intersection([.build, .test]).isEmpty
                && verificationRequirements.isSubset(
                    of: assessment.verifiedRequirements
                )
            guard assessment.remainingWork.isEmpty,
                  hasVerifiedMutation,
                  hasVerifiedVerification
            else {
                return (
                    .unavailable(assessment.remainingWork),
                    state
                )
            }

            let previous = state.completionFinalizationState
            let attempts = previous?.progressSignature == assessment.progressSignature
                ? previous?.attempts ?? 0
                : 0
            guard attempts < AgentCompletionGate.maximumPostVerificationFinalizations else {
                return (.alreadyUsed, state)
            }

            state.completionFinalizationState = CompletionFinalizationState(
                progressSignature: assessment.progressSignature,
                attempts: attempts + 1
            )
            state.transition(
                to: .recovering,
                summary: "Verified work complete; requesting a tool-free final response"
            )
            return (
                .begin(prompt: AgentCompletionGate.postVerificationFinalizationPrompt),
                state
            )
        }
    }

    enum CompletionReview: Equatable, Sendable {
        case proceed
        case incompleteReport(String)
        case retry(prompt: String, attempt: Int)
        case terminalFailure([String])
        /// Actual declined work stays incomplete without corrective retries.
        case permissionDeclined
        /// The model kept promising an action and took none; the detail is
        /// the user-facing stop message.
        case stoppedWithoutAction(String)
    }

    enum PostVerificationFinalizationReview: Equatable, Sendable {
        case begin(prompt: String)
        case unavailable([String])
        case alreadyUsed
    }

    /// Recognizes test and build results in terminal output.
    enum TerminalVerificationOutput {
        struct Outcome: Equatable { let kind: CompletionRequirement; let passed: Bool }
        static func classify(_ content: String) -> Outcome? {
            guard let (status, output) = statusAndOutput(content) else { return nil }
            func has(_ pattern: String) -> Bool { content.range(of: pattern, options: .regularExpression) != nil }
            // The terminal's own summary stands right under the status line
            // (harness spec 6.6): its list of failed tests, or its word that the
            // test process crashed, is a failed run whatever the log under it
            // says; "TESTS OK" and "BUILD OK" there sum up a passing `swift test`
            // and `swift build`, and count nowhere else.
            if TestFailureDigest.leads(content) { return Outcome(kind: .test, passed: false) }
            let summary = TestFailureDigest.lineUnderStatus(content) ?? ""
            let common = commonTestVerdict(output: output, status: status)
            let swift = swiftTestVerdict(output)
            let testFailed = common == .failed || swift == .failed
                || output.range(of: #"(?m)^\*\* TEST FAILED \*\*[ \t]*$"#, options: .regularExpression) != nil
            let testPassed = common == .passed || swift == .passed
                || summary.range(of: #"^TESTS OK: [1-9][0-9]* passed\b"#, options: .regularExpression) != nil
                || (swift != .noTests && output.range(of: #"(?m)^\*\* TEST SUCCEEDED \*\*[ \t]*$"#, options: .regularExpression) != nil)
            let testReported = testPassed || swift == .noTests
            if testFailed || (testReported && status != 0) { return Outcome(kind: .test, passed: false) }
            if testPassed { return Outcome(kind: .test, passed: true) }
            let buildPassed = content.contains("Build complete!") || content.contains("** BUILD SUCCEEDED **")
                || summary.hasPrefix("BUILD OK (")
            let buildFailed = content.contains("** BUILD FAILED **") || has(#"error: [^\n]*(failed|compile|cannot|expected|use of|no such module)"#)
            if status != 0, buildFailed || has(#"(Compiling|Building for)"#) { return Outcome(kind: .build, passed: false) }
            if status == 0, buildPassed { return Outcome(kind: .build, passed: true) }
            return nil
        }

        enum TestVerdict: Equatable { case passed, failed, noTests }

        private static let xctest = try! NSRegularExpression(
            pattern: #"^[ \t]*Executed ([0-9]+) tests?, with (?:[0-9]+ tests? skipped and )?([0-9]+) failures?"#
                + #"(?: \([0-9]+ unexpected\))?(?: in [0-9.]+(?: \([0-9.]+\))? seconds?)?\.?[ \t]*$"#,
            options: .anchorsMatchLines)
        private static let swiftTesting = try! NSRegularExpression(
            pattern: #"^[ \t]*(?:[✔✘\x{F0000}-\x{10FFFF}][\x{FE0E}\x{FE0F}]?[ \t]+)?Test run with ([0-9]+) tests?"#
                + #"(?: in [0-9]+ suites?)? (passed|failed)(?: after [0-9.]+ seconds?(?: with [0-9]+ issues?)?)?\.?[ \t]*$"#,
            options: .anchorsMatchLines)

        private static func swiftTestVerdict(_ output: String) -> TestVerdict? {
            let range = NSRange(output.startIndex..., in: output)
            var verdict: TestVerdict?
            for match in xctest.matches(in: output, range: range) {
                let numbers = groups(match, in: output)
                if numbers[1] != "0" { return .failed }
                if numbers[0] != "0" { verdict = .passed }
                else if verdict == nil { verdict = .noTests }
            }
            for match in swiftTesting.matches(in: output, range: range) {
                let fields = groups(match, in: output)
                if fields[1] == "failed" { return .failed }
                if fields[0] != "0" { verdict = .passed }
                else if verdict == nil { verdict = .noTests }
            }
            return verdict
        }

        private static let cargo = try! NSRegularExpression(
            pattern: #"^test result: (ok|FAILED)\. ([0-9]+) passed; ([0-9]+) failed(?:; [0-9]+ ignored; [0-9]+ measured; [0-9]+ filtered out(?:; finished in [0-9.]+s)?)?$"#)
        private static let go = try! NSRegularExpression(
            pattern: #"^ok[ \t]{2,}[^ \t]+[ \t]+(?:[0-9.]+s|\(cached\))"#
                + #"(?:[ \t]+coverage: (?:[0-9.]+% of statements|\[no statements\]))?(?:[ \t]+(\[no (?:tests to run|fuzz tests to fuzz)\]))?$"#)
        private static let goFailure = try! NSRegularExpression(
            pattern: #"^FAIL(?:[ \t]+[^ \t]+[ \t]+(?:[0-9.]+s|\[(?:build|setup) failed\]))?$"#)
        private static let goNoTests = try! NSRegularExpression(
            pattern: #"^\?[ \t]+[^ \t]+[ \t]+\[no test files\]$"#)
        private static let jest = try! NSRegularExpression(
            pattern: #"^Tests:[ \t]+((?:[0-9]+ (?:failed|passed|skipped|todo), )*)([0-9]+) total$"#)
        private static let vitest = try! NSRegularExpression(
            pattern: #"^Tests[ \t]+([0-9]+ (?:failed|passed|skipped|todo)(?: \| [0-9]+ (?:failed|passed|skipped|todo))*)[ \t]+\(([0-9]+)\)$"#)
        private static let mocha = try! NSRegularExpression(
            pattern: #"^([0-9]+) (passing|failing)(?: \([0-9.]+(?:ms|[smhd])\))?$"#)

        private static func groups(_ match: NSTextCheckingResult, in text: String) -> [Substring] {
            (1..<match.numberOfRanges).map { index in
                Range(match.range(at: index), in: text).map { text[$0] } ?? ""
            }
        }

        private static func commonSummary(_ line: String) -> TestVerdict? {
            let range = NSRange(line.startIndex..., in: line)
            if let match = cargo.firstMatch(in: line, range: range) {
                let fields = groups(match, in: line)
                if fields[0] == "FAILED" || fields[2] != "0" { return .failed }
                return fields[1] == "0" ? .noTests : .passed
            }
            if line == "test result: FAILED" || goFailure.firstMatch(in: line, range: range) != nil { return .failed }
            if let match = go.firstMatch(in: line, range: range) {
                return match.range(at: 1).location == NSNotFound ? .passed : .noTests
            }
            if line == "Tests  no tests" || goNoTests.firstMatch(in: line, range: range) != nil { return .noTests }
            if let match = jest.firstMatch(in: line, range: range) ?? vitest.firstMatch(in: line, range: range) {
                let fields = groups(match, in: line)
                var passed = false
                for count in fields[0].split(whereSeparator: { $0 == "," || $0 == "|" }) {
                    let words = count.split(separator: " ")
                    guard let number = words.first.flatMap({ Int($0) }), number > 0 else { continue }
                    if words.last == "failed" { return .failed }
                    if words.last == "passed" { passed = true }
                }
                return passed && fields[1] != "0" ? .passed : .noTests
            }
            if let match = mocha.firstMatch(in: line, range: range) {
                let fields = groups(match, in: line)
                if fields[0] == "0" { return .noTests }
                return fields[1] == "failing" ? .failed : .passed
            }
            return nil
        }

        /// A command can report more than one suite or package. A failed summary
        /// always wins. A zero-count report at exit status zero proves nothing.
        private static func commonTestVerdict(output: String, status: Int) -> TestVerdict? {
            var verdict: TestVerdict?
            for summary in ProjectTestSummaryParser.pythonSummaries(output) {
                if status != 0 || summary.passed < summary.executed { return .failed }
                if summary.passed > 0 { verdict = .passed }
                else if verdict == nil { verdict = .noTests }
            }
            var sawVitest = false
            var vitestErrors = false
            for raw in output.split(whereSeparator: \.isNewline) {
                let line = raw.trimmingCharacters(in: .whitespaces)
                if let summary = commonSummary(line) {
                    if status != 0 || summary == .failed { return .failed }
                    if summary == .passed || verdict == nil { verdict = summary }
                    if line.hasPrefix("Tests ") { sawVitest = true }
                } else if (line.hasPrefix("Errors ") || line.hasPrefix("Type Errors ")),
                          line.range(of: #"^(?:Errors[ \t]+[1-9][0-9]* errors?|Type Errors[ \t]+[1-9][0-9]* failed)$"#,
                                     options: .regularExpression) != nil {
                    vitestErrors = true
                }
            }
            return sawVitest && vitestErrors ? .failed : verdict
        }

        static func commonTestVerdict(_ content: String) -> TestVerdict? {
            guard let (status, output) = statusAndOutput(content) else { return nil }
            return commonTestVerdict(output: output, status: status)
        }

        /// Saved tool results can put a header before the terminal status line.
        private static func statusAndOutput(_ content: String) -> (Int, String)? {
            guard let range = content.range(of: #"(?m)^\[exit status -?[0-9]+\](?=[ \t]|$)"#, options: .regularExpression),
                  let status = Int(content[range].dropFirst("[exit status ".count).dropLast()) else { return nil }
            var output = String(content[range.upperBound...].drop(while: { $0 == " " || $0 == "\t" }))
            if output.contains("\u{1B}") {
                output = output.replacingOccurrences(of: #"\x1B\[[0-?]*[ -/]*[@-~]"#, with: "", options: .regularExpression)
            }
            return (status, output)
        }
    }

    enum AgentCompletionGate {
        static let maximumCorrectionsPerProgressState = 2

        /// Ending generation is separate from confirming the requested work.
        /// Assess again at the durable finish boundary, including callers that
        /// never passed through the text review. Saved uncertainty is replaced
        /// by the evidence for the current workspace, rather than carried over.
        static func finish(
            answer: String?,
            state: inout AgentState,
            includeActionClaims: Bool = true,
            delegatedVisibleTools: Set<String>? = nil
        ) {
            state.finalAnswer = answer
            let nativeApp = state.toolCapabilityManifestStorage?.computerApp != nil
            state.unconfirmedAtFinishStorage = unconfirmedKeys(assess(
                text: answer ?? "",
                state: finishEvidenceState(state, includeTaskRequirements: includeActionClaims),
                includeActionClaims: includeActionClaims && !nativeApp,
                requiresComputerObservation: !nativeApp
            ), state: state, delegatedVisibleTools: delegatedVisibleTools)
            state.stopReason = .success
            state.transition(to: .finished, summary: "Agent turn finished")
        }

        /// Build276 removed execution requirements from ordinary runs. Infer
        /// them only in this diagnostic copy, after generation has ended; the
        /// live task gains no gate, tool authority or continuation instruction.
        static func finishEvidenceState(_ state: AgentState, includeTaskRequirements: Bool = true) -> AgentState {
            // A granted native application has no project-tool or filesystem
            // authority. Its successful actions and live observations must not
            // be assessed as missing workspace writes, builds or test receipts.
            guard includeTaskRequirements,
                  state.toolCapabilityManifestStorage?.computerApp == nil else { return state }
            guard !suppressesWorkspaceInference(state) else { return storedRequirementsOnly(state) }
            var evidence = state
            let artifacts = requiredArtifacts(for: state.task)
            var inferred = requirements(for: state.task)
            if usedMCPAction(state), state.requiredArtifactPaths.isEmpty,
               state.requiredArtifactPathsOverflowStorage != true,
               artifacts.paths.isEmpty, !artifacts.hasBundleOutput {
                inferred.remove(.workspaceMutation)
            }
            evidence.completionRequirements.formUnion(inferred)
            if evidence.requiredArtifactPaths.isEmpty {
                evidence.requiredArtifactPathsStorage = artifacts.paths
                evidence.requiredArtifactPathsOverflowStorage = artifacts.overflow
            }
            return evidence
        }

        static func suppressesWorkspaceInference(_ state: AgentState) -> Bool {
            guard let manifest = state.toolCapabilityManifestStorage, manifest.computerApp == nil else { return false }
            return !manifest.registeredDefinitions.contains {
                $0.permission == .workspaceMutation || $0.permission == .processExecution
            }
        }

        private static func storedRequirementsOnly(_ state: AgentState) -> AgentState {
            // The legacy getter infers requirements from the task when storage is absent.
            guard state.completionRequirementsStorage == nil else { return state }
            var evidence = state
            evidence.completionRequirementsStorage = []
            return evidence
        }

        private static func usedMCPAction(_ state: AgentState) -> Bool {
            state.toolCapabilityManifestStorage != nil && state.hasSuccessfulMCPActionStorage == true
        }

        static func unconfirmedPhrase(_ key: String) -> String {
            switch key {
            case "files": String(localized: "required files not confirmed")
            case "build": String(localized: "current build not confirmed")
            case "test": String(localized: "current tests not confirmed")
            case "actions": String(localized: "no requested action was taken")
            default: String(localized: "required checks not confirmed")
            }
        }

        static func unconfirmedMessage(_ keys: [String]) -> String {
            String(localized: "Incomplete") + " · "
                + keys.map(unconfirmedPhrase).joined(separator: ", ")
        }

        /// The finish line is a diagnostic, not a gate. Receipts are bound to
        /// the exact workspace revision, so a README, .gitignore or app bundle
        /// written after a passing run would otherwise report tests or the
        /// build as missing. Only the latest run of each kind counts: a later
        /// failure keeps the warning.
        static func unconfirmedKeys(_ assessment: Assessment, state: AgentState,
                                    delegatedVisibleTools: Set<String>? = nil) -> [String]? {
            var keys = unconfirmedKeys(assessment) ?? []
            let visibleNames = state.toolCapabilityManifestStorage?.modelVisibleToolNames
                ?? delegatedVisibleTools?.sorted() ?? []
            if !visibleNames.isEmpty, lacksRequestedToolEvidence(state, visibleNames: visibleNames) {
                keys.append("actions")
            }
            guard keys.contains("test") || keys.contains("build") else { return keys.isEmpty ? nil : keys }
            // Typed receipts plus plain terminal runs such as `swift test`,
            // `swift build` and `xcodebuild`, classified by exit status and output.
            func latestSucceeded(_ requirement: CompletionRequirement) -> Bool {
                var runs: [(at: Date, passed: Bool)] = state.verificationReceipts
                    .filter { $0.requirement == requirement && $0.projectCommandReceipt != nil }
                    .map { ($0.recordedAt, $0.succeeded && $0.projectCommandReceipt?.verificationSucceeded == true) }
                let action = requirement == .test ? "test" : "build"
                if let failedAt = state.failedVerificationAtStorage?[action] { runs.append((failedAt, false)) }
                for result in state.toolHistory {
                    if let receipt = result.projectCommandReceiptStorage, receipt.action == action {
                        runs.append((result.finishedAt, result.succeeded && receipt.verificationSucceeded))
                    } else if result.toolName == TerminalToolbox.toolName,
                              let outcome = TerminalVerificationOutput.classify(result.content), outcome.kind == requirement {
                        runs.append((result.finishedAt, outcome.passed))
                    }
                }
                guard let latest = runs.max(by: { $0.at < $1.at }), latest.passed else { return false }
                // Source edits after that run, by a tool or any other way, still need a new one.
                if state.mutationReceipts.contains(where: {
                    $0.committedAt > latest.at && isSourcePath($0.relativePath)
                }) { return false }
                guard let root = state.workspaceRootPathStorage else { return true }
                return !sourceChanged(under: URL(fileURLWithPath: root, isDirectory: true), after: latest.at)
            }
            let testPassed = latestSucceeded(.test)
            if testPassed { keys.removeAll { $0 == "test" } }
            // A passing test run compiled the code it tested.
            if testPassed || latestSucceeded(.build) { keys.removeAll { $0 == "build" } }
            return keys.isEmpty ? nil : keys
        }

        static func isToolWork(_ result: ToolResult, state: AgentState) -> Bool {
            if let operation = state.computerOperation(for: result.toolName) { return operation == .mutation }
            // Scheduling or cancelling changes the chat's schedule without a workspace permission.
            if changesSchedule(result.toolName) { return true }
            if result.projectWorkspaceEffect == .changed || result.projectCommandReceipt != nil { return true }
            let permission = state.toolCapabilityManifestStorage?.registeredDefinitions
                .first { $0.name == result.toolName }?.permission
            if state.toolCapabilityManifestStorage == nil, !result.toolName.hasPrefix("mcp__") {
                return AgentActionPromisePolicy.startsWork(result.toolName)
            }
            return permission == .workspaceMutation || permission == .destructive || permission == .processExecution
        }

        private static func changesSchedule(_ toolName: String) -> Bool {
            [ScheduledTaskToolProvider.scheduleToolName, ScheduledTaskToolProvider.cancelToolName].contains(toolName)
        }

        /// A tool that only reads: a named one is satisfied by other work.
        /// An MCP tool whose hint is unknown counts as one.
        private static func isReadOnlyTool(_ name: String, state: AgentState) -> Bool {
            guard let permission = state.toolCapabilityManifestStorage?.registeredDefinitions
                .first(where: { $0.name == name })?.permission else {
                return AgentActionPromisePolicy.observationToolNames.contains(name)
            }
            if permission == .networkAccess { return state.readOnlyMCPToolNamesStorage?.contains(name) ?? true }
            return permission == .readOnly && !changesSchedule(name)
        }

        static func hasSuccessfulToolWork(_ state: AgentState) -> Bool {
            state.hasSuccessfulToolWorkStorage == true || state.hasSuccessfulMCPActionStorage == true
                || state.mutationReceipts.contains(where: \.changedContents)
                || state.toolHistory.contains { result in
                    result.outcomeKindStorage == .succeeded && result.providerWasInvokedStorage == true
                        && result.error == nil && !result.isToolPresentationOnly && isToolWork(result, state: state)
                }
        }

        static func hasPendingToolWork(_ state: AgentState, visibleTools: Set<String>) -> Bool {
            guard !visibleTools.isEmpty else { return false }
            if state.taskContract != nil,
               !assess(text: "", state: state, includeActionClaims: false, requiresComputerObservation: false)
                .remainingWork.isEmpty { return true }
            return lacksRequestedToolEvidence(state, visibleNames: visibleTools.sorted())
        }

        static func requestsToolWork(_ task: String, visibleTools: Set<String>) -> Bool {
            let request = WorkspaceMutationIntentPolicy.splitTaskBoardRequest(task)
            return request.requestsBoard || !requirements(for: request.otherWork).isEmpty
                || WorkspaceMutationIntentPolicy.requestsToolAction(request.otherWork, visibleNames: visibleTools.sorted())
        }

        private static func lacksRequestedToolEvidence(_ state: AgentState, visibleNames: [String]) -> Bool {
            let task = WorkspaceMutationIntentPolicy.splitTaskBoardRequest(state.task)
            if task.requestsBoard, visibleNames.contains(AgentPlanning.toolName),
               state.successfulToolNamesStorage?.contains(AgentPlanning.toolName) != true,
               !state.toolHistory.contains(where: {
                   $0.toolName == AgentPlanning.toolName && $0.outcomeKindStorage == .succeeded
                       && $0.providerWasInvokedStorage == true && $0.error == nil
               }) { return true }
            let isNativeComputer = state.toolCapabilityManifestStorage?.computerApp != nil
            let required = isNativeComputer ? [] : requirements(for: task.otherWork)
            let needsNativeAction = isNativeComputer && WorkspaceMutationIntentPolicy.requestsComputerAction(task.otherWork)
            // "Open Calendar and tell me …": a successful observation does it.
            let needsNativeObservation = isNativeComputer && !needsNativeAction
                && WorkspaceMutationIntentPolicy.requestsComputerObservation(task.otherWork)
            guard needsNativeAction || needsNativeObservation || !required.isEmpty
                    || WorkspaceMutationIntentPolicy.requestsToolAction(task.otherWork, visibleNames: visibleNames)
            else { return false }
            let successfulHistory = state.toolHistory.filter {
                $0.succeeded && !$0.isToolPresentationOnly && $0.toolName != AgentPlanning.toolName
            }
            let successes = (state.successfulToolNamesStorage ?? []).union(successfulHistory.map(\.toolName))
            let targets = WorkspaceMutationIntentPolicy.invocationTargets(in: task.otherWork, visibleNames: visibleNames).compactMap { target in
                let matches = visibleNames.filter { WorkspaceMutationIntentPolicy.matchesToolName($0, target: target) }
                return matches.count == 1 ? matches.first : nil
            }
            if usedMCPAction(state) || state.hasSuccessfulToolWorkStorage == true
                || state.terminalChangedWorkspaceStorage == true
                || state.mutationReceipts.contains(where: \.changedContents)
                || successfulHistory.contains(where: { isToolWork($0, state: state) }) {
                // Other work does not stand in for a named tool that changes something.
                return targets.contains { !successes.contains($0) && !isReadOnlyTool($0, state: state) }
            }
            guard required.isEmpty, !needsNativeAction else { return true }
            if needsNativeObservation {
                return !successes.contains { state.computerOperation(for: $0) == .observation }
            }
            if !targets.isEmpty {
                // Each named tool, and each action asked after one, needs its own evidence.
                return !targets.allSatisfy(successes.contains)
                    || WorkspaceMutationIntentPolicy.requestsActionAfterNamedTool(task.otherWork, visibleNames: visibleNames)
            }
            return (state.successfulGenerationProgressStorage ?? 0) == 0 && successfulHistory.isEmpty
        }

        /// Bounded scan for source files written after `date`; build outputs,
        /// app bundles and hidden folders are skipped.
        static func sourceChanged(under root: URL, after date: Date, limit: Int = 20_000) -> Bool {
            let keys: [URLResourceKey] = [.contentModificationDateKey, .isDirectoryKey]
            guard let items = FileManager.default.enumerator(at: root, includingPropertiesForKeys: keys,
                options: [.skipsHiddenFiles, .skipsPackageDescendants]) else { return false }
            var seen = 0
            for case let url as URL in items {
                seen += 1
                if seen > limit { return false }
                let values = try? url.resourceValues(forKeys: Set(keys))
                if values?.isDirectory == true {
                    if WorkspacePathPolicy.defaultExcludedDirectoryNames.contains(url.lastPathComponent)
                        || url.pathExtension == "app" { items.skipDescendants() }
                    continue
                }
                let relative = String(url.path.dropFirst(root.path.count)).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
                if isSourcePath(relative), let modified = values?.contentModificationDate, modified > date { return true }
            }
            return false
        }

        /// Files that change what a build or test run compiled. Docs, ignore
        /// files, scripts and generated bundles do not invalidate a passing run.
        static func isSourcePath(_ path: String) -> Bool {
            let name = (path as NSString).lastPathComponent
            if ["Package.swift", "project.yml", "CMakeLists.txt", "Makefile"].contains(name) { return true }
            if path.contains(".xcodeproj/") || path.contains(".xcworkspace/") { return true }
            if path.split(separator: "/").contains(where: { $0.hasSuffix(".app") }) { return false }
            let sourceExtensions: Set<String> = ["swift", "m", "mm", "h", "c", "cc", "cpp", "hpp", "metal",
                "py", "js", "jsx", "ts", "tsx", "rs", "go", "java", "kt", "cs", "rb", "php", "xcstrings", "strings", "storyboard", "xib", "entitlements"]
            return sourceExtensions.contains((name as NSString).pathExtension.lowercased())
        }

        /// Short keys for the finish line: what the app could not confirm.
        static func unconfirmedKeys(_ assessment: Assessment) -> [String]? {
            guard !assessment.remainingWork.isEmpty else { return nil }
            let missing = assessment.unconfirmedRequirements
            var keys: [String] = []
            if !missing.isDisjoint(with: [.workspaceMutation, .expectedFileContent]) { keys.append("files") }
            if missing.contains(.build) || missing.contains(.legacyBuildOrTest) { keys.append("build") }
            if missing.contains(.test) { keys.append("test") }
            if assessment.hasUnconfirmedChecks
                || !missing.subtracting([.workspaceMutation, .expectedFileContent, .build, .legacyBuildOrTest, .test]).isEmpty {
                keys.append("checks")
            }
            return keys.isEmpty ? ["checks"] : keys
        }
        static let maximumPostVerificationFinalizations = 1
        static let postVerificationFinalizationPrompt = """
            The requested tool call was not executed because the action budget is exhausted. Canonical durable state already confirms every required mutation and verification with successful tool results. Tools are now disabled. Give the user one short final answer based only on verified results. Do not claim any additional action.
            """

        struct Assessment: Equatable, Sendable {
            let requiredRequirements: Set<CompletionRequirement>
            let verifiedRequirements: Set<CompletionRequirement>
            /// Includes implicit current-code checks and unsupported final
            /// action claims, without widening the frozen task's authority.
            let unconfirmedRequirements: Set<CompletionRequirement>
            let hasUnconfirmedChecks: Bool
            let remainingWork: [String]
            let progressSignature: String
        }

        static let mutationTools: Set<String> = [
            "write_file", "edit_file", "replace_file_lines", "patch",
            "git_add", "git_commit", "git_restore",
        ]

        /// A negated governing verb applies to the directive that follows even
        /// when the negation is not immediately adjacent to that directive.
        /// Looking back only from `implement`/`build`/`test` misses ordinary
        /// sentences such as "I do not want you to implement this" because the
        /// intervening `want you to` consumes the local look-back window.
        private static func hasNegativeDirectiveControl(in value: String) -> Bool {
            let normalized = value.replacingOccurrences(of: "’", with: "'")
            let tokens = normalized.split(whereSeparator: {
                !$0.isLetter && !$0.isNumber && $0 != "_" && $0 != "'"
            }).map(String.init)
            let negativeWords: Set<String> = [
                "not", "never", "don't", "dont",
            ]
            for index in tokens.indices {
                let control = tokens[index]
                guard control == "want"
                        || control == "need"
                        || control == "expect"
                        || control.hasPrefix("ask"),
                      index + 2 < tokens.endIndex,
                      tokens[index + 1] == "you",
                      tokens[index + 2] == "to"
                else { continue }
                let preceding = tokens[max(tokens.startIndex, index - 6)..<index]
                if preceding.indices.contains(where: { negativeIndex in
                    let word = preceding[negativeIndex]
                    guard negativeWords.contains(word) else { return false }
                    let next = preceding.index(after: negativeIndex)
                    return next == preceding.endIndex || preceding[next] != "only"
                }) {
                    return true
                }
            }
            return false
        }

        /// Distinguishes an instruction to change the workspace from a question
        /// that merely names a possible change. Mutation authority must come
        /// from an executable directive, not from a stem such as `созда` or
        /// `реализ` appearing anywhere in the prompt. In particular, questions
        /// like "what should I create?" and an explicit "do not create
        /// anything" are read-only even though they contain the same verbs as
        /// real implementation requests.
        private enum WorkspaceMutationIntentPolicy {
            private static let russianImperatives: Set<String> = [
                "добавь", "добавьте", "заверши", "завершите", "измени",
                "измените", "исправь", "исправьте", "мигрируй",
                "мигрируйте", "обнови", "обновите", "отрефактори",
                "отрефакторьте", "отредактируй", "отредактируйте",
                "почини", "почините", "реализуй", "реализуйте", "удали",
                "удалите", "внеси", "внесите", "доделай", "доделайте",
                "допиши", "допишите", "перепиши", "перепишите",
                "переделай", "переделайте", "вынеси", "вынесите",
            ]

            private static let englishDirectiveVerbs: Set<String> = [
                "add", "change", "delete", "edit", "fix", "implement",
                "migrate", "patch", "refactor", "remove", "update",
            ]

            private static let collaborativeDirectives = [
                "давай добавим", "давай изменим", "давай исправим",
                "давай починим", "давай реализуем", "давай сделаем этап",
                "давайте добавим", "давайте изменим", "давайте исправим",
                "давайте починим", "давайте реализуем",
                "давайте сделаем этап",
                "let's add", "let's change", "let's edit", "let's fix",
                "let's implement", "let's patch", "let's refactor",
                "let's remove", "let's update",
            ]

            /// Creation verbs need an artifact object. This recognizes direct
            /// coding commands such as "Create a SwiftUI view" while keeping
            /// response-only requests such as "Create an explanation" and
            /// "Write a summary" outside workspace-mutation authority.
            private static let artifactCreationPrefixes = [
                "создать ", "создай ", "создайте ", "сделай ",
                "сделайте ", "написать ", "напиши ", "напишите ",
                "покрой ", "покройте ",
                "давай создадим ", "давайте создадим ", "давай сделаем ",
                "давайте сделаем ", "create ", "write ", "make ", "generate ",
                "let's create ", "let's write ",
            ]

            private static let artifactObjectStems = [
                "api", "app", "button", "class", "code", "component",
                "directory", "folder", "file", "function", "game", "interface", "library",
                "method", "model", "module", "package", "program",
                "project", "screen", "script", "service", "swiftui",
                "test", "ui", "utility", "view", "website", "widget",
                "библиотек", "виджет", "игр", "интерфейс", "класс",
                "кноп", "код", "компонент", "метод", "модел", "модул",
                "пакет", "приложен", "программ", "проект", "сайт",
                "каталог", "папк", "сервис", "скрипт", "тест", "утилит", "файл", "функц",
                "экран",
            ]

            private static let responseObjectStems = [
                "advice", "analysis", "answer", "explanation", "idea",
                "overview", "recommendation", "report", "summary",
                "анализ", "иде", "обзор", "объяснен", "описан", "ответ",
                "отчет", "отчёт", "рекомендац", "резюме",
            ]

            /// Infinitive/task-list shorthand is common in coding prompts, but
            /// `create`/`write` remain object-specific so "create an
            /// explanation" and "write a summary" stay read-only.
            private static let directivePrefixes = [
                "добавить ", "завершить ", "изменить ", "исправить ",
                "мигрировать ", "обновить ", "отрефакторить ",
                "отредактировать ", "починить ", "реализовать ", "удалить ",
                "внести ", "создать файл", "создать класс", "создать модуль",
                "создать приложение", "создать проект", "add ", "change ",
                "delete ", "edit ", "fix ", "implement ", "migrate ",
                "patch ", "refactor ", "remove ", "update ",
                "create a file", "create the file", "write a file",
                "write the file", "write_file",
            ]

            private static let assignmentCues = [
                "ваша задача", "твоя задача", "задача:", "задача —",
                "your task is", "the task is",
            ]

            private static let assignmentNegations = [
                "не ", "ничего не ", "not ", "do not ", "don't ",
            ]

            private static let directiveIntroducers = [
                "можете ", "можешь ", "необходимо ", "нужно ",
                "пожалуйста ", "требуется ", "please ", "can you ",
                "could you ", "would you ",
            ]

            private static let collaborativeIntroducers = directiveIntroducers + [
                "also ", "now ", "then ", "а ", "и ", "затем ", "теперь ",
            ]

            static func requiresMutation(_ normalized: String) -> Bool {
                if clauses(in: normalized).contains(where: { clause in
                    guard !hasInheritedNegation(clause),
                          !isResponseCreation(clause.trimmingCharacters(in: directiveLeadingCharacters)) else { return false }
                    let tokens = words(in: clause)
                    return tokens.indices.contains(where: { index in
                        russianImperatives.contains(tokens[index])
                            && !isNegated(index: index, in: tokens)
                    })
                        || containsCollaborativeDirective(in: clause)
                        || containsEnglishDirective(in: tokens)
                        || clauseIsDirective(clause)
                }) {
                    return true
                }

                return assignmentCues.contains { cue in
                    guard let range = normalized.range(of: cue) else {
                        return false
                    }
                    var suffix = normalized[range.upperBound...]
                        .trimmingCharacters(in: directiveLeadingCharacters)
                    guard !assignmentNegations.contains(where: suffix.hasPrefix)
                    else { return false }
                    if suffix.hasPrefix("to ") {
                        suffix.removeFirst(3)
                    }
                    return directivePrefixes.contains(where: suffix.hasPrefix)
                        || clauseCreatesArtifact(suffix)
                }
            }

            static func requestsToolAction(_ task: String, visibleNames: [String]) -> Bool {
                toolCommandEntries(in: task).contains { entry in
                    if invocationTarget(entry.text, visibleNames: visibleNames) != nil { return true }
                    if followingParts(of: entry.text).contains(where: { namesVisibleTool($0, visibleNames: visibleNames) }) {
                        return true
                    }
                    return requestsCreation(entry.text, polite: entry.polite)
                }
            }

            /// "Create …" asks for a tool call when its object is not prose. A
            /// polite question ("Can you create …?", «Можешь создать …?») asks
            /// for one only when it creates a workspace artifact or places the
            /// object in an app; otherwise the reply text is the deliverable.
            private static func requestsCreation(_ command: String, polite: Bool) -> Bool {
                guard let prefix = artifactCreationPrefixes.first(where: command.hasPrefix),
                      prefix == "create " || prefix.hasPrefix("созда"),
                      !isResponseCreation(command), command.count > prefix.count else { return false }
                return !polite || clauseCreatesArtifact(command) || placesInApp(command)
            }

            private static func placesInApp(_ command: String) -> Bool {
                command.range(
                    of: #"\b(?:in|into|on|to)\h+(?:(?:the|this|that|my|current|open|active|selected|new)\h+)*(?:scene|document|project|workspace|canvas|file|folder|repository|repo|app|application|spreadsheet|slide|layer|timeline|calendar|notes?)\b|(?:^|\h)(?:в|во|на)\h+(?:(?:текущ|открыт|эт|мо|нов|активн|выбранн)\p{L}*\h+)*(?:сцен|документ|проект|холст|файл|папк|репозитори|приложени|слайд|календар|заметк)\p{L}*"#,
                    options: .regularExpression) != nil
            }

            static func invocationTargets(in task: String, visibleNames: [String]) -> [String] {
                toolCommands(in: task).flatMap { command in
                    [invocationTarget(command, visibleNames: visibleNames)].compactMap { $0 }
                        + followingParts(of: command).compactMap { invocationTarget($0, visibleNames: visibleNames) }
                }
            }

            /// A command that names a tool and then asks for another action
            /// ("Call get_scene_info, then create a red cube").
            static func requestsActionAfterNamedTool(_ task: String, visibleNames: [String]) -> Bool {
                toolCommandEntries(in: task).contains { entry in
                    let parts = [entry.text] + followingParts(of: entry.text)
                    guard parts.contains(where: { namesVisibleTool($0, visibleNames: visibleNames) }) else { return false }
                    return parts.contains { part in
                        !namesVisibleTool(part, visibleNames: visibleNames)
                            && (requestsCreation(part, polite: entry.polite) || requiresMutation(part))
                    }
                }
            }

            private static func namesVisibleTool(_ command: String, visibleNames: [String]) -> Bool {
                guard let target = invocationTarget(command, visibleNames: visibleNames) else { return false }
                return visibleNames.contains { matchesToolName($0, target: target) }
            }

            /// The parts of a command after "then", "and" or a comma, each read
            /// as a command of its own.
            private static func followingParts(of command: String) -> [String] {
                command.replacingOccurrences(
                    of: #"(?:\h*,\h*|\h+)(?:(?:and|и|а)\h+)?(?:then|after\h+that|затем|потом|после\h+этого)\h+|\h*,\h*|\h+(?:and|и)\h+"#,
                    with: "\u{1F}", options: .regularExpression)
                    .components(separatedBy: "\u{1F}").dropFirst().compactMap(toolCommand)
            }

            static func matchesToolName(_ name: String, target: String) -> Bool {
                let name = name.lowercased()
                return name == target || (name.hasPrefix("mcp__") && name.components(separatedBy: "__").last == target)
            }

            private static func toolCommands(in task: String) -> [String] {
                toolCommandEntries(in: task).map(\.text)
            }

            /// Commands with whether each was asked politely: a modal form
            /// ("can you", «можешь») or a clause that ends with a question mark.
            private static func toolCommandEntries(in task: String) -> [(text: String, polite: Bool)] {
                let normalized = AgentTaskContractResolver.authorityText(from: task).lowercased()
                let segments = normalized.components(separatedBy: "?")
                return segments.indices.flatMap { index -> [(text: String, polite: Bool)] in
                    let parts = clauses(in: segments[index])
                    let asked = index < segments.index(before: segments.endIndex)
                        ? parts.lastIndex { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty } : nil
                    return parts.indices.compactMap { part in
                        toolCommandParts(parts[part]).map { (text: $0.command, polite: $0.modal || part == asked) }
                    }
                }
            }

            private static func toolCommand(_ directive: String) -> String? {
                toolCommandParts(directive)?.command
            }

            private static func toolCommandParts(_ directive: String) -> (command: String, modal: Bool)? {
                let softeners = #"^(?:(?:please|then|now|also|пожалуйста|затем|теперь)[\h,:]+)*"#
                var command = directive.trimmingCharacters(in: directiveLeadingCharacters)
                    .replacingOccurrences(of: softeners, with: "", options: .regularExpression)
                let mind = command.range(of: #"^would\h+you\h+mind[\h,]+"#, options: .regularExpression)
                let modal = mind ?? command.range(
                    of: #"^(?:(?:can|could|would|will)\h+you|(?:не\h+)?могли\h+бы\h+вы|(?:можете|можешь)(?:\h+ли)?(?:\h+(?:вы|ты))?)[\h,]+"#,
                    options: .regularExpression)
                if let modal {
                    command.removeSubrange(modal)
                    command = command.replacingOccurrences(of: softeners, with: "", options: .regularExpression)
                }
                if mind != nil, let verb = words(in: command).first,
                   let base = ["calling": "call", "invoking": "invoke", "running": "run", "executing": "execute",
                               "clicking": "click", "pressing": "press", "typing": "type", "scrolling": "scroll",
                               "dragging": "drag", "selecting": "select"][verb], command.hasPrefix(verb) {
                    command = base + String(command.dropFirst(verb.count))
                }
                return hasInheritedNegation(command) ? nil : (command, modal != nil)
            }

            static func requestsComputerAction(_ task: String) -> Bool {
                toolCommands(in: task).contains { command in
                    command.range(
                        of: #"^(?:click|tap|press|type|enter|scroll|drag|select|paste|toggle|choose|open|close|(?:кликни|щёлкни|щелкни|нажми|введи|набери|прокрути|перетащи|выбери|вставь|переключи|открой|закрой)(?:те)?)\h+\S"#,
                        options: .regularExpression) != nil && !hasReplyScope(command) && !isComputerObservation(command)
                }
            }

            static func requestsComputerObservation(_ task: String) -> Bool {
                toolCommands(in: task).contains(where: isComputerObservation)
            }

            private static let replyRequest = #"(?:,|\h+(?:and|then|и|а|затем|потом))\h+(?:(?:then|and|затем|потом)\h+)?(?:tell|say|read|show|list|describe|summari[sz]e|report|let\h+me\h+know|(?:скажи|расскажи|прочитай|прочти|покажи|перечисли|опиши|сообщи|назови|ответь)(?:те)?)\b"#

            private static let changeRequest = #"(?:,|\h+(?:and|then|и|а|затем|потом))\h+(?:(?:then|and|затем|потом)\h+)?(?:click|tap|press|type|enter|scroll|drag|paste|toggle|close|delete|remove|create|add|write|send|move|rename|edit|set|change|save|(?:кликни|щёлкни|щелкни|нажми|введи|набери|прокрути|перетащи|вставь|переключи|закрой|удали|создай|добавь|напиши|отправь|перемести|переименуй|измени|сохрани)(?:те)?)\b"#

            /// The command only opens, selects or chooses what to look at and
            /// then asks for a reply ("Open Calendar and tell me …"): a
            /// successful observation of the granted app does it. A change
            /// asked before or after the reply still needs an action.
            private static func isComputerObservation(_ command: String) -> Bool {
                guard let verb = command.range(of: #"^(?:open|select|choose|открой|выбери)(?:те)?\h+\S"#,
                                               options: .regularExpression),
                      let reply = command.range(of: replyRequest, options: .regularExpression,
                                                range: verb.upperBound..<command.endIndex)
                else { return false }
                let lead = command[command.startIndex..<reply.lowerBound]
                guard lead.range(of: #",|\h(?:and|then|и|а|затем|потом)\h"#, options: .regularExpression) == nil
                else { return false }
                return command[reply.upperBound...].range(of: changeRequest, options: .regularExpression) == nil
            }

            private static func invocationTarget(_ command: String, visibleNames: [String]) -> String? {
                guard let verb = command.range(of: #"^(?:call|invoke|run|execute|вызов(?:и|ите)|вызвать|выполн(?:и|ите|ить)|запуст(?:и|ите|ить))\h+"#,
                                               options: .regularExpression) else { return nil }
                let object = command[verb.upperBound...]
                guard let identifier = object.range(of: #"^`?[\p{L}\p{N}_-]+`?"#, options: .regularExpression)
                else { return nil }
                let target = object[identifier].trimmingCharacters(in: CharacterSet(charactersIn: "`"))
                guard command[verb].trimmingCharacters(in: .whitespaces) == "call" else { return target }
                let invocation = object.components(separatedBy: " and ").first ?? String(object)
                guard !hasReplyScope(invocation) else { return nil }
                // In a naming request the object is followed by its label. An
                // invocation has a tool as its object and may supply arguments.
                let argumentTail = #"(?=$|[(`?,]|\h+(?:again|now|once|twice|and|with|for|on|to|using|in)\b)"#
                let namedTool = target.contains("_") || visibleNames.contains { matchesToolName($0, target: target) }
                if namedTool, object[identifier.upperBound...].range(of: "^" + argumentTail, options: .regularExpression) != nil {
                    return target
                }
                let toolObject = #"^(?:[\p{L}\p{N}-]+\h+){0,5}(?:tool|command|function|endpoint|api)\b"#
                return object.range(of: toolObject + argumentTail, options: .regularExpression) != nil ? target : nil
            }

            static func isResponseCreation(_ command: String) -> Bool {
                guard let prefix = artifactCreationPrefixes.first(where: command.hasPrefix) else { return false }
                let object = String(command.dropFirst(prefix.count))
                if hasReplyScope(object) { return true }
                let boundary = object.range(of: #"\h+(?:about|and|containing|for|from|in|of|on|to|using|with|для|и|из|на|о|об|с|со|в)\h+"#,
                                            options: .regularExpression)
                let head = words(in: String(object[..<(boundary?.lowerBound ?? object.endIndex)]))
                return head.reversed().first { token in
                    isProseObject(token) || artifactObjectStems.contains(where: token.hasPrefix)
                }.map(isProseObject) ?? false
            }

            private static func isProseObject(_ word: String) -> Bool {
                (responseObjectStems + ["outline", "plan", "response", "checklist"]).contains {
                    word == $0 || word == $0 + "s" || ($0.first?.isASCII == false && word.hasPrefix($0))
                } || ["analyses", "summaries", "план", "плана", "планы"].contains(word)
            }

            private static let taskBoardCommandBoundary: String = {
                let creationVerbs = artifactCreationPrefixes.compactMap { $0.split(separator: " ").first.map(String.init) }
                let commands = englishDirectiveVerbs.union(russianImperatives).union(creationVerbs).union([
                    "build", "call", "compile", "execute", "invoke", "run", "save", "test", "verify",
                    "вызови", "выполни", "запусти", "проверь", "собери", "сохрани",
                ])
                return #"(?i)\h+(?:and|и)\h+(?=(?:"# + commands.sorted().joined(separator: "|") + #")\b)"#
            }()

            static func hasReplyScope(_ text: String) -> Bool {
                let reporting = text.range(of: #"\h+(?:and|и)\h+(?:describe|explain|report|summarize|tell|опиши(?:те)?|сообщи(?:те)?)\b"#,
                                           options: .regularExpression)
                return text[..<(reporting?.lowerBound ?? text.endIndex)].range(
                    of: #"\b(?:in|within|as)\h+(?:(?:this|your|the|next|current)\h+)*(?:reply|answer|response|message|chat)\b|\bв\h+(?:(?:этом|тво[её]м|вашем|следующем)\h+)*(?:ответе|сообщении|чате)\b"#,
                    options: .regularExpression) != nil
            }

            static func splitTaskBoardRequest(_ task: String) -> (requestsBoard: Bool, otherWork: String) {
                guard [AgentPlanning.toolName, "board", "доск"].contains(where: task.localizedCaseInsensitiveContains)
                else { return (false, task) }
                let authority = AgentTaskContractResolver.authorityText(from: task)
                let separated = authority.replacingOccurrences(
                    of: taskBoardCommandBoundary, with: ".", options: .regularExpression)
                var requestsBoard = false
                let otherWork = clauses(in: separated).filter { clause in
                    guard let command = toolCommand(clause.lowercased()) else { return true }
                    let planTool = AgentPlanning.toolName
                    let namesTool = invocationTarget(command, visibleNames: [planTool]) == planTool
                    let namesBoard = command.range(
                        of: #"^(?:(?:update|edit|replace|clear)\h+(?:the\h+)?task\h+board\b|(?:add|put|save|create|write|record)\h+.+?\h+(?:to|on|in)\h+(?:the\h+)?task\h+board\b|(?:добавь(?:те)?|внеси(?:те)?|сохрани(?:те)?|создай(?:те)?)\h+.+?\h+(?:в|на)\h+доск[ауе]\h+задач\b|(?:обнови(?:те)?|очисти(?:те)?)\h+доску\h+задач\b)"#,
                        options: .regularExpression) != nil
                    guard namesTool || namesBoard else { return true }
                    requestsBoard = true
                    return false
                }
                return (requestsBoard, requestsBoard ? otherWork.joined(separator: ".") : task)
            }

            private static let directiveLeadingCharacters = CharacterSet
                .whitespacesAndNewlines
                .union(CharacterSet(charactersIn: "-—:,.()[]0123456789"))

            private static func words(in value: String) -> [String] {
                value.split(whereSeparator: {
                    !$0.isLetter && !$0.isNumber && $0 != "_" && $0 != "'"
                }).map(String.init)
            }

            private static func isNegated(index: Int, in tokens: [String]) -> Bool {
                guard index > 0 else { return false }
                let preceding = tokens[max(0, index - 3)..<index]
                return preceding.contains("не")
                    || preceding.contains("not")
                    || preceding.contains("never")
                    || preceding.contains("don't")
            }

            private static func containsEnglishDirective(
                in tokens: [String]
            ) -> Bool {
                for index in tokens.indices
                where englishDirectiveVerbs.contains(tokens[index])
                    && !isNegated(index: index, in: tokens) {
                    if index == tokens.startIndex { return true }
                    let previous = tokens[index - 1]
                    if ["and", "please", "then"].contains(previous) {
                        return true
                    }
                    if index >= 2,
                       ["can", "could", "would"].contains(tokens[index - 2]),
                       tokens[index - 1] == "you" {
                        return true
                    }
                    if index >= 3,
                       ["need", "want"].contains(tokens[index - 3]),
                       tokens[index - 2] == "you",
                       tokens[index - 1] == "to" {
                        return true
                    }
                }
                return false
            }

            /// Collaborative phrases grant authority only when they occupy the
            /// executable directive position. A phrase quoted inside an
            /// explanation or advice question is data, not an instruction.
            private static func containsCollaborativeDirective(
                in rawClause: String
            ) -> Bool {
                var clause = rawClause.trimmingCharacters(
                    in: directiveLeadingCharacters
                )
                var removedIntroducer = true
                while removedIntroducer {
                    removedIntroducer = false
                    if let introducer = collaborativeIntroducers.first(
                        where: clause.hasPrefix
                    ) {
                        clause.removeFirst(introducer.count)
                        clause = clause.trimmingCharacters(
                            in: directiveLeadingCharacters
                        )
                        removedIntroducer = true
                    }
                }
                return collaborativeDirectives.contains(where: clause.hasPrefix)
            }

            private static func clauses(in value: String) -> [String] {
                var scoped = value
                for boundary in [
                    " but ", " however ", " nevertheless ", " но ", " зато ",
                ] {
                    scoped = scoped.replacingOccurrences(of: boundary, with: "\n")
                }
                return scoped.components(separatedBy: CharacterSet(
                    charactersIn: ".!;\n"
                ))
            }

            private static func hasInheritedNegation(_ rawClause: String) -> Bool {
                var clause = rawClause.trimmingCharacters(
                    in: directiveLeadingCharacters
                )
                var removedIntroducer = true
                while removedIntroducer {
                    removedIntroducer = false
                    if let introducer = directiveIntroducers.first(
                        where: clause.hasPrefix
                    ) {
                        clause.removeFirst(introducer.count)
                        clause = clause.trimmingCharacters(
                            in: directiveLeadingCharacters
                        )
                        removedIntroducer = true
                    }
                }
                return [
                    "do not ", "don't ", "dont ", "never ",
                    "ничего не ", "не надо ", "не нужно ", "не ",
                ].contains(where: clause.hasPrefix)
                    || AgentCompletionGate.hasNegativeDirectiveControl(in: clause)
            }

            private static func clauseIsDirective(_ rawClause: String) -> Bool {
                var clause = rawClause.trimmingCharacters(
                    in: directiveLeadingCharacters
                )
                if let introducer = directiveIntroducers.first(
                    where: clause.hasPrefix
                ) {
                    clause.removeFirst(introducer.count)
                }
                guard !assignmentNegations.contains(where: clause.hasPrefix)
                else { return false }
                return directivePrefixes.contains(where: clause.hasPrefix)
                    || clauseCreatesArtifact(clause)
            }

            private static func clauseCreatesArtifact<S: StringProtocol>(
                _ clause: S
            ) -> Bool {
                guard let prefix = artifactCreationPrefixes.first(
                    where: clause.hasPrefix
                ) else { return false }
                let objectWords = words(in: String(clause.dropFirst(prefix.count)))
                let artifactIndex = objectWords.firstIndex(where: { word in
                    artifactObjectStems.contains(where: word.hasPrefix)
                })
                guard let artifactIndex else { return false }
                let responseIndex = objectWords.firstIndex(where: { word in
                    responseObjectStems.contains(where: word.hasPrefix)
                })
                return responseIndex.map { artifactIndex < $0 } ?? true
            }
        }

        /// Recognizes the literal object list of a positive creation request.
        /// It does not infer semantic contents, permission paths, or filenames
        /// from examples, repository text, quoted instructions, or resume input.
        static func requiredArtifacts(for task: String) -> (paths: [String], overflow: Bool, hasBundleOutput: Bool) {
            let authority = AgentTaskContractResolver.authorityText(from: task)
                .replacingOccurrences(of: #"\n\s*(?:[-*•]|\d+[.)])\s+"#,
                    with: " , ", options: .regularExpression)
                .replacingOccurrences(of: #"(?i)\s+(?:but|however|nevertheless|но|зато|mais|pero|aber)\s+"#,
                    with: "\n", options: .regularExpression)
            // A leading, explicit project-subdirectory instruction supplies
            // the base for bare output names in the following task. This is
            // diagnostic path resolution, never workspace/tool authority.
            let directoryPattern = #"(?i)^\s*work only (?:inside|in) (?:a |the )?(?:new )?(?:subdirectory|subfolder|directory|folder)\s+(?:`([^`\n]+)`|"([^"\n]+)"|([^\s"`]+?))(?=\s+of this (?:scratch )?project[.!]|[.!](?:\s|$))"#
            let directory: String? = {
                guard let expression = try? NSRegularExpression(pattern: directoryPattern),
                      let match = expression.firstMatch(in: authority, range: NSRange(authority.startIndex..., in: authority)),
                      let capture = (1...3).first(where: { match.range(at: $0).location != NSNotFound }),
                      let range = Range(match.range(at: capture), in: authority) else { return nil }
                let label = String(authority[range])
                return label.isEmpty || label.contains("\0") ? nil : label
            }()
            let creationPrefixes = [
                "create ", "write ", "make ", "generate ", "создать ", "создай ", "создайте ",
                "напиши ", "напишите ", "написать ", "сделай ", "сделайте ",
                "crée ", "créez ", "créer ", "écris ", "écrivez ",
                "erstelle ", "erstellen ", "schreibe ", "crea ", "cree ",
                "crear ", "escribe ", "crie ", "criar ", "escreva ",
                "scrivi ", "creare ", "створи ", "створіть ", "напиши ",
                "utwórz ", "stwórz ", "napisz ", "maak ", "schrijf ",
                "oluştur ", "yaz ", "skapa ", "skriv ", "opret ",
                "opprett ", "lag ", "luo ", "kirjoita ", "vytvoř ",
                "napiš ", "δημιούργησε ", "γράψε ", "creează ",
                "scrie ", "إنشاء ", "أنشئ ", "اكتب ",
                "创建", "建立", "新增", "作成", "생성", "만들어", "작성",
            ]
            let introducers = [
                "please ", "can you ", "could you ", "would you ",
                "let's ", "your task is to ", "your task is ",
                "пожалуйста ", "можешь ", "можете ", "нужно ",
                "необходимо ", "твоя задача — ", "твоя задача ",
                "давай ", "давайте ", "s'il vous plaît ", "s’il vous plaît ",
                "s'il te plaît ", "por favor ", "bitte ", "per favore ",
                "будь ласка ", "proszę ", "lütfen ", "请", "請",
            ]
            let responseObjects = [
                "explanation", "summary", "answer", "example", "advice",
                "объяснен", "резюме", "ответ", "пример", "совет", "описан",
                "explication", "résumé", "réponse", "exemple", "resumen",
                "explicación", "ejemplo", "erklärung", "zusammenfassung",
                "beispiel", "spiegazione", "esempio", "resumo", "exemplo",
            ]
            guard let filename = try? NSRegularExpression(pattern:
                #"`([^`\n]+)`|"([^"\n]+)"|((?:/?[\p{L}\p{N}_@+.-]+/)*[\p{L}\p{N}_@+-]+(?:\.[A-Za-z0-9_-]+)+|(?:/?[\p{L}\p{N}_@+.-]+/)*\.[A-Za-z0-9_-]+|(?:/?[\p{L}\p{N}_@+.-]+/)*(?i:Dockerfile|Makefile|README|LICENSE|NOTICE|COPYING|Gemfile|Procfile|Justfile)(?:(?![\p{L}\p{N}_.-])|(?=\.(?:\s|$))))"#),
                  let explicitFilename = try? NSRegularExpression(pattern: #"`([^`\n]+)`|"([^"\n]+)"|([/\p{L}\p{N}_@+.-]+)"#),
                  let coordinatedCreation = try? NSRegularExpression(pattern:
                #"(?i)(?:,\s*(?:and|и)\s+|\s+(?:and|и)\s+)(?=(?:create|write|make|generate|создай|создайте|создать|сделай|сделайте|напиши|напишите)\s)"#),
                  let quotedSpan = try? NSRegularExpression(pattern:
                #"`[^`\n]*`|"[^"\n]*"|«[^»\n]*»|“[^”\n]*”|(?<![\p{L}\p{N}])'[^'\n]*'(?![\p{L}\p{N}])"#),
                  let listJoin = try? NSRegularExpression(pattern:
                #"(?i)^\s*(?:[,、，]\s*(?:and|и|et|und|y|e|та|і|oraz|en|ve|och|og|ja|a|και|și|و|と|와|과)?|(?:and|и|et|und|y|e|та|і|oraz|en|ve|och|og|ja|a|και|și|و|と|와|과))\s*(?:also|также)?\s*(?:(?:the|a|le|les|un|une|file|files|fichier|fichiers|файл|файлы)\s+)*$"#)
            else { return ([], false, false) }
            // A dot inside Calculator.swift is not a sentence boundary.
            let lines = authority.replacingOccurrences(of: #"(?<=[.!?])\s+|[;\n]+"#,
                with: "\n", options: .regularExpression)
                .components(separatedBy: .newlines)
                .flatMap { rawLine -> [String] in
                    var prefix = rawLine.trimmingCharacters(in: .whitespacesAndNewlines
                        .union(CharacterSet(charactersIn: "-—:0123456789)")))
                    while let introducer = introducers.first(where: { prefix.lowercased().hasPrefix($0) }) {
                        prefix.removeFirst(introducer.count)
                        prefix = prefix.trimmingCharacters(in: .whitespaces)
                    }
                    let positiveCommands = creationPrefixes + [
                        "include ", "add ", "implement ", "build ", "test ", "run ", "repair ", "fix ",
                        "добавь ", "добавьте ", "реализуй ", "выполни ", "запусти ", "собери ",
                        "прогони ", "проверь ", "исправь ",
                    ]
                    guard positiveCommands.contains(where: prefix.lowercased().hasPrefix)
                    else { return [rawLine] }
                    // A coordinated positive creation command retains its own
                    // named outputs. Do not turn advice/questions or a leading
                    // negative command into new creation authority.
                    let source = rawLine as NSString
                    let range = NSRange(location: 0, length: source.length)
                    let quoted = quotedSpan.matches(in: rawLine, range: range).map(\.range)
                    var start = 0
                    var clauses: [String] = []
                    for match in coordinatedCreation.matches(in: rawLine, range: range) {
                        guard !quoted.contains(where: { NSIntersectionRange($0, match.range).length > 0 }) else { continue }
                        clauses.append(source.substring(with: NSRange(location: start, length: match.range.location - start)))
                        start = NSMaxRange(match.range)
                    }
                    clauses.append(source.substring(from: start))
                    return clauses
                }
            var paths: [String] = []
            var hasBundleOutput = false
            for rawLine in lines {
                var line = rawLine.trimmingCharacters(in: .whitespacesAndNewlines
                    .union(CharacterSet(charactersIn: "-—:0123456789)")))
                var stripping = true
                while stripping {
                    stripping = false
                    if let prefix = introducers.first(where: { line.lowercased().hasPrefix($0) }) {
                        line.removeFirst(prefix.count)
                        line = line.trimmingCharacters(in: .whitespaces)
                        stripping = true
                    }
                }
                guard !WorkspaceMutationIntentPolicy.hasReplyScope(line.lowercased()) else { continue }
                var object: String
                if let prefix = creationPrefixes.first(where: { line.lowercased().hasPrefix($0) }) {
                    object = String(line.dropFirst(prefix.count))
                } else if let suffix = line.range(of:
                    #"\s*(?:(?:というファイル)?を(?:新規)?作成してください|(?:파일)?(?:을|를)?\s*(?:만들어|생성해|작성해)\s*주세요)[.!。？！?]*$"#,
                    options: .regularExpression) {
                    // Japanese and Korean commonly put the direct object
                    // before a positive polite creation verb. Negative endings
                    // and advice/questions do not match this finite grammar.
                    object = String(line[..<suffix.lowerBound])
                    // Unicode letters also include the Japanese list particle
                    // と. Keep it out of the next unquoted filename only in this
                    // positive object-before-verb grammar. Quoted labels retain
                    // their exact bytes, including an embedded と.
                    if !object.contains("`"), !object.contains("\"") {
                        object = object.replacingOccurrences(of:
                            #"(\.[A-Za-z0-9_-]+)と"#,
                            with: "$1 , ", options: .regularExpression)
                    }
                } else { continue }
                let explicitPrefix = object.range(of:
                    #"(?i)^\s*(?:(?:a|an|the|le|la|les|un|une|el|los|ein|eine|die|der)\s+)?(?:(?:empty|blank|new|пустой|новый|пустые|новые)\s+)?(?:files?|файл(?:ы|а)?|fichiers?|archivos?|datei(?:en)?)\s+(?:(?:called|named|with (?:the )?name|с именем)\s+)?"#,
                    options: .regularExpression)
                let explicitName = explicitPrefix.map {
                    object[$0].range(of: #"(?i)\b(?:called|named|with (?:the )?name|с именем)\b"#,
                        options: .regularExpression) != nil
                } ?? false
                if let explicitPrefix { object = String(object[explicitPrefix.upperBound...]) }
                let matcher = explicitPrefix == nil ? filename : explicitFilename
                let matches = matcher.matches(in: object, range: NSRange(object.startIndex..., in: object))
                guard let first = matches.first, let firstRange = Range(first.range, in: object) else { continue }
                let objectPrefix = object[..<firstRange.lowerBound].lowercased()
                guard !responseObjects.contains(where: objectPrefix.contains) else { continue }
                guard objectPrefix.range(of:
                    #"^\s*(?:(?:a|an|the|le|la|un|une)\s+)?(?:directory|folder|каталог|папк|dossier|répertoire|ordner|carpeta|directorio|cartella|pasta)"#,
                    options: .regularExpression) == nil else { continue }
                var previousEnd: String.Index?
                for match in matches {
                    guard let fullRange = Range(match.range, in: object) else { break }
                    let quoteGroup = (1...2).first(where: { match.range(at: $0).location != NSNotFound })
                    let quoted = quoteGroup != nil
                    let capture = match.range(at: quoteGroup ?? 3)
                    guard let range = Range(capture, in: object) else { break }
                    var path = String(object[range])
                    if !quoted {
                        while path.hasSuffix(".") { path.removeLast() }
                    }
                    if !quoted, ["and", "и", "et", "und", "y", "e", "та", "і", "oraz", "en", "ve", "och", "og", "ja", "a", "και", "și", "و", "also", "также"]
                        .contains(path.lowercased()) { continue }
                    if !quoted, previousEnd != nil,
                       ["build", "test", "run", "compile", "execute", "launch",
                        "собери", "соберите", "собрать", "запусти", "запустите",
                        "запустить", "протестируй", "прогони"].contains(path.lowercased()) {
                        let suffix = object[fullRange.upperBound...]
                            .trimmingCharacters(in: .whitespacesAndNewlines)
                        let endsLiteral = suffix.isEmpty || suffix.range(of:
                            #"^[.!?。！？]+$"#, options: .regularExpression) != nil
                        let continuesLiteralList = suffix.range(of:
                            #"(?i)^(?:[,、，]|(?:and|и|et|und|y|e|та|і|oraz|en|ve|och|og|ja|a|και|și|و)\b)"#,
                            options: .regularExpression) != nil
                        // A following command has its own obligation. Its verb
                        // is not another filename in the creation object list.
                        // A terminal bare name or another explicit list item
                        // remains literal, as do quoted and first named labels.
                        if !endsLiteral && !continuesLiteralList { break }
                    }
                    if !quoted, previousEnd == nil, explicitPrefix != nil, !explicitName,
                       ["in", "for", "from", "with", "using", "under", "at", "within", "containing",
                        "that", "which", "whose", "to", "в", "для", "с", "со", "из", "pour", "dans", "avec"]
                        .contains(path.lowercased()) { break }
                    if quoted, explicitPrefix == nil, path.contains(where: \.isWhitespace),
                       !path.contains("/"), !path.contains(".") { continue }
                    if let previousEnd {
                        let separator = String(object[previousEnd..<fullRange.lowerBound])
                            .trimmingCharacters(in: .whitespacesAndNewlines
                                .union(CharacterSet(charactersIn: "\"“”«»'")))
                        guard listJoin.firstMatch(in: separator,
                            range: NSRange(separator.startIndex..., in: separator)) != nil else { break }
                    }
                    // Validation is about a bounded literal label only. The
                    // descriptor-backed verifier enforces the workspace root.
                    guard !path.isEmpty, !path.contains("\0"),
                          path.utf8.count <= WorkspacePathPolicy.maximumPathLabelBytes
                    else { break }
                    // Qualified/absolute labels retain their literal meaning.
                    // Never search the workspace for a matching basename or
                    // turn ../outside into an apparently in-root obligation.
                    if let directory, !path.contains("/") {
                        path = directory + "/" + path
                    }
                    // Keep named bundles in the frozen output list. Their
                    // verifier checks the plist and executable as a bundle,
                    // rather than treating the directory as a regular file.
                    if path.lowercased().hasSuffix(".app") {
                        hasBundleOutput = true
                    }
                    if !paths.contains(path) { paths.append(path) }
                    previousEnd = fullRange.upperBound
                }
            }
            return (Array(paths.prefix(AgentRequiredArtifactVerifier.maximumPaths)),
                    paths.count > AgentRequiredArtifactVerifier.maximumPaths, hasBundleOutput)
        }

        static func requirements(for task: String) -> Set<CompletionRequirement> {
            let task = WorkspaceMutationIntentPolicy.splitTaskBoardRequest(task).otherWork
            let normalized = AgentTaskContractResolver.authorityText(from: task)
                .lowercased()
            var requirements: Set<CompletionRequirement> = []
            // Build/test nouns describe architecture surprisingly often. A
            // completion proof is required only for a positive execution
            // directive, never merely for "which tests?", "build risks", or
            // an explicit prohibition such as "do not run anything".
            let explicitTestExecution = containsPositiveExecutionDirective(
                in: normalized,
                requirement: .test
            )
            let explicitBuildExecution = containsPositiveExecutionDirective(
                in: normalized,
                requirement: .build
            )
            let artifacts = requiredArtifacts(for: task)
            if WorkspaceMutationIntentPolicy.requiresMutation(normalized)
                || !artifacts.paths.isEmpty || artifacts.hasBundleOutput {
                requirements.insert(.workspaceMutation)
            }
            // "Fix it so the tests pass" names the finish line without an
            // imperative in front of "tests". For a change request that outcome
            // is the proof the owner asked for.
            let statedTestOutcome = requirements.contains(.workspaceMutation)
                && statesTestOutcome(in: normalized)
            if explicitTestExecution || statedTestOutcome {
                requirements.insert(.test)
            } else if explicitBuildExecution {
                // A requested test is the terminal verification criterion;
                // intermediate build wording does not create a second success
                // requirement (a diagnostic build may be expected to fail).
                requirements.insert(.build)
            }
            return requirements
        }

        /// "исправь, чтобы тесты проходили", "fix it so the tests pass", "его
        /// тесты падают": a sentence that names how the tests turn out. Text
        /// before a question mark and prohibitions on running tests never count.
        private static func statesTestOutcome(in normalized: String) -> Bool {
            let runProhibitions = [
                "не запускай", "не запускайте", "не прогоняй", "не прогоняйте",
                "без запуска", "don't run", "dont run", "do not run",
                "without running", "never run",
            ]
            guard !runProhibitions.contains(where: normalized.contains) else { return false }
            let russianOutcomeStems = [
                "проход", "прошл", "прошёл", "прошел", "пройд", "зелен", "зелён",
                "пада", "упал", "красн",
            ]
            let englishOutcomeWords: Set<String> = [
                "pass", "passes", "passing", "passed", "green", "fail", "fails",
                "failing", "failed", "broken", "succeed", "succeeds",
            ]
            return normalized.components(separatedBy: CharacterSet(charactersIn: ".!;\n")).contains { sentence in
                guard let question = sentence.components(separatedBy: "?").last else { return false }
                let statement = withoutTextToWrite(question)
                let words = statement.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init)
                let mentionsTests = words.contains { $0.hasPrefix("тест") || $0.hasPrefix("test") }
                let namesOutcome = words.contains { word in
                    englishOutcomeWords.contains(word) || russianOutcomeStems.contains(where: word.hasPrefix)
                }
                return mentionsTests && namesOutcome
            }
        }

        /// The text with each file name replaced by the word "file": a name is
        /// not a mention of tests and its period ends no sentence ("create
        /// test.txt", "write notes to test_data.json"). One pass, back from each
        /// extension over the name; a pattern that tried every start did not
        /// finish on a task of half a million characters.
        static func withoutFileNames(_ text: String) -> String {
            guard text.contains(".") else { return text }
            let extensions: Set<String> = [
                "txt", "md", "json", "swift", "py", "js", "ts", "tsx", "jsx", "html", "css", "c", "h", "cpp", "m", "mm",
                "java", "kt", "rb", "go", "rs", "sh", "yml", "yaml", "toml", "xml", "plist", "csv", "log", "cfg", "conf",
                "ini", "lock", "pdf", "png", "jpg", "jpeg", "gif", "svg", "sql", "db",
            ]
            func inName(_ character: Character) -> Bool { character.isLetter || character.isNumber || character == "_" || character == "-" }
            let characters = Array(text)
            var result: [Character] = []
            result.reserveCapacity(characters.count)
            var index = 0
            while index < characters.count {
                let character = characters[index]
                if character == ".", let last = result.last, inName(last) {
                    var end = index + 1
                    while end < characters.count, end - index <= 8, characters[end].isASCII,
                          characters[end].isLetter || characters[end].isNumber { end += 1 }
                    let closes = end == characters.count || !(inName(characters[end]))
                    if closes, extensions.contains(String(characters[(index + 1)..<end])) {
                        while let tail = result.last, inName(tail) { result.removeLast() }
                        result.append(contentsOf: "file")
                        index = end
                        continue
                    }
                }
                result.append(character)
                index += 1
            }
            return String(result)
        }

        /// The sentence up to a colon that introduces text to be written:
        /// "…with exactly one line: test A ok" keeps "…with exactly one line".
        /// A colon after anything else ("Final step: test it") changes nothing.
        private static func withoutTextToWrite(_ sentence: String) -> String {
            guard let colon = sentence.firstIndex(of: ":") else { return sentence }
            let lead = sentence[..<colon].split(whereSeparator: { !$0.isLetter }).map(String.init)
            let names: Set<String> = [
                "line", "lines", "text", "content", "contents", "string", "message", "phrase",
                "word", "words", "title", "saying", "reads", "containing", "contains",
            ]
            let stems = ["строк", "текст", "содерж", "сообщени", "фраз", "слов", "надпис", "заголов"]
            guard lead.contains(where: { word in names.contains(word) || stems.contains(where: word.hasPrefix) }) else {
                return sentence
            }
            return String(sentence[..<colon])
        }

        private static func containsPositiveExecutionDirective(
            in normalized: String,
            requirement: CompletionRequirement
        ) -> Bool {
            let introducers = [
                "your task is to ", "the task is to ", "i need you to ",
                "make sure to ", "can you ", "could you ", "please ",
                "also ", "now ", "then ", "затем ", "потом ", "ваша задача — ", "ваша задача - ",
                "ваша задача ", "твоя задача — ", "твоя задача - ",
                "твоя задача ", "можешь ", "пожалуйста ", "нужно ",
                "теперь ",
            ]
            let negativePrefixes = [
                "do not ", "don't ", "dont ", "never ", "without ",
                "not ", "ничего не ", "не надо ", "не нужно ", "не ",
                "без ",
            ]
            let advicePrefixes = [
                "should i ", "should we ", "how do i ", "how can i ",
                "how to ", "which test", "what test", "можно ли ",
                "нужно ли ", "стоит ли ", "как ", "какие тест",
            ]
            func strippingIntroducers(_ raw: String) -> String {
                var value = raw.trimmingCharacters(
                    in: .whitespacesAndNewlines.union(.punctuationCharacters)
                )
                var removedIntroducer = true
                while removedIntroducer {
                    removedIntroducer = false
                    if let prefix = introducers.first(where: value.hasPrefix) {
                        value.removeFirst(prefix.count)
                        value = value.trimmingCharacters(
                            in: .whitespacesAndNewlines
                        )
                        removedIntroducer = true
                    }
                }
                return value
            }

            // A leading prohibition scopes every coordinated predicate until
            // a sentence or explicit contrast boundary. Thus "Do not build,
            // test, or run tests" cannot turn its later clauses positive,
            // while "Do not build, but test it" may explicitly request test.
            var groupText = withoutFileNames(normalized)
            for boundary in [
                " but ", " however ", " nevertheless ", " но ", " зато ",
            ] {
                groupText = groupText.replacingOccurrences(of: boundary, with: "\n")
            }
            let groups = groupText.components(separatedBy: CharacterSet(
                charactersIn: ".!?;\n"
            ))
            return groups.contains { rawGroup in
                var group = strippingIntroducers(rawGroup)
                // A "Test · " title labels an audit item; its body still
                // carries any actual execution directive or prohibition.
                if let label = group.range(of: #"^test\s*·\s*"#, options: .regularExpression) {
                    group = strippingIntroducers(String(group[label.upperBound...]))
                }
                // What follows a colon after "one line", "the text", "the
                // A word like “test” can be part of the literal text the user
                // wants written to a file. Exclude that text from command inference.
                group = withoutTextToWrite(group)
                guard !group.isEmpty else { return false }
                let inheritedNegation = negativePrefixes.contains(where: group.hasPrefix)
                    || hasNegativeDirectiveControl(in: group)
                let inheritedAdvice = advicePrefixes.contains(where: group.hasPrefix)
                if inheritedNegation,
                   let prefix = negativePrefixes.first(where: group.hasPrefix) {
                    group.removeFirst(prefix.count)
                }

                var predicateText = group
                for separator in [
                    " and then ", " and ", " or ", " then ", " и затем ",
                    " а затем ", " а потом ", " и потом ", " и ",
                    " или ", " затем ",
                ] {
                    predicateText = predicateText.replacingOccurrences(
                        of: separator,
                        with: "\n"
                    )
                }
                let predicates = predicateText.components(
                    separatedBy: CharacterSet(charactersIn: ",:\n")
                )
                return predicates.contains { rawClause in
                    let clause = strippingIntroducers(rawClause)
                    guard !clause.isEmpty,
                          !inheritedNegation,
                          !inheritedAdvice
                    else { return false }
                    guard !advicePrefixes.contains(where: clause.hasPrefix),
                          !negativePrefixes.contains(where: clause.hasPrefix)
                    else { return false }

                    let words = clause.split(whereSeparator: {
                        !$0.isLetter && !$0.isNumber && $0 != "_"
                    }).map(String.init)
                    guard let verb = words.first else { return false }
                    let remainder = words.dropFirst()
                    let mentionsTest = remainder.contains { word in
                        word.hasPrefix("test") || word.hasPrefix("тест")
                            || word.hasPrefix("канар")
                    }
                    let mentionsBuild = remainder.contains { word in
                        word.hasPrefix("build") || word.hasPrefix("compil")
                            || word.hasPrefix("сбор") || word.hasPrefix("билд")
                            || word.hasPrefix("компил")
                    }

                    switch requirement {
                    case .test:
                        if verb == "test" || verb.hasPrefix("протестир") {
                            return true
                        }
                        if [
                            "run", "execute", "verify", "add", "write", "create",
                            "запусти", "запустите", "запустить", "прогони",
                            "прогоните", "прогнать", "выполни", "выполните",
                            "выполнить", "проверь", "проверьте", "проверить",
                            "добавь", "добавьте", "добавить", "создай",
                            "создайте", "создать", "напиши", "напишите",
                            "написать", "покрой", "покройте", "покрыть",
                        ].contains(verb) {
                            return mentionsTest
                        }
                        return false
                    case .build:
                        if ["build", "rebuild", "compile"].contains(verb)
                            || verb.hasPrefix("собер")
                            || verb.hasPrefix("пересобер")
                            || verb.hasPrefix("скомпилир") {
                            return true
                        }
                        if ["run", "execute", "запусти", "запустите", "запустить"]
                            .contains(verb) {
                            return mentionsBuild
                        }
                        return false
                    case .workspaceMutation, .requiredFileRead, .requiredGitDiff, .expectedFileContent,
                         .legacyBuildOrTest:
                        return false
                    }
                }
            }
        }

        static func verifiedRequirements(
            for call: ToolCall,
            result: ToolResult,
            committedMutation: Bool
        ) -> Set<CompletionRequirement> {
            guard result.succeeded, !result.isToolPresentationOnly else { return [] }
            if mutationTools.contains(call.name) {
                // `succeeded` only means the provider did not throw. A refused
                // write returns `Conflict: …` as an ordinary string, so the
                // name of the tool proves nothing; the receipt does.
                return committedMutation ? [.workspaceMutation] : []
            }
            // Build/test evidence is issued only by recordProcessSideEffect
            // from an app-owned ProjectCommandReceipt and is revision-bound.
            return []
        }

        static func verifiedRequirements(in state: AgentState)
            -> Set<CompletionRequirement> {
            var verified = state.verifiedCompletionRequirements
            verified.remove(.workspaceMutation)
            verified.remove(.requiredFileRead)
            verified.remove(.requiredGitDiff)
            verified.remove(.expectedFileContent)
            if let criteria = state.taskContract?.requiredFileContents, !criteria.isEmpty,
               criteria.allSatisfy({ criterion in state.fileContentReceipts.contains {
                   $0.criterion == criterion && $0.isValid(in: state)
               } }) {
                verified.insert(.expectedFileContent)
            }
            if let paths = state.taskContract?.requiredReadPaths,
               !paths.isEmpty,
               Set(paths).isSubset(of: state.verifiedRequiredReadPaths) {
                verified.insert(.requiredFileRead)
            }
            if let scopes = state.taskContract?.requiredGitDiffScopes,
               !scopes.isEmpty,
               Set(scopes).isSubset(of: state.verifiedRequiredGitDiffScopes) {
                verified.insert(.requiredGitDiff)
            }
            let net = RunNetMutationSnapshot(receipts: state.mutationReceipts)
            if state.taskContract?.netMutationIsSatisfied(by: net)
                ?? (net.hasChanges || state.terminalChangedWorkspaceStorage == true) {
                verified.insert(.workspaceMutation)
            }
            if !state.requiredArtifactPaths.isEmpty,
               (!Set(state.requiredArtifactPaths).isSubset(of: state.verifiedRequiredArtifactPaths)
                || state.requiredArtifactPathsOverflowStorage == true) {
                verified.remove(.workspaceMutation)
            }
            for exchange in state.contextState.exchanges {
                guard let result = exchange.result else { continue }
                let call = ToolCall(
                    id: exchange.call.id,
                    name: exchange.call.name,
                    arguments: exchange.call.arguments
                )
                // Mutation proof is run-level net state, above. Replaying a
                // historical A->B receipt here would resurrect progress after
                // a later B->A revert.
                if !mutationTools.contains(call.name) {
                    verified.formUnion(verifiedRequirements(
                        for: call,
                        result: result,
                        committedMutation: false
                    ))
                }
                // A build or a test describes the tree it ran against. Once a
                // mutation lands, that description no longer holds and the
                // requirement reopens; `formUnion` alone made evidence
                // monotonic, so a test from before an edit closed the run.
                if state.committedMutation(for: exchange.call.id) {
                    verified.subtract([.build, .test])
                }
            }
            // Build/test completion is never inherited from a legacy boolean
            // or a transcript-shaped result. It must be re-earned from an
            // internally coherent app-owned receipt bound to a complete
            // observation of the current workspace revision.
            verified.subtract([.build, .test])
            for receipt in state.verificationReceipts {
                guard receipt.isValid(for: state.workspaceRevision) else {
                    continue
                }
                if receipt.requirement == .test,
                   let contract = state.taskContract {
                    guard let command = receipt.projectCommandReceipt,
                          contract.focusedTestIsSatisfied(by: command)
                    else { continue }
                }
                if let command = state.taskContract?.requiredProjectCommand,
                   receipt.requirement == (command.action == .test ? .test : .build) {
                    guard let evidence = receipt.projectCommandReceipt,
                          command.isSatisfied(by: evidence) else { continue }
                }
                verified.insert(receipt.requirement)
            }
            // A pre-receipt snapshot has no proof that bytes landed. Crediting
            // `.workspaceMutation` from a tool name is the defect receipts
            // exist to close, so a missing array fail-closes instead of
            // guessing.
            if state.contractWorkspaceEffectViolation != nil {
                verified.subtract([.build, .test])
            }
            verified.remove(.legacyBuildOrTest)
            return verified
        }

        static func hasBoundSideEffectDenial(in state: AgentState) -> Bool {
            guard state.computerRecoveryStorage == nil,
                  state.computerUnknownOutcomeStorage == nil,
                  InterruptedToolCallPolicy.firstUnknownSideEffect(in: state) == nil else { return false }
            func isTypedActionDenial(_ result: ToolResult) -> Bool {
                // Preserve the established required-read recovery path: a
                // refused Git inspection still needs a fresh approval before
                // it can earn evidence. Never extend that retry to an action.
                guard !InterruptedToolCallPolicy.safelyRepeatableReadTools.contains(result.toolName),
                      state.computerOperation(for: result.toolName) != .observation,
                      result.outcomeKindStorage == .declined,
                      !result.isToolPresentationOnly,
                      case .permissionDenied = result.error else { return false }
                return true
            }
            if state.contextState.exchanges.contains(where: { exchange in
                guard let result = exchange.result,
                      result.callID == exchange.call.id,
                      result.toolName == exchange.call.name else { return false }
                return isTypedActionDenial(result)
            }) { return true }

            // Older compaction dropped settled call/result pairs, including
            // refusals, while preserving their typed results in toolHistory.
            // A retained receipt is authoritative only for an app-known action;
            // absent call arguments and arbitrary tool names confer no trust.
            return state.toolHistory.contains { result in
                guard isTypedActionDenial(result) else { return false }
                let matchingCalls = state.contextState.exchanges.filter {
                    $0.call.id == result.callID
                }
                if !matchingCalls.isEmpty {
                    return matchingCalls.allSatisfy { $0.call.name == result.toolName }
                }
                if let definition = state.toolCapabilityManifestStorage?.registeredDefinitions
                    .first(where: { $0.name == result.toolName }) {
                    return definition.permission != .readOnly
                }
                return mutationTools.contains(result.toolName)
                    || result.toolName == WorkspaceCommandToolbox.toolName
                    || result.toolName == TerminalToolbox.toolName
                    || result.toolName == AppLaunchObservationPolicy.toolName
                    || state.computerOperation(for: result.toolName) == .mutation
            }
        }

        /// Checks a positive assertion in prose, not a quoted sample, question,
        /// conditional, definition, or negated assertion. Canonical required
        /// evidence remains authoritative even when a response contains none.
        private static func containsPositiveActionClaim(_ text: String, phrases: [String]) -> Bool {
            var prose = AgentTaskContractResolver.authorityText(from: text).lowercased()
            for pattern in [
                #"`[^`\n]*`"#, #"\"[^\"\n]*\""#, #"«[^»\n]*»"#, #"“[^”\n]*”"#, #"‘[^’\n]*’"#,
                #"(?<![\p{L}\p{N}])'[^'\n]*'(?![\p{L}\p{N}])"#,
            ] {
                prose = prose.replacingOccurrences(of: pattern, with: " ", options: .regularExpression)
            }
            for boundary in [" but ", " however ", " но ", " зато "] {
                prose = prose.replacingOccurrences(of: boundary, with: ";")
            }
            guard let clauses = try? NSRegularExpression(pattern: #"[^.!?;\n]+[.!?;\n]?"#) else { return false }
            for match in clauses.matches(in: prose, range: NSRange(prose.startIndex..., in: prose)) {
                guard let range = Range(match.range, in: prose) else { continue }
                let clause = String(prose[range]).trimmingCharacters(in: .whitespacesAndNewlines)
                guard !clause.hasSuffix("?") else { continue }
                for phrase in phrases {
                    var search = clause.startIndex..<clause.endIndex
                    while let phraseRange = clause.range(of: phrase, range: search) {
                        let before = String(clause[..<phraseRange.lowerBound])
                        let after = String(clause[phraseRange.upperBound...])
                        // A prior comma-separated explanation or negated
                        // predicate cannot erase a later positive assertion.
                        // Conditionals retain scope across their comma.
                        let definitionContext = before.components(separatedBy: ",").last ?? before
                        let predicateContext = before.replacingOccurrences(
                            of: #"(?:,|\s+(?:and|и)\s+)"#, with: ";", options: .regularExpression)
                            .components(separatedBy: ";").last ?? before
                        let defining = ["phrase", "expression", "wording", "sentence", "label",
                            "фраз", "выражен", "формулиров", "надпись"].contains(where: definitionContext.contains)
                            || after.range(of: #"^\s*(?:means|refers to|describes|translates|означает|обозначает)\b"#,
                                options: .regularExpression) != nil
                        let conditional = before.range(of: #"\b(?:if|whether|unless|если)\b"#,
                            options: .regularExpression) != nil
                        // A reporting verb still governs its complement when
                        // Russian (or quoted English wording) inserts a comma
                        // before "что"/"that". It does not govern an unrelated
                        // assertion after a comma-separated completed action.
                        let negatedReporting = before.range(of:
                            #"(?:\b(?:not|never|don't|didn't|cannot|can't)\b[^,;.!?]*\b(?:claim|claimed|say|said|assert|asserted|confirm|confirmed|true)\b\s*,\s*(?:that\s*)?$|\b(?:не|нельзя|невозможно)\b[^,;.!?]*\b(?:утвержд\p{L}*|сказ\p{L}*|подтверд\p{L}*|верно)\b\s*,\s*(?:что\s*)?$)"#,
                            options: .regularExpression) != nil
                        let negativeContext = predicateContext.replacingOccurrences(of: "not only", with: "")
                        let negated = conditional || negatedReporting || negativeContext.range(of:
                            #"(?:\b(?:not|never|don't|didn't|hasn't|haven't|cannot|can't|false)\b|\bno\s+(?:evidence|proof|confirmation)\b|\b(?:не|нет|неправда|нельзя|невозможно)\b)"#,
                            options: .regularExpression) != nil
                            || after.range(of: #"^\s*(?:is false|is not true|is unconfirmed|неправда|не подтвержден)"#,
                                options: .regularExpression) != nil
                        if !defining && !negated { return true }
                        search = phraseRange.upperBound..<clause.endIndex
                    }
                }
            }
            return false
        }

        static func assess(
            text: String,
            state: AgentState,
            includeActionClaims: Bool = true,
            requiresComputerObservation: Bool = true
        ) -> Assessment {
            let canAssessWorkspaceClaims = !suppressesWorkspaceInference(state)
            let state = canAssessWorkspaceClaims ? state : storedRequirementsOnly(state)
            let required = state.completionRequirements
            let verified = verifiedRequirements(in: state)
            var unconfirmed = required.subtracting(verified)
            var hasUnconfirmedChecks = false
            var remaining: [String] = []

            if let reason = state.computerRecoveryStorage {
                remaining.append(reason.message)
                hasUnconfirmedChecks = true
            }
            if let unknown = state.computerUnknownOutcomeStorage {
                remaining.append(InterruptedToolCallPolicy.manualReviewMessage(for: unknown))
                hasUnconfirmedChecks = true
            }
            if requiresComputerObservation,
               state.toolCapabilityManifestStorage?.computerApp != nil,
               state.computerObservationReceiptStorage?.result?.succeeded != true {
                remaining.append("Call get_app_state and inspect the current application before finishing. A dispatched action is not evidence of its final result.")
                hasUnconfirmedChecks = true
            }

            if let effect = state.contractWorkspaceEffectViolation {
                hasUnconfirmedChecks = true
                remaining.append(
                    "A project command did not preserve the frozen workspace scope (\(effect.rawValue)); this run cannot complete."
                )
            }

            // Task-board rows are auto-derived from attempted tools and exist
            // only for UI progress. A safely rejected extra call therefore
            // creates a useful blocked row, but it cannot reopen canonical work
            // that the explicit frozen completion requirements already prove.
            // The typed requirements below remain the sole action gate.
            if required.contains(.workspaceMutation),
               !verified.contains(.workspaceMutation) {
                remaining.append("Apply the requested workspace mutation and obtain its successful tool_result.")
                for path in state.requiredArtifactPaths
                    where !state.verifiedRequiredArtifactPaths.contains(path) {
                    if path.lowercased().hasSuffix(".app") {
                        remaining.append("Create the requested runnable app bundle \(path) and confirm its current Info.plist and executable. A different file, empty directory, unrelated window, model claim, or saved receipt cannot satisfy this output requirement.")
                    } else {
                        remaining.append("Create the requested file \(path) and confirm its current bytes. A different file, model claim, or saved receipt cannot satisfy this output requirement.")
                    }
                }
                if state.requiredArtifactPathsOverflowStorage == true {
                    remaining.append("The named output list exceeds the bounded verification limit; the full set of requested files is not confirmed.")
                }
            }
            if required.contains(.build), !verified.contains(.build) {
                remaining.append("Run the requested build and obtain its successful tool_result.")
            }
            if required.contains(.test), !verified.contains(.test) {
                remaining.append("Run the requested tests and obtain their successful tool_result.")
            }
            let windowWork = AppLaunchObservationPolicy.completionWork(state)
            if !windowWork.isEmpty {
                remaining.append(contentsOf: windowWork)
                hasUnconfirmedChecks = true
            }
            if CodeChangeVerificationPolicy.requiresVerification(state, required: required, verified: verified) {
                remaining.append(CodeChangeVerificationPolicy.remainingWork)
                unconfirmed.insert(.build)
            }
            if state.verifiableProjectAssessmentStorage == .incomplete,
               state.toolCapabilityManifestStorage?.registeredDefinitions.contains(where: {
                   $0.name == WorkspaceCommandToolbox.toolName
               }) == true,
               (state.terminalChangedWorkspaceStorage == true || state.mutationReceipts.contains(where: {
                   $0.changedContents && CodeChangeVerificationPolicy.isBuildInput($0.relativePath)
               })), verified.isDisjoint(with: [.build, .test]) {
                remaining.append(VerifiableProjectDetector.remainingClassificationWork)
                unconfirmed.insert(.build)
            }
            if state.guiApplicationAssessmentStorage == .incomplete,
               state.workspaceRevision.sequence > 0,
               state.toolCapabilityManifestStorage?.registeredDefinitions.contains(where: {
                   $0.name == AppLaunchObservationPolicy.toolName
               }) == true,
               !AppLaunchObservationPolicy.hasCurrentObservation(state),
               verified.isDisjoint(with: [.build, .test]) {
                remaining.append(GUIApplicationProjectDetector.remainingClassificationWork)
                hasUnconfirmedChecks = true
            }
            if required.contains(.requiredFileRead) {
                for path in (state.taskContract?.requiredReadPaths ?? [])
                    where !state.verifiedRequiredReadPaths.contains(path) {
                    remaining.append("Call read_file for \(path) and obtain a successful tool_result in this run. Automatic folder snippets and earlier conversations do not satisfy this required read.")
                }
            }
            if required.contains(.requiredGitDiff) {
                for scope in (state.taskContract?.requiredGitDiffScopes ?? [])
                    where !state.verifiedRequiredGitDiffScopes.contains(scope) {
                    remaining.append("Call git_diff with scope=\(scope.rawValue) and obtain a successful tool_result in this run. A pending, cancelled, declined or failed call does not satisfy this required inspection; any retry still uses the normal approval policy.")
                }
            }
            if required.contains(.expectedFileContent) {
                for criterion in state.taskContract?.requiredFileContents ?? [] {
                    guard !state.fileContentReceipts.contains(where: {
                        $0.criterion == criterion && $0.isValid(in: state)
                    }) else { continue }
                    remaining.append("The current file \(criterion.path) must contain the exact reviewed text. A model claim, old file snapshot or truncated read is not proof.")
                }
            }

            // Phrase matching is deliberately secondary. It is consulted only
            // when canonical task/tool state does not already prove that work
            // remains, and it can only demand a matching verified action class.
            if remaining.isEmpty, includeActionClaims, canAssessWorkspaceClaims {
                let mutationClaims = [
                    "i fixed", "i changed", "i updated", "i edited", "i added",
                    "i removed", "i implemented", "implemented the", "has been implemented",
                    "created the", "changes are applied",
                    "fixed the", "исправил", "исправлено", "изменил", "обновил",
                    "отредактировал", "добавил", "удалил", "реализовал",
                    "изменения внесены", "правки внесены",
                ]
                let buildClaims = [
                    "build passes", "build passed", "build succeeded",
                    "build is successful", "сборка прошла", "сборка успешна",
                ]
                let testClaims = [
                    "tests pass", "tests passed", "test suite passes",
                    "verified with tests", "тесты проходят", "тесты пройдены",
                    "проверил тестами", "канарейка прошла",
                ]
                // `swift test` and `xcodebuild test` necessarily run their own
                // build phase. That does not satisfy an explicitly requested
                // standalone `.build` requirement, but it does support an
                // incidental final-answer statement such as "build succeeded"
                // when the same typed test receipt is still valid. Without
                // this distinction, a correct focused-test run was driven into
                // a policy-rejected standalone build that its frozen contract
                // explicitly prohibited.
                let hasTestBackedBuildClaimEvidence = state.verificationReceipts
                    .contains { receipt in
                        guard receipt.requirement == .test,
                              receipt.isValid(for: state.workspaceRevision),
                              let command = receipt.projectCommandReceipt
                        else { return false }
                        return command.action == "test"
                            && ["swift", "xcodebuild", "terminal"].contains(
                                command.commandKind.lowercased()
                            )
                    }
                // Generic mutation prose can describe the successful MCP operation.
                if !usedMCPAction(state),
                   containsPositiveActionClaim(text, phrases: mutationClaims),
                   !verified.contains(.workspaceMutation),
                   state.toolCapabilityManifestStorage?.computerApp == nil {
                    remaining.append("The response claims a workspace mutation, but no successful mutation tool_result exists.")
                    unconfirmed.insert(.workspaceMutation)
                }
                if containsPositiveActionClaim(text, phrases: buildClaims),
                   !verified.contains(.build),
                   !hasTestBackedBuildClaimEvidence {
                    remaining.append("The response claims a build result, but no successful build tool_result exists.")
                    unconfirmed.insert(.build)
                }
                if containsPositiveActionClaim(text, phrases: testClaims),
                   !verified.contains(.test) {
                    remaining.append("The response claims a test result, but no successful test tool_result exists.")
                    unconfirmed.insert(.test)
                }
            }

            return Assessment(
                requiredRequirements: required,
                verifiedRequirements: verified,
                unconfirmedRequirements: unconfirmed,
                hasUnconfirmedChecks: hasUnconfirmedChecks,
                remainingWork: Array(remaining.prefix(AgentTaskBoard.maximumItems + 2)),
                progressSignature: progressSignature(for: state)
            )
        }

        static func correctionPrompt(remainingWork: [String]) -> String {
            let list = remainingWork.prefix(AgentTaskBoard.maximumItems + 2)
                .map { "- \($0)" }
                .joined(separator: "\n")
            return """
                Your previous response cannot complete this run because required work is not verified.
                Remaining verified work:
                \(list)

                Continue the same task now. Call the next required tool. Do not claim an action is complete unless both its tool call and a successful tool_result are present in the durable state.
                """
        }

        private static func progressSignature(for state: AgentState) -> String {
            // Indices keep this prefix small even with long validated paths.
            // Partial progress must reset the correction budget; a generic
            // all-reads-done boolean would miss progress on the first N-1 paths.
            let readProgress = (state.taskContract?.requiredReadPaths ?? [])
                .enumerated()
                .filter { state.verifiedRequiredReadPaths.contains($0.element) }
                .map { String($0.offset) }
                .joined(separator: ",")
            let gitDiffProgress = state.verifiedRequiredGitDiffScopes
                .map(\.rawValue).sorted().joined(separator: ",")
            let tasks = state.tasks.map {
                "\($0.title):\($0.status.rawValue)"
            }.joined(separator: ",")
            let net = RunNetMutationSnapshot(receipts: state.mutationReceipts)
                .paths
                .map {
                    "\($0.relativePath):\($0.baselineDigest ?? "missing")->\($0.resultingDigest)"
                }
                .joined(separator: ",")
            let verification = state.verificationReceipts
                .filter { $0.isValid(for: state.workspaceRevision) }
                .map {
                    "\($0.requirement.rawValue):\($0.revision.sequence):"
                        + ($0.projectCommandReceipt?.testFilter ?? "")
                }
                .sorted()
                .joined(separator: ",")
            let facts = verifiedRequirements(in: state)
                .map(\.rawValue)
                .sorted()
                .joined(separator: ",")
            let fileContents = state.fileContentReceipts.map {
                "\($0.criterion.path):\($0.status.rawValue):\($0.contentSHA256 ?? "unavailable")"
            }.sorted().joined(separator: ",")
            return AgentToolbox.boundedUTF8(
                "reads=\(readProgress)|gitDiffs=\(gitDiffProgress)|tasks=\(tasks)|net=\(net)|verification=\(verification)|facts=\(facts)|contents=\(fileContents)|scope=\(state.contractWorkspaceEffectViolation?.rawValue ?? "clean")|window=\(AppLaunchObservationPolicy.hasCurrentObservation(state))",
                maximumBytes: 8 * 1_024
            )
        }
    }

    enum PlannedAction: Codable, Hashable, Sendable {
        case tool(ToolCall)
        case finish(String)
        case fail(String)
    }

    struct Plan: Codable, Hashable, Sendable {
        let summary: String
        let tasks: [TaskItem]
        let actions: [PlannedAction]
    }

    enum Evaluation: Codable, Hashable, Sendable {
        case `continue`(String)
        case replan(String)
        case finish(String)
        case fail(String)
    }

    actor AgentLoop {
        typealias Planner = @Sendable (AgentState) async throws -> Plan
        typealias Evaluator = @Sendable (
            AgentState,
            [ToolResult]
        ) async throws -> Evaluation
        typealias StateSink = @Sendable (AgentState) async -> Void
        typealias ProviderLaunchGate = @Sendable () async throws -> Void

        private let toolRuntime: ToolRuntime
        private let productionStateStore: StateStore?
        /// Model-provided IDs are correlation hints, not trusted unique keys.
        /// Re-key a duplicate before persisting a pending exchange or allowing
        /// a provider to start, so crash recovery cannot lose a side effect.
        private var durableCallIDs: Set<UUID>

        init(
            toolRuntime: ToolRuntime,
            initialState: AgentState? = nil,
            planningClock: AgentPlanning.ActiveClock? = nil
        ) {
            self.toolRuntime = toolRuntime
            self.productionStateStore = initialState.map { StateStore(state: $0, planningClock: planningClock) }
            var callIDs = Set(
                initialState?.contextState.exchanges.map(\.call.id) ?? []
            )
            callIDs.formUnion(initialState?.toolHistory.map(\.callID) ?? [])
            callIDs.formUnion(initialState?.mutationReceipts.map(\.callID) ?? [])
            callIDs.formUnion(
                initialState?.requiredReadReceiptsStorage?.map(\.exchange.call.id) ?? []
            )
            callIDs.formUnion(
                initialState?.requiredGitDiffReceiptsStorage?.map(\.exchange.call.id) ?? []
            )
            callIDs.formUnion(
                initialState?.verificationReceipts.compactMap(\.callID) ?? []
            )
            self.durableCallIDs = callIDs
        }

        /// Production model adapters can keep their native streaming parser
        /// while every action still crosses the same AgentLoop state machine.
        /// This is the bridge used by MLX, GGUF, and future MCP providers.
        func execute(
            _ call: ToolCall,
            context: ToolExecutionContext,
            maximumAttempts: Int = 1,
            onState: @escaping StateSink = { _ in },
            beforeProvider: @escaping ProviderLaunchGate = {},
            committedMutations: @Sendable (UUID) async -> [MutationReceipt] = { _ in [] },
            refusal: (@Sendable (ToolCall) async -> ToolOutcome)? = nil
        ) async -> ToolResult {
            let effectiveCall: ToolCall
            if durableCallIDs.insert(call.id).inserted {
                effectiveCall = call
            } else {
                var replacementID = UUID()
                while !durableCallIDs.insert(replacementID).inserted {
                    replacementID = UUID()
                }
                effectiveCall = ToolCall(
                    id: replacementID,
                    name: call.name,
                    arguments: call.arguments
                )
            }
            if let productionStateStore {
                let state = await productionStateStore.preparingTool(effectiveCall)
                await onState(state)
            }
            // Observe command-created markers on both sides of the provider.
            // File tools instead supply exact creation receipts at commit time.
            let guidePolicy = context.workspaceRoot.map { WorkspacePathPolicy(rootURL: $0) }
            let guideEntriesBefore: [WorkspaceEnumerationEntry]?
            if effectiveCall.name == TerminalToolbox.toolName, let guidePolicy,
               let state = await productionStateStore?.snapshot(),
               AgentLanguageGuidePolicy.needsLateDelivery(in: state) {
                guideEntriesBefore = AgentLanguageGuidePolicy.entries(in: guidePolicy)
            } else {
                guideEntriesBefore = nil
            }
            var result: ToolResult
            let launchError: ToolError?
            do {
                try await beforeProvider()
                launchError = nil
            } catch let error as ToolError {
                launchError = error
            } catch {
                launchError = .providerFailure(
                    "Tool launch blocked before provider execution: \(error.localizedDescription)"
                )
            }
            if let launchError {
                let now = Date()
                result = ToolResult(
                    callID: effectiveCall.id,
                    toolName: effectiveCall.name,
                    content: "",
                    error: launchError,
                    startedAt: now,
                    finishedAt: now,
                    attempt: 0,
                    wasTruncated: false,
                    outcomeKind: ToolOutcomeKind.inferred(from: launchError),
                    providerWasInvoked: false,
                    processMayHaveStarted: false
                )
            } else if let refusal {
                // The app refused this call itself: no provider runs, so nothing
                // can be written, and the result is recorded like any other.
                let startedAt = Date()
                let outcome = await refusal(effectiveCall)
                result = ToolResult(
                    callID: effectiveCall.id,
                    toolName: effectiveCall.name,
                    content: outcome.payload,
                    error: outcome.error,
                    startedAt: startedAt,
                    finishedAt: Date(),
                    attempt: 0,
                    wasTruncated: false,
                    outcomeKind: outcome.kind,
                    providerWasInvoked: false,
                    processMayHaveStarted: false
                )
            } else {
                result = await toolRuntime.execute(
                    effectiveCall,
                    context: context,
                    maximumAttempts: maximumAttempts
                )
            }
            if result.outcomeKind == .declined {
                result.userInstruction = await ApprovalInstructionScope.current?.instruction
                // Refused without a question in a schedule-started run: the
                // model is told that, not that the user declined.
                if let unattended = await ApprovalInstructionScope.current?.unattendedDecline {
                    result.content = unattended.toolResult
                }
            }
            if let productionStateStore {
                // The file provider's ledger is app-owned evidence, independent
                // of model prose and the late language-guide delivery policy.
                let mutations = await committedMutations(result.callID)
                if !mutations.isEmpty {
                    _ = await productionStateStore.recordMutationReceipts(mutations)
                }
                var createdGuideEntries: [WorkspaceEnumerationEntry] = []
                if AgentLanguageGuidePolicy.needsLateDelivery(in: await productionStateStore.snapshot()) {
                    createdGuideEntries = mutations.filter(\.createdFile).map {
                        WorkspaceEnumerationEntry(relativePath: $0.relativePath, kind: .file, byteCount: Int64($0.resultingBytes))
                    }
                }
                if result.processMayHaveStarted, let guideEntriesBefore, let guidePolicy,
                   let after = AgentLanguageGuidePolicy.entries(in: guidePolicy) {
                    let priorPaths = Set(guideEntriesBefore.map(\.relativePath))
                    createdGuideEntries += after.filter { !priorPaths.contains($0.relativePath) }
                }
                let successfulMCPAction = await toolRuntime.isSuccessfulMCPAction(result)
                let readOnlyMCPToolNames = await toolRuntime.readOnlyMCPToolNames()
                let recorded = await productionStateStore.recordToolExecution(result, call: effectiveCall, forTaskID: context.taskID,
                    createdGuideEntries: createdGuideEntries, mutations: mutations, workspacePolicy: guidePolicy,
                    successfulMCPAction: successfulMCPAction, readOnlyMCPToolNames: readOnlyMCPToolNames)
                await onState(recorded.state)
                return recorded.result
            }
            return result
        }

        func deliverSteering(_ corrections: [SteeringCorrection],
                             commit: @escaping @Sendable (AgentState) async throws -> Void) async throws {
            guard let productionStateStore else { throw ToolError.policyRejected("No saved task is available.") }
            try await productionStateStore.commitSteering(corrections, commit: commit)
        }

        func productionSnapshot() async -> AgentState? {
            await productionStateStore?.snapshot()
        }

        func recordSubagentWork(_ child: AgentState, onState: @escaping StateSink = { _ in }) async {
            guard let productionStateStore else { return }
            await onState(await productionStateStore.recordSubagentWork(child))
        }

        func takeAccessModeNotice(_ mode: WorkspaceAccessMode, commandsDisabled: Bool = false) async -> String? {
            await productionStateStore?.takeAccessModeNotice(mode, commandsDisabled: commandsDisabled)
        }

        func takePlanFreshnessReminder() async -> String? {
            await productionStateStore?.takePlanFreshnessReminder()
        }

        func takeMCPSkillHold(server: String, skill: String) async -> Bool {
            await productionStateStore?.takeMCPSkillHold(server: server, skill: skill) ?? false
        }

        func takePlanFinalReminder() async -> String? {
            await productionStateStore?.takePlanFinalReminder()
        }

        func takeReasoningBudgetKind(firstPass: Bool, ownerInstruction: Bool) async -> AgentReasoningBudgetKind? {
            await productionStateStore?.takeReasoningBudgetKind(firstPass: firstPass, ownerInstruction: ownerInstruction)
        }

        func takeDelegatedReasoningBudgetKind(firstPass: Bool) async -> AgentReasoningBudgetKind {
            await productionStateStore?.takeDelegatedReasoningBudgetKind(firstPass: firstPass)
                ?? AgentReasoningDiscipline.kind(firstPass: firstPass, planExists: true, planReplaced: false,
                                                 ownerInstruction: false)
        }

        /// The awaited sink is the owner's durable reservation boundary. Its
        /// persistence fence must be healthy before the caller starts work.
        func reserveGoalAttempt(onState: @escaping StateSink = { _ in }) async throws -> Bool {
            guard let productionStateStore else { return true }
            let admission = try await productionStateStore.reserveGoalAttempt()
            await onState(admission.state)
            return admission.admitted
        }

        func reserveGoalStep(onState: @escaping StateSink = { _ in }) async throws -> Bool {
            guard let productionStateStore else { return true }
            let admission = try await productionStateStore.reserveGoalStep()
            await onState(admission.state)
            return admission.admitted
        }

        func checkGoalTime(onState: @escaping StateSink = { _ in }) async throws -> Bool {
            guard let productionStateStore else { return true }
            let admission = try await productionStateStore.checkGoalTime()
            await onState(admission.state)
            return admission.admitted
        }

        @discardableResult
        func noteGoalVerification(
            satisfied: Bool,
            signature: String,
            summary: String,
            afterStep: Bool,
            observedReadFacts: [String] = [],
            onState: @escaping StateSink = { _ in }
        ) async throws -> AgentState? {
            guard let productionStateStore else { return nil }
            let state = try await productionStateStore.noteGoalVerification(
                satisfied: satisfied, signature: signature, summary: summary,
                afterStep: afterStep, observedReadFacts: observedReadFacts)
            await onState(state)
            return state
        }

        @discardableResult
        func failGoal(reason: String, onState: @escaping StateSink = { _ in }) async throws -> AgentState? {
            guard let productionStateStore else { return nil }
            let state = try await productionStateStore.failGoal(reason: reason)
            await onState(state)
            return state
        }

        func reserveContractDispatch(
            onState: @escaping StateSink = { _ in }
        ) async throws {
            guard let productionStateStore else { return }
            let reservation = await productionStateStore.reserveContractDispatch()
            if reservation.didReserve || reservation.exhaustedLimit != nil {
                await onState(reservation.state)
            }
            if let limit = reservation.exhaustedLimit {
                throw ToolExecutionError.callLimitReached(limit)
            }
        }

        func noteDiagnostic(
            _ summary: String,
            contextCompacted: Bool = false,
            compactedPromptTokens: Int? = nil,
            onState: @escaping StateSink = { _ in }
        ) async {
            guard let productionStateStore else { return }
            await onState(await productionStateStore.noteDiagnostic(summary, contextCompacted: contextCompacted,
                                                                    compactedPromptTokens: compactedPromptTokens))
        }

        func noteRepetitiveGeneration(passID: UUID, startedAtProgress: UInt64, receipt: String, history: String,
                                     onState: @escaping StateSink = { _ in }) async -> Int {
            guard let productionStateStore else { return 0 }
            let state = await productionStateStore.noteRepetitiveGeneration(passID: passID,
                startedAtProgress: startedAtProgress, receipt: receipt, history: history)
            await onState(state)
            return state.repetitiveGenerationPassesStorage ?? 0
        }

        func mirrorRepetitiveGeneration(passID: UUID, count: Int, history: String, receipt: String,
                                        onState: @escaping StateSink = { _ in }) async {
            guard let productionStateStore else { return }
            await onState(await productionStateStore.mirrorRepetitiveGeneration(passID: passID,
                count: count, history: history, receipt: receipt))
        }

        func takeGenerationRecoveryInstruction(onState: @escaping StateSink = { _ in }) async -> String? {
            guard let productionStateStore else { return nil }
            let (state, instruction) = await productionStateStore.takeGenerationRecoveryInstruction()
            if instruction != nil { await onState(state) }
            return instruction
        }

        func acknowledgeGenerationRecovery(onState: @escaping StateSink = { _ in }) async {
            guard let productionStateStore else { return }
            await onState(await productionStateStore.acknowledgeGenerationRecovery())
        }

        func noteDiagnostics(_ summaries: [String], onState: @escaping StateSink = { _ in }) async {
            guard let productionStateStore, !summaries.isEmpty else { return }
            await onState(await productionStateStore.noteDiagnostics(summaries))
        }

        func recordMutationReceipts(
            _ receipts: [MutationReceipt],
            onState: @escaping StateSink = { _ in }
        ) async {
            guard let productionStateStore, !receipts.isEmpty else { return }
            await onState(
                await productionStateStore.recordMutationReceipts(receipts)
            )
        }

        func noteWorkspaceObservation(
            _ observation: WorkspaceVerificationObservation,
            binding callID: UUID? = nil,
            onState: @escaping StateSink = { _ in }
        ) async {
            guard let productionStateStore else { return }
            await onState(
                await productionStateStore.noteWorkspaceObservation(
                    observation,
                    binding: callID
                )
            )
        }

        func reviewEmptyTestCompletion(paths: [String], workspace: WorkspacePathPolicy, onState: @escaping StateSink = { _ in })
            async -> (reminder: String?, remaining: Int?) {
            guard let productionStateStore else { return (nil, nil) }
            let report = EmptyTestReport.scan(paths: paths, in: workspace)
            let (reminder, changedState) = await productionStateStore.reviewEmptyTestCompletion(report)
            if let changedState { await onState(changedState) }
            return (reminder, reminder == nil ? report?.count : nil)
        }

        func reviewAppWindowCompletion(onState: @escaping StateSink = { _ in }) async -> CompletionReview {
            guard let productionStateStore else { return .proceed }
            let (review, state) = await productionStateStore.reviewAppWindowCompletion()
            await onState(state)
            return review
        }

        func reviewTextCompletion(
            _ text: String,
            onState: @escaping StateSink = { _ in }
        ) async -> CompletionReview {
            guard let productionStateStore else { return .proceed }
            let (review, state) = await productionStateStore.reviewTextCompletion(text)
            await onState(state)
            return review
        }

        func noteFileContentVerification(
            _ receipts: [AgentFileContentReceipt],
            onState: @escaping StateSink = { _ in }
        ) async {
            guard let productionStateStore else { return }
            await onState(await productionStateStore.noteFileContentVerification(receipts))
        }

        func reviewToolPassAnswer(
            _ text: String,
            onState: @escaping StateSink = { _ in }
        ) async -> CompletionReview {
            guard let productionStateStore else { return .proceed }
            let (review, state) = await productionStateStore.reviewToolPassAnswer(text)
            await onState(state)
            return review
        }

        func takeActionPromiseReminder(onState: @escaping StateSink) async -> Bool {
            guard let state = await productionStateStore?.takeActionPromiseReminder() else { return false }
            await onState(state)
            return true
        }

        func completionAssessment(
            includeActionClaims: Bool = false
        ) async -> AgentCompletionGate.Assessment? {
            guard let productionStateStore else { return nil }
            let state = await productionStateStore.snapshot()
            return AgentCompletionGate.assess(
                text: "",
                state: state,
                includeActionClaims: includeActionClaims
            )
        }

        func requestPostVerificationFinalization(
            onState: @escaping StateSink = { _ in }
        ) async -> PostVerificationFinalizationReview {
            guard let productionStateStore else { return .unavailable([]) }
            let (review, state) = await productionStateStore
                .requestPostVerificationFinalization()
            await onState(state)
            return review
        }

        func run(
            initialState: AgentState,
            context: ToolExecutionContext,
            planner: @escaping Planner,
            evaluator: @escaping Evaluator,
            onState: @escaping StateSink = { _ in }
        ) async -> AgentState {
            var state = initialState
            await onState(state)

            while state.currentStep < state.maximumSteps {
                if Task.isCancelled {
                    state.stopReason = .userCancelled
                    state.transition(
                        to: .cancelled,
                        summary: "Stopped by user",
                        stopReason: .cancelled
                    )
                    await onState(state)
                    return state
                }

                do {
                    state.transition(to: .planning)
                    await onState(state)
                    let plan = try await planner(state)
                    guard !plan.actions.isEmpty else {
                        throw ToolError.providerFailure("Planner returned no actions")
                    }
                    state.tasks = AgentRuntime.mergedTasks(
                        existing: state.tasks,
                        incoming: plan.tasks
                    )
                    state.progressSummary = plan.summary
                    state.updatedAt = .now
                    await onState(state)

                    var stepResults: [ToolResult] = []
                    for action in plan.actions {
                        try Task.checkCancellation()
                        switch action {
                        case .finish(let answer):
                            state.finalAnswer = answer
                            state.stopReason = .success
                            state.transition(to: .finished, summary: "Task completed")
                            await onState(state)
                            return state
                        case .fail(let message):
                            state.stopReason = .failure
                            state.transition(
                                to: .failed,
                                summary: message,
                                stopReason: .toolFailure
                            )
                            await onState(state)
                            return state
                        case .tool(let call):
                            state.currentStep += 1
                            state.transition(
                                to: .acting,
                                summary: "Running \(call.name)"
                            )
                            await onState(state)
                            let result = await toolRuntime.execute(
                                call,
                                context: context,
                                maximumAttempts: 1
                            )
                            state.toolHistory.append(result)
                            state.evaluationToolResultCountStorage = (state.evaluationToolResultCountStorage ?? (state.toolHistory.count - 1)) + 1
                            state.evaluationFailedToolResultCountStorage = (state.evaluationFailedToolResultCountStorage
                                ?? state.toolHistory.dropLast().filter { !$0.succeeded }.count) + (result.succeeded ? 0 : 1)
                            stepResults.append(result)
                            state.transition(
                                to: .observing,
                                summary: result.succeeded
                                    ? "Observed \(call.name)"
                                    : "\(call.name) failed"
                            )
                            await onState(state)
                            if state.currentStep >= state.maximumSteps { break }
                        }
                    }

                    state.transition(to: .evaluating)
                    await onState(state)
                    switch try await evaluator(state, stepResults) {
                    case .continue(let summary):
                        state.transition(to: .planning, summary: summary)
                    case .replan(let reason):
                        state.transition(to: .recovering, summary: reason)
                    case .finish(let answer):
                        state.finalAnswer = answer
                        state.stopReason = .success
                        state.transition(to: .finished, summary: "Task completed")
                        await onState(state)
                        return state
                    case .fail(let message):
                        state.stopReason = .failure
                        state.transition(
                            to: .failed,
                            summary: message,
                            stopReason: .toolFailure
                        )
                        await onState(state)
                        return state
                    }
                    await onState(state)
                } catch is CancellationError {
                    state.stopReason = .userCancelled
                    state.transition(
                        to: .cancelled,
                        summary: "Stopped by user",
                        stopReason: .cancelled
                    )
                    await onState(state)
                    return state
                } catch {
                    state.errors.append(
                        AgentErrorRecord(
                            step: state.currentStep,
                            message: error.localizedDescription,
                            occurredAt: .now
                        )
                    )
                    guard state.recoveryCount < state.maximumRecoveries else {
                        state.stopReason = .failure
                        state.transition(
                            to: .failed,
                            summary: error.localizedDescription,
                            stopReason: .toolFailure
                        )
                        await onState(state)
                        return state
                    }
                    state.recoveryCount += 1
                    state.transition(to: .recovering, summary: error.localizedDescription)
                    await onState(state)
                }
            }

            state.stopReason = .maximumSteps
            state.transition(
                to: .failed,
                summary: "Maximum step budget reached",
                stopReason: .maxSteps
            )
            await onState(state)
            return state
        }
    }
}

/// Decode container arguments supplied as text by a tool dialect. The fallback
/// accepts bare keys and scalar words, without interpreting code or changing
/// string payloads. It requires the entire input and bounds nesting.
enum AgentStructuredArgument {
    static func decode(_ text: String) -> JSONValue? {
        let data = Data(text.utf8)
        let first = text.first(where: { !$0.isWhitespace })
        if first != "[", first != "{",
           let value = try? JSONDecoder.json5().decode(JSONValue.self, from: data) { return value }
        var parser = Parser(characters: Array(text))
        guard let value = parser.value(depth: 0) else { return nil }
        parser.whitespace()
        return parser.index == parser.characters.count ? value : nil
    }

    private struct Parser {
        let characters: [Character]
        var index = 0
        mutating func whitespace() {
            while index < characters.count, characters[index].isWhitespace { index += 1 }
        }
        mutating func consume(_ character: Character) -> Bool {
            whitespace()
            guard index < characters.count, characters[index] == character else { return false }
            index += 1
            return true
        }
        mutating func quoted() -> String? {
            whitespace()
            guard index < characters.count, characters[index] == "\"" || characters[index] == "'" else { return nil }
            let start = index, quote = characters[index]
            index += 1
            var escaped = false
            while index < characters.count {
                let c = characters[index]; index += 1
                if c == quote, !escaped {
                    let decoder = JSONDecoder.json5()
                    return try? decoder.decode(String.self, from: Data(String(characters[start..<index]).utf8))
                }
                if c == "\\", !escaped { escaped = true } else { escaped = false }
            }
            return nil
        }
        mutating func bare(stoppingAt stops: Set<Character>) -> String? {
            whitespace()
            let start = index
            while index < characters.count, !stops.contains(characters[index]) { index += 1 }
            let text = String(characters[start..<index]).trimmingCharacters(in: .whitespacesAndNewlines)
            return text.isEmpty ? nil : text
        }
        mutating func value(depth: Int) -> JSONValue? {
            guard depth < 64 else { return nil }
            whitespace()
            guard index < characters.count else { return nil }
            if characters[index] == "\"" || characters[index] == "'" { return quoted().map(JSONValue.string) }
            if consume("[") {
                var rows: [JSONValue] = []
                if consume("]") { return .array(rows) }
                repeat {
                    guard let item = value(depth: depth + 1) else { return nil }
                    rows.append(item)
                    if consume("]") { return .array(rows) }
                    guard consume(",") else { return nil }
                    if consume("]") { return .array(rows) }
                } while index < characters.count
                return nil
            }
            if consume("{") {
                var fields: [String: JSONValue] = [:]
                if consume("}") { return .object(fields) }
                repeat {
                    guard let key = quoted() ?? bare(stoppingAt: [":", ",", "}"]), consume(":"),
                          let item = value(depth: depth + 1), fields[key] == nil else { return nil }
                    fields[key] = item
                    if consume("}") { return .object(fields) }
                    guard consume(",") else { return nil }
                    if consume("}") { return .object(fields) }
                } while index < characters.count
                return nil
            }
            guard let scalar = bare(stoppingAt: [",", "]", "}"]) else { return nil }
            return (try? JSONDecoder().decode(JSONValue.self, from: Data(scalar.utf8))) ?? .string(scalar)
        }
    }
}
