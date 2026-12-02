import Foundation

extension AgentRuntime {
    /// Canonical meaning of one tool invocation.
    ///
    /// The diagnostic string is a projection of this value. It must never be
    /// parsed to recover the meaning: `ToolResult.succeeded` used to mean
    /// `error == nil`, so a refused write that *returned* `Conflict: …` was a
    /// success to the runtime, the model (`status=completed`), and the task
    /// board, while the UI parsed the prefix as a failure.
    enum ToolOutcomeKind: String, Codable, Hashable, Sendable {
        case succeeded
        case conflict
        case declined
        case policyRejected
        case timedOut
        case cancelled
        case failed
        case unknown

        /// Token the model sees in `[tool-result … status=…]`.
        var modelVisibleStatus: String {
            switch self {
            case .succeeded: "completed"
            case .conflict: "conflict"
            case .declined: "declined"
            case .policyRejected: "rejected"
            case .timedOut: "timed_out"
            case .cancelled: "cancelled"
            case .failed: "failed"
            case .unknown: "unknown"
            }
        }

        var isSuccess: Bool { self == .succeeded }

        /// True when a write or process may have started. A pre-write
        /// conflict, a decline, and a policy rejection did not.
        var mayHaveProducedSideEffect: Bool {
            switch self {
            case .succeeded, .failed, .timedOut, .cancelled, .unknown:
                true
            case .conflict, .declined, .policyRejected:
                false
            }
        }

        /// Used only when decoding a snapshot written before kinds existed.
        /// A nil error becomes `.succeeded`; that is the historical trap for
        /// mutation tools, which the receipt ledger already refuses to credit.
        static func inferred(from error: ToolError?) -> ToolOutcomeKind {
            guard let error else { return .succeeded }
            switch error {
            case .conflict: return .conflict
            case .permissionDenied: return .declined
            case .policyRejected, .frozenFocusedCommandMismatch: return .policyRejected
            case .timedOut: return .timedOut
            case .cancelled: return .cancelled
            case .unknownOutcome: return .unknown
            case .unknownTool, .invalidArguments, .missingArguments,
                 .pathNotFound, .skillNotFound, .oldStringNotFound,
                 .providerFailure, .computerRecoveryRequired, .repetitiveGenerationPause:
                return .failed
            }
        }
    }

    /// Provider-boundary result. `payload` is what the model and the UI may
    /// read; `kind` is what every downstream consumer must use.
    struct ToolOutcome: Sendable, Equatable {
        let kind: ToolOutcomeKind
        let payload: String
        let wasTruncated: Bool
        let error: ToolError?
        let projectCommandReceipt: ProjectCommandReceipt?
        /// Set only after `WorkspaceCommandRunner.runDetailed` is entered.
        /// Provider validation and approval happen before that boundary.
        let processMayHaveStarted: Bool
        /// App-owned geometry facts; never inferred from model prose.
        let appLayoutFindings: [String]?
        /// Bounded before/after observation for a project process. Nil when no
        /// process boundary was crossed or observation was not requested.
        let projectWorkspaceEffect: ProjectWorkspaceEffect?
        let testFailures: [TestFailureDigest.Failure]?
        let nonTestFileEdits: Int?

        init(
            kind: ToolOutcomeKind,
            payload: String,
            error: ToolError?,
            projectCommandReceipt: ProjectCommandReceipt? = nil,
            processMayHaveStarted: Bool = false,
            projectWorkspaceEffect: ProjectWorkspaceEffect? = nil,
            wasTruncated: Bool = false,
            appLayoutFindings: [String]? = nil,
            testFailures: [TestFailureDigest.Failure]? = nil,
            nonTestFileEdits: Int? = nil
        ) {
            self.appLayoutFindings = appLayoutFindings
            self.wasTruncated = wasTruncated
            self.kind = kind
            self.payload = payload
            self.error = error
            self.projectCommandReceipt = projectCommandReceipt
            self.processMayHaveStarted = processMayHaveStarted
            self.projectWorkspaceEffect = projectWorkspaceEffect
            self.testFailures = testFailures
            self.nonTestFileEdits = nonTestFileEdits
        }

        var succeeded: Bool { kind == .succeeded }

        static func success(_ payload: String) -> ToolOutcome {
            ToolOutcome(kind: .succeeded, payload: payload, error: nil)
        }

        static func conflict(_ payload: String) -> ToolOutcome {
            ToolOutcome(
                kind: .conflict,
                payload: payload,
                error: .conflict(payload)
            )
        }

        static func declined(_ payload: String) -> ToolOutcome {
            ToolOutcome(
                kind: .declined,
                payload: payload,
                error: .permissionDenied(payload)
            )
        }

        static func policyRejected(_ payload: String) -> ToolOutcome {
            ToolOutcome(
                kind: .policyRejected,
                payload: payload,
                error: .policyRejected(payload)
            )
        }

        static func timedOut(
            _ seconds: TimeInterval,
            payload: String
        ) -> ToolOutcome {
            ToolOutcome(
                kind: .timedOut,
                payload: payload,
                error: .timedOut(seconds)
            )
        }

        static func cancelled(
            _ payload: String = "Tool execution was cancelled"
        ) -> ToolOutcome {
            ToolOutcome(
                kind: .cancelled,
                payload: payload,
                error: .cancelled
            )
        }

        static func failed(
            _ payload: String,
            error: ToolError
        ) -> ToolOutcome {
            ToolOutcome(kind: .failed, payload: payload, error: error)
        }

        static func unknown(_ payload: String) -> ToolOutcome {
            ToolOutcome(
                kind: .unknown,
                payload: payload,
                error: .unknownOutcome(payload)
            )
        }

        static func from(thrown error: Error, diagnostic: String? = nil) -> ToolOutcome {
            if error is CancellationError {
                return .cancelled(diagnostic ?? "Tool execution was cancelled")
            }
            if let reported = error as? ToolReportedFailure {
                return from(
                    error: reported.error,
                    payload: reported.diagnostic
                )
            }
            if let toolError = error as? ToolError {
                return from(error: toolError, payload: diagnostic)
            }
            let message = diagnostic
                ?? "Error: \(error.localizedDescription)"
            return .failed(
                message,
                error: .providerFailure(error.localizedDescription)
            )
        }

        static func from(error: ToolError, payload: String? = nil) -> ToolOutcome {
            let text = payload ?? error.localizedDescription
            switch error {
            case .conflict:
                return .conflict(text)
            case .permissionDenied:
                return .declined(text)
            case .policyRejected:
                return .policyRejected(text)
            case .frozenFocusedCommandMismatch:
                return ToolOutcome(kind: .policyRejected, payload: text, error: error)
            case .timedOut(let seconds):
                return .timedOut(seconds, payload: text)
            case .cancelled:
                return .cancelled(text)
            case .unknownOutcome:
                return .unknown(text)
            default:
                return .failed(text, error: error)
            }
        }
    }
}
