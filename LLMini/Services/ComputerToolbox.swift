import Foundation
import MLXLMCommon

typealias ComputerPreviewSink = @MainActor @Sendable (ComputerPreview) async -> Void

struct ComputerToolbox: Sendable {
    let session: ComputerUseSession
    let runID: RunSupervisor.RunID
    let target: ComputerWindowIdentity
    let requestApproval: ToolApprovalRequest
    let onEvent: ToolEventSink
    let onPreview: ComputerPreviewSink

    static let toolNames: Set<String> = [
        "computer_inspect",
        "computer_perform_action",
        "computer_set_text",
    ]

    static var toolSpecs: [ToolSpec] {
        [
            spec(
                name: "computer_inspect",
                description: "Inspect the user-selected macOS window. Returns a bounded accessibility snapshot with opaque element ids. A screenshot preview is shown only to the user and is not embedded in this text result.",
                properties: [:],
                required: []
            ),
            spec(
                name: "computer_perform_action",
                description: "Perform one allowed accessibility action on an element from the latest computer_inspect snapshot. Allowed actions: press, confirm, increment, decrement. The user must approve every action.",
                properties: [
                    "snapshot_id": ["type": "string", "description": "snapshot_id returned by computer_inspect"],
                    "element_id": ["type": "string", "description": "opaque element id returned by computer_inspect"],
                    "action": ["type": "string", "description": "press, confirm, increment, or decrement"],
                ],
                required: ["snapshot_id", "element_id", "action"]
            ),
            spec(
                name: "computer_set_text",
                description: "Set the text value of a non-secure, settable accessibility element from the latest computer_inspect snapshot. The user must approve the exact text every time.",
                properties: [
                    "snapshot_id": ["type": "string", "description": "snapshot_id returned by computer_inspect"],
                    "element_id": ["type": "string", "description": "opaque element id returned by computer_inspect"],
                    "text": ["type": "string", "description": "text to set, at most 4096 UTF-8 bytes"],
                ],
                required: ["snapshot_id", "element_id", "text"]
            ),
        ]
    }

    func dispatch(_ call: ToolCall) async throws -> String {
        try await typedDispatch(
            name: call.function.name,
            arguments: call.function.arguments
        ).payload
    }

    func dispatch(
        name: String,
        arguments: [String: JSONValue]
    ) async throws -> String {
        try await typedDispatch(name: name, arguments: arguments).payload
    }

    func typedDispatch(
        name: String,
        arguments: [String: JSONValue]
    ) async throws -> AgentRuntime.ToolOutcome {
        try Task.checkCancellation()
        do {
            switch name {
            case "computer_inspect":
                return try await inspect()
            case "computer_perform_action":
                return try await perform(arguments)
            case "computer_set_text":
                return try await setText(arguments)
            default:
                return .failed(
                    "Error: unknown computer tool \(name)",
                    error: .unknownTool(name)
                )
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            if error is ComputerUseError, !Self.mutationOutcomeIsUnknown(error) {
                AgentRuntime.ComputerMutationExecutionScope.current?.markPreEffectRefusal()
            }
            if let reason = Self.recoveryReason(for: error) {
                await onEvent(name, target.displayName, reason.message, .failed)
                return .failed(reason.message, error: .computerRecoveryRequired(reason))
            }
            return .failed(
                "Error: \(error.localizedDescription)",
                error: .providerFailure(error.localizedDescription)
            )
        }
    }

    private static func recoveryReason(for error: Error) -> AgentRuntime.ComputerRecoveryReason? {
        guard let error = error as? ComputerUseError else { return nil }
        switch error {
        case .permissionRequired: return .permissionRequired
        case .targetUnavailable: return .targetUnavailable
        case .targetChanged: return .targetChanged
        default: return nil
        }
    }

    /// Only used after entering an approved mutation. Native target/grant and
    /// element-policy refusals are pre-effect; an AX failure or a lost lease
    /// after the native call cannot prove that nothing changed.
    private static func mutationOutcomeIsUnknown(_ error: Error) -> Bool {
        guard let error = error as? ComputerUseError else { return true }
        switch error {
        case .accessibilityFailed, .noActiveRun: return true
        default: return false
        }
    }

    private func unknownMutationOutcome(name: String, error: Error) async -> AgentRuntime.ToolOutcome {
        let detail = AgentToolbox.boundedUTF8(error.localizedDescription, maximumBytes: 1_024)
        let message = "Computer Use stopped with an unknown action outcome. The approved action may have changed the window. Inspect the application yourself, then start a new task; Resume is disabled to avoid repeating the action. Details: \(detail)"
        await onEvent(name, target.displayName, message, .unknown)
        return .unknown(message)
    }

    private func inspect() async throws -> AgentRuntime.ToolOutcome {
        let detail = "Target: \(ApprovalTextSanitizer.escaped(target.displayName))\n"
            + "The bounded accessibility contents of this window will be sent to the local model. "
            + "A screenshot preview remains in memory and is not saved."
        guard await requestApproval("Inspect selected window?", detail) else {
            await session.invalidateSnapshot(runID: runID)
            let result = "The user declined Computer Use inspection"
            await onEvent("computer_inspect", target.displayName, result, .declined)
            return .declined(result)
        }
        try Task.checkCancellation()
        let output = try await session.inspect(runID: runID)
        try Task.checkCancellation()
        await onPreview(output.preview)
        await onEvent(
            "computer_inspect",
            target.displayName,
            "Captured a transient preview and \(output.snapshot.elementCount) bounded accessibility elements. Raw interface content was not saved.",
            .succeeded
        )
        return .success(output.snapshot.modelText)
    }

    private func perform(_ arguments: [String: JSONValue]) async throws -> AgentRuntime.ToolOutcome {
        guard let snapshotID = arguments["snapshot_id"]?.asString(),
              let elementID = arguments["element_id"]?.asString(),
              let actionName = arguments["action"]?.asString(),
              let action = ComputerAXAction(rawValue: actionName)
        else {
            return .failed(
                "Error: invalid arguments",
                error: .invalidArguments("computer_perform_action")
            )
        }
        let element = try await session.describe(
            runID: runID,
            snapshotID: snapshotID,
            elementID: elementID
        )
        guard !element.isSecure else {
            await session.invalidateSnapshot(runID: runID)
            return .failed(
                "Error: secure fields are unavailable",
                error: .policyRejected("secure field")
            )
        }
        guard element.supportedActions.contains(action) else {
            return .failed(
                "Error: the element does not support \(action.rawValue)",
                error: .invalidArguments("unsupported action")
            )
        }
        let title = element.title.isEmpty ? "(untitled)" : element.title
        let detail = "Target: \(ApprovalTextSanitizer.escaped(target.displayName))\n"
            + "Element: \(ApprovalTextSanitizer.escaped(element.role)) — "
            + "\(ApprovalTextSanitizer.escaped(title))\n"
            + "Action: \(action.rawValue)"
        guard await requestApproval("Allow Computer action?", detail) else {
            await session.invalidateSnapshot(runID: runID)
            let result = "The user declined the Computer Use action"
            await onEvent("computer_perform_action", "\(action.rawValue) \(elementID)", result, .declined)
            return .declined(result)
        }
        try Task.checkCancellation()
        do {
            try await session.perform(
                runID: runID,
                action: action,
                snapshotID: snapshotID,
                elementID: elementID
            )
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            guard Self.mutationOutcomeIsUnknown(error) else { throw error }
            return await unknownMutationOutcome(name: "computer_perform_action", error: error)
        }
        let result = "OK: performed \(action.rawValue) on \(elementID). Inspect again before another action."
        await onEvent("computer_perform_action", "\(action.rawValue) \(elementID)", result, .succeeded)
        return .success(result)
    }

    private func setText(_ arguments: [String: JSONValue]) async throws -> AgentRuntime.ToolOutcome {
        guard let snapshotID = arguments["snapshot_id"]?.asString(),
              let elementID = arguments["element_id"]?.asString(),
              let text = arguments["text"]?.asString()
        else {
            return .failed(
                "Error: invalid arguments",
                error: .invalidArguments("computer_set_text")
            )
        }
        guard text.utf8.count <= ComputerUsePolicy.maxInputTextBytes else {
            return .failed(
                "Error: text exceeds the \(ComputerUsePolicy.maxInputTextBytes)-byte limit",
                error: .invalidArguments("text too large")
            )
        }
        let element = try await session.describe(
            runID: runID,
            snapshotID: snapshotID,
            elementID: elementID
        )
        guard !element.isSecure else {
            await session.invalidateSnapshot(runID: runID)
            return .failed(
                "Error: secure fields are unavailable",
                error: .policyRejected("secure field")
            )
        }
        guard element.valueIsSettable else {
            return .failed(
                "Error: element does not accept text",
                error: .invalidArguments("not settable")
            )
        }
        let title = element.title.isEmpty ? "(untitled)" : element.title
        let detail = "Target: \(ApprovalTextSanitizer.escaped(target.displayName))\n"
            + "Element: \(ApprovalTextSanitizer.escaped(element.role)) — "
            + "\(ApprovalTextSanitizer.escaped(title))\n"
            + "Exact text: \(ApprovalTextSanitizer.escaped(text))"
        guard await requestApproval("Set text in selected window?", detail) else {
            await session.invalidateSnapshot(runID: runID)
            let result = "The user declined the Computer Use text action"
            await onEvent("computer_set_text", elementID, result, .declined)
            return .declined(result)
        }
        try Task.checkCancellation()
        do {
            try await session.setText(
                runID: runID,
                text: text,
                snapshotID: snapshotID,
                elementID: elementID
            )
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            guard Self.mutationOutcomeIsUnknown(error) else { throw error }
            return await unknownMutationOutcome(name: "computer_set_text", error: error)
        }
        let result = "OK: set \(text.utf8.count) bytes of text on \(elementID). Inspect again before another action."
        await onEvent("computer_set_text", elementID, result, .succeeded)
        return .success(result)
    }

    private static func spec(
        name: String,
        description: String,
        properties: [String: [String: String]],
        required: [String]
    ) -> ToolSpec {
        [
            "type": "function",
            "function": [
                "name": name,
                "description": description,
                "parameters": [
                    "type": "object",
                    "properties": properties,
                    "required": required,
                ] as [String: any Sendable],
            ] as [String: any Sendable],
        ]
    }
}
