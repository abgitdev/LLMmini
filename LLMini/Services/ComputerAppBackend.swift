import AppKit
import ApplicationServices
import CoreFoundation
import CoreGraphics
import Darwin
import Foundation
import ImageIO
import OpenComputerUseKit

struct ComputerAppRequest: Equatable, Sendable {
    let name: String
    let argumentsJSON: Data
    var observationMode: ComputerAppObservationMode = .visual
}

enum ComputerAppObservationMode: String, Sendable {
    case accessibleText, visual
}

struct ComputerAppImage: Equatable, Sendable {
    let pngData: Data
    let width: Int
    let height: Int
}

struct ComputerAppResponse: Equatable, Sendable {
    let text: String
    let images: [ComputerAppImage]
    let isError: Bool
    let applicationTerminated: Bool

    init(text: String, images: [ComputerAppImage], isError: Bool,
         applicationTerminated: Bool = false) {
        self.text = text
        self.images = images
        self.isError = isError
        self.applicationTerminated = applicationTerminated
    }
}

struct ComputerAppToolDefinition: Equatable, Sendable {
    let name: String
    let description: String
    let inputSchemaJSON: Data
    let isMutation: Bool
}

/// Browsers get one app-owned navigation action. The pinned kit's set_value and
/// type_text replace a settable field's AX value without key events; Chrome's
/// omnibox shows that text but Return still reloads the previous page, so a
/// model following "Cmd+L, set_value, Return" never leaves the start page.
/// LaunchServices opens the URL in the granted browser instead: no AppleScript,
/// JavaScript, DOM or clipboard access, and only http(s) addresses.
enum ComputerAppBrowserPolicy {
    static let openURLToolName = "open_url"
    static let maximumURLBytes = 2_048
    static let bundleIdentifiers: Set<String> = [
        "com.google.Chrome", "com.google.Chrome.beta", "com.google.Chrome.dev", "com.google.Chrome.canary",
        "org.chromium.Chromium", "com.apple.Safari", "com.apple.SafariTechnologyPreview",
        "com.microsoft.edgemac", "com.brave.Browser", "company.thebrowser.Browser",
        "com.vivaldi.Vivaldi", "com.operasoftware.Opera", "org.mozilla.firefox",
    ]

    static func isBrowser(_ bundleIdentifier: String) -> Bool {
        bundleIdentifiers.contains(bundleIdentifier)
    }

    /// Accepts a complete http(s) URL or a bare host such as `example.com/path`.
    static func validatedURL(_ raw: String) throws -> URL {
        let text = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty, text.utf8.count <= maximumURLBytes,
              !text.unicodeScalars.contains(where: { CharacterSet.whitespacesAndNewlines.contains($0) || CharacterSet.controlCharacters.contains($0) })
        else { throw ComputerAppBackendError.invalidRequest("url must be one complete http or https address without spaces.") }
        let candidate = text.contains("://") ? text : "https://" + text
        guard let components = URLComponents(string: candidate),
              let scheme = components.scheme?.lowercased(), scheme == "https" || scheme == "http",
              let host = components.host, !host.isEmpty, host.contains(".") || host == "localhost",
              components.user == nil, components.password == nil,
              let url = components.url else {
            throw ComputerAppBackendError.invalidRequest("url must be one complete http or https address, for example https://news.google.com/search?q=AI.")
        }
        return url
    }

    static func definition() throws -> ComputerAppToolDefinition {
        let schema: [String: Any] = [
            "type": "object",
            "properties": ["url": [
                "type": "string",
                "description": "Complete http or https address. For a search, put the URL-encoded terms into the search site's address, for example https://news.google.com/search?q=AI%20models%20when%3A7d",
            ] as [String: Any]],
            "required": ["url"],
            "additionalProperties": false,
        ]
        return ComputerAppToolDefinition(
            name: openURLToolName,
            description: "Open a web address in the approved browser, wait for the page and return it. No prior observation is required; the result is the new page observation. Use this for every navigation and search. Never type an address or search into the browser's address bar: set_value and type_text there do not navigate. Opens a new tab; existing tabs stay untouched. LLMmini supplies the application approved for this task.",
            inputSchemaJSON: try JSONSerialization.data(withJSONObject: schema, options: [.sortedKeys]),
            isMutation: true)
    }
}

/// Fixed diagnostics may cross the durable journal boundary. Native error
/// payloads, application contents and model-supplied arguments may not. A
/// diagnosis does not establish whether a native action already took effect.
enum ComputerAppDiagnostic: String, Codable, CaseIterable, Sendable {
    case stopped, busy, observationRequired, permissionRequired
    case invalidRequest, invalidOutput
    case textFocusUnavailable, appUnavailable, nativePermissionDenied
    case nativeInvalidArguments, nativeUnsupportedTool, nativeStateUnavailable
    case nativeEventCreationFailed, nativeFailure, cancelled
    case nativeProcessChanged, terminationUnconfirmed, applicationTerminated, visualObservationRequired, unsafePointerConfiguration
    case appLaunchFailed

    static let unknownPreamble = "A native Computer action may have changed the application, but its outcome is unknown. Inspect the application yourself, then start a new task; Resume is disabled to avoid repeating the action."

    var message: String {
        switch self {
        case .stopped:
            return "Computer Use has stopped. Start a new task to continue."
        case .busy:
            return "The previous Computer Use operation is still finishing."
        case .observationRequired:
            return "Call get_app_state before using elements or keys. Use only elements from its current application state; open_url can navigate directly."
        case .permissionRequired:
            return "Accessibility and Screen Recording permission are required."
        case .invalidRequest:
            return "The Computer request is invalid. Check the tool's argument schema."
        case .invalidOutput:
            return "The native result could not be returned within the supported text and screenshot bounds."
        case .textFocusUnavailable:
            return "The native backend could not confirm a focused editable text control for type_text."
        case .appUnavailable:
            return "The native backend could not find the allowed application."
        case .nativePermissionDenied:
            return "The native backend reported a permission failure."
        case .nativeInvalidArguments:
            return "The native backend rejected the operation's arguments."
        case .nativeUnsupportedTool:
            return "The native backend does not support the requested operation."
        case .nativeStateUnavailable:
            return "The native backend could not obtain the required application state."
        case .nativeEventCreationFailed:
            return "The native backend could not create a keyboard event."
        case .nativeFailure:
            return "The native backend failed without a safe detailed diagnosis."
        case .cancelled:
            return "The native operation was cancelled before its result was confirmed."
        case .nativeProcessChanged:
            return "The allowed application's process changed while confirming the native action."
        case .terminationUnconfirmed:
            return "The quit shortcut was sent, but application termination was not confirmed."
        case .applicationTerminated:
            return "The allowed application's original process has terminated, and no replacement instance is running. No further Computer action is needed to close it."
        case .unsafePointerConfiguration:
            return "Native pointer tools are unavailable while global pointer fallback is enabled. Remove that launch setting before using pointer tools."
        case .visualObservationRequired:
            return "This Computer session uses accessible text. Use current element indexes; coordinate clicks and dragging require visual Computer access."
        case .appLaunchFailed:
            return "LLMmini could not start the allowed application."
        }
    }

    var unknownMessage: String { Self.unknownPreamble + " " + message }

    static func recognizesSafeMessage(_ message: String) -> Bool {
        allCases.contains { message == $0.message || message == $0.unknownMessage }
    }

    /// Match typed upstream categories and exact fixed sentences only. A
    /// native failure can follow an attempted AX write, so it must never be
    /// treated as evidence that a mutation had no effect.
    static func nativeError(_ error: Error) -> Self {
        if let local = error as? ComputerAppBackendError { return local.safeDiagnostic }
        if error is CancellationError { return .cancelled }
        guard let native = error as? OpenComputerUseKit.ComputerUseError else { return .nativeFailure }
        switch native {
        case .stateUnavailable(let message):
            if message == "type_text requires a focused editable text element. Click a text entry area first, or use set_value on a settable text element." {
                return .textFocusUnavailable
            }
            return .nativeStateUnavailable
        case .appNotFound: return .appUnavailable
        case .permissionDenied: return .nativePermissionDenied
        case .invalidArguments: return .nativeInvalidArguments
        case .unsupportedTool: return .nativeUnsupportedTool
        case .message(let message):
            switch message {
            case "Failed to create keyboard event.", "Failed to create key event.",
                 "Failed to create modifier key down event.", "Failed to create modifier key up event.":
                return .nativeEventCreationFailed
            default: return .nativeFailure
            }
        }
    }
}

/// A Computer request refused for its arguments or its target before any
/// native action. The model is told the tool, a fixed reason and the
/// arguments the tool accepts. Nothing the model or the application supplied
/// is repeated, so every text is one of a finite set the journal can keep.
enum ComputerAppArgumentRefusal {
    enum Reason: Hashable, Sendable {
        case schema, unexpected, missing(String), value(String), json
        case pages, direction, clickCount, clickTarget, elementIndex
        case coordinatesNeedScreenshot, coordinatesOutside, url
        case textLength, notEditable, notSettable, retainedTargets
        case noActivation, secondaryAction, targetChanged
        case scrollUnsupported, scrollBounds, scrollOutside, scrollDistance

        static let fixed: [Reason] = [
            .schema, .unexpected, .json, .pages, .direction, .clickCount, .clickTarget, .elementIndex,
            .coordinatesNeedScreenshot, .coordinatesOutside, .url, .textLength, .notEditable, .notSettable,
            .retainedTargets, .noActivation, .secondaryAction, .targetChanged,
            .scrollUnsupported, .scrollBounds, .scrollOutside, .scrollDistance,
        ]

        var text: String {
            switch self {
            case .schema: "Its arguments do not match this tool's schema."
            case .unexpected: "It has an argument this tool does not accept."
            case .missing(let name): "The required argument \(name) is missing."
            case .value(let name): "\(name) has a type or value this tool does not accept."
            case .json: "Its arguments must be one JSON object."
            case .pages: "pages must be 1: one page is scrolled per call."
            case .direction: "direction must be up, down, left or right."
            case .clickCount: "click_count must be 1; repeated activation is not a double-click."
            case .clickTarget: "click needs element_index, or both x and y."
            case .elementIndex: "element_index must come from the latest application state."
            case .coordinatesNeedScreenshot: "x and y need a screenshot from the latest application state."
            case .coordinatesOutside: "x and y must be inside the latest screenshot."
            case .url: "url must be one complete http or https address without spaces."
            case .textLength: "The text is longer than the input limit."
            case .notEditable: "The target is not an available editable control."
            case .notSettable: "The target is not settable; focus it and use mode keyboard."
            case .retainedTargets: "Append and keyboard modes need retained targets; use set_value with a current index to replace the whole text."
            case .noActivation: "The target has no advertised activation action."
            case .secondaryAction: "action must be one of the target's listed Secondary Actions."
            case .targetChanged: "The target no longer supports this action."
            case .scrollUnsupported: "The target does not support scrolling."
            case .scrollBounds: "The scroll target has no readable position on screen."
            case .scrollOutside: "The scroll target is not visible in the window; choose a visible target, such as the page's scroll area."
            case .scrollDistance: "The scroll distance cannot be represented."
            }
        }

        /// Refused while the worker prepared the target: that refusal also
        /// ends the current observation, so the model must read again.
        var endsObservation: Bool {
            switch self {
            case .textLength, .notEditable, .notSettable, .retainedTargets, .noActivation, .secondaryAction,
                 .targetChanged, .scrollUnsupported, .scrollBounds, .scrollOutside, .scrollDistance: true
            default: false
            }
        }
    }

    /// What each Computer tool accepts, in the model-visible schema's names.
    static let accepted: [String: [(name: String, detail: String)]] = [
        "get_app_state": [],
        "click": [("element_index", "integer from the latest application state"), ("click_count", "1"),
                  ("mouse_button", "left"), ("x", "screenshot pixels, visual mode only"), ("y", "screenshot pixels, visual mode only")],
        "set_value": [("element_index", "integer from the latest application state"), ("value", "text")],
        "type_text": [("text", "text"), ("mode", "replace, append or keyboard"), ("element_index", "integer, optional")],
        "press_key": [("key", "for example Return or Cmd+L")],
        "scroll": [("element_index", "integer from the latest application state"),
                   ("direction", "up, down, left or right"), ("pages", "1, the default")],
        "drag": [("from_x", "pixels"), ("from_y", "pixels"), ("to_x", "pixels"), ("to_y", "pixels")],
        "perform_secondary_action": [("element_index", "integer from the latest application state"),
                                     ("action", "one of the target's Secondary Actions")],
        ComputerAppBrowserPolicy.openURLToolName: [("url", "complete http or https address")],
    ]

    static func message(tool: String, reason: Reason) -> String? {
        guard let arguments = accepted[tool] else { return nil }
        let list = arguments.isEmpty ? "no arguments"
            : arguments.map { "\($0.name) (\($0.detail))" }.joined(separator: ", ")
        let next = reason.endsObservation ? " Call get_app_state before the next action." : ""
        return "\(tool) was refused; nothing was done. \(reason.text)\(next) Accepted: \(list)."
    }

    /// The model text for a backend refusal at the argument stage; nil keeps
    /// the fixed diagnostic (application binding, native failures).
    static func message(for error: ComputerAppBackendError, tool: String) -> String? {
        guard case .invalidRequest(let detail) = error, error.ownerDiagnostic.stage == .argumentValidation else { return nil }
        return message(tool: tool, reason: reason(for: detail, tool: tool))
    }

    /// Maps the app's own refusal sentence to a reason. An argument name is
    /// kept only when it is one this tool accepts; anything else is generic.
    static func reason(for detail: String, tool: String) -> Reason {
        let names = accepted[tool]?.map(\.name) ?? []
        func named(_ prefix: String, _ suffix: String) -> String? {
            guard detail.hasPrefix(prefix), detail.hasSuffix(suffix), detail.count > prefix.count + suffix.count else { return nil }
            let name = String(detail.dropFirst(prefix.count).dropLast(suffix.count))
            return names.contains(name) ? name : nil
        }
        switch detail {
        case "Arguments must be valid JSON.", "Arguments must be a JSON object.": return .json
        case Reason.pages.text, "Indexed AX scrolling supports exactly one page per call.": return .pages
        case Reason.direction.text, "Unknown scroll direction.": return .direction
        case "click_count must be 1; repeated AX activation is not a mouse double-click.": return .clickCount
        case "click needs an element index or both coordinates.": return .clickTarget
        case "element_index must come from the current application state.": return .elementIndex
        case "Coordinate actions require a screenshot from the latest application observation.": return .coordinatesNeedScreenshot
        case "url must be one complete http or https address without spaces.",
             "url must be one complete http or https address, for example https://news.google.com/search?q=AI.": return .url
        case "Unknown text mode.": return .value("mode")
        case "Text exceeds the input bound.": return .textLength
        case "The target is not an available editable control.": return .notEditable
        case "Use keyboard mode for a non-settable editable control.": return .notSettable
        case "Append and keyboard modes require retained AX targets. Use set_value with a current native index for complete text replacement.": return .retainedTargets
        case "This target has no advertised activation action.": return .noActivation
        case "Choose an action advertised by the current target.": return .secondaryAction
        case "The target no longer supports this action.": return .targetChanged
        case "This target does not support scrolling.": return .scrollUnsupported
        case "The current scroll target has no readable bounds.": return .scrollBounds
        case "The scroll target is outside the allowed window.": return .scrollOutside
        case "The scroll distance cannot be represented.": return .scrollDistance
        default: break
        }
        if detail.hasPrefix("Coordinates must be inside the latest screenshot:") { return .coordinatesOutside }
        if detail.hasPrefix("Unexpected argument ") { return .unexpected }
        if let name = named("Missing ", ".") { return .missing(name) }
        if let name = named("", " must be bounded nonempty text.") ?? named("", " must be a bounded finite number.")
            ?? named("Unsupported ", ".") { return .value(name) }
        return .schema
    }

    /// True only for a text `message(tool:reason:)` produces for this tool.
    static func recognizes(_ text: String, tool: String) -> Bool {
        guard let names = accepted[tool]?.map(\.name), text.hasPrefix(tool + " was refused; ") else { return false }
        let reasons = Reason.fixed + names.flatMap { [Reason.missing($0), .value($0)] }
        return reasons.contains { message(tool: tool, reason: $0) == text }
    }

    /// The bounded shape of refused arguments for the owner's failure details:
    /// names this app knows, numbers and short enum words. Text an argument
    /// carries (typed text, a value, an address, a key) is only measured.
    static func shape(_ arguments: [String: Any]) -> String {
        let words: Set<String> = ["direction", "mode", "mouse_button"]
        let known = Set(accepted.values.flatMap { $0.map(\.name) } + ["app"])
        var parts: [String] = []
        var others = 0
        for key in arguments.keys.sorted() {
            guard known.contains(key), let value = arguments[key] else { others += 1; continue }
            let described: String
            if let number = value as? NSNumber {
                if CFGetTypeID(number) == CFBooleanGetTypeID() { described = number.boolValue ? "true" : "false" }
                else if !number.doubleValue.isFinite { described = "nonfinite" }
                else if number.doubleValue.rounded() == number.doubleValue, abs(number.doubleValue) < 1e15 {
                    described = String(Int64(number.doubleValue))
                } else { described = String(String(number.doubleValue).prefix(24)) }
            } else if let text = value as? String {
                described = words.contains(key) && (1...16).contains(text.utf8.count)
                    && text.unicodeScalars.allSatisfy({ CharacterSet.letters.contains($0) && $0.isASCII })
                    ? text : "string(\(text.utf8.count))"
            } else if let items = value as? [Any] { described = "array(\(items.count))" }
            else if let object = value as? [String: Any] { described = "object(\(object.count))" }
            else { described = "null" }
            parts.append(key + "=" + described)
        }
        if others > 0 { parts.append("other=\(others)") }
        let result = parts.isEmpty ? "none" : parts.joined(separator: " ")
        return result.utf8.count <= ComputerAppOwnerDiagnostic.maximumArgumentBytes ? result
            : String(result.prefix(ComputerAppOwnerDiagnostic.maximumArgumentBytes))
    }
}

/// Owner-only metadata: enum codes and, for an argument refusal, the bounded
/// argument shape from `ComputerAppArgumentRefusal.shape`. Never native
/// payloads, application text or the text an argument carries.
struct ComputerAppOwnerDiagnostic: Equatable, Sendable {
    enum Stage: String, CaseIterable, Sendable {
        case capabilityPreparation, applicationBinding, argumentValidation, nativeExecution, resultValidation

        var explanation: String {
            switch self {
            case .capabilityPreparation:
                String(localized: "Tool preparation: the selected capabilities could not be validated.")
            case .applicationBinding:
                String(localized: "Application binding: the selected application or its access could not be validated.")
            case .argumentValidation:
                String(localized: "Arguments: the request does not match the allowed tool schema.")
            case .nativeExecution:
                String(localized: "Native operation: the system could not confirm the result.")
            case .resultValidation:
                String(localized: "Native result: the returned data failed validation.")
            }
        }
    }
    let stage: Stage
    let diagnostic: ComputerAppDiagnostic
    /// The refused arguments' shape, for an argument refusal only.
    let arguments: String?

    static let maximumArgumentBytes = 256
    private static let argumentCharacters = CharacterSet(charactersIn:
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_=()+-. ")

    var storageToken: String { stage.rawValue + "." + diagnostic.rawValue + (arguments.map { " " + $0 } ?? "") }

    init(stage: Stage, diagnostic: ComputerAppDiagnostic, arguments: String? = nil) {
        self.stage = stage
        self.diagnostic = diagnostic
        self.arguments = arguments.flatMap { Self.isValidArgumentShape($0) ? $0 : nil }
    }

    init?(storageToken: String?) {
        guard let storageToken, storageToken.utf8.count <= 128 + Self.maximumArgumentBytes else { return nil }
        let head = storageToken.prefix { $0 != " " }
        let tail = storageToken.dropFirst(head.count)
        let arguments = tail.isEmpty ? nil : String(tail.dropFirst())
        let parts = head.split(separator: ".", omittingEmptySubsequences: false)
        guard head.utf8.count <= 128, parts.count == 2, let stage = Stage(rawValue: String(parts[0])),
              let diagnostic = ComputerAppDiagnostic(rawValue: String(parts[1])),
              arguments.map(Self.isValidArgumentShape) ?? true else { return nil }
        self.init(stage: stage, diagnostic: diagnostic, arguments: arguments)
    }

    private static func isValidArgumentShape(_ value: String) -> Bool {
        (1...maximumArgumentBytes).contains(value.utf8.count)
            && value.unicodeScalars.allSatisfy { argumentCharacters.contains($0) }
    }

    func recordingArguments(_ arguments: [String: Any]) -> Self {
        stage == .argumentValidation
            ? .init(stage: stage, diagnostic: diagnostic, arguments: ComputerAppArgumentRefusal.shape(arguments)) : self
    }

    static func preparation(_ error: Error, stage: Stage) -> Self {
        .init(stage: stage, diagnostic: error is AgentRuntime.ToolCapabilityManifestError
            || error is AgentToolExposureError ? .invalidRequest : ComputerAppDiagnostic.nativeError(error))
    }
}

enum ComputerAppOwnerDiagnosticScope {
    @TaskLocal static var current: ComputerAppOwnerDiagnostic?
}

enum ComputerAppBackendError: LocalizedError, Equatable, Sendable {
    case stopped
    case busy
    case observationRequired
    case permissionRequired
    case invalidRequest(String)
    case invalidOutput(String)
    case nativeFailure(String)
    case unknownMutationOutcome(String)

    var mutationOutcomeUnknown: Bool {
        if case .unknownMutationOutcome = self { return true }
        return false
    }

    var safeDiagnostic: ComputerAppDiagnostic {
        switch self {
        case .stopped: return .stopped
        case .busy: return .busy
        case .observationRequired: return .observationRequired
        case .permissionRequired: return .permissionRequired
        case .invalidRequest: return .invalidRequest
        case .invalidOutput: return .invalidOutput
        case .nativeFailure(let code), .unknownMutationOutcome(let code):
            // Preserve source compatibility with older injected errors while
            // refusing to expose their arbitrary string payloads.
            return ComputerAppDiagnostic(rawValue: code) ?? .nativeFailure
        }
    }

    var safeDiagnosticMessage: String {
        mutationOutcomeUnknown ? safeDiagnostic.unknownMessage : safeDiagnostic.message
    }

    var ownerDiagnostic: ComputerAppOwnerDiagnostic {
        let stage: ComputerAppOwnerDiagnostic.Stage
        switch self {
        case .invalidRequest(let reason):
            switch reason {
            case "Choose an application with a valid bundle identifier.",
                 "This task has no permission for another application.",
                 "open_url is available only for an approved web browser.":
                stage = .applicationBinding
            default: stage = .argumentValidation
            }
        case .invalidOutput: stage = .resultValidation
        default: stage = .nativeExecution
        }
        return .init(stage: stage, diagnostic: safeDiagnostic)
    }

    /// A read-side native refusal that requires the owner to restore the
    /// frozen application authority before this task can safely continue.
    /// Mutation failures after native entry never reach this path: the
    /// backend converts those to `unknownMutationOutcome` first.
    var recoveryReason: AgentRuntime.ComputerRecoveryReason? {
        guard !mutationOutcomeUnknown else { return nil }
        switch safeDiagnostic {
        case .permissionRequired, .nativePermissionDenied:
            return .applicationPermissionRequired
        case .stopped, .appUnavailable:
            return .applicationAccessChanged
        case .appLaunchFailed:
            return .applicationLaunchFailed
        default:
            return nil
        }
    }

    var errorDescription: String? { safeDiagnosticMessage }
}

/// Application authority and task lifecycle around the pinned Qwen Swift kit.
/// The kit owns AX discovery, ordinary input and screenshots. The adapter binds
/// quit to one process without the kit's implicit post-action app relaunch.
actor ComputerAppBackend {
    static let backendIdentifier = "QwenLM/open-computer-use/OpenComputerUseKit"
    static let backendRevision = "f238d1bc85b53bd785d2618d4fbb5d2402207c7a"
    static let maxTextBytes = 64 * 1024
    static let maxRequestBytes = 16 * 1024
    static let maxImageBytes = 1_000_000
    static let maxImageDimension = 1_280
    static let maxImagePixels = maxImageDimension * maxImageDimension
    static let toolNames: Set<String> = [
        "get_app_state", "click", "set_value", "perform_secondary_action",
        "scroll", "drag", "press_key", "type_text",
    ]

    /// Native kit tools plus the app-owned browser navigation action.
    static func isComputerTool(_ name: String) -> Bool {
        toolNames.contains(name) || name == ComputerAppBrowserPolicy.openURLToolName
    }

    let allowedBundleIdentifier: String
    nonisolated let observationMode: ComputerAppObservationMode
    private let worker: any ComputerAppNativeServing
    private let permissionState: @Sendable () -> ComputerPermissionState
    private var hasObservation = false
    private var screenshotBounds: (width: Int, height: Int)?
    private var stopped = false
    /// The run closed the application itself; it is not started again.
    private var quitByRun = false
    private struct Execution: Sendable {
        let response: ComputerAppResponse
    }
    private var active: (id: UUID, gate: ComputerAppCallGate, task: Task<Execution, Error>)?

    var isStopped: Bool { stopped }

    init(allowedBundleIdentifier: String, observationMode: ComputerAppObservationMode = .visual) throws {
        try Self.validateBundleIdentifier(allowedBundleIdentifier)
        self.allowedBundleIdentifier = allowedBundleIdentifier
        self.observationMode = observationMode
        self.worker = OpenComputerAppWorker()
        self.permissionState = { SystemComputerPermissionClient.shared.currentState() }
    }

    /// Test seam: no OS permissions, application windows or model weights are
    /// involved unless the production worker is explicitly constructed.
    init(allowedBundleIdentifier: String, worker: any ComputerAppNativeServing,
         observationMode: ComputerAppObservationMode = .visual,
         permissionState: @escaping @Sendable () -> ComputerPermissionState) throws {
        try Self.validateBundleIdentifier(allowedBundleIdentifier)
        self.allowedBundleIdentifier = allowedBundleIdentifier
        self.observationMode = observationMode
        self.worker = worker
        self.permissionState = permissionState
    }

    static func toolDefinitions(observationMode: ComputerAppObservationMode = .visual,
                                bundleIdentifier: String? = nil) throws -> [ComputerAppToolDefinition] {
        let browser = try bundleIdentifier.map(ComputerAppBrowserPolicy.isBrowser) == true
            ? [ComputerAppBrowserPolicy.definition()] : []
        return try nativeToolDefinitions(observationMode: observationMode) + browser
    }

    private static func expandedProperties(_ raw: [String: Any], name: String) -> [String: Any] {
        var result = raw
        if result["element_index"] != nil || name == "type_text" {
            result["element_index"] = ["type": "integer", "description": "Index from the latest app-owned observation."]
        }
        if name == "type_text" {
            result["mode"] = ["type": "string", "enum": ["replace", "append", "keyboard"],
                "description": "replace sets the whole field, append adds to its complete existing value, keyboard types into the focused editable field and honors its selection. Default append."]
            result["element_index"] = ["type": "integer", "description": "Current app-owned target index. Keyboard mode requires that exact target to be focused. Omit only to use the current focused editable target."]
        }
        if name == "scroll" {
            result["pages"] = ["type": "number", "enum": [1], "description": "One page per call (default 1). Call scroll again for each further page."]
        }
        if name == "click", var button = result["mouse_button"] as? [String: Any] {
            button["enum"] = ["left"]; result["mouse_button"] = button
        }
        return result
    }

    private static func nativeToolDefinitions(observationMode: ComputerAppObservationMode) throws -> [ComputerAppToolDefinition] {
        try ToolDefinitions.all.filter {
            toolNames.contains($0.name) && (observationMode == .visual || $0.name != "drag")
        }.map { definition in
            var schema = definition.inputSchema
            var properties = expandedProperties(schema["properties"] as? [String: Any] ?? [:], name: definition.name)
            properties.removeValue(forKey: "app")
            if observationMode == .accessibleText, definition.name == "click" {
                properties.removeValue(forKey: "x")
                properties.removeValue(forKey: "y")
            }
            if definition.name == "click", var count = properties["click_count"] as? [String: Any] {
                count["description"] = "Only one click per call is supported. Defaults to 1."
                count["enum"] = [1]
                properties["click_count"] = count
            }
            schema["properties"] = properties
            schema["required"] = (schema["required"] as? [String] ?? []).filter { $0 != "app" }
            if observationMode == .accessibleText, definition.name == "click" {
                schema["required"] = Array(Set((schema["required"] as? [String] ?? []) + ["element_index"])).sorted()
            }
            schema["additionalProperties"] = false
            let usage: String
            var description = definition.description
            switch definition.name {
            case "get_app_state":
                description = observationMode == .accessibleText
                    ? "Read the allowed application's current accessible text and controls. No screenshot is sent to the model."
                    : "Read the allowed application's current accessible text, controls and screenshot."
                usage = " Call this before using elements or keys and once after the final action. open_url can be the first action without a prior observation. Each successful action already returns a fresh observation, so inspect that result before deciding whether another read is needed. An absent application is not permission to reopen it."
            case "set_value":
                usage = " Replace the complete value of a settable editable control. Prefer this tool for replacing text."
            case "type_text":
                description = "Enter text in a current editable target with an explicit replace, append or keyboard mode."
                usage = " Default mode=append adds to the complete existing AX field value. mode=replace replaces the whole value; set_value is equivalent. mode=keyboard sends only PID-directed Unicode key events to the focused editable target, preserving keyboard selection semantics. Inspect the returned exact-value confirmation; a returned observation alone is not proof of the edit."
            case "click":
                if observationMode == .accessibleText {
                    description = "Click a control using its element_index from the current accessible application state."
                    usage = " Coordinates are unavailable in this mode. Only click_count=1 is supported. The returned state is a fresh observation."
                } else {
                    usage = " Prefer element_index when an element is available. Only left-button click_count=1 is supported; indexed clicks activate the target's advertised AX action. True double/right mouse clicks are unavailable. Coordinates require the latest screenshot and must be inside its original pixel dimensions, before model image preprocessing."
                }
            case "drag":
                usage = " This tool uses coordinates only. Both endpoints must be inside the latest screenshot's original pixel dimensions, before model image preprocessing."
            case "press_key":
                usage = " On macOS use Cmd/Super for Command shortcuts and Ctrl only for Control. Cmd+W closes the window or tab; Cmd+Q quits the application. Use explicit Shift for shifted characters. Delete/BackSpace deletes backward; Del/ForwardDelete deletes forward."
            case "scroll":
                description = "Scroll the content that contains a current indexed target by one page."
                usage = " Only pages=1 is supported; call again for each further page. Choose a target that is visible in the window; in a browser, use the page's scroll area when it is listed. Verify the returned state changed as intended; a returned observation alone does not prove scrolling occurred."
            default:
                usage = ""
            }
            return ComputerAppToolDefinition(
                name: definition.name,
                description: description + usage + " LLMmini supplies the application approved for this task.",
                inputSchemaJSON: try JSONSerialization.data(withJSONObject: schema, options: [.sortedKeys]),
                isMutation: definition.name != "get_app_state"
            )
        }
    }

    func execute(_ request: ComputerAppRequest, validateAccess: @escaping @Sendable () throws -> Void = {}, scheduledRevocation: ScheduledComputerRevocation? = nil,
                 launcher: ComputerAppLauncher? = nil) async throws -> ComputerAppResponse {
        guard !stopped else { throw ComputerAppBackendError.stopped }
        guard active == nil else { throw ComputerAppBackendError.busy }
        if Task.isCancelled {
            stopped = true
            invalidateObservation()
            await worker.shutdown()
            throw ComputerAppBackendError.stopped
        }
        let boundRequest: ComputerAppRequest
        do {
            var bound = try Self.bind(request, to: allowedBundleIdentifier)
            bound.observationMode = observationMode
            boundRequest = bound
            if observationMode == .accessibleText {
                let fields = try JSONSerialization.jsonObject(with: boundRequest.argumentsJSON) as? [String: Any] ?? [:]
                guard request.name != "drag", fields["x"] == nil, fields["y"] == nil else {
                    throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.visualObservationRequired.rawValue)
                }
            }
            try Self.validateCoordinates(boundRequest, screenshotBounds: screenshotBounds)
        } catch {
            invalidateObservation()
            if let failure = error as? ComputerAppBackendError { throw failure }
            throw ComputerAppBackendError.invalidRequest("Arguments must be valid JSON.")
        }
        let pagesNotice = Self.reducedPagesNotice(request)
        let mutation = request.name != "get_app_state"
        guard permissionState().isReady else {
            invalidateObservation()
            throw ComputerAppBackendError.permissionRequired
        }

        // Capture the task-local proof before crossing the worker boundary.
        let gate = ComputerAppCallGate(
            permissionState: permissionState,
            validateAccess: validateAccess,
            scheduledRevocation: scheduledRevocation,
            proof: mutation ? AgentRuntime.ComputerMutationExecutionScope.current : nil
        )
        let worker = self.worker
        let launch = ComputerAppLaunchPolicy.startsApplication(for: request.name, quitByRun: quitByRun) ? launcher : nil
        let task = Task {
            // A scheduled run finds its application closed: it is started
            // here, before the code of its new process is checked.
            try launch?.launchIfNeeded(gate: gate)
            try gate.checkAdmission()
            let response = try await worker.execute(boundRequest, gate: gate)
            return Execution(response: response)
        }
        let id = UUID()
        active = (id, gate, task)
        invalidateObservation()
        defer { if active?.id == id { active = nil } }

        return try await withTaskCancellationHandler {
            do {
                let execution = try await task.value
                guard !stopped, !gate.isCancelled, !Task.isCancelled else { throw CancellationError() }
                var visible = observationMode == .accessibleText
                    ? ComputerAppResponse(text: execution.response.text, images: [], isError: execution.response.isError,
                                          applicationTerminated: execution.response.applicationTerminated)
                    : execution.response
                if let pagesNotice, !visible.isError, !visible.applicationTerminated,
                   !visible.text.contains(OpenComputerAppNativeSession.missingTargetNotice) {
                    visible = ComputerAppResponse(text: Self.inserting(pagesNotice, afterFirstLineOf: visible.text),
                        images: visible.images, isError: false)
                }
                let bounded = try Self.bounded(visible)
                if mutation && bounded.isError {
                    throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeFailure.rawValue)
                }
                hasObservation = !bounded.isError && !bounded.applicationTerminated
                if bounded.applicationTerminated { quitByRun = true }
                screenshotBounds = !bounded.isError
                    ? bounded.images.first.map { (width: $0.width, height: $0.height) } : nil
                return bounded
            } catch {
                invalidateObservation()
                if mutation && gate.hasEnteredNative {
                    stopped = true
                    await worker.shutdown()
                    throw ComputerAppBackendError.unknownMutationOutcome(ComputerAppDiagnostic.nativeError(error).rawValue)
                }
                if error is CancellationError || stopped || gate.isCancelled {
                    stopped = true
                    await worker.shutdown()
                    throw ComputerAppBackendError.stopped
                }
                if let failure = error as? ComputerAppBackendError { throw failure }
                if let failure = error as? ScheduledTaskError { throw failure }
                throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeError(error).rawValue)
            }
        } onCancel: {
            // Wake adapter-owned waits now. An in-flight upstream AX call still
            // has to finish; native entry continues to make mutations unknown.
            gate.cancel()
            task.cancel()
        }
    }

    func stopAndWait() async {
        stopped = true
        invalidateObservation()
        let operation = active
        operation?.gate.cancel()
        operation?.task.cancel()
        if let operation { _ = await operation.task.result }
        await worker.shutdown()
    }

    private func invalidateObservation() {
        hasObservation = false
        screenshotBounds = nil
    }

    /// The ready backend converts screenshot coordinates by adding the window
    /// origin; it does not reject points beyond that screenshot. Keep this
    /// admission check outside native entry and use only the latest valid PNG.
    private static func validateCoordinates(
        _ request: ComputerAppRequest, screenshotBounds: (width: Int, height: Int)?
    ) throws {
        guard request.name == "click" || request.name == "drag" else { return }
        let fields = try JSONSerialization.jsonObject(with: request.argumentsJSON) as? [String: Any] ?? [:]
        let pairs: [(String, String)]
        if request.name == "drag" {
            pairs = [("from_x", "from_y"), ("to_x", "to_y")]
        } else if fields["x"] != nil || fields["y"] != nil {
            pairs = [("x", "y")]
        } else { return }
        guard let screenshotBounds else {
            throw ComputerAppBackendError.invalidRequest("Coordinate actions require a screenshot from the latest application observation.")
        }
        for (xKey, yKey) in pairs {
            guard let x = fields[xKey] as? NSNumber, let y = fields[yKey] as? NSNumber,
                  x.doubleValue >= 0, x.doubleValue < Double(screenshotBounds.width),
                  y.doubleValue >= 0, y.doubleValue < Double(screenshotBounds.height) else {
                throw ComputerAppBackendError.invalidRequest("Coordinates must be inside the latest screenshot: 0 <= x < \(screenshotBounds.width), 0 <= y < \(screenshotBounds.height).")
            }
        }
    }

    /// The result note for a scroll that asked for more pages than the one
    /// page each call performs; nil for every other request.
    static func reducedPagesNotice(_ request: ComputerAppRequest) -> String? {
        guard request.name == "scroll",
              let fields = try? JSONSerialization.jsonObject(with: request.argumentsJSON) as? [String: Any],
              let pages = fields["pages"] as? NSNumber, CFGetTypeID(pages) != CFBooleanGetTypeID(),
              pages.doubleValue > 1, pages.doubleValue <= 10, pages.doubleValue.rounded() == pages.doubleValue
        else { return nil }
        return "[LLMmini: scroll does one page per call. pages=\(pages.intValue) was requested and one page was scrolled; call scroll again for the next page.]"
    }

    /// After the native header line, where browser page views keep it.
    static func inserting(_ line: String, afterFirstLineOf text: String) -> String {
        guard let newline = text.firstIndex(of: "\n") else { return text + "\n" + line }
        return String(text[...newline]) + line + "\n" + text[text.index(after: newline)...]
    }

    private static func validateBundleIdentifier(_ value: String) throws {
        let allowed = CharacterSet(charactersIn: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-")
        // Keep the call explicit: the bound-method predicate can reject valid
        // ASCII app identifiers in optimized production builds.
        guard value.utf8.count <= 255, value.contains("."),
              !value.split(separator: ".", omittingEmptySubsequences: false).contains(where: { $0.isEmpty }),
              value.unicodeScalars.allSatisfy({ allowed.contains($0) }) else {
            throw ComputerAppBackendError.invalidRequest("Choose an application with a valid bundle identifier.")
        }
    }

    private static func bind(_ request: ComputerAppRequest, to bundleID: String) throws -> ComputerAppRequest {
        guard isComputerTool(request.name), request.argumentsJSON.count <= maxRequestBytes else {
            throw ComputerAppBackendError.invalidRequest("Unsupported tool or oversized arguments.")
        }
        if request.name == ComputerAppBrowserPolicy.openURLToolName {
            guard ComputerAppBrowserPolicy.isBrowser(bundleID),
                  let arguments = try JSONSerialization.jsonObject(with: request.argumentsJSON) as? [String: Any] else {
                throw ComputerAppBackendError.invalidRequest("open_url is available only for an approved web browser.")
            }
            if let provided = arguments["app"] {
                guard let provided = provided as? String, provided == bundleID else {
                    throw ComputerAppBackendError.invalidRequest("This task has no permission for another application.")
                }
            }
            guard Set(arguments.keys).isSubset(of: ["app", "url"]), let raw = arguments["url"] as? String else {
                throw ComputerAppBackendError.invalidRequest("open_url needs exactly one url argument.")
            }
            let url = try ComputerAppBrowserPolicy.validatedURL(raw)
            return ComputerAppRequest(name: request.name, argumentsJSON: try JSONSerialization.data(
                withJSONObject: ["app": bundleID, "url": url.absoluteString], options: [.sortedKeys]))
        }
        guard var arguments = try JSONSerialization.jsonObject(with: request.argumentsJSON) as? [String: Any],
              let definition = ToolDefinitions.all.first(where: { $0.name == request.name }),
              let rawProperties = definition.inputSchema["properties"] as? [String: Any] else {
            throw ComputerAppBackendError.invalidRequest("Arguments must be a JSON object.")
        }
        let properties = expandedProperties(rawProperties, name: request.name)
        if let provided = arguments["app"] {
            guard let provided = provided as? String, provided == bundleID else {
                throw ComputerAppBackendError.invalidRequest("This task has no permission for another application.")
            }
        }
        arguments["app"] = bundleID
        for key in definition.inputSchema["required"] as? [String] ?? [] {
            guard arguments[key] != nil else { throw ComputerAppBackendError.invalidRequest("Missing \(key).") }
        }
        if let legacy = arguments["element_index"] as? String {
            guard !legacy.isEmpty, legacy.utf8.allSatisfy({ (48...57).contains($0) }),
                  let value = Int(legacy), value >= 0, value <= 9_007_199_254_740_991 else {
                throw ComputerAppBackendError.invalidRequest("element_index must come from the current application state.")
            }
            arguments["element_index"] = value
        }
        if request.name == "scroll", let raw = arguments["direction"] as? String {
            // "Down" or " down" means down; any other word is refused, never guessed.
            let direction = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard ["up", "down", "left", "right"].contains(direction) else {
                throw ComputerAppBackendError.invalidRequest(ComputerAppArgumentRefusal.Reason.direction.text)
            }
            arguments["direction"] = direction
        }
        for (key, value) in arguments {
            guard let property = properties[key] as? [String: Any], let type = property["type"] as? String else {
                throw ComputerAppBackendError.invalidRequest("Unexpected argument \(key).")
            }
            switch type {
            case "string":
                let limit = ["text", "value"].contains(key) ? 4 * 1024 : 1_024
                guard let value = value as? String, (!value.isEmpty || ["text", "value"].contains(key)), value.utf8.count <= limit else {
                    throw ComputerAppBackendError.invalidRequest("\(key) must be bounded nonempty text.")
                }
                if let choices = property["enum"] as? [String], !choices.contains(value) {
                    throw ComputerAppBackendError.invalidRequest("Unsupported \(key).")
                }
            case "number", "integer":
                guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                      number.doubleValue.isFinite,
                      (key == "element_index" ? (number.doubleValue >= 0 && number.doubleValue <= 9_007_199_254_740_991) : abs(number.doubleValue) <= 10_000),
                      type != "integer" || number.doubleValue.rounded() == number.doubleValue else {
                    throw ComputerAppBackendError.invalidRequest("\(key) must be a bounded finite number.")
                }
            default: throw ComputerAppBackendError.invalidRequest("Unsupported argument type.")
            }
        }
        if let count = arguments["click_count"] as? NSNumber, count.intValue != 1 {
            throw ComputerAppBackendError.invalidRequest("click_count must be 1; repeated AX activation is not a mouse double-click.")
        }
        if let pages = arguments["pages"] as? NSNumber {
            // One page per call. A whole number up to 10 asks for at least
            // that page, so exactly one is scrolled and the result says so.
            guard pages.doubleValue >= 1, pages.doubleValue <= 10, pages.doubleValue.rounded() == pages.doubleValue else {
                throw ComputerAppBackendError.invalidRequest(ComputerAppArgumentRefusal.Reason.pages.text)
            }
            arguments["pages"] = 1
        }
        if let index = arguments["element_index"] as? String,
           index.count > 8 || index.isEmpty || !index.utf8.allSatisfy({ (48...57).contains($0) }) {
            throw ComputerAppBackendError.invalidRequest("element_index must come from the current application state.")
        }
        if request.name == "click", arguments["element_index"] == nil,
           arguments["x"] == nil || arguments["y"] == nil {
            throw ComputerAppBackendError.invalidRequest("click needs an element index or both coordinates.")
        }
        return ComputerAppRequest(name: request.name,
                                  argumentsJSON: try JSONSerialization.data(withJSONObject: arguments, options: [.sortedKeys]))
    }

    static func bounded(_ response: ComputerAppResponse) throws -> ComputerAppResponse {
        guard response.images.count <= 1 else { throw ComputerAppBackendError.invalidOutput("Too many screenshots.") }
        for image in response.images {
            guard image.pngData.count <= maxImageBytes,
                  let source = CGImageSourceCreateWithData(image.pngData as CFData, nil),
                  CGImageSourceGetType(source).map({ $0 as String }) == "public.png",
                  CGImageSourceGetCount(source) == 1,
                  let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                  let width = info[kCGImagePropertyPixelWidth] as? NSNumber,
                  let height = info[kCGImagePropertyPixelHeight] as? NSNumber,
                  width.intValue == image.width, height.intValue == image.height,
                  image.width > 0, image.height > 0,
                  image.width <= maxImageDimension, image.height <= maxImageDimension,
                  image.width * image.height <= maxImagePixels else {
                throw ComputerAppBackendError.invalidOutput("Screenshot size or PNG metadata is invalid.")
            }
        }
        let marker = "\n[Application state truncated by LLMmini.]"
        let text = response.text.utf8.count > maxTextBytes
            ? ChatContentPolicy.boundedFragment(response.text, maximumBytes: maxTextBytes - marker.utf8.count).value + marker
            : response.text
        guard !text.isEmpty || !response.images.isEmpty else {
            throw ComputerAppBackendError.invalidOutput("No application state was returned.")
        }
        return ComputerAppResponse(text: text, images: response.images, isError: response.isError,
                                   applicationTerminated: response.applicationTerminated)
    }

}

/// Volatile identity of one running instance, never an application grant.
/// A recycled PID does not authorize reuse of an earlier AX/screenshot state.
struct ComputerAppProcessIdentity: Hashable, Sendable {
    let bundleIdentifier: String
    let processID: pid_t
    let startSeconds: UInt64
    let startMicroseconds: UInt64
    let executablePath: String

    /// Validates stored/value identity without requiring a live executable.
    /// Live capture independently resolves symlinks before constructing it.
    var isValid: Bool {
        guard processID > 1,
              !bundleIdentifier.isEmpty,
              bundleIdentifier.utf8.count <= ComputerUsePolicy.maxAttributeBytes,
              !bundleIdentifier.contains("\0"),
              startSeconds > 0, startSeconds <= UInt64(Int64.max),
              startMicroseconds < 1_000_000,
              executablePath.utf8.count <= AgentToolbox.maxPathBytes,
              executablePath.hasPrefix("/"),
              !executablePath.contains("\0") else { return false }
        let components = executablePath.split(separator: "/", omittingEmptySubsequences: false)
        return components.count > 1 && components.dropFirst().allSatisfy {
            !$0.isEmpty && $0 != "." && $0 != ".."
        }
    }

    static func live(bundleIdentifier: String) -> Self? {
        guard let application = uniqueRunningApplication(bundleIdentifier: bundleIdentifier),
              let executableURL = application.executableURL, executableURL.isFileURL else { return nil }
        let pid = application.processIdentifier
        let expectedPath = executableURL.standardizedFileURL.resolvingSymlinksInPath().path
        let bundleURL = application.bundleURL
        guard let identity = kernelIdentity(bundleIdentifier: bundleIdentifier, pid: pid,
                                            expectedExecutablePath: expectedPath, bundleURL: bundleURL),
              let current = uniqueRunningApplication(bundleIdentifier: bundleIdentifier),
              current.processIdentifier == pid,
              current.executableURL?.standardizedFileURL.resolvingSymlinksInPath().path == expectedPath,
              kernelIdentity(bundleIdentifier: bundleIdentifier, pid: pid,
                             expectedExecutablePath: expectedPath, bundleURL: bundleURL) == identity else { return nil }
        return identity
    }

    /// A legacy window grant already selects an exact PID. Other running
    /// instances of its bundle neither substitute that PID nor invalidate it.
    static func live(bundleIdentifier: String, processID: pid_t) -> Self? {
        guard let application = runningApplication(bundleIdentifier: bundleIdentifier,
                                                   processID: processID),
              let executableURL = application.executableURL,
              executableURL.isFileURL else { return nil }
        let expectedPath = executableURL.standardizedFileURL.resolvingSymlinksInPath().path
        let bundleURL = application.bundleURL
        guard let identity = kernelIdentity(bundleIdentifier: bundleIdentifier, pid: processID,
                                            expectedExecutablePath: expectedPath, bundleURL: bundleURL),
              let current = runningApplication(bundleIdentifier: bundleIdentifier,
                                               processID: processID),
              current.executableURL?.standardizedFileURL.resolvingSymlinksInPath().path == expectedPath,
              kernelIdentity(bundleIdentifier: bundleIdentifier, pid: processID,
                             expectedExecutablePath: expectedPath, bundleURL: bundleURL) == identity else { return nil }
        return identity
    }

    private static func runningApplication(bundleIdentifier: String,
                                           processID: pid_t) -> NSRunningApplication? {
        guard processID > 1,
              let application = NSRunningApplication(processIdentifier: processID),
              application.processIdentifier == processID,
              application.bundleIdentifier == bundleIdentifier,
              !application.isTerminated else { return nil }
        return application
    }

    private static func uniqueRunningApplication(bundleIdentifier: String) -> NSRunningApplication? {
        let applications = NSRunningApplication.runningApplications(
            withBundleIdentifier: bundleIdentifier
        ).filter { !$0.isTerminated }
        // The upstream bundle lookup picks one process. Do not guess which
        // snapshot it used when multiple instances share the allowed bundle.
        guard applications.count == 1, let application = applications.first,
              application.bundleIdentifier == bundleIdentifier,
              application.processIdentifier > 1,
              !application.isTerminated else { return nil }
        return application
    }

    /// What the kernel reports about one process now: its birth and the file
    /// it executes.
    struct KernelFacts: Equatable, Sendable {
        let startSeconds: UInt64
        let startMicroseconds: UInt64
        let executablePath: String
    }

    /// The identity of the process `pid` that AppKit names as launched from
    /// `launchedExecutablePath` out of `bundleURL`, decided from the kernel's
    /// facts about it and, only when needed, the signer of its running code and
    /// of that bundle. Nil when the process is not that application.
    static func identity(bundleIdentifier: String, pid: pid_t, launchedExecutablePath: String,
                         bundleURL: URL?, kernel: KernelFacts?,
                         runningSigner: (pid_t) -> ComputerAppCodeSigner?,
                         bundleSigner: (URL) -> ComputerAppCodeSigner?) -> Self? {
        guard pid > 1, let kernel else { return nil }
        if kernel.executablePath != launchedExecutablePath {
            // An application updated on disk while it runs (Chromium browsers
            // do this) keeps executing from a private copy of its old bundle,
            // which the kernel names elsewhere. It is still that application
            // only when its running code holds a valid signature from a team,
            // with the identifier and team of the bundle AppKit names for it.
            guard let bundleURL, let expected = bundleSigner(bundleURL),
                  let team = expected.team, !team.isEmpty,
                  let running = runningSigner(pid), running == expected else { return nil }
        }
        // The executable as launched, not the kernel's current path: one
        // process keeps one identity through an on-disk update. Its pid and
        // kernel birth still tell a recycled pid or a relaunch apart.
        let identity = Self(bundleIdentifier: bundleIdentifier, processID: pid,
                            startSeconds: kernel.startSeconds, startMicroseconds: kernel.startMicroseconds,
                            executablePath: launchedExecutablePath)
        return identity.isValid ? identity : nil
    }

    private static func kernelIdentity(bundleIdentifier: String, pid: pid_t,
                                       expectedExecutablePath: String, bundleURL: URL?) -> Self? {
        identity(bundleIdentifier: bundleIdentifier, pid: pid, launchedExecutablePath: expectedExecutablePath,
                 bundleURL: bundleURL, kernel: kernelFacts(pid),
                 runningSigner: ComputerAppCodeSigner.running, bundleSigner: ComputerAppCodeSigner.bundle)
    }

    private static func kernelFacts(_ pid: pid_t) -> KernelFacts? {
        // Process-launched AppKit apps may have no LaunchServices launchDate.
        // Kernel birth time protects against PID reuse for those apps as well.
        guard pid > 1 else { return nil }
        var info = proc_bsdinfo()
        let expectedSize = Int32(MemoryLayout<proc_bsdinfo>.size)
        let byteCount = withUnsafeMutablePointer(to: &info) { pointer in
            proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, pointer, expectedSize)
        }
        guard byteCount == expectedSize,
              info.pbi_pid == UInt32(pid), info.pbi_status != UInt32(SZOMB),
              info.pbi_start_tvsec > 0, info.pbi_start_tvusec < 1_000_000,
              let executablePath = kernelExecutablePath(pid) else { return nil }
        return KernelFacts(startSeconds: info.pbi_start_tvsec, startMicroseconds: info.pbi_start_tvusec,
                           executablePath: executablePath)
    }

    private static func kernelExecutablePath(_ pid: pid_t) -> String? {
        // NSRunningApplication metadata can remain cached until the main run
        // loop advances. Independently reject a recycled PID now running a
        // different executable instead of attaching its birth to that cache.
        // PROC_PIDPATHINFO_MAXSIZE is the SDK expression 4 * MAXPATHLEN;
        // Swift does not import that expression macro. MAXPATHLEN is PATH_MAX.
        var buffer = [UInt8](repeating: 0, count: 4 * Int(PATH_MAX))
        let count = buffer.withUnsafeMutableBytes { raw in
            proc_pidpath(pid, raw.baseAddress, UInt32(raw.count))
        }
        guard count > 0, count < buffer.count,
              let end = buffer.firstIndex(of: 0), end > 0, end <= count,
              let path = String(bytes: buffer[..<end], encoding: .utf8), path.hasPrefix("/") else { return nil }
        return URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath().path
    }

    func matchesNativeHeader(_ text: String) -> Bool {
        // This first line is emitted by the pinned AppSnapshot renderer, before
        // any window title or AX content. It is not text supplied by the model.
        String(text.prefix { $0 != "\n" })
            == "App=\(bundleIdentifier) (pid \(processID))"
    }
}

protocol ComputerAppNativeServing: Sendable {
    func execute(_ request: ComputerAppRequest, gate: ComputerAppCallGate) async throws -> ComputerAppResponse
    func shutdown() async
}

/// Stop and the worker meet at a synchronous boundary immediately before the
/// library call. This also checks live OS grants after any actor-queue delay.
final class ComputerAppCallGate: @unchecked Sendable {
    private let lock = NSLock()
    private let cancellation = DispatchSemaphore(value: 0)
    private var cancelled = false
    private var entered = false
    private let permissionState: @Sendable () -> ComputerPermissionState
    private let proof: AgentRuntime.ComputerMutationExecutionProof?
    private let validateAccess: @Sendable () throws -> Void
    private let scheduledRevocation: ScheduledComputerRevocation?

    init(permissionState: @escaping @Sendable () -> ComputerPermissionState,
         validateAccess: @escaping @Sendable () throws -> Void = {},
         scheduledRevocation: ScheduledComputerRevocation? = nil,
         proof: AgentRuntime.ComputerMutationExecutionProof?) {
        self.permissionState = permissionState
        self.validateAccess = validateAccess
        self.scheduledRevocation = scheduledRevocation
        self.proof = proof
    }

    var hasEnteredNative: Bool { lock.withLock { entered } }
    var isCancelled: Bool { lock.withLock { cancelled } }
    func cancel() {
        lock.withLock { cancelled = true }
        cancellation.signal()
    }
    func wait(seconds: TimeInterval) throws {
        try checkAdmission()
        _ = cancellation.wait(timeout: .now() + seconds)
        try checkAdmission()
    }

    /// `validatingAccess` is false only while the application is being
    /// started: its process appears between two reads then, and the access
    /// check runs once the application is there.
    func wait(for signal: DispatchSemaphore, timeout: TimeInterval, validatingAccess: Bool = true) throws -> Bool {
        let deadline = DispatchTime.now() + timeout
        func check() throws {
            if validatingAccess { try checkAdmission() } else { try checkCancellation() }
        }
        while true {
            try check()
            let completed = signal.wait(timeout: min(deadline, .now() + .milliseconds(25))) == .success
            try check()
            if completed { return true }
            if DispatchTime.now() >= deadline { return false }
        }
    }
    /// A wait Stop and revocation end at once, without the access check.
    func pause(seconds: TimeInterval) throws {
        try checkCancellation()
        _ = cancellation.wait(timeout: .now() + seconds)
        try checkCancellation()
    }
    /// Cheap checkpoints between native reads. Access/code validation stays at
    /// admission boundaries rather than repeating filesystem work per AX node.
    func checkCancellation() throws {
        try lock.withLock {
            guard !cancelled, !Task.isCancelled else { throw CancellationError() }
        }
        try scheduledRevocation?.check()
    }
    func checkAdmission() throws {
        try checkCancellation()
        try validateAccess()
        guard permissionState().isReady else { throw ComputerAppBackendError.permissionRequired }
        try checkCancellation()
    }
    func enterNative(validateObservation: () throws -> Void = {}) throws {
        try checkAdmission()
        // AX validation and access checks can call another process or inspect
        // code on disk. Stop must never wait for them to release this lock.
        try validateObservation()
        try checkAdmission()
        try lock.withLock {
            guard !cancelled, !Task.isCancelled else { throw CancellationError() }
            let markEntry = { self.entered = true; self.proof?.markNativeEntry() }
            if let scheduledRevocation { try scheduledRevocation.withAdmission(markEntry) }
            else { markEntry() }
        }
    }
}

/// A synchronous session is owned exclusively by OpenComputerAppWorker.
/// The factory is a deterministic test seam, not another automation backend.
protocol ComputerAppNativeSession {
    var defersNativeEntry: Bool { get }
    func validateBeforeEntry(_ request: ComputerAppRequest, process: ComputerAppProcessIdentity,
                             gate: ComputerAppCallGate) throws
    func execute(_ request: ComputerAppRequest, gate: ComputerAppCallGate) throws -> ComputerAppResponse
}

extension ComputerAppNativeSession {
    var defersNativeEntry: Bool { false }
    func validateBeforeEntry(_ request: ComputerAppRequest, process: ComputerAppProcessIdentity,
                             gate: ComputerAppCallGate) throws { }
}

enum ComputerAppPointerPolicy {
    static func enabled(_ raw: String?) -> Bool {
        ["1", "true", "yes", "on"].contains(raw?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? "")
    }
    static func validate(tool: String, globalFallbackEnabled: Bool) throws {
        if globalFallbackEnabled && ["click", "scroll", "drag"].contains(tool) {
            throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.unsafePointerConfiguration.rawValue)
        }
    }
}

private final class OpenFailure: @unchecked Sendable {
    private let lock = NSLock()
    private var error: Error?
    func record(_ error: Error?) { lock.withLock { self.error = error } }
    var failed: Bool { lock.withLock { error != nil } }
}

/// When a closed application is started for a call, by the launcher of a
/// scheduled run or of a chat run: the application its grant names.
enum ComputerAppLaunchPolicy {
    /// A read or a navigation starts the application. Every other action
    /// names an element of an observation a closed application cannot have,
    /// and an application the run itself quit stays closed.
    static func startsApplication(for tool: String, quitByRun: Bool) -> Bool {
        !quitByRun && (tool == "get_app_state" || tool == ComputerAppBrowserPolicy.openURLToolName)
    }
}

/// Starts the allowed application behind the user's work. The run never
/// chooses what is opened: for a scheduled task it is the copy whose code was
/// checked for the task's grant; for a chat, where the chat's app was allowed.
struct ComputerAppLauncher: Sendable {
    var isRunning: @Sendable () -> Bool
    /// The allowed copy, after its sealed bundle was checked.
    var location: @Sendable () throws -> URL
    /// Asks the system to open it without bringing it forward.
    var open: @Sendable (URL, @escaping @Sendable (Error?) -> Void) -> Void
    /// True once the application has finished launching and can be read.
    var isReady: @Sendable () -> Bool
    /// How long the system may take to answer, and the application to come
    /// up, before the launch counts as failed. Not a limit on the run's work.
    var openTimeout: TimeInterval = 120
    var readyTimeout: TimeInterval = 120
    /// A started application draws its first window a moment after it reports ready.
    var settle: TimeInterval = 1

    static let failed = ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.appLaunchFailed.rawValue)

    /// Returns true when it started the application. A refused or silent
    /// launch throws `failed`, which pauses the run; a changed or missing
    /// application throws what the grant's check said.
    @discardableResult
    func launchIfNeeded(gate: ComputerAppCallGate) throws -> Bool {
        try gate.checkCancellation()
        guard !isRunning() else { return false }
        let url = try location()
        let opened = DispatchSemaphore(value: 0)
        let failure = OpenFailure()
        try gate.checkCancellation()
        open(url) { error in
            failure.record(error)
            opened.signal()
        }
        guard try gate.wait(for: opened, timeout: openTimeout, validatingAccess: false), !failure.failed else {
            throw Self.failed
        }
        let deadline = Date().addingTimeInterval(readyTimeout)
        while !isReady() {
            guard Date() < deadline else { throw Self.failed }
            try gate.pause(seconds: 0.1)
        }
        if settle > 0 { try gate.pause(seconds: settle) }
        return true
    }

    /// The application starts behind whatever the user is doing.
    static func backgroundConfiguration() -> NSWorkspace.OpenConfiguration {
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.activates = false
        configuration.addsToRecentItems = false
        return configuration
    }

    /// Where a chat's application is opened: where it was when it was allowed,
    /// while that place still holds an application with its bundle identifier;
    /// otherwise where LaunchServices has the identifier now. A chat grant names
    /// a bundle identifier, not signed code, so nothing more is checked here.
    static func chatLocation(bundleIdentifier: String, allowed: URL?,
                             bundleIdentifierAt: (URL) -> String? = Self.bundleIdentifier(at:),
                             registered: (String) -> URL? = {
                                 NSWorkspace.shared.urlForApplication(withBundleIdentifier: $0)
                             }) throws -> URL {
        for url in [allowed, registered(bundleIdentifier)].compactMap({ $0 })
        where bundleIdentifierAt(url) == bundleIdentifier {
            return url
        }
        throw failed
    }

    /// Read from the bundle on disk each time; `Bundle` caches what it read once.
    private static func bundleIdentifier(at url: URL) -> String? {
        let info = CFBundleCopyInfoDictionaryForURL(url as CFURL) as? [String: Any]
        return info?[kCFBundleIdentifierKey as String] as? String
    }

    /// Starts the application allowed in a chat, behind the user's work.
    static func system(bundleIdentifier bundle: String, allowedLocation: URL?) -> Self {
        .init(
            isRunning: {
                NSRunningApplication.runningApplications(withBundleIdentifier: bundle).contains { !$0.isTerminated }
            },
            location: { try chatLocation(bundleIdentifier: bundle, allowed: allowedLocation) },
            open: { url, completion in
                NSWorkspace.shared.openApplication(at: url, configuration: backgroundConfiguration()) { _, error in
                    completion(error)
                }
            },
            isReady: {
                NSRunningApplication.runningApplications(withBundleIdentifier: bundle)
                    .contains { !$0.isTerminated && $0.isFinishedLaunching }
                    && ComputerAppProcessIdentity.live(bundleIdentifier: bundle) != nil
            })
    }

    static func system(for identity: ScheduledAppCodeIdentity) -> Self {
        let bundle = identity.bundleIdentifier
        return .init(
            isRunning: {
                NSRunningApplication.runningApplications(withBundleIdentifier: bundle).contains { !$0.isTerminated }
            },
            location: { try identity.resolvedLocation() },
            open: { url, completion in
                NSWorkspace.shared.openApplication(at: url, configuration: backgroundConfiguration()) { _, error in
                    completion(error)
                }
            },
            isReady: {
                NSRunningApplication.runningApplications(withBundleIdentifier: bundle)
                    .contains { !$0.isTerminated && $0.isFinishedLaunching }
                    && ComputerAppProcessIdentity.live(bundleIdentifier: bundle) != nil
            })
    }
}

/// The production navigation waits, with injectable native callbacks for deterministic tests.
enum ComputerAppURLNavigation {
    static func open(url: URL, gate: ComputerAppCallGate,
                     state: () throws -> ComputerAppResponse,
                     launch: (@escaping @Sendable (Error?) -> Void) -> Void) throws -> ComputerAppResponse {
        func readState() throws -> ComputerAppResponse? {
            try gate.checkAdmission()
            let result: ComputerAppResponse?
            do { result = try state() }
            catch is CancellationError { throw CancellationError() }
            catch { result = nil }
            try gate.checkAdmission()
            return result
        }
        let before = try readState().flatMap { ComputerAppBrowserPage.pageURL(in: $0.text) }
        let opened = DispatchSemaphore(value: 0)
        let failure = OpenFailure()
        try gate.checkAdmission()
        launch { error in
            failure.record(error)
            opened.signal()
        }
        guard try gate.wait(for: opened, timeout: 10), !failure.failed else {
            throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeFailure.rawValue)
        }

        let deadline = Date().addingTimeInterval(ComputerAppBrowserPage.loadTimeoutSeconds)
        var latest: ComputerAppResponse?
        while Date() < deadline {
            try gate.wait(seconds: 0.5)
            guard let current = try readState(), !current.isError else { continue }
            latest = current
            guard let page = ComputerAppBrowserPage.pageURL(in: current.text) else { continue }
            if ComputerAppBrowserPage.sameHost(page, url.absoluteString) || (before != nil && page != before) {
                // The first matching read often precedes the page body.
                try gate.wait(seconds: 1.0)
                return try readState().flatMap { $0.isError ? nil : $0 } ?? current
            }
        }
        guard let latest else { throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeStateUnavailable.rawValue) }
        return ComputerAppResponse(text: latest.text + "\n" + ComputerAppBrowserPage.stillLoadingNotice,
                                   images: latest.images, isError: false)
    }
}

final class OpenComputerAppNativeSession: ComputerAppNativeSession {
    var defersNativeEntry: Bool { true }
    private let service = ComputerUseService(accessibilityTrusted: {
        SystemComputerPermissionClient.shared.status(for: .accessibility) == .allowed
    })
    private let targets: ComputerAppAXTargets
    private let globalFallbackEnabled: Bool
    private let nativeOverride: ((ComputerAppRequest, ComputerAppCallGate) throws -> ComputerAppResponse)?
    private var prepared: ComputerAppAXTargets.Prepared?
    private var preparedProcess: ComputerAppProcessIdentity?
    private var nativeProcess: ComputerAppProcessIdentity?
    private var nativeIndexes: Set<Int> = []
    private var nativeTargets: [Int: String] = [:]
    private var preparedNativeRequest: ComputerAppRequest?
    private var missingTarget = false
    private var recoveredObservation: ComputerAppAXObservation?

    init(access: any ComputerAppAXAccess = SystemComputerAppAXAccess(), indexes: ComputerAppTargetIndexes = .init(),
         environment: [String: String] = ProcessInfo.processInfo.environment,
         nativeOverride: ((ComputerAppRequest, ComputerAppCallGate) throws -> ComputerAppResponse)? = nil) {
        targets = ComputerAppAXTargets(access: access, indexes: indexes)
        globalFallbackEnabled = ComputerAppPointerPolicy.enabled(environment["OPEN_COMPUTER_USE_ALLOW_GLOBAL_POINTER_FALLBACKS"])
        self.nativeOverride = nativeOverride
    }
    func validateBeforeEntry(_ request: ComputerAppRequest, process: ComputerAppProcessIdentity,
                             gate: ComputerAppCallGate) throws {
        try ComputerAppPointerPolicy.validate(tool: request.name, globalFallbackEnabled: globalFallbackEnabled)
        preparedNativeRequest = nil
        missingTarget = false; recoveredObservation = nil
        do {
        if request.name == ComputerAppBrowserPolicy.openURLToolName,
           ComputerAppBrowserPolicy.isBrowser(process.bundleIdentifier) {
            // URL navigation has no element target. Its result supplies the
            // first observation; process and grant checks still apply.
            prepared = nil
        } else if request.name != "get_app_state", nativeProcess == process {
            preparedNativeRequest = try nativeRequest(request)
            prepared = nil
        } else {
            switch try targets.prepareRecovering(request, process: process,
                                                  checkCancellation: { try gate.checkCancellation() }) {
            case .ready(let value): prepared = value
            case .missing(let observation):
                prepared = nil; missingTarget = true; recoveredObservation = observation
            }
        }
        if let prepared { try targets.validate(prepared) }
        } catch ComputerAppBackendError.observationRequired {
            // An earlier action/navigation replaces the published indexes.
            // A stale identity action must give the model the current page,
            // without interpreting the old index as a new native target.
            guard ["click", "scroll", "perform_secondary_action"].contains(request.name),
                  let fields = try JSONSerialization.jsonObject(with: request.argumentsJSON) as? [String: Any],
                  let index = fields["element_index"] as? NSNumber,
                  CFGetTypeID(index) != CFBooleanGetTypeID(), index.doubleValue.isFinite,
                  index.doubleValue >= 0, index.doubleValue.rounded() == index.doubleValue,
                  index.doubleValue < Double(Int.max) else { throw ComputerAppBackendError.observationRequired }
            prepared = nil; preparedNativeRequest = nil
            missingTarget = true; recoveredObservation = nil
        }
        preparedProcess = process
    }
    func execute(_ request: ComputerAppRequest, gate: ComputerAppCallGate) throws -> ComputerAppResponse {
        defer { prepared = nil; preparedProcess = nil; preparedNativeRequest = nil; missingTarget = false; recoveredObservation = nil }
        guard let process = preparedProcess else { throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeStateUnavailable.rawValue) }
        if let recoveredObservation {
            try targets.validateWindow(process, geometry: false)
            try gate.checkAdmission()
            return .init(text: recoveredObservation.text + "\n" + Self.missingTargetNotice, images: [], isError: false)
        }
        let ownsAction = try prepared.map { try targets.perform($0, gate: gate) } ?? false
        var actionReceipt = ownsAction ? prepared.flatMap { targets.actionReceipt($0, request: request) } : nil
        var native: ComputerAppResponse?
        if !ownsAction && request.name != "get_app_state" && !missingTarget {
            try gate.enterNative { if let prepared { try targets.validate(prepared) } }
            let result = try nativeResponse(preparedNativeRequest ?? request, gate: gate)
            if result.isError || result.applicationTerminated { clearObservation(); return result }
            native = result
            actionReceipt = forwardedActionReceipt(request)
        }
        let exactValue = prepared.flatMap { targets.verifyExactValue($0) }
        if missingTarget || request.name == "get_app_state" || (request.observationMode == .visual && native == nil) {
            native = try readNative(process, request: request, gate: gate)
        }
        if let native {
            guard !native.isError else { clearObservation(); return native }
            guard process.matchesNativeHeader(native.text) else {
                clearObservation()
                throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeProcessChanged.rawValue)
            }
        }
        try gate.checkAdmission()
        do {
            let observation = try targets.observe(process, checkCancellation: { try gate.checkCancellation() })
            if let native, ComputerAppBrowserPolicy.isBrowser(process.bundleIdentifier),
               ComputerAppBrowserPage.pageURL(in: native.text) != nil,
               ComputerAppBrowserPage.pageURL(in: observation.text) == nil {
                // A surviving toolbar is not a usable page observation when
                // all of the native snapshot's web content was unreadable.
                throw ComputerAppBackendError.observationRequired
            }
            try targets.validateWindow(process)
            try gate.checkAdmission()
            nativeProcess = nil; nativeIndexes.removeAll(); nativeTargets.removeAll()
            let effect = missingTarget ? "\n" + Self.missingTargetNotice
                : prepared.map { prepared in
                    let hint = prepared.before == observation.facts ? Self.commandKeyHint(request).map { "\n" + $0 } ?? "" : ""
                    return "\n" + targets.effect(prepared, after: observation, exactValueConfirmed: exactValue) + hint
                } ?? ""
            return .init(text: Self.inserting(actionReceipt, into: observation.text + effect), images: request.observationMode == .visual ? native?.images ?? [] : [], isError: false)
        } catch ComputerAppBackendError.observationRequired {
            // Observation failure is recoverable using the same native cache
            // whose indexes we return. Never downgrade a failed retained action
            // validation: those checks run before this observation-only catch.
            targets.clear()
            let snapshot: ComputerAppResponse
            if let native { snapshot = native }
            else { snapshot = try readNative(process, request: request, gate: gate) }
            try gate.checkAdmission()
            guard !snapshot.isError else { clearObservation(); return snapshot }
            guard process.matchesNativeHeader(snapshot.text) else {
                clearObservation()
                throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeProcessChanged.rawValue)
            }
            let notice = (missingTarget ? "\n" + Self.missingTargetNotice : "") + "\n[Native application snapshot: retained AX checks are unavailable. Use only these current native indexes. For text replacement use set_value; append and keyboard modes require retained targets.]"
            let marker = "\n[Some native application targets were omitted.]"
            let textLimit = ComputerAppBackend.maxTextBytes - notice.utf8.count
            let text = snapshot.text.utf8.count <= textLimit ? snapshot.text
                : ChatContentPolicy.boundedFragment(snapshot.text, maximumBytes: textLimit - marker.utf8.count).value + marker
            let published = try ComputerAppBackend.bounded(.init(text: Self.inserting(actionReceipt, into: text + notice), images: snapshot.images, isError: false))
            nativeProcess = process
            nativeIndexes = Set(published.text.split(separator: "\n").compactMap { line in
                let fields = line.split(whereSeparator: \.isWhitespace)
                guard fields.count > 1, let index = Int(fields[0]), index >= 0,
                      index < ComputerAppTargetIndexes.firstRetainedIndex else { return nil }
                return index
            })
            nativeTargets.removeAll()
            for line in published.text.split(separator: "\n") {
                let fields = line.split(whereSeparator: \.isWhitespace)
                guard let first = fields.first, let index = Int(first), nativeIndexes.contains(index), nativeTargets[index] == nil else { continue }
                nativeTargets[index] = ComputerUsePolicy.boundedString(fields.dropFirst().joined(separator: " "))
            }
            return published
        }
    }

    /// Control+letter is a real key on macOS (text editing), so it is sent as
    /// asked; only when nothing changed is the model told that application
    /// commands such as Close and Quit are bound to Command.
    static func commandKeyHint(_ request: ComputerAppRequest) -> String? {
        guard request.name == "press_key",
              let fields = (try? JSONSerialization.jsonObject(with: request.argumentsJSON)) as? [String: Any],
              let key = fields["key"] as? String, let parsed = try? KeyPressParser.parse(key),
              parsed.displayValue.count == 1, ("a"..."z").contains(parsed.displayValue),
              parsed.modifiers.contains(where: { $0.flag == .maskControl }),
              parsed.modifiers.allSatisfy({ $0.flag == .maskControl || $0.flag == .maskShift }) else { return nil }
        let shift = parsed.modifiers.contains { $0.flag == .maskShift } ? "shift+" : ""
        return commandKeyHintPrefix + ", not Ctrl: for the Command shortcut press key=\"cmd+\(shift)\(parsed.displayValue)\".]"
    }
    /// Status lines starting so are kept by the browser page view and the short live result.
    static let commandKeyHintPrefix = "[On macOS, Command shortcuts use Cmd"

    static let missingTargetNotice = "[Element no longer exists or cannot be identified uniquely. No action was performed. Here is the current application state; use its current indexes.]"

    private static func inserting(_ receipt: String?, into text: String) -> String {
        guard let receipt, let newline = text.firstIndex(of: "\n") else {
            return text + (receipt.map { "\n" + $0 } ?? "")
        }
        return String(text[...newline]) + receipt + "\n" + text[text.index(after: newline)...]
    }

    private func forwardedActionReceipt(_ request: ComputerAppRequest) -> String {
        let fields = ((try? JSONSerialization.jsonObject(with: request.argumentsJSON)) as? [String: Any]) ?? [:]
        let detail: String
        if let index = fields["element_index"] as? NSNumber, let target = nativeTargets[index.intValue] {
            detail = "element_index=\(index.intValue); target=\"\(AgentToolbox.boundedUTF8(ApprovalTextSanitizer.escaped(target), maximumBytes: 512))\""
        } else if let key = fields["key"] as? String {
            detail = "key=\"\(ApprovalTextSanitizer.escaped(ComputerUsePolicy.boundedString(key)))\"; keyboard input, no AX element target"
        } else {
            detail = "no AX element target"
        }
        return "[LLMmini action: dispatched \(request.name); \(detail). Verify the fresh application state below.]"
    }

    private func clearObservation() {
        targets.clear(); nativeProcess = nil; nativeIndexes.removeAll(); nativeTargets.removeAll()
    }

    private func readNative(_ process: ComputerAppProcessIdentity, request: ComputerAppRequest, gate: ComputerAppCallGate) throws -> ComputerAppResponse {
        let data = try JSONSerialization.data(withJSONObject: ["app": process.bundleIdentifier], options: [.sortedKeys])
        try gate.enterNative()
        return try nativeResponse(.init(name: "get_app_state", argumentsJSON: data,
                                        observationMode: request.observationMode), gate: gate)
    }

    private func nativeRequest(_ request: ComputerAppRequest) throws -> ComputerAppRequest {
        guard var fields = try JSONSerialization.jsonObject(with: request.argumentsJSON) as? [String: Any] else {
            throw ComputerAppBackendError.invalidRequest("Arguments must be a JSON object.")
        }
        if let raw = fields["element_index"] {
            guard let number = raw as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                  number.doubleValue.rounded() == number.doubleValue,
                  number.doubleValue >= 0, number.doubleValue < Double(ComputerAppTargetIndexes.firstRetainedIndex),
                  nativeIndexes.contains(number.intValue) else { throw ComputerAppBackendError.observationRequired }
        }
        var name = request.name
        if name == "type_text" {
            guard fields["mode"] as? String == "replace", fields["element_index"] != nil else {
                throw ComputerAppBackendError.invalidRequest("Append and keyboard modes require retained AX targets. Use set_value with a current native index for complete text replacement.")
            }
            name = "set_value"; fields["value"] = fields.removeValue(forKey: "text"); fields.removeValue(forKey: "mode")
        }
        return .init(name: name, argumentsJSON: try JSONSerialization.data(withJSONObject: fields, options: [.sortedKeys]),
                     observationMode: request.observationMode)
    }

    private func nativeResponse(_ request: ComputerAppRequest, gate: ComputerAppCallGate) throws -> ComputerAppResponse {
        if let nativeOverride { return try nativeOverride(request, gate) }
        guard var arguments = try JSONSerialization.jsonObject(with: request.argumentsJSON) as? [String: Any] else {
            throw ComputerAppBackendError.invalidRequest("Arguments must be a JSON object.")
        }
        if let index = arguments["element_index"] as? NSNumber { arguments["element_index"] = index.stringValue }
        if request.name == ComputerAppBrowserPolicy.openURLToolName {
            return try openURL(arguments, observationMode: request.observationMode, gate: gate)
        }
        return try response(ComputerUseToolDispatcher(service: service).callTool(name: request.name, arguments: arguments),
                            observationMode: request.observationMode)
    }

    /// Opens through LaunchServices, then reads the kit's own state until the
    /// focused web area shows the new address. A redirect (consent, sign-in,
    /// shortened link) still counts once the page left its previous address.
    private func openURL(_ arguments: [String: Any], observationMode: ComputerAppObservationMode, gate: ComputerAppCallGate) throws -> ComputerAppResponse {
        guard let bundleID = arguments["app"] as? String, let raw = arguments["url"] as? String,
              ComputerAppBrowserPolicy.isBrowser(bundleID) else {
            throw ComputerAppBackendError.invalidRequest("open_url is available only for an approved web browser.")
        }
        let url = try ComputerAppBrowserPolicy.validatedURL(raw)
        guard let application = NSRunningApplication.runningApplications(withBundleIdentifier: bundleID)
                .first(where: { !$0.isTerminated }),
              let applicationURL = application.bundleURL else {
            throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.appUnavailable.rawValue)
        }
        let state: () throws -> ComputerAppResponse = { [self] in
            try response(ComputerUseToolDispatcher(service: service).callTool(name: "get_app_state", arguments: ["app": bundleID]),
                         observationMode: observationMode)
        }
        return try ComputerAppURLNavigation.open(url: url, gate: gate, state: state) { completion in
            let configuration = NSWorkspace.OpenConfiguration()
            configuration.activates = false
            configuration.addsToRecentItems = false
            NSWorkspace.shared.open([url], withApplicationAt: applicationURL, configuration: configuration) { _, error in
                completion(error)
            }
        }
    }

    private func response(_ result: ToolCallResult, observationMode: ComputerAppObservationMode) throws -> ComputerAppResponse {
        let dictionary = result.asDictionary
        var text: [String] = []
        var images: [ComputerAppImage] = []
        for item in dictionary["content"] as? [[String: Any]] ?? [] {
            switch item["type"] as? String {
            case "text":
                if let value = item["text"] as? String { text.append(value) }
            case "image":
                // The pinned library still captures internally. Accessible mode
                // omits image decoding, retention and model input entirely.
                if observationMode == .accessibleText { continue }
                guard images.isEmpty, item["mimeType"] as? String == "image/png",
                      let encoded = item["data"] as? String,
                      encoded.utf8.count <= ((ComputerAppBackend.maxImageBytes + 2) / 3) * 4,
                      let data = Data(base64Encoded: encoded),
                      let source = CGImageSourceCreateWithData(data as CFData, nil),
                      let info = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
                      let width = info[kCGImagePropertyPixelWidth] as? NSNumber,
                      let height = info[kCGImagePropertyPixelHeight] as? NSNumber else {
                    throw ComputerAppBackendError.invalidOutput("Screenshot encoding exceeds the supported bounds.")
                }
                images.append(ComputerAppImage(pngData: data, width: width.intValue, height: height.intValue))
            default: throw ComputerAppBackendError.invalidOutput("Unsupported result content.")
            }
        }
        return try ComputerAppBackend.bounded(ComputerAppResponse(text: text.joined(separator: "\n"), images: images, isError: result.isError))
    }
}

enum ComputerAppTerminationState: Equatable, Sendable {
    case running, terminated, changed

    static func live(_ original: ComputerAppProcessIdentity) -> Self {
        if ComputerAppProcessIdentity.live(bundleIdentifier: original.bundleIdentifier) == original {
            return .running
        }
        // A failed identity read is not proof of exit. Require kernel absence
        // and an empty application catalog, rejecting replacements/ambiguity.
        let result = kill(original.processID, 0)
        let error = errno
        guard result == -1, error == ESRCH,
              NSRunningApplication.runningApplications(withBundleIdentifier: original.bundleIdentifier)
                .allSatisfy(\.isTerminated) else { return .changed }
        return .terminated
    }
}

/// The upstream press_key always refreshes afterward and its resolver can
/// relaunch a just-closed app. Only the exact quit shortcut uses this bounded,
/// PID-directed path; all ordinary input remains with the pinned native kit.
private final class ComputerAppPreparedQuit: @unchecked Sendable {
    let target: ComputerAppProcessIdentity
    let events: [CGEvent]

    init(key: String, target: ComputerAppProcessIdentity) throws {
        guard target.processID != getpid(), target.bundleIdentifier != Bundle.main.bundleIdentifier else {
            throw ComputerAppBackendError.invalidRequest("Computer access cannot quit its own host.")
        }
        let parsed = try KeyPressParser.parse(key)
        guard OpenComputerAppWorker.isQuitShortcut(parsed) else {
            throw ComputerAppBackendError.invalidRequest("Expected the application quit shortcut.")
        }
        self.target = target
        var events: [CGEvent] = []
        var flags: CGEventFlags = []
        for modifier in parsed.modifiers {
            guard let event = CGEvent(keyboardEventSource: nil, virtualKey: modifier.keyCode, keyDown: true) else {
                throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeEventCreationFailed.rawValue)
            }
            flags.insert(modifier.flag)
            event.flags = flags
            events.append(event)
        }
        for down in [true, false] {
            guard let event = CGEvent(keyboardEventSource: nil, virtualKey: parsed.keyCode, keyDown: down) else {
                throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeEventCreationFailed.rawValue)
            }
            event.flags = flags
            events.append(event)
        }
        for modifier in parsed.modifiers.reversed() {
            guard let event = CGEvent(keyboardEventSource: nil, virtualKey: modifier.keyCode, keyDown: false) else {
                throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeEventCreationFailed.rawValue)
            }
            event.flags = flags
            events.append(event)
            flags.remove(modifier.flag)
        }
        self.events = events
    }

    func post() throws {
        for event in events {
            if ComputerAppTerminationState.live(target) == .terminated { return }
            guard ComputerAppProcessIdentity.live(bundleIdentifier: target.bundleIdentifier) == target else {
                throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeProcessChanged.rawValue)
            }
            event.postToPid(target.processID)
        }
    }
}

/// No main-actor isolation: the upstream synchronous service and its capture
/// waits run on this serial worker, leaving SwiftUI free to handle Stop.
actor OpenComputerAppWorker: ComputerAppNativeServing {
    private let processIdentity: @Sendable (String) -> ComputerAppProcessIdentity?
    private let makeSession: @Sendable () -> any ComputerAppNativeSession
    private let prepareQuit: @Sendable (String, ComputerAppProcessIdentity) throws -> @Sendable () throws -> Void
    private let terminationState: @Sendable (ComputerAppProcessIdentity) -> ComputerAppTerminationState
    private let waitForTermination: @Sendable () async throws -> Void
    private var session: (any ComputerAppNativeSession)?
    private var observedProcess: ComputerAppProcessIdentity?
    private var terminatedProcess: ComputerAppProcessIdentity?

    nonisolated static func isQuitShortcut(_ parsed: ParsedKeyPress) -> Bool {
        parsed.displayValue == "q" && !parsed.modifiers.isEmpty
            && parsed.modifiers.allSatisfy { $0.flag == .maskCommand }
    }

    init() {
        processIdentity = { ComputerAppProcessIdentity.live(bundleIdentifier: $0) }
        let indexes = ComputerAppTargetIndexes()
        makeSession = { OpenComputerAppNativeSession(indexes: indexes) }
        prepareQuit = { key, target in
            let prepared = try ComputerAppPreparedQuit(key: key, target: target)
            return { try prepared.post() }
        }
        terminationState = { ComputerAppTerminationState.live($0) }
        waitForTermination = { try await Task.sleep(for: .milliseconds(100)) }
        session = makeSession()
    }

    init(processIdentity: @escaping @Sendable (String) -> ComputerAppProcessIdentity?,
         makeSession: @escaping @Sendable () -> any ComputerAppNativeSession,
         prepareQuit: @escaping @Sendable (String, ComputerAppProcessIdentity) throws -> @Sendable () throws -> Void = { _, _ in
             throw ComputerAppBackendError.invalidRequest("A quit dispatcher is not configured.")
         },
         terminationState: @escaping @Sendable (ComputerAppProcessIdentity) -> ComputerAppTerminationState = { _ in .changed },
         waitForTermination: @escaping @Sendable () async throws -> Void = { try await Task.sleep(for: .milliseconds(100)) }) {
        self.processIdentity = processIdentity
        self.makeSession = makeSession
        self.prepareQuit = prepareQuit
        self.terminationState = terminationState
        self.waitForTermination = waitForTermination
        session = makeSession()
    }

    func execute(_ request: ComputerAppRequest, gate: ComputerAppCallGate) async throws -> ComputerAppResponse {
        do {
            guard let arguments = try JSONSerialization.jsonObject(with: request.argumentsJSON) as? [String: Any],
                  let bundleIdentifier = arguments["app"] as? String else {
                throw ComputerAppBackendError.invalidRequest("Arguments must identify the bound application.")
            }
            if let terminatedProcess {
                guard request.name == "get_app_state", terminationState(terminatedProcess) == .terminated else {
                    throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.appUnavailable.rawValue)
                }
                try gate.checkAdmission()
                return Self.terminatedResponse
            }
            guard let session else { throw ComputerAppBackendError.stopped }
            let mutation = request.name != "get_app_state"
            guard let original = processIdentity(bundleIdentifier) else {
                // Never invoke the upstream resolver for a known absent app:
                // its fallback launches applications, including on reads.
                throw mutation ? ComputerAppBackendError.observationRequired
                    : ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.appUnavailable.rawValue)
            }
            let quit: (@Sendable () throws -> Void)?
            if request.name == "press_key", let key = arguments["key"] as? String {
                let parsed = try KeyPressParser.parse(key)
                if Self.isQuitShortcut(parsed) {
                    guard original.processID != getpid(), original.bundleIdentifier != Bundle.main.bundleIdentifier else {
                        throw ComputerAppBackendError.invalidRequest("Computer access cannot quit its own host.")
                    }
                }
                quit = Self.isQuitShortcut(parsed) ? try prepareQuit(key, original) : nil
            } else {
                quit = nil
            }
            let validateEntry = {
                let enteredProcess = self.processIdentity(bundleIdentifier)
                guard enteredProcess == original else {
                    throw mutation ? ComputerAppBackendError.observationRequired
                        : ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeProcessChanged.rawValue)
                }
                let needsObservation = mutation && !(request.name == ComputerAppBrowserPolicy.openURLToolName
                    && ComputerAppBrowserPolicy.isBrowser(bundleIdentifier))
                if needsObservation {
                    guard let observedProcess = self.observedProcess, enteredProcess == observedProcess else {
                        throw ComputerAppBackendError.observationRequired
                    }
                }
                try session.validateBeforeEntry(request, process: original, gate: gate)
            }
            if session.defersNativeEntry && quit == nil {
                try gate.checkAdmission(); try validateEntry()
            } else { try gate.enterNative(validateObservation: validateEntry) }
            if let quit {
                try quit()
                for _ in 0..<30 {
                    try gate.checkAdmission()
                    switch terminationState(original) {
                    case .terminated:
                        observedProcess = nil
                        terminatedProcess = original
                        self.session = nil
                        return Self.terminatedResponse
                    case .changed:
                        throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeProcessChanged.rawValue)
                    case .running:
                        try await waitForTermination()
                    }
                }
                throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.terminationUnconfirmed.rawValue)
            }
            let response = try session.execute(request, gate: gate)
            guard !response.isError else {
                invalidateObservationCache()
                return response
            }
            // Do not publish a snapshot that straddled a quit/relaunch, or one
            // from another instance briefly selected by the upstream resolver.
            guard processIdentity(bundleIdentifier) == original,
                  original.matchesNativeHeader(response.text) else {
                throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeProcessChanged.rawValue)
            }
            observedProcess = original
            return response
        } catch {
            invalidateObservationCache()
            // If native entry already happened for a mutation, the backend
            // still converts this failure to unknownMutationOutcome and stops.
            // A pre-entry refusal remains recoverable via explicit observation.
            throw error
        }
    }

    private static var terminatedResponse: ComputerAppResponse {
        ComputerAppResponse(text: ComputerAppDiagnostic.applicationTerminated.message,
                            images: [], isError: false, applicationTerminated: true)
    }

    private func invalidateObservationCache() {
        observedProcess = nil
        // The pinned service has no public cache-clear API. A fresh instance
        // clears AX objects without changing the task's bundle-scoped grant.
        if session != nil { session = makeSession() }
    }

    func shutdown() {
        observedProcess = nil
        terminatedProcess = nil
        session = nil
    }
}
