// verify_app checks a built program through Accessibility. A background
// window may lack key status or accessible names for UI scripting. verify_app
// starts the program in the background as launch_app
// does, runs the model's steps in its window through Accessibility, reads the
// window's text after every step and quits the program. A press (AXPress) and a
// text field's value (AXValue) need no key window; a key is an event posted to
// the program's own process. Nothing here knows a task: a step names whatever
// the window shows.
import Carbon.HIToolbox
import Foundation
import MLXLMCommon

enum AppVerificationPolicy {
    static let toolName = "verify_app"

    static let toolDescription = "Check a program with a window from the workspace without a screenshot: start it in the background, run steps in its window through Accessibility, read the window's text after every step, then quit it. Steps: {\"click\": \"<label>\"} presses the button or control whose title, description or identifier is the label; {\"type\": \"<text>\"} puts the text into the focused text field, or the first one, replacing what it holds (add \"into\": \"<label>\" for another field); {\"key\": \"<key>\"} sends return, escape, delete, tab, space or one character. Add \"index\": 2 to a click to pick the second of several controls with the same label. The result is JSON: launched, window, crashed, elements (labels of the controls), static_texts, after_actions (what changed after each step) and errors. If the window exposes no accessibility elements, launch_app shows a picture of it."

    static var definition: AgentRuntime.ToolDefinition {
        .init(
            name: toolName,
            description: "Start a program with a window from the workspace, press, type and send keys in it through Accessibility and report what the window shows after each step.",
            arguments: [
                // Neither is required here: a call that names the program as
                // launch_app does ("path") is answered, not refused.
                "target": .init(kind: .string, description: "Workspace-relative .app bundle or executable"),
                "path": .init(kind: .string, description: "The same as target"),
                // Checked by the provider: a single step or a step list sent
                // as text is still a list of steps.
                "actions": .init(kind: .json, description: "Steps in order"),
                "read": .init(kind: .json, description: "What to report again after each step"),
            ],
            permission: .processExecution,
            // The check's own limit (AgentHarnessConfiguration.VerifyApp.totalSeconds)
            // ends it first; this leaves time to quit the program.
            timeoutSeconds: 120,
            maximumOutputBytes: 12 * 1_024
        )
    }

    static var toolSpec: ToolSpec {
        let steps = AgentHarnessConfiguration.default.verifyApp.maximumSteps
        return AgentToolbox.spec(
            name: toolName,
            description: toolDescription,
            properties: [
                "target": ["type": "string", "description": "Workspace-relative .app bundle or built executable, as for launch_app"],
                "actions": [
                    "type": "array", "items": ["type": "object"] as [String: any Sendable],
                    "description": "Steps in order, at most \(steps), for example [{\"click\": \"OK\"}, {\"type\": \"hello\"}, {\"key\": \"return\"}]",
                ] as [String: any Sendable],
                "read": [
                    "type": "array",
                    "items": ["type": "string", "enum": AppVerifyRequest.ReadPart.allCases.map(\.rawValue)] as [String: any Sendable],
                    "description": "What to report again after each step when it changed (default: all of title, buttons, static_texts, text_fields)",
                ] as [String: any Sendable],
            ],
            required: ["target"]
        )
    }

    static let accessibilityRequired = "verify_app needs Accessibility access for LLMmini, which only the user can grant in System Settings › Privacy & Security › Accessibility. Nothing was started. Use launch_app to look at the window; do not retry verify_app in a loop for this."

    static let noElements = "The window exposes no accessibility elements, so verify_app can neither press its controls nor read its text, and no step was run. A window drawn without standard controls (a canvas, a Metal or OpenGL view) shows nothing here; launch_app shows a picture of the window."

    static let keyWithoutChange = "nothing changed. A program in the background may not receive keys, so this alone does not show that it ignores the key; check the same action with click"

    static func notAnswering(after step: Int?) -> String {
        guard let step else {
            return "The program stopped answering right after opening its window: its main thread is busy or hung, so the window could not be read and no step was run."
        }
        return "The program stopped answering after step \(step): its main thread is busy or hung, so the window could not be read again and no later step was run."
    }

    /// A product with the same name that a later build of the same package
    /// produced (in .build or in LLMmini's .llmini-build): checking `target`
    /// would show the program as it was before that build. Nil when the
    /// target is the newest one, or is not a SwiftPM product.
    static func newerBuild(of target: AppLaunchTarget, policy: WorkspacePathPolicy) -> String? {
        guard target.bundleURL == nil else { return nil }
        let label = target.executableLabel
        let components = label.split(separator: "/", omittingEmptySubsequences: false)
        guard let index = components.lastIndex(where: { $0 == ".build" || $0 == ".llmini-build" }) else { return nil }
        let package = components[..<index].joined(separator: "/")
        let roots = [package.isEmpty ? ".build" : package + "/.build"]
            + SwiftPMProductLocator.managedBuildRoots(in: SwiftPMProductLocator.managedBuildDirectory(in: package), policy: policy)
        let name = (label as NSString).lastPathComponent
        func modified(_ path: String) -> Date? {
            guard let url = try? policy.existingFileURL(for: path) else { return nil }
            return (try? FileManager.default.attributesOfItem(atPath: url.path))?[.modificationDate] as? Date
        }
        guard let built = modified(label) else { return nil }
        let newer = SwiftPMProductLocator.executables(in: roots, policy: policy)
            .filter { ($0 as NSString).lastPathComponent == name && $0 != label }
            .compactMap { path in modified(path).map { (path, $0) } }
            .filter { $0.1.timeIntervalSince(built) > 1 }
            .max { $0.1 < $1.1 }
        return newer?.0
    }

    static func staleTarget(_ target: String, newer: String) -> String {
        "Error: \(target) is older than \(newer), which a later build produced, so verify_app would check the program as it was before that build. Check \(newer), or build again so that \(target) is current."
    }

    static let partialReading = "The window has more accessibility elements than one reading covers; only the ones read are listed and can be pressed."

    // MARK: Approval

    static func approvalTitle(_ name: String) -> String {
        String(localized: "Launch and check \(ApprovalTextSanitizer.escaped(name))?")
    }

    static func approvalDetail(target: AppLaunchTarget, workspace: URL, steps: [AppVerifyRequest.Step],
                               configuration: AgentHarnessConfiguration.VerifyApp) -> String {
        let seconds = Int(configuration.windowWaitSeconds.rounded(.up))
        var lines = [
            "Workspace: \(ApprovalTextSanitizer.escaped(workspace.path))",
            "Program: \(ApprovalTextSanitizer.escaped(target.executableLabel))",
            "",
        ]
        lines.append(approvalExplanation(seconds: seconds, hasSteps: !steps.isEmpty))
        lines += steps.map { "• " + AgentToolbox.boundedUTF8(ApprovalTextSanitizer.escaped($0.description), maximumBytes: 240) }
        return lines.joined(separator: "\n")
    }

    static func approvalExplanation(seconds: Int, hasSteps: Bool) -> String {
        hasSteps
            ? String(localized: "LLMmini starts this program as this Mac user, waits up to \(seconds) s for its window, performs these steps in it through Accessibility, reads the text the window shows and then quits it. The program is not confined to the workspace. This approval applies to this launch only.")
            : String(localized: "LLMmini starts this program as this Mac user, waits up to \(seconds) s for its window, reads the text it shows through Accessibility and then quits it. The program is not confined to the workspace. This approval applies to this launch only.")
    }
}

// MARK: - The request

struct AppVerifyRequest: Equatable, Sendable {
    enum Step: Equatable, Sendable, CustomStringConvertible {
        case click(String, index: Int?)
        case type(String, into: String?, index: Int?)
        case key(AppVerifyKey)

        /// The step as the result and the approval show it.
        var description: String {
            switch self {
            case .click(let label, let index):
                "click “\(label)”" + (index.map { " #\($0)" } ?? "")
            case .type(let text, let into, let index):
                "type “\(text)”" + (into.map { " into “\($0)”" } ?? "") + (index.map { " #\($0)" } ?? "")
            case .key(let key):
                "key \(key.name)"
            }
        }
    }

    /// What is reported again after each step, when it changed.
    enum ReadPart: String, CaseIterable, Sendable {
        case title, buttons
        case staticTexts = "static_texts"
        case textFields = "text_fields"
    }

    struct Invalid: Error, Equatable {
        let message: String
    }

    var target: String
    var steps: [Step]
    var read: Set<ReadPart> = Set(ReadPart.allCases)
    /// Parts of the request that were understood differently or ignored.
    var notes: [String] = []

    static let stepForms = "Each step is {\"click\": \"<label>\"}, {\"type\": \"<text>\"} or {\"key\": \"<key>\"}, for example [{\"click\": \"OK\"}, {\"type\": \"hello\"}, {\"key\": \"return\"}]."

    static func parse(_ arguments: [String: JSONValue],
                      configuration: AgentHarnessConfiguration.VerifyApp) -> Result<Self, Invalid> {
        let rawTarget = arguments["target"]?.asString() ?? arguments["path"]?.asString()
        guard let target = rawTarget?.trimmingCharacters(in: .whitespacesAndNewlines), !target.isEmpty else {
            return .failure(.init(message: "Error: target is required: the workspace-relative .app bundle or built executable, for example {\"target\": \"Game.app\", \"actions\": [{\"click\": \"New game\"}]}."))
        }
        var request = AppVerifyRequest(target: target, steps: [])
        let rawSteps: [JSONValue]
        switch arguments["actions"].map(structured) {
        case nil, .null?: rawSteps = []
        case .array(let values)?: rawSteps = values
        case .object(let object)?: rawSteps = [.object(object)]
        default: return .failure(.init(message: "Error: actions must be a list of steps. " + stepForms))
        }
        guard rawSteps.count <= configuration.maximumSteps else {
            return .failure(.init(message: "Error: at most \(configuration.maximumSteps) steps fit in one call; split them over several calls."))
        }
        for (offset, raw) in rawSteps.enumerated() {
            switch step(raw, maximumTypedBytes: configuration.maximumTypedBytes) {
            case .success(let step): request.steps.append(step)
            case .failure(let reason): return .failure(.init(message: "Error: step \(offset + 1): \(reason.message)"))
            }
        }
        if let raw = arguments["read"] {
            var names: [String] = []
            switch structured(raw) {
            case .null: break
            case .array(let values):
                for value in values {
                    guard case .string(let name) = value else {
                        return .failure(.init(message: "Error: read must be a list of names: " + ReadPart.allCases.map(\.rawValue).joined(separator: ", ") + "."))
                    }
                    names.append(name)
                }
            case .string(let text):
                names = text.split(whereSeparator: { $0 == "," || $0.isWhitespace }).map(String.init)
            default:
                return .failure(.init(message: "Error: read must be a list of names: " + ReadPart.allCases.map(\.rawValue).joined(separator: ", ") + "."))
            }
            if !names.isEmpty {
                var parts = Set<ReadPart>()
                var unknown: [String] = []
                for name in names {
                    if let found = readPart(name) { parts.formUnion(found) } else { unknown.append(name) }
                }
                if !unknown.isEmpty {
                    request.notes.append("read: ignored " + unknown.map { "\"\(AgentToolbox.boundedUTF8($0, maximumBytes: 40))\"" }.joined(separator: ", ")
                        + "; the names are " + ReadPart.allCases.map(\.rawValue).joined(separator: ", "))
                }
                request.read = parts.isEmpty ? Set(ReadPart.allCases) : parts
            }
        }
        return .success(request)
    }

    /// A list or a step sent as text is decoded the way the runtime decodes
    /// other structured arguments.
    private static func structured(_ value: JSONValue) -> JSONValue {
        guard case .string(let text) = value, let decoded = AgentStructuredArgument.decode(text) else { return value }
        switch decoded {
        case .array, .object: return decoded
        default: return value
        }
    }

    private static func readPart(_ name: String) -> Set<ReadPart>? {
        switch name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().replacingOccurrences(of: "-", with: "_") {
        case "title", "window", "window_title", "windows": [.title]
        case "buttons", "button", "elements", "controls", "labels": [.buttons]
        case "static_texts", "static_text", "texts", "text", "display": [.staticTexts]
        case "text_fields", "text_field", "fields", "values", "inputs": [.textFields]
        case "all": Set(ReadPart.allCases)
        default: nil
        }
    }

    /// A number is the label or text it spells: models send {"click": 7}.
    private static func text(_ value: JSONValue?) -> String? {
        switch value {
        case .string(let text)?: text
        case .int(let number)?: String(number)
        case .double(let number)?: number.rounded() == number && abs(number) < 1e15 ? String(Int(number)) : String(number)
        default: nil
        }
    }

    private static func index(_ value: JSONValue?) -> Result<Int?, Invalid> {
        switch value {
        case nil, .null?: return .success(nil)
        case .int(let number)? where number >= 1: return .success(number)
        case .double(let number)? where number >= 1 && number.rounded() == number && number < 1e6: return .success(Int(number))
        case .string(let text)?: if let number = Int(text), number >= 1 { return .success(number) }
        default: break
        }
        return .failure(.init(message: "index counts the controls with the same label from 1."))
    }

    private static func step(_ raw: JSONValue, maximumTypedBytes: Int) -> Result<Step, Invalid> {
        let object: [String: JSONValue]
        switch raw {
        case .string(let label):
            // A bare label is a click: ["OK", "Cancel"].
            object = ["click": .string(label)]
        case .object(let value):
            object = value
        default:
            return .failure(.init(message: stepForms))
        }
        // {"action": "click", "label": "OK"} is the same step as {"click": "OK"}.
        var fields = object
        if let action = fields.removeValue(forKey: "action")?.asString()?.lowercased() {
            let verb: String
            switch action {
            case "click", "press", "tap": verb = "click"
            case "type", "type_text", "enter_text", "set_text", "input": verb = "type"
            case "key", "press_key", "keypress", "key_press": verb = "key"
            default: return .failure(.init(message: "unknown action \"\(AgentToolbox.boundedUTF8(action, maximumBytes: 40))\". " + stepForms))
            }
            // {"action": "key", "key": "return"} already names its payload.
            if fields[verb] == nil {
                let names = ["label", "target", "element", "title", "text", "value", "key", "name"]
                guard let name = names.first(where: { fields[$0] != nil }), let value = fields.removeValue(forKey: name) else {
                    return .failure(.init(message: stepForms))
                }
                if verb == "type", name != "text", name != "value", fields["into"] == nil {
                    // {"action": "type", "label": "Name", "text": "Ada"}: the label is the field.
                    fields["into"] = value
                    guard let typed = fields.removeValue(forKey: "text") ?? fields.removeValue(forKey: "value") else {
                        return .failure(.init(message: "a type step needs the text to type. " + stepForms))
                    }
                    fields["type"] = typed
                } else {
                    fields[verb] = value
                }
            }
        }
        if let into = fields.removeValue(forKey: "field") ?? fields.removeValue(forKey: "label"), fields["into"] == nil {
            fields["into"] = into
        }
        let verbs = ["click", "type", "key"].filter { fields[$0] != nil }
        guard verbs.count == 1, let verb = verbs.first else { return .failure(.init(message: stepForms)) }
        let allowed: Set<String> = verb == "click" ? ["click", "index"] : verb == "type" ? ["type", "into", "index"] : ["key"]
        let extra = Set(fields.keys).subtracting(allowed).sorted()
        guard extra.isEmpty else {
            return .failure(.init(message: "\(verb) takes no " + extra.map { "\"\(AgentToolbox.boundedUTF8($0, maximumBytes: 40))\"" }.joined(separator: ", ") + ". " + stepForms))
        }
        let chosen: Int?
        switch index(fields["index"]) {
        case .success(let value): chosen = value
        case .failure(let reason): return .failure(reason)
        }
        switch verb {
        case "click":
            guard let label = text(fields["click"])?.trimmingCharacters(in: .whitespacesAndNewlines), !label.isEmpty else {
                return .failure(.init(message: "click needs the label of a control, for example {\"click\": \"OK\"}."))
            }
            return .success(.click(label, index: chosen))
        case "type":
            guard let typed = text(fields["type"]) else {
                return .failure(.init(message: "type needs the text to type, for example {\"type\": \"hello\"}."))
            }
            guard typed.utf8.count <= maximumTypedBytes else {
                return .failure(.init(message: "one type step holds at most \(maximumTypedBytes) bytes of text."))
            }
            var into: String?
            if let raw = fields["into"] {
                guard let label = text(raw)?.trimmingCharacters(in: .whitespacesAndNewlines), !label.isEmpty else {
                    return .failure(.init(message: "into names the label of a text field."))
                }
                into = label
            }
            return .success(.type(typed, into: into, index: chosen))
        default:
            guard let name = text(fields["key"]), let key = AppVerifyKey(name) else {
                return .failure(.init(message: "key is one of return, escape, delete, tab, space or a single character such as 7, + or a; key combinations with command, option or control are not sent."))
            }
            return .success(.key(key))
        }
    }
}

// MARK: - Keys

/// One key the check sends. Characters are typed with the key that makes them
/// on the current keyboard layout, so a key equivalent sees the same
/// character as the text.
enum AppVerifyKey: Equatable, Sendable {
    case `return`, escape, delete, tab, space
    case character(String)

    init?(_ text: String) {
        if text.count == 1, let character = text.first {
            switch character {
            case "\r", "\n": self = .return
            case "\t": self = .tab
            case " ": self = .space
            default:
                guard !character.unicodeScalars.contains(where: { $0.properties.generalCategory == .control }),
                      !character.isWhitespace else { return nil }
                self = .character(text)
            }
            return
        }
        switch text.trimmingCharacters(in: .whitespaces).lowercased() {
        case "return", "enter": self = .return
        case "escape", "esc": self = .escape
        case "delete", "backspace", "back_space": self = .delete
        case "tab": self = .tab
        case "space", "spacebar": self = .space
        default: return nil
        }
    }

    var name: String {
        switch self {
        case .return: "return"
        case .escape: "escape"
        case .delete: "delete"
        case .tab: "tab"
        case .space: "space"
        case .character(let text): text
        }
    }

    /// The text the key event carries.
    var characters: String {
        switch self {
        case .return: "\r"
        case .escape: "\u{1B}"
        case .delete: "\u{7F}"
        case .tab: "\t"
        case .space: " "
        case .character(let text): text
        }
    }

    /// The key code of a key that is the same on every layout.
    var fixedKeyCode: UInt16? {
        switch self {
        case .return: UInt16(kVK_Return)
        case .escape: UInt16(kVK_Escape)
        case .delete: UInt16(kVK_Delete)
        case .tab: UInt16(kVK_Tab)
        case .space: UInt16(kVK_Space)
        case .character: nil
        }
    }

    struct Stroke: Equatable, Sendable {
        let keyCode: UInt16
        let shift: Bool
    }

    private static let usKeys: [Character: Int] = [
        "a": kVK_ANSI_A, "b": kVK_ANSI_B, "c": kVK_ANSI_C, "d": kVK_ANSI_D, "e": kVK_ANSI_E, "f": kVK_ANSI_F,
        "g": kVK_ANSI_G, "h": kVK_ANSI_H, "i": kVK_ANSI_I, "j": kVK_ANSI_J, "k": kVK_ANSI_K, "l": kVK_ANSI_L,
        "m": kVK_ANSI_M, "n": kVK_ANSI_N, "o": kVK_ANSI_O, "p": kVK_ANSI_P, "q": kVK_ANSI_Q, "r": kVK_ANSI_R,
        "s": kVK_ANSI_S, "t": kVK_ANSI_T, "u": kVK_ANSI_U, "v": kVK_ANSI_V, "w": kVK_ANSI_W, "x": kVK_ANSI_X,
        "y": kVK_ANSI_Y, "z": kVK_ANSI_Z,
        "0": kVK_ANSI_0, "1": kVK_ANSI_1, "2": kVK_ANSI_2, "3": kVK_ANSI_3, "4": kVK_ANSI_4,
        "5": kVK_ANSI_5, "6": kVK_ANSI_6, "7": kVK_ANSI_7, "8": kVK_ANSI_8, "9": kVK_ANSI_9,
        "-": kVK_ANSI_Minus, "=": kVK_ANSI_Equal, "[": kVK_ANSI_LeftBracket, "]": kVK_ANSI_RightBracket,
        "\\": kVK_ANSI_Backslash, ";": kVK_ANSI_Semicolon, "'": kVK_ANSI_Quote, ",": kVK_ANSI_Comma,
        ".": kVK_ANSI_Period, "/": kVK_ANSI_Slash, "`": kVK_ANSI_Grave,
    ]
    private static let usShifted: [Character: Character] = [
        "!": "1", "@": "2", "#": "3", "$": "4", "%": "5", "^": "6", "&": "7", "*": "8", "(": "9", ")": "0",
        "_": "-", "+": "=", "{": "[", "}": "]", "|": "\\", ":": ";", "\"": "'", "<": ",", ">": ".",
        "?": "/", "~": "`",
    ]

    /// The key and Shift that type `text` on a US keyboard.
    static func usStroke(for text: String) -> Stroke? {
        guard text.count == 1, let character = text.first else { return nil }
        if let code = usKeys[character] { return .init(keyCode: UInt16(code), shift: false) }
        if let base = usShifted[character], let code = usKeys[base] { return .init(keyCode: UInt16(code), shift: true) }
        if character.isUppercase, let lower = character.lowercased().first, let code = usKeys[lower] {
            return .init(keyCode: UInt16(code), shift: true)
        }
        return nil
    }

    /// The key and Shift that type `text` on a layout, given what each key
    /// types there: the US key when the layout agrees, then any main key, then
    /// the keypad. Nil when no key types it.
    static func stroke(for text: String, translate: (UInt16, Bool) -> String?) -> Stroke? {
        if let us = usStroke(for: text), translate(us.keyCode, us.shift) == text { return us }
        let mainKeys = (UInt16(0)...UInt16(0x32)).filter { ![UInt16(kVK_Return), UInt16(kVK_Tab)].contains($0) }
        for shift in [false, true] {
            for code in mainKeys where translate(code, shift) == text { return .init(keyCode: code, shift: shift) }
        }
        for code in UInt16(0x41)...UInt16(0x5C) where translate(code, false) == text {
            return .init(keyCode: code, shift: false)
        }
        return nil
    }
}

// MARK: - What a reading of the window holds

/// One accessibility element as the check reads it. `handle` refers to the
/// element only until the next reading.
struct AppVerifyElement: Equatable, Sendable {
    var handle: Int
    var role: String
    var subrole: String? = nil
    var title = ""
    /// AXDescription: a SwiftUI control's accessibility label is often here.
    var detail = ""
    var identifier = ""
    var value: String? = nil
    var placeholder = ""
    var enabled = true
    var focused = false
    var actions: [String] = []
    var valueSettable = false
    var secure = false
    /// Below a control: a button's own label texts are not the window's texts.
    var insideControl = false
    var window = 0
}

struct AppVerifyTree: Equatable, Sendable {
    struct Window: Equatable, Sendable {
        var title: String
        var handle: Int
    }

    var windows: [Window] = []
    /// In reading order: depth first, as the window lays them out.
    var elements: [AppVerifyElement] = []
    /// The reading stopped at a bound before it saw every element.
    var truncated = false
    /// The program did not answer the reading in time (AX cannot complete): its
    /// main thread is busy or hung. What the reading holds is not the window.
    var unanswered = false
}

/// The rules that turn accessibility elements into what the model sees and names.
enum AppVerifyElements {
    static let pressActions = ["AXPress", "AXConfirm", "AXPick", "AXOpen"]
    static let textInputRoles: Set<String> = ["AXTextField", "AXTextArea", "AXComboBox", "AXSearchField", "AXSecureTextField"]
    static let controlRoles: Set<String> = textInputRoles.union([
        "AXButton", "AXCheckBox", "AXRadioButton", "AXPopUpButton", "AXMenuButton", "AXLink", "AXSlider",
        "AXIncrementor", "AXDisclosureTriangle", "AXMenuItem",
    ])
    /// Window chrome and scroll bar parts are not the program's controls.
    static let chromeSubroles: Set<String> = [
        "AXCloseButton", "AXMinimizeButton", "AXZoomButton", "AXFullScreenButton",
        "AXIncrementArrow", "AXDecrementArrow", "AXIncrementPage", "AXDecrementPage",
    ]

    static func isChrome(_ element: AppVerifyElement) -> Bool {
        element.subrole.map(chromeSubroles.contains) == true
            || ["AXScrollBar", "AXValueIndicator", "AXGrowArea"].contains(element.role)
    }

    static func isTextInput(_ element: AppVerifyElement) -> Bool {
        textInputRoles.contains(element.role) || element.secure
    }

    static func pressAction(_ element: AppVerifyElement) -> String? {
        pressActions.first(where: element.actions.contains)
    }

    static func isControl(_ element: AppVerifyElement) -> Bool {
        !isChrome(element) && (controlRoles.contains(element.role) || pressAction(element) != nil)
    }

    /// The controls the result lists: a pressable container (a SwiftUI view
    /// with a tap action) only when it has a label of its own.
    static func isListed(_ element: AppVerifyElement) -> Bool {
        isControl(element) && (controlRoles.contains(element.role) || !label(element).isEmpty)
    }

    /// Below a control, texts are the control's label. A pressable container
    /// keeps its texts: they are what the window shows.
    static func ownsItsTexts(_ element: AppVerifyElement) -> Bool {
        !isChrome(element) && controlRoles.contains(element.role)
    }

    /// The names a step may use for the element.
    static func names(_ element: AppVerifyElement) -> [String] {
        var names = [element.title, element.detail, element.identifier, element.placeholder]
        if element.role == "AXStaticText", let value = element.value { names.append(value) }
        return names.map(trimmed).filter { !$0.isEmpty }
    }

    static func label(_ element: AppVerifyElement) -> String {
        for name in [element.title, element.detail].map(trimmed) where !name.isEmpty { return name }
        if isTextInput(element), !trimmed(element.placeholder).isEmpty { return trimmed(element.placeholder) }
        if element.role == "AXStaticText", let value = element.value, !trimmed(value).isEmpty { return trimmed(value) }
        return trimmed(element.identifier)
    }

    /// What kind of control it is, when it is not a plain button.
    static func kind(_ element: AppVerifyElement) -> String? {
        if element.secure { return "secure text field" }
        switch element.role {
        case "AXButton": return nil
        case "AXCheckBox": return element.subrole == "AXSwitch" ? "switch" : "checkbox"
        case "AXRadioButton": return "radio button"
        case "AXPopUpButton": return "pop-up"
        case "AXMenuButton": return "menu button"
        case "AXLink": return "link"
        case "AXSlider": return "slider"
        case "AXIncrementor": return "stepper"
        case "AXDisclosureTriangle": return "disclosure"
        case "AXMenuItem": return "menu item"
        case "AXTextField": return element.subrole == "AXSearchField" ? "search field" : "text field"
        case "AXTextArea": return "text area"
        case "AXComboBox": return "combo box"
        case "AXSearchField": return "search field"
        default:
            let role = element.role.hasPrefix("AX") ? String(element.role.dropFirst(2)) : element.role
            return role.reduce(into: "") { result, character in
                if character.isUppercase, !result.isEmpty { result.append(" ") }
                result += character.lowercased()
            }
        }
    }

    /// The label the result lists: "OK", "Dark mode (checkbox: on)",
    /// "Unit (pop-up: Miles)", "Save (disabled)", "(unlabelled button)".
    static func shownLabel(_ element: AppVerifyElement) -> String {
        let name = label(element)
        var details: [String] = []
        let kindName = kind(element)
        if var kindText = kindName {
            if let state = state(element) { kindText += ": " + state }
            details.append(kindText)
        }
        if !element.enabled { details.append("disabled") }
        if name.isEmpty {
            return "(unlabelled " + ([kindName ?? "button"] + (element.enabled ? [] : ["disabled"])).joined(separator: ", ") + ")"
        }
        return details.isEmpty ? name : name + " (" + details.joined(separator: ", ") + ")"
    }

    private static func state(_ element: AppVerifyElement) -> String? {
        let value = element.value.map(trimmed)
        switch element.role {
        case "AXCheckBox", "AXRadioButton":
            switch value {
            case "1": return "on"
            case "0": return "off"
            case "2": return "mixed"
            default: return nil
            }
        case "AXPopUpButton", "AXSlider", "AXIncrementor":
            guard let value, !value.isEmpty, value != label(element) else { return nil }
            return value
        default:
            return nil
        }
    }

    /// The text an element shows in the window, when it is a static text.
    static func staticText(_ element: AppVerifyElement) -> String? {
        guard element.role == "AXStaticText", !element.insideControl, !isChrome(element) else { return nil }
        for candidate in [element.value ?? "", element.title, element.detail].map(trimmed) where !candidate.isEmpty {
            return candidate
        }
        return nil
    }

    static func trimmed(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// Case, compatibility forms, spacing and the dash a font draws for minus
    /// do not make two labels different.
    static func folded(_ text: String) -> String {
        let dashes: Set<Unicode.Scalar> = ["\u{2010}", "\u{2011}", "\u{2012}", "\u{2013}", "\u{2014}", "\u{2015}", "\u{2212}", "\u{FE58}", "\u{FE63}", "\u{FF0D}"]
        let normalized = text.precomposedStringWithCompatibilityMapping.lowercased()
        var scalars = String.UnicodeScalarView()
        for scalar in normalized.unicodeScalars { scalars.append(dashes.contains(scalar) ? "-" : scalar) }
        return String(scalars).split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
    }

    /// A label copied from the result's list keeps its " (checkbox: on)" and
    /// " ×3"; both are dropped before matching.
    static func strippedLabel(_ label: String) -> String {
        var text = trimmed(label)
        if let range = text.range(of: #" ×[0-9]+$"#, options: .regularExpression) { text.removeSubrange(range) }
        guard text.hasSuffix(")"), let open = text.range(of: " (", options: .backwards) else { return text }
        let inner = text[open.upperBound..<text.index(before: text.endIndex)]
        let annotations = ["checkbox", "switch", "radio button", "pop-up", "menu button", "link", "slider", "stepper",
                           "disclosure", "menu item", "text field", "text area", "combo box", "search field",
                           "secure text field", "disabled", "static text", "image", "cell", "row", "group"]
        guard annotations.contains(where: { inner == $0 || inner.hasPrefix($0 + ":") || inner.hasPrefix($0 + ",") }) else { return text }
        return String(text[..<open.lowerBound])
    }

    enum Purpose { case press, text }

    struct Match: Equatable {
        let element: AppVerifyElement
        let note: String?
    }

    /// The element a step names: an exact name first, then a folded one; a
    /// control before a text with the same words; `index` among equals.
    static func resolve(_ label: String, index: Int?, in tree: AppVerifyTree, purpose: Purpose,
                        configuration: AgentHarnessConfiguration.VerifyApp) -> Result<Match, AppVerifyRequest.Invalid> {
        let candidates = tree.elements.filter { !isChrome($0) && (purpose == .press || isTextInput($0)) }
        let wanted = [trimmed(label), strippedLabel(label)]
        var matches: [AppVerifyElement] = []
        for exact in [true, false] where matches.isEmpty {
            for name in wanted where matches.isEmpty {
                let key = exact ? name : folded(name)
                matches = candidates.filter { element in
                    names(element).contains { (exact ? $0 : folded($0)) == key }
                }
            }
        }
        if purpose == .press, matches.contains(where: isControl) { matches = matches.filter(isControl) }
        let kindName = purpose == .text ? "text field" : "element"
        guard !matches.isEmpty else {
            return .failure(.init(message: "no \(kindName) labelled \"\(bounded(label, configuration))\"; "
                + labelList(tree, purpose: purpose, configuration: configuration)))
        }
        if let index {
            guard index <= matches.count else {
                return .failure(.init(message: "only \(matches.count) \(kindName)\(matches.count == 1 ? " is" : "s are") labelled \"\(bounded(label, configuration))\"; index \(index) does not exist"))
            }
            return .success(.init(element: matches[index - 1], note: nil))
        }
        let note = matches.count > 1
            ? "\(matches.count) \(kindName)s are labelled \"\(bounded(label, configuration))\"; used the first (add \"index\" to pick another)"
            : nil
        return .success(.init(element: matches[0], note: note))
    }

    /// "labels are: …", bounded, for an error.
    static func labelList(_ tree: AppVerifyTree, purpose: Purpose, configuration: AgentHarnessConfiguration.VerifyApp) -> String {
        let elements = tree.elements.filter { purpose == .text ? isTextInput($0) : isListed($0) }
        let labels = AppVerifyObservation.grouped(elements.map(shownLabel))
        guard !labels.isEmpty else {
            return purpose == .text ? "the window has no text field" : "the window has no controls with a label"
        }
        let shown = labels.prefix(max(1, configuration.maximumLabelsInError)).map { bounded($0, configuration) }
        return (purpose == .text ? "text fields are: " : "labels are: ") + shown.joined(separator: ", ")
            + (labels.count > shown.count ? ", … (\(labels.count - shown.count) more)" : "")
    }

    static func bounded(_ text: String, _ configuration: AgentHarnessConfiguration.VerifyApp) -> String {
        AgentToolbox.boundedUTF8(text, maximumBytes: max(8, configuration.maximumTextBytes))
    }
}

/// What one reading shows the model: window titles, control labels, texts and
/// text field values, in reading order.
struct AppVerifyObservation: Equatable, Sendable {
    struct Field: Equatable, Sendable {
        let label: String
        let value: String
    }

    var windowTitles: [String] = []
    var labels: [String] = []
    var texts: [String] = []
    var fields: [Field] = []
    var truncated = false

    init() {}

    init(_ tree: AppVerifyTree) {
        windowTitles = tree.windows.map { AppVerifyElements.trimmed($0.title) }
        for element in tree.elements where !AppVerifyElements.isChrome(element) {
            if AppVerifyElements.isListed(element) { labels.append(AppVerifyElements.shownLabel(element)) }
            if let text = AppVerifyElements.staticText(element) { texts.append(text) }
            if AppVerifyElements.isTextInput(element) {
                let label = AppVerifyElements.label(element)
                fields.append(.init(label: label.isEmpty ? "(unlabelled)" : label,
                                    value: element.secure ? "(secure)" : element.value ?? ""))
            }
        }
        truncated = tree.truncated
    }

    var isEmpty: Bool { labels.isEmpty && texts.isEmpty && fields.isEmpty }

    /// Equal labels once, with their count: ["Delete ×3", "Add"].
    static func grouped(_ labels: [String]) -> [String] {
        var order: [String] = []
        var counts: [String: Int] = [:]
        for label in labels {
            if counts[label] == nil { order.append(label) }
            counts[label, default: 0] += 1
        }
        return order.map { counts[$0, default: 1] > 1 ? "\($0) ×\(counts[$0, default: 1])" : $0 }
    }

    /// The items of `new` that `old` does not hold, counting repeats.
    static func added(_ new: [String], to old: [String]) -> [String] {
        var remaining = Dictionary(old.map { ($0, 1) }, uniquingKeysWith: +)
        var result: [String] = []
        for item in new {
            if let count = remaining[item], count > 0 { remaining[item] = count - 1 } else { result.append(item) }
        }
        return result
    }
}

// MARK: - The seam to a real program

enum AppVerifyProcessState: Equatable, Sendable {
    case running
    /// A child process: its exit status, or the signal that ended it.
    case exited(status: Int32, signal: Bool)
    /// A bundle started by Launch Services, which reports no exit status.
    case exitedWithoutStatus
}

enum AppVerifyActionResult: Equatable, Sendable {
    case done
    /// The program did not answer within the request timeout; the step may still have happened.
    case unconfirmed
    case failed(String)
}

/// Everything verify_app does to a real program goes through here: the
/// launch, the window, the accessibility reading and the steps. One host
/// serves one call. Tests replace it, so no test starts a program or touches
/// Accessibility.
protocol AppVerificationHost: Sendable {
    /// Whether LLMmini may read and press other programs' controls. Asking never shows a prompt.
    func accessibilityAllowed() async -> Bool
    func launch(_ target: AppLaunchTarget, workspaceRoot: URL, owner: TerminalBackgroundProcesses.Owner?) async throws
    func processState() async -> AppVerifyProcessState
    /// Whether the program shows a window yet.
    func hasWindow() async -> Bool
    /// Gives focus back to the app that was in front, if the program took it.
    func restoreFocus() async
    /// Reads the program's windows; earlier handles stop referring to anything.
    func read() async -> AppVerifyTree
    func press(_ handle: Int, action: String) async -> AppVerifyActionResult
    /// Makes a text field the window's focused element, without bringing the program to the front.
    func focus(_ handle: Int) async
    func setValue(_ text: String, on handle: Int) async -> AppVerifyActionResult
    func value(of handle: Int) async -> String?
    func post(_ key: AppVerifyKey) async -> AppVerifyActionResult
    /// The accessibility layout findings launch_app reports for the window
    /// (AppWindowInspector.layoutFindings); nil when the window could not be
    /// looked at, which is not the same as a clean layout.
    func layoutFindings() async -> [String]?
    /// The end of what the program printed, when its output can be read.
    func output() async -> String?
    /// Stops the program; false when it could not be stopped.
    func stop() async -> Bool
}

// MARK: - The check

struct AppVerifier: Sendable {
    let host: any AppVerificationHost
    let configuration: AgentHarnessConfiguration.VerifyApp

    /// Runs the check and always stops what it started. Throws only on
    /// cancellation (after stopping the program) or when the program could not
    /// be stopped (`GitChildControl.CleanupFailure`).
    func run(_ request: AppVerifyRequest, target: AppLaunchTarget, workspaceRoot: URL,
             owner: TerminalBackgroundProcesses.Owner?) async throws -> AppVerifyReport {
        var report = AppVerifyReport(read: request.read)
        report.notes = request.notes
        guard await host.accessibilityAllowed() else {
            report.errors.append(AppVerificationPolicy.accessibilityRequired)
            return report
        }
        try Task.checkCancellation()
        let started = ContinuousClock.now
        report.launchAttempted = true
        do {
            try await host.launch(target, workspaceRoot: workspaceRoot, owner: owner)
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            report.errors.append("Could not start \(target.executableLabel): \(error.localizedDescription)")
            return report
        }
        report.launched = true
        do {
            try await observe(request, into: &report, started: started)
        } catch {
            guard await host.stop() else { throw GitChildControl.CleanupFailure() }
            throw error
        }
        report.stopped = await host.stop()
        return report
    }

    private func sleep(_ seconds: Double) async throws {
        guard seconds > 0 else { try Task.checkCancellation(); return }
        try await Task.sleep(for: .seconds(seconds))
    }

    private func observe(_ request: AppVerifyRequest, into report: inout AppVerifyReport,
                         started: ContinuousClock.Instant) async throws {
        let windowDeadline = started + .seconds(max(0, configuration.windowWaitSeconds))
        let totalDeadline = started + .seconds(max(0, configuration.totalSeconds))
        var state = await host.processState()
        var windowShown = false
        while state == .running {
            if await host.hasWindow() { windowShown = true; break }
            guard ContinuousClock.now < windowDeadline else { break }
            try await sleep(configuration.pollSeconds)
            state = await host.processState()
        }
        guard state == .running else {
            let output = await host.output()
            report.recordExit(state, when: "before showing a window", output: output, configuration)
            return
        }
        guard windowShown else {
            report.errors.append("No window appeared within \(Self.seconds(configuration.windowWaitSeconds)) s, so the program was stopped. A menu-bar-only or command-line program has no window to show.")
            if let output = await host.output() { report.output = AgentToolbox.boundedUTF8(output, maximumBytes: configuration.maximumOutputBytes) }
            return
        }
        report.windowShown = true
        await host.restoreFocus()
        try await sleep(configuration.launchSettleSeconds)
        var tree = try await answeredReading()
        let elementDeadline = ContinuousClock.now + .seconds(max(0, configuration.elementWaitSeconds))
        while !tree.unanswered, AppVerifyObservation(tree).isEmpty, ContinuousClock.now < elementDeadline {
            guard await host.processState() == .running else { break }
            try await sleep(configuration.pollSeconds)
            tree = try await answeredReading()
        }
        state = await host.processState()
        guard state == .running else {
            let output = await host.output()
            report.recordExit(state, when: "right after opening its window", output: output, configuration)
            return
        }
        await host.restoreFocus()
        guard !tree.unanswered else {
            // A hung program is not a window without accessibility elements.
            report.errors.append(AppVerificationPolicy.notAnswering(after: nil))
            return
        }
        var observation = AppVerifyObservation(tree)
        report.initial = observation
        guard !observation.isEmpty else {
            report.errors.append(AppVerificationPolicy.noElements)
            return
        }
        if observation.truncated { report.notes.append(AppVerificationPolicy.partialReading) }
        // Where launch_app looks: the window as it opens, before any step.
        report.layoutFindings = await host.layoutFindings()
        for (offset, step) in request.steps.enumerated() {
            let number = offset + 1
            let later = request.steps.count - number
            guard ContinuousClock.now < totalDeadline else {
                report.errors.append("The check reached its limit of \(Self.seconds(configuration.totalSeconds)) s before step \(number); \(later + 1) step\(later == 0 ? " was" : "s were") not run.")
                return
            }
            try Task.checkCancellation()
            var entry = AppVerifyReport.StepEntry(step: step)
            switch await perform(step, in: tree) {
            case .failure(let reason):
                // An element gone because the program died is no missing label.
                state = await host.processState()
                guard state == .running else {
                    let output = await host.output()
                    report.recordExit(state, when: number == 1 ? "before step 1" : "after step \(number - 1)",
                                      output: output, configuration)
                    return
                }
                entry.error = reason.message
                report.steps.append(entry)
                report.errors.append("step \(number) failed" + (later > 0 ? "; the \(later) step\(later == 1 ? "" : "s") after it \(later == 1 ? "was" : "were") not run" : ""))
                return
            case .success(let performed):
                entry.notes += performed.notes
                try await sleep(configuration.stepSettleSeconds)
                if let field = performed.field, !field.secure { entry.value = await host.value(of: field.handle) }
                state = await host.processState()
                guard state == .running else {
                    entry.crashed = true
                    report.steps.append(entry)
                    let output = await host.output()
                    report.recordExit(state, when: "after step \(number) (\(step))", output: output, configuration)
                    return
                }
                await host.restoreFocus()
                var next = try await answeredReading()
                // An unconfirmed action followed by an empty window is the
                // program not answering, not a change: read it again.
                if !next.unanswered, performed.unconfirmed, AppVerifyObservation(next).isEmpty, !observation.isEmpty {
                    next.unanswered = true
                    next = try await answeredReading(retrying: next)
                }
                state = await host.processState()
                guard state == .running else {
                    entry.crashed = true
                    report.steps.append(entry)
                    let output = await host.output()
                    report.recordExit(state, when: "after step \(number) (\(step))", output: output, configuration)
                    return
                }
                guard !next.unanswered else {
                    entry.notAnswering = true
                    report.steps.append(entry)
                    report.errors.append(AppVerificationPolicy.notAnswering(after: number))
                    return
                }
                let nextObservation = AppVerifyObservation(next)
                entry.changes = AppVerifyReport.Changes(from: observation, to: nextObservation, read: request.read,
                                                        configuration: configuration)
                if case .key = step, entry.changes.isEmpty { entry.notes.append(AppVerificationPolicy.keyWithoutChange) }
                report.steps.append(entry)
                if nextObservation.truncated, !report.notes.contains(AppVerificationPolicy.partialReading) {
                    report.notes.append(AppVerificationPolicy.partialReading)
                }
                tree = next
                observation = nextObservation
            }
        }
        // Work an action started can end the program after the last reading.
        if !request.steps.isEmpty {
            try await sleep(configuration.stepSettleSeconds)
            state = await host.processState()
            if state != .running {
                let output = await host.output()
                report.recordExit(state, when: "after step \(request.steps.count), the last one", output: output, configuration)
            }
        }
    }

    /// A reading the program answered, read again for a while when it did not
    /// (or `retrying` a reading already judged unanswered); still `unanswered`
    /// when the program never answered or ended meanwhile.
    private func answeredReading(retrying first: AppVerifyTree? = nil) async throws -> AppVerifyTree {
        var tree: AppVerifyTree
        if let first { tree = first } else { tree = await host.read() }
        guard tree.unanswered else { return tree }
        let deadline = ContinuousClock.now + .seconds(max(0, configuration.unansweredWaitSeconds))
        while tree.unanswered, ContinuousClock.now < deadline {
            guard await host.processState() == .running else { return tree }
            try await sleep(configuration.pollSeconds)
            tree = await host.read()
        }
        return tree
    }

    private struct Performed {
        var field: AppVerifyElement? = nil
        var notes: [String] = []
        /// The program did not confirm the action in time.
        var unconfirmed = false
    }

    private func perform(_ step: AppVerifyRequest.Step, in tree: AppVerifyTree) async -> Result<Performed, AppVerifyRequest.Invalid> {
        switch step {
        case .click(let label, let index):
            let match: AppVerifyElements.Match
            switch AppVerifyElements.resolve(label, index: index, in: tree, purpose: .press, configuration: configuration) {
            case .failure(let reason): return .failure(reason)
            case .success(let value): match = value
            }
            let element = match.element
            var notes = match.note.map { [$0] } ?? []
            if AppVerifyElements.isTextInput(element) {
                // A click on a text field puts the focus there, as it does for a person.
                await host.focus(element.handle)
                notes.append("focused the text field")
                return .success(.init(notes: notes))
            }
            let shown = AppVerifyElements.bounded(label, configuration)
            guard element.enabled else { return .failure(.init(message: "\"\(shown)\" is disabled")) }
            guard let action = AppVerifyElements.pressAction(element)
                    ?? (AppVerifyElements.controlRoles.contains(element.role) ? "AXPress" : nil) else {
                let kind = AppVerifyElements.kind(element) ?? "button"
                return .failure(.init(message: "\"\(shown)\" is a \(kind), not a control that can be pressed; "
                    + AppVerifyElements.labelList(tree, purpose: .press, configuration: configuration)))
            }
            var unconfirmed = false
            switch await host.press(element.handle, action: action) {
            case .done: break
            case .unconfirmed:
                unconfirmed = true
                notes.append("the program did not confirm the press in time; the reading below shows what happened")
            case .failed(let reason): return .failure(.init(message: "pressing \"\(shown)\" failed: \(reason)"))
            }
            return .success(.init(notes: notes, unconfirmed: unconfirmed))
        case .type(let text, let into, let index):
            let field: AppVerifyElement
            var notes: [String] = []
            if let into {
                switch AppVerifyElements.resolve(into, index: index, in: tree, purpose: .text, configuration: configuration) {
                case .failure(let reason): return .failure(reason)
                case .success(let match): field = match.element; notes += match.note.map { [$0] } ?? []
                }
            } else {
                let fields = tree.elements.filter { AppVerifyElements.isTextInput($0) && !AppVerifyElements.isChrome($0) }
                let usable = fields.filter(\.enabled)
                let chosen = index.flatMap { $0 <= usable.count ? usable[$0 - 1] : nil }
                    ?? (index == nil ? (usable.first(where: \.focused) ?? usable.first) : nil)
                guard let chosen else {
                    if let index, index > usable.count {
                        return .failure(.init(message: "the window has \(usable.count) text field\(usable.count == 1 ? "" : "s") that accept text; index \(index) does not exist"))
                    }
                    return .failure(.init(message: (fields.isEmpty ? "the window has no text field" : "every text field in the window is disabled")
                        + "; " + AppVerifyElements.labelList(tree, purpose: .press, configuration: configuration)))
                }
                field = chosen
            }
            let name = AppVerifyElements.bounded(AppVerifyElements.label(field).isEmpty ? "(unlabelled)" : AppVerifyElements.label(field), configuration)
            guard field.enabled else { return .failure(.init(message: "the text field \"\(name)\" is disabled")) }
            guard field.valueSettable else {
                return .failure(.init(message: "the text field \"\(name)\" does not accept text through Accessibility"))
            }
            await host.focus(field.handle)
            var unconfirmed = false
            switch await host.setValue(text, on: field.handle) {
            case .done: break
            case .unconfirmed:
                unconfirmed = true
                notes.append("the program did not confirm the text in time; the reading below shows what happened")
            case .failed(let reason): return .failure(.init(message: "typing into \"\(name)\" failed: \(reason)"))
            }
            if into == nil { notes.insert("typed into \"\(name)\"", at: 0) }
            return .success(.init(field: field, notes: notes, unconfirmed: unconfirmed))
        case .key(let key):
            switch await host.post(key) {
            case .done: return .success(.init())
            case .unconfirmed: return .success(.init(unconfirmed: true))
            case .failed(let reason): return .failure(.init(message: "sending the key \(key.name) failed: \(reason)"))
            }
        }
    }

    static func seconds(_ value: Double) -> String {
        value.rounded() == value ? String(Int(value)) : String(format: "%.1f", value)
    }
}

// MARK: - The result

struct AppVerifyReport: Equatable, Sendable {
    /// What changed between two readings, limited to what `read` asks for.
    struct Changes: Equatable, Sendable {
        var windowTitles: [String]? = nil
        var labelsAdded: [String] = []
        var labelsRemoved: [String] = []
        var texts: [String]? = nil
        var textsAdded: [String] = []
        var textsRemoved: [String] = []
        var fields: [AppVerifyObservation.Field] = []

        init() {}

        init(from old: AppVerifyObservation, to new: AppVerifyObservation, read: Set<AppVerifyRequest.ReadPart>,
             configuration: AgentHarnessConfiguration.VerifyApp) {
            if read.contains(.title), new.windowTitles != old.windowTitles { windowTitles = new.windowTitles }
            if read.contains(.buttons), new.labels != old.labels {
                labelsAdded = AppVerifyObservation.added(new.labels, to: old.labels)
                labelsRemoved = AppVerifyObservation.added(old.labels, to: new.labels)
            }
            if read.contains(.staticTexts), new.texts != old.texts {
                // A short reading is shown whole; a long one shows what came and went.
                if new.texts.count <= max(1, configuration.maximumWholeTexts) {
                    texts = new.texts
                } else {
                    textsAdded = AppVerifyObservation.added(new.texts, to: old.texts)
                    textsRemoved = AppVerifyObservation.added(old.texts, to: new.texts)
                    if textsAdded.isEmpty, textsRemoved.isEmpty { texts = new.texts }
                }
            }
            if read.contains(.textFields), new.fields != old.fields {
                fields = new.fields.enumerated().filter { offset, field in
                    offset >= old.fields.count || old.fields[offset] != field
                }.map(\.element)
            }
        }

        var isEmpty: Bool {
            windowTitles == nil && labelsAdded.isEmpty && labelsRemoved.isEmpty && texts == nil
                && textsAdded.isEmpty && textsRemoved.isEmpty && fields.isEmpty
        }
    }

    struct StepEntry: Equatable, Sendable {
        let step: AppVerifyRequest.Step
        var value: String? = nil
        var changes = Changes()
        var notes: [String] = []
        var error: String? = nil
        var crashed = false
        /// The program did not answer the reading after this step.
        var notAnswering = false
    }

    var read: Set<AppVerifyRequest.ReadPart>
    var launchAttempted = false
    var launched = false
    var windowShown = false
    var crashed = false
    /// How the program ended by itself: "status 3 after step 2 (click “=”)".
    var exit: String? = nil
    var output: String? = nil
    var initial: AppVerifyObservation? = nil
    /// launch_app's accessibility layout findings for the opened window; nil
    /// when they could not be read. A passing check's receipt keeps them.
    var layoutFindings: [String]? = nil
    var steps: [StepEntry] = []
    var errors: [String] = []
    var notes: [String] = []
    /// The program was stopped at the end (or never started).
    var stopped = true

    var succeeded: Bool { launched && windowShown && !crashed && exit == nil && errors.isEmpty && stopped }

    mutating func recordExit(_ state: AppVerifyProcessState, when: String, output: String?,
                             _ configuration: AgentHarnessConfiguration.VerifyApp) {
        switch state {
        case .running:
            return
        case .exited(let status, let signal):
            crashed = signal || status != 0
            exit = (signal ? "signal \(status)" + (Self.signalNames[status].map { " (\($0))" } ?? "") : "status \(status)") + " " + when
        case .exitedWithoutStatus:
            crashed = true
            exit = "ended " + when + "; Launch Services reports no exit status or output for a bundle"
        }
        if let output, !output.isEmpty { self.output = AgentToolbox.boundedUTF8(output, maximumBytes: configuration.maximumOutputBytes) }
        errors.append(crashed ? "The program crashed \(when)." : "The program quit by itself \(when) with status 0.")
    }

    private static let signalNames: [Int32: String] = [
        SIGILL: "SIGILL", SIGTRAP: "SIGTRAP", SIGABRT: "SIGABRT", SIGFPE: "SIGFPE", SIGBUS: "SIGBUS",
        SIGSEGV: "SIGSEGV", SIGKILL: "SIGKILL", SIGTERM: "SIGTERM",
    ]

    /// The result as compact JSON. Each list, each text and the whole result
    /// are bounded; steps that do not fit are named instead of shown.
    func text(_ configuration: AgentHarnessConfiguration.VerifyApp) -> String {
        let budget = max(1_024, configuration.maximumResultBytes)
        var labels = max(1, configuration.maximumLabels)
        var texts = max(1, configuration.maximumTexts)
        var head = headFields(labels: labels, texts: texts, configuration)
        // Long labels and texts are the head's only unbounded share: halve the
        // lists until the head leaves room for the steps.
        while Self.size(head) > budget * 3 / 5, labels > 4 || texts > 4 {
            labels = max(4, labels / 2); texts = max(4, texts / 2)
            head = headFields(labels: labels, texts: texts, configuration)
        }
        var tail: [String] = [Self.field("errors", Self.array(errors.map { Self.string(bounded($0, 600)) }))]
        if !notes.isEmpty { tail.append(Self.field("notes", Self.array(notes.map { Self.string(bounded($0, 600)) }))) }
        // One step may show at most a quarter of the result: its lists shrink first.
        let rendered = steps.map { step -> String in
            var limit = max(1, configuration.maximumTexts)
            var text = entry(step, limit: limit, configuration)
            while text.utf8.count > budget / 4, limit > 2 {
                limit = max(2, limit / 2)
                text = entry(step, limit: limit, configuration)
            }
            return text
        }
        var shown = rendered
        if !rendered.isEmpty {
            func total(_ entries: [String]) -> Int {
                Self.size(head) + Self.size(tail) + entries.reduce(0) { $0 + $1.utf8.count + 4 } + 32
            }
            if total(shown) > budget {
                // Keep the first steps and the last one; name the ones between.
                let last = rendered[rendered.count - 1]
                var first: [String] = []
                for item in rendered.dropLast() {
                    let marker = Self.omitted(from: first.count + 1, to: rendered.count - 1)
                    guard total(first + [item, marker, last]) <= budget else { break }
                    first.append(item)
                }
                let marker = Self.omitted(from: first.count + 1, to: rendered.count - 1)
                shown = first + [marker, last]
                if total(shown) > budget { shown = [Self.omitted(from: 1, to: rendered.count)] }
            }
            head.append(Self.field("after_actions", "[\n  " + shown.joined(separator: ",\n  ") + "]"))
        }
        return "{" + (head + tail).joined(separator: ",\n ") + "}"
    }

    private func headFields(labels: Int, texts: Int, _ configuration: AgentHarnessConfiguration.VerifyApp) -> [String] {
        var fields = [Self.field("launched", launched ? "true" : "false")]
        if launched {
            let title = initial?.windowTitles.first
            fields.append(Self.field("window", windowShown ? Self.string(bounded(title ?? "", configuration.maximumTextBytes)) : "null"))
            if let titles = initial?.windowTitles, titles.count > 1 {
                fields.append(Self.field("windows", Self.list(titles, limit: texts, configuration)))
            }
            fields.append(Self.field("crashed", crashed ? "true" : "false"))
        }
        if let exit { fields.append(Self.field("exit", Self.string(bounded(exit, 400)))) }
        if let output { fields.append(Self.field("output", Self.string(output))) }
        if let initial {
            fields.append(Self.field("elements", Self.list(AppVerifyObservation.grouped(initial.labels), limit: labels, configuration)))
            fields.append(Self.field("static_texts", Self.list(initial.texts, limit: texts, configuration)))
            if !initial.fields.isEmpty {
                fields.append(Self.field("text_fields", Self.object(initial.fields, limit: texts, configuration)))
            }
        }
        if let layoutFindings, !layoutFindings.isEmpty {
            let lines = layoutFindings.map { $0.hasPrefix("- ") ? String($0.dropFirst(2)) : $0 }
            fields.append(Self.field("layout_findings", Self.array(lines.prefix(12).map { Self.string(bounded($0, 400)) })))
        }
        return fields
    }

    private func entry(_ entry: StepEntry, limit: Int, _ configuration: AgentHarnessConfiguration.VerifyApp) -> String {
        var fields: [String]
        switch entry.step {
        case .click(let label, let index):
            fields = [Self.field("click", Self.string(bounded(label, configuration.maximumTextBytes)))]
            if let index { fields.append(Self.field("index", String(index))) }
        case .type(let text, let into, let index):
            fields = [Self.field("type", Self.string(bounded(text, configuration.maximumTextBytes)))]
            if let into { fields.append(Self.field("into", Self.string(bounded(into, configuration.maximumTextBytes)))) }
            if let index { fields.append(Self.field("index", String(index))) }
        case .key(let key):
            fields = [Self.field("key", Self.string(key.name))]
        }
        if let error = entry.error {
            fields.append(Self.field("error", Self.string(bounded(error, 1_200))))
            return "{" + fields.joined(separator: ", ") + "}"
        }
        if let value = entry.value { fields.append(Self.field("value", Self.string(bounded(value, configuration.maximumTextBytes)))) }
        if entry.crashed {
            fields.append(Self.field("crashed", "true"))
        } else if entry.notAnswering {
            fields.append(Self.field("not_answering", "true"))
        } else {
            let changes = entry.changes
            if let titles = changes.windowTitles {
                fields.append(Self.field("window", Self.string(bounded(titles.first ?? "", configuration.maximumTextBytes))))
                if titles.count != 1 { fields.append(Self.field("windows", Self.list(titles, limit: limit, configuration))) }
            }
            if !changes.labelsAdded.isEmpty {
                fields.append(Self.field("elements_added", Self.list(AppVerifyObservation.grouped(changes.labelsAdded), limit: limit, configuration)))
            }
            if !changes.labelsRemoved.isEmpty {
                fields.append(Self.field("elements_removed", Self.list(AppVerifyObservation.grouped(changes.labelsRemoved), limit: limit, configuration)))
            }
            if let texts = changes.texts { fields.append(Self.field("static_texts", Self.list(texts, limit: limit, configuration))) }
            if !changes.textsAdded.isEmpty { fields.append(Self.field("static_texts_added", Self.list(changes.textsAdded, limit: limit, configuration))) }
            if !changes.textsRemoved.isEmpty { fields.append(Self.field("static_texts_removed", Self.list(changes.textsRemoved, limit: limit, configuration))) }
            if !changes.fields.isEmpty { fields.append(Self.field("text_fields", Self.object(changes.fields, limit: limit, configuration))) }
            if changes.isEmpty { fields.append(Self.field("no_change", "true")) }
        }
        if !entry.notes.isEmpty {
            fields.append(Self.field("note", Self.string(bounded(entry.notes.joined(separator: "; "), 600))))
        }
        return "{" + fields.joined(separator: ", ") + "}"
    }

    private func bounded(_ text: String, _ bytes: Int) -> String {
        AgentToolbox.boundedUTF8(text, maximumBytes: max(8, bytes))
    }

    private static func omitted(from first: Int, to last: Int) -> String {
        "{\"omitted\": " + string(first == last ? "step \(first): the result is limited in size" : "steps \(first)–\(last): the result is limited in size; use fewer steps per call") + "}"
    }

    private static func size(_ fields: [String]) -> Int { fields.reduce(0) { $0 + $1.utf8.count + 3 } }

    static func field(_ name: String, _ value: String) -> String { string(name) + ": " + value }

    static func list(_ items: [String], limit: Int, _ configuration: AgentHarnessConfiguration.VerifyApp) -> String {
        var shown = items.prefix(max(1, limit)).map { string(AgentToolbox.boundedUTF8($0, maximumBytes: max(8, configuration.maximumTextBytes))) }
        if items.count > shown.count { shown.append(string("… \(items.count - shown.count) more")) }
        return array(shown)
    }

    static func object(_ fields: [AppVerifyObservation.Field], limit: Int, _ configuration: AgentHarnessConfiguration.VerifyApp) -> String {
        var used: [String: Int] = [:]
        var pairs: [String] = []
        for field in fields.prefix(max(1, limit)) {
            used[field.label, default: 0] += 1
            let key = used[field.label, default: 1] > 1 ? "\(field.label) #\(used[field.label, default: 1])" : field.label
            pairs.append(string(AgentToolbox.boundedUTF8(key, maximumBytes: max(8, configuration.maximumTextBytes))) + ": "
                + string(AgentToolbox.boundedUTF8(field.value, maximumBytes: max(8, configuration.maximumTextBytes))))
        }
        if fields.count > pairs.count { pairs.append(string("…") + ": " + string("\(fields.count - pairs.count) more")) }
        return "{" + pairs.joined(separator: ", ") + "}"
    }

    static func array(_ items: [String]) -> String { "[" + items.joined(separator: ", ") + "]" }

    /// A JSON string literal.
    static func string(_ text: String) -> String {
        var result = "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"": result += "\\\""
            case "\\": result += "\\\\"
            case "\n": result += "\\n"
            case "\r": result += "\\r"
            case "\t": result += "\\t"
            default:
                if scalar.value < 0x20 || scalar.value == 0x7F || scalar.value == 0x2028 || scalar.value == 0x2029 {
                    result += String(format: "\\u%04X", scalar.value)
                } else {
                    result.unicodeScalars.append(scalar)
                }
            }
        }
        return result + "\""
    }

    /// The tool outcome: a check that ran every step is a success; a crash, a
    /// missing window or element, or a failed step is a failure with the same
    /// JSON; a program that could not be stopped is an unknown outcome.
    func outcome(_ configuration: AgentHarnessConfiguration.VerifyApp) -> AgentRuntime.ToolOutcome {
        let text = text(configuration)
        guard stopped else {
            let message = "OUTCOME_UNKNOWN: the program could not be stopped and may still be running. The chat shows a Stop control for it; do not launch it again.\n" + text
            return AgentRuntime.ToolOutcome(kind: .unknown, payload: message, error: .unknownOutcome(message), processMayHaveStarted: true)
        }
        if succeeded {
            // The receipt of the window observation takes the layout findings
            // with it, as launch_app's does.
            return AgentRuntime.ToolOutcome(kind: .succeeded, payload: text, error: nil, processMayHaveStarted: true,
                                            appLayoutFindings: layoutFindings)
        }
        let reason = !launched ? "The program was not started" : crashed ? "The program crashed"
            : !windowShown ? "The program did not show a window" : "The check did not complete"
        return AgentRuntime.ToolOutcome(kind: .failed, payload: text, error: .providerFailure(reason),
                                        processMayHaveStarted: launchAttempted)
    }
}

// MARK: - The tool

extension AppLaunchToolProvider {
    func verify(_ call: AgentRuntime.ToolCall) async -> (outcome: AgentRuntime.ToolOutcome, summary: String) {
        let configuration = verifyAppConfiguration
        let request: AppVerifyRequest
        switch AppVerifyRequest.parse(call.arguments, configuration: configuration) {
        case .failure(let invalid):
            let label = (call.arguments["target"] ?? call.arguments["path"])?.asString() ?? ""
            return (.failed(invalid.message, error: .invalidArguments(invalid.message)), label)
        case .success(let value):
            request = value
        }
        let target: AppLaunchTarget
        do {
            target = try AppLaunchTargetResolver.resolve(request.target, policy: policy)
        } catch {
            return (.failed(Self.unresolvedTargetMessage(request.target, error: error, policy: policy),
                            error: .invalidArguments("target")), request.target)
        }
        if let newer = AppVerificationPolicy.newerBuild(of: target, policy: policy) {
            return (.failed(AppVerificationPolicy.staleTarget(target.executableLabel, newer: newer),
                            error: .invalidArguments("target")), target.displayName)
        }
        let host = makeVerificationHost(configuration)
        // Checked before asking the user: without access nothing can be pressed.
        guard await host.accessibilityAllowed() else {
            return (.failed(AppVerificationPolicy.accessibilityRequired,
                            error: .providerFailure("Accessibility access is needed")), target.displayName)
        }
        if await commandsAllowed?() == false {
            return (.declined(CommandHandlingPolicy.refusalMessage), target.displayName)
        }
        let approved = await ApprovalSubjectScope.$current.withValue(
            .program(name: target.displayName, command: [target.executableLabel], checks: true)) {
            await requestApproval(
                AppVerificationPolicy.approvalTitle(target.displayName),
                AppVerificationPolicy.approvalDetail(target: target, workspace: policy.workspaceRoot,
                                                     steps: request.steps, configuration: configuration))
        }
        if Task.isCancelled { return (.cancelled("The check was cancelled before the program started"), target.displayName) }
        guard approved else { return (.declined("The user declined launching the program"), target.displayName) }
        if await commandsAllowed?() == false {
            return (.declined(CommandHandlingPolicy.refusalMessage), target.displayName)
        }
        do {
            let report = try await AppVerifier(host: host, configuration: configuration).run(
                request, target: target, workspaceRoot: policy.workspaceRoot, owner: processOwner)
            return (report.outcome(configuration), target.displayName)
        } catch {
            return (Self.interruptedOutcome(error, cancelled: Task.isCancelled), target.displayName)
        }
    }
}
