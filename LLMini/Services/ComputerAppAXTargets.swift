import AppKit
import ApplicationServices
import Foundation

struct ComputerAppAXSelection: Equatable, Sendable {
    let location: Int
    let length: Int
}

struct ComputerAppAXFacts: Equatable, Sendable {
    var role = "AXUnknown"
    var subrole: String?
    var title = ""
    var detail = ""
    var identifier = ""
    var value: String?
    var url: String?
    var frame: CGRect?
    var enabled: Bool?
    var focused = false
    var settable = false
    var secure = false
    var actions: [String] = []
    var selection: ComputerAppAXSelection?
}

/// Opaque handles refer to retained AX objects in production and graph nodes in
/// tests. The registry and its adapter live only on the serial native worker.
protocol ComputerAppAXAccess: AnyObject {
    var observationTruncated: Bool { get }
    func reset()
    func currentWindow(_ process: ComputerAppProcessIdentity) throws -> Int
    func facts(_ handle: Int) throws -> ComputerAppAXFacts
    func children(_ handle: Int) throws -> [Int]
    func parent(_ handle: Int) throws -> Int?
    func processID(_ handle: Int) throws -> pid_t
    func focusedElement(_ process: ComputerAppProcessIdentity) throws -> Int?
    func perform(_ action: String, on handle: Int) throws
    func setValue(_ value: String, on handle: Int) throws
    func scroll(_ direction: String, pages: Double, in handle: Int, process: ComputerAppProcessIdentity,
                gate: ComputerAppCallGate, validate: () throws -> Void) throws
    func typeKeyboard(_ text: String, in handle: Int, process: ComputerAppProcessIdentity, gate: ComputerAppCallGate, validate: () throws -> Void) throws
}

extension ComputerAppAXAccess {
    var observationTruncated: Bool { false }
    func scroll(_ direction: String, pages: Double, in handle: Int, process: ComputerAppProcessIdentity,
                gate: ComputerAppCallGate, validate: () throws -> Void) throws {
        throw ComputerAppBackendError.invalidRequest("This target does not support scrolling.")
    }
}

final class ComputerAppTargetIndexes: @unchecked Sendable {
    private let lock = NSLock()
    static let firstRetainedIndex = 1_000_000_000
    private var next = firstRetainedIndex
    func take() throws -> Int {
        try lock.withLock {
            guard next < 9_007_199_254_740_991 else { throw ComputerAppBackendError.observationRequired }
            defer { next += 1 }
            return next
        }
    }
}

enum ComputerAppScrollPosition {
    static func destination(current: Double, viewport: Double, content: Double,
                            pages: Double, forward: Bool) -> Double? {
        guard current.isFinite, (0...1).contains(current), viewport.isFinite, viewport > 0,
              content.isFinite, content > 0, pages.isFinite, pages > 0 else { return nil }
        guard content > viewport else { return current }
        let change = viewport / (content - viewport) * pages
        guard change.isFinite else { return nil }
        return min(1, max(0, current + (forward ? change : -change)))
    }
}

struct ComputerAppAXObservation {
    let text: String
    let facts: [ComputerAppAXFacts]
}

enum ComputerAppTypingMode: String, CaseIterable {
    case replace, append, keyboard
}

/// Current app-owned targets, independent of the native kit's cached indexes.
/// No number from this registry is ever forwarded to that cache.
final class ComputerAppAXTargets {
    struct Identity: Equatable {
        let role: String
        let subrole: String?
        let title: String
        let identifier: String
        let url: String?
        init(_ facts: ComputerAppAXFacts) {
            role = facts.role; subrole = facts.subrole
            title = facts.role == "AXWindow" ? "" : facts.title
            identifier = facts.identifier; url = facts.url
        }
    }
    enum Resolution {
        case ready(Prepared?)
        case missing(ComputerAppAXObservation?)
    }
    struct Entry {
        let handle: Int
        let parent: Int?
        let facts: ComputerAppAXFacts
        let path: [Identity]
    }
    struct Prepared {
        enum Action { case forward, perform(String), scroll(String, Double), text(ComputerAppTypingMode, String) }
        let process: ComputerAppProcessIdentity
        let window: Int
        let entry: Entry?
        let elementIndex: Int?
        let action: Action
        let expectedValue: String?
        let before: [ComputerAppAXFacts]
        let strictFacts: Bool
    }
    private let access: any ComputerAppAXAccess
    private let indexes: ComputerAppTargetIndexes
    private var process: ComputerAppProcessIdentity?
    private var window: Int?
    private var windowFacts: ComputerAppAXFacts?
    private static let maxNodes = 1_200
    private static let maxDepth = 64
    private var entries: [Int: Entry] = [:]
    private var lastFacts: [ComputerAppAXFacts] = []

    init(access: any ComputerAppAXAccess = SystemComputerAppAXAccess(), indexes: ComputerAppTargetIndexes = .init()) {
        self.access = access; self.indexes = indexes
    }

    func clear() { process = nil; window = nil; windowFacts = nil; entries.removeAll(); lastFacts.removeAll(); access.reset() }

    func observe(_ process: ComputerAppProcessIdentity,
                 checkCancellation: () throws -> Void = { try Task.checkCancellation() }) throws -> ComputerAppAXObservation {
        try checkCancellation()
        clear()
        var completed = false
        defer { if !completed { clear() } }
        let window = try access.currentWindow(process)
        try checkCancellation()
        let rootFacts = try access.facts(window)
        try checkCancellation()
        guard rootFacts.role == "AXWindow", try access.processID(window) == process.processID else {
            throw ComputerAppBackendError.observationRequired
        }
        try checkCancellation()
        let focused = try access.focusedElement(process)
        var lines = ["App=\(process.bundleIdentifier) (pid \(process.processID))"]
        var queue: [(Int, Int)] = [(window, 0)]
        var seen = Set<Int>(), visited = 0, bytes = lines[0].utf8.count + 1
        var omitted = false
        var facts: [ComputerAppAXFacts] = []
        var identityPaths: [Int: [Identity]] = [:]
        while let (handle, depth) = queue.popLast() {
            try checkCancellation()
            guard visited < Self.maxNodes else { omitted = true; break }
            guard depth <= Self.maxDepth else { omitted = true; continue }
            guard seen.insert(handle).inserted else { continue }
            visited += 1
            do {
                try requireMembership(handle, window: window, process: process, checkCancellation: checkCancellation)
                try checkCancellation()
                var value = try access.facts(handle)
                value.focused = focused == handle
                try checkCancellation()
                let parent = try access.parent(handle)
                let path = try identityPath(handle, window: window, process: process, known: identityPaths,
                                            checkCancellation: checkCancellation)
                let index = try indexes.take()
                let line = render(index: index, depth: depth, facts: value)
                guard bytes + line.utf8.count + 1 <= ComputerAppBackend.maxTextBytes - 1_024 else { omitted = true; break }
                lines.append(line); bytes += line.utf8.count + 1
                entries[index] = .init(handle: handle, parent: parent, facts: value, path: path)
                identityPaths[handle] = path
                facts.append(value)
                if value.secure { continue }
            } catch ComputerAppBackendError.observationRequired {
                // Web AX trees contain transient or role-less objects. They
                // are not actionable targets; readable descendants may remain.
                omitted = true
            }
            do {
                try checkCancellation()
                let children = try access.children(handle)
                if children.count > Self.maxNodes { omitted = true }
                for child in children.prefix(Self.maxNodes).reversed() {
                    if queue.count < Self.maxNodes * 2 { queue.append((child, depth + 1)) }
                    else { omitted = true }
                }
            } catch ComputerAppBackendError.observationRequired { omitted = true }
        }
        try checkCancellation()
        guard try access.currentWindow(process) == window else { throw ComputerAppBackendError.observationRequired }
        try checkCancellation()
        guard try access.processID(window) == process.processID else { throw ComputerAppBackendError.observationRequired }
        // Descriptive window text changes during browser loading. Geometry
        // must stay stable relative to the native screenshot captured first.
        try checkCancellation()
        let currentRootFacts = try access.facts(window)
        guard currentRootFacts.role == rootFacts.role, currentRootFacts.subrole == rootFacts.subrole,
              currentRootFacts.identifier == rootFacts.identifier, currentRootFacts.frame == rootFacts.frame else {
            clear(); throw ComputerAppBackendError.observationRequired
        }
        if omitted && facts.count <= 1 { clear(); throw ComputerAppBackendError.observationRequired }
        if omitted || access.observationTruncated || !queue.isEmpty { lines.append("[Some application targets were omitted; only listed indexes are available.]") }
        try checkCancellation()
        self.process = process; self.window = window; self.windowFacts = currentRootFacts; lastFacts = facts
        completed = true
        return .init(text: lines.joined(separator: "\n"), facts: facts)
    }

    /// Refresh a missing retained handle once, preserving its logical identity.
    /// Unknown indexes and other windows/processes never gain authority here.
    func prepareRecovering(_ request: ComputerAppRequest, process: ComputerAppProcessIdentity,
                           checkCancellation: () throws -> Void = { try Task.checkCancellation() }) throws -> Resolution {
        try checkCancellation()
        do { return .ready(try prepare(request, process: process)) }
        catch ComputerAppBackendError.observationRequired {
            guard Self.isIdentityAction(request), self.process == process, window != nil,
                  let fields = try JSONSerialization.jsonObject(with: request.argumentsJSON) as? [String: Any],
                  let index = fields["element_index"] as? NSNumber, let original = entries[index.intValue] else {
                throw ComputerAppBackendError.observationRequired
            }
            try validateWindow(process, geometry: false)
            let observation: ComputerAppAXObservation
            do { observation = try observe(process, checkCancellation: checkCancellation) }
            catch ComputerAppBackendError.observationRequired { return .missing(nil) }
            let matches = entries.filter { $0.value.path == original.path }
            guard matches.count == 1, let replacement = matches.first else { return .missing(observation) }
            var remapped = fields; remapped["element_index"] = replacement.key
            let current = ComputerAppRequest(name: request.name,
                argumentsJSON: try JSONSerialization.data(withJSONObject: remapped, options: [.sortedKeys]),
                observationMode: request.observationMode)
            do { return .ready(try prepare(current, process: process)) }
            catch ComputerAppBackendError.observationRequired { return .missing(observation) }
        }
    }

    private static func isIdentityAction(_ request: ComputerAppRequest) -> Bool {
        ["click", "scroll", "perform_secondary_action"].contains(request.name)
            && (try? JSONSerialization.jsonObject(with: request.argumentsJSON) as? [String: Any])?["element_index"] != nil
    }

    func prepare(_ request: ComputerAppRequest, process: ComputerAppProcessIdentity) throws -> Prepared? {
        guard request.name != "get_app_state" else { return nil }
        guard self.process == process, let window, try access.currentWindow(process) == window,
              let fields = try JSONSerialization.jsonObject(with: request.argumentsJSON) as? [String: Any] else {
            throw ComputerAppBackendError.observationRequired
        }
        let strictFacts = !Self.isIdentityAction(request)
        try validateWindow(process, geometry: strictFacts)
        var index: Int?
        if let raw = fields["element_index"] {
            guard let number = raw as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID(),
                  number.doubleValue > 0, number.doubleValue <= 9_007_199_254_740_991,
                  number.doubleValue.rounded() == number.doubleValue else { throw ComputerAppBackendError.observationRequired }
            index = number.intValue
        }
        var entry = try index.map { index -> Entry in
            guard let entry = entries[index] else { throw ComputerAppBackendError.observationRequired }
            try validate(entry, process: process, window: window, strictFacts: strictFacts)
            if strictFacts { return entry }
            // Capabilities and values are current even when lazy layout changed.
            return Entry(handle: entry.handle, parent: try access.parent(entry.handle),
                         facts: try access.facts(entry.handle), path: entry.path)
        }
        var action: Prepared.Action = .forward
        var expected: String?
        switch request.name {
        case "set_value", "type_text":
            let mode: ComputerAppTypingMode
            let text: String
            if request.name == "set_value" {
                mode = .replace; text = fields["value"] as? String ?? ""
            } else {
                guard let chosen = ComputerAppTypingMode(rawValue: fields["mode"] as? String ?? "append") else { throw ComputerAppBackendError.invalidRequest("Unknown text mode.") }
                mode = chosen; text = fields["text"] as? String ?? ""
            }
            guard text.utf8.count <= ComputerUsePolicy.maxInputTextBytes else { throw ComputerAppBackendError.invalidRequest("Text exceeds the input bound.") }
            if entry == nil {
                guard let focused = try access.focusedElement(process),
                      let current = entries.values.first(where: { $0.handle == focused }) else { throw ComputerAppBackendError.observationRequired }
                entry = current
            }
            guard let target = entry else { throw ComputerAppBackendError.observationRequired }
            try validate(target, process: process, window: window)
            guard !target.facts.secure, target.facts.enabled != false else { throw ComputerAppBackendError.invalidRequest("The target is not an available editable control.") }
            if mode == .keyboard {
                guard try access.focusedElement(process) == target.handle,
                      ["AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"].contains(target.facts.role) else { throw ComputerAppBackendError.observationRequired }
                if let old = target.facts.value, let range = target.facts.selection,
                   range.location >= 0, range.length >= 0,
                   Range(NSRange(location: range.location, length: range.length), in: old) != nil {
                    expected = text.isEmpty ? old : (old as NSString).replacingCharacters(in: NSRange(location: range.location, length: range.length), with: text)
                }
            } else {
                guard target.facts.settable else { throw ComputerAppBackendError.invalidRequest("Use keyboard mode for a non-settable editable control.") }
                if mode == .replace { expected = text }
                else { guard let old = target.facts.value else { throw ComputerAppBackendError.observationRequired }; expected = old + text }
            }
            action = .text(mode, text)
        case "click" where entry != nil:
            guard let name = entry?.facts.actions.first(where: { ["AXPress", "AXConfirm", "AXOpen"].contains($0) }) else { throw ComputerAppBackendError.invalidRequest("This target has no advertised activation action.") }
            action = .perform(name)
        case "perform_secondary_action":
            guard let entry, let name = fields["action"] as? String, entry.facts.actions.contains(name) else { throw ComputerAppBackendError.invalidRequest("Choose an action advertised by the current target.") }
            action = .perform(name)
        case "scroll" where entry != nil:
            guard (fields["pages"] as? NSNumber)?.doubleValue ?? 1 == 1 else {
                throw ComputerAppBackendError.invalidRequest("Indexed AX scrolling supports exactly one page per call.")
            }
            let names = ["up": "AXScrollUpByPage", "down": "AXScrollDownByPage", "left": "AXScrollLeftByPage", "right": "AXScrollRightByPage"]
            guard let direction = fields["direction"] as? String, let name = names[direction] else {
                throw ComputerAppBackendError.invalidRequest("Unknown scroll direction.")
            }
            action = entry?.facts.actions.contains(name) == true ? .perform(name) : .scroll(direction, 1)
        default: break
        }
        return .init(process: process, window: window, entry: entry,
                     elementIndex: index ?? entries.first(where: { $0.value.handle == entry?.handle })?.key,
                     action: action, expectedValue: expected, before: lastFacts, strictFacts: strictFacts)
    }

    func actionReceipt(_ prepared: Prepared, request: ComputerAppRequest) -> String? {
        guard let entry = prepared.entry, let index = prepared.elementIndex else { return nil }
        let action: String
        switch prepared.action {
        case .forward: return nil
        case .perform(let name): action = name
        case .scroll(let direction, _): action = "scroll " + direction
        case .text(let mode, _): action = "text " + mode.rawValue
        }
        let fields = (try? JSONSerialization.jsonObject(with: request.argumentsJSON)) as? [String: Any]
        let requested = (fields?["element_index"] as? NSNumber)?.intValue
        let recovery = requested.flatMap { $0 == index ? nil : "; requested_index=\($0), recovered by unique identity" } ?? ""
        let role = AgentToolbox.boundedUTF8(ApprovalTextSanitizer.escaped(ComputerUsePolicy.boundedString(entry.facts.role)), maximumBytes: 64)
        let title = AgentToolbox.boundedUTF8(ApprovalTextSanitizer.escaped(ComputerUsePolicy.boundedString(entry.facts.title)), maximumBytes: 256)
        return "[LLMmini action: performed \(action); element_index=\(index); role=\(role); title=\"\(title)\"\(recovery). This index describes the acted target; use the fresh indexes below for the next action.]"
    }

    /// Called immediately before the worker marks native entry. The same exact
    /// handle is retained for execution; refreshing never remaps an old index.
    func validate(_ prepared: Prepared) throws {
        guard process == prepared.process, window == prepared.window,
              try access.currentWindow(prepared.process) == prepared.window else { throw ComputerAppBackendError.observationRequired }
        try validateWindow(prepared.process, geometry: prepared.strictFacts)
        if let entry = prepared.entry {
            try validate(entry, process: prepared.process, window: prepared.window, strictFacts: prepared.strictFacts)
            if case .perform(let action) = prepared.action {
                let current = try access.facts(entry.handle)
                guard !current.secure, current.enabled != false, current.actions.contains(action) else {
                    throw ComputerAppBackendError.invalidRequest("The target no longer supports this action.")
                }
            }
        }
    }

    func perform(_ prepared: Prepared, gate: ComputerAppCallGate) throws -> Bool {
        try validate(prepared); try gate.checkAdmission()
        switch prepared.action {
        case .forward: return false
        case .perform(let name):
            guard let entry = prepared.entry else { throw ComputerAppBackendError.observationRequired }
            try gate.enterNative { try validate(prepared) }
            try access.perform(name, on: entry.handle)
        case .scroll(let direction, let pages):
            guard let entry = prepared.entry else { throw ComputerAppBackendError.observationRequired }
            try access.scroll(direction, pages: pages, in: entry.handle, process: prepared.process, gate: gate) {
                try self.validate(prepared)
            }
        case .text(let mode, let text):
            guard let entry = prepared.entry else { throw ComputerAppBackendError.observationRequired }
            if mode == .keyboard {
                // Value/selection may change after each keystroke, but the exact
                // handle, window, parent and focus must remain unchanged.
                try access.typeKeyboard(text, in: entry.handle, process: prepared.process, gate: gate) {
                    try self.validateWindow(prepared.process)
                    try self.requireMembership(entry.handle, window: prepared.window, process: prepared.process)
                    guard try self.access.parent(entry.handle) == entry.parent,
                          try self.access.focusedElement(prepared.process) == entry.handle else { throw ComputerAppBackendError.observationRequired }
                }
            } else {
                let value = try requireExpectedValue(prepared)
                try gate.enterNative { try validate(prepared) }
                try access.setValue(value, on: entry.handle)
            }
        }
        return true
    }

    func validateWindow(_ process: ComputerAppProcessIdentity, geometry: Bool = true) throws {
        guard self.process == process, let window, try access.currentWindow(process) == window,
              let windowFacts else { throw ComputerAppBackendError.observationRequired }
        let current = try access.facts(window)
        guard current.role == windowFacts.role, current.subrole == windowFacts.subrole,
              current.identifier == windowFacts.identifier, (!geometry || current.frame == windowFacts.frame),
              try access.processID(window) == process.processID else { throw ComputerAppBackendError.observationRequired }
    }
    func verifyExactValue(_ prepared: Prepared) -> Bool? {
        guard let expected = prepared.expectedValue, let entry = prepared.entry else { return nil }
        do {
            try requireMembership(entry.handle, window: prepared.window, process: prepared.process)
            guard try access.currentWindow(prepared.process) == prepared.window,
                  try access.parent(entry.handle) == entry.parent else { return false }
            let current = try access.facts(entry.handle)
            return current.role == entry.facts.role && current.identifier == entry.facts.identifier
                && current.title == entry.facts.title && current.frame == entry.facts.frame && current.value == expected
        } catch { return false }
    }
    func effect(_ prepared: Prepared, after observation: ComputerAppAXObservation, exactValueConfirmed: Bool?) -> String {
        if let confirmed = exactValueConfirmed {
            return confirmed ? "[Exact resulting field value confirmed on the same current AX handle.]"
                : "[The expected field value was not confirmed. Inspect the current state; do not assume the edit succeeded.]"
        }
        return prepared.before == observation.facts
            ? "[No visible application change was observed; the intended effect is not confirmed.]"
            : "[The application observation changed; this alone does not confirm the intended effect.]"
    }

    private func requireExpectedValue(_ prepared: Prepared) throws -> String {
        guard let value = prepared.expectedValue else { throw ComputerAppBackendError.observationRequired }
        return value
    }
    private func validate(_ entry: Entry, process: ComputerAppProcessIdentity, window: Int, strictFacts: Bool = true) throws {
        if !strictFacts {
            guard try identityPath(entry.handle, window: window, process: process) == entry.path else {
                throw ComputerAppBackendError.observationRequired
            }
            return
        }
        try requireMembership(entry.handle, window: window, process: process)
        var facts = try access.facts(entry.handle)
        facts.focused = try access.focusedElement(process) == entry.handle
        guard try access.parent(entry.handle) == entry.parent,
              facts == entry.facts else { throw ComputerAppBackendError.observationRequired }
    }
    private func identityPath(_ handle: Int, window: Int, process: ComputerAppProcessIdentity,
                              known: [Int: [Identity]] = [:],
                              checkCancellation: () throws -> Void = { try Task.checkCancellation() }) throws -> [Identity] {
        var current = handle, seen = Set<Int>(), path: [Identity] = []
        for _ in 0...Self.maxDepth {
            try checkCancellation()
            guard seen.insert(current).inserted, try access.processID(current) == process.processID else {
                throw ComputerAppBackendError.observationRequired
            }
            if let suffix = known[current] { return path + suffix }
            try checkCancellation()
            path.append(Identity(try access.facts(current)))
            if current == window { return path }
            try checkCancellation()
            guard let parent = try access.parent(current) else {
                throw ComputerAppBackendError.observationRequired
            }
            try checkCancellation()
            guard try access.children(parent).contains(current) else {
                throw ComputerAppBackendError.observationRequired
            }
            current = parent
        }
        throw ComputerAppBackendError.observationRequired
    }

    private func requireMembership(_ handle: Int, window: Int, process: ComputerAppProcessIdentity,
                                   checkCancellation: () throws -> Void = { try Task.checkCancellation() }) throws {
        var current = handle, seen = Set<Int>()
        for _ in 0...Self.maxDepth {
            try checkCancellation()
            guard seen.insert(current).inserted, try access.processID(current) == process.processID else { throw ComputerAppBackendError.observationRequired }
            if current == window { return }
            try checkCancellation()
            guard let parent = try access.parent(current) else { throw ComputerAppBackendError.observationRequired }
            try checkCancellation()
            guard try access.children(parent).contains(current) else { throw ComputerAppBackendError.observationRequired }
            current = parent
        }
        throw ComputerAppBackendError.observationRequired
    }
    private func render(index: Int, depth: Int, facts: ComputerAppAXFacts) -> String {
        let roles = ["AXWebArea": "HTML content", "AXLink": "link", "AXStaticText": "text", "AXHeading": "heading"]
        let role = roles[facts.role] ?? facts.role
        var parts = [String(repeating: "\t", count: depth) + "\(index) \(role)"]
        for value in [facts.title, facts.detail, facts.secure ? "[secure input]" : ComputerUsePolicy.boundedString(facts.value ?? "")] where !value.isEmpty { parts.append(value.replacingOccurrences(of: "\n", with: " ")) }
        if let url = facts.url { parts.append(", URL: " + url) }
        if !facts.identifier.isEmpty { parts.append("ID: " + facts.identifier) }
        if facts.focused { parts.append("(focused)") }
        if facts.settable { parts.append("(settable)") }
        if facts.enabled == false { parts.append("(disabled)") }
        if !facts.actions.isEmpty { parts.append("Secondary Actions: " + facts.actions.joined(separator: ", ")) }
        return parts.joined(separator: " ")
    }
}

/// Pure selection seam used by the native AX adapter and deterministic tests.
enum ComputerAppAXWindowSelection {
    static func select(processID: pid_t,
                       focused: () throws -> Int?, main: () throws -> Int?, windows: () throws -> [Int],
                       processIDOf: (Int) throws -> pid_t, roleOf: (Int) throws -> String?) throws -> Int {
        func eligible(_ candidate: Int?) throws -> Int? {
            guard let candidate, try processIDOf(candidate) == processID,
                  try roleOf(candidate) == "AXWindow" else { return nil }
            return candidate
        }
        // Background applications may expose a main window or AXWindows while
        // withholding AXFocusedWindow. Keep every candidate inside the bound
        // process and require an actual window before exposing its subtree.
        if let window = try eligible(try focused()) { return window }
        if let window = try eligible(try main()) { return window }
        for candidate in try windows() {
            if let window = try eligible(candidate) { return window }
        }
        throw ComputerAppBackendError.observationRequired
    }
}

final class SystemComputerAppAXAccess: ComputerAppAXAccess {
    private var handles: [Int: AXUIElement] = [:]
    private(set) var observationTruncated = false
    private var next = 1
    func reset() { handles.removeAll(); next = 1; observationTruncated = false }
    private func intern(_ element: AXUIElement) throws -> Int {
        if let old = handles.first(where: { CFEqual($0.value, element) }) { return old.key }
        guard handles.count < 4_096 else { throw ComputerAppBackendError.observationRequired }
        defer { next += 1 }
        handles[next] = element; return next
    }
    private func element(_ id: Int) throws -> AXUIElement {
        guard let value = handles[id] else { throw ComputerAppBackendError.observationRequired }; return value
    }
    private func attribute(_ name: String, of element: AXUIElement) -> CFTypeRef? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success else { return nil }
        return value
    }
    private func string(_ name: String, _ element: AXUIElement) -> String? {
        guard let raw = attribute(name, of: element) else { return nil }
        if let value = raw as? String { return ComputerUsePolicy.boundedString(value) }
        if let value = raw as? NSNumber { return value.stringValue }
        if let value = raw as? URL { return ComputerUsePolicy.boundedString(value.absoluteString) }
        return nil
    }
    private func ax(_ name: String, _ element: AXUIElement) throws -> Int? {
        guard let raw = attribute(name, of: element), CFGetTypeID(raw) == AXUIElementGetTypeID() else { return nil }
        return try intern(unsafeBitCast(raw, to: AXUIElement.self))
    }
    func currentWindow(_ process: ComputerAppProcessIdentity) throws -> Int {
        guard ComputerAppProcessIdentity.live(bundleIdentifier: process.bundleIdentifier) == process else { throw ComputerAppBackendError.observationRequired }
        let app = AXUIElementCreateApplication(process.processID)
        AXUIElementSetMessagingTimeout(app, ComputerUsePolicy.axMessagingTimeout)
        return try ComputerAppAXWindowSelection.select(processID: process.processID,
            focused: { try self.ax(kAXFocusedWindowAttribute, app) },
            main: { try self.ax(kAXMainWindowAttribute, app) },
            windows: {
                guard let raw = self.attribute(kAXWindowsAttribute, of: app) as? [AXUIElement] else { return [] }
                if raw.count > ComputerUsePolicy.maxWindowCandidates { self.observationTruncated = true }
                return try raw.prefix(ComputerUsePolicy.maxWindowCandidates).map { try self.intern($0) }
            }, processIDOf: { try self.processID($0) }, roleOf: { handle in
                self.string(kAXRoleAttribute, try self.element(handle))
            })
    }
    func scroll(_ direction: String, pages: Double, in handle: Int, process: ComputerAppProcessIdentity,
                gate: ComputerAppCallGate, validate: () throws -> Void) throws {
        // Prefer the area's own normalized scrollbar. Wheel events posted to
        // a background process may be accepted without moving its web content.
        let horizontal = direction == "left" || direction == "right"
        var area: Int? = handle, visited = Set<Int>()
        while let current = area, visited.count <= 64 {
            guard visited.insert(current).inserted, try processID(current) == process.processID else { break }
            let currentFacts = try facts(current)
            if currentFacts.role == "AXScrollArea", let viewport = currentFacts.frame {
                let descendants = try children(current)
                let orientation = horizontal ? "AXHorizontalOrientation" : "AXVerticalOrientation"
                let bar = try descendants.first { child in
                    let f = try facts(child)
                    let axis = string(kAXOrientationAttribute, try element(child))
                    return f.role == "AXScrollBar" && f.settable && axis == orientation
                }
                let extents = try descendants.compactMap { child -> Double? in
                    let f = try facts(child)
                    guard f.role != "AXScrollBar", let frame = f.frame else { return nil }
                    return horizontal ? frame.width : frame.height
                }
                if let bar, try processID(bar) == process.processID, try parent(bar) == current,
                   let value = attribute(kAXValueAttribute, of: try element(bar)) as? NSNumber,
                   let extent = extents.max(),
                   let destination = ComputerAppScrollPosition.destination(current: value.doubleValue,
                        viewport: horizontal ? viewport.width : viewport.height, content: extent,
                        pages: pages, forward: direction == "down" || direction == "right") {
                    try gate.enterNative {
                        try validate()
                        guard try self.processID(bar) == process.processID, try self.parent(bar) == current,
                              ComputerAppProcessIdentity.live(bundleIdentifier: process.bundleIdentifier) == process else {
                            throw ComputerAppBackendError.observationRequired
                        }
                    }
                    guard AXUIElementSetAttributeValue(try element(bar), kAXValueAttribute as CFString,
                                                      NSNumber(value: destination)) == .success else {
                        throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeFailure.rawValue)
                    }
                    return
                }
                break
            }
            area = try parent(current)
        }
        guard let target = try facts(handle).frame,
              let window = try facts(currentWindow(process)).frame else {
            throw ComputerAppBackendError.invalidRequest("The current scroll target has no readable bounds.")
        }
        let visible = target.intersection(window)
        guard !visible.isNull, !visible.isEmpty, visible.width.isFinite, visible.height.isFinite else {
            throw ComputerAppBackendError.invalidRequest("The scroll target is outside the allowed window.")
        }
        let distance = (horizontal ? visible.width : visible.height) * pages
        guard distance.isFinite, distance > 0, distance < Double(Int32.max),
              let source = CGEventSource(stateID: .privateState) else {
            throw ComputerAppBackendError.invalidRequest("The scroll distance cannot be represented.")
        }
        let amount = Int32(distance.rounded()) * ((direction == "down" || direction == "right") ? -1 : 1)
        guard let event = CGEvent(scrollWheelEvent2Source: source, units: .pixel, wheelCount: 2,
                                  wheel1: horizontal ? 0 : amount, wheel2: horizontal ? amount : 0, wheel3: 0) else {
            throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeEventCreationFailed.rawValue)
        }
        event.location = CGPoint(x: visible.midX, y: visible.midY)
        try gate.enterNative {
            try validate()
            guard ComputerAppProcessIdentity.live(bundleIdentifier: process.bundleIdentifier) == process else {
                throw ComputerAppBackendError.observationRequired
            }
        }
        event.postToPid(process.processID)
    }

    func facts(_ handle: Int) throws -> ComputerAppAXFacts {
        let e = try element(handle)
        guard let role = string(kAXRoleAttribute, e) else { throw ComputerAppBackendError.observationRequired }
        var result = ComputerAppAXFacts(); result.role = role
        result.subrole = string(kAXSubroleAttribute, e)
        result.secure = result.subrole == (kAXSecureTextFieldSubrole as String) || role == "AXSecureTextField"
        result.title = string(kAXTitleAttribute, e) ?? ""; result.detail = string(kAXDescriptionAttribute, e) ?? ""
        result.identifier = string(kAXIdentifierAttribute, e) ?? ""
        if !result.secure, let raw = attribute(kAXValueAttribute, of: e) {
            if let value = raw as? String, value.utf8.count <= ComputerAppBackend.maxTextBytes { result.value = value }
            else if let value = raw as? NSNumber { result.value = value.stringValue }
        }
        result.url = string(kAXURLAttribute, e)
        result.enabled = attribute(kAXEnabledAttribute, of: e) as? Bool
        result.focused = (attribute(kAXFocusedAttribute, of: e) as? Bool) == true
        var settable = DarwinBoolean(false)
        result.settable = !result.secure && AXUIElementIsAttributeSettable(e, kAXValueAttribute as CFString, &settable) == .success && settable.boolValue
        var actions: CFArray?
        if AXUIElementCopyActionNames(e, &actions) == .success { result.actions = Array((actions as? [String] ?? []).prefix(32)).sorted() }
        if let position = attribute(kAXPositionAttribute, of: e), let size = attribute(kAXSizeAttribute, of: e),
           CFGetTypeID(position) == AXValueGetTypeID(), CFGetTypeID(size) == AXValueGetTypeID() {
            var point = CGPoint.zero, extent = CGSize.zero
            if AXValueGetValue(unsafeBitCast(position, to: AXValue.self), .cgPoint, &point),
               AXValueGetValue(unsafeBitCast(size, to: AXValue.self), .cgSize, &extent),
               [point.x, point.y, extent.width, extent.height].allSatisfy(\.isFinite) {
                result.frame = .init(origin: point, size: extent)
            }
        }
        if !result.secure, let raw = attribute(kAXSelectedTextRangeAttribute, of: e), CFGetTypeID(raw) == AXValueGetTypeID() {
            var range = CFRange()
            if AXValueGetValue(unsafeBitCast(raw, to: AXValue.self), .cfRange, &range), range.location >= 0, range.length >= 0 { result.selection = .init(location: range.location, length: range.length) }
        }
        return result
    }
    func children(_ handle: Int) throws -> [Int] {
        let e = try element(handle)
        var result: [Int] = []
        for name in [kAXChildrenAttribute, "AXContents", "AXVisibleChildren", "AXRows"] {
            let children = attribute(name, of: e) as? [AXUIElement] ?? []
            if children.count > 1_200 { observationTruncated = true }
            for child in children.prefix(1_200) {
                // Stop honestly at the handle budget; never throw away a usable
                // bounded observation merely because a sibling list is broad.
                if handles.count >= 4_000 && !handles.values.contains(where: { CFEqual($0, child) }) { observationTruncated = true; continue }
                let id = try intern(child)
                if !result.contains(id) { result.append(id) }
            }
        }
        return result
    }
    func parent(_ handle: Int) throws -> Int? { try ax(kAXParentAttribute, element(handle)) }
    func processID(_ handle: Int) throws -> pid_t {
        var pid: pid_t = 0
        guard AXUIElementGetPid(try element(handle), &pid) == .success else { throw ComputerAppBackendError.observationRequired }; return pid
    }
    func focusedElement(_ process: ComputerAppProcessIdentity) throws -> Int? {
        try ax(kAXFocusedUIElementAttribute, AXUIElementCreateApplication(process.processID))
    }
    func perform(_ action: String, on handle: Int) throws {
        guard AXUIElementPerformAction(try element(handle), action as CFString) == .success else { throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeFailure.rawValue) }
    }
    func setValue(_ value: String, on handle: Int) throws {
        guard AXUIElementSetAttributeValue(try element(handle), kAXValueAttribute as CFString, value as CFString) == .success else { throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeFailure.rawValue) }
    }
    func typeKeyboard(_ text: String, in handle: Int, process: ComputerAppProcessIdentity, gate: ComputerAppCallGate, validate: () throws -> Void) throws {
        for scalar in text.unicodeScalars {
            try gate.checkAdmission()
            let units = Array(String(scalar).utf16)
            for down in [true, false] {
                try gate.checkAdmission()
                guard let event = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: down) else { throw ComputerAppBackendError.nativeFailure(ComputerAppDiagnostic.nativeEventCreationFailed.rawValue) }
                event.flags = []
                units.withUnsafeBufferPointer { buffer in
                    if let base = buffer.baseAddress { event.keyboardSetUnicodeString(stringLength: buffer.count, unicodeString: base) }
                }
                try gate.enterNative {
                    guard ComputerAppProcessIdentity.live(bundleIdentifier: process.bundleIdentifier) == process,
                          try focusedElement(process) == handle else { throw ComputerAppBackendError.observationRequired }
                    try validate()
                }
                event.postToPid(process.processID)
            }
        }
    }
}
