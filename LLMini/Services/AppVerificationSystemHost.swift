// The real program behind verify_app. Nothing here brings the program to the
// front or makes its window key: AXPress and AXValue act on an element of a
// window in the background, and a key event is posted to the program's own
// process (CGEvent.postToPid), never to the session where the user types.
import AppKit
import ApplicationServices
import Carbon.HIToolbox
import CoreGraphics
import Foundation

actor SystemAppVerificationHost: AppVerificationHost {
    private let configuration: AgentHarnessConfiguration.VerifyApp
    private var session: AppLaunchSessions.Session?
    private var process: Process?
    private var application: NSRunningApplication?
    private var processID: pid_t = 0
    private var previousFrontmost: NSRunningApplication?
    private var logURL: URL?
    /// The elements of the latest reading; a handle is an index into it.
    private var elements: [Int: AXUIElement] = [:]

    init(configuration: AgentHarnessConfiguration.VerifyApp) {
        self.configuration = configuration
    }

    nonisolated func accessibilityAllowed() async -> Bool {
        // AXIsProcessTrusted: a question, never a prompt.
        SystemComputerPermissionClient.shared.status(for: .accessibility) == .allowed
    }

    /// The same start as launch_app's: a child process with a small
    /// environment and its output in a temporary log, or a bundle through
    /// Launch Services without activation, owned by the run's program registry.
    func launch(_ target: AppLaunchTarget, workspaceRoot: URL, owner: TerminalBackgroundProcesses.Owner?) async throws {
        previousFrontmost = await MainActor.run { NSWorkspace.shared.frontmostApplication }
        let logURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("llmmini-verify-\(UUID().uuidString).log")
        FileManager.default.createFile(atPath: logURL.path, contents: nil)
        do {
            let log = try FileHandle(forWritingTo: logURL)
            defer { try? log.close() }
            let process = Process()
            process.executableURL = target.executableURL
            process.arguments = []
            process.currentDirectoryURL = workspaceRoot
            process.environment = AppLauncher.environment()
            process.standardInput = FileHandle.nullDevice
            process.standardOutput = log
            process.standardError = log
            let sessions = await AppLaunchSessions.shared
            let (session, application) = try await sessions.start(target, process: process, arguments: [], owner: owner)
            self.session = session
            self.process = process
            self.application = application
            self.logURL = logURL
            processID = application?.processIdentifier ?? process.processIdentifier
        } catch {
            try? FileManager.default.removeItem(at: logURL)
            throw error
        }
    }

    func processState() -> AppVerifyProcessState {
        if let application { return application.isTerminated ? .exitedWithoutStatus : .running }
        guard let process else { return .running }
        // Read only after isRunning is false: the status is then final.
        if process.isRunning { return .running }
        return .exited(status: process.terminationStatus, signal: process.terminationReason == .uncaughtSignal)
    }

    func hasWindow() -> Bool {
        processID > 0 && !AppWindowInspector.windows(processID: processID).isEmpty
    }

    func restoreFocus() async {
        let processID = processID, previous = previousFrontmost
        await MainActor.run {
            // Only if the program took the focus; a user who switched to any
            // other application stays where they are.
            if NSWorkspace.shared.frontmostApplication?.processIdentifier == processID {
                _ = previous?.activate()
            }
        }
    }

    // MARK: Reading

    private struct Key: Hashable {
        let element: AXUIElement
        static func == (lhs: Key, rhs: Key) -> Bool { CFEqual(lhs.element, rhs.element) }
        func hash(into hasher: inout Hasher) { hasher.combine(CFHash(element)) }
    }

    func read() -> AppVerifyTree {
        elements.removeAll()
        var tree = AppVerifyTree()
        guard processID > 0 else { return tree }
        let timeout = Float(max(0.05, configuration.requestTimeoutSeconds))
        let application = AXUIElementCreateApplication(processID)
        AXUIElementSetMessagingTimeout(application, timeout)
        var windowList: CFTypeRef?
        // .cannotComplete is the program not answering within the timeout (a
        // busy or hung main thread), not a window without elements.
        guard AXUIElementCopyAttributeValue(application, kAXWindowsAttribute as CFString, &windowList) != .cannotComplete else {
            tree.unanswered = hasWindow()
            return tree
        }
        let focused = Self.element(application, kAXFocusedUIElementAttribute)
        let windows = ((windowList as? [AXUIElement]) ?? []).prefix(max(0, configuration.maximumWindows))
        let deadline = ContinuousClock.now + .seconds(max(0.1, configuration.readSeconds))
        var seen = Set<Key>()
        for (windowIndex, window) in windows.enumerated() {
            AXUIElementSetMessagingTimeout(window, timeout)
            guard seen.insert(Key(element: window)).inserted else { continue }
            tree.windows.append(.init(title: Self.string(window, kAXTitleAttribute) ?? "", handle: register(window)))
            var stack: [(element: AXUIElement, depth: Int, insideControl: Bool)] =
                Self.children(window).reversed().map { ($0, 1, false) }
            while let item = stack.popLast() {
                guard tree.elements.count < configuration.maximumElementsRead, ContinuousClock.now < deadline else {
                    tree.truncated = true
                    break
                }
                guard seen.insert(Key(element: item.element)).inserted else { continue }
                AXUIElementSetMessagingTimeout(item.element, timeout)
                var role: CFTypeRef?
                if AXUIElementCopyAttributeValue(item.element, kAXRoleAttribute as CFString, &role) == .cannotComplete {
                    // The program stopped answering in the middle of the reading.
                    tree.unanswered = hasWindow()
                    if tree.unanswered { break }
                }
                // An element without a role has gone; its subtree has gone with it.
                guard var facts = elementFacts(item.element) else { continue }
                facts.handle = register(item.element)
                facts.focused = focused.map { CFEqual($0, item.element) } ?? false
                facts.insideControl = item.insideControl
                facts.window = windowIndex
                tree.elements.append(facts)
                guard !facts.secure else { continue }
                let children = Self.children(item.element)
                guard item.depth < configuration.maximumDepth else {
                    if !children.isEmpty { tree.truncated = true }
                    continue
                }
                let inside = item.insideControl || AppVerifyElements.ownsItsTexts(facts)
                for child in children.reversed() { stack.append((child, item.depth + 1, inside)) }
            }
            if tree.truncated || tree.unanswered { break }
        }
        return tree
    }

    private func register(_ element: AXUIElement) -> Int {
        let handle = elements.count + 1
        elements[handle] = element
        return handle
    }

    private func elementFacts(_ element: AXUIElement) -> AppVerifyElement? {
        guard let role = Self.string(element, kAXRoleAttribute) else { return nil }
        var facts = AppVerifyElement(handle: 0, role: role)
        facts.subrole = Self.string(element, kAXSubroleAttribute)
        facts.secure = facts.subrole == (kAXSecureTextFieldSubrole as String) || role == "AXSecureTextField"
        let textBytes = max(256, configuration.maximumTextBytes * 4)
        facts.title = Self.string(element, kAXTitleAttribute, bytes: textBytes) ?? ""
        facts.detail = Self.string(element, kAXDescriptionAttribute, bytes: textBytes) ?? ""
        facts.identifier = Self.string(element, kAXIdentifierAttribute, bytes: textBytes) ?? ""
        facts.placeholder = Self.string(element, kAXPlaceholderValueAttribute, bytes: textBytes) ?? ""
        if !facts.secure { facts.value = Self.value(element, bytes: textBytes) }
        facts.enabled = (Self.attribute(element, kAXEnabledAttribute) as? Bool) ?? true
        var names: CFArray?
        if AXUIElementCopyActionNames(element, &names) == .success {
            facts.actions = Array(((names as? [String]) ?? []).prefix(32))
        }
        if AppVerifyElements.isTextInput(facts) {
            var settable = DarwinBoolean(false)
            facts.valueSettable = AXUIElementIsAttributeSettable(element, kAXValueAttribute as CFString, &settable) == .success
                && settable.boolValue
        }
        return facts
    }

    // MARK: Steps

    func press(_ handle: Int, action: String) -> AppVerifyActionResult {
        guard let element = elements[handle] else { return .failed("the element is no longer in the window") }
        return Self.result(AXUIElementPerformAction(element, action as CFString), doing: action)
    }

    func focus(_ handle: Int) {
        guard let element = elements[handle] else { return }
        // Makes it the window's first responder; the program stays in the background.
        _ = AXUIElementSetAttributeValue(element, kAXFocusedAttribute as CFString, kCFBooleanTrue)
    }

    func setValue(_ text: String, on handle: Int) -> AppVerifyActionResult {
        guard let element = elements[handle] else { return .failed("the text field is no longer in the window") }
        return Self.result(AXUIElementSetAttributeValue(element, kAXValueAttribute as CFString, text as CFString),
                           doing: "setting its value")
    }

    func value(of handle: Int) -> String? {
        guard let element = elements[handle] else { return nil }
        return Self.value(element, bytes: max(256, configuration.maximumTextBytes * 4))
    }

    /// One key down and up, posted to the program's process with a private
    /// event source: the user's own modifier keys do not join it.
    func post(_ key: AppVerifyKey) async -> AppVerifyActionResult {
        guard processID > 0, await accessibilityAllowed() else {
            return .failed("Accessibility access is needed to send keys")
        }
        let stroke: AppVerifyKey.Stroke
        if let code = key.fixedKeyCode {
            stroke = .init(keyCode: code, shift: false)
        } else if let found = await MainActor.run(body: { Self.layoutStroke(for: key.characters) })
                    ?? AppVerifyKey.usStroke(for: key.characters) {
            stroke = found
        } else {
            return .failed("no key on the current keyboard layout types \(key.name)")
        }
        guard let source = CGEventSource(stateID: .privateState) else { return .failed("the key event could not be created") }
        let units = Array(key.characters.utf16)
        for down in [true, false] {
            guard let event = CGEvent(keyboardEventSource: source, virtualKey: stroke.keyCode, keyDown: down) else {
                return .failed("the key event could not be created")
            }
            event.flags = stroke.shift ? .maskShift : []
            units.withUnsafeBufferPointer { buffer in
                if let base = buffer.baseAddress { event.keyboardSetUnicodeString(stringLength: buffer.count, unicodeString: base) }
            }
            event.postToPid(processID)
        }
        return .done
    }

    /// What each key types on the current keyboard layout, asked of the
    /// layout itself (Text Input Sources run on the main thread).
    @MainActor private static func layoutStroke(for text: String) -> AppVerifyKey.Stroke? {
        guard let source = TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
              let pointer = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return nil }
        let data = Unmanaged<CFData>.fromOpaque(pointer).takeUnretainedValue() as Data
        let keyboardType = UInt32(LMGetKbdType())
        return data.withUnsafeBytes { raw -> AppVerifyKey.Stroke? in
            guard let layout = raw.bindMemory(to: UCKeyboardLayout.self).baseAddress else { return nil }
            return AppVerifyKey.stroke(for: text) { code, shift in
                var deadKeys: UInt32 = 0
                var length = 0
                var characters = [UniChar](repeating: 0, count: 8)
                let modifiers: UInt32 = shift ? UInt32((shiftKey >> 8) & 0xFF) : 0
                let status = UCKeyTranslate(layout, code, UInt16(kUCKeyActionDown), modifiers, keyboardType,
                                            OptionBits(kUCKeyTranslateNoDeadKeysMask), &deadKeys,
                                            characters.count, &length, &characters)
                guard status == noErr, length > 0 else { return nil }
                return String(utf16CodeUnits: characters, count: length)
            }
        }
    }

    /// launch_app's own reading of the window's geometry (the AX tree, no
    /// picture). Nil when nothing could be looked at: no access, no window.
    func layoutFindings() -> [String]? {
        guard processID > 0, SystemComputerPermissionClient.shared.status(for: .accessibility) == .allowed else { return nil }
        let application = AXUIElementCreateApplication(processID)
        AXUIElementSetMessagingTimeout(application, Float(max(0.05, configuration.requestTimeoutSeconds)))
        guard let windows = Self.elements(application, kAXWindowsAttribute), !windows.isEmpty else { return nil }
        return AppWindowInspector.layoutFindings(processID: processID)
    }

    // MARK: The end

    func output() -> String? {
        guard let logURL, let file = try? FileHandle(forReadingFrom: logURL) else { return nil }
        defer { try? file.close() }
        let limit = max(256, configuration.maximumOutputBytes)
        guard let end = try? file.seekToEnd(), end > 0,
              (try? file.seek(toOffset: end - min(end, UInt64(limit)))) != nil,
              let data = try? file.read(upToCount: limit) else { return nil }
        let tail = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        return tail.isEmpty ? nil : tail
    }

    func stop() async -> Bool {
        elements.removeAll()
        if let logURL { try? FileManager.default.removeItem(at: logURL) }
        logURL = nil
        guard let session else { return true }
        let sessions = await AppLaunchSessions.shared
        guard await sessions.stop(session) else { return false }
        self.session = nil
        return true
    }

    // MARK: Accessibility values

    private static func attribute(_ element: AXUIElement, _ name: String) -> CFTypeRef? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(element, name as CFString, &value) == .success else { return nil }
        return value
    }

    private static func string(_ element: AXUIElement, _ name: String, bytes: Int = 1_024) -> String? {
        guard let text = attribute(element, name) as? String else { return nil }
        return AgentToolbox.boundedUTF8(text, maximumBytes: bytes)
    }

    private static func value(_ element: AXUIElement, bytes: Int) -> String? {
        guard let raw = attribute(element, kAXValueAttribute) else { return nil }
        if let text = raw as? String { return AgentToolbox.boundedUTF8(text, maximumBytes: bytes) }
        if let text = raw as? NSAttributedString { return AgentToolbox.boundedUTF8(text.string, maximumBytes: bytes) }
        if let number = raw as? NSNumber { return number.stringValue }
        return nil
    }

    private static func element(_ element: AXUIElement, _ name: String) -> AXUIElement? {
        guard let raw = attribute(element, name), CFGetTypeID(raw) == AXUIElementGetTypeID() else { return nil }
        return unsafeBitCast(raw, to: AXUIElement.self)
    }

    private static func elements(_ element: AXUIElement, _ name: String) -> [AXUIElement]? {
        attribute(element, name) as? [AXUIElement]
    }

    private static func children(_ element: AXUIElement) -> [AXUIElement] {
        elements(element, kAXChildrenAttribute) ?? []
    }

    private static func result(_ error: AXError, doing action: String) -> AppVerifyActionResult {
        switch error {
        case .success: .done
        // The program did not answer within the request timeout.
        case .cannotComplete: .unconfirmed
        case .invalidUIElement: .failed("the element is no longer in the window")
        case .actionUnsupported: .failed("the element does not support \(action)")
        case .attributeUnsupported, .illegalArgument: .failed("the element does not take this value")
        case .apiDisabled: .failed("Accessibility is turned off")
        default: .failed("AXError \(error.rawValue) while \(action)")
        }
    }
}
