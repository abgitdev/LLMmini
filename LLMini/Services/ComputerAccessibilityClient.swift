import AppKit
import ApplicationServices
import Foundation

actor SystemComputerAccessibilityClient: ComputerAccessibilityProviding {
    private struct Fingerprint: Equatable {
        let role: String
        let subrole: String?
        let title: String
        let frame: CGRect?
    }

    private struct RegistryEntry {
        let element: AXUIElement
        let fingerprint: Fingerprint
        let description: ComputerElementDescription
    }

    private struct SnapshotState {
        let id: String
        let target: ComputerWindowIdentity
        let window: AXUIElement
        var entries: [String: RegistryEntry]
    }

    private struct EncodedNode: Codable {
        let id: String
        let parent: String?
        let depth: Int
        let role: String
        let subrole: String?
        let title: String?
        let description: String?
        let value: String?
        let enabled: Bool?
        let frame: [String: Double]?
        let actions: [String]
        let valueSettable: Bool
        let secure: Bool
    }

    private struct EncodedSnapshot: Codable {
        let snapshotID: String
        let target: String
        var truncated: Bool
        var elements: [EncodedNode]
    }

    private var snapshot: SnapshotState?

    func inspect(_ target: ComputerWindowIdentity) async throws -> ComputerAXSnapshot {
        snapshot = nil
        try Task.checkCancellation()
        let window = try resolveWindow(target)
        let snapshotID = UUID().uuidString
        var state = SnapshotState(
            id: snapshotID,
            target: target,
            window: window,
            entries: [:]
        )
        var nodes: [EncodedNode] = []
        var queue: [(element: AXUIElement, parent: String?, depth: Int)] = [
            (window, nil, 0),
        ]
        var cursor = 0
        var truncated = false

        while cursor < queue.count {
            try Task.checkCancellation()
            guard nodes.count < ComputerUsePolicy.maxAXNodes else {
                truncated = true
                break
            }
            let item = queue[cursor]
            cursor += 1
            guard item.depth <= ComputerUsePolicy.maxAXDepth else {
                truncated = true
                continue
            }

            try requireMembership(item.element, in: window, target: target)

            let id = "e\(nodes.count + 1)"
            let role = stringAttribute(kAXRoleAttribute, of: item.element) ?? "AXUnknown"
            let subrole = stringAttribute(kAXSubroleAttribute, of: item.element)
            let title = stringAttribute(kAXTitleAttribute, of: item.element)
            let description = stringAttribute(kAXDescriptionAttribute, of: item.element)
            let secure = subrole == (kAXSecureTextFieldSubrole as String)
            let value = secure ? nil : boundedValueAttribute(of: item.element)
            let enabled = boolAttribute(kAXEnabledAttribute, of: item.element)
            let frame = elementFrame(item.element)
            let actionNames = actions(of: item.element)
            let supported: Set<ComputerAXAction> = secure
                ? [] : Set(actionNames.compactMap(Self.action(fromAXName:)))
            let settable = !secure && isValueSettable(item.element)
            let safeTitle = title.map(ComputerUsePolicy.boundedString) ?? ""
            let elementDescription = ComputerElementDescription(
                snapshotID: snapshotID,
                elementID: id,
                role: role,
                subrole: subrole,
                title: safeTitle,
                supportedActions: supported,
                valueIsSettable: settable,
                isSecure: secure
            )
            state.entries[id] = RegistryEntry(
                element: item.element,
                fingerprint: Fingerprint(
                    role: role,
                    subrole: subrole,
                    title: safeTitle,
                    frame: frame
                ),
                description: elementDescription
            )
            nodes.append(EncodedNode(
                id: id,
                parent: item.parent,
                depth: item.depth,
                role: ComputerUsePolicy.boundedString(role),
                subrole: subrole.map(ComputerUsePolicy.boundedString),
                title: title.map(ComputerUsePolicy.boundedString),
                description: description.map(ComputerUsePolicy.boundedString),
                value: value,
                enabled: enabled,
                frame: frame.map(Self.encodedFrame),
                actions: supported.map(\.rawValue).sorted(),
                valueSettable: settable,
                secure: secure
            ))

            if item.depth < ComputerUsePolicy.maxAXDepth {
                for child in children(of: item.element) {
                    queue.append((child, id, item.depth + 1))
                }
            } else if !children(of: item.element).isEmpty {
                truncated = true
            }
        }

        var envelope = EncodedSnapshot(
            snapshotID: snapshotID,
            target: ComputerUsePolicy.boundedString(target.displayName),
            truncated: truncated || cursor < queue.count,
            elements: nodes
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var data = try encoder.encode(envelope)
        while data.count > ComputerUsePolicy.maxAXOutputBytes,
              !envelope.elements.isEmpty {
            envelope.truncated = true
            let removed = envelope.elements.removeLast()
            state.entries.removeValue(forKey: removed.id)
            data = try encoder.encode(envelope)
        }
        guard data.count <= ComputerUsePolicy.maxAXOutputBytes,
              let modelText = String(data: data, encoding: .utf8)
        else { throw ComputerUseError.snapshotTooLarge }

        snapshot = state
        return ComputerAXSnapshot(
            snapshotID: snapshotID,
            modelText: modelText,
            elementCount: envelope.elements.count
        )
    }

    func describe(
        snapshotID: String,
        elementID: String,
        target: ComputerWindowIdentity
    ) async throws -> ComputerElementDescription {
        let entry = try validatedEntry(
            snapshotID: snapshotID,
            elementID: elementID,
            target: target
        )
        return entry.description
    }

    func perform(
        _ action: ComputerAXAction,
        snapshotID: String,
        elementID: String,
        target: ComputerWindowIdentity
    ) async throws {
        defer { snapshot = nil }
        try Task.checkCancellation()
        let entry = try validatedEntry(
            snapshotID: snapshotID,
            elementID: elementID,
            target: target
        )
        guard !entry.description.isSecure else { throw ComputerUseError.secureField }
        guard entry.description.supportedActions.contains(action) else {
            throw ComputerUseError.unsupportedAction
        }
        try Self.requirePermissions()
        let error = AXUIElementPerformAction(
            entry.element,
            Self.axName(for: action) as CFString
        )
        guard error == .success else { throw Self.axFailure(error) }
        snapshot = nil
        try Task.checkCancellation()
    }

    func setText(
        _ text: String,
        snapshotID: String,
        elementID: String,
        target: ComputerWindowIdentity
    ) async throws {
        defer { snapshot = nil }
        try Task.checkCancellation()
        guard text.utf8.count <= ComputerUsePolicy.maxInputTextBytes else {
            throw ComputerUseError.inputTooLarge(ComputerUsePolicy.maxInputTextBytes)
        }
        let entry = try validatedEntry(
            snapshotID: snapshotID,
            elementID: elementID,
            target: target
        )
        guard !entry.description.isSecure else { throw ComputerUseError.secureField }
        guard entry.description.valueIsSettable else {
            throw ComputerUseError.valueNotSettable
        }
        try Self.requirePermissions()
        let error = AXUIElementSetAttributeValue(
            entry.element,
            kAXValueAttribute as CFString,
            text as CFString
        )
        guard error == .success else { throw Self.axFailure(error) }
        snapshot = nil
        try Task.checkCancellation()
    }

    func clear() async {
        snapshot = nil
    }

    private func validatedEntry(
        snapshotID: String,
        elementID: String,
        target: ComputerWindowIdentity
    ) throws -> RegistryEntry {
        var validated = false
        defer { if !validated { self.snapshot = nil } }
        guard let snapshot,
              snapshot.id == snapshotID,
              snapshot.target == target
        else { throw ComputerUseError.staleSnapshot }
        let currentWindow = try resolveWindow(target)
        guard CFEqual(currentWindow, snapshot.window) else {
            throw ComputerUseError.staleSnapshot
        }
        guard let entry = snapshot.entries[elementID] else {
            throw ComputerUseError.unknownElement
        }
        try requireMembership(entry.element, in: currentWindow, target: target)
        let current = Fingerprint(
            role: stringAttribute(kAXRoleAttribute, of: entry.element) ?? "AXUnknown",
            subrole: stringAttribute(kAXSubroleAttribute, of: entry.element),
            title: ComputerUsePolicy.boundedString(
                stringAttribute(kAXTitleAttribute, of: entry.element) ?? ""
            ),
            frame: elementFrame(entry.element)
        )
        guard current == entry.fingerprint else {
            throw ComputerUseError.staleSnapshot
        }
        validated = true
        return entry
    }

    /// AX element handles can survive reparenting. Matching only their title
    /// and rectangle is insufficient authority to act in the selected window.
    private func requireMembership(
        _ element: AXUIElement,
        in window: AXUIElement,
        target: ComputerWindowIdentity
    ) throws {
        var processID: pid_t = 0
        guard AXUIElementGetPid(element, &processID) == .success,
              processID == target.processID else {
            throw ComputerUseError.targetChanged
        }
        if CFEqual(element, window) { return }
        if let owner: AXUIElement = attribute(kAXWindowAttribute, of: element) {
            guard CFEqual(owner, window) else { throw ComputerUseError.staleSnapshot }
            return
        }
        // Some native controls omit AXWindow. Their bounded parent chain must
        // still reach the exact selected AX window without crossing a process.
        var current = element
        var visited: [AXUIElement] = [element]
        for _ in 0...ComputerUsePolicy.maxAXDepth {
            guard let parent: AXUIElement = attribute(kAXParentAttribute, of: current),
                  !visited.contains(where: { CFEqual($0, parent) }) else {
                throw ComputerUseError.staleSnapshot
            }
            guard AXUIElementGetPid(parent, &processID) == .success,
                  processID == target.processID else {
                throw ComputerUseError.targetChanged
            }
            if CFEqual(parent, window) { return }
            visited.append(parent)
            current = parent
        }
        throw ComputerUseError.staleSnapshot
    }

    private func resolveWindow(_ target: ComputerWindowIdentity) throws -> AXUIElement {
        try Self.requirePermissions()
        guard ComputerUsePolicy.permitsTarget(target) else {
            throw ComputerUseError.invalidTarget
        }
        guard ComputerWindowProcessAuthority.isCurrent(target) else {
            throw ComputerUseError.targetChanged
        }

        let application = AXUIElementCreateApplication(target.processID)
        AXUIElementSetMessagingTimeout(
            application,
            ComputerUsePolicy.axMessagingTimeout
        )
        guard let windows: [AXUIElement] = attribute(
            kAXWindowsAttribute,
            of: application
        ) else { throw ComputerUseError.targetUnavailable }

        let matches = windows.filter { window in
            let title = stringAttribute(kAXTitleAttribute, of: window) ?? ""
            guard let frame = elementFrame(window) else { return false }
            return ComputerUsePolicy.matchesFrozenWindow(target, title: title, frame: frame)
        }
        guard matches.count == 1, let window = matches.first else {
            throw ComputerUseError.targetUnavailable
        }
        return window
    }

    private static func requirePermissions() throws {
        guard SystemComputerPermissionClient.shared.currentState().isReady else {
            throw ComputerUseError.permissionRequired
        }
        try Task.checkCancellation()
    }

    private func children(of element: AXUIElement) -> [AXUIElement] {
        let values: [AXUIElement] = attribute(
            kAXChildrenAttribute,
            of: element
        ) ?? []
        return Array(values.prefix(ComputerUsePolicy.maxAXNodes))
    }

    private func actions(of element: AXUIElement) -> [String] {
        var names: CFArray?
        guard AXUIElementCopyActionNames(element, &names) == .success,
              let names
        else { return [] }
        return (names as? [String]) ?? []
    }

    private func isValueSettable(_ element: AXUIElement) -> Bool {
        var settable = DarwinBoolean(false)
        guard AXUIElementIsAttributeSettable(
            element,
            kAXValueAttribute as CFString,
            &settable
        ) == .success else { return false }
        return settable.boolValue
    }

    private func stringAttribute(
        _ name: String,
        of element: AXUIElement
    ) -> String? {
        guard let value: AnyObject = attribute(name, of: element) else { return nil }
        if let string = value as? String { return string }
        return nil
    }

    private func boolAttribute(
        _ name: String,
        of element: AXUIElement
    ) -> Bool? {
        guard let value: AnyObject = attribute(name, of: element) else { return nil }
        return value as? Bool
    }

    private func boundedValueAttribute(of element: AXUIElement) -> String? {
        guard let value: AnyObject = attribute(kAXValueAttribute, of: element) else {
            return nil
        }
        if let string = value as? String {
            return ComputerUsePolicy.boundedString(string)
        }
        if let number = value as? NSNumber {
            return ComputerUsePolicy.boundedString(number.stringValue)
        }
        return nil
    }

    private func elementFrame(_ element: AXUIElement) -> CGRect? {
        guard let positionValue: AXValue = attribute(kAXPositionAttribute, of: element),
              let sizeValue: AXValue = attribute(kAXSizeAttribute, of: element)
        else { return nil }
        var position = CGPoint.zero
        var size = CGSize.zero
        guard AXValueGetValue(positionValue, .cgPoint, &position),
              AXValueGetValue(sizeValue, .cgSize, &size)
        else { return nil }
        return CGRect(origin: position, size: size)
    }

    private func attribute<T>(_ name: String, of element: AXUIElement) -> T? {
        var value: CFTypeRef?
        guard AXUIElementCopyAttributeValue(
            element,
            name as CFString,
            &value
        ) == .success else { return nil }
        return value as? T
    }

    private static func action(fromAXName name: String) -> ComputerAXAction? {
        switch name {
        case kAXPressAction: return .press
        case kAXConfirmAction: return .confirm
        case kAXIncrementAction: return .increment
        case kAXDecrementAction: return .decrement
        default: return nil
        }
    }

    private static func axName(for action: ComputerAXAction) -> String {
        switch action {
        case .press: return kAXPressAction
        case .confirm: return kAXConfirmAction
        case .increment: return kAXIncrementAction
        case .decrement: return kAXDecrementAction
        }
    }

    private static func encodedFrame(_ frame: CGRect) -> [String: Double] {
        [
            "x": frame.origin.x,
            "y": frame.origin.y,
            "width": frame.size.width,
            "height": frame.size.height,
        ]
    }

    private static func axFailure(_ error: AXError) -> ComputerUseError {
        ComputerUseError.accessibilityFailed("AXError \(error.rawValue)")
    }
}
