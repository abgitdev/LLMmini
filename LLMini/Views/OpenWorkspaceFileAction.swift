import SwiftUI

/// Opens a file of the current project in the app's file viewer. The
/// default does nothing, so views can offer the click before the viewer
/// exists in a given window.
struct OpenWorkspaceFileAction: Sendable {
    let handler: @MainActor @Sendable (_ path: String, _ line: Int?) -> Void
    @MainActor func callAsFunction(_ path: String, line: Int? = nil) { handler(path, line) }
}

private struct OpenWorkspaceFileActionKey: EnvironmentKey {
    static let defaultValue = OpenWorkspaceFileAction { _, _ in }
}

extension EnvironmentValues {
    var openWorkspaceFile: OpenWorkspaceFileAction {
        get { self[OpenWorkspaceFileActionKey.self] }
        set { self[OpenWorkspaceFileActionKey.self] = newValue }
    }
}
