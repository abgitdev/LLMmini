import Foundation
import Darwin

/// Chooses bookmark options for a build that is deliberately **not** sandboxed.
///
/// Project builds and approved commands require an unsandboxed process:
/// `xcrun` refuses to run inside App Sandbox, which child processes inherit.
/// `WorkspacePathPolicy`, command approvals and the Safe Shell allowlist
/// enforce their respective boundaries for this configuration.
///
/// `.withSecurityScope` requires the sandbox entitlement. Creating a scoped
/// bookmark without it throws, and resolving one returns nil — folder selection
/// would break outright — so the option is used only if the process really is
/// sandboxed.
enum WorkspaceBookmarkPolicy {
    /// Set by the system for every sandboxed process. Read once: a process
    /// cannot enter or leave its container while running.
    static let isSandboxed: Bool = {
        ProcessInfo.processInfo.environment["APP_SANDBOX_CONTAINER_ID"] != nil
    }()

    static var creationOptions: URL.BookmarkCreationOptions {
        isSandboxed ? [.withSecurityScope] : []
    }

    static var resolutionOptions: URL.BookmarkResolutionOptions {
        isSandboxed ? [.withSecurityScope, .withoutUI] : [.withoutUI]
    }

    /// Ordinary bookmarks may carry an implicit grant, started by resolution.
    /// The store retains the original picker/resolved URL for its lifetime.
    /// Explicit scoped access is required only for sandboxed builds; an
    /// ordinary unsandboxed URL may legitimately answer false here.
    @discardableResult
    static func beginAccess(_ url: URL) -> Bool {
        guard isSandboxed else { return true }
        return url.startAccessingSecurityScopedResource()
    }

    /// Safe on an unscoped URL, and skipped entirely outside the sandbox so the
    /// call is never unbalanced.
    static func endAccess(_ url: URL) {
        guard isSandboxed else { return }
        url.stopAccessingSecurityScopedResource()
    }
}

extension URL {
    /// Mirrors `startAccessingSecurityScopedResource()` but answers `true`
    /// outside the sandbox, where explicit scoped access is not required.
    @discardableResult
    func llminiBeginWorkspaceAccess() -> Bool {
        WorkspaceBookmarkPolicy.beginAccess(self)
    }

    func llminiEndWorkspaceAccess() {
        WorkspaceBookmarkPolicy.endAccess(self)
    }
}

/// Retains the exact picker URL and its grant across asynchronous policy
/// rebinding. The store takes its own grant before this request is released.
final class WorkspaceAccessLease: Sendable, Equatable {
    let url: URL

    init(url: URL) throws {
        guard url.llminiBeginWorkspaceAccess() else {
            throw WorkspaceRootValidationError.accessFailed(url.path, EACCES)
        }
        self.url = url
    }

    deinit { url.llminiEndWorkspaceAccess() }

    static func == (lhs: WorkspaceAccessLease, rhs: WorkspaceAccessLease) -> Bool {
        lhs === rhs
    }
}
