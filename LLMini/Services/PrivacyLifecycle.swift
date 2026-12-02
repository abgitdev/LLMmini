import Darwin
import Foundation

/// Process-bound privacy policy and narrow cleanup of artifacts created by
/// older LLMmini builds. It never scans or deletes user-selected workspaces or
/// model directories.
enum PrivacyLifecycle {
    static let bundleIdentifier = LocalChatStore.directoryName

    static func prepareForLaunch(fileManager: FileManager = .default, commandLogDirectory: URL? = nil) {
        setenv("HF_HUB_OFFLINE", "1", 1)
        setenv("TRANSFORMERS_OFFLINE", "1", 1)
        setenv("HF_HUB_DISABLE_TELEMETRY", "1", 1)
        setenv("DO_NOT_TRACK", "1", 1)
        UserShellEnvironment.removeStaleSnapshots()
        if !AppLaunchPolicy.isIsolatedTestHost(environment: ProcessInfo.processInfo.environment) {
            TerminalScratch.shared.removeAbandoned()
        }
        CommandOutputLog.purgeExpired(in: commandLogDirectory ?? fileManager.temporaryDirectory
            .appendingPathComponent("LLMmini-command-logs", isDirectory: true))
        clearRuntimeArtifacts(fileManager: fileManager)
    }

    static func finishShutdown(fileManager: FileManager = .default) async {
        await UserShellEnvironment.shared.shutdown()
        TerminalScratch.shared.removeAll()
        clearRuntimeArtifacts(fileManager: fileManager)
    }

    static func clearRuntimeArtifacts(fileManager: FileManager = .default) {
        if let caches = fileManager.urls(
            for: .cachesDirectory,
            in: .userDomainMask
        ).first {
            removeOwnedDirectory(
                caches.appendingPathComponent(bundleIdentifier),
                fileManager: fileManager
            )
        }
        if let library = fileManager.urls(
            for: .libraryDirectory,
            in: .userDomainMask
        ).first {
            removeOwnedDirectory(
                library
                    .appendingPathComponent("HTTPStorages", isDirectory: true)
                    .appendingPathComponent(bundleIdentifier, isDirectory: true),
                fileManager: fileManager
            )
            removeOwnedDirectory(
                library
                    .appendingPathComponent("WebKit", isDirectory: true)
                    .appendingPathComponent(bundleIdentifier, isDirectory: true),
                fileManager: fileManager
            )
            removeOwnedRegularFile(
                library
                    .appendingPathComponent("Cookies", isDirectory: true)
                    .appendingPathComponent("\(bundleIdentifier).binarycookies"),
                fileManager: fileManager
            )
            removeOwnedDirectory(
                library
                    .appendingPathComponent("Saved Application State", isDirectory: true)
                    .appendingPathComponent("\(bundleIdentifier).savedState", isDirectory: true),
                fileManager: fileManager
            )
        }
    }

    private static func removeOwnedDirectory(
        _ url: URL,
        fileManager: FileManager
    ) {
        guard let values = try? url.resourceValues(forKeys: [
            .isDirectoryKey,
            .isSymbolicLinkKey,
        ]),
        values.isDirectory == true,
        values.isSymbolicLink != true,
        isOwnedByCurrentUser(at: url, fileManager: fileManager)
        else { return }
        try? fileManager.removeItem(at: url)
    }

    private static func removeOwnedRegularFile(
        _ url: URL,
        fileManager: FileManager
    ) {
        guard isOwnedRegularFile(at: url, fileManager: fileManager) else { return }
        try? fileManager.removeItem(at: url)
    }

    private static func isOwnedRegularFile(
        at url: URL,
        fileManager: FileManager
    ) -> Bool {
        guard let values = try? url.resourceValues(forKeys: [
            .isRegularFileKey,
            .isSymbolicLinkKey,
        ]) else { return false }
        return values.isRegularFile == true
            && values.isSymbolicLink != true
            && isOwnedByCurrentUser(at: url, fileManager: fileManager)
    }

    private static func isOwnedByCurrentUser(
        at url: URL,
        fileManager: FileManager
    ) -> Bool {
        guard let attributes = try? fileManager.attributesOfItem(atPath: url.path),
              let owner = attributes[.ownerAccountID] as? NSNumber
        else { return false }
        return owner.uint32Value == getuid()
    }
}
