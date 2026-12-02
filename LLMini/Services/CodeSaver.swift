import Foundation

/// Writing is allowed only after an explicit user action in the UI.
enum CodeSaver {
    static let maxWriteBytes = 256_000
    private static let maxCollisionAttempts = 1_000

    struct Directive: Sendable {
        let path: String
        let code: String
    }

    enum WriteResult: Sendable {
        case saved(relativePath: String, byteCount: Int)
        case failure(String)

        var message: String {
            switch self {
            case .saved(let relativePath, let byteCount):
                return "Saved \(relativePath) (\(byteCount) bytes)"
            case .failure(let message):
                return message
            }
        }
    }

    /// Writes strictly inside the project folder; never overwrites (adds -2, -3…).
    static func write(_ directive: Directive, projectRoot: String) -> String {
        writeResult(directive, projectRoot: projectRoot).message
    }

    /// The button owns this worker through completion, including cancellation.
    /// Descriptor traversal, writes and durability synchronization stay off UI.
    static func writeResultAsync(_ directive: Directive, projectRoot: String) async -> WriteResult {
        let worker = Task.detached(priority: .utility) {
            writeResult(directive, projectRoot: projectRoot)
        }
        return await withTaskCancellationHandler {
            await worker.value
        } onCancel: {
            worker.cancel()
        }
    }

    static func writeResult(
        _ directive: Directive,
        projectRoot: String
    ) -> WriteResult {
        guard !PersistentMemoryKind.isProjectMemoryRootPath(directive.path) else {
            return .failure(
                "Error: project_memory.md is reserved for volatile Session Memory and is never written to disk"
            )
        }
        let root = URL(fileURLWithPath: (projectRoot as NSString).expandingTildeInPath, isDirectory: true)
        let policy: WorkspacePathPolicy
        do {
            let validatedRoot = try WorkspaceRootValidator.validatedDirectory(root)
            let created = WorkspacePathPolicy(rootURL: validatedRoot.url)
            guard created.matchesValidatedRoot(validatedRoot) else {
                throw WorkspaceRootValidationError.invalidDirectory(projectRoot)
            }
            policy = created
        } catch {
            return .failure("Error: \(error.localizedDescription)")
        }
        let data = Data(directive.code.utf8)
        guard data.count <= maxWriteBytes else {
            return .failure(
                "Error: content exceeds the \(maxWriteBytes)-byte save limit"
            )
        }

        for attempt in 1...maxCollisionAttempts {
            let path = candidatePath(directive.path, attempt: attempt)
            do {
                _ = try policy.createFileExclusively(at: path, data: data)
                return .saved(relativePath: path, byteCount: data.count)
            } catch let error as WorkspacePathPolicyError {
                if case .fileAlreadyExists = error {
                    continue
                }
                if case .committedButNotDurable = error {
                    return .saved(relativePath: path, byteCount: data.count)
                }
                return .failure(
                    "Error saving \(directive.path): \(error.localizedDescription)"
                )
            } catch {
                return .failure(
                    "Error saving \(directive.path): \(error.localizedDescription)"
                )
            }
        }
        return .failure(
            "Error saving \(directive.path): too many files use that name"
        )
    }

    private static func candidatePath(
        _ originalPath: String,
        attempt: Int
    ) -> String {
        guard attempt > 1 else { return originalPath }
        let parent = (originalPath as NSString).deletingLastPathComponent
        let fileName = (originalPath as NSString).lastPathComponent
        let base = (fileName as NSString).deletingPathExtension
        let ext = (fileName as NSString).pathExtension
        let suffixed = ext.isEmpty
            ? "\(base)-\(attempt)"
            : "\(base)-\(attempt).\(ext)"
        return parent.isEmpty ? suffixed : "\(parent)/\(suffixed)"
    }
}
