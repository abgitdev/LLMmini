import Darwin
import Foundation

/// Keeps generated files out of Git staging by adding a local exclusion
/// without editing tracked ignore rules.
///
/// Two layers, and neither edits the project's `.gitignore`:
/// - a folder the app owns holds a `.gitignore` of its own that ignores
///   everything in it. Git reads it wherever the repository's root is, and it is
///   there before a repository is: a model may run `git init && git add -A` as
///   one command, with no moment in between for the app;
/// - `.git/info/exclude` names the folders, which also covers the command
///   helper's `.llmini-build` inside a package folder below the root.
enum WorkspaceGitExclude {
    static let commandLogDirectory = ".llmini-command-logs"
    static let buildDirectory = ".llmini-build"

    /// Folders only the app writes into, from the project's root.
    static let ownedDirectories = [commandLogDirectory, buildDirectory, WorkspaceProgressMemory.directory]
    /// The same folders as `.git/info/exclude` names them. The first two may lie
    /// in a folder below the root; the app's own folder is at the root only.
    /// The last two are the path policy's files beside a file it writes: the
    /// temporary one of an atomic write, and one it set aside (`WorkspacePathPolicy`).
    static let patterns = [
        commandLogDirectory + "/", buildDirectory + "/", "/" + WorkspaceProgressMemory.directory + "/",
        ".llmini-write-*.tmp", ".llmini-rejected-*.tmp",
    ]
    static let heading = "# LLMmini: the app's own files in this folder (logs, build output, saved progress)"

    static let ignoreFileName = ".gitignore"
    static let ignoreFileContent = "# LLMmini writes this folder. Git leaves out everything in it.\n*\n"

    static let excludePath = ".git/info/exclude"
    /// A larger exclude file is left as it is.
    static let maximumExcludeBytes = 1 * 1_024 * 1_024

    enum Outcome: Equatable, Sendable {
        /// The folder holds no `.git`: nothing to do, and nothing was created.
        case notARepository
        /// `.git` is a file (a worktree, a submodule) or a link, or holds no
        /// `HEAD`: left alone. The folders' own `.gitignore` files still apply.
        case unsupportedLayout
        case alreadyPresent
        case added([String])
        /// The app keeps nothing in this project: its repository is left alone.
        case nothingToIgnore
        /// The file could not be read or written; the next call tries again.
        case failed
    }

    /// Both layers for the folders that exist. A few file-system calls and no
    /// write when everything is in place, so it runs after every tool call:
    /// the folder is usually no repository when a run starts, and the model's
    /// `git init` comes later.
    ///
    /// A project in which the app keeps nothing is not written to: a chat that
    /// only reads a repository leaves its exclude file as it is.
    /// `afterProjectCommand` is for a call that built or tested, where the
    /// helper may have made its build folder in a package below the root.
    @discardableResult
    static func ensure(policy: WorkspacePathPolicy, afterProjectCommand: Bool = false) -> Outcome {
        var keepsFiles = false
        for directory in ownedDirectories where ignoreContents(of: directory, policy: policy) { keepsFiles = true }
        guard keepsFiles || afterProjectCommand else { return .nothingToIgnore }
        return excludeInRepository(policy: policy)
    }

    /// Gives a folder the app owns its own `.gitignore`, unless it has one.
    /// `creatingDirectory` is for the moment before the app writes the first
    /// file into it: the folder is made, and Git never sees that file.
    /// Returns whether the folder is there.
    @discardableResult
    static func ignoreContents(of directory: String, policy: WorkspacePathPolicy, creatingDirectory: Bool = false) -> Bool {
        if !creatingDirectory {
            guard let mode = try? policy.nodeMode(at: directory), mode & S_IFMT == S_IFDIR else { return false }
        }
        let path = directory + "/" + ignoreFileName
        do {
            // Whatever is there (the user's own file, a folder) stays.
            _ = try policy.nodeMode(at: path)
            return true
        } catch let error as WorkspacePathPolicyError {
            guard case .pathDoesNotExist = error else { return !creatingDirectory }
        } catch {
            return !creatingDirectory
        }
        let created = (try? policy.createFileExclusively(at: path, data: Data(ignoreFileContent.utf8))) != nil
        return created || !creatingDirectory
    }

    /// Adds the missing patterns to `.git/info/exclude` and keeps every line
    /// that is there. Only for a `.git` folder at the project's root.
    @discardableResult
    static func excludeInRepository(policy: WorkspacePathPolicy) -> Outcome {
        do {
            guard try policy.nodeMode(at: ".git") & S_IFMT == S_IFDIR else { return .unsupportedLayout }
        } catch let error as WorkspacePathPolicyError {
            if case .pathDoesNotExist = error { return .notARepository }
            // A link named `.git` is not followed.
            if case .destinationOutsideWorkspace = error { return .unsupportedLayout }
            return .failed
        } catch {
            return .failed
        }
        // A folder that only happens to be named `.git`, or one `git init` is
        // still filling, is not written into.
        guard (try? policy.fileIdentity(at: ".git/HEAD")) != nil else { return .unsupportedLayout }
        // Another writer between the read and the write: read again, once.
        for _ in 0..<2 {
            let existing: BoundedFileSnapshot?
            do {
                existing = try policy.readFile(at: excludePath, maximumBytes: maximumExcludeBytes + 1)
            } catch let error as WorkspacePathPolicyError {
                guard case .pathDoesNotExist = error else { return .failed }
                existing = nil
            } catch {
                return .failed
            }
            if let existing, existing.isTruncated || existing.data.count > maximumExcludeBytes { return .failed }
            let text = existing.map { String(decoding: $0.data, as: UTF8.self) } ?? ""
            let present = Set(text.split(whereSeparator: \.isNewline).map(normalized))
            let missing = patterns.filter { !present.contains(normalized($0[...])) }
            guard !missing.isEmpty else { return .alreadyPresent }
            // The bytes that are there stay as they are; the new lines follow them.
            var payload = existing?.data ?? Data()
            if let last = payload.last, last != 0x0A { payload.append(0x0A) }
            if !text.contains(heading) { payload.append(contentsOf: (heading + "\n").utf8) }
            payload.append(contentsOf: missing.map { $0 + "\n" }.joined().utf8)
            do {
                if let existing {
                    try policy.overwriteFile(at: excludePath, data: payload, expectedIdentity: existing.identity)
                } else {
                    try policy.createFileExclusively(at: excludePath, data: payload)
                }
                return .added(missing)
            } catch let error as WorkspacePathPolicyError {
                switch error {
                case .fileIdentityChanged, .fileAlreadyExists: continue
                default: return .failed
                }
            } catch {
                return .failed
            }
        }
        return .failed
    }

    /// A line of the exclude file as a pattern to compare: `/x/`, `x/` and `x`
    /// name the same folder for this purpose, so a line the user wrote for one
    /// of these folders is not doubled.
    private static func normalized(_ line: Substring) -> String {
        var pattern = line.trimmingCharacters(in: .whitespacesAndNewlines)
        while pattern.hasPrefix("/") { pattern.removeFirst() }
        while pattern.hasSuffix("/") { pattern.removeLast() }
        return pattern
    }
}
