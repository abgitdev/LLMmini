import Foundation

/// Builds a bounded, read-only project snapshot for models without tool calling.
enum ProjectContext {
    struct Snapshot: Sendable {
        let signature: String
        let promptBlock: String
    }

    static let maxTreeEntries = 400
    static let maxTreeChars = 3_000
    static let maxTotalChars = 8_000
    static let maxFileChars = 4_000
    static let maxFileBytes = maxFileChars * 4
    static let skipDirs = WorkspacePathPolicy.defaultExcludedDirectoryNames.union([
        ".venv", "__pycache__", ".next", "dist",
    ])

    /// Explicit listing paths still omit scratch contents; direct file reads
    /// retain their existing workspace policy and approval checks.
    static func isHiddenFromModelListing(_ relativePath: String) -> Bool {
        relativePath.split(separator: "/").contains {
            $0 == ".git" || $0 == ".build" || $0 == ".llmini-build"
        }
    }
    static let textExtensions: Set<String> = [
        "swift", "py", "js", "ts", "jsx", "tsx", "java", "kt", "rb", "go",
        "rs", "c", "h", "cpp", "hpp", "m", "mm", "cs", "php", "sh", "zsh",
        "bash", "html", "css", "scss", "json", "yaml", "yml", "toml", "xml",
        "md", "txt", "sql", "gradle", "makefile",
    ]
    /// Enumeration and file I/O run away from MainActor while cancellation is
    /// forwarded to the owned worker and checked between every bounded read.
    static func snapshot(
        rootPath: String,
        query: String? = nil
    ) async throws -> Snapshot {
        let configuredRoot = URL(
            fileURLWithPath: (rootPath as NSString).expandingTildeInPath,
            isDirectory: true
        )
        let validatedRoot = try WorkspaceRootValidator.validatedDirectory(
            configuredRoot
        )
        let policy = WorkspacePathPolicy(rootURL: validatedRoot.url)
        guard policy.matchesValidatedRoot(validatedRoot) else {
            throw WorkspaceRootValidationError.invalidDirectory(rootPath)
        }
        return try await snapshot(
            policy: policy,
            query: query
        )
    }

    static func snapshot(
        policy: WorkspacePathPolicy,
        query: String? = nil
    ) async throws -> Snapshot {
        let worker = Task.detached(priority: .userInitiated) {
            try buildSnapshot(policy: policy, query: query)
        }
        return try await withTaskCancellationHandler(
            operation: { try await worker.value },
            onCancel: { worker.cancel() }
        )
    }

    private static func buildSnapshot(
        policy: WorkspacePathPolicy,
        query: String?
    ) throws -> Snapshot {
        try Task.checkCancellation()
        let root = policy.workspaceRoot
        let enumeration: WorkspaceEnumerationSnapshot
        do {
            enumeration = try policy.enumerateRecursively(
                maximumEntries: maxTreeEntries,
                maximumDepth: 64,
                skipHidden: true,
                excludedDirectoryNames: skipDirs
            )
        } catch let error as WorkspacePathPolicyError
            where error == .workspaceIdentityChanged {
            return Snapshot(
                signature: "missing:\(root.path)",
                promptBlock: "\n\nProject folder not found: \(root.path)"
            )
        } catch {
            throw error
        }

        var tree: [String] = []
        var treeChars = 0
        var treeWasTruncated = enumeration.isTruncated
        var files: [(
            relativePath: String,
            identity: RegularFileIdentity,
            relevance: Int
        )] = []
        var signatureHasher = Hasher()

        for entry in enumeration.entries where entry.kind == .file {
            try Task.checkCancellation()
            let relativePath = entry.relativePath
            guard !PersistentMemoryKind.isProjectMemoryRootPath(relativePath) else {
                continue
            }
            guard let identity = try? policy.fileIdentity(at: relativePath) else {
                continue
            }

            let displayPath = sanitizedPath(relativePath)
            let addedChars = displayPath.count + (tree.isEmpty ? 0 : 1)
            if treeChars + addedChars <= maxTreeChars {
                tree.append(displayPath)
                treeChars += addedChars
            } else {
                treeWasTruncated = true
            }

            signatureHasher.combine(relativePath)
            signatureHasher.combine(identity.device)
            signatureHasher.combine(identity.inode)
            signatureHasher.combine(identity.size)
            signatureHasher.combine(identity.modificationSeconds)
            signatureHasher.combine(identity.modificationNanoseconds)

            let pathExtension = (relativePath as NSString)
                .pathExtension.lowercased()
            if textExtensions.contains(pathExtension)
                || pathExtension.isEmpty {
                files.append((
                    relativePath,
                    identity,
                    relevanceScore(relativePath: relativePath, query: query)
                ))
            }
        }

        files.sort {
            if $0.relevance == $1.relevance {
                return $0.relativePath.localizedStandardCompare($1.relativePath)
                    == .orderedAscending
            }
            return $0.relevance > $1.relevance
        }

        var block = "\n\n# Project folder: \(root.path)\n\nFile tree:\n"
        var totalChars = block.count
        let treeText = tree.isEmpty ? "(empty)" : tree.joined(separator: "\n")
        appendIfFits(treeText, to: &block, count: &totalChars)
        if treeWasTruncated {
            appendIfFits("\n… (tree truncated)", to: &block, count: &totalChars)
        }

        var included = 0
        for file in files where totalChars < maxTotalChars {
            try Task.checkCancellation()
            let snapshot: BoundedFileSnapshot
            do {
                snapshot = try policy.readFile(
                    at: file.relativePath,
                    maximumBytes: maxFileBytes
                )
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                continue
            }
            guard snapshot.identity.matchesContents(of: file.identity) else { continue }
            guard let decoded = decodeUTF8(
                snapshot.data,
                allowingTruncatedBoundary: snapshot.isTruncated
            ) else { continue }

            let characterTruncated = decoded.count > maxFileChars
            let text = characterTruncated
                ? String(decoded.prefix(maxFileChars))
                : decoded
            let truncated = snapshot.isTruncated || characterTruncated
            let snippet = truncated ? text + "\n… (truncated)" : text
            let fenced = "\n\n## \(sanitizedPath(file.relativePath))\n```\n\(snippet)\n```"
            guard appendIfFits(
                fenced,
                to: &block,
                count: &totalChars
            ) else { continue }
            signatureHasher.combine(snapshot.data)
            included += 1
        }

        let footer = "\n\n(\(tree.count) files listed, \(included) file contents included.)"
        appendIfFits(footer, to: &block, count: &totalChars)
        return Snapshot(
            signature: String(signatureHasher.finalize()),
            promptBlock: block
        )
    }

    @discardableResult
    private static func appendIfFits(
        _ text: String,
        to output: inout String,
        count: inout Int
    ) -> Bool {
        let added = text.count
        guard count + added <= maxTotalChars else { return false }
        output += text
        count += added
        return true
    }

    private static func decodeUTF8(
        _ data: Data,
        allowingTruncatedBoundary: Bool
    ) -> String? {
        if let text = String(data: data, encoding: .utf8) { return text }
        guard allowingTruncatedBoundary else { return nil }
        var prefix = data
        for _ in 0..<3 where !prefix.isEmpty {
            prefix.removeLast()
            if let text = String(data: prefix, encoding: .utf8) { return text }
        }
        return nil
    }

    private static func sanitizedPath(_ path: String) -> String {
        path.replacingOccurrences(of: "\n", with: "�")
            .replacingOccurrences(of: "\r", with: "�")
    }

    /// Folder mode is prompt context, not an indexer. Rank explicitly named
    /// files first and keep a small useful project overview so a large source
    /// tree does not look frozen while a local model prefills irrelevant text.
    private static func relevanceScore(
        relativePath: String,
        query: String?
    ) -> Int {
        let path = relativePath.lowercased()
        let name = (relativePath as NSString).lastPathComponent.lowercased()
        let stem = (name as NSString).deletingPathExtension
        let normalizedQuery = (query ?? "").lowercased()
        var score = max(0, 300 - relativePath.split(separator: "/").count * 20)

        if !normalizedQuery.isEmpty {
            if normalizedQuery.contains(path) { score += 20_000 }
            if normalizedQuery.contains(name) { score += 16_000 }
            if stem.count >= 3, normalizedQuery.contains(stem) { score += 8_000 }

            let queryTokens = Set(normalizedQuery.split(whereSeparator: {
                !$0.isLetter && !$0.isNumber
            }).filter { $0.count >= 3 }.map(String.init))
            let pathTokens = Set(path.split(whereSeparator: {
                !$0.isLetter && !$0.isNumber
            }).filter { $0.count >= 3 }.map(String.init))
            score += queryTokens.intersection(pathTokens).count * 800
        }

        switch name {
        case "readme.md": score += 4_000
        case "package.swift", "project.yml", "package.json", "pyproject.toml":
            score += 3_000
        case "agents.md", "design_brief.md": score += 2_000
        case "tokenizer.json", "model.safetensors.index.json", "package.resolved":
            score -= 3_000
        default: break
        }
        return score
    }
}
