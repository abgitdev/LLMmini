import Foundation

/// Performs bounded, in-process regular-expression search over files that are
/// reopened through `WorkspacePathPolicy`. The production limits are app-owned;
/// model-supplied arguments cannot increase the amount of work or output.
struct CodeSearchRuntime: Sendable {
    struct Limits: Sendable {
        let maximumQueryBytes: Int
        let maximumFiles: Int
        let maximumDepth: Int
        let maximumTotalBytes: Int
        let maximumFileBytes: Int
        let maximumMatches: Int
        let maximumPreviewBytes: Int
        let maximumOutputBytes: Int
        let timeoutSeconds: TimeInterval

        static let production = Limits(
            maximumQueryBytes: 1_024,
            maximumFiles: 100_000,
            maximumDepth: 128,
            maximumTotalBytes: .max,
            maximumFileBytes: 1 * 1_024 * 1_024,
            maximumMatches: 200,
            maximumPreviewBytes: 512,
            maximumOutputBytes: AgentToolbox.maxListOutputBytes,
            timeoutSeconds: .infinity
        )
    }

    private struct Candidate: Sendable {
        let relativePath: String
    }

    private struct Match: Sendable {
        let relativePath: String
        let lineNumber: Int
        let preview: String
    }

    private enum IncompleteReason: String, CaseIterable, Comparable, Sendable {
        case byteLimit = "byte limit reached"
        case binary = "binary/non-UTF-8 files skipped"
        case cancelled = "cancelled"
        case depthLimit = "directory depth limit reached"
        case fileLimit = "file scan limit reached"
        case matches = "match limit reached"
        case output = "output limit reached"
        case oversized = "oversized files skipped"
        case readFailure = "files changed or became unreadable"
        case regexStopped = "regex stopped at the deadline"

        static func < (lhs: Self, rhs: Self) -> Bool {
            lhs.rawValue < rhs.rawValue
        }
    }

    private let policy: WorkspacePathPolicy
    private let limits: Limits

    init(
        policy: WorkspacePathPolicy,
        limits: Limits = .production
    ) {
        self.policy = policy
        self.limits = limits
    }

    func search(
        query: String,
        path: String?,
        glob: String?
    ) throws -> String {
        guard !query.isEmpty else {
            throw AgentRuntime.ToolError.invalidArguments(
                "query must not be empty"
            )
        }
        guard query.utf8.count <= limits.maximumQueryBytes else {
            throw AgentRuntime.ToolError.invalidArguments(
                "query exceeds the \(limits.maximumQueryBytes)-byte UTF-8 limit"
            )
        }

        let expression: NSRegularExpression
        do {
            expression = try NSRegularExpression(pattern: query)
        } catch {
            throw AgentRuntime.ToolError.invalidArguments(
                "query must be a valid NSRegularExpression pattern"
            )
        }
        let globExpression = try glob.map(Self.compileGlob)
        let deadline = Date().addingTimeInterval(limits.timeoutSeconds)

        var matches: [Match] = []
        var incompleteReasons: Set<IncompleteReason> = []
        var binaryFilesSkipped = 0
        var eligibleFiles = 0
        var completelySearchedFiles = 0
        var totalBytesRead = 0

        do {
            let candidateResult = try candidates(path: path)
            if candidateResult.entriesTruncated {
                incompleteReasons.insert(.fileLimit)
            }
            if candidateResult.depthLimited {
                incompleteReasons.insert(.depthLimit)
            }
            let candidates = candidateResult.candidates.filter { candidate in
                guard let globExpression else { return true }
                let target = glob?.contains("/") == true
                    ? candidate.relativePath
                    : candidate.relativePath.split(separator: "/").last.map(String.init)
                        ?? candidate.relativePath
                let range = NSRange(target.startIndex..<target.endIndex, in: target)
                var matched = false
                globExpression.enumerateMatches(
                    in: target,
                    options: [],
                    range: range
                ) { result, _, stop in
                    guard result != nil else { return }
                    matched = true
                    stop.pointee = true
                }
                return matched
            }

            fileLoop: for candidate in candidates {
                try Task.checkCancellation()
                if Date() >= deadline {
                    incompleteReasons.insert(.regexStopped)
                    break
                }
                eligibleFiles += 1

                guard totalBytesRead < limits.maximumTotalBytes else {
                    incompleteReasons.insert(.byteLimit)
                    break
                }

                // Directory metadata is only a candidate hint. Every processed
                // file is reopened through the canonical policy, and a bounded
                // prefix never proves that the rest of the file has no matches.
                let remainingTotalBytes = limits.maximumTotalBytes - totalBytesRead
                let readLimit = min(limits.maximumFileBytes, remainingTotalBytes)

                let snapshot: BoundedFileSnapshot
                do {
                    snapshot = try policy.readFile(
                        at: candidate.relativePath,
                        maximumBytes: readLimit
                    )
                } catch is CancellationError {
                    throw CancellationError()
                } catch {
                    if path != nil { throw error }
                    incompleteReasons.insert(.readFailure)
                    continue
                }
                totalBytesRead += snapshot.data.count
                if snapshot.isTruncated {
                    if readLimit < limits.maximumFileBytes {
                        incompleteReasons.insert(.byteLimit)
                        break
                    }
                    incompleteReasons.insert(.oversized)
                    continue
                }
                guard !snapshot.data.contains(0),
                      let text = String(data: snapshot.data, encoding: .utf8)
                else {
                    binaryFilesSkipped += 1
                    continue
                }

                completelySearchedFiles += 1
                let lines = AgentToolbox.lineRanges(in: text)
                for (offset, lineRange) in lines.enumerated() {
                    try Task.checkCancellation()
                    guard Date() < deadline else {
                        incompleteReasons.insert(.regexStopped)
                        break fileLoop
                    }
                    // Share the scalar-level line splitter used by numbered
                    // reads and line-addressed edits. Swift treats CRLF as one
                    // Character, so a Character split would make a CRLF file
                    // appear to be a single search line.
                    let line = AgentToolbox.lineBody(text[lineRange])
                    let range = NSRange(line.startIndex..<line.endIndex, in: line)
                    var stoppedByRuntime = false
                    expression.enumerateMatches(
                        in: line,
                        options: [.reportProgress],
                        range: range
                    ) { result, _, stop in
                        if Task.isCancelled || Date() >= deadline {
                            stoppedByRuntime = true
                            stop.pointee = true
                            return
                        }
                        guard result != nil else { return }
                        matches.append(
                            Match(
                                relativePath: candidate.relativePath,
                                lineNumber: offset + 1,
                                preview: AgentToolbox.boundedUTF8(
                                    line,
                                    maximumBytes: limits.maximumPreviewBytes
                                )
                            )
                        )
                        if matches.count >= limits.maximumMatches {
                            incompleteReasons.insert(.matches)
                            stop.pointee = true
                        }
                    }
                    if stoppedByRuntime {
                        incompleteReasons.insert(
                            Task.isCancelled ? .cancelled : .regexStopped
                        )
                        break fileLoop
                    }
                    if incompleteReasons.contains(.matches) {
                        break fileLoop
                    }
                }
            }
        } catch is CancellationError {
            incompleteReasons.insert(.cancelled)
        }

        if eligibleFiles > 0, completelySearchedFiles == 0,
           incompleteReasons.isEmpty {
            incompleteReasons.insert(
                binaryFilesSkipped > 0 ? .binary : .readFailure
            )
        }
        return render(
            matches: matches,
            incompleteReasons: incompleteReasons,
            binaryFilesSkipped: binaryFilesSkipped,
            allEligibleFilesSkipped: eligibleFiles > 0 && completelySearchedFiles == 0
        )
    }

    private func candidates(
        path: String?
    ) throws -> (
        candidates: [Candidate],
        entriesTruncated: Bool,
        depthLimited: Bool
    ) {
        if let path {
            do {
                _ = try policy.fileIdentity(at: path)
                return ([Candidate(relativePath: path)], false, false)
            } catch let error as WorkspacePathPolicyError {
                guard case .notRegularFile = error else { throw error }
            }
        }

        let snapshot = try policy.enumerateRecursively(
            at: path,
            maximumEntries: limits.maximumFiles,
            maximumDepth: limits.maximumDepth,
            skipHidden: true,
            excludedDirectoryNames: WorkspacePathPolicy.defaultExcludedDirectoryNames
        )
        return (
            snapshot.entries.compactMap { entry in
                guard entry.kind == .file else { return nil }
                return Candidate(relativePath: entry.relativePath)
            },
            snapshot.entriesTruncated,
            snapshot.depthLimited
        )
    }

    private func render(
        matches: [Match],
        incompleteReasons initialReasons: Set<IncompleteReason>,
        binaryFilesSkipped: Int,
        allEligibleFilesSkipped: Bool
    ) -> String {
        var reasons = initialReasons
        if allEligibleFilesSkipped, binaryFilesSkipped > 0 {
            reasons.insert(.binary)
        }

        func footer(for reasons: Set<IncompleteReason>) -> String {
            let detail = reasons.sorted().map(\.rawValue).joined(separator: ", ")
            return "… Search incomplete: \(detail). Narrow path/glob/query. If depth-limited, search that deeper subdirectory. Call read_file at the relevant line."
        }
        let maximumFooterReserve = footer(
            for: Set(IncompleteReason.allCases)
        ).utf8.count + 1
        let binaryNote = binaryFilesSkipped > 0
            ? "Note: skipped \(binaryFilesSkipped) binary/non-UTF-8 file(s) by contract."
            : nil

        var lines: [String] = []
        var usedBytes = 0
        var lastPath: String?

        func bytesToAppend(_ chunk: [String]) -> Int {
            let body = chunk.joined(separator: "\n")
            return body.utf8.count + (lines.isEmpty || body.isEmpty ? 0 : 1)
        }

        for match in matches {
            var chunk: [String] = []
            if match.relativePath != lastPath {
                chunk.append(match.relativePath)
            }
            chunk.append("  Line \(match.lineNumber): \(match.preview)")
            let reserve = maximumFooterReserve
            guard usedBytes + bytesToAppend(chunk) + reserve
                    <= limits.maximumOutputBytes
            else {
                reasons.insert(.output)
                break
            }
            usedBytes += bytesToAppend(chunk)
            lines.append(contentsOf: chunk)
            lastPath = match.relativePath
        }

        if matches.isEmpty, reasons.isEmpty {
            lines = ["No matches found"]
            usedBytes = lines[0].utf8.count
        } else if matches.isEmpty {
            lines = ["No complete matches reported"]
            usedBytes = lines[0].utf8.count
        }

        if let binaryNote, !allEligibleFilesSkipped {
            let noteBytes = binaryNote.utf8.count + (lines.isEmpty ? 0 : 1)
            let reserve = maximumFooterReserve
            if usedBytes + noteBytes + reserve <= limits.maximumOutputBytes {
                lines.append(binaryNote)
                usedBytes += noteBytes
            } else {
                reasons.insert(.output)
            }
        }

        if !reasons.isEmpty {
            let marker = footer(for: reasons)
            let separatorBytes = lines.isEmpty ? 0 : 1
            if usedBytes + separatorBytes + marker.utf8.count
                <= limits.maximumOutputBytes {
                lines.append(marker)
            } else {
                let available = max(0, limits.maximumOutputBytes - usedBytes - separatorBytes)
                if available > 0 {
                    lines.append(AgentToolbox.boundedUTF8(marker, maximumBytes: available))
                }
            }
        }

        return AgentToolbox.boundedUTF8(
            lines.joined(separator: "\n"),
            maximumBytes: limits.maximumOutputBytes
        )
    }

    private static func compileGlob(_ glob: String) throws -> NSRegularExpression {
        guard !glob.isEmpty, glob.utf8.count <= WorkspacePathPolicy.maximumPathLabelBytes,
              !glob.hasPrefix("!")
        else {
            throw AgentRuntime.ToolError.invalidArguments(
                "glob must be one positive bounded pattern"
            )
        }

        var pattern = "^"
        var index = glob.startIndex
        while index < glob.endIndex {
            let character = glob[index]
            switch character {
            case "*": pattern += "[^/]*"
            case "?": pattern += "[^/]"
            case "{":
                guard let close = glob[index...].firstIndex(of: "}")
                else {
                    throw AgentRuntime.ToolError.invalidArguments("glob has malformed braces")
                }
                let bodyStart = glob.index(after: index)
                let alternatives = glob[bodyStart..<close].split(
                    separator: ",",
                    omittingEmptySubsequences: false
                )
                guard alternatives.count > 1,
                      alternatives.allSatisfy({ !$0.isEmpty })
                else {
                    throw AgentRuntime.ToolError.invalidArguments("glob has malformed braces")
                }
                pattern += "(?:" + alternatives.map {
                    NSRegularExpression.escapedPattern(for: String($0))
                }.joined(separator: "|") + ")"
                index = close
            case "}", ",":
                throw AgentRuntime.ToolError.invalidArguments(
                    "glob must be one positive pattern"
                )
            default:
                pattern += NSRegularExpression.escapedPattern(for: String(character))
            }
            index = glob.index(after: index)
        }
        pattern += "$"
        do {
            return try NSRegularExpression(pattern: pattern)
        } catch {
            throw AgentRuntime.ToolError.invalidArguments("glob is invalid")
        }
    }
}
