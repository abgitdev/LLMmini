import Foundation

/// A bounded, model-independent summary of the harness's current run state.
struct WorkspaceProgressSnapshot: Sendable {
    var task: String
    var plan: [String]
    var changedFiles: [String]
    var commands: [String]
    var errors: [String]
    var nextStep: String
    var model: String
    var lastRun: String?
    var notes: [String]
    var timestamp: Date

    init(
        task: String,
        plan: [String] = [],
        changedFiles: [String] = [],
        commands: [String] = [],
        errors: [String] = [],
        nextStep: String,
        model: String,
        lastRun: String? = nil,
        notes: [String] = [],
        timestamp: Date = Date()
    ) {
        self.task = task
        self.plan = plan
        self.changedFiles = changedFiles
        self.commands = commands
        self.errors = errors
        self.nextStep = nextStep
        self.model = model
        self.lastRun = lastRun
        self.notes = notes
        self.timestamp = timestamp
    }
}

enum WorkspaceProgressMemoryError: Error, LocalizedError {
    case oversizedInstructions
    case notUTF8
    case malformedProgress
    case oversizedProgress

    var errorDescription: String? {
        switch self {
        case .oversizedInstructions:
            return "Saved progress was skipped: the file exceeds 256 KB."
        case .notUTF8:
            return "Saved progress was skipped: the file is not UTF-8."
        case .malformedProgress:
            return "Saved progress was skipped: progress delimiters are incomplete or duplicated."
        case .oversizedProgress:
            return "Saved progress was skipped: the generated block exceeds 6 KB."
        }
    }
}

/// The saved progress of the last Agent work in a project: a bounded block
/// between two markers, which a new chat in the folder reads back.
///
/// The app keeps it in a file of its own, `.llmini/local/progress.md`, which Git
/// ignores (`WorkspaceGitExclude`). Older builds put the progress block
/// in `AGENTS.md`, which could dirty the tree after the final commit.
/// The legacy block remains readable until the dedicated file exists.
///
/// `.llmini` is closed to the model's tools and commands like `AGENTS.md`
/// (`ProtectedWorkspacePaths`), so what a later prompt reads back is the app's.
/// Publication goes through the workspace policy's identity-checked atomic operations.
enum WorkspaceProgressMemory {
    /// The project's instruction file, where an older build kept the block.
    static let fileName = "AGENTS.md"
    /// The app's own folder in a project; Git ignores everything in it.
    static let directory = ".llmini/local"
    /// The app's own file with the block.
    static let progressPath = directory + "/progress.md"
    static let startMarker = "<!-- llmini:progress:start -->"
    static let endMarker = "<!-- llmini:progress:end -->"
    static let maximumProgressBytes = 6 * 1_024
    static let maximumInstructionBytes = 256 * 1_024
    /// The app's own file holds its heading and one block; more is not read.
    static let maximumOwnFileBytes = 4 * maximumProgressBytes
    /// What the user reads who opens the file. It must not contain the markers' prefix.
    static let ownFileHeading = "# LLMmini progress\n\nLLMmini rewrites this file during Agent work in this folder and reads it when a new chat starts here. Git ignores it.\n\n"

    /// Where the saved progress was read from.
    enum Location: Equatable, Sendable {
        /// `.llmini/local/progress.md`.
        case ownFile
        /// The block an older build left in `AGENTS.md`.
        case instructionFile
    }

    struct Stored: Equatable, Sendable {
        /// The progress text, without markers or surrounding blank lines.
        let text: String
        /// The same with its markers, as the instructions show it.
        let block: String
        let location: Location
    }

    // Only writers of the same workspace serialize. The registry lock is
    // released before opening a file; an unavailable volume cannot stall
    // reads or writes in unrelated projects. Entries live only while in use.
    private final class WriteLock: @unchecked Sendable {
        let lock = NSLock()
        var users = 0
    }
    private static let registryLock = NSLock()
    nonisolated(unsafe) private static var writers: [String: WriteLock] = [:]

    private static func withWriter<T>(policy: WorkspacePathPolicy, _ body: () throws -> T) rethrows -> T {
        let key = policy.workspaceRoot.path
        let entry = registryLock.withLock {
            let entry = writers[key] ?? WriteLock()
            entry.users += 1
            writers[key] = entry
            return entry
        }
        defer {
            registryLock.withLock {
                entry.users -= 1
                if entry.users == 0 { writers[key] = nil }
            }
        }
        return try entry.lock.withLock(body)
    }
    private static let startBytes = Data(startMarker.utf8)
    private static let endBytes = Data(endMarker.utf8)
    private static let markerPrefixBytes = Data("<!-- llmini:progress:".utf8)

    /// Returns the saved progress text, without markers or surrounding blank
    /// lines. Missing, unsafe, malformed, or oversized files have no snapshot.
    static func read(policy: WorkspacePathPolicy) -> String? {
        stored(policy: policy)?.text
    }

    /// The saved progress and where it is. The app's own file wins: once it
    /// holds a block, what an older build left in `AGENTS.md` is history.
    static func stored(policy: WorkspacePathPolicy) -> Stored? {
        if let snapshot = try? policy.readFile(at: progressPath, maximumBytes: maximumOwnFileBytes),
           !snapshot.isTruncated, let own = stored(in: snapshot.data, location: .ownFile) {
            return own
        }
        guard let snapshot = try? instructionSnapshot(policy: policy) else { return nil }
        return stored(in: snapshot.data, location: .instructionFile)
    }

    private static func stored(in data: Data, location: Location) -> Stored? {
        guard let range = try? progressRange(in: data),
              range.count + startBytes.count + endBytes.count <= maximumProgressBytes,
              let text = String(data: data[range], encoding: .utf8)
        else { return nil }
        return Stored(text: text.trimmingCharacters(in: .whitespacesAndNewlines),
                      block: startMarker + text + endMarker, location: location)
    }

    /// Saves locally without inference, into the app's own file only. Call
    /// outside a cancelled Swift task so the path policy's cancellation checks
    /// do not discard a Stop checkpoint.
    @discardableResult
    static func write(
        policy: WorkspacePathPolicy,
        progress: WorkspaceProgressSnapshot
    ) throws -> String {
        try withWriter(policy: policy) {
            let existing: BoundedFileSnapshot?
            do {
                existing = try policy.readFile(at: progressPath, maximumBytes: maximumOwnFileBytes)
            } catch let error as WorkspacePathPolicyError {
                if case .pathDoesNotExist = error {
                    existing = nil
                } else {
                    throw error
                }
            }

            // The app's file, or for the first save after an older build the
            // block that build left in AGENTS.md.
            let previousText = stored(policy: policy)?.text ?? ""
            var mergedProgress = progress
            // A deterministic update must not erase facts learned by an earlier
            // review or session. New facts replace the oldest only at the bound.
            mergedProgress.notes = mergedNotes(
                previous: notes(from: previousText),
                additions: progress.notes
            )
            let body = "\n" + render(mergedProgress) + "\n"
            let block = startMarker + body + endMarker
            guard block.utf8.count <= maximumProgressBytes else {
                throw WorkspaceProgressMemoryError.oversizedProgress
            }
            // The whole file is the app's: a damaged or hand-edited one is replaced.
            let payload = Data((ownFileHeading + block + "\n").utf8)
            // Git ignores the folder before the file is in it.
            WorkspaceGitExclude.ignoreContents(of: directory, policy: policy, creatingDirectory: true)
            if let existing {
                try policy.overwriteFile(
                    at: progressPath,
                    data: payload,
                    expectedIdentity: existing.identity
                )
            } else {
                try policy.createFileExclusively(at: progressPath, data: payload)
            }
            WorkspaceGitExclude.excludeInRepository(policy: policy)
            return body.trimmingCharacters(in: .whitespacesAndNewlines)
        }
    }

    /// The Notes section is deliberately plain text and bounded to five lines.
    static func notes(from progressBlock: String) -> [String] {
        let bounded = boundedText(progressBlock, maximumBytes: maximumProgressBytes)
        var inNotes = false
        var result: [String] = []
        for line in bounded.components(separatedBy: .newlines) {
            if line == "Notes:" {
                inNotes = true
                continue
            }
            guard inNotes else { continue }
            guard line.hasPrefix("- ") else { break }
            let note = singleLine(String(line.dropFirst(2)), maximumBytes: 96)
            if !note.isEmpty && note != "None recorded." { result.append(note) }
            if result.count == 5 { break }
        }
        return result
    }

    /// Retain the last useful checkpoint when a fresh chat is interrupted
    /// before it has made a plan or performed any work of its own.
    static func snapshot(from progressBlock: String, model: String) -> WorkspaceProgressSnapshot? {
        let lines = boundedText(progressBlock, maximumBytes: maximumProgressBytes)
            .components(separatedBy: .newlines)
        func value(_ prefix: String) -> String? {
            lines.first { $0.hasPrefix(prefix) }.map { String($0.dropFirst(prefix.count)) }
        }
        func section(_ title: String) -> [String] {
            guard let start = lines.firstIndex(of: title + ":") else { return [] }
            return lines.dropFirst(start + 1).prefix { $0.hasPrefix("- ") }
                .map { String($0.dropFirst(2)) }.filter { $0 != "None recorded." }
        }
        guard let task = value("Task: "), let next = value("Next step: ") else { return nil }
        return WorkspaceProgressSnapshot(task: task, plan: section("Plan"),
            changedFiles: section("Files changed"), commands: section("Build/test commands and last result"),
            errors: section("Unresolved errors"), nextStep: next, model: model,
            notes: notes(from: progressBlock))
    }

    private static func instructionSnapshot(
        policy: WorkspacePathPolicy
    ) throws -> BoundedFileSnapshot {
        let snapshot = try policy.readFile(at: fileName, maximumBytes: maximumInstructionBytes)
        guard !snapshot.isTruncated, snapshot.identity.size <= maximumInstructionBytes else {
            throw WorkspaceProgressMemoryError.oversizedInstructions
        }
        guard String(data: snapshot.data, encoding: .utf8) != nil else {
            throw WorkspaceProgressMemoryError.notUTF8
        }
        return snapshot
    }

    private static func progressRange(in data: Data) throws -> Range<Data.Index>? {
        let start = data.range(of: startBytes)
        let end = data.range(of: endBytes)
        if start == nil && end == nil {
            guard data.range(of: markerPrefixBytes) == nil else {
                throw WorkspaceProgressMemoryError.malformedProgress
            }
            return nil
        }
        guard let start, let end, start.upperBound <= end.lowerBound,
              data.range(of: startBytes, in: start.upperBound..<data.endIndex) == nil,
              data.range(of: endBytes, in: end.upperBound..<data.endIndex) == nil
        else { throw WorkspaceProgressMemoryError.malformedProgress }

        var count = 0
        var cursor = data.startIndex
        while let marker = data.range(of: markerPrefixBytes, in: cursor..<data.endIndex) {
            count += 1
            guard count <= 2 else { throw WorkspaceProgressMemoryError.malformedProgress }
            cursor = marker.upperBound
        }
        guard count == 2 else { throw WorkspaceProgressMemoryError.malformedProgress }
        return start.upperBound..<end.lowerBound
    }

    private static func render(_ progress: WorkspaceProgressSnapshot) -> String {
        let formatter = ISO8601DateFormatter()
        let updated = singleLine(formatter.string(from: progress.timestamp), maximumBytes: 64)
        // Budget order is deliberate: drop optional learned notes first, then
        // command detail. Task, Next step, and all 24 plan statuses stay intact.
        var budgets = [500, 1_000, 700, 600, 160, 160]
        let minimumBudgets = [0, 96, 32, 96, 32, 32]
        func contents(_ limits: [Int]) -> String {
            var metadata = "Updated: \(updated); Model: "
                + singleLine(progress.model, maximumBytes: limits[4])
            if let lastRun = progress.lastRun {
                metadata += "; Last run: " + singleLine(lastRun, maximumBytes: limits[5])
            }
            return [
                metadata,
                "Task: " + singleLine(progress.task, maximumBytes: 600),
                section("Plan", values: progress.plan, maximumLines: 24, maximumBytes: 1_700, maximumLineBytes: 64),
                section("Files changed", values: progress.changedFiles, maximumLines: 20, maximumBytes: limits[2]),
                section("Build/test commands and last result", values: Array(progress.commands.suffix(8)), maximumLines: 8, maximumBytes: limits[1]),
                section("Unresolved errors", values: Array(progress.errors.suffix(6)), maximumLines: 6, maximumBytes: limits[3]),
                "Next step: " + singleLine(progress.nextStep, maximumBytes: 600),
                section("Notes", values: progress.notes, maximumLines: 5, maximumBytes: limits[0], maximumLineBytes: 96),
            ].joined(separator: "\n\n")
        }
        var rendered = contents(budgets)
        for index in budgets.indices {
            let actualBytes = startBytes.count + rendered.utf8.count + 2 + endBytes.count
            let excess = actualBytes - maximumProgressBytes
            if excess <= 0 { break }
            budgets[index] = max(minimumBudgets[index], budgets[index] - excess)
            rendered = contents(budgets)
        }
        return rendered
    }

    private static func section(
        _ title: String,
        values: [String],
        maximumLines: Int,
        maximumBytes: Int,
        maximumLineBytes: Int = 300
    ) -> String {
        var lines = values.prefix(maximumLines).map {
            "- " + singleLine($0, maximumBytes: maximumLineBytes)
        }
        if lines.isEmpty { lines = ["- None recorded."] }
        if values.count > maximumLines { lines.append("- …") }
        return title + ":\n" + boundedText(lines.joined(separator: "\n"), maximumBytes: maximumBytes)
    }

    private static func mergedNotes(previous: [String], additions: [String]) -> [String] {
        var notes: [String] = []
        for raw in Array(previous.prefix(5)) + Array(additions.prefix(5)) {
            let note = singleLine(raw, maximumBytes: 96)
            guard !note.isEmpty, !notes.contains(note) else { continue }
            notes.append(note)
        }
        return Array(notes.suffix(5))
    }

    private static func singleLine(_ value: String, maximumBytes: Int) -> String {
        // Bound before splitting/replacing so a giant observation never creates
        // a giant intermediate allocation during the fast Stop checkpoint.
        let prefix = boundedText(value, maximumBytes: maximumBytes)
        let escaped = prefix.replacingOccurrences(of: "<!-- llmini:progress:", with: "&lt;!-- llmini:progress:")
        let clean = escaped.components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }.joined(separator: " ")
            .replacingOccurrences(of: "\0", with: " ")
        return boundedText(clean, maximumBytes: maximumBytes)
    }

    private static func boundedText(_ value: String, maximumBytes: Int) -> String {
        guard maximumBytes > 0 else { return "" }
        var text = ""
        var count = 0
        for scalar in value.unicodeScalars {
            let width = scalar.utf8.count
            if count + width > maximumBytes {
                // Keep a valid UTF-8 boundary without allocating the full input.
                let truncation = maximumBytes >= "…".utf8.count ? "…" : ""
                while text.utf8.count + truncation.utf8.count > maximumBytes {
                    text.unicodeScalars.removeLast()
                }
                return text + truncation
            }
            text.unicodeScalars.append(scalar)
            count += width
        }
        return text
    }
}
