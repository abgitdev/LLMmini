import Foundation
import Darwin

/// A bounded scan can establish presence or absence only if it completed.
/// Incomplete is deliberately distinct from an ordinary non-project workspace.
enum ProjectDetectionOutcome: String, Codable, Sendable {
    case detected
    case notDetected
    case incomplete
}

/// Whether the selected workspace holds a project run_project_command can build:
/// a Swift package or an Xcode project or workspace.
enum VerifiableProjectDetector {
    static let maximumEntries = 4_096
    static let maximumDepth = 64
    static let remainingClassificationWork = "The workspace scan could not confirm whether all changed project inputs were checked. Inspect the selected project's manifest and obtain a successful build or test for the current files before finishing."

    static func detect(policy: WorkspacePathPolicy) -> Bool {
        assessment(policy: policy) == .detected
    }

    static func assessment(policy: WorkspacePathPolicy) -> ProjectDetectionOutcome {
        guard let snapshot = try? policy.enumerateRecursively(
            maximumEntries: maximumEntries, maximumDepth: maximumDepth
        ) else { return .incomplete }
        let detected = snapshot.entries.contains { entry in
            guard entry.kind == .file else { return false }
            let path = entry.relativePath
            return (path as NSString).lastPathComponent == "Package.swift"
                || path.hasSuffix(".xcodeproj/project.pbxproj")
                || path.hasSuffix(".xcworkspace/contents.xcworkspacedata")
        }
        if detected { return .detected }
        return snapshot.isTruncated || snapshot.containsUnsupportedEntries ? .incomplete : .notDetected
    }
}

enum CodeChangeVerificationPolicy {
    static let remainingWork = "You changed this project's code. Build it or run its tests with run_project_command and get a successful result for the current files before finishing; code that was never compiled is not a finished change."

    /// Files whose change can break a build.
    static let buildInputExtensions: Set<String> = [
        "swift", "m", "mm", "h", "hpp", "c", "cc", "cpp", "metal",
        "pbxproj", "xcconfig", "plist", "storyboard", "xib", "entitlements",
        "xcstrings", "strings", "stringsdict", "xcworkspacedata", "xcscheme",
        "xcassets", "xcprivacy", "bundle", "intentdefinition", "mlmodel", "mlpackage",
        "xcdatamodel", "xcdatamodeld", "xcmappingmodel",
        "png", "jpg", "jpeg", "gif", "heic", "svg", "pdf", "icns", "ico",
        "json", "xml", "html", "css", "js", "ttf", "otf", "wav", "mp3", "mp4", "mov",
    ]

    static func isBuildInput(_ relativePath: String) -> Bool {
        let components = relativePath.split(separator: "/")
        if components.contains(where: {
            let suffix = (String($0) as NSString).pathExtension.lowercased()
            return $0 == "Resources" || $0 == "resources"
                || ["xcassets", "xcdatamodeld", "xcdatamodel", "xcmappingmodel", "mlpackage", "bundle"].contains(suffix)
        }) { return true }
        return buildInputExtensions.contains((relativePath as NSString).pathExtension.lowercased())
    }

    /// A run that changed build inputs of a buildable project ends with a
    /// successful build or test of the current workspace revision. Typed
    /// build/test requirements already ask for this in their own words, and runs
    /// frozen without run_project_command are never held to it.
    static func requiresVerification(
        _ state: AgentRuntime.AgentState,
        required: Set<AgentRuntime.CompletionRequirement>,
        verified: Set<AgentRuntime.CompletionRequirement>
    ) -> Bool {
        guard state.verifiableProjectWorkspaceStorage == true,
              required.isDisjoint(with: [.build, .test]),
              state.toolCapabilityManifestStorage?.registeredDefinitions
                .contains(where: { $0.name == WorkspaceCommandToolbox.toolName }) == true,
              state.mutationReceipts.contains(where: { $0.changedContents && isBuildInput($0.relativePath) })
        else { return false }
        return verified.isDisjoint(with: [.build, .test])
    }
}

/// Parse-only checks of file tools. They never grant terminal authority, and
/// unavailable tools say nothing.
///
/// `saveHints` reports parse errors of a saved Swift, JSON or Python file after
/// the save (an opt-in hint; the file stays). `swiftEditLint` is the Agent's
/// check (spec 7.4): a Swift edit that would add a syntax error the file does
/// not have is refused before anything is written, and the result shows the
/// error, what the edit would have produced and the original (SWE-agent).
struct SwiftSyntaxCheckService: Sendable {
    enum Language: Equatable, Sendable { case swift, python }
    enum Mode: Equatable, Sendable { case saveHints, swiftEditLint }
    struct Request: Sendable {
        let policy: WorkspacePathPolicy
        let relativePath: String
        /// The saved file the source was read from; nil for proposed content
        /// that is not on disk yet.
        let expectedIdentity: RegularFileIdentity?
        let executableURL: URL
        let language: Language
        let source: Data
        var timeoutSeconds: TimeInterval = 10
        /// A parse that did not run to its end throws instead of answering
        /// "", which would read as a clean parse.
        var reportsIncompleteParse = false
        /// Swift 6 packages accept `/regex/` literals, which the default mode
        /// reads as operators.
        var bareSlashRegex = false
        let maximumOutputBytes = 16 * 1_024

        var arguments: [String] {
            switch language {
            case .swift:
                // Direct frontend mode has no driver child to outlive the
                // bounded hint when its parser is cancelled or times out.
                return ["-frontend", "-parse"] + (bareSlashRegex ? ["-enable-bare-slash-regex"] : []) + ["-"]
            case .python:
                return ["-I", "-B", "-c", """
                import ast, sys
                try:
                    ast.parse(sys.stdin.buffer.read(), filename=sys.argv[1])
                except SyntaxError as error:
                    print(f"{sys.argv[1]}:{error.lineno or 1}:{error.offset or 1}: error: {error.msg}")
                """, relativePath]
            }
        }

        // Parse-only tools do not need a workspace current directory.
        var workingDirectory: URL { FileManager.default.temporaryDirectory }
    }

    struct Executables: Sendable {
        let swiftCompiler: URL?
        let pythonInterpreter: URL?
    }

    typealias Runner = @Sendable (Request) async throws -> String
    typealias ExecutableResolver = @Sendable () async -> Executables
    let run: Runner
    let mode: Mode
    private let tools: ExecutableCache
    private static let defaultTools = ExecutableCache(resolve: { await SyntaxParseProcess.resolveExecutables() })

    /// The Agent's Swift edit check with the toolchain `xcode-select` names,
    /// the one the terminal's `swift` runs.
    static let swiftEditLint = SwiftSyntaxCheckService(mode: .swiftEditLint)

    private actor ExecutableCache {
        let resolve: ExecutableResolver
        private var resolution: Task<Executables, Never>?

        init(resolve: @escaping ExecutableResolver) { self.resolve = resolve }

        func value() async -> Executables {
            if let resolution { return await resolution.value }
            // The detached lookup never inherits the first caller's MainActor
            // or cancellation; a cancelled hint cannot poison later lookups.
            let resolve = self.resolve
            let task = Task.detached(priority: .utility) { await resolve() }
            resolution = task
            return await task.value
        }
    }

    init(
        run: @escaping Runner = { request in try await SyntaxParseProcess.run(request) },
        resolveExecutables: ExecutableResolver? = nil,
        mode: Mode = .saveHints
    ) {
        self.run = run
        self.mode = mode
        self.tools = resolveExecutables.map { ExecutableCache(resolve: $0) } ?? Self.defaultTools
    }

    init(
        run: @escaping Runner = { request in try await SyntaxParseProcess.run(request) },
        swiftCompiler: URL?, pythonInterpreter: URL?,
        mode: Mode = .saveHints
    ) {
        self.init(run: run, resolveExecutables: { .init(swiftCompiler: swiftCompiler, pythonInterpreter: pythonInterpreter) },
                  mode: mode)
    }

    func executable(for language: Language) async -> URL? {
        let resolved = await tools.value()
        return language == .swift ? resolved.swiftCompiler : resolved.pythonInterpreter
    }

    func observation(path: String, policy: WorkspacePathPolicy) async -> String {
        let started = ContinuousClock.now
        let extensionName = (path as NSString).pathExtension.lowercased()
        guard mode == .saveHints, !Task.isCancelled, ["swift", "json", "py"].contains(extensionName),
              let relativePath = try? policy.relativeLabel(path),
              let snapshot = try? policy.readFile(at: relativePath, maximumBytes: AgentToolbox.maxWriteBytes),
              !snapshot.isTruncated else { return "" }
        let output: String
        if extensionName == "json" {
            output = Self.jsonErrors(snapshot.data, relativePath: relativePath)
        } else {
            let language: Language = extensionName == "swift" ? .swift : .python
            guard let executable = await executable(for: language), !Task.isCancelled else { return "" }
            let elapsed = started.duration(to: .now).components
            let remaining = 10 - Double(elapsed.seconds) - Double(elapsed.attoseconds) / 1e18
            guard remaining > 0 else { return "" }
            var request = Request(policy: policy, relativePath: relativePath, expectedIdentity: snapshot.identity,
                executableURL: executable, language: language, source: snapshot.data)
            request.timeoutSeconds = remaining
            do { output = try await run(request) }
            catch { return "" }
        }
        guard !Task.isCancelled,
              let current = try? policy.fileIdentity(at: relativePath),
              current.matchesContents(of: snapshot.identity) else { return "" }
        let errors = ModelBuildDiagnostics.diagnostics(
            in: AgentToolbox.boundedUTF8(output, maximumBytes: 16 * 1_024), policy: policy
        ).filter { $0.path == relativePath }
        guard !errors.isEmpty else { return "" }
        return Self.savedHint(errors: errors, source: snapshot.data, unicodeColumns: extensionName == "py")
    }

    /// The note after a saved file's receipt: its first errors with their lines.
    static func savedHint(errors: [ModelBuildDiagnostics.Diagnostic], source: Data, unicodeColumns: Bool = false) -> String {
        let lines = sourceLines(source)
        let detail = errors.prefix(5).map { error in
            let message = AgentToolbox.boundedUTF8(error.message, maximumBytes: 300)
            let header = "\(error.path):\(error.line):\(error.column): \(message)"
            let excerpt = Self.sourceExcerpt(lines, diagnostic: error, unicodeColumns: unicodeColumns)
            return excerpt.isEmpty ? header : header + "\n" + excerpt
        }.joined(separator: "\n")
        return "\nSyntax check failed (the file was saved): " + detail
    }

    private static func sourceLines(_ source: Data) -> [String] {
        String(decoding: source, as: UTF8.self)
            .replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
            .components(separatedBy: "\n")
    }

    /// What the Swift edit check decided about content that is about to be
    /// written. No verdict means: write it and say nothing.
    enum EditVerdict: Equatable, Sendable {
        /// The edit adds a syntax error the file does not have: nothing is
        /// written, and this is the tool's result.
        case refused(String)
        /// A new file with a syntax error is written; this note follows the receipt.
        case savedWithErrors(String)
    }

    static let refusalReason = "the edit adds a Swift syntax error; the file is unchanged"

    /// Spec 7.4. `original` is the file as it is (nil for a new file),
    /// `proposed` what the edit writes. Only errors the original does not
    /// have count; nothing is said when the parser is missing, slow or stopped.
    func editVerdict(path: String, original: Data?, proposed: Data, policy: WorkspacePathPolicy,
                     configuration: AgentHarnessConfiguration.Tools.SyntaxLint) async -> EditVerdict? {
        guard mode == .swiftEditLint, configuration.enabled, !Task.isCancelled, original != proposed,
              (path as NSString).pathExtension.lowercased() == "swift",
              let relativePath = try? policy.relativeLabel(path) else { return nil }
        let deadline = ContinuousClock.now.advanced(by: .milliseconds(Int(max(0, configuration.timeoutSeconds) * 1_000)))
        guard let after = await parseErrors(proposed, relativePath: relativePath, policy: policy, deadline: deadline),
              !after.isEmpty else { return nil }
        // An empty or blank file (emptied to be written again, made by
        // `touch`) holds nothing to keep: it is written like a new file.
        let kept = original.flatMap {
            String(decoding: $0, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : $0
        }
        guard let original = kept else {
            return configuration.rollsBackNewFiles
                ? .refused(Self.refusalText(path: relativePath, errors: after, original: nil, proposed: proposed,
                                            configuration: configuration))
                : .savedWithErrors(Self.savedHint(errors: after, source: proposed))
        }
        guard let before = await parseErrors(original, relativePath: relativePath, policy: policy, deadline: deadline)
        else { return nil }
        // A file that does not parse now: the parser cannot tell which errors
        // an edit adds (an open brace makes a correct extension an error), so
        // the edit is written and the errors the result has are named.
        guard before.isEmpty else { return .savedWithErrors(Self.savedHint(errors: after, source: proposed)) }
        // Swift 6 mode reads `/regex/` literals; only what both modes call an
        // error is refused, and an unfinished second parse refuses nothing.
        guard let regexMode = await parseErrors(proposed, relativePath: relativePath, policy: policy, deadline: deadline,
                                                bareSlashRegex: true) else { return nil }
        var both = Dictionary(regexMode.map { ($0.message, 1) }, uniquingKeysWith: +)
        let added = after.filter { error in
            guard let count = both[error.message], count > 0 else { return false }
            both[error.message] = count - 1
            return true
        }
        guard !added.isEmpty else { return nil }
        return .refused(Self.refusalText(path: relativePath, errors: added, original: original, proposed: proposed,
                                         configuration: configuration))
    }

    /// The errors of a parse that ran to its end in time; nil otherwise.
    private func parseErrors(_ source: Data, relativePath: String, policy: WorkspacePathPolicy,
                             deadline: ContinuousClock.Instant,
                             bareSlashRegex: Bool = false) async -> [ModelBuildDiagnostics.Diagnostic]? {
        guard let executable = await executable(for: .swift), !Task.isCancelled else { return nil }
        let remaining = ContinuousClock.now.duration(to: deadline).components
        let seconds = Double(remaining.seconds) + Double(remaining.attoseconds) / 1e18
        guard seconds > 0 else { return nil }
        var request = Request(policy: policy, relativePath: relativePath, expectedIdentity: nil,
                              executableURL: executable, language: .swift, source: source)
        request.timeoutSeconds = seconds
        request.reportsIncompleteParse = true
        request.bareSlashRegex = bareSlashRegex
        guard let output = try? await run(request), !Task.isCancelled else { return nil }
        return ModelBuildDiagnostics.diagnostics(in: AgentToolbox.boundedUTF8(output, maximumBytes: 16 * 1_024), policy: policy)
            .filter { $0.path == relativePath }
    }

    /// SWE-agent's answer to an edit that broke the syntax: the new errors,
    /// the lines around the first as the edit would have left them, and the
    /// part of the file the edit changes as it is now.
    static func refusalText(path: String, errors: [ModelBuildDiagnostics.Diagnostic], original: Data?, proposed: Data,
                            configuration: AgentHarnessConfiguration.Tools.SyntaxLint) -> String {
        let shown = Array(errors.prefix(max(1, configuration.maximumShownErrors)))
        let context = max(0, configuration.contextLines)
        var text = "Error: the edit was not applied: it adds a Swift syntax error to \(path)"
            + (original == nil ? "" : ", which the file does not have now") + ". The file is unchanged.\n"
        text += shown.map { "\($0.path):\($0.line):\($0.column): error: " + AgentToolbox.boundedUTF8($0.message, maximumBytes: 300) }
            .joined(separator: "\n")
        if errors.count > shown.count { text += "\n…and \(errors.count - shown.count) more." }
        let after = sourceLines(proposed)
        if let first = shown.first, (1...after.count).contains(first.line) {
            let lower = max(1, first.line - context), upper = min(after.count, first.line + context)
            text += "\nWith the edit, lines \(lower)–\(upper) would be:\n"
                + sourceExcerpt(after, diagnostic: first, unicodeColumns: false, radius: context)
        }
        if let original {
            let before = sourceLines(original)
            var prefix = 0
            while prefix < min(before.count, after.count), before[prefix] == after[prefix] { prefix += 1 }
            var suffix = 0
            while suffix < min(before.count, after.count) - prefix,
                  before[before.count - 1 - suffix] == after[after.count - 1 - suffix] { suffix += 1 }
            let lower = max(1, prefix + 1 - context), upper = min(before.count, max(prefix + 1, before.count - suffix) + context)
            if lower <= upper {
                text += "\nNow, lines \(lower)–\(upper) are:\n" + numberedLines(before, lower: lower, upper: min(upper, lower + 29))
            }
        }
        return text + "\nFix the edit and send it again."
    }

    private static func numberedLines(_ lines: [String], lower: Int, upper: Int) -> String {
        let digits = String(upper).count
        return (lower...upper).map { number in
            String(repeating: " ", count: digits - String(number).count) + "\(number) | "
                + AgentToolbox.boundedUTF8(lines[number - 1], maximumBytes: 300)
        }.joined(separator: "\n")
    }

    /// Excerpts come only from the identity-checked parse snapshot. Swift
    /// reports UTF-8 columns; Python reports Unicode scalar offsets.
    private static func sourceExcerpt(_ lines: [String], diagnostic: ModelBuildDiagnostics.Diagnostic,
                                      unicodeColumns: Bool, radius: Int = 1) -> String {
        guard (1...lines.count).contains(diagnostic.line) else { return "" }
        let lower = max(1, diagnostic.line - radius), upper = min(lines.count, diagnostic.line + radius)
        let digits = String(upper).count
        var result: [String] = []
        for number in lower...upper {
            let label = String(repeating: " ", count: digits - String(number).count) + "\(number) | "
            let source = lines[number - 1].hasSuffix("\r") ? String(lines[number - 1].dropLast()) : lines[number - 1]
            let window = sourceWindow(source, column: number == diagnostic.line ? diagnostic.column : 1,
                unicodeColumns: unicodeColumns, maximumBytes: 300 - label.utf8.count - 1)
            result.append(label + window.text)
            if number == diagnostic.line {
                result.append(String(repeating: " ", count: digits) + " | "
                    + String(repeating: " ", count: window.caret) + "^")
            }
        }
        return result.joined(separator: "\n")
    }

    private static func sourceWindow(_ source: String, column: Int, unicodeColumns: Bool,
                                     maximumBytes: Int) -> (text: String, caret: Int) {
        var units: [String] = [], sourceOffset = 0, target: Int?, displayColumn = 0
        for scalar in source.unicodeScalars {
            let width = unicodeColumns ? 1 : scalar.utf8.count
            if target == nil, sourceOffset + width > column - 1 { target = units.count }
            let text = scalar == "\t" ? String(repeating: " ", count: 4 - displayColumn % 4)
                : scalar.value < 32 ? " " : String(scalar)
            units.append(text); displayColumn += text.count; sourceOffset += width
        }
        let position = target ?? units.count
        let bytes = units.reduce(0) { $0 + $1.utf8.count }
        if bytes <= maximumBytes { return (units.joined(), units[..<position].joined().count) }
        var start = 0
        if bytes > maximumBytes {
            start = position
            var precedingBytes = 0
            while start > 0, precedingBytes + units[start - 1].utf8.count <= 100 {
                start -= 1; precedingBytes += units[start].utf8.count
            }
        }
        let leading = start > 0 ? "…" : ""
        var text = leading, end = start
        // Reserve the ellipsis before appending, so every source line remains
        // within its UTF-8 limit without cutting a scalar or hiding the error.
        while end < units.count,
              text.utf8.count + units[end].utf8.count + (end + 1 < units.count ? 3 : 0) <= maximumBytes {
            text += units[end]; end += 1
        }
        if end < units.count { text += "…" }
        let before = leading + units[start..<min(position, end)].joined()
        return (text, before.count)
    }

    private static func jsonErrors(_ data: Data, relativePath: String) -> String {
        do {
            _ = try JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed])
            return ""
        } catch {
            let error = error as NSError
            let message = error.userInfo[NSDebugDescriptionErrorKey] as? String ?? error.localizedDescription
            let expression = try! NSRegularExpression(pattern: #"line ([0-9]+), column ([0-9]+)"#)
            let match = expression.firstMatch(in: message, range: NSRange(message.startIndex..., in: message))
            let line = match.map { (message as NSString).substring(with: $0.range(at: 1)) } ?? "1"
            let column = match.map { (message as NSString).substring(with: $0.range(at: 2)) } ?? "1"
            return "\(relativePath):\(line):\(column): error: \(message)"
        }
    }
}

/// Only fixed parse arguments are executed. In particular, Apple's /usr/bin
/// developer-tool launcher is never tried when the real tool is absent, so a
/// missing Python installation cannot open the Command Line Tools installer.
private enum SyntaxParseProcess {
    private final class Completion: @unchecked Sendable {
        private let lock = NSLock()
        private var finished = false
        private var waiter: CheckedContinuation<Void, Never>?

        func finish() {
            let continuation = lock.withLock {
                finished = true
                let value = waiter; waiter = nil
                return value
            }
            continuation?.resume()
        }

        func wait() async {
            await withCheckedContinuation { continuation in
                let ready = lock.withLock {
                    if finished { return true }
                    waiter = continuation
                    return false
                }
                if ready { continuation.resume() }
            }
        }
    }

    private final class Capture: @unchecked Sendable {
        private let lock = NSLock()
        private var data = Data()
        let completion = Completion()

        func start(_ handle: FileHandle, limit: Int) {
            handle.readabilityHandler = { [self] handle in
                let chunk = handle.availableData
                if chunk.isEmpty {
                    handle.readabilityHandler = nil
                    completion.finish()
                } else {
                    lock.withLock { data.append(chunk.prefix(max(0, limit - data.count))) }
                }
            }
        }

        func text() -> String { lock.withLock { String(decoding: data, as: UTF8.self) } }
    }

    private final class Lifecycle: @unchecked Sendable {
        let process: Process
        let completion = Completion()
        private let lock = NSLock()
        private var launched = false
        private var stopped = false
        private var stopTask: Task<Void, Never>?

        init(_ process: Process) { self.process = process }

        func launch() throws {
            guard lock.withLock({ !stopped }) else { throw CancellationError() }
            try process.run()
            let interrupted = lock.withLock {
                launched = true
                return stopped
            }
            if interrupted { stop() }
        }

        func stop() {
            lock.withLock {
                stopped = true
                guard launched, stopTask == nil else { return }
                let child = process
                stopTask = Task.detached(priority: .utility) {
                    guard child.isRunning else { return }
                    child.terminate()
                    try? await Task.sleep(for: .milliseconds(100))
                    if child.isRunning { kill(child.processIdentifier, SIGKILL) }
                }
            }
        }

        func joinedStop() async {
            let task = lock.withLock { stopTask }
            if let task { await task.value }
        }

        var wasStopped: Bool { lock.withLock { stopped } }
    }

    static func resolveExecutables() async -> SwiftSyntaxCheckService.Executables {
        let developerDirectory = await DeveloperTools.selectedDirectory()
        let swiftCandidates = developerDirectory.map {
            [$0.appendingPathComponent("Toolchains/XcodeDefault.xctoolchain/usr/bin/swiftc"),
             $0.appendingPathComponent("usr/bin/swiftc")]
        } ?? []
        var pythonCandidates = [
            URL(fileURLWithPath: "/opt/homebrew/bin/python3"),
            URL(fileURLWithPath: "/usr/local/bin/python3"),
            URL(fileURLWithPath: "/Library/Frameworks/Python.framework/Versions/Current/bin/python3"),
            URL(fileURLWithPath: "/Library/Developer/CommandLineTools/usr/bin/python3"),
        ]
        if let developerDirectory { pythonCandidates.insert(developerDirectory.appendingPathComponent("usr/bin/python3"), at: 0) }
        return .init(swiftCompiler: realExecutable(swiftCandidates), pythonInterpreter: realExecutable(pythonCandidates))
    }

    private static func realExecutable(_ candidates: [URL]) -> URL? {
        candidates.lazy.map { $0.resolvingSymlinksInPath() }.first { candidate in
            candidate.path != "/usr/bin/python3" && candidate.path != "/usr/bin/swiftc"
                && FileManager.default.isExecutableFile(atPath: candidate.path)
                && (try? candidate.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
        }
    }

    static func run(_ request: SwiftSyntaxCheckService.Request) async throws -> String {
        guard !Task.isCancelled else { return "" }
        if let expected = request.expectedIdentity {
            guard let identity = try? request.policy.fileIdentity(at: request.relativePath),
                  identity.matchesContents(of: expected) else { return "" }
        }
        let result = try await execute(executable: request.executableURL, arguments: request.arguments,
            source: request.source, timeout: min(10, max(0, request.timeoutSeconds)),
            maximumOutputBytes: request.maximumOutputBytes)
        if result == nil, request.reportsIncompleteParse { throw IncompleteParse() }
        return result?.text.replacingOccurrences(of: "<stdin>:", with: request.relativePath + ":") ?? ""
    }

    struct IncompleteParse: Error {}

    fileprivate struct Result: Sendable { let status: Int32; let text: String }

    fileprivate static func execute(executable: URL, arguments: [String], source: Data?,
                                timeout: TimeInterval, maximumOutputBytes: Int) async throws -> Result? {
        guard timeout > 0, !Task.isCancelled else { return nil }
        let timeoutDeadline = ContinuousClock.now.advanced(by: .seconds(max(0, timeout - 0.2)))
        let process = Process(), output = Pipe(), capture = Capture()
        process.executableURL = executable
        process.arguments = arguments
        process.currentDirectoryURL = FileManager.default.temporaryDirectory
        process.environment = ["PATH": "/usr/bin:/bin", "TMPDIR": FileManager.default.temporaryDirectory.path,
            "HOME": FileManager.default.temporaryDirectory.path, "LC_ALL": "C"]
        process.standardOutput = output; process.standardError = output
        let input = source.map { _ in Pipe() }
        process.standardInput = input.map { $0 as Any } ?? FileHandle.nullDevice
        let lifecycle = Lifecycle(process)
        process.terminationHandler = { _ in lifecycle.completion.finish() }
        defer {
            process.terminationHandler = nil
            output.fileHandleForReading.readabilityHandler = nil
            for pipe in [input, output].compactMap({ $0 }) {
                try? pipe.fileHandleForWriting.close()
                try? pipe.fileHandleForReading.close()
            }
        }
        return try await withTaskCancellationHandler {
            // Process creation and executable discovery never run on MainActor.
            try await Task.detached(priority: .utility) { try lifecycle.launch() }.value
            try? output.fileHandleForWriting.close()
            try? input?.fileHandleForReading.close()
            capture.start(output.fileHandleForReading, limit: maximumOutputBytes)
            let writer = Task.detached(priority: .utility) {
                guard let source, let input else { return }
                _ = fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
                try? input.fileHandleForWriting.write(contentsOf: source)
                try? input.fileHandleForWriting.close()
            }
            let deadline = Task.detached(priority: .utility) {
                do { try await Task.sleep(until: timeoutDeadline, clock: .continuous) }
                catch { return }
                lifecycle.stop()
            }
            await lifecycle.completion.wait()
            deadline.cancel()
            await deadline.value
            await lifecycle.joinedStop()
            await writer.value
            await capture.completion.wait()
            guard !lifecycle.wasStopped, !Task.isCancelled else { return nil }
            return Result(status: process.terminationStatus, text: capture.text())
        } onCancel: { lifecycle.stop() }
    }
}

enum DeveloperTools {
    private static let selector = URL(fileURLWithPath: "/usr/bin/xcode-select")

    static func selectedDirectory() async -> URL? {
        guard let result = try? await SyntaxParseProcess.execute(executable: selector,
            arguments: ["-p"], source: nil, timeout: 1, maximumOutputBytes: 4_096),
              result.status == 0, result.text.utf8.count < 4_096 else { return nil }
        let path = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard path.hasPrefix("/") else { return nil }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    static func hasSwiftAndGit(in directory: URL,
                              isExecutable: (String) -> Bool = { path in
        let file = URL(fileURLWithPath: path).resolvingSymlinksInPath()
        return (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true
            && FileManager.default.isExecutableFile(atPath: file.path)
    }) -> Bool {
        func hasTool(_ tool: String) -> Bool {
            ["usr/bin/", "Toolchains/XcodeDefault.xctoolchain/usr/bin/"].contains { prefix in
                isExecutable(directory.appendingPathComponent(prefix + tool).path)
            }
        }
        return hasTool("swift") && hasTool("git")
    }

    @MainActor
    static func requestInstallation() async -> Bool {
        guard !AppLaunchPolicy.suppressesPermissionRequests() else { return false }
        let result = try? await SyntaxParseProcess.execute(executable: selector,
            arguments: ["--install"], source: nil, timeout: 5, maximumOutputBytes: 4_096)
        return result?.status == 0
    }
}
