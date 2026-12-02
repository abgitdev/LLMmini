// A failed command that names a missing path usually means the model guessed
// where something is. In one A1 run build.sh copied
// build/release/hello while SwiftPM had written .build/release/hello,
// list_files hid build folders, and six calls went into looking for a folder the
// model could not see.
import Foundation

/// A bounded model view; the command receipt and transcript keep their raw bytes.
enum ModelBuildDiagnostics {
    struct Diagnostic: Hashable, Sendable {
        let path: String
        let line: Int
        let column: Int
        let message: String
    }

    struct Report: Sendable {
        let text: String
        let errors: [Diagnostic]
        var firstError: Diagnostic? { errors.first }
    }

    static let maximumInputBytes = 256 * 1_024
    static let maximumSourceBytes = 64 * 1_024
    static let maximumErrors = 128

    static func clean(_ transcript: String) -> String {
        var text = ProjectCommandFeedback.boundedRawLog(transcript, maximumBytes: maximumInputBytes)
        for pattern in [#"\x1B\][^\x07\x1B]*(?:\x07|\x1B\\)"#, #"\x1B\[[0-?]*[ -/]*[@-~]"#, #"\x1B[@-_]"#] {
            text = text.replacingOccurrences(of: pattern, with: "", options: .regularExpression)
        }
        text = text.replacingOccurrences(of: "\r\n", with: "\n")
        let hasError = text.contains("error:")
        var lines: [String] = []
        var omittedInvocation = false
        for rawLine in text.components(separatedBy: "\n") {
            // CR updates overwrite the current progress row instead of adding rows.
            let frames = rawLine.components(separatedBy: "\r")
            let errorFrames = frames.filter { $0.contains("error:") }
            let line = errorFrames.isEmpty ? (frames.last ?? "") : errorFrames.joined(separator: "\n")
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if !trimmed.contains("error:") {
                if isSwiftPMCacheNoise(trimmed) { continue }
                if trimmed.range(of: #"^\[\s*\d+\s*/\s*\d+\s*\]"#, options: .regularExpression) != nil { continue }
                if hasError, trimmed.range(of: #"^\[?(?:Planning|Compiling|Emitting|Building for)\b"#, options: .regularExpression) != nil { continue }
            }
            let isInvocation = trimmed.hasPrefix("builtin-Swift")
                || trimmed == "Failed frontend command:"
                || (trimmed.count > 200 && trimmed.range(of: #"(?:^|/)(?:swiftc|swift-frontend|clang)\s"#, options: .regularExpression) != nil)
            if isInvocation {
                if !omittedInvocation { lines.append("[Compiler invocation omitted]"); omittedInvocation = true }
                continue
            }
            if let command = line.range(of: " Command line:") {
                lines.append(String(line[..<command.lowerBound]) + " [compiler invocation omitted]")
            } else if !trimmed.isEmpty || lines.last?.isEmpty == false {
                lines.append(line)
            }
        }
        return ProjectCommandDiagnosticHints.compactingManifestInvocation(lines.joined(separator: "\n"))
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// SwiftPM's lines about a user-level cache it cannot use: four of
    /// them on every build in the app, and none says anything about the
    /// error. Only these two families; the saved full log keeps them.
    static func isSwiftPMCacheNoise(_ line: String) -> Bool {
        guard line.hasPrefix("warning: ") else { return false }
        return (line.contains("org.swift.swiftpm") && line.hasSuffix("is not accessible or not writable, disabling user-level cache features."))
            || (line.contains("failed storing manifest for") && line.contains("readonly database"))
    }

    static func diagnostics(
        in transcript: String, policy: WorkspacePathPolicy, workingDirectory: String? = nil
    ) -> [Diagnostic] {
        let patterns = [
            #"^(.+?):([0-9]+):([0-9]+):\s*error:\s*(.+)$"#,
            #"^error:\s+(.+?):([0-9]+):([0-9]+)\s+(.+)$"#,
        ]
        let expressions = patterns.compactMap { try? NSRegularExpression(pattern: $0) }
        let directory = diagnosticDirectory(workingDirectory, policy: policy)
        var errors: [Diagnostic] = []
        for line in clean(transcript).components(separatedBy: "\n") {
            guard errors.count < maximumErrors else { break }
            let text = line.trimmingCharacters(in: .whitespaces)
            let range = NSRange(text.startIndex..<text.endIndex, in: text)
            for expression in expressions {
                guard let match = expression.firstMatch(in: text, range: range) else { continue }
                let values = (1...4).compactMap { Range(match.range(at: $0), in: text).map { String(text[$0]) } }
                guard values.count == 4, let lineNumber = Int(values[1]), let column = Int(values[2]),
                      (1...1_000_000).contains(lineNumber), (1...1_000_000).contains(column) else { continue }
                let path: String
                if values[0].hasPrefix("/") {
                    path = (try? policy.relativeLabel(values[0])) ?? values[0]
                } else {
                    guard let directory else { continue }
                    var relative = values[0]
                    while relative.hasPrefix("./") { relative.removeFirst(2) }
                    path = directory.isEmpty ? relative : directory + "/" + relative
                }
                let error = Diagnostic(
                    path: path,
                    line: lineNumber, column: column, message: String(values[3].prefix(1_024))
                )
                if !errors.contains(error) { errors.append(error) }
                break
            }
        }
        return errors
    }

    /// A failed build as the model reads it (spec 6.6): the first distinct errors
    /// in the compiler's order (the first is most often the cause), each with its
    /// source line and a `^` under the column, then how many there are in all.
    /// The hints, the scope lines and the guidance the log carried follow;
    /// `annotations` go under their error's code line (the SDK facts of
    /// `CompilerAPIFacts`).
    static func report(
        in transcript: String, policy: WorkspacePathPolicy, failed: Bool, workingDirectory: String? = nil,
        filters: AgentHarnessConfiguration.OutputFilters = AgentHarnessConfiguration.default.outputFilters,
        annotations: [Diagnostic: String] = [:]
    ) -> Report {
        let cleaned = clean(transcript)
        let suffixMarkers = ["\nHint:", "\nNote:", "\nA Package.swift", "\nContract violation after launch:",
                             "\nTest result is unverified:", "\nBuilt executables", "\nThis build linked no executable"]
        let suffixStart = suffixMarkers.compactMap { cleaned.range(of: $0)?.lowerBound }.min()
        let compilerOutput = suffixStart.map { String(cleaned[..<$0]) } ?? cleaned
        let suffix = suffixStart.map { String(cleaned[$0...]) } ?? ""
        let errors = failed ? diagnostics(in: compilerOutput, policy: policy, workingDirectory: workingDirectory) : []
        guard !errors.isEmpty else { return Report(text: cleaned, errors: []) }
        let files = Set(errors.map(\.path)).count
        let qualifier = errors.count == maximumErrors || cleaned.contains("tool output truncated") ? "at least " : ""
        let count = "\(qualifier)\(errors.count) error\(errors.count == 1 ? "" : "s")"
        var lines = ["Build failed: \(count) in \(files) file\(files == 1 ? "" : "s")."]
        // One entry per distinct error; the same message again in the same file
        // is counted under it, not shown again.
        var shown: [Diagnostic] = []
        for error in errors where !shown.contains(where: { $0.path == error.path && $0.message == error.message }) {
            guard shown.count < max(1, filters.buildErrors), lines.joined(separator: "\n").utf8.count < 12_000 else { break }
            shown.append(error)
            lines.append("\(error.path):\(error.line):\(error.column): error: \(error.message)")
            if let code = codeLine(for: error, policy: policy, maximumCharacters: filters.codeLineCharacters) {
                lines.append(code.text)
                if let caret = code.caret { lines.append(caret) }
            }
            if let note = annotations[error] { lines.append(note) }
            let repeated = errors.filter { $0.path == error.path && $0.message == error.message && $0 != error }
            if let minimum = repeated.map(\.line).min(), let maximum = repeated.map(\.line).max() {
                let location = minimum == maximum ? "line \(minimum)" : "lines \(minimum)–\(maximum)"
                lines.append("…and \(repeated.count) more like this at \(location).")
            }
        }
        lines.append("\(count) total")
        let hints = ProjectCommandDiagnosticHints.sourceHints(diagnostics: shown, policy: policy)
        if !hints.isEmpty { lines.append(hints) }
        // Keep non-source failures and test summaries, without repeating compiler excerpts.
        let remainder = compilerOutput.components(separatedBy: "\n").filter { line in
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            return trimmed.hasPrefix("Process result:") || trimmed.hasPrefix("Test Suite ")
                || trimmed.hasPrefix("[exit status ") || trimmed.hasPrefix("Contract violation after launch:")
                || trimmed.hasPrefix("[terminated by signal ")
                || trimmed.hasPrefix("Test result is unverified:")
                || trimmed.hasPrefix("Executed ") || trimmed.hasPrefix("warning:")
                || (trimmed.hasPrefix("error:") && !trimmed.contains(".swift:") && !trimmed.contains("SwiftDriver")
                    && !trimmed.contains("SwiftCompile") && trimmed != "error: Build failed")
        }
        if !remainder.isEmpty { lines.append(remainder.joined(separator: "\n")) }
        if !suffix.isEmpty {
            let guidance = suffix.components(separatedBy: "\n").filter {
                $0.range(of: #"^\s*-?\s*.+:[0-9]+:[0-9]+:\s*error:"#, options: .regularExpression) == nil
            }.joined(separator: "\n")
            lines.append(guidance.trimmingCharacters(in: .whitespacesAndNewlines))
        }
        return Report(text: AgentToolbox.boundedUTF8(lines.joined(separator: "\n"), maximumBytes: 16_000), errors: errors)
    }

    static func sourceLine(for error: Diagnostic, policy: WorkspacePathPolicy) -> String? {
        sourceLines(for: error, radius: 0, policy: policy)?.first?.text
    }

    /// The error's source line as the file has it now, cut after
    /// `maximumCharacters`, and a line with `^` under the column (a 1-based
    /// UTF-8 byte offset, as the compiler counts it; tabs stay tabs so the mark
    /// lines up). No caret when the column is past the part shown.
    static func codeLine(
        for error: Diagnostic, policy: WorkspacePathPolicy, maximumCharacters: Int
    ) -> (text: String, caret: String?)? {
        guard var line = sourceLines(for: error, radius: 0, policy: policy, maximumCharacters: Int.max)?.first?.text
        else { return nil }
        if line.hasSuffix("\r") { line.removeLast() }
        guard !line.trimmingCharacters(in: .whitespaces).isEmpty else { return nil }
        let limit = max(1, maximumCharacters)
        let text = line.count > limit ? String(line.prefix(limit)) + "…" : line
        let bytes = Array(line.utf8)
        let before = String(decoding: bytes[..<min(max(0, error.column - 1), bytes.count)], as: UTF8.self)
        guard before.count < limit else { return (text, nil) }
        return (text, String(before.map { $0 == "\t" ? "\t" : " " }) + "^")
    }

    private static func diagnosticDirectory(_ directory: String?, policy: WorkspacePathPolicy) -> String? {
        guard let directory, !directory.isEmpty, directory != ".", !policy.isWorkspaceRootLabel(directory) else { return "" }
        guard let target = try? policy.listTarget(for: directory) else { return nil }
        return try? policy.relativeLabel(target.path)
    }

    private static func sourceLines(
        for error: Diagnostic, radius: Int, policy: WorkspacePathPolicy, maximumCharacters: Int = 300
    ) -> [(number: Int, text: String)]? {
        guard (1...1_000_000).contains(error.line) else { return nil }
        let start = max(1, error.line - radius)
        guard let snapshot = try? policy.readFileLines(
            at: error.path, startLine: start, maximumLines: error.line - start + radius + 1,
            maximumBytes: 4_096, maximumScanBytes: 256 * 1_024
        ), snapshot.reachedStartLine, !snapshot.scanLimitReached else { return nil }
        var lines = String(decoding: snapshot.data, as: UTF8.self).components(separatedBy: "\n")
        if lines.last == "" { lines.removeLast() }
        return lines.enumerated().map { (start + $0.offset, String($0.element.prefix(maximumCharacters))) }
    }

    // MARK: A passing `swift build` (spec 6.6)

    /// What SwiftPM prints about a build. The bare phase words ("Compiling",
    /// "Write", "Copying", …) count only with SwiftPM's "[n/m]" before them: a
    /// program may print them too.
    private static let buildOutputLine = try! NSRegularExpression(pattern: [
        #"^\[\s*\d+\s*/\s*\d+\s*\]"#,
        #"^\[(?:Planning|Preparing|Building|Compiling|Linking|Resolving)\b[^\]]*\]$"#,
        #"^(?:Building for |Build complete!|Build of (?:product|target)\b)"#,
        resolutionPattern,
        #"^(?:\S.*?:\d+(?::\d+)?: |<unknown>:0: )?(?:warning|note|remark): "#,
        #"^ld: warning: "#,
        #"^\d*\s*\|"#,
        #"^\[#\w+\]: <https?://"#,
    ].joined(separator: "|"))
    /// Package resolution, and SwiftPM's warnings without a source place (the
    /// manifest's, its caches' and configuration's): before "Building for".
    private static let resolutionPattern =
        #"^(?:Fetching |Fetched |Cloning |Cloned |Computing version|Computed |Resolving |Resolved |Creating working copy|Working copy of |Updating |Updated |Downloading |Downloaded |(?:warning|note|remark): )"#
    private static let resolutionLine = try! NSRegularExpression(pattern: resolutionPattern)
    private static let buildCompleteLine = try! NSRegularExpression(
        pattern: #"^Build (?:complete!|of (?:product|target)\b[^!]*complete!)(?:\s*\((\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds)\))?"#)
    private static let warningLine = try! NSRegularExpression(
        pattern: #"^(?:\S.*?:\d+:\d+: |<unknown>:0: |ld: )?warning: "#)

    private static func matches(_ expression: NSRegularExpression, _ line: String) -> NSTextCheckingResult? {
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        return expression.firstMatch(in: trimmed, range: NSRange(trimmed.startIndex..., in: trimmed))
    }

    /// A line SwiftPM's build prints about the build itself: progress, the
    /// phases of compiling and linking, warnings, notes and remarks with the
    /// source lines drawn under them, package resolution, blank lines. Anything
    /// else came from another command of the line or from a program it ran.
    static func isBuildOutputLine(_ line: String) -> Bool {
        guard !line.trimmingCharacters(in: .whitespaces).isEmpty else { return true }
        return matches(buildOutputLine, line) != nil
    }

    /// The lines each SwiftPM build of a command printed, one range per build
    /// that completed: from its "Building for …" line (and the package
    /// resolution before it) to its "Build complete!". Without that first line
    /// (a log cut with `tail`), the build output right before the end. What a
    /// program prints after the build, or another command before it, is not in
    /// a range, however it looks.
    static func buildSegments(in lines: [String]) -> [ClosedRange<Int>] {
        var segments: [ClosedRange<Int>] = []
        var lowerBound = 0
        for index in lines.indices where matches(buildCompleteLine, lines[index]) != nil {
            var start = index
            if let building = (lowerBound..<index).last(where: {
                lines[$0].trimmingCharacters(in: .whitespaces).hasPrefix("Building for ")
            }) {
                start = building
                while start > lowerBound, lines[start - 1].trimmingCharacters(in: .whitespaces).isEmpty
                        || matches(resolutionLine, lines[start - 1]) != nil {
                    start -= 1
                }
            } else {
                while start > lowerBound, isBuildOutputLine(lines[start - 1]) { start -= 1 }
            }
            segments.append(start...index)
            lowerBound = index + 1
        }
        return segments
    }

    /// "BUILD OK (12.3 s, 3 warnings)" when SwiftPM said a build completed and
    /// none of its own lines is an error; nil otherwise. The time is the one
    /// SwiftPM printed; the warnings are the builds' own, each counted once,
    /// without SwiftPM's cache noise.
    static func successSummary(of transcript: String) -> String? {
        let lines = CommandOutputPresentation.plainLines(transcript)
        let segments = buildSegments(in: lines)
        guard !segments.isEmpty else { return nil }
        var seconds: Double?
        var warnings = Set<String>()
        for segment in segments {
            for line in lines[segment] {
                let trimmed = line.trimmingCharacters(in: .whitespaces)
                if trimmed.hasPrefix("error:") || trimmed.contains(": error:") { return nil }
                if let match = matches(buildCompleteLine, line) {
                    if let time = Range(match.range(at: 1), in: trimmed).flatMap({ Double(trimmed[$0]) }) {
                        seconds = (seconds ?? 0) + time
                    }
                } else if matches(warningLine, line) != nil, !isSwiftPMCacheNoise(trimmed) {
                    warnings.insert(trimmed)
                }
            }
        }
        let count = "\(warnings.count) warning\(warnings.count == 1 ? "" : "s")"
        return "BUILD OK (" + (seconds.map { CommandOutputPresentation.seconds($0) + " s, " } ?? "") + count + ")"
    }
}

enum CommandFailureHints {
    static let maximumScannedEntries = 20_000
    static let maximumDepth = 10
    private static let skippedDirectories: Set<String> = [".git", "node_modules", "DerivedData", ".swiftpm"]

    /// One line per missing workspace-relative path that has a same-named
    /// regular file elsewhere in the workspace.
    static func missingPathHint(in log: String, policy: WorkspacePathPolicy) -> String? {
        if WorkspacePrivacyAccess.isDenial(log) { return WorkspacePrivacyAccess.guidance }
        let missing = missingPaths(in: log)
        guard !missing.isEmpty, let root = try? policy.listTarget(for: nil) else { return nil }
        let lines = missing.prefix(3).compactMap { path -> String? in
            let name = (path as NSString).lastPathComponent
            let matches = files(named: name, under: root).filter { $0 != path }.prefix(2)
            guard !matches.isEmpty else { return nil }
            return "Hint: \(path) does not exist; a file named \(name) is at \(matches.joined(separator: " and ")). "
                + "Build folders such as .build are real even though list_files does not list them, and commands run from the project root."
        }
        return lines.isEmpty ? nil : lines.joined(separator: "\n")
    }

    /// Relative paths from "<tool>: <path>: No such file or directory" lines.
    static func missingPaths(in log: String) -> [String] {
        var paths: [String] = []
        for line in log.split(whereSeparator: \.isNewline) {
            let parts = line.components(separatedBy: ": ")
            guard let index = parts.firstIndex(where: { $0.hasPrefix("No such file or directory") }), index > 0
            else { continue }
            let path = parts[index - 1].trimmingCharacters(in: CharacterSet(charactersIn: "'\"` "))
            guard !path.isEmpty, !path.hasPrefix("/"), !path.contains(" "), path != ".", !paths.contains(path)
            else { continue }
            paths.append(path)
        }
        return paths
    }

    private static func files(named name: String, under root: URL) -> [String] {
        guard !name.isEmpty, name != ".", name != "..",
              let enumerator = FileManager.default.enumerator(
                  at: root, includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey]
              )
        else { return [] }
        let rootPath = root.resolvingSymlinksInPath().path
        var matches: [String] = []
        var scanned = 0
        while let url = enumerator.nextObject() as? URL, scanned < maximumScannedEntries, matches.count < 4 {
            scanned += 1
            if skippedDirectories.contains(url.lastPathComponent) || enumerator.level > maximumDepth {
                enumerator.skipDescendants()
                continue
            }
            guard url.lastPathComponent == name,
                  let values = try? url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey]),
                  values.isRegularFile == true, values.isSymbolicLink != true
            else { continue }
            let path = url.resolvingSymlinksInPath().path
            guard path.hasPrefix(rootPath + "/") else { continue }
            matches.append(String(path.dropFirst(rootPath.count + 1)))
        }
        return matches.sorted { $0.count < $1.count }
    }
}

enum SwiftPackageManifestPath {
    /// "." or a package folder instead of its Package.swift. A1 sent path "."
    /// twice in one run and the run stopped as a repeated call.
    static func manifest(forFolder requested: String, policy: WorkspacePathPolicy) -> String? {
        let folder = requested.trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        let manifest = folder.isEmpty || folder == "." ? "Package.swift" : folder + "/Package.swift"
        guard (try? policy.fileIdentity(at: manifest)) != nil else { return nil }
        return manifest
    }

    /// The workspace's single Package.swift, for a Swift command sent without a path.
    static func onlyManifest(policy: WorkspacePathPolicy) -> String? {
        guard let snapshot = try? policy.enumerateRecursively(maximumEntries: 4_096, maximumDepth: 4) else { return nil }
        let manifests = snapshot.entries.filter {
            $0.kind == .file && ($0.relativePath as NSString).lastPathComponent == "Package.swift"
        }
        return manifests.count == 1 ? manifests[0].relativePath : nil
    }
}

/// Where a successful Swift build left its programs. LLMmini builds packages in
/// its own .llmini-build folder, which list_files hides and plain SwiftPM does
/// not use, so A1 looked for .build/debug/wordstat-app that never existed; the
/// build had also linked no executable, because two products shared a name.
enum SwiftBuildProductHints {
    static func summary(
        managedBuildDirectoryPath: String,
        configuration: String,
        transcript: String,
        policy: WorkspacePathPolicy
    ) -> String {
        guard let configuration = SwiftPMProductLocator.Configuration(rawValue: configuration.lowercased()) else { return "" }
        let roots = SwiftPMProductLocator.managedBuildRoots(in: managedBuildDirectoryPath, policy: policy)
        let executables = SwiftPMProductLocator.executables(in: roots, configuration: configuration, policy: policy)
        if let first = executables.first {
            return "\n\nBuilt executables (in LLMmini's build folder, not .build):\n"
                + executables.map { "- " + $0 }.joined(separator: "\n")
                + "\nStart a program with a window with launch_app {\"path\": \"\(first)\"}; run a command-line program with run_project_command {\"kind\": \"workspace_executable\", \"path\": \"\(first)\", \"arguments\": []}."
        }
        let productWarnings = transcript.split(whereSeparator: \.isNewline).map(String.init).filter {
            $0.hasPrefix("warning: '") && ($0.contains("product") || $0.contains("executable target"))
        }
        guard !productWarnings.isEmpty else { return "" }
        return "\n\nThis build linked no executable. SwiftPM warned:\n"
            + productWarnings.prefix(4).map { "- " + $0 }.joined(separator: "\n")
    }
}

extension ProjectCommandDiagnosticHints {
    static let executableTargetHint = "Use `.executableTarget(` inside `targets:`; `.executable(` belongs in `products:`."

    static func manifestTargetHint(source: String) -> String? {
        let bounded = String(source.prefix(ModelBuildDiagnostics.maximumSourceBytes))
        guard !bounded.contains("/*"), !bounded.contains("\"\"\"") else { return nil }
        let lines = bounded.components(separatedBy: "\n")
        for (index, line) in lines.enumerated() where line.contains(".executable") {
            if executableIsInTargets(lines: lines, line: index + 1) { return "Hint: " + executableTargetHint }
        }
        return nil
    }

    /// Source-backed corrections only; diagnostics alone often point at a later token.
    static func sourceHints(diagnostics: [ModelBuildDiagnostics.Diagnostic], policy: WorkspacePathPolicy) -> String {
        var hints: [String] = []
        var sources: [String: [String]] = [:]
        for error in diagnostics.prefix(3) {
            guard error.path.hasSuffix(".swift") else { continue }
            if sources[error.path] == nil,
               let file = try? policy.readFile(at: error.path, maximumBytes: ModelBuildDiagnostics.maximumSourceBytes) {
                sources[error.path] = String(decoding: file.data, as: UTF8.self).components(separatedBy: "\n")
            }
            guard let lines = sources[error.path], error.line > 0, error.line <= lines.count,
                  (1...1_000_000).contains(error.column) else { continue }
            let source = lines.joined(separator: "\n")
            guard !source.contains("/*"), !source.contains("\"\"\"") else { continue }
            let line = swiftCodeOnly(lines[error.line - 1])
            if let keyword = misplacedKeyword(in: line, message: error.message) {
                let example = keyword == "operator" ? "op" : "value"
                hints.append("`\(keyword)` is a Swift keyword; rename it (e.g. `\(example)`) or write it in backticks.")
            }
            if error.message.contains("'self' is immutable"),
               let method = nonmutatingStructMethod(at: error, lines: lines) {
                hints.append("Add `mutating` to the method at \(error.path):\(method); each struct method that changes self needs it.")
            }
            if (error.path as NSString).lastPathComponent == "Package.swift",
               error.message.contains("has no member 'executable'"),
               executableIsInTargets(lines: lines, line: error.line) {
                hints.append(executableTargetHint)
            }
            if let symbol = missingSymbol(in: error.message) {
                if (symbol == "XCTestCase" || symbol.hasPrefix("XCTAssert") || symbol == "XCTFail"),
                   !hasImport("XCTest", source: source) {
                    hints.append("Add `import XCTest` to \(error.path).")
                } else if let match = declaration(of: symbol, excluding: error.path, policy: policy) {
                    hints.append("`\(symbol)` is declared at \(match.path):\(match.line); check its target, import and access level.")
                    if match.isInternal, error.path.split(separator: "/").contains("Tests"),
                       let module = sourceModule(of: match.path), !hasTestableImport(module, source: source) {
                        hints.append("If \(module) is the tested target, add `@testable import \(module)` to \(error.path) for its internal symbols.")
                    }
                }
            }
        }
        var unique: [String] = []
        for hint in hints where !unique.contains(hint) { unique.append(hint) }
        return unique.prefix(4).map { "Hint: " + $0 }.joined(separator: "\n")
    }

    private static func misplacedKeyword(in source: String, message: String) -> String? {
        guard message.contains("expected ") || message.contains("keyword") else { return nil }
        let keywords = ["operator", "protocol", "extension", "default", "case", "func", "init", "self", "Type",
                        "in", "is", "as", "repeat", "where", "inout", "associatedtype", "class", "struct", "enum",
                        "let", "var", "return", "throw", "switch", "import"]
        for keyword in keywords {
            if keyword == "Type", !message.contains("keyword") { continue }
            let declaration = #"\b(?:let|var)\s+"# + keyword + #"\s*(?::|=)"#
            let parameter = #"(?:\(|,)\s*(?:[A-Za-z_][A-Za-z0-9_]*\s+)?"# + keyword + #"\s*:"#
            let subject = #"\bswitch\s+"# + keyword + #"\s*\{"#
            // `switch self` is valid, as is a contextually named Type expression.
            if source.range(of: declaration, options: .regularExpression) != nil
                || (source.contains("func ") && source.range(of: parameter, options: .regularExpression) != nil)
                || (keyword != "self" && keyword != "Type" && source.range(of: subject, options: .regularExpression) != nil) {
                return keyword
            }
        }
        return nil
    }

    private static func nonmutatingStructMethod(at error: ModelBuildDiagnostics.Diagnostic, lines: [String]) -> Int? {
        enum Scope { case structure, other, function(Int?) }
        var scopes: [Scope] = []
        for (index, original) in lines.prefix(error.line).enumerated() {
            let prefix = index == error.line - 1 ? String(original.prefix(max(0, error.column - 1))) : original
            let source = swiftCodeOnly(prefix)
            var header = ""
            for character in source {
                if character == "{" {
                    if header.range(of: #"\bstruct\s+[A-Za-z_]"#, options: .regularExpression) != nil {
                        scopes.append(.structure)
                    } else if header.range(of: #"\bfunc\s+[A-Za-z_]"#, options: .regularExpression) != nil {
                        let isMethod: Bool
                        if case .structure? = scopes.last { isMethod = true } else { isMethod = false }
                        let hasModifier = header.range(of: #"\b(mutating|nonmutating|static|class)\b"#, options: .regularExpression) != nil
                        scopes.append(.function(isMethod && !hasModifier ? index + 1 : nil))
                    } else { scopes.append(.other) }
                    header = ""
                } else if character == "}" {
                    if !scopes.isEmpty { scopes.removeLast() }
                    header = ""
                } else { header.append(character) }
            }
        }
        for scope in scopes.reversed() {
            if case .function(let method) = scope { return method }
        }
        return nil
    }

    private static func executableIsInTargets(lines: [String], line: Int) -> Bool {
        let last = swiftCodeOnly(lines[line - 1])
        guard let executable = last.range(of: #"\.executable\s*\("#, options: .regularExpression) else { return false }
        let source = lines.prefix(line - 1).map(swiftCodeOnly).joined(separator: "\n") + "\n" + String(last[..<executable.lowerBound])
        guard let expression = try? NSRegularExpression(pattern: #"\btargets\s*:\s*\["#),
              let match = expression.matches(in: source, range: NSRange(source.startIndex..<source.endIndex, in: source)).last,
              let targets = Range(match.range, in: source) else { return false }
        var depth = 1
        for character in source[targets.upperBound...] {
            if character == "[" { depth += 1 }
            if character == "]" { depth -= 1 }
            if depth == 0 { return false }
        }
        return true
    }

    private static func missingSymbol(in message: String) -> String? {
        let pattern = #"cannot find (?:type )?'([A-Za-z_][A-Za-z0-9_]*)' in scope"#
        guard let range = message.range(of: pattern, options: .regularExpression) else { return nil }
        return message[range].split(separator: "'").dropFirst().first.map(String.init)
    }

    private static func hasImport(_ module: String, source: String) -> Bool {
        source.components(separatedBy: "\n").contains {
            swiftCodeOnly($0).range(of: #"\bimport\s+"# + NSRegularExpression.escapedPattern(for: module) + #"\b"#, options: .regularExpression) != nil
        }
    }

    private static func hasTestableImport(_ module: String, source: String) -> Bool {
        source.components(separatedBy: "\n").contains {
            swiftCodeOnly($0).range(of: #"@testable\s+import\s+"# + NSRegularExpression.escapedPattern(for: module) + #"\b"#, options: .regularExpression) != nil
        }
    }

    private static func declaration(
        of symbol: String, excluding path: String, policy: WorkspacePathPolicy
    ) -> (path: String, line: Int, isInternal: Bool)? {
        guard let snapshot = try? policy.enumerateRecursively(maximumEntries: 4_096, maximumDepth: 8) else { return nil }
        let files = snapshot.entries.filter { $0.kind == .file && $0.relativePath.hasSuffix(".swift") && $0.relativePath != path }
            .map(\.relativePath).sorted().prefix(32)
        let pattern = #"\b(?:struct|class|enum|actor|protocol|typealias|func|let|var)\s+"#
            + NSRegularExpression.escapedPattern(for: symbol) + #"\b"#
        for file in files {
            guard let content = try? policy.readFile(at: file, maximumBytes: 32 * 1_024) else { continue }
            let source = String(decoding: content.data, as: UTF8.self)
            guard !source.contains("/*"), !source.contains("\"\"\"") else { continue }
            for (index, line) in source.components(separatedBy: "\n").enumerated() {
                let code = swiftCodeOnly(line)
                if code.range(of: pattern, options: .regularExpression) != nil {
                    let isInternal = code.range(of: #"\b(public|open|private|fileprivate)\b"#, options: .regularExpression) == nil
                    return (file, index + 1, isInternal)
                }
            }
        }
        return nil
    }

    private static func sourceModule(of path: String) -> String? {
        let parts = path.split(separator: "/").map(String.init)
        guard let sources = parts.firstIndex(of: "Sources"), sources + 2 < parts.count else { return nil }
        let module = parts[sources + 1].replacingOccurrences(of: "-", with: "_")
        return module.range(of: #"^[A-Za-z_][A-Za-z0-9_]*$"#, options: .regularExpression) == nil ? nil : module
    }

    private static func swiftCodeOnly(_ line: String) -> String {
        let unquoted = line.replacingOccurrences(of: #"\"(?:\\.|[^\"\\])*\"|`[^`]*`"#, with: "", options: .regularExpression)
        return unquoted.components(separatedBy: "//").first ?? ""
    }

    /// SwiftPM prints kilobytes of the manifest compiler invocation before the
    /// real error. A1 rewrote an invalid Package.swift three times with the same
    /// non-existent `.app` product.
    static func manifest(in transcript: String) -> String {
        guard transcript.contains("Invalid manifest") else { return "" }
        var errors: [String] = []
        for line in transcript.split(whereSeparator: \.isNewline) where line.contains(": error: ") {
            guard let range = line.range(of: "Package.swift:") else { continue }
            let message = String(line[range.lowerBound...])
            if !errors.contains(message) { errors.append(message) }
        }
        guard !errors.isEmpty else { return "" }
        var hint = "\n\nHint: Package.swift does not compile:\n"
            + errors.prefix(4).map { "- " + $0 }.joined(separator: "\n")
        if errors.contains(where: { $0.contains("has no member") }) {
            hint += "\nPackageDescription has .library and .executable products and .target, .executableTarget and .testTarget targets; there is no .app. A program with a window is `.executable(name: \"App\", targets: [\"App\"])` with `.executableTarget(name: \"App\")`, and SwiftUI needs `platforms: [.macOS(.v14)]`."
        }
        // A1 put `.library(name:targets:)` in targets:, rewrote the same
        // manifest and repeated the failing build; the sentence above did not say where it goes.
        if errors.contains(where: { $0.contains("(aka 'Target') has no member 'library'")
            || $0.contains("(aka 'Target') has no member 'executable'") }) {
            hint += "\n`.library(name:targets:)` and `.executable(name:targets:)` are products: they go in `products:`. In `targets:` declare the code itself, for example `.target(name: \"WordStatCore\")`, `.executableTarget(name: \"wordstat\", dependencies: [\"WordStatCore\"])` and `.testTarget(name: \"WordStatCoreTests\", dependencies: [\"WordStatCore\"])`."
        }
        if errors.contains(where: { $0.contains("(aka 'Product') has no member") }) {
            hint += "\nOnly `.library(name:targets:)` and `.executable(name:targets:)` belong in `products:`; `.target`, `.executableTarget` and `.testTarget` go in `targets:`."
        }
        return hint
    }

    static func compactingManifestInvocation(_ transcript: String) -> String {
        var compact = transcript
        while let start = compact.range(of: "Invalid manifest (compiled with: ["),
              let end = compact.range(of: "])", range: start.upperBound..<compact.endIndex) {
            compact.replaceSubrange(start.lowerBound..<end.upperBound, with: "Invalid manifest (compiler invocation omitted)")
        }
        return compact
    }
}

extension ProjectCommandDiagnosticHints {
    /// SwiftPM names a layout mistake but not the layout. In one run A1
    /// put tests under Sources/, gave two targets one folder, declared an executable
    /// without main.swift and invented a `main:` product argument, then timed out
    /// after eight failed test runs.
    static let layoutErrorMarkers = [
        "should be located under",
        "has overlapping sources",
        "an executable target requires a 'main.swift' file",
        "extra argument 'main' in call",
        "; ignoring import",
        "ignoring duplicate product",
        "was identified as an executable target",
    ]

    static func layout(in transcript: String, manifestPath: String?, policy: WorkspacePathPolicy) -> String {
        guard let manifestPath, layoutErrorMarkers.contains(where: { transcript.contains($0) }) else { return "" }
        var hint = "\n\nHint: SwiftPM builds each target from its own folder. A command-line program with a library and tests is laid out as:\n"
            + "- Sources/<Library>/*.swift → .target(name: \"<Library>\")\n"
            + "- Sources/<Program>/main.swift → .executableTarget(name: \"<Program>\", dependencies: [\"<Library>\"])\n"
            + "- Tests/<Library>Tests/*.swift → .testTarget(name: \"<Library>Tests\", dependencies: [\"<Library>\"])\n"
            + "Every folder belongs to exactly one target, and the program and the library need different names. "
            + "Test files never go under Sources/: they `import XCTest` and `@testable import <Library>`. "
            + "A product is optional; `.executable(name: \"<program>\", targets: [\"<Program>\"])` has no main argument."
        let files = packageSwiftFiles(manifestPath: manifestPath, policy: policy)
        if !files.isEmpty {
            hint += "\nSwift files in this package now:\n" + files.map { "- " + $0 }.joined(separator: "\n")
        }
        if transcript.contains("should be located under") {
            hint += targetFolders(manifestPath: manifestPath, policy: policy)
        }
        return hint
    }

    /// Sources/ and Tests/ Swift files of the package that owns `manifestPath`.
    static func packageSwiftFiles(manifestPath: String, policy: WorkspacePathPolicy, limit: Int = 16) -> [String] {
        let folder = (manifestPath as NSString).deletingLastPathComponent
        let prefix = folder.isEmpty ? "" : folder + "/"
        guard let snapshot = try? policy.enumerateRecursively(maximumEntries: 4_096, maximumDepth: 8) else { return [] }
        let paths = snapshot.entries.filter { entry in
            entry.kind == .file && entry.relativePath.hasSuffix(".swift")
                && (entry.relativePath.hasPrefix(prefix + "Sources/") || entry.relativePath.hasPrefix(prefix + "Tests/"))
        }.map(\.relativePath).sorted()
        return Array(paths.prefix(limit))
    }

    struct ManifestTarget: Equatable, Sendable {
        let name: String
        let isTest: Bool
        let hasCustomPath: Bool
        var explicitSources: [String] = []
    }

    /// Targets a manifest declares, each read up to its call's closing parenthesis.
    static func manifestTargets(_ manifest: String) -> [ManifestTarget] {
        let characters = Array(manifest)
        let kinds: [(prefix: [Character], isTest: Bool)] = [
            (Array(".testTarget"), true), (Array(".executableTarget"), false), (Array(".target"), false),
        ]
        var targets: [ManifestTarget] = []
        var index = 0
        while index < characters.count {
            guard characters[index] == ".",
                  let kind = kinds.first(where: { kind in
                      index + kind.prefix.count <= characters.count
                          && Array(characters[index..<(index + kind.prefix.count)]) == kind.prefix
                  })
            else { index += 1; continue }
            var opening = index + kind.prefix.count
            while opening < characters.count, characters[opening].isWhitespace { opening += 1 }
            guard opening < characters.count, characters[opening] == "(" else { index += 1; continue }
            let bodyStart = opening + 1
            var depth = 1
            var end = bodyStart
            while end < characters.count, depth > 0 {
                if characters[end] == "(" { depth += 1 } else if characters[end] == ")" { depth -= 1 }
                end += 1
            }
            let body = String(characters[bodyStart..<max(bodyStart, end - 1)])
            if let label = body.range(of: #"\bname\s*:"#, options: .regularExpression) {
                let rest = body[label.upperBound...]
                if let open = rest.firstIndex(of: "\""),
                   let close = rest[rest.index(after: open)...].firstIndex(of: "\"") {
                    targets.append(ManifestTarget(
                        name: String(rest[rest.index(after: open)..<close]),
                        isTest: kind.isTest,
                        hasCustomPath: body.range(of: #"\bpath\s*:"#, options: .regularExpression) != nil,
                        explicitSources: manifestLiteralSources(body)
                    ))
                }
            }
            index = max(end, index + 1)
        }
        return targets
    }

    /// Read only literal sources arrays; expressions/interpolations remain
    /// unknown rather than guessed. This is diagnostic parsing, not evaluation.
    private static func manifestLiteralSources(_ body: String) -> [String] {
        guard let range = body.range(of: #"\bsources\s*:\s*\[[^\]]*\]"#, options: .regularExpression),
              let literals = try? NSRegularExpression(pattern: #""(?:\\.|[^"\\])*""#)
        else { return [] }
        let array = String(body[range])
        guard let open = array.firstIndex(of: "["), let close = array.lastIndex(of: "]") else { return [] }
        let elements = String(array[array.index(after: open)..<close])
        let entireRange = NSRange(elements.startIndex..<elements.endIndex, in: elements)
        let remainder = literals.stringByReplacingMatches(in: elements, range: entireRange, withTemplate: "")
        guard remainder.allSatisfy({ $0.isWhitespace || $0 == "," }) else { return [] }
        let matches = literals.matches(in: elements, range: entireRange)
        let decoded: [String] = matches.prefix(16).compactMap { match in
            guard let range = Range(match.range, in: elements) else { return nil }
            return (try? JSONSerialization.jsonObject(with: Data(elements[range].utf8), options: .fragmentsAllowed)) as? String
        }
        guard decoded.count == min(matches.count, 16) else { return [] }
        return decoded
    }

    /// SwiftPM names one target without its folder per run. In one run
    /// A1 renamed the folders of three targets in three build-fail-rename rounds.
    static func targetFolders(manifestPath: String, policy: WorkspacePathPolicy) -> String {
        guard let manifest = try? policy.readFile(at: manifestPath, maximumBytes: 64 * 1_024),
              let snapshot = try? policy.enumerateRecursively(maximumEntries: 4_096, maximumDepth: 8)
        else { return "" }
        let targets = manifestTargets(String(decoding: manifest.data, as: UTF8.self)).filter { !$0.hasCustomPath }
        let folder = (manifestPath as NSString).deletingLastPathComponent
        let prefix = folder.isEmpty ? "" : folder + "/"
        func expected(_ target: ManifestTarget) -> String {
            prefix + (target.isTest ? "Tests/" : "Sources/") + target.name
        }
        let directories = Set(snapshot.entries.filter { $0.kind == .directory }.map(\.relativePath))
        let missing = targets.filter { !directories.contains(expected($0)) }
        guard !missing.isEmpty else { return "" }
        let claimed = Set(targets.map(expected))
        let unclaimed = Set(snapshot.entries.compactMap { entry -> String? in
            guard entry.kind == .file, entry.relativePath.hasSuffix(".swift"),
                  entry.relativePath.hasPrefix(prefix) else { return nil }
            let inside = entry.relativePath.dropFirst(prefix.count).split(separator: "/").map(String.init)
            guard inside.count >= 3, inside[0] == "Sources" || inside[0] == "Tests" else { return nil }
            return prefix + inside[0] + "/" + inside[1]
        }).subtracting(claimed).sorted()
        var hint = "\n\nEvery target in Package.swift needs a folder with its exact name. Targets without one:\n"
            + missing.map { "- \($0.name) → \(expected($0))/" }.joined(separator: "\n")
        if !unclaimed.isEmpty {
            hint += "\nFolders with Swift files that no target names:\n" + unclaimed.map { "- \($0)/" }.joined(separator: "\n")
        }
        return hint + "\nFix all of them before the next build: rename the targets and their dependencies in Package.swift to match the folders, or write the files into the target folders (write_file creates missing folders) and empty the old copies."
    }
}

/// run_project_command has no shell actions. A1 sent kind "script" with action "mkdir" and
/// then "mv", and was told only which actions exist.
enum WorkspaceCommandShellVerbPolicy {
    static let verbs: Set<String> = ["mkdir", "mv", "cp", "rm", "touch", "ls", "cat", "cd", "echo", "chmod", "ln", "find"]

    static func guidance(_ verb: String) -> String {
        "There is no \(verb) action: run_project_command runs a file, not a shell command. write_file creates missing folders when it writes a file; to move a file, write it at the new path and empty the old copy; put other shell commands in a .sh file and run {\"kind\": \"script\", \"path\": \"<file>.sh\"}."
    }
}

extension ProjectCommandDiagnosticHints {
    /// A1 kept inventing PackageDescription members (`.library` and then `.libraryTarget`
    /// inside targets:) and ran out of time rewriting the manifest. A
    /// manifest written from the folders that exist gives it one valid shape to copy.
    static let manifestShapeMarkers = [
        "(aka 'Target') has no member",
        "(aka 'Product') has no member",
        "should be located under",
        "could not be found; valid targets are",
        "has overlapping sources",
        "an executable target requires a 'main.swift' file",
    ]

    static func suggestedManifest(in transcript: String, manifestPath: String?, policy: WorkspacePathPolicy) -> String {
        guard let manifestPath, manifestShapeMarkers.contains(where: { transcript.contains($0) }) else { return "" }
        let folder = (manifestPath as NSString).deletingLastPathComponent
        let prefix = folder.isEmpty ? "" : folder + "/"
        guard let snapshot = try? policy.readFile(at: manifestPath, maximumBytes: 64 * 1_024),
              !snapshot.isTruncated else { return "" }
        let current = String(decoding: snapshot.data, as: UTF8.self)
        // Package dependencies and custom target paths need more than the folders say.
        guard !current.contains(".package("), !current.contains("path:") else { return "" }
        var sources: [String: [String]] = [:]
        var tests: [String: [String]] = [:]
        for path in packageSwiftFiles(manifestPath: manifestPath, policy: policy, limit: 64) {
            let inside = path.dropFirst(prefix.count).split(separator: "/").map(String.init)
            guard inside.count >= 3 else { continue }
            if inside[0] == "Sources" { sources[inside[1], default: []].append(path) }
            if inside[0] == "Tests" { tests[inside[1], default: []].append(path) }
        }
        guard !sources.isEmpty else { return "" }
        let declaredTargets = manifestTargets(current)
        guard !declaredTargets.contains(where: { $0.hasCustomPath }) else { return "" }
        let omittedTargets = declaredTargets.filter { target in
            target.isTest ? tests[target.name] == nil : sources[target.name] == nil
        }
        if !omittedTargets.isEmpty {
            // A partial on-disk project is not authority to remove targets for
            // the executable/tests that the model has not written yet.
            var lines = ["", "", "Manifest repair: keep the current Package.swift's declared targets, products, dependencies and platform settings. A full replacement inferred only from the current Swift files would omit these declared targets:"]
            for target in omittedTargets.prefix(16) {
                let directory = prefix + (target.isTest ? "Tests/" : "Sources/") + target.name
                lines.append("- \(target.name) → \(directory)/ (not represented in the current Swift-file snapshot)")
            }
            lines.append("SwiftPM sources entries are relative to each target's path (by default Sources/<Target> or Tests/<Target>), not to the package root. Remove an unnecessary sources list to use that folder, or correct each entry relative to that folder while keeping the declared target kinds and names.")
            for target in declaredTargets.prefix(16) {
                let directory = (target.isTest ? "Tests/" : "Sources/") + target.name + "/"
                for source in target.explicitSources {
                    let relative = source.hasPrefix(directory) ? String(source.dropFirst(directory.count)) : source
                    let expected = prefix + directory + relative
                    if source != relative {
                        lines.append("- \(target.name): sources entry \(String(reflecting: source)) → \(String(reflecting: relative))")
                    }
                    if (try? policy.readFile(at: expected, maximumBytes: 1)) == nil {
                        lines.append("- Create the intended source at \(expected) if it is still missing; do not remove its target to make a build pass.")
                    }
                }
            }
            lines.append("Then build again and use the actual compiler diagnostics for repairs. If an isolated Core-only compilation is intentional, treat it as a temporary partial check, preserve the original manifest and required future targets, and restore the complete task layout before claiming application build/test completion.")
            return lines.joined(separator: "\n")
        }
        func contents(_ path: String) -> String {
            (try? policy.readFile(at: path, maximumBytes: 64 * 1_024)).map { String(decoding: $0.data, as: UTF8.self) } ?? ""
        }
        let programs = sources.filter { _, paths in
            paths.contains { ($0 as NSString).lastPathComponent == "main.swift" || contents($0).contains("@main") }
        }.keys.sorted()
        let libraries = sources.keys.filter { !programs.contains($0) }.sorted()
        let usesUI = sources.values.joined().contains { path in
            let text = contents(path)
            return text.contains("import SwiftUI") || text.contains("import AppKit")
        }
        var packageName = folder.isEmpty ? policy.workspaceRoot.lastPathComponent : (folder as NSString).lastPathComponent
        if let range = current.range(of: #"name:\s*"[^"]+""#, options: .regularExpression),
           let quoted = current[range].split(separator: "\"").dropFirst().first {
            packageName = String(quoted)
        }
        func list(_ names: [String]) -> String { names.map { "\"\($0)\"" }.joined(separator: ", ") }
        var lines = ["// swift-tools-version: 5.9", "import PackageDescription", "", "let package = Package(",
                     "    name: \"\(packageName)\","]
        if usesUI { lines.append("    platforms: [.macOS(.v14)],") }
        lines.append("    targets: [")
        for library in libraries { lines.append("        .target(name: \"\(library)\"),") }
        for program in programs {
            lines.append(libraries.isEmpty
                ? "        .executableTarget(name: \"\(program)\"),"
                : "        .executableTarget(name: \"\(program)\", dependencies: [\(list(libraries))]),")
        }
        for test in tests.keys.sorted() {
            let base = test.hasSuffix("Tests") ? String(test.dropLast(5)) : test
            let dependencies = sources.keys.contains(base) ? [base] : (libraries.isEmpty ? programs : libraries)
            lines.append("        .testTarget(name: \"\(test)\", dependencies: [\(list(dependencies))]),")
        }
        lines += ["    ]", ")"]
        return "\n\nA Package.swift that matches the Swift folders on disk now (write it whole with write_file, then build again):\n```swift\n"
            + lines.joined(separator: "\n") + "\n```"
    }
}

/// A shell script without `set -e` keeps going after a failed step and still exits 0,
/// so a build script can report success without its product.
enum ScriptStepFailureHints {
    /// `$0` identifies the retained, verified script descriptor. This existing
    /// helper API lets a script locate siblings without reopening its source.
    /// Read only a bounded complete current script to avoid unrelated advice.
    static func scriptPathHint(
        in transcript: String,
        scriptPath: String?,
        policy: WorkspacePathPolicy
    ) -> String {
        guard transcript.contains("No such file or directory") || transcript.contains("Not a directory"),
              let scriptPath,
              let snapshot = try? policy.readFile(at: scriptPath, maximumBytes: 64 * 1_024),
              !snapshot.isTruncated,
              let source = String(data: snapshot.data, encoding: .utf8)
        else { return "" }
        let usesDescriptorDirectory = source.split(whereSeparator: \.isNewline).contains { line in
            let code = line.trimmingCharacters(in: .whitespaces)
            return !code.hasPrefix("#") && code.contains("dirname")
                && (code.contains("$0") || code.contains("BASH_SOURCE"))
        }
        guard usesDescriptorDirectory else { return "" }
        return "\n\nHint: project scripts start in the project root and execute from a verified /dev/fd descriptor. $0 (and BASH_SOURCE in shells that provide it) identifies that descriptor rather than the original script folder. LLMINI_SCRIPT_PATH already contains the original workspace-relative script path. If dirname on $0 or BASH_SOURCE is used to locate files, use dirname \"$LLMINI_SCRIPT_PATH\" while still at the initial project root, or keep paths relative to that root. Preserve the script's positional arguments."
    }

    static func failedSteps(in transcript: String) -> [String] {
        var steps: [String] = []
        for line in transcript.split(whereSeparator: \.isNewline).map(String.init) {
            let failed = line.contains(": No such file or directory") || line.contains(": command not found")
                || line.contains(": Permission denied") || line.contains(": error: ")
                || line.hasPrefix("error: ") || line.hasPrefix("fatal: ")
            guard failed else { continue }
            let step = line.count > 200 ? String(line.prefix(200)) + "…" : line
            if !steps.contains(step) { steps.append(step) }
        }
        return steps
    }

    static func note(in transcript: String, policy: WorkspacePathPolicy) -> String {
        let steps = failedSteps(in: transcript)
        guard !steps.isEmpty else { return "" }
        var note = "\n\nNote: the script exited 0, but its output shows a failed step:\n"
            + steps.prefix(3).map { "- " + $0 }.joined(separator: "\n")
            + "\nA shell script keeps going after a failing command unless it starts with `set -e`, so what that step should have produced may be missing. Fix the step, add `set -e` after the first line, and run the script again."
        if let hint = CommandFailureHints.missingPathHint(in: transcript, policy: policy) {
            note += "\n" + hint
        }
        return note
    }
}

extension ProjectCommandDiagnosticHints {
    /// Swift errors A1 misread for many passes in benchmark runs.
    static func swiftCompiler(in transcript: String) -> String {
        var hints: [String] = []
        if transcript.contains("'main' attribute cannot be used in a module that contains top-level code") {
            hints.append("A file named main.swift is the program's top-level code, so the module cannot also use @main. Rename main.swift (for example to App.swift) and keep @main, or remove @main and write the program as top-level code in main.swift.")
        }
        if transcript.contains("cannot be used on type 'Process'")
            || transcript.contains("cannot find 'CommandLineArguments' in scope")
            || transcript.contains("type 'ProcessInfo' has no member 'arguments'") {
            hints.append("A command-line program reads its arguments from CommandLine.arguments; the first element is the program path, so the first real argument is CommandLine.arguments[1].")
        }
        if transcript.contains("no such module 'XCTest'") || transcript.contains("cannot find 'XCTAssert") {
            hints.append("XCTest is available only in a test target: put the tests in Tests/<Target>Tests/, declare .testTarget, and run action test.")
        }
        // bench4 cli: `import wordstat-core` failed twice as two statements.
        if transcript.contains("consecutive statements on a line must be separated by ';'")
            || transcript.contains("expected expression after unary operator"),
           let match = transcript.range(of: #"import [A-Za-z0-9_]+(-[A-Za-z0-9_]+)+"#, options: .regularExpression) {
            let target = String(transcript[match].dropFirst("import ".count))
            let module = target.replacingOccurrences(of: "-", with: "_")
            hints.append("SwiftPM imports a target named \(target) as the module \(module): write `import \(module)`, or rename the target and its folder without '-'.")
        }
        if transcript.contains("type 'CharacterSet' has no member 'whitespace'")
            || transcript.contains("type 'CharacterSet' has no member 'newline'")
            || transcript.contains("reference to member 'whitespace'") {
            hints.append("CharacterSet names are plural: .whitespaces, .newlines and .whitespacesAndNewlines. To count words, split with `text.split(whereSeparator: { $0.isWhitespace })`.")
        }
        if transcript.contains("must have Optional type, not '[String]'")
            || transcript.contains("optional chaining on non-optional value of type '[String]'")
            || transcript.contains("cannot force unwrap value of non-optional type '[String]'") {
            hints.append("An argument array such as CommandLine.arguments is never optional: check its count and index it, for example `guard CommandLine.arguments.count > 1 else { exit(1) }` and then `let path = CommandLine.arguments[1]`.")
        }
        // bench6 cli: `if let url = URL(fileURLWithPath: path)`; that initializer never fails.
        if let match = transcript.range(
            of: #"initializer for conditional binding must have Optional type, not '[^']+'"#, options: .regularExpression
        ), !transcript[match].hasSuffix("'[String]'") {
            let type = transcript[match].split(separator: "'").dropFirst().first.map(String.init) ?? "the value"
            hints.append("`if let` and `guard let` unwrap an Optional, but \(type) is not optional here: bind it with a plain `let` (for example `let url = URL(fileURLWithPath: path)`) and unwrap only what can fail, such as `try? String(contentsOf: url, encoding: .utf8)`.")
        }
        guard !hints.isEmpty else { return "" }
        return "\n\nHint:\n" + hints.map { "- " + $0 }.joined(separator: "\n")
    }
}

extension ProjectCommandDiagnosticHints {
    /// bench5 cli: after the write_file note A1 wrote the tests again under Tests/ but
    /// left the first copy in Sources/WordStat/Tests/, which kept breaking the library
    /// build for 25 minutes. There is no delete tool; an empty Swift file compiles.
    static func misplacedTests(manifestPath: String?, policy: WorkspacePathPolicy) -> String {
        guard let manifestPath,
              let manifest = try? policy.readFile(at: manifestPath, maximumBytes: 64 * 1_024),
              !String(decoding: manifest.data, as: UTF8.self).contains("path:")
        else { return "" }
        let folder = (manifestPath as NSString).deletingLastPathComponent
        let sources = (folder.isEmpty ? "" : folder + "/") + "Sources/"
        let misplaced = packageSwiftFiles(manifestPath: manifestPath, policy: policy, limit: 64).filter { path in
            guard path.hasPrefix(sources) else { return false }
            let inside = path.dropFirst(sources.count).split(separator: "/").map(String.init)
            let isTestFile = inside.last?.hasSuffix("Tests.swift") == true
                || inside.dropLast().contains { $0 == "Tests" || ($0.hasSuffix("Tests") && $0.count > 5) }
            guard isTestFile, let file = try? policy.readFile(at: path, maximumBytes: 64 * 1_024) else { return false }
            return !String(decoding: file.data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        }
        guard !misplaced.isEmpty else { return "" }
        return "\n\nHint: these test files are under Sources/, so SwiftPM compiles them into an app or library target, where XCTest tests do not work:\n"
            + misplaced.prefix(4).map { "- " + $0 }.joined(separator: "\n")
            + "\nEmpty each one with write_file (content \"\") and keep the tests only in Tests/<Target>Tests/."
    }
}
