import CryptoKit
import Foundation
import MLXLMCommon

/// The fingerprint of one Agent step (harness spec 5.1): what was asked, what came
/// back, which errors it reported and what the model said. Pure functions over a
/// call and its result; the run's monitor keeps the history and decides.
///
/// Keys are digests of normalized text, so two calls that differ only in spacing,
/// a `./` prefix or a timeout are the same action, and two outputs that differ only
/// in a duration, a time of day, a process number or a temporary path are the same
/// observation. Nothing here knows the task: the rules are about tools and output.
enum AgentStepFingerprint {
    /// SHA-1 as the spec names it; a digest for equality, never for security.
    static func digest(_ text: String) -> String {
        Insecure.SHA1.hash(data: Data(text.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    // MARK: action_key

    /// Arguments that change how long a call may take, not what it does.
    static let ignoredArguments: Set<String> = ["timeout_seconds", "timeout", "timeout_ms"]
    /// Arguments that name a workspace path.
    static let pathArguments: Set<String> = ["path", "paths", "file", "file_path", "directory", "cwd", "working_directory"]

    /// `tool + canonical_json(args)`: keys sorted, paths normalized, command
    /// whitespace collapsed, timeouts ignored.
    static func actionKey(name: String, arguments: [String: JSONValue], root: String? = nil) -> String {
        let canonicalName = name.hasPrefix("functions.") ? String(name.dropFirst("functions.".count)) : name
        let body = arguments.keys.sorted().filter { !ignoredArguments.contains($0) }.map { key -> String in
            let value = arguments[key] ?? .null
            let normalized: JSONValue
            if pathArguments.contains(key) { normalized = normalizedPaths(value, root: root) }
            else if key == "command" || key == "cmd", case .string(let command) = value { normalized = .string(normalizedCommand(command)) }
            else { normalized = value }
            return String(reflecting: key) + ":" + canonical(normalized)
        }.joined(separator: ",")
        return canonicalName + "|" + digest("{" + body + "}")
    }

    static func normalizedPath(_ path: String, root: String? = nil) -> String {
        var value = path.trimmingCharacters(in: .whitespacesAndNewlines)
        if let root, !root.isEmpty {
            let prefix = root.hasSuffix("/") ? root : root + "/"
            if value == root || value == prefix { return "." }
            if value.hasPrefix(prefix) { value.removeFirst(prefix.count) }
        }
        while value.contains("//") { value = value.replacingOccurrences(of: "//", with: "/") }
        while value.hasPrefix("./") { value.removeFirst(2) }
        while value.count > 1, value.hasSuffix("/") { value.removeLast() }
        return value.isEmpty ? "." : value
    }

    private static func normalizedPaths(_ value: JSONValue, root: String?) -> JSONValue {
        switch value {
        case .string(let path): return .string(normalizedPath(path, root: root))
        case .array(let items): return .array(items.map { normalizedPaths($0, root: root) })
        default: return value
        }
    }

    static func collapsedWhitespace(_ text: String) -> String {
        text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
    }

    /// A command with its spacing normalized only where the shell ignores it: runs
    /// of blanks outside quotes collapse; quoted text and here-documents (code
    /// written through the terminal) stay exactly as they are.
    static func normalizedCommand(_ command: String) -> String {
        let trimmed = command.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.contains("<<") { return trimmed }
        var result = ""
        var quote: Character?
        var escaped = false
        var pendingBlank = false
        for character in trimmed {
            if escaped { result.append(character); escaped = false; continue }
            if character == "\\", quote != "'" { if pendingBlank { result.append(" "); pendingBlank = false }; result.append(character); escaped = true; continue }
            if let open = quote {
                result.append(character)
                if character == open { quote = nil }
                continue
            }
            if character == " " || character == "\t" { pendingBlank = true; continue }
            if pendingBlank { result.append(" "); pendingBlank = false }
            if character == "'" || character == "\"" { quote = character }
            result.append(character)
        }
        return result
    }

    private static func canonical(_ value: JSONValue) -> String {
        switch value {
        case .null: return "null"
        case .bool(let flag): return flag ? "true" : "false"
        case .int(let number): return String(number)
        case .double(let number):
            return number.rounded() == number && abs(number) < 1e15 ? String(Int64(number)) : String(number)
        case .string(let text): return String(reflecting: text)
        case .array(let items): return "[" + items.map(canonical).joined(separator: ",") + "]"
        case .object(let object):
            return "{" + object.keys.sorted().map { String(reflecting: $0) + ":" + canonical(object[$0] ?? .null) }
                .joined(separator: ",") + "}"
        }
    }

    // MARK: obs_key

    private static let volatilePatterns: [(NSRegularExpression, String)] = [
        // Dates and times of day.
        (#"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"#, "<time>"),
        (#"\b\d{1,2}:\d{2}:\d{2}[.,]\d+\b"#, "<time>"),
        // Durations with a unit: "(0.94 sec)", "12.3s", "41 ms", "after 0.001 seconds".
        (#"\b\d+(?:\.\d+)?\s*(?:ms|msec|s|sec|secs|second|seconds)\b"#, "<duration>"),
        // XCTest's "in 0.019 (0.020) seconds" (the unit stands after the second number).
        (#"\bin \d+\.\d+ \(\d+\.\d+\) seconds"#, "in <duration>"),
        // Memory addresses, UUIDs, process numbers ("xcodebuild[4:5]", "(process 6)").
        (#"\b0x[0-9a-fA-F]{6,}\b"#, "<address>"),
        (#"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"#, "<uuid>"),
        (#"(?<=[A-Za-z_])\[\d+:\d+\]"#, "[<pid>]"),
        (#"\((process|pid) \d+\)"#, "($1 <pid>)"),
        (#"\bpid[ =:]\s?\d+\b"#, "pid <pid>"),
        // Temporary folders, as a path's start only.
        (#"(?<![\w./-])(?:/private)?/(?:tmp|var/folders)/[^\s'\"):]+"#, "<tmp>"),
        // SwiftPM progress rows: "[12 / 34] Compiling …".
        (#"(?m)^\[\s*\d+\s*/\s*\d+\s*\][^\n]*\n?"#, ""),
    ].map { (try! NSRegularExpression(pattern: $0.0), $0.1) }

    /// The output with the parts that change from run to run removed. The
    /// project's own folder is named once, so its paths are never taken for temporary ones.
    static func normalizedObservation(_ output: String, root: String? = nil) -> String {
        var text = output
        if let root, root.count > 1 { text = text.replacingOccurrences(of: root.hasSuffix("/") ? root : root + "/", with: "<root>/") }
        for (expression, template) in volatilePatterns {
            text = expression.stringByReplacingMatches(in: text, range: NSRange(text.startIndex..., in: text), withTemplate: template)
        }
        return collapsedWhitespace(text)
    }

    static func observationKey(_ output: String, root: String? = nil) -> String { digest(normalizedObservation(output, root: root)) }

    // MARK: err_sig

    struct ErrorSignature: Codable, Hashable, Sendable {
        enum Kind: String, Codable, Sendable { case build, test }
        let kind: Kind
        /// Sorted, unique. A compiler error is `file: message` (the line moves when
        /// the file is edited above it); a failing test is its name.
        let items: [String]
    }

    private static let compilerLine = try! NSRegularExpression(
        pattern: #"^\s*-?\s*(.+?\.[A-Za-z0-9]+):(\d+):(?:(\d+):)?\s*(?:error:\s*)?(.+)$"#)

    /// The errors a build or test run reported, from the app's own digest of the
    /// output (the "Build failed: …" report, the failed-test list) or the raw log.
    /// Nil when the result is not a failed check.
    static func errorSignature(kind: ErrorSignature.Kind, output: String, root: String? = nil) -> ErrorSignature? {
        var items = Set<String>()
        if let report = TestFailureDigest.report(in: output) {
            // The failing test's name: not its values, and not its assertion's line,
            // which moves with every edit of the test file.
            for failure in report.failures { items.insert("test: " + failure.name) }
            if report.crashed {
                items.insert("crash: " + normalizedObservation(report.crashLine ?? "test process crashed").prefix(160))
            }
        }
        // A `swift test` result keeps the list of failed tests, not the runner's
        // lines (spec 6.6): the list names the same tests.
        let listed = TestFailureDigest.listed(in: output)
        for failure in listed.failures { items.insert("test: " + failure.name) }
        if listed.crashed, !items.contains(where: { $0.hasPrefix("crash: ") }) {
            items.insert("crash: " + normalizedObservation(listed.crashLine ?? "test process crashed").prefix(160))
        }
        let lines = output.components(separatedBy: "\n")
        // The app's build report names each error once, with "error:" since
        // spec 6.6 and without it in the reports recorded before; the raw
        // compiler output says "error:" on each. The source line under an error
        // is not one, and notes and warnings are not errors.
        let reportStart = lines.firstIndex { $0.hasPrefix("Build failed: ") }
        // How often each error appears: fixing one of three identical errors is progress.
        var counts: [String: Int] = [:]
        var order: [String] = []
        var lastGroup: String?
        for (index, line) in lines.enumerated() {
            let afterReport = reportStart.map { index > $0 } ?? false
            if afterReport, let group = lastGroup, line.hasPrefix("…and "), line.contains(" more like this"),
               let number = Int(line.dropFirst("…and ".count).prefix { $0.isNumber }) {
                counts[group, default: 0] += number
                continue
            }
            // In the report, an error line starts with its place; the source line and
            // the caret under it (spec 6.6) are not errors.
            let inReport = afterReport
                && line.range(of: #"^[^\s].*?\.[A-Za-z0-9]+:\d+:\d+: "#, options: .regularExpression) != nil
            guard inReport || line.contains(": error: ") || line.contains(": error:") else { continue }
            if line.contains(": error: -[") { continue } // an XCTest assertion, already a failing test
            guard let match = compilerLine.firstMatch(in: line, range: NSRange(line.startIndex..., in: line)),
                  let file = Range(match.range(at: 1), in: line).map({ String(line[$0]) }),
                  let message = Range(match.range(at: 4), in: line).map({ String(line[$0]) }) else { continue }
            if message.hasPrefix("warning:") || message.hasPrefix("note:") { continue }
            let key = "error: " + shortPath(file, root: root) + ": " + collapsedWhitespace(message).prefix(240)
            if counts[key] == nil { order.append(key) }
            counts[key, default: 0] += 1
            lastGroup = key
        }
        for key in order { items.insert((counts[key] ?? 1) > 1 ? key + " (×\(counts[key] ?? 1))" : key) }
        guard !items.isEmpty else { return nil }
        return ErrorSignature(kind: kind, items: items.sorted())
    }

    /// A project-relative path when the root is known; otherwise the path from its
    /// first conventional source folder, or its last two components.
    static func shortPath(_ path: String, root: String?) -> String {
        let normalized = normalizedPath(path, root: root)
        guard normalized.hasPrefix("/") else { return normalized }
        let components = normalized.split(separator: "/").map(String.init)
        if let start = components.firstIndex(where: { ["Sources", "Tests", "Package.swift", "src", "tests"].contains($0) }) {
            return components[start...].joined(separator: "/")
        }
        return components.suffix(2).joined(separator: "/")
    }

    // MARK: text_key

    /// What the model said and asked for, without its reasoning.
    static func textKey(answer: String, actionKeys: [String]) -> String {
        digest(collapsedWhitespace(answer) + "\u{1F}" + actionKeys.joined(separator: "\u{1F}"))
    }
}
