import Darwin
import Foundation

/// Full access must protect the project from inadvertent bulk deletion.
///
/// A terminal command that would remove the project folder (or a folder above
/// it), its Git data, LLMmini's `.llmini` folder, or every source file of a
/// top-level source folder runs only when the user approved that very command
/// in its sheet. Where the access mode runs commands without asking, the
/// command is refused before it starts and nothing new is asked: the refusal
/// says why and how to change or delete single files instead.
///
/// The command is read the way `TerminalVerificationClassifier` reads it — a
/// classifier, not a shell — and only `rm`, `git rm` and an unfiltered
/// `find … -delete` are judged. Globs, braces, `cd`, `$PWD` and `~` are
/// followed; a word it cannot resolve (another variable, a command
/// substitution) is left alone.
enum TerminalProjectGuard {
    enum Target: Equatable, Sendable {
        case projectFolder
        case gitData
        case appData
        case sourceFolder(String)

        var description: String {
            switch self {
            case .projectFolder: "the project folder itself"
            case .gitData: "the project's Git repository (.git) and its whole history"
            case .appData: "LLMmini's project data folder .llmini"
            case .sourceFolder(let name): "every source file of \(name), which the build compiles"
            }
        }
    }

    static func refusal(_ target: Target) -> AgentRuntime.ToolOutcome {
        AgentRuntime.ToolOutcome(
            kind: .policyRejected,
            payload: "Not run: this command would delete \(target.description). In this access mode a command that wipes the project, its Git history or a whole source folder is not run, because nothing could bring them back. Change files with edit_file or write_file, or delete one file at a time with rm and that file's path. If the task really needs this removal, say so in your final answer; the user can run it.",
            error: .policyRejected("the command would delete \(target.description)")
        )
    }

    /// What `command`, started in `workingDirectory` (project-relative; nil is
    /// the root), would remove of the project; nil for anything else.
    static func danger(in command: String, root: URL, workingDirectory: String?,
                       home: String = NSHomeDirectory(),
                       configuration: AgentHarnessConfiguration.Tools.ProjectGuard) -> Target? {
        guard configuration.enabled else { return nil }
        let project = ProjectTerminalPolicy.canonicalPath(root)
        var cwd: String? = workingDirectory.map { root.appendingPathComponent($0).path } ?? root.path
        for words in simpleCommands(in: command) {
            var rest = words[...]
            while let first = rest.first, wrappers.contains(first.literal) || isAssignment(first.literal) {
                rest = rest.dropFirst()
                while let option = rest.first, option.literal.hasPrefix("-") { rest = rest.dropFirst() }
            }
            guard let program = rest.first.map({ ($0.literal as NSString).lastPathComponent }) else { continue }
            let arguments = Array(rest.dropFirst()).flatMap(braceExpanded)
            let removal: Removal?
            // `git -C dir` moves only that command.
            var commandDirectory = cwd
            switch program {
            case "cd", "pushd":
                cwd = changedDirectory(arguments.first { !$0.literal.hasPrefix("-") || $0.literal == "-" },
                                       from: cwd, home: home)
                continue
            case "rm":
                removal = rmRemoval(arguments)
            case "git":
                removal = gitRemoval(arguments, cwd: &commandDirectory, home: home)
            case "find":
                removal = findRemoval(arguments)
            default:
                continue
            }
            guard let removal, let directory = commandDirectory else { continue }
            if let target = judge(removal, cwd: directory, home: home, project: project, configuration: configuration) {
                return target
            }
        }
        return nil
    }

    // MARK: - Reading the command

    private static let wrappers: Set<String> = ["sudo", "command", "builtin", "exec", "env", "nice", "nohup",
                                                "time", "caffeinate", "noglob"]

    /// One word: the text as the shell passes it, and the same as a glob
    /// pattern in which quoted `*`, `?`, `[` and braces are escaped.
    struct Word: Equatable, Sendable {
        var literal = ""
        var pattern = ""
        var globs = false
        var braces = false
    }

    /// The words of each simple command. Quotes and backslashes are honoured;
    /// `;`, `&`, `|` and line breaks end a command, and so do `(`, `)`, `{`
    /// and `}` when they stand alone, never inside a word (`Sources/{A,B}`).
    static func simpleCommands(in line: String) -> [[Word]] {
        let characters = Array(line)
        var commands: [[Word]] = [], words: [Word] = [], word = Word(), hasWord = false
        var quote: Character?, escaped = false
        func endWord() { if hasWord { words.append(word) }; word = Word(); hasWord = false }
        func endCommand() { endWord(); if !words.isEmpty { commands.append(words) }; words = [] }
        func append(_ character: Character, quoted: Bool) {
            word.literal.append(character)
            if quoted, "*?[]{}\\".contains(character) { word.pattern.append("\\") }
            word.pattern.append(character)
            if !quoted, "*?[".contains(character) { word.globs = true }
            if !quoted, character == "{" { word.braces = true }
            hasWord = true
        }
        for (index, character) in characters.enumerated() {
            if escaped { append(character, quoted: true); escaped = false; continue }
            if let open = quote {
                if character == open { quote = nil }
                else if character == "\\", open == "\"" { escaped = true }
                else { append(character, quoted: true) }
                continue
            }
            switch character {
            case "\\": escaped = true
            case "'", "\"": quote = character; hasWord = true
            case " ", "\t": endWord()
            case "\n", ";", "&", "|": endCommand()
            case "(", ")", "}":
                if hasWord { append(character, quoted: false) } else { endCommand() }
            case "{":
                // A group opens with `{` and a blank; `{a,b}` is a brace expansion.
                let next = index + 1 < characters.count ? characters[index + 1] : " "
                if !hasWord, next == " " || next == "\t" || next == "\n" { endCommand() }
                else { append(character, quoted: false) }
            default: append(character, quoted: false)
            }
        }
        endCommand()
        return commands
    }

    private static func isAssignment(_ word: String) -> Bool {
        guard let equals = word.firstIndex(of: "="), equals != word.startIndex else { return false }
        return word[..<equals].allSatisfy { $0.isLetter || $0.isNumber || $0 == "_" }
    }

    /// `a{b,c}d` as `abd` and `acd`; braces without a comma, and `${…}`,
    /// stay as they are.
    private static func braceExpanded(_ word: Word) -> [Word] {
        guard word.braces else { return [word] }
        let characters = Array(word.pattern)
        var start: Int?, escaped = false
        for (index, character) in characters.enumerated() {
            if escaped { escaped = false }
            else if character == "\\" { escaped = true }
            else if character == "{", index == 0 || characters[index - 1] != "$" { start = index; break }
        }
        guard let start else { return [word] }
        var end: Int?, depth = 0
        escaped = false
        for index in (start + 1)..<characters.count {
            let character = characters[index]
            if escaped { escaped = false; continue }
            if character == "\\" { escaped = true; continue }
            if character == "{" { depth += 1 }
            if character == "}" {
                if depth == 0 { end = index; break }
                depth -= 1
            }
        }
        guard let end else { return [word] }
        var parts: [String] = [], part = ""
        depth = 0; escaped = false
        for character in characters[(start + 1)..<end] {
            if escaped { part.append(character); escaped = false; continue }
            if character == "\\" { part.append(character); escaped = true; continue }
            if character == "{" { depth += 1 }
            if character == "}" { depth -= 1 }
            if character == ",", depth == 0 { parts.append(part); part = ""; continue }
            part.append(character)
        }
        parts.append(part)
        guard parts.count > 1 else { return [word] }
        let head = String(characters[..<start]), tail = String(characters[(end + 1)...])
        return parts.flatMap { part in
            braceExpanded(Word(literal: unescaped(head + part + tail), pattern: head + part + tail,
                               globs: word.globs, braces: true))
        }
    }

    private static func unescaped(_ pattern: String) -> String {
        var result = "", escaped = false
        for character in pattern {
            if escaped { result.append(character); escaped = false }
            else if character == "\\" { escaped = true }
            else { result.append(character) }
        }
        return result
    }

    /// `$PWD`, `$(pwd)`, `$HOME` and a leading `~` written out; nil when the
    /// word still holds a variable or substitution that cannot be known here.
    private static func expanded(_ word: Word, cwd: String, home: String) -> Word? {
        var result = word
        func replace(_ token: String, with value: String) {
            result.literal = result.literal.replacingOccurrences(of: token, with: value)
            result.pattern = result.pattern.replacingOccurrences(of: token, with: escapedForPattern(value))
        }
        for token in ["$(pwd)", "`pwd`", "${PWD}", "$PWD"] { replace(token, with: cwd) }
        for token in ["${HOME}", "$HOME"] { replace(token, with: home) }
        if result.literal == "~" || result.literal.hasPrefix("~/") {
            result.literal = home + result.literal.dropFirst()
            result.pattern = escapedForPattern(home) + result.pattern.dropFirst()
        }
        guard !result.literal.contains("$"), !result.literal.contains("`") else { return nil }
        return result
    }

    private static func escapedForPattern(_ text: String) -> String {
        text.reduce(into: "") { result, character in
            if "*?[]{}\\".contains(character) { result.append("\\") }
            result.append(character)
        }
    }

    private static func changedDirectory(_ word: Word?, from cwd: String?, home: String) -> String? {
        guard let word else { return home }
        guard word.literal != "-", let cwd, let resolved = expanded(word, cwd: cwd, home: home), !resolved.globs
        else { return nil }
        let path = resolved.literal.hasPrefix("/") ? resolved.literal : cwd + "/" + resolved.literal
        return URL(fileURLWithPath: path).standardizedFileURL.path
    }

    // MARK: - Removals

    struct Removal: Sendable {
        var operands: [Word]
        var recursive: Bool
    }

    private static func rmRemoval(_ arguments: [Word]) -> Removal? {
        var removal = Removal(operands: [], recursive: false), optionsEnded = false
        for word in arguments {
            if !optionsEnded, word.literal == "--" { optionsEnded = true; continue }
            if !optionsEnded, word.literal.hasPrefix("--") {
                if word.literal == "--recursive" { removal.recursive = true }
                continue
            }
            // BSD rm stops reading options at the first operand; GNU rm does
            // not. An option after an operand is read as an option here.
            if !optionsEnded, word.literal.hasPrefix("-"), word.literal.count > 1 {
                if word.literal.contains("r") || word.literal.contains("R") { removal.recursive = true }
                continue
            }
            removal.operands.append(word)
        }
        return removal.operands.isEmpty ? nil : removal
    }

    private static func gitRemoval(_ arguments: [Word], cwd: inout String?, home: String) -> Removal? {
        var index = 0
        while index < arguments.count, arguments[index].literal.hasPrefix("-") {
            let option = arguments[index].literal
            if option == "-C", index + 1 < arguments.count {
                cwd = changedDirectory(arguments[index + 1], from: cwd, home: home)
                index += 2
            } else if option == "-c", index + 1 < arguments.count {
                index += 2
            } else { index += 1 }
        }
        guard index < arguments.count, arguments[index].literal == "rm" else { return nil }
        var removal = Removal(operands: [], recursive: false), optionsEnded = false
        for word in arguments[(index + 1)...] {
            if !optionsEnded, word.literal == "--" { optionsEnded = true; continue }
            if !optionsEnded, word.literal.hasPrefix("-") {
                // The index alone, or a rehearsal: nothing leaves the folder.
                if ["--cached", "-n", "--dry-run"].contains(word.literal) { return nil }
                if word.literal == "-r" || (!word.literal.hasPrefix("--") && word.literal.contains("r")) { removal.recursive = true }
                continue
            }
            removal.operands.append(word)
        }
        return removal.operands.isEmpty ? nil : removal
    }

    /// `find X -delete` (or `-exec rm`) without a test that picks files
    /// removes X and everything below it; with a test it is selective.
    private static func findRemoval(_ arguments: [Word]) -> Removal? {
        var index = 0
        while index < arguments.count, ["-H", "-L", "-P", "-E", "-X", "-x", "-d", "-s"].contains(arguments[index].literal) {
            index += 1
        }
        var paths: [Word] = []
        while index < arguments.count, !arguments[index].literal.hasPrefix("-"),
              arguments[index].literal != "(", arguments[index].literal != "!" {
            paths.append(arguments[index]); index += 1
        }
        let expression = arguments[index...].map(\.literal)
        let deletes = expression.contains("-delete") || zip(expression, expression.dropFirst()).contains {
            ["-exec", "-execdir", "-ok"].contains($0.0) && ($0.1 as NSString).lastPathComponent == "rm"
        }
        let selective = ["-name", "-iname", "-path", "-ipath", "-wholename", "-regex", "-iregex", "-type", "-newer",
                         "-mtime", "-mmin", "-atime", "-ctime", "-size", "-empty", "-user", "-group", "-perm",
                         "-lname", "-links", "-inum", "-samefile"]
        guard deletes, !expression.contains(where: selective.contains) else { return nil }
        return Removal(operands: paths.isEmpty ? [Word(literal: ".", pattern: ".")] : paths, recursive: true)
    }

    // MARK: - Judging

    private struct Removed {
        /// From the project root; empty for the root itself.
        let components: [String]
        let isDirectory: Bool
        /// Named on its own, not by a glob: a single file stays allowed.
        let named: Bool
    }

    private static func judge(_ removal: Removal, cwd: String, home: String, project: String,
                              configuration: AgentHarnessConfiguration.Tools.ProjectGuard) -> Target? {
        var removed: [Removed] = []
        for operand in removal.operands {
            guard let word = expanded(operand, cwd: cwd, home: home) else { continue }
            let paths: [String]
            if word.globs {
                guard let matches = globbed(word.pattern, cwd: cwd, limit: configuration.maximumScannedEntries)
                else { continue }
                paths = matches
            } else {
                var path = word.literal.hasPrefix("/") ? word.literal : cwd + "/" + word.literal
                while path.count > 1, path.hasSuffix("/") { path.removeLast() }
                paths = [path]
            }
            for path in paths {
                guard let real = ProjectTerminalPolicy.realLocation(of: URL(fileURLWithPath: path)) else { continue }
                if real == project || real == "/" || project.hasPrefix(real + "/") { return .projectFolder }
                guard real.hasPrefix(project + "/") else { continue }
                var status = stat()
                let isDirectory = lstat(real, &status) == 0 && status.st_mode & S_IFMT == S_IFDIR
                removed.append(Removed(components: real.dropFirst(project.count + 1).split(separator: "/").map(String.init),
                                       isDirectory: isDirectory, named: !word.globs))
            }
        }
        let output = Set(configuration.outputFolderNames.map(ProtectedWorkspacePaths.canonicalName))
        for entry in removed {
            guard let first = entry.components.first else { continue }
            let name = ProtectedWorkspacePaths.canonicalName(first)
            if name == ".git" {
                if entry.components.count == 1 { return .gitData }
                if entry.components.count == 2, removal.recursive,
                   ["objects", "refs"].contains(ProtectedWorkspacePaths.canonicalName(entry.components[1])) { return .gitData }
                continue
            }
            if name == ".llmini" {
                if entry.components.count == 1 || (!entry.named && removal.recursive) { return .appData }
                continue
            }
            // Sources and Tests themselves; a scratch folder the run made
            // (Tools) or a backup (Sources.bak) is not what the build uses.
            guard !output.contains(name), entry.components.count == 1, entry.isDirectory, removal.recursive,
                  ["sources", "tests"].contains(name),
                  sourceFiles(under: first, project: project, configuration: configuration, stopAtFirst: true)?.isEmpty == false
            else { continue }
            return .sourceFolder(first)
        }
        // A target the build uses, taken whole, emptied by a glob, or through
        // a folder above it. A template target the manifest no longer names
        // may go; a file named on its own is a single file and stays allowed.
        let targets = buildTargetFolders(project: project)
        let covering = removed.filter { entry in
            guard let first = entry.components.first,
                  ![".git", ".llmini"].contains(ProtectedWorkspacePaths.canonicalName(first)) else { return false }
            return entry.isDirectory ? removal.recursive : !entry.named
        }.map { $0.components.joined(separator: "/") }
        func folds(_ path: String) -> String { path.split(separator: "/").map { ProtectedWorkspacePaths.canonicalName(String($0)) }.joined(separator: "/") }
        for target in targets {
            let key = folds(target)
            guard covering.contains(where: { removedPath in
                let removedKey = folds(removedPath)
                return removedKey == key || removedKey.hasPrefix(key + "/") || key.hasPrefix(removedKey + "/")
            }), let files = sourceFiles(under: target, project: project, configuration: configuration, stopAtFirst: false),
                  !files.isEmpty else { continue }
            if files.allSatisfy({ file in covering.contains { folds(file) == folds($0) || folds(file).hasPrefix(folds($0) + "/") } }) {
                return .sourceFolder(target)
            }
        }
        return nil
    }

    /// The folders the build compiles: each target's folder in Package.swift
    /// (`Sources/<name>`, `Tests/<name>`, or its `path:`). Without a manifest,
    /// the folders SwiftPM's layout would take, under Sources and Tests.
    static func buildTargetFolders(project: String) -> [String] {
        let manifest = URL(fileURLWithPath: project).appendingPathComponent("Package.swift")
        guard let text = try? String(contentsOf: manifest, encoding: .utf8) else {
            return ["Sources", "Tests"].flatMap { top in
                ((try? FileManager.default.contentsOfDirectory(atPath: project + "/" + top)) ?? []).sorted().map { top + "/" + $0 }
            }
        }
        var folders = ProjectCommandDiagnosticHints.manifestTargets(text).filter { !$0.hasCustomPath }
            .map { ($0.isTest ? "Tests/" : "Sources/") + $0.name }
        let path = try! NSRegularExpression(pattern: #"\bpath\s*:\s*"([^"]+)""#)
        for match in path.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
            guard let range = Range(match.range(at: 1), in: text) else { continue }
            let value = URL(fileURLWithPath: String(text[range]), relativeTo: URL(fileURLWithPath: project + "/"))
                .standardizedFileURL.path
            guard value.hasPrefix(project + "/") else { continue }
            folders.append(String(value.dropFirst(project.count + 1)))
        }
        return folders
    }

    /// The source files below a top-level folder, from the project root; nil
    /// when the folder holds more entries than the bound lets one look at.
    private static func sourceFiles(under folder: String, project: String,
                                    configuration: AgentHarnessConfiguration.Tools.ProjectGuard,
                                    stopAtFirst: Bool) -> [String]? {
        let base = URL(fileURLWithPath: project).appendingPathComponent(folder)
        guard let enumerator = FileManager.default.enumerator(at: base, includingPropertiesForKeys: [.isRegularFileKey],
                                                              options: [], errorHandler: { _, _ in true })
        else { return nil }
        let extensions = Set(configuration.sourceExtensions.map { $0.lowercased() })
        var files: [String] = [], seen = 0
        for case let url as URL in enumerator {
            seen += 1
            guard seen <= configuration.maximumScannedEntries else { return nil }
            guard extensions.contains(url.pathExtension.lowercased()), url.path.hasPrefix(base.path + "/"),
                  (try? url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true else { continue }
            files.append(folder + "/" + url.path.dropFirst(base.path.count + 1))
            if stopAtFirst { return files }
        }
        return files
    }

    /// The paths a glob names, as zsh expands it (a leading dot is matched
    /// only by a dot; `**` is any depth); nil past the bound.
    private static func globbed(_ pattern: String, cwd: String, limit: Int) -> [String]? {
        let absolute = pattern.hasPrefix("/") ? pattern : escapedForPattern(cwd) + "/" + pattern
        var current = ["/"], visited = 0
        func join(_ directory: String, _ name: String) -> String { directory == "/" ? "/" + name : directory + "/" + name }
        for component in absolute.split(separator: "/").map(String.init) {
            var next: [String] = []
            if component == "**" {
                // Any depth, as zsh's `**/` goes: not into hidden folders.
                for directory in current {
                    var found = [directory]
                    guard let enumerator = FileManager.default.enumerator(atPath: directory) else { continue }
                    while let relative = enumerator.nextObject() as? String {
                        visited += 1
                        guard visited <= limit else { return nil }
                        let path = join(directory, relative)
                        var status = stat()
                        guard lstat(path, &status) == 0, status.st_mode & S_IFMT == S_IFDIR else { continue }
                        if (relative as NSString).lastPathComponent.hasPrefix(".") { enumerator.skipDescendants(); continue }
                        found.append(path)
                    }
                    next += found.sorted()
                }
            } else if component.contains(where: { "*?[".contains($0) }) {
                for directory in current {
                    let names = (try? FileManager.default.contentsOfDirectory(atPath: directory)) ?? []
                    visited += names.count
                    guard visited <= limit else { return nil }
                    for name in names.sorted() where fnmatch(component, name, FNM_PERIOD) == 0 {
                        next.append(join(directory, name))
                    }
                }
            } else {
                next = current.map { join($0, unescaped(component)) }
            }
            current = next
            if current.isEmpty { return [] }
        }
        return current
    }
}
