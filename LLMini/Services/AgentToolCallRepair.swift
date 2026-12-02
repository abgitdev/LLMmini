import Foundation
import MLXLMCommon

/// Repairs a tool call the model got slightly wrong instead of spending a whole
/// model pass on an error.
///
/// Local models may use names and argument keys learned from other tool
/// harnesses. Normalize those structural differences before dispatch so the
/// model does not need another generation pass to correct them.
///
/// Two rules bound what may be repaired:
///
/// * **Names, argument keys, and structural anchor normalization only.** A
///   path, a range, a query or a mutation payload is never rewritten, so a
///   repair cannot retarget an operation. `replace_file_lines` endpoint
///   anchors are the one value-level exception: when a model copies the whole
///   previously read range into `expected_first_line`, its first and last
///   physical lines are the exact endpoint anchors the tool already requires.
/// * **Permission is resolved after repair**, from the canonical name. A repair
///   therefore cannot reach a capability the original call did not name, and
///   every approval still happens exactly as it would have.
enum AgentToolCallRepairPolicy {
    struct Repair: Equatable, Sendable {
        let call: ToolCall
        /// Appended to the observation so the model learns the canonical form
        /// rather than repeating the same mistake with a different argument.
        let note: String?
    }

    /// Names other harnesses use for tools this one also has. Only entries whose
    /// arguments map without loss appear here; a shell-string tool such as
    /// `shell_command` from another harness deliberately does not, because this app's
    /// `run_command` takes an argv allowlist and silently accepting a command
    /// string would fail in a way the model could not diagnose.
    static let nameAliases: [String: String] = [
        "read_file_lines": "read_file",
        "read_file_chars": "read_file",
        "readFileLines": "read_file",
        "view_file": "read_file",
        "list_dir": "list_files",
        "listDir": "list_files",
        "list_directory": "list_files",
        "search_file_line": "search_code",
        "searchFileLine": "search_code",
        "search_files": "search_code",
        "grep_search": "search_code",
        "replace_file": "write_file",
        "create_file": "write_file",
        "replaceFileLines": "replace_file_lines",
        "edit_file_tool": "edit_file",
        "str_replace": "edit_file",
        "str_replace_editor": "edit_file",
        // Shell-string names map only onto the terminal, which takes a whole
        // command line; never onto the argv-only run_command.
        "bash": "terminal",
        "shell": "terminal",
        "shell_command": "terminal",
        "run_shell_command": "terminal",
        "execute_command": "terminal",
        "run_terminal_cmd": "terminal",
        "run_terminal_command": "terminal",
    ]

    /// Argument keys, per canonical tool name.
    static let argumentAliases: [String: [String: String]] = [
        // Ornith's app run sent "timeout" twice and was refused twice.
        "terminal": [
            "timeout": "timeout_seconds",
            "timeoutSeconds": "timeout_seconds",
            "timeout_secs": "timeout_seconds",
            "cmd": "command",
            "command_line": "command",
            "workdir": "cwd",
            "working_directory": "cwd",
            "workingDirectory": "cwd",
            "directory": "cwd",
        ],
        "read_file": [
            "file_path": "path",
            "filePath": "path",
            "lines_to_read": "line_count",
            "linesToRead": "line_count",
            "num_lines": "line_count",
            "limit": "line_count",
            "startLine": "start_line",
            "start": "start_line",
            "offset": "start_line",
        ],
        "list_files": [
            "directory": "path",
            "dir": "path",
            "relativePath": "path",
            "max_depth": "depth",
        ],
        "search_code": [
            "search_term": "query",
            "searchTerm": "query",
            "pattern": "query",
            "regex": "query",
            "file_pattern": "glob",
        ],
        "write_file": [
            "file_path": "path",
            "relativePath": "path",
            "new_content": "content",
            "newContent": "content",
            "text": "content",
        ],
        "edit_file": [
            "file_path": "path",
            "relativePath": "path",
            "old_str": "old_string",
            "oldString": "old_string",
            "new_str": "new_string",
            "newString": "new_string",
        ],
        "replace_file_lines": [
            "file_path": "path",
            "relativePath": "path",
            "startLine": "start_line",
            "start_line_inclusive": "start_line",
            "new_content": "new_text",
            "newText": "new_text",
            "lines": "new_text",
            "expectedFirstLine": "expected_first_line",
            "expectedLastLine": "expected_last_line",
        ],
    ]

    /// Half-open end lines from an external `replaceFileLines` call. Converted
    /// rather than aliased, because the value itself differs by one.
    static let exclusiveEndLineKeys = ["end_line_exclusive", "endLineExclusive"]

    static func repaired(_ call: ToolCall) -> Repair {
        var notes: [String] = []
        var name = call.function.name
        if let canonical = nameAliases[name] {
            notes.append("`\(name)` is not a tool here; used `\(canonical)`.")
            name = canonical
        }

        var arguments = call.function.arguments
        if let aliases = argumentAliases[name] {
            for (wrong, right) in aliases {
                guard let value = arguments[wrong] else { continue }
                // A correctly named argument always wins over an alias.
                if arguments[right] == nil {
                    arguments[right] = value
                    notes.append("`\(wrong)` was read as `\(right)`.")
                } else {
                    notes.append(
                        "`\(wrong)` was dropped; `\(right)` was already given."
                    )
                }
                arguments.removeValue(forKey: wrong)
            }
        }

        if name == TerminalToolbox.toolName,
           case .string(let text)? = arguments["timeout_seconds"],
           let seconds = Int(text.trimmingCharacters(in: .whitespaces)) {
            arguments["timeout_seconds"] = .int(seconds)
            notes.append("`timeout_seconds` \"\(text)\" was read as the number \(seconds).")
        }

        // ornith-3 script sent {"kind": "script", "arguments":
        // ["build.sh"]} and {"kind": "workspace_executable", "arguments":
        // ["dist/hello"]} without path, and each was refused. When path is
        // missing and the first argument names the file to run, it is the path.
        if name == WorkspaceCommandToolbox.toolName, arguments["path"] == nil,
           let kind = arguments["kind"]?.asString(), kind == "script" || kind == "workspace_executable",
           case .array(let values)? = arguments["arguments"],
           case .string(let first)? = values.first {
            let candidate = first.trimmingCharacters(in: .whitespaces)
            let looksLikeFile = !candidate.isEmpty && !candidate.hasPrefix("-") && !candidate.hasPrefix("/")
                && (kind == "workspace_executable" || candidate.hasSuffix(".sh") || candidate.hasSuffix(".command"))
            if looksLikeFile {
                arguments["path"] = .string(candidate)
                arguments["arguments"] = .array(Array(values.dropFirst()))
                notes.append("the first argument `\(candidate)` was read as `path`.")
            }
        }

        // ornith-2 app sent scheme with a Swift package build and
        // was refused. These fields exist only for Xcode projects; a package
        // build has no use for them, so dropping them loses nothing.
        if name == WorkspaceCommandToolbox.toolName, arguments["kind"]?.asString() == "swift" {
            for key in ["scheme", "destination", "container"] where arguments[key] != nil {
                arguments.removeValue(forKey: key)
                notes.append("`\(key)` belongs to Xcode projects and was dropped for this Swift package command.")
            }
        }

        if name == "replace_file_lines" {
            for key in exclusiveEndLineKeys {
                guard let value = arguments[key] else { continue }
                arguments.removeValue(forKey: key)
                if arguments["end_line"] == nil, let exclusive = value.asInt() {
                    arguments["end_line"] = .int(max(1, exclusive - 1))
                    notes.append(
                        "`\(key)` is exclusive; used inclusive `end_line` "
                            + "\(max(1, exclusive - 1))."
                    )
                }
            }

            // Qwen commonly copies the complete numbered-read range into
            // `expected_first_line`. The write remains safely anchored to the
            // same path and range: take only the first physical line for the
            // first endpoint and, when the model omitted it, the last physical
            // line for the last endpoint. This is deterministic formatting
            // repair, not inference about file contents.
            if let expected = arguments["expected_first_line"]?.asString(),
               expected.contains("\n") {
                let lines = expected.components(separatedBy: .newlines)
                if let first = lines.first {
                    arguments["expected_first_line"] = .string(first)
                    notes.append(
                        "multi-line `expected_first_line` was reduced to its first physical line."
                    )
                }
                if arguments["expected_last_line"] == nil,
                   let last = lines.last {
                    arguments["expected_last_line"] = .string(last)
                    notes.append(
                        "its last physical line was used as `expected_last_line`."
                    )
                }
            }
        }

        guard !notes.isEmpty else { return Repair(call: call, note: nil) }
        return Repair(
            call: ToolCall(
                function: .init(name: name, arguments: arguments),
                id: call.id
            ),
            note: "[tool call repaired] " + notes.joined(separator: " ")
        )
    }

    /// The observation for a name this harness does not have and cannot map.
    ///
    /// `Error: unknown tool X` taught the model nothing, so it guessed again.
    /// Naming the nearest real tool and its required arguments is what turns one
    /// wasted pass into a corrected call.
    static func unknownToolObservation(
        name: String,
        availableToolNames: [String]
    ) -> String {
        if name == SubagentToolProvider.toolName {
            return SubagentToolProvider.failureMessage(AgentRuntime.ToolError.unknownTool(name))
        }
        let suggestion = nearestName(to: name, in: availableToolNames)
        var lines = ["Error: there is no tool named \(name)."]
        if let suggestion {
            lines.append("The closest available tool is \(suggestion).")
        }
        lines.append(
            "Available tools: " + availableToolNames.sorted().joined(separator: ", ")
        )
        lines.append(
            "Call one of those with its documented arguments; do not invent a "
                + "tool name or retry this one."
        )
        return lines.joined(separator: "\n")
    }

    /// Token overlap rather than edit distance: the useful confusions here are
    /// `read_file_lines` against `read_file`, not single-character typos.
    static func nearestName(
        to name: String,
        in available: [String]
    ) -> String? {
        let wanted = Set(tokens(of: name))
        guard !wanted.isEmpty else { return nil }
        var best: (name: String, score: Int)?
        for candidate in available.sorted() {
            let score = Set(tokens(of: candidate)).intersection(wanted).count
            guard score > 0 else { continue }
            if best == nil || score > best!.score { best = (candidate, score) }
        }
        return best?.name
    }

    private static func tokens(of name: String) -> [String] {
        var current = ""
        var result: [String] = []
        for character in name {
            if character == "_" || character == "-" {
                if !current.isEmpty { result.append(current.lowercased()) }
                current = ""
            } else if character.isUppercase, !current.isEmpty {
                result.append(current.lowercased())
                current = String(character)
            } else {
                current.append(character)
            }
        }
        if !current.isEmpty { result.append(current.lowercased()) }
        return result
    }
}
