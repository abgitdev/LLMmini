import Foundation

/// Reads the text an MCP server's README gives — a command line, a CLI's own
/// `mcp add` line or a JSON configuration — into the custom server editor's
/// fields. Pure and synchronous: no shell, no file access, no expansion of
/// `~`, `$VAR` or globs. Nothing is saved or started here.
struct MCPServerImport: Equatable, Sendable {
    struct Variable: Equatable, Sendable {
        let name: String
        let value: String
    }

    enum Failure: Error, Equatable, Sendable {
        case unreadable
        case remote
        case invalidVariable(String)
        case multilineArgument

        var message: String {
            switch self {
            case .unreadable: String(localized: "Could not read this as a command or JSON configuration.")
            case .remote: String(localized: "Remote HTTP / SSE is not supported by the current runtime.")
            case .invalidVariable(let name): String(localized: "Not a valid variable name: \(name)")
            case .multilineArgument: String(localized: "An argument contains a line break; Arguments holds one per line.")
            }
        }
    }

    /// The name the text itself carries (a JSON key, a CLI's `<name>`).
    let name: String?
    /// The name derived from the package or script when the text carries none.
    let suggestedName: String
    let command: String
    let arguments: [String]
    let environment: [Variable]
    /// Servers in the same text that were not filled in (one per editor).
    let otherServers: Int

    static let maximumBytes = 64 * 1024

    var summary: String {
        let shown = name ?? suggestedName
        return otherServers > 0
            ? String(localized: "Filled in “\(shown)”. Other servers in the text: \(Int64(otherServers)) — add each one separately.")
            : String(localized: "Filled in “\(shown)”. Check the fields, then Save.")
    }

    static func parse(_ text: String) -> Result<Self, Failure> {
        do { return .success(try read(text)) } catch let failure as Failure { return .failure(failure) } catch {
            return .failure(.unreadable)
        }
    }

    // MARK: Reading

    private static func read(_ text: String) throws -> Self {
        guard text.utf8.count <= maximumBytes else { throw Failure.unreadable }
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw Failure.unreadable }
        if trimmed.hasPrefix("{") || trimmed.hasPrefix("[") { return try json(trimmed, name: nil) }
        return try commandLine(try words(trimmed))
    }

    private static func make(name: String?, command: String, arguments: [String],
                             environment: [Variable], otherServers: Int = 0) throws -> Self {
        guard !command.isEmpty, !command.contains(where: \.isNewline) else { throw Failure.unreadable }
        if isURL(command) { throw Failure.remote }
        guard !arguments.contains(where: { $0.contains(where: \.isNewline) }) else { throw Failure.multilineArgument }
        var variables: [Variable] = []
        for variable in environment {
            guard isVariableName(variable.name) else { throw Failure.invalidVariable(variable.name) }
            // A later value for the same name wins, as in a shell; one row per name.
            if let index = variables.firstIndex(where: { $0.name == variable.name }) { variables[index] = variable }
            else { variables.append(variable) }
        }
        let carried = name?.trimmingCharacters(in: .whitespacesAndNewlines)
        return Self(name: carried?.isEmpty == false ? carried : nil,
                    suggestedName: derivedName(command: command, arguments: arguments),
                    command: command, arguments: arguments, environment: variables, otherServers: otherServers)
    }

    private static func isVariableName(_ name: String) -> Bool {
        name.range(of: #"^[A-Za-z_][A-Za-z0-9_]*$"#, options: .regularExpression) != nil
    }

    private static func isURL(_ value: String) -> Bool {
        let lower = value.lowercased()
        return lower.hasPrefix("http://") || lower.hasPrefix("https://")
    }

    // MARK: Command lines

    /// Splits like a POSIX shell splits words. Shell operators are refused:
    /// the text must be one command, not a pipeline or a script.
    private static func words(_ text: String) throws -> [String] {
        var result: [String] = [], word = "", inWord = false
        var characters = Array(text)[...]
        func finish() { if inWord { result.append(word) }; word = ""; inWord = false }
        while let character = characters.popFirst() {
            switch character {
            case " ", "\t", "\n", "\r", "\r\n":
                finish()
            case "\\":
                guard let next = characters.popFirst() else { throw Failure.unreadable }
                if next == "\n" || next == "\r\n" { continue }
                word.append(next); inWord = true
            case "'":
                inWord = true
                while true {
                    guard let next = characters.popFirst() else { throw Failure.unreadable }
                    if next == "'" { break }
                    word.append(next)
                }
            case "\"":
                inWord = true
                while true {
                    guard let next = characters.popFirst() else { throw Failure.unreadable }
                    if next == "\"" { break }
                    if next == "\\", let escaped = characters.first, "$`\"\\\n".contains(escaped) || escaped == "\r\n" {
                        characters.removeFirst()
                        if escaped != "\n" && escaped != "\r\n" { word.append(escaped) }
                        continue
                    }
                    word.append(next)
                }
            case "|", ";", "&", "<", ">", "`", "(", ")":
                throw Failure.unreadable
            default:
                word.append(character); inWord = true
            }
        }
        finish()
        return result
    }

    private static func commandLine(_ words: [String]) throws -> Self {
        if words.count >= 3, ["claude", "codex"].contains(words[0]), words[1] == "mcp" {
            if words[2] == "add" { return try addCommand(Array(words.dropFirst(3))) }
            if words[2] == "add-json", words.count == 5 { return try json(words[4], name: words[3]) }
            throw Failure.unreadable
        }
        var environment: [Variable] = [], rest = words[...]
        while let first = rest.first, let variable = assignment(first) {
            environment.append(variable); rest.removeFirst()
        }
        guard let command = rest.first else { throw Failure.unreadable }
        return try make(name: nil, command: command, arguments: Array(rest.dropFirst()), environment: environment)
    }

    /// `KEY=value`; a word whose part before `=` is a path is not an assignment.
    private static func assignment(_ word: String) -> Variable? {
        guard let equals = word.firstIndex(of: "="), equals != word.startIndex else { return nil }
        let name = String(word[..<equals])
        guard !name.contains("/"), !name.hasPrefix("-") else { return nil }
        return Variable(name: name, value: String(word[word.index(after: equals)...]))
    }

    /// `claude mcp add [options] <name> -- <command> [args…]` and
    /// `codex mcp add <name> [options] -- <command> [args…]`.
    private static func addCommand(_ words: [String]) throws -> Self {
        let separator = words.firstIndex(of: "--")
        let options = separator.map { Array(words[..<$0]) } ?? words
        var positionals: [String] = [], environment: [Variable] = []
        var index = 0
        func value() throws -> String {
            index += 1
            guard index < options.count else { throw Failure.unreadable }
            return options[index]
        }
        while index < options.count {
            let word = options[index]
            switch word {
            case "-e", "--env":
                // Claude's `-e` takes several values; Codex's takes one.
                guard index + 1 < options.count, let first = assignment(options[index + 1]) else {
                    if index + 1 < options.count, options[index + 1].contains("=") {
                        throw Failure.invalidVariable(String(options[index + 1].prefix { $0 != "=" }))
                    }
                    throw Failure.unreadable
                }
                environment.append(first); index += 1
                while index + 1 < options.count, let next = assignment(options[index + 1]) {
                    environment.append(next); index += 1
                }
            case "-t", "--transport":
                if try value().lowercased() != "stdio" { throw Failure.remote }
            case "--url", "-H", "--header", "--bearer-token-env-var":
                throw Failure.remote
            case "-s", "--scope", "--client-id", "--callback-port":
                _ = try value()
            case "--client-secret":
                break
            default:
                if word.hasPrefix("--env=") {
                    let raw = String(word.dropFirst(6))
                    guard let variable = assignment(raw) else {
                        throw Failure.invalidVariable(String(raw.prefix { $0 != "=" }))
                    }
                    environment.append(variable)
                } else if word.hasPrefix("--transport=") {
                    if word.dropFirst(12).lowercased() != "stdio" { throw Failure.remote }
                } else if word.hasPrefix("--scope=") {
                    break
                } else if word.hasPrefix("-") {
                    throw Failure.unreadable
                } else {
                    positionals.append(word)
                }
            }
            index += 1
        }
        guard let name = positionals.first else { throw Failure.unreadable }
        var launch = Array(positionals.dropFirst())
        if let separator { launch += words[(separator + 1)...] }
        guard let command = launch.first else { throw Failure.unreadable }
        return try make(name: name, command: command, arguments: Array(launch.dropFirst()), environment: environment)
    }

    // MARK: JSON

    private static func json(_ text: String, name: String?) throws -> Self {
        var reader = JSONReader(Array(text.unicodeScalars))
        guard case .object(let top) = try reader.document() else { throw Failure.unreadable }
        if name != nil || isServer(top) { return try server(top, name: name, others: 0) }
        var map = top
        if let wrapped = top.first(where: { $0.key == "mcpServers" || $0.key == "servers" }) {
            guard case .object(let inner) = wrapped.value else { throw Failure.unreadable }
            map = inner
        }
        guard let first = map.first, case .object(let object) = first.value else { throw Failure.unreadable }
        return try server(object, name: first.key, others: map.count - 1)
    }

    private static func isServer(_ object: [(key: String, value: JSONNode)]) -> Bool {
        object.contains { ["command", "url", "type", "args", "env"].contains($0.key) }
    }

    private static func server(_ object: [(key: String, value: JSONNode)], name: String?, others: Int) throws -> Self {
        func field(_ key: String) -> JSONNode? { object.last { $0.key == key }?.value }
        if field("url") != nil || field("serverUrl") != nil { throw Failure.remote }
        if let type = field("type") {
            guard case .string(let kind) = type else { throw Failure.unreadable }
            if kind.lowercased() != "stdio" { throw Failure.remote }
        }
        guard case .string(let command)? = field("command") else { throw Failure.unreadable }
        var arguments: [String] = []
        if let args = field("args") {
            guard case .array(let items) = args else { throw Failure.unreadable }
            arguments = try items.map { (item: JSONNode) throws -> String in
                guard case .string(let value) = item else { throw Failure.unreadable }
                return value
            }
        }
        var environment: [Variable] = []
        if let env = field("env") {
            guard case .object(let pairs) = env else { throw Failure.unreadable }
            environment = try pairs.map { (pair: (key: String, value: JSONNode)) throws -> Variable in
                guard case .string(let value) = pair.value else { throw Failure.unreadable }
                return Variable(name: pair.key, value: value)
            }
        }
        return try make(name: name, command: command, arguments: arguments, environment: environment, otherServers: others)
    }

    // MARK: Names

    private static let launchers: Set<String> = ["npx", "uvx", "bunx", "pnpx", "pipx", "uv", "npm", "pnpm", "yarn", "bun", "deno", "docker"]
    private static let interpreters: Set<String> = ["node", "python", "python3", "ruby", "perl", "sh", "bash", "zsh", "php", "java", "dotnet"]
    private static let launcherWords: Set<String> = ["tool", "run", "exec", "dlx", "x"]
    private static let valueOptions: Set<String> = ["--from", "--python", "-p", "--with", "--package", "--spec", "--index-url", "-c", "--directory"]

    /// `@modelcontextprotocol/server-filesystem` → `server-filesystem`,
    /// `/path/server.py` → `server`, `mcp-server-git` → `mcp-server-git`.
    static func derivedName(command: String, arguments: [String]) -> String {
        let program = (command as NSString).lastPathComponent
        let base = program.replacingOccurrences(of: #"\d+(\.\d+)*$"#, with: "", options: .regularExpression)
        var candidate = program
        if launchers.contains(base) || interpreters.contains(base) {
            var index = 0
            while index < arguments.count {
                let argument = arguments[index]
                if valueOptions.contains(argument) { index += 2; continue }
                if argument.hasPrefix("-") || (launchers.contains(base) && launcherWords.contains(argument)) { index += 1; continue }
                candidate = interpreters.contains(base) ? script(argument) : package(argument)
                break
            }
        }
        let name = candidate.trimmingCharacters(in: .whitespacesAndNewlines)
        return name.isEmpty ? String(localized: "MCP server") : name
    }

    private static func package(_ spec: String) -> String {
        var value = spec
        if value.hasPrefix("@"), let slash = value.firstIndex(of: "/") { value = String(value[value.index(after: slash)...]) }
        value = String(value.prefix { $0 != "@" && $0 != "=" && $0 != "[" && $0 != "<" && $0 != ">" && $0 != "~" })
        let last = (value as NSString).lastPathComponent
        return last.hasSuffix(".git") ? String(last.dropLast(4)) : last
    }

    private static func script(_ path: String) -> String {
        ((path as NSString).lastPathComponent as NSString).deletingPathExtension
    }
}

// MARK: A bounded JSON reader that keeps the text's own key order

private indirect enum JSONNode {
    case object([(key: String, value: JSONNode)])
    case array([JSONNode])
    case string(String)
    case other
}

private struct JSONReader {
    private let scalars: [Unicode.Scalar]
    private var index = 0
    private static let maximumDepth = 64

    init(_ scalars: [Unicode.Scalar]) { self.scalars = scalars }

    mutating func document() throws -> JSONNode {
        let node = try value(depth: 0)
        skipSpace()
        guard index == scalars.count else { throw MCPServerImport.Failure.unreadable }
        return node
    }

    private mutating func skipSpace() {
        while index < scalars.count, [" ", "\t", "\n", "\r"].contains(scalars[index]) { index += 1 }
    }

    private mutating func next() throws -> Unicode.Scalar {
        guard index < scalars.count else { throw MCPServerImport.Failure.unreadable }
        defer { index += 1 }
        return scalars[index]
    }

    private mutating func expect(_ scalar: Unicode.Scalar) throws {
        skipSpace()
        guard try next() == scalar else { throw MCPServerImport.Failure.unreadable }
    }

    private mutating func value(depth: Int) throws -> JSONNode {
        guard depth < Self.maximumDepth else { throw MCPServerImport.Failure.unreadable }
        skipSpace()
        guard index < scalars.count else { throw MCPServerImport.Failure.unreadable }
        switch scalars[index] {
        case "{":
            index += 1
            var pairs: [(key: String, value: JSONNode)] = []
            skipSpace()
            if index < scalars.count, scalars[index] == "}" { index += 1; return .object(pairs) }
            while true {
                try expect("\"")
                let key = try string()
                try expect(":")
                pairs.append((key, try value(depth: depth + 1)))
                skipSpace()
                let separator = try next()
                if separator == "}" { return .object(pairs) }
                guard separator == "," else { throw MCPServerImport.Failure.unreadable }
            }
        case "[":
            index += 1
            var items: [JSONNode] = []
            skipSpace()
            if index < scalars.count, scalars[index] == "]" { index += 1; return .array(items) }
            while true {
                items.append(try value(depth: depth + 1))
                skipSpace()
                let separator = try next()
                if separator == "]" { return .array(items) }
                guard separator == "," else { throw MCPServerImport.Failure.unreadable }
            }
        case "\"":
            index += 1
            return .string(try string())
        default:
            // Numbers, true, false and null: validated by shape, never converted.
            let start = index
            while index < scalars.count, !",]} \t\n\r".unicodeScalars.contains(scalars[index]) { index += 1 }
            let word = String(String.UnicodeScalarView(scalars[start..<index]))
            guard ["true", "false", "null"].contains(word)
                || word.range(of: #"^-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$"#, options: .regularExpression) != nil
            else { throw MCPServerImport.Failure.unreadable }
            return .other
        }
    }

    /// The body of a string after its opening quote.
    private mutating func string() throws -> String {
        var result = String.UnicodeScalarView()
        while true {
            let scalar = try next()
            switch scalar {
            case "\"": return String(result)
            case "\\":
                switch try next() {
                case "\"": result.append("\"")
                case "\\": result.append("\\")
                case "/": result.append("/")
                case "b": result.append("\u{08}")
                case "f": result.append("\u{0C}")
                case "n": result.append("\n")
                case "r": result.append("\r")
                case "t": result.append("\t")
                case "u":
                    let high = try hex()
                    if (0xD800...0xDBFF).contains(high) {
                        guard try next() == "\\", try next() == "u" else { throw MCPServerImport.Failure.unreadable }
                        let low = try hex()
                        guard (0xDC00...0xDFFF).contains(low),
                              let combined = Unicode.Scalar(0x10000 + ((high - 0xD800) << 10) + (low - 0xDC00))
                        else { throw MCPServerImport.Failure.unreadable }
                        result.append(combined)
                    } else {
                        guard let single = Unicode.Scalar(high) else { throw MCPServerImport.Failure.unreadable }
                        result.append(single)
                    }
                default: throw MCPServerImport.Failure.unreadable
                }
            default:
                guard scalar.value >= 0x20 else { throw MCPServerImport.Failure.unreadable }
                result.append(scalar)
            }
        }
    }

    private mutating func hex() throws -> UInt32 {
        var value: UInt32 = 0
        for _ in 0..<4 {
            guard let digit = Int(String(try next()), radix: 16) else { throw MCPServerImport.Failure.unreadable }
            value = value * 16 + UInt32(digit)
        }
        return value
    }
}
