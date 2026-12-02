import Foundation

/// N35, and the diagnostic pack of spec 5.3 (D2): a compiler error about an
/// API brings the real API with it. In the measured runs models guessed
/// `Decimal.rounded` and `KeyEquivalent.enter` build after build and never
/// called `api_reference`; the app now asks the same local index itself and
/// puts a few declaration lines under the error.
///
/// No model call, no network, no new permission, read-only. Bounded: a few
/// errors, a few lines each, a byte cap for the whole result, and a time
/// budget; a cold index is never waited for (it starts loading, and the
/// result says so once). A type the project declares itself gets the place
/// of its declaration instead of SDK facts.
struct CompilerAPIFacts: Sendable {
    let reference: LocalAPIReference
    let configuration: AgentHarnessConfiguration.Tools.APIFacts

    init(reference: LocalAPIReference = .shared, configuration: AgentHarnessConfiguration.Tools.APIFacts) {
        self.reference = reference
        self.configuration = configuration
    }

    /// What an error asks about the SDK.
    enum Question: Equatable, Sendable {
        /// `value of type 'T' has no member 'm'`, `type 'T' has no member 'm'` (static).
        case member(type: String, name: String, isStatic: Bool)
        /// `cannot find 'X' in scope`.
        case missing(String)
        /// `'m' is unavailable`, `was obsoleted`, `is deprecated`, `has been renamed`.
        case availability(String)
        /// `no exact matches in call to …` and argument errors: the callee's
        /// declarations; `type` when the callee is a type's initializer.
        case overloads(name: String, type: String?)
        /// `cannot convert value of type 'A' to expected argument type 'B'`.
        case conversion(from: String, to: String)

        /// The type a project might declare itself. A conversion is answered
        /// from whichever side the SDK has.
        var typeName: String? {
            switch self {
            case .member(let type, _, _): type
            case .missing(let name): name.first?.isUppercase == true ? name : nil
            case .availability, .conversion: nil
            case .overloads(_, let type): type
            }
        }
    }

    /// Covered: no member (instance and static), cannot find in scope,
    /// unavailable / obsoleted / deprecated / renamed, no exact matches in a
    /// call, extra / missing / incorrect argument labels (the callee is read
    /// from the source line), and argument conversions when one side is an
    /// SDK type. Left out: access levels, generic constraints, type-checker
    /// complexity and the like, which no declaration line explains.
    private static let patterns: [String: NSRegularExpression] = [
        "instance": #"^value of (?:optional )?type '(.+?)' has no member '(.+?)'"#,
        "static": #"^type '(.+?)' has no member '(.+?)'"#,
        "missing": #"^cannot find (?:type )?'(.+?)' in scope"#,
        "availability": #"^'(.+?)' (?:is unavailable|was obsoleted|is deprecated|has been renamed)"#,
        "exact": #"^no exact matches in call to (instance method|static method|class method|global function|local function|initializer|subscript)(?: '(.+?)')?"#,
        "arguments": #"^(?:extra argument|extra arguments|missing argument|missing arguments|incorrect argument label|extraneous argument label|argument passed to call that takes no arguments)"#,
        "conversion": #"^cannot convert value of type '(.+?)' to expected argument type '(.+?)'"#,
    ].mapValues { try! NSRegularExpression(pattern: $0) }

    static func question(for message: String, sourceLine: String?, column: Int) -> Question? {
        func captures(_ name: String) -> [String]? {
            guard let match = patterns[name]?.firstMatch(in: message, range: NSRange(message.startIndex..., in: message))
            else { return nil }
            return (1..<match.numberOfRanges).map { index in
                Range(match.range(at: index), in: message).map { String(message[$0]) } ?? ""
            }
        }
        if let parts = captures("instance"), let type = normalizedType(parts[0]) {
            return .member(type: type, name: symbolName(parts[1]), isStatic: false)
        }
        if let parts = captures("static"), let type = normalizedType(parts[0]) {
            return .member(type: type, name: symbolName(parts[1]), isStatic: true)
        }
        if let parts = captures("missing") {
            return .missing(symbolName(parts[0]))
        }
        if let parts = captures("availability") {
            // `init` and `subscript` name nothing without their type, which
            // the message does not give: no facts rather than unrelated ones.
            let name = symbolName(parts[0])
            return ["init", "subscript"].contains(name) ? nil : .availability(name)
        }
        if let parts = captures("exact") {
            if parts[0] == "initializer" {
                return sourceLine.flatMap { callee(in: $0, column: column) }.flatMap(normalizedType)
                    .map { .overloads(name: "init", type: $0) }
            }
            return parts[1].isEmpty ? nil : .overloads(name: symbolName(parts[1]), type: nil)
        }
        if captures("arguments") != nil {
            guard let name = sourceLine.flatMap({ callee(in: $0, column: column) }) else { return nil }
            return name.first?.isUppercase == true ? .overloads(name: "init", type: name) : .overloads(name: name, type: nil)
        }
        if let parts = captures("conversion"), let from = normalizedType(parts[0]), let to = normalizedType(parts[1]) {
            return .conversion(from: from, to: to)
        }
        return nil
    }

    /// `some View` is `View`, `Decimal?` is `Decimal`, `[Int]` is `Array`,
    /// `Binding<String>` is `Binding`; a tuple or function type is none.
    static func normalizedType(_ raw: String) -> String? {
        var text = raw.trimmingCharacters(in: .whitespaces)
        for prefix in ["some ", "any ", "inout "] where text.hasPrefix(prefix) { text.removeFirst(prefix.count) }
        while text.hasSuffix("?") || text.hasSuffix("!") { text.removeLast() }
        if text.hasPrefix("[") { return text.contains(":") ? "Dictionary" : "Array" }
        if let generic = text.firstIndex(of: "<") { text = String(text[..<generic]) }
        guard !text.isEmpty, text != "Self", text.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "_" || $0 == "." })
        else { return nil }
        return text
    }

    /// `init(string:)` is `init`, `rounded()` is `rounded`.
    static func symbolName(_ raw: String) -> String {
        let text = raw.trimmingCharacters(in: .whitespaces)
        return text.firstIndex(of: "(").map { String(text[..<$0]) } ?? text
    }

    /// The function a call at `column` (1-based, UTF-8) goes to: the name
    /// written there when a call follows it, else the name before the
    /// innermost open parenthesis left of the column.
    static func callee(in line: String, column: Int) -> String? {
        let bytes = Array(line.utf8)
        func isIdentifier(_ byte: UInt8) -> Bool {
            (byte >= 0x30 && byte <= 0x39) || (byte >= 0x41 && byte <= 0x5A) || (byte >= 0x61 && byte <= 0x7A) || byte == 0x5F
        }
        func name(endingAt end: Int) -> String? {
            var start = end
            while start > 0, isIdentifier(bytes[start - 1]) { start -= 1 }
            guard start < end, !(bytes[start] >= 0x30 && bytes[start] <= 0x39) else { return nil }
            return String(decoding: bytes[start..<end], as: UTF8.self)
        }
        let position = min(max(0, column - 1), bytes.count)
        var end = position
        while end < bytes.count, isIdentifier(bytes[end]) { end += 1 }
        if end > position, end < bytes.count, bytes[end] == UInt8(ascii: "("), let written = name(endingAt: end) {
            return written
        }
        var depth = 0, index = position - 1
        while index >= 0 {
            if bytes[index] == UInt8(ascii: ")") { depth += 1 }
            if bytes[index] == UInt8(ascii: "(") {
                if depth == 0 { break }
                depth -= 1
            }
            index -= 1
        }
        guard index > 0 else { return nil }
        var close = index
        while close > 0, bytes[close - 1] == UInt8(ascii: " ") { close -= 1 }
        return name(endingAt: close)
    }

    /// The note under each error that asks about the SDK, by error.
    func annotations(for errors: [ModelBuildDiagnostics.Diagnostic],
                     policy: WorkspacePathPolicy) async -> [ModelBuildDiagnostics.Diagnostic: String] {
        guard configuration.enabled, configuration.maximumErrors > 0, !errors.isEmpty else { return [:] }
        let deadline = ContinuousClock.now.advanced(by: .milliseconds(max(0, configuration.budgetMilliseconds)))
        var asked: [(error: ModelBuildDiagnostics.Diagnostic, question: Question)] = []
        for error in errors where asked.count < configuration.maximumErrors {
            guard !asked.contains(where: { $0.error.message == error.message }) else { continue }
            let line = ModelBuildDiagnostics.sourceLine(for: error, policy: policy)
            if let question = Self.question(for: error.message, sourceLine: line, column: error.column) {
                asked.append((error, question))
            }
        }
        guard !asked.isEmpty else { return [:] }
        let state = await reference.indexState()
        var blocks: [(error: ModelBuildDiagnostics.Diagnostic, lines: [String])] = []
        var projectTypes = ProjectTypeIndex(policy: policy, maximumFiles: configuration.maximumWorkspaceFiles,
                                            deadline: deadline)
        var said = false
        for (error, question) in asked {
            // The project's own type (or function) first: a `struct Expression`
            // of its own is not Foundation's.
            if let type = question.typeName, let place = projectTypes.declaration(of: type) {
                blocks.append((error, ["\(type) is this project's own type, declared at \(place.path):\(place.line); it is not in the SDK."]))
                continue
            }
            if case .overloads(let name, nil) = question, let place = projectTypes.function(named: name) {
                blocks.append((error, ["\(name) is this project's own function, declared at \(place.path):\(place.line); it is not in the SDK."]))
                continue
            }
            switch state {
            case .loaded(let lookup):
                guard ContinuousClock.now < deadline else { break }
                if let lines = Self.facts(for: question, in: lookup) { blocks.append((error, lines)) }
            case .loading where !said:
                said = true
                blocks.append((error, ["SDK reference is loading; the next failed build will show SDK facts for errors like this one."]))
            case .loading, .unavailable:
                break
            }
        }
        // One byte budget for the result, shared fairly: what an early block
        // does not use goes to the later ones.
        var notes: [ModelBuildDiagnostics.Diagnostic: String] = [:]
        var left = configuration.maximumBytes
        for (index, block) in blocks.enumerated() {
            let share = left / (blocks.count - index)
            var kept: [String] = [], used = 0
            for line in block.lines.prefix(max(1, configuration.maximumLinesPerError)) {
                let cost = line.utf8.count + 1
                guard used + cost <= share else { break }
                kept.append(line); used += cost
            }
            // A heading without one fact under it says nothing.
            guard kept.count > 1 || (kept.count == 1 && block.lines.count == 1) else { continue }
            notes[block.error] = kept.joined(separator: "\n")
            left -= used
        }
        return notes
    }

    // MARK: - Facts from the index

    static func facts(for question: Question, in lookup: LocalAPIReference.Lookup) -> [String]? {
        let declarations = lookup.declarations
        func members(of type: String) -> [LocalAPIDeclaration] {
            let last = (type.split(separator: ".").last.map(String.init) ?? type).lowercased()
            let path = type.lowercased()
            let all = (lookup.byOwner[last] ?? []).map { declarations[$0] }.filter { declaration in
                !declaration.isExtension && !declaration.symbol.hasPrefix("_")
                    && (path == last || declaration.owner.lowercased().hasSuffix(path))
            }
            // Several owners share the last name (Swift's Result and KeyPress.Result):
            // the type itself, not one nested in another, when it is there.
            let exact = all.filter { ownerPath($0.owner) == path }
            return exact.isEmpty ? all : exact
        }
        func named(_ name: String) -> [LocalAPIDeclaration] {
            (lookup.bySymbol[name.lowercased()] ?? []).map { declarations[$0] }.filter { !$0.isExtension }
        }
        switch question {
        case .member(let type, let name, let isStatic):
            // An Objective-C class the index knows only from the Swift
            // overlay's extensions: its members are in headers the index does
            // not read, and the overlay's few would mislead.
            let last = (type.split(separator: ".").last.map(String.init) ?? type)
            if last.hasPrefix("NS"), !(lookup.bySymbol[last.lowercased()] ?? []).contains(where: { declarations[$0].isType }) {
                return nil
            }
            let own = members(of: type)
            guard !own.isEmpty else { return nil }
            let exact = own.filter { $0.symbol.lowercased() == name.lowercased() }
            if !exact.isEmpty {
                return ["From the installed SDK: \(type) has \(name) in this form:"] + exact.map { line($0) }
            }
            // Functions named after the type belong to it too (NSDecimalRound).
            let lowered = last.lowercased()
            let related = lookup.topLevel.map { declarations[$0] }.filter {
                !$0.isType && $0.symbol.count < 60 && $0.symbol.lowercased().contains(lowered)
            }
            let ranked = rankedByName(own + related, near: name, preferringStatic: isStatic)
            var lines = ["From the installed SDK: \(type) has no member \(name); nearest members:"]
                + ranked.prefix(7).map { line($0) }
            let elsewhere = Set(named(name).map { $0.owner.split(separator: ".").last.map(String.init) ?? $0.owner }
                .filter { !$0.isEmpty && !$0.hasPrefix("Objective-C") && $0.lowercased() != lowered })
            if !elsewhere.isEmpty {
                lines.insert("\(name) exists on " + elsewhere.sorted().prefix(4).joined(separator: ", ") + ".", at: 1)
            }
            // A static member is often one of a short list of constants
            // (KeyEquivalent.return): name them all on one line.
            let constants = own.filter { header($0).contains("static ") || header($0).hasPrefix("case ") }
                .map(\.symbol).filter { !keywords.contains($0) }
            if isStatic, !constants.isEmpty, constants.count <= 40 {
                let names = Array(NSOrderedSet(array: ranked.map(\.symbol).filter(constants.contains) + constants.sorted()))
                    .compactMap { $0 as? String }
                lines.insert("  static members: " + AgentToolbox.boundedUTF8(names.joined(separator: ", "), maximumBytes: 220), at: 1)
            }
            // A heading alone says nothing.
            return lines.count > 1 ? lines : nil
        case .missing(let name):
            // Only what an import brings into scope: a type or a file-level
            // declaration, not some type's member that happens to share a name.
            let found = named(name).filter { $0.owner.isEmpty || $0.owner.hasPrefix("Objective-C") }
            guard !found.isEmpty else { return nil }
            let frameworks = Set(found.map(\.framework)).sorted()
            return ["From the installed SDK: \(name) is declared in \(frameworks.joined(separator: ", ")) (import it):"]
                + found.prefix(6).map { line($0, owner: true) }
        case .availability(let name):
            let found = named(name).sorted { lhs, rhs in
                lhs.attributes.contains(where: isGuidance) && !rhs.attributes.contains(where: isGuidance)
            }
            guard !found.isEmpty else { return nil }
            return ["From the installed SDK, \(name):"] + found.prefix(6).map { line($0, owner: true, guidance: true) }
        case .overloads(let name, let type):
            let found = type.map { members(of: $0).filter { $0.symbol.lowercased() == name.lowercased() } } ?? named(name)
            guard !found.isEmpty else { return nil }
            let subject = type.map { name == "init" ? "\($0) initializers" : "\($0).\(name)" } ?? name
            return ["From the installed SDK, \(subject):"] + found.prefix(7).map { line($0, owner: type == nil) }
        case .conversion(let from, let to):
            let fromLast = from.split(separator: ".").last.map(String.init) ?? from
            let toLast = to.split(separator: ".").last.map(String.init) ?? to
            let targets = members(of: to).filter { $0.symbol == "init" }
            if !targets.isEmpty {
                let fitting = targets.filter { header($0).contains(fromLast) }
                return ["From the installed SDK, \(to) initializers" + (fitting.isEmpty ? ":" : " that take \(fromLast):")]
                    + (fitting.isEmpty ? targets : fitting).prefix(7).map { line($0) }
            }
            let producing = members(of: from).filter { header($0).contains("-> " + toLast) || header($0).contains(": " + toLast) }
            guard !producing.isEmpty else { return nil }
            return ["From the installed SDK, members of \(from) that give \(toLast):"] + producing.prefix(7).map { line($0) }
        }
    }

    /// What the index names a declaration without a name of its own: an
    /// initializer, a subscript, an operator (`static func ==`).
    private static let keywords: Set<String> = ["init", "func", "subscript", "case"]

    /// An owner without its module: `SwiftUICore.View` is `view`.
    private static func ownerPath(_ owner: String) -> String {
        let modules: Set<String> = ["swiftui", "swiftuicore", "appkit", "foundation", "observation", "swift", "testing", "xctest"]
        var parts = owner.lowercased().split(separator: ".").map(String.init)
        if parts.count > 1, modules.contains(parts[0]) { parts.removeFirst() }
        return parts.joined(separator: ".")
    }

    private static func isGuidance(_ attribute: String) -> Bool {
        attribute.hasPrefix("@available") && ["unavailable", "deprecated", "obsoleted", "renamed"].contains(where: attribute.contains)
    }

    private static func header(_ declaration: LocalAPIDeclaration) -> String {
        declaration.declaration.components(separatedBy: "\n").first ?? declaration.declaration
    }

    /// One declaration as one short line.
    private static func line(_ declaration: LocalAPIDeclaration, owner: Bool = false, guidance: Bool = true) -> String {
        var text = header(declaration)
        for noise in ["nonisolated ", "public ", "open ", "final ", "@inlinable ", "@_alwaysEmitIntoClient "] {
            text = text.replacingOccurrences(of: noise, with: "")
        }
        if text.hasPrefix("FOUNDATION_EXPORT ") { text.removeFirst("FOUNDATION_EXPORT ".count) }
        text = text.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
        if text.hasSuffix("{") { text = String(text.dropLast()).trimmingCharacters(in: .whitespaces) }
        if guidance, let rule = declaration.attributes.first(where: isGuidance) { text = rule + " " + text }
        // A recent macOS is what a package's deployment target may not have;
        // a member's own rule is newer than its type's.
        else if let introduced = declaration.attributes.compactMap({ attribute -> (Int, String)? in
                    guard attribute.hasPrefix("@available(macOS "),
                          let major = Int(attribute.dropFirst("@available(macOS ".count).prefix(while: \.isNumber))
                    else { return nil }
                    return (major, attribute)
                }).max(by: { $0.0 < $1.0 }), introduced.0 >= 26 {
            text = introduced.1 + " " + text
        }
        if owner, !declaration.owner.isEmpty, !declaration.owner.hasPrefix("Objective-C") {
            text = (declaration.owner.split(separator: ".").last.map(String.init) ?? declaration.owner) + ": " + text
        }
        return "  " + AgentToolbox.boundedUTF8(text, maximumBytes: 130)
    }

    /// Closest names first: shared words (camel-case, without endings such as
    /// "ed" or "ing"), then edit distance.
    static func rankedByName(_ candidates: [LocalAPIDeclaration], near name: String,
                             preferringStatic: Bool) -> [LocalAPIDeclaration] {
        let wanted = Set(stems(name))
        var seen = Set<String>()
        let scored = candidates.compactMap { declaration -> (Int, Int, LocalAPIDeclaration)? in
            guard !keywords.contains(declaration.symbol),
                  seen.insert(declaration.owner + "|" + header(declaration)).inserted else { return nil }
            let shared = wanted.intersection(stems(declaration.symbol)).count
            let distance = editDistance(name.lowercased(), declaration.symbol.lowercased())
            let isStatic = header(declaration).contains("static ") || header(declaration).hasPrefix("case ")
            guard shared > 0 || distance <= max(3, name.count / 2) else { return nil }
            return (shared * 10 + (preferringStatic == isStatic ? 3 : 0), distance, declaration)
        }
        return scored.sorted { lhs, rhs in
            lhs.0 != rhs.0 ? lhs.0 > rhs.0 : (lhs.1 != rhs.1 ? lhs.1 < rhs.1 : lhs.2.symbol < rhs.2.symbol)
        }.map(\.2)
    }

    static func stems(_ name: String) -> [String] {
        var words: [String] = [], current = ""
        for character in name {
            if character.isUppercase, !current.isEmpty, current.last?.isUppercase == false {
                words.append(current); current = ""
            }
            if character.isLetter || character.isNumber { current.append(character) } else if !current.isEmpty {
                words.append(current); current = ""
            }
        }
        if !current.isEmpty { words.append(current) }
        return words.map { $0.lowercased() }.filter { $0.count > 2 }.map { word in
            for ending in ["ing", "ed", "es", "s"] where word.count > ending.count + 3 && word.hasSuffix(ending) {
                return String(word.dropLast(ending.count))
            }
            return word
        }
    }

    static func editDistance(_ lhs: String, _ rhs: String) -> Int {
        let a = Array(lhs.prefix(40)), b = Array(rhs.prefix(40))
        guard !a.isEmpty else { return b.count }
        guard !b.isEmpty else { return a.count }
        var previous = Array(0...b.count)
        for i in 1...a.count {
            var current = [i] + Array(repeating: 0, count: b.count)
            for j in 1...b.count {
                current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a[i - 1] == b[j - 1] ? 0 : 1))
            }
            previous = current
        }
        return previous[b.count]
    }
}

/// Where the project declares a type, from a bounded look at its Swift files.
struct ProjectTypeIndex {
    struct Place: Equatable, Sendable { let path: String; let line: Int }
    private let policy: WorkspacePathPolicy
    private let maximumFiles: Int
    private let deadline: ContinuousClock.Instant
    private var files: [(path: String, lines: [String])]?
    private var answers: [String: Place?] = [:]

    init(policy: WorkspacePathPolicy, maximumFiles: Int, deadline: ContinuousClock.Instant) {
        self.policy = policy
        self.maximumFiles = maximumFiles
        self.deadline = deadline
    }

    mutating func declaration(of type: String) -> Place? {
        guard let name = type.split(separator: ".").last.map(String.init), !name.isEmpty else { return nil }
        if let known = answers[name] { return known }
        if files == nil { files = load() }
        let expression = try? NSRegularExpression(pattern: #"^\s*(?:@\w+(?:\([^)]*\))?\s+)*(?:(?:public|internal|package|private|fileprivate|open|final|indirect)\s+)*(?:class|struct|enum|actor|protocol|typealias)\s+"#
            + NSRegularExpression.escapedPattern(for: name) + #"\b"#)
        var found: Place?
        for file in files ?? [] {
            if let index = file.lines.firstIndex(where: { line in
                expression?.firstMatch(in: line, range: NSRange(line.startIndex..., in: line)) != nil
            }) {
                found = Place(path: file.path, line: index + 1)
                break
            }
        }
        answers[name] = found
        return found
    }

    /// Where the project declares a function of this name.
    mutating func function(named name: String) -> Place? {
        guard !name.isEmpty, name != "init", name != "subscript" else { return nil }
        if files == nil { files = load() }
        let expression = try? NSRegularExpression(pattern: #"^\s*(?:@\w+(?:\([^)]*\))?\s+)*(?:(?:public|internal|package|private|fileprivate|open|final|static|class|mutating|nonisolated|override)\s+)*func\s+"#
            + NSRegularExpression.escapedPattern(for: name) + #"\s*[(<]"#)
        for file in files ?? [] {
            if let index = file.lines.firstIndex(where: { line in
                expression?.firstMatch(in: line, range: NSRange(line.startIndex..., in: line)) != nil
            }) { return Place(path: file.path, line: index + 1) }
        }
        return nil
    }

    private func load() -> [(path: String, lines: [String])] {
        guard maximumFiles > 0,
              let snapshot = try? policy.enumerateRecursively(maximumEntries: maximumFiles * 8, maximumDepth: 12) else { return [] }
        var result: [(path: String, lines: [String])] = []
        for entry in snapshot.entries where entry.kind == .file && entry.relativePath.hasSuffix(".swift") {
            guard result.count < maximumFiles, ContinuousClock.now < deadline else { break }
            guard let data = try? policy.readFile(at: entry.relativePath, maximumBytes: 256 * 1_024), !data.isTruncated
            else { continue }
            result.append((entry.relativePath, String(decoding: data.data, as: UTF8.self).components(separatedBy: "\n")))
        }
        return result
    }
}
