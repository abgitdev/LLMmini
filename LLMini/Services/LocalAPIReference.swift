import Foundation
import Darwin

/// Sources provide local declarations, never executable documentation commands
/// supplied by a model. Additional languages can implement this value boundary.
protocol LocalAPIReferenceSource: Sendable {
    func location() throws -> LocalAPIReferenceLocation?
    func documents(at location: LocalAPIReferenceLocation) throws -> [LocalAPIReferenceDocument]
    func declarations(at location: LocalAPIReferenceLocation) throws -> [LocalAPIDeclaration]
}

extension LocalAPIReferenceSource {
    func declarations(at location: LocalAPIReferenceLocation) throws -> [LocalAPIDeclaration] {
        var result: [LocalAPIDeclaration] = []
        for document in try documents(at: location) {
            try Task.checkCancellation()
            result.append(contentsOf: LocalAPIReference.parse(document))
        }
        return result
    }
}

struct LocalAPIReferenceLocation: Sendable {
    let identity: String
    let sdk: URL
    let toolchain: URL
}

struct LocalAPIReferenceDocument: Sendable {
    let framework: String
    let filename: String
    let text: String
}

struct LocalAPIDeclaration: Sendable {
    let framework: String
    let filename: String
    let line: Int
    let owner: String
    let symbol: String
    let attributes: [String]
    let declaration: String
    var isType = false
    var isExtension = false
    var qualifiedSymbol: String {
        let name = owner.isEmpty ? symbol : owner + "." + symbol
        let modules = ["SwiftUI", "SwiftUICore", "AppKit", "Foundation", "Observation", "Swift", "Testing", "XCTest", framework]
        return modules.contains(where: { name.hasPrefix($0 + ".") }) ? name : framework + "." + name
    }
    var searchable: String {
        // Inline implementations are displayed with their API declaration but
        // their local names and switch cases are not searchable API symbols.
        let header = declaration.components(separatedBy: "\n").first ?? declaration
        return (framework + " " + owner + " " + header).lowercased()
    }
    var rendered: String {
        "\(framework) · \(filename):\(line)\n" + (owner.isEmpty ? "" : owner + "\n")
            + (shownAttributes + [declaration]).joined(separator: "\n")
    }
    /// Without the compiler's own markers (`@_alwaysEmitIntoClient`,
    /// `@inlinable`), which say nothing to a caller.
    var shownAttributes: [String] {
        attributes.filter { !$0.hasPrefix("@_") && $0 != "@inlinable" && $0 != "@usableFromInline" }
    }
}

actor LocalAPIReference {
    static let shared = LocalAPIReference()
    static let toolName = "api_reference"
    /// What the model reads about the tool (`AgentToolbox.toolSpecs`).
    static let toolDescription = "Look up the installed macOS SDK offline: declarations with their macOS @available lines. Query a symbol (onKeyPress), Type.member (View.onKeyPress), a type (KeyPress) or words."
    static let queryDescription = "A symbol, Type.member, a type or words"
    static let maximumOutputBytes = 12_000
    static let maximumQueryBytes = 256
    static let maximumResults = 8
    private let source: any LocalAPIReferenceSource
    private let beforeWorkerExit: (@Sendable () -> Void)?
    private var cachedIdentity: String?
    private var cached: [LocalAPIDeclaration] = []
    private struct Index: Sendable { let identity: String?; let declarations: [LocalAPIDeclaration] }
    private final class Cancellation: @unchecked Sendable {
        private let lock = NSLock(); private var value = false
        var cancelled: Bool { lock.withLock { value } }
        func cancel() { lock.withLock { value = true } }
    }
    private struct Waiter {
        let cancellation: Cancellation
        let continuation: CheckedContinuation<Index, Error>
    }
    private struct Flight {
        let worker: Task<Index, Error>
        var waiters: [UUID: Waiter]
        var revoked = false
    }
    private var activeFlight: UUID?
    private var flights: [UUID: Flight] = [:]
    private var waiterFlights: [UUID: UUID] = [:]
    #if DEBUG
    var pendingWaiterCount: Int { waiterFlights.count }
    var pendingFlightCount: Int { flights.count }
    #endif

    init(source: any LocalAPIReferenceSource = AppleSDKReferenceSource(), beforeWorkerExit: (@Sendable () -> Void)? = nil) {
        self.source = source; self.beforeWorkerExit = beforeWorkerExit
    }

    func query(_ query: String) async throws -> String {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.utf8.count <= Self.maximumQueryBytes else {
            return "Error: query must contain 1–256 UTF-8 bytes."
        }
        let index = try await loadIndex()
        guard index.identity != nil else {
            return "Local API reference unavailable: no readable macOS SDK/toolchain was found. Install Xcode or Command Line Tools and select it with xcode-select. No network lookup was performed."
        }
        return Self.search(trimmed, in: index.declarations)
    }

    private func loadIndex() async throws -> Index {
        try Task.checkCancellation()
        let waiter = UUID(), cancellation = Cancellation()
        let index = try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                register(waiter, cancellation: cancellation, continuation: continuation)
            }
        } onCancel: {
            cancellation.cancel()
            Task { await self.cancelWaiter(waiter) }
        }
        try Task.checkCancellation()
        return index
    }

    struct Lookup: Sendable {
        let declarations: [LocalAPIDeclaration]
        /// Indexes of `declarations` by lowercased symbol, and by the last
        /// component of their owner, lowercased.
        let bySymbol: [String: [Int]]
        let byOwner: [String: [Int]]
        /// File-level declarations and imported C ones: functions named
        /// after a type (NSDecimalRound) are among them.
        let topLevel: [Int]
    }

    enum IndexState: Sendable {
        case loaded(Lookup)
        case loading
        case unavailable
    }

    private var warming = false
    private var unavailable = false
    private var lookup: (identity: String, value: Lookup)?

    /// The index without waiting for it: while it is not loaded a load starts
    /// in the background, so a failed build never waits for the SDK.
    func indexState() -> IndexState {
        guard let identity = cachedIdentity else {
            if unavailable { return .unavailable }
            if !warming {
                warming = true
                Task.detached(priority: .utility) { [self] in
                    let index = try? await self.loadIndex()
                    await self.finishWarming(available: index?.identity != nil)
                }
            }
            return .loading
        }
        if lookup?.identity != identity {
            var bySymbol: [String: [Int]] = [:], byOwner: [String: [Int]] = [:], topLevel: [Int] = []
            for (index, declaration) in cached.enumerated() {
                bySymbol[declaration.symbol.lowercased(), default: []].append(index)
                if declaration.owner.isEmpty || declaration.owner.hasPrefix("Objective-C") {
                    topLevel.append(index)
                } else if let owner = declaration.owner.split(separator: ".").last.map({ $0.lowercased() }) {
                    byOwner[owner, default: []].append(index)
                }
            }
            lookup = (identity, Lookup(declarations: cached, bySymbol: bySymbol, byOwner: byOwner, topLevel: topLevel))
        }
        return lookup.map { .loaded($0.value) } ?? .loading
    }

    private func finishWarming(available: Bool) {
        warming = false
        if !available, cachedIdentity == nil { unavailable = true }
    }

    private func register(_ waiter: UUID, cancellation: Cancellation, continuation: CheckedContinuation<Index, Error>) {
        guard !cancellation.cancelled else { continuation.resume(throwing: CancellationError()); return }
        let registered = Waiter(cancellation: cancellation, continuation: continuation)
        if let activeFlight, var flight = flights[activeFlight] {
            if !flight.revoked, flight.waiters.values.contains(where: { !$0.cancellation.cancelled }) {
                flights[activeFlight]?.waiters[waiter] = registered; waiterFlights[waiter] = activeFlight; return
            }
            flight.revoked = true; flights[activeFlight] = flight; flight.worker.cancel(); self.activeFlight = nil
        }
        let id = UUID(), source = source, identity = cachedIdentity, previous = cached
        let beforeWorkerExit = beforeWorkerExit
        let worker = Task.detached(priority: .utility) { () throws -> Index in
            defer { beforeWorkerExit?() }
            try Task.checkCancellation()
            guard let location = try source.location() else { return Index(identity: nil, declarations: []) }
            try Task.checkCancellation()
            let declarations = location.identity == identity ? previous : try source.declarations(at: location)
            try Task.checkCancellation()
            return Index(identity: location.identity, declarations: declarations)
        }
        flights[id] = Flight(worker: worker, waiters: [waiter: registered])
        activeFlight = id; waiterFlights[waiter] = id
        // Delivery occurs only after the I/O worker, including its finalizers,
        // has actually exited. Bookkeeping cannot release the last join early.
        Task { [weak self] in
            let result = await worker.result
            await self?.complete(id, result: result)
        }
    }

    private func cancelWaiter(_ waiter: UUID) {
        guard let id = waiterFlights[waiter], var flight = flights[id], let value = flight.waiters[waiter] else { return }
        if flight.waiters.contains(where: { $0.key != waiter && !$0.value.cancellation.cancelled }) {
            flight.waiters.removeValue(forKey: waiter); waiterFlights.removeValue(forKey: waiter); flights[id] = flight
            value.continuation.resume(throwing: CancellationError())
        } else {
            // Revoke synchronously, but retain the last waiter through source,
            // pipe, descendant and direct-child joins. A new flight has a new ID.
            flight.revoked = true; flights[id] = flight
            if activeFlight == id { activeFlight = nil }
            flight.worker.cancel()
        }
    }

    private func complete(_ id: UUID, result: Result<Index, Error>) {
        guard let flight = flights.removeValue(forKey: id) else { return }
        let current = activeFlight == id
        if current { activeFlight = nil }
        if current, !flight.revoked, flight.waiters.values.contains(where: { !$0.cancellation.cancelled }),
           case .success(let index) = result, let identity = index.identity {
            cachedIdentity = identity; cached = index.declarations
        }
        for (id, waiter) in flight.waiters {
            waiterFlights.removeValue(forKey: id)
            if flight.revoked || waiter.cancellation.cancelled { waiter.continuation.resume(throwing: CancellationError()) }
            else { waiter.continuation.resume(with: result) }
        }
    }

    nonisolated static func parse(_ document: LocalAPIReferenceDocument) -> [LocalAPIDeclaration] {
        // Xcode 27 interfaces qualify names with module selectors
        // (`Foundation::Decimal`, `Swift::Int`); the reader names types as code does.
        let lines = compactingAvailability(strippingModuleSelectors(document.text)).components(separatedBy: "\n")
        let expression = try! NSRegularExpression(pattern: #"\b(func|var|let|typealias|struct|class(?!\s+(?:func|var|let|subscript)\b)|enum|protocol|macro|init|subscript|case)\s*(`?[A-Za-z_][A-Za-z0-9_]*`?)?"#)
        var result: [LocalAPIDeclaration] = []
        var scopes: [(end: Int, depth: Int, owner: String, attributes: [String])] = []
        var pending: [String] = []
        // Interfaces use balanced braces for type, accessor and inline bodies.
        // Lexing strings/comments prevents a default value such as "}" from
        // prematurely closing a declaration.
        let braces = braceDepths(lines)
        func endOfBody(_ index: Int) -> Int {
            guard braces[index].maximum > braces[index].before else { return index }
            let depth = braces[index].before
            return (index..<lines.count).first(where: { braces[$0].after <= depth }) ?? index
        }
        func declaration(_ index: Int, through end: Int) -> String {
            lines[index...end].filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
                .joined(separator: "\n").trimmingCharacters(in: .whitespacesAndNewlines)
        }
        // The Objective-C class or protocol a header line belongs to.
        var objcOwner: String?
        for (index, raw) in lines.enumerated() {
            while let last = scopes.last, last.end < index { scopes.removeLast() }
            var text = raw.trimmingCharacters(in: .whitespaces)
            if text.isEmpty || text.hasPrefix("//") { continue }
            if document.filename.hasSuffix(".h") {
                if (text.hasPrefix("@interface ") || text.hasPrefix("@protocol ")), !text.hasSuffix(";") {
                    let name = text.split(separator: " ").dropFirst().first.map { String($0.prefix { $0.isLetter || $0.isNumber || $0 == "_" }) }
                    objcOwner = name.flatMap { $0.isEmpty ? nil : $0 }
                    pending = []; continue
                }
                if text.hasPrefix("@end") { objcOwner = nil; pending = []; continue }
            }
            if text.hasPrefix("}") || text.hasPrefix("#") { pending = []; continue }
            // Only file-level declarations and direct type/extension members
            // are API entries. Executable/accessor bodies may contain local
            // declarations and switch cases, which are not exposed symbols.
            guard braces[index].before == (scopes.last?.depth ?? 0) else { pending = []; continue }
            // An Objective-C property starts with "@property", which is not a Swift attribute.
            let headerProperty = document.filename.hasSuffix(".h") && text.hasPrefix("@property") ? text : nil
            let (inlineAttributes, remainder) = leadingAttributes(in: text)
            text = headerProperty ?? remainder
            if text.isEmpty { pending += inlineAttributes; continue }
            let ownAttributes = Array((pending + inlineAttributes).prefix(12))
            let owner = scopes.last?.owner ?? ""
            var seenAttributes = Set<String>()
            let attributes = Array((scopes.flatMap(\.attributes) + pending).filter {
                seenAttributes.insert($0).inserted
            }.prefix(12))
            if text.hasPrefix("extension ") {
                let name = String(text.dropFirst(10).prefix(while: { $0 != " " && $0 != ":" && $0 != "{" && $0 != "<" }))
                let end = endOfBody(index)
                result.append(.init(framework: document.framework, filename: document.filename, line: index + 1,
                    owner: "", symbol: name, attributes: attributes, declaration: declaration(index, through: end),
                    isType: false, isExtension: true))
                if end > index { scopes.append((end, braces[index].before + 1, name, ownAttributes)) }
                pending = []; continue
            }
            if let match = expression.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)),
               text.contains("public ") || text.contains("open ") || text.hasPrefix("case ") {
                let kind = (text as NSString).substring(with: match.range(at: 1))
                let symbol = ["init", "subscript"].contains(kind) || match.range(at: 2).location == NSNotFound
                    ? kind : (text as NSString).substring(with: match.range(at: 2)).replacingOccurrences(of: "`", with: "")
                let isType = ["struct", "class", "enum", "protocol"].contains(kind)
                let end = endOfBody(index)
                result.append(.init(framework: document.framework, filename: document.filename, line: index + 1,
                    owner: owner, symbol: symbol, attributes: attributes, declaration: declaration(index, through: end),
                    isType: isType))
                if isType, end > index { scopes.append((end, braces[index].before + 1, owner.isEmpty ? symbol : owner + "." + symbol, ownAttributes)) }
                pending = []
            } else if document.filename.hasSuffix(".h"), text.hasPrefix("+") || text.hasPrefix("-") {
                result.append(.init(framework: document.framework, filename: document.filename, line: index + 1,
                    owner: "Objective-C SDK declaration (imported into Swift)", symbol: text,
                    attributes: [], declaration: String(text.prefix(2_000))))
                pending = []
            } else if document.filename.hasSuffix(".h"), text.hasPrefix("@property") {
                // A property, imported into Swift by its name (NSAppearance's effectiveAppearance).
                let core = (text.components(separatedBy: " API_").first ?? text).components(separatedBy: " NS_").first ?? text
                if let name = core.split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }).last {
                    result.append(.init(framework: document.framework, filename: document.filename, line: index + 1,
                        owner: (objcOwner.map { $0 + " " } ?? "") + "(Objective-C SDK declaration, imported into Swift)",
                        symbol: String(name), attributes: [], declaration: String(text.prefix(2_000))))
                }
                pending = []
            } else if document.filename.hasSuffix(".h"), text.hasPrefix("APPKIT_EXTERN ") {
                // A constant or function such as NSAppearanceNameDarkAqua, imported into Swift by name.
                let core = (text.components(separatedBy: " API_").first ?? text).components(separatedBy: ";").first ?? text
                let head = core.firstIndex(of: "(").map { String(core[..<$0]) } ?? core
                if let name = head.split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }).last {
                    result.append(.init(framework: document.framework, filename: document.filename, line: index + 1,
                        owner: "Objective-C SDK declaration (imported into Swift)", symbol: String(name),
                        attributes: [], declaration: String(text.dropFirst("APPKIT_EXTERN ".count).prefix(2_000))))
                }
                pending = []
            } else if document.filename.hasSuffix(".h"), text.hasPrefix("FOUNDATION_EXPORT "), text.contains("("),
                      let name = text[..<text.firstIndex(of: "(")!].split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }).last {
                // A C function such as NSDecimalRound, imported into Swift by name.
                result.append(.init(framework: document.framework, filename: document.filename, line: index + 1,
                    owner: "Objective-C SDK declaration (imported into Swift)", symbol: String(name),
                    attributes: [], declaration: String(text.dropFirst("FOUNDATION_EXPORT ".count).prefix(2_000))))
                pending = []
            } else { pending = [] }
        }
        return result
    }

    private nonisolated static func leadingAttributes(in text: String) -> ([String], String) {
        var attributes: [String] = [], cursor = text.startIndex
        while cursor < text.endIndex, text[cursor] == "@" {
            let start = cursor
            cursor = text.index(after: cursor)
            while cursor < text.endIndex, text[cursor].isLetter || text[cursor].isNumber || text[cursor] == "_" || text[cursor] == "." {
                cursor = text.index(after: cursor)
            }
            let nameEnd = cursor
            while cursor < text.endIndex, text[cursor].isWhitespace { cursor = text.index(after: cursor) }
            if cursor < text.endIndex, text[cursor] == "(" {
                var depth = 0, quoted = false, escaped = false
                repeat {
                    let character = text[cursor]
                    if escaped { escaped = false }
                    else if character == "\\", quoted { escaped = true }
                    else if character == "\"" { quoted.toggle() }
                    else if !quoted {
                        if character == "(" { depth += 1 }
                        if character == ")" { depth -= 1 }
                    }
                    cursor = text.index(after: cursor)
                } while cursor < text.endIndex && depth > 0
                attributes.append(String(text[start..<cursor].prefix(1_024)))
                while cursor < text.endIndex, text[cursor].isWhitespace { cursor = text.index(after: cursor) }
            } else {
                attributes.append(String(text[start..<nameEnd].prefix(1_024)))
            }
        }
        return (attributes, String(text[cursor...]))
    }

    private nonisolated static func compactingAvailability(_ text: String) -> String {
        var output = "", cursor = text.startIndex
        while let attribute = text.range(of: "@available", range: cursor..<text.endIndex) {
            output += text[cursor..<attribute.lowerBound]
            var end = attribute.upperBound
            while end < text.endIndex, text[end].isWhitespace { end = text.index(after: end) }
            guard end < text.endIndex, text[end] == "(" else {
                output += text[attribute.lowerBound..<end]; cursor = end; continue
            }
            let argumentsStart = text.index(after: end)
            var depth = 0, quoted = false, escaped = false
            repeat {
                let character = text[end]
                if escaped { escaped = false }
                else if character == "\\", quoted { escaped = true }
                else if character == "\"" { quoted.toggle() }
                else if !quoted {
                    if character == "(" { depth += 1 }
                    if character == ")" { depth -= 1 }
                }
                end = text.index(after: end)
            } while end < text.endIndex && depth > 0
            let argumentsEnd = text.index(before: end)
            let arguments = String(text[argumentsStart..<argumentsEnd])
            if let compact = compactAvailabilityArguments(arguments) {
                output += "@available(" + compact + ")"
            }
            // Compact attributes stay on their source line. Preserve any
            // embedded newlines so declaration locations remain exact.
            output += text[attribute.lowerBound..<end].filter { $0 == "\n" }
            cursor = end
        }
        return output + text[cursor...]
    }

    /// Only what holds on a Mac: `@available(iOS 17.0, macOS 14.0, *)`
    /// becomes `@available(macOS 14.0, *)`; another platform's own rules go.
    private nonisolated static func compactAvailabilityArguments(_ arguments: String) -> String? {
        var parts: [String] = [], part = "", quoted = false, escaped = false
        for character in arguments {
            if escaped { part.append(character); escaped = false; continue }
            if character == "\\", quoted { part.append(character); escaped = true; continue }
            if character == "\"" { quoted.toggle() }
            if character == ",", !quoted {
                parts.append(part.trimmingCharacters(in: .whitespacesAndNewlines)); part = ""
            } else { part.append(character) }
        }
        parts.append(part.trimmingCharacters(in: .whitespacesAndNewlines))
        func platform(_ part: String) -> String { part.split(whereSeparator: \.isWhitespace).first.map(String.init) ?? "" }
        // Xcode 27's SDK writes new and deprecated APIs as `anyAppleOS`, which
        // holds on a Mac too: it is shown as macOS.
        func onMac(_ part: String) -> String {
            platform(part) == "anyAppleOS" ? "macOS" + part.dropFirst("anyAppleOS".count) : part
        }
        let here: Set<String> = ["macOS", "anyAppleOS", "swift", "*"]
        // Short form: platform-version pairs and `*`.
        if let first = parts.first, first.split(whereSeparator: \.isWhitespace).count > 1 {
            var kept: [String] = []
            for part in parts where part != "*" && here.contains(platform(part)) && !kept.contains(onMac(part)) {
                kept.append(onMac(part))
            }
            guard !kept.isEmpty else { return nil }
            return (kept + (parts.contains("*") ? ["*"] : [])).joined(separator: ", ")
        }
        // Long form: one platform with its rules.
        guard let first = parts.first, here.contains(platform(first)) else { return nil }
        let keys = ["introduced", "deprecated", "obsoleted", "unavailable", "renamed", "message"]
        let rules = parts.dropFirst().filter { value in keys.contains(where: { value == $0 || value.hasPrefix($0 + ":") }) }
        return rules.isEmpty ? nil : ([onMac(first)] + rules).joined(separator: ", ")
    }

    /// `Foundation::Decimal` as `Decimal`, `Swift::Set<Swift::Int>` as
    /// `Set<Int>`: a module selector is the identifier before `::`.
    nonisolated static func strippingModuleSelectors(_ text: String) -> String {
        guard text.contains("::") else { return text }
        var output: [UInt8] = [], identifierStart: Int?
        output.reserveCapacity(text.utf8.count)
        let bytes = Array(text.utf8)
        func isIdentifier(_ byte: UInt8) -> Bool {
            (byte >= 0x30 && byte <= 0x39) || (byte >= 0x41 && byte <= 0x5A) || (byte >= 0x61 && byte <= 0x7A) || byte == 0x5F
        }
        var index = 0
        while index < bytes.count {
            let byte = bytes[index]
            if byte == 0x3A, index + 1 < bytes.count, bytes[index + 1] == 0x3A, let start = identifierStart {
                output.removeSubrange(start...)
                identifierStart = nil
                index += 2
                continue
            }
            if isIdentifier(byte) {
                if identifierStart == nil { identifierStart = output.count }
            } else {
                identifierStart = nil
            }
            output.append(byte)
            index += 1
        }
        return String(decoding: output, as: UTF8.self)
    }

    private nonisolated static func braceDepths(_ lines: [String]) -> [(before: Int, after: Int, maximum: Int)] {
        var depth = 0, blockComment = false
        return lines.map { line in
            let before = depth
            var maximum = depth, quoted = false, escaped = false
            let characters = Array(line)
            var index = 0
            while index < characters.count {
                let character = characters[index], next = index + 1 < characters.count ? characters[index + 1] : " "
                if blockComment {
                    if character == "*", next == "/" { blockComment = false; index += 1 }
                } else if escaped { escaped = false }
                else if quoted {
                    if character == "\\" { escaped = true }
                    else if character == "\"" { quoted = false }
                } else if character == "/", next == "/" { break }
                else if character == "/", next == "*" { blockComment = true; index += 1 }
                else if character == "\"" { quoted = true }
                else if character == "{" { depth += 1; maximum = max(maximum, depth) }
                else if character == "}" { depth -= 1 }
                index += 1
            }
            return (before, depth, maximum)
        }
    }

    private nonisolated static func matches(_ name: String, query: String) -> Bool {
        name.lowercased() == query || name.lowercased().hasSuffix("." + query)
    }

    /// A query as models write it, reduced to what is looked up:
    /// `func onKeyPress(_:action:)` is `onkeypress` with the labels `_`, `action`.
    nonisolated static func normalizedQuery(_ query: String) -> (text: String, labels: [String]) {
        var text = query.trimmingCharacters(in: .whitespacesAndNewlines)
        for keyword in ["func ", "var ", "let ", "static ", "class ", "struct ", "enum ", "protocol ", "case "]
        where text.hasPrefix(keyword) {
            text = String(text.dropFirst(keyword.count)).trimmingCharacters(in: .whitespaces)
        }
        while text.hasPrefix(".") { text.removeFirst() }
        var labels: [String] = []
        if text.hasSuffix(")"), let open = text.firstIndex(of: "("), open != text.startIndex {
            labels = text[text.index(after: open)..<text.index(before: text.endIndex)]
                .split(separator: ":").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
            text = String(text[..<open])
        }
        return (text.lowercased(), labels)
    }

    nonisolated static func search(_ query: String, in declarations: [LocalAPIDeclaration]) -> String {
        let (normalized, labels) = normalizedQuery(query)
        let words = normalized.split(whereSeparator: { !$0.isLetter && !$0.isNumber && $0 != "_" }).map(String.init)
        guard !words.isEmpty else { return "Error: query must include a symbol or words." }
        let exactTypes = declarations.filter { $0.isType && matches($0.qualifiedSymbol, query: normalized) }
        let selected: [LocalAPIDeclaration]
        if !exactTypes.isEmpty {
            let names = exactTypes.map(\.qualifiedSymbol)
            selected = exactTypes + declarations.filter { declaration in
                declaration.isExtension && names.contains(where: { name in
                    let extensionName = declaration.symbol.lowercased(), typeName = name.lowercased()
                    return matches(extensionName, query: typeName) || extensionName.hasPrefix(typeName + ".")
                })
            }
        } else {
            selected = declarations.compactMap { declaration -> (Int, LocalAPIDeclaration)? in
                // Type/extension bodies are rendered only for a type query;
                // member lookup returns every overload without huge containers.
                guard !declaration.isType, !declaration.isExtension else { return nil }
                let header = declaration.declaration.components(separatedBy: "\n").first ?? declaration.declaration
                let labelScore = labels.filter { header.contains($0 + " ") || header.contains($0 + ":") }.count * 5
                if matches(declaration.qualifiedSymbol, query: normalized) { return (1_000 + labelScore, declaration) }
                let text = declaration.searchable, symbol = declaration.symbol.lowercased()
                var score = 0, matched = 0, namesSymbol = false
                for word in words {
                    let candidates = word == "keyboard" ? ["keyboard", "keypress", "keyequivalent", "keyevent"] : [word]
                    if symbol == word {
                        score += 100; matched += 1; namesSymbol = true
                    } else if candidates.contains(where: text.contains) || declaration.filename.lowercased().contains(word) {
                        score += 10; matched += 1
                        if symbol.contains(word) { score += 20 }
                        if word == "keyboard", declaration.symbol == "onKeyPress" { score += 80 }
                    }
                }
                // Every word, or the symbol itself among other words: a model
                // that adds "modifier" or a type still finds the member.
                guard matched == words.count || namesSymbol else { return nil }
                return (score + (matched == words.count ? 50 : 0) + labelScore, declaration)
            }.sorted { lhs, rhs in
                if lhs.0 != rhs.0 { return lhs.0 > rhs.0 }
                if lhs.1.framework != rhs.1.framework { return lhs.1.framework < rhs.1.framework }
                if lhs.1.filename != rhs.1.filename { return lhs.1.filename < rhs.1.filename }
                return lhs.1.line < rhs.1.line
            }.map(\.1)
        }
        guard !selected.isEmpty else {
            return "No matching declaration in the indexed local SDK sources. Try the exact symbol or a framework plus symbol. Not every imported Objective-C API has a Swift interface; absence is not proof that an API does not exist."
        }
        var output = "Installed SDK declarations with their macOS availability.\n\n"
        let suffix = "\n[truncated; More matches omitted; narrow the query]\n"
        var seen = Set<String>(), count = 0
        let limit = exactTypes.isEmpty ? maximumResults : Int.max
        for declaration in selected {
            let block = declaration.rendered + "\n\n"
            guard seen.insert(declaration.framework + "|" + declaration.owner + "|" + declaration.declaration).inserted else { continue }
            guard count < limit else { return output + suffix }
            if output.utf8.count + block.utf8.count + suffix.utf8.count > maximumOutputBytes {
                return output + AgentToolbox.boundedUTF8(block, maximumBytes: maximumOutputBytes - output.utf8.count - suffix.utf8.count) + suffix
            }
            output += block; count += 1
        }
        return output
    }

}

struct AppleSDKReferenceSource: LocalAPIReferenceSource {
    func location() throws -> LocalAPIReferenceLocation? {
        guard let sdkPath = try Self.xcrun(["--sdk", "macosx", "--show-sdk-path"]),
              let compiler = try Self.xcrun(["--find", "swiftc"]) else { return nil }
        let sdk = URL(fileURLWithPath: sdkPath).resolvingSymlinksInPath()
        let toolchain = URL(fileURLWithPath: compiler).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent().resolvingSymlinksInPath()
        guard sdk.pathExtension == "sdk", FileManager.default.fileExists(atPath: sdk.path),
              toolchain.pathExtension == "xctoolchain" || toolchain.lastPathComponent == "CommandLineTools" else { return nil }
        let metadata = [sdk.appendingPathComponent("SDKSettings.plist"), toolchain.appendingPathComponent("Info.plist")].map {
            (try? $0.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate?.timeIntervalSince1970) ?? 0
        }
        return .init(identity: sdk.path + "|" + toolchain.path + "|" + metadata.description, sdk: sdk, toolchain: toolchain)
    }

    func documents(at location: LocalAPIReferenceLocation) throws -> [LocalAPIReferenceDocument] {
        let sdk = location.sdk
        let platformDeveloper = sdk.deletingLastPathComponent().deletingLastPathComponent()
        var folders: [(String, URL)] = []
        for framework in ["SwiftUI", "SwiftUICore", "AppKit", "Foundation", "Observation"] {
            folders.append((framework, sdk.appendingPathComponent("System/Library/Frameworks/\(framework).framework/Modules/\(framework).swiftmodule")))
        }
        for framework in ["Swift", "Observation", "Foundation", "Testing", "XCTest"] {
            folders.append((framework, sdk.appendingPathComponent("usr/lib/swift/\(framework).swiftmodule")))
            folders.append((framework, location.toolchain.appendingPathComponent("usr/lib/swift/macosx/\(framework).swiftmodule")))
        }
        for framework in ["Testing", "XCTest"] {
            folders.append((framework, platformDeveloper.appendingPathComponent("Library/Frameworks/\(framework).framework/Modules/\(framework).swiftmodule")))
        }
        var documents: [LocalAPIReferenceDocument] = [], seen = Set<String>(), selectedFrameworks = Set<String>(), totalBytes = 0
        let allowed = [sdk, location.toolchain, platformDeveloper.appendingPathComponent("Library/Frameworks")].map { $0.resolvingSymlinksInPath().path + "/" }
        @discardableResult
        func append(_ framework: String, _ file: URL) -> Bool {
            let canonical = file.resolvingSymlinksInPath()
            guard allowed.contains(where: { canonical.path.hasPrefix($0) }), seen.insert(canonical.path).inserted,
                  let values = try? canonical.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey]), values.isRegularFile == true,
                  let size = values.fileSize, size <= 12 * 1_024 * 1_024, totalBytes + size <= 48 * 1_024 * 1_024,
                  let data = try? Data(contentsOf: canonical), data.count == size,
                  let text = String(data: data, encoding: .utf8) else { return false }
            totalBytes += size
            documents.append(.init(framework: framework, filename: file.lastPathComponent, text: text))
            return true
        }
        for (framework, folder) in folders {
            try Task.checkCancellation()
            guard !selectedFrameworks.contains(framework) else { continue }
            let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
            if let file = Self.preferredInterface(in: files), append(framework, file) {
                selectedFrameworks.insert(framework)
            }
        }
        // AppKit's Objective-C classes (events, appearance and dark mode, colours,
        // fonts, windows, views, the application, the pasteboard…) and Foundation's
        // decimal arithmetic (NSDecimalRound and the like) are absent from their
        // Swift overlays. Keep the original declarations instead of inventing a
        // Swift spelling. Only these fixed public SDK headers are supplemental.
        for header in Self.appKitHeaders {
            append("AppKit", sdk.appendingPathComponent("System/Library/Frameworks/AppKit.framework/Headers/\(header).h"))
        }
        append("Foundation", sdk.appendingPathComponent("System/Library/Frameworks/Foundation.framework/Headers/NSDecimal.h"))
        // Package.swift's API (platforms, products, targets) from the toolchain.
        let manifestAPI = location.toolchain.appendingPathComponent("usr/lib/swift/pm/ManifestAPI/PackageDescription.swiftmodule")
        if let files = try? FileManager.default.contentsOfDirectory(at: manifestAPI, includingPropertiesForKeys: nil),
           let file = Self.preferredInterface(in: files) {
            append("PackageDescription", file)
        }
        return documents
    }

    /// The AppKit headers indexed besides the Swift overlay: the classes a macOS app
    /// most often reaches for whose members the overlay does not declare.
    static let appKitHeaders = ["NSEvent", "NSAppearance", "NSApplication", "NSColor", "NSFont", "NSWindow", "NSView",
        "NSResponder", "NSControl", "NSButton", "NSTextField", "NSScreen", "NSPasteboard", "NSWorkspace",
        "NSRunningApplication", "NSAlert", "NSMenu", "NSImage", "NSCursor", "NSSound", "NSGridView"]

    static func preferredInterface(in files: [URL]) -> URL? {
        // Use the host platform's public interface once per framework. Other
        // architectures and Catalyst copies duplicate declarations and can
        // exhaust the bounded source budget before later frameworks are read.
        for architecture in ["arm64e", "arm64", "x86_64"] {
            if let file = files.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }).first(where: {
                let name = $0.lastPathComponent
                return (name.hasPrefix(architecture + "-") || name.hasPrefix(architecture + "."))
                    && name.hasSuffix("-apple-macos.swiftinterface")
            }) { return file }
        }
        return nil
    }

    private static func xcrun(_ arguments: [String]) throws -> String? {
        let output = try SDKReferenceCommand.run(executable: URL(fileURLWithPath: "/usr/bin/xcrun"), arguments: arguments)
        return output.isEmpty ? nil : output
    }
}

/// Keep the directly spawned group leader unreaped until group cleanup. Its
/// reserved PID is a birth anchor even after a fast target exits; a reused group
/// can never be signalled. No Foundation wait-loop or pipe reader is detached.
enum SDKReferenceCommand {
    private static func info(_ pid: pid_t) -> proc_bsdinfo? {
        var value = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.stride)
        guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &value, size) == size else { return nil }
        return value
    }
    static func run(executable: URL, arguments: [String], timeout: TimeInterval = 3,
                    afterBirth: (@Sendable (TerminalBackgroundProcesses.Identity) throws -> Void)? = nil) throws -> String {
        try Task.checkCancellation()
        let registry = TerminalBackgroundProcesses.shared, launch = try registry.beginLaunch()
        let template = Process(), output = Pipe(), input = Pipe()
        template.executableURL = executable; template.arguments = arguments
        template.environment = ["PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C", launch.environmentEntry.0: launch.environmentEntry.1]
        var pid: pid_t = 0, status: Int32 = 0
        var birth: TerminalBackgroundProcesses.Identity?
        let result = Result<String, Error> {
            try OwnedProcessLaunchGate.prepare(template)
            let null = Darwin.open("/dev/null", O_RDWR | O_CLOEXEC)
            guard null >= 0 else { throw POSIXError(.EIO) }; defer { Darwin.close(null) }
            var actions: posix_spawn_file_actions_t?, attributes: posix_spawnattr_t?
            guard posix_spawn_file_actions_init(&actions) == 0 else { throw POSIXError(.EIO) }
            defer { posix_spawn_file_actions_destroy(&actions) }
            guard posix_spawnattr_init(&attributes) == 0 else { throw POSIXError(.EIO) }
            defer { posix_spawnattr_destroy(&attributes) }
            let descriptors = [input.fileHandleForReading.fileDescriptor, input.fileHandleForWriting.fileDescriptor,
                               output.fileHandleForReading.fileDescriptor, output.fileHandleForWriting.fileDescriptor]
            for descriptor in descriptors { guard fcntl(descriptor, F_SETFD, FD_CLOEXEC) == 0 else { throw POSIXError(.EIO) } }
            guard posix_spawn_file_actions_adddup2(&actions, descriptors[0], STDIN_FILENO) == 0,
                  posix_spawn_file_actions_adddup2(&actions, descriptors[3], STDOUT_FILENO) == 0,
                  posix_spawn_file_actions_adddup2(&actions, null, STDERR_FILENO) == 0,
                  posix_spawnattr_setpgroup(&attributes, 0) == 0,
                  posix_spawnattr_setflags(&attributes, Int16(POSIX_SPAWN_SETPGROUP)) == 0 else { throw POSIXError(.EIO) }
            for descriptor in descriptors + [null] where descriptor > 2 {
                guard posix_spawn_file_actions_addclose(&actions, descriptor) == 0 else { throw POSIXError(.EIO) }
            }
            guard let helper = template.executableURL else { throw POSIXError(.ENOENT) }
            let arguments = [helper.path] + (template.arguments ?? [])
            var argv = arguments.map { strdup($0) } + [nil]
            var environment = (template.environment ?? [:]).sorted { $0.key < $1.key }.map { strdup($0.key + "=" + $0.value) } + [nil]
            defer { for pointer in argv { free(pointer) }; for pointer in environment { free(pointer) } }
            try registry.launch(launch) {
                let code = argv.withUnsafeMutableBufferPointer { args in environment.withUnsafeMutableBufferPointer { env in
                    posix_spawn(&pid, helper.path, &actions, &attributes, args.baseAddress!, env.baseAddress!)
                } }
                guard code == 0 else { throw POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO) }
            }
            guard let identity = TerminalBackgroundProcesses.Identity.capture(pid) else { throw GitChildControl.CleanupFailure() }
            birth = identity
            guard identity.processGroup == pid, registry.observeLaunchRoot(launch, pid: pid) else { throw GitChildControl.CleanupFailure() }
            try afterBirth?(identity); try Task.checkCancellation()
            let descriptor = descriptors[2], flags = fcntl(descriptor, F_GETFL)
            guard flags >= 0, fcntl(descriptor, F_SETFL, flags | O_NONBLOCK) == 0 else { throw POSIXError(.EIO) }
            try registry.launch(launch) { try OwnedProcessLaunchGate.release(to: input.fileHandleForWriting) }
            try? input.fileHandleForReading.close(); try? input.fileHandleForWriting.close(); try? output.fileHandleForWriting.close()
            let deadline = ProcessInfo.processInfo.systemUptime + max(0, timeout)
            var data = Data(), eof = false, bytes = [UInt8](repeating: 0, count: 4096)
            while true {
                try Task.checkCancellation()
                guard ProcessInfo.processInfo.systemUptime < deadline else { throw POSIXError(.ETIMEDOUT) }
                if !eof {
                    var readiness = pollfd(fd: descriptor, events: Int16(POLLIN | POLLHUP), revents: 0)
                    let ready = poll(&readiness, 1, 50)
                    if ready < 0 { if errno == EINTR { continue }; throw POSIXError(.EIO) }
                    if ready > 0 {
                        let count = bytes.withUnsafeMutableBytes { Darwin.read(descriptor, $0.baseAddress, $0.count) }
                        if count < 0 { if errno == EINTR || errno == EAGAIN { continue }; throw POSIXError(.EIO) }
                        if count == 0 { eof = true }
                        else { guard count <= 4096 - data.count else { throw CocoaError(.fileReadTooLarge) }; data.append(contentsOf: bytes.prefix(count)) }
                    }
                } else { Thread.sleep(forTimeInterval: 0.005) }
                if eof {
                    var receipt = siginfo_t()
                    guard waitid(P_PID, id_t(pid), &receipt, WEXITED | WNOHANG | WNOWAIT) == 0 else { throw GitChildControl.CleanupFailure() }
                    if receipt.si_pid == pid { break }
                }
            }
            guard let text = String(data: data, encoding: .utf8) else { throw POSIXError(.EIO) }
            return text.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        var groupJoined = true, reaped = true
        if pid > 1 {
            // Nobody else owns waitpid for this exclusive direct child. Check
            // its birth (including a zombie) before each group signal.
            func ownsRoot() -> Bool {
                var receipt = siginfo_t()
                guard waitid(P_PID, id_t(pid), &receipt, WEXITED | WNOHANG | WNOWAIT) == 0 else { return false }
                if receipt.si_pid == pid { return true } // exited, still our exclusive waitable child
                if let info = Self.info(pid), info.pbi_ppid == UInt32(getpid()),
                   birth.map({ $0.startSeconds == info.pbi_start_tvsec && $0.startMicroseconds == info.pbi_start_tvusec }) ?? true { return true }
                // Exit can race the live birth query; WNOWAIT pins that same PID.
                receipt = siginfo_t()
                return waitid(P_PID, id_t(pid), &receipt, WEXITED | WNOHANG | WNOWAIT) == 0 && receipt.si_pid == pid
            }
            if ownsRoot() {
                Darwin.kill(-pid, SIGTERM)
                Thread.sleep(forTimeInterval: 0.02)
                if ownsRoot() { Darwin.kill(-pid, SIGKILL) }
                let deadline = ProcessInfo.processInfo.systemUptime + 1.5
                repeat {
                    var members = [pid_t](repeating: 0, count: 4096)
                    let count = members.withUnsafeMutableBytes { proc_listpgrppids(pid, $0.baseAddress, Int32($0.count)) }
                    groupJoined = count >= 0 && Int(count) < members.count && !members.prefix(max(0, Int(count))).filter { $0 > 1 && $0 != pid }.contains(where: { member in
                        if let info = Self.info(member) { return info.pbi_status != UInt32(SZOMB) }
                        return Darwin.kill(member, 0) == 0 || errno != ESRCH
                    })
                    if groupJoined { break }; Thread.sleep(forTimeInterval: 0.005)
                } while ProcessInfo.processInfo.systemUptime < deadline
            } else { groupJoined = false }
            var waited: pid_t
            repeat { waited = waitpid(pid, &status, 0) } while waited < 0 && errno == EINTR
            reaped = waited == pid
        }
        for pipe in [input, output] { try? pipe.fileHandleForReading.close(); try? pipe.fileHandleForWriting.close() }
        let clean = registry.terminateLaunch(launch); registry.finishLaunch(launch)
        guard clean, groupJoined, reaped else { throw GitChildControl.CleanupFailure() }
        try Task.checkCancellation()
        let text = try result.get()
        guard status & 0x7f == 0, status >> 8 == 0 else { throw POSIXError(.EIO) }
        return text
    }
}
