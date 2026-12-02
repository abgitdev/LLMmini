import Foundation
import Observation
import Security
import Darwin
import CryptoKit

protocol MCPSecretStore: Sendable {
    func read(account: String) throws -> Data?
    func write(_ data: Data?, account: String) throws
}

struct MCPKeychainStore: MCPSecretStore {
    private let service = "io.github.abgitdev.llmmini.mcp.environment"
    private func query(_ account: String) -> [String: Any] {
        [kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
         kSecAttrAccount as String: account]
    }
    func read(account: String) throws -> Data? {
        var query = query(account)
        query[kSecReturnData as String] = true
        var result: CFTypeRef?
        let status = SecItemCopyMatching(query as CFDictionary, &result)
        if status == errSecItemNotFound { return nil }
        guard status == errSecSuccess else { throw MCPRegistryError.secretStorage }
        return result as? Data
    }
    func write(_ data: Data?, account: String) throws {
        let query = query(account)
        guard let data else {
            let status = SecItemDelete(query as CFDictionary)
            guard status == errSecSuccess || status == errSecItemNotFound else { throw MCPRegistryError.secretStorage }
            return
        }
        let status = SecItemUpdate(query as CFDictionary, [kSecValueData as String: data] as CFDictionary)
        if status == errSecItemNotFound {
            var item = query
            item[kSecValueData as String] = data
            item[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
            guard SecItemAdd(item as CFDictionary, nil) == errSecSuccess else { throw MCPRegistryError.secretStorage }
        } else if status != errSecSuccess { throw MCPRegistryError.secretStorage }
    }
}

enum MCPRegistryError: LocalizedError {
    case command, fields, secretStorage, storage, readySetup, permissionConfirmation
    var errorDescription: String? {
        switch self {
        case .readySetup: String(localized: "Choose the shared folders or a Memory storage file before saving.")
        case .command: String(localized: "Choose an available executable or an absolute command path.")
        case .fields: String(localized: "Enter a name and valid environment variables.")
        case .secretStorage: String(localized: "Could not access the MCP secrets in Keychain.")
        case .storage: String(localized: "Could not save the MCP server registry.")
        case .permissionConfirmation: String(localized: "Review the current MCP tools before allowing this server.")
        }
    }
}

enum MCPCommandResolver {
    /// The canonical target is useful for display and hashing.
    static func resolve(_ command: String, path: String) throws -> URL {
        try launchURL(command, path: path).resolvingSymlinksInPath().standardizedFileURL
    }

    /// Preserve the path the kernel will exec, including any launcher symlinks.
    static func launchURL(_ command: String, path: String) throws -> URL {
        guard !command.isEmpty, !command.contains("\0") else { throw MCPRegistryError.command }
        let candidates: [String]
        if command.hasPrefix("/") { candidates = [command] }
        else {
            guard !command.contains("/") else { throw MCPRegistryError.command }
            candidates = path.split(separator: ":").filter { $0.hasPrefix("/") }
                .map { String($0) + "/" + command }
        }
        for candidate in candidates where !candidate.contains("\0") {
            let url = URL(fileURLWithPath: candidate)
            var metadata = stat()
            if stat(url.path, &metadata) == 0, (metadata.st_mode & S_IFMT) == S_IFREG,
               FileManager.default.isExecutableFile(atPath: url.path) { return url }
        }
        throw MCPRegistryError.command
    }

    /// The standard places programs are installed; nothing of the user's.
    static let standardPath = "/opt/homebrew/bin:/opt/homebrew/sbin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"

    /// The PATH a registration is saved with. A command given by its absolute
    /// path starts no shell: it gets its own folder and the standard places.
    /// Only a command given by name runs the login shell once, to find it.
    static func registrationPath(for command: String,
                                 readLoginPath: () async throws -> String = { try await loginPath() }) async throws -> String {
        guard command.hasPrefix("/") else { return try await readLoginPath() }
        let folder = URL(fileURLWithPath: command).deletingLastPathComponent().path
        return folder.contains(":") ? standardPath : folder + ":" + standardPath
    }

    static func loginPath(shell: URL? = nil) async throws -> String {
        // Drain a bounded pipe while the shell runs. Startup output must not
        // grow a temporary file or wait for the full shell timeout on overflow.
        let process = Process(), input = Pipe(), output = Pipe(), exit = FoundationProcessExit()
        defer {
            try? output.fileHandleForReading.close(); try? output.fileHandleForWriting.close()
        }
        process.executableURL = shell ?? URL(fileURLWithPath: getpwuid(getuid()).flatMap { $0.pointee.pw_shell }.map { String(cString: $0) } ?? "/bin/zsh")
        process.arguments = ["-l", "-c", "/usr/bin/printf '\\0'; /usr/bin/printenv PATH"]
        process.standardInput = input
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        process.terminationHandler = { _ in exit.signal() }
        let registry = TerminalBackgroundProcesses.shared, launch = try registry.beginLaunch()
        process.environment = ProcessInfo.processInfo.environment
        process.environment?[launch.environmentEntry.0] = launch.environmentEntry.1
        var started = false
        var failure: (any Error)?
        var reader: Task<Data, any Error>?
        await withTaskCancellationHandler {
            do {
                try Task.checkCancellation()
                try OwnedProcessLaunchGate.prepare(process)
                try registry.launch(launch) { try process.run() }
                started = true
                guard registry.observeLaunchRoot(launch, pid: process.processIdentifier) else { throw MCPRegistryError.command }
                let descriptor = try MCPDescriptorPolling.duplicate(output.fileHandleForReading)
                try? output.fileHandleForReading.close(); try? output.fileHandleForWriting.close()
                let deadline = ContinuousClock.now + .seconds(10)
                reader = Task.detached(priority: .utility) {
                    try await MCPDescriptorPolling.perform { cancellation in
                        defer { Darwin.close(descriptor) }
                        var captured = Data()
                        while true {
                            let chunk = try MCPDescriptorPolling.read(fileDescriptor: descriptor, maximumBytes: 8 * 1_024,
                                checkCancellation: {
                                    try cancellation.check()
                                    guard ContinuousClock.now < deadline else { throw MCPRegistryError.command }
                                })
                            if chunk.isEmpty { return captured }
                            guard chunk.count < 64 * 1_024 - captured.count else {
                                _ = registry.terminateLaunch(launch)
                                throw MCPRegistryError.command
                            }
                            captured.append(chunk)
                        }
                    }
                }
                try OwnedProcessLaunchGate.release(to: input.fileHandleForWriting)
                try? input.fileHandleForWriting.close()
                let completed = await Task.detached(priority: .utility) { exit.wait(seconds: 10) }.value
                guard completed, process.terminationStatus == 0 else { throw MCPRegistryError.command }
            } catch { failure = error }
        } onCancel: {
            Task.detached(priority: .utility) { _ = await registry.terminateLaunchAndWait(launch) }
        }
        if !started { exit.signal() }
        try? input.fileHandleForWriting.close(); try? input.fileHandleForReading.close()
        let joined = await registry.terminateLaunchAndWait(launch)
        await exit.wait()
        registry.finishLaunch(launch)
        if failure != nil || Task.isCancelled || !joined { reader?.cancel() }
        let data: Data?
        do { data = try await reader?.value }
        catch { data = nil; if failure == nil { failure = error } }
        try Task.checkCancellation()
        if let failure { throw failure }
        guard joined, let data, let marker = data.lastIndex(of: 0),
              let path = String(data: data.suffix(from: data.index(after: marker)), encoding: .utf8) else { throw MCPRegistryError.command }
        return path.trimmingCharacters(in: .newlines)
    }

}

/// Informational estimates only. Hints and tool names never grant authority.
enum MCPToolAccess: String, Codable, Hashable, Sendable, CaseIterable {
    case read, write, runsCode, network, unknown
}

struct MCPToolInfo: Codable, Equatable, Sendable, Identifiable {
    var id: String { name }
    let name: String
    let description: String
    let fingerprint: String
    let access: [MCPToolAccess]

    init(_ descriptor: MCPToolDescriptor, privateValues: [String] = []) throws {
        name = descriptor.name
        description = MCPPrivateText.protect(descriptor.description, values: privateValues, maximumBytes: 2_048).text
        let encoded = try JSONEncoder().encode(descriptor)
        // JSONEncoder dictionary ordering is not canonical; sort the complete
        // descriptor so a reconnect does not manufacture a schema change.
        let canonical = try JSONSerialization.data(withJSONObject: JSONSerialization.jsonObject(with: encoded), options: [.sortedKeys])
        fingerprint = SHA256.hash(data: canonical).map { String(format: "%02x", $0) }.joined()
        var flags: Set<MCPToolAccess> = []
        if let readOnly = descriptor.readOnlyHint { flags.insert(readOnly ? .read : .write) }
        if case .object(let hints)? = descriptor.annotations {
            if hints["openWorldHint"] == .bool(true) { flags.insert(.network) }
        }
        let lower = name.lowercased()
        if ["execute_code", "run_code", "run_command", "run_script", "evaluate", "shell", "terminal"].contains(where: { lower.contains($0) }) {
            flags.insert(.runsCode)
        }
        if flags.isEmpty { flags.insert(.unknown) }
        access = MCPToolAccess.allCases.filter { flags.contains($0) }
    }
}

struct MCPToolCatalog: Codable, Equatable, Sendable {
    let scope: String
    let pin: String
    var tools: [MCPToolInfo]
    var disabled: Set<String> = []
    var needsReview: Set<String> = []

    var readCount: Int { tools.filter { $0.access.contains(.read) }.count }
    var writeCount: Int { tools.filter { $0.access.contains(.write) }.count }
    func enabled(_ tool: MCPToolInfo) -> Bool { !disabled.contains(tool.name) }
}

enum MCPReadySetup: String, Codable, Sendable {
    case folders, memoryFile

    var packageArguments: [String] {
        ["-y", self == .folders ? "@modelcontextprotocol/server-filesystem@2.1.0" : "@modelcontextprotocol/server-memory@2.0.1"]
    }

    /// Saving validates selections but neither writes data nor runs a launcher.
    func validate(arguments: [String], environment: [String: String]) throws {
        guard let script = arguments.first, script.hasPrefix("/"), !script.contains("\0"), URL(fileURLWithPath: script).pathExtension == "js",
              Array(arguments.dropFirst()).starts(with: packageArguments) else { throw MCPRegistryError.readySetup }
        var scriptDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: script, isDirectory: &scriptDirectory), !scriptDirectory.boolValue else { throw MCPRegistryError.readySetup }
        let prefixCount = packageArguments.count + 1
        switch self {
        case .folders:
            let folders = arguments.dropFirst(prefixCount)
            guard !folders.isEmpty, folders.allSatisfy({ path in
                var directory: ObjCBool = false
                return path.hasPrefix("/") && !path.contains("\0")
                    && FileManager.default.fileExists(atPath: path, isDirectory: &directory) && directory.boolValue
            }) else { throw MCPRegistryError.readySetup }
        case .memoryFile:
            guard arguments.count == prefixCount, let path = environment["MEMORY_FILE_PATH"], path.hasPrefix("/"), !path.contains("\0") else {
                throw MCPRegistryError.readySetup
            }
            let url = URL(fileURLWithPath: path), parent = url.deletingLastPathComponent()
            var directory: ObjCBool = false
            let exists = FileManager.default.fileExists(atPath: path, isDirectory: &directory)
            guard !url.lastPathComponent.isEmpty, !(exists && directory.boolValue),
                  FileManager.default.fileExists(atPath: parent.path, isDirectory: &directory), directory.boolValue else { throw MCPRegistryError.readySetup }
        }
    }
}

/// Where a saved server came from: the ready entry it was added from and
/// that entry's launch at the time. A server typed by hand has none; so do
/// servers saved by builds that did not record it.
struct MCPReadyOrigin: Codable, Equatable, Sendable {
    let entry: String
    let command: String
    let arguments: [String]
    /// The entry's default variable names (values live only in Keychain).
    let environmentKeys: [String]
}

enum MCPServerPermission: String, Codable, CaseIterable, Sendable {
    case askEveryTime, allowInThisChat, alwaysAllow

    init(from decoder: Decoder) throws {
        let value = try? decoder.singleValueContainer().decode(String.self)
        self = value.flatMap(Self.init(rawValue:)) ?? .askEveryTime
    }
}

struct MCPAlwaysAllowConfirmation: Equatable, Sendable {
    let serverName: String
    let writeOrCodeToolNames: [String]
    let unknownToolCount: Int
    fileprivate let serverID: UUID
    fileprivate let binding: String
}

struct MCPToolReviewSummary: Equatable, Sendable {
    let needsReviewCount: Int
    let totalCount: Int
}

struct MCPAlwaysAllowOffer {
    let confirmation: MCPAlwaysAllowConfirmation
    let approve: @MainActor () -> Bool
}

struct MCPAppServer: Codable, Identifiable, Equatable, Sendable {
    let id: UUID
    var name: String
    var command: String
    var arguments: [String]
    var invocationName: String
    var environmentKeys: [String]
    var loginPath: String
    var enabled: Bool
    var identity: RegularFileIdentity
    var executableSHA256: String
    var revision = UUID()
    var tools: [String] = []
    /// Missing in older registries: all existing values remain secret.
    /// Values, including public configuration, are still stored only in Keychain.
    var publicEnvironmentKeys: [String]? = nil
    var readySetup: MCPReadySetup? = nil
    var launchPath: String? = nil
    var permission: MCPServerPermission? = nil
    var permissionBinding: String? = nil
    /// Missing for servers typed by hand and for those saved by older builds.
    var readyOrigin: MCPReadyOrigin? = nil
    /// The app skill the model reads before this server's first call. Missing
    /// means Automatic, as for every server saved by an older build.
    var skill: MCPServerSkillChoice? = nil

    var permissionChoice: MCPServerPermission { permission ?? .askEveryTime }
    var skillChoice: MCPServerSkillChoice { skill ?? .automatic }

    fileprivate mutating func resetAlwaysAllow() {
        guard permission == .alwaysAllow else { return }
        permission = .askEveryTime
        permissionBinding = nil
    }

    var effectiveLaunchPath: String {
        launchPath ?? command
    }

    var launchDescription: String {
        let path = effectiveLaunchPath
        let executable = path == command ? command : path + " → " + command
        return ([executable] + arguments).joined(separator: " ")
    }
    var routeName: String { "app_" + id.uuidString.replacingOccurrences(of: "-", with: "").lowercased() }
}

/// App preferences live outside projects. Runtime observations and chat grants
/// are session-only; selections and tool discovery survive an app restart.
@MainActor @Observable
final class MCPAppRegistry {
    private struct Document: Codable {
        var servers: [MCPAppServer] = []
        var selections: [String: [String: Bool]] = [:]
        var toolCatalogs: [String: MCPToolCatalog]? = nil
        var toolPins: [String: String]? = nil
    }
    @ObservationIgnored private let storage: URL?
    @ObservationIgnored private let secrets: any MCPSecretStore
    private var document = Document()
    @ObservationIgnored private var storageSnapshot: Data?
    @ObservationIgnored private var readableStorage = true
    private(set) var states: [String: MCPServerState] = [:]
    private var sessions: [String: [UUID: MCPServerState]] = [:]
    private var revisions: [String: UUID] = [:]
    private var sessionTokens: [String: [UUID: UUID]] = [:]
    private var grants: [UUID: Set<String>] = [:]
    private struct AccessScope: Hashable { let server: String; let chat: UUID }
    @ObservationIgnored private var activeCalls: [AccessScope: [UUID: @Sendable () -> Void]] = [:]
    private struct ToolObserver { let scopes: Set<String>; let changed: @MainActor () -> Void }
    @ObservationIgnored private var toolObservers: [UUID: ToolObserver] = [:]
    private(set) var storageError: String?
    var servers: [MCPAppServer] { document.servers }

    init(storage: URL? = nil, secrets: any MCPSecretStore = MCPKeychainStore()) {
        self.storage = storage; self.secrets = secrets
        if let storage, FileManager.default.fileExists(atPath: storage.path) {
            do {
                let data = try Data(contentsOf: storage)
                var decoded = try JSONDecoder().decode(Document.self, from: data)
                try Self.validate(decoded)
                for index in decoded.servers.indices where decoded.servers[index].launchPath == nil {
                    let path = Self.legacyLaunchPath(for: decoded.servers[index])
                    decoded.servers[index].launchPath = path
                }
                document = decoded; storageSnapshot = data
                publishDisplayNames()
            } catch { readableStorage = false; storageError = MCPRegistryError.storage.localizedDescription }
        }
    }
    private static func legacyLaunchPath(for server: MCPAppServer) -> String {
        guard let alias = try? MCPCommandResolver.launchURL(server.invocationName, path: server.loginPath) else {
            return server.command
        }
        // The old record cannot tell us whether the user entered a path or a
        // name. Keep an existing command unless the alias resolves to it.
        if let saved = try? MCPCommandResolver.resolve(server.command, path: ""),
           alias.resolvingSymlinksInPath().standardizedFileURL != saved {
            return server.command
        }
        return alias.path
    }

    private func publishDisplayNames() {
        for server in document.servers {
            MCPToolLabels.shared.register(server: server.routeName, displayName: server.name, tools: server.tools)
        }
    }

    static var storageURL: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("LLMmini/MCP/servers.json")
    }
    private static func validate(_ value: Document) throws {
        guard Set(value.servers.map(\.id)).count == value.servers.count,
              value.servers.allSatisfy({ server in
                  !server.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                      && server.command.hasPrefix("/") && !server.command.contains("\0")
                      && (server.launchPath.map { $0.hasPrefix("/") && !$0.contains("\0") } ?? true)
                      && MCPExecutableLease.validName(server.invocationName)
                      && !server.loginPath.contains("\0")
                      && Set(server.environmentKeys).count == server.environmentKeys.count
                      && Set(server.publicEnvironmentKeys ?? []).isSubset(of: Set(server.environmentKeys))
                      && Set(server.publicEnvironmentKeys ?? []).count == (server.publicEnvironmentKeys ?? []).count
                      && server.environmentKeys.allSatisfy { $0.range(of: "^[A-Za-z_][A-Za-z0-9_]*$", options: .regularExpression) != nil }
              }) else { throw MCPRegistryError.storage }
    }

    /// The stable sidecar lock covers both Keychain and file mutations across
    /// cooperating app instances. A stale snapshot never overwrites a newer file.
    private func persist(_ next: Document, secretUpdate: (UUID, Data?)? = nil) throws {
        var descriptor: Int32 = -1
        defer { if descriptor >= 0 { _ = flock(descriptor, LOCK_UN); Darwin.close(descriptor) } }
        do {
            guard readableStorage else { throw MCPRegistryError.storage }
            try Self.validate(next)
            let encoded = try JSONEncoder().encode(next)
            if let storage {
                try FileManager.default.createDirectory(at: storage.deletingLastPathComponent(), withIntermediateDirectories: true,
                    attributes: [.posixPermissions: 0o700])
                descriptor = Darwin.open(storage.appendingPathExtension("lock").path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0o600)
                guard descriptor >= 0, flock(descriptor, LOCK_EX | LOCK_NB) == 0 else { throw MCPRegistryError.storage }
                let current = FileManager.default.fileExists(atPath: storage.path) ? try Data(contentsOf: storage) : nil
                guard current == storageSnapshot else { throw MCPRegistryError.storage }
            }
            let oldSecret = try secretUpdate.map { try secrets.read(account: $0.0.uuidString) }
            if let (id, data) = secretUpdate { try secrets.write(data, account: id.uuidString) }
            do {
                if let storage {
                    let temporary = storage.deletingLastPathComponent().appendingPathComponent(".mcp-" + UUID().uuidString)
                    let output = Darwin.open(temporary.path, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0o600)
                    guard output >= 0 else { throw MCPRegistryError.storage }
                    let handle = FileHandle(fileDescriptor: output, closeOnDealloc: true)
                    defer { try? handle.close(); Darwin.unlink(temporary.path) }
                    try handle.write(contentsOf: encoded)
                    guard Darwin.rename(temporary.path, storage.path) == 0 else { throw MCPRegistryError.storage }
                    storageSnapshot = encoded
                }
            } catch {
                if let (id, _) = secretUpdate { try? secrets.write(oldSecret ?? nil, account: id.uuidString) }
                throw error
            }
            for server in document.servers where !next.servers.contains(where: { $0.id == server.id }) {
                MCPToolLabels.shared.remove(server: server.routeName)
            }
            document = next; storageError = nil
            publishDisplayNames()
        } catch {
            storageError = MCPRegistryError.storage.localizedDescription
            throw error is MCPRegistryError ? error : MCPRegistryError.storage
        }
    }

    func environment(for id: UUID) throws -> [String: String] {
        guard let data = try secrets.read(account: id.uuidString) else { return [:] }
        return try JSONDecoder().decode([String: String].self, from: data)
    }
    func save(id: UUID = UUID(), name: String, command: String, arguments: [String], environment: [String: String],
              path: String, enabled: Bool = true, publicEnvironmentKeys: Set<String> = [], readySetup: MCPReadySetup? = nil,
              readyOrigin: MCPReadyOrigin? = nil) async throws {
        guard !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
              publicEnvironmentKeys.isSubset(of: Set(environment.keys)),
              environment.keys.allSatisfy({ $0.range(of: "^[A-Za-z_][A-Za-z0-9_]*$", options: .regularExpression) != nil }),
              environment.values.allSatisfy({ !$0.contains("\0") }) else { throw MCPRegistryError.fields }
        let previous = document.servers.first(where: { $0.id == id })
        let setup = readySetup ?? previous?.readySetup
        try setup?.validate(arguments: arguments, environment: environment)
        let oldEnvironment = previous == nil ? [:] : try self.environment(for: id)
        let capturedRevision = previous?.revision
        // The editor supplies the canonical command when an existing entry is
        // saved. Preserve how that entry was invoked if the command stayed put.
        let previousLaunchURL = previous.flatMap { server in
            server.command == command ? try? MCPCommandResolver.launchURL(server.effectiveLaunchPath, path: "") : nil
        }
        let launchURL = try previousLaunchURL ?? MCPCommandResolver.launchURL(command, path: path)
        let config = MCPProjectConfiguration.Server(name: "app_" + id.uuidString.replacingOccurrences(of: "-", with: "").lowercased(),
            executable: launchURL.path, arguments: arguments)
        let validated = try await MCPServerPolicy.validateApp(config)
        try Task.checkCancellation()
        let current = document.servers.first { $0.id == id }
        guard current?.revision == capturedRevision else { throw MCPRegistryError.storage }
        var next = document
        next.servers.removeAll { $0.id == id }
        let invocation = launchURL.lastPathComponent
        next.servers.append(.init(id: id, name: name, command: validated.executableURL.path, arguments: arguments,
            invocationName: invocation, environmentKeys: environment.keys.sorted(), loginPath: path, enabled: enabled,
            identity: validated.identity, executableSHA256: validated.executableSHA256,
            publicEnvironmentKeys: publicEnvironmentKeys.isEmpty ? nil : publicEnvironmentKeys.sorted(), readySetup: setup,
            launchPath: launchURL.path))
        let samePin = previous.map { $0.effectiveLaunchPath == launchURL.path && $0.arguments == arguments
            && $0.loginPath == path && oldEnvironment == environment } ?? false
        let index = next.servers.count - 1
        next.servers[index].permission = current?.permission
        next.servers[index].permissionBinding = current?.permissionBinding
        // An edit keeps where the row came from; the mark records how it began.
        next.servers[index].readyOrigin = readyOrigin ?? current?.readyOrigin
        next.servers[index].skill = current?.skill
        if samePin { next.servers[index].tools = current?.tools ?? [] }
        else {
            next.servers[index].resetAlwaysAllow()
            if let pin = next.toolPins?[config.name] {
                next.toolCatalogs = next.toolCatalogs?.filter { $0.value.scope != config.name || $0.value.pin == pin }
            }
            next.toolPins?[config.name] = nil
        }
        try persist(next, secretUpdate: (id, environment.isEmpty ? nil : try JSONEncoder().encode(environment)))
        revisions[config.name] = UUID(); sessions[config.name] = nil; states[config.name] = .notStarted
        revoke(server: config.name)
        notifyToolChange(scope: config.name)
    }
    func permission(for server: MCPAppServer) -> MCPServerPermission {
        servers.first { $0.id == server.id }?.permissionChoice ?? .askEveryTime
    }

    func setPermission(_ permission: MCPServerPermission, server: MCPAppServer,
                       confirmation: MCPAlwaysAllowConfirmation? = nil) throws {
        guard let index = servers.firstIndex(where: { $0.id == server.id && $0.revision == server.revision }) else {
            throw MCPRegistryError.fields
        }
        let binding: String?
        if permission == .alwaysAllow {
            guard let confirmation, confirmation.serverID == server.id,
                  confirmation.binding == permissionBinding(for: servers[index]) else {
                throw MCPRegistryError.permissionConfirmation
            }
            binding = confirmation.binding
        } else { binding = nil }
        try storePermission(permission, at: index, binding: binding)
    }

    func alwaysAllowConfirmation(for server: MCPAppServer) -> MCPAlwaysAllowConfirmation? {
        guard let current = servers.first(where: { $0.id == server.id }),
              let binding = permissionBinding(for: current) else { return nil }
        return alwaysAllowConfirmation(for: current, binding: binding)
    }

    private func alwaysAllowConfirmation(for server: MCPAppServer, binding: String) -> MCPAlwaysAllowConfirmation? {
        guard let catalog = toolCatalog(scope: server.routeName) else { return nil }
        let enabled = catalog.tools.filter { catalog.enabled($0) && !catalog.needsReview.contains($0.name) }
        return MCPAlwaysAllowConfirmation(serverName: server.name,
            writeOrCodeToolNames: enabled.filter { $0.access.contains(.write) || $0.access.contains(.runsCode) }
                .map { MCPToolLabels.actionName($0.name) },
            unknownToolCount: enabled.filter { $0.access.contains(.unknown) }.count,
            serverID: server.id, binding: binding)
    }

    func toolReviewSummary(for server: MCPAppServer) -> MCPToolReviewSummary {
        let current = servers.first { $0.id == server.id }
        guard let catalog = toolCatalog(scope: server.routeName) else {
            return MCPToolReviewSummary(needsReviewCount: 0, totalCount: current?.tools.count ?? 0)
        }
        return MCPToolReviewSummary(needsReviewCount: catalog.tools.filter { catalog.needsReview.contains($0.name) }.count,
            totalCount: catalog.tools.count)
    }

    private func permissionBinding(for server: MCPAppServer, prepared: MCPServerPolicy.ValidatedServer? = nil) -> String? {
        guard let catalog = toolCatalog(scope: server.routeName),
              let environment = try? environment(for: server.id),
              environment.keys.sorted() == server.environmentKeys else { return nil }
        if let prepared {
            var effective = environment
            if effective["PATH"] == nil { effective["PATH"] = server.loginPath }
            guard prepared.launchURL?.path == server.effectiveLaunchPath,
                  prepared.configuration.arguments == server.arguments,
                  prepared.environment == effective else { return nil }
        }
        let settings = [[server.effectiveLaunchPath, server.loginPath], server.arguments,
            environment.sorted { $0.key < $1.key }.flatMap { [$0.key, $0.value] }]
        let tools = catalog.tools.sorted { $0.name < $1.name }.map {
            [$0.name, $0.fingerprint, catalog.enabled($0) ? "enabled" : "disabled",
             catalog.needsReview.contains($0.name) ? "review" : ""]
        }
        guard let material = try? JSONEncoder().encode(settings + tools) else { return nil }
        return SHA256.hash(data: material).map { String(format: "%02x", $0) }.joined()
    }

    private var permissionStorageIsCurrent: Bool {
        guard readableStorage else { return false }
        guard let storage else { return true }
        guard let storageSnapshot else { return false }
        return (try? Data(contentsOf: storage)) == storageSnapshot
    }

    func permissionForUse(_ prepared: MCPServerPolicy.ValidatedServer) -> MCPServerPermission {
        guard prepared.executableRoot != nil,
              let index = servers.firstIndex(where: { $0.routeName == prepared.configuration.name }) else { return .askEveryTime }
        let server = servers[index]
        guard server.permission == .alwaysAllow else { return server.permissionChoice }
        if permissionStorageIsCurrent, let binding = server.permissionBinding,
           binding == permissionBinding(for: server, prepared: prepared) { return .alwaysAllow }
        var next = document
        next.servers[index].resetAlwaysAllow()
        do { try persist(next) }
        catch { document.servers[index].resetAlwaysAllow() }
        clearGrants(server: server.routeName)
        return .askEveryTime
    }

    func alwaysAllowOffer(for prepared: MCPServerPolicy.ValidatedServer, isCurrent: @escaping @MainActor () -> Bool) -> MCPAlwaysAllowOffer? {
        guard prepared.executableRoot != nil, permissionStorageIsCurrent,
              let server = servers.first(where: { $0.routeName == prepared.configuration.name }),
              let binding = permissionBinding(for: server, prepared: prepared),
              let confirmation = alwaysAllowConfirmation(for: server, binding: binding) else { return nil }
        return MCPAlwaysAllowOffer(confirmation: confirmation) { [weak self] in
            guard let self, isCurrent(), self.permissionStorageIsCurrent,
                  let index = self.servers.firstIndex(where: { $0.id == server.id && $0.revision == server.revision }),
                  self.permissionBinding(for: self.servers[index], prepared: prepared) == binding else { return false }
            do { try self.storePermission(.alwaysAllow, at: index, binding: binding); return true }
            catch { return false }
        }
    }

    private func storePermission(_ permission: MCPServerPermission, at index: Int, binding: String?) throws {
        let server = servers[index]
        guard server.permissionChoice != permission || server.permissionBinding != binding else { return }
        var next = document
        next.servers[index].permission = permission
        next.servers[index].permissionBinding = binding
        try persist(next)
        // A permission choice governs the next request. Work already approved
        // can finish with the same server and tool catalog.
        if permission == .askEveryTime, server.permissionChoice != .askEveryTime {
            clearGrants(server: server.routeName)
        }
    }

    /// Stores the server's skill. It changes what later runs tell the model;
    /// nothing starts, stops or loses a grant.
    func setSkill(_ choice: MCPServerSkillChoice, server: MCPAppServer) throws {
        guard let index = servers.firstIndex(where: { $0.id == server.id }) else { throw MCPRegistryError.fields }
        let stored: MCPServerSkillChoice? = choice == .automatic ? nil : choice
        guard servers[index].skill != stored else { return }
        var next = document
        next.servers[index].skill = stored
        try persist(next)
    }

    func remove(_ server: MCPAppServer) throws {
        var next = document; next.servers.removeAll { $0.id == server.id }
        next.toolPins?[server.routeName] = nil
        next.toolCatalogs = next.toolCatalogs?.filter { $0.value.scope != server.routeName }
        try persist(next, secretUpdate: (server.id, nil))
        revisions[server.routeName] = UUID(); sessions[server.routeName] = nil; states[server.routeName] = nil
        revoke(server: server.routeName)
        notifyToolChange(scope: server.routeName)
    }
    func setEnabled(_ enabled: Bool, server: MCPAppServer) throws {
        var next = document
        guard let i = next.servers.firstIndex(where: { $0.id == server.id }) else { return }
        next.servers[i].enabled = enabled; try persist(next)
        if !enabled { revoke(server: server.routeName); notifyToolChange(scope: server.routeName) }
    }
    func selected(_ key: String, chat: UUID, default defaultValue: Bool = false) -> Bool {
        document.selections[chat.uuidString]?[key] ?? defaultValue
    }
    func select(_ enabled: Bool, key: String, chat: UUID) throws {
        var next = document; next.selections[chat.uuidString, default: [:]][key] = enabled
        try persist(next)
        if !enabled { revoke(server: key, chat: chat) }
    }
    func hasSelection(chat: UUID, projectPath: String? = nil) -> Bool {
        servers.contains { $0.enabled && selected($0.routeName, chat: chat) }
            || projectPath.map { path in document.selections[chat.uuidString]?.contains(where: { $0.key.hasPrefix("project:" + path + ":") && $0.value }) == true } == true
    }
    func selectionSignature(chat: UUID) -> String {
        let configuration = servers.map { $0.routeName + ":" + $0.revision.uuidString + ":" + String($0.enabled) }.sorted()
        let choices = document.selections[chat.uuidString, default: [:]].map { $0.key + ":" + String($0.value) }.sorted()
        let toolChoices = (document.toolCatalogs ?? [:]).filter { !$0.value.disabled.isEmpty }
            .map { entry in
                String(decoding: (try? JSONEncoder().encode([entry.key] + entry.value.disabled.sorted())) ?? Data(), as: UTF8.self)
            }.sorted()
        return (configuration + choices + toolChoices).joined(separator: "\n")
    }
    static func projectKey(_ project: URL, name: String) -> String { "project:" + project.path + ":" + name }
    func permits(_ authority: String, chat: UUID) -> Bool { grants[chat]?.contains(authority) == true }
    private func clearGrants(server: String, chat: UUID? = nil) {
        for id in chat.map({ [$0] }) ?? Array(grants.keys) {
            grants[id] = grants[id]?.filter { Self.grantServer($0) != server }
        }
    }
    func grant(_ authority: String, chat: UUID) { grants[chat, default: []].insert(authority) }
    private static func grantServer(_ authority: String) -> String {
        let parts = authority.split(separator: "|", omittingEmptySubsequences: false)
        // Authority ends in two hashes; its project path can contain pipes.
        return parts.count >= 3 ? parts.dropLast(2).joined(separator: "|") : String(parts.first ?? "")
    }
    func hasGrant(server: String, chat: UUID) -> Bool { grants[chat]?.contains(where: { Self.grantServer($0) == server }) == true }
    /// Revocation cancels both wire owners and queued/restarting calls. The
    /// worker is joined before returning, and another chat/server is untouched.
    func withAccess<T: Sendable>(server: String, chat: UUID,
                                 operation: @escaping @Sendable () async throws -> T) async throws -> T {
        let scope = AccessScope(server: server, chat: chat), id = UUID()
        let worker = Task {
            try Task.checkCancellation()
            let result = try await operation()
            try Task.checkCancellation()
            return result
        }
        activeCalls[scope, default: [:]][id] = { worker.cancel() }
        defer {
            activeCalls[scope]?[id] = nil
            if activeCalls[scope]?.isEmpty == true { activeCalls[scope] = nil }
        }
        do {
            return try await withTaskCancellationHandler { try await worker.value } onCancel: { worker.cancel() }
        } catch {
            if worker.isCancelled || Task.isCancelled { throw CancellationError() }
            throw error
        }
    }

    func revoke(server: String, chat: UUID? = nil) {
        for scope in Array(activeCalls.keys) where scope.server == server && (chat == nil || scope.chat == chat) {
            let calls = activeCalls.removeValue(forKey: scope)
            for cancel in calls?.values ?? [:].values { cancel() }
        }
        clearGrants(server: server, chat: chat)
    }
    func reporter(server: MCPAppServer, lane: UUID) -> MCPStatusSink {
        let name = server.routeName, revision = revisions[name], token = UUID()
        // A fresh launch retires terminal observations but keeps other live
        // lanes visible. A late callback from a previous launch is fenced out.
        sessions[name] = sessions[name, default: [:]].filter { _, value in
            switch value { case .starting, .ready: true; default: false }
        }
        sessions[name]?[lane] = .notStarted
        sessionTokens[name, default: [:]][lane] = token
        return { [weak self] _, state in
            await self?.receive(state, name: name, revision: revision, lane: lane, token: token)
        }
    }
    private func receive(_ state: MCPServerState, name: String, revision: UUID?, lane: UUID, token: UUID) {
        guard servers.contains(where: { $0.routeName == name }), revisions[name] == revision,
              sessionTokens[name]?[lane] == token else { return }
        if case .failed = sessions[name]?[lane] { return }
        sessions[name, default: [:]][lane] = state
        let values = Array(sessions[name, default: [:]].values)
        states[name] = values.first(where: { if case .ready = $0 { true } else { false } })
            ?? values.first(where: { $0 == .starting })
            ?? values.first(where: { if case .failed = $0 { true } else { false } }) ?? .notStarted
    }
    func recordTools(_ tools: [String], server: MCPAppServer) throws {
        var next = document
        guard let i = next.servers.firstIndex(where: { $0 == server }) else { return }
        next.servers[i].tools = tools; try persist(next)
    }
    /// A run freezes its schema. Changing its choices cancels that exact run
    /// so later model passes cannot reuse definitions that are now disabled.
    func observeToolChanges(scopes: Set<String>, changed: @escaping @MainActor () -> Void) -> UUID {
        let id = UUID(); toolObservers[id] = ToolObserver(scopes: scopes, changed: changed); return id
    }
    func stopObservingTools(_ id: UUID) { toolObservers[id] = nil }
    private func notifyToolChange(scope: String) {
        let callbacks = toolObservers.values.filter { $0.scopes.contains(scope) }.map(\.changed)
        for callback in callbacks { callback() }
    }

    func toolCatalog(scope: String) -> MCPToolCatalog? {
        guard let pin = document.toolPins?[scope] else { return nil }
        return document.toolCatalogs?[scope + "|" + pin]
    }

    func recordDescriptors(_ descriptors: [MCPToolDescriptor], scope: String, pin: String, privateValues: [String] = []) throws {
        guard descriptors.count <= MCPToolExposurePolicy.maximumToolsPerServer,
              Set(descriptors.map(\.name)).count == descriptors.count,
              descriptors.allSatisfy({ !$0.name.isEmpty && $0.name.utf8.count <= 128 }) else { throw MCPRegistryError.fields }
        let tools = try descriptors.map { try MCPToolInfo($0, privateValues: privateValues) }.sorted { $0.name < $1.name }
        let key = scope + "|" + pin
        let previousPin = document.toolPins?[scope]
        let old = document.toolCatalogs?[key]
        let history = (document.toolCatalogs ?? [:]).values.filter { $0.scope == scope }
        let isApp = servers.contains { $0.routeName == scope }
        // A legacy edit may have cleared the active pin. A lone historical
        // catalog is unambiguous and is also retained on subsequent edits.
        let earlier = isApp ? toolCatalog(scope: scope) ?? (history.count == 1 ? history.first : nil) : nil
        let previous = old ?? earlier
        var catalog = old ?? MCPToolCatalog(scope: scope, pin: pin, tools: [],
            disabled: previous?.disabled ?? [], needsReview: previous?.needsReview ?? [])
        for tool in tools {
            let prior = previous?.tools.first { $0.name == tool.name }
            if prior?.fingerprint != tool.fingerprint, !history.isEmpty {
                catalog.disabled.insert(tool.name)
                catalog.needsReview.insert(tool.name)
            }
        }
        catalog.tools = tools
        var next = document
        if next.toolCatalogs == nil { next.toolCatalogs = [:] }
        if next.toolPins == nil { next.toolPins = [:] }
        if isApp { next.toolCatalogs = next.toolCatalogs?.filter { $0.value.scope != scope } }
        next.toolCatalogs?[key] = catalog; next.toolPins?[scope] = pin
        let changed: Bool
        if isApp {
            // Migrating the key for an identical catalog must not cancel the
            // discovering run or revoke an unchanged tool grant.
            changed = previous.map {
                $0.tools != catalog.tools || $0.disabled != catalog.disabled || $0.needsReview != catalog.needsReview
            } ?? false
        } else {
            changed = (old != nil && old != catalog) || (previousPin != nil && previousPin != pin)
        }
        if let index = next.servers.firstIndex(where: { $0.routeName == scope }) {
            next.servers[index].tools = tools.map(\.name)
            if changed || previous == nil { next.servers[index].resetAlwaysAllow() }
        }
        if next.toolCatalogs != document.toolCatalogs || next.toolPins != document.toolPins || next.servers != document.servers { try persist(next) }
        if changed { revoke(server: scope); notifyToolChange(scope: scope) }
    }

    func setToolEnabled(_ enabled: Bool, name: String, scope: String, pin: String) throws {
        let key = scope + "|" + pin
        guard document.toolPins?[scope] == pin, var catalog = document.toolCatalogs?[key],
              catalog.tools.contains(where: { $0.name == name }) else { throw MCPRegistryError.fields }
        if enabled { catalog.disabled.remove(name); catalog.needsReview.remove(name) }
        else { catalog.disabled.insert(name) }
        guard catalog != document.toolCatalogs?[key] else { return }
        var next = document; next.toolCatalogs?[key] = catalog
        if let index = next.servers.firstIndex(where: { $0.routeName == scope }) {
            next.servers[index].resetAlwaysAllow()
        }
        try persist(next)
        // A broader enabled set must not inherit a grant obtained while a
        // write/code tool was disabled. Both directions change authority.
        revoke(server: scope)
        notifyToolChange(scope: scope)
    }

    func toolEnabled(_ descriptor: MCPToolDescriptor, scope: String, pin: String) -> Bool {
        guard let catalog = toolCatalog(scope: scope), catalog.pin == pin,
              !catalog.disabled.contains(descriptor.name), !catalog.needsReview.contains(descriptor.name),
              let current = catalog.tools.first(where: { $0.name == descriptor.name }),
              let observed = try? MCPToolInfo(descriptor) else { return false }
        return current.fingerprint == observed.fingerprint
    }

    func configureTools(_ server: inout MCPServerPolicy.ValidatedServer, scope: String,
                        isCurrent: @escaping @MainActor @Sendable () -> Bool = { true }) throws {
        let binding = try MCPServerPolicy.capabilityBindings(for: [server])[0]
        let components = server.launchURL.map { [$0.path, binding.argumentsSHA256] }
            ?? [binding.executable, binding.executableSHA256, binding.argumentsSHA256]
        let material = try JSONEncoder().encode(components)
        let pin = SHA256.hash(data: material).map { String(format: "%02x", $0) }.joined()
        // Respect the same Secret classification as tool-output redaction;
        // public flags such as "1" must not obscure unrelated descriptions.
        let privateValues = server.privateEnvironmentValues
        server.observeTools = { [weak self] descriptors in
            guard let self, isCurrent() else { throw CancellationError() }
            try self.recordDescriptors(descriptors, scope: scope, pin: pin, privateValues: privateValues)
        }
        server.permitsTool = { [weak self] descriptor in
            guard let self, isCurrent(), self.servers.first(where: { $0.routeName == scope })?.enabled != false else { return false }
            return self.toolEnabled(descriptor, scope: scope, pin: pin)
        }
    }

    func validated(_ server: MCPAppServer) async throws -> MCPServerPolicy.ValidatedServer {
        let config = MCPProjectConfiguration.Server(name: server.routeName, executable: server.effectiveLaunchPath, arguments: server.arguments)
        var value = try await MCPServerPolicy.validateApp(config)
        value.environment = try environment(for: server.id)
        let publicKeys = Set(server.publicEnvironmentKeys ?? [])
        // A credential-named value is redacted from server output even if it was saved as public.
        value.privateEnvironmentValues = value.environment.filter {
            !publicKeys.contains($0.key) || MCPLaunchEnvironment.carriesCredential($0.key)
        }.map(\.value)
        guard value.environment.keys.sorted() == server.environmentKeys else { throw MCPRegistryError.secretStorage }
        if value.environment["PATH"] == nil { value.environment["PATH"] = server.loginPath }
        value.invocationName = server.invocationName
        value.displayName = server.name
        try configureTools(&value, scope: server.routeName, isCurrent: { [weak self] in
            self?.servers.contains { $0.id == server.id && $0.revision == server.revision } == true
        })
        return value
    }
}


/// Presentation-only MCP identities. Protocol names and saved runtime records
/// stay untouched. Registry snapshots seed this cache at launch, so historical
/// rows also resolve without starting a server or reading storage on a UI tick.
final class MCPToolLabels: @unchecked Sendable {
    static let shared = MCPToolLabels()
    struct Tool: Equatable, Sendable {
        let server: String
        let action: String?
        var label: String { action.map { server + " · " + $0 } ?? server }
    }
    private struct Identity {
        let server: String
        let original: String
    }
    private let lock = NSLock()
    private var servers: [String: String] = [:]
    private var tools: [String: Identity] = [:]

    func register(server: String, displayName: String, tools names: [String]) {
        lock.withLock {
            servers[server] = displayName
            tools = tools.filter { $0.value.server != server }
            for name in names {
                tools[MCPToolProvider.exposedName(serverName: server, originalName: name)] = Identity(server: server, original: name)
            }
        }
    }

    func remove(server: String) {
        lock.withLock {
            servers[server] = nil
            tools = tools.filter { $0.value.server != server }
        }
    }

    func serverName(_ route: String) -> String {
        lock.withLock { servers[route] } ?? Self.fallbackServerName(route)
    }

    private static func fallbackServerName(_ route: String) -> String {
        route.hasPrefix("app_") || route.hasPrefix("mcp_h_") || route.isEmpty
            ? String(localized: "MCP server") : route
    }

    func tool(_ rawName: String, summary: String? = nil) -> Tool? {
        let name = rawName.hasPrefix("functions.") ? String(rawName.dropFirst(10)) : rawName
        if name == "mcp" { return Tool(server: serverName(summary ?? ""), action: nil) }
        if let identity = lock.withLock({ tools[name] }) {
            return Tool(server: serverName(identity.server), action: Self.actionName(identity.original))
        }
        if name.hasPrefix("mcp__") {
            let parts = name.dropFirst(5).components(separatedBy: "__")
            guard parts.count == 2, !parts[0].isEmpty, !parts[1].isEmpty else {
                return Tool(server: String(localized: "MCP tool"), action: nil)
            }
            return Tool(server: serverName(parts[0]), action: Self.actionName(parts[1]))
        }
        if name.hasPrefix("mcp_h_") { return Tool(server: String(localized: "MCP tool"), action: nil) }
        return nil
    }

    fileprivate static func actionName(_ name: String) -> String {
        name.replacingOccurrences(of: "_", with: " ").replacingOccurrences(of: "-", with: " ").capitalized
    }

    /// Only presentation prose/labels pass here; tool arguments, outputs and
    /// model transcripts retain their exact bytes and routing identities.
    func displayText(_ text: String) -> String {
        let value = text as NSString
        let matches = Self.identifiers.matches(in: text, range: NSRange(location: 0, length: value.length))
        var result = text
        for match in matches.reversed() {
            let raw = value.substring(with: match.range)
            let label = tool(raw)?.label ?? serverName(raw)
            if let range = Range(match.range, in: result) { result.replaceSubrange(range, with: label) }
        }
        return result
    }

    private static let identifiers = try! NSRegularExpression(
        pattern: #"(?<![A-Za-z0-9_])(?:functions\.)?mcp__[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+|(?<![A-Za-z0-9_])(?:functions\.)?mcp_h_[A-Za-z0-9_]+|(?<![A-Za-z0-9_])app_[0-9a-fA-F]{32}(?![A-Za-z0-9_])"#)
}
