import AppKit
import CryptoKit
import Darwin
import Foundation
import Security

/// Shared by the app and its short-lived installer. No model or tool runtime is
/// linked into the helper, and it cannot request elevated privileges.
enum AppUpdateFailure: Error { case recordPublished, invalidRecord, changedFile, signature, requirement, build, size, archive, busy, launch, acknowledgement, parentAlive }

enum AppUpdateLimits {
    static let archive: Int64 = 256 * 1_024 * 1_024
    static let expanded: Int64 = 512 * 1_024 * 1_024
    static let entries = 20_000
    static let record = 64 * 1_024
    static func build(_ raw: String) throws -> UInt64 {
        guard !raw.isEmpty, raw.utf8.count <= 20, raw.utf8.allSatisfy({ (48...57).contains($0) }), let value = UInt64(raw) else { throw AppUpdateFailure.build }
        return value
    }
}

struct AppUpdateFileIdentity: Codable, Equatable, Sendable {
    let device: Int64
    let inode: UInt64
    let birthSeconds: Int64
    let birthNanoseconds: Int64
    let kind: UInt16
    init(_ info: stat) {
        device = Int64(info.st_dev); inode = UInt64(info.st_ino)
        birthSeconds = Int64(info.st_birthtimespec.tv_sec); birthNanoseconds = Int64(info.st_birthtimespec.tv_nsec)
        kind = UInt16(info.st_mode & S_IFMT)
    }
    static func descriptor(_ fd: Int32) throws -> Self {
        var info = stat(); guard fstat(fd, &info) == 0 else { throw AppUpdateDirectory.error() }; return .init(info)
    }
}

/// Open every ancestor without following links. All subsequent writes/renames
/// remain relative to a pinned directory descriptor.
final class AppUpdateDirectory: @unchecked Sendable {
    let fd: Int32
    let url: URL
    let identity: AppUpdateFileIdentity
    static func error() -> POSIXError { POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
    static func name(_ value: String) throws {
        guard !value.isEmpty, value != ".", value != "..", !value.contains("/"), !value.contains("\0"), value.utf8.count <= 255 else { throw AppUpdateFailure.invalidRecord }
    }
    init(_ url: URL) throws {
        guard url.isFileURL, url.path.hasPrefix("/"), url.standardizedFileURL.path == url.path,
              url.pathComponents.count <= 128 else { throw AppUpdateFailure.invalidRecord }
        var current = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
        guard current >= 0 else { throw Self.error() }
        do {
            for part in url.pathComponents.dropFirst() {
                try Self.name(part)
                let next = openat(current, part, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
                guard next >= 0 else { throw Self.error() }
                close(current); current = next
            }
            identity = try .descriptor(current); fd = current; self.url = url
        } catch { close(current); throw error }
    }
    init(parent: AppUpdateDirectory, name: String) throws {
        try Self.name(name)
        let opened = openat(parent.fd, name, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
        guard opened >= 0 else { throw Self.error() }
        do { identity = try .descriptor(opened); fd = opened; url = parent.url.appendingPathComponent(name) }
        catch { close(opened); throw error }
    }
    deinit { close(fd) }
    func verify() throws {
        guard try AppUpdateDirectory(url).identity == identity else { throw AppUpdateFailure.changedFile }
    }
    func info(_ name: String) throws -> stat? {
        try Self.name(name); var info = stat()
        guard fstatat(fd, name, &info, AT_SYMLINK_NOFOLLOW) == 0 else {
            if errno == ENOENT { return nil }; throw Self.error()
        }
        return info
    }
    func createDirectory(_ name: String, mode: mode_t = 0o700) throws -> AppUpdateDirectory {
        try Self.name(name); guard mkdirat(fd, name, mode) == 0, fsync(fd) == 0 else { throw Self.error() }
        return try AppUpdateDirectory(parent: self, name: name)
    }
    func createFile(_ name: String, mode: mode_t = 0o600) throws -> Int32 {
        try Self.name(name)
        let output = openat(fd, name, O_RDWR | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, mode)
        guard output >= 0 else { throw Self.error() }; return output
    }
    func read(_ name: String, maximum: Int) throws -> Data {
        guard maximum > 0, maximum <= AppUpdateLimits.record else { throw AppUpdateFailure.size }
        try Self.name(name)
        let input = openat(fd, name, O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK)
        guard input >= 0 else { throw Self.error() }
        defer { close(input) }
        var before = stat(), after = stat()
        guard fstat(input, &before) == 0, before.st_mode & S_IFMT == S_IFREG,
              before.st_size >= 0, before.st_size <= maximum else { throw AppUpdateFailure.size }
        var data = Data(), buffer = [UInt8](repeating: 0, count: min(65_536, maximum + 1))
        while true {
            let count = Darwin.read(input, &buffer, buffer.count)
            if count == 0 { break }
            if count < 0 { if errno == EINTR { continue }; throw Self.error() }
            guard count <= maximum - data.count else { throw AppUpdateFailure.size }
            data.append(contentsOf: buffer.prefix(count))
        }
        guard fstat(input, &after) == 0, let named = try info(name),
              AppUpdateFileIdentity(before) == AppUpdateFileIdentity(after), AppUpdateFileIdentity(after) == AppUpdateFileIdentity(named),
              data.count == before.st_size, before.st_size == after.st_size,
              before.st_mtimespec.tv_sec == after.st_mtimespec.tv_sec, before.st_mtimespec.tv_nsec == after.st_mtimespec.tv_nsec,
              before.st_ctimespec.tv_sec == after.st_ctimespec.tv_sec, before.st_ctimespec.tv_nsec == after.st_ctimespec.tv_nsec else { throw AppUpdateFailure.changedFile }
        return data
    }
    func write(_ data: Data, name: String, replacing expected: Data? = nil, synchronize: (Int32) -> Int32 = Darwin.fsync) throws {
        guard data.count <= AppUpdateLimits.record else { throw AppUpdateFailure.size }
        let temporary = ".record-\(UUID().uuidString)"
        let output = try createFile(temporary)
        defer { close(output); _ = unlinkat(fd, temporary, 0) }
        try FileHandle(fileDescriptor: output, closeOnDealloc: false).write(contentsOf: data)
        guard synchronize(output) == 0 else { throw Self.error() }
        if let expected { guard try read(name, maximum: AppUpdateLimits.record) == expected else { throw AppUpdateFailure.changedFile } }
        else { guard try info(name) == nil else { throw AppUpdateFailure.changedFile } }
        let result = expected == nil ? renameatx_np(fd, temporary, fd, name, UInt32(RENAME_EXCL)) : renameat(fd, temporary, fd, name)
        guard result == 0 else { throw Self.error() }
        guard synchronize(fd) == 0 else { throw AppUpdateFailure.recordPublished }
    }
    func privateStage() throws {
        var info = stat()
        guard fstat(fd, &info) == 0, info.st_uid == geteuid(), info.st_mode & 0o777 == 0o700 else { throw AppUpdateFailure.invalidRecord }
    }
}

struct AppUpdateCodeRequirement: Codable, Equatable, Sendable {
    let data: Data
    let leafCertificate: Data?
    var adHoc: AppUpdateAdHocPolicy? = nil
    var codeHash: Data? = nil

    func sameUpdateFamily(as other: Self) -> Bool {
        if let own = adHoc, let next = other.adHoc {
            return leafCertificate == nil && other.leafCertificate == nil
                && own.identifier == next.identifier && own.executable == next.executable
                && own.helpers == next.helpers
        }
        return self == other
    }

    func sameCode(as other: Self) -> Bool {
        if adHoc != nil || other.adHoc != nil {
            return sameUpdateFamily(as: other) && codeHash != nil && codeHash == other.codeHash
                && adHoc?.matchesCode(other.adHoc) == true
        }
        return self == other
    }
}

/// A code-signing policy, not an archive trust anchor. Only the Ed25519-verified
/// extraction may approve a replacement; the resulting unique code hash then
/// stays pinned through handoff, swap, acknowledgement and recovery.
struct AppUpdateAdHocPolicy: Codable, Equatable, Sendable {
    struct Component: Codable, Equatable, Sendable {
        let identifier: String
        let entitlements: Data
        let hardened: Bool
        let codeHash: Data
    }
    let identifier: String
    let executable: String
    let version: String?
    let helpers: [String]
    let components: [String: Component]

    func matchesCode(_ other: Self?) -> Bool {
        guard let other, identifier == other.identifier, executable == other.executable,
              helpers == other.helpers, version == other.version,
              Set(components.keys) == Set(other.components.keys) else { return false }
        return components.allSatisfy { key, value in value.codeHash == other.components[key]?.codeHash }
    }

    func permits(_ candidate: Self) throws {
        guard identifier == candidate.identifier, executable == candidate.executable,
              helpers == candidate.helpers else { throw AppUpdateFailure.signature }
        for path in [""] + helpers.map({ "Contents/MacOS/" + $0 }) {
            let prefix = path + "@"
            guard Set(components.keys.filter { $0.hasPrefix(prefix) }) == Set(candidate.components.keys.filter { $0.hasPrefix(prefix) }) else { throw AppUpdateFailure.signature }
        }
        if let version {
            guard let next = candidate.version else { throw AppUpdateFailure.build }
            func parts(_ raw: String) throws -> [UInt64] {
                let values = raw.split(separator: ".", omittingEmptySubsequences: false)
                guard (1...3).contains(values.count) else { throw AppUpdateFailure.build }
                let numbers = try values.map { try AppUpdateLimits.build(String($0)) }
                return numbers + Array(repeating: 0, count: 3 - numbers.count)
            }
            let nextParts = try parts(next), previousParts = try parts(version)
            guard !nextParts.lexicographicallyPrecedes(previousParts) else { throw AppUpdateFailure.build }
        }
        for (path, component) in candidate.components {
            let previous = components[path]
            if let previous {
                guard previous.identifier == component.identifier,
                      !previous.hardened || component.hardened else { throw AppUpdateFailure.signature }
            }
            let allowed: [String: Any]
            if let previous {
                guard let values = try PropertyListSerialization.propertyList(from: previous.entitlements, format: nil) as? [String: Any] else { throw AppUpdateFailure.signature }
                allowed = values
            } else { allowed = [:] }
            guard let requested = try PropertyListSerialization.propertyList(from: component.entitlements, format: nil) as? [String: Any],
                  requested.allSatisfy({ key, value in
                      guard let current = allowed[key] as? NSObject, let requested = value as? NSObject else { return false }
                      return current.isEqual(requested)
                  }) else { throw AppUpdateFailure.signature }
        }
    }
}

enum AppUpdateCodeIdentity {
    static let strict = SecCSFlags(rawValue: kSecCSStrictValidate | kSecCSCheckNestedCode | kSecCSCheckAllArchitectures)
    private static func envelope(_ code: SecStaticCode, url: URL) throws -> AppUpdateCodeRequirement {
        var requirement: SecRequirement?, data: CFData?
        guard SecCodeCopyDesignatedRequirement(code, [], &requirement) == errSecSuccess, let requirement,
              SecRequirementCopyData(requirement, [], &data) == errSecSuccess, let data else { throw AppUpdateFailure.requirement }
        let certificate = try leaf(code)
        if certificate != nil { return .init(data: data as Data, leafCertificate: certificate) }
        guard SecStaticCodeCheckValidity(code, strict, nil) == errSecSuccess else { throw AppUpdateFailure.signature }
        let information = try signingInformation(code)
        guard let hash = information[kSecCodeInfoUnique] as? Data, !hash.isEmpty else { throw AppUpdateFailure.signature }
        return .init(data: data as Data, leafCertificate: nil, adHoc: try adHocPolicy(at: url, code: code), codeHash: hash)
    }
    static func runningRequirement() throws -> AppUpdateCodeRequirement {
        var running: SecCode?, code: SecStaticCode?
        guard SecCodeCopySelf([], &running) == errSecSuccess, let running,
              SecCodeCopyStaticCode(running, [], &code) == errSecSuccess, let code else { throw AppUpdateFailure.requirement }
        return try envelope(code, url: Bundle.main.bundleURL)
    }
    static func requirement(at url: URL) throws -> AppUpdateCodeRequirement {
        var code: SecStaticCode?
        guard SecStaticCodeCreateWithPath(url as CFURL, [], &code) == errSecSuccess, let code else { throw AppUpdateFailure.requirement }
        return try envelope(code, url: url)
    }
    private static func signingInformation(_ code: SecStaticCode) throws -> NSDictionary {
        var information: CFDictionary?
        guard SecCodeCopySigningInformation(code, SecCSFlags(rawValue: kSecCSSigningInformation), &information) == errSecSuccess,
              let information else { throw AppUpdateFailure.signature }
        return information as NSDictionary
    }
    private static func leaf(_ code: SecStaticCode) throws -> Data? {
        let certificates = try signingInformation(code)[kSecCodeInfoCertificates] as? [SecCertificate]
        return certificates?.first.map { SecCertificateCopyData($0) as Data }
    }
    private static func component(_ code: SecStaticCode) throws -> AppUpdateAdHocPolicy.Component {
        guard SecStaticCodeCheckValidity(code, strict, nil) == errSecSuccess else { throw AppUpdateFailure.signature }
        let info = try signingInformation(code)
        guard let flags = info[kSecCodeInfoFlags] as? NSNumber,
              flags.uint32Value & SecCodeSignatureFlags.adhoc.rawValue != 0,
              let identifier = info[kSecCodeInfoIdentifier] as? String, !identifier.isEmpty,
              let hash = info[kSecCodeInfoUnique] as? Data, !hash.isEmpty,
              try leaf(code) == nil else { throw AppUpdateFailure.signature }
        let values = info[kSecCodeInfoEntitlementsDict] as? [String: Any] ?? [:]
        let entitlements = try PropertyListSerialization.data(fromPropertyList: values, format: .binary, options: 0)
        guard entitlements.count <= AppUpdateLimits.record else { throw AppUpdateFailure.size }
        return .init(identifier: identifier, entitlements: entitlements,
                     hardened: flags.uint32Value & SecCodeSignatureFlags.runtime.rawValue != 0, codeHash: hash)
    }
    /// Read only the bounded universal header. Security.framework validates each
    /// selected slice; entitlements and code hashes must cover non-host CPUs too.
    private static func slices(_ code: SecStaticCode) throws -> [(key: String, code: SecStaticCode)] {
        let info = try signingInformation(code)
        guard let executable = info[kSecCodeInfoMainExecutable] as? URL else { throw AppUpdateFailure.signature }
        let fd = open(executable.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
        guard fd >= 0 else { throw AppUpdateDirectory.error() }
        defer { close(fd) }
        var header = [UInt8](repeating: 0, count: 12), status = stat()
        guard fstat(fd, &status) == 0, status.st_mode & S_IFMT == S_IFREG,
              pread(fd, &header, header.count, 0) == header.count else { throw AppUpdateFailure.signature }
        func number(_ bytes: [UInt8], _ start: Int, _ count: Int, little: Bool) -> UInt64 {
            let indices = little ? Array((start..<start+count).reversed()) : Array(start..<start+count)
            return indices.reduce(UInt64(0)) { ($0 << 8) | UInt64(bytes[$1]) }
        }
        let magic = Array(header.prefix(4))
        let fat = [[0xca,0xfe,0xba,0xbe], [0xbe,0xba,0xfe,0xca], [0xca,0xfe,0xba,0xbf], [0xbf,0xba,0xfe,0xca]].contains(magic.map(Int.init))
        let little = magic == [0xbe,0xba,0xfe,0xca] || magic == [0xbf,0xba,0xfe,0xca]
        var architectures: [(UInt32, UInt32)] = []
        if fat {
            let count = number(header, 4, 4, little: little), width = magic.contains(0xbf) ? 32 : 20
            guard count > 0, count <= UInt64((AppUpdateLimits.record - 8) / width) else { throw AppUpdateFailure.size }
            var table = [UInt8](repeating: 0, count: 8 + Int(count) * width)
            guard pread(fd, &table, table.count, 0) == table.count else { throw AppUpdateFailure.signature }
            for index in 0..<Int(count) {
                let start = 8 + index * width
                architectures.append((UInt32(number(table, start, 4, little: little)), UInt32(number(table, start + 4, 4, little: little))))
            }
        } else {
            let thinLittle = magic == [0xce,0xfa,0xed,0xfe] || magic == [0xcf,0xfa,0xed,0xfe]
            guard thinLittle || magic == [0xfe,0xed,0xfa,0xce] || magic == [0xfe,0xed,0xfa,0xcf] else { throw AppUpdateFailure.signature }
            architectures = [(UInt32(number(header, 4, 4, little: thinLittle)), UInt32(number(header, 8, 4, little: thinLittle)))]
        }
        var result: [(String, SecStaticCode)] = []
        for (cpu, subtype) in architectures {
            let key = "\(cpu)-\(subtype)"
            guard !result.contains(where: { $0.0 == key }) else { throw AppUpdateFailure.signature }
            let attributes = [kSecCodeAttributeArchitecture: NSNumber(value: Int32(bitPattern: cpu)),
                              kSecCodeAttributeSubarchitecture: NSNumber(value: Int32(bitPattern: subtype))]
            var selected: SecStaticCode?
            guard SecStaticCodeCreateWithPathAndAttributes(executable as CFURL, [], attributes as CFDictionary, &selected) == errSecSuccess,
                  let selected else { throw AppUpdateFailure.signature }
            result.append((key, selected))
        }
        return result
    }
    private static func adHocPolicy(at url: URL, code: SecStaticCode) throws -> AppUpdateAdHocPolicy {
        let app = try AppUpdateDirectory(url), metadata = try metadata(app)
        var components: [String: AppUpdateAdHocPolicy.Component] = [:]
        var policyBytes = 0
        func insert(_ code: SecStaticCode, key: String) throws {
            let value = try component(code)
            let size = key.utf8.count + value.identifier.utf8.count + value.entitlements.count + value.codeHash.count + 128
            guard size <= AppUpdateLimits.record / 4 - policyBytes else { throw AppUpdateFailure.size }
            policyBytes += size; components[key] = value
        }
        for slice in try slices(code) {
            try insert(slice.code, key: "@" + slice.key)
            guard components["@" + slice.key]?.identifier == metadata.identifier else { throw AppUpdateFailure.signature }
        }
        let contents = try AppUpdateDirectory(parent: app, name: "Contents")
        let info = try PropertyListSerialization.propertyList(from: contents.read("Info.plist", maximum: AppUpdateLimits.record), format: nil) as? [String: Any]
        let macOS = try AppUpdateDirectory(parent: contents, name: "MacOS")
        let helpers = try macOS.children(maximum: AppUpdateLimits.entries).filter { $0 != metadata.executable }
        var remaining = AppUpdateLimits.entries
        let executable = "Contents/MacOS/" + metadata.executable
        func walk(_ directory: AppUpdateDirectory, prefix: String, depth: Int) throws {
            guard depth < 128 else { throw AppUpdateFailure.size }
            for name in try directory.children(maximum: remaining) {
                try Task.checkCancellation()
                guard remaining > 0, let info = try directory.info(name) else { throw AppUpdateFailure.changedFile }
                remaining -= 1
                let path = prefix.isEmpty ? name : prefix + "/" + name
                switch info.st_mode & S_IFMT {
                case S_IFDIR:
                    try walk(AppUpdateDirectory(parent: directory, name: name), prefix: path, depth: depth + 1)
                case S_IFREG:
                    let fd = openat(directory.fd, name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
                    guard fd >= 0 else { throw AppUpdateDirectory.error() }
                    defer { close(fd) }
                    var magic = [UInt8](repeating: 0, count: 4)
                    let count = pread(fd, &magic, 4, 0)
                    guard count >= 0 else { throw AppUpdateDirectory.error() }
                    let machO = count == 4 && [[0xfe,0xed,0xfa,0xce], [0xce,0xfa,0xed,0xfe],
                        [0xfe,0xed,0xfa,0xcf], [0xcf,0xfa,0xed,0xfe], [0xca,0xfe,0xba,0xbe],
                        [0xbe,0xba,0xfe,0xca], [0xca,0xfe,0xba,0xbf], [0xbf,0xba,0xfe,0xca]].contains(magic.map(Int.init))
                    if path.hasPrefix("Contents/MacOS/") { guard machO else { throw AppUpdateFailure.signature } }
                    if machO && path != executable {
                        var nested: SecStaticCode?
                        guard SecStaticCodeCreateWithPath(directory.url.appendingPathComponent(name) as CFURL, [], &nested) == errSecSuccess,
                              let nested else { throw AppUpdateFailure.signature }
                        for slice in try slices(nested) { try insert(slice.code, key: path + "@" + slice.key) }
                    }
                case S_IFLNK:
                    guard !path.hasPrefix("Contents/MacOS/") else { throw AppUpdateFailure.signature }
                default: throw AppUpdateFailure.signature
                }
            }
        }
        try walk(app, prefix: "", depth: 0)
        guard helpers.allSatisfy({ name in components.keys.contains { $0.hasPrefix("Contents/MacOS/" + name + "@") } }) else { throw AppUpdateFailure.signature }
        try app.verify()
        return .init(identifier: metadata.identifier, executable: metadata.executable,
                     version: info?["CFBundleShortVersionString"] as? String, helpers: helpers, components: components)
    }
    static func approveReplacement(_ candidate: AppUpdateDirectory, requirement current: AppUpdateCodeRequirement) throws -> AppUpdateCodeRequirement {
        if let policy = current.adHoc {
            try candidate.verify()
            let candidateRequirement = try requirement(at: candidate.url)
            guard candidateRequirement.leafCertificate == nil, let next = candidateRequirement.adHoc else { throw AppUpdateFailure.signature }
            try policy.permits(next)
            try validate(candidate, requirement: candidateRequirement)
            return candidateRequirement
        }
        try validate(candidate, requirement: current)
        return current
    }
    static func validate(_ app: AppUpdateDirectory, requirement expected: AppUpdateCodeRequirement) throws {
        try app.verify()
        try validateCode(at: app.url, requirement: expected)
        if let policy = expected.adHoc {
            let actual = try adHocPolicy(at: app.url, code: staticCode(at: app.url))
            guard policy.matchesCode(actual) else { throw AppUpdateFailure.signature }
        }
        try app.verify()
    }
    private static func staticCode(at url: URL) throws -> SecStaticCode {
        var code: SecStaticCode?
        guard SecStaticCodeCreateWithPath(url as CFURL, [], &code) == errSecSuccess, let code else { throw AppUpdateFailure.requirement }
        return code
    }
    static func validateCode(at url: URL, requirement expected: AppUpdateCodeRequirement) throws {
        var code: SecStaticCode?, requirement: SecRequirement?
        guard expected.data.count <= AppUpdateLimits.record, (expected.leafCertificate?.count ?? 0) <= AppUpdateLimits.record,
              SecRequirementCreateWithData(expected.data as CFData, [], &requirement) == errSecSuccess, let requirement,
              SecStaticCodeCreateWithPath(url as CFURL, [], &code) == errSecSuccess, let code else { throw AppUpdateFailure.requirement }
        // Deliberately omit AllowNetworkAccess: this is signature validation,
        // not notarization or an assertion of Gatekeeper acceptance.
        // An ad-hoc designated requirement may contain one architecture's
        // cdhash. Its approved per-slice hashes below bind all architectures;
        // certificate builds retain their original designated requirement.
        guard SecStaticCodeCheckValidity(code, strict, expected.adHoc == nil ? requirement : nil) == errSecSuccess,
              try leaf(code) == expected.leafCertificate else { throw AppUpdateFailure.signature }
        if expected.adHoc != nil {
            guard expected.leafCertificate == nil, let hash = expected.codeHash,
                  try signingInformation(code)[kSecCodeInfoUnique] as? Data == hash else { throw AppUpdateFailure.signature }
        } else { guard expected.leafCertificate != nil else { throw AppUpdateFailure.signature } }
    }
    struct Metadata: Equatable, Sendable { let build: String; let identifier: String; let executable: String }
    static func metadata(_ app: AppUpdateDirectory) throws -> Metadata {
        let contents = try AppUpdateDirectory(parent: app, name: "Contents")
        let data = try contents.read("Info.plist", maximum: AppUpdateLimits.record)
        guard let info = try PropertyListSerialization.propertyList(from: data, format: nil) as? [String: Any],
              let build = info["CFBundleVersion"] as? String,
              let identifier = info["CFBundleIdentifier"] as? String, !identifier.isEmpty, identifier.utf8.count <= 255,
              let executable = info["CFBundleExecutable"] as? String else { throw AppUpdateFailure.build }
        try AppUpdateDirectory.name(executable)
        _ = try AppUpdateLimits.build(build); return .init(build: build, identifier: identifier, executable: executable)
    }
    static func verifyNewer(_ candidate: AppUpdateDirectory, current: AppUpdateDirectory, expected: String, running: Metadata) throws {
        let new = try metadata(candidate), old = try metadata(current)
        guard new.identifier == old.identifier, new.identifier == running.identifier, new.build == expected,
              try AppUpdateLimits.build(new.build) > AppUpdateLimits.build(old.build),
              try AppUpdateLimits.build(new.build) > AppUpdateLimits.build(running.build) else { throw AppUpdateFailure.build }
    }
}

struct AppUpdateProcessIdentity: Codable, Equatable, Sendable {
    let pid: Int32
    let seconds: UInt64
    let microseconds: UInt64
    static func read(_ pid: Int32) -> Self? {
        guard pid > 1 else { return nil }
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size,
              info.pbi_pid == UInt32(pid), info.pbi_status != UInt32(SZOMB) else { return nil }
        return .init(pid: pid, seconds: info.pbi_start_tvsec, microseconds: info.pbi_start_tvusec)
    }
    /// Failure to observe a process is not proof of its exit. Unknown liveness
    /// keeps the parent wait/rollback closed until the helper's deadline.
    var alive: Bool {
        if let current = Self.read(pid) { return current == self }
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        if proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &info, size) == size, info.pbi_status == UInt32(SZOMB) { return false }
        return !(kill(pid, 0) == -1 && errno == ESRCH)
    }
    var matches: Bool { Self.read(pid) == self }
}

struct AppUpdateRecord: Codable, Equatable, Sendable {
    enum Phase: String, Codable { case armed, swapping, swapped, launching, acknowledged, restoring, restored }
    let nonce: UUID
    let parent: AppUpdateProcessIdentity
    let parentDirectory: AppUpdateFileIdentity
    let stageDirectory: AppUpdateFileIdentity
    let appName: String
    let oldApp: AppUpdateFileIdentity
    let newApp: AppUpdateFileIdentity
    let requirement: AppUpdateCodeRequirement
    let runningBuild: String
    let bundleIdentifier: String
    let newBuild: String
    var replacementRequirement: AppUpdateCodeRequirement? = nil
    var phase: Phase = .armed
    var launched: AppUpdateProcessIdentity?
    static let filename = "transaction.json"
    static let candidate = "LLMmini.app"
    var candidateRequirement: AppUpdateCodeRequirement { replacementRequirement ?? requirement }
    func encoded() throws -> Data {
        let data = try JSONEncoder().encode(self)
        guard data.count <= AppUpdateLimits.record else { throw AppUpdateFailure.size }; return data
    }
    static func read(in stage: AppUpdateDirectory) throws -> Self {
        try stage.privateStage(); try stage.verify()
        let result = try JSONDecoder().decode(Self.self, from: stage.read(filename, maximum: AppUpdateLimits.record))
        try AppUpdateDirectory.name(result.appName)
        guard result.stageDirectory == stage.identity, result.appName.hasSuffix(".app"),
              result.bundleIdentifier.utf8.count <= 255, !result.bundleIdentifier.isEmpty,
              try AppUpdateLimits.build(result.newBuild) > AppUpdateLimits.build(result.runningBuild) else { throw AppUpdateFailure.invalidRecord }
        if let policy = result.requirement.adHoc {
            guard policy.identifier == result.bundleIdentifier, let replacement = result.replacementRequirement,
                  let candidate = replacement.adHoc, replacement.leafCertificate == nil,
                  replacement.codeHash != nil else { throw AppUpdateFailure.invalidRecord }
            try policy.permits(candidate)
        } else if let replacement = result.replacementRequirement {
            guard replacement == result.requirement else { throw AppUpdateFailure.invalidRecord }
        }
        return result
    }
}

/// The journal and both rename operands live on one volume. A failed launch is
/// rolled back only while those exact two bundle identities remain ours.
final class AppUpdateTransaction {
    let stage: AppUpdateDirectory
    let parent: AppUpdateDirectory
    private(set) var record: AppUpdateRecord
    private var recordBytes: Data
    private let writeRecord: (AppUpdateDirectory, Data, Data) throws -> Void
    init(stage: AppUpdateDirectory, writeRecord: @escaping (AppUpdateDirectory, Data, Data) throws -> Void = { try $0.write($1, name: AppUpdateRecord.filename, replacing: $2) }) throws {
        self.writeRecord = writeRecord
        self.stage = stage; record = try .read(in: stage)
        recordBytes = try stage.read(AppUpdateRecord.filename, maximum: AppUpdateLimits.record)
        parent = try AppUpdateDirectory(stage.url.deletingLastPathComponent())
        guard parent.identity == record.parentDirectory else { throw AppUpdateFailure.changedFile }
    }
    func save(_ phase: AppUpdateRecord.Phase, launched: AppUpdateProcessIdentity? = nil) throws {
        var next = record; next.phase = phase
        if let launched { next.launched = launched }
        let bytes = try next.encoded()
        try stage.verify()
        do { try writeRecord(stage, bytes, recordBytes) }
        catch AppUpdateFailure.recordPublished {
            // The new record is already observable. In particular an accepted
            // launch cannot be rolled back after the candidate sees it.
            record = next; recordBytes = bytes; throw AppUpdateFailure.recordPublished
        }
        record = next; recordBytes = bytes
    }
    private func operands(swapped: Bool) throws -> (AppUpdateDirectory, AppUpdateDirectory) {
        try stage.privateStage(); try stage.verify(); try parent.verify()
        let installed = try AppUpdateDirectory(parent: parent, name: record.appName)
        let staged = try AppUpdateDirectory(parent: stage, name: AppUpdateRecord.candidate)
        guard installed.identity == (swapped ? record.newApp : record.oldApp),
              staged.identity == (swapped ? record.oldApp : record.newApp) else { throw AppUpdateFailure.changedFile }
        return (installed, staged)
    }
    func validateBeforeSwap() throws {
        guard !record.parent.alive else { throw AppUpdateFailure.parentAlive }
        let (old, new) = try operands(swapped: false)
        try AppUpdateCodeIdentity.validate(old, requirement: record.requirement)
        try AppUpdateCodeIdentity.validate(new, requirement: record.candidateRequirement)
        let oldInfo = try AppUpdateCodeIdentity.metadata(old)
        guard oldInfo.build == record.runningBuild, oldInfo.identifier == record.bundleIdentifier else { throw AppUpdateFailure.build }
        try AppUpdateCodeIdentity.verifyNewer(new, current: old, expected: record.newBuild, running: oldInfo)
        _ = try operands(swapped: false)
    }
    func swap() throws {
        try validateBeforeSwap(); try save(.swapping)
        // Recheck after the durable intent and immediately before the syscall.
        guard !record.parent.alive else { throw AppUpdateFailure.parentAlive }
        _ = try operands(swapped: false)
        guard renameatx_np(stage.fd, AppUpdateRecord.candidate, parent.fd, record.appName, UInt32(RENAME_SWAP)) == 0 else { throw AppUpdateDirectory.error() }
        guard fsync(stage.fd) == 0, fsync(parent.fd) == 0 else { throw AppUpdateDirectory.error() }
        _ = try operands(swapped: true); try save(.swapped)
    }
    var installedURL: URL { parent.url.appendingPathComponent(record.appName) }
    func validateInstalled() throws {
        let (new, _) = try operands(swapped: true)
        try AppUpdateCodeIdentity.validate(new, requirement: record.candidateRequirement)
        let info = try AppUpdateCodeIdentity.metadata(new)
        guard info.build == record.newBuild, info.identifier == record.bundleIdentifier else { throw AppUpdateFailure.build }
    }
    func acceptAcknowledgement(_ acknowledgement: AppUpdateAcknowledgement) throws {
        guard acknowledgement.nonce == record.nonce, acknowledgement.build == record.newBuild else { throw AppUpdateFailure.acknowledgement }
        try acknowledge(acknowledgement.process)
    }
    func acknowledge(_ process: AppUpdateProcessIdentity) throws {
        guard record.phase == .launching, record.launched == process, process.alive else { throw AppUpdateFailure.acknowledgement }
        try validateInstalled(); guard process.matches else { throw AppUpdateFailure.acknowledgement }; try save(.acknowledged)
    }
    func rollback() throws {
        guard record.phase != .acknowledged, record.launched?.alive != true else { throw AppUpdateFailure.busy }
        // An interrupted journal write can leave the exchange complete already.
        try parent.verify(); try stage.verify()
        if let installed = try parent.info(record.appName), AppUpdateFileIdentity(installed) == record.oldApp { try validateRestored(); return }
        let (_, old) = try operands(swapped: true)
        try AppUpdateCodeIdentity.validate(old, requirement: record.requirement)
        // Journal failure must not prevent restoring our proven operands.
        try? save(.restoring); _ = try operands(swapped: true)
        guard renameatx_np(stage.fd, AppUpdateRecord.candidate, parent.fd, record.appName, UInt32(RENAME_SWAP)) == 0 else { throw AppUpdateDirectory.error() }
        // A sync error cannot undo the completed restoring exchange or prevent
        // opening the proven old bundle. Keep its recovery copy and journal.
        _ = fsync(parent.fd); _ = fsync(stage.fd)
        _ = try operands(swapped: false); try validateRestored(); try? save(.restored)
    }
    func validateRestored() throws {
        try parent.verify(); try stage.verify()
        let old = try AppUpdateDirectory(parent: parent, name: record.appName)
        guard old.identity == record.oldApp else { throw AppUpdateFailure.changedFile }
        try AppUpdateCodeIdentity.validate(old, requirement: record.requirement)
        let metadata = try AppUpdateCodeIdentity.metadata(old)
        guard metadata.build == record.runningBuild, metadata.identifier == record.bundleIdentifier else { throw AppUpdateFailure.build }
        try old.verify(); try parent.verify()
    }

}

struct AppUpdateAcknowledgement: Codable, Equatable {
    let nonce: UUID
    let process: AppUpdateProcessIdentity
    let build: String
}

extension AppUpdateDirectory {
    /// Enumeration uses its own open description, never a path-following walk.
    func children(maximum: Int) throws -> [String] {
        let descriptor = openat(fd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
        guard descriptor >= 0 else { throw Self.error() }
        guard let stream = fdopendir(descriptor) else { close(descriptor); throw Self.error() }
        defer { closedir(stream) }
        var result: [String] = []
        while true {
            errno = 0
            guard let entry = readdir(stream) else {
                guard errno == 0 else { throw Self.error() }; break
            }
            guard let name = DarwinDirectoryEntry.name(entry) else { throw POSIXError(.EIO) }
            if name == "." || name == ".." { continue }
            try Self.name(name)
            guard result.count < maximum else { throw AppUpdateFailure.size }
            result.append(name)
        }
        return result.sorted()
    }
}

/// Only an acknowledged predecessor, linked by the two exact app identities,
/// qualifies as a recovery copy. A similarly named folder is never sufficient.
enum AppUpdateRecovery {
    private struct Node {
        let name: String
        let identity: AppUpdateFileIdentity
        let children: [Node]?
    }
    private struct Copy {
        let stage: AppUpdateDirectory
        let record: AppUpdateRecord
    }
    private static let prefix = ".LLMmini-update-"
    private static func stageName(_ name: String) -> Bool {
        name.hasPrefix(prefix) && UUID(uuidString: String(name.dropFirst(prefix.count))) != nil
    }
    private static func snapshot(_ directory: AppUpdateDirectory, depth: Int = 0, remaining: inout Int) throws -> [Node] {
        guard depth < 128 else { throw AppUpdateFailure.size }
        return try directory.children(maximum: remaining).map { name in
            guard remaining > 0, let info = try directory.info(name), info.st_uid == geteuid() else { throw AppUpdateFailure.changedFile }
            remaining -= 1
            let identity = AppUpdateFileIdentity(info)
            let children: [Node]?
            switch info.st_mode & S_IFMT {
            case S_IFDIR:
                let child = try AppUpdateDirectory(parent: directory, name: name)
                guard child.identity == identity else { throw AppUpdateFailure.changedFile }
                children = try snapshot(child, depth: depth + 1, remaining: &remaining)
            case S_IFREG, S_IFLNK: children = nil
            default: throw AppUpdateFailure.changedFile
            }
            return Node(name: name, identity: identity, children: children)
        }
    }
    private static func remove(_ nodes: [Node], from directory: AppUpdateDirectory, retaining: [Node] = []) throws {
        guard try directory.children(maximum: 200_000) == (nodes + retaining).map(\.name).sorted() else { throw AppUpdateFailure.changedFile }
        for node in nodes {
            guard let info = try directory.info(node.name), AppUpdateFileIdentity(info) == node.identity else { throw AppUpdateFailure.changedFile }
            if let children = node.children {
                let child = try AppUpdateDirectory(parent: directory, name: node.name)
                guard child.identity == node.identity else { throw AppUpdateFailure.changedFile }
                try remove(children, from: child)
            }
            guard let info = try directory.info(node.name), AppUpdateFileIdentity(info) == node.identity,
                  unlinkat(directory.fd, node.name, node.children == nil ? 0 : AT_REMOVEDIR) == 0 else { throw AppUpdateFailure.changedFile }
        }
    }
    /// Removes only the exact freshly owned tree, without following any link.
    /// The caller holds its installation lock and has validated its marker.
    static func removeOwnedDirectory(_ directory: AppUpdateDirectory, from parent: AppUpdateDirectory) throws {
        try parent.verify(); try directory.verify(); try directory.privateStage()
        var remaining = 200_000
        let tree = try snapshot(directory, remaining: &remaining)
        let marker = tree.filter { $0.name == AppOwnedInstallationDirectory.filename }
        let markerBytes = marker.isEmpty ? nil : try directory.read(AppOwnedInstallationDirectory.filename, maximum: AppUpdateLimits.record)
        try parent.verify(); try directory.verify()
        // Keep the recovery authority until all bulk data has been removed.
        // Interrupted/failed cleanup must remain recognizable on the next run.
        try remove(tree.filter { $0.name != AppOwnedInstallationDirectory.filename }, from: directory, retaining: marker)
        try remove(marker, from: directory)
        do {
            guard let info = try parent.info(directory.url.lastPathComponent), AppUpdateFileIdentity(info) == directory.identity,
                  unlinkat(parent.fd, directory.url.lastPathComponent, AT_REMOVEDIR) == 0 else { throw AppUpdateFailure.changedFile }
        } catch {
            if let markerBytes, (try? directory.verify()) != nil, (try? directory.info(AppOwnedInstallationDirectory.filename)) == nil {
                try? directory.write(markerBytes, name: AppOwnedInstallationDirectory.filename)
            }
            throw error
        }
        guard fsync(parent.fd) == 0 else { throw AppUpdateDirectory.error() }
    }
    static func prune(after transaction: AppUpdateTransaction) throws {
        let current = transaction.record
        guard current.phase == .acknowledged else { throw AppUpdateFailure.acknowledgement }
        try transaction.validateInstalled()
        func validateLatestPrevious() throws {
            let retained = try AppUpdateDirectory(parent: transaction.stage, name: AppUpdateRecord.candidate)
            guard retained.identity == current.oldApp else { throw AppUpdateFailure.changedFile }
            try AppUpdateCodeIdentity.validate(retained, requirement: current.requirement)
            let metadata = try AppUpdateCodeIdentity.metadata(retained)
            guard metadata.build == current.runningBuild, metadata.identifier == current.bundleIdentifier else { throw AppUpdateFailure.build }
        }
        try validateLatestPrevious()
        try transaction.parent.verify(); try transaction.stage.verify()
        let names = try transaction.parent.children(maximum: 4_096).filter(stageName)
        guard names.count <= 128 else { throw AppUpdateFailure.size }
        var copies: [Copy] = []
        for name in names where name != transaction.stage.url.lastPathComponent {
            // Unrecognized, modified and unfinished stages are left untouched.
            guard let stage = try? AppUpdateDirectory(parent: transaction.parent, name: name),
                  let record = try? AppUpdateRecord.read(in: stage), record.phase == .acknowledged,
                  record.parentDirectory == current.parentDirectory, record.appName == current.appName,
                  record.bundleIdentifier == current.bundleIdentifier, record.requirement.sameUpdateFamily(as: current.requirement),
                  !record.parent.alive, let launched = record.launched, !launched.alive,
                  let ackBytes = try? stage.read("ack.json", maximum: AppUpdateLimits.record),
                  let ack = try? JSONDecoder().decode(AppUpdateAcknowledgement.self, from: ackBytes),
                  ack.nonce == record.nonce, ack.process == launched, ack.build == record.newBuild,
                  let helperBytes = try? stage.read("ready.json", maximum: AppUpdateLimits.record),
                  let helper = try? JSONDecoder().decode(AppUpdateProcessIdentity.self, from: helperBytes), !helper.alive,
                  let entries = try? stage.children(maximum: 5),
                  Set(entries).isSubset(of: [AppUpdateRecord.filename, AppUpdateRecord.candidate, "ready.json", "ack.json", "update.zip"]) else { continue }
            if let archive = try? stage.info("update.zip"), archive.st_mode & S_IFMT != S_IFREG { continue }
            copies.append(Copy(stage: stage, record: record))
        }
        // Gather the full proven chain before deleting any connecting record.
        var predecessor = current
        var chain: [Copy] = []
        while true {
            let matches = copies.filter { $0.record.newApp == predecessor.oldApp && $0.record.newBuild == predecessor.runningBuild
                && $0.record.candidateRequirement.sameCode(as: predecessor.requirement) }
            guard matches.count == 1, let copy = matches.first,
                  !chain.contains(where: { $0.stage.identity == copy.stage.identity }) else { break }
            chain.append(copy); predecessor = copy.record
        }
        var remaining = AppUpdateLimits.entries * 2 + 32
        let prepared = try chain.map { copy -> (Copy, [Node]) in
            let retained = try AppUpdateDirectory(parent: copy.stage, name: AppUpdateRecord.candidate)
            guard retained.identity == copy.record.oldApp else { throw AppUpdateFailure.changedFile }
            try AppUpdateCodeIdentity.validate(retained, requirement: copy.record.requirement)
            let metadata = try AppUpdateCodeIdentity.metadata(retained)
            guard metadata.build == copy.record.runningBuild, metadata.identifier == current.bundleIdentifier else { throw AppUpdateFailure.build }
            return (copy, try snapshot(copy.stage, remaining: &remaining))
        }
        for (copy, tree) in prepared.reversed() {
            try validateLatestPrevious()
            try transaction.parent.verify(); try copy.stage.verify(); try copy.stage.privateStage()
            guard try AppUpdateRecord.read(in: copy.stage) == copy.record else { throw AppUpdateFailure.changedFile }
            // Revalidate the signed retained bundle immediately before removal.
            let retained = try AppUpdateDirectory(parent: copy.stage, name: AppUpdateRecord.candidate)
            guard retained.identity == copy.record.oldApp else { throw AppUpdateFailure.changedFile }
            try AppUpdateCodeIdentity.validate(retained, requirement: copy.record.requirement)
            try remove(tree, from: copy.stage)
            guard let info = try transaction.parent.info(copy.stage.url.lastPathComponent), AppUpdateFileIdentity(info) == copy.stage.identity,
                  unlinkat(transaction.parent.fd, copy.stage.url.lastPathComponent, AT_REMOVEDIR) == 0 else { throw AppUpdateFailure.changedFile }
            guard fsync(transaction.parent.fd) == 0 else { throw AppUpdateDirectory.error() }
        }
    }
}

/// A permanent-path installation is disposable until selection or helper
/// handoff commits it. The marker makes interrupted preparations recognizable;
/// the directory lock prevents a recovered tree racing a live installer.
final class AppOwnedInstallationDirectory: @unchecked Sendable {
    struct Marker: Codable, Equatable {
        let format: Int
        let kind: String
        let owner: AppUpdateProcessIdentity
        let parent: AppUpdateFileIdentity
        let directory: AppUpdateFileIdentity
    }
    static let filename = ".llmmini-installation.json"
    let parent: AppUpdateDirectory
    let directory: AppUpdateDirectory
    private let marker: Marker
    private var committed = false

    init(parent: AppUpdateDirectory, name: String, kind: String,
         owner: AppUpdateProcessIdentity? = AppUpdateProcessIdentity.read(getpid())) throws {
        guard let owner else { throw AppUpdateFailure.invalidRecord }
        self.parent = parent
        directory = try parent.createDirectory(name)
        marker = Marker(format: 1, kind: kind, owner: owner, parent: parent.identity, directory: directory.identity)
        do {
            guard flock(directory.fd, LOCK_EX | LOCK_NB) == 0 else { throw AppUpdateDirectory.error() }
            try directory.write(try JSONEncoder().encode(marker), name: Self.filename)
        } catch {
            try? AppUpdateRecovery.removeOwnedDirectory(directory, from: parent)
            throw error
        }
    }

    func commit() throws {
        try parent.verify(); try directory.verify()
        guard try Self.read(in: directory) == marker,
              unlinkat(directory.fd, Self.filename, 0) == 0, fsync(directory.fd) == 0 else { throw AppUpdateFailure.changedFile }
        committed = true
    }

    func discard() throws {
        guard !committed else { return }
        guard try Self.read(in: directory) == marker else { throw AppUpdateFailure.changedFile }
        try AppUpdateRecovery.removeOwnedDirectory(directory, from: parent)
        committed = true
    }

    private static func read(in directory: AppUpdateDirectory) throws -> Marker {
        try directory.privateStage(); try directory.verify()
        return try JSONDecoder().decode(Marker.self, from: directory.read(filename, maximum: AppUpdateLimits.record))
    }

    static func isCurrentPreparation(at url: URL, kind: String) -> Bool {
        guard let directory = try? AppUpdateDirectory(url), let marker = try? read(in: directory),
              marker.format == 1, marker.kind == kind, marker.owner.matches,
              marker.directory == directory.identity,
              let parent = try? AppUpdateDirectory(url.deletingLastPathComponent()), marker.parent == parent.identity else { return false }
        return true
    }

    static func recover(in parent: AppUpdateDirectory, kind: String, preserving: Set<String> = [],
                        eligible: (String) -> Bool,
                        mayDiscard: (AppUpdateDirectory) -> Bool = { _ in true }) throws {
        for name in try parent.children(maximum: 4_096) where eligible(name) && !preserving.contains(name) {
            guard let directory = try? AppUpdateDirectory(parent: parent, name: name),
                  flock(directory.fd, LOCK_EX | LOCK_NB) == 0,
                  let marker = try? read(in: directory), marker.format == 1, marker.kind == kind,
                  marker.parent == parent.identity, marker.directory == directory.identity,
                  !marker.owner.alive, mayDiscard(directory) else { continue }
            try AppUpdateRecovery.removeOwnedDirectory(directory, from: parent)
        }
    }
}

#if DEBUG
/// The process-lifecycle acceptance harness runs only in the Debug host, and
/// only when its launcher opts in. A normal Debug run never sets the key, and
/// Release builds do not contain the harness.
enum ProcessLifecycleProofGate {
    static let optInKey = "LLMINI_PROCESS_LIFECYCLE_OPT_IN"
    static let hostBundleIdentifier = "io.github.abgitdev.llmmini.dev"

    static func permits(bundleIdentifier: String?, environment: [String: String]) -> Bool {
        bundleIdentifier == hostBundleIdentifier && environment[optInKey] == "1"
    }
}
#endif
