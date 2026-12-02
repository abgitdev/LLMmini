import Foundation
import CryptoKit

/// Version 1 adapters return an mlx-lm compatible text model and tokenizer. The
/// app owns transport, streaming, cancellation and context limits for every adapter.
enum ExternalModelAdapters {
    struct Manifest: Codable, Hashable, Sendable {
        let apiVersion: Int
        let id: String
        let version: String
        let name: String
        /// Dot-separated config paths; scalar values use JSON's string form
        /// (Boolean values are "true" / "false"). All rules must match.
        let matches: [String: String]
        let dependencies: [String: String]
        /// Locally bundled binary wheels, each bound to its full SHA-256. They
        /// retain their upstream license and are installed only after consent.
        var bundledWheels: [String: String]? = nil
        /// Interface 1 is always Chat-only. Interface 2 may declare one reviewed
        /// tool dialect bound to the exact tokenizer template, never authority.
        var agent: ExternalAgentProtocol.Capability? = nil

        func accepts(_ config: [String: Any]) -> Bool {
            matches.allSatisfy { path, expected in
                var value: Any = config
                for component in path.split(separator: ".") {
                    guard let next = (value as? [String: Any])?[String(component)] else { return false }
                    value = next
                }
                if let value = value as? String { return value == expected }
                guard let data = try? JSONSerialization.data(withJSONObject: value, options: [.fragmentsAllowed]),
                      let rendered = String(data: data, encoding: .utf8) else { return false }
                return rendered == expected
            }
        }
    }

    struct Package: Hashable, Sendable {
        let directory: URL
        let manifest: Manifest
        let digest: String

        func revalidate() throws {
            guard try ExternalModelAdapters.read(directory).digest == digest else { throw Failure.changed }
        }

        var layout: ExternalMLXEngine.Layout {
            .init(root: directory.appendingPathComponent("environment"), adapter: self)
        }
    }

    enum Failure: LocalizedError {
        case invalid, changed, installation(String)
        var errorDescription: String? {
            switch self {
            case .invalid: String(localized: "This adapter package is invalid or uses an unsupported interface version.")
            case .changed: String(localized: "The model package or engine changed. Select the model again.")
            case .installation(let reason): reason
            }
        }
    }

    static let files = ["manifest.json", "adapter.py", "requirements.lock"]
    static let maximumFileBytes = 2 * 1024 * 1024
    static let maximumWheelBytes = 16 * 1024 * 1024

    static func validComponent(_ value: String) -> Bool {
        !value.isEmpty && value.count <= 80 && value != "." && value != ".."
            && value.utf8.allSatisfy { (48...57).contains($0) || (65...90).contains($0)
                || (97...122).contains($0) || $0 == 45 || $0 == 46 || $0 == 95 }
    }

    /// Inspect bounded regular files only. Optional binary wheels are hashed as
    /// opaque files; inspection never imports code or unpacks an archive.
    static func read(_ directory: URL) throws -> Package {
        var hasher = SHA256()
        var manifestData = Data()
        for name in files {
            let url = directory.appendingPathComponent(name)
            let data = try BoundedFileReader.completeData(at: url, maximumBytes: maximumFileBytes)
            guard !data.isEmpty else { throw Failure.invalid }
            hasher.update(data: Data(name.utf8)); hasher.update(data: Data([0])); hasher.update(data: data)
            if name == "manifest.json" { manifestData = data }
        }
        let manifest = try JSONDecoder().decode(Manifest.self, from: manifestData)
        let wheels = manifest.bundledWheels ?? [:]
        guard [1, 2, 3].contains(manifest.apiVersion),
              manifest.apiVersion != 1 || manifest.agent == nil,
              manifest.agent.map({ StableDigest.isSHA256Digest($0.templateSHA256) }) ?? true,
              validComponent(manifest.id), validComponent(manifest.version),
              !manifest.name.isEmpty, manifest.name.count <= 120,
              let architecture = manifest.matches["model_type"], !architecture.isEmpty,
              !manifest.matches.isEmpty, manifest.matches.count <= 32,
              manifest.matches.allSatisfy({ $0.key.count <= 128 && $0.value.count <= 256 }),
              manifest.dependencies["mlx"] != nil, manifest.dependencies["mlx-lm"] != nil,
              manifest.dependencies.count <= 128,
              manifest.dependencies.allSatisfy({ validComponent($0.key) && validComponent($0.value) }),
              wheels.count <= 4,
              wheels.allSatisfy({ validComponent($0.key) && $0.key.hasSuffix(".whl")
                  && StableDigest.isSHA256Digest($0.value) })
        else { throw Failure.invalid }
        for name in wheels.keys.sorted() {
            let data = try BoundedFileReader.completeData(
                at: directory.appendingPathComponent(name), maximumBytes: maximumWheelBytes)
            guard !data.isEmpty,
                  SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == wheels[name]
            else { throw Failure.invalid }
            hasher.update(data: Data(name.utf8)); hasher.update(data: Data([0])); hasher.update(data: data)
        }
        return Package(directory: URL(fileURLWithPath: directory.standardizedFileURL.path, isDirectory: true), manifest: manifest,
                       digest: hasher.finalize().map { String(format: "%02x", $0) }.joined())
    }

    static func root(beside engine: ExternalMLXEngine.Layout) -> URL {
        engine.root.deletingLastPathComponent().appendingPathComponent("adapters")
    }

    static func bundledPrism(in bundle: Bundle = .main) throws -> Package {
        guard let resources = bundle.resourceURL else { throw Failure.invalid }
        return try read(resources.appendingPathComponent("ExternalAdapters/prism-hadamard"))
    }

    static func bundled(in bundle: Bundle = .main) -> [Package] {
        guard let directory = bundle.resourceURL?.appendingPathComponent("ExternalAdapters"),
              let children = try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        else { return [] }
        return children.prefix(128).compactMap { try? read($0) }
    }

    /// A setup suggestion is not a runtime binding or permission to execute.
    /// Offer only one intact provider for the exact package and tool template.
    static func installation(for model: DiscoveredModel, candidates: [Package]) -> Package? {
        guard !model.isLoadable, model.externalEngine == nil,
              model.packageFormat == .mlxSafetensors, !model.incompatibilities.isEmpty,
              model.incompatibilities.allSatisfy({ reason in
                  switch reason {
                  case .unsupportedArchitecture, .requiresCustomModelCode, .requiresDedicatedRuntime: true
                  default: false
                  }
              }),
              let data = try? BoundedFileReader.completeData(
                  at: model.sourceURL.appendingPathComponent("config.json"), maximumBytes: 4 * 1024 * 1024),
              let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return nil }
        let template = ExternalAgentProtocol.templateDigest(at: model.sourceURL)
        let matches = candidates.filter { package in
            package.manifest.accepts(config)
                && (package.manifest.agent.map { $0.templateSHA256 == template } ?? true)
                && (try? package.revalidate()) != nil
        }
        return matches.count == 1 ? matches[0] : nil
    }

    /// Opaque version labels cannot establish update order. Numeric components
    /// are compared as integers, so 1.10 is newer than 1.9, not the reverse.
    static func isNewer(_ candidate: String, than installed: String) -> Bool {
        func components(_ text: String) -> [Int]? {
            let pieces = text.split(separator: ".", omittingEmptySubsequences: false)
            guard (1...4).contains(pieces.count), pieces.allSatisfy({ !$0.isEmpty && $0.utf8.allSatisfy { (48...57).contains($0) } })
            else { return nil }
            let result = pieces.compactMap { Int($0) }
            return result.count == pieces.count ? result : nil
        }
        guard let lhs = components(candidate), let rhs = components(installed) else { return false }
        for index in 0..<max(lhs.count, rhs.count) {
            let left = index < lhs.count ? lhs[index] : 0
            let right = index < rhs.count ? rhs[index] : 0
            if left != right { return left > right }
        }
        return false
    }

    static func update(for installed: Package, candidates: [Package]) -> Package? {
        candidates.filter { $0.manifest.id == installed.manifest.id && $0.digest != installed.digest
            && isNewer($0.manifest.version, than: installed.manifest.version) }
            .max { isNewer($1.manifest.version, than: $0.manifest.version) }
    }

    static func update(for model: DiscoveredModel) -> Package? {
        guard let installed = model.externalEngine?.layout.adapter,
              let update = update(for: installed, candidates: bundled()),
              let data = try? BoundedFileReader.completeData(
                  at: model.sourceURL.appendingPathComponent("config.json"), maximumBytes: maximumFileBytes),
              let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              update.manifest.accepts(config) else { return nil }
        return update
    }

    struct Selection: Codable {
        let current: String
        let previous: String?
    }

    static func selection(in directory: URL) throws -> Selection {
        let url = directory.appendingPathComponent("active.json")
        let data = try BoundedFileReader.completeData(at: url, maximumBytes: 4095)
        let result = try JSONDecoder().decode(Selection.self, from: data)
        guard validComponent(result.current), result.previous.map(validComponent) ?? true else { throw Failure.invalid }
        return result
    }

    static func installed(beside engine: ExternalMLXEngine.Layout) -> [Package] {
        let root = root(beside: engine)
        let directories = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)) ?? []
        return directories.prefix(128).compactMap { directory in
            guard validComponent(directory.lastPathComponent),
                  let active = try? selection(in: directory),
                  let package = try? read(directory.appendingPathComponent("versions/" + active.current)),
                  package.manifest.id == directory.lastPathComponent else { return nil }
            return package
        }.sorted { $0.manifest.id < $1.manifest.id }
    }

    static func install(_ package: Package, beside engine: ExternalMLXEngine.Layout,
                        uv suppliedUV: URL? = nil,
                        run: (URL, [String], TimeInterval) async -> Result<Data, ExternalMLXEngine.ProbeError> = {
                            await ExternalMLXEngine.runProcess($0, $1, timeout: $2)
                        },
                        describe: (ExternalMLXEngine.Layout) async -> ExternalMLXEngine.Status = {
                            await ExternalMLXEngine.status(of: $0)
                        }) async throws -> Package {
        try package.revalidate()
        guard let uv = suppliedUV ?? ExternalMLXEngine.locateUV() else {
            throw Failure.installation(String(localized: "Installing the engine needs uv, which was not found. Install uv first, then reopen this window."))
        }
        let directory = root(beside: engine).appendingPathComponent(package.manifest.id)
        let version = package.manifest.version + "-" + UUID().uuidString
        let destination = directory.appendingPathComponent("versions/" + version)
        let versions = destination.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: versions, withIntermediateDirectories: true)
        let parent = try AppUpdateDirectory(versions)
        func selectedVersions() throws -> Set<String> {
            guard FileManager.default.fileExists(atPath: directory.appendingPathComponent("active.json").path) else { return [] }
            let selected = try selection(in: directory)
            return Set([selected.current, selected.previous].compactMap { $0 })
        }
        if let retained = try? selectedVersions() {
            try AppOwnedInstallationDirectory.recover(in: parent, kind: "adapter", preserving: retained,
                eligible: { $0.count > 37 && UUID(uuidString: String($0.suffix(36))) != nil })
        }
        let owned = try AppOwnedInstallationDirectory(parent: parent, name: version, kind: "adapter")
        defer {
            // Re-read selection after the joined installer, including competing
            // commits. An unreadable pointer never authorizes deletion.
            if let retained = try? selectedVersions(), !retained.contains(version) { try? owned.discard() }
        }
        for name in files + (package.manifest.bundledWheels ?? [:]).keys.sorted() {
            try FileManager.default.copyItem(at: package.directory.appendingPathComponent(name),
                                            to: destination.appendingPathComponent(name))
        }
        let copied = try read(destination)
        guard copied.digest == package.digest else { throw Failure.changed }
        // A venv is created at its permanent version path: moving it breaks
        // interpreter/script paths. Failed installs never replace the active one.
        let wheelDirectory = (copied.manifest.bundledWheels ?? [:]).isEmpty
            ? [] : ["--directory", destination.path]
        let commands = [
            ["venv", "--python", "3.12", copied.layout.root.path],
            wheelDirectory + ["pip", "sync", "--python", copied.layout.interpreter.path, "--require-hashes", "--only-binary", ":all:",
             destination.appendingPathComponent("requirements.lock").path]
        ]
        for command in commands {
            try Task.checkCancellation()
            if case .failure(let error) = await run(uv, command, ExternalMLXEngine.installationTimeout) {
                throw Failure.installation(String(describing: error))
            }
        }
        try copied.revalidate()
        guard case .installed = await describe(copied.layout) else { throw Failure.invalid }
        try Task.checkCancellation()
        let old = try? selection(in: directory)
        try JSONEncoder().encode(Selection(current: version, previous: old?.current))
            .write(to: directory.appendingPathComponent("active.json"), options: .atomic)
        try owned.commit()
        return copied
    }

    static func rollback(_ package: Package, beside engine: ExternalMLXEngine.Layout) async throws {
        let directory = root(beside: engine).appendingPathComponent(package.manifest.id)
        let active = try selection(in: directory)
        guard let previous = active.previous else { throw Failure.invalid }
        let candidate = try read(directory.appendingPathComponent("versions/" + previous))
        guard candidate.manifest.id == package.manifest.id,
              case .installed = await ExternalMLXEngine.status(of: candidate.layout) else { throw Failure.invalid }
        try JSONEncoder().encode(Selection(current: previous, previous: active.current))
            .write(to: directory.appendingPathComponent("active.json"), options: .atomic)
    }
}
