import Darwin
import Foundation

/// Locates SwiftPM products using workspace-relative, no-follow filesystem reads.
enum SwiftPMProductLocator {
    enum Configuration: String, CaseIterable {
        case debug, release
    }

    private enum Layout: CaseIterable {
        case swiftBuild, native

        func productFolder(in buildRoot: String, configuration: Configuration?) -> String {
            func name(_ configuration: Configuration) -> String {
                self == .swiftBuild ? configuration.rawValue.capitalized : configuration.rawValue
            }
            let folder = configuration.map(name) ?? "<" + Configuration.allCases.map(name).joined(separator: "|") + ">"
            switch self {
            case .swiftBuild:
                return "\(buildRoot)/out/Products/\(folder)"
            case .native:
                let triple = configuration == nil ? "<triple>" : SwiftPMProductLocator.nativeTriple
                return "\(buildRoot)/\(triple)/\(folder)"
            }
        }
    }

    private static let maximumExecutables = 6
    private static let maximumDirectoryEntries = 512
    static let packageBuildDirectory = ".build"
    private static let managedBuildDirectoryName = ".llmini-build"
    static let buildFolderCommand = "swift build --show-bin-path"
    static let packageProductFolders = Layout.allCases.map {
        $0.productFolder(in: packageBuildDirectory, configuration: nil) + "/"
    }.joined(separator: " or ")

    #if arch(arm64)
    private static let nativeTriple = "arm64-apple-macosx"
    #else
    private static let nativeTriple = "x86_64-apple-macosx"
    #endif

    static func packageBuildPath(in path: String) -> (root: String, suffix: ArraySlice<Substring>)? {
        let components = path.split(separator: "/", omittingEmptySubsequences: false)
        guard let index = components.lastIndex(of: Substring(packageBuildDirectory)) else { return nil }
        return (components[...index].joined(separator: "/"), components.dropFirst(index + 1))
    }

    static func managedBuildDirectory(in packageDirectory: String) -> String {
        packageDirectory.isEmpty ? managedBuildDirectoryName : "\(packageDirectory)/\(managedBuildDirectoryName)"
    }

    static func managedBuildRoots(in managedDirectory: String, policy: WorkspacePathPolicy) -> [String] {
        entries(in: "\(managedDirectory)/SwiftPM", policy: policy)
            .filter { $0.kind == .directory }.map(\.relativePath)
    }

    static func productFolders(
        in buildRoot: String, configuration: Configuration? = nil, policy: WorkspacePathPolicy
    ) -> [String] {
        let configurations = configuration.map { [$0] } ?? Configuration.allCases
        return Layout.allCases.flatMap { layout in
            configurations.map { layout.productFolder(in: buildRoot, configuration: $0) }
        }.filter { folder in
            guard let mode = try? policy.nodeMode(at: folder) else { return false }
            return mode & S_IFMT == S_IFDIR
        }
    }

    static func productPath(
        _ product: String, in buildRoot: String, configuration: Configuration, policy: WorkspacePathPolicy
    ) -> String {
        let bundlePath = product.hasSuffix("/") ? String(product.dropLast()) : product
        let isBundle = bundlePath.hasSuffix(".app")
        for folder in productFolders(in: buildRoot, configuration: configuration, policy: policy) {
            let path = "\(folder)/\(isBundle ? bundlePath : product)"
            guard let mode = try? policy.nodeMode(at: path) else { continue }
            let type = mode & S_IFMT
            if type == S_IFREG || (isBundle && type == S_IFDIR) { return "\(folder)/\(product)" }
        }
        // Preserve the native path and its validation error when neither exists.
        return Layout.native.productFolder(in: buildRoot, configuration: configuration) + "/" + product
    }

    static func executables(
        in buildRoots: [String], configuration: Configuration? = nil, policy: WorkspacePathPolicy
    ) -> [String] {
        var executables: [String] = []
        for buildRoot in buildRoots {
            for folder in productFolders(in: buildRoot, configuration: configuration, policy: policy) {
                for entry in entries(in: folder, policy: policy) where entry.kind == .file {
                    let path = entry.relativePath
                    guard (path as NSString).pathExtension.isEmpty,
                          let mode = try? policy.nodeMode(at: path),
                          mode & S_IFMT == S_IFREG, mode & S_IXUSR != 0
                    else { continue }
                    executables.append(path)
                    if executables.count == maximumExecutables { return executables }
                }
            }
        }
        return executables
    }

    private static func entries(in directory: String, policy: WorkspacePathPolicy) -> [WorkspaceEnumerationEntry] {
        (try? policy.enumerateRecursively(
            at: directory, maximumEntries: maximumDirectoryEntries, maximumDepth: 0,
            skipHidden: false, excludedDirectoryNames: []
        ))?.entries ?? []
    }
}
