import Darwin
import Foundation

enum SetupReadinessStatus: Equatable {
    case checking, ready, optional, needsAttention

    init(ready: Bool?, required: Bool) {
        switch ready {
        case nil: self = .checking
        case true?: self = .ready
        case false?: self = required ? .needsAttention : .optional
        }
    }
}

enum SetupModelSource: Equatable {
    case noFolder, checking, unavailable, found(Int)

    @MainActor
    init(library: ModelLibrary) {
        if library.rootPaths.isEmpty { self = .noFolder }
        else if let reachable = library.hasReachableModelRoot {
            self = reachable ? .found(library.models.count) : .unavailable
        } else {
            self = library.isScanning ? .checking : .unavailable
        }
    }

    var ready: Bool? {
        switch self {
        case .checking: nil
        case .noFolder, .unavailable: false
        case .found(let count): count > 0
        }
    }
}

struct SetupRequiredReadiness {
    static let permissions: [MacOSPermission] = [.screenRecording, .accessibility]

    let supportedMac: Bool
    let modelSource: SetupModelSource

    func attentionCount(permissionStatuses: [MacOSPermission: MacOSPermissionStatus]) -> Int? {
        let grants = Self.permissions.compactMap { permissionStatuses[$0] }
        guard let modelsReady = modelSource.ready, grants.count == Self.permissions.count else { return nil }
        return [supportedMac, modelsReady].count { !$0 } + grants.count { $0 != .allowed }
    }

    static let currentMacSupported: Bool = {
        var supportsARM: Int32 = 0
        var size = MemoryLayout.size(ofValue: supportsARM)
        let status = sysctlbyname("hw.optional.arm64", &supportsARM, &size, nil, 0)
        return status == 0 && supportsARM == 1
            && ProcessInfo.processInfo.isOperatingSystemAtLeast(.init(majorVersion: 15, minorVersion: 0, patchVersion: 0))
    }()
}

struct SetupOptionalReadiness: Equatable, Sendable {
    let developerToolsInstalled: Bool
    let pythonEngineInstalled: Bool

    static func inspect(engineLayout: ExternalMLXEngine.Layout?) async -> Self {
        async let developerTools = DeveloperTools.selectedDirectory()
        async let engineInstalled = Task.detached(priority: .utility) {
            hasInstalledEngine(beside: engineLayout)
        }.value
        let directory = await developerTools
        let hasTools = await Task.detached(priority: .utility) {
            directory.map { DeveloperTools.hasSwiftAndGit(in: $0) } ?? false
        }.value
        return await Self(developerToolsInstalled: hasTools, pythonEngineInstalled: engineInstalled)
    }

    static func hasInstalledEngine(beside base: ExternalMLXEngine.Layout?) -> Bool {
        guard let base, let installed = try? ExternalEngineVersions.selected(beside: base) else { return false }
        return installed.validatedInterpreter() != nil
    }
}
