import Foundation
import Observation
import Security

@MainActor
@Observable
final class MacOSPermissions {
    private struct Snapshot: Equatable {
        let identity: String
        let allowed: [MacOSPermission]

        init(identity: String, allowed: [MacOSPermission]) {
            self.identity = identity
            self.allowed = allowed
        }

        init?(stored: [String: Any]?) {
            guard let identity = stored?["identity"] as? String,
                  let allowed = stored?["allowed"] as? [String] else { return nil }
            self.init(identity: identity, allowed: allowed.compactMap(MacOSPermission.init(rawValue:)))
        }

        var stored: [String: Any] { ["identity": identity, "allowed": allowed.map(\.rawValue)] }
    }

    static let shared = MacOSPermissions(
        client: SystemComputerPermissionClient.shared,
        defaults: AppLaunchPolicy.suppressesPermissionRequests() ? nil : .standard
    )
    static let snapshotKey = "macOSPermissions.lastSnapshot"

    private let client: any MacOSPermissionProviding
    private let defaults: UserDefaults?
    private let identity: () -> String
    @ObservationIgnored private lazy var currentIdentity = identity()
    private(set) var statuses: [MacOSPermission: MacOSPermissionStatus] = [:]
    private(set) var lostAfterUpdate: [MacOSPermission] = []
    private(set) var requestInProgress = false
    /// Restart-only permissions the user went to grant from LLMmini in this
    /// run. The process cannot see whether the grant was given, only that it
    /// may now be waiting for a restart.
    private(set) var grantsStarted: Set<MacOSPermission> = []

    init(client: any MacOSPermissionProviding, defaults: UserDefaults? = nil,
         identity: @escaping () -> String = { MacOSPermissions.buildIdentity() }) {
        self.client = client
        self.defaults = defaults
        self.identity = identity
    }

    var attentionCount: Int? {
        guard !statuses.isEmpty else { return nil }
        return statuses.values.count { $0 != .allowed }
    }

    func refresh() {
        let permissions = MacOSPermission.allCases
        let current = Dictionary(uniqueKeysWithValues: permissions.map { ($0, client.status(for: $0)) })
        if current != statuses { statuses = current }
        let allowed = permissions.filter { current[$0] == .allowed }
        let stillMissing = lostAfterUpdate.filter { !allowed.contains($0) }
        if stillMissing != lostAfterUpdate { lostAfterUpdate = stillMissing }
        guard let defaults else { return }

        let snapshot = Snapshot(identity: currentIdentity, allowed: allowed)
        let previous = Snapshot(stored: defaults.dictionary(forKey: Self.snapshotKey))
        if let previous, previous.identity != snapshot.identity {
            lostAfterUpdate = previous.allowed.filter { !allowed.contains($0) }
        }
        if snapshot != previous { defaults.set(snapshot.stored, forKey: Self.snapshotKey) }
    }

    func request(_ permission: MacOSPermission) async {
        guard !requestInProgress, let status = statuses[permission], permission.canRequest(status) else { return }
        requestInProgress = true
        defer { requestInProgress = false }
        await client.request(permission)
        refresh()
        noteGrantStarted(permission)
    }

    /// The user used "Allow…" or went to System Settings for this permission.
    func noteGrantStarted(_ permission: MacOSPermission) {
        guard permission.grantNeedsRestart else { return }
        grantsStarted.insert(permission)
    }

    /// The Setup row offers "Restart LLMmini": the grant was started here and
    /// this process still reads the permission as missing.
    func offersRestart(for permission: MacOSPermission) -> Bool {
        guard grantsStarted.contains(permission), let status = statuses[permission] else { return false }
        return status != .allowed
    }

    func dismissUpdateNotice() {
        lostAfterUpdate = []
    }

    private nonisolated static func buildIdentity() -> String {
        var code: SecCode?
        var staticCode: SecStaticCode?
        var information: CFDictionary?
        let bundle = Bundle.main
        if SecCodeCopySelf([], &code) == errSecSuccess, let code,
           SecCodeCopyStaticCode(code, [], &staticCode) == errSecSuccess, let staticCode,
           SecCodeCopySigningInformation(staticCode, SecCSFlags(rawValue: kSecCSSigningInformation), &information) == errSecSuccess,
           let hash = (information as? [String: Any])?[kSecCodeInfoUnique as String] as? Data {
            return bundle.bundleURL.path + ":" + hash.base64EncodedString()
        }
        let values = try? bundle.executableURL?.resourceValues(forKeys: [.contentModificationDateKey, .fileSizeKey])
        let version = bundle.object(forInfoDictionaryKey: "CFBundleVersion") ?? ""
        return "\(bundle.bundleURL.path):\(version):\(values?.contentModificationDate?.timeIntervalSince1970 ?? 0):\(values?.fileSize ?? 0)"
    }
}
