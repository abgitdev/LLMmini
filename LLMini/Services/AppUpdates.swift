import AppKit
import Foundation
import Observation
import SwiftUI

struct AppUpdateConfiguration: Sendable {
    let policy: AppUpdateNetwork.Policy
    let publicKey: Data?
    let build: String
    let bundleIdentifier: String
    let bundleURL: URL
    static func live(bundle: Bundle = .main) throws -> Self {
        guard let owner = bundle.object(forInfoDictionaryKey: "LLMiniUpdateRepositoryOwner") as? String,
              let repository = bundle.object(forInfoDictionaryKey: "LLMiniUpdateRepositoryName") as? String,
              let build = bundle.object(forInfoDictionaryKey: "CFBundleVersion") as? String,
              let identifier = bundle.bundleIdentifier else { throw AppUpdateFailure.invalidRecord }
        let key = (bundle.object(forInfoDictionaryKey: "LLMiniUpdatePublicKey") as? String).flatMap { Data(base64Encoded: $0) }
        return .init(policy: try .init(owner: owner, repository: repository, build: build), publicKey: key,
                     build: build, bundleIdentifier: identifier, bundleURL: bundle.bundleURL)
    }
}

struct AppUpdateRelease: Equatable, Sendable {
    let build: String
    let notes: String
    let archiveURL: URL
    let signatureURL: URL
    let size: Int64
}

enum AppUpdateCatalog {
    struct Asset: Decodable { let name: String; let size: Int64; let browser_download_url: URL }
    struct Release: Decodable { let tag_name: String; let body: String?; let draft: Bool; let prerelease: Bool; let assets: [Asset] }
    struct Manifest: Codable { let schema: Int; let build: String; let asset: String; let size: Int64 }
    static func release(_ bytes: Data, policy: AppUpdateNetwork.Policy) throws -> Release {
        guard bytes.count <= 512 * 1_024 else { throw AppUpdateFailure.size }
        let release = try JSONDecoder().decode(Release.self, from: bytes)
        guard !release.draft, !release.prerelease, !release.tag_name.isEmpty, release.assets.count <= 100,
              Set(release.assets.map(\.name)).count == release.assets.count,
              release.assets.allSatisfy({ asset in
                  policy.permits(asset.browser_download_url, purpose: .asset)
                    && asset.browser_download_url.lastPathComponent == asset.name
                    && asset.browser_download_url.deletingLastPathComponent().lastPathComponent == release.tag_name
                    && asset.size >= 0 && asset.size <= AppUpdateLimits.archive
              }) else { throw AppUpdateFailure.invalidRecord }
        return release
    }
    static func candidate(_ bytes: Data, release: Release, runningBuild: String) throws -> AppUpdateRelease? {
        guard bytes.count <= AppUpdateLimits.record else { throw AppUpdateFailure.size }
        let manifest = try JSONDecoder().decode(Manifest.self, from: bytes)
        guard manifest.schema == 1, manifest.asset.hasSuffix(".zip"), manifest.asset.utf8.count <= 255,
              manifest.size > 0, manifest.size <= AppUpdateLimits.archive,
              let archive = release.assets.first(where: { $0.name == manifest.asset }), archive.size == manifest.size,
              let signature = release.assets.first(where: { $0.name == manifest.asset + ".sig" }), signature.size > 0, signature.size <= 1_024 else { throw AppUpdateFailure.invalidRecord }
        guard try AppUpdateLimits.build(manifest.build) > AppUpdateLimits.build(runningBuild) else { return nil }
        let notes = readableNotes(String((release.body ?? "").prefix(8_000)))
        return .init(build: manifest.build, notes: notes, archiveURL: archive.browser_download_url,
                     signatureURL: signature.browser_download_url, size: manifest.size)
    }

    /// A release description as plain text: one blank line between blocks,
    /// list items on their own lines, code as written, inline Markdown reduced
    /// to its text. Nothing in it is rendered or becomes a link.
    static func readableNotes(_ markdown: String) -> String {
        var blocks: [[String]] = []
        var current: [String] = []
        var fence: String?
        func endBlock() {
            if !current.isEmpty { blocks.append(current) }
            current = []
        }
        for rawLine in markdown.replacingOccurrences(of: "\r\n", with: "\n").split(separator: "\n", omittingEmptySubsequences: false) {
            let line = String(rawLine).replacingOccurrences(of: "\t", with: "    ")
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if let marker = fence {
                if trimmed.hasPrefix(marker), trimmed.allSatisfy({ $0 == marker.first }) {
                    fence = nil
                    endBlock()
                } else {
                    current.append(line)
                }
                continue
            }
            let fenceMarker = trimmed.prefix { $0 == "`" || $0 == "~" }
            if fenceMarker.count >= 3, Set(fenceMarker).count == 1 {
                endBlock()
                fence = String(fenceMarker)
                continue
            }
            if trimmed.isEmpty || (trimmed.count >= 3 && Set(trimmed.filter { $0 != " " }).count == 1
                                   && "-*_=".contains(trimmed.first!)) {
                endBlock()
                continue
            }
            var body = Substring(trimmed)
            while body.hasPrefix(">") { body = body.dropFirst().drop { $0 == " " } }
            let indent = String(repeating: "  ", count: min(3, line.prefix { $0 == " " }.count / 2))
            let level = body.prefix { $0 == "#" }.count
            if (1...6).contains(level), body.dropFirst(level).first.map({ $0 == " " }) ?? true {
                endBlock()
                current.append(inlineText(body.dropFirst(level).trimmingCharacters(in: CharacterSet(charactersIn: "# "))))
                endBlock()
                continue
            }
            if let marker = ["- ", "* ", "+ "].first(where: body.hasPrefix) {
                current.append(indent + "• " + inlineText(body.dropFirst(marker.count)))
                continue
            }
            let digits = body.prefix { $0.isNumber }
            if (1...3).contains(digits.count), let after = body.dropFirst(digits.count).first, after == "." || after == ")",
               body.dropFirst(digits.count + 1).first == " " {
                current.append(indent + digits + ". " + inlineText(body.dropFirst(digits.count + 2)))
                continue
            }
            if !body.hasPrefix("• "), !line.hasPrefix(" "), current.last.map(isListLine) == true {
                endBlock()
            }
            current.append(inlineText(body.hasSuffix("\\") ? body.dropLast() : body))
        }
        endBlock()
        return blocks.map { $0.joined(separator: "\n") }.joined(separator: "\n\n")
    }

    private static func isListLine(_ line: String) -> Bool {
        let line = line.drop { $0 == " " }
        if line.hasPrefix("• ") { return true }
        let digits = line.prefix { $0.isNumber }
        return !digits.isEmpty && line.dropFirst(digits.count).hasPrefix(". ")
    }

    private static func inlineText<S: StringProtocol>(_ value: S) -> String {
        let text = String(value).trimmingCharacters(in: .whitespaces)
        let parsed = try? AttributedString(markdown: text, options: .init(allowsExtendedAttributes: false,
            interpretedSyntax: .inlineOnlyPreservingWhitespace, failurePolicy: .returnPartiallyParsedIfPossible))
        return parsed.map { String($0.characters) } ?? text
    }
}

/// One app owner, independent of the selected conversation. The only requests
/// it can make are bounded public release GETs through AppUpdateNetwork.
@Observable @MainActor
final class AppUpdates {
    static let automaticKey = "updates.automatic.v1"
    static let lastAttemptKey = "updates.lastAttempt.v1"
    static let dismissedKey = "updates.dismissedBuild.v1"
    enum Status { case idle, checking, current, unavailable, preparing, installing, failed }
    private(set) var status: Status = .idle
    private(set) var available: AppUpdateRelease?
    private(set) var dismissedBuild: String?
    var automatic: Bool {
        didSet { defaults.set(automatic, forKey: Self.automaticKey) }
    }
    var visibleRelease: AppUpdateRelease? { available.flatMap { $0.build == dismissedBuild ? nil : $0 } }
    var isInstalling: Bool { status == .preparing || status == .installing }
    var isChecking: Bool { status == .checking }
    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let configuration: AppUpdateConfiguration
    @ObservationIgnored private let network: AppUpdateNetwork
    @ObservationIgnored private let now: @Sendable () -> Date
    @ObservationIgnored private var automaticTask: Task<Void, Never>?
    @ObservationIgnored private var operation: Task<Void, Never>?
    private var operationID: UUID?
    @ObservationIgnored var installation: (@MainActor (AppUpdateRelease) async throws -> Void)?
    @ObservationIgnored var hasActiveWork: @MainActor () -> Bool = { false }

    init(configuration: AppUpdateConfiguration, defaults: UserDefaults, network: AppUpdateNetwork = .init(), now: @escaping @Sendable () -> Date = { Date() }) {
        self.configuration = configuration; self.defaults = defaults; self.network = network; self.now = now
        automatic = defaults.object(forKey: Self.automaticKey) as? Bool ?? true
        dismissedBuild = defaults.string(forKey: Self.dismissedKey)
    }
    deinit { automaticTask?.cancel(); operation?.cancel() }
    func startAutomaticChecks() {
        guard automaticTask == nil else { return }
        automaticTask = Task { @MainActor [weak self] in
            while !Task.isCancelled {
                guard self != nil else { return }
                await self?.check(manual: false)
                var delay: TimeInterval?
                let wakeup = RuntimeMonitorWakeup { [weak self] in
                    guard let self, self.automatic, self.operationID == nil, !self.isInstalling else { return }
                    let elapsed = self.now().timeIntervalSince1970 - self.defaults.double(forKey: Self.lastAttemptKey)
                    delay = self.defaults.object(forKey: Self.lastAttemptKey) == nil || elapsed < 0
                        ? 0 : max(0, 86_400 - elapsed)
                }
                await wakeup.wait(until: delay.map { Date().addingTimeInterval($0) }, tolerance: 60)
            }
        }
    }
    func check(manual: Bool) async {
        guard operation == nil, !isInstalling, manual || automatic else { return }
        let date = now(), elapsed = date.timeIntervalSince1970 - defaults.double(forKey: Self.lastAttemptKey)
        guard manual || defaults.object(forKey: Self.lastAttemptKey) == nil || elapsed >= 86_400 || elapsed < 0 else { return }
        defaults.set(date.timeIntervalSince1970, forKey: Self.lastAttemptKey)
        status = .checking
        let id = UUID(); operationID = id
        let task = Task { @MainActor [self] in
            do {
                let response = try await network.fetch(configuration.policy.latest, policy: configuration.policy, purpose: .latest, maximum: 512 * 1_024)
                let release = try AppUpdateCatalog.release(response.data, policy: configuration.policy)
                guard let manifest = release.assets.first(where: { $0.name == "update.json" }), manifest.size > 0, manifest.size <= AppUpdateLimits.record else { throw AppUpdateFailure.invalidRecord }
                let bytes = try await network.fetch(manifest.browser_download_url, policy: configuration.policy, purpose: .asset, maximum: Int64(AppUpdateLimits.record))
                guard bytes.count == manifest.size else { throw AppUpdateFailure.size }
                let candidate = try AppUpdateCatalog.candidate(bytes.data, release: release, runningBuild: configuration.build)
                try Task.checkCancellation(); available = candidate; status = .current
            } catch { if !Task.isCancelled { status = .unavailable } else { status = .idle } }
        }
        operation = task
        await withTaskCancellationHandler { await task.value } onCancel: { task.cancel() }
        if operationID == id { operation = nil; operationID = nil }
    }
    func reportInstallationStarted() { status = .installing }
    func reportHandoffFailure() { status = .failed }
    func dismissBanner() { if let available { dismissedBuild = available.build; defaults.set(available.build, forKey: Self.dismissedKey) } }
    func install() async {
        guard operation == nil, !isInstalling, let available, let installation else { return }
        status = .preparing
        let id = UUID(); operationID = id
        let task = Task { @MainActor [self] in
            do { try await installation(available); status = .installing }
            catch { status = .failed }
        }
        operation = task
        await withTaskCancellationHandler { await task.value } onCancel: { task.cancel() }
        if operationID == id { operation = nil; operationID = nil }
    }
    func cancelAndJoin() async {
        let automatic = automaticTask; automatic?.cancel(); automaticTask = nil
        let task = operation; task?.cancel(); await task?.value
        await automatic?.value
    }
}

private struct AppUpdatesKey: EnvironmentKey { static let defaultValue: AppUpdates? = nil }
extension EnvironmentValues {
    var appUpdates: AppUpdates? {
        get { self[AppUpdatesKey.self] }
        set { self[AppUpdatesKey.self] = newValue }
    }
}
