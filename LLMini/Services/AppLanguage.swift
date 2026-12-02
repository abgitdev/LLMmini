import AppKit
import Darwin
import Foundation

/// The interface language, chosen in Settings. Model prompts and tool text stay
/// in English; the model answers in the language the user writes in.
enum AppLanguagePolicy {
    struct Language: Identifiable, Hashable, Sendable {
        let id: String
        /// The language's own name, shown untranslated so it can always be found.
        let nativeName: String
    }

    static let languages: [Language] = [
        .init(id: "en", nativeName: "English"),
        .init(id: "ru", nativeName: "Русский"),
        .init(id: "de", nativeName: "Deutsch"),
        .init(id: "es", nativeName: "Español"),
        .init(id: "fr", nativeName: "Français"),
        .init(id: "it", nativeName: "Italiano"),
        .init(id: "pt-BR", nativeName: "Português (Brasil)"),
        .init(id: "nl", nativeName: "Nederlands"),
        .init(id: "pl", nativeName: "Polski"),
        .init(id: "uk", nativeName: "Українська"),
        .init(id: "tr", nativeName: "Türkçe"),
        .init(id: "zh-Hans", nativeName: "简体中文"),
        .init(id: "zh-Hant", nativeName: "繁體中文"),
        .init(id: "ja", nativeName: "日本語"),
        .init(id: "ko", nativeName: "한국어"),
        .init(id: "hi", nativeName: "हिन्दी"),
        .init(id: "id", nativeName: "Bahasa Indonesia"),
        .init(id: "vi", nativeName: "Tiếng Việt"),
        .init(id: "th", nativeName: "ไทย"),
    ]

    private static let appleLanguagesKey = "AppleLanguages"

    /// The language chosen in LLMmini, or nil when it follows macOS.
    static func chosenIdentifier(defaults: UserDefaults = .standard, bundleIdentifier: String? = Bundle.main.bundleIdentifier) -> String? {
        guard let bundleIdentifier,
              let first = (defaults.persistentDomain(forName: bundleIdentifier)?[appleLanguagesKey] as? [String])?.first
        else { return nil }
        return first
    }

    static func choose(_ identifier: String?, defaults: UserDefaults = .standard) {
        if let identifier {
            defaults.set([identifier], forKey: appleLanguagesKey)
        } else {
            defaults.removeObject(forKey: appleLanguagesKey)
        }
    }

    /// The localization the running interface actually uses.
    static var activeIdentifier: String {
        Bundle.main.preferredLocalizations.first ?? "en"
    }

    static func nativeName(for identifier: String) -> String {
        languages.first { $0.id == identifier }?.nativeName
            ?? Locale(identifier: identifier).localizedString(forIdentifier: identifier)
            ?? identifier
    }

    /// Record intent only. A refused/deferred Quit must not create a waiter.
    ///
    /// The quit goes through the delegate's quit request path. It first closes
    /// the sheet this is asked from (Settings), because AppKit ignores
    /// `terminate` while a sheet is attached, and then calls `terminate` from
    /// the run loop, so a surrounding dispatch/Swift job cannot block the
    /// main-actor shutdown and its deadline from being serviced.
    @MainActor
    static func relaunch(using delegate: ApplicationDelegate? = ApplicationDelegate.current,
                         launch: @escaping @MainActor () -> Void = { startRelaunchHelper() }) {
        guard let delegate else { return }
        delegate.requestRelaunch(launch: launch)
        delegate.requestQuit(.app)
    }

    /// AppKit invokes this only from applicationWillTerminate. The helper
    /// waits for this exact birth identity and exits after eight seconds if the
    /// approved application cannot finish exiting.
    @MainActor
    static func startRelaunchHelper() {
        var info = proc_bsdinfo()
        let size = Int32(MemoryLayout<proc_bsdinfo>.size)
        guard proc_pidinfo(getpid(), PROC_PIDTBSDINFO, 0, &info, size) == size else { return }
        let helper = Process()
        helper.executableURL = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/LLMiniGitSandboxHelper")
        helper.arguments = ["--relaunch-after-exit", String(getpid()), String(info.pbi_start_tvsec),
            String(info.pbi_start_tvusec), Bundle.main.bundleURL.path]
        helper.standardInput = FileHandle.nullDevice
        helper.standardOutput = FileHandle.nullDevice
        helper.standardError = FileHandle.nullDevice
        helper.environment = ["PATH": "/usr/bin:/bin"]
        try? helper.run()
    }
}
