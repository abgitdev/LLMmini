import AppKit
import Foundation

enum AppTheme: String, CaseIterable {
    case system, light, dark, glowRight, glowLeft

    var displayName: String {
        switch self {
        case .system: String(localized: "System appearance")
        case .light: String(localized: "Light appearance")
        case .dark: String(localized: "Dark appearance")
        case .glowRight: String(localized: "Glow on the right")
        case .glowLeft: String(localized: "Glow on the left")
        }
    }

    var wallpaper: AppWallpaper {
        switch self {
        case .system, .light, .dark: .none
        case .glowRight: .glowRight
        case .glowLeft: .glowLeft
        }
    }
}

enum AppWallpaper: String, CaseIterable {
    case none, glowRight, glowLeft

    static let opacityPreferenceKey = "appWallpaperOpacity"
    static let defaultOpacity = 0.28

    var assetName: String? {
        switch self {
        case .none: nil
        case .glowRight: "WorkspaceGlowRight"
        case .glowLeft: "WorkspaceGlowLeft"
        }
    }

    static func resolvedOpacity(_ value: Double) -> Double {
        value.isFinite ? min(1, max(0, value)) : defaultOpacity
    }
}

enum AppThemePolicy {
    static let preferenceKey = "appTheme"

    static func chosen(defaults: UserDefaults = .standard) -> AppTheme {
        AppTheme(rawValue: defaults.string(forKey: preferenceKey) ?? "") ?? .system
    }

    static func choose(_ theme: AppTheme, defaults: UserDefaults = .standard) {
        // Keep system explicit too: removing a key can make AppStorage fall
        // back to the value it first observed when this view was constructed.
        defaults.set(theme.rawValue, forKey: preferenceKey)
    }

    @MainActor
    static func apply(_ theme: AppTheme, to application: NSApplication = .shared) {
        // AppKit propagates to existing and future windows, sheets and native
        // controls. Nil restores live system following; DesignSystem owns colors.
        switch theme {
        case .system: application.appearance = nil
        case .light: application.appearance = NSAppearance(named: .aqua)
        case .dark, .glowRight, .glowLeft: application.appearance = NSAppearance(named: .darkAqua)
        }
    }
}
