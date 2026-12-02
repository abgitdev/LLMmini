import SwiftUI

struct AppThemeSettingsView: View {
    private let defaults: UserDefaults
    @AppStorage private var chosenThemeRaw: String
    @AppStorage private var wallpaperOpacity: Double
    @AppStorage private var eyeAnimationRaw: String

    init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
        _chosenThemeRaw = AppStorage(wrappedValue: AppTheme.system.rawValue,
                                    AppThemePolicy.preferenceKey, store: defaults)
        _wallpaperOpacity = AppStorage(wrappedValue: AppWallpaper.defaultOpacity,
                                      AppWallpaper.opacityPreferenceKey, store: defaults)
        _eyeAnimationRaw = AppStorage(wrappedValue: EyeAnimation.lively.rawValue,
                                     EyeAnimation.preferenceKey, store: defaults)
    }

    var body: some View {
        LLMiniSheetSection(title: String(localized: "Appearance")) {
            LLMiniSheetRow(title: String(localized: "App theme")) {
                Picker("App theme", selection: Binding(
                    get: { AppTheme(rawValue: chosenThemeRaw) ?? .system },
                    set: { theme in
                        AppThemePolicy.choose(theme, defaults: defaults)
                        AppThemePolicy.apply(theme)
                    }
                )) {
                    ForEach(AppTheme.allCases, id: \.self) { theme in
                        Text(verbatim: theme.displayName).tag(theme)
                    }
                }
                .labelsHidden()
                .fixedSize()
                .accessibilityIdentifier("settings.theme")
            }
            // How the eye in the conversation moves: Lively, Calm (colour and an
            // occasional blink) or Off (a still mark).
            LLMiniSheetRow(title: String(localized: "Eye animation"),
                           subtitle: String(localized: "Reduce Motion in macOS keeps the eye calm.")) {
                Picker("Eye animation", selection: Binding(
                    get: { EyeAnimation.stored(eyeAnimationRaw) },
                    set: { eyeAnimationRaw = $0.rawValue }
                )) {
                    ForEach(EyeAnimation.allCases) { animation in
                        Text(verbatim: animation.title).tag(animation)
                    }
                }
                .labelsHidden()
                .fixedSize()
                .accessibilityIdentifier("settings.eyeAnimation")
            }
            if (AppTheme(rawValue: chosenThemeRaw) ?? .system).wallpaper != .none {
                LLMiniSheetRow(title: String(localized: "Wallpaper visibility")) {
                    HStack(spacing: 10) {
                        Slider(value: Binding(
                            get: { AppWallpaper.resolvedOpacity(wallpaperOpacity) },
                            set: { wallpaperOpacity = $0 }
                        ), in: 0...1, step: 0.01)
                        .frame(width: 160)
                        .accessibilityLabel("Wallpaper visibility")
                        .accessibilityIdentifier("settings.wallpaperOpacity")
                        Text(verbatim: "\(Int((AppWallpaper.resolvedOpacity(wallpaperOpacity) * 100).rounded()))%")
                            .monospacedDigit()
                            .frame(width: 42, alignment: .trailing)
                    }
                }
            }
        }
    }
}
