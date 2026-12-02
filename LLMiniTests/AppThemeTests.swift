import AppKit
import XCTest
@testable import LLMini

@MainActor
final class AppThemeTests: XCTestCase {
    func testDefaultAndInvalidChoiceFollowSystem() throws {
        let suite = "AppThemeTests.\(UUID())"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        XCTAssertEqual(AppThemePolicy.chosen(defaults: defaults), .system)
        defaults.set("invalid", forKey: AppThemePolicy.preferenceKey)
        XCTAssertEqual(AppThemePolicy.chosen(defaults: defaults), .system)
    }

    func testChoicesSurviveNewDefaultsReaderAndSystemIsExplicit() throws {
        let suite = "AppThemeTests.\(UUID())"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        for theme in [AppTheme.dark, .light, .glowRight, .glowLeft, .system] {
            AppThemePolicy.choose(theme, defaults: defaults)
            let reopened = try XCTUnwrap(UserDefaults(suiteName: suite))
            XCTAssertEqual(AppThemePolicy.chosen(defaults: reopened), theme)
        }
        XCTAssertEqual(defaults.string(forKey: AppThemePolicy.preferenceKey), "system")
    }

    func testAppearanceChangesReachExistingWindowsAndRestoreSystemFollowing() {
        let application = NSApplication.shared
        let original = application.appearance
        defer { application.appearance = original }
        let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 200, height: 100),
                              styleMask: .titled, backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        defer { window.close() }
        for (theme, name) in [(AppTheme.dark, NSAppearance.Name.darkAqua), (.light, .aqua), (.glowRight, .darkAqua), (.glowLeft, .darkAqua)] {
            AppThemePolicy.apply(theme)
            XCTAssertEqual(window.effectiveAppearance.bestMatch(from: [.aqua, .darkAqua]), name)
        }
        AppThemePolicy.apply(.system)
        XCTAssertNil(application.appearance)
        XCTAssertNil(window.appearance)
        XCTAssertEqual(window.effectiveAppearance.name, application.effectiveAppearance.name)
    }
}
