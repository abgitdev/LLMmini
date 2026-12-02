---
name: modern-swift-swiftui-2026
description: Swift/SwiftUI state, concurrency, APIs, SwiftPM, macOS bundles and tests; verify SDK symbols with api_reference.
---
# Modern Swift & SwiftUI

Check swift --version and the deployment target. Verify SDK APIs with api_reference.

- Keyboard (macOS 14+): .focusable() and focus the view; .onKeyPress returns KeyPress.Result (.handled/.ignored). Use press.characters, press.key (KeyEquivalent has character), press.modifiers.
- Observation (macOS 14+): classes in @State must be @Observable; @Bindable for bindings. Older: ObservableObject + @Published + @StateObject. Choose one.
- Fixed white/black backgrounds need contrasting text, not Color.primary. Custom-background buttons: .buttonStyle(.plain) and maxWidth: .infinity.
- Swift 6: put mutable UI state on @MainActor (tools 6.2+: swiftSettings: [.defaultIsolation(MainActor.self)]); cross isolation with await. Do not silence errors with unchecked Sendable.
- Navigation: NavigationStack/navigationDestination, NavigationSplitView. Source locations: #filePath and #line.
- SwiftPM: swift package init --type executable. `.library` and `.executable` belong in `products:`; `.target`, `.executableTarget` and `.testTarget` in `targets:`.

```swift
// swift-tools-version: 6.0
import PackageDescription
let package = Package(name: "Calc", platforms: [.macOS(.v14)],
    products: [.executable(name: "Calc", targets: ["CalcApp"])],
    targets: [.target(name: "CalcCore"),
        .executableTarget(name: "CalcApp", dependencies: ["CalcCore"]),
        .testTarget(name: "CalcCoreTests", dependencies: ["CalcCore"])])
```

- Sources/<Target>/ per target. @main SwiftUI App lives in App.swift, not main.swift. Logic in the library target, UI in the executable, tests import the library.
- SwiftPM GUI: in applicationDidFinishLaunching (via @NSApplicationDelegateAdaptor) call NSApplication.shared.setActivationPolicy(.regular) and NSApp.activate().
- Double-click app: App.app/Contents/MacOS/<Product> (copy from swift build --show-bin-path, chmod +x) and Contents/Info.plist with CFBundleExecutable, CFBundleIdentifier, CFBundleName, CFBundlePackageType=APPL, CFBundleVersion, LSMinimumSystemVersion.
- Tests: import Testing with @Test and #expect, or XCTest with XCTestCase and XCTAssert*. Building proves neither tests nor GUI behavior.

## Compiler errors seen in local runs
- "ambiguous for type lookup": a type has its module's name (struct Calc in module Calc). Rename the type or module (CalcCore, CalcModel).
- "reference to generic type requires arguments": write them, e.g. Binding<String>, Set<Int>, Result<Int, Error>.
- "initializer is inaccessible due to 'internal' protection level": types used from another module need public type, members and an explicit public init; the memberwise init stays internal.
- "cannot find X in scope": missing import of the module, file outside Sources/<Target>/, private declaration in another file, or a typo.
- "contextual closure type expects 0 arguments": Button, Task and onAppear closures take none; onChange(of:) uses { old, new in } or { }.
- "cannot assign to property: is immutable": use var; struct methods that change state need mutating; @Observable models are classes.
- "only available in macOS 14.0 or newer": add platforms: [.macOS(.v14)] to Package.swift.

## Working order
Start with a minimal app that builds, then add one file at a time and run swift build after each. Do not pipe build or test output into head or tail and do not hide the exit code with `; echo`: read the first error in full. Read a file before editing it; fix the reported lines with edit_file instead of rewriting the file. If the same error comes back twice, read the surrounding code and change approach. The built binary is at `$(swift build --show-bin-path)/<product>`; never guess .build paths.
Order: swift build, swift test until all pass, then README and .gitignore, then git commit. Do not edit sources after the last passing test run; if you must, build and test again. End with what you ran and its result.
