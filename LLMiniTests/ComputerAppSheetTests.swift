import AppKit
import SwiftUI
import XCTest
@testable import LLMini

/// The chat's "Choose an app" sheet: what it lists, its "Other app…" row and
/// how it looks. macOS is asked nothing: permissions are granted, the app
/// lists are given, no Open panel opens and nothing is started.
@MainActor
final class ComputerAppSheetTests: XCTestCase {
    private final class Permissions: ComputerPermissionProviding {
        func currentState() -> ComputerPermissionState { .init(screenCapture: true, accessibility: true) }
        func requestScreenCapture() -> Bool { true }
        func requestAccessibility() -> Bool { true }
    }

    private static let notes = ComputerAppChoice(bundleIdentifier: "com.apple.Notes", applicationName: "Notes")
    /// Installed and not running.
    private static let chrome = ComputerAppChoice(bundleIdentifier: "com.google.Chrome", applicationName: "Google Chrome")
    private static let textEdit = ComputerAppChoice(bundleIdentifier: "com.apple.TextEdit", applicationName: "TextEdit")

    private static func coordinator() -> ComputerAppCoordinator {
        let installed = [chrome, textEdit]
        return ComputerAppCoordinator(
            permissions: Permissions(), appCatalog: { [notes] },
            modeAwareBackendFactory: { _, _ in throw ComputerAppAccessError.unavailable },
            scheduledApplicationURL: { bundle in
                ([notes] + installed).first { $0.bundleIdentifier == bundle }
                    .map { URL(fileURLWithPath: "/Applications/\($0.applicationName).app") }
            },
            scheduledLauncher: { _ in nil },
            installedApplication: { bundle in installed.first { $0.bundleIdentifier == bundle } },
            chatLauncher: { _ in nil })
    }

    /// What the injected "Other app…" chooser returns next.
    @MainActor
    private final class Chooser {
        var next: URL?
        private(set) var asked = 0
        func choose() -> URL? { asked += 1; return next }
    }

    @MainActor
    private final class Sheet {
        let store: ChatStore
        let thread: ChatThread
        let runtime: RuntimeCoordinator
        let library = ModelLibrary(rootPaths: [], persistRootPaths: false)
        let chooser = Chooser()

        init() throws {
            let root = TestFixtureDirectory.root.appendingPathComponent("ComputerAppSheet-\(UUID().uuidString)",
                                                                       isDirectory: true)
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
            store = try ChatStore(localStoreURL: root.appendingPathComponent("Chats.store"))
            thread = try store.createThread(mode: .local)
            runtime = RuntimeCoordinator(engine: LLMEngine(), runSupervisor: RunSupervisor(),
                                         computerApps: ComputerAppSheetTests.coordinator())
        }

        func view(dark: Bool = false) -> some View {
            let chooser = chooser
            return ComputerAppAccessPanel(thread: thread, chooseApplication: { chooser.choose() })
                .background(LLMiniUI.surfaceBase)
                .environment(runtime).environment(store).environment(library)
                .environment(\.locale, Locale(identifier: "en"))
                .environment(\.colorScheme, dark ? .dark : .light)
        }

        var grant: ComputerAppAccess? { runtime.computerApps.access(for: thread.runtimeDescriptor) }
    }

    /// The sheet mounted in a window that is never shown.
    @MainActor
    private final class Window {
        let window: N30OffscreenWindow
        let host: NSHostingView<AnyView>
        init<V: View>(_ root: V, width: CGFloat = 430, height: CGFloat = 640) {
            host = NSHostingView(rootView: AnyView(root))
            window = N30OffscreenWindow.make(width: width, height: height, dark: false)
            window.contentView = host
            host.frame = CGRect(x: 0, y: 0, width: width, height: height)
            window.orderFront(nil)
        }
        func settle() async throws {
            host.layoutSubtreeIfNeeded(); window.displayIfNeeded()
            try await Task.sleep(for: .milliseconds(400))
            host.layoutSubtreeIfNeeded(); window.displayIfNeeded()
        }
        func close() { window.orderOut(nil); window.contentView = nil; window.close() }

        private static func call(_ object: NSObject, _ name: String) -> Any? {
            let selector = NSSelectorFromString(name)
            guard object.responds(to: selector) else { return nil }
            return object.perform(selector)?.takeUnretainedValue()
        }

        /// SwiftUI's accessibility element with this identifier, as VoiceOver finds it.
        private func element(_ identifier: String) -> NSObject? {
            var pending: [Any] = [host], seen = Set<ObjectIdentifier>()
            while !pending.isEmpty, seen.count < 20_000 {
                guard let object = pending.removeLast() as? NSObject,
                      seen.insert(ObjectIdentifier(object)).inserted else { continue }
                let modern = object as? NSAccessibilityProtocol
                if (modern?.accessibilityIdentifier() ?? Self.call(object, "accessibilityIdentifier") as? String) == identifier {
                    return object
                }
                pending += modern?.accessibilityChildren() ?? Self.call(object, "accessibilityChildren") as? [Any] ?? []
                if let view = object as? NSView { pending += view.subviews }
            }
            return nil
        }
        func has(_ identifier: String) -> Bool { element(identifier) != nil }
        func label(_ identifier: String) -> String? {
            guard let object = element(identifier) else { return nil }
            let modern = object as? NSAccessibilityProtocol
            let label = modern?.accessibilityLabel() ?? Self.call(object, "accessibilityLabel") as? String
            if let label, !label.isEmpty { return label }
            return (modern?.accessibilityValue() ?? Self.call(object, "accessibilityValue")) as? String
        }
        func press(_ identifier: String, file: StaticString = #filePath, line: UInt = #line) throws {
            let object = try XCTUnwrap(element(identifier), identifier, file: file, line: line)
            // SwiftUI may answer false after running the action.
            if let modern = object as? NSAccessibilityProtocol { _ = modern.accessibilityPerformPress(); return }
            let selector = NSSelectorFromString("accessibilityPerformPress")
            guard object.responds(to: selector), let implementation = object.method(for: selector) else {
                return XCTFail("\(identifier) cannot be pressed", file: file, line: line)
            }
            typealias Press = @convention(c) (AnyObject, Selector) -> Bool
            _ = unsafeBitCast(implementation, to: Press.self)(object, selector)
        }
    }

    /// The sheet lists what the schedule dialog lists: the running apps and
    /// the installed browsers, running or not, then "Other app…".
    func testTheSheetListsAClosedInstalledBrowserAndOtherApp() async throws {
        let sheet = try Sheet()
        XCTAssertEqual(sheet.runtime.computerApps.schedulableApps().map(\.applicationName), ["Google Chrome", "Notes"])
        let window = Window(sheet.view())
        defer { window.close() }
        try await N30Accessibility.withTree {
            try await window.settle()
            XCTAssertTrue(window.has("computer.allow.com.apple.Notes"))
            XCTAssertTrue(window.has("computer.allow.com.google.Chrome"), "An installed browser that is not running")
            XCTAssertTrue(window.has("computer.otherApp"))
            XCTAssertEqual(sheet.chooser.asked, 0, "No panel opens by itself")

            // A closed browser is allowed by a click on its row.
            try window.press("computer.allow.com.google.Chrome")
            try await window.settle()
            XCTAssertEqual(sheet.grant?.bundleIdentifier, Self.chrome.bundleIdentifier)
        }
    }

    /// "Other app…": the chosen app is allowed exactly like a click on its
    /// row; an app Computer cannot use is said so in the sheet's error line.
    func testAnAppChosenWithOtherAppIsAllowedInTheChat() async throws {
        let sheet = try Sheet()
        let window = Window(sheet.view())
        defer { window.close() }
        try await N30Accessibility.withTree {
            try await window.settle()
            // Cancelled: nothing changes.
            try window.press("computer.otherApp")
            try await window.settle()
            XCTAssertEqual(sheet.chooser.asked, 1)
            XCTAssertNil(sheet.grant)
            XCTAssertFalse(window.has("computer.appAccessError"))

            // A folder is not an app Computer can use.
            sheet.chooser.next = URL(fileURLWithPath: "/System/Applications", isDirectory: true)
            try window.press("computer.otherApp")
            try await window.settle()
            XCTAssertNil(sheet.grant)
            XCTAssertEqual(window.label("computer.appAccessError"), "Computer cannot use this app.")

            sheet.chooser.next = URL(fileURLWithPath: "/System/Applications/TextEdit.app")
            try window.press("computer.otherApp")
            try await window.settle()
            XCTAssertEqual(sheet.chooser.asked, 3)
            XCTAssertEqual(sheet.grant?.bundleIdentifier, Self.textEdit.bundleIdentifier)
            XCTAssertEqual(sheet.grant?.applicationName, Self.textEdit.applicationName)
            XCTAssertFalse(sheet.thread.agentMode)
            XCTAssertFalse(sheet.thread.projectContextEnabled)
        }
    }

    private static var output: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/computer-sheet", isDirectory: true)
    }

    /// Draws the sheet with a closed browser in its list at two pixels per
    /// point under the clone's `.local/verification/computer-sheet`.
    func testTheSheetRendersWithAClosedBrowserInTheList() async throws {
        for dark in [false, true] {
            let sheet = try Sheet()
            let width: CGFloat = 430, height: CGFloat = 520
            let view = ZStack(alignment: .top) {
                Color(nsColor: dark ? NSColor(srgbRed: 0x0f / 255, green: 0x0f / 255, blue: 0x0e / 255, alpha: 1)
                                    : NSColor(srgbRed: 0xd8 / 255, green: 0xd6 / 255, blue: 0xcf / 255, alpha: 1))
                sheet.view(dark: dark)
                    .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                    .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous).strokeBorder(LLMiniUI.line))
                    .padding(.top, 20)
            }
            .frame(width: width, height: height)
            .environment(\.colorScheme, dark ? .dark : .light)
            let host = NSHostingView(rootView: AnyView(view))
            let window = N30OffscreenWindow.make(width: width, height: height, dark: dark)
            window.contentView = host
            host.frame = CGRect(x: 0, y: 0, width: width, height: height)
            defer { window.contentView = nil; window.close() }
            host.layoutSubtreeIfNeeded()
            window.displayIfNeeded()
            try await Task.sleep(for: .milliseconds(350))
            host.layoutSubtreeIfNeeded()
            window.displayIfNeeded()
            let bitmap = try XCTUnwrap(NSBitmapImageRep(
                bitmapDataPlanes: nil, pixelsWide: Int(width * 2), pixelsHigh: Int(height * 2), bitsPerSample: 8,
                samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB,
                bytesPerRow: 0, bitsPerPixel: 0))
            bitmap.size = CGSize(width: width, height: height)
            host.cacheDisplay(in: host.bounds, to: bitmap)
            let data = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            XCTAssertGreaterThan(data.count, 20_000, "The sheet rendered nothing")
            try FileManager.default.createDirectory(at: Self.output, withIntermediateDirectories: true)
            try data.write(to: Self.output.appendingPathComponent("computer-sheet-closed-browser-" + (dark ? "dark" : "light") + ".png"))
            XCTAssertTrue(sheet.runtime.computerApps.schedulableApps().contains(Self.chrome))
        }
    }
}
