import AppKit
import AVFoundation
import Speech
import SwiftUI
import XCTest
@testable import LLMini

@MainActor
final class MacOSPermissionSpy: MacOSPermissionProviding {
    var values = [MacOSPermission: MacOSPermissionStatus]()
    /// False models a grant this process does not see until it is restarted.
    var requestApplies = true
    private(set) var reads: [MacOSPermission] = []
    private(set) var requests: [MacOSPermission] = []

    func status(for permission: MacOSPermission) -> MacOSPermissionStatus {
        reads.append(permission)
        return values[permission] ?? .notAllowed
    }

    func request(_ permission: MacOSPermission) async -> Bool { grant(permission) }
    func requestScreenCapture() -> Bool { grant(.screenRecording) }
    func requestAccessibility() -> Bool { grant(.accessibility) }

    private func grant(_ permission: MacOSPermission) -> Bool {
        requests.append(permission)
        guard requestApplies else { return false }
        values[permission] = .allowed
        return true
    }
}

final class MacOSPermissionsTests: XCTestCase {
    func testMapsEachNativeAuthorizationValue() {
        XCTAssertEqual(MacOSPermissionStatus(granted: true), .allowed)
        XCTAssertEqual(MacOSPermissionStatus(granted: false), .notAllowed)

        let cases: [(AVAuthorizationStatus, SFSpeechRecognizerAuthorizationStatus, MacOSPermissionStatus)] = [
            (.authorized, .authorized, .allowed),
            (.notDetermined, .notDetermined, .notAskedYet),
            (.denied, .denied, .denied),
            (.restricted, .restricted, .notAllowed),
        ]
        for (audio, speech, expected) in cases {
            XCTAssertEqual(MacOSPermissionStatus(audio), expected)
            XCTAssertEqual(MacOSPermissionStatus(speech), expected)
        }
    }

    func testEachPermissionLinksToItsOwnSystemSettingsPane() {
        XCTAssertEqual(MacOSPermission.allCases.compactMap { $0.settingsURL.query }, [
            "Privacy_ScreenCapture", "Privacy_Accessibility", "Privacy_Microphone", "Privacy_SpeechRecognition",
        ])
    }

    @MainActor
    func testExplicitRequestHonorsRequestableStatus() async {
        let client = MacOSPermissionSpy()
        client.values = [.screenRecording: .allowed, .accessibility: .notAllowed,
                         .microphone: .denied, .speechRecognition: .notAskedYet]
        let permissions = MacOSPermissions(client: client)
        permissions.refresh()
        for permission in MacOSPermission.allCases { await permissions.request(permission) }
        XCTAssertEqual(client.requests, [.accessibility, .speechRecognition])
        XCTAssertEqual(permissions.attentionCount, 1)
        client.values[.microphone] = .notAllowed // Restricted by policy.
        permissions.refresh()
        await permissions.request(.microphone)
        XCTAssertEqual(client.requests, [.accessibility, .speechRecognition])
    }

    @MainActor
    func testBuildChangeReportsOnlyPreviouslyAllowedPermissionsOnce() throws {
        let suite = "MacOSPermissions-\(UUID())"
        let defaults = try XCTUnwrap(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let client = MacOSPermissionSpy()
        client.values = [.screenRecording: .allowed, .accessibility: .allowed,
                         .microphone: .allowed, .speechRecognition: .denied]
        let original = MacOSPermissions(client: client, defaults: defaults, identity: { "build-a" })
        original.refresh()
        XCTAssertTrue(original.lostAfterUpdate.isEmpty, "No grant history on first run")

        client.values[.accessibility] = .notAllowed
        let sameBuild = MacOSPermissions(client: client, defaults: defaults, identity: { "build-a" })
        sameBuild.refresh()
        XCTAssertTrue(sameBuild.lostAfterUpdate.isEmpty, "Revocation on the same build is not an update")

        client.values[.screenRecording] = .notAllowed
        client.values[.microphone] = .notAskedYet
        let updated = MacOSPermissions(client: client, defaults: defaults, identity: { "build-b" })
        updated.refresh()
        XCTAssertEqual(updated.lostAfterUpdate, [.screenRecording, .microphone])
        updated.refresh()
        XCTAssertEqual(updated.lostAfterUpdate, [.screenRecording, .microphone])
        client.values[.microphone] = .allowed
        updated.refresh()
        XCTAssertEqual(updated.lostAfterUpdate, [.screenRecording])
        updated.dismissUpdateNotice()
        updated.refresh()
        XCTAssertTrue(updated.lostAfterUpdate.isEmpty)
        let reopened = MacOSPermissions(client: client, defaults: defaults, identity: { "build-b" })
        reopened.refresh()
        XCTAssertTrue(reopened.lostAfterUpdate.isEmpty)
        XCTAssertEqual(client.requests, [])
    }

    @MainActor
    func testSettingsAppearanceRefreshActivationAndSummaryNeverRequest() {
        let client = MacOSPermissionSpy()
        let permissions = MacOSPermissions(client: client)
        let required = SetupRequiredReadiness(supportedMac: true, modelSource: .found(3))
        var actionCalls = 0
        let unexpectedAction = { actionCalls += 1 }
        let view = NSHostingView(rootView: VStack {
            SetupReadinessView(permissions: permissions, required: required,
                optionalChecks: .init(developerToolsInstalled: false, pythonEngineInstalled: false),
                chooseFolder: unexpectedAction, installTools: unexpectedAction, installEngine: unexpectedAction,
                refresh: {})
            SetupReadinessSummary(permissions: permissions, required: required, check: unexpectedAction)
        }.frame(width: 548))
        let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 548, height: 540),
                              styleMask: .borderless, backing: .buffered, defer: true)
        window.contentView = view
        view.layoutSubtreeIfNeeded()
        XCTAssertEqual(required.attentionCount(permissionStatuses: permissions.statuses), 2)
        XCTAssertEqual(client.requests, [])

        let initialReads = client.reads.count
        client.values[.accessibility] = .allowed
        permissions.refresh()
        XCTAssertEqual(client.reads.count, initialReads + 4)
        XCTAssertEqual(required.attentionCount(permissionStatuses: permissions.statuses), 1)
        XCTAssertEqual(client.requests, [])

        client.values[.microphone] = .allowed
        NotificationCenter.default.post(name: NSApplication.didBecomeActiveNotification, object: nil)
        XCTAssertEqual(required.attentionCount(permissionStatuses: permissions.statuses), 1)
        XCTAssertEqual(client.requests, [])

        client.values[.screenRecording] = .allowed
        client.values[.speechRecognition] = .allowed
        NotificationCenter.default.post(name: .macOSPermissionRequestFinished, object: nil)
        XCTAssertEqual(required.attentionCount(permissionStatuses: permissions.statuses), 0)
        XCTAssertEqual(client.requests, [])
        XCTAssertEqual(actionCalls, 0)

        withExtendedLifetime(window) {}
    }

    func testSetupStatusesAndRequiredCountUseNativeGrantsAndModelAvailability() {
        XCTAssertEqual(SetupReadinessStatus(ready: nil, required: true), .checking)
        XCTAssertEqual(SetupReadinessStatus(ready: true, required: false), .ready)
        XCTAssertEqual(SetupReadinessStatus(ready: false, required: false), .optional)
        XCTAssertEqual(SetupReadinessStatus(ready: false, required: true), .needsAttention)
        let bothAllowed: [MacOSPermission: MacOSPermissionStatus] = [.screenRecording: .allowed, .accessibility: .allowed]
        for (models, expected) in [(SetupModelSource.noFolder, 1), (.unavailable, 1), (.found(0), 1), (.found(2), 0)] {
            let required = SetupRequiredReadiness(supportedMac: true, modelSource: models)
            XCTAssertEqual(required.attentionCount(permissionStatuses: bothAllowed), expected)
        }
        let required = SetupRequiredReadiness(supportedMac: false, modelSource: .found(2))
        XCTAssertEqual(required.attentionCount(permissionStatuses: [.screenRecording: .notAllowed, .accessibility: .allowed,
                                                                    .microphone: .denied, .speechRecognition: .notAskedYet]), 2)
        XCTAssertNil(required.attentionCount(permissionStatuses: [.screenRecording: .allowed]))
        XCTAssertNil(SetupRequiredReadiness(supportedMac: true, modelSource: .checking)
            .attentionCount(permissionStatuses: bothAllowed))
    }

    @MainActor
    func testSetupUsesCatalogReachabilityFromOrdinaryScan() async throws {
        let temporary = FileManager.default.temporaryDirectory.appendingPathComponent("setup-models-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: temporary, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: temporary) }
        let library = ModelLibrary(rootPaths: [temporary.path], persistRootPaths: false, externalEngineLayout: nil)
        await library.scan()
        XCTAssertEqual(SetupModelSource(library: library), .found(0))
        try FileManager.default.removeItem(at: temporary)
        await library.scan()
        XCTAssertEqual(SetupModelSource(library: library), .unavailable)
        library.replaceRootPaths([])
        XCTAssertEqual(SetupModelSource(library: library), .noFolder)
    }

    func testDeveloperToolsCheckRequiresBothSelectedToolBinaries() {
        let directory = URL(fileURLWithPath: "/selected/Developer", isDirectory: true)
        var executables: Set<String> = ["/selected/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/swift", "/usr/bin/git"]
        XCTAssertFalse(DeveloperTools.hasSwiftAndGit(in: directory, isExecutable: executables.contains))
        executables.insert("/selected/Developer/usr/bin/git")
        XCTAssertTrue(DeveloperTools.hasSwiftAndGit(in: directory, isExecutable: executables.contains))
        executables.remove("/selected/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/swift")
        XCTAssertFalse(DeveloperTools.hasSwiftAndGit(in: directory, isExecutable: executables.contains))
    }

    func testEnginePresenceDoesNotLaunchInterpreter() throws {
        let temporary = FileManager.default.temporaryDirectory.appendingPathComponent("setup-engine-\(UUID())", isDirectory: true)
        let engine = ExternalMLXEngine.Layout(root: temporary.appendingPathComponent("mlx"))
        defer { try? FileManager.default.removeItem(at: temporary) }
        XCTAssertFalse(SetupOptionalReadiness.hasInstalledEngine(beside: engine))
        let version = UUID().uuidString
        let versionRoot = ExternalEngineVersions.catalog(for: engine).appendingPathComponent(version)
        let versionLayout = ExternalMLXEngine.Layout(root: versionRoot)
        try FileManager.default.createDirectory(at: versionRoot.appendingPathComponent("bin"), withIntermediateDirectories: true)
        let marker = temporary.appendingPathComponent("ran")
        try Data("#!/bin/sh\ntouch '\(marker.path)'\n".utf8).write(to: versionLayout.interpreter)
        try FileManager.default.setAttributes([.posixPermissions: 0o700], ofItemAtPath: versionLayout.interpreter.path)
        XCTAssertFalse(SetupOptionalReadiness.hasInstalledEngine(beside: engine))
        try ExternalEngineVersions.select(version, beside: engine, expected: ExternalEngineVersions.selection(for: engine))
        XCTAssertTrue(SetupOptionalReadiness.hasInstalledEngine(beside: engine))
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
    }

    @MainActor
    func testRendersEnglishAndRussianSettingsSpecimensWithoutRequestingAccess() throws {
        let client = MacOSPermissionSpy()
        client.values = [.screenRecording: .notAllowed, .accessibility: .allowed,
                         .microphone: .notAskedYet, .speechRecognition: .denied]
        let permissions = MacOSPermissions(client: client)
        let required = SetupRequiredReadiness(supportedMac: true, modelSource: .noFolder)
        permissions.refresh()
        for language in ["en", "ru"] {
            try render(SetupReadinessView(permissions: permissions, required: required,
                optionalChecks: .init(developerToolsInstalled: true, pythonEngineInstalled: false),
                chooseFolder: {}, installTools: {}, installEngine: {}, refresh: {},
                expandedItems: [.permission(.screenRecording)]),
                as: "setup-\(language)", language: language)
            try render(SetupReadinessSummary(permissions: permissions, required: required, check: {}),
                as: "general-\(language)", language: language)
        }
        XCTAssertEqual(client.requests, [])
    }

    @MainActor
    private func render(_ specimen: some View, as name: String, language: String) throws {
        let root = specimen.frame(width: 548)
            .background(LLMiniUI.canvas)
            .environment(\.locale, Locale(identifier: language))
            .preferredColorScheme(.dark)
        let host = NSHostingView(rootView: root)
        host.appearance = NSAppearance(named: .darkAqua)
        host.setFrameSize(host.fittingSize)
        host.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
        let attachment = XCTAttachment(data: png, uniformTypeIdentifier: "public.png")
        attachment.name = name
        attachment.lifetime = .keepAlways
        add(attachment)
    }
}

// A grant that needs a restart, and the row that offers one.
extension MacOSPermissionsTests {
    @MainActor
    func testRestartIsOfferedOnlyOnceAGrantThatNeedsARestartWasStarted() async {
        XCTAssertEqual(MacOSPermission.allCases.filter(\.grantNeedsRestart), [.screenRecording])
        let client = MacOSPermissionSpy()
        client.requestApplies = false
        client.values = [.screenRecording: .notAllowed, .accessibility: .notAllowed,
                         .microphone: .notAskedYet, .speechRecognition: .denied]
        let permissions = MacOSPermissions(client: client)
        permissions.refresh()
        XCTAssertEqual(MacOSPermission.allCases.filter { permissions.offersRestart(for: $0) }, [])

        for permission in MacOSPermission.allCases { await permissions.request(permission) }
        XCTAssertEqual(client.requests, [.screenRecording, .accessibility, .microphone])
        XCTAssertEqual(MacOSPermission.allCases.filter { permissions.offersRestart(for: $0) }, [.screenRecording])

        // "Open System Settings…" starts the same grant.
        let viaSystemSettings = MacOSPermissions(client: client)
        viaSystemSettings.refresh()
        for permission in MacOSPermission.allCases { viaSystemSettings.noteGrantStarted(permission) }
        XCTAssertEqual(MacOSPermission.allCases.filter { viaSystemSettings.offersRestart(for: $0) }, [.screenRecording])

        // Nothing is left to apply once this process reads the permission as allowed.
        client.values[.screenRecording] = .allowed
        permissions.refresh()
        XCTAssertFalse(permissions.offersRestart(for: .screenRecording))
    }

    @MainActor
    func testSetupRowOffersRestartAfterAllowAndPressingItRestartsOnce() async throws {
        // By title: on this page every control reports the page's own
        // accessibility identifier, which overrides the ones set inside it.
        let allowTitle = String(localized: "Allow…")
        let restartTitle = String(localized: "Restart LLMmini")
        let detailsTitle = String(localized: "Details")
        let systemSettingsTitle = String(localized: "Open System Settings…")
        let reason = String(localized: "macOS applies Screen & System Audio Recording changes after you restart LLMmini.")
        NSApp.accessibilitySetValue(true, forAttribute: .init(rawValue: "AXManualAccessibility"))
        NSApp.accessibilitySetValue(true, forAttribute: .init(rawValue: "AXEnhancedUserInterface"))
        defer {
            NSApp.accessibilitySetValue(false, forAttribute: .init(rawValue: "AXManualAccessibility"))
            NSApp.accessibilitySetValue(false, forAttribute: .init(rawValue: "AXEnhancedUserInterface"))
        }
        // Collapsed, as the page opens; and with Details open, where build 293
        // already keeps a restart button for Screen Recording.
        for expanded in [false, true] {
            let client = MacOSPermissionSpy()
            client.requestApplies = false
            client.values = [.screenRecording: .notAllowed, .accessibility: .allowed,
                             .microphone: .allowed, .speechRecognition: .allowed]
            let permissions = MacOSPermissions(client: client)
            permissions.refresh()
            var restarts = 0
            let host = NSHostingView(rootView: SetupReadinessView(permissions: permissions,
                required: .init(supportedMac: true, modelSource: .found(1)),
                optionalChecks: .init(developerToolsInstalled: true, pythonEngineInstalled: true),
                chooseFolder: {}, installTools: {}, installEngine: {}, refresh: {},
                restart: { restarts += 1 },
                expandedItems: expanded ? [.permission(.screenRecording)] : []).frame(width: 548))
            let window = NSWindow(contentRect: .init(x: 0, y: 0, width: 548, height: 700),
                styleMask: [.titled], backing: .buffered, defer: false)
            window.isReleasedWhenClosed = false
            window.contentView = host
            window.setFrameOrigin(.init(x: (NSScreen.screens.map { $0.frame.maxX }.max() ?? 2000) + 100, y: 100))
            window.orderFrontRegardless()
            defer { window.orderOut(nil); window.contentView = nil; window.close() }
            func buttons(_ title: String) -> [QuitTestAXNode] {
                host.layoutSubtreeIfNeeded()
                return quitTestAXNodes(in: host).filter { $0.label == title }
            }
            func showsReason() -> Bool {
                host.layoutSubtreeIfNeeded()
                return quitTestAXNodes(in: host).contains { $0.label == reason || $0.value == reason }
            }
            func wait(for condition: () -> Bool) async throws {
                for _ in 0..<200 where !condition() { try await Task.sleep(for: .milliseconds(20)) }
            }
            try await wait { buttons(allowTitle).count == 1 }

            XCTAssertEqual(buttons(allowTitle).count, 1)
            XCTAssertEqual(buttons(restartTitle).count, expanded ? 1 : 0,
                           "Before the grant is started a restart is offered only inside Details")
            XCTAssertEqual(showsReason(), expanded, "and so is the line that says why")
            XCTAssertTrue(try XCTUnwrap(buttons(allowTitle).first, "Allow…").press())
            try await wait { permissions.offersRestart(for: .screenRecording) && buttons(restartTitle).count == 1 }

            XCTAssertEqual(client.requests, [.screenRecording])
            XCTAssertTrue(permissions.offersRestart(for: .screenRecording))
            XCTAssertEqual(buttons(restartTitle).count, 1,
                           "The row offers the restart, and Details does not repeat it")
            XCTAssertEqual(buttons(allowTitle).count, 1, "Allow… stays available")
            XCTAssertTrue(showsReason(), "The row says why a restart is needed, in the name the row has")
            if expanded {
                // The one button left is the row's own, not the one Details had:
                // it stays when Details is closed. "Open System Settings…" is
                // only counted, never pressed; it lives inside Details.
                XCTAssertEqual(buttons(systemSettingsTitle).count, 1, "Details is open")
                for details in buttons(detailsTitle) { XCTAssertTrue(details.press()) }
                try await wait { buttons(systemSettingsTitle).isEmpty }
                XCTAssertEqual(buttons(systemSettingsTitle).count, 0, "Details is closed")
                XCTAssertEqual(buttons(restartTitle).count, 1, "The restart stays in the row")
            }
            XCTAssertEqual(restarts, 0)
            XCTAssertTrue(try XCTUnwrap(buttons(restartTitle).first, "Restart LLMmini").press())
            XCTAssertEqual(restarts, 1, "The button calls the relaunch path once")
            XCTAssertEqual(client.requests, [.screenRecording])
        }
    }

    /// The line that says why names the permission exactly as the row's title
    /// does, in every language: "Screen & System Audio Recording", which is
    /// the name macOS shows, not "Screen Recording".
    func testRestartReasonNamesThePermissionAsItsRowDoesInEveryLanguage() throws {
        let title = "Screen & System Audio Recording"
        let reason = "macOS applies Screen & System Audio Recording changes after you restart LLMmini."
        XCTAssertTrue(reason.contains(title))
        for language in ["ru", "de", "es", "fr", "it", "pt-BR", "nl", "pl", "uk", "tr",
                         "zh-Hans", "zh-Hant", "ja", "ko", "hi", "id", "vi", "th"] {
            let bundle = try XCTUnwrap(Bundle.main.url(forResource: language, withExtension: "lproj").flatMap(Bundle.init(url:)))
            let name = bundle.localizedString(forKey: title, value: "MISSING_N29_TRANSLATION", table: nil)
            let line = bundle.localizedString(forKey: reason, value: "MISSING_N29_TRANSLATION", table: nil)
            XCTAssertNotEqual(name, "MISSING_N29_TRANSLATION", language)
            XCTAssertNotEqual(line, "MISSING_N29_TRANSLATION", language)
            XCTAssertNotEqual(line, reason, language)
            XCTAssertTrue(line.contains(name), "\(language): \(line) does not name \(name)")
        }
    }

    /// The renders are evidence, so nothing is written unless the row is what
    /// it should be: a failing run once left "after" pictures of a row that
    /// offered no restart.
    @MainActor
    func testRendersSetupRowBeforeAndAfterAllowInEnglishAndRussian() async throws {
        let output = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent(".local/verification/n29", isDirectory: true)
        var renders: [(name: String, png: Data, height: Int)] = []
        for language in ["en", "ru"] {
            for started in [false, true] {
                let client = MacOSPermissionSpy()
                client.requestApplies = false
                client.values = [.screenRecording: .notAllowed, .accessibility: .allowed,
                                 .microphone: .notAskedYet, .speechRecognition: .denied]
                let permissions = MacOSPermissions(client: client)
                permissions.refresh()
                if started { await permissions.request(.screenRecording) }
                guard permissions.offersRestart(for: .screenRecording) == started else {
                    return XCTFail("The row would \(started ? "not offer" : "offer") the restart; no evidence is written")
                }
                let specimen = SetupReadinessView(permissions: permissions,
                    required: .init(supportedMac: true, modelSource: .found(3)),
                    optionalChecks: .init(developerToolsInstalled: true, pythonEngineInstalled: false),
                    chooseFolder: {}, installTools: {}, installEngine: {}, refresh: {}, restart: {})
                    .frame(width: 548)
                    .background(LLMiniUI.canvas)
                    .environment(\.locale, Locale(identifier: language))
                    .preferredColorScheme(.dark)
                let host = NSHostingView(rootView: specimen)
                host.appearance = NSAppearance(named: .darkAqua)
                host.setFrameSize(host.fittingSize)
                host.layoutSubtreeIfNeeded()
                let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
                host.cacheDisplay(in: host.bounds, to: bitmap)
                let png = try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
                renders.append(("setup-row-\(started ? "after" : "before")-allow-\(language)", png, bitmap.pixelsHigh))
            }
        }
        // The row with the reason and the button is taller than the row without.
        XCTAssertEqual(renders.count, 4)
        for pair in stride(from: 0, to: renders.count - 1, by: 2) {
            XCTAssertGreaterThan(renders[pair + 1].height, renders[pair].height,
                                 renders[pair + 1].name + " shows no more than " + renders[pair].name)
        }
        guard (testRun?.failureCount ?? 0) == 0 else { return }

        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        for render in renders {
            try render.png.write(to: output.appendingPathComponent(render.name + ".png"), options: .atomic)
            let attachment = XCTAttachment(data: render.png, uniformTypeIdentifier: "public.png")
            attachment.name = render.name
            attachment.lifetime = .keepAlways
            add(attachment)
        }
    }
}
