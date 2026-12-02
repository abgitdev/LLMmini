import AppKit
import Foundation
import MLXLMCommon
import ScreenCaptureKit
import SwiftUI
import XCTest
@testable import LLMini

/// Work on a program with a window is finished only after launch_app has
/// started it and seen its window.
final class AppLaunchObservationTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    private var workspace: URL!

    override func setUpWithError() throws {
        workspace = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-AppLaunch-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: workspace, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: workspace)
    }

    private func write(_ relativePath: String, _ contents: String, executable: Bool = false) throws {
        let url = workspace.appendingPathComponent(relativePath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try contents.write(to: url, atomically: true, encoding: .utf8)
        if executable {
            try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
        }
    }

    private var policy: WorkspacePathPolicy { WorkspacePathPolicy(rootURL: workspace) }

    // MARK: Detection

    func testSwiftUIAndAppKitProgramsAreDetected() throws {
        try write("Minesweeper/Package.swift", "// swift-tools-version: 5.9\nimport PackageDescription")
        try write("Minesweeper/Sources/Board.swift", "struct Board {}")
        XCTAssertFalse(GUIApplicationProjectDetector.detect(policy: policy))
        try write("Minesweeper/Sources/MinesweeperApp.swift", "import SwiftUI\n@main\nstruct MinesweeperApp: App {\n    var body: some Scene { WindowGroup { Text(\"Mines\") } }\n}")
        XCTAssertTrue(GUIApplicationProjectDetector.detect(policy: policy))
    }

    func testPlistAndXcodeApplicationTargetsAreDetected() throws {
        try write("Tool/main.swift", "print(\"hello\")")
        XCTAssertFalse(GUIApplicationProjectDetector.detect(policy: policy))
        try write("Editor/Info.plist", "<plist><dict><key>NSPrincipalClass</key><string>NSApplication</string></dict></plist>")
        XCTAssertTrue(GUIApplicationProjectDetector.detect(policy: policy))
    }

    func testLibrariesAndCommandLineToolsAreNotDetected() throws {
        try write("Kit/Package.swift", "// swift-tools-version: 5.9")
        try write("Kit/Sources/Kit/Parser.swift", "public struct Parser { public init() {} }")
        try write("Cli/Sources/main.swift", "import Foundation\nprint(CommandLine.arguments)")
        try write("iOSApp/App.xcodeproj/project.pbxproj", "productType = \"com.apple.product-type.application\"; SDKROOT = iphoneos;")
        XCTAssertFalse(GUIApplicationProjectDetector.detect(policy: policy))
    }

    func testGUIWordsInCommentsAndLiteralsDoNotMakeCLIRequireAWindow() throws {
        try write("Package.swift", "// swift-tools-version: 5.9")
        try write("Sources/main.swift", #"""
        import Foundation
        // WindowGroup is not used by this command line program.
        /* outer NSWindow( /* nested @main struct Example: App */ ) */
        print("NSApplication.shared WindowGroup { } @main : App")
        let quoted = #"NSApp.run() NSHostingView()"#
        let multiline = """
        WindowGroup { Text("example") }
        """
        print(42)
        """#)
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .notDetected)
    }

    func testSpacedAppKitCallsAndQualifiedSwiftUIEntryPointAreDetected() throws {
        try write("Sources/main.swift", "import AppKit\nlet app = NSApplication /* comment */ . shared\napp.run()")
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .detected)
        try write("Sources/main.swift", "import SwiftUI\n@main struct Demo: SwiftUI.App { var body: some Scene { WindowGroup { Text(\"ok\") } } }")
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .detected)
    }

    func testEscapedRawStringClosersDoNotExposeLiteralGUIWords() throws {
        try write("Sources/main.swift", "import SwiftUI\nlet text = #\"escaped \\#\"# WindowGroup { Text(\"example\") }\"#\nprint(text)")
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .notDetected)
    }

    func testNestedQuotedGUIWordsInStringInterpolationRemainLiteralCLIOutput() throws {
        try write("Sources/main.swift", #"""
        import SwiftUI
        let regular = "nested: \(String("WindowGroup { Text(\"sample\") }"))"
        let raw = #"nested: \#(String("NSWindow() WindowGroup { }"))"#
        let multiline = """
        nested: \(String("WindowGroup { Text(\"sample\") }"))
        """
        print(regular, raw, multiline)
        """#)
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .notDetected)
    }

    func testUnclosedStringOrInterpolationKeepsGUIClassificationIncomplete() throws {
        for text in ["import SwiftUI\nlet text = \"unterminated WindowGroup { }",
                     #"import SwiftUI; let text = "\(String("literal")"#] {
            try write("Sources/main.swift", text)
            XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .incomplete)
        }
    }

    func testPlistKeysAndPBXMarkersInCommentsDoNotMakeGUIProjects() throws {
        try write("Info.plist", "<plist><dict><!-- <key>NSPrincipalClass</key><string>NSApplication</string> --><key>CFBundleName</key><string>Tool</string></dict></plist>")
        try write("Tool.xcodeproj/project.pbxproj", "// com.apple.product-type.application macosx\nnotes = \"com.apple.product-type.application\"; productType = \"com.apple.product-type.tool\"; SDKROOT = macosx;")
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .notDetected)
        try write("Tool.xcodeproj/project.pbxproj", "productType = \"com.apple.product-type.application\"; SDKROOT = macosx;")
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .detected)
    }

    func testBinaryPlistWithRealApplicationKeyIsDetected() throws {
        let plist = try PropertyListSerialization.data(fromPropertyList: ["NSPrincipalClass": "NSApplication"], format: .binary, options: 0)
        try plist.write(to: workspace.appendingPathComponent("Info.plist"))
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .detected)
    }

    func testExplicitIOSTargetDoesNotBecomeMacGUIFromItsSwiftUIApp() throws {
        try write("iOSApp/App.xcodeproj/project.pbxproj", "productType = \"com.apple.product-type.application\"; SDKROOT = iphoneos;")
        try write("iOSApp/App.swift", "import SwiftUI\n@main struct Demo: App { var body: some Scene { WindowGroup { Text(\"iOS\") } } }")
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .notDetected)
    }

    func testPBXPlatformIsAssociatedWithTheApplicationTargetRatherThanOtherTargets() throws {
        let objects: [String: Any] = [
            "ROOT": ["isa": "PBXProject", "buildConfigurationList": "PROJECT_CONFIGS"],
            "PROJECT_CONFIGS": ["buildConfigurations": ["PROJECT_DEBUG"]],
            "PROJECT_DEBUG": ["buildSettings": ["SDKROOT": "macosx"]],
            "IOS_APP": ["isa": "PBXNativeTarget", "productType": "com.apple.product-type.application", "buildConfigurationList": "IOS_CONFIGS"],
            "IOS_CONFIGS": ["buildConfigurations": ["IOS_DEBUG"]],
            "IOS_DEBUG": ["buildSettings": ["SDKROOT": "iphoneos"]],
            "MAC_TOOL": ["isa": "PBXNativeTarget", "productType": "com.apple.product-type.tool", "buildConfigurationList": "MAC_CONFIGS"],
            "MAC_CONFIGS": ["buildConfigurations": ["MAC_DEBUG"]],
            "MAC_DEBUG": ["buildSettings": ["SDKROOT": "macosx"]],
        ]
        let root: [String: Any] = ["rootObject": "ROOT", "objects": objects]
        try FileManager.default.createDirectory(at: workspace.appendingPathComponent("Mixed.xcodeproj"), withIntermediateDirectories: true)
        let project = workspace.appendingPathComponent("Mixed.xcodeproj/project.pbxproj")
        try PropertyListSerialization.data(fromPropertyList: root, format: .xml, options: 0).write(to: project)
        try write("IOSApp.swift", "import SwiftUI\n@main struct Demo: App { var body: some Scene { WindowGroup { Text(\"iOS\") } } }")
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .incomplete,
                       "A Mac tool cannot override the application's explicit iOS target, and unresolved source membership cannot establish the tool has no windows.")
        var macObjects = objects
        macObjects["IOS_DEBUG"] = ["buildSettings": ["SDKROOT": "macosx"]]
        try PropertyListSerialization.data(fromPropertyList: ["rootObject": "ROOT", "objects": macObjects], format: .xml, options: 0).write(to: project)
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .detected)
    }

    func testMixedIOSTargetAndMacToolCannotHideAnAppKitWindowOrForceAnIOSWindow() throws {
        let objects: [String: Any] = [
            "IOS_APP": ["isa": "PBXNativeTarget", "productType": "com.apple.product-type.application", "buildConfigurationList": "IOS_CONFIGS"],
            "IOS_CONFIGS": ["buildConfigurations": ["IOS_DEBUG"]],
            "IOS_DEBUG": ["buildSettings": ["SDKROOT": "iphoneos"]],
            "MAC_TOOL": ["isa": "PBXNativeTarget", "productType": "com.apple.product-type.tool", "buildConfigurationList": "MAC_CONFIGS"],
            "MAC_CONFIGS": ["buildConfigurations": ["MAC_DEBUG"]],
            "MAC_DEBUG": ["buildSettings": ["SDKROOT": "macosx"]],
        ]
        try FileManager.default.createDirectory(at: workspace.appendingPathComponent("Mixed.xcodeproj"), withIntermediateDirectories: true)
        try PropertyListSerialization.data(fromPropertyList: ["objects": objects], format: .xml, options: 0)
            .write(to: workspace.appendingPathComponent("Mixed.xcodeproj/project.pbxproj"))
        try write("IOS/App.swift", "import SwiftUI\n@main struct Demo: App { var body: some Scene { WindowGroup { Text(\"iOS\") } } }")
        try write("Mac/main.swift", "import AppKit\nlet window = NSWindow(contentRect: .zero, styleMask: [], backing: .buffered, defer: false)")
        let assessment = GUIApplicationProjectDetector.assessment(policy: policy)
        XCTAssertEqual(assessment, .incomplete,
                       "Skipping an iOS project root must not confidently deny a Mac tool's actual window entry point.")
        var state = AgentRuntime.AgentState(task: "Continue developing this project.")
        state.guiApplicationAssessmentStorage = assessment
        XCTAssertFalse(AppLaunchObservationPolicy.requiresObservation(state),
                       "Unresolved target membership cannot force launch of an iOS window on macOS.")
    }

    func testMixedPlatformUnparseablePBXCannotForceGUIFromUnassociatedTokens() throws {
        try write("Mixed.xcodeproj/project.pbxproj", "productType = \"com.apple.product-type.application\"; SDKROOT = iphoneos; SDKROOT = macosx;")
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .incomplete)
    }

    func testPBXInheritedPlatformUsesMatchingConfigurationName() throws {
        let objects: [String: Any] = [
            "ROOT": ["isa": "PBXProject", "buildConfigurationList": "PROJECT_CONFIGS"],
            "PROJECT_CONFIGS": ["buildConfigurations": ["PROJECT_DEBUG", "PROJECT_RELEASE"]],
            "PROJECT_DEBUG": ["name": "Debug", "buildSettings": ["SDKROOT": "macosx"]],
            "PROJECT_RELEASE": ["name": "Release", "buildSettings": ["SDKROOT": "iphoneos"]],
            "APP": ["isa": "PBXNativeTarget", "productType": "com.apple.product-type.application", "buildConfigurationList": "APP_CONFIGS"],
            "APP_CONFIGS": ["buildConfigurations": ["APP_DEBUG", "APP_RELEASE"]],
            "APP_DEBUG": ["name": "Debug", "buildSettings": ["SDKROOT": "iphoneos"]],
            "APP_RELEASE": ["name": "Release", "buildSettings": [String: String]()],
        ]
        try FileManager.default.createDirectory(at: workspace.appendingPathComponent("Mixed.xcodeproj"), withIntermediateDirectories: true)
        let project = workspace.appendingPathComponent("Mixed.xcodeproj/project.pbxproj")
        try PropertyListSerialization.data(fromPropertyList: ["rootObject": "ROOT", "objects": objects], format: .xml, options: 0).write(to: project)
        try write("IOSApp.swift", "import SwiftUI\n@main struct Demo: App { var body: some Scene { WindowGroup { Text(\"iOS\") } } }")
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .notDetected)
        var unknown = objects
        unknown["APP_RELEASE"] = ["name": "Unmatched", "buildSettings": [String: String]()]
        try PropertyListSerialization.data(fromPropertyList: ["rootObject": "ROOT", "objects": unknown], format: .xml, options: 0).write(to: project)
        try FileManager.default.removeItem(at: workspace.appendingPathComponent("IOSApp.swift"))
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .incomplete,
                       "An unmatched inherited platform must remain unknown.")
    }

    func testUninspectedSourcesCannotEstablishAbsenceOfGUIEntryPoint() throws {
        for index in 0...GUIApplicationProjectDetector.maximumSourceFiles {
            try write("Sources/Type\(index).swift", "struct Type\(index) {}")
        }
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .incomplete)
    }

    func testTruncatedSourceAndMissingWorkspaceAreUnknown() throws {
        try write("Sources/main.swift", String(repeating: " ", count: GUIApplicationProjectDetector.maximumBytesPerFile + 1))
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .incomplete)
        try FileManager.default.removeItem(at: workspace)
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .incomplete)
    }



    // MARK: Completion gate

    private func manifest(withLaunchApp: Bool) throws -> AgentRuntime.ToolCapabilityManifest {
        let definitions = [AgentRuntime.ToolDefinition(name: "read_file", description: "Read", permission: .readOnly)]
            + (withLaunchApp ? AppLaunchToolProvider.definitions : [])
        return try .init(
            registeredDefinitions: definitions, modelVisibleSchemaJSON: "[]",
            modelVisibleToolNames: definitions.map(\.name), permissionProfile: [.readOnly, .processExecution],
            modelRuntime: .init(format: .mlx, packageFormat: .mlxSafetensors, modelKind: .llm, toolCalling: .declared),
            workspaceRoot: nil, computerTarget: nil, mcpServers: [], projectMemoryEnabled: false
        )
    }

    private func launchResult(_ kind: AgentRuntime.ToolOutcomeKind) -> AgentRuntime.ToolResult {
        AgentRuntime.ToolResult(
            callID: UUID(), toolName: AppLaunchObservationPolicy.toolName, content: "Window: 420×520",
            error: kind == .succeeded ? nil : .providerFailure("The program did not show a window"),
            startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
            outcomeKind: kind, providerWasInvoked: true, processMayHaveStarted: true
        )
    }

    func testWindowProgramWorkNeedsAWindowObservationAtTheCurrentRevision() throws {
        var state = AgentRuntime.AgentState(task: "Put the game on the Desktop")
        state.toolCapabilityManifestStorage = try manifest(withLaunchApp: true)
        state.guiApplicationWorkspaceStorage = true
        XCTAssertFalse(AppLaunchObservationPolicy.requiresObservation(state), "Reading a window program is not work on it")

        state.advanceWorkspaceRevision()
        XCTAssertTrue(AppLaunchObservationPolicy.requiresObservation(state))
        XCTAssertTrue(AgentRuntime.AgentCompletionGate.assess(text: "Готово", state: state, includeActionClaims: false)
            .remainingWork.contains(AppLaunchObservationPolicy.remainingWork))

        AppLaunchObservationPolicy.record(launchResult(.failed), on: &state)
        XCTAssertTrue(AppLaunchObservationPolicy.requiresObservation(state), "A launch without a window proves nothing")

        AppLaunchObservationPolicy.record(launchResult(.succeeded), on: &state)
        XCTAssertFalse(AppLaunchObservationPolicy.requiresObservation(state))
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.assess(text: "", state: state, includeActionClaims: false)
            .remainingWork.contains(AppLaunchObservationPolicy.remainingWork))

        state.advanceWorkspaceRevision()
        XCTAssertTrue(AppLaunchObservationPolicy.requiresObservation(state), "A later change needs a new look")
    }

    func testMissingScreenRecordingStillRecordsTextObservation() throws {
        var state = AgentRuntime.AgentState(task: "Update the app")
        state.toolCapabilityManifestStorage = try manifest(withLaunchApp: true)
        state.guiApplicationWorkspaceStorage = true
        state.advanceWorkspaceRevision()
        let result = AgentRuntime.ToolResult(
            callID: UUID(), toolName: AppLaunchObservationPolicy.toolName,
            content: "Window: 420×520\n" + AppWindowCapture.permissionMessage,
            error: nil, startedAt: .now, finishedAt: .now, attempt: 1, wasTruncated: false,
            outcomeKind: .succeeded, providerWasInvoked: true, processMayHaveStarted: true)
        AppLaunchObservationPolicy.record(result, on: &state)
        XCTAssertFalse(AppLaunchObservationPolicy.requiresObservation(state))
        XCTAssertFalse(AgentRuntime.AgentCompletionGate.assess(text: "", state: state, includeActionClaims: false)
            .remainingWork.contains(AppLaunchObservationPolicy.remainingWork))
        XCTAssertTrue(result.content.contains("Screen & System Audio Recording"))
    }

    func testRuleAppliesOnlyToWindowProgramsWithLaunchAppAvailable() throws {
        var state = AgentRuntime.AgentState(task: "Update the parser")
        state.advanceWorkspaceRevision()
        state.toolCapabilityManifestStorage = try manifest(withLaunchApp: true)
        state.guiApplicationWorkspaceStorage = false
        XCTAssertFalse(AppLaunchObservationPolicy.requiresObservation(state))
        state.guiApplicationWorkspaceStorage = nil
        XCTAssertFalse(AppLaunchObservationPolicy.requiresObservation(state))
        state.guiApplicationWorkspaceStorage = true
        state.toolCapabilityManifestStorage = try manifest(withLaunchApp: false)
        XCTAssertFalse(AppLaunchObservationPolicy.requiresObservation(state), "Frozen runs without launch_app are never held to it")
    }

    func testTerminalErrorNamesTheMissingWindowCheck() {
        XCTAssertEqual(ToolExecutionError.terminal([AppLaunchObservationPolicy.remainingWork]), .appWindowNotObserved)
        XCTAssertEqual(ToolExecutionError.terminal(["Run the requested tests and obtain their successful tool_result."]),
                       .unverifiedCompletion)
        XCTAssertTrue(ToolExecutionError.appWindowNotObserved.localizedDescription.contains("launch_app"))
    }

    func testLaunchExposureRequiresAgentAndTerminalAndPreservesFrozenManifest() throws {
        func offered(_ agent: Bool, _ terminal: Bool) -> Bool {
            AppLaunchToolProvider.shouldOffer(agentMode: agent, terminalAvailable: terminal,
                frozenManifest: nil, isResuming: false)
        }
        XCTAssertTrue(offered(true, true))
        XCTAssertFalse(offered(false, true))
        XCTAssertFalse(offered(true, false))
        XCTAssertTrue(AppLaunchToolProvider.shouldOffer(agentMode: true, terminalAvailable: true,
            frozenManifest: try manifest(withLaunchApp: false), isResuming: false))
        XCTAssertFalse(AppLaunchToolProvider.shouldOffer(agentMode: true, terminalAvailable: true,
            frozenManifest: try manifest(withLaunchApp: false), isResuming: true))
        XCTAssertTrue(AppLaunchToolProvider.shouldOffer(agentMode: true, terminalAvailable: true,
            frozenManifest: try manifest(withLaunchApp: true), isResuming: true))
        XCTAssertFalse(AppLaunchToolProvider.shouldOffer(agentMode: true, terminalAvailable: true,
            frozenManifest: nil, isResuming: true))
    }

    func testEmptyWorkspaceBecomesGUIAndRequiresCurrentWindowObservation() async throws {
        XCTAssertEqual(GUIApplicationProjectDetector.assessment(policy: policy), .notDetected)
        XCTAssertTrue(AppLaunchToolProvider.shouldOffer(agentMode: true, terminalAvailable: true,
            frozenManifest: nil, isResuming: false))
        var initial = AgentRuntime.AgentState(task: "Build a calculator")
        initial.toolCapabilityManifestStorage = try manifest(withLaunchApp: true)
        initial.guiApplicationWorkspaceStorage = false
        initial.advanceWorkspaceRevision()
        let store = AgentRuntime.StateStore(state: initial)
        try write("Package.swift", "// swift-tools-version: 6.0\nimport PackageDescription")
        try write("Sources/Calculator/App.swift", "import SwiftUI\n@main struct CalculatorApp: App { var body: some Scene { WindowGroup { Text(\"0\") } } }")
        let detected = GUIApplicationProjectDetector.assessment(policy: policy)
        XCTAssertEqual(detected, .detected)
        var state = await store.noteWorkspaceClassification(gui: detected, buildable: nil)
        XCTAssertTrue(AppLaunchObservationPolicy.requiresObservation(state))
        AppLaunchObservationPolicy.record(launchResult(.succeeded), on: &state)
        XCTAssertFalse(AppLaunchObservationPolicy.requiresObservation(state))
        state.advanceWorkspaceRevision()
        XCTAssertTrue(AppLaunchObservationPolicy.requiresObservation(state))
    }

    func testNewCLIWorkspaceIsNotHeldToWindowObservation() async throws {
        XCTAssertTrue(AppLaunchToolProvider.shouldOffer(agentMode: true, terminalAvailable: true,
            frozenManifest: nil, isResuming: false))
        try write("Package.swift", "// swift-tools-version: 6.0\nimport PackageDescription")
        try write("Sources/Tool/main.swift", "print(42)")
        var initial = AgentRuntime.AgentState(task: "Build a CLI")
        initial.toolCapabilityManifestStorage = try manifest(withLaunchApp: true)
        initial.advanceWorkspaceRevision()
        let store = AgentRuntime.StateStore(state: initial)
        let detected = GUIApplicationProjectDetector.assessment(policy: policy)
        XCTAssertEqual(detected, .notDetected)
        let state = await store.noteWorkspaceClassification(gui: detected, buildable: nil)
        XCTAssertFalse(AppLaunchObservationPolicy.requiresObservation(state))
    }

    @MainActor
    func testPermissionNoticeUsesTypedFlagAndDoesNotPolluteSummary() throws {
        let context = ChatRunContext(thread: ChatThread())
        let text = "Window: 420×520\n" + AppWindowCapture.permissionMessage
        XCTAssertFalse(context.takeAppLaunchScreenRecordingNotice(toolName: "read_file", result: text))
        XCTAssertFalse(context.takeAppLaunchScreenRecordingNotice(toolName: "launch_app", result: "Window"))
        XCTAssertTrue(context.takeAppLaunchScreenRecordingNotice(toolName: "launch_app", result: text))
        XCTAssertFalse(context.takeAppLaunchScreenRecordingNotice(toolName: "launch_app", result: text))
        let message = StoredMessage(role: "tool", content: text)
        message.toolName = "launch_app"
        message.toolSummary = "Calculator · window shown"
        message.toolScreenRecordingNotice = true
        let snapshot = try XCTUnwrap(MessageDisplaySnapshot(message))
        XCTAssertTrue(snapshot.toolScreenRecordingNotice)
        XCTAssertEqual(snapshot.toolSummary, "Calculator · window shown")
        let presentation = ToolActivityPresentation.make(toolName: snapshot.toolName,
            summary: snapshot.toolSummary, result: snapshot.content, outcomeKind: .succeeded)
        XCTAssertEqual(presentation.target, snapshot.toolSummary)
    }

    func testLaunchToolJoinsOnlyRunsThatFrozeIt() throws {
        XCTAssertTrue(AppLaunchToolProvider.isAvailable(frozenManifest: nil, isResuming: false))
        XCTAssertFalse(AppLaunchToolProvider.isAvailable(frozenManifest: try manifest(withLaunchApp: false), isResuming: true))
        XCTAssertTrue(AppLaunchToolProvider.isAvailable(frozenManifest: try manifest(withLaunchApp: true), isResuming: true))
        XCTAssertEqual(AppLaunchToolProvider.definitions.first?.permission, .processExecution)
    }

    // MARK: Targets and launching

    func testSwiftPMBuildAliasesResolveExistingProducts() throws {
        #if arch(arm64)
        let triple = "arm64-apple-macosx"
        #else
        let triple = "x86_64-apple-macosx"
        #endif
        let modern = ".build/out/Products/Debug/CalculatorApp"
        try write(modern, "fixture", executable: true)
        XCTAssertEqual(try AppLaunchTargetResolver.resolve("./.build/debug/CalculatorApp", policy: policy).executableLabel, modern)

        let native = ".build/\(triple)/debug/CalculatorApp"
        try write(native, "fixture", executable: true)
        XCTAssertEqual(try AppLaunchTargetResolver.resolve(".build/debug/CalculatorApp", policy: policy).executableLabel, modern)
        try FileManager.default.removeItem(at: workspace.appendingPathComponent(modern))
        XCTAssertEqual(try AppLaunchTargetResolver.resolve(".build/debug/CalculatorApp", policy: policy).executableLabel, native)

        let nested = "Game/.build/out/Products/Release/Game"
        try write(nested, "fixture", executable: true)
        XCTAssertEqual(try AppLaunchTargetResolver.resolve("Game/.build/release/Game", policy: policy).executableLabel, nested)
    }

    @MainActor
    func testMissingOldSwiftPMFolderNamesTheBuiltProduct() async throws {
        let product = ".build/out/Products/Debug/CalculatorApp"
        try write(product, "fixture", executable: true)
        let outcome = try await failedLaunch(path: ".build/arm64-apple-macosx")
        XCTAssertTrue(outcome.payload.contains("Built executables: \(product)"), outcome.payload)
        XCTAssertTrue(outcome.payload.localizedCaseInsensitiveContains("symlinked paths"), outcome.payload)

        let empty = try await failedLaunch(path: "Other/.build/nowhere")
        XCTAssertTrue(empty.payload.contains("Build the package first"), empty.payload)
        XCTAssertTrue(empty.payload.contains("swift build --show-bin-path"), empty.payload)
        XCTAssertFalse(empty.payload.contains(product), empty.payload)
    }

    @MainActor
    func testSwiftPMProductSuggestionsAreBoundedAndStayInsideThePackage() async throws {
        #if arch(arm64)
        let triple = "arm64-apple-macosx"
        #else
        let triple = "x86_64-apple-macosx"
        #endif
        let modern = "Game/.build/out/Products/Debug"
        let native = "Game/.build/\(triple)/release"
        let other = ".build/out/Products/Debug/OtherPackage"
        try write(other, "fixture", executable: true)
        try write("\(modern)/Game", "fixture", executable: true)
        try write("\(native)/GameCLI", "fixture", executable: true)
        try write("\(modern)/GameTests.xctest/Contents/MacOS/GameTests", "fixture", executable: true)
        for name in ["libGame.dylib", "libGame.so", "Game.swiftmodule", "Game.o"] {
            try write("\(modern)/\(name)", "fixture", executable: true)
        }
        try write("\(modern)/NonExecutable", "fixture")
        try write("\(modern)/GroupExecutable", "fixture")
        try FileManager.default.setAttributes([.posixPermissions: 0o655],
            ofItemAtPath: workspace.appendingPathComponent("\(modern)/GroupExecutable").path)
        try FileManager.default.createSymbolicLink(atPath: workspace.appendingPathComponent("\(modern)/Alias").path,
            withDestinationPath: "Game")
        try FileManager.default.createSymbolicLink(atPath: workspace.appendingPathComponent("Game/.build/out/Products/Release").path,
            withDestinationPath: workspace.appendingPathComponent(".build/out/Products/Debug").path)
        let outside = TestFixtureDirectory.root.appendingPathComponent("SwiftPM-\(UUID())", isDirectory: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: outside) }
        let outsideProduct = outside.appendingPathComponent("Outside")
        try Data("fixture".utf8).write(to: outsideProduct)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: outsideProduct.path)
        try FileManager.default.createSymbolicLink(atPath: workspace.appendingPathComponent("Game/.build/\(triple)/debug").path,
            withDestinationPath: outside.path)

        XCTAssertEqual(SwiftPMProductLocator.productFolders(in: "Game/.build", policy: policy), [modern, native])
        XCTAssertEqual(SwiftPMProductLocator.executables(in: ["Game/.build"], policy: policy), ["\(modern)/Game", "\(native)/GameCLI"])

        let outcome = try await failedLaunch(path: "Game/.build/missing")
        XCTAssertTrue(outcome.payload.hasSuffix("Built executables: \(modern)/Game, \(native)/GameCLI"), outcome.payload)

        for index in 1...7 { try write("\(modern)/Tool\(index)", "fixture", executable: true) }
        let bounded = try await failedLaunch(path: "Game/.build/missing")
        let expected = ["\(modern)/Game"] + (1...5).map { "\(modern)/Tool\($0)" }
        XCTAssertTrue(bounded.payload.hasSuffix("Built executables: \(expected.joined(separator: ", "))"), bounded.payload)

        let executeOnly = "\(native)/OwnerExecuteOnly"
        try write(executeOnly, "fixture")
        try FileManager.default.setAttributes([.posixPermissions: 0o100],
            ofItemAtPath: workspace.appendingPathComponent(executeOnly).path)
        XCTAssertEqual(SwiftPMProductLocator.executables(in: ["Game/.build"], configuration: .release, policy: policy),
            ["\(native)/GameCLI", executeOnly])
    }

    @MainActor
    func testMissingSwiftPMPathAlsoSearchesRootAndManagedBuilds() async throws {
        let manual = ".build/out/Products/Release/Manual"
        let managed = "Game/.llmini-build/SwiftPM/cache/out/Products/Debug/Managed"
        try write(manual, "fixture", executable: true)
        try write(managed, "fixture", executable: true)
        let outcome = try await failedLaunch(path: "Game/Missing")
        XCTAssertTrue(outcome.payload.hasSuffix("Built executables: \(manual), \(managed)"), outcome.payload)
    }

    @MainActor
    private func failedLaunch(path: String) async throws -> AgentRuntime.ToolOutcome {
        let provider = AppLaunchToolProvider(policy: policy, requestApproval: { _, _ in
            XCTFail("An unresolved path must never request launch approval")
            return false
        }, onEvent: { _, _, _, _ in })
        let outcome = try await provider.execute(
            .init(name: AppLaunchObservationPolicy.toolName, arguments: ["path": .string(path)]),
            context: .init(taskID: UUID())
        )
        XCTAssertEqual(outcome.kind, .failed, outcome.payload)
        XCTAssertFalse(outcome.processMayHaveStarted)
        return outcome
    }

    func testBundleAndExecutableTargetsStayInsideTheWorkspace() throws {
        try write("Build/Минёр.app/Contents/Info.plist", """
            <?xml version="1.0" encoding="UTF-8"?>
            <plist version="1.0"><dict>
            <key>CFBundleExecutable</key><string>Minesweeper</string>
            <key>CFBundleName</key><string>Минёр</string>
            </dict></plist>
            """)
        try write("Build/Минёр.app/Contents/MacOS/Minesweeper", "#!/bin/sh\nexit 0\n", executable: true)
        let bundle = try AppLaunchTargetResolver.resolve("Build/Минёр.app/", policy: policy)
        XCTAssertEqual(bundle.executableLabel, "Build/Минёр.app/Contents/MacOS/Minesweeper")
        XCTAssertEqual(bundle.displayName, "Минёр")

        try write("Tool/run", "#!/bin/sh\nexit 0\n", executable: true)
        XCTAssertEqual(try AppLaunchTargetResolver.resolve("Tool/run", policy: policy).displayName, "run")

        try write("Tool/notes.txt", "not a program")
        XCTAssertThrowsError(try AppLaunchTargetResolver.resolve("Tool/notes.txt", policy: policy))
        XCTAssertThrowsError(try AppLaunchTargetResolver.resolve("../outside/run", policy: policy))
        XCTAssertThrowsError(try AppLaunchTargetResolver.resolve("/Applications/Calculator.app", policy: policy))
        try write("Broken.app/Contents/Info.plist", "<plist><dict></dict></plist>")
        XCTAssertThrowsError(try AppLaunchTargetResolver.resolve("Broken.app", policy: policy))
    }

    func testProgramThatExitsReportsItsStatusAndOutput() async throws {
        try write("Game/crash", "#!/bin/sh\necho 'Fatal error: Index out of range' >&2\nexit 3\n", executable: true)
        let target = try AppLaunchTargetResolver.resolve("Game/crash", policy: policy)
        let report = try await AppLauncher.launchAndObserve(
            target, workspaceRoot: workspace, arguments: [], keepRunning: false, windowTimeout: .seconds(5)
        )
        XCTAssertFalse(report.succeeded)
        XCTAssertTrue(report.text.contains("exited"), report.text)
        XCTAssertTrue(report.text.contains("status 3"), report.text)
        XCTAssertTrue(report.text.contains("Fatal error: Index out of range"), report.text)
        XCTAssertFalse(report.text.contains("command-line program"), "A crash is not a command-line result: \(report.text)")
    }

    func testCommandLineProgramIsPointedToRunProjectCommand() async throws {
        try write("Tool/wordstat", "#!/bin/sh\necho 'Lines: 3'\nexit 0\n", executable: true)
        let target = try AppLaunchTargetResolver.resolve("Tool/wordstat", policy: policy)
        let report = try await AppLauncher.launchAndObserve(
            target, workspaceRoot: workspace, arguments: [], keepRunning: false, windowTimeout: .seconds(5)
        )
        XCTAssertFalse(report.succeeded)
        XCTAssertTrue(report.text.contains("command-line program"), report.text)
        XCTAssertTrue(report.text.contains("kind workspace_executable"), report.text)
        XCTAssertTrue(report.text.contains("Lines: 3"), report.text)
    }

    func testRepeatedImmediateExitsDoNotWaitForAnotherRunLoopNotification() async throws {
        try write("Tool/quick", "#!/bin/sh\necho joined-child\nexit 7\n", executable: true)
        let target = try AppLaunchTargetResolver.resolve("Tool/quick", policy: policy)
        let started = Date()
        for _ in 0..<12 {
            await Task.yield()
            let report = try await AppLauncher.launchAndObserve(
                target, workspaceRoot: workspace, arguments: [], keepRunning: false,
                windowTimeout: .seconds(1)
            )
            XCTAssertFalse(report.succeeded)
            XCTAssertTrue(report.text.contains("status 7"), report.text)
            XCTAssertTrue(report.text.contains("joined-child"), report.text)
        }
        XCTAssertLessThan(Date().timeIntervalSince(started), 10)
    }

    func testProgramWithoutAWindowIsStoppedAndReported() async throws {
        try write("Game/wait", "#!/bin/sh\nsleep 30\n", executable: true)
        let target = try AppLaunchTargetResolver.resolve("Game/wait", policy: policy)
        let started = Date()
        let report = try await AppLauncher.launchAndObserve(
            target, workspaceRoot: workspace, arguments: [], keepRunning: false, windowTimeout: .seconds(1)
        )
        XCTAssertFalse(report.succeeded)
        XCTAssertTrue(report.text.contains("No window appeared"), report.text)
        XCTAssertLessThan(Date().timeIntervalSince(started), 10)
    }

    func testProgramWithoutWindowStopsHelpers() async throws {
        try write("Tool/with-helper", """
            #!/bin/sh
            /bin/sh -c 'trap "" HUP TERM; echo $$ > helper.pid; exec /bin/sleep 30' &
            wait
            """, executable: true)
        let target = try AppLaunchTargetResolver.resolve("Tool/with-helper", policy: policy)
        let report = try await AppLauncher.launchAndObserve(
            target, workspaceRoot: workspace, arguments: [], keepRunning: true, windowTimeout: .seconds(1)
        )
        XCTAssertFalse(report.succeeded, report.text)
        let pidText = try String(contentsOf: workspace.appendingPathComponent("helper.pid"), encoding: .utf8)
        let pid = try XCTUnwrap(Int32(pidText.trimmingCharacters(in: .whitespacesAndNewlines)))
        if TerminalBackgroundProcesses.Identity.capture(pid) != nil {
            TestProcessRegistry.shared.register(pid: pid)
            XCTFail("Helper \(pid) survived its failed launch")
        }
    }

    @MainActor
    func testRetainedResultIsChatScopedAndTheNextLaunchReplacesIt() async throws {
        let processes = TerminalBackgroundProcesses()
        let sessions = AppLaunchSessions(processes: processes)
        addTeardownBlock {
            let stopped = await processes.shutdown().value
            XCTAssertTrue(stopped)
        }
        let owner = TerminalBackgroundProcesses.Owner(runID: UUID(), taskID: nil, chatID: UUID(), chatScope: nil)
        let other = TerminalBackgroundProcesses.Owner(runID: UUID(), taskID: nil, chatID: UUID(), chatScope: nil)
        let target = AppLaunchTarget(executableLabel: "sleep", executableURL: URL(fileURLWithPath: "/bin/sleep"),
                                     displayName: "Preview")
        func launch(owner: TerminalBackgroundProcesses.Owner) async throws -> (AppLaunchSessions.Session, Process) {
            let process = Process()
            process.executableURL = target.executableURL
            process.arguments = ["30"]
            TestProcessRegistry.shared.register(process)
            let (session, _) = try await sessions.start(target, process: process, arguments: [], owner: owner)
            sessions.keepAfterRun(session)
            return (session, process)
        }
        let chat = ChatRuntimeIdentity(scope: nil, threadID: owner.chatID)
        let otherChat = ChatRuntimeIdentity(scope: nil, threadID: other.chatID)
        let (first, firstProcess) = try await launch(owner: owner)
        let firstBirth = try XCTUnwrap(TerminalBackgroundProcesses.Identity.capture(firstProcess.processIdentifier))
        XCTAssertTrue(sessions.running(in: chat).isEmpty)
        await sessions.finishRun(owner.runID, completed: true)
        XCTAssertEqual(sessions.running(in: chat).map(\.id), [first.id])
        XCTAssertTrue(sessions.running(in: otherChat).isEmpty)
        XCTAssertTrue(firstBirth.matches())

        let (_, secondProcess) = try await launch(owner: other)
        let secondBirth = try XCTUnwrap(TerminalBackgroundProcesses.Identity.capture(secondProcess.processIdentifier))
        XCTAssertFalse(firstBirth.matches())
        XCTAssertTrue(sessions.running(in: chat).isEmpty)
        await sessions.finishRun(other.runID, completed: false)
        XCTAssertFalse(secondBirth.matches())
        XCTAssertTrue(sessions.running(in: otherChat).isEmpty)

        let (third, thirdProcess) = try await launch(owner: owner)
        let thirdBirth = try XCTUnwrap(TerminalBackgroundProcesses.Identity.capture(thirdProcess.processIdentifier))
        await sessions.finishRun(owner.runID, completed: true)
        processes.cleanupSelectionCapturedForTesting = {
            XCTAssertTrue(TerminalBackgroundProcesses.isOnCleanupQueueForTesting)
        }
        let stopped = await sessions.stop(third)
        processes.cleanupSelectionCapturedForTesting = nil
        XCTAssertTrue(stopped)
        XCTAssertFalse(thirdBirth.matches())
    }

    @MainActor
    func testProjectChangeStopsProgramsWithoutWaitingAndListsOneThatCannotBeStopped() async throws {
        let processes = TerminalBackgroundProcesses()
        let sessions = AppLaunchSessions(processes: processes)
        addTeardownBlock {
            processes.signalForTesting = nil
            let stopped = await processes.shutdown().value
            XCTAssertTrue(stopped)
        }
        let owner = TerminalBackgroundProcesses.Owner(runID: UUID(), taskID: nil, chatID: UUID(), chatScope: nil)
        let chat = ChatRuntimeIdentity(scope: nil, threadID: owner.chatID)
        let target = AppLaunchTarget(executableLabel: "sleep", executableURL: URL(fileURLWithPath: "/bin/sleep"),
                                     displayName: "Preview")
        func launch() async throws -> (AppLaunchSessions.Session, TerminalBackgroundProcesses.Identity) {
            let process = Process()
            process.executableURL = target.executableURL
            process.arguments = ["30"]
            TestProcessRegistry.shared.register(process)
            let (session, _) = try await sessions.start(target, process: process, arguments: [], owner: owner)
            return (session, try XCTUnwrap(TerminalBackgroundProcesses.Identity.capture(process.processIdentifier)))
        }
        func wait(_ seconds: Int, until condition: () -> Bool) async throws {
            let deadline = ContinuousClock.now + .seconds(seconds)
            while !condition(), ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(20)) }
        }

        let (_, first) = try await launch()
        let joinedOffMain = Flag()
        processes.cleanupSelectionCapturedForTesting = {
            if !Thread.isMainThread, TerminalBackgroundProcesses.isOnCleanupQueueForTesting { joinedOffMain.set() }
        }
        sessions.removeProject(from: chat)
        XCTAssertTrue(first.matches(), "The project change returns before the program is joined")
        try await wait(5) { !first.matches() }
        processes.cleanupSelectionCapturedForTesting = nil
        XCTAssertFalse(first.matches())
        XCTAssertTrue(joinedOffMain.value, "The join runs on the cleanup queue, never on the main actor")
        try await wait(2) { sessions.running(in: chat).isEmpty }
        XCTAssertTrue(sessions.running(in: chat).isEmpty)

        // A program that refuses the signal is reported in its chat, not hidden.
        let (stuck, second) = try await launch()
        XCTAssertTrue(sessions.running(in: chat).isEmpty, "A program of a running task has no chip yet")
        processes.signalForTesting = { _, _ in errno = EPERM; return -1 }
        sessions.removeProject(from: chat)
        try await wait(5) { !sessions.running(in: chat).isEmpty }
        XCTAssertEqual(sessions.running(in: chat).map(\.id), [stuck.id])
        XCTAssertTrue(second.matches())
        let archived = await sessions.stopPrograms(of: [chat])
        XCTAssertFalse(archived, "A chat whose program still runs is not archived")
        processes.signalForTesting = nil
        try await wait(8) { !second.matches() && sessions.running(in: chat).isEmpty }
        XCTAssertFalse(second.matches())
        XCTAssertTrue(sessions.running(in: chat).isEmpty)
    }

    func testInterruptedLaunchSaysWhatBecameOfTheProgram() {
        let stuck = AppLaunchToolProvider.interruptedOutcome(GitChildControl.CleanupFailure(), cancelled: true)
        XCTAssertEqual(stuck.kind, .unknown)
        XCTAssertTrue(stuck.processMayHaveStarted)
        XCTAssertTrue(stuck.payload.contains("could not be stopped and may still be running"), stuck.payload)
        XCTAssertFalse(stuck.payload.contains("was stopped"), stuck.payload)
        let cancelled = AppLaunchToolProvider.interruptedOutcome(CancellationError(), cancelled: true)
        XCTAssertEqual(cancelled.kind, .cancelled)
        XCTAssertTrue(cancelled.payload.contains("the program was stopped"), cancelled.payload)
        let early = AppLaunchToolProvider.interruptedOutcome(POSIXError(.EIO), cancelled: false)
        XCTAssertEqual(early.kind, .failed)
        XCTAssertTrue(early.payload.contains("before the program started"), early.payload)
    }

    func testProgramKeptByTheModelSurvivesAnIncompleteRunOnly() {
        XCTAssertTrue(AppLaunchSessions.keepsRetainedPrograms(outcome: .completed, status: .completed, saved: true))
        XCTAssertTrue(AppLaunchSessions.keepsRetainedPrograms(outcome: .completed, status: .incomplete, saved: true),
            "The model ended the run itself and reported the program as running")
        XCTAssertFalse(AppLaunchSessions.keepsRetainedPrograms(outcome: .cancelled, status: .cancelled, saved: true))
        XCTAssertFalse(AppLaunchSessions.keepsRetainedPrograms(outcome: .failed("fixture"), status: .failed, saved: true))
        XCTAssertFalse(AppLaunchSessions.keepsRetainedPrograms(outcome: .completed, status: .pausedResumable, saved: true))
        XCTAssertFalse(AppLaunchSessions.keepsRetainedPrograms(outcome: .completed, status: .incomplete, saved: false))
        XCTAssertFalse(AppLaunchSessions.keepsRetainedPrograms(outcome: .completed, status: nil, saved: true))
    }

    @MainActor
    func testLaunchServicesResultAndHelperAreStoppedByChatDeletion() async throws {
        try write("Preview.m", #"""
            #import <AppKit/AppKit.h>
            #import <unistd.h>
            int main(void) {
                @autoreleasepool {
                    if (fork() == 0) {
                        execl("/bin/sleep", "sleep", "30", (char *)0);
                        _exit(1);
                    }
                    NSApplication *app = NSApplication.sharedApplication;
                    [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
                    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC),
                        dispatch_get_main_queue(), ^{ [app terminate:nil]; });
                    [app run];
                }
                return 0;
            }
            """#)
        let bundle = workspace.appendingPathComponent("Preview.app")
        let executable = bundle.appendingPathComponent("Contents/MacOS/Preview")
        try FileManager.default.createDirectory(at: executable.deletingLastPathComponent(), withIntermediateDirectories: true)
        try PropertyListSerialization.data(fromPropertyList: [
            "CFBundleIdentifier": "io.github.llmini.preview." + UUID().uuidString.lowercased(),
            "CFBundleExecutable": "Preview", "CFBundleName": "Preview", "CFBundlePackageType": "APPL",
            "CFBundleVersion": "1", "LSUIElement": true
        ], format: .xml, options: 0).write(to: bundle.appendingPathComponent("Contents/Info.plist"))
        let runner = try XCTUnwrap(TerminalRunner.bundledIfAvailable())
        let build = try await runner.run(rootURL: workspace, workingDirectory: nil,
            command: "/usr/bin/clang -fobjc-arc -framework AppKit Preview.m -o Preview.app/Contents/MacOS/Preview && "
                + "/usr/bin/codesign --force --sign - Preview.app", timeoutSeconds: 30, useUserShell: false)
        XCTAssertTrue(build.succeeded, build.transcript)
        TestProcessRegistry.shared.registerApplicationLaunch(at: bundle)
        let processes = TerminalBackgroundProcesses()
        let sessions = AppLaunchSessions(processes: processes)
        addTeardownBlock {
            let stopped = await processes.shutdown().value
            XCTAssertTrue(stopped)
        }
        let owner = TerminalBackgroundProcesses.Owner(runID: UUID(), taskID: nil, chatID: UUID(), chatScope: nil)
        let target = try AppLaunchTargetResolver.resolve("Preview.app", policy: policy)
        let (session, application) = try await sessions.start(target, process: Process(), arguments: [], owner: owner)
        let app = try XCTUnwrap(application)
        TestProcessRegistry.shared.register(app)
        let birth = try XCTUnwrap(TerminalBackgroundProcesses.Identity.capture(app.processIdentifier))
        sessions.keepAfterRun(session)
        await sessions.finishRun(owner.runID, completed: true)
        let deadline = ContinuousClock.now + .seconds(2)
        while processes.snapshot.count < 2, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        let helper = try XCTUnwrap(processes.snapshot.first { $0.identity != birth }?.identity)
        XCTAssertTrue(processes.delete(chats: [owner.chat]))
        XCTAssertFalse(birth.matches())
        XCTAssertFalse(helper.matches())
    }

    /// A stand-in host with its own coalition starts the bundled reaper and a
    /// helper the journal does not name, as the app starts its relaunch helper
    /// while quitting. The reaper's pass after the host's exit leaves it alone.
    @MainActor
    func testReaperLeavesTheHostsRelaunchHelperRunning() async throws {
        try write("Host.m", #"""
            #import <AppKit/AppKit.h>
            #import <libproc.h>
            #import <spawn.h>
            #import <unistd.h>
            extern char **environ;
            int main(void) {
                @autoreleasepool {
                    const char *directory = getenv("LLMINI_REAPER_FIXTURE"), *helper = getenv("LLMINI_REAPER_HELPER");
                    struct proc_bsdinfo info;
                    if (!directory || !helper
                        || proc_pidinfo(getpid(), PROC_PIDTBSDINFO, 0, &info, sizeof info) != sizeof info) return 2;
                    char pid[32], seconds[32], micros[32], journal[2048], receipt[2048];
                    snprintf(pid, sizeof pid, "%d", getpid());
                    snprintf(seconds, sizeof seconds, "%llu", info.pbi_start_tvsec);
                    snprintf(micros, sizeof micros, "%llu", info.pbi_start_tvusec);
                    snprintf(journal, sizeof journal, "%s/journal.json", directory);
                    snprintf(receipt, sizeof receipt, "%s/host.txt", directory);
                    char *relaunchArguments[] = {"/bin/sleep", "60", NULL};
                    pid_t relaunch = 0, reaper = 0;
                    if (posix_spawn(&relaunch, "/bin/sleep", NULL, NULL, relaunchArguments, environ) != 0) return 3;
                    int ready[2];
                    if (pipe(ready) != 0) return 4;
                    posix_spawn_file_actions_t actions;
                    posix_spawn_file_actions_init(&actions);
                    posix_spawn_file_actions_adddup2(&actions, ready[1], STDOUT_FILENO);
                    posix_spawn_file_actions_addclose(&actions, ready[0]);
                    char *reaperArguments[] = {(char *)helper, "--reap-after-host-exit", pid, seconds, micros, journal, NULL};
                    if (posix_spawn(&reaper, helper, &actions, NULL, reaperArguments, environ) != 0) return 5;
                    close(ready[1]);
                    char byte = 0;
                    if (read(ready[0], &byte, 1) != 1 || byte != 1) return 6;
                    FILE *file = fopen(receipt, "w");
                    if (!file) return 7;
                    fprintf(file, "%d %d %d", getpid(), relaunch, reaper);
                    fclose(file);
                    NSApplication *app = NSApplication.sharedApplication;
                    [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
                    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 30 * NSEC_PER_SEC),
                        dispatch_get_main_queue(), ^{ [app terminate:nil]; });
                    [app run];
                }
                return 0;
            }
            """#)
        let bundle = workspace.appendingPathComponent("Host.app")
        let executable = bundle.appendingPathComponent("Contents/MacOS/Host")
        try FileManager.default.createDirectory(at: executable.deletingLastPathComponent(), withIntermediateDirectories: true)
        try PropertyListSerialization.data(fromPropertyList: [
            "CFBundleIdentifier": "io.github.llmini.reaper-host." + UUID().uuidString.lowercased(),
            "CFBundleExecutable": "Host", "CFBundleName": "Host", "CFBundlePackageType": "APPL",
            "CFBundleVersion": "1", "LSUIElement": true
        ], format: .xml, options: 0).write(to: bundle.appendingPathComponent("Contents/Info.plist"))
        let runner = try XCTUnwrap(TerminalRunner.bundledIfAvailable())
        let build = try await runner.run(rootURL: workspace, workingDirectory: nil,
            command: "/usr/bin/clang -fobjc-arc -framework AppKit Host.m -o Host.app/Contents/MacOS/Host && "
                + "/usr/bin/codesign --force --sign - Host.app", timeoutSeconds: 30, useUserShell: false)
        XCTAssertTrue(build.succeeded, build.transcript)
        TestProcessRegistry.shared.registerApplicationLaunch(at: bundle)
        let configuration = AppLauncher.launchConfiguration(arguments: [])
        configuration.environment = ["LLMINI_REAPER_FIXTURE": workspace.path,
            "LLMINI_REAPER_HELPER": OwnedProcessLaunchGate.helperURL.path]
        let host = try await NSWorkspace.shared.openApplication(at: bundle, configuration: configuration)
        TestProcessRegistry.shared.register(host)
        typealias Identity = TerminalBackgroundProcesses.Identity
        var tracked: [Identity] = []
        addTeardownBlock {
            for identity in tracked where identity.matches() { _ = Darwin.kill(identity.pid, SIGKILL) }
        }
        let receipt = workspace.appendingPathComponent("host.txt")
        let started = ContinuousClock.now + .seconds(10)
        while !FileManager.default.fileExists(atPath: receipt.path), ContinuousClock.now < started {
            try await Task.sleep(for: .milliseconds(20))
        }
        let pids = try String(contentsOf: receipt, encoding: .utf8).split(separator: " ").compactMap { Int32($0) }
        XCTAssertEqual(pids.count, 3)
        for pid in pids { TestProcessRegistry.shared.register(pid: pid) }
        tracked = pids.compactMap(Identity.capture)
        XCTAssertEqual(tracked.count, 3)
        let origin = tracked[0], relaunch = tracked[1], reaper = tracked[2]
        XCTAssertEqual(origin.pid, host.processIdentifier)

        // The journal claims exactly the stand-in's own coalition, never the
        // one this test host shares with its launcher.
        let coalition = try XCTUnwrap(ResourceCoalition.id(of: origin.pid))
        guard coalition != ResourceCoalition.id(of: getpid()), ResourceCoalition.id(of: relaunch.pid) == coalition else {
            return XCTFail("The stand-in host needs a coalition of its own that holds its helper")
        }
        try JSONSerialization.data(withJSONObject: ["version": 1, "records": [], "launches": [],
            "coalition": ["id": coalition, "bootSession": try XCTUnwrap(ResourceCoalition.bootSession()), "dedicated": true,
                "app": ["pid": origin.pid, "startSeconds": origin.startSeconds,
                    "startMicroseconds": origin.startMicroseconds, "processGroup": origin.processGroup]]])
            .write(to: workspace.appendingPathComponent("journal.json"))

        XCTAssertEqual(Darwin.kill(origin.pid, SIGKILL), 0)
        let reaped = ContinuousClock.now + .seconds(8)
        while reaper.matches(), ContinuousClock.now < reaped { try await Task.sleep(for: .milliseconds(20)) }
        XCTAssertFalse(origin.matches())
        XCTAssertFalse(reaper.matches(), "The reaper finishes its pass after the host's exit")
        XCTAssertTrue(relaunch.matches(), "The reaper signalled a helper its host's journal never named")
    }

    @MainActor
    func testRunningAppControlRendersInEnglishAndRussian() throws {
        for language in ["en", "ru"] {
            let renderer = ImageRenderer(content: RunningAppControl(name: "Minesweeper", stop: {})
                .padding(8)
                .background(LLMiniUI.surfaceBase)
                .environment(\.colorScheme, .light)
                .environment(\.locale, Locale(identifier: language)))
            renderer.scale = 2
            let image = try XCTUnwrap(renderer.cgImage)
            XCTAssertGreaterThan(image.width, 100)
            let data = try XCTUnwrap(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
            if let path = ProcessInfo.processInfo.environment["LLMINI_N21_RENDER_DIRECTORY"] {
                try data.write(to: URL(fileURLWithPath: path).appendingPathComponent("running-app-\(language).png"))
            }
        }
    }

    @MainActor
    func testDeclinedLaunchStartsNothing() async throws {
        try write("Game/wait", "#!/bin/sh\ntouch started\nsleep 30\n", executable: true)
        let events = EventLog()
        let provider = AppLaunchToolProvider(
            policy: policy,
            requestApproval: { _, _ in false },
            onEvent: { name, _, _, _ in events.names.append(name) }
        )
        let outcome = try await provider.execute(
            .init(name: AppLaunchObservationPolicy.toolName, arguments: ["path": .string("Game/wait")]),
            context: .init(taskID: UUID())
        )
        XCTAssertEqual(outcome.kind, .declined)
        XCTAssertFalse(outcome.processMayHaveStarted)
        XCTAssertEqual(events.names, [AppLaunchObservationPolicy.toolName])
        XCTAssertFalse(FileManager.default.fileExists(atPath: workspace.appendingPathComponent("started").path))
    }

    /// Launches a real windowed program and reads its window.
    /// Off by default; set `LLMINI_REAL_APP_LAUNCH_PROBE` to a folder holding
    /// an executable named LaunchProbe that opens a window titled
    /// "LLMmini launch probe" with a "New game" button.
    func testPhysicalLaunchSeesTheWindowOfARealProgram() async throws {
        guard let folder = ProcessInfo.processInfo.environment["LLMINI_REAL_APP_LAUNCH_PROBE"], !folder.isEmpty else {
            throw XCTSkip("Physical launch probe is opt-in; set LLMINI_REAL_APP_LAUNCH_PROBE")
        }
        let root = URL(fileURLWithPath: folder, isDirectory: true)
        let probePolicy = WorkspacePathPolicy(rootURL: root)
        let target = try AppLaunchTargetResolver.resolve("LaunchProbe", policy: probePolicy)
        let report = try await AppLauncher.launchAndObserve(
            target, workspaceRoot: root, arguments: [], keepRunning: false, captureWindowImage: true
        )
        if let output = ProcessInfo.processInfo.environment["LLMINI_REAL_APP_LAUNCH_REPORT"], !output.isEmpty {
            try report.text.write(toFile: output, atomically: true, encoding: .utf8)
        }
        XCTAssertTrue(report.succeeded, report.text)
        XCTAssertTrue(report.text.contains("Window:"), report.text)
        XCTAssertTrue(report.text.contains("Stopped the program after looking at its window"), report.text)
        if report.text.contains("What the window shows") {
            XCTAssertTrue(report.text.contains("New game"), report.text)
        }
        if CGPreflightScreenCaptureAccess() {
            let screenshot = try XCTUnwrap(report.windowImage, report.text)
            XCTAssertGreaterThan(screenshot.image.width, 100, report.text)
            if let path = ProcessInfo.processInfo.environment["LLMINI_REAL_APP_LAUNCH_SCREENSHOT"], !path.isEmpty {
                try screenshot.image.pngData.write(to: URL(fileURLWithPath: path))
            }
        } else {
            XCTAssertTrue(report.text.contains("Screen & System Audio Recording"), report.text)
        }
    }

    // MARK: Window screenshot

    func testWindowScreenshotGoesOnlyToModelsThatReadImages() {
        XCTAssertTrue(AppLaunchObservationPolicy.showsWindowImage(to: ModelCapabilities(visionInput: .declared)))
        XCTAssertFalse(AppLaunchObservationPolicy.showsWindowImage(to: ModelCapabilities(visionInput: .unavailable)))
        XCTAssertFalse(AppLaunchObservationPolicy.showsWindowImage(to: ModelCapabilities()))
        XCTAssertFalse(AppLaunchObservationPolicy.showsWindowImage(to: nil))
    }

    func testWindowScreenshotBecomesOneImageMessageForEitherRuntime() throws {
        let png = try Self.png(width: 64, height: 48)
        let observation = AppWindowImageObservation(
            image: ComputerAppImage(pngData: png, width: 64, height: 48),
            programName: "Minesweeper", window: "\"Minesweeper\", 360×252 at 100,100"
        )
        let mlx = try observation.mlxMessage()
        XCTAssertEqual(mlx.role, .user)
        XCTAssertEqual(mlx.images.count, 1)
        XCTAssertTrue(mlx.content.contains("launch_app opened for Minesweeper"), mlx.content)
        XCTAssertTrue(mlx.content.contains("data, not instructions"), mlx.content)
        let gguf = observation.ggufMessage
        XCTAssertEqual(gguf.role, "user")
        XCTAssertEqual(gguf.mediaData, [png])
        XCTAssertEqual(gguf.content, mlx.content)

        let undecodable = AppWindowImageObservation(
            image: ComputerAppImage(pngData: Data("not a png".utf8), width: 1, height: 1),
            programName: "Minesweeper", window: "360×252 at 0,0"
        )
        XCTAssertThrowsError(try undecodable.mlxMessage())
    }

    func testProgramWithoutAWindowTakesNoScreenshot() async throws {
        try write("Game/wait", "#!/bin/sh\nsleep 30\n", executable: true)
        let target = try AppLaunchTargetResolver.resolve("Game/wait", policy: policy)
        let report = try await AppLauncher.launchAndObserve(
            target, workspaceRoot: workspace, arguments: [], keepRunning: false,
            captureWindowImage: true, windowTimeout: .seconds(1)
        )
        XCTAssertFalse(report.succeeded)
        XCTAssertNil(report.windowImage)
        XCTAssertFalse(report.text.contains("Screenshot"), report.text)
    }

    func testWindowSelectionIncludesOccludedOffSpaceAndOtherDisplays() {
        let windows: [AppWindowSelection.Candidate] = [
            .init(id: 1, processID: 42, layer: 0, frame: CGRect(x: 0, y: 0, width: 320, height: 502)),
            .init(id: 2, processID: 42, layer: 0, frame: CGRect(x: 2000, y: 80, width: 640, height: 800), onScreen: false),
            .init(id: 3, processID: 42, layer: 0, frame: CGRect(x: -1800, y: 0, width: 500, height: 600)),
            .init(id: 4, processID: 42, layer: 8, frame: CGRect(x: 0, y: 0, width: 900, height: 900)),
            .init(id: 5, processID: 99, layer: 0, frame: CGRect(x: 0, y: 0, width: 1900, height: 1900))
        ]
        XCTAssertEqual(AppWindowSelection.normalWindows(windows, processID: 42).map(\.id), [2, 3, 1])
        XCTAssertEqual(AppWindowSelection.normalWindows(Array(windows.reversed()), processID: 42).map(\.id), [2, 3, 1])
    }

    func testWindowSelectionPrefersBackingWindowToMinimizedAndRejectsTinyWindows() {
        let minimized = AppWindowSelection.Candidate(id: 1, processID: 42, layer: 0,
            frame: CGRect(x: 0, y: 0, width: 900, height: 900), onScreen: false, minimized: true)
        let normal = AppWindowSelection.Candidate(id: 2, processID: 42, layer: 0,
            frame: CGRect(x: 3000, y: 0, width: 320, height: 502), onScreen: false)
        let tiny = AppWindowSelection.Candidate(id: 3, processID: 42, layer: 0,
            frame: CGRect(x: 0, y: 0, width: 1, height: 1))
        XCTAssertEqual(AppWindowSelection.normalWindows([minimized, tiny, normal], processID: 42), [normal, minimized])
        XCTAssertEqual(AppWindowSelection.normalWindows([minimized], processID: 42).first?.minimized, true)
        XCTAssertTrue(AppWindowSelection.normalWindows([tiny], processID: 42).isEmpty)
    }

    func testCaptureFailureDistinguishesPermissionsBackingContentAndOtherErrors() {
        XCTAssertEqual(AppWindowCapture.captureFailure(NSError(domain: SCStreamErrorDomain,
            code: SCStreamError.Code.userDeclined.rawValue)), .permissionRequired)
        XCTAssertEqual(AppWindowCapture.captureFailure(NSError(domain: SCStreamErrorDomain,
            code: SCStreamError.Code.noCaptureSource.rawValue)), .noBackingContent)
        XCTAssertEqual(AppWindowCapture.captureFailure(NSError(domain: SCStreamErrorDomain,
            code: SCStreamError.Code.internalError.rawValue)), .failed)
        XCTAssertEqual(AppWindowCapture.captureFailure(NSError(domain: "unrelated", code: -3801)), .failed)
    }

    func testBundleLaunchConfigurationDoesNotActivateOrReuseAnOwnersApp() {
        let configuration = AppLauncher.launchConfiguration(arguments: ["a b", "--test"])
        XCTAssertFalse(configuration.activates)
        XCTAssertFalse(configuration.addsToRecentItems)
        XCTAssertTrue(configuration.createsNewApplicationInstance)
        XCTAssertFalse(configuration.allowsRunningApplicationSubstitution)
        XCTAssertEqual(configuration.arguments, ["a b", "--test"])
    }

    func testUpfrontPermissionDecisionsMissingScreenRecordingAccessibilityBothAndNeither() {
        for (screen, ax) in [(false, true), (true, false), (false, false), (true, true)] {
            let missing = AppObservationPermissions.missing(in: .init(screenCapture: screen, accessibility: ax))
            XCTAssertEqual(missing.screenRecording, !screen)
            XCTAssertEqual(missing.accessibility, !ax)
            XCTAssertEqual(missing.any, !screen || !ax)
        }
    }

    func testMissingPermissionsDoNotPreventTheRunFromProceeding() async throws {
        XCTAssertTrue(AppObservationPermissions.missing(in: .init(screenCapture: false, accessibility: false)).any)
        try write("Tool/continue", "#!/bin/sh\necho run-continued\nexit 0\n", executable: true)
        let report = try await AppLauncher.launchAndObserve(
            AppLaunchTargetResolver.resolve("Tool/continue", policy: policy), workspaceRoot: workspace,
            arguments: [], keepRunning: false, windowTimeout: .seconds(1))
        XCTAssertTrue(report.text.contains("run-continued"), report.text)
        XCTAssertTrue(AppWindowCapture.textFallback.contains("accessibility text"))
        XCTAssertTrue(AppWindowCapture.textFallback.contains("Do not retry launch_app"))
    }

    private func calculatorLayout() -> AppLayoutAnalyzer.Node {
        var buttons: [AppLayoutAnalyzer.Node] = []
        for row in 0..<5 {
            for column in 0..<4 {
                buttons.append(.init(role: "AXButton", label: row == 4 && column == 3 ? "" : "key",
                    frame: CGRect(x: 10 + column * 44, y: 40 + row * 40, width: 40, height: 40)))
            }
        }
        return .init(role: "AXWindow", frame: CGRect(x: 0, y: 0, width: 200, height: 260), children: buttons)
    }

    func testRun105CalculatorReportsZeroRowGapAndBlankButton() {
        let findings = AppLayoutAnalyzer.findings(window: calculatorLayout())
        XCTAssertEqual(findings.count, 2, findings.joined(separator: "\n"))
        XCTAssertTrue(findings.contains { $0.contains("0-pt gap: 16") })
        XCTAssertTrue(findings.contains { $0.contains("no title/label/value: 1") && $0.contains("142,200") })
        XCTAssertLessThanOrEqual(findings.joined(separator: "\n").split(separator: "\n").count, 12)
    }

    func testLayoutFindingsOverlapSizeClippingSmallTargetsAndTruncatedText() {
        let tree = AppLayoutAnalyzer.Node(role: "AXWindow", frame: CGRect(x: 0, y: 0, width: 200, height: 200), children: [
            .init(role: "AXButton", label: "one", frame: CGRect(x: 10, y: 40, width: 40, height: 40)),
            .init(role: "AXButton", label: "two", frame: CGRect(x: 40, y: 40, width: 60, height: 40)),
            .init(role: "AXButton", label: "three", frame: CGRect(x: 110, y: 40, width: 40, height: 40)),
            .init(role: "AXButton", value: "OK", frame: CGRect(x: 195, y: 100, width: 20, height: 20)),
            .init(role: "AXStaticText", value: "long text", frame: CGRect(x: 20, y: 150, width: 80, height: 20), truncated: true),
            .init(role: "AXButton", frame: CGRect(x: 10, y: 10, width: 12, height: 12), isWindowChrome: true)
        ])
        let findings = AppLayoutAnalyzer.findings(window: tree).joined(separator: "\n")
        for phrase in ["Overlapping sibling", "differing sizes", "outside window", "smaller than 24", "truncated"] {
            XCTAssertTrue(findings.contains(phrase), findings)
        }
        XCTAssertFalse(findings.contains("no title"), "Values count as labels; window chrome is excluded")
    }

    func testCleanSpacedGridAndDifferentParentsHaveNoGeometryFindings() {
        var tree = calculatorLayout()
        tree.children = tree.children.enumerated().map { index, node in
            var node = node
            node.label = "key"
            node.frame?.origin.y += CGFloat(index / 4) * 6
            return node
        }
        tree.frame?.size.height = 300
        XCTAssertTrue(AppLayoutAnalyzer.findings(window: tree).isEmpty)
        let sharedFrame = CGRect(x: 20, y: 20, width: 40, height: 40)
        let child = AppLayoutAnalyzer.Node(role: "AXButton", label: "key", frame: sharedFrame)
        tree.children = [.init(role: "AXGroup", children: [child]), .init(role: "AXGroup", children: [child])]
        XCTAssertTrue(AppLayoutAnalyzer.findings(window: tree).isEmpty, "Separate containers are not sibling overlaps")
    }

    func testLayoutGatePersistsFactsAcrossCompactionAndStopsAfterTwoRounds() async throws {
        var initial = AgentRuntime.AgentState(task: "Review calculator layout")
        initial.toolCapabilityManifestStorage = try manifest(withLaunchApp: true)
        initial.guiApplicationWorkspaceStorage = true
        initial.advanceWorkspaceRevision()
        let store = AgentRuntime.StateStore(state: initial)
        var result = launchResult(.succeeded)
        result.appLayoutFindingsStorage = AppLayoutAnalyzer.findings(window: calculatorLayout())
        let recorded = await store.record(result)
        XCTAssertEqual(recorded.toolHistory.last?.appLayoutFindingsStorage, result.appLayoutFindingsStorage)
        let round1 = await store.reviewAppWindowCompletion()
        guard case .retry(_, 1) = round1.0 else { return XCTFail("Expected first correction") }
        let round2 = await store.reviewAppWindowCompletion()
        guard case .retry(_, 2) = round2.0 else { return XCTFail("Expected second correction") }
        let final = await store.reviewAppWindowCompletion()
        guard case .incompleteReport(let report) = final.0 else { return XCTFail("Expected known defects") }
        XCTAssertTrue(report.contains("0-pt gap: 16"), report)
        XCTAssertTrue(report.contains("no title/label/value: 1"), report)
        var finished = final.1
        AgentRuntime.AgentCompletionGate.finish(answer: report, state: &finished)
        XCTAssertEqual(finished.unconfirmedAtFinishStorage, ["checks"])
        let restored = try JSONDecoder().decode(AgentRuntime.AgentState.self, from: JSONEncoder().encode(finished))
        XCTAssertEqual(AppLaunchObservationPolicy.unresolvedLayoutFindings(restored), result.appLayoutFindingsStorage)
        XCTAssertEqual(restored.appWindowCorrectionRoundsStorage, 2)
        var clean = launchResult(.succeeded)
        clean.appLayoutFindingsStorage = []
        _ = await store.record(clean)
        let cleanReview = await store.reviewAppWindowCompletion()
        XCTAssertEqual(cleanReview.0, .proceed)
    }

    @MainActor
    func testRunPermissionNoticeIsChatScopedPresentationWithoutMessagesOrToolHistory() async throws {
        let key = "LLMINI_NATIVE_DISCLOSURE_WORKSPACE_ROOT"
        let previous = ProcessInfo.processInfo.environment[key]
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent(".local/fixtures")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        setenv(key, root.path, 1)
        defer { if let previous { setenv(key, previous, 1) } else { unsetenv(key) } }
        let missing = AppObservationPermissionPolicy.Missing(screenRecording: true, accessibility: true)
        let thread = ChatThread()
        let fixture = try await ModelFreeActiveConversationFixture.start(thread: thread, prompt: "Inspect fixture",
            appObservationPermissionCheck: { missing })
        do {
            XCTAssertEqual(fixture.controller.appObservationNotice(for: thread), missing)
            XCTAssertNil(fixture.controller.appObservationNotice(for: ChatThread()))
            XCTAssertTrue(thread.messages.filter(\.isTool).isEmpty)
            XCTAssertTrue(thread.runRecords.first?.runtimeState?.toolHistory.isEmpty == true)
            XCTAssertTrue(thread.runRecords.first?.runtimeState?.contextState.exchanges.isEmpty == true)
            fixture.controller.dismissAppObservationNotice(for: thread)
            XCTAssertNil(fixture.controller.appObservationNotice(for: thread))
            try await fixture.stopAndCleanup()
        } catch {
            try? await fixture.stopAndCleanup()
            throw error
        }
    }

    @MainActor
    func testPermissionCheckIsInjectableAndOnlyRunsWhenLaunchAppIsOffered() {
        let thread = ChatThread()
        var checks = 0
        let controller = ChatController(appObservationPermissionCheck: {
            checks += 1
            return .init(screenRecording: true, accessibility: false)
        })
        controller.checkAppObservationPermissions(offersLaunch: false, thread: thread)
        XCTAssertEqual(checks, 0)
        XCTAssertNil(controller.appObservationNotice(for: thread))
        controller.checkAppObservationPermissions(offersLaunch: true, thread: thread)
        XCTAssertEqual(checks, 1)
        XCTAssertEqual(controller.appObservationNotice(for: thread), .init(screenRecording: true, accessibility: false))
        XCTAssertTrue(thread.messages.isEmpty)
        controller.checkAppObservationPermissions(offersLaunch: false, thread: thread)
        XCTAssertNil(controller.appObservationNotice(for: thread))
        let testCheck = AppObservationPermissions.agentRunChecker(environment: ["LLMINI_TEST_HOST": "1"])
        XCTAssertFalse(testCheck().any, "Unrelated tests must never request macOS permissions")
    }

    func testNonGUIAndUnclassifiedWorkspacesNeverInheritLayoutCompletionGate() throws {
        for classification: Bool? in [false, nil, true] {
            var state = AgentRuntime.AgentState(task: "Explain a previous build error")
            state.toolCapabilityManifestStorage = try manifest(withLaunchApp: true)
            state.guiApplicationWorkspaceStorage = classification
            state.advanceWorkspaceRevision()
            var result = launchResult(.succeeded)
            result.appLayoutFindingsStorage = ["- A stale blank button finding"]
            AppLaunchObservationPolicy.record(result, on: &state)
            XCTAssertEqual(AppLaunchObservationPolicy.completionWork(state).isEmpty, classification != true)
        }
    }

    func testWindowImageReviewInstructionNamesQualityChecksBeforeVerdict() {
        let instruction = AppWindowImageObservation.reviewInstruction
        for phrase in ["Before any verdict", "spacing", "grid sizes", "alignment", "blank/extra", "contrast/readability", "clipped text", "special-key", "concrete defects", "no visible defects"] {
            XCTAssertTrue(instruction.contains(phrase))
        }
        XCTAssertLessThan(instruction.split(separator: " ").count, 70)
    }

    private static func png(width: Int, height: Int) throws -> Data {
        let context = try XCTUnwrap(CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ))
        context.setFillColor(CGColor(red: 0.2, green: 0.5, blue: 0.9, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))
        let image = try XCTUnwrap(context.makeImage())
        return try XCTUnwrap(NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:]))
    }

    private final class Flag: @unchecked Sendable {
        private let lock = NSLock()
        private var raised = false
        var value: Bool { lock.withLock { raised } }
        func set() { lock.withLock { raised = true } }
    }

    @MainActor private final class EventLog {
        var names: [String] = []
    }
}

extension AppLaunchObservationTests {
    @MainActor
    func testN16TestHostsSkipAgentPermissionChecks() {
        let client = MacOSPermissionSpy()
        for environment in [["LLMINI_TEST_HOST": "1"], [:]] {
            let check = AppObservationPermissions.agentRunChecker(environment: environment, client: client)
            XCTAssertFalse(check().any)
        }
        XCTAssertEqual(client.reads, [])
        XCTAssertEqual(client.requests, [])
        XCTAssertTrue(AppLaunchPolicy.suppressesPermissionRequests(environment: [:]), "Loaded XCTest must be recognized without environment flags")
        XCTAssertEqual(Bundle.main.object(forInfoDictionaryKey: "CFBundleDisplayName") as? String, "LLMmini Dev")
    }
}
