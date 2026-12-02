import Foundation
import MLXLMCommon
import XCTest
@testable import LLMini

/// Command failures that explain themselves: a missing path names
/// the real file, a package folder stands for its manifest, a shell string is
/// refused as a script path, and list_files says which build folders it skips.
final class CommandFailureHintsTests: XCTestCase {
    private var root: URL!

    override func setUpWithError() throws {
        root = TestFixtureDirectory.root
            .appendingPathComponent("LLMini-CommandHints-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try? FileManager.default.removeItem(at: root)
    }

    private var policy: WorkspacePathPolicy { WorkspacePathPolicy(rootURL: root) }

    private func write(_ relativePath: String, _ contents: String = "") throws {
        let url = root.appendingPathComponent(relativePath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try contents.write(to: url, atomically: true, encoding: .utf8)
    }

    func testMissingPathsAreReadFromShellErrors() {
        let log = """
            Building Swift package in release configuration...
            Build complete! (0.31s)
            [stderr]
            cp: build/release/hello: No such file or directory
            ls: /private/tmp/outside: No such file or directory
            cat: 'notes and ideas.txt': No such file or directory
            cp: build/release/hello: No such file or directory
            """
        XCTAssertEqual(CommandFailureHints.missingPaths(in: log), ["build/release/hello"])
    }

    func testHintNamesTheRealSwiftProduct() throws {
        try write("Package.swift", "// swift-tools-version: 5.9")
        try write(".build/arm64-apple-macosx/release/hello", "binary")
        try FileManager.default.createSymbolicLink(
            atPath: root.appendingPathComponent(".build/release").path,
            withDestinationPath: "arm64-apple-macosx/release"
        )
        let hint = try XCTUnwrap(CommandFailureHints.missingPathHint(
            in: "cp: build/release/hello: No such file or directory", policy: policy
        ))
        XCTAssertTrue(hint.contains("build/release/hello does not exist"), hint)
        XCTAssertTrue(hint.contains(".build/arm64-apple-macosx/release/hello"), hint)
        XCTAssertNil(CommandFailureHints.missingPathHint(in: "cp: dist/other: No such file or directory", policy: policy))
        XCTAssertNil(CommandFailureHints.missingPathHint(in: "Build complete!", policy: policy))
    }

    func testPackageFolderStandsForItsManifest() throws {
        try write("Package.swift")
        try write("Tools/Counter/Package.swift")
        XCTAssertEqual(SwiftPackageManifestPath.manifest(forFolder: ".", policy: policy), "Package.swift")
        XCTAssertEqual(SwiftPackageManifestPath.manifest(forFolder: "", policy: policy), "Package.swift")
        XCTAssertEqual(SwiftPackageManifestPath.manifest(forFolder: "Tools/Counter", policy: policy), "Tools/Counter/Package.swift")
        XCTAssertEqual(SwiftPackageManifestPath.manifest(forFolder: "Tools/Counter/", policy: policy), "Tools/Counter/Package.swift")
        XCTAssertNil(SwiftPackageManifestPath.manifest(forFolder: "Tools", policy: policy))
    }

    @MainActor
    func testSwiftCommandWithThePackageFolderAsksAboutTheManifest() async throws {
        try write("Package.swift", "// swift-tools-version: 5.9")
        var approvalDetail = ""
        let toolbox = WorkspaceCommandToolbox(
            policy: policy,
            runner: WorkspaceCommandRunner(helperURL: root.appendingPathComponent("never-launched")),
            requestApproval: { _, detail in
                approvalDetail = detail
                return false
            },
            onEvent: { _, _, _, _ in }
        )
        let outcome = try await toolbox.typedDispatch(arguments: [
            "kind": .string("swift"), "path": .string("."),
            "action": .string("build"), "configuration": .string("debug"),
        ])
        XCTAssertEqual(outcome.kind, .declined, outcome.payload)
        XCTAssertTrue(approvalDetail.contains("swift build · Package.swift"), approvalDetail)
    }

    @MainActor
    func testShellCommandStringIsNotAScriptPath() async throws {
        var approvals = 0
        let toolbox = WorkspaceCommandToolbox(
            policy: policy,
            runner: WorkspaceCommandRunner(helperURL: root.appendingPathComponent("never-launched")),
            requestApproval: { _, _ in
                approvals += 1
                return true
            },
            onEvent: { _, _, _, _ in }
        )
        for command in ["ls -la build", "pwd"] {
            let outcome = try await toolbox.typedDispatch(arguments: [
                "kind": .string("script"), "path": .string(command),
            ])
            XCTAssertEqual(outcome.kind, .failed, command)
            XCTAssertFalse(outcome.processMayHaveStarted, command)
            XCTAssertTrue(outcome.payload.contains("does not run shell command strings"), outcome.payload)
        }
        XCTAssertEqual(approvals, 0, "A refused script path never asks the owner")
    }

    @MainActor
    func testListFilesNamesTheBuildFoldersItSkips() async throws {
        try write("Package.swift")
        try write("Sources/hello/main.swift", "print(1)")
        try write(".build/arm64-apple-macosx/release/hello", "binary")
        try write(".llmini-build/cache/file", "x")
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let listing = try await toolbox.dispatch(name: "list_files", arguments: [:])
        XCTAssertTrue(listing.contains("Package.swift"), listing)
        XCTAssertTrue(listing.contains("Not listed (build output): .build/"), listing)
        XCTAssertTrue(listing.contains("contents not inspected"), listing)
        XCTAssertTrue(listing.contains("if built, Swift package products"), listing)
        XCTAssertTrue(listing.contains(".build/out/Products/<Debug|Release>/"), listing)
        XCTAssertTrue(listing.contains(".build/<triple>/<debug|release>/"), listing)
        XCTAssertFalse(listing.contains(".llmini-build"), listing)

        try FileManager.default.removeItem(at: root.appendingPathComponent(".build"))
        let clean = try await toolbox.dispatch(name: "list_files", arguments: [:])
        XCTAssertFalse(clean.contains("Not listed"), clean)
    }

    @MainActor
    func testListFilesBuildOnlyDirectoryKeepsExplicitEmptyResultInUI() async throws {
        var approvals = 0
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in
            approvals += 1
            return false
        }, onEvent: { _, _, _, _ in })
        let empty = try await toolbox.dispatch(name: "list_files", arguments: [:])
        XCTAssertEqual(empty, "(empty)")

        // A remaining build cache does not establish a source project or an
        // executable. Its omission note must not replace the actual listing.
        try write(".build/cache/state", "cached artifact")
        let listing = try await toolbox.dispatch(name: "list_files", arguments: ["depth": .int(3)])
        XCTAssertEqual(listing.components(separatedBy: "\n").first, "(empty)", listing)
        XCTAssertTrue(listing.contains("Not listed (build output): .build/"), listing)
        XCTAssertTrue(listing.contains("contents not inspected"), listing)
        XCTAssertFalse(listing.contains("Swift package products"), listing)
        XCTAssertFalse(listing.contains("arm64-apple-macosx"), listing)
        XCTAssertFalse(listing.contains("cache/state"), listing)
        XCTAssertTrue(ToolResultDisplay.listedEntries(listing).isEmpty)
        XCTAssertEqual(ToolResultDisplay.make(toolName: "list_files", content: listing, diff: nil).text,
                       "(empty)", "Removing the model-only hint must not leave the UI with no text")

        let read = try await toolbox.dispatch(name: "read_file", arguments: ["path": .string(".build/cache/state")])
        XCTAssertTrue(read.contains("cached artifact"), read)
        XCTAssertEqual(approvals, 0)
    }

    @MainActor
    func testListFilesBuildNotePreservesVisiblePagesAndExhaustedOffset() async throws {
        try write("a.txt", "first")
        try write("b.txt", "second")
        try write(".build/cache/state", "cached artifact")
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in false }, onEvent: { _, _, _, _ in })

        let first = try await toolbox.dispatch(name: "list_files", arguments: ["limit": .int(1)])
        XCTAssertEqual(ToolResultDisplay.listedEntries(first).map(String.init), ["a.txt"])
        XCTAssertTrue(first.contains("list truncated; call list_files with offset 1"), first)
        XCTAssertTrue(first.contains("Not listed (build output): .build/"), first)
        XCTAssertFalse(first.contains("(empty)"), first)

        let second = try await toolbox.dispatch(name: "list_files", arguments: ["offset": .int(1), "limit": .int(1)])
        XCTAssertEqual(second, "b.txt")
        let exhausted = try await toolbox.dispatch(name: "list_files", arguments: ["offset": .int(2), "limit": .int(1)])
        XCTAssertEqual(exhausted, "(empty)", "An exhausted page keeps the existing offset semantics")
    }

    func testManifestErrorsReplaceTheCompilerInvocation() {
        let transcript = """
            error: 'app': Invalid manifest (compiled with: ["/usr/bin/swiftc", "-vfsoverlay", "/tmp/vfs.yaml", "-package-description-version", "5.7.0"])
            /Users/example/app/Package.swift:7:10: error: type 'Array<Product>.ArrayLiteralElement' (aka 'Product') has no member 'app'
             5 |     products: [
            /Users/example/app/Package.swift:13:10: error: type 'Array<Target>.ArrayLiteralElement' (aka 'Target') has no member 'app'
            """
        let compact = ProjectCommandDiagnosticHints.compactingManifestInvocation(transcript)
        XCTAssertFalse(compact.contains("-vfsoverlay"), compact)
        XCTAssertTrue(compact.contains("Invalid manifest (compiler invocation omitted)"), compact)
        XCTAssertTrue(compact.contains("has no member 'app'"), compact)
        let hint = ProjectCommandDiagnosticHints.manifest(in: transcript)
        XCTAssertTrue(hint.contains("- Package.swift:7:10: error: type"), hint)
        XCTAssertTrue(hint.contains("- Package.swift:13:10: error: type"), hint)
        XCTAssertTrue(hint.contains(".executableTarget(name:"), hint)
        XCTAssertEqual(ProjectCommandDiagnosticHints.manifest(in: "Build complete!"), "")
    }

    func testSuccessfulSwiftBuildNamesItsExecutables() throws {
        let debug = ".llmini-build/SwiftPM/cache-v1-abc/arm64-apple-macosx/debug"
        try write("\(debug)/wordstat", "binary")
        try FileManager.default.setAttributes(
            [.posixPermissions: 0o755], ofItemAtPath: root.appendingPathComponent("\(debug)/wordstat").path
        )
        try write("\(debug)/description.json", "{}")
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("\(debug)/wordstat.build"), withIntermediateDirectories: true
        )
        let summary = SwiftBuildProductHints.summary(
            managedBuildDirectoryPath: ".llmini-build", configuration: "debug", transcript: "Build complete!", policy: policy
        )
        XCTAssertTrue(summary.contains("- \(debug)/wordstat\n"), summary)
        XCTAssertFalse(summary.contains("description.json"), summary)
        XCTAssertTrue(summary.contains("workspace_executable"), summary)
        XCTAssertTrue(summary.contains("launch_app"), summary)
    }

    func testSuccessfulManagedSwiftBuildUsesBothProductLayouts() throws {
        #if arch(arm64)
        let triple = "arm64-apple-macosx"
        #else
        let triple = "x86_64-apple-macosx"
        #endif
        let managed = "Game/.llmini-build"
        let cache = "\(managed)/SwiftPM/cache"
        let modern = "\(cache)/out/Products/Release/Game"
        let native = "\(cache)/\(triple)/release/GameCLI"
        let debug = "\(cache)/out/Products/Debug/DebugOnly"
        for product in [modern, native, debug] {
            try write(product, "fixture")
            try FileManager.default.setAttributes([.posixPermissions: 0o755],
                ofItemAtPath: root.appendingPathComponent(product).path)
        }
        try FileManager.default.createSymbolicLink(atPath: root.appendingPathComponent("\(managed)/SwiftPM/symlink").path,
            withDestinationPath: "cache")
        let summary = SwiftBuildProductHints.summary(managedBuildDirectoryPath: managed, configuration: "release",
            transcript: "Build complete!", policy: policy)
        XCTAssertTrue(summary.contains("- \(modern)\n- \(native)\n"), summary)
        XCTAssertFalse(summary.contains("DebugOnly"), summary)
        XCTAssertFalse(summary.contains("/symlink/"), summary)
    }

    func testBuildWithoutAnExecutableRepeatsProductWarnings() {
        let warned = SwiftBuildProductHints.summary(
            managedBuildDirectoryPath: ".llmini-build", configuration: "debug",
            transcript: "warning: 'cli': ignoring duplicate product 'wordstat' (executable)\nBuild complete!", policy: policy
        )
        XCTAssertTrue(warned.contains("linked no executable"), warned)
        XCTAssertTrue(warned.contains("ignoring duplicate product 'wordstat'"), warned)
        XCTAssertEqual(SwiftBuildProductHints.summary(
            managedBuildDirectoryPath: ".llmini-build", configuration: "debug", transcript: "Build complete!", policy: policy
        ), "", "A library build has nothing to report")
    }

    func testPolicyRefusalGuidesToPermissions() {
        XCTAssertEqual(AgentRuntime.ToolError.policyRejected("Blocked by the owner").recoveryGuidance, .permissionOrPolicy)
    }

    @MainActor
    func testSwiftCommandWithoutAPathUsesTheOnlyPackage() async throws {
        try write("Tools/Counter/Package.swift", "// swift-tools-version: 5.9")
        var approvalDetail = ""
        let toolbox = WorkspaceCommandToolbox(
            policy: policy,
            runner: WorkspaceCommandRunner(helperURL: root.appendingPathComponent("never-launched")),
            requestApproval: { _, detail in
                approvalDetail = detail
                return false
            },
            onEvent: { _, _, _, _ in }
        )
        let outcome = try await toolbox.typedDispatch(arguments: [
            "kind": .string("swift"), "action": .string("build"), "configuration": .string("debug"),
        ])
        XCTAssertEqual(outcome.kind, .declined, outcome.payload)
        XCTAssertTrue(approvalDetail.contains("swift build · Tools/Counter/Package.swift"), approvalDetail)
    }

    @MainActor
    func testSwiftFileWriteHasNoImplicitPackageLayoutAdvice() async throws {
        try write("Package.swift", "// swift-tools-version: 5.9\nimport PackageDescription\nlet package = Package(name: \"WordStat\", targets: [.target(name: \"WordStatLib\")])\n")
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let flat = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("WordStatLib.swift"), "content": .string("public struct Counter {}\n"),
        ])
        XCTAssertTrue(flat.hasPrefix("OK: wrote"), flat)
        XCTAssertFalse(flat.contains("is outside Sources/ and Tests/"), flat)
        let placed = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("Sources/WordStatLib/Counter.swift"), "content": .string("public struct Counter {}\n"),
        ])
        XCTAssertFalse(placed.contains("Note:"), placed)
        let manifest = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("Package.swift"),
            "content": .string("// swift-tools-version: 5.9\nimport PackageDescription\nlet package = Package(name: \"WordStat\", targets: [.target(name: \"WordStatLib\", path: \".\")])\n"),
        ])
        XCTAssertFalse(manifest.contains("Note:"), manifest)
        let custom = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("Other.swift"), "content": .string("struct Other {}\n"),
        ])
        XCTAssertFalse(custom.contains("Note:"), "A manifest with custom paths gets no layout rule: \(custom)")
    }

    @MainActor
    func testPlaceholderFileInAFolderPathIsExplained() async throws {
        try write("Source", "// Empty directory\n")
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let result = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("Source/WordStatLib.swift"), "content": .string("struct Lib {}\n"),
        ])
        XCTAssertTrue(result.contains("Not a directory"), result)
        XCTAssertTrue(result.contains("write_file creates missing folders itself"), result)
    }
}

/// Build 204: layout, test-file, script and allowlist feedback from A1's failed runs.
extension CommandFailureHintsTests {
    func testSwiftPMLayoutErrorsShowTheLayoutAndTheCurrentFiles() throws {
        try write("Package.swift", "// swift-tools-version: 5.9")
        try write("Sources/wordstat/wordstat.swift")
        try write("Sources/wordstat/wordstatTests.swift")
        try write("Tools/Other/Sources/Other/Other.swift")
        let transcript = "error: 'cli': Source files for target wordstatTests should be located under 'Tests/wordstatTests', or a custom sources path can be set with the 'path' property in Package.swift"
        let hint = ProjectCommandDiagnosticHints.layout(in: transcript, manifestPath: "Package.swift", policy: policy)
        XCTAssertTrue(hint.contains(".testTarget(name: \"<Library>Tests\""), hint)
        XCTAssertTrue(hint.contains("- Sources/wordstat/wordstatTests.swift"), hint)
        XCTAssertFalse(hint.contains("Tools/Other"), "Only the failing package's files are listed: \(hint)")
        XCTAssertEqual(ProjectCommandDiagnosticHints.layout(in: transcript, manifestPath: nil, policy: policy), "")
        XCTAssertEqual(ProjectCommandDiagnosticHints.layout(
            in: "Sources/wordstat/wordstat.swift:23:49: error: cannot convert value", manifestPath: "Package.swift", policy: policy
        ), "", "A compiler error in code is not a layout problem")
        for marker in [
            "error: 'cli': target 'wordstatTests' has overlapping sources: Sources/wordstat/wordstatTests.swift",
            "error: 'cli': executable product 'wordstat' expects target 'wordstatApp' to be executable; an executable target requires a 'main.swift' file",
            "Package.swift:13:19: error: extra argument 'main' in call",
        ] {
            XCTAssertFalse(ProjectCommandDiagnosticHints.layout(in: marker, manifestPath: "Package.swift", policy: policy).isEmpty, marker)
        }
        XCTAssertEqual(ProjectCommandDiagnosticHints.packageSwiftFiles(manifestPath: "Tools/Other/Package.swift", policy: policy),
                       ["Tools/Other/Sources/Other/Other.swift"])
    }

    func testEveryTargetWithoutItsFolderIsNamedAtOnce() throws {
        try write("Package.swift", "// swift-tools-version: 5.9\nimport PackageDescription\nlet package = Package(name: \"cli\", targets: [\n    .target(name: \"wordstatLibrary\"),\n    .executableTarget(name: \"wordstatApp\", dependencies: [\"wordstatLibrary\"]),\n    .testTarget(name: \"wordstatLibraryTests\", dependencies: [\"wordstatLibrary\"]),\n])\n")
        try write("Sources/wordstat/CountLogic.swift", "struct Counts {}")
        try write("Sources/wordstat-app/main.swift", "print(1)")
        try write("Tests/wordstatTests/CountTests.swift", "import XCTest")
        let transcript = "error: 'cli': Source files for target wordstatLibrary should be located under 'Sources/wordstatLibrary', or a custom sources path can be set with the 'path' property in Package.swift"
        let hint = ProjectCommandDiagnosticHints.layout(in: transcript, manifestPath: "Package.swift", policy: policy)
        XCTAssertTrue(hint.contains("- wordstatLibrary → Sources/wordstatLibrary/"), hint)
        XCTAssertTrue(hint.contains("- wordstatApp → Sources/wordstatApp/"), hint)
        XCTAssertTrue(hint.contains("- wordstatLibraryTests → Tests/wordstatLibraryTests/"), hint)
        XCTAssertTrue(hint.contains("- Sources/wordstat/\n"), hint)
        XCTAssertTrue(hint.contains("- Sources/wordstat-app/"), hint)
        XCTAssertTrue(hint.contains("- Tests/wordstatTests/"), hint)
        XCTAssertTrue(hint.contains("write_file creates missing folders"), hint)

        try write("Sources/wordstatLibrary/CountLogic.swift", "struct Counts {}")
        try write("Sources/wordstatApp/main.swift", "print(1)")
        try write("Tests/wordstatLibraryTests/CountTests.swift", "import XCTest")
        XCTAssertEqual(ProjectCommandDiagnosticHints.targetFolders(manifestPath: "Package.swift", policy: policy), "",
                       "No target list once every target has its folder")
    }

    func testManifestTargetsAreReadWithTheirKindAndCustomPath() {
        let targets = ProjectCommandDiagnosticHints.manifestTargets("targets: [\n.target(name: \"Core\", resources: [.process(\"Data\")]),\n.executableTarget(name: \"tool\", dependencies: [\"Core\"], path: \"Tool\"),\n.testTarget(name: \"CoreTests\", dependencies: [\"Core\"]),\n]")
        XCTAssertEqual(targets, [
            .init(name: "Core", isTest: false, hasCustomPath: false),
            .init(name: "tool", isTest: false, hasCustomPath: true),
            .init(name: "CoreTests", isTest: true, hasCustomPath: false),
        ])
    }

    func testConditionalBindingOfANonOptionalValueExplainsTheFix() {
        let hint = ProjectCommandDiagnosticHints.swiftCompiler(
            in: "Sources/wordstatApp/main.swift:5:11: error: initializer for conditional binding must have Optional type, not 'URL'"
        )
        XCTAssertTrue(hint.contains("URL is not optional here"), hint)
        let arrays = ProjectCommandDiagnosticHints.swiftCompiler(
            in: "error: initializer for conditional binding must have Optional type, not '[String]'"
        )
        XCTAssertFalse(arrays.contains("is not optional here"), arrays)
        XCTAssertTrue(arrays.contains("never optional"), arrays)
    }

    func testProductsInTargetsAndTargetsInProductsSayWhereTheyBelong() {
        let library = "error: 'cli': Invalid manifest (compiler invocation omitted)\n/tmp/cli/Package.swift:15:10: error: type 'Array<Target>.ArrayLiteralElement' (aka 'Target') has no member 'library'"
        let hint = ProjectCommandDiagnosticHints.manifest(in: library)
        XCTAssertTrue(hint.contains("they go in `products:`"), hint)
        XCTAssertTrue(hint.contains(".target(name: \"WordStatCore\")"), hint)
        let target = "error: 'cli': Invalid manifest (compiler invocation omitted)\n/tmp/cli/Package.swift:7:10: error: type 'Array<Product>.ArrayLiteralElement' (aka 'Product') has no member 'executableTarget'"
        XCTAssertTrue(ProjectCommandDiagnosticHints.manifest(in: target).contains("go in `targets:`"))
        let app = "error: 'app': Invalid manifest (compiler invocation omitted)\n/tmp/app/Package.swift:9:10: error: type 'Product' has no member 'app'"
        XCTAssertFalse(ProjectCommandDiagnosticHints.manifest(in: app).contains("they go in `products:`"))
    }

    func testRewritingAFileWithItsOwnContentSaysNothingChanged() async throws {
        let manifest = "// swift-tools-version: 5.9\nimport PackageDescription\n"
        try write("Package.swift", manifest)
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let same = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("Package.swift"), "content": .string(manifest),
        ])
        XCTAssertTrue(same.hasPrefix("No change: the file already has exactly this content"), same)
        let changed = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("Package.swift"), "content": .string(manifest + "// changed\n"),
        ])
        XCTAssertTrue(changed.hasPrefix("OK: wrote"), changed)
    }

    func testManifestShapeErrorsSuggestAManifestForTheFoldersOnDisk() throws {
        try write("Package.swift", "// swift-tools-version: 5.9\nimport PackageDescription\nlet package = Package(name: \"Wordstat\", targets: [.libraryTarget(name: \"wordstat-counting\")])\n")
        try write("Sources/wordstat-counting/TextStatistics.swift", "public struct TextStatistics {}")
        try write("Sources/wordstat/main.swift", "import wordstat_counting\nprint(1)")
        try write("Tests/wordstat-countingTests/TextStatisticsTests.swift", "import XCTest")
        let transcript = "error: 'cli': Invalid manifest (compiler invocation omitted)\n/tmp/cli/Package.swift:3:62: error: type 'Array<Target>.ArrayLiteralElement' (aka 'Target') has no member 'libraryTarget'"
        let hint = ProjectCommandDiagnosticHints.suggestedManifest(in: transcript, manifestPath: "Package.swift", policy: policy)
        XCTAssertTrue(hint.contains("name: \"Wordstat\","), hint)
        XCTAssertTrue(hint.contains(".target(name: \"wordstat-counting\"),"), hint)
        XCTAssertTrue(hint.contains(".executableTarget(name: \"wordstat\", dependencies: [\"wordstat-counting\"]),"), hint)
        XCTAssertTrue(hint.contains(".testTarget(name: \"wordstat-countingTests\", dependencies: [\"wordstat-counting\"]),"), hint)
        XCTAssertFalse(hint.contains("platforms"), hint)

        XCTAssertEqual(ProjectCommandDiagnosticHints.suggestedManifest(
            in: "Sources/wordstat/main.swift:1:1: error: cannot find 'x' in scope", manifestPath: "Package.swift", policy: policy
        ), "", "A compiler error in code keeps the manifest")
        try write("Sources/Viewer/ViewerApp.swift", "import SwiftUI\n@main struct ViewerApp: App { var body: some Scene { WindowGroup { Text(\"x\") } } }")
        let app = ProjectCommandDiagnosticHints.suggestedManifest(in: transcript, manifestPath: "Package.swift", policy: policy)
        XCTAssertTrue(app.contains("platforms: [.macOS(.v14)],"), app)
        XCTAssertTrue(app.contains(".executableTarget(name: \"Viewer\", dependencies: [\"wordstat-counting\"]),"), app)
        try write("Package.swift", "// swift-tools-version: 5.9\nimport PackageDescription\nlet package = Package(name: \"W\", dependencies: [.package(url: \"https://example.com/x\", from: \"1.0.0\")], targets: [])\n")
        XCTAssertEqual(ProjectCommandDiagnosticHints.suggestedManifest(in: transcript, manifestPath: "Package.swift", policy: policy), "",
                       "Package dependencies need more than the folders say")
    }

    func testPartialManifestGuidancePreservesDeclaredFutureAppAndTestsAndCorrectsRelativeSources() throws {
        let manifest = """
            // swift-tools-version: 5.9
            import PackageDescription
            let package = Package(name: "PocketLedger", platforms: [.macOS(.v14)],
                products: [.library(name: "PocketLedgerCore", targets: ["PocketLedgerCore"])],
                targets: [
                    .target (name : "PocketLedgerCore", sources: ["Sources/PocketLedgerCore/Ledger.swift"]),
                    .executableTarget(name: "PocketLedger", dependencies: ["PocketLedgerCore"],
                        sources: ["Sources/PocketLedger/App.swift"]),
                    .testTarget(name: "PocketLedgerCoreTests", dependencies: ["PocketLedgerCore"],
                        sources: ["Tests/PocketLedgerCoreTests/LedgerTests.swift"])
                ])
            """
        try write("Package.swift", manifest)
        try write("Sources/PocketLedgerCore/Ledger.swift", "public struct Ledger {}")
        let transcript = "warning: should be located under Sources/PocketLedgerCore; Invalid Source Sources/PocketLedgerCore/Sources/PocketLedgerCore/Ledger.swift"
        let hint = ProjectCommandDiagnosticHints.suggestedManifest(in: transcript, manifestPath: "Package.swift", policy: policy)
        for text in ["keep the current Package.swift", "PocketLedger", "PocketLedgerCoreTests",
                     "target kinds and names", "sources entry \"Sources/PocketLedgerCore/Ledger.swift\" → \"Ledger.swift\"",
                     "Create the intended source at Sources/PocketLedger/App.swift",
                     "Create the intended source at Tests/PocketLedgerCoreTests/LedgerTests.swift",
                     "temporary partial check"] {
            XCTAssertTrue(hint.contains(text), text + "\n" + hint)
        }
        XCTAssertFalse(hint.contains("```swift"), "Withhold a whole replacement that would drop declared future targets")
        XCTAssertFalse(hint.contains("write it whole"))
        XCTAssertEqual(try String(contentsOf: root.appendingPathComponent("Package.swift"), encoding: .utf8), manifest,
                       "Guidance must not modify the model-owned manifest")
        let targets = ProjectCommandDiagnosticHints.manifestTargets(manifest)
        XCTAssertEqual(targets.map(\.name), ["PocketLedgerCore", "PocketLedger", "PocketLedgerCoreTests"])
        XCTAssertEqual(targets.first?.explicitSources, ["Sources/PocketLedgerCore/Ledger.swift"])
        let dynamic = ProjectCommandDiagnosticHints.manifestTargets(#".target(name: "Dynamic", sources: [unknownSources(), "Literal.swift"])"#)
        XCTAssertEqual(dynamic.first?.explicitSources, [], "Mixed expressions are unknown, not guessed source paths")
        XCTAssertEqual(ProjectCommandDiagnosticHints.suggestedManifest(in: "error: cannot find 'x' in scope",
            manifestPath: "Package.swift", policy: policy), "", "Keep raw source errors separate from manifest recovery")
    }

    func testWriteOutsideTheProjectSaysToUseARelativePath() async throws {
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let result = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("/tmp/test.txt"), "content": .string("one two\n"),
        ])
        XCTAssertTrue(result.contains("workspace-relative path such as test.txt"), result)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("tmp/test.txt").path))
    }

    func testFileWriteDoesNotAddWorkflowAdvice() async throws {
        try write("Package.swift", "// swift-tools-version: 5.9\nimport PackageDescription\nlet package = Package(name: \"WordStat\", targets: [.target(name: \"wordstat\")])\n")
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let misplaced = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("Sources/wordstat/wordstatTests.swift"), "content": .string("import XCTest\n"),
        ])
        XCTAssertTrue(misplaced.hasPrefix("OK: wrote"), misplaced)
        XCTAssertFalse(misplaced.contains("looks like a test file"), misplaced)
        XCTAssertFalse(misplaced.contains("Write it to Tests/wordstatTests/wordstatTests.swift"), misplaced)
        XCTAssertFalse(misplaced.contains(".testTarget(name: \"wordstatTests\", dependencies: [\"wordstat\"])"), misplaced)
        let testsFolder = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("Sources/wordstatTests/CounterChecks.swift"), "content": .string("import XCTest\n"),
        ])
        XCTAssertFalse(testsFolder.contains("Write it to Tests/wordstatTests/CounterChecks.swift"), testsFolder)
        for placed in ["Tests/wordstatTests/CounterTests.swift", "Sources/wordstat/Counter.swift"] {
            let result = try await toolbox.dispatch(name: "write_file", arguments: [
                "path": .string(placed), "content": .string("struct Placed {}\n"),
            ])
            XCTAssertFalse(result.contains("Note:"), result)
        }
    }

    func testScriptDescriptorDirectoryFailureExposesExistingRelativePathAPI() throws {
        let source = "#!/bin/sh\nset -e\ncd \"$(dirname \"$0\")\"\nmkdir -p PocketLedger.app/Contents/MacOS\n"
        try write("scripts/make_app_bundle.sh", source)
        let failure = "mkdir: PocketLedger.app: No such file or directory"
        let hint = ScriptStepFailureHints.scriptPathHint(
            in: failure, scriptPath: "scripts/make_app_bundle.sh", policy: policy
        )
        XCTAssertTrue(hint.contains("verified /dev/fd descriptor"), hint)
        XCTAssertTrue(hint.contains("LLMINI_SCRIPT_PATH"), hint)
        XCTAssertTrue(hint.contains("initial project root"), hint)
        XCTAssertEqual(try String(contentsOf: root.appendingPathComponent("scripts/make_app_bundle.sh"),
                                  encoding: .utf8), source, "Guidance never rewrites script bytes")
        XCTAssertEqual(ScriptStepFailureHints.scriptPathHint(
            in: "bundle-ready", scriptPath: "scripts/make_app_bundle.sh", policy: policy), "")
        XCTAssertEqual(ScriptStepFailureHints.scriptPathHint(
            in: failure, scriptPath: nil, policy: policy), "")
        try write("scripts/ordinary.sh", "mkdir -p PocketLedger.app/Contents/MacOS\n")
        XCTAssertEqual(ScriptStepFailureHints.scriptPathHint(
            in: failure, scriptPath: "scripts/ordinary.sh", policy: policy), "")
        try write("scripts/comment.sh", "# Example: cd $(dirname $0)\nprintf ready\n")
        XCTAssertEqual(ScriptStepFailureHints.scriptPathHint(
            in: failure, scriptPath: "scripts/comment.sh", policy: policy), "")
    }

    func testScriptDescriptorDirectoryGuidanceRequiresBoundedCompleteUTF8Source() throws {
        let failure = "cd: No such file or directory"
        try write("oversized.sh", "cd \"$(dirname \"$0\")\"\n" + String(repeating: "x", count: 64 * 1_024))
        XCTAssertEqual(ScriptStepFailureHints.scriptPathHint(
            in: failure, scriptPath: "oversized.sh", policy: policy), "")
        try Data([0xFF, 0xFE, 0x00]).write(to: root.appendingPathComponent("invalid.sh"))
        XCTAssertEqual(ScriptStepFailureHints.scriptPathHint(
            in: failure, scriptPath: "invalid.sh", policy: policy), "")
        try FileManager.default.createSymbolicLink(
            atPath: root.appendingPathComponent("linked.sh").path,
            withDestinationPath: "oversized.sh"
        )
        XCTAssertEqual(ScriptStepFailureHints.scriptPathHint(
            in: failure, scriptPath: "linked.sh", policy: policy), "")
    }

    func testScriptThatExitsZeroAfterAFailedStepSaysSo() throws {
        try write(".build/arm64-apple-macosx/release/hello", "binary")
        let note = ScriptStepFailureHints.note(
            in: "Build complete! (0.31s)\n[stderr]\ncp: build/release/hello: No such file or directory\nDone", policy: policy
        )
        XCTAssertTrue(note.contains("the script exited 0"), note)
        XCTAssertTrue(note.contains("- cp: build/release/hello: No such file or directory"), note)
        XCTAssertTrue(note.contains("set -e"), note)
        XCTAssertTrue(note.contains(".build/arm64-apple-macosx/release/hello"), note)
        XCTAssertEqual(ScriptStepFailureHints.note(in: "Build complete!\nCopied to dist/hello", policy: policy), "")
        XCTAssertEqual(ScriptStepFailureHints.failedSteps(in: "error: one\nerror: one\nmain.swift:3:1: error: two"),
                       ["error: one", "main.swift:3:1: error: two"])
    }

    func testAllowlistRefusalOffersAnotherWayInsteadOfStopping() throws {
        let definition = AgentRuntime.ToolDefinition(
            name: WorkspaceCommandToolbox.toolName,
            description: "Run a project command",
            arguments: [
                "kind": .init(kind: .string, isRequired: true),
                "tool": .init(kind: .string, allowedStringValues: Set(ToolchainTool.allCases.map(\.rawValue)), constraintIsPolicy: true),
            ],
            permission: .processExecution
        )
        XCTAssertThrowsError(try definition.validate(.init(
            name: WorkspaceCommandToolbox.toolName, arguments: ["kind": .string("toolchain"), "tool": .string("bash")]
        ))) { error in
            XCTAssertEqual((error as? AgentRuntime.ToolError)?.recoveryGuidance, .allowlistedValue)
        }
        let instruction = AgentRuntime.ToolRecoveryGuidance.allowlistedValue.modelInstruction
        XCTAssertFalse(instruction.contains("prohibits"), instruction)
        XCTAssertTrue(instruction.contains("kind script"), instruction)
        XCTAssertEqual(AgentRuntime.ToolError.policyRejected("Blocked by the owner").recoveryGuidance, .permissionOrPolicy)
        XCTAssertEqual(AgentRuntime.ToolError.policyRejected("Argument program must be one of: cat, ls").recoveryGuidance,
                       .permissionOrPolicy, "A Safe Shell program refusal remains a prohibition")
    }
}

extension CommandFailureHintsTests {
    func testRun393BuildOutputStripsANSIProgressAndCompilerInvocations() {
        let transcript = """
            Building for debugging...
            [Planning deferred tasks]
            [23 / 38]
            [2 / 17] CalcCore\r[12 / 53]
            Compiling CalcCore Calculator.swift
            Emitting module CalcCore
            Sources/CalcCore/Calculator.swift:50:13: \u{1B}[1;31merror: \u{1B}[1;39mcannot assign to property: 'self' is immutable\u{1B}[0;0m
                builtin-SwiftDriver -- /Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/swiftc -parse-as-library -module-name CalcCore
            Process result: exit status 1
            """
        let result = ModelBuildDiagnostics.clean(transcript)
        XCTAssertFalse(result.contains("\u{1B}"), result)
        XCTAssertFalse(result.contains("\r"), result)
        XCTAssertFalse(result.contains("/ 53"), result)
        XCTAssertFalse(result.contains("Planning"), result)
        XCTAssertFalse(result.contains("Compiling"), result)
        XCTAssertFalse(result.contains("Emitting"), result)
        XCTAssertFalse(result.contains("-parse-as-library"), result)
        XCTAssertTrue(result.contains("[Compiler invocation omitted]"), result)
        XCTAssertTrue(result.contains("cannot assign to property: 'self' is immutable"), result)
        XCTAssertTrue(result.contains("Process result: exit status 1"), result)
        XCTAssertEqual(ModelBuildDiagnostics.clean("Compiling Calculator.swift\nBuild complete!"), "Compiling Calculator.swift\nBuild complete!")
    }

    func testRun393FirstErrorsUseBothCompilerFormatsAndReadWorkspaceLines() throws {
        try write("Sources/CalcCore/Calculator.swift", """
            public struct Calculator {
                public var display: String { get }
                private func handleOperator(_ operator: CalcKey) {
                    switch operator {
                    }
                }
            }
            """)
        let path = root.appendingPathComponent("Sources/CalcCore/Calculator.swift").path
        let transcript = """
            error: \(path):2:38 expected '{' to start getter definition
            error: \(path):4:16 expected expression in 'switch' statement
            \(path):4:25: error: expected operator name in operator declaration
            error: Build failed
            """
        let report = ModelBuildDiagnostics.report(in: transcript, policy: policy, failed: true)
        XCTAssertTrue(report.text.hasPrefix("Build failed: 3 errors in 1 file.\n"), report.text)
        XCTAssertEqual(report.firstError?.path, "Sources/CalcCore/Calculator.swift")
        XCTAssertEqual(report.firstError?.line, 2)
        XCTAssertTrue(report.text.contains("Sources/CalcCore/Calculator.swift:2:38: error: expected '{' to start getter definition\n"
            + "    public var display: String { get }\n" + String(repeating: " ", count: 37) + "^"), report.text)
        XCTAssertTrue(report.text.contains("\n        switch operator {\n"), report.text)
        XCTAssertTrue(report.text.contains("\n3 errors total"), report.text)
        XCTAssertTrue(report.text.contains("`operator` is a Swift keyword"), report.text)
    }

    func testRun393IdenticalErrorsAreGroupedButRepeatedCompilerEchoesAreNotCountedTwice() throws {
        try write("Sources/CalcCore/Calculator.swift", String(repeating: "\n", count: 44) + "pendingValue = Double(digit)\n")
        let path = "Sources/CalcCore/Calculator.swift"
        let message = "cannot assign to property: 'self' is immutable"
        let transcript = ([45, 46, 48, 50, 52, 53].map { "\(path):\($0):13: error: \(message)" }
            + ["\(path):45:13: error: \(message)", "   | `- error: \(message)"]).joined(separator: "\n")
        let report = ModelBuildDiagnostics.report(in: transcript, policy: policy, failed: true)
        XCTAssertEqual(report.errors.count, 6)
        XCTAssertTrue(report.text.hasPrefix("Build failed: 6 errors in 1 file."), report.text)
        XCTAssertTrue(report.text.contains("…and 5 more like this at lines 46–53."), report.text)
        XCTAssertEqual(report.text.components(separatedBy: message).count - 1, 1)
    }

    func testBuildReportKeepsExistingHintsAndScopeStatus() {
        let transcript = """
            [exit status 1]
            [terminated by signal 15]
            Sources/App.swift:2:1: error: 'main' attribute cannot be used in a module that contains top-level code

            Hint:
            - Rename main.swift and keep @main.

            Contract violation after launch: changed a protected file.
            Test result is unverified: no test results found.
            """
        let report = ModelBuildDiagnostics.report(in: transcript, policy: policy, failed: true)
        XCTAssertTrue(report.text.contains("[exit status 1]"), report.text)
        XCTAssertTrue(report.text.contains("[terminated by signal 15]"), report.text)
        XCTAssertTrue(report.text.contains("Rename main.swift and keep @main."), report.text)
        XCTAssertTrue(report.text.contains("Contract violation after launch: changed a protected file."), report.text)
        XCTAssertTrue(report.text.contains("Test result is unverified: no test results found."), report.text)
        XCTAssertEqual(ModelBuildDiagnostics.report(in: transcript, policy: policy, failed: false).text, transcript)
    }

    func testBuildDiagnosticsPreserveErrorBeforeCarriageReturnAndBoundLocations() {
        let transcript = "Sources/App.swift:2:1: error: expected expression\r[23 / 38]\nSources/App.swift:9223372036854775807:1: error: invalid line"
        let errors = ModelBuildDiagnostics.diagnostics(in: transcript, policy: policy)
        XCTAssertEqual(errors.count, 1)
        XCTAssertEqual(errors.first?.line, 2)
    }

    func testLongBuildLogKeepsEveryDistinctDiagnosticWithinByteBudget() {
        let tail = (1...4).map { "Sources/App.swift:\($0):1: error: expected value \($0)" }.joined(separator: "\n")
        let transcript = "Build started\n" + String(repeating: "progress output\n", count: 30_000) + tail
        let report = ModelBuildDiagnostics.report(in: transcript, policy: policy, failed: true)
        XCTAssertEqual(report.errors.count, 4)
        XCTAssertTrue(report.text.contains("Sources/App.swift:3:1: error: expected value 3"), report.text)
        XCTAssertTrue(report.text.contains("Sources/App.swift:4:1:"), report.text)
        XCTAssertFalse(report.text.contains("other error"), report.text)
        XCTAssertLessThanOrEqual(ModelBuildDiagnostics.clean(transcript).utf8.count, ModelBuildDiagnostics.maximumInputBytes)
    }

    func testCompilerSourceExcerptDoesNotFollowSymlinksOrReadOutsideWorkspace() throws {
        try write("Real.swift", "private source")
        try FileManager.default.createSymbolicLink(atPath: root.appendingPathComponent("Link.swift").path, withDestinationPath: "Real.swift")
        for path in ["Link.swift", "../Real.swift", "/outside/Real.swift"] {
            let error = ModelBuildDiagnostics.Diagnostic(path: path, line: 1, column: 1, message: "expected expression")
            XCTAssertNil(ModelBuildDiagnostics.sourceLine(for: error, policy: policy), path)
            XCTAssertEqual(ProjectCommandDiagnosticHints.sourceHints(diagnostics: [error], policy: policy), "")
        }
    }

    func testRelativeCompilerPathsUseTheValidatedCommandDirectory() throws {
        try write("Sources/Calculator.swift", "root file must not be read")
        try write("Nested/Sources/Calculator.swift", "switch operator {")
        let transcript = "./Sources/Calculator.swift:1:8: error: expected expression in 'switch' statement"
        let report = ModelBuildDiagnostics.report(in: transcript, policy: policy, failed: true, workingDirectory: "Nested")
        XCTAssertEqual(report.firstError?.path, "Nested/Sources/Calculator.swift")
        XCTAssertTrue(report.text.contains("\nswitch operator {\n       ^"), report.text)
        XCTAssertFalse(report.text.contains("root file must not be read"), report.text)
        XCTAssertTrue(report.text.contains("`operator` is a Swift keyword"), report.text)
        let absolute = root.appendingPathComponent("Sources/Calculator.swift").path + ":1:1: error: expected expression"
        XCTAssertEqual(ModelBuildDiagnostics.diagnostics(in: absolute, policy: policy, workingDirectory: "Nested").first?.path,
                       "Sources/Calculator.swift")
        for directory in ["../Nested", "Nested/../Nested", "/outside"] {
            let refused = ModelBuildDiagnostics.report(in: transcript, policy: policy, failed: true, workingDirectory: directory)
            XCTAssertTrue(refused.errors.isEmpty, directory)
            XCTAssertFalse(refused.text.contains("1 |"), refused.text)
            XCTAssertFalse(refused.text.contains("Hint:"), refused.text)
        }
        try FileManager.default.createSymbolicLink(atPath: root.appendingPathComponent("Linked").path, withDestinationPath: "Nested")
        XCTAssertTrue(ModelBuildDiagnostics.diagnostics(in: transcript, policy: policy, workingDirectory: "Linked").isEmpty)
    }

    func testKeywordHintsReadParameterVariableAndSwitchPositions() throws {
        for source in ["private func handleOperator(_ operator: CalcKey) {", "switch operator {", "let operator = value"] {
            try write("Calculator.swift", source)
            let hint = sourceHint(path: "Calculator.swift", line: 1, message: "expected operator name in operator declaration")
            XCTAssertTrue(hint.contains("`operator` is a Swift keyword; rename it (e.g. `op`) or write it in backticks"), hint)
        }
        for source in ["switch self {", "switch `operator` {", "let text = \"switch operator {\"", "// switch operator {", "let operatorPending = true", "/* switch operator { */", "let Type = value"] {
            try write("Calculator.swift", source)
            XCTAssertEqual(sourceHint(path: "Calculator.swift", line: 1, message: "expected expression in 'switch' statement"), "", source)
        }
    }

    func testRun393ImmutableSelfHintNamesTheNonmutatingStructMethod() throws {
        try write("Calculator.swift", """
            public struct Calculator {
                private var pendingValue: Double?
                private func handleDigit(_ digit: Int) {
                    pendingValue = Double(digit)
                }
            }
            """)
        let hint = sourceHint(path: "Calculator.swift", line: 4, message: "cannot assign to property: 'self' is immutable")
        XCTAssertTrue(hint.contains("Add `mutating` to the method at Calculator.swift:3"), hint)
        for source in [
            "class Calculator {\nfunc handleDigit() {\nself.value = 1\n}\n}",
            "struct Calculator {}\nfunc handleDigit() {\nself.value = 1\n}",
            "struct Calculator {\nmutating func handleDigit() {\nself.value = 1\n}\n}",
        ] {
            try write("Calculator.swift", source)
            XCTAssertEqual(sourceHint(path: "Calculator.swift", line: 3, message: "cannot assign to property: 'self' is immutable"), "", source)
        }
    }

    func testRun393ExecutableInsideTargetsGetsOneShortManifestHint() throws {
        try write("Package.swift", """
            let package = Package(
                products: [.executable(name: "CalcApp", targets: ["CalcApp"])],
                targets: [
                    .executable(
                        name: "CalcApp", dependencies: ["CalcCore"])
                ])
            """)
        let message = "type 'Array<Target>.ArrayLiteralElement' (aka 'Target') has no member 'executable'"
        XCTAssertEqual(sourceHint(path: "Package.swift", line: 4, message: message),
                       "Hint: Use `.executableTarget(` inside `targets:`; `.executable(` belongs in `products:`.")
        XCTAssertEqual(sourceHint(path: "Package.swift", line: 2, message: message), "")
        let report = ModelBuildDiagnostics.report(in: "Package.swift:4:10: error: \(message)\n\nHint: Package.swift does not compile:\n- Package.swift:4:10: error: \(message)\nUse executableTarget.", policy: policy, failed: true)
        XCTAssertEqual(report.text.components(separatedBy: message).count - 1, 1)
        XCTAssertTrue(report.text.contains("Use executableTarget."), report.text)
        XCTAssertEqual(ProjectCommandDiagnosticHints.manifestTargetHint(source: "let package = Package(targets: [.executable(name: \"CalcApp\")])"),
                       "Hint: Use `.executableTarget(` inside `targets:`; `.executable(` belongs in `products:`.")
        XCTAssertNil(ProjectCommandDiagnosticHints.manifestTargetHint(source: "let package = Package(products: [.executable(name: \"CalcApp\", targets: [\"CalcApp\"])])"))
        XCTAssertNil(ProjectCommandDiagnosticHints.manifestTargetHint(source: "// targets: [.executable(name: \"CalcApp\")]"))
    }

    func testMissingXCTestAndProjectSymbolHintsCheckCurrentSources() throws {
        try write("Tests/CalcCoreTests/CalculatorTests.swift", "final class CalculatorTests: XCTestCase {}")
        XCTAssertTrue(sourceHint(path: "Tests/CalcCoreTests/CalculatorTests.swift", line: 1, message: "cannot find type 'XCTestCase' in scope")
            .contains("Add `import XCTest`"))
        try write("Sources/CalcCore/Calculator.swift", "struct Calculator {}")
        try write("Tests/CalcCoreTests/CalculatorTests.swift", "import XCTest\nlet calculator = Calculator()")
        let hint = sourceHint(path: "Tests/CalcCoreTests/CalculatorTests.swift", line: 2, message: "cannot find 'Calculator' in scope")
        XCTAssertTrue(hint.contains("`Calculator` is declared at Sources/CalcCore/Calculator.swift:1"), hint)
        XCTAssertTrue(hint.contains("add `@testable import CalcCore`"), hint)
        try write("Tests/CalcCoreTests/CalculatorTests.swift", "import XCTest\n@testable import CalcCore\nlet calculator = Calculator()")
        XCTAssertFalse(sourceHint(path: "Tests/CalcCoreTests/CalculatorTests.swift", line: 3, message: "cannot find 'Calculator' in scope").contains("add `@testable import"))
        XCTAssertEqual(sourceHint(path: "Tests/CalcCoreTests/CalculatorTests.swift", line: 3, message: "cannot find 'Unknown' in scope"), "")
        for access in ["public", "private"] {
            try write("Sources/CalcCore/Calculator.swift", "\(access) struct Calculator {}")
            try write("Tests/CalcCoreTests/CalculatorTests.swift", "let calculator = Calculator()")
            XCTAssertFalse(sourceHint(path: "Tests/CalcCoreTests/CalculatorTests.swift", line: 1, message: "cannot find 'Calculator' in scope").contains("@testable import"), access)
        }
    }

    private func sourceHint(path: String, line: Int, message: String) -> String {
        ProjectCommandDiagnosticHints.sourceHints(diagnostics: [
            .init(path: path, line: line, column: 13, message: message),
        ], policy: policy)
    }

    func testStaleSuccessfulVerificationRunsAgainInsteadOfReplaying() async throws {
        actor Verified {
            var requirements: Set<AgentRuntime.CompletionRequirement> = [.test]
            var executions = 0
            func invalidate() { requirements = [] }
            func execute() { executions += 1 }
        }
        let verified = Verified()
        let gate = MLXAgentToolDispatchGate(
            reexecutesCachedResult: { call, cached in
                guard let requirement = StaleVerificationReplayPolicy.requirement(of: call, cachedResult: cached) else { return false }
                let current = await verified.requirements
                return !current.contains(requirement)
            }
        )
        let test = ToolCall.Function(name: WorkspaceCommandToolbox.toolName, arguments: [
            "kind": .string("swift"), "path": .string("Package.swift"), "action": .string("test"),
        ])
        let passed = #"{"command_result":{"outcomeKind":"succeeded","receipt":{"action":"test"}}}"#
        _ = try await gate.dispatch(ToolCall(function: test, id: "first")) { _ in await verified.execute(); return passed }
        let replay = try await gate.dispatch(ToolCall(function: test, id: "replay")) { _ in await verified.execute(); return passed }
        XCTAssertEqual(replay, passed)
        let afterReplay = await verified.executions
        XCTAssertEqual(afterReplay, 2)

        await verified.invalidate()
        for id in ["after-program-1", "after-program-2", "after-program-3"] {
            let rerun = try await gate.dispatch(ToolCall(function: test, id: id)) { _ in await verified.execute(); return passed }
            XCTAssertEqual(rerun, passed, "A stale success executes again and is never counted as a repeat")
        }
        let afterStale = await verified.executions
        XCTAssertEqual(afterStale, 5)

        let failed = #"{"command_result":{"outcomeKind":"failed","receipt":{"action":"test"}}}"#
        XCTAssertNil(StaleVerificationReplayPolicy.requirement(
            of: ToolCall(function: test, id: "failed"), cachedResult: failed
        ), "A failing test with unchanged files is still a loop")
        let listing = ToolCall.Function(name: "list_files", arguments: ["path": .string("")])
        XCTAssertNil(StaleVerificationReplayPolicy.requirement(of: ToolCall(function: listing, id: "list"), cachedResult: passed))
    }
}

extension CommandFailureHintsTests {
    func testCommonSwiftMistakesExplainTheFix() {
        let main = ProjectCommandDiagnosticHints.swiftCompiler(
            in: "Sources/CounterApp/main.swift:3:1: error: 'main' attribute cannot be used in a module that contains top-level code"
        )
        XCTAssertTrue(main.contains("Rename main.swift"), main)
        let arguments = ProjectCommandDiagnosticHints.swiftCompiler(
            in: "Sources/main/Main.swift:6:24: error: instance member 'arguments' cannot be used on type 'Process'"
        )
        XCTAssertTrue(arguments.contains("CommandLine.arguments[1]"), arguments)
        XCTAssertTrue(ProjectCommandDiagnosticHints.swiftCompiler(in: "error: no such module 'XCTest'").contains(".testTarget"))
        XCTAssertEqual(ProjectCommandDiagnosticHints.swiftCompiler(in: "error: cannot find 'x' in scope"), "")
    }
}

extension CommandFailureHintsTests {
    func testHyphenatedImportsPluralCharacterSetsAndArgumentArraysExplainTheFix() {
        let transcript = """
            Sources/wordstat-app/wordstat.swift:2:16: error: consecutive statements on a line must be separated by ';'
             2 | import wordstat-core
            """
        let hyphen = ProjectCommandDiagnosticHints.swiftCompiler(in: transcript)
        XCTAssertTrue(hyphen.contains("`import wordstat_core`"), hyphen)
        let plural = ProjectCommandDiagnosticHints.swiftCompiler(in: "error: type 'CharacterSet' has no member 'whitespace'")
        XCTAssertTrue(plural.contains(".whitespaces"), plural)
        let optional = ProjectCommandDiagnosticHints.swiftCompiler(
            in: "error: initializer for conditional binding must have Optional type, not '[String]'"
        )
        XCTAssertTrue(optional.contains("never optional"), optional)
        XCTAssertEqual(ProjectCommandDiagnosticHints.swiftCompiler(in: "note: import wordstat-core in prose"), "",
                       "A hyphenated name alone, without the parse error, gets no hint")
    }
}

extension CommandFailureHintsTests {
    func testMisplacedTestFilesAreNamedOnFailedSwiftCommands() throws {
        try write("Package.swift", "// swift-tools-version: 5.9\nimport PackageDescription\nlet package = Package(name: \"WordStat\", targets: [.target(name: \"WordStat\")])\n")
        try write("Sources/WordStat/WordStat.swift", "public struct WordStat {}\n")
        try write("Sources/WordStat/Tests/WordStatTests.swift", "import XCTest\n")
        try write("Sources/WordStat/Old/EmptiedTests.swift", "\n")
        try write("Tests/WordStatTests/WordStatTests.swift", "import XCTest\n")
        let hint = ProjectCommandDiagnosticHints.misplacedTests(manifestPath: "Package.swift", policy: policy)
        XCTAssertTrue(hint.contains("- Sources/WordStat/Tests/WordStatTests.swift"), hint)
        XCTAssertFalse(hint.contains("EmptiedTests"), "An emptied file is already out of the way: \(hint)")
        XCTAssertFalse(hint.contains("- Tests/"), hint)
        XCTAssertEqual(ProjectCommandDiagnosticHints.misplacedTests(manifestPath: nil, policy: policy), "")
        try write("Package.swift", "// swift-tools-version: 5.9\nimport PackageDescription\nlet package = Package(name: \"WordStat\", targets: [.target(name: \"WordStat\", path: \".\")])\n")
        XCTAssertEqual(ProjectCommandDiagnosticHints.misplacedTests(manifestPath: "Package.swift", policy: policy), "",
                       "Custom target paths make the default layout unknowable")
    }

    func testWritesAndEmptyingReturnOnlyTheirResults() async throws {
        try write("Package.swift", "// swift-tools-version: 5.9\nimport PackageDescription\nlet package = Package(name: \"WordStat\", targets: [.target(name: \"WordStat\")])\n")
        let toolbox = AgentToolbox(root: root, requestApproval: { _, _ in true }, onEvent: { _, _, _, _ in })
        let note = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("Sources/WordStat/Tests/WordStatTests.swift"), "content": .string("import XCTest\n"),
        ])
        XCTAssertFalse(note.contains("then empty this file with write_file (content \"\")"), note)
        let emptied = try await toolbox.dispatch(name: "write_file", arguments: [
            "path": .string("Sources/WordStat/Tests/WordStatTests.swift"), "content": .string(""),
        ])
        XCTAssertTrue(emptied.hasPrefix("OK: wrote 0 bytes"), emptied)
        XCTAssertFalse(emptied.contains("Note:"), emptied)
    }
}
