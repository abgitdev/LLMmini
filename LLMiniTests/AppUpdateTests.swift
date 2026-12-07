import CryptoKit
import Darwin
import Foundation
import Security
import SwiftUI
import XCTest
import ZIPFoundation
@testable import LLMini

final class AppUpdateTests: XCTestCase {
    override class func setUp() { super.setUp(); TestProcessRegistry.shared.install() }
    private final class HTTP: URLProtocol, @unchecked Sendable {
        struct Reply { var status = 200; var bytes = Data(); var length: Int?; var error: Error? }
        final class State: @unchecked Sendable {
            let lock = NSLock()
            var replies: [String: Reply] = [:]
            var requests: [URLRequest] = []
            func reply(_ request: URLRequest) -> Reply {
                lock.withLock { requests.append(request); return replies[request.url!.path] ?? .init(status: 404) }
            }
        }
        static let state = State()
        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
        override func startLoading() {
            let reply = Self.state.reply(request)
            if let error = reply.error { client?.urlProtocol(self, didFailWithError: error); return }
            let response = HTTPURLResponse(url: request.url!, statusCode: reply.status, httpVersion: "HTTP/1.1",
                headerFields: ["Content-Length": String(reply.length ?? reply.bytes.count)])!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            if !reply.bytes.isEmpty { client?.urlProtocol(self, didLoad: reply.bytes) }
            client?.urlProtocolDidFinishLoading(self)
        }
        override func stopLoading() {}
    }
    private func network() -> AppUpdateNetwork {
        .init { delegate in
            let configuration = URLSessionConfiguration.ephemeral
            configuration.protocolClasses = [HTTP.self]; configuration.httpCookieStorage = nil
            configuration.urlCredentialStorage = nil; configuration.urlCache = nil
            let queue = OperationQueue(); queue.maxConcurrentOperationCount = 1
            return URLSession(configuration: configuration, delegate: delegate, delegateQueue: queue)
        }
    }
    private func policy() throws -> AppUpdateNetwork.Policy { try .init(owner: "Fixture", repository: "r-" + UUID().uuidString, build: "292") }
    private func respond(_ url: URL, _ reply: HTTP.Reply) { HTTP.state.lock.withLock { HTTP.state.replies[url.path] = reply } }
    private func configuration(_ policy: AppUpdateNetwork.Policy) -> AppUpdateConfiguration {
        .init(policy: policy, publicKey: nil, build: "292", bundleIdentifier: "com.llmini.update.fixture", bundleURL: TestFixtureDirectory.root.appendingPathComponent("never-launched.app"))
    }
    private func directory() throws -> AppUpdateDirectory {
        let root = try AppUpdateDirectory(TestFixtureDirectory.root)
        return try root.createDirectory("update-" + UUID().uuidString)
    }
    private func zip(_ rows: [(String, Entry.EntryType, Data)]) throws -> Data {
        let archive = try Archive(data: Data(), accessMode: .create)
        for (path, type, data) in rows {
            try archive.addEntry(with: path, type: type, uncompressedSize: Int64(data.count)) { offset, count in
                data.subdata(in: Int(offset)..<min(Int(offset) + count, data.count))
            }
        }
        return try XCTUnwrap(archive.data)
    }
    private func extract(_ bytes: Data, key: Curve25519.Signing.PrivateKey = .init()) throws -> AppUpdateDirectory {
        try AppUpdateArchive.extractVerified(bytes, signature: key.signature(for: bytes), publicKey: key.publicKey.rawRepresentation, into: directory())
    }
    func testOnlyHTTPSAssetsFromConfiguredRepositoryAndBoundedRedirectHostsAreAllowed() throws {
        let p = try policy(), base = "https://github.com/\(p.owner)/\(p.repository)/releases/download/v293/asset.zip"
        XCTAssertTrue(p.permits(URL(string: base)!, purpose: .asset))
        XCTAssertFalse(p.permits(URL(string: base.replacingOccurrences(of: "https:", with: "http:"))!, purpose: .asset))
        for url in ["https://github.com/else/repo/releases/download/v293/asset.zip", "https://github.com@evil.invalid/asset.zip", base + "?token=secret",
                    "https://example.invalid/asset.zip", "https://api.github.com/repos/else/repo/releases/latest"] {
            XCTAssertFalse(p.permits(URL(string: url)!, purpose: .asset), url)
        }
        let redirected = URL(string: "https://release-assets.githubusercontent.com/fixture?signature=opaque")!
        XCTAssertFalse(p.permits(redirected, purpose: .asset)); XCTAssertTrue(p.permits(redirected, purpose: .asset, redirected: true))
        let request = p.request(p.latest)
        XCTAssertEqual(request.httpMethod, "GET"); XCTAssertEqual(request.value(forHTTPHeaderField: "User-Agent"), "LLMmini/292")
        XCTAssertNil(request.value(forHTTPHeaderField: "Authorization")); XCTAssertNil(request.httpBody)
    }
    func testDownloadUsesPositionalWritesAndEnforcesAdvertisedAndActualBounds() async throws {
        let p = try policy(), n = network(), dir = try directory(), fd = try dir.createFile("asset.zip")
        defer { close(fd) }
        XCTAssertEqual(lseek(fd, 16_384, SEEK_SET), 16_384)
        respond(p.latest, .init(bytes: Data("1234".utf8)))
        let response = try await n.fetch(p.latest, policy: p, purpose: .latest, maximum: 4, fileDescriptor: fd)
        XCTAssertEqual(response.count, 4); XCTAssertTrue(response.data.isEmpty)
        var info = stat(); XCTAssertEqual(fstat(fd, &info), 0); XCTAssertEqual(info.st_size, 4)
        XCTAssertEqual(lseek(fd, 0, SEEK_CUR), 16_384)
        XCTAssertEqual(try dir.read("asset.zip", maximum: 4), Data("1234".utf8))
        XCTAssertEqual(fgetxattr(fd, "com.apple.quarantine", nil, 0, 0, 0), -1); XCTAssertEqual(errno, ENOATTR)
        for reply in [HTTP.Reply(bytes: Data("12345".utf8)), .init(bytes: Data("12345".utf8), length: 4), .init(bytes: Data("12".utf8), length: 4)] {
            respond(p.latest, reply)
            do { _ = try await n.fetch(p.latest, policy: p, purpose: .latest, maximum: 4); XCTFail("Must refuse oversize/truncated bytes") } catch {}
        }
    }
    func testCancellationNeverReturnsACompletedDownloadToCancelledCaller() async throws {
        let p = try policy(); respond(p.latest, .init(bytes: Data("fixture".utf8)))
        let n = network()
        let task = Task { try Task.checkCancellation(); return try await n.fetch(p.latest, policy: p, purpose: .latest, maximum: 32) }
        task.cancel()
        do { _ = try await task.value; XCTFail("Cancelled transaction returned success") } catch is CancellationError {} catch let error as URLError { XCTAssertEqual(error.code, .cancelled) }
    }
    @MainActor func testUnavailableChecksAreQuietAndThrottleAttemptsEvenWhenTheyFail() async throws {
        for reply in [HTTP.Reply(status: 404), .init(status: 403), .init(error: URLError(.notConnectedToInternet))] {
            let p = try policy(); respond(p.latest, reply)
            let defaults = MemoryOnlyTestDefaults(), date = Date(timeIntervalSince1970: 100_000)
            let updates = AppUpdates(configuration: configuration(p), defaults: defaults, network: network(), now: { date })
            XCTAssertTrue(updates.automatic)
            await updates.check(manual: false)
            if case .unavailable = updates.status {} else { XCTFail("Expected quiet Settings status") }
            XCTAssertEqual(defaults.double(forKey: AppUpdates.lastAttemptKey), date.timeIntervalSince1970)
            let count = HTTP.state.lock.withLock { HTTP.state.requests.filter { $0.url == p.latest }.count }
            await updates.check(manual: false)
            XCTAssertEqual(HTTP.state.lock.withLock { HTTP.state.requests.filter { $0.url == p.latest }.count }, count)
            await updates.check(manual: true)
            XCTAssertEqual(HTTP.state.lock.withLock { HTTP.state.requests.filter { $0.url == p.latest }.count }, count + 1)
            let tomorrow = AppUpdates(configuration: configuration(p), defaults: defaults, network: network(), now: { date.addingTimeInterval(86_400) })
            await tomorrow.check(manual: false)
            XCTAssertEqual(HTTP.state.lock.withLock { HTTP.state.requests.filter { $0.url == p.latest }.count }, count + 2)
        }
    }
    @MainActor func testToggleOffMakesNoRequestAndManualCheckCanFindAndDismissNewBuild() async throws {
        let p = try policy(), root = "https://github.com/\(p.owner)/\(p.repository)/releases/download/v293/"
        let manifest = try JSONEncoder().encode(AppUpdateCatalog.Manifest(schema: 1, build: "293", asset: "fixture.zip", size: 10))
        let assets: [[String: Any]] = [("update.json", manifest.count), ("fixture.zip", 10), ("fixture.zip.sig", 89)].map {
            ["name": $0.0, "size": $0.1, "browser_download_url": root + $0.0]
        }
        respond(p.latest, .init(bytes: try JSONSerialization.data(withJSONObject: ["tag_name": "v293", "body": "# Changes\n\n**A fix**", "draft": false, "prerelease": false, "assets": assets])))
        respond(URL(string: root + "update.json")!, .init(bytes: manifest))
        let defaults = MemoryOnlyTestDefaults(values: [AppUpdates.automaticKey: false])
        let updates = AppUpdates(configuration: configuration(p), defaults: defaults, network: network())
        await updates.check(manual: false)
        XCTAssertNil(defaults.object(forKey: AppUpdates.lastAttemptKey)); XCTAssertNil(updates.available)
        await updates.check(manual: true)
        XCTAssertEqual(updates.visibleRelease?.build, "293"); XCTAssertFalse(updates.available?.notes.contains("#") == true)
        updates.dismissBanner(); XCTAssertNil(updates.visibleRelease); XCTAssertNotNil(updates.available)
        await updates.check(manual: true); XCTAssertNil(updates.visibleRelease)
        updates.automatic = true; XCTAssertTrue(defaults.bool(forKey: AppUpdates.automaticKey))
    }
    @MainActor func testReleaseNotesKeepTheirParagraphsListsAndCodeAsPlainText() throws {
        let body = """
        ## What's new

        - Tables in answers now fit the window and **wrap** their text.
        - Faster start for `large` models, see [the notes](https://example.com/notes).
          The second line of an item stays with it.

        • Release notes keep their paragraphs.  \r
        • Lists stay on their own lines.  \r
        \r
        This build also fixes two crashes.
        It is a *free* update.

        1. Download it.
        2) Restart the app.

        ```sh
        # check the archive
        shasum -a 256 LLMini.zip
        ```

        > Thanks to everyone who reported problems. ![logo](https://example.com/logo.png) <b>bold</b>

        ---
        ### Known issues
        * Nothing yet
        """
        XCTAssertEqual(AppUpdateCatalog.readableNotes(body), """
        What's new

        • Tables in answers now fit the window and wrap their text.
        • Faster start for large models, see the notes.
        The second line of an item stays with it.

        • Release notes keep their paragraphs.
        • Lists stay on their own lines.

        This build also fixes two crashes.
        It is a free update.

        1. Download it.
        2. Restart the app.

        # check the archive
        shasum -a 256 LLMini.zip

        Thanks to everyone who reported problems. logo <b>bold</b>

        Known issues

        • Nothing yet
        """)
        XCTAssertEqual(AppUpdateCatalog.readableNotes("# Changes\n\n**A fix**"), "Changes\n\nA fix")
        XCTAssertEqual(AppUpdateCatalog.readableNotes(""), "")
        XCTAssertEqual(AppUpdateCatalog.readableNotes("```\nunclosed # code"), "unclosed # code")
        try renderNotes(AppUpdateCatalog.readableNotes(body))
    }

    /// The popover as drawn; `LLMINI_UPDATE_NOTES_RENDER_DIRECTORY` keeps the picture.
    @MainActor private func renderNotes(_ notes: String) throws {
        let host = NSHostingView(rootView: AppUpdateNotes(notes: notes).background(LLMiniUI.raised))
        host.appearance = NSAppearance(named: .aqua)
        host.setFrameSize(NSSize(width: 420, height: 300))
        host.layoutSubtreeIfNeeded()
        let bitmap = try XCTUnwrap(host.bitmapImageRepForCachingDisplay(in: host.bounds))
        host.cacheDisplay(in: host.bounds, to: bitmap)
        guard let directory = ProcessInfo.processInfo.environment["LLMINI_UPDATE_NOTES_RENDER_DIRECTORY"] else { return }
        try FileManager.default.createDirectory(atPath: directory, withIntermediateDirectories: true)
        try XCTUnwrap(bitmap.representation(using: .png, properties: [:]))
            .write(to: URL(fileURLWithPath: directory).appendingPathComponent("whats-new-popover.png"))
    }

    func testSignatureVerificationPrecedesAnyArchiveWrite() throws {
        let key = Curve25519.Signing.PrivateKey(), other = Curve25519.Signing.PrivateKey(), bytes = try zip([("LLMmini.app/a", .file, Data("fixture".utf8))]), stage = try directory()
        XCTAssertThrowsError(try AppUpdateArchive.extractVerified(bytes, signature: other.signature(for: bytes), publicKey: key.publicKey.rawRepresentation, into: stage))
        XCTAssertNil(try stage.info("LLMmini.app"))
        XCTAssertThrowsError(try AppUpdateArchive.verify(bytes.dropLast(), signature: key.signature(for: bytes), publicKey: key.publicKey.rawRepresentation))
    }
    func testArchiveRejectsTraversalAliasesFileParentsAndEscapingOrCyclicLinks() throws {
        let bad: [[(String, Entry.EntryType, Data)]] = [
            [("../escape", .file, Data())], [("/LLMmini.app/a", .file, Data())], [("LLMmini.app/../escape", .file, Data())],
            [("LLMmini.app/A", .file, Data()), ("LLMmini.app/a", .file, Data())],
            [("LLMmini.app/é", .file, Data()), ("LLMmini.app/e\u{301}", .file, Data())],
            [("LLMmini.app/a", .file, Data()), ("LLMmini.app/a/b", .file, Data())],
            [("LLMmini.app/link", .symlink, Data("../../escape".utf8))],
            [("LLMmini.app/link", .symlink, Data("/etc/passwd".utf8))],
            [("LLMmini.app/a", .symlink, Data("b".utf8)), ("LLMmini.app/b", .symlink, Data("a".utf8))]
        ]
        for rows in bad { XCTAssertThrowsError(try extract(zip(rows)), "\(rows.map(\.0))") }
    }
    func testArchiveRetainsValidFrameworkLinks() throws {
        let bytes = try zip([("LLMmini.app/Contents/Frameworks/F.framework/Versions/A/F", .file, Data("binary".utf8)),
            ("LLMmini.app/Contents/Frameworks/F.framework/Versions/Current", .symlink, Data("A".utf8)),
            ("LLMmini.app/Contents/Frameworks/F.framework/F", .symlink, Data("Versions/Current/F".utf8))])
        let app = try extract(bytes)
        XCTAssertEqual(try Data(contentsOf: app.url.appendingPathComponent("Contents/Frameworks/F.framework/F")), Data("binary".utf8))
        XCTAssertEqual(try FileManager.default.destinationOfSymbolicLink(atPath: app.url.appendingPathComponent("Contents/Frameworks/F.framework/Versions/Current").path), "A")
    }
    func testMalformedZIPHeadersAndDeclaredSymlinkAllocationAreRejectedBeforeWriting() throws {
        var bytes = try zip([("LLMmini.app/link", .symlink, Data("a".utf8)), ("LLMmini.app/a", .file, Data("x".utf8))])
        let original = bytes
        // Local compressed size claims 4GiB while central directory stays tiny.
        for index in 18..<22 { bytes[index] = 255 }
        XCTAssertThrowsError(try extract(bytes))
        XCTAssertThrowsError(try extract(original.dropLast(22)))
        var comment = original; comment[comment.count - 2] = 1; comment.append(0)
        XCTAssertThrowsError(try extract(comment))
        var count = original; count[count.count - 12] = 99
        XCTAssertThrowsError(try extract(count))
    }
    func testSnapshotRejectsTruncationAndDoesNotReadPastTheSizeLimit() throws {
        let stage = try directory(), fd = try stage.createFile("zip")
        defer { close(fd) }
        try FileHandle(fileDescriptor: fd, closeOnDealloc: false).write(contentsOf: Data("fixture".utf8))
        XCTAssertThrowsError(try AppUpdateArchive.snapshot(fd, expectedBytes: 8))
        XCTAssertEqual(try AppUpdateArchive.snapshot(fd, expectedBytes: 7), Data("fixture".utf8))
        XCTAssertEqual(ftruncate(fd, AppUpdateLimits.archive + 1), 0)
        XCTAssertThrowsError(try AppUpdateArchive.snapshot(fd, expectedBytes: AppUpdateLimits.archive + 1))
    }
    private func bundle(in parent: AppUpdateDirectory, name: String, build: String, identifier: String = "com.llmini.update.fixture", executable: String = "Fixture") throws -> AppUpdateDirectory {
        let app = try parent.createDirectory(name), contents = try app.createDirectory("Contents"), macOS = try contents.createDirectory("MacOS")
        let data = try PropertyListSerialization.data(fromPropertyList: ["CFBundleIdentifier": identifier, "CFBundleVersion": build,
            "CFBundleExecutable": executable, "CFBundlePackageType": "APPL"], format: .xml, options: 0)
        try contents.write(data, name: "Info.plist")
        try FileManager.default.copyItem(atPath: "/usr/bin/true", toPath: macOS.url.appendingPathComponent(executable).path)
        let process = Process(); process.executableURL = URL(fileURLWithPath: "/usr/bin/codesign")
        TestProcessRegistry.shared.register(process)
        process.arguments = ["--force", "--sign", "-", "--identifier", identifier, "--requirements", "=designated => identifier \"\(identifier)\"", app.url.path]
        process.standardOutput = FileHandle.nullDevice; process.standardError = FileHandle.nullDevice
        try process.run(); process.waitUntilExit(); XCTAssertEqual(process.terminationStatus, 0)
        return app
    }
    private func signFixture(_ url: URL, identifier: String, entitlements: [String: Any] = [:], runtime: Bool = true) throws {
        let policy = TestFixtureDirectory.root.appendingPathComponent("entitlements-\(UUID()).plist")
        try PropertyListSerialization.data(fromPropertyList: entitlements, format: .xml, options: 0).write(to: policy)
        defer { try? FileManager.default.removeItem(at: policy) }
        let process = Process(); TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/usr/bin/codesign")
        process.arguments = ["--force", "--sign", "-", "--timestamp=none", "--identifier", identifier,
            "--entitlements", policy.path] + (runtime ? ["--options", "runtime"] : []) + [url.path]
        process.standardOutput = FileHandle.nullDevice; process.standardError = FileHandle.nullDevice
        try process.run(); process.waitUntilExit()
        guard process.terminationStatus == 0 else { throw AppUpdateFailure.signature }
    }
    private static let fixtureID = "io.github.abgitdev.llmmini.dev999"
    private static let fixtureEntitlements: [String: Bool] = [
        "com.apple.security.cs.disable-library-validation": true, "com.apple.security.device.audio-input": true]
    private func adHocBundle(in parent: AppUpdateDirectory, name: String, build: String,
                             identifier: String = fixtureID, version: String = "1.0.0") throws -> AppUpdateDirectory {
        let app = try bundle(in: parent, name: name, build: build, identifier: identifier, executable: "LLMmini")
        let info = app.url.appendingPathComponent("Contents/Info.plist")
        var values = try XCTUnwrap(PropertyListSerialization.propertyList(from: Data(contentsOf: info), format: nil) as? [String: Any])
        values["CFBundleShortVersionString"] = version
        try PropertyListSerialization.data(fromPropertyList: values, format: .xml, options: 0).write(to: info)
        for (name, suffix) in [("LLMiniGitSandboxHelper", "git-helper"), ("LLMiniUpdateHelper", "update-helper")] {
            let helper = app.url.appendingPathComponent("Contents/MacOS/" + name)
            try FileManager.default.copyItem(atPath: suffix == "git-helper" ? "/usr/bin/false" : "/usr/bin/true", toPath: helper.path)
            try signFixture(helper, identifier: identifier + "." + suffix)
        }
        let frameworks = app.url.appendingPathComponent("Contents/Frameworks")
        try FileManager.default.createDirectory(at: frameworks, withIntermediateDirectories: true)
        let source = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("Vendor/llama.framework")
        let nested = frameworks.appendingPathComponent("llama.framework")
        try FileManager.default.copyItem(at: source, to: nested)
        try signFixture(nested, identifier: "org.ggml.llama")
        try signFixture(app.url, identifier: identifier, entitlements: Self.fixtureEntitlements)
        return app
    }
    private func archiveFixture(_ app: AppUpdateDirectory) throws -> Data {
        let archive = try Archive(data: Data(), accessMode: .create)
        let enumerator = try XCTUnwrap(FileManager.default.enumerator(at: app.url,
            includingPropertiesForKeys: [.isDirectoryKey, .isSymbolicLinkKey]))
        var urls: [URL] = []
        for case let url as URL in enumerator { urls.append(url) }
        for url in urls.sorted(by: { $0.path < $1.path }) {
            let path = "LLMmini.app/" + String(url.path.dropFirst(app.url.path.count + 1))
            let values = try url.resourceValues(forKeys: [.isDirectoryKey, .isSymbolicLinkKey])
            let type: Entry.EntryType, data: Data
            if values.isSymbolicLink == true {
                type = .symlink; data = Data(try FileManager.default.destinationOfSymbolicLink(atPath: url.path).utf8)
            } else if values.isDirectory == true { type = .directory; data = Data() }
            else { type = .file; data = try Data(contentsOf: url) }
            let permissions = (try FileManager.default.attributesOfItem(atPath: url.path)[.posixPermissions] as? NSNumber)?.uint16Value
            try archive.addEntry(with: path, type: type, uncompressedSize: Int64(data.count), permissions: permissions,
                compressionMethod: .deflate) { offset, count in
                data.subdata(in: Int(offset)..<min(Int(offset) + count, data.count))
            }
        }
        return try XCTUnwrap(archive.data)
    }
    private struct RunningIdentityCapture: Decodable {
        let requirement: AppUpdateCodeRequirement
        let process: AppUpdateProcessIdentity
    }
    private func runningIdentityProbe() throws -> URL {
        let scratch = try directory(), main = scratch.url.appendingPathComponent("main.swift")
        try Data(#"""
        import Foundation
        import Darwin
        struct Capture: Encodable {
            let requirement: AppUpdateCodeRequirement
            let process: AppUpdateProcessIdentity
        }
        let value = Capture(requirement: try AppUpdateCodeIdentity.runningRequirement(),
                            process: AppUpdateProcessIdentity.read(getpid())!)
        FileHandle.standardOutput.write(try JSONEncoder().encode(value))
        """#.utf8).write(to: main)
        let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
        let executable = scratch.url.appendingPathComponent("IdentityProbe")
        let compiler = Process(); TestProcessRegistry.shared.register(compiler)
        compiler.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        compiler.arguments = ["swiftc", "-module-cache-path", scratch.url.appendingPathComponent("modules").path,
            root.appendingPathComponent("LLMiniUpdateHelper/UpdateTransaction.swift").path,
            root.appendingPathComponent("LLMini/Services/DarwinDirectoryEntry.swift").path, main.path, "-o", executable.path]
        let log = scratch.url.appendingPathComponent("compiler.log")
        _ = FileManager.default.createFile(atPath: log.path, contents: nil)
        let handle = try FileHandle(forWritingTo: log); defer { try? handle.close() }
        compiler.standardOutput = handle; compiler.standardError = handle
        try compiler.run(); compiler.waitUntilExit()
        guard compiler.terminationStatus == 0 else { throw AppUpdateFailure.launch }
        return executable
    }
    private func captureRunningIdentity(_ app: AppUpdateDirectory) throws -> RunningIdentityCapture {
        let root = try directory(), home = root.url.appendingPathComponent("home")
        try FileManager.default.createDirectory(at: home.appendingPathComponent("tmp"), withIntermediateDirectories: true)
        func quoted(_ value: String) throws -> String {
            String(decoding: try JSONSerialization.data(withJSONObject: value, options: [.fragmentsAllowed, .withoutEscapingSlashes]), as: UTF8.self)
        }
        let library = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library")
        let profile = root.url.appendingPathComponent("host.sb")
        try Data(("(version 1)(allow default)(deny user-preference-read)(deny user-preference-write)"
            + "(deny mach-lookup (global-name \"com.apple.cfprefsd.agent\") (local-name \"com.apple.cfprefsd.agent\")"
            + " (global-name \"com.apple.cfprefsd.daemon\") (local-name \"com.apple.cfprefsd.daemon\"))"
            + "(deny file-write* (subpath " + (try quoted(library.path)) + "))"
            + "(deny file-read* (subpath " + (try quoted(library.appendingPathComponent("Preferences").path)) + "))").utf8).write(to: profile)
        let process = Process(); TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/usr/bin/sandbox-exec")
        process.arguments = ["-f", profile.path, app.url.appendingPathComponent("Contents/MacOS/LLMmini").path]
        process.environment = ["PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": home.path,
            "CFFIXED_USER_HOME": home.path, "TMPDIR": home.appendingPathComponent("tmp").path + "/"]
        let pipe = Pipe(); process.standardOutput = pipe; process.standardError = FileHandle.nullDevice
        try process.run()
        let bytes = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0, bytes.count <= AppUpdateLimits.record else { throw AppUpdateFailure.signature }
        let capture = try JSONDecoder().decode(RunningIdentityCapture.self, from: bytes)
        XCTAssertEqual(capture.process.pid, process.processIdentifier)
        XCTAssertFalse(capture.process.alive)
        return capture
    }
    @MainActor func testFailedUpdateDownloadRemovesOnlyItsNewPreparationStage() async throws {
        let parent = try directory(), old = try bundle(in: parent, name: "Installed.app", build: "292", executable: "LLMmini")
        let retained = try parent.createDirectory(".LLMmini-update-" + UUID().uuidString)
        try retained.write(Data("preserve rollback".utf8), name: "owner.txt")
        let dead = AppUpdateProcessIdentity(pid: Int32.max, seconds: 0, microseconds: 0)
        var abandoned: AppOwnedInstallationDirectory? = try .init(parent: parent,
            name: ".LLMmini-update-" + UUID().uuidString, kind: "app-update", owner: dead)
        let abandonedURL = try XCTUnwrap(abandoned).directory.url
        try XCTUnwrap(abandoned).directory.write(Data(repeating: 42, count: 16_384), name: "partial.zip")
        XCTAssertEqual(try XCTUnwrap(abandoned).directory.info("partial.zip")?.st_size, 16_384)
        abandoned = nil
        var rollbackOwner: AppOwnedInstallationDirectory? = try .init(parent: parent,
            name: ".LLMmini-update-" + UUID().uuidString, kind: "app-update", owner: dead)
        let rollback = try XCTUnwrap(rollbackOwner).directory
        let previousCandidate = try bundle(in: rollback, name: AppUpdateRecord.candidate, build: "293", executable: "LLMmini")
        var restored = AppUpdateRecord(nonce: UUID(), parent: dead, parentDirectory: parent.identity, stageDirectory: rollback.identity,
            appName: "Installed.app", oldApp: old.identity, newApp: previousCandidate.identity,
            requirement: try AppUpdateCodeIdentity.requirement(at: old.url), runningBuild: "292",
            bundleIdentifier: "com.llmini.update.fixture", newBuild: "293", replacementRequirement: try AppUpdateCodeIdentity.approveReplacement(previousCandidate, requirement: AppUpdateCodeIdentity.requirement(at: old.url)))
        restored.phase = .restored
        try rollback.write(try restored.encoded(), name: AppUpdateRecord.filename)
        XCTAssertEqual(flock(rollback.fd, LOCK_UN), 0)
        rollbackOwner = nil
        let p = try policy(), key = Curve25519.Signing.PrivateKey()
        let archive = URL(string: "https://github.com/\(p.owner)/\(p.repository)/releases/download/v293/app.zip")!
        respond(archive, .init(error: URLError(.networkConnectionLost)))
        var releases = 0
        let installer = AppUpdateInstaller(configuration: .init(policy: p, publicKey: key.publicKey.rawRepresentation,
            build: "292", bundleIdentifier: "com.llmini.update.fixture", bundleURL: old.url), network: network(),
            prepare: { AppUpdateWorkLease { releases += 1 } },
            runningRequirement: { try AppUpdateCodeIdentity.requirement(at: old.url) }, terminate: { XCTFail("Failed preparation cannot Quit") })
        do {
            try await installer.install(.init(build: "293", notes: "", archiveURL: archive,
                signatureURL: archive.appendingPathExtension("sig"), size: 20))
            XCTFail("Download must fail")
        } catch { XCTAssertEqual((error as? URLError)?.code, .networkConnectionLost) }
        XCTAssertEqual(releases, 1)
        XCTAssertFalse(FileManager.default.fileExists(atPath: abandonedURL.path), "A dead preparation's 16 KiB archive must be reclaimed")
        XCTAssertEqual(try parent.children(maximum: 10), [retained.url.lastPathComponent, rollback.url.lastPathComponent, "Installed.app"].sorted(),
            "A failed preparation must remove its archive and partial stage while retaining prior rollback data")
        XCTAssertEqual(try retained.read("owner.txt", maximum: 100), Data("preserve rollback".utf8))
    }

    func testStrictCodeIdentityBuildAndAtomicRollbackUseOnlyPinnedFixtureBundles() throws {
        let parent = try directory(), old = try bundle(in: parent, name: "Installed.app", build: "292"), stage = try parent.createDirectory("stage")
        let new = try bundle(in: stage, name: AppUpdateRecord.candidate, build: "293")
        let requirement = try AppUpdateCodeIdentity.requirement(at: old.url), running = try AppUpdateCodeIdentity.metadata(old)
        let approved = try AppUpdateCodeIdentity.approveReplacement(new, requirement: requirement)
        try AppUpdateCodeIdentity.validate(new, requirement: approved)
        try AppUpdateCodeIdentity.verifyNewer(new, current: old, expected: "293", running: running)
        XCTAssertThrowsError(try AppUpdateCodeIdentity.verifyNewer(new, current: old, expected: "294", running: running))
        XCTAssertThrowsError(try AppUpdateCodeIdentity.verifyNewer(new, current: old, expected: "293", running: .init(build: "294", identifier: running.identifier, executable: running.executable)))
        let wrong = try bundle(in: parent, name: "Wrong.app", build: "293", identifier: "com.llmini.wrong.fixture")
        XCTAssertThrowsError(try AppUpdateCodeIdentity.validate(wrong, requirement: requirement))
        let dead = AppUpdateProcessIdentity(pid: Int32.max, seconds: 0, microseconds: 0)
        let record = AppUpdateRecord(nonce: UUID(), parent: dead, parentDirectory: parent.identity, stageDirectory: stage.identity,
            appName: "Installed.app", oldApp: old.identity, newApp: new.identity, requirement: requirement,
            runningBuild: "292", bundleIdentifier: running.identifier, newBuild: "293", replacementRequirement: try AppUpdateCodeIdentity.approveReplacement(new, requirement: AppUpdateCodeIdentity.requirement(at: old.url)))
        try stage.write(try record.encoded(), name: AppUpdateRecord.filename)
        let transaction = try AppUpdateTransaction(stage: stage)
        try transaction.swap(); try transaction.validateInstalled()
        XCTAssertEqual(try AppUpdateCodeIdentity.metadata(AppUpdateDirectory(transaction.installedURL)).build, "293")
        XCTAssertEqual(try AppUpdateDirectory(parent: stage, name: AppUpdateRecord.candidate).identity, old.identity)
        try transaction.rollback(); try transaction.validateRestored()
        XCTAssertEqual(try AppUpdateCodeIdentity.metadata(AppUpdateDirectory(transaction.installedURL)).build, "292")
    }

    func testDevelopmentUpdaterUsesHostIdentityAndRejectsShippingCandidatesInBothDirections() throws {
        let live = try AppUpdateConfiguration.live()
        XCTAssertEqual(live.bundleIdentifier, Bundle.main.bundleIdentifier)
        XCTAssertEqual(live.bundleIdentifier, "io.github.abgitdev.llmmini.dev")
        let parent = try directory()
        let productionID = "io.github.abgitdev.llmmini"
        let developmentID = productionID + ".dev"
        for (currentID, otherID) in [(developmentID, productionID), (productionID, developmentID)] {
            let current = try bundle(in: parent, name: "Current-\(UUID()).app", build: "292", identifier: currentID)
            let matching = try bundle(in: parent, name: "Matching-\(UUID()).app", build: "293", identifier: currentID)
            let other = try bundle(in: parent, name: "Other-\(UUID()).app", build: "293", identifier: otherID)
            let running = try AppUpdateCodeIdentity.metadata(current)
            try AppUpdateCodeIdentity.verifyNewer(matching, current: current, expected: "293", running: running)
            XCTAssertThrowsError(try AppUpdateCodeIdentity.verifyNewer(other, current: current, expected: "293", running: running))
        }
    }
    func testLivingParentPreventsSwapAndTamperedBundleResourcesFailValidation() throws {
        let parent = try directory(), old = try bundle(in: parent, name: "Installed.app", build: "292"), stage = try parent.createDirectory("stage")
        let new = try bundle(in: stage, name: AppUpdateRecord.candidate, build: "293"), requirement = try AppUpdateCodeIdentity.requirement(at: old.url)
        let record = AppUpdateRecord(nonce: UUID(), parent: try XCTUnwrap(AppUpdateProcessIdentity.read(getpid())),
            parentDirectory: parent.identity, stageDirectory: stage.identity, appName: "Installed.app", oldApp: old.identity, newApp: new.identity,
            requirement: requirement, runningBuild: "292", bundleIdentifier: "com.llmini.update.fixture", newBuild: "293", replacementRequirement: try AppUpdateCodeIdentity.approveReplacement(new, requirement: AppUpdateCodeIdentity.requirement(at: old.url)))
        try stage.write(try record.encoded(), name: AppUpdateRecord.filename)
        XCTAssertThrowsError(try AppUpdateTransaction(stage: stage).swap())
        XCTAssertEqual(try AppUpdateDirectory(parent: parent, name: "Installed.app").identity, old.identity)
        let contents = try AppUpdateDirectory(parent: new, name: "Contents")
        let original = try contents.read("Info.plist", maximum: AppUpdateLimits.record)
        try contents.write(Data("tampered".utf8), name: "Info.plist", replacing: original)
        XCTAssertThrowsError(try AppUpdateCodeIdentity.validate(new, requirement: requirement))
    }
}

extension AppUpdateTests {
    func testAuthenticatedAdHocUpdatePinsAllCodeAndCompletesTheAtomicInstall() throws {
        let parent = try directory(), old = try adHocBundle(in: parent, name: "Installed.app", build: "292")
        let source = try adHocBundle(in: directory(), name: "Incoming.app", build: "293")
        let probe = try runningIdentityProbe()
        for app in [old, source] {
            let executable = app.url.appendingPathComponent("Contents/MacOS/LLMmini")
            try FileManager.default.removeItem(at: executable); try FileManager.default.copyItem(at: probe, to: executable)
            try signFixture(app.url, identifier: Self.fixtureID, entitlements: Self.fixtureEntitlements)
        }
        let runningApp = try captureRunningIdentity(old)
        let key = Curve25519.Signing.PrivateKey(), bytes = try archiveFixture(source), stage = try parent.createDirectory("stage")
        let candidate = try AppUpdateArchive.extractVerified(bytes, signature: key.signature(for: bytes), publicKey: key.publicKey.rawRepresentation, into: stage)
        let current = runningApp.requirement
        XCTAssertNil(current.leafCertificate); XCTAssertNotNil(current.adHoc)
        let approved = try AppUpdateCodeIdentity.approveReplacement(candidate, requirement: current)
        XCTAssertNotEqual(current.codeHash, approved.codeHash, "A new ad-hoc build has its own code hash")
        XCTAssertEqual(approved.adHoc?.helpers, ["LLMiniGitSandboxHelper", "LLMiniUpdateHelper"])
        XCTAssertGreaterThan(approved.adHoc?.components.count ?? 0, 4, "Universal fixture helpers must cover non-host slices too")
        let record = AppUpdateRecord(nonce: UUID(), parent: runningApp.process,
            parentDirectory: parent.identity, stageDirectory: stage.identity, appName: "Installed.app", oldApp: old.identity,
            newApp: candidate.identity, requirement: current, runningBuild: "292", bundleIdentifier: Self.fixtureID,
            newBuild: "293", replacementRequirement: approved)
        try stage.write(try record.encoded(), name: AppUpdateRecord.filename)
        let transaction = try AppUpdateTransaction(stage: stage)
        try transaction.swap(); try transaction.validateInstalled()
        let own = try XCTUnwrap(AppUpdateProcessIdentity.read(getpid()))
        try transaction.save(.launching, launched: own)
        try transaction.acceptAcknowledgement(.init(nonce: record.nonce, process: own, build: "293"))
        XCTAssertEqual(transaction.record.phase, .acknowledged)
        XCTAssertEqual(try AppUpdateCodeIdentity.metadata(AppUpdateDirectory(transaction.installedURL)).build, "293")
        XCTAssertThrowsError(try transaction.rollback())
    }

    @MainActor
    func testAdHocInstallerRejectsWrongEd25519KeyAndTamperingBeforeAnyHandoff() async throws {
        for tamper in [false, true] {
            let parent = try directory(), old = try adHocBundle(in: parent, name: "Installed.app", build: "292")
            let incoming = try adHocBundle(in: directory(), name: "Incoming.app", build: "293")
            let key = Curve25519.Signing.PrivateKey(), other = Curve25519.Signing.PrivateKey()
            let original = try archiveFixture(incoming)
            let bytes = tamper ? original + Data([0]) : original
            let signature = try (tamper ? key : other).signature(for: original)
            let p = try policy(), url = URL(string: "https://github.com/\(p.owner)/\(p.repository)/releases/download/v293/fixture.zip")!
            respond(url, .init(bytes: bytes)); respond(url.appendingPathExtension("sig"), .init(bytes: Data(signature.base64EncodedString().utf8)))
            var released = 0
            let installer = AppUpdateInstaller(configuration: .init(policy: p, publicKey: key.publicKey.rawRepresentation,
                build: "292", bundleIdentifier: Self.fixtureID, bundleURL: old.url), network: network(),
                prepare: { AppUpdateWorkLease { released += 1 } },
                runningRequirement: { try AppUpdateCodeIdentity.requirement(at: old.url) },
                terminate: { XCTFail("An unauthenticated archive must never request Quit") })
            do {
                try await installer.install(.init(build: "293", notes: "", archiveURL: url,
                    signatureURL: url.appendingPathExtension("sig"), size: Int64(bytes.count)))
                XCTFail("Unauthenticated archive accepted")
            } catch AppUpdateFailure.signature {} catch { XCTFail("Expected the existing signature failure: \(error)") }
            XCTAssertEqual(released, 1)
            XCTAssertEqual(try parent.children(maximum: 20), ["Installed.app"])
            try AppUpdateCodeIdentity.validate(old, requirement: AppUpdateCodeIdentity.requirement(at: old.url))
        }
    }

    func testSignedAdHocArchivesRejectIdentityPrivilegeVersionAndNestedCodeChanges() throws {
        let parent = try directory(), old = try adHocBundle(in: parent, name: "Installed.app", build: "292")
        let requirement = try AppUpdateCodeIdentity.requirement(at: old.url), running = try AppUpdateCodeIdentity.metadata(old)
        let key = Curve25519.Signing.PrivateKey()
        for scenario in ["different-id", "lower-build", "equal-build", "lower-version", "extra-entitlement", "helper-entitlement",
                         "broken-nested", "swapped-helper", "extra-helper", "missing-helper", "weaker-runtime"] {
            let build = scenario == "lower-build" ? "291" : scenario == "equal-build" ? "292" : "293"
            let identifier = scenario == "different-id" ? "io.github.abgitdev.llmmini.dev998" : Self.fixtureID
            let incoming = try adHocBundle(in: directory(), name: "Incoming.app", build: build,
                identifier: identifier, version: scenario == "lower-version" ? "0.9.0" : "1.0.0")
            let helper = incoming.url.appendingPathComponent("Contents/MacOS/LLMiniUpdateHelper")
            if scenario == "extra-entitlement" {
                var grants: [String: Any] = Self.fixtureEntitlements
                grants["com.apple.security.cs.allow-jit"] = true
                try signFixture(incoming.url, identifier: identifier, entitlements: grants)
            } else if scenario == "helper-entitlement" {
                try signFixture(helper, identifier: identifier + ".update-helper", entitlements: ["com.apple.security.cs.allow-jit": true])
                try signFixture(incoming.url, identifier: identifier, entitlements: Self.fixtureEntitlements)
            } else if scenario == "swapped-helper" || scenario == "extra-helper" || scenario == "missing-helper" {
                if scenario == "swapped-helper" {
                    try FileManager.default.removeItem(at: helper)
                    try FileManager.default.copyItem(at: incoming.url.appendingPathComponent("Contents/MacOS/LLMiniGitSandboxHelper"), to: helper)
                } else if scenario == "extra-helper" {
                    try FileManager.default.copyItem(at: helper, to: incoming.url.appendingPathComponent("Contents/MacOS/ExtraHelper"))
                } else { try FileManager.default.removeItem(at: helper) }
                try signFixture(incoming.url, identifier: identifier, entitlements: Self.fixtureEntitlements)
            } else if scenario == "weaker-runtime" {
                try signFixture(incoming.url, identifier: identifier, entitlements: Self.fixtureEntitlements, runtime: false)
            } else if scenario == "broken-nested" {
                let nested = incoming.url.appendingPathComponent("Contents/Frameworks/llama.framework/Versions/A/llama")
                var bytes = try Data(contentsOf: nested); bytes[4_096] ^= 1; try bytes.write(to: nested)
            }
            let bytes = try archiveFixture(incoming), stage = try directory()
            let candidate = try AppUpdateArchive.extractVerified(bytes, signature: key.signature(for: bytes), publicKey: key.publicKey.rawRepresentation, into: stage)
            XCTAssertThrowsError(try {
                _ = try AppUpdateCodeIdentity.approveReplacement(candidate, requirement: requirement)
                try AppUpdateCodeIdentity.verifyNewer(candidate, current: old, expected: "293", running: running)
            }(), scenario)
            try AppUpdateCodeIdentity.validate(old, requirement: requirement)
        }
    }

    func testApprovedAdHocCandidateCannotBeResignedOrHaveItsHelperSwappedBeforeInstall() throws {
        let parent = try directory(), old = try adHocBundle(in: parent, name: "Installed.app", build: "292")
        let incoming = try adHocBundle(in: directory(), name: "Incoming.app", build: "293")
        let requirement = try AppUpdateCodeIdentity.requirement(at: old.url)
        let approved = try AppUpdateCodeIdentity.approveReplacement(incoming, requirement: requirement)
        let source = incoming.url.appendingPathComponent("Contents/MacOS/LLMiniGitSandboxHelper")
        let destination = incoming.url.appendingPathComponent("Contents/MacOS/LLMiniUpdateHelper")
        try FileManager.default.removeItem(at: destination); try FileManager.default.copyItem(at: source, to: destination)
        try signFixture(destination, identifier: Self.fixtureID + ".update-helper")
        try signFixture(incoming.url, identifier: Self.fixtureID, entitlements: Self.fixtureEntitlements)
        XCTAssertThrowsError(try AppUpdateCodeIdentity.validate(incoming, requirement: approved), "Even a newly valid signature cannot replace the Ed25519-approved code")
        try AppUpdateCodeIdentity.validate(old, requirement: requirement)
    }

    func testCertificateSignedCodeKeepsItsExactDesignatedRequirementAndLeaf() throws {
        let code = URL(fileURLWithPath: "/usr/bin/true")
        let requirement = try AppUpdateCodeIdentity.requirement(at: code)
        XCTAssertNotNil(requirement.leafCertificate); XCTAssertNil(requirement.adHoc)
        try AppUpdateCodeIdentity.validateCode(at: code, requirement: requirement)
        XCTAssertThrowsError(try AppUpdateCodeIdentity.validateCode(at: URL(fileURLWithPath: "/usr/bin/false"), requirement: requirement))
        XCTAssertThrowsError(try AppUpdateCodeIdentity.validateCode(at: code,
            requirement: .init(data: requirement.data, leafCertificate: Data("wrong leaf".utf8))))
        XCTAssertEqual(try JSONDecoder().decode(AppUpdateCodeRequirement.self, from: JSONEncoder().encode(requirement)), requirement)
    }

    func testRollbackStillRestoresWhenTheJournalCannotBeWritten() throws {
        let parent = try directory(), old = try bundle(in: parent, name: "Installed.app", build: "292"), stage = try parent.createDirectory("stage")
        let new = try bundle(in: stage, name: AppUpdateRecord.candidate, build: "293")
        let record = AppUpdateRecord(nonce: UUID(), parent: .init(pid: Int32.max, seconds: 0, microseconds: 0),
            parentDirectory: parent.identity, stageDirectory: stage.identity, appName: "Installed.app", oldApp: old.identity, newApp: new.identity,
            requirement: try AppUpdateCodeIdentity.requirement(at: old.url), runningBuild: "292", bundleIdentifier: "com.llmini.update.fixture", newBuild: "293", replacementRequirement: try AppUpdateCodeIdentity.approveReplacement(new, requirement: AppUpdateCodeIdentity.requirement(at: old.url)))
        try stage.write(try record.encoded(), name: AppUpdateRecord.filename)
        let transaction = try AppUpdateTransaction(stage: stage)
        try transaction.swap()
        // Simulate the journal becoming unavailable after the durable exchange.
        XCTAssertEqual(unlinkat(stage.fd, AppUpdateRecord.filename, 0), 0)
        try transaction.rollback(); try transaction.validateRestored()
        XCTAssertEqual(try AppUpdateDirectory(parent: parent, name: "Installed.app").identity, old.identity)
    }
    func testAcknowledgementBindsNonceBuildAndProcessAndAcceptsReorderedJSON() throws {
        let parent = try directory(), old = try bundle(in: parent, name: "Installed.app", build: "292"), stage = try parent.createDirectory("stage")
        let new = try bundle(in: stage, name: AppUpdateRecord.candidate, build: "293"), own = try XCTUnwrap(AppUpdateProcessIdentity.read(getpid()))
        let record = AppUpdateRecord(nonce: UUID(), parent: .init(pid: Int32.max, seconds: 0, microseconds: 0),
            parentDirectory: parent.identity, stageDirectory: stage.identity, appName: "Installed.app", oldApp: old.identity, newApp: new.identity,
            requirement: try AppUpdateCodeIdentity.requirement(at: old.url), runningBuild: "292", bundleIdentifier: "com.llmini.update.fixture", newBuild: "293", replacementRequirement: try AppUpdateCodeIdentity.approveReplacement(new, requirement: AppUpdateCodeIdentity.requirement(at: old.url)))
        try stage.write(try record.encoded(), name: AppUpdateRecord.filename)
        let transaction = try AppUpdateTransaction(stage: stage); try transaction.swap(); try transaction.save(.launching, launched: own)
        for ack in [AppUpdateAcknowledgement(nonce: UUID(), process: own, build: "293"), .init(nonce: record.nonce, process: own, build: "292"),
                    .init(nonce: record.nonce, process: .init(pid: own.pid, seconds: own.seconds + 1, microseconds: own.microseconds), build: "293")] {
            XCTAssertThrowsError(try transaction.acceptAcknowledgement(ack))
        }
        let ack = AppUpdateAcknowledgement(nonce: record.nonce, process: own, build: "293")
        let encoder = JSONEncoder(); encoder.outputFormatting = [.sortedKeys, .prettyPrinted]
        XCTAssertEqual(try JSONDecoder().decode(AppUpdateAcknowledgement.self, from: encoder.encode(ack)), ack)
        try transaction.acceptAcknowledgement(ack)
        XCTAssertEqual(transaction.record.phase, .acknowledged)
        XCTAssertThrowsError(try transaction.rollback())
    }
    func testPinnedBundleSubstitutionCannotBeValidatedOrRestoredByAnOldPath() throws {
        let parent = try directory(), old = try bundle(in: parent, name: "Installed.app", build: "292")
        let requirement = try AppUpdateCodeIdentity.requirement(at: old.url)
        try FileManager.default.moveItem(at: old.url, to: parent.url.appendingPathComponent("Moved.app"))
        _ = try bundle(in: parent, name: "Installed.app", build: "293")
        XCTAssertThrowsError(try AppUpdateCodeIdentity.validate(old, requirement: requirement))
        XCTAssertFalse(AppUpdateProcessIdentity(pid: getpid(), seconds: 0, microseconds: 0).alive)
    }
    func testImplicitDirectoryAndSymlinkExpansionWorkAreBounded() throws {
        let rows = (0..<220).map { i in
            ("LLMmini.app/p\(i)/" + (0..<100).map { "d\($0)" }.joined(separator: "/") + "/file", Entry.EntryType.file, Data())
        }
        XCTAssertThrowsError(try extract(zip(rows)))
        var links: [(String, Entry.EntryType, Data)] = [("LLMmini.app/d/", .directory, Data()), ("LLMmini.app/L0", .symlink, Data("d".utf8))]
        for i in 1...24 { links.append(("LLMmini.app/L\(i)", .symlink, Data("L\(i-1)/../L\(i-1)".utf8))) }
        XCTAssertThrowsError(try extract(zip(links)))
    }
    func testReleaseZIPCreatedByTheWorkflowPassesTheSameArchiveChecks() throws {
        let parent = try directory(), app = try parent.createDirectory("LLMmini.app"), contents = try app.createDirectory("Contents")
        try contents.write(Data("fixture".utf8), name: "resource.txt")
        let framework = try contents.createDirectory("Fixture.framework"), versions = try framework.createDirectory("Versions"), a = try versions.createDirectory("A")
        let binary = try a.createFile("Fixture", mode: 0o755)
        try FileHandle(fileDescriptor: binary, closeOnDealloc: false).write(contentsOf: Data("fixture executable".utf8)); close(binary)
        XCTAssertEqual(symlinkat("A", versions.fd, "Current"), 0)
        XCTAssertEqual(symlinkat("Versions/Current/Fixture", framework.fd, "Fixture"), 0)
        let process = Process(); process.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        TestProcessRegistry.shared.register(process)
        let output = parent.url.appendingPathComponent("fixture.zip")
        process.arguments = ["-c", "-k", "--keepParent", "--norsrc", app.url.path, output.path]
        process.standardOutput = FileHandle.nullDevice; process.standardError = FileHandle.nullDevice
        try process.run(); process.waitUntilExit(); XCTAssertEqual(process.terminationStatus, 0)
        let extracted = try extract(Data(contentsOf: output))
        XCTAssertEqual(try Data(contentsOf: extracted.url.appendingPathComponent("Contents/resource.txt")), Data("fixture".utf8))
        let link = extracted.url.appendingPathComponent("Contents/Fixture.framework/Fixture")
        XCTAssertEqual(try Data(contentsOf: link), Data("fixture executable".utf8))
        let mode = try FileManager.default.attributesOfItem(atPath: link.path)[.posixPermissions] as? NSNumber
        XCTAssertEqual((mode?.uint16Value ?? 0) & 0o777, 0o755)
        let attributes = try FileManager.default.attributesOfItem(atPath: output.path)
        XCTAssertGreaterThan(attributes[.size] as? Int ?? 0, 0)
    }
}

extension AppUpdateTests {
    func testPublishedAcknowledgementCannotBeRolledBackAfterDirectorySyncFailure() throws {
        let parent = try directory(), old = try bundle(in: parent, name: "Installed.app", build: "292"), stage = try parent.createDirectory("stage")
        let new = try bundle(in: stage, name: AppUpdateRecord.candidate, build: "293"), own = try XCTUnwrap(AppUpdateProcessIdentity.read(getpid()))
        let record = AppUpdateRecord(nonce: UUID(), parent: .init(pid: Int32.max, seconds: 0, microseconds: 0),
            parentDirectory: parent.identity, stageDirectory: stage.identity, appName: "Installed.app", oldApp: old.identity, newApp: new.identity,
            requirement: try AppUpdateCodeIdentity.requirement(at: old.url), runningBuild: "292", bundleIdentifier: "com.llmini.update.fixture", newBuild: "293", replacementRequirement: try AppUpdateCodeIdentity.approveReplacement(new, requirement: AppUpdateCodeIdentity.requirement(at: old.url)))
        try stage.write(try record.encoded(), name: AppUpdateRecord.filename)
        let transaction = try AppUpdateTransaction(stage: stage, writeRecord: { directory, bytes, expected in
            let next = try JSONDecoder().decode(AppUpdateRecord.self, from: bytes)
            try directory.write(bytes, name: AppUpdateRecord.filename, replacing: expected, synchronize: { fd in
                if next.phase == .acknowledged, fd == directory.fd { errno = EIO; return -1 }
                return fsync(fd)
            })
        })
        try transaction.swap(); try transaction.save(.launching, launched: own)
        XCTAssertThrowsError(try transaction.acceptAcknowledgement(.init(nonce: record.nonce, process: own, build: "293")))
        XCTAssertEqual(transaction.record.phase, .acknowledged)
        XCTAssertEqual(try AppUpdateRecord.read(in: stage).phase, .acknowledged)
        XCTAssertThrowsError(try transaction.rollback())
        try transaction.validateInstalled()
    }
}

extension AppUpdateTests {
    @MainActor func testUpdateStartupFenceRejectsUnavailableStorageAndWaitsForAcceptance() async throws {
        var releases = 0, acknowledgements = 0, usable = false
        let lease = AppUpdateWorkLease { releases += 1 }
        var finish: CheckedContinuation<Bool, Never>?
        let gate = AppUpdateStartupGate(lease: lease, usable: { usable }, acknowledge: {
            acknowledgements += 1
            return await withCheckedContinuation { finish = $0 }
        })
        gate.windowReady(); await Task.yield()
        XCTAssertEqual(acknowledgements, 0); XCTAssertTrue(gate.pending); XCTAssertEqual(releases, 0)
        usable = true; gate.windowReady(); gate.windowReady()
        for _ in 0..<100 where finish == nil { await Task.yield() }
        XCTAssertEqual(acknowledgements, 1); XCTAssertTrue(gate.pending)
        finish?.resume(returning: true); finish = nil
        for _ in 0..<100 where gate.pending { await Task.yield() }
        XCTAssertFalse(gate.pending); XCTAssertEqual(releases, 1)
        gate.windowReady(); XCTAssertEqual(releases, 1)
    }
    // Foundation Process delivers exit bookkeeping through its launch run loop.
    // Keep launch/poll/reap on that loop across the async polling suspensions.
    @MainActor func testHelperRefusesToSwapWhenTheParentQuitWasCancelledAndReapsItsOwnChild() async throws {
        let parent = try directory(), old = try bundle(in: parent, name: "Installed.app", build: "292"), stage = try parent.createDirectory("stage")
        let new = try bundle(in: stage, name: AppUpdateRecord.candidate, build: "293")
        let record = AppUpdateRecord(nonce: UUID(), parent: try XCTUnwrap(AppUpdateProcessIdentity.read(getpid())),
            parentDirectory: parent.identity, stageDirectory: stage.identity, appName: "Installed.app", oldApp: old.identity, newApp: new.identity,
            requirement: try AppUpdateCodeIdentity.requirement(at: old.url), runningBuild: "292", bundleIdentifier: "com.llmini.update.fixture", newBuild: "293", replacementRequirement: try AppUpdateCodeIdentity.approveReplacement(new, requirement: AppUpdateCodeIdentity.requirement(at: old.url)))
        try stage.write(try record.encoded(), name: AppUpdateRecord.filename)
        let process = Process()
        TestProcessRegistry.shared.register(process)
        process.executableURL = Bundle.main.bundleURL.appendingPathComponent("Contents/MacOS/LLMiniUpdateHelper")
        process.arguments = ["--transaction", stage.url.path]
        process.standardInput = FileHandle.nullDevice; process.standardOutput = FileHandle.nullDevice; process.standardError = FileHandle.nullDevice
        try process.run()
        let identity = AppUpdateProcessIdentity.read(process.processIdentifier)
        defer {
            if process.isRunning, let identity, identity.matches { _ = kill(identity.pid, SIGKILL) }
            process.waitUntilExit()
        }
        let deadline = ContinuousClock.now + .seconds(25)
        while process.isRunning, ContinuousClock.now < deadline { try await Task.sleep(for: .milliseconds(25)) }
        if process.isRunning, let identity, identity.matches { _ = kill(identity.pid, SIGKILL); XCTFail("Helper exceeded its parent-exit deadline") }
        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 1)
        XCTAssertNotNil(try stage.info("ready.json"))
        XCTAssertEqual(try AppUpdateDirectory(parent: parent, name: "Installed.app").identity, old.identity)
        XCTAssertEqual(try AppUpdateDirectory(parent: stage, name: AppUpdateRecord.candidate).identity, new.identity)
        if let identity { XCTAssertFalse(identity.alive) }
    }
}

extension AppUpdateTests {
    func testProcessLifecycleProofNeedsTheDebugHostAndAnExplicitOptIn() {
        let host = ProcessLifecycleProofGate.hostBundleIdentifier, key = ProcessLifecycleProofGate.optInKey
        XCTAssertEqual(host, "io.github.abgitdev.llmmini.dev")
        XCTAssertTrue(ProcessLifecycleProofGate.permits(bundleIdentifier: host, environment: [key: "1"]))
        XCTAssertFalse(ProcessLifecycleProofGate.permits(bundleIdentifier: host, environment: [:]))
        XCTAssertFalse(ProcessLifecycleProofGate.permits(bundleIdentifier: host, environment: [key: "0"]))
        XCTAssertFalse(ProcessLifecycleProofGate.permits(bundleIdentifier: host,
            environment: ["LLMINI_TEST_HOST": "1", "LLMINI_PROCESS_LIFECYCLE_PROOF": "update"]))
        for other in ["io.github.abgitdev.llmmini", host + "292", host + ".tests", nil] {
            XCTAssertFalse(ProcessLifecycleProofGate.permits(bundleIdentifier: other, environment: [key: "1"]))
        }
    }

    func testKilledHostReapsDetachedCommandWithoutRelaunch() async throws {
        let fixture = try directory()
        let root = fixture.url.appendingPathComponent("project")
        let home = fixture.url.appendingPathComponent("home")
        for directory in [root, home, home.appendingPathComponent("tmp")] {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        }
        try Data("""
            import os, time
            if os.fork():
                os._exit(0)
            os.setsid()
            if os.fork():
                os._exit(0)
            with open("child.pid", "w") as marker:
                marker.write(str(os.getpid()))
            time.sleep(60)
            """.utf8).write(to: root.appendingPathComponent("detach.py"))
        XCTAssertEqual(Bundle.main.bundleIdentifier, ProcessLifecycleProofGate.hostBundleIdentifier)
        let host = Process(), exit = FoundationProcessExit()
        TestProcessRegistry.shared.register(host)
        host.executableURL = try XCTUnwrap(Bundle.main.executableURL)
        host.currentDirectoryURL = fixture.url
        host.environment = [
            "PATH": "/usr/bin:/bin", "HOME": home.path, "CFFIXED_USER_HOME": home.path,
            "TMPDIR": home.appendingPathComponent("tmp").path + "/",
            "LLMINI_TEST_HOST": "1", "LLMINI_TEST_PREF_ISOLATION": "1",
            "LLMINI_PROCESS_LIFECYCLE_PROOF": "crash",
            "LLMINI_PROCESS_LIFECYCLE_DIRECTORY": fixture.url.path,
            ProcessLifecycleProofGate.optInKey: "1"
        ]
        host.standardInput = FileHandle.nullDevice
        host.standardOutput = FileHandle.nullDevice
        host.standardError = FileHandle.nullDevice
        host.terminationHandler = { _ in exit.signal() }
        var child: TerminalBackgroundProcesses.Identity?
        defer {
            if host.isRunning { _ = Darwin.kill(host.processIdentifier, SIGKILL) }
            _ = exit.wait(seconds: 2)
            if let child, child.matches() { _ = Darwin.kill(child.pid, SIGKILL) }
            _ = TerminalBackgroundProcesses(storageURL: fixture.url.appendingPathComponent("terminal-processes.json")).recover()
        }
        try host.run()
        let deadline = ContinuousClock.now + .seconds(10)
        let ready = fixture.url.appendingPathComponent("ready-crash.json")
        while host.isRunning, !FileManager.default.fileExists(atPath: ready.path), ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: ready.path),
            (try? String(contentsOf: fixture.url.appendingPathComponent("failure.txt"), encoding: .utf8)) ?? "Crash host did not become ready")
        let childText = try String(contentsOf: root.appendingPathComponent("child.pid"), encoding: .utf8)
        let pid = try XCTUnwrap(Int32(childText.trimmingCharacters(in: .whitespacesAndNewlines)))
        TestProcessRegistry.shared.register(pid: pid)
        child = try XCTUnwrap(TerminalBackgroundProcesses.Identity.capture(pid))
        XCTAssertTrue(host.isRunning)
        XCTAssertEqual(Darwin.kill(host.processIdentifier, SIGKILL), 0)
        await exit.wait()
        let cleanupDeadline = ContinuousClock.now + .seconds(3)
        while child?.matches() == true, ContinuousClock.now < cleanupDeadline {
            try await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertFalse(child?.matches() == true, "A detached command survived the host's SIGKILL")
    }

    /// Exercises the shipped helper, including its parent-exit handshake and
    /// both LaunchServices relaunch paths. All bundles and receipts are owned.
    @MainActor func testRealHelperRelaunchesNewAndRestoredAppsWithIndependentResponsibility() async throws {
        guard ProcessLifecycleProofGate.permits(bundleIdentifier: Bundle.main.bundleIdentifier,
                                                environment: ProcessInfo.processInfo.environment) else {
            throw XCTSkip("Debug test host with \(ProcessLifecycleProofGate.optInKey)=1 and an isolated sandbox profile required")
        }
        let profile = try XCTUnwrap(ProcessInfo.processInfo.environment["LLMINI_TEST_FS_SANDBOX_PROFILE"])
        let compilerRoot = try directory()
        let source = compilerRoot.url.appendingPathComponent("Fixture.m")
        try Data(#"""
        #import <AppKit/AppKit.h>
        #import <unistd.h>
        int main(int argc, const char **argv) { @autoreleasepool {
            NSMutableArray *arguments = [NSMutableArray array];
            for (int index = 0; index < argc; index++) [arguments addObject:[NSString stringWithUTF8String:argv[index]]];
            NSApplication *app = NSApplication.sharedApplication;
            [app setActivationPolicy:NSApplicationActivationPolicyAccessory];
            NSBundle *bundle = NSBundle.mainBundle;
            NSString *build = [bundle objectForInfoDictionaryKey:@"CFBundleVersion"];
            NSURL *root = [bundle.bundleURL URLByDeletingLastPathComponent];
            NSData *data = [NSJSONSerialization dataWithJSONObject:@{@"pid":@(getpid()), @"arguments":arguments, @"home":NSHomeDirectory()} options:0 error:NULL];
            [data writeToURL:[root URLByAppendingPathComponent:[NSString stringWithFormat:@"launch-%@.json", build]] atomically:YES];
            if ([[bundle objectForInfoDictionaryKey:@"FixtureExit"] boolValue]) {
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC), dispatch_get_main_queue(), ^{ exit(0); });
            }
            [app run];
        } return 0; }
        """#.utf8).write(to: source)
        let executable = compilerRoot.url.appendingPathComponent("Fixture")
        let compiler = Process(); compiler.executableURL = URL(fileURLWithPath: "/usr/bin/clang")
        TestProcessRegistry.shared.register(compiler)
        compiler.arguments = ["-fobjc-arc", "-framework", "AppKit", source.path, "-o", executable.path]
        compiler.standardOutput = FileHandle.nullDevice; compiler.standardError = FileHandle.nullDevice
        try compiler.run(); compiler.waitUntilExit(); XCTAssertEqual(compiler.terminationStatus, 0)
        for failLaunch in [false, true] {
            let parent = try directory(), old = try bundle(in: parent, name: "Installed.app", build: "292")
            let new = try bundle(in: parent, name: "Incoming.app", build: "293")
            for app in [old, new] {
                let binary = app.url.appendingPathComponent("Contents/MacOS/Fixture")
                try FileManager.default.removeItem(at: binary); try FileManager.default.copyItem(at: executable, to: binary)
                if app.identity == new.identity, failLaunch {
                    let info = app.url.appendingPathComponent("Contents/Info.plist")
                    var plist = try XCTUnwrap(PropertyListSerialization.propertyList(from: Data(contentsOf: info), format: nil) as? [String: Any])
                    plist["FixtureExit"] = true
                    try PropertyListSerialization.data(fromPropertyList: plist, format: .xml, options: 0).write(to: info)
                }
                let sign = Process(); sign.executableURL = URL(fileURLWithPath: "/usr/bin/codesign")
                TestProcessRegistry.shared.register(sign)
                sign.arguments = ["--force", "--sign", "-", "--identifier", "com.llmini.update.fixture", "--requirements", "=designated => identifier \"com.llmini.update.fixture\"", app.url.path]
                sign.standardOutput = FileHandle.nullDevice; sign.standardError = FileHandle.nullDevice
                try sign.run(); sign.waitUntilExit(); XCTAssertEqual(sign.terminationStatus, 0)
            }
            let home = parent.url.appendingPathComponent("home"), project = parent.url.appendingPathComponent("project")
            try FileManager.default.createDirectory(at: home.appendingPathComponent("tmp"), withIntermediateDirectories: true)
            try FileManager.default.createDirectory(at: home.appendingPathComponent("Library/Preferences"), withIntermediateDirectories: true)
            var host: NSRunningApplication?
            var helperIdentity: AppUpdateProcessIdentity?, childIdentity: AppUpdateProcessIdentity?
            var applications: [NSRunningApplication] = []
            defer {
                for application in applications where !application.isTerminated { _ = application.forceTerminate() }
                if let helperIdentity, helperIdentity.matches { _ = kill(helperIdentity.pid, SIGKILL) }
                if let childIdentity, childIdentity.matches { _ = kill(childIdentity.pid, SIGKILL) }
                if let host, !host.isTerminated { _ = host.forceTerminate() }
                if let bytes = try? parent.read("owner-update.json", maximum: AppUpdateLimits.record),
                   let identity = try? JSONDecoder().decode(AppUpdateProcessIdentity.self, from: bytes), identity.matches {
                    _ = kill(identity.pid, SIGKILL)
                    let deadline = ProcessInfo.processInfo.systemUptime + 3
                    while identity.alive, ProcessInfo.processInfo.systemUptime < deadline { Thread.sleep(forTimeInterval: 0.025) }
                }
                let recovery = TerminalBackgroundProcesses(storageURL: parent.url.appendingPathComponent("terminal-processes.json"), coalitionContainment: true)
                XCTAssertTrue(recovery.recover(), "Private fixture recovery must join children even after failed preparation")
                for application in NSWorkspace.shared.runningApplications where application.bundleURL == parent.url.appendingPathComponent("Installed.app") {
                    TestProcessRegistry.shared.register(application)
                    _ = application.forceTerminate()
                }
            }
            TestProcessRegistry.shared.registerApplicationLaunch(at: parent.url.appendingPathComponent("Installed.app"))
            // Own the exact private bundle before open can hand it to LaunchServices.
            // Ready JSON is validation, not the first opportunity to own the app.
            TestProcessRegistry.shared.registerApplicationLaunch(at: Bundle.main.bundleURL)
            let launch = Process(), launchExit = FoundationProcessExit()
            TestProcessRegistry.shared.register(launch)
            launch.executableURL = URL(fileURLWithPath: "/usr/bin/open")
            launch.arguments = ["-n", "-g", "-j", "-a", Bundle.main.bundleURL.path,
                "--stdout", parent.url.appendingPathComponent("host.log").path,
                "--stderr", parent.url.appendingPathComponent("host.err.log").path]
            let environment = ["LLMINI_TEST_HOST": "1", "LLMINI_TEST_PREF_ISOLATION": "1",
                "LLMINI_TEST_FS_SANDBOX_PROFILE": profile, "HOME": home.path, "CFFIXED_USER_HOME": home.path,
                "TMPDIR": home.appendingPathComponent("tmp").path + "/", "LLMINI_PROCESS_LIFECYCLE_PROOF": "update",
                "LLMINI_PROCESS_LIFECYCLE_DIRECTORY": parent.url.path,
                ProcessLifecycleProofGate.optInKey: "1"]
            for key in environment.keys.sorted() { launch.arguments! += ["--env", key + "=" + environment[key]!] }
            launch.arguments! += ["--args", "-modelLibraryRootPaths", "()", "-modelLibrarySecurityScopedBookmarks", "{}", "-ApplePersistenceIgnoreState", "YES"]
            launch.standardInput = FileHandle.nullDevice; launch.standardOutput = FileHandle.nullDevice; launch.standardError = FileHandle.nullDevice
            launch.terminationHandler = { _ in launchExit.signal() }
            try launch.run()
            guard launchExit.wait(seconds: 5) else {
                launch.terminate(); _ = launchExit.wait(seconds: 1); throw AppUpdateFailure.launch
            }
            XCTAssertEqual(launch.terminationStatus, 0)
            let readyURL = parent.url.appendingPathComponent("ready-update.json")
            let preparationDeadline = ContinuousClock.now + .seconds(20)
            while !FileManager.default.fileExists(atPath: readyURL.path), ContinuousClock.now < preparationDeadline {
                try await Task.sleep(for: .milliseconds(25))
            }
            let ready = try XCTUnwrap(try JSONSerialization.jsonObject(with: Data(contentsOf: readyURL)) as? [String: Any])
            XCTAssertEqual(ready["home"] as? String, home.path); XCTAssertEqual(ready["project"] as? String, project.path)
            XCTAssertEqual(ready["bundleID"] as? String, ProcessLifecycleProofGate.hostBundleIdentifier)
            let hostPID = try XCTUnwrap(ready["pid"] as? Int32)
            host = try XCTUnwrap(NSRunningApplication(processIdentifier: hostPID))
            registerOwnedApplication(host!)
            let stage = try AppUpdateDirectory(URL(fileURLWithPath: XCTUnwrap(ready["stage"] as? String)))
            let record = try AppUpdateRecord.read(in: stage)
            let childPID = try XCTUnwrap(Int32(try String(contentsOf: project.appendingPathComponent("child.pid"), encoding: .utf8).trimmingCharacters(in: .whitespacesAndNewlines)))
            TestProcessRegistry.shared.register(pid: childPID)
            childIdentity = try XCTUnwrap(AppUpdateProcessIdentity.read(childPID))
            XCTAssertTrue(childIdentity?.alive == true)
            XCTAssertNil(try stage.info("ready.json"), "Staging cannot launch a helper before approved Quit")
            try parent.write(Data(), name: "go-update")
            print("UPDATE STAGED HANDOFF \(parent.url.path) parent=\(record.parent.pid) rollback=\(failLaunch)")
            let deadline = ContinuousClock.now + .seconds(40)
            var acknowledged = false, completed = false
            while ContinuousClock.now < deadline {
                if helperIdentity == nil, let data = try? stage.read("ready.json", maximum: AppUpdateLimits.record) {
                    helperIdentity = try JSONDecoder().decode(AppUpdateProcessIdentity.self, from: data)
                    TestProcessRegistry.shared.register(pid: helperIdentity!.pid)
                    XCTAssertFalse(childIdentity?.alive == true, "The approved coalition sweep must finish before helper launch")
                }
                for build in ["293", "292"] {
                    if let data = try? parent.read("launch-\(build).json", maximum: AppUpdateLimits.record),
                       let json = try JSONSerialization.jsonObject(with: data) as? [String: Any], let pid = json["pid"] as? Int32,
                       !applications.contains(where: { $0.processIdentifier == pid }), let application = NSRunningApplication(processIdentifier: pid) {
                        applications.append(application)
                        registerOwnedApplication(application)
                        XCTAssertEqual(json["home"] as? String, home.path)
                        typealias Query = @convention(c) (pid_t) -> pid_t
                        let symbol = try XCTUnwrap(dlsym(UnsafeMutableRawPointer(bitPattern: -2), "responsibility_get_pid_responsible_for_pid"))
                        let responsible = unsafeBitCast(symbol, to: Query.self)(pid)
                        print("UPDATE RESPONSIBILITY build=\(build) pid=\(pid) responsible=\(responsible) arguments=\(json["arguments"] ?? "missing")")
                        XCTAssertEqual(responsible, pid)
                        if build == "293", !failLaunch {
                            XCTAssertEqual((json["arguments"] as? [String])?.dropFirst(), ["--update-ack", stage.url.path, "--update-nonce", record.nonce.uuidString][...])
                        }
                    }
                }
                // The helper atomically replaces its journal. A transient strict
                // changedFile read is retried, as in the real acknowledgement.
                if let current = try? AppUpdateRecord.read(in: stage) {
                    if !failLaunch, !acknowledged, current.phase == .launching, let launched = current.launched,
                       applications.contains(where: { $0.processIdentifier == launched.pid }) {
                        try stage.write(try JSONEncoder().encode(AppUpdateAcknowledgement(nonce: record.nonce, process: launched, build: "293")), name: "ack.json")
                        acknowledged = true
                    }
                    if !failLaunch, current.phase == .acknowledged { completed = true; break }
                    if failLaunch, current.phase == .restored, applications.contains(where: { $0.bundleURL == old.url && !$0.isTerminated }) { completed = true; break }
                }
                try await Task.sleep(for: .milliseconds(50))
            }
            XCTAssertTrue(completed, "Real helper relaunch did not complete")
            XCTAssertEqual(try AppUpdateCodeIdentity.metadata(AppUpdateDirectory(parent: parent, name: "Installed.app")).build, failLaunch ? "292" : "293")
            if !failLaunch { XCTAssertEqual(applications.count, 1) }
            else { XCTAssertTrue(FileManager.default.fileExists(atPath: parent.url.appendingPathComponent("launch-292.json").path)) }
            for application in applications where !application.isTerminated { _ = application.forceTerminate() }
            let stopDeadline = ContinuousClock.now + .seconds(5)
            while (applications.contains { !$0.isTerminated } || helperIdentity?.alive == true || host?.isTerminated == false), ContinuousClock.now < stopDeadline {
                try await Task.sleep(for: .milliseconds(25))
            }
            XCTAssertFalse(applications.contains { !$0.isTerminated }); XCTAssertFalse(helperIdentity?.alive == true)
            XCTAssertTrue(host?.isTerminated == true); XCTAssertFalse(childIdentity?.alive == true)
        }
    }
}

extension AppUpdateTests {
    func testThreeAcknowledgedUpdatesKeepExactlyTheNewestPreviousBundle() throws {
        let parent = try directory()
        _ = try bundle(in: parent, name: "Installed.app", build: "292")
        let unrelated = try parent.createDirectory(".LLMmini-update-" + UUID().uuidString)
        try unrelated.write(Data("owner file".utf8), name: "keep.txt")
        let linked = ".LLMmini-update-" + UUID().uuidString
        XCTAssertEqual(symlinkat(unrelated.url.lastPathComponent, parent.fd, linked), 0)
        var stages: [AppUpdateDirectory] = []
        for build in 293...295 {
            let old = try AppUpdateDirectory(parent: parent, name: "Installed.app")
            let stage = try parent.createDirectory(".LLMmini-update-" + UUID().uuidString)
            stages.append(stage)
            let new = try bundle(in: stage, name: AppUpdateRecord.candidate, build: String(build))
            let record = AppUpdateRecord(nonce: UUID(), parent: .init(pid: Int32.max, seconds: 0, microseconds: 0),
                parentDirectory: parent.identity, stageDirectory: stage.identity, appName: "Installed.app", oldApp: old.identity, newApp: new.identity,
                requirement: try AppUpdateCodeIdentity.requirement(at: old.url), runningBuild: String(build - 1),
                bundleIdentifier: "com.llmini.update.fixture", newBuild: String(build), replacementRequirement: try AppUpdateCodeIdentity.approveReplacement(new, requirement: AppUpdateCodeIdentity.requirement(at: old.url)))
            try stage.write(try record.encoded(), name: AppUpdateRecord.filename)
            try stage.write(try JSONEncoder().encode(AppUpdateProcessIdentity(pid: Int32.max, seconds: 0, microseconds: 0)), name: "ready.json")
            try stage.write(Data("downloaded archive fixture".utf8), name: "update.zip")
            let transaction = try AppUpdateTransaction(stage: stage)
            XCTAssertThrowsError(try AppUpdateRecovery.prune(after: transaction))
            try transaction.swap()
            let child = Process(); child.executableURL = URL(fileURLWithPath: "/bin/sleep"); child.arguments = ["10"]
            TestProcessRegistry.shared.register(child)
            try child.run()
            let identity = try XCTUnwrap(AppUpdateProcessIdentity.read(child.processIdentifier))
            defer { if child.isRunning, identity.matches { _ = kill(identity.pid, SIGKILL) }; child.waitUntilExit() }
            try transaction.save(.launching, launched: identity)
            let ack = AppUpdateAcknowledgement(nonce: record.nonce, process: identity, build: String(build))
            try stage.write(try JSONEncoder().encode(ack), name: "ack.json")
            try transaction.acceptAcknowledgement(ack)
            if build == 294 {
                let retained = stage.url.appendingPathComponent(AppUpdateRecord.candidate)
                let saved = parent.url.appendingPathComponent("SavedPrevious.app")
                try FileManager.default.moveItem(at: retained, to: saved)
                _ = try bundle(in: stage, name: AppUpdateRecord.candidate, build: "293")
                XCTAssertThrowsError(try AppUpdateRecovery.prune(after: transaction))
                XCTAssertNotNil(try parent.info(stages[0].url.lastPathComponent))
                try FileManager.default.removeItem(at: retained)
                try FileManager.default.moveItem(at: saved, to: retained)
            }
            try AppUpdateRecovery.prune(after: transaction)
            try transaction.validateInstalled()
            for previous in stages.dropLast() { XCTAssertNil(try parent.info(previous.url.lastPathComponent)) }
            XCTAssertEqual(try AppUpdateDirectory(parent: stage, name: AppUpdateRecord.candidate).identity, old.identity)
            XCTAssertEqual(try AppUpdateCodeIdentity.metadata(AppUpdateDirectory(parent: stage, name: AppUpdateRecord.candidate)).build, String(build - 1))
            XCTAssertEqual(try unrelated.read("keep.txt", maximum: 100), Data("owner file".utf8))
            XCTAssertEqual((try parent.info(linked)?.st_mode ?? 0) & S_IFMT, S_IFLNK)
            if identity.matches { _ = kill(identity.pid, SIGTERM) }; child.waitUntilExit()
        }
        let remaining = try parent.children(maximum: 100).filter { $0.hasPrefix(".LLMmini-update-") && $0 != unrelated.url.lastPathComponent && $0 != linked }
        XCTAssertEqual(remaining, [try XCTUnwrap(stages.last).url.lastPathComponent])
    }
    func testRecoveryNeverRemovesModifiedOrUnrecognizedStages() throws {
        let parent = try directory(), old = try bundle(in: parent, name: "Installed.app", build: "292")
        let first = try parent.createDirectory(".LLMmini-update-" + UUID().uuidString)
        let middle = try bundle(in: first, name: AppUpdateRecord.candidate, build: "293")
        let dead = AppUpdateProcessIdentity(pid: Int32.max, seconds: 0, microseconds: 0)
        let requirement = try AppUpdateCodeIdentity.requirement(at: old.url)
        var older = AppUpdateRecord(nonce: UUID(), parent: dead, parentDirectory: parent.identity, stageDirectory: first.identity,
            appName: "Installed.app", oldApp: old.identity, newApp: middle.identity, requirement: requirement, runningBuild: "292", bundleIdentifier: "com.llmini.update.fixture", newBuild: "293", replacementRequirement: try AppUpdateCodeIdentity.approveReplacement(middle, requirement: AppUpdateCodeIdentity.requirement(at: old.url)))
        try first.write(try older.encoded(), name: AppUpdateRecord.filename)
        let one = try AppUpdateTransaction(stage: first); try one.swap()
        older.phase = .acknowledged; older.launched = dead
        try first.write(try older.encoded(), name: AppUpdateRecord.filename, replacing: first.read(AppUpdateRecord.filename, maximum: AppUpdateLimits.record))
        try first.write(try JSONEncoder().encode(dead), name: "ready.json")
        try first.write(try JSONEncoder().encode(AppUpdateAcknowledgement(nonce: older.nonce, process: dead, build: "293")), name: "ack.json")
        try first.write(Data("unrecognized".utf8), name: "owner.txt")
        let second = try parent.createDirectory(".LLMmini-update-" + UUID().uuidString)
        let newest = try bundle(in: second, name: AppUpdateRecord.candidate, build: "294")
        let own = try XCTUnwrap(AppUpdateProcessIdentity.read(getpid()))
        let next = AppUpdateRecord(nonce: UUID(), parent: dead, parentDirectory: parent.identity, stageDirectory: second.identity,
            appName: "Installed.app", oldApp: middle.identity, newApp: newest.identity, requirement: try AppUpdateCodeIdentity.requirement(at: parent.url.appendingPathComponent("Installed.app")), runningBuild: "293", bundleIdentifier: "com.llmini.update.fixture", newBuild: "294", replacementRequirement: try AppUpdateCodeIdentity.approveReplacement(newest, requirement: AppUpdateCodeIdentity.requirement(at: parent.url.appendingPathComponent("Installed.app"))))
        try second.write(try next.encoded(), name: AppUpdateRecord.filename)
        let two = try AppUpdateTransaction(stage: second); try two.swap(); try two.save(.launching, launched: own); try two.acknowledge(own)
        try AppUpdateRecovery.prune(after: two)
        XCTAssertEqual(try first.read("owner.txt", maximum: 100), Data("unrecognized".utf8))
        XCTAssertEqual(unlinkat(first.fd, "owner.txt", 0), 0)
        // Even a valid journal cannot authorize deleting a substituted bundle.
        try FileManager.default.moveItem(at: first.url.appendingPathComponent(AppUpdateRecord.candidate), to: parent.url.appendingPathComponent("Retained.app"))
        let substitute = try bundle(in: first, name: AppUpdateRecord.candidate, build: "292")
        XCTAssertThrowsError(try AppUpdateRecovery.prune(after: two))
        XCTAssertEqual(try AppUpdateDirectory(parent: first, name: AppUpdateRecord.candidate).identity, substitute.identity)
        XCTAssertEqual(try AppUpdateDirectory(parent: second, name: AppUpdateRecord.candidate).identity, middle.identity)
    }
}


extension AppUpdateTests {
    @MainActor
    func testAutomaticCheckOwnerReleasesWhileDisabled() async throws {
        weak var released: AppUpdates?
        do {
            let updates = AppUpdates(configuration: configuration(try policy()),
                defaults: MemoryOnlyTestDefaults(values: [AppUpdates.automaticKey: false]), network: network())
            released = updates
            updates.startAutomaticChecks()
            try await Task.sleep(for: .milliseconds(30))
        }
        for _ in 0..<30 where released != nil { try await Task.sleep(for: .milliseconds(5)) }
        let ownerRetained = released != nil
        await released?.cancelAndJoin()
        XCTAssertFalse(ownerRetained, "A disabled hourly sleep must not retain its owner")
    }

    @MainActor
    func testEnablingAutomaticChecksWakesWithoutHourlyPolling() async throws {
        let p = try policy(); respond(p.latest, .init(status: 404))
        let defaults = MemoryOnlyTestDefaults(values: [AppUpdates.automaticKey: false])
        let updates = AppUpdates(configuration: configuration(p), defaults: defaults, network: network())
        updates.startAutomaticChecks()
        try await Task.sleep(for: .milliseconds(30))
        XCTAssertNil(defaults.object(forKey: AppUpdates.lastAttemptKey))
        updates.automatic = true
        for _ in 0..<300 where HTTP.state.lock.withLock({ HTTP.state.requests.filter { $0.url == p.latest }.isEmpty }) {
            try await Task.sleep(for: .milliseconds(5))
        }
        await updates.cancelAndJoin()
        XCTAssertNotNil(defaults.object(forKey: AppUpdates.lastAttemptKey), "Enabling checks must wake the dormant owner")
        XCTAssertEqual(HTTP.state.lock.withLock { HTTP.state.requests.filter { $0.url == p.latest }.count }, 1)
    }
}
