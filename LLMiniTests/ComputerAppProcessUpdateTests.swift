import AppKit
import Darwin
import XCTest
@testable import LLMini

/// The decision that admits a running process as the allowed application.
/// Kernel facts and code signers are inputs: no real process is touched.
final class ComputerAppProcessUpdateTests: XCTestCase {
    private let bundle = "com.example.Browser"
    private let launched = "/Applications/Example Browser.app/Contents/MacOS/Example Browser"
    private let bundleURL = URL(fileURLWithPath: "/Applications/Example Browser.app")
    /// Where a browser that was updated on disk while running keeps executing:
    /// a private copy of its old bundle.
    private let clone = "/private/var/folders/xy/abc/X/com.example.Browser.code_sign_clone/"
        + "code_sign_clone.Q1w2E3/Example Browser.app.bundle/Contents/MacOS/Example Browser"
    private let signer = ComputerAppCodeSigner(identifier: "com.example.Browser", team: "TEAM123456")

    private func facts(_ path: String, seconds: UInt64 = 1_700_000_000, micros: UInt64 = 250_000)
        -> ComputerAppProcessIdentity.KernelFacts {
        .init(startSeconds: seconds, startMicroseconds: micros, executablePath: path)
    }

    private func identity(pid: pid_t = 4_321, kernel: ComputerAppProcessIdentity.KernelFacts?,
                          bundleURL: URL?? = nil,
                          running: ComputerAppCodeSigner?, onBundle: ComputerAppCodeSigner?,
                          signerReads: UnsafeMutablePointer<Int>? = nil) -> ComputerAppProcessIdentity? {
        ComputerAppProcessIdentity.identity(
            bundleIdentifier: bundle, pid: pid, launchedExecutablePath: launched,
            bundleURL: bundleURL ?? self.bundleURL, kernel: kernel,
            runningSigner: { _ in signerReads?.pointee += 1; return running },
            bundleSigner: { _ in signerReads?.pointee += 1; return onBundle })
    }

    func testEqualPathsAreAdmittedWithoutReadingAnySignature() throws {
        var reads = 0
        let admitted = try XCTUnwrap(identity(kernel: facts(launched), running: nil, onBundle: nil,
                                              signerReads: &reads))
        XCTAssertEqual(admitted.processID, 4_321)
        XCTAssertEqual(admitted.bundleIdentifier, bundle)
        XCTAssertEqual(admitted.startSeconds, 1_700_000_000)
        XCTAssertEqual(admitted.startMicroseconds, 250_000)
        XCTAssertEqual(admitted.executablePath, launched)
        XCTAssertEqual(reads, 0, "Equal paths need no signature check")
    }

    func testProcessUpdatedOnDiskKeepsTheIdentityItHadBefore() throws {
        let before = try XCTUnwrap(identity(kernel: facts(launched), running: nil, onBundle: nil))
        let after = try XCTUnwrap(identity(kernel: facts(clone), running: signer, onBundle: signer),
            "Its running code is signed by the same team and identifier as the bundle AppKit names")
        XCTAssertEqual(after, before, "One process keeps one identity through an on-disk update")
        XCTAssertEqual(after.hashValue, before.hashValue)
        XCTAssertEqual(after.executablePath, launched)
        XCTAssertTrue(after.isValid)
    }

    func testDifferentPathIsRefusedUnlessTheRunningCodeIsThatApplication() {
        let otherTeam = ComputerAppCodeSigner(identifier: signer.identifier, team: "OTHER98765")
        let otherIdentifier = ComputerAppCodeSigner(identifier: "com.example.Other", team: signer.team)
        let adHoc = ComputerAppCodeSigner(identifier: signer.identifier, team: nil)
        let emptyTeam = ComputerAppCodeSigner(identifier: signer.identifier, team: "")
        let cases: [(String, ComputerAppCodeSigner?, ComputerAppCodeSigner?)] = [
            ("unsigned or invalid running code", nil, signer),
            ("ad-hoc running code", adHoc, signer),
            ("ad-hoc running code and bundle", adHoc, adHoc),
            ("an empty team", emptyTeam, emptyTeam),
            ("another team", otherTeam, signer),
            ("another signing identifier", otherIdentifier, signer),
            ("an unreadable bundle", signer, nil),
            ("a bundle signed by another team", signer, otherTeam),
        ]
        for (label, running, onBundle) in cases {
            XCTAssertNil(identity(kernel: facts(clone), running: running, onBundle: onBundle),
                         "Refused: \(label)")
        }
        XCTAssertNil(identity(kernel: facts(clone), bundleURL: .some(nil), running: signer, onBundle: signer),
                     "Refused: AppKit names no bundle")
    }

    func testNoKernelFactsOrNoProcessIsRefused() {
        XCTAssertNil(identity(kernel: nil, running: signer, onBundle: signer))
        XCTAssertNil(identity(pid: 1, kernel: facts(launched), running: signer, onBundle: signer))
        XCTAssertNil(identity(pid: 0, kernel: facts(clone), running: signer, onBundle: signer))
    }

    func testAnotherBirthOrPidIsAnotherIdentity() throws {
        let original = try XCTUnwrap(identity(kernel: facts(launched), running: nil, onBundle: nil))
        let reborn = try XCTUnwrap(identity(kernel: facts(clone, seconds: 1_700_000_100),
                                            running: signer, onBundle: signer))
        let rebornMicros = try XCTUnwrap(identity(kernel: facts(launched, micros: 250_001),
                                                  running: nil, onBundle: nil))
        let otherPid = try XCTUnwrap(identity(pid: 4_322, kernel: facts(clone), running: signer, onBundle: signer))
        XCTAssertNotEqual(reborn, original, "A recycled pid or a relaunch has another birth")
        XCTAssertNotEqual(rebornMicros, original)
        XCTAssertNotEqual(otherPid, original, "Another instance has another pid")
    }

    func testInvalidKernelFactsAreRefusedOnEitherPath() {
        XCTAssertNil(identity(kernel: facts(launched, seconds: 0), running: nil, onBundle: nil))
        XCTAssertNil(identity(kernel: facts(clone, micros: 1_000_000), running: signer, onBundle: signer))
    }

    /// Read-only check against one running application, opt in only:
    /// `TEST_RUNNER_LLMINI_LIVE_PROCESS_IDENTITY_BUNDLE=<bundle identifier>`.
    /// It reads AppKit, the kernel and Security about that process and changes nothing.
    func testLiveRunningApplicationIdentityWhenRequested() throws {
        guard let bundleIdentifier = ProcessInfo.processInfo.environment["LLMINI_LIVE_PROCESS_IDENTITY_BUNDLE"],
              !bundleIdentifier.isEmpty else {
            throw XCTSkip("Set LLMINI_LIVE_PROCESS_IDENTITY_BUNDLE to check a running application")
        }
        let applications = NSRunningApplication.runningApplications(withBundleIdentifier: bundleIdentifier)
            .filter { !$0.isTerminated }
        guard applications.count == 1, let application = applications.first else {
            throw XCTSkip("\(bundleIdentifier) runs \(applications.count) times; one instance is needed")
        }
        let pid = application.processIdentifier
        var buffer = [UInt8](repeating: 0, count: 4 * Int(PATH_MAX))
        let count = buffer.withUnsafeMutableBytes { proc_pidpath(pid, $0.baseAddress, UInt32($0.count)) }
        let kernelPath = count > 0 ? String(decoding: buffer[..<Int(count)], as: UTF8.self) : "?"
        let appKitPath = application.executableURL?.standardizedFileURL.resolvingSymlinksInPath().path ?? "?"
        let started = Date()
        let running = ComputerAppCodeSigner.running(pid)
        let runningMs = Int(Date().timeIntervalSince(started) * 1_000)
        let onBundle = application.bundleURL.flatMap(ComputerAppCodeSigner.bundle)
        let live = ComputerAppProcessIdentity.live(bundleIdentifier: bundleIdentifier)
        print("LIVE-IDENTITY pid=\(pid) pathsEqual=\(kernelPath == appKitPath) kernel=\(kernelPath)")
        print("LIVE-IDENTITY appKit=\(appKitPath)")
        print("LIVE-IDENTITY running=\(String(describing: running)) (\(runningMs) ms) bundle=\(String(describing: onBundle))")
        print("LIVE-IDENTITY identity=\(String(describing: live))")
        XCTAssertNotNil(live, "The running application is admitted")
        XCTAssertEqual(live?.executablePath, appKitPath)
    }
}
