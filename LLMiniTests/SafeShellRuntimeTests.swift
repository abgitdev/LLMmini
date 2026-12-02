import Darwin
import Foundation
import XCTest
@testable import LLMini

final class SafeShellRuntimeTests: XCTestCase {
    override class func setUp() {
        super.setUp()
        TestProcessRegistry.shared.install()
    }

    func testCancelledRunnerDoesNotLaunchHelper() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let marker = root.appendingPathComponent("unexpected-launch")
        let helper = try makeExecutable(in: root, body: "touch unexpected-launch")
        let runner = SafeShellRunner(helperURL: helper)
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await runner.run(
                rootURL: root,
                workingDirectory: nil,
                program: .pwd,
                arguments: []
            )
        }
        do {
            _ = try await task.value
            XCTFail("An already cancelled command must not start a helper")
        } catch is CancellationError {}
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
    }

    private final class StreamCollector: @unchecked Sendable {
        private let lock = NSLock()
        private var chunks: [(SafeShellStream, Data)] = []

        func append(_ stream: SafeShellStream, _ data: Data) {
            lock.lock()
            chunks.append((stream, data))
            lock.unlock()
        }

        func text(for stream: SafeShellStream) -> String {
            lock.lock()
            let data = chunks.filter { $0.0 == stream }.reduce(into: Data()) { $0.append($1.1) }
            lock.unlock()
            return String(data: data, encoding: .utf8) ?? ""
        }
    }

    func testPolicyClassifiesAndRejectsNonAllowlistedCommands() throws {
        XCTAssertEqual(SafeShellCommandPolicy.classify(programName: "curl"), .network)
        XCTAssertEqual(SafeShellCommandPolicy.classify(programName: "rm"), .destructive)
        XCTAssertEqual(SafeShellCommandPolicy.classify(programName: "python"), .unsupported)
        XCTAssertEqual(SafeShellCommandPolicy.classify(programName: "grep"), .readOnly)

        XCTAssertThrowsError(
            try SafeShellCommandPolicy.validate(program: .ls, arguments: ["-R"])
        )
        XCTAssertThrowsError(
            try SafeShellCommandPolicy.validate(program: .head, arguments: ["/etc/passwd"])
        )
        XCTAssertThrowsError(
            try SafeShellCommandPolicy.validate(program: .head, arguments: ["../secret"])
        )
        XCTAssertThrowsError(
            try SafeShellCommandPolicy.validate(program: .grep, arguments: ["-r", "x", "Sources"])
        )
        XCTAssertNoThrow(
            try SafeShellCommandPolicy.validate(
                program: .grep,
                arguments: ["-n", "needle", "Sources/File.swift"]
            )
        )
    }

    func testHeadAndTailShorthandNormalizeBeforePathValidation() throws {
        let head = try SafeShellCommandPolicy.validate(
            program: .head,
            arguments: ["-80", "Sources/File.swift"]
        )
        XCTAssertEqual(head.arguments, ["-n", "80", "Sources/File.swift"])
        XCTAssertEqual(head.pathArgumentIndexes, [2])

        let tail = try SafeShellCommandPolicy.validate(
            program: .tail,
            arguments: ["-50", "Sources/File.swift"]
        )
        XCTAssertEqual(tail.arguments, ["-n", "50", "Sources/File.swift"])
        XCTAssertEqual(tail.pathArgumentIndexes, [2])
    }

    func testHeadShorthandKeepsPathSafetyErrorsTyped() {
        for unsafePath in ["/etc/passwd", "../x"] {
            XCTAssertThrowsError(
                try SafeShellCommandPolicy.validate(
                    program: .head,
                    arguments: ["-80", unsafePath]
                )
            ) { error in
                XCTAssertEqual(
                    error as? SafeShellPolicyError,
                    .unsafePath(unsafePath)
                )
            }
        }
    }

    func testGrammarFailureNamesReceivedReasonAndCorrectForm() {
        XCTAssertThrowsError(
            try SafeShellCommandPolicy.validate(
                program: .head,
                arguments: ["--lines=80", "note.txt"]
            )
        ) { error in
            let message = error.localizedDescription
            XCTAssertTrue(message.contains("--lines=80 note.txt"), message)
            XCTAssertTrue(message.contains("first option"), message)
            XCTAssertTrue(message.contains("Use: head -n N"), message)
        }
    }

    @MainActor
    func testBlockedCommandNeverRequestsApprovalOrLaunchesHelper() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(in: root, body: "exit 99")
        var approvalCount = 0
        let toolbox = SafeShellToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: SafeShellRunner(helperURL: helper),
            requestApproval: { _, _ in approvalCount += 1; return true },
            onEvent: { _, _, _, _ in }
        )

        let result = try await toolbox.dispatch(arguments: [
            "program": .string("rm"),
            "arguments": .array([.string("note.txt")]),
        ])

        XCTAssertEqual(approvalCount, 0)
        XCTAssertTrue(result.contains("destructive command is blocked"), result)
    }

    @MainActor
    func testProductionRouterDoesNotRegisterRemovedSafeShell() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(in: root, body: "printf ok")
        let agent = AgentToolbox(
            root: root,
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )
        let shell = SafeShellToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: SafeShellRunner(helperURL: helper),
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )
        let router = AgentToolRouter(agent: agent, shell: shell)
        let runtime = try router.makeUnifiedRuntime()
        let definitions = await runtime.definitions
        XCTAssertFalse(definitions.contains { $0.name == SafeShellToolbox.toolName })
        XCTAssertFalse(router.toolSpecs.contains { spec in
            (spec["function"] as? [String: any Sendable])?["name"] as? String == SafeShellToolbox.toolName
        })
        let rejected = await runtime.execute(
            .init(name: SafeShellToolbox.toolName, arguments: ["program": .string("ls")]),
            context: .init(taskID: UUID(), permissionProfile: [.processExecution]))
        guard case .unknownTool = rejected.error else {
            return XCTFail("The removed command is not registered")
        }
    }

    @MainActor
    func testNonzeroHelperExitIsAFailedRuntimeOutcome() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(
            in: root,
            body: "printf 'deliberate failure' >&2\nexit 7"
        )
        let shell = SafeShellToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: SafeShellRunner(helperURL: helper),
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in }
        )
        let provider = AgentRuntime.ClosureToolProvider(definitions: [
            .init(name: SafeShellToolbox.toolName, description: "Legacy shell service",
                arguments: ["program": .init(kind: .string, isRequired: true)], permission: .processExecution)
        ]) { call, _ in try await shell.typedDispatch(arguments: call.arguments) }
        let runtime = try AgentRuntime.ToolRuntime(providers: [provider])

        let result = await runtime.execute(
            .init(name: SafeShellToolbox.toolName, arguments: [
                "program": .string("pwd"),
            ]),
            context: .init(
                taskID: UUID(),
                workspaceRoot: root,
                permissionProfile: [.processExecution]
            ),
            maximumAttempts: 1
        )

        XCTAssertEqual(result.outcomeKind, .failed)
        XCTAssertFalse(result.succeeded)
        XCTAssertNotNil(result.error)
        XCTAssertTrue(result.content.contains("deliberate failure"), result.content)
    }

    func testBundledHelperBindsCWDAndStreamsOutput() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let nested = root.appendingPathComponent("Sources", isDirectory: true)
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: true)
        let runner = try XCTUnwrap(SafeShellRunner.bundledIfAvailable())
        let collector = StreamCollector()

        let result = try await runner.run(
            rootURL: root,
            workingDirectory: "Sources",
            program: .pwd,
            arguments: [],
            onStream: { collector.append($0, $1) }
        )

        let normalizedNested = WorkspaceRootValidator.normalizedURL(nested).path
        XCTAssertEqual(result.trimmingCharacters(in: .whitespacesAndNewlines), normalizedNested)
        XCTAssertEqual(
            collector.text(for: .standardOutput).trimmingCharacters(in: .whitespacesAndNewlines),
            normalizedNested
        )
    }

    func testBundledHelperAcceptsRootCWDAliasesAndHeadTailShorthand() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let lines = (1...100).map(String.init).joined(separator: "\n") + "\n"
        try Data(lines.utf8).write(to: root.appendingPathComponent("numbers.txt"))
        let runner = try XCTUnwrap(SafeShellRunner.bundledIfAvailable())

        for cwd in [".", "./"] {
            let pwd = try await runner.run(
                rootURL: root,
                workingDirectory: cwd,
                program: .pwd,
                arguments: []
            )
            XCTAssertEqual(
                pwd.trimmingCharacters(in: .whitespacesAndNewlines),
                WorkspaceRootValidator.normalizedURL(root).path
            )
        }

        let head = try await runner.run(
            rootURL: root,
            workingDirectory: ".",
            program: .head,
            arguments: ["-80", "numbers.txt"]
        )
        XCTAssertEqual(head.split(separator: "\n").count, 80)
        XCTAssertEqual(head.split(separator: "\n").last, "80")

        let tail = try await runner.run(
            rootURL: root,
            workingDirectory: "./",
            program: .tail,
            arguments: ["-50", "numbers.txt"]
        )
        XCTAssertEqual(tail.split(separator: "\n").count, 50)
        XCTAssertEqual(tail.split(separator: "\n").first, "51")
    }

    func testBundledHelperReadsVerifiedFileAndRejectsSymlinkEscape() async throws {
        let root = try makeWorkspace()
        let outside = TestFixtureDirectory.root
            .appendingPathComponent("SafeShellOutside-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        try Data("alpha\nneedle\nomega\n".utf8).write(to: root.appendingPathComponent("note.txt"))
        try Data("secret\n".utf8).write(to: outside.appendingPathComponent("secret.txt"))
        try FileManager.default.createSymbolicLink(
            at: root.appendingPathComponent("escape.txt"),
            withDestinationURL: outside.appendingPathComponent("secret.txt")
        )
        let runner = try XCTUnwrap(SafeShellRunner.bundledIfAvailable())

        let result = try await runner.run(
            rootURL: root,
            workingDirectory: nil,
            program: .grep,
            arguments: ["-n", "needle", "note.txt"]
        )
        XCTAssertTrue(result.contains("2:needle"), result)

        do {
            _ = try await runner.run(
                rootURL: root,
                workingDirectory: nil,
                program: .head,
                arguments: ["-80", "escape.txt"]
            )
            XCTFail("Expected the symlink operand to be rejected")
        } catch let error as SafeShellError {
            guard case .helperFailed(let message) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertTrue(message.contains("unsafe"), message)
        }
    }

    func testRunnerKillsTimedOutProcessGroup() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(in: root, body: "/bin/sleep 30")
        let runner = SafeShellRunner(helperURL: helper)
        let started = Date()

        do {
            _ = try await runner.run(
                rootURL: root,
                workingDirectory: nil,
                program: .pwd,
                arguments: [],
                timeoutSeconds: 1
            )
            XCTFail("Expected timeout")
        } catch let error as SafeShellError {
            guard case .timedOut = error else { return XCTFail("Unexpected error: \(error)") }
        }
        XCTAssertLessThan(Date().timeIntervalSince(started), 4)
    }

    func testRunnerStopsOutputFlood() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(
            in: root,
            body: "/usr/bin/head -c 700000 /dev/zero"
        )
        let runner = SafeShellRunner(helperURL: helper)

        do {
            _ = try await runner.run(
                rootURL: root,
                workingDirectory: nil,
                program: .pwd,
                arguments: []
            )
            XCTFail("Expected output limit")
        } catch let error as SafeShellError {
            guard case .outputTooLarge(let limit) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertEqual(limit, SafeShellRunner.maxStandardOutputBytes)
        }
    }

    private func makeWorkspace() throws -> URL {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("SafeShell-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    private func makeExecutable(in root: URL, body: String) throws -> URL {
        let helper = root.appendingPathComponent("helper-\(UUID().uuidString).sh")
        try Data(("#!/bin/sh\n" + body + "\n").utf8).write(to: helper)
        guard Darwin.chmod(helper.path, 0o700) == 0 else {
            throw POSIXError(.EACCES)
        }
        return helper
    }
}
