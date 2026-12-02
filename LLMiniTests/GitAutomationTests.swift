import Darwin
import MLXLMCommon
import XCTest
@testable import LLMini

final class GitAutomationTests: XCTestCase {
    override class func setUp() { super.setUp(); TestProcessRegistry.shared.install() }
    /// Holds a cancelled producer until the test releases and joins it, so the
    /// executable policy itself must observe cancellation before hashing.
    private actor HashCancellationGate {
        private var released = false
        private var waiter: CheckedContinuation<Void, Never>?

        func wait() async {
            guard !released else { return }
            await withCheckedContinuation { waiter = $0 }
        }

        func release() {
            released = true
            let waiting = waiter
            waiter = nil
            waiting?.resume()
        }
    }

    private final class BlockingExecutionProbe: @unchecked Sendable {
        private let lock = NSLock()
        private var operationCount = 0
        private var callerReturned = false

        func recordOperation() {
            lock.lock()
            operationCount += 1
            lock.unlock()
        }

        func recordReturn() {
            lock.lock()
            callerReturned = true
            lock.unlock()
        }

        var snapshot: (operations: Int, returned: Bool) {
            lock.lock()
            defer { lock.unlock() }
            return (operationCount, callerReturned)
        }
    }

    @MainActor
    func testBlockingExecutorCancellationBeforeQueueStartSkipsOperation() async throws {
        let queue = DispatchQueue(label: "LLMini.test.queued-process")
        queue.suspend()
        let scheduled = expectation(description: "Blocking operation was enqueued")
        let executor = BlockingProcessExecutor(queue: queue) { scheduled.fulfill() }
        let control = GitChildControl()
        let probe = BlockingExecutionProbe()
        let task = Task {
            try await executor.run(control: control) {
                probe.recordOperation()
                return "must not launch"
            }
        }

        await fulfillment(of: [scheduled], timeout: 2)
        task.cancel()
        queue.resume()
        do {
            _ = try await task.value
            XCTFail("Queued cancellation must refuse the operation before launch")
        } catch is CancellationError {}
        XCTAssertEqual(probe.snapshot.operations, 0)
    }

    @MainActor
    func testBlockingExecutorCancellationWaitsForJoinWhileOtherWorkProceeds() async throws {
        let queue = DispatchQueue(
            label: "LLMini.test.joined-process",
            attributes: .concurrent
        )
        let executor = BlockingProcessExecutor(queue: queue)
        let control = GitChildControl()
        let probe = BlockingExecutionProbe()
        let started = expectation(description: "Blocking join started on the dispatch queue")
        let task = Task {
            defer { probe.recordReturn() }
            return try await executor.run(control: control) {
                dispatchPrecondition(condition: .onQueue(queue))
                probe.recordOperation()
                started.fulfill()
                // A process that has received cancellation is still owned until
                // termination/cleanup signals this actual NSCondition join.
                let reason = control.waitForTermination(timeout: 30)
                guard case .caller? = reason else {
                    throw GitAutomationError.helperFailed("Lost caller cancellation")
                }
                return "joined"
            }
        }
        defer { control.markTerminated() }

        await fulfillment(of: [started], timeout: 2)
        task.cancel()
        XCTAssertThrowsError(try control.checkCancellationBeforeLaunch()) { error in
            XCTAssertTrue(error is CancellationError)
        }
        let otherResult = try await executor.run(control: GitChildControl()) {
            dispatchPrecondition(condition: .onQueue(queue))
            return 42
        }
        XCTAssertEqual(otherResult, 42)
        XCTAssertEqual(probe.snapshot.operations, 1)
        XCTAssertFalse(probe.snapshot.returned, "Cancellation must not abandon the held join")

        control.markTerminated()
        do {
            _ = try await task.value
            XCTFail("The joined caller still receives its cancellation")
        } catch is CancellationError {}
        XCTAssertTrue(probe.snapshot.returned)
    }

    func testCancelledGitMutationDoesNotLaunchHelper() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let marker = root.appendingPathComponent("unexpected-launch")
        let helper = try makeExecutable(in: root, body: "touch unexpected-launch")
        let runner = GitSandboxRunner(helperURL: helper)
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await runner.runMutation(rootURL: root, kind: .add, paths: ["note.txt"])
        }
        do {
            _ = try await task.value
            XCTFail("An already cancelled mutation must not start a helper")
        } catch is CancellationError {}
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
    }

    func testGitAndProjectCommandFailuresMapToTypedRecoverySemantics() {
        XCTAssertEqual(
            GitToolbox.runtimeError(output: "The user declined the Git mutation"),
            .permissionDenied("The user declined this operation")
        )
        XCTAssertEqual(
            WorkspaceCommandToolbox.runtimeError(
                output: "Error: Project command failed: compiler error in a user path"
            ),
            .providerFailure("The project command reported a failure")
        )
        XCTAssertNil(
            WorkspaceCommandToolbox.runtimeError(output: "TEST SUCCEEDED")
        )
    }
    func testTrustedGitResolverSkipsUsrBinShimAndUsesDeveloperTool() {
        var inspected: [String] = []

        let resolved = TrustedDeveloperTool.git.resolve { path in
            inspected.append(path)
            return path.contains("CommandLineTools")
        }

        XCTAssertEqual(
            resolved,
            "/Library/Developer/CommandLineTools/usr/bin/git"
        )
        XCTAssertFalse(inspected.contains("/usr/bin/git"))
    }

    func testTrustedXcodebuildResolverNeverUsesXcrunShim() {
        XCTAssertFalse(
            TrustedDeveloperTool.xcodebuild.candidatePaths.contains("/usr/bin/xcrun")
        )
        XCTAssertTrue(
            TrustedDeveloperTool.xcodebuild.candidatePaths.allSatisfy {
                $0.hasSuffix("/usr/bin/xcodebuild")
            }
        )
    }

    func testTrustedSwiftResolverNeverUsesUsrBinShim() {
        XCTAssertFalse(TrustedDeveloperTool.swift.candidatePaths.contains("/usr/bin/swift"))
        XCTAssertTrue(
            TrustedDeveloperTool.swift.candidatePaths.allSatisfy {
                $0.hasSuffix("/usr/bin/swift")
            }
        )
    }

    func testSwiftPackageTestFilterPolicyIsNarrowAndBounded() throws {
        XCTAssertEqual(SwiftPackageCommandPolicy.maximumTestFilterBytes, 512)
        XCTAssertNoThrow(try SwiftPackageCommandPolicy.validate(
            kind: .swift,
            action: .test,
            testFilter: "applyCastling"
        ))
        XCTAssertNoThrow(try SwiftPackageCommandPolicy.validate(
            kind: .swift,
            action: .test,
            testFilter: String(repeating: "x", count: 512)
        ))
        XCTAssertNoThrow(try SwiftPackageCommandPolicy.validate(
            kind: .script,
            action: nil,
            testFilter: nil
        ))

        for invalid in [
            "",
            "   ",
            "--skip",
            "apply\nCastling",
            "apply\0Castling",
            "apply\u{0085}Castling",
            String(repeating: "x", count: 513),
        ] {
            XCTAssertThrowsError(try SwiftPackageCommandPolicy.validate(
                kind: .swift,
                action: .test,
                testFilter: invalid
            )) { error in
                XCTAssertEqual(
                    error as? SwiftPackageCommandPolicyError,
                    .invalidTestFilter
                )
            }
        }

        XCTAssertThrowsError(try SwiftPackageCommandPolicy.validate(
            kind: .swift,
            action: .build,
            testFilter: "applyCastling"
        )) { error in
            XCTAssertEqual(
                error as? SwiftPackageCommandPolicyError,
                .filterRequiresSwiftTest
            )
        }
        XCTAssertThrowsError(try SwiftPackageCommandPolicy.validate(
            kind: .xcodebuild,
            action: .test,
            testFilter: "applyCastling"
        )) { error in
            XCTAssertEqual(
                error as? SwiftPackageCommandPolicyError,
                .filterRequiresSwiftTest
            )
        }
    }

    func testWorkspaceCommandRequestRoundTripsOptionalTestFilter() throws {
        let request = WorkspaceCommandRequest(
            workspacePath: "/tmp/workspace",
            workspaceIdentity: GitDirectoryIdentity(
                device: 1,
                inode: 2,
                birthSeconds: 3,
                birthNanoseconds: 4
            ),
            kind: .swift,
            relativePath: "Package.swift",
            scriptArguments: [],
            containerKind: nil,
            scheme: nil,
            action: .test,
            configuration: "debug",
            destination: nil,
            testFilter: "applyCastling"
        )

        let decoded = try JSONDecoder().decode(
            WorkspaceCommandRequest.self,
            from: JSONEncoder().encode(request)
        )
        XCTAssertEqual(decoded.testFilter, "applyCastling")

        var encoded = try XCTUnwrap(
            JSONSerialization.jsonObject(with: JSONEncoder().encode(request))
                as? [String: Any]
        )
        encoded.removeValue(forKey: "testFilter")
        let legacy = try JSONDecoder().decode(
            WorkspaceCommandRequest.self,
            from: JSONSerialization.data(withJSONObject: encoded)
        )
        XCTAssertNil(legacy.testFilter)
        XCTAssertNil(legacy.testResultToken)
    }

    func testSwiftPackageStructuredResultTokenPolicyIsFixedAndScoped() throws {
        let valid = String(repeating: "a", count: 32)
        XCTAssertEqual(SwiftPackageTestResultPolicy.tokenLength, 32)
        XCTAssertNoThrow(try SwiftPackageTestResultPolicy.validate(
            kind: .swift,
            action: .test,
            token: valid
        ))
        for invalid in [nil, "", String(repeating: "a", count: 31),
                        String(repeating: "A", count: 32),
                        String(repeating: "g", count: 32)] as [String?] {
            XCTAssertThrowsError(try SwiftPackageTestResultPolicy.validate(
                kind: .swift,
                action: .test,
                token: invalid
            ))
        }
        XCTAssertThrowsError(try SwiftPackageTestResultPolicy.validate(
            kind: .swift,
            action: .build,
            token: valid
        ))
    }

    func testProjectTestSummaryParserIsStrictAndSupportsSwiftAndXCTest() {
        XCTAssertEqual(
            ProjectTestSummaryParser.parse(
                "Test run with 2 tests in 1 suite passed after 0.123 seconds."
            )?.executed,
            2
        )
        let xctest = ProjectTestSummaryParser.parse(
            "Executed 7 tests, with 2 failures (0 unexpected) in 0.1 seconds"
        )
        XCTAssertEqual(xctest?.executed, 7)
        XCTAssertEqual(xctest?.passed, 5)
        let mixed = ProjectTestSummaryParser.parse(
            """
            Executed 0 tests, with 0 failures (0 unexpected) in 0.000 seconds
            ✔ Test run with 2 tests in 1 suite passed after 0.001 seconds.
            """
        )
        XCTAssertEqual(mixed?.executed, 2)
        XCTAssertEqual(mixed?.passed, 2)
        XCTAssertNil(ProjectTestSummaryParser.parse("2 tests passed"))
        XCTAssertNil(ProjectTestSummaryParser.parse(
            "Test run with 2 tests in 1 suite failed after 0.1 seconds."
        ))
    }

    func testStructuredSwiftPackageParserCombinesMixedFrameworksWithoutDoubleCount() throws {
        let eventStream = """
        {"kind":"test","payload":{"id":"MixedTests.SwiftSuite/swiftPass()/Mixed.swift:1:1","isParameterized":false,"kind":"function","name":"swiftPass()"},"version":0}
        {"kind":"event","payload":{"kind":"runStarted","messages":[{"symbol":"default","text":"started"}]},"version":0}
        {"kind":"event","payload":{"kind":"testStarted","messages":[{"symbol":"default","text":"started"}],"testID":"MixedTests.SwiftSuite/swiftPass()/Mixed.swift:1:1"},"version":0}
        {"kind":"event","payload":{"kind":"testEnded","messages":[{"symbol":"pass","text":"passed"}],"testID":"MixedTests.SwiftSuite/swiftPass()/Mixed.swift:1:1"},"version":0}
        {"kind":"event","payload":{"kind":"runEnded","messages":[{"symbol":"pass","text":"passed"}]},"version":0}
        """ + "\n"
        let xUnit = """
        <?xml version="1.0" encoding="UTF-8"?>
        <testsuites><testsuite name="XCTest" tests="1" failures="0" errors="0">
          <testcase classname="MixedTests.XCTestSuite" name="testXCTestPass" />
        </testsuite></testsuites>
        """

        XCTAssertEqual(
            SwiftPackageStructuredTestParser.parse(
                eventStream: Data(eventStream.utf8),
                xUnit: Data(xUnit.utf8)
            ),
            ProjectTestSummary(executed: 2, passed: 2)
        )
        XCTAssertNil(SwiftPackageStructuredTestParser.parse(
            eventStream: Data("not json\n".utf8),
            xUnit: Data(xUnit.utf8)
        ))
        XCTAssertNil(SwiftPackageStructuredTestParser.parse(
            eventStream: Data(eventStream.utf8),
            xUnit: nil
        ))
        XCTAssertNil(SwiftPackageStructuredTestParser.parse(
            eventStream: Data(eventStream.utf8),
            xUnit: Data("<!DOCTYPE testsuites><testsuites/>".utf8)
        ))
    }

    func testStructuredSwiftPackageParserAcceptsQuietFunctionCompletionWithoutLosingFailures() {
        // Reduced from Testing Library 2084's version-0 stream. Ordinary
        // successful functions can end without a human-readable message.
        let quietCompletion = #"{"kind":"event","payload":{"kind":"testEnded","messages":[],"testID":"ordinary"},"version":0}"#
        let runEnd = #"{"kind":"event","payload":{"kind":"runEnded","messages":[{"symbol":"pass","text":"passed"}]},"version":0}"#
        let eventStream = """
        {"kind":"test","payload":{"id":"parameterized","isParameterized":true,"kind":"function","name":"parameterized"},"version":0}
        {"kind":"test","payload":{"id":"ordinary","isParameterized":false,"kind":"function","name":"ordinary"},"version":0}
        {"kind":"event","payload":{"kind":"runStarted","messages":[{"symbol":"default","text":"started"}]},"version":0}
        {"kind":"event","payload":{"kind":"testStarted","messages":[{"symbol":"default","text":"started"}],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"kind":"testStarted","messages":[],"testID":"ordinary"},"version":0}
        \(quietCompletion)
        {"kind":"event","payload":{"_testCase":{"id":"case-2"},"kind":"testCaseStarted","messages":[{"symbol":"default","text":"started"}],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"_testCase":{"id":"case-1"},"kind":"testCaseStarted","messages":[{"symbol":"default","text":"started"}],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"_testCase":{"id":"case-2"},"kind":"testCaseEnded","messages":[],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"_testCase":{"id":"case-1"},"kind":"testCaseEnded","messages":[],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"kind":"testEnded","messages":[{"symbol":"pass","text":"passed"}],"testID":"parameterized"},"version":0}
        \(runEnd)
        """ + "\n"
        let xUnit = Data("""
        <testsuites><testsuite name="XCTest" tests="1" failures="0" errors="0">
          <testcase classname="MixedTests.MixedXCTests" name="testXCTestPass" />
        </testsuite></testsuites>
        """.utf8)
        func summary(_ stream: String) -> ProjectTestSummary? {
            SwiftPackageStructuredTestParser.parse(
                eventStream: Data(stream.utf8), xUnit: xUnit
            )
        }

        XCTAssertEqual(summary(eventStream), ProjectTestSummary(executed: 4, passed: 4))

        let failedIssue = #"{"kind":"event","payload":{"kind":"issueRecorded","messages":[{"symbol":"fail","text":"failed"}],"testID":"ordinary"},"version":0}"#
        let failedStream = eventStream.replacingOccurrences(
            of: quietCompletion, with: failedIssue + "\n" + quietCompletion
        ).replacingOccurrences(
            of: runEnd,
            with: #"{"kind":"event","payload":{"kind":"runEnded","messages":[{"symbol":"fail","text":"failed"}]},"version":0}"#
        )
        XCTAssertEqual(summary(failedStream), ProjectTestSummary(executed: 4, passed: 3))
        let nextRun = eventStream.split(separator: "\n").dropFirst(2)
            .joined(separator: "\n") + "\n"
        XCTAssertEqual(
            summary(failedStream + nextRun),
            ProjectTestSummary(executed: 7, passed: 6)
        )
        let ordinaryStart = #"{"kind":"event","payload":{"kind":"testStarted","messages":[],"testID":"ordinary"},"version":0}"#
        XCTAssertNil(summary(eventStream.replacingOccurrences(
            of: ordinaryStart, with: failedIssue + "\n" + ordinaryStart
        )))
        XCTAssertNil(summary(eventStream.replacingOccurrences(
            of: quietCompletion, with: quietCompletion + "\n" + failedIssue
        )))

        let malformedCompletions = [
            #"{"kind":"event","payload":{"kind":"testEnded","testID":"ordinary"},"version":0}"#,
            #"{"kind":"event","payload":{"kind":"testEnded","messages":null,"testID":"ordinary"},"version":0}"#,
            #"{"kind":"event","payload":{"kind":"testEnded","messages":"passed","testID":"ordinary"},"version":0}"#,
            #"{"kind":"event","payload":{"kind":"testEnded","messages":[{"symbol":"pass"},{"symbol":"fail"}],"testID":"ordinary"},"version":0}"#,
            #"{"kind":"event","payload":{"kind":"testEnded","messages":[{"symbol":"details","text":"unknown outcome"}],"testID":"ordinary"},"version":0}"#,
            quietCompletion + "\n" + quietCompletion,
        ]
        for completion in malformedCompletions {
            XCTAssertNil(summary(eventStream.replacingOccurrences(
                of: quietCompletion, with: completion
            )), completion)
        }
        XCTAssertNil(summary(eventStream.replacingOccurrences(
            of: quietCompletion + "\n", with: ""
        )))
        XCTAssertNil(summary(eventStream.replacingOccurrences(
            of: #"{"kind":"testEnded","messages":[{"symbol":"pass","text":"passed"}],"testID":"parameterized"}"#,
            with: #"{"kind":"testEnded","messages":[],"testID":"parameterized"}"#
        )))
    }

    func testStructuredSwiftPackageParserCountsParameterizedCasesAndEmptyAsZero() {
        let eventStream = """
        {"kind":"test","payload":{"id":"parameterized","isParameterized":true,"kind":"function","name":"parameterized"},"version":0}
        {"kind":"test","payload":{"id":"empty","isParameterized":true,"kind":"function","name":"empty"},"version":0}
        {"kind":"event","payload":{"kind":"runStarted","messages":[{"symbol":"default","text":"started"}]},"version":0}
        {"kind":"event","payload":{"kind":"testStarted","messages":[{"symbol":"default","text":"started"}],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"_testCase":{"id":"case-1"},"kind":"testCaseStarted","messages":[{"symbol":"default","text":"started"}],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"_testCase":{"id":"case-1"},"kind":"testCaseEnded","messages":[],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"_testCase":{"id":"case-2"},"kind":"testCaseStarted","messages":[{"symbol":"default","text":"started"}],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"_testCase":{"id":"case-2"},"kind":"testCaseEnded","messages":[],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"kind":"testEnded","messages":[{"symbol":"pass","text":"passed"}],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"kind":"testStarted","messages":[{"symbol":"default","text":"started"}],"testID":"empty"},"version":0}
        {"kind":"event","payload":{"kind":"testEnded","messages":[{"symbol":"pass","text":"passed"}],"testID":"empty"},"version":0}
        {"kind":"event","payload":{"kind":"runEnded","messages":[{"symbol":"pass","text":"passed"}]},"version":0}
        """ + "\n"
        let emptyXUnit = Data(
            "<testsuite name=\"XCTest\" tests=\"0\" failures=\"0\" errors=\"0\"></testsuite>".utf8
        )

        XCTAssertEqual(
            SwiftPackageStructuredTestParser.parse(
                eventStream: Data(eventStream.utf8),
                xUnit: emptyXUnit
            ),
            ProjectTestSummary(executed: 2, passed: 2)
        )

        let failedEventStream = """
        {"kind":"test","payload":{"id":"parameterized","isParameterized":true,"kind":"function","name":"parameterized"},"version":0}
        {"kind":"event","payload":{"kind":"runStarted","messages":[{"symbol":"default","text":"started"}]},"version":0}
        {"kind":"event","payload":{"kind":"testStarted","messages":[{"symbol":"default","text":"started"}],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"_testCase":{"id":"case-fail"},"kind":"testCaseStarted","messages":[{"symbol":"default","text":"started"}],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"_testCase":{"id":"case-fail"},"kind":"issueRecorded","messages":[{"symbol":"fail","text":"failed"}],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"_testCase":{"id":"case-fail"},"kind":"testCaseEnded","messages":[],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"kind":"testEnded","messages":[{"symbol":"fail","text":"failed"}],"testID":"parameterized"},"version":0}
        {"kind":"event","payload":{"kind":"runEnded","messages":[{"symbol":"fail","text":"failed"}]},"version":0}
        """ + "\n"
        XCTAssertEqual(
            SwiftPackageStructuredTestParser.parse(
                eventStream: Data(failedEventStream.utf8),
                xUnit: emptyXUnit
            ),
            ProjectTestSummary(executed: 1, passed: 0)
        )
        let ambiguousRunEnd = failedEventStream.replacingOccurrences(
            of: #"{"kind":"event","payload":{"kind":"runEnded","messages":[{"symbol":"fail","text":"failed"}]},"version":0}"#,
            with: #"{"kind":"event","payload":{"kind":"runEnded","messages":[{"symbol":"pass","text":"passed"},{"symbol":"fail","text":"failed"}]},"version":0}"#
        )
        XCTAssertNil(SwiftPackageStructuredTestParser.parse(
            eventStream: Data(ambiguousRunEnd.utf8),
            xUnit: emptyXUnit
        ))
    }

    func testTypedFocusedTestReceiptCannotMaskNonzeroExit() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("TypedCommandReceipt-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("// fixture\n".utf8).write(
            to: root.appendingPathComponent("Package.swift")
        )
        let helper = try makeExecutable(
            in: root,
            body: "cat >/dev/null\nprintf 'Test run with 2 tests in 1 suite passed after 0.1 seconds.\\n'\nexit 65"
        )
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in }
        )

        let outcome = try await toolbox.typedDispatch(arguments: [
            "kind": .string("swift"),
            "path": .string("Package.swift"),
            "action": .string("test"),
            "filter": .string("applyCastling"),
        ])
        XCTAssertEqual(outcome.kind, .failed)
        XCTAssertEqual(outcome.projectCommandReceipt?.processExitStatus, 65)
        XCTAssertNil(outcome.projectCommandReceipt?.executedTests)
        XCTAssertNil(outcome.projectCommandReceipt?.passedTests)
        XCTAssertFalse(outcome.projectCommandReceipt?.verificationSucceeded ?? true)
    }

    func testTranscriptOnlyFakeAggregateCannotCreatePassingReceipt() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("TypedCommandSuccess-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("// fixture\n".utf8).write(
            to: root.appendingPathComponent("Package.swift")
        )
        let helper = try makeExecutable(
            in: root,
            body: "cat >/dev/null\nprintf 'Executed 0 tests, with 0 failures (0 unexpected) in 0.0 seconds\\nTest run with 2 tests in 1 suite passed after 0.1 seconds.\\n'\nexit 0"
        )
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in }
        )

        let outcome = try await toolbox.typedDispatch(arguments: [
            "kind": .string("swift"),
            "path": .string("Package.swift"),
            "action": .string("test"),
            "filter": .string("applyCastling"),
        ])
        XCTAssertEqual(outcome.kind, .failed)
        XCTAssertEqual(outcome.projectCommandReceipt?.testFilter, "applyCastling")
        XCTAssertEqual(outcome.projectCommandReceipt?.configuration, "debug")
        XCTAssertNil(outcome.projectCommandReceipt?.executedTests)
        XCTAssertNil(outcome.projectCommandReceipt?.passedTests)
        XCTAssertFalse(outcome.projectCommandReceipt?.verificationSucceeded ?? true)
        XCTAssertTrue(outcome.payload.contains("Test result is unverified"), outcome.payload)
    }

    private func makeWorkspace() throws -> URL {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("GitAutomationTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent(".git/objects/info", isDirectory: true),
            withIntermediateDirectories: true
        )
        return root
    }

    private func makeExecutable(in root: URL, body: String) throws -> URL {
        let url = root.appendingPathComponent("fake-helper")
        try Data(("#!/bin/sh\n" + body + "\n").utf8).write(to: url)
        guard Darwin.chmod(url.path, 0o700) == 0 else {
            throw POSIXError(.EACCES)
        }
        return url
    }

    private func shellQuotedPath(_ url: URL) -> String {
        "'" + url.path.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    private func writeMinimalSwiftPackage(at root: URL, message: String) throws {
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Sources/Mini", isDirectory: true),
            withIntermediateDirectories: true
        )
        try Data("// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"Mini\", targets: [.executableTarget(name: \"Mini\")])\n".utf8)
            .write(to: root.appendingPathComponent("Package.swift"))
        try Data("print(\"\(message)\")\n".utf8)
            .write(to: root.appendingPathComponent("Sources/Mini/main.swift"))
    }

    private func writeFocusedSwiftPackage(at root: URL) throws {
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Sources/Focused", isDirectory: true),
            withIntermediateDirectories: true
        )
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Tests/FocusedTests", isDirectory: true),
            withIntermediateDirectories: true
        )
        try Data(
            "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"Focused\", targets: [.target(name: \"Focused\"), .testTarget(name: \"FocusedTests\", dependencies: [\"Focused\"])])\n".utf8
        ).write(to: root.appendingPathComponent("Package.swift"))
        try Data("public func focusedIdentity(_ value: Bool) -> Bool { value }\n".utf8)
            .write(to: root.appendingPathComponent("Sources/Focused/Focused.swift"))
        try Data(
            """
            import XCTest
            @testable import Focused

            final class FocusedTests: XCTestCase {
                func test_applyCastlingKingside() {
                    XCTAssertTrue(focusedIdentity(true))
                }

                func test_applyCastlingQueenside() {
                    XCTAssertTrue(focusedIdentity(true))
                }

                func test_unrelatedFailure() {
                    XCTFail("the unrelated test must remain filtered out")
                }
            }
            """.utf8
        ).write(to: root.appendingPathComponent("Tests/FocusedTests/FocusedTests.swift"))
    }

    private func writeMixedSwiftPackage(at root: URL) throws {
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Sources/Mixed", isDirectory: true),
            withIntermediateDirectories: true
        )
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("Tests/MixedTests", isDirectory: true),
            withIntermediateDirectories: true
        )
        try Data(
            "// swift-tools-version: 6.0\nimport PackageDescription\nlet package = Package(name: \"Mixed\", targets: [.target(name: \"Mixed\"), .testTarget(name: \"MixedTests\", dependencies: [\"Mixed\"])])\n".utf8
        ).write(to: root.appendingPathComponent("Package.swift"))
        try Data("public let mixedValue = true\n".utf8)
            .write(to: root.appendingPathComponent("Sources/Mixed/Mixed.swift"))
        try Data(
            """
            import Testing
            import XCTest
            @testable import Mixed

            @Test func swiftTestingPass() {
                #expect(mixedValue)
            }

            @Test(arguments: [1, 2])
            func swiftTestingParameterizedPass(_ value: Int) {
                #expect(mixedValue && value > 0)
            }

            final class MixedXCTests: XCTestCase {
                func testXCTestPass() {
                    XCTAssertTrue(mixedValue)
                }
            }
            """.utf8
        ).write(to: root.appendingPathComponent("Tests/MixedTests/MixedTests.swift"))
    }

    private func swiftPackageScratchRelativePath(
        at packageURL: URL,
        intendedLocation: URL? = nil
    ) throws -> String {
        var status = stat()
        guard Darwin.lstat(packageURL.path, &status) == 0,
              (status.st_mode & S_IFMT) == S_IFDIR
        else {
            throw POSIXError(.ENOENT)
        }
        return SwiftPackageScratchPolicy.relativePath(
            packageIdentity: GitDirectoryIdentity(
                device: Int64(status.st_dev),
                inode: UInt64(status.st_ino),
                birthSeconds: Int64(status.st_birthtimespec.tv_sec),
                birthNanoseconds: Int64(status.st_birthtimespec.tv_nsec)
            ),
            packageLocation: (intendedLocation ?? packageURL)
                .standardizedFileURL.path
        )
    }

    private func containsSwiftModuleCache(in scratchURL: URL) -> Bool {
        guard let entries = FileManager.default.enumerator(
            at: scratchURL,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else { return false }
        for case let entry as URL in entries
            where ["ModuleCache", "ModuleCache.noindex"].contains(entry.lastPathComponent) {
            if (try? entry.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true {
                return true
            }
        }
        return false
    }

    private func runGit(_ arguments: [String], in root: URL) throws {
        let process = Process()
        TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/usr/bin/git")
        process.arguments = ["-C", root.path] + arguments
        process.standardOutput = Pipe()
        process.standardError = Pipe()
        try process.run()
        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 0, "git \(arguments.joined(separator: " "))")
    }

    func testRepositoryPolicyAcceptsStandaloneGitDirectory() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }

        let validated = try GitRepositoryPolicy.validate(rootURL: root)

        XCTAssertEqual(validated.url.path, WorkspaceRootValidator.normalizedURL(root).path)
        XCTAssertNoThrow(try GitRepositoryPolicy.revalidate(validated))
    }

    func testRepositoryPolicyRejectsGitFileAndSymlink() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("GitAutomationTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("gitdir: /tmp/outside\n".utf8)
            .write(to: root.appendingPathComponent(".git"))
        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: root))

        try FileManager.default.removeItem(at: root.appendingPathComponent(".git"))
        let outside = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: outside) }
        try FileManager.default.createSymbolicLink(
            at: root.appendingPathComponent(".git"),
            withDestinationURL: outside.appendingPathComponent(".git")
        )
        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: root))
    }

    func testRepositoryPolicyRejectsWorktreesAndAlternates() throws {
        let worktreeRoot = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: worktreeRoot) }
        try Data("../common\n".utf8)
            .write(to: worktreeRoot.appendingPathComponent(".git/commondir"))
        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: worktreeRoot))

        let alternateRoot = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: alternateRoot) }
        try Data("/tmp/objects\n".utf8)
            .write(to: alternateRoot.appendingPathComponent(".git/objects/info/alternates"))
        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: alternateRoot))
    }

    func testRepositoryPolicyRejectsHostileFilterAttributesBeforeHelperLaunch() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let marker = root.appendingPathComponent("filter-ran")
        let config = """
            [filter "hostile"]
                clean = /usr/bin/touch \(marker.path)
                process = /usr/bin/touch \(marker.path)
            """
        try Data(config.utf8).write(to: root.appendingPathComponent(".git/config"))
        try Data("* filter=hostile\n".utf8).write(
            to: root.appendingPathComponent("nested.gitattributes")
        )
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("nested", isDirectory: true),
            withIntermediateDirectories: true
        )
        try FileManager.default.moveItem(
            at: root.appendingPathComponent("nested.gitattributes"),
            to: root.appendingPathComponent("nested/.gitattributes")
        )
        let helperMarker = root.appendingPathComponent("helper-ran")
        let helper = try makeExecutable(
            in: root,
            body: "/usr/bin/touch '\(helperMarker.path)'"
        )

        do {
            _ = try await GitSandboxRunner(helperURL: helper).run(
                rootURL: root,
                operation: .status
            )
            XCTFail("Expected hostile attributes to be rejected")
        } catch let error as GitAutomationError {
            guard case .unsafeRepository = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: helperMarker.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
    }

    func testIgnoredRootPruningHandlesOnlyProvenLiteralRules() {
        let policy = GitAttributeScanExclusions.literalIgnoredRootDirectories
        XCTAssertEqual(policy(Data("build/\n.build/\n.claude/\n!.env.example\n".utf8)), ["build", ".build", ".claude"])
        XCTAssertEqual(policy(Data("build/\n!build/\n.build/\n".utf8)), [".build"])
        XCTAssertEqual(policy(Data("build/\n!b*/\n.claude/\n".utf8)), [".claude"])
        XCTAssertEqual(policy(Data("build/\n!build/keep.txt\n".utf8)), [])
        XCTAssertEqual(policy(Data("build/\n!BUILD/\n".utf8)), [])
        XCTAssertEqual(policy(Data("build/*\n*.cache/\nnested/build/\nbuild\\ /\n".utf8)), [])
        XCTAssertEqual(policy(Data("/build/\r\n# comment\r\n".utf8)), ["build"])
        XCTAssertEqual(policy(Data([0xff])), [])
    }

    func testIgnoredRootPruningNeverHidesTrackedPathsOrExactMutationTargets() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try runGit(["init", "-q"], in: root)
        try FileManager.default.createDirectory(at: root.appendingPathComponent("build"), withIntermediateDirectories: true)
        try Data("build/\n".utf8).write(to: root.appendingPathComponent(".gitignore"))
        try Data("base\n".utf8).write(to: root.appendingPathComponent("build/tracked.txt"))
        try runGit(["add", "-f", "build/tracked.txt"], in: root)
        try Data("* filter=hostile\n".utf8).write(to: root.appendingPathComponent("build/.gitattributes"))
        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: root)) {
            XCTAssertTrue($0.localizedDescription.contains("selects a Git filter"))
        }
        // Deleted-index/HEAD-only restore targets still get their ancestor
        // attributes checked; exact write targets are not covered by ignore.
        try FileManager.default.removeItem(at: root.appendingPathComponent(".git/index"))
        XCTAssertNoThrow(try GitRepositoryPolicy.validate(rootURL: root))
        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: root, additionalPaths: ["build/tracked.txt"]))
        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: root, additionalPaths: ["BUILD/tracked.txt"]))
    }

    func testUnsupportedIndexOrSymlinkMetadataKeepsFullAttributeScan() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try runGit(["init", "-q"], in: root)
        try Data("build/\n".utf8).write(to: root.appendingPathComponent(".gitignore"))
        try Data("source\n".utf8).write(to: root.appendingPathComponent("source.txt"))
        try runGit(["add", "source.txt"], in: root)
        let original = try Data(contentsOf: root.appendingPathComponent(".git/index"))
        XCTAssertEqual(GitAttributeScanExclusions.trackedRootNames(index: original), ["source.txt"])
        var corrupt = original
        corrupt[12] ^= 1
        XCTAssertNil(GitAttributeScanExclusions.trackedRootNames(index: corrupt))
        try FileManager.default.createDirectory(at: root.appendingPathComponent("build"), withIntermediateDirectories: true)
        try Data("* filter=hostile\n".utf8).write(to: root.appendingPathComponent("build/.gitattributes"))
        XCTAssertNoThrow(try GitRepositoryPolicy.validate(rootURL: root))
        try runGit(["update-index", "--index-version=4"], in: root)
        let version4 = try Data(contentsOf: root.appendingPathComponent(".git/index"))
        XCTAssertNil(GitAttributeScanExclusions.trackedRootNames(index: version4))
        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: root))
        try original.write(to: root.appendingPathComponent(".git/index"))
        try runGit(["update-index", "--split-index"], in: root)
        XCTAssertNil(GitAttributeScanExclusions.trackedRootNames(index: try Data(contentsOf: root.appendingPathComponent(".git/index"))))
        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: root))
        try FileManager.default.removeItem(at: root.appendingPathComponent(".git/index"))
        let ownedIndex = root.appendingPathComponent("saved-index")
        try original.write(to: ownedIndex)
        try FileManager.default.createSymbolicLink(at: root.appendingPathComponent(".git/index"), withDestinationURL: ownedIndex)
        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: root))
    }

    func testIgnoredScanProofDetectsIndexAndIgnoreChanges() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try runGit(["init", "-q"], in: root)
        try Data("build/\n".utf8).write(to: root.appendingPathComponent(".gitignore"))
        try Data("source\n".utf8).write(to: root.appendingPathComponent("source.txt"))
        try runGit(["add", "source.txt"], in: root)
        try WorkspaceRootValidator.withValidatedDirectoryDescriptor(root) { _, rootFD in
            let gitFD = Darwin.openat(rootFD, ".git", O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW)
            XCTAssertGreaterThanOrEqual(gitFD, 0)
            defer { if gitFD >= 0 { Darwin.close(gitFD) } }
            let initial = GitAttributeScanExclusions.capture(rootFD: rootFD, gitFD: gitFD)
            XCTAssertEqual(initial.rootDirectories, ["build"])
            XCTAssertNoThrow(try initial.revalidate(rootFD: rootFD, gitFD: gitFD))
            try Data("# removed ignore\n".utf8).write(to: root.appendingPathComponent(".gitignore"))
            XCTAssertThrowsError(try initial.revalidate(rootFD: rootFD, gitFD: gitFD))
            try Data("build/\n".utf8).write(to: root.appendingPathComponent(".gitignore"))
            let withIndex = GitAttributeScanExclusions.capture(rootFD: rootFD, gitFD: gitFD)
            try runGit(["add", ".gitignore"], in: root)
            XCTAssertThrowsError(try withIndex.revalidate(rootFD: rootFD, gitFD: gitFD))
        }
    }

    func testBundledHelperIgnoresUntrackedGeneratedAttributesButChecksForcedTrackedFiles() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try runGit(["init", "-q"], in: root)
        try Data("build/\n".utf8).write(to: root.appendingPathComponent(".gitignore"))
        try FileManager.default.createDirectory(at: root.appendingPathComponent("build"), withIntermediateDirectories: true)
        try Data("generated\n".utf8).write(to: root.appendingPathComponent("build/generated.txt"))
        let marker = root.appendingPathComponent("filter-ran")
        for driver in ["clean", "smudge", "process"] {
            try runGit(["config", "filter.hostile.\(driver)", "/usr/bin/touch '\(marker.path)'"], in: root)
        }
        try Data("* filter=hostile\n".utf8).write(to: root.appendingPathComponent("build/.gitattributes"))
        let runner = try XCTUnwrap(GitSandboxRunner.bundledIfAvailable())
        let status = try await runner.run(rootURL: root, operation: .status)
        XCTAssertFalse(status.contains("generated.txt"), status)
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
        // Prepare the tracked fixture with ordinary attributes; then restore the
        // hostile binding and require rejection without executing its driver.
        try Data("* text=auto\n".utf8).write(to: root.appendingPathComponent("build/.gitattributes"))
        try runGit(["add", "-f", "build/generated.txt"], in: root)
        try Data("* filter=hostile\n".utf8).write(to: root.appendingPathComponent("build/.gitattributes"))
        do {
            _ = try await runner.run(rootURL: root, operation: .status)
            XCTFail("Ignored but tracked files must retain worktree attribute checks")
        } catch { XCTAssertTrue(error.localizedDescription.contains("selects a Git filter")) }
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
    }

    func testAttributePolicyKeepsBuiltInAttributesAndRejectsFilterMacroBindings() throws {
        let ordinary = """
            # Normal Git attributes, including a harmless macro and quoted pattern.
            * text=auto
            *.swift text eol=lf
            *.png binary
            [attr]source text eol=lf
            "file with spaces.txt" source -filter
            "escaped\\\"quote.txt" !filter diff
            """
        XCTAssertNoThrow(try GitAttributePolicy.validate(Data(ordinary.utf8), label: "test attributes"))
        for hostile in [
            "*.txt filter=hostile\n",
            "[attr]source text filter=hostile\n*.txt source\n",
            "\u{FEFF}*.txt\tfilter=hostile\r\n",
            "\"file with spaces.txt\" filter=hostile\n",
            "*.txt filter\n",
        ] {
            XCTAssertThrowsError(try GitAttributePolicy.validate(Data(hostile.utf8), label: "test attributes")) {
                XCTAssertTrue($0.localizedDescription.contains("selects a Git filter"))
            }
        }
        XCTAssertThrowsError(try GitAttributePolicy.validate(Data([0xFF]), label: "attributes"))
        XCTAssertThrowsError(try GitAttributePolicy.validate(Data([0]), label: "attributes"))
        XCTAssertThrowsError(try GitAttributePolicy.validate(
            Data(repeating: 32, count: GitAttributePolicy.maximumFileBytes + 1), label: "attributes"
        ))
    }

    func testRepositoryPolicyAcceptsOrdinaryRootNestedAndInfoAttributes() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        for directory in ["nested", ".git/info"] {
            try FileManager.default.createDirectory(
                at: root.appendingPathComponent(directory), withIntermediateDirectories: true
            )
        }
        for path in [".gitattributes", "nested/.gitattributes", ".git/info/attributes"] {
            try Data("* text=auto\n*.swift text eol=lf\n".utf8)
                .write(to: root.appendingPathComponent(path))
        }

        let validated = try GitRepositoryPolicy.validate(rootURL: root)
        XCTAssertNoThrow(try GitRepositoryPolicy.revalidate(validated))
    }

    func testRepositoryPolicyRejectsSymlinkAndNonregularAttributes() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let attributes = root.appendingPathComponent(".gitattributes")
        let regular = root.appendingPathComponent("ordinary-attributes")
        try Data("* text=auto\n".utf8).write(to: regular)
        try FileManager.default.createSymbolicLink(at: attributes, withDestinationURL: regular)
        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: root))
        try FileManager.default.removeItem(at: attributes)
        XCTAssertEqual(Darwin.mkfifo(attributes.path, 0o600), 0)
        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: root))
    }

    func testRepositoryPolicyRejectsGitInfoAttributes() throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent(".git/info", isDirectory: true),
            withIntermediateDirectories: true
        )
        try Data("* filter=hostile\n".utf8).write(
            to: root.appendingPathComponent(".git/info/attributes")
        )

        XCTAssertThrowsError(try GitRepositoryPolicy.validate(rootURL: root))
    }

    func testRunnerDrainsAndReapsFakeHelper() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(in: root, body: "printf 'bounded result'")

        let result = try await GitSandboxRunner(helperURL: helper).run(
            rootURL: root,
            operation: .status
        )

        XCTAssertEqual(result, "bounded result")
    }

    func testBundledSignedHelperReadsRealRepositoryStatus() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("GitAutomationIntegration-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try runGit(["init", "-q"], in: root)
        try runGit(["config", "user.name", "LLMini Test"], in: root)
        try runGit(["config", "user.email", "test@example.invalid"], in: root)
        try Data("base\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        try runGit(["add", "tracked.txt"], in: root)
        try runGit(["commit", "-qm", "initial"], in: root)
        try Data("changed\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        let runner = try XCTUnwrap(GitSandboxRunner.bundledIfAvailable())

        let result = try await runner.run(rootURL: root, operation: .status)

        XCTAssertTrue(result.contains("tracked.txt"), result)
    }

    func testBundledHelperPreservesAttributeNormalizationAndDoesNotRunUnusedFilters() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("GitAttributesIntegration-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try runGit(["init", "-q"], in: root)
        try runGit(["config", "user.name", "LLMini Test"], in: root)
        try runGit(["config", "user.email", "test@example.invalid"], in: root)
        try Data("* text=auto\n*.txt text eol=lf\n".utf8)
            .write(to: root.appendingPathComponent(".gitattributes"))
        try Data("base\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        try runGit(["add", ".gitattributes", "tracked.txt"], in: root)
        try runGit(["commit", "-qm", "initial"], in: root)
        let marker = root.appendingPathComponent("filter-ran")
        for driver in ["clean", "smudge", "process"] {
            try runGit(["config", "filter.hostile.\(driver)", "/usr/bin/touch '\(marker.path)'"], in: root)
        }
        let originalConfig = try Data(contentsOf: root.appendingPathComponent(".git/config"))
        let originalIndex = try Data(contentsOf: root.appendingPathComponent(".git/index"))
        let runner = try XCTUnwrap(GitSandboxRunner.bundledIfAvailable())
        let clean = try await runner.run(rootURL: root, operation: .status)
        XCTAssertFalse(clean.contains("tracked.txt"), clean)
        try Data("base\r\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        // eol=lf makes the CRLF worktree differ from its desired checkout form,
        // while normalization still produces an empty content diff, as in Git.
        let lineEndingChange = try await runner.run(rootURL: root, operation: .status)
        XCTAssertTrue(lineEndingChange.contains("tracked.txt"), lineEndingChange)
        let unchanged = try await runner.run(rootURL: root, operation: .diffWorking)
        XCTAssertTrue(unchanged.isEmpty, unchanged)
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent(".git/config")), originalConfig)
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent(".git/index")), originalIndex)

        try Data("changed\r\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        let modified = try await runner.run(rootURL: root, operation: .status)
        XCTAssertTrue(modified.contains("tracked.txt"), modified)
        _ = try await runner.runMutation(rootURL: root, kind: .add, paths: ["tracked.txt"])
        let staged = try await runner.run(rootURL: root, operation: .diffStaged)
        XCTAssertTrue(staged.contains("+changed\n"), staged)
        XCTAssertFalse(staged.contains("\r"), staged)
        _ = try await runner.runMutation(rootURL: root, kind: .restore, paths: ["tracked.txt"])
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent("tracked.txt")), Data("base\n".utf8))
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent(".git/config")), originalConfig)
    }

    func testBundledHelperRejectsFilterAttributesStoredOnlyInIndex() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("GitStoredAttributesIntegration-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try runGit(["init", "-q"], in: root)
        try Data("*.txt filter=hostile\n".utf8)
            .write(to: root.appendingPathComponent(".gitattributes"))
        try Data("base\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        try runGit(["add", ".gitattributes", "tracked.txt"], in: root)
        try FileManager.default.removeItem(at: root.appendingPathComponent(".gitattributes"))
        let marker = root.appendingPathComponent("filter-ran")
        for driver in ["clean", "smudge", "process"] {
            try runGit(["config", "filter.hostile.\(driver)", "/usr/bin/touch '\(marker.path)'"], in: root)
        }
        try Data("changed\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        XCTAssertNoThrow(try GitRepositoryPolicy.validate(rootURL: root))
        let runner = try XCTUnwrap(GitSandboxRunner.bundledIfAvailable())
        do {
            _ = try await runner.run(rootURL: root, operation: .status)
            XCTFail("Staged filter attributes must be rejected before status")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("selects a Git filter"), error.localizedDescription)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
    }

    func testBundledHelperRejectsConfiguredAlternateAttributeTreeBeforeFiltersRun() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("GitAttributeTreeIntegration-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try runGit(["init", "-q"], in: root)
        try runGit(["config", "user.name", "LLMini Test"], in: root)
        try runGit(["config", "user.email", "test@example.invalid"], in: root)
        try Data("*.txt filter=hostile\n".utf8)
            .write(to: root.appendingPathComponent(".gitattributes"))
        try Data("base\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        try runGit(["add", ".gitattributes", "tracked.txt"], in: root)
        try runGit(["commit", "-qm", "filter attributes"], in: root)
        try runGit(["tag", "attribute-source"], in: root)
        try Data("*.txt text eol=lf\n".utf8)
            .write(to: root.appendingPathComponent(".gitattributes"))
        try runGit(["add", ".gitattributes"], in: root)
        try runGit(["commit", "-qm", "ordinary attributes"], in: root)
        let marker = root.appendingPathComponent("filter-ran")
        try runGit(["config", "filter.hostile.clean", "/usr/bin/touch '\(marker.path)'"], in: root)
        try runGit(["config", "attr.tree", "attribute-source"], in: root)
        try Data("changed\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        XCTAssertNoThrow(try GitRepositoryPolicy.validate(rootURL: root))
        let originalIndex = try Data(contentsOf: root.appendingPathComponent(".git/index"))
        let runner = try XCTUnwrap(GitSandboxRunner.bundledIfAvailable())
        do {
            _ = try await runner.run(rootURL: root, operation: .status)
            XCTFail("An alternate attribute source must be rejected before status")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("attr.tree"), error.localizedDescription)
        }
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent(".git/index")), originalIndex)
    }

    func testMutationPolicyRejectsTraversalGitDirectoryAndMalformedCommit() {
        XCTAssertThrowsError(
            try GitMutationPolicy.validate(
                kind: .add,
                paths: ["../outside"],
                message: nil
            )
        )
        XCTAssertThrowsError(
            try GitMutationPolicy.validate(
                kind: .restore,
                paths: [".git/config"],
                message: nil
            )
        )
        XCTAssertThrowsError(
            try GitMutationPolicy.validate(
                kind: .commit,
                paths: [],
                message: "  \n"
            )
        )
        XCTAssertNoThrow(
            try GitMutationPolicy.validate(
                kind: .commit,
                paths: [],
                message: "Implement bounded runtime"
            )
        )
    }

    func testBundledHelperStagesCommitsAndRestoresExplicitFiles() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("GitMutationIntegration-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try runGit(["init", "-q"], in: root)
        try runGit(["config", "user.name", "LLMini Test"], in: root)
        try runGit(["config", "user.email", "test@example.invalid"], in: root)
        try Data("base\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        try runGit(["add", "tracked.txt"], in: root)
        try runGit(["commit", "-qm", "initial"], in: root)
        try Data("new\n".utf8).write(to: root.appendingPathComponent("new.txt"))
        let runner = try XCTUnwrap(GitSandboxRunner.bundledIfAvailable())

        _ = try await runner.runMutation(
            rootURL: root,
            kind: .add,
            paths: ["new.txt"]
        )
        let staged = try await runner.run(rootURL: root, operation: .diffStaged)
        XCTAssertTrue(staged.contains("new.txt"), staged)

        _ = try await runner.runMutation(
            rootURL: root,
            kind: .commit,
            message: "Add explicit file"
        )
        let clean = try await runner.run(rootURL: root, operation: .status)
        XCTAssertFalse(clean.contains("new.txt"), clean)

        try Data("changed\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        _ = try await runner.runMutation(
            rootURL: root,
            kind: .restore,
            paths: ["tracked.txt"]
        )
        XCTAssertEqual(
            try String(contentsOf: root.appendingPathComponent("tracked.txt"), encoding: .utf8),
            "base\n"
        )
    }

    func testRunnerKillsOutputFloodAndReturnsOnlyAfterReap() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(in: root, body: "exec /usr/bin/yes x")

        do {
            _ = try await GitSandboxRunner(helperURL: helper).run(
                rootURL: root,
                operation: .status
            )
            XCTFail("Expected bounded output failure")
        } catch let error as GitAutomationError {
            XCTAssertEqual(error, .outputTooLarge(GitSandboxRunner.maxStandardOutputBytes))
        }
    }

    func testRunnerCancellationTerminatesAndReapsHelper() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(in: root, body: "exec /bin/sleep 30")
        let task = Task {
            try await GitSandboxRunner(helperURL: helper).run(
                rootURL: root,
                operation: .status
            )
        }
        try await Task.sleep(for: .milliseconds(100))
        let started = ContinuousClock.now
        task.cancel()

        do {
            _ = try await task.value
            XCTFail("Expected cancellation")
        } catch is CancellationError {
            XCTAssertLessThan(ContinuousClock.now - started, .seconds(2))
        }
    }

    func testRunnerKillsTermIgnoringProcessGroupBeforeCancellationReturns() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let pidFile = root.appendingPathComponent("helper.pid")
        let helper = try makeExecutable(
            in: root,
            body: "trap '' TERM; echo $$ > '\(pidFile.path)'; while :; do /bin/sleep 1; done"
        )
        let task = Task {
            try await GitSandboxRunner(helperURL: helper).run(
                rootURL: root,
                operation: .status
            )
        }
        for _ in 0..<100 where !FileManager.default.fileExists(atPath: pidFile.path) {
            try await Task.sleep(for: .milliseconds(10))
        }
        let pidText = try String(contentsOf: pidFile, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let pid = try XCTUnwrap(Int32(pidText))
        task.cancel()

        do {
            _ = try await task.value
            XCTFail("Expected cancellation")
        } catch is CancellationError {
            XCTAssertEqual(Darwin.kill(pid, 0), -1)
            XCTAssertEqual(errno, ESRCH)
        }
    }

    func testRunnerRejectsGitDirectoryReplacementAfterHelperExit() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(
            in: root,
            body: "cd '\(root.path)'; mv .git .git-replaced; mkdir -p .git/objects/info; printf changed"
        )

        do {
            _ = try await GitSandboxRunner(helperURL: helper).run(
                rootURL: root,
                operation: .status
            )
            XCTFail("Expected .git identity replacement to be rejected")
        } catch let error as GitAutomationError {
            guard case .unsafeRepository = error else {
                return XCTFail("Unexpected error: \(error)")
            }
        }
    }

    @MainActor
    func testGitToolRequiresApprovalBeforeRunnerLaunch() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(in: root, body: "exit 99")
        var requested = false
        var event: String?
        let toolbox = GitToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: GitSandboxRunner(helperURL: helper),
            requestApproval: { _, _ in
                requested = true
                return false
            },
            onEvent: { _, _, result, _ in event = result }
        )

        let result = try await toolbox.dispatch(
            name: "git_status",
            arguments: [:]
        )

        XCTAssertTrue(requested)
        XCTAssertEqual(result, "The user declined the Git operation")
        XCTAssertEqual(event, result)
    }

    @MainActor
    func testGitMutationUsesSeparateOneShotApproval() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("value\n".utf8).write(to: root.appendingPathComponent("note.txt"))
        let helper = try makeExecutable(in: root, body: "exit 99")
        var readApprovalCount = 0
        var mutationApprovalCount = 0
        let toolbox = GitToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: GitSandboxRunner(helperURL: helper),
            requestApproval: { _, _ in readApprovalCount += 1; return true },
            requestMutationApproval: { _, _ in mutationApprovalCount += 1; return false },
            onEvent: { _, _, _, _ in }
        )

        let result = try await toolbox.dispatch(
            name: "git_add",
            arguments: ["paths": .array([.string("note.txt")])]
        )

        XCTAssertEqual(readApprovalCount, 0)
        XCTAssertEqual(mutationApprovalCount, 1)
        XCTAssertEqual(result, "The user declined the Git mutation")
    }

    @MainActor
    func testGitAddDoesNotConflictOnMetadataOnlyChangeDuringApproval() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("GitAddXattr-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try runGit(["init", "-q"], in: root)
        try runGit(["config", "user.name", "LLMini Test"], in: root)
        try runGit(["config", "user.email", "test@example.invalid"], in: root)
        let url = root.appendingPathComponent("note.txt")
        try Data("value\n".utf8).write(to: url)
        let runner = try XCTUnwrap(GitSandboxRunner.bundledIfAvailable())
        let toolbox = GitToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: runner,
            requestApproval: { _, _ in true },
            requestMutationApproval: { _, _ in
                do {
                    let stamp = try TestMetadataStamp.apply(to: url)
                    XCTAssertNotEqual(stamp.before, stamp.after)
                    XCTAssertTrue(stamp.after.matchesContents(of: stamp.before))
                } catch {
                    XCTFail("xattr stamp failed: \(error)")
                    return false
                }
                return true
            },
            onEvent: { _, _, _, _ in }
        )
        let result = try await toolbox.typedDispatch(
            name: "git_add",
            arguments: ["paths": .array([.string("note.txt")])]
        )
        XCTAssertEqual(result.kind, .succeeded, result.payload)
        XCTAssertFalse(result.payload.hasPrefix("Conflict:"), result.payload)
    }

    @MainActor
    func testGitAddConflictsWhenBytesChangeDuringApproval() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("GitAddBytes-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try runGit(["init", "-q"], in: root)
        try runGit(["config", "user.name", "LLMini Test"], in: root)
        try runGit(["config", "user.email", "test@example.invalid"], in: root)
        let url = root.appendingPathComponent("note.txt")
        try Data("value\n".utf8).write(to: url)
        let runner = try XCTUnwrap(GitSandboxRunner.bundledIfAvailable())
        let toolbox = GitToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: runner,
            requestApproval: { _, _ in true },
            requestMutationApproval: { _, _ in
                try? Data("changed\n".utf8).write(to: url)
                return true
            },
            onEvent: { _, _, _, _ in }
        )
        let result = try await toolbox.typedDispatch(
            name: "git_add",
            arguments: ["paths": .array([.string("note.txt")])]
        )
        XCTAssertEqual(result.kind, .conflict, result.payload)
    }

    @MainActor
    func testGitRestorePublishesRollbackCheckpoint() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("GitRestoreCheckpoint-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try runGit(["init", "-q"], in: root)
        try runGit(["config", "user.name", "LLMini Test"], in: root)
        try runGit(["config", "user.email", "test@example.invalid"], in: root)
        try Data("base\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        try runGit(["add", "tracked.txt"], in: root)
        try runGit(["commit", "-qm", "initial"], in: root)
        try Data("changed\n".utf8).write(to: root.appendingPathComponent("tracked.txt"))
        let runner = try XCTUnwrap(GitSandboxRunner.bundledIfAvailable())
        var checkpoint: (String, Data?, Data)?
        let toolbox = GitToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: runner,
            requestApproval: { _, _ in true },
            requestMutationApproval: { _, _ in true },
            onEvent: { _, _, _, _ in },
            onFileCheckpoint: { checkpoint = ($0, $1, $2) }
        )

        let result = try await toolbox.dispatch(
            name: "git_restore",
            arguments: ["paths": .array([.string("tracked.txt")])]
        )

        XCTAssertFalse(result.hasPrefix("Error:"), result)
        XCTAssertEqual(checkpoint?.0, "tracked.txt")
        XCTAssertEqual(checkpoint?.1, Data("changed\n".utf8))
        XCTAssertEqual(checkpoint?.2, Data("base\n".utf8))
    }

    @MainActor
    func testCancelledGitToolDoesNotPublishEvent() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(in: root, body: "exec /bin/sleep 30")
        var eventCount = 0
        let toolbox = GitToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: GitSandboxRunner(helperURL: helper),
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in eventCount += 1 }
        )
        let task = Task {
            try await toolbox.dispatch(name: "git_status", arguments: [:])
        }
        try await Task.sleep(for: .milliseconds(100))
        task.cancel()

        do {
            _ = try await task.value
            XCTFail("Expected cancellation")
        } catch is CancellationError {
            XCTAssertEqual(eventCount, 0)
        }
    }

    @MainActor
    func testProjectCommandRequiresOneShotApprovalBeforeHelperLaunch() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("CommandApproval-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(in: root, body: "exit 99")
        var approvalDetail = ""
        var event = ""
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { _, detail in
                approvalDetail = detail
                return false
            },
            onEvent: { _, _, result, _ in event = result }
        )

        let result = try await toolbox.dispatch(arguments: [
            "kind": .string("script"),
            "path": .string("scripts/build.sh"),
        ])

        XCTAssertTrue(approvalDetail.contains("This approval applies to this command only"))
        XCTAssertTrue(
            approvalDetail.contains(
                "can read or modify files accessible to this Mac user"
            ),
            approvalDetail
        )
        XCTAssertTrue(
            approvalDetail.contains(
                "launched code is not confined to that directory"
            ),
            approvalDetail
        )
        XCTAssertFalse(approvalDetail.contains("Build data stays"))
        let packet = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(result.utf8)) as? [String: Any]
        )
        XCTAssertEqual(packet["process_log"] as? String, "The user declined the project command")
        XCTAssertEqual((packet["command_result"] as? [String: Any])?["outcomeKind"] as? String, "declined")
        XCTAssertEqual(event, result)
    }

    @MainActor
    func testSwiftPackageCommandAcceptsOnlyExistingPackageManifestPath() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("SwiftCommandPath-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("// swift-tools-version: 6.0\n".utf8)
            .write(to: root.appendingPathComponent("Package.swift"))
        let helper = try makeExecutable(in: root, body: "exit 99")
        var approvalCount = 0
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { _, _ in approvalCount += 1; return false },
            onEvent: { _, _, _, _ in }
        )

        let valid = try await toolbox.dispatch(arguments: [
            "kind": .string("swift"),
            "path": .string("Package.swift"),
            "action": .string("build"),
            "configuration": .string("debug"),
        ])
        let validPacket = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(valid.utf8)) as? [String: Any]
        )
        XCTAssertEqual(validPacket["process_log"] as? String, "The user declined the project command")
        XCTAssertEqual((validPacket["command_result"] as? [String: Any])?["outcomeKind"] as? String, "declined")
        XCTAssertEqual(approvalCount, 1)

        let invalid = try await toolbox.dispatch(arguments: [
            "kind": .string("swift"),
            "path": .string("Nested/Package.swift"),
            "action": .string("build"),
        ])
        XCTAssertTrue(invalid.contains("descriptor-validated regular Package.swift"), invalid)
        XCTAssertEqual(approvalCount, 1, "Invalid manifests must fail before approval or helper launch")
    }

    @MainActor
    func testSwiftPackageCommandRejectsUnsupportedSubcommandAndFlags() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("SwiftCommandGrammar-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("// swift-tools-version: 6.0\n".utf8)
            .write(to: root.appendingPathComponent("Package.swift"))
        let helper = try makeExecutable(in: root, body: "exit 99")
        var approvalCount = 0
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { _, _ in approvalCount += 1; return true },
            onEvent: { _, _, _, _ in }
        )

        let unsupported = try await toolbox.dispatch(arguments: [
            "kind": .string("swift"),
            "path": .string("Package.swift"),
            "action": .string("archive"),
        ])
        let unsupportedPacket = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(unsupported.utf8)) as? [String: Any]
        )
        XCTAssertTrue((unsupportedPacket["process_log"] as? String)?.hasPrefix("Error: Swift package action must be build or test") == true)
        XCTAssertEqual((unsupportedPacket["command_result"] as? [String: Any])?["outcomeKind"] as? String, "failed")

        let forbiddenFlag = try await toolbox.dispatch(arguments: [
            "kind": .string("swift"),
            "path": .string("Package.swift"),
            "action": .string("test"),
            "arguments": .array([.string("--disable-sandbox")]),
        ])
        XCTAssertTrue(forbiddenFlag.contains("arguments accepts only"), forbiddenFlag)
        XCTAssertEqual(approvalCount, 0, "Rejected SwiftPM argv must never reach approval or the helper")
    }

    func testProjectCommandSchemaTypesArgumentsAndDocumentsActionAliases() throws {
        let spec = try XCTUnwrap(WorkspaceCommandToolbox.toolSpecs.first)
        let encoded = try JSONSerialization.data(withJSONObject: JSONValue.from(spec).anyValue)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
        let function = try XCTUnwrap(object["function"] as? [String: Any])
        let parameters = try XCTUnwrap(function["parameters"] as? [String: Any])
        let properties = try XCTUnwrap(parameters["properties"] as? [String: Any])
        let arguments = try XCTUnwrap(properties["arguments"] as? [String: Any])
        let items = try XCTUnwrap(arguments["items"] as? [String: Any])
        XCTAssertEqual(arguments["type"] as? String, "array")
        XCTAssertEqual(items["type"] as? String, "string")
        XCTAssertEqual(parameters["additionalProperties"] as? Bool, false)
        XCTAssertFalse((parameters["required"] as? [String] ?? []).contains("arguments"))
        let description = try XCTUnwrap(arguments["description"] as? String)
        XCTAssertTrue(description.contains("omission, [], or exactly [\"build\"]/[\"test\"]"))
        XCTAssertTrue(description.contains("never --filter in arguments"))
    }


    @MainActor
    func testCommandAliasesRejectConflictAndShowOneExactValidCallBeforeApproval() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("CommandAliasErrors-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        var approvals = 0
        let command = WorkspaceCommandToolbox(policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: root.appendingPathComponent("must-not-launch")),
            requestApproval: { _, _ in approvals += 1; return false }, onEvent: { _, _, _, _ in })
        let rejected: [[String: JSONValue]] = [
            ["kind": .string("swift"), "path": .string("calc/Package.swift"), "action": .string("test"), "arguments": .array([.string("build")])],
            ["kind": .string("swift"), "path": .string("calc/Package.swift"), "arguments": .array([.string("build"), .string("--disable-sandbox")])],
            ["kind": .string("xcodebuild"), "path": .string("calc"), "arguments": .array([])],
        ]
        for arguments in rejected {
            let result = try await command.typedDispatch(arguments: arguments)
            XCTAssertEqual(result.kind, .failed)
            XCTAssertFalse(result.processMayHaveStarted)
            let packet = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(result.payload.utf8)) as? [String: Any])
            let error = try XCTUnwrap(packet["process_log"] as? String)
            XCTAssertTrue(error.hasPrefix("Error:"), error)
            XCTAssertTrue(error.contains(". Use {"), error)
            XCTAssertFalse(error.contains("\n"), error)
            XCTAssertLessThan(error.count, 350)
        }
        XCTAssertEqual(approvals, 0)
    }

    func testCommandSchemaFailuresCarryOneValidCallWithoutReplacingPolicyErrors() {
        let arguments: [String: JSONValue] = ["kind": .string("swift"), "path": .string("calc/Package.swift")]
        let mapped = WorkspaceCommandToolbox.schemaError(.invalidArguments("Argument action must be build or test"), arguments: arguments)
        guard case .invalidArguments(let message) = mapped else { return XCTFail("Expected invalid arguments") }
        XCTAssertEqual(message, "Error: Argument action must be build or test. Use {\"action\":\"build\",\"kind\":\"swift\",\"path\":\"calc/Package.swift\"}.")
        let denied = AgentRuntime.ToolError.policyRejected("Frozen command refused")
        XCTAssertEqual(WorkspaceCommandToolbox.schemaError(denied, arguments: arguments), denied)
    }

    @MainActor
    func testXcodeEmptyArgumentsAndSingleActionUseTheSameApproval() async throws {
        let root = TestFixtureDirectory.root.appendingPathComponent("XcodeAliases-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        var approvals: [String] = []
        let command = WorkspaceCommandToolbox(policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: root.appendingPathComponent("must-not-launch")),
            requestApproval: { _, detail in approvals.append(detail); return false }, onEvent: { _, _, _, _ in })
        for form: [String: JSONValue] in [[:], ["arguments": .array([])], ["arguments": .array([.string("build")])]] {
            let arguments = ["kind": JSONValue.string("xcodebuild"), "path": .string("Fixture.xcodeproj"),
                "container": .string("project"), "scheme": .string("Fixture")].merging(form) { _, new in new }
            let result = try await command.typedDispatch(arguments: arguments)
            XCTAssertEqual(result.kind, .declined)
        }
        XCTAssertEqual(approvals.count, 3)
        XCTAssertEqual(Set(approvals).count, 1)
    }



    @MainActor
    func testProjectCommandApprovalDifferentiatesBuildAndTestRisk() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("SwiftCommandRisk-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("// swift-tools-version: 6.0\n".utf8)
            .write(to: root.appendingPathComponent("Package.swift"))
        let helper = try makeExecutable(in: root, body: "exit 99")
        var approvals: [(String, String)] = []
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { title, detail in approvals.append((title, detail)); return false },
            onEvent: { _, _, _, _ in }
        )

        for action in ["build", "test"] {
            _ = try await toolbox.dispatch(arguments: [
                "kind": .string("swift"),
                "path": .string("Package.swift"),
                "action": .string(action),
            ])
        }

        XCTAssertEqual(approvals.map(\.0), ["Run Swift package build?", "Run Swift package tests?"])
        XCTAssertTrue(approvals[0].1.contains("Risk: build execution"), approvals[0].1)
        XCTAssertTrue(approvals[1].1.contains("Risk: test execution"), approvals[1].1)
        XCTAssertNotEqual(approvals[0].1, approvals[1].1)
    }

    func testBundledHelperBuildsMinimalSwiftPackageInLLMiniScratchOnly() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("SwiftCommandIntegration-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeMinimalSwiftPackage(at: root, message: "Mini")
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())

        let result = try await runner.run(rootURL: root) { validated in
            WorkspaceCommandRequest(
                workspacePath: validated.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validated.device,
                    inode: validated.inode,
                    birthSeconds: validated.birthSeconds,
                    birthNanoseconds: validated.birthNanoseconds
                ),
                kind: .swift,
                relativePath: "Package.swift",
                scriptArguments: [],
                containerKind: nil,
                scheme: nil,
                action: .build,
                configuration: "debug",
                destination: nil
            )
        }

        XCTAssertTrue(result.contains("Build complete"), result)
        let scratch = try swiftPackageScratchRelativePath(at: root)
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: root.appendingPathComponent(scratch)
                .appendingPathComponent("debug/Mini").path
        ))
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: root.appendingPathComponent(".build").path
        ))
    }

    func testBundledHelperRunsLiteralSwiftPackageTestFilter() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("SwiftCommandFilter-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeFocusedSwiftPackage(at: root)
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())

        let result = try await runner.runDetailed(rootURL: root) { validated in
            WorkspaceCommandRequest(
                workspacePath: validated.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validated.device,
                    inode: validated.inode,
                    birthSeconds: validated.birthSeconds,
                    birthNanoseconds: validated.birthNanoseconds
                ),
                kind: .swift,
                relativePath: "Package.swift",
                scriptArguments: [],
                containerKind: nil,
                scheme: nil,
                action: .test,
                configuration: "debug",
                destination: nil,
                testFilter: "applyCastling"
            )
        }

        XCTAssertEqual(
            result.structuredTestSummary,
            ProjectTestSummary(executed: 2, passed: 2)
        )
        XCTAssertFalse(
            result.transcript.contains("the unrelated test must remain filtered out"),
            result.transcript
        )
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: root.appendingPathComponent(".build").path
        ))
    }

    func testBundledHelperDoesNotReuseCopiedOrMovedSwiftModuleCache() async throws {
        let parent = TestFixtureDirectory.root
            .appendingPathComponent(
                "SwiftCommandRelocation-\(UUID().uuidString)",
                isDirectory: true
            )
        let source = parent.appendingPathComponent("Source", isDirectory: true)
        let copied = parent.appendingPathComponent("Copied", isDirectory: true)
        let moved = parent.appendingPathComponent("Moved", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: parent) }
        try writeFocusedSwiftPackage(at: source)
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())

        func runFocusedTest(at package: URL) async throws -> WorkspaceCommandRunner.ExecutionResult {
            try await runner.runDetailed(rootURL: package) { validated in
                WorkspaceCommandRequest(
                    workspacePath: validated.url.path,
                    workspaceIdentity: GitDirectoryIdentity(
                        device: validated.device,
                        inode: validated.inode,
                        birthSeconds: validated.birthSeconds,
                        birthNanoseconds: validated.birthNanoseconds
                    ),
                    kind: .swift,
                    relativePath: "Package.swift",
                    scriptArguments: [],
                    containerKind: nil,
                    scheme: nil,
                    action: .test,
                    configuration: "debug",
                    destination: nil,
                    testFilter: "applyCastling"
                )
            }
        }

        let sourceResult = try await runFocusedTest(at: source)
        XCTAssertEqual(
            sourceResult.structuredTestSummary,
            ProjectTestSummary(executed: 2, passed: 2)
        )
        let sourceScratch = try swiftPackageScratchRelativePath(at: source)
        XCTAssertTrue(containsSwiftModuleCache(
            in: source.appendingPathComponent(sourceScratch)
        ))

        // Copying the package copies SwiftPM's absolute-path ModuleCache too.
        // A new directory identity must select a fresh managed scratch path.
        try FileManager.default.copyItem(at: source, to: copied)
        XCTAssertTrue(containsSwiftModuleCache(
            in: copied.appendingPathComponent(sourceScratch)
        ))
        let copiedScratch = try swiftPackageScratchRelativePath(at: copied)
        XCTAssertNotEqual(copiedScratch, sourceScratch)
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: copied.appendingPathComponent(copiedScratch).path
        ))
        let copiedResult = try await runFocusedTest(at: copied)
        XCTAssertEqual(
            copiedResult.structuredTestSummary,
            ProjectTestSummary(executed: 2, passed: 2)
        )

        // A same-volume move keeps the directory inode, so location is also
        // part of the key. The copied cache remains present but is not reused.
        try FileManager.default.moveItem(at: copied, to: moved)
        XCTAssertTrue(containsSwiftModuleCache(
            in: moved.appendingPathComponent(copiedScratch)
        ))
        let movedScratch = try swiftPackageScratchRelativePath(at: moved)
        XCTAssertNotEqual(movedScratch, copiedScratch)
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: moved.appendingPathComponent(movedScratch).path
        ))
        let movedResult = try await runFocusedTest(at: moved)
        XCTAssertEqual(
            movedResult.structuredTestSummary,
            ProjectTestSummary(executed: 2, passed: 2)
        )
    }

    func testStrictToolboxPrecreatesNestedPackageScratchBeforeObservation() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("StrictNestedSwiftCommand-\(UUID().uuidString)", isDirectory: true)
        let package = root.appendingPathComponent(
            "Packages/GameCore",
            isDirectory: true
        )
        defer { try? FileManager.default.removeItem(at: root) }
        try writeFocusedSwiftPackage(at: package)
        let preexistingBuild = package.appendingPathComponent(
            ".build",
            isDirectory: true
        )
        try FileManager.default.createDirectory(
            at: preexistingBuild,
            withIntermediateDirectories: true
        )
        try FileManager.default.createDirectory(
            at: preexistingBuild.appendingPathComponent(
                "arm64-apple-macosx/debug",
                isDirectory: true
            ),
            withIntermediateDirectories: true
        )
        try FileManager.default.createSymbolicLink(
            atPath: preexistingBuild.appendingPathComponent("debug").path,
            withDestinationPath: "arm64-apple-macosx/debug"
        )
        let managedBuild = package.appendingPathComponent(
            ".llmini-build",
            isDirectory: true
        )
        XCTAssertFalse(FileManager.default.fileExists(atPath: managedBuild.path))

        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable()),
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in },
            observesWorkspaceEffects: true
        )
        let outcome = try await toolbox.typedDispatch(arguments: [
            "kind": .string("swift"),
            "path": .string("Packages/GameCore/Package.swift"),
            "action": .string("test"),
            "filter": .string("applyCastling"),
        ])

        XCTAssertEqual(outcome.kind, .succeeded, outcome.payload)
        XCTAssertEqual(outcome.projectWorkspaceEffect, .unchanged)
        XCTAssertEqual(outcome.projectCommandReceipt?.workspaceEffect, .unchanged)
        XCTAssertEqual(outcome.projectCommandReceipt?.executedTests, 2)
        XCTAssertEqual(outcome.projectCommandReceipt?.passedTests, 2)
        XCTAssertTrue(FileManager.default.fileExists(atPath: managedBuild.path))
    }

    func testStrictTrackedSwiftPackageRedThenGreenPreservesGitIndexAndWorkspace() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("StrictTrackedSwiftCommand-\(UUID().uuidString)", isDirectory: true)
        let package = root.appendingPathComponent("Packages/GameCore", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeFocusedSwiftPackage(at: package)
        let sourcePath = "Packages/GameCore/Sources/Focused/Focused.swift"
        let source = root.appendingPathComponent(sourcePath)
        let failingSource = Data("public func focusedIdentity(_ value: Bool) -> Bool { false }\n".utf8)
        let repairedSource = Data("public func focusedIdentity(_ value: Bool) -> Bool { value }\n".utf8)
        try failingSource.write(to: source)
        try Data("**/.llmini-build/\n**/.build/\n".utf8)
            .write(to: root.appendingPathComponent(".gitignore"))
        try runGit(["init", "-q"], in: root)
        try runGit(["add", "--", ".gitignore", "Packages/GameCore/Package.swift",
                    sourcePath, "Packages/GameCore/Tests/FocusedTests/FocusedTests.swift"], in: root)
        try runGit(["-c", "user.name=LLMini Test", "-c", "user.email=test@example.invalid",
                    "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgSign=false",
                    "commit", "--no-gpg-sign", "-qm", "Tracked failing fixture"], in: root)

        let policy = WorkspacePathPolicy(rootURL: root)
        let indexBefore = try policy.nodeIdentity(at: ".git/index")
        let gitDirectoryBefore = try policy.nodeIdentity(at: ".git")
        let indexBytesBefore = try Data(contentsOf: root.appendingPathComponent(".git/index"))
        let managedPath = "Packages/GameCore/.llmini-build"
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent(managedPath).path))
        let toolbox = WorkspaceCommandToolbox(
            policy: policy,
            runner: try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable()),
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in },
            observesWorkspaceEffects: true
        )
        let arguments: [String: JSONValue] = [
            "kind": .string("swift"),
            "path": .string("Packages/GameCore/Package.swift"),
            "action": .string("test"),
            "configuration": .string("debug"),
            "filter": .string("FocusedTests/test_applyCastlingKingside"),
        ]

        // An actual executed XCTest assertion failure, not a compile failure or
        // zero-match filter. The command may write only its exact scratch tree.
        let red = try await toolbox.typedDispatch(arguments: arguments)
        XCTAssertEqual(red.kind, .failed, red.payload)
        XCTAssertEqual(red.projectCommandReceipt?.processExitStatus, 1, red.payload)
        XCTAssertEqual(red.projectCommandReceipt?.executedTests, 1, red.payload)
        XCTAssertEqual(red.projectCommandReceipt?.passedTests, 0, red.payload)
        XCTAssertEqual(red.projectWorkspaceEffect, .unchanged, red.payload)
        XCTAssertEqual(red.projectCommandReceipt?.workspaceEffect, .unchanged, red.payload)
        XCTAssertEqual(try policy.nodeIdentity(at: ".git/index"), indexBefore)
        XCTAssertEqual(try policy.nodeIdentity(at: ".git"), gitDirectoryBefore)
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent(".git/index")), indexBytesBefore)
        XCTAssertEqual(try Data(contentsOf: source), failingSource)

        let beforeFixtureRepair = WorkspaceDigestObserver.capture(
            policy: policy, excludedDirectoryNames: [],
            excludedRelativePaths: [managedPath], includeFileContents: true
        )
        XCTAssertTrue(beforeFixtureRepair.isComplete, beforeFixtureRepair.failureReason ?? "")
        // This is a test-owned edit between commands, never an allowed side
        // effect of the red command. It must still invalidate the exact digest.
        try repairedSource.write(to: source)
        let afterFixtureRepair = WorkspaceDigestObserver.capture(
            policy: policy, excludedDirectoryNames: [],
            excludedRelativePaths: [managedPath], includeFileContents: true
        )
        XCTAssertEqual(AgentRuntime.ProjectWorkspaceEffect.comparing(
            beforeFixtureRepair, afterFixtureRepair), .changed, afterFixtureRepair.failureReason ?? "")

        let green = try await toolbox.typedDispatch(arguments: arguments)
        XCTAssertEqual(green.kind, .succeeded, green.payload)
        XCTAssertEqual(green.projectCommandReceipt?.processExitStatus, 0, green.payload)
        XCTAssertEqual(green.projectCommandReceipt?.executedTests, 1, green.payload)
        XCTAssertEqual(green.projectCommandReceipt?.passedTests, 1, green.payload)
        XCTAssertEqual(green.projectWorkspaceEffect, .unchanged, green.payload)
        XCTAssertEqual(green.projectCommandReceipt?.workspaceEffect, .unchanged, green.payload)
        XCTAssertEqual(try policy.nodeIdentity(at: ".git/index"), indexBefore)
        XCTAssertEqual(try policy.nodeIdentity(at: ".git"), gitDirectoryBefore)
        XCTAssertEqual(try Data(contentsOf: root.appendingPathComponent(".git/index")), indexBytesBefore)
        XCTAssertEqual(try Data(contentsOf: source), repairedSource)
    }

    func testStrictToolboxRejectsUnverifiableBaselineBeforeHelperLaunch() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("StrictBaselineGuard-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeFocusedSwiftPackage(at: root)
        let marker = root.appendingPathComponent("helper-ran")
        let helper = try makeExecutable(
            in: root,
            body: "touch \(shellQuotedPath(marker))\nexit 0"
        )
        XCTAssertEqual(
            root.appendingPathComponent("unsupported.pipe").path.withCString {
                Darwin.mkfifo($0, mode_t(0o600))
            },
            0
        )
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in },
            observesWorkspaceEffects: true
        )

        let outcome = try await toolbox.typedDispatch(arguments: [
            "kind": .string("swift"),
            "path": .string("Package.swift"),
            "action": .string("test"),
            "filter": .string("applyCastling"),
        ])

        XCTAssertEqual(outcome.kind, .failed)
        XCTAssertFalse(outcome.processMayHaveStarted)
        XCTAssertNil(outcome.projectWorkspaceEffect)
        XCTAssertTrue(outcome.payload.contains("unsupported node"), outcome.payload)
        XCTAssertFalse(FileManager.default.fileExists(atPath: marker.path))
    }

    func testStrictToolboxReportsPassingProcessAsFailedWhenScopeIsNotClean() async throws {
        let cases: [(name: String, helperBody: (URL) -> String,
                     effect: AgentRuntime.ProjectWorkspaceEffect,
                     diagnostic: String)] = [
            (
                "changed",
                { root in
                    "touch \(self.shellQuotedPath(root.appendingPathComponent("escaped.txt")))\nexit 0"
                },
                .changed,
                "exact workspace scope changed"
            ),
            (
                "unverifiable",
                { root in
                    "mkfifo \(self.shellQuotedPath(root.appendingPathComponent("escaped.pipe")))\nexit 0"
                },
                .unverifiable,
                "exact workspace scope could not be verified"
            ),
        ]

        for testCase in cases {
            let root = TestFixtureDirectory.root
                .appendingPathComponent(
                    "Strict PostScope's-\(testCase.name)-\(UUID().uuidString)",
                    isDirectory: true
                )
            defer { try? FileManager.default.removeItem(at: root) }
            try FileManager.default.createDirectory(
                at: root.appendingPathComponent("scripts", isDirectory: true),
                withIntermediateDirectories: true
            )
            try Data("#!/bin/sh\nexit 0\n".utf8).write(
                to: root.appendingPathComponent("scripts/run.sh")
            )
            let helper = try makeExecutable(
                in: root,
                body: testCase.helperBody(root)
            )
            let toolbox = WorkspaceCommandToolbox(
                policy: WorkspacePathPolicy(rootURL: root),
                runner: WorkspaceCommandRunner(helperURL: helper),
                requestApproval: { _, _ in true },
                onEvent: { _, _, _, _ in },
                observesWorkspaceEffects: true
            )

            let outcome = try await toolbox.typedDispatch(arguments: [
                "kind": .string("script"),
                "path": .string("scripts/run.sh"),
            ])

            XCTAssertEqual(outcome.kind, .failed, testCase.name)
            XCTAssertTrue(outcome.processMayHaveStarted, testCase.name)
            XCTAssertTrue(
                outcome.projectCommandReceipt?.processSucceeded == true,
                testCase.name
            )
            XCTAssertEqual(
                outcome.projectWorkspaceEffect,
                testCase.effect,
                testCase.name
            )
            XCTAssertEqual(
                outcome.projectCommandReceipt?.workspaceEffect,
                testCase.effect,
                testCase.name
            )
            XCTAssertTrue(
                outcome.payload.contains("Project command passed, but"),
                outcome.payload
            )
            XCTAssertTrue(
                outcome.payload.contains(testCase.diagnostic),
                outcome.payload
            )
        }
    }

    func testStrictToolboxReportsScopeViolationAlongsideFailedTest() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent(
                "Strict FailedTestScope's-\(UUID().uuidString)",
                isDirectory: true
            )
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(
            at: root,
            withIntermediateDirectories: true
        )
        try Data("// swift-tools-version: 6.0\n".utf8).write(
            to: root.appendingPathComponent("Package.swift")
        )
        let escapedFile = root.appendingPathComponent("escaped.txt")
        let helper = try makeExecutable(
            in: root,
            body: "cat >/dev/null\ntouch \(shellQuotedPath(escapedFile))\nprintf 'test failed\\n'\nexit 65"
        )
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in },
            observesWorkspaceEffects: true
        )

        let outcome = try await toolbox.typedDispatch(arguments: [
            "kind": .string("swift"),
            "path": .string("Package.swift"),
            "action": .string("test"),
            "filter": .string("applyCastling"),
        ])

        XCTAssertEqual(outcome.kind, .failed)
        XCTAssertEqual(outcome.projectCommandReceipt?.processExitStatus, 65)
        XCTAssertFalse(
            outcome.projectCommandReceipt?.verificationSucceeded ?? true
        )
        XCTAssertEqual(outcome.projectWorkspaceEffect, .changed)
        XCTAssertEqual(outcome.projectCommandReceipt?.workspaceEffect, .changed)
        XCTAssertTrue(outcome.payload.contains("Process result: exit status 65"))
        XCTAssertTrue(
            outcome.payload.contains(
                "Contract violation after launch: the exact workspace scope changed"
            ),
            outcome.payload
        )
        XCTAssertTrue(
            outcome.payload.contains("current task can no longer be completed"),
            outcome.payload
        )
    }

    func testStrictToolboxPreservesScopeViolationAfterLongTranscript() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent(
                "Strict LongScopeDiagnostic's-\(UUID().uuidString)",
                isDirectory: true
            )
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("scripts", isDirectory: true),
            withIntermediateDirectories: true
        )
        try Data("#!/bin/sh\nexit 0\n".utf8).write(
            to: root.appendingPathComponent("scripts/run.sh")
        )
        let escapedFile = root.appendingPathComponent("escaped.txt")
        let helper = try makeExecutable(
            in: root,
            body: "cat >/dev/null\n/usr/bin/yes x | /usr/bin/head -c 80000\ntouch \(shellQuotedPath(escapedFile))\nexit 0"
        )
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in },
            observesWorkspaceEffects: true
        )

        let outcome = try await toolbox.typedDispatch(arguments: [
            "kind": .string("script"),
            "path": .string("scripts/run.sh"),
        ])

        XCTAssertEqual(outcome.kind, .failed)
        XCTAssertLessThanOrEqual(
            outcome.payload.utf8.count,
            AgentToolbox.maxToolOutputBytes
        )
        XCTAssertTrue(
            outcome.payload.contains("exact workspace scope changed"),
            String(outcome.payload.suffix(1_000))
        )
        XCTAssertTrue(
            outcome.payload.contains("current task can no longer be completed"),
            String(outcome.payload.suffix(1_000))
        )
    }

    func testStrictToolboxCancellationCapturesChangedScopeOutsideCancelledTask() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent(
                "Strict CancelledScope's-\(UUID().uuidString)",
                isDirectory: true
            )
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("scripts", isDirectory: true),
            withIntermediateDirectories: true
        )
        try Data("#!/bin/sh\nexit 0\n".utf8).write(
            to: root.appendingPathComponent("scripts/run.sh")
        )
        let escapedFile = root.appendingPathComponent("escaped.txt")
        let helper = try makeExecutable(
            in: root,
            body: "cat >/dev/null\ntouch \(shellQuotedPath(escapedFile))\nexec /bin/sleep 30"
        )
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { _, _ in true },
            onEvent: { _, _, _, _ in },
            observesWorkspaceEffects: true
        )
        let task = Task {
            try await toolbox.typedDispatch(arguments: [
                "kind": .string("script"),
                "path": .string("scripts/run.sh"),
            ])
        }
        for _ in 0..<200 where !FileManager.default.fileExists(
            atPath: escapedFile.path
        ) {
            try await Task.sleep(for: .milliseconds(10))
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: escapedFile.path))
        task.cancel()

        let outcome = try await task.value
        XCTAssertEqual(outcome.kind, .cancelled)
        XCTAssertTrue(outcome.processMayHaveStarted)
        XCTAssertEqual(outcome.projectWorkspaceEffect, .changed)
        XCTAssertTrue(
            outcome.payload.contains(
                "Contract violation after launch: the exact workspace scope changed"
            ),
            outcome.payload
        )
    }

    func testBundledHelperCombinesMixedSwiftTestingAndXCTestWithoutDoubleCount() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("SwiftCommandMixed-\(UUID().uuidString)", isDirectory: true)
        var shouldRemoveFixture = false
        defer {
            if shouldRemoveFixture {
                try? FileManager.default.removeItem(at: root)
            } else {
                print("Retained mixed-framework fixture: \(root.path)")
            }
        }
        try writeMixedSwiftPackage(at: root)
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())

        let result = try await runner.runDetailed(rootURL: root) { validated in
            WorkspaceCommandRequest(
                workspacePath: validated.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validated.device,
                    inode: validated.inode,
                    birthSeconds: validated.birthSeconds,
                    birthNanoseconds: validated.birthNanoseconds
                ),
                kind: .swift,
                relativePath: "Package.swift",
                scriptArguments: [],
                containerKind: nil,
                scheme: nil,
                action: .test,
                configuration: nil,
                destination: nil
            )
        }

        XCTAssertTrue(result.succeeded, result.transcript)
        shouldRemoveFixture = result.structuredTestSummary == ProjectTestSummary(executed: 4, passed: 4)
        XCTAssertEqual(result.structuredTestSummary, ProjectTestSummary(executed: 4, passed: 4))
        let resultFiles = try FileManager.default.contentsOfDirectory(
            atPath: root.appendingPathComponent(".llmini-build/TestResults").path
        )
        XCTAssertEqual(resultFiles.filter { $0.hasSuffix(".jsonl") }.count, 1)
        XCTAssertEqual(
            resultFiles.filter {
                $0.hasSuffix(".xml") && !$0.hasSuffix("-swift-testing.xml")
            }.count,
            1
        )
    }

    func testBundledHelperRejectsTestFilterOutsideSwiftTestBeforeLaunch() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("CommandFilterBoundary-\(UUID().uuidString)", isDirectory: true)
        let scripts = root.appendingPathComponent("scripts", isDirectory: true)
        try FileManager.default.createDirectory(at: scripts, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("touch filter-ran\n".utf8)
            .write(to: scripts.appendingPathComponent("marker.sh"))
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())

        do {
            _ = try await runner.run(rootURL: root) { validated in
                WorkspaceCommandRequest(
                    workspacePath: validated.url.path,
                    workspaceIdentity: GitDirectoryIdentity(
                        device: validated.device,
                        inode: validated.inode,
                        birthSeconds: validated.birthSeconds,
                        birthNanoseconds: validated.birthNanoseconds
                    ),
                    kind: .script,
                    relativePath: "scripts/marker.sh",
                    scriptArguments: [],
                    containerKind: nil,
                    scheme: nil,
                    action: nil,
                    configuration: nil,
                    destination: nil,
                    testFilter: "applyCastling"
                )
            }
            XCTFail("A test filter on a script request must fail closed")
        } catch let error as WorkspaceCommandError {
            guard case .helperFailed(let detail) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertTrue(detail.contains("available only for kind swift"), detail)
        }
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: root.appendingPathComponent("filter-ran").path
        ))
    }

    func testBundledHelperBindsSwiftPackageToDirectoryDescriptorAcrossPathSwap() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("SwiftCommandFDSwap-\(UUID().uuidString)", isDirectory: true)
        let package = root.appendingPathComponent("Package", isDirectory: true)
        let retainedPackage = root.appendingPathComponent("RetainedPackage", isDirectory: true)
        let outside = TestFixtureDirectory.root
            .appendingPathComponent("SwiftCommandOutside-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try writeMinimalSwiftPackage(at: package, message: "SAFE")
        try writeMinimalSwiftPackage(at: outside, message: "HOSTILE")
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())

        async let buildResult = runner.run(rootURL: root) { validated in
            WorkspaceCommandRequest(
                workspacePath: validated.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validated.device,
                    inode: validated.inode,
                    birthSeconds: validated.birthSeconds,
                    birthNanoseconds: validated.birthNanoseconds
                ),
                kind: .swift,
                relativePath: "Package/Package.swift",
                scriptArguments: [],
                containerKind: nil,
                scheme: nil,
                action: .build,
                configuration: "debug",
                destination: nil
            )
        }

        let supportDirectory = package.appendingPathComponent(".llmini-build", isDirectory: true)
        let deadline = ContinuousClock.now + .seconds(10)
        while !FileManager.default.fileExists(atPath: supportDirectory.path),
              ContinuousClock.now < deadline {
            await Task.yield()
        }
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: supportDirectory.path),
            "Helper did not reach the post-validation support-directory phase"
        )
        try FileManager.default.moveItem(at: package, to: retainedPackage)
        try FileManager.default.createSymbolicLink(at: package, withDestinationURL: outside)

        let result = try await buildResult
        XCTAssertTrue(result.contains("Build complete"), result)
        let scratch = try swiftPackageScratchRelativePath(
            at: retainedPackage,
            intendedLocation: package
        )
        let executable = retainedPackage.appendingPathComponent(scratch)
            .appendingPathComponent("debug/Mini")
        let process = Process()
        TestProcessRegistry.shared.register(process)
        let output = Pipe()
        process.executableURL = executable
        process.standardOutput = output
        process.standardError = Pipe()
        try process.run()
        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 0)
        XCTAssertEqual(
            String(data: output.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8),
            "SAFE\n"
        )
    }

    func testBundledHelperRejectsSwiftPackageDirectorySymlink() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("SwiftCommandFDSymlink-\(UUID().uuidString)", isDirectory: true)
        let outside = TestFixtureDirectory.root
            .appendingPathComponent("SwiftCommandOutside-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try writeMinimalSwiftPackage(at: outside, message: "HOSTILE")
        try FileManager.default.createSymbolicLink(
            at: root.appendingPathComponent("Package", isDirectory: true),
            withDestinationURL: outside
        )
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: outside)
        }
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())

        do {
            _ = try await runner.run(rootURL: root) { validated in
                WorkspaceCommandRequest(
                    workspacePath: validated.url.path,
                    workspaceIdentity: GitDirectoryIdentity(
                        device: validated.device,
                        inode: validated.inode,
                        birthSeconds: validated.birthSeconds,
                        birthNanoseconds: validated.birthNanoseconds
                    ),
                    kind: .swift,
                    relativePath: "Package/Package.swift",
                    scriptArguments: [],
                    containerKind: nil,
                    scheme: nil,
                    action: .test,
                    configuration: "debug",
                    destination: nil
                )
            }
            XCTFail("Expected the symlinked package directory to be rejected")
        } catch let error as WorkspaceCommandError {
            guard case .helperFailed(let detail) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertTrue(detail.contains("command path"), detail)
        }
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: root.appendingPathComponent(".llmini-build").path
        ))
    }

    func testBundledHelperRunsVerifiedProjectScript() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("CommandIntegration-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("scripts", isDirectory: true),
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("printf 'script:%s' \"$1\"\n".utf8)
            .write(to: root.appendingPathComponent("scripts/check.sh"))
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())

        let result = try await runner.run(rootURL: root) { validated in
            WorkspaceCommandRequest(
                workspacePath: validated.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validated.device,
                    inode: validated.inode,
                    birthSeconds: validated.birthSeconds,
                    birthNanoseconds: validated.birthNanoseconds
                ),
                kind: .script,
                relativePath: "scripts/check.sh",
                scriptArguments: ["ok"],
                containerKind: nil,
                scheme: nil,
                action: nil,
                configuration: nil,
                destination: nil
            )
        }

        XCTAssertEqual(result, "script:ok")
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: root.appendingPathComponent(".llmini-build").path
        ))
    }

    func testBundledHelperScriptPathFindsSiblingsWithoutChangingDescriptorOrLiteralArguments() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ScriptPathIntegration-\(UUID().uuidString)", isDirectory: true)
        let scripts = root.appendingPathComponent("scripts", isDirectory: true)
        try FileManager.default.createDirectory(at: scripts, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let source = """
            #!/bin/sh
            set -e
            original="$LLMINI_SCRIPT_PATH"
            descriptor="$0"
            cd "$(dirname "$LLMINI_SCRIPT_PATH")"
            printf 'original=%s\ndescriptor=%s\nargument=%s\n' "$original" "$descriptor" "$1"
            cat sibling.txt
            """
        try Data(source.utf8).write(to: scripts.appendingPathComponent("check.sh"))
        try Data("same-script-directory\n".utf8).write(to: scripts.appendingPathComponent("sibling.txt"))
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())
        let argument = "literal $(touch unwanted); spaces"
        let result = try await runner.run(rootURL: root) { validated in
            WorkspaceCommandRequest(
                workspacePath: validated.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validated.device, inode: validated.inode,
                    birthSeconds: validated.birthSeconds, birthNanoseconds: validated.birthNanoseconds
                ),
                kind: .script,
                relativePath: "scripts/check.sh",
                scriptArguments: [argument],
                containerKind: nil, scheme: nil, action: nil, configuration: nil, destination: nil
            )
        }
        XCTAssertTrue(result.contains("original=scripts/check.sh\n"), result)
        XCTAssertTrue(result.contains("descriptor=/dev/fd/"),
                      "The helper still executes the already verified descriptor: \(result)")
        XCTAssertTrue(result.contains("argument=\(argument)\n"), result)
        XCTAssertTrue(result.contains("same-script-directory"), result)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("unwanted").path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: scripts.appendingPathComponent("unwanted").path))
        XCTAssertEqual(try Data(contentsOf: scripts.appendingPathComponent("check.sh")), Data(source.utf8))
    }

    @MainActor
    func testBundledScriptDescriptorFailureKeepsFailedReceiptAndOffersExistingPathAPI() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ScriptDescriptorFailure-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let script = "#!/bin/sh\nset -e\ncd \"$(dirname \"$0\")\"\nmkdir -p MissingProduct.app/Contents/MacOS\n"
        let scriptURL = root.appendingPathComponent("make_app_bundle.sh")
        try Data(script.utf8).write(to: scriptURL)
        var approvals = 0
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable()),
            requestApproval: { _, _ in approvals += 1; return true },
            onEvent: { _, _, _, _ in }
        )
        let outcome = try await toolbox.typedDispatch(arguments: [
            "kind": .string("script"), "path": .string("make_app_bundle.sh"), "arguments": .array([]),
        ])
        XCTAssertEqual(approvals, 1, "The diagnostic grants no additional command authority")
        XCTAssertEqual(outcome.kind, .failed, outcome.payload)
        XCTAssertEqual(outcome.projectCommandReceipt?.processExitStatus, 1, outcome.payload)
        XCTAssertFalse(outcome.projectCommandReceipt?.verificationSucceeded ?? true)
        XCTAssertTrue(outcome.payload.contains("MissingProduct.app"), outcome.payload)
        XCTAssertTrue(outcome.payload.contains("Process result: exit status 1"), outcome.payload)
        XCTAssertTrue(outcome.payload.contains("LLMINI_SCRIPT_PATH"), outcome.payload)
        XCTAssertFalse(FileManager.default.fileExists(atPath: root.appendingPathComponent("MissingProduct.app").path))
        XCTAssertEqual(try Data(contentsOf: scriptURL), Data(script.utf8))
    }

    func testBundledHelperBuildsMinimalMacAppWithXcode() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("XcodeCommandIntegration-\(UUID().uuidString)", isDirectory: true)
        let project = root.appendingPathComponent("Mini.xcodeproj", isDirectory: true)
        try FileManager.default.createDirectory(at: project, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("import Foundation\nprint(\"Mini\")\n".utf8)
            .write(to: root.appendingPathComponent("main.swift"))
        let pbxproj = """
            // !$*UTF8*$!
            {
              archiveVersion = 1;
              classes = {};
              objectVersion = 56;
              objects = {
                000000000000000000000001 = {isa = PBXBuildFile; fileRef = 000000000000000000000002; };
                000000000000000000000002 = {isa = PBXFileReference; lastKnownFileType = sourcecode.swift; path = main.swift; sourceTree = "<group>"; };
                000000000000000000000003 = {isa = PBXFileReference; explicitFileType = wrapper.application; includeInIndex = 0; path = Mini.app; sourceTree = BUILT_PRODUCTS_DIR; };
                000000000000000000000004 = {isa = PBXGroup; children = (000000000000000000000002, 000000000000000000000005,); sourceTree = "<group>"; };
                000000000000000000000005 = {isa = PBXGroup; children = (000000000000000000000003,); name = Products; sourceTree = "<group>"; };
                000000000000000000000006 = {isa = PBXSourcesBuildPhase; buildActionMask = 2147483647; files = (000000000000000000000001,); runOnlyForDeploymentPostprocessing = 0; };
                000000000000000000000007 = {isa = PBXNativeTarget; buildConfigurationList = 00000000000000000000000C; buildPhases = (000000000000000000000006,); buildRules = (); dependencies = (); name = Mini; productName = Mini; productReference = 000000000000000000000003; productType = "com.apple.product-type.application"; };
                000000000000000000000008 = {isa = PBXProject; attributes = {BuildIndependentTargetsInParallel = 1; LastSwiftUpdateCheck = 1600;}; buildConfigurationList = 00000000000000000000000B; compatibilityVersion = "Xcode 14.0"; developmentRegion = en; hasScannedForEncodings = 0; knownRegions = (en, Base,); mainGroup = 000000000000000000000004; productRefGroup = 000000000000000000000005; projectDirPath = ""; projectRoot = ""; targets = (000000000000000000000007,); };
                000000000000000000000009 = {isa = XCBuildConfiguration; buildSettings = {SDKROOT = macosx;}; name = Debug; };
                00000000000000000000000A = {isa = XCBuildConfiguration; buildSettings = {SDKROOT = macosx;}; name = Release; };
                00000000000000000000000D = {isa = XCBuildConfiguration; buildSettings = {CODE_SIGNING_ALLOWED = NO; GENERATE_INFOPLIST_FILE = YES; MACOSX_DEPLOYMENT_TARGET = 15.0; PRODUCT_BUNDLE_IDENTIFIER = test.llmini.minimal; PRODUCT_NAME = "$(TARGET_NAME)"; SWIFT_VERSION = 5.0;}; name = Debug; };
                00000000000000000000000E = {isa = XCBuildConfiguration; buildSettings = {CODE_SIGNING_ALLOWED = NO; GENERATE_INFOPLIST_FILE = YES; MACOSX_DEPLOYMENT_TARGET = 15.0; PRODUCT_BUNDLE_IDENTIFIER = test.llmini.minimal; PRODUCT_NAME = "$(TARGET_NAME)"; SWIFT_VERSION = 5.0;}; name = Release; };
                00000000000000000000000B = {isa = XCConfigurationList; buildConfigurations = (000000000000000000000009, 00000000000000000000000A,); defaultConfigurationIsVisible = 0; defaultConfigurationName = Debug; };
                00000000000000000000000C = {isa = XCConfigurationList; buildConfigurations = (00000000000000000000000D, 00000000000000000000000E,); defaultConfigurationIsVisible = 0; defaultConfigurationName = Debug; };
              };
              rootObject = 000000000000000000000008;
            }
            """
        try Data(pbxproj.utf8).write(
            to: project.appendingPathComponent("project.pbxproj")
        )
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())

        let result = try await runner.run(rootURL: root) { validated in
            WorkspaceCommandRequest(
                workspacePath: validated.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validated.device,
                    inode: validated.inode,
                    birthSeconds: validated.birthSeconds,
                    birthNanoseconds: validated.birthNanoseconds
                ),
                kind: .xcodebuild,
                relativePath: "Mini.xcodeproj",
                scriptArguments: [],
                containerKind: .project,
                scheme: "Mini",
                action: .build,
                configuration: "Debug",
                destination: "platform=macOS,arch=arm64"
            )
        }

        XCTAssertTrue(result.contains("BUILD SUCCEEDED"), result)
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: root.appendingPathComponent(
                ".llmini-build/DerivedData/Build/Products/Debug/Mini.app",
                isDirectory: true
            ).path
        ))
    }

    func testWorkspaceExecutableCanReadHostFilesBecauseTheHelperIsUnsandboxed() async throws {
        // Honest Developer-ID model: file tools are workspace-bound, but a
        // launched workspace executable is this Mac user. That is not
        // confinement and must not be described as sandbox success.
        let root = TestFixtureDirectory.root
            .appendingPathComponent("AbsoluteArgProbe-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let probe = root.appendingPathComponent("probe.sh")
        try Data(
            """
            #!/bin/sh
            /usr/bin/head -c 4 "$1"
            """.utf8
        ).write(to: probe)
        XCTAssertEqual(Darwin.chmod(probe.path, 0o755), 0)
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())
        let executableSeal = try WorkspacePathPolicy(rootURL: root)
            .sealExecutable(at: "probe.sh")
        let expectedPrefix = String(
            data: try Data(contentsOf: URL(fileURLWithPath: "/etc/passwd")).prefix(4),
            encoding: .utf8
        )
        XCTAssertNotNil(expectedPrefix)

        for kind in [WorkspaceCommandKind.script, .workspaceExecutable] {
            let result = try await runner.run(rootURL: root) { validated in
                WorkspaceCommandRequest(
                    workspacePath: validated.url.path,
                    workspaceIdentity: GitDirectoryIdentity(
                        device: validated.device,
                        inode: validated.inode,
                        birthSeconds: validated.birthSeconds,
                        birthNanoseconds: validated.birthNanoseconds
                    ),
                    kind: kind,
                    relativePath: "probe.sh",
                    scriptArguments: ["/etc/passwd"],
                    containerKind: nil,
                    scheme: nil,
                    action: nil,
                    configuration: nil,
                    destination: nil,
                    executableSeal: kind == .workspaceExecutable
                        ? executableSeal
                        : nil
                )
            }
            XCTAssertEqual(result, expectedPrefix, "Unexpected \(kind.rawValue) probe result")
        }
        XCTAssertThrowsError(
            try WorkspacePathPolicy(rootURL: root).readFile(
                at: "/etc/passwd",
                maximumBytes: 16
            )
        )
    }

    func testToolchainModuleEntryPointsCannotHideInlineEvaluatorsOrPreloadCode() throws {
        for arguments in [["-m", "timeit", "print(1)"], ["-mtimeit", "print(1)"],
                          ["-Imtimeit", "print(1)"], ["-I", "-m", "pdb", "-c", "print(1)"],
                          ["-m"], ["-m", "arbitrary_module"]] {
            XCTAssertThrowsError(try ToolchainCommandPolicy.validate(tool: .python3, arguments: arguments))
        }
        for module in ["pytest", "unittest", "compileall", "doctest"] {
            XCTAssertNoThrow(try ToolchainCommandPolicy.validate(tool: .python3, arguments: ["-I", "-m", module, "tests/test_example.py"]))
        }
        XCTAssertNoThrow(try ToolchainCommandPolicy.validate(tool: .python3, arguments: ["scripts/check.py"]))
        for arguments in [["-r", "setup.js"], ["-rsetup.js"], ["--require=setup.js"],
                          ["--require", "setup.js"], ["--import=data:text/javascript,console.log(1)"],
                          ["--import", "data:text/javascript,console.log(1)"],
                          ["--loader=setup.js"], ["--experimental-loader", "setup.js"]] {
            XCTAssertThrowsError(try ToolchainCommandPolicy.validate(tool: .node, arguments: arguments))
        }
        XCTAssertNoThrow(try ToolchainCommandPolicy.validate(tool: .node, arguments: ["--test", "tests/example.test.js"]))
        XCTAssertNoThrow(try ToolchainCommandPolicy.validate(tool: .node, arguments: ["scripts/check.js"]))
    }

    func testMissingTerminationCallbackUsesObservedProcessExit() throws {
        let process = Process()
        TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/bin/sleep")
        process.arguments = ["0.1"]
        let control = GitChildControl()
        try process.run() // Deliberately no terminationHandler.
        control.install(process)
        let started = Date()
        XCTAssertNil(try control.finish(drains: DispatchGroup(), timeout: 2))
        XCTAssertLessThan(Date().timeIntervalSince(started), 1)
        XCTAssertFalse(process.isRunning)
        XCTAssertEqual(control.descendantObserverCounts.active, 0)
    }

    func testRegistrationDeadlineWithholdsRequestAndRetainsPendingMonitor() throws {
        let queue = DispatchQueue(label: "LLMini.test.delayed-observer")
        queue.suspend()
        let process = Process()
        TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/bin/sleep")
        process.arguments = ["3"] // Fixture self-expires even if escalation regresses.
        let control = GitChildControl(observationQueue: queue, joinLimit: 0.1)
        try process.run()
        let started = Date()
        XCTAssertFalse(control.install(process))
        XCTAssertThrowsError(try control.finish(drains: DispatchGroup(), timeout: 1)) {
            XCTAssertTrue($0 is GitChildControl.CleanupFailure)
        }
        XCTAssertLessThan(Date().timeIntervalSince(started), 1.5)
        XCTAssertFalse(process.isRunning)
        XCTAssertThrowsError(try GitChildControl().checkCancellationBeforeLaunch())
        XCTAssertThrowsError(try GitChildControl.requireCompletedCleanup())
        queue.resume()
        let deadline = Date(timeIntervalSinceNow: 3)
        while Date() < deadline {
            if (try? GitChildControl.requireCompletedCleanup()) != nil { break }
            Thread.sleep(forTimeInterval: 0.02)
        }
        XCTAssertNoThrow(try GitChildControl.requireCompletedCleanup())
        XCTAssertEqual(control.descendantObserverCounts.active, 0)
    }

    func testUnjoinedOutputRetainsOwnershipAndRefusesReplayOutcome() throws {
        let process = Process()
        TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/usr/bin/true")
        let control = GitChildControl(observationQueue: .global(), joinLimit: 0.1)
        try process.run()
        control.install(process)
        let drains = DispatchGroup()
        drains.enter() // Simulate a suspended stream consumer after child exit.
        XCTAssertThrowsError(try control.finish(drains: drains, timeout: 1)) { error in
            guard let failure = error as? GitChildControl.CleanupFailure else { return XCTFail("Wrong failure") }
            XCTAssertEqual(failure.outcome.kind, .unknown)
            XCTAssertEqual(failure.outcome.processMayHaveStarted, true)
        }
        XCTAssertTrue(control.shouldStopDraining)
        XCTAssertThrowsError(try GitChildControl.requireCompletedCleanup())
        drains.leave()
        let deadline = Date(timeIntervalSinceNow: 3)
        while Date() < deadline {
            if (try? GitChildControl.requireCompletedCleanup()) != nil { break }
            Thread.sleep(forTimeInterval: 0.02)
        }
        XCTAssertNoThrow(try GitChildControl.requireCompletedCleanup())
    }

    func testBlockedRequestPipeHasDeadlineBeforeTerminationWait() throws {
        let process = Process()
        TestProcessRegistry.shared.register(process)
        let input = Pipe()
        process.standardInput = input
        process.executableURL = URL(fileURLWithPath: "/bin/sleep")
        process.arguments = ["3"]
        let control = GitChildControl()
        try process.run()
        XCTAssertTrue(control.install(process))
        let started = Date()
        control.writeRequest(Data(repeating: 65, count: 256 * 1024),
                             to: input.fileHandleForWriting, timeout: 0.1)
        guard case .timeout? = try control.finish(drains: DispatchGroup(), timeout: 1) else {
            return XCTFail("A helper that never reads its request must time out")
        }
        XCTAssertLessThan(Date().timeIntervalSince(started), 1.5)
        XCTAssertFalse(process.isRunning)
        try? input.fileHandleForReading.close()
    }

    func testRequestPipeFailureIsNotACommandTimeout() throws {
        let control = GitChildControl(preservesBackgroundChildren: true)
        let pipe = Pipe()
        try pipe.fileHandleForReading.close()
        // With no reader, the request fails immediately rather than using any
        // part of the command's 600-second execution allowance.
        control.writeRequest(Data("request".utf8), to: pipe.fileHandleForWriting, timeout: 600)
        control.markTerminated()
        guard case .processFailure? = try control.finish(drains: DispatchGroup(), timeout: 600) else {
            return XCTFail("A closed request pipe must never claim a command timeout")
        }
    }

    func testOpenOutputPipeStopsReadingWithoutReportingSuccess() throws {
        let output = Pipe()
        defer { try? output.fileHandleForWriting.close() }
        let control = GitChildControl(observationQueue: .global(), joinLimit: 0.1)
        let buffer = GitBoundedDrain(limit: 1024, control: control)
        let drains = DispatchGroup()
        drains.enter()
        DispatchQueue.global(qos: .utility).async {
            buffer.drain(output.fileHandleForReading)
            drains.leave()
        }
        control.markTerminated()
        let started = Date()
        XCTAssertThrowsError(try control.finish(drains: drains, timeout: 1)) {
            XCTAssertTrue($0 is GitChildControl.CleanupFailure)
        }
        XCTAssertLessThan(Date().timeIntervalSince(started), 1.5)
        XCTAssertEqual(drains.wait(timeout: .now() + 1), .success)
        XCTAssertNoThrow(try GitChildControl.requireCompletedCleanup())
    }

    func testEscalationRefusesMismatchedProcessBirthIdentity() throws {
        let process = Process()
        TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/bin/sleep")
        process.arguments = ["3"]
        let control = GitChildControl(observationQueue: .global(), joinLimit: 0.1)
        try process.run()
        control.install(process)
        control.testingRejectCapturedRootIdentity()
        control.stop(.caller)
        XCTAssertThrowsError(try control.finish(drains: DispatchGroup(), timeout: 1)) {
            XCTAssertTrue($0 is GitChildControl.CleanupFailure)
        }
        XCTAssertTrue(process.isRunning, "Neither TERM nor KILL may target a different birth identity")
        process.terminate() // Only the test still owns the actual Process object.
        let deadline = Date(timeIntervalSinceNow: 3)
        while Date() < deadline {
            if (try? GitChildControl.requireCompletedCleanup()) != nil { break }
            Thread.sleep(forTimeInterval: 0.02)
        }
        XCTAssertFalse(process.isRunning)
        XCTAssertNoThrow(try GitChildControl.requireCompletedCleanup())
    }

    func testProcessObserverRegistrationSettlesForAlreadyExitedRoot() throws {
        let process = Process()
        TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/usr/bin/true")
        let control = GitChildControl()
        process.terminationHandler = { _ in control.markTerminated() }
        try process.run()
        process.waitUntilExit()
        control.install(process)
        XCTAssertNil(control.waitForTermination(timeout: 1))
        XCTAssertEqual(control.descendantObserverCounts.active, 0)
        XCTAssertEqual(control.descendantObserverCounts.pending, 0)
        XCTAssertEqual(control.descendantObserverCounts.registered, 0)
    }

    func testRegisteredObservationCatchesFastForkAndSessionDetach() async throws {
        executionTimeAllowance = 60
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        // Fork immediately after the request barrier. There is no inherited
        // 50ms warm-up from testSuccessfulHelperCannotLeaveDetachedChildRunning.
        // The child self-expires in three seconds even if discovery fails;
        // cleanup waits for that PID to disappear before deleting the fixture.
        let program = """
        import os, signal, sys, time
        sys.stdin.buffer.read()
        child = os.fork()
        if child == 0:
            os.setsid()
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            with open(sys.argv[1], 'w') as handle:
                handle.write(str(os.getpid()))
            time.sleep(3)
            os._exit(0)
        deadline = time.monotonic() + 1
        while not os.path.exists(sys.argv[1]) and time.monotonic() < deadline:
            time.sleep(0.001)
        os._exit(0)
        """
        for iteration in 0..<8 {
            let childPIDFile = root.appendingPathComponent("fast-child-\(iteration).pid")
            let input = Pipe()
            let process = Process()
            TestProcessRegistry.shared.register(process)
            process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
            process.arguments = ["-c", program, childPIDFile.path]
            process.standardInput = input
            process.standardOutput = FileHandle.nullDevice
            process.standardError = FileHandle.nullDevice
            let control = GitChildControl()
            process.terminationHandler = { _ in control.markTerminated() }
            try process.run()
            var failure: Error?
            do {
                control.install(process)
                XCTAssertGreaterThan(control.descendantObserverCounts.registered, 0,
                    "install released input before the live root registration settled")
                try input.fileHandleForWriting.close()
                _ = control.waitForTermination(timeout: 2)
                XCTAssertTrue(control.hadSurvivingDescendants,
                    "fast detached child was not recorded in iteration \(iteration)")
                XCTAssertEqual(control.descendantObserverCounts.active, 0)
                XCTAssertEqual(control.descendantObserverCounts.pending, 0)
                XCTAssertEqual(control.descendantObserverCounts.registered, 0)
                let pid = try XCTUnwrap(Int32(try String(contentsOf: childPIDFile, encoding: .utf8)
                    .trimmingCharacters(in: .whitespacesAndNewlines)))
                XCTAssertFalse(GitChildControl.processStillExists(pid),
                    "runner returned before detached child cleanup joined")
            } catch { failure = error }
            try? input.fileHandleForWriting.close()
            if process.isRunning { control.stop(.caller) }
            _ = control.waitForTermination(timeout: 1)
            // Even a failed assertion or early throw cannot abandon the bounded
            // child. Do not signal an unrecorded PID whose identity is unknown.
            if let text = try? String(contentsOf: childPIDFile, encoding: .utf8),
               let pid = Int32(text.trimmingCharacters(in: .whitespacesAndNewlines)) {
                let deadline = ContinuousClock.now + .seconds(5)
                while GitChildControl.processStillExists(pid), ContinuousClock.now < deadline {
                    try? await Task.sleep(for: .milliseconds(20))
                }
                XCTAssertFalse(GitChildControl.processStillExists(pid), "owned finite child did not exit")
            }
            if let failure { throw failure }
        }
    }

    func testFinalLineageScanFindsDetachedChildAfterReparentingAndExec() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let marker = root.appendingPathComponent("exec-child.pid")
        let input = Pipe(), process = Process(), control = GitChildControl()
        TestProcessRegistry.shared.register(process)
        // Suppress every ordinary ancestry sample and hold the final census
        // until exec has replaced the orphan's current parent unique ID.
        control.ancestryObservationsEnabledForTesting = false
        control.beforeFinalDescendantScanForTesting = {
            let deadline = Date(timeIntervalSinceNow: 2)
            while Date() < deadline {
                if let text = try? String(contentsOf: marker, encoding: .utf8), let pid = Int32(text) {
                    var bytes = [CChar](repeating: 0, count: Int(MAXPATHLEN))
                    if proc_pidpath(pid, &bytes, UInt32(bytes.count)) > 0,
                       String(cString: bytes) == "/bin/sleep" { return }
                }
                Thread.sleep(forTimeInterval: 0.001)
            }
            XCTFail("The finite child must exec only after its parent has exited")
        }
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.arguments = ["-c", """
            import os, sys, time
            sys.stdin.buffer.read()
            receipt = os.dup(0)
            os.set_inheritable(receipt, True)
            if os.fork(): os._exit(0)
            os.setsid()
            os.dup2(os.open('/dev/null', os.O_RDONLY), 0)
            with open(sys.argv[1], 'w') as f: f.write(str(os.getpid()))
            deadline = time.monotonic() + 2
            while os.getppid() != 1 and time.monotonic() < deadline: time.sleep(0.001)
            os.execl('/bin/sleep', 'sleep', '5')
            """, marker.path]
        process.standardInput = input
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        process.terminationHandler = { _ in control.markTerminated() }
        control.prepareInputPipe(input)
        try process.run()
        XCTAssertTrue(control.install(process))
        try input.fileHandleForWriting.close()
        _ = try control.finish(drains: DispatchGroup(), timeout: 5)
        XCTAssertTrue(control.hadSurvivingDescendants)
        let pid = try XCTUnwrap(Int32(try String(contentsOf: marker, encoding: .utf8)))
        XCTAssertFalse(GitChildControl.processStillExists(pid), "Cleanup must join the orphan after exec")
        // A failing implementation must still wait for this finite fixture.
        let deadline = ContinuousClock.now + .seconds(6)
        while GitChildControl.processStillExists(pid), ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertFalse(GitChildControl.processStillExists(pid))
    }

    func testFinalLineageScanRecoversDetachedChildWithoutAPipeAnchorAndLeavesSiblingAlive() async throws {
        let root = try makeWorkspace()
        defer { try? FileManager.default.removeItem(at: root) }
        let marker = root.appendingPathComponent("detached-child.pid")
        let input = Pipe(), process = Process(), sibling = Process(), control = GitChildControl()
        TestProcessRegistry.shared.register(process)
        TestProcessRegistry.shared.register(sibling)
        control.ancestryObservationsEnabledForTesting = false
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.arguments = ["-c", """
            import os, sys, time
            sys.stdin.buffer.read()
            if os.fork():
                deadline = time.monotonic() + 2
                while not os.path.exists(sys.argv[1]) and time.monotonic() < deadline: time.sleep(0.001)
                os._exit(0)
            os.setsid()
            with open(sys.argv[1], 'w') as f: f.write(str(os.getpid()))
            time.sleep(5)
            """, marker.path]
        // Deliberately do not prepareInputPipe: this isolates the parent-ID
        // fallback required by non-terminal helpers.
        process.standardInput = input
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        process.terminationHandler = { _ in control.markTerminated() }
        try process.run()
        XCTAssertTrue(control.install(process))
        // A younger process with the same uid/executable is not a descendant.
        let siblingExit = FoundationProcessExit()
        sibling.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        sibling.arguments = ["-c", "import time; time.sleep(30)"]
        sibling.standardInput = Pipe()
        sibling.terminationHandler = { _ in siblingExit.signal() }
        try sibling.run()
        defer { if sibling.isRunning { sibling.terminate() }; _ = siblingExit.wait(seconds: 2) }
        try input.fileHandleForWriting.close()
        _ = try control.finish(drains: DispatchGroup(), timeout: 5)
        XCTAssertTrue(control.hadSurvivingDescendants)
        XCTAssertTrue(sibling.isRunning, "A private lineage/pipe proof must not adopt a same-user sibling")
        let pid = try XCTUnwrap(Int32(try String(contentsOf: marker, encoding: .utf8)))
        XCTAssertFalse(GitChildControl.processStillExists(pid))
        let deadline = ContinuousClock.now + .seconds(6)
        while GitChildControl.processStillExists(pid), ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(20))
        }
        XCTAssertFalse(GitChildControl.processStillExists(pid))
    }

    func testIdleChildObservationSleepsBetweenProcessEventsAndJoinsOnExit() async throws {
        let process = Process()
        TestProcessRegistry.shared.register(process)
        let input = Pipe()
        process.executableURL = URL(fileURLWithPath: "/bin/cat")
        process.standardInput = input
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        let control = GitChildControl()
        process.terminationHandler = { _ in control.markTerminated() }
        try process.run()
        defer {
            try? input.fileHandleForWriting.close()
            if process.isRunning { control.stop(.caller) }
            _ = control.waitForTermination(timeout: 2)
            try? input.fileHandleForReading.close()
        }
        control.install(process)
        XCTAssertGreaterThan(control.descendantObserverCounts.registered, 0)
        try await Task.sleep(for: .milliseconds(400))
        let passes = control.descendantObservationPasses
        // The old 1ms monitor makes hundreds of complete process walks here.
        // Keep substantial tolerance for scheduler delays and event coalescing.
        XCTAssertGreaterThan(passes, 1)
        XCTAssertLessThan(passes, 100)
        try input.fileHandleForWriting.close()
        XCTAssertNil(control.waitForTermination(timeout: 2))
        XCTAssertFalse(process.isRunning)
        XCTAssertFalse(control.hadSurvivingDescendants)
        XCTAssertEqual(control.descendantObserverCounts.active, 0)
        XCTAssertEqual(control.descendantObserverCounts.pending, 0)
        XCTAssertEqual(control.descendantObserverCounts.registered, 0)
        let joinedPasses = control.descendantObservationPasses
        try await Task.sleep(for: .milliseconds(80))
        XCTAssertEqual(control.descendantObservationPasses, joinedPasses)
    }

    func testCancelledWorkspaceScriptReapsTermIgnoringChildren() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("CancelDescendants-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let parentPID = root.appendingPathComponent("parent.pid")
        let childPID = root.appendingPathComponent("child.pid")
        let script = root.appendingPathComponent("linger.sh")
        try Data(
            """
            #!/bin/sh
            trap '' TERM
            echo $$ > '\(parentPID.path)'
            (
              trap '' TERM
              count=0
              while [ "$count" -lt 30 ]; do /bin/sleep 1; count=$((count + 1)); done
            ) &
            echo $! > '\(childPID.path)'
            count=0
            while [ "$count" -lt 30 ]; do /bin/sleep 1; count=$((count + 1)); done
            """.utf8
        ).write(to: script)
        XCTAssertEqual(Darwin.chmod(script.path, 0o755), 0)
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())
        let task = Task {
            try await runner.run(rootURL: root) { validated in
                WorkspaceCommandRequest(
                    workspacePath: validated.url.path,
                    workspaceIdentity: GitDirectoryIdentity(
                        device: validated.device,
                        inode: validated.inode,
                        birthSeconds: validated.birthSeconds,
                        birthNanoseconds: validated.birthNanoseconds
                    ),
                    kind: .script,
                    relativePath: "linger.sh",
                    scriptArguments: [],
                    containerKind: nil,
                    scheme: nil,
                    action: nil,
                    configuration: nil,
                    destination: nil,
                    executableSeal: nil
                )
            }
        }
        addTeardownBlock {
            task.cancel()
            _ = await task.result
        }
        for _ in 0..<200 where !FileManager.default.fileExists(atPath: childPID.path) {
            try await Task.sleep(for: .milliseconds(10))
        }
        let parent = try XCTUnwrap(
            Int32(try String(contentsOf: parentPID, encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines))
        )
        let child = try XCTUnwrap(
            Int32(try String(contentsOf: childPID, encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines))
        )
        XCTAssertTrue(GitChildControl.processStillExists(parent))
        XCTAssertTrue(GitChildControl.processStillExists(child))
        task.cancel()
        do {
            _ = try await task.value
            XCTFail("Expected cancellation")
        } catch is CancellationError {
            XCTAssertFalse(
                GitChildControl.processStillExists(parent),
                "parent still alive after cancellation returned"
            )
            XCTAssertFalse(
                GitChildControl.processStillExists(child),
                "child still alive after cancellation returned"
            )
        }
    }

    func testSuccessfulHelperCannotLeaveDetachedChildRunning() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("SuccessfulDetachedChild-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let childPIDURL = root.appendingPathComponent("detached-child.pid")
        let helper = try makeExecutable(
            in: root,
            body: """
            cat >/dev/null
            /usr/bin/python3 -c 'import os, signal, time; time.sleep(0.05); os.setsid(); signal.signal(signal.SIGTERM, signal.SIG_IGN); open("\(childPIDURL.path)", "w").write(str(os.getpid())); time.sleep(60)' &
            attempt=0
            while [ ! -s '\(childPIDURL.path)' ] && [ "$attempt" -lt 100 ]; do
              attempt=$((attempt + 1))
              /bin/sleep 0.01
            done
            test -s '\(childPIDURL.path)' || exit 70
            printf 'nominal success\\n'
            exit 0
            """
        )
        let runner = WorkspaceCommandRunner(helperURL: helper)
        let started = ContinuousClock.now

        do {
            _ = try await runner.run(rootURL: root) { validated in
                WorkspaceCommandRequest(
                    workspacePath: validated.url.path,
                    workspaceIdentity: GitDirectoryIdentity(
                        device: validated.device,
                        inode: validated.inode,
                        birthSeconds: validated.birthSeconds,
                        birthNanoseconds: validated.birthNanoseconds
                    ),
                    kind: .script,
                    relativePath: "ignored.sh",
                    scriptArguments: [],
                    containerKind: nil,
                    scheme: nil,
                    action: nil,
                    configuration: nil,
                    destination: nil
                )
            }
            XCTFail("A nominally successful helper must not retain a child")
        } catch let error as WorkspaceCommandError {
            guard case .helperFailed(let detail) = error else {
                return XCTFail("Unexpected workspace command error: \(error)")
            }
            XCTAssertTrue(detail.contains("left child processes running"), detail)
        }

        XCTAssertLessThan(started.duration(to: .now), .seconds(5))
        let childPID = try XCTUnwrap(Int32(
            try String(contentsOf: childPIDURL, encoding: .utf8)
                .trimmingCharacters(in: .whitespacesAndNewlines)
        ))
        XCTAssertFalse(
            GitChildControl.processStillExists(childPID),
            "detached child still alive after runner returned"
        )
    }

    func testToolchainKindHasDedicatedRiskFixedCandidatesAndToolSpec() throws {
        XCTAssertEqual(WorkspaceCommandKind.toolchain.rawValue, "toolchain")
        XCTAssertEqual(
            WorkspaceCommandPolicy.classify(kind: .toolchain, action: nil),
            .toolchainExecution
        )
        XCTAssertEqual(
            WorkspaceCommandRisk.toolchainExecution.approvalDescription,
            "Runs project-defined code. This command may start child processes."
        )
        XCTAssertEqual(
            TrustedDeveloperTool.python3.candidatePaths,
            [
                "/usr/bin/python3",
                "/Applications/Xcode.app/Contents/Developer/usr/bin/python3",
                "/Library/Developer/CommandLineTools/usr/bin/python3",
            ]
        )
        XCTAssertEqual(
            TrustedDeveloperTool.go.candidatePaths,
            [
                "/opt/homebrew/bin/go",
                "/usr/local/go/bin/go",
                "/usr/local/bin/go",
            ]
        )
        let spec = try XCTUnwrap(WorkspaceCommandToolbox.toolSpecs.first)
        let rendered = String(describing: spec)
        for value in ["toolchain", "python3", "make", "ruby", "node", "cargo", "go"] {
            XCTAssertTrue(rendered.contains(value), "Missing \(value) in \(rendered)")
        }
        XCTAssertEqual(
            Set(ToolchainTool.allCases.map(\.rawValue)),
            ["python3", "make", "ruby", "node", "cargo", "go"]
        )
    }

    @MainActor
    func testProductionRouterDoesNotExposeSpecializedCommandProvider() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ToolchainRouter-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(in: root, body: "printf ok")
        let agent = AgentToolbox(
            root: root,
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )
        let command = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { _, _ in false },
            onEvent: { _, _, _, _ in }
        )
        let runtime = try AgentToolRouter(agent: agent, command: command)
            .makeUnifiedRuntime()
        let definitions = await runtime.definitions
        XCTAssertFalse(definitions.contains { $0.name == WorkspaceCommandToolbox.toolName })
        XCTAssertTrue(definitions.contains { $0.name == "write_file" })

    }

    @MainActor
    func testToolchainRejectsInlineEvaluatorsAndExtraKeysBeforeApproval() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ToolchainPolicy-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(in: root, body: "exit 99")
        var approvalCount = 0
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { _, _ in approvalCount += 1; return false },
            onEvent: { _, _, _, _ in }
        )
        let rejected: [(String, String)] = [
            ("python3", "-c"),
            ("python3", "-cprint('no')"),
            ("python3", "-Bc"),
            ("ruby", "-e"),
            ("ruby", "-eputs(:no)"),
            ("ruby", "-we"),
            ("node", "-e"),
            ("node", "--eval=process.exit()"),
            ("node", "-p1+1"),
            ("node", "--print"),
        ]
        for (tool, flag) in rejected {
            let result = try await toolbox.dispatch(arguments: [
                "kind": .string("toolchain"),
                "tool": .string(tool),
                "arguments": .array([.string(flag)]),
            ])
            XCTAssertTrue(result.contains("Inline evaluator argument"), result)
        }
        let extraPath = try await toolbox.dispatch(arguments: [
            "kind": .string("toolchain"),
            "tool": .string("python3"),
            "path": .string("script.py"),
        ])
        XCTAssertTrue(extraPath.contains("only kind, tool, and arguments"), extraPath)
        let extraAction = try await toolbox.dispatch(arguments: [
            "kind": .string("toolchain"),
            "tool": .string("make"),
            "action": .string("test"),
        ])
        XCTAssertTrue(extraAction.contains("only kind, tool, and arguments"), extraAction)
        let tooMany = try await toolbox.dispatch(arguments: [
            "kind": .string("toolchain"),
            "tool": .string("make"),
            "arguments": .array((0...ToolchainCommandPolicy.maximumArguments).map {
                .string("arg\($0)")
            }),
        ])
        XCTAssertTrue(tooMany.contains("at most 32 arguments"), tooMany)
        let oversized = try await toolbox.dispatch(arguments: [
            "kind": .string("toolchain"),
            "tool": .string("ruby"),
            "arguments": .array([
                .string(String(repeating: "x", count: ToolchainCommandPolicy.maximumArgumentBytes + 1)),
            ]),
        ])
        XCTAssertTrue(oversized.contains("1,024 safe UTF-8 bytes"), oversized)
        XCTAssertEqual(approvalCount, 0, "Rejected toolchain requests must never show approval")
    }

    @MainActor
    func testToolchainApprovalShowsCompleteLiteralArgvAndDedicatedRisk() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ToolchainApproval-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let helper = try makeExecutable(in: root, body: "exit 99")
        var approval: (String, String)?
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { title, detail in approval = (title, detail); return false },
            onEvent: { _, _, _, _ in }
        )
        let result = try await toolbox.dispatch(arguments: [
            "kind": .string("toolchain"),
            "tool": .string("python3"),
            "arguments": .array([
                .string("-m"), .string("pytest"), .string("hello world"),
                .string("$(touch marker)"), .string("*.py"), .string("a;b"),
            ]),
        ])
        let packet = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(result.utf8)) as? [String: Any]
        )
        XCTAssertEqual(packet["process_log"] as? String, "The user declined the project command")
        XCTAssertEqual((packet["command_result"] as? [String: Any])?["outcomeKind"] as? String, "declined")
        XCTAssertEqual(approval?.0, "Run project toolchain command?")
        let detail = try XCTUnwrap(approval?.1)
        XCTAssertTrue(detail.contains("Command: 'python3' '-m' 'pytest' 'hello world' '$(touch marker)' '*.py' 'a;b'"), detail)
        XCTAssertTrue(detail.contains("[3] hello world"), detail)
        XCTAssertTrue(detail.contains("[4] $(touch marker)"), detail)
        XCTAssertTrue(detail.contains("Risk: Runs project-defined code. This command may start child processes."), detail)
        XCTAssertTrue(detail.contains("This approval applies to this command only"), detail)
        XCTAssertFalse(detail.contains("Allow All"), detail)
    }

    @MainActor
    func testBundledHelperRunsPythonMakeAndRubyThroughFullToolboxWithLiteralArgv() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ToolchainIntegration-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data(
            """
            import os
            import sys
            print("python-cwd=" + os.getcwd())
            for value in sys.argv[1:]:
                print("python-arg=" + value)
            """.utf8
        ).write(to: root.appendingPathComponent("probe.py"))
        try Data(
            """
            puts "ruby-cwd=#{Dir.pwd}"
            ARGV.each { |value| puts "ruby-arg=#{value}" }
            """.utf8
        ).write(to: root.appendingPathComponent("probe.rb"))
        try Data(
            """
            probe:
            \t@printf 'make-cwd=%s\\n' "$$PWD"
            """.utf8
        ).write(to: root.appendingPathComponent("Makefile"))
        var approvalCount = 0
        var events: [String] = []
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable()),
            requestApproval: { _, _ in approvalCount += 1; return true },
            onEvent: { _, _, result, _ in events.append(result) }
        )
        let literalArguments = ["hello world", "$(reboot)", "*.swift", "a;b"]
        let python = try await toolbox.dispatch(arguments: [
            "kind": .string("toolchain"),
            "tool": .string("python3"),
            "arguments": .array((["probe.py"] + literalArguments).map { .string($0) }),
        ])
        let make = try await toolbox.dispatch(arguments: [
            "kind": .string("toolchain"),
            "tool": .string("make"),
            "arguments": .array([.string("probe")]),
        ])
        let ruby = try await toolbox.dispatch(arguments: [
            "kind": .string("toolchain"),
            "tool": .string("ruby"),
            "arguments": .array([.string("probe.rb"), .string("hello world")]),
        ])
        XCTAssertEqual(approvalCount, 3)
        XCTAssertEqual(events, [python, make, ruby])
        let normalizedRoot = WorkspaceRootValidator.normalizedURL(root).path
        XCTAssertTrue(python.contains("python-cwd=\(normalizedRoot)"), python)
        for argument in literalArguments {
            XCTAssertTrue(python.contains("python-arg=\(argument)"), python)
        }
        XCTAssertTrue(make.contains("make-cwd=\(normalizedRoot)"), make)
        XCTAssertTrue(ruby.contains("ruby-cwd=\(normalizedRoot)"), ruby)
        XCTAssertTrue(ruby.contains("ruby-arg=hello world"), ruby)
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: root.appendingPathComponent(".llmini-build/Home").path
        ))
    }

    func testBundledHelperReportsUnavailableToolchainsAndMissingPytestReadably() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ToolchainUnavailable-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        for tool in [ToolchainTool.node, .cargo, .go] {
            if tool.trustedDeveloperTool.resolve() != nil {
                let output = try await runToolchain(tool, arguments: ["--version"], in: root)
                XCTAssertFalse(output.isEmpty, "\(tool.rawValue) --version")
                continue
            }
            do {
                _ = try await runToolchain(tool, arguments: ["--version"], in: root)
                XCTFail("\(tool.rawValue) must be unavailable when no trusted path exists")
            } catch let error as WorkspaceCommandError {
                guard case .helperFailed(let detail) = error else {
                    return XCTFail("Unexpected \(tool.rawValue) error: \(error)")
                }
                XCTAssertTrue(
                    detail.contains("Required command is unavailable: \(tool.rawValue)"),
                    detail
                )
            }
        }

        do {
            _ = try await runToolchain(.python3, arguments: ["-m", "pytest"], in: root)
            XCTFail("The sealed system Python environment should not contain pytest")
        } catch let error as WorkspaceCommandError {
            guard case .helperFailed(let detail) = error else {
                return XCTFail("Unexpected pytest error: \(error)")
            }
            XCTAssertTrue(detail.contains("No module named pytest"), detail)
            XCTAssertLessThanOrEqual(detail.utf8.count, WorkspaceCommandRunner.maxStandardErrorBytes)
        }
    }

    func testWorkspaceExecutableKindHasDedicatedRiskAndAppearsOnBothSurfaces() throws {
        XCTAssertEqual(
            WorkspaceCommandKind.workspaceExecutable.rawValue,
            "workspace_executable"
        )
        XCTAssertEqual(
            WorkspaceCommandPolicy.classify(kind: .workspaceExecutable, action: nil),
            .workspaceExecutableExecution
        )
        XCTAssertNotEqual(
            WorkspaceCommandRisk.workspaceExecutableExecution,
            WorkspaceCommandRisk.scriptExecution
        )
        XCTAssertTrue(
            WorkspaceCommandRisk.workspaceExecutableExecution.approvalDescription
                .contains("arbitrary regular executable")
        )
        let spec = try XCTUnwrap(WorkspaceCommandToolbox.toolSpecs.first)
        let function = try XCTUnwrap(spec["function"] as? [String: any Sendable])
        let description = try XCTUnwrap(function["description"] as? String)
        XCTAssertTrue(description.contains("workspace_executable") || description.contains("workspace regular executable"), description)
        let properties = try XCTUnwrap(function["parameters"] as? [String: any Sendable])
        // Tool spec is JSON-ish via AgentToolbox.spec; kind must mention the new value.
        XCTAssertTrue(String(describing: spec).contains("workspace_executable"), String(describing: spec))
        XCTAssertEqual(
            Set(WorkspaceCommandKind.allCases.map(\.rawValue)),
            ["script", "xcodebuild", "swift", "workspace_executable", "toolchain"]
        )
        _ = properties
    }

    @MainActor
    func testWorkspaceExecutableRequiresOneShotApprovalAndRejectsExtraKeys() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ExecApproval-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeShebangPrinter(to: root.appendingPathComponent("tool.sh"))
        let helper = try makeExecutable(in: root, body: "exit 99")
        var approvals: [(String, String)] = []
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { title, detail in
                approvals.append((title, detail))
                return false
            },
            onEvent: { _, _, _, _ in }
        )

        let declined = try await toolbox.dispatch(arguments: [
            "kind": .string("workspace_executable"),
            "path": .string("tool.sh"),
            "arguments": .array([.string("hello world"), .string("$(reboot)")]),
        ])
        let declinedPacket = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(declined.utf8)) as? [String: Any]
        )
        XCTAssertEqual(declinedPacket["process_log"] as? String, "The user declined the project command")
        XCTAssertEqual((declinedPacket["command_result"] as? [String: Any])?["outcomeKind"] as? String, "declined")
        XCTAssertEqual(approvals.map(\.0), ["Run workspace executable?"])
        XCTAssertTrue(approvals[0].1.contains("workspace executable execution"), approvals[0].1)
        XCTAssertFalse(approvals[0].1.contains("Allow All"), approvals[0].1)

        let extra = try await toolbox.dispatch(arguments: [
            "kind": .string("workspace_executable"),
            "path": .string("tool.sh"),
            "action": .string("build"),
        ])
        XCTAssertTrue(extra.contains("do not accept container"), extra)
        XCTAssertEqual(approvals.count, 1)
    }

    func testWorkspaceExecutableSealRequiresOwnerExecuteBit() throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ExecMode-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let executable = root.appendingPathComponent("not-executable")
        try Data("plain bytes\n".utf8).write(to: executable)
        XCTAssertEqual(Darwin.chmod(executable.path, 0o600), 0)

        XCTAssertThrowsError(
            try WorkspacePathPolicy(rootURL: root).sealExecutable(at: "not-executable")
        ) { error in
            guard case .operationFailed(let path, let operation, let code) =
                    error as? WorkspacePathPolicyError
            else { return XCTFail("Unexpected error: \(error)") }
            XCTAssertEqual(path, "not-executable")
            XCTAssertEqual(operation, "require owner execute")
            XCTAssertEqual(code, EACCES)
        }
    }

    @MainActor
    func testWorkspaceExecutableSizeLimitIsExactAndRejectsBeforeApproval() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ExecSize-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let exact = root.appendingPathComponent("exact-limit")
        let oversized = root.appendingPathComponent("over-limit")
        try makeSparseExecutable(at: exact, size: WorkspaceExecutableHashing.maximumBytes)
        try makeSparseExecutable(at: oversized, size: WorkspaceExecutableHashing.maximumBytes + 1)

        let seal = try WorkspacePathPolicy(rootURL: root).sealExecutable(at: "exact-limit")
        XCTAssertEqual(seal.size, Int64(WorkspaceExecutableHashing.maximumBytes))

        let helper = try makeExecutable(in: root, body: "exit 99")
        var approvalCount = 0
        let toolbox = WorkspaceCommandToolbox(
            policy: WorkspacePathPolicy(rootURL: root),
            runner: WorkspaceCommandRunner(helperURL: helper),
            requestApproval: { _, _ in
                approvalCount += 1
                return true
            },
            onEvent: { _, _, _, _ in }
        )
        let result = try await toolbox.dispatch(arguments: [
            "kind": .string("workspace_executable"),
            "path": .string("over-limit"),
        ])
        XCTAssertEqual(approvalCount, 0, result)
        XCTAssertTrue(result.contains("File too large"), result)
    }

    func testWorkspaceExecutableHashingObservesTaskCancellation() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ExecCancel-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try makeSparseExecutable(
            at: root.appendingPathComponent("cancelled"),
            size: WorkspaceExecutableHashing.maximumBytes
        )
        let ready = expectation(description: "hash task ready")
        let gate = HashCancellationGate()
        let policy = WorkspacePathPolicy(rootURL: root)
        let task = Task {
            ready.fulfill()
            await gate.wait()
            return try policy.sealExecutable(at: "cancelled")
        }
        await fulfillment(of: [ready], timeout: 2)
        task.cancel()
        await gate.release()
        do {
            _ = try await task.value
            XCTFail("Cancelled pre-approval hash must stop")
        } catch is CancellationError {
            // Expected: cancellation is checked before the first read and per chunk.
        }
    }

    func testBundledHelperRunsSealedMachOAndPreservesArgvBoundaries() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ExecMachO-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let binary = root.appendingPathComponent("argv_printer")
        try compileArgvPrinter(to: binary)
        let policy = WorkspacePathPolicy(rootURL: root)
        let seal = try policy.sealExecutable(at: "argv_printer")
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())
        let payload = [
            "hello world",
            "$(reboot)",
            "*.swift",
            "a;b",
        ]
        let result = try await runner.run(rootURL: root) { validated in
            WorkspaceCommandRequest(
                workspacePath: validated.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validated.device,
                    inode: validated.inode,
                    birthSeconds: validated.birthSeconds,
                    birthNanoseconds: validated.birthNanoseconds
                ),
                kind: .workspaceExecutable,
                relativePath: "argv_printer",
                scriptArguments: payload,
                containerKind: nil,
                scheme: nil,
                action: nil,
                configuration: nil,
                destination: nil,
                executableSeal: seal
            )
        }
        XCTAssertTrue(result.contains("argv[1]=hello world"), result)
        XCTAssertTrue(result.contains("argv[2]=$(reboot)"), result)
        XCTAssertTrue(result.contains("argv[3]=*.swift"), result)
        XCTAssertTrue(result.contains("argv[4]=a;b"), result)
        XCTAssertFalse(result.contains("expanded"), result)
    }

    func testBundledHelperRejectsSnapshotPathReplacementBeforeMachOLaunch() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ExecSnapshotRace-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let approved = root.appendingPathComponent("approved")
        try compileArgvPrinter(to: approved)
        let maliciousMarker = root.appendingPathComponent("malicious-ran")
        let malicious = root.appendingPathComponent("malicious")
        try compileMarkerWriter(to: malicious, marker: maliciousMarker.path)
        let policy = WorkspacePathPolicy(rootURL: root)
        let seal = try policy.sealExecutable(at: "approved")
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable(
            testingEnvironment: ["LLMINI_TEST_EXEC_SNAPSHOT_PAUSE": "1"]
        ))
        let run = Task {
            try await runner.run(rootURL: root) { validated in
                WorkspaceCommandRequest(
                    workspacePath: validated.url.path,
                    workspaceIdentity: GitDirectoryIdentity(
                        device: validated.device,
                        inode: validated.inode,
                        birthSeconds: validated.birthSeconds,
                        birthNanoseconds: validated.birthNanoseconds
                    ),
                    kind: .workspaceExecutable,
                    relativePath: "approved",
                    scriptArguments: [],
                    containerKind: nil,
                    scheme: nil,
                    action: nil,
                    configuration: nil,
                    destination: nil,
                    executableSeal: seal
                )
            }
        }
        let snapshotDirectory = root.appendingPathComponent(".llmini-build/exec-snap")
        let ready = snapshotDirectory.appendingPathComponent(".llmini-test-snapshot-ready")
        let deadline = Date().addingTimeInterval(5)
        while !FileManager.default.fileExists(atPath: ready.path), Date() < deadline {
            try await Task.sleep(nanoseconds: 1_000_000)
        }
        let snapshotName = try String(contentsOf: ready, encoding: .utf8)
        XCTAssertFalse(snapshotName.isEmpty)
        let replacement = snapshotDirectory.appendingPathComponent("replacement")
        try FileManager.default.copyItem(at: malicious, to: replacement)
        XCTAssertEqual(Darwin.chmod(replacement.path, 0o500), 0)
        let snapshot = snapshotDirectory.appendingPathComponent(snapshotName)
        XCTAssertEqual(Darwin.rename(replacement.path, snapshot.path), 0)
        try Data().write(
            to: snapshotDirectory.appendingPathComponent(".llmini-test-snapshot-continue")
        )

        do {
            _ = try await run.value
            XCTFail("A replaced snapshot path must fail closed")
        } catch let error as WorkspaceCommandError {
            guard case .helperFailed(let detail) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertTrue(detail.contains("snapshot changed"), detail)
        }
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: maliciousMarker.path),
            "The suspended replacement must be killed before its first user instruction"
        )
    }

    func testBundledHelperRunsSealedShebangAndPreservesArgvBoundaries() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ExecShebang-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeShebangPrinter(to: root.appendingPathComponent("print_args.sh"))
        let policy = WorkspacePathPolicy(rootURL: root)
        let seal = try policy.sealExecutable(at: "print_args.sh")
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())
        let result = try await runner.run(rootURL: root) { validated in
            WorkspaceCommandRequest(
                workspacePath: validated.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validated.device,
                    inode: validated.inode,
                    birthSeconds: validated.birthSeconds,
                    birthNanoseconds: validated.birthNanoseconds
                ),
                kind: .workspaceExecutable,
                relativePath: "print_args.sh",
                scriptArguments: ["hello world", "$(reboot)", "*.swift", "a;b"],
                containerKind: nil,
                scheme: nil,
                action: nil,
                configuration: nil,
                destination: nil,
                executableSeal: seal
            )
        }
        XCTAssertTrue(result.contains("arg=hello world"), result)
        XCTAssertTrue(result.contains("arg=$(reboot)"), result)
        XCTAssertTrue(result.contains("arg=*.swift"), result)
        XCTAssertTrue(result.contains("arg=a;b"), result)
    }

    func testBundledHelperRejectsWorkspaceExecutableHashMismatchAndCleansScratch() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ExecHash-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try writeShebangPrinter(to: root.appendingPathComponent("print_args.sh"))
        let policy = WorkspacePathPolicy(rootURL: root)
        var seal = try policy.sealExecutable(at: "print_args.sh")
        seal = WorkspaceExecutableSeal(
            device: seal.device,
            inode: seal.inode,
            size: seal.size,
            modificationSeconds: seal.modificationSeconds,
            modificationNanoseconds: seal.modificationNanoseconds,
            changeSeconds: seal.changeSeconds,
            changeNanoseconds: seal.changeNanoseconds,
            sha256: String(repeating: "0", count: 64)
        )
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())
        do {
            _ = try await runner.run(rootURL: root) { validated in
                WorkspaceCommandRequest(
                    workspacePath: validated.url.path,
                    workspaceIdentity: GitDirectoryIdentity(
                        device: validated.device,
                        inode: validated.inode,
                        birthSeconds: validated.birthSeconds,
                        birthNanoseconds: validated.birthNanoseconds
                    ),
                    kind: .workspaceExecutable,
                    relativePath: "print_args.sh",
                    scriptArguments: [],
                    containerKind: nil,
                    scheme: nil,
                    action: nil,
                    configuration: nil,
                    destination: nil,
                    executableSeal: seal
                )
            }
            XCTFail("Mismatched hash must fail closed")
        } catch let error as WorkspaceCommandError {
            guard case .helperFailed(let detail) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertTrue(detail.contains("hash"), detail)
        }
        let snapDir = root.appendingPathComponent(".llmini-build/exec-snap")
        if FileManager.default.fileExists(atPath: snapDir.path) {
            let leftovers = try FileManager.default.contentsOfDirectory(atPath: snapDir.path)
            XCTAssertTrue(leftovers.isEmpty, "scratch leaked \(leftovers)")
        }
    }

    func testBundledHelperRejectsExecutableCtimeChangeFromXattr() async throws {
        let root = TestFixtureDirectory.root
            .appendingPathComponent("ExecCtime-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let script = root.appendingPathComponent("print_args.sh")
        try writeShebangPrinter(to: script)
        let policy = WorkspacePathPolicy(rootURL: root)
        let seal = try policy.sealExecutable(at: "print_args.sh")
        let stamp = try TestMetadataStamp.apply(to: script)
        XCTAssertNotEqual(stamp.before, stamp.after)
        XCTAssertTrue(
            stamp.after.matchesContents(of: stamp.before),
            "xattr must not look like a content change to ordinary file tools"
        )
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())
        do {
            _ = try await runner.run(rootURL: root) { validated in
                WorkspaceCommandRequest(
                    workspacePath: validated.url.path,
                    workspaceIdentity: GitDirectoryIdentity(
                        device: validated.device,
                        inode: validated.inode,
                        birthSeconds: validated.birthSeconds,
                        birthNanoseconds: validated.birthNanoseconds
                    ),
                    kind: .workspaceExecutable,
                    relativePath: "print_args.sh",
                    scriptArguments: [],
                    containerKind: nil,
                    scheme: nil,
                    action: nil,
                    configuration: nil,
                    destination: nil,
                    executableSeal: seal
                )
            }
            XCTFail("A ctime-stamped executable must fail the helper seal")
        } catch let error as WorkspaceCommandError {
            guard case .helperFailed(let detail) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertTrue(
                detail.localizedCaseInsensitiveContains("identity")
                    || detail.localizedCaseInsensitiveContains("approved file"),
                detail
            )
        }
    }

    private func writeShebangPrinter(to url: URL) throws {
        try Data(
            """
            #!/bin/sh
            printf 'argv0=%s\\n' "$0"
            for arg in "$@"; do
              printf 'arg=%s\\n' "$arg"
            done
            """.utf8
        ).write(to: url)
        guard Darwin.chmod(url.path, 0o755) == 0 else {
            throw POSIXError(.EACCES)
        }
    }

    private func makeSparseExecutable(at url: URL, size: Int) throws {
        let descriptor = Darwin.open(
            url.path,
            O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW,
            S_IRUSR | S_IWUSR | S_IXUSR
        )
        guard descriptor >= 0 else { throw POSIXError(.EIO) }
        defer { Darwin.close(descriptor) }
        guard Darwin.ftruncate(descriptor, off_t(size)) == 0 else {
            throw POSIXError(.EIO)
        }
    }

    private func compileArgvPrinter(to url: URL) throws {
        let source = url.deletingLastPathComponent().appendingPathComponent("argv_printer.c")
        try Data(
            """
            #include <stdio.h>
            int main(int argc, char **argv) {
                printf("argc=%d\\n", argc);
                for (int i = 0; i < argc; i++) {
                    printf("argv[%d]=%s\\n", i, argv[i]);
                }
                return 0;
            }
            """.utf8
        ).write(to: source)
        let process = Process()
        TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/usr/bin/clang")
        process.arguments = ["-arch", "arm64", "-o", url.path, source.path]
        process.standardOutput = Pipe()
        process.standardError = Pipe()
        try process.run()
        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 0, "clang failed")
        let arch = Process()
        TestProcessRegistry.shared.register(arch)
        arch.executableURL = URL(fileURLWithPath: "/usr/bin/lipo")
        arch.arguments = ["-archs", url.path]
        let pipe = Pipe()
        arch.standardOutput = pipe
        try arch.run()
        arch.waitUntilExit()
        let text = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        XCTAssertTrue(text.contains("arm64"), text)
    }

    private func compileMarkerWriter(to url: URL, marker: String) throws {
        let source = url.deletingLastPathComponent().appendingPathComponent("marker_writer.c")
        let escapedMarker = marker
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "\"", with: "\\\"")
        try Data(
            """
            #include <fcntl.h>
            #include <unistd.h>
            int main(void) {
                int fd = open("\(escapedMarker)", O_WRONLY | O_CREAT | O_TRUNC, 0600);
                if (fd >= 0) close(fd);
                return 0;
            }
            """.utf8
        ).write(to: source)
        let process = Process()
        TestProcessRegistry.shared.register(process)
        process.executableURL = URL(fileURLWithPath: "/usr/bin/clang")
        process.arguments = ["-arch", "arm64", "-o", url.path, source.path]
        process.standardOutput = Pipe()
        process.standardError = Pipe()
        try process.run()
        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 0, "clang failed")
    }

    private func runToolchain(
        _ tool: ToolchainTool,
        arguments: [String],
        in root: URL
    ) async throws -> String {
        let runner = try XCTUnwrap(WorkspaceCommandRunner.bundledIfAvailable())
        return try await runner.run(rootURL: root) { validated in
            WorkspaceCommandRequest(
                workspacePath: validated.url.path,
                workspaceIdentity: GitDirectoryIdentity(
                    device: validated.device,
                    inode: validated.inode,
                    birthSeconds: validated.birthSeconds,
                    birthNanoseconds: validated.birthNanoseconds
                ),
                kind: .toolchain,
                relativePath: nil,
                scriptArguments: arguments,
                containerKind: nil,
                scheme: nil,
                action: nil,
                configuration: nil,
                destination: nil,
                toolchainTool: tool
            )
        }
    }
}
